import asyncio
import logging
import random
import string
from typing import Any, Dict, List
import httpx
from sqlalchemy import inspect
from sqlalchemy.exc import NoInspectionAvailable
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession
from sqlalchemy.orm.attributes import flag_modified

from gpustack.config.config import Config
from gpustack.policies.scorers.offload_layer_scorer import OffloadLayerScorer
from gpustack.policies.scorers.placement_scorer import PlacementScorer, ScaleTypeEnum
from gpustack.policies.base import ModelInstanceScore
from gpustack.policies.scorers.status_scorer import StatusScorer
from gpustack.schemas.links import ModelInstanceModelFileLink
from gpustack.schemas.model_files import ModelFile, ModelFileStateEnum
from gpustack.schemas.models import (
    BackendEnum,
    Model,
    ModelPlacementOverride,
    ModelInstance,
    ModelInstanceInternalCreate,
    ModelInstancePlacementOverride,
    ModelInstanceStateEnum,
    SourceEnum,
    get_backend,
)
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.server.bus import Event, EventType
from gpustack.server.db import get_engine
from gpustack.server.services import (
    ModelFileService,
    ModelInstanceService,
    ModelService,
)
from gpustack.server.model_file_download_execution_service import (
    create_model_file_with_download_execution,
)

logger = logging.getLogger(__name__)

replica_sync_locks: Dict[int, asyncio.Lock] = {}


def safe_event_attr(obj: Any, attr: str, default: str = "<unknown>"):
    try:
        value = getattr(obj, attr)
    except Exception:
        return default
    return value if value is not None else default


def event_model_id(obj: Any):
    data = getattr(obj, "__dict__", {})
    if isinstance(data, dict) and data.get("id") is not None:
        return data["id"]
    try:
        identity = inspect(obj).identity
    except NoInspectionAvailable:
        return None
    return identity[0] if identity else None


class ModelController:
    def __init__(self, cfg: Config):
        self._engine = get_engine()
        self._config = cfg

        pass

    async def start(self):
        """
        Start the controller.
        """

        async for event in Model.subscribe(self._engine):
            if event.type == EventType.HEARTBEAT:
                continue

            await self._reconcile(event)

    async def _reconcile(self, event: Event):
        """
        Reconcile the model.
        """

        model: Model = event.data
        model_name = safe_event_attr(model, "name")
        try:
            async with AsyncSession(self._engine) as session:
                await set_default_worker_selector(session, model)
                await sync_replicas(session, model, self._config)
        except Exception as e:
            logger.error(f"Failed to reconcile model {model_name}: {e}")


class ModelInstanceController:
    def __init__(self, cfg: Config):
        self._engine = get_engine()
        self._config = cfg

        pass

    async def start(self):
        """
        Start the controller.
        """

        async for event in ModelInstance.subscribe(self._engine):
            if event.type == EventType.HEARTBEAT:
                continue

            await self._reconcile(event)

    async def _reconcile(self, event: Event):
        """
        Reconcile the model.
        """

        model_instance: ModelInstance = event.data
        model_instance_name = safe_event_attr(model_instance, "name")
        model_instance_id = event_model_id(model_instance)
        try:
            # 创建文件和同步状态均会提交；异步控制器后续仍需读取关联对象。
            async with AsyncSession(self._engine, expire_on_commit=False) as session:
                if event.type == EventType.DELETED:
                    model = await Model.one_by_id(session, model_instance.model_id)
                    if not model:
                        return

                    await sync_replicas(session, model, self._config)
                    await sync_ready_replicas(session, model)
                    return

                if model_instance_id is None:
                    return
                model_instance = await ModelInstance.one_by_id(
                    session, model_instance_id
                )
                if not model_instance:
                    return

                model = await Model.one_by_id(session, model_instance.model_id)
                if not model:
                    return

                if model_instance.state == ModelInstanceStateEnum.INITIALIZING:
                    await ensure_instance_model_file(
                        session, model_instance, self._config
                    )

                await model.refresh(session)

                if (
                    event.type == EventType.UPDATED
                    and model_instance.state == ModelInstanceStateEnum.RUNNING
                ):
                    worker = await Worker.one_by_id(session, model_instance.worker_id)
                    if not worker:
                        logger.error(
                            f"Failed to find worker {model_instance.worker_id} for model instance {model_instance.name}"
                        )
                        return

                    # fetch meta from running instance, if it's different from the model meta update it
                    meta = await self.get_meta_from_running_instance(
                        model_instance, worker
                    )
                    if meta and meta != model.meta:
                        model.meta = meta

                await sync_ready_replicas(session, model)

        except Exception as e:
            logger.error(
                f"Failed to reconcile model instance {model_instance_name}: {e}"
            )

    async def get_meta_from_running_instance(
        self, mi: ModelInstance, w: Worker
    ) -> Dict[str, Any]:
        """
        Get the meta information from the running instance.
        """
        if mi.state != ModelInstanceStateEnum.RUNNING:
            return {}

        async with httpx.AsyncClient() as client:
            try:
                url = f"http://{w.ip}:{w.port}/proxy/v1/models"
                headers = {
                    "X-Target-Port": str(mi.port),
                    "Authorization": f"Bearer {self._config.token}",
                }
                response = await client.get(
                    url=url,
                    headers=headers,
                )
                response.raise_for_status()

                models = response.json()
                if "data" not in models or not models["data"]:
                    return {}

                first_model = models["data"][0]
                meta_info = first_model.get("meta", {})

                # Optional keys from different backends
                optional_keys = [
                    "voices",
                    "max_model_len",
                ]
                for key in optional_keys:
                    if key in first_model:
                        meta_info[key] = first_model[key]

                return meta_info
            except Exception as e:
                logger.error(f"Failed to get meta from running instance {mi.name}: {e}")
                return {}


async def set_default_worker_selector(session: AsyncSession, model: Model):
    if model.deleted_at is not None:
        return

    model = await Model.one_by_id(session, model.id)
    if (
        not model.worker_selector
        and not model.gpu_selector
        and get_backend(model) in (BackendEnum.VLLM, BackendEnum.VLLM_OMNI)
    ):
        # vLLM and vLLM-Omni models are only supported on Linux.
        model.worker_selector = {"os": "linux"}
        await ModelService(session).update(model)


async def sync_replicas(
    session: AsyncSession,
    model: Model,
    cfg: Config,
    placement_override: ModelPlacementOverride = None,
    scale_in_instance_ids: List[int] = None,
):
    """
    同步模型副本数。
    """

    lock = replica_sync_locks.setdefault(model.id, asyncio.Lock())
    async with lock:
        await _sync_replicas_locked(
            session,
            model,
            cfg,
            placement_override=placement_override,
            scale_in_instance_ids=scale_in_instance_ids,
        )


async def _sync_replicas_locked(
    session: AsyncSession,
    model: Model,
    cfg: Config,
    placement_override: ModelPlacementOverride = None,
    scale_in_instance_ids: List[int] = None,
):
    """
    已获取模型级锁后的副本同步逻辑。
    """

    if model.deleted_at is not None:
        return

    instances = await ModelInstance.all_by_field(session, "model_id", model.id)
    if len(instances) < model.replicas:
        # placement_override is request-scoped and applies only to instances
        # created in this sync. Existing replicas keep their current placement.
        replica_groups = (
            placement_override.groups_for_new_replicas() if placement_override else []
        )
        for index in range(model.replicas - len(instances)):
            name_prefix = ''.join(
                random.choices(string.ascii_letters + string.digits, k=5)
            )
            instance_placement_override = None
            if index < len(replica_groups):
                replica_group = replica_groups[index]
                if replica_group.gpu_selector and replica_group.gpu_selector.gpu_ids:
                    instance_placement_override = ModelInstancePlacementOverride(
                        gpu_selector=replica_group.gpu_selector
                    )

            instance = ModelInstanceInternalCreate(
                name=f"{model.name}-{name_prefix}",
                model_id=model.id,
                model_name=model.name,
                source=model.source,
                huggingface_repo_id=model.huggingface_repo_id,
                huggingface_filename=model.huggingface_filename,
                ollama_library_model_name=model.ollama_library_model_name,
                model_scope_model_id=model.model_scope_model_id,
                model_scope_file_path=model.model_scope_file_path,
                local_path=model.local_path,
                state=ModelInstanceStateEnum.PENDING,
                placement_override=instance_placement_override,
            )

            await ModelInstanceService(session).create(instance)
            logger.debug(f"Created model instance for model {model.name}")

    elif len(instances) > model.replicas:
        scale_down_count = len(instances) - model.replicas
        if scale_down_count > 0:
            if scale_in_instance_ids:
                deleting_instances = specified_scale_down_instances(
                    instances, model, scale_in_instance_ids, scale_down_count
                )
            else:
                candidates = await find_scale_down_candidates(instances, model)
                deleting_instances = [
                    candidate.model_instance
                    for candidate in candidates[:scale_down_count]
                ]
            for instance in deleting_instances:
                current_instances = await ModelInstance.all_by_field(
                    session, "model_id", model.id
                )
                if len(current_instances) <= model.replicas:
                    break
                current_instance_ids = {current.id for current in current_instances}
                if instance.id not in current_instance_ids:
                    continue
                await ModelInstanceService(session).delete(instance)
                logger.debug(f"Deleted model instance {instance.name}")


def specified_scale_down_instances(
    instances: List[ModelInstance],
    model: Model,
    scale_in_instance_ids: List[int],
    scale_down_count: int,
) -> List[ModelInstance]:
    if len(scale_in_instance_ids) != scale_down_count:
        raise ValueError(
            "scale_in_instance_ids count must match scale down replica count"
        )
    seen_ids = set()
    instance_map = {}
    for instance in instances:
        if instance.model_id == model.id:
            instance_map[instance.id] = instance
    deleting_instances = []
    for instance_id in scale_in_instance_ids:
        if instance_id in seen_ids:
            raise ValueError("scale_in_instance_ids must not contain duplicates")
        seen_ids.add(instance_id)
        instance = instance_map.get(instance_id)
        if not instance:
            raise ValueError(
                f"scale_in_instance_ids contains instance {instance_id} "
                f"that does not belong to model {model.id}"
            )
        deleting_instances.append(instance)
    return deleting_instances


async def ensure_instance_model_file(
    session: AsyncSession, instance: ModelInstance, config: Config = None
):
    """
    Synchronize the model file of the model instance.
    """
    if instance.worker_id is None:
        # Not scheduled yet
        return

    existing_model_files = await get_model_files_for_instance(session, instance)
    if len(existing_model_files) > 0:
        instance = await ModelInstance.one_by_id(session, instance.id)
        await ensure_model_instance_file_links(session, instance, existing_model_files)
        await sync_instance_files_state(session, instance, existing_model_files)
        return

    model_files = await get_or_create_model_files_for_instance(
        session, instance, config
    )
    for model_file in model_files:
        if model_file.state == ModelFileStateEnum.ERROR:
            # Retry the download
            model_file.state = ModelFileStateEnum.DOWNLOADING
            model_file.download_progress = 0
            model_file.state_message = ""
            await model_file.update(session)

        logger.info(
            f"Retrying download for model file {model_file.readable_source} for model instance {instance.name}"
        )

    instance = await ModelInstance.one_by_id(session, instance.id)
    await ensure_model_instance_file_links(session, instance, model_files)
    await sync_instance_files_state(session, instance, model_files)
    for model_file in model_files:
        logger.debug(
            f"Associated model file {model_file.readable_source}(id: {model_file.id}) with model instance {instance.name}"
        )


async def ensure_model_instance_file_links(
    session: AsyncSession, instance: ModelInstance, model_files: List[ModelFile]
):
    if not instance or instance.id is None or not model_files:
        return

    model_file_ids = [model_file.id for model_file in model_files if model_file.id]
    if not model_file_ids:
        return

    statement = select(ModelInstanceModelFileLink).where(
        ModelInstanceModelFileLink.model_instance_id == instance.id,
        ModelInstanceModelFileLink.model_file_id.in_(model_file_ids),
    )
    result = await session.exec(statement)
    existing_model_file_ids = {link.model_file_id for link in result.all()}

    for model_file_id in model_file_ids:
        if model_file_id in existing_model_file_ids:
            continue
        session.add(
            ModelInstanceModelFileLink(
                model_instance_id=instance.id,
                model_file_id=model_file_id,
            )
        )

    await session.flush()


async def get_or_create_model_files_for_instance(
    session: AsyncSession, instance: ModelInstance, config: Config = None
) -> List[ModelFile]:
    """
    Get or create model files for the given model instance.
    """

    model_files = await get_model_files_for_instance(session, instance)
    worker_ids = _get_worker_ids_for_file_download(instance)

    # Return early if all model files are already created for the workers
    if len(model_files) == len(worker_ids):
        return model_files

    # Get the worker IDs that are missing model files.
    missing_worker_ids = set(worker_ids) - {
        model_file.worker_id for model_file in model_files
    }
    if not missing_worker_ids:
        return model_files

    # Create model files for the missing worker IDs.
    for worker_id in missing_worker_ids:
        model_file = ModelFile(
            source=instance.source,
            huggingface_repo_id=instance.huggingface_repo_id,
            huggingface_filename=instance.huggingface_filename,
            ollama_library_model_name=instance.ollama_library_model_name,
            model_scope_model_id=instance.model_scope_model_id,
            model_scope_file_path=instance.model_scope_file_path,
            local_path=instance.local_path,
            state=ModelFileStateEnum.DOWNLOADING,
            worker_id=worker_id,
            source_index=instance.model_source_index,
        )
        await create_model_file_with_download_execution(session, model_file, config)
        logger.info(
            f"Created model file for model instance {instance.name} and worker {worker_id}"
        )

    # After creating the model files, fetch them again to return the complete list.
    return await get_model_files_for_instance(session, instance)


async def get_model_files_for_instance(
    session: AsyncSession, instance: ModelInstance
) -> List[ModelFile]:
    worker_ids = _get_worker_ids_for_file_download(instance)

    model_files = await ModelFileService(session).get_by_source_index(
        instance.model_source_index
    )
    model_files = [
        model_file
        for model_file in model_files
        if model_file.worker_id in worker_ids and model_file.source == instance.source
    ]

    if instance.source == SourceEnum.LOCAL_PATH and instance.local_path:
        # If the source is local path, get the model files with the same local path.
        local_path_model_files = await ModelFileService(session).get_by_resolved_path(
            instance.local_path
        )
        local_path_model_files = [
            model_file
            for model_file in local_path_model_files
            if model_file.worker_id in worker_ids
        ]
        existing_worker_ids = {mf.worker_id for mf in model_files}
        additional_files = [
            model_file
            for model_file in local_path_model_files
            if model_file.worker_id not in existing_worker_ids
        ]
        model_files.extend(additional_files)

    return model_files


async def find_scale_down_candidates(
    instances: List[ModelInstance], model: Model
) -> List[ModelInstanceScore]:
    try:
        placement_scorer = PlacementScorer(model, scale_type=ScaleTypeEnum.SCALE_DOWN)
        placement_candidates = await placement_scorer.score_instances(instances)

        offload_layer_scorer = OffloadLayerScorer(model)
        offload_candidates = await offload_layer_scorer.score_instances(instances)

        status_scorer = StatusScorer(model)
        status_candidates = await status_scorer.score_instances(instances)

        offload_cand_map = {cand.model_instance.id: cand for cand in offload_candidates}
        placement_cand_map = {
            cand.model_instance.id: cand for cand in placement_candidates
        }

        for cand in status_candidates:
            score = cand.score * 100
            offload_candidate = offload_cand_map.get(cand.model_instance.id)
            score += offload_candidate.score * 10 if offload_candidate else 0

            placement_candidate = placement_cand_map.get(cand.model_instance.id)
            score += placement_candidate.score if placement_candidate else 0
            cand.score = score / 111

        final_candidates = sorted(
            status_candidates, key=lambda x: x.score, reverse=False
        )
        return final_candidates
    except Exception as e:
        state_message = (
            f"Failed to find scale down candidates for model {model.name}: {e}"
        )
        logger.error(state_message)
        return []


async def sync_ready_replicas(session: AsyncSession, model: Model):
    """
    Synchronize the ready replicas.
    """

    if model.deleted_at is not None:
        return

    instances = await ModelInstance.all_by_field(session, "model_id", model.id)

    ready_replicas: int = 0
    for _, instance in enumerate(instances):
        if instance.state == ModelInstanceStateEnum.RUNNING:
            ready_replicas += 1

    if model.ready_replicas != ready_replicas:
        model.ready_replicas = ready_replicas
        await ModelService(session).update(model)


class WorkerController:
    def __init__(self):
        self._engine = get_engine()
        pass

    async def start(self):
        """
        Start the controller.
        """

        async for event in Worker.subscribe(self._engine):
            if event.type in (EventType.UPDATED, EventType.DELETED):
                try:
                    await self._reconcile(event)
                except Exception as e:
                    logger.error(f"Failed to reconcile worker: {e}")

    async def _reconcile(self, event):
        """
        Delete instances base on the worker state and event type.
        """
        event_worker: Worker = event.data
        if not event_worker:
            return

        worker_id = event_model_id(event_worker)
        worker_name = safe_event_attr(event_worker, "name", None)
        worker_state = safe_event_attr(event_worker, "state", None)

        async with AsyncSession(self._engine) as session:
            if event.type != EventType.DELETED and worker_id is not None:
                current_worker = await Worker.one_by_id(session, worker_id)
                if current_worker:
                    worker_name = current_worker.name
                    worker_state = current_worker.state

            if not worker_name or worker_state is None:
                return

            instances = await ModelInstance.all_by_field(
                session, "worker_name", worker_name
            )
            if not instances:
                return

            instance_names = []
            if worker_state == WorkerStateEnum.UNREACHABLE:
                await self.update_instance_states(
                    session,
                    instances,
                    ModelInstanceStateEnum.RUNNING,
                    ModelInstanceStateEnum.UNREACHABLE,
                    "Worker is unreachable from the server",
                    "worker is unreachable from the server",
                )
                return

            if (
                worker_state == WorkerStateEnum.NOT_READY
                or event.type == EventType.DELETED
            ):
                instance_names = [instance.name for instance in instances]
                instance_ids = [event_model_id(instance) for instance in instances]
                for instance_id in instance_ids:
                    if instance_id is None:
                        continue
                    instance = await ModelInstance.one_by_id(session, instance_id)
                    if not instance:
                        continue
                    await ModelInstanceService(session).delete(instance)

                if instance_names:
                    state = (
                        worker_state
                        if worker_state == WorkerStateEnum.NOT_READY
                        else "deleted"
                    )
                    logger.debug(
                        f"Delete instance {', '.join(instance_names)} "
                        f"since worker {worker_name} is {state}"
                    )
                if event.type == EventType.DELETED:
                    return

            if worker_state == WorkerStateEnum.READY:
                await self.update_instance_states(
                    session,
                    instances,
                    ModelInstanceStateEnum.UNREACHABLE,
                    ModelInstanceStateEnum.RUNNING,
                    "",
                    "worker is ready",
                )
                return

    async def update_instance_states(
        self,
        session,
        instances,
        old_state,
        new_state,
        new_state_message,
        log_update_reason,
    ):
        targets = [
            (event_model_id(instance), instance.name)
            for instance in instances
            if instance.state == old_state
        ]
        instance_names = []
        for instance_id, instance_name in targets:
            if instance_id is None:
                continue
            instance = await ModelInstance.one_by_id(session, instance_id)
            if not instance or instance.state != old_state:
                continue
            instance.state = new_state
            instance.state_message = new_state_message
            await ModelInstanceService(session).update(instance)
            instance_names.append(instance_name)
        if instance_names:
            logger.debug(
                f"Marked instance {', '.join(instance_names)} {new_state} "
                f"since {log_update_reason}"
            )


class ModelFileController:
    """
    Model file controller syncs the model file download status to related model instances.
    """

    def __init__(self):
        self._engine = get_engine()

    async def start(self):
        """
        Start the controller.
        """

        async for event in ModelFile.subscribe(self._engine):
            if event.type == EventType.CREATED or event.type == EventType.UPDATED:
                await self._reconcile(event)

    async def _reconcile(self, event: Event):
        """
        Reconcile the model file.
        """

        file: ModelFile = event.data
        try:
            async with AsyncSession(self._engine, expire_on_commit=False) as session:
                file = await ModelFile.one_by_id(session, file.id)
                if not file:
                    # In case the file is deleted
                    return

                instance_ids = await get_model_instance_ids_for_model_file(
                    session, file.id
                )

            for instance_id in instance_ids:
                async with AsyncSession(
                    self._engine, expire_on_commit=False
                ) as session:
                    current_file = await ModelFile.one_by_id(session, file.id)
                    instance = await ModelInstance.one_by_id(session, instance_id)
                    if not current_file or not instance:
                        continue
                    await sync_instance_files_state(session, instance, [current_file])
        except Exception as e:
            logger.error(f"Failed to reconcile model file {file.id}: {e}")


async def get_model_instance_ids_for_model_file(
    session: AsyncSession, model_file_id: int
) -> List[int]:
    statement = select(ModelInstanceModelFileLink).where(
        ModelInstanceModelFileLink.model_file_id == model_file_id
    )
    result = await session.exec(statement)
    return [
        link.model_instance_id
        for link in result.all()
        if link.model_instance_id is not None
    ]


async def sync_instance_files_state(
    session: AsyncSession, instance: ModelInstance, files: List[ModelFile]
):
    for file in files:
        if file.worker_id == instance.worker_id:
            await sync_main_model_file_state(session, file, instance)
        else:
            await sync_distributed_model_file_state(session, file, instance)


async def sync_main_model_file_state(
    session: AsyncSession, file: ModelFile, instance: ModelInstance
):
    """
    Sync the model file state to the related model instance.
    """

    if instance.state == ModelInstanceStateEnum.ERROR:
        return

    logger.trace(
        f"Syncing model file {file.id} with model instance {instance.id}, file state: {file.state}, "
        f"progress: {file.download_progress}, message: {file.state_message}, instance state: {instance.state}"
    )

    need_update = False
    if (
        file.state == ModelFileStateEnum.DOWNLOADING
        and instance.state == ModelInstanceStateEnum.INITIALIZING
    ):
        # Download started
        instance.state = ModelInstanceStateEnum.DOWNLOADING
        instance.download_progress = file.download_progress or 0
        instance.state_message = ""
        need_update = True
    elif (
        file.state == ModelFileStateEnum.DOWNLOADING
        and instance.state == ModelInstanceStateEnum.DOWNLOADING
        and file.download_progress != instance.download_progress
    ):
        # Update the download progress
        instance.download_progress = file.download_progress
        need_update = True

    elif file.state == ModelFileStateEnum.READY and (
        instance.state == ModelInstanceStateEnum.DOWNLOADING
        or instance.state == ModelInstanceStateEnum.INITIALIZING
    ):
        # Download completed
        instance.download_progress = 100
        instance.resolved_path = file.resolved_paths[0]
        if model_instance_download_completed(instance):
            # All files are downloaded
            instance.state = ModelInstanceStateEnum.STARTING
            instance.state_message = ""
        need_update = True
    elif file.state == ModelFileStateEnum.ERROR:
        # Download failed
        instance.state = ModelInstanceStateEnum.ERROR
        instance.state_message = file.state_message
        instance.download_progress = file.download_progress
        need_update = True

    if need_update:
        await ModelInstanceService(session).update(instance)


async def sync_distributed_model_file_state(  # noqa: C901
    session: AsyncSession, file: ModelFile, instance: ModelInstance
):
    """
    Sync the model file state to the related model instance.
    """

    if instance.state == ModelInstanceStateEnum.ERROR:
        return

    if (
        not instance.distributed_servers
        or not instance.distributed_servers.download_model_files
    ):
        return

    logger.trace(
        f"Syncing distributed model file {file.id} with model instance {instance.name}, file state: {file.state}, "
        f"progress: {file.download_progress}, message: {file.state_message}, instance state: {instance.state}"
    )

    need_update = False

    for item in instance.distributed_servers.subordinate_workers or []:
        if item.worker_id == file.worker_id:
            if (
                file.state == ModelFileStateEnum.DOWNLOADING
                and file.download_progress != item.download_progress
            ):
                item.download_progress = file.download_progress
                need_update = True
            elif (
                file.state == ModelFileStateEnum.READY and item.download_progress != 100
            ):
                item.download_progress = 100
                if model_instance_download_completed(instance):
                    # All files are downloaded
                    instance.state = ModelInstanceStateEnum.STARTING
                    instance.state_message = ""
                need_update = True
            elif file.state == ModelFileStateEnum.ERROR:
                item.download_progress = file.download_progress
                instance.state = ModelInstanceStateEnum.ERROR
                instance.state_message = file.state_message
                need_update = True

    if need_update:
        flag_modified(instance, "distributed_servers")
        await ModelInstanceService(session).update(instance)


def model_instance_download_completed(instance: ModelInstance):
    if instance.download_progress != 100:
        return False

    if (
        instance.distributed_servers
        and instance.distributed_servers.download_model_files
    ):
        for subworker in instance.distributed_servers.subordinate_workers or []:
            if subworker.download_progress != 100:
                return False

    return True


def _get_worker_ids_for_file_download(
    instance: ModelInstance,
) -> List[str]:
    """
    Get the all worker IDs of the model instance that are
    responsible for downloading the model files,
    including the main worker and distributed workers.
    """

    worker_ids = [instance.worker_id] if instance.worker_id else []

    if (
        instance.distributed_servers
        and instance.distributed_servers.download_model_files
    ):
        worker_ids += [
            item.worker_id
            for item in instance.distributed_servers.subordinate_workers or []
            if item.worker_id
        ]

    return worker_ids
