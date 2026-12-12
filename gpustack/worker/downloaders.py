import platform
import time
import logging
import os
import re
import fnmatch
import shutil
from concurrent.futures import ThreadPoolExecutor
from gpustack.worker.download_lock import download_file_lock
from minio.error import S3Error
import requests
from urllib3.exceptions import HTTPError as Urllib3HTTPError
from typing import List, Optional, Tuple, Union
from pathlib import Path
from tqdm import tqdm
from tqdm.contrib.concurrent import thread_map

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from modelscope.hub.api import HubApi
from modelscope_hub.api import HubApi as ModelScopeHubApi
from modelscope_hub.errors import NotExistError as ModelScopeHubNotExistError
from modelscope.hub.snapshot_download import (
    snapshot_download as modelscope_snapshot_download,
)
from modelscope.hub.errors import NotExistError as ModelScopeNotExistError
from modelscope.hub.file_download import model_file_download
from modelscope.hub.utils.utils import model_id_to_group_owner_name
import base64
import random
import string
import hashlib
from cryptography.hazmat.primitives.asymmetric import ed25519
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.backends import default_backend

from gpustack.schemas.models import Model, ModelSource, SourceEnum, get_mmproj_filename
from gpustack.utils import file
from gpustack.utils.hub import (
    match_hugging_face_files,
    match_repo_file_path,
    match_model_scope_file_paths,
    prefer_same_parent_paths,
    FileEntry,
)
from gpustack.worker.downloader_s3 import S3Downloader
from gpustack.config.config import Config
from gpustack.worker.model_preheat.identity import (
    ModelPreheatIdentity,
    ModelPreheatIdentityError,
    decode_path,
    ollama_model_filename,
)
from gpustack.worker.model_preheat.ollama_artifact import install_ollama_artifact
from gpustack.worker.model_preheat.s3_client import (
    ModelPreheatCanceled,
    ModelPreheatS3Client,
    ModelPreheatS3Conflict,
    ModelPreheatS3ManifestError,
)
from gpustack.server.model_preheat_revision import (
    is_modelscope_commit_revision,
    is_modelscope_git_metadata_path,
    is_modelscope_filelist_revision,
    modelscope_file_selected,
    modelscope_filelist_revision,
    modelscope_patterns_select_git_metadata,
    modelscope_upstream_revision,
)

logger = logging.getLogger(__name__)
S3_PROFILE_CENTER = "center"
S3_PROFILE_LOCAL = "local"
_s3_downloaders = {}


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    try:
        return max(int(os.getenv(name, str(default))), minimum)
    except ValueError:
        logger.warning("Invalid integer value for %s, using default %s", name, default)
        return default


def _safe_path_part(value: str) -> bool:
    return (
        bool(value)
        and value not in {".", ".."}
        and "/" not in value
        and "\\" not in value
        and not any(ord(char) < 32 or ord(char) == 127 for char in value)
    )


def _validate_model_id(model_id: str) -> tuple[str, str]:
    parts = model_id.split("/")
    if len(parts) != 2 or any(not _safe_path_part(part) for part in parts):
        raise ValueError("invalid_model_id")
    return parts[0], parts[1]


def _model_object_prefix(root_prefix: str, model_id: str) -> str:
    organization, model_name = _validate_model_id(model_id)
    root = root_prefix.strip("/")
    path = f"{organization}/{model_name}/"
    return f"{root}/{path}" if root else path


def init_s3_client(cfg: Config):
    return get_s3_downloader(cfg, S3_PROFILE_CENTER)


def is_s3_profile_configured(cfg: Config, profile: str) -> bool:
    if not cfg:
        return False
    if profile == S3_PROFILE_CENTER:
        return bool(cfg.worker_center_s3_host)
    if profile == S3_PROFILE_LOCAL:
        return bool(cfg.worker_local_s3_host)
    return False


def get_s3_downloader(cfg: Config, profile: str) -> S3Downloader:
    if not is_s3_profile_configured(cfg, profile):
        raise ValueError(f"{profile} S3 is not configured")

    key = (id(cfg), profile)
    if key in _s3_downloaders:
        return _s3_downloaders[key]

    if profile == S3_PROFILE_CENTER:
        downloader = S3Downloader(
            host=cfg.worker_center_s3_host,
            access_key=cfg.worker_center_s3_access_key,
            secret_key=cfg.worker_center_s3_secret_key,
            ssl=bool(cfg.worker_center_s3_ssl),
            use_virtual_hosted_style=bool(
                cfg.worker_center_s3_use_virtual_hosted_style
            ),
            cache_dir=os.path.join(cfg.cache_dir, "beagle"),
            region=cfg.worker_center_s3_region,
        )
    elif profile == S3_PROFILE_LOCAL:
        downloader = S3Downloader(
            host=cfg.worker_local_s3_host,
            access_key=cfg.worker_local_s3_access_key,
            secret_key=cfg.worker_local_s3_secret_key,
            ssl=cfg.worker_local_s3_ssl,
            use_virtual_hosted_style=cfg.worker_local_s3_use_virtual_hosted_style,
            cache_dir=os.path.join(cfg.cache_dir, "model_scope"),
            region=cfg.worker_local_s3_region,
        )
    else:
        raise ValueError(f"Unsupported S3 profile: {profile}")

    _s3_downloaders[key] = downloader
    return downloader


def download_model(
    model: ModelSource,
    local_dir: Optional[str] = None,
    cache_dir: Optional[str] = None,
    ollama_library_base_url: Optional[str] = None,
    huggingface_token: Optional[str] = None,
    cfg: Config = None,
    execution=None,
) -> List[str]:
    if execution is not None and execution.source in {
        "huggingface",
        "modelscope",
        "ollama_library",
    }:
        return download_model_with_execution(
            model,
            execution,
            local_dir=local_dir,
            cache_dir=cache_dir,
            huggingface_token=huggingface_token,
            ollama_library_base_url=ollama_library_base_url,
            cfg=cfg,
        )
    if model.source == SourceEnum.HUGGING_FACE:
        return HfDownloader.download(
            repo_id=model.huggingface_repo_id,
            filename=model.huggingface_filename,
            extra_filename=get_mmproj_filename(model),
            token=huggingface_token,
            local_dir=local_dir,
            cache_dir=os.path.join(cache_dir, "huggingface"),
        )
    elif model.source == SourceEnum.OLLAMA_LIBRARY:
        ollama_downloader = OllamaLibraryDownloader(
            registry_url=ollama_library_base_url
        )
        return ollama_downloader.download(
            model_name=model.ollama_library_model_name,
            local_dir=local_dir,
            cache_dir=os.path.join(cache_dir, "ollama"),
        )
    elif model.source == SourceEnum.MODEL_SCOPE:
        return ModelScopeDownloader.download(
            model_id=model.model_scope_model_id,
            file_path=model.model_scope_file_path,
            extra_file_path=get_mmproj_filename(model),
            local_dir=local_dir,
            cache_dir=os.path.join(cache_dir, "model_scope"),
            cfg=cfg,
        )
    elif model.source == SourceEnum.LOCAL_PATH:
        if model.local_path and model.local_path.startswith('s3://'):
            center_downloader = get_s3_downloader(cfg, S3_PROFILE_CENTER)
            return file.get_sharded_file_paths(
                center_downloader.download(model.local_path)
            )
        else:
            return file.get_sharded_file_paths(model.local_path)


def download_model_with_execution(
    model: ModelSource,
    execution,
    *,
    local_dir: Optional[str],
    cache_dir: str,
    huggingface_token: Optional[str],
    ollama_library_base_url: Optional[str],
    cfg: Config,
) -> List[str]:
    """严格执行领取时固定的 S3 命中或公共源回源决策。"""
    if execution.artifact_id:
        if execution.profile is None or not execution.manifest_path:
            raise ValueError("s3_execution_profile_missing")
        try:
            return _download_execution_artifact(execution, local_dir, cache_dir)
        except Exception as exc:
            if not (
                execution.source == "ollama_library"
                and execution.source_fallback_enabled
                and _ollama_s3_failure_allows_fallback(exc)
            ):
                raise
            return _download_ollama_from_registry(
                model,
                local_dir=local_dir,
                cache_dir=cache_dir,
                ollama_library_base_url=ollama_library_base_url,
            )
    if not execution.source_fallback_enabled:
        raise ValueError("model_artifact_not_found")

    if execution.source == "huggingface":
        return HfDownloader.download(
            repo_id=model.huggingface_repo_id,
            filename=model.huggingface_filename,
            extra_filename=get_mmproj_filename(model),
            token=huggingface_token,
            local_dir=local_dir,
            cache_dir=os.path.join(cache_dir, "huggingface"),
            revision=execution.resolved_revision,
        )
    if execution.source == "ollama_library":
        return _download_ollama_from_registry(
            model,
            local_dir=local_dir,
            cache_dir=cache_dir,
            ollama_library_base_url=ollama_library_base_url,
        )
    expected_revision = execution.resolved_revision
    upstream_revision = modelscope_upstream_revision(
        expected_revision, execution.requested_revision
    )
    _verify_modelscope_filelist_revision(
        model.model_scope_model_id,
        upstream_revision,
        expected_revision,
        execution.include_patterns,
        execution.exclude_patterns,
    )
    result = ModelScopeDownloader.download(
        model_id=model.model_scope_model_id,
        file_path=model.model_scope_file_path,
        extra_file_path=get_mmproj_filename(model),
        local_dir=local_dir,
        cache_dir=os.path.join(cache_dir, "model_scope"),
        cfg=None,
        revision=upstream_revision,
    )
    _verify_modelscope_filelist_revision(
        model.model_scope_model_id,
        upstream_revision,
        expected_revision,
        execution.include_patterns,
        execution.exclude_patterns,
    )
    return result


def _download_execution_artifact(execution, local_dir, cache_dir) -> List[str]:
    profile = execution.profile
    client = ModelPreheatS3Client.from_minio(
        endpoint=profile.endpoint,
        access_key=profile.access_key,
        secret_key=profile.secret_key,
        secure=bool(profile.tls_enabled),
        tls_verify=bool(profile.tls_verify),
        region=profile.region or None,
        use_virtual_hosted_style=profile.use_virtual_hosted_style,
    )
    manifest = client.read_artifact_manifest_path(
        profile.bucket, execution.manifest_path
    )
    if manifest is None:
        raise ModelPreheatS3ManifestError("s3_manifest_missing")
    if (
        manifest.artifact_id != execution.artifact_id
        or manifest.identity.source != execution.source
        or decode_path(manifest.identity.model_path) != execution.model_id
        or decode_path(manifest.identity.revision_path) != execution.resolved_revision
        or client.artifact_manifest_object(profile.prefix, manifest)
        != execution.manifest_path
    ):
        raise ModelPreheatS3ManifestError("s3_manifest_invalid")

    if execution.source == "ollama_library":
        return _download_ollama_execution_artifact(
            client, manifest, execution, local_dir, cache_dir
        )

    group, name = model_id_to_group_owner_name(execution.model_id)
    source_cache = "huggingface" if execution.source == "huggingface" else "model_scope"
    target_root = Path(local_dir or Path(cache_dir) / source_cache / group / name)
    lock_path = Path(cache_dir) / source_cache / group / f"{name}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with download_file_lock(str(lock_path)):
        downloaded_paths = []
        for manifest_file in manifest.files:
            target = target_root / decode_path(manifest_file.path)
            resolved_target = target.resolve(strict=False)
            resolved_root = target_root.resolve(strict=False)
            if resolved_root not in resolved_target.parents:
                raise ModelPreheatS3ManifestError("s3_manifest_invalid")
            client.download_artifact_file(
                profile.bucket,
                profile.prefix,
                manifest,
                manifest_file,
                target,
            )
            downloaded_paths.append(str(target))
    return [str(target_root)] if not execution.include_patterns else downloaded_paths


_S3_AUTH_ERROR_MARKERS = {
    "accessdenied",
    "auth",
    "credential",
    "forbidden",
    "invalidaccesskey",
    "invalidkey",
    "security",
    "signature",
    "token",
    "unauthorized",
}


def _ollama_s3_failure_allows_fallback(exc: Exception) -> bool:
    if isinstance(exc, (ModelPreheatCanceled, ModelPreheatIdentityError)):
        return False
    if _http_error_status(exc) in {401, 403}:
        return False
    if isinstance(exc, S3Error):
        normalized_code = re.sub(r"[^a-z0-9]", "", (exc.code or "").lower())
        if any(marker in normalized_code for marker in _S3_AUTH_ERROR_MARKERS):
            return False
        return True
    return isinstance(
        exc,
        (
            ModelPreheatS3ManifestError,
            ModelPreheatS3Conflict,
            requests.RequestException,
            Urllib3HTTPError,
            TimeoutError,
        ),
    )


def _http_error_status(exc: Exception) -> int | None:
    response = getattr(exc, "response", None)
    for candidate in (exc, response):
        if candidate is None:
            continue
        status = getattr(candidate, "status_code", None)
        if status is None:
            status = getattr(candidate, "status", None)
        if isinstance(status, int):
            return status
    return None


def _download_ollama_from_registry(
    model,
    *,
    local_dir,
    cache_dir,
    ollama_library_base_url,
) -> List[str]:
    return OllamaLibraryDownloader(registry_url=ollama_library_base_url).download(
        model_name=model.ollama_library_model_name,
        local_dir=local_dir,
        cache_dir=os.path.join(cache_dir, "ollama"),
    )


def _download_ollama_execution_artifact(
    client, manifest, execution, local_dir, cache_dir
) -> List[str]:
    target_root = Path(local_dir or Path(cache_dir) / "ollama")
    target = install_ollama_artifact(
        client,
        manifest,
        bucket=execution.profile.bucket,
        prefix=execution.profile.prefix,
        target_root=target_root,
        model_id=execution.model_id,
    )
    return [str(target)]


def download_resolved_revision_to_staging(
    identity: ModelPreheatIdentity,
    staging_dir: str | os.PathLike[str],
    token: Optional[str] = None,
    *,
    exclude_patterns: Optional[list[str] | tuple[str, ...]] = None,
    cancel_check=None,
    progress_callback=None,
    private_cache_dir: str | os.PathLike[str] | None = None,
) -> str:
    """将固定 revision 下载到预热 staging，不读取 worker-local-S3 配置。"""
    destination = Path(staging_dir)
    destination.mkdir(parents=True, exist_ok=True)
    model_id = decode_path(identity.model_path)
    resolved_revision = decode_path(identity.revision_path)
    revision = resolved_revision
    patterns = [decode_path(pattern) for pattern in identity.file_patterns]
    ignored_patterns = list(exclude_patterns or [])

    if identity.source == "huggingface":
        if cancel_check is None and progress_callback is None:
            snapshot_download(
                repo_id=model_id,
                revision=revision,
                token=token,
                local_dir=str(destination),
                allow_patterns=patterns or None,
                ignore_patterns=ignored_patterns or None,
            )
            shutil.rmtree(destination / ".cache", ignore_errors=True)
            return str(destination)
        tree = HfApi().list_repo_tree(
            model_id,
            recursive=True,
            expand=True,
            revision=revision,
            token=token,
        )
        files = sorted(
            (item.path, int(item.size or 0))
            for item in tree
            if getattr(item, "size", None) is not None
            and _preheat_file_selected(item.path, patterns, ignored_patterns)
        )
        _download_preheat_files(
            files,
            lambda path: hf_hub_download(
                repo_id=model_id,
                filename=path,
                revision=revision,
                token=token,
                local_dir=str(destination),
            ),
            cancel_check,
            progress_callback,
        )
        shutil.rmtree(destination / ".cache", ignore_errors=True)
        return str(destination)
    if identity.source == "modelscope":
        revision = modelscope_upstream_revision(
            revision,
            identity.requested_revision,
        )
        _verify_modelscope_filelist_revision(
            model_id,
            revision,
            resolved_revision,
            patterns,
            ignored_patterns,
        )
        modelscope_ignore_patterns = _modelscope_download_ignore_patterns(
            patterns, ignored_patterns
        )
        if cancel_check is None and progress_callback is None:
            _download_modelscope_snapshot(
                model_id=model_id,
                revision=revision,
                local_dir=str(destination),
                allow_patterns=patterns or None,
                ignore_patterns=modelscope_ignore_patterns or None,
                max_workers=ModelScopeDownloader._max_workers,
            )
            _verify_modelscope_filelist_revision(
                model_id,
                revision,
                resolved_revision,
                patterns,
                ignored_patterns,
            )
            return str(destination)
        file_info = {
            path: item
            for item in ModelScopeHubApi().list_repo_files(
                model_id,
                "model",
                revision=revision,
                recursive=True,
            )
            for path, row_type, size in [_modelscope_preheat_file_info(item)]
            if _modelscope_preheat_download_selected(
                path, row_type, patterns, ignored_patterns
            )
        }
        files = sorted(
            (path, int(_modelscope_preheat_file_info(item)[2] or 0))
            for path, item in file_info.items()
        )
        _download_preheat_files(
            files,
            lambda path: _download_modelscope_preheat_file(
                model_id,
                path,
                revision,
                destination,
                file_info=file_info[path],
            ),
            cancel_check,
            progress_callback,
        )
        _verify_modelscope_filelist_revision(
            model_id,
            revision,
            resolved_revision,
            patterns,
            ignored_patterns,
        )
        return str(destination)
    if identity.source == "ollama_library":
        # Ollama Registry 只产出一个模型 blob；文件名必须与原子安装器契约一致。
        if patterns or ignored_patterns:
            raise ValueError("ollama_patterns_unsupported")
        OllamaLibraryDownloader().download(
            model_name=model_id,
            local_dir=str(destination),
            cache_dir=str(private_cache_dir or destination.parent / ".ollama-auth"),
        )
        return str(destination)
    raise ValueError("unsupported_preheat_source")


def _verify_modelscope_filelist_revision(
    model_id,
    upstream_revision,
    expected,
    include_patterns=(),
    exclude_patterns=(),
):
    if not is_modelscope_filelist_revision(expected):
        return
    current = modelscope_filelist_revision(
        ModelScopeHubApi().list_repo_files(
            model_id,
            "model",
            revision=upstream_revision,
            recursive=True,
        ),
        include_patterns=include_patterns,
        exclude_patterns=exclude_patterns,
    )
    if current != expected:
        raise ValueError("modelscope_revision_changed")


def _modelscope_download_ignore_patterns(patterns, ignored_patterns):
    ignored = list(ignored_patterns or [])
    if modelscope_patterns_select_git_metadata(patterns):
        return ignored
    for name in (".gitattributes", ".gitignore", ".gitmodules"):
        ignored.extend((name, f"**/{name}"))
    return ignored


def _modelscope_preheat_file_info(item):
    if isinstance(item, dict):
        return (
            item.get("path") or item.get("Path"),
            item.get("type") or item.get("Type"),
            item.get("size", item.get("Size", 0)),
        )
    return (
        getattr(item, "path", None),
        getattr(item, "type", None),
        getattr(item, "size", 0),
    )


def _modelscope_preheat_download_selected(path, row_type, patterns, ignored_patterns):
    if row_type == "tree":
        return False
    return modelscope_file_selected(path, patterns, ignored_patterns)


def _preheat_file_selected(path, patterns, ignored_patterns):
    if not path:
        return False
    included = not patterns or any(
        fnmatch.fnmatch(path, pattern) for pattern in patterns
    )
    excluded = any(fnmatch.fnmatch(path, pattern) for pattern in ignored_patterns)
    return included and not excluded


def _download_modelscope_preheat_file(
    model_id, path, revision, destination, *, file_info=None
):
    try:
        if is_modelscope_commit_revision(revision):
            return _download_modelscope_commit_file(
                ModelScopeHubApi(), model_id, path, revision, destination, file_info
            )
        return model_file_download(
            model_id=model_id,
            file_path=path,
            revision=revision,
            local_dir=str(destination),
        )
    except (ModelScopeNotExistError, ModelScopeHubNotExistError):
        if is_modelscope_git_metadata_path(path):
            logger.info("Skip missing ModelScope git metadata file: %s", path)
            return False
        raise


def _download_modelscope_commit_file(
    api, model_id, path, revision, destination, file_info, *, cache_dir=None
):
    digest = (
        file_info.get("Sha256") or file_info.get("blob_id")
        if isinstance(file_info, dict)
        else getattr(file_info, "blob_id", None)
    )
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        digest = None
    return str(
        api.download_file(
            model_id,
            "model",
            path,
            revision=revision,
            local_dir=str(destination),
            cache_dir=cache_dir,
            expected_sha256=digest,
            # 没有 SHA256 时不能直接复用 local_dir 中其他 revision 的同名文件。
            force=digest is None,
        )
    )


def _download_modelscope_snapshot(**kwargs):
    # 旧 SDK 只接受分支或标签名，会在请求前错误拒绝服务端支持的 commit SHA。
    if not is_modelscope_commit_revision(kwargs.get("revision")):
        return modelscope_snapshot_download(**kwargs)
    api = ModelScopeHubApi()
    files = api.list_repo_files(
        kwargs["model_id"], "model", revision=kwargs["revision"], recursive=True
    )
    selected = [
        item
        for item in files
        for path, row_type, _ in [_modelscope_preheat_file_info(item)]
        if _modelscope_preheat_download_selected(
            path,
            row_type,
            kwargs.get("allow_patterns") or (),
            kwargs.get("ignore_patterns") or (),
        )
    ]

    def download_file(item):
        path, _, _ = _modelscope_preheat_file_info(item)
        # download_repo 只记录单文件错误，不能据此将不完整快照报告为成功。
        return _download_modelscope_commit_file(
            api,
            kwargs["model_id"],
            path,
            kwargs["revision"],
            kwargs["local_dir"],
            item,
            cache_dir=kwargs.get("cache_dir"),
        )

    # 只保留 SDK 的字节进度，避免额外的文件计数进度被任务当作已下载字节。
    with ThreadPoolExecutor(
        max_workers=kwargs.get("max_workers") or ModelScopeDownloader._max_workers
    ) as pool:
        list(pool.map(download_file, selected))
    return str(kwargs["local_dir"])


def _download_preheat_files(files, download_file, cancel_check, progress_callback):
    from gpustack.worker.model_preheat.s3_client import ModelPreheatCanceled

    completed = []
    downloaded_size = 0
    total_size = sum(size for _, size in files)
    for path, size in files:
        if cancel_check is not None and cancel_check():
            raise ModelPreheatCanceled("model_preheat_canceled")
        if download_file(path) is False:
            continue
        completed.append(path)
        downloaded_size += size
        if progress_callback is not None:
            progress_callback(tuple(completed), downloaded_size, total_size)


def preheat_model_target_dir(
    cache_dir: str | os.PathLike[str], identity: ModelPreheatIdentity
) -> Path:
    source_dir = {
        "huggingface": "huggingface",
        "modelscope": "model_scope",
        "ollama_library": "ollama",
    }.get(identity.source)
    if source_dir is None:
        raise ValueError("unsupported_preheat_source")
    if identity.source == "ollama_library":
        return Path(cache_dir) / source_dir
    group_or_owner, name = model_id_to_group_owner_name(
        decode_path(identity.model_path)
    )
    return Path(cache_dir) / source_dir / group_or_owner / name


def get_model_file_info(
    model: Model,
    huggingface_token: Optional[str] = None,
    cache_dir: Optional[str] = None,
    ollama_library_base_url: Optional[str] = None,
    cfg: Config = None,
    revision: Optional[str] = None,
) -> List[FileEntry]:
    if model.source == SourceEnum.HUGGING_FACE:
        return HfDownloader.get_model_file_info(
            model=model,
            token=huggingface_token,
            revision=revision,
        )
    elif model.source == SourceEnum.MODEL_SCOPE:
        return ModelScopeDownloader.get_model_file_info(
            model=model,
            cfg=cfg,
            revision=revision,
        )
    elif model.source == SourceEnum.OLLAMA_LIBRARY:
        ollama_downloader = OllamaLibraryDownloader(
            registry_url=ollama_library_base_url
        )
        return ollama_downloader.get_model_file_info(
            model_name=model.ollama_library_model_name,
            cache_dir=os.path.join(cache_dir, "ollama"),
        )
    elif model.source == SourceEnum.LOCAL_PATH:
        if model.local_path and model.local_path.startswith('s3://'):
            center_downloader = get_s3_downloader(cfg, S3_PROFILE_CENTER)
            return center_downloader.get_model_file_size(
                model_instance=model,
            )
        sharded_or_original_file_paths = file.get_sharded_file_paths(model.local_path)
        file_list = [
            FileEntry(f, file.getsize(f)) for f in sharded_or_original_file_paths
        ]
        return file_list

    raise ValueError(f"Unsupported model source: {model.source}")


class HfDownloader:
    # _registry_url = "https://huggingface.co"
    _registry_url = "https://hf-mirror.com"

    @classmethod
    def get_model_file_info(
        cls, model: Model, token: Optional[str], revision: Optional[str] = None
    ) -> List[FileEntry]:

        api = HfApi(token=token)
        repo_info = api.repo_info(
            model.huggingface_repo_id,
            revision=revision,
            files_metadata=True,
        )
        file_list = [FileEntry(f.rfilename, f.size) for f in repo_info.siblings]
        return file_list

    @classmethod
    def download(
        cls,
        repo_id: str,
        filename: Optional[str],
        extra_filename: Optional[str],
        token: Optional[str] = None,
        local_dir: Optional[Union[str, os.PathLike[str]]] = None,
        cache_dir: Optional[Union[str, os.PathLike[str]]] = None,
        max_workers: int = 8,
        revision: Optional[str] = None,
    ) -> List[str]:
        """Download a model from the Hugging Face Hub.

        Args:
            repo_id:
                The model repo id.
            filename:
                A filename or glob pattern to match the model file in the repo.
            token:
                The Hugging Face API token.
            local_dir:
                The local directory to save the model to.
            local_dir_use_symlinks:
                Whether to use symlinks when downloading the model.
            max_workers (`int`, *optional*):
                Number of concurrent threads to download files (1 thread = 1 file download).
                Defaults to 8.

        Returns:
            The paths to the downloaded model files.
        """

        group_or_owner, name = model_id_to_group_owner_name(repo_id)
        lock_filename = os.path.join(cache_dir, group_or_owner, f"{name}.lock")

        if local_dir is None:
            local_dir = os.path.join(cache_dir, group_or_owner, name)

        logger.info(f"Retrieving file lock: {lock_filename}")
        with download_file_lock(lock_filename):
            if filename:
                return cls.download_file(
                    repo_id=repo_id,
                    filename=filename,
                    token=token,
                    local_dir=local_dir,
                    extra_filename=extra_filename,
                    revision=revision,
                )

            snapshot_download(
                repo_id=repo_id,
                token=token,
                local_dir=local_dir,
                revision=revision,
            )
            return [local_dir]

    @classmethod
    def download_file(
        cls,
        repo_id: str,
        filename: Optional[str],
        token: Optional[str] = None,
        local_dir: Optional[Union[str, os.PathLike[str]]] = None,
        max_workers: int = 8,
        extra_filename: Optional[str] = None,
        revision: Optional[str] = None,
    ) -> List[str]:
        """Download a model from the Hugging Face Hub.
        Args:
            repo_id: The model repo id.
            filename: A filename or glob pattern to match the model file in the repo.
            token: The Hugging Face API token.
            local_dir: The local directory to save the model to.
            local_dir_use_symlinks: Whether to use symlinks when downloading the model.
        Returns:
            The path to the downloaded model.
        """

        if revision:
            repo_files = HfApi(token=token).list_repo_files(
                repo_id=repo_id, revision=revision
            )
            matching_files = [
                path
                for path in repo_files
                if fnmatch.fnmatch(path, filename)
                or (extra_filename and fnmatch.fnmatch(path, extra_filename))
            ]
        else:
            matching_files = match_hugging_face_files(
                repo_id, filename, extra_filename, token
            )

        if len(matching_files) == 0:
            raise ValueError(f"No file found in {repo_id} that match {filename}")

        logger.info(f"Downloading model {repo_id}/{filename}")

        subfolder = (
            None
            if (subfolder := str(Path(matching_files[0]).parent)) == "."
            else subfolder
        )

        unfolder_matching_files = [Path(file).name for file in matching_files]
        downloaded_files = []

        def _inner_hf_hub_download(repo_file: str):
            downloaded_file = hf_hub_download(
                repo_id=repo_id,
                filename=repo_file,
                token=token,
                subfolder=subfolder,
                local_dir=local_dir,
                revision=revision,
            )
            downloaded_files.append(downloaded_file)

        thread_map(
            _inner_hf_hub_download,
            unfolder_matching_files,
            desc=f"Fetching {len(unfolder_matching_files)} files",
            max_workers=max_workers,
        )

        logger.info(f"Downloaded model {repo_id}/{filename}")
        return sorted(downloaded_files)

    def __call__(self):
        return self.download()


_header_user_agent = "User-Agent"
_header_authorization = "Authorization"
_header_accept = "Accept"
_header_www_authenticate = "WWW-Authenticate"


class OllamaLibraryDownloader:
    _default_cache_dir = "/var/lib/gpustack/cache/ollama"
    _user_agent = f"ollama/0.3.3 ({platform.machine()} {platform.system()}) Go/1.22.0"

    def __init__(
        self,
        registry_url: Optional[str] = "https://registry.ollama.ai",
    ):
        self._registry_url = registry_url

    def download_blob(
        self, url: str, registry_token: str, filename: str, _nb_retries: int = 5
    ):
        temp_filename = filename + ".part"

        headers = {
            _header_user_agent: self._user_agent,
            _header_authorization: registry_token,
        }

        if os.path.exists(temp_filename):
            existing_file_size = os.path.getsize(temp_filename)
            headers["Range"] = f"bytes={existing_file_size}-"
        else:
            existing_file_size = 0

        response = requests.get(url, headers=headers, stream=True)
        total_size = int(response.headers.get("content-length", 0)) + existing_file_size

        mode = "ab" if existing_file_size > 0 else "wb"
        chunk_size = 10 * 1024 * 1024  # 10MB
        with (
            open(temp_filename, mode) as file,
            tqdm(
                total=total_size,
                initial=existing_file_size,
                unit='B',
                unit_scale=True,
                unit_divisor=1024,
                desc=os.path.basename(filename),
            ) as bar,
        ):
            try:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if chunk:
                        file.write(chunk)
                        bar.update(len(chunk))

                        _nb_retries = 5
            except Exception as e:
                if _nb_retries <= 0:
                    logger.warning(
                        "Error while downloading model: %s\nMax retries exceeded.",
                        str(e),
                    )
                    raise
                logger.warning(
                    "Error while downloading model: %s\nTrying to resume download...",
                    str(e),
                )
                time.sleep(1)
                return self.download_blob(
                    url, registry_token, filename, _nb_retries - 1
                )
        os.rename(temp_filename, filename)

    def download(
        self,
        model_name: str,
        local_dir: Optional[str] = None,
        cache_dir: Optional[str] = None,
    ) -> List[str]:
        sanitized_filename = ollama_model_filename(model_name)

        if cache_dir is None:
            cache_dir = self._default_cache_dir

        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)

        if local_dir and not os.path.exists(local_dir):
            os.makedirs(local_dir)

        model_dir = local_dir
        if local_dir is None:
            model_dir = cache_dir

        model_path = os.path.join(model_dir, sanitized_filename)
        lock_filename = model_path + ".lock"

        logger.info(f"Retrieving file lock: {lock_filename}")
        with download_file_lock(lock_filename):
            if os.path.exists(model_path):
                return [model_path]

            logger.info(f"Downloading model {model_name}")
            blob_url, registry_token = self.model_url(
                model_name=model_name, cache_dir=cache_dir
            )
            if blob_url is not None:
                self.download_blob(blob_url, registry_token, model_path)

            logger.info(f"Downloaded model {model_name}")
            return [model_path]

    def get_model_file_info(
        self, model_name: str, cache_dir: Optional[str] = None
    ) -> List[FileEntry]:

        if cache_dir is None:
            cache_dir = self._default_cache_dir

        blob_url, registry_token = self.model_url(
            model_name=model_name, cache_dir=cache_dir
        )
        if blob_url is not None:
            response = requests.head(
                blob_url, headers={_header_authorization: registry_token}
            )
            if response.status_code == 200:
                return [FileEntry(model_name, int(response.headers["content-length"]))]

        return []

    def model_url(self, model_name: str, cache_dir: Optional[str] = None) -> str:
        repo, tag = self.parse_model_name(model_name)

        manifest_url = f"{self._registry_url}/v2/{repo}/manifests/{tag}"

        headers = {
            _header_user_agent: self._user_agent,
            _header_accept: "application/vnd.docker.distribution.manifest.v2+json",
        }

        response = None
        token = None
        for i in range(2):
            response = requests.get(manifest_url, headers=headers)
            if response.status_code == 200:
                break
            elif response.status_code == 401:
                logger.debug("ollama registry requires authorization")

                token = self.get_request_auth_token(manifest_url, cache_dir)
                if token:
                    headers[_header_authorization] = token
                else:
                    logger.warning("Failed to get ollama registry token")
            else:
                raise Exception(
                    f"Failed to download model {model_name}, status code: {response.status_code}"
                )

        manifest = response.json()
        blobs = manifest.get("layers", [])

        for blob in blobs:
            if blob["mediaType"] == "application/vnd.ollama.image.model":
                return (
                    f"{self._registry_url}/v2/{repo}/blobs/{blob['digest']}",
                    token,
                )

        return None

    @staticmethod
    def parse_model_name(model_name: str) -> Tuple[str, str]:
        if ":" in model_name:
            repo, tag = model_name.split(":")
        else:
            repo, tag = model_name, "latest"

        if "/" not in repo:
            repo = "library/" + repo

        return repo, tag

    @classmethod
    def get_request_auth_token(cls, request_url, cache_dir: Optional[str] = None):

        response = requests.get(
            request_url, headers={_header_user_agent: cls._user_agent}
        )

        if response.status_code != 401 or response.request is None:
            logger.debug(
                f"ollama response status code from {request_url}: {response.status_code}"
            )
            return None

        request = response.request
        if _header_authorization in request.headers:
            # Already authorized.
            return request.headers[_header_authorization]

        authn_token = response.headers.get(_header_www_authenticate, '').replace(
            'Bearer ', ''
        )

        if not authn_token:
            logger.debug("ollama WWW-Authenticate header not found")
            return None

        authz_token = cls.get_registry_auth_token(authn_token, cache_dir)
        if not authz_token:
            logger.debug("ollama registry authorize failed")
            return None

        return f"Bearer {authz_token}"

    @classmethod
    def get_registry_auth_token(cls, authn_token, cache_dir: Optional[str] = None):
        pri_key = cls.load_sing_key(cache_dir)
        if not pri_key:
            return None

        parts = authn_token.split(',')
        if len(parts) < 3:
            return None

        realm, service, scope = None, None, None
        for part in parts:
            key, value = part.split('=')
            value = value.strip('"\'')
            if key == 'realm':
                realm = value
            elif key == 'service':
                service = value
            elif key == 'scope':
                scope = value

        if not realm or not service or not scope:
            logger.debug("not all required parts found in WWW-Authenticate header")
            return None

        authz_url = f"{realm}?nonce={''.join(random.choices(string.ascii_letters + string.digits, k=16))}&scope={scope}service={service}&ts={int(time.time())}"

        pub_key = (
            pri_key.public_key()
            .public_bytes(
                encoding=serialization.Encoding.OpenSSH,
                format=serialization.PublicFormat.OpenSSH,
            )
            .split()[1]
        )

        sha = hashlib.sha256(b'').hexdigest()
        sha_bytes = sha.encode()
        nc = base64.b64encode(sha_bytes).decode()

        py = f"GET,{authz_url},{nc}".encode()
        sd = pri_key.sign(py)
        authn_data = f"{pub_key.decode()}:{base64.b64encode(sd).decode()}"

        headers = {_header_authorization: authn_data}
        response = requests.get(authz_url, headers=headers)
        if response.status_code != 200:
            logger.debug(f"ollama registry authorize failed: {response.status_code}")
            return None

        token_data = response.json()
        return token_data.get('token')

    @classmethod
    def load_sing_key(cls, cache_dir: Optional[str] = None):
        key_dir = os.path.join(cache_dir, ".ollama")
        pri_key_path = os.path.join(key_dir, "id_ed25519")

        if not os.path.exists(pri_key_path):
            os.makedirs(key_dir, exist_ok=True)
            pri_key = ed25519.Ed25519PrivateKey.generate()
            pub_key = pri_key.public_key()

            pri_key_bytes = pri_key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.OpenSSH,
                encryption_algorithm=serialization.NoEncryption(),
            )

            pub_key_bytes = pub_key.public_bytes(
                encoding=serialization.Encoding.OpenSSH,
                format=serialization.PublicFormat.OpenSSH,
            )

            with open(pri_key_path, 'wb') as f:
                f.write(pri_key_bytes)
            with open(pri_key_path + ".pub", 'wb') as f:
                f.write(pub_key_bytes)
        else:
            with open(pri_key_path, 'rb') as f:
                pri_key_bytes = f.read()

            pri_key = serialization.load_ssh_private_key(
                pri_key_bytes, password=None, backend=default_backend()
            )

        return pri_key


class ModelScopeDownloader:
    _max_workers = _env_int("GPUSTACK_MODELSCOPE_MAX_WORKERS", 4)
    _download_retries = _env_int("GPUSTACK_MODELSCOPE_DOWNLOAD_RETRIES", 5, 0)
    _download_retry_interval = _env_int(
        "GPUSTACK_MODELSCOPE_DOWNLOAD_RETRY_INTERVAL", 10
    )

    @classmethod
    def get_model_file_info(
        cls,
        model: Model,
        cfg: Config = None,
        revision: Optional[str] = None,
    ) -> List[FileEntry]:
        if cls._use_local_s3_cache(cfg):
            s3_path = cls._local_modelscope_s3_path(model.model_scope_model_id, cfg)
            strip_prefix = cls._local_modelscope_model_strip_prefix(s3_path)
            downloader = get_s3_downloader(cfg, S3_PROFILE_LOCAL)
            file_list = downloader.list_file_entries(
                s3_path,
                strip_prefix=strip_prefix,
            )
            if file_list:
                return file_list
            raise ValueError(
                f"ModelScope local S3 cache not found for {model.model_scope_model_id}"
            )

        api = HubApi()
        repo_files = api.get_model_files(
            model.model_scope_model_id, revision=revision, recursive=True
        )
        file_list = [FileEntry(f.get("Path"), f.get("Size")) for f in repo_files]
        return file_list

    @classmethod
    def _use_local_s3_cache(cls, cfg: Config) -> bool:
        return bool(
            cfg and cfg.worker_local_s3_host and cfg.worker_local_s3_modelscope_prefix
        )

    @classmethod
    def _local_modelscope_s3_path(cls, model_id: str, cfg: Config) -> str:
        return _model_object_prefix(
            cfg.worker_local_s3_modelscope_prefix, model_id
        ).rstrip("/")

    @classmethod
    def _local_modelscope_model_strip_prefix(cls, s3_path: str) -> str:
        _, object_path = S3Downloader.parse_s3_path(s3_path)
        return object_path.rstrip("/") + "/"

    @classmethod
    def _local_modelscope_cache_strip_prefix(cls, cfg: Config) -> str:
        _, object_path = S3Downloader.parse_s3_path(
            cfg.worker_local_s3_modelscope_prefix.rstrip("/")
        )
        return f"{object_path.rstrip('/')}/" if object_path else ""

    @classmethod
    def check_s3_model_exists(cls, model_id: str, cfg: Config) -> bool:
        """检查本地 S3 是否存在指定的 ModelScope 模型

        Args:
            model_id: ModelScope 模型 ID，如 "Qwen/Qwen3.5-35B-A3B-FP8"
            cfg: 配置对象

        Returns:
            bool: 模型是否存在
        """
        if not cls._use_local_s3_cache(cfg):
            return False

        try:
            downloader = get_s3_downloader(cfg, S3_PROFILE_LOCAL)
            s3_path = cls._local_modelscope_s3_path(model_id, cfg)
            bucket_name, object_prefix = S3Downloader.parse_s3_path(s3_path)

            # 检查是否存在对象
            objects = []
            for obj in downloader._s3_client.list_objects(
                bucket_name,
                prefix=object_prefix,
                recursive=True,
            ):
                objects.append(obj)
                break  # 只需要检查是否有文件即可

            exists = len(objects) > 0
            if exists:
                logger.info(f"本地 S3 存在模型: {model_id}")
            else:
                logger.info(f"本地 S3 不存在模型: {model_id}")

            return exists

        except Exception as e:
            logger.warning(f"检查本地 S3 模型存在性失败: {e}")
            return False

    @classmethod
    def download(
        cls,
        model_id: str,
        file_path: Optional[str],
        extra_file_path: Optional[str],
        local_dir: Optional[Union[str, os.PathLike[str]]] = None,
        cache_dir: Optional[Union[str, os.PathLike[str]]] = None,
        cfg: Config = None,
        revision: Optional[str] = None,
    ) -> List[str]:
        """Download a model from Model Scope.

        Args:
            model_id:
                The model id.
            file_path:
                A filename or glob pattern to match the model file in the repo.
            cache_dir:
                The cache directory to save the model to.
            cfg:
                Configuration object for S3 settings.

        Returns:
            The path to the downloaded model.
        """
        if cfg and cls._use_local_s3_cache(cfg):
            logger.info(f"检测到 ModelScope 模型: {model_id}")
            logger.info("ModelScope local S3 cache is enabled")

            if not cls.check_s3_model_exists(model_id, cfg):
                raise ValueError(f"ModelScope local S3 cache miss for {model_id}")
            try:
                s3_path = cls._local_modelscope_s3_path(model_id, cfg)
                logger.info(f"下载源: {s3_path}")

                local_downloader = get_s3_downloader(cfg, S3_PROFILE_LOCAL)

                # 下载到 ModelScope 的 local_dir，保持路径一致
                group_or_owner, name = model_id_to_group_owner_name(model_id)
                if local_dir is None:
                    local_dir = os.path.join(cache_dir, group_or_owner, name)

                downloaded_path = local_downloader.download(
                    s3_path,
                    cache_dir=local_dir,
                    strip_prefix=cls._local_modelscope_model_strip_prefix(s3_path),
                )
                logger.info(f"从本地 S3 下载成功: {downloaded_path}")

                if file_path:
                    all_files = []
                    for root, _, files in os.walk(downloaded_path):
                        for f in files:
                            rel_path = os.path.relpath(
                                os.path.join(root, f), downloaded_path
                            )
                            all_files.append(rel_path)

                    matching_files = [
                        f for f in all_files if match_repo_file_path(f, file_path)
                    ]
                    if len(matching_files) == 0:
                        raise ValueError(
                            f"No file found in local S3 path that match {file_path}"
                        )

                    if extra_file_path:
                        extra_files = [
                            f
                            for f in all_files
                            if match_repo_file_path(f, extra_file_path)
                            and f not in matching_files
                        ]
                        matching_files.extend(
                            prefer_same_parent_paths(matching_files, extra_files)
                        )

                    return [os.path.join(downloaded_path, f) for f in matching_files]

                return [downloaded_path]

            except Exception as e:
                logger.warning(f"从本地 S3 下载失败: {e}")
                raise

        # 从 ModelScope 下载（原有逻辑）
        logger.info(f"从 ModelScope 下载模型: {model_id}")

        group_or_owner, name = model_id_to_group_owner_name(model_id)
        lock_filename = os.path.join(cache_dir, group_or_owner, f"{name}.lock")

        if local_dir is None:
            local_dir = os.path.join(cache_dir, group_or_owner, name)

        logger.info(f"Retrieving file lock: {lock_filename}")
        with download_file_lock(lock_filename):
            if file_path:
                if revision:
                    remote_files = ModelScopeHubApi().list_repo_files(
                        model_id, "model", revision=revision, recursive=True
                    )
                    remote_paths = [
                        item.get("path") or item.get("Path")
                        if isinstance(item, dict)
                        else getattr(item, "path", None)
                        for item in remote_files
                    ]
                    remote_paths = [path for path in remote_paths if path]
                    matching_files = sorted(
                        path
                        for path in remote_paths
                        if match_repo_file_path(path, file_path)
                    )
                    if extra_file_path:
                        extra_files = [
                            path
                            for path in remote_paths
                            if match_repo_file_path(path, extra_file_path)
                            and path not in matching_files
                        ]
                        matching_files.extend(
                            sorted(
                                prefer_same_parent_paths(
                                    matching_files, extra_files
                                )
                            )
                        )
                else:
                    matching_files = match_model_scope_file_paths(
                        model_id, file_path, extra_file_path
                    )
                if len(matching_files) == 0:
                    raise ValueError(
                        f"No file found in {model_id} that match {file_path}"
                    )

                model_dir = cls._snapshot_download_with_retry(
                    model_id=model_id,
                    local_dir=local_dir,
                    allow_patterns=matching_files,
                    max_workers=cls._max_workers,
                    revision=revision,
                )
                return [os.path.join(model_dir, file) for file in matching_files]

            cls._snapshot_download_with_retry(
                model_id=model_id,
                local_dir=local_dir,
                max_workers=cls._max_workers,
                revision=revision,
            )
            return [local_dir]

    @classmethod
    def _snapshot_download_with_retry(cls, **kwargs):
        last_error = None
        for attempt in range(cls._download_retries + 1):
            try:
                return _download_modelscope_snapshot(**kwargs)
            except Exception as e:
                last_error = e
                if attempt >= cls._download_retries:
                    break

                sleep_seconds = cls._download_retry_interval * (attempt + 1)
                model_id = kwargs.get("model_id")
                logger.warning(
                    "ModelScope download failed for %s, retrying in %s seconds "
                    "(attempt %s/%s): %s",
                    model_id,
                    sleep_seconds,
                    attempt + 1,
                    cls._download_retries,
                    e,
                )
                time.sleep(sleep_seconds)

        raise last_error
