from types import SimpleNamespace
import asyncio
import threading
from concurrent.futures import Future
from unittest.mock import Mock

from gpustack.api.exceptions import NotFoundException, HTTPException
from gpustack.schemas.model_files import ModelFile, ModelFileStateEnum
from gpustack.server.bus import EventType
from gpustack.worker.model_file_manager import (
    ModelFileManager,
    ModelFileDownloadTask,
    _complete_download_execution_with_retries,
    _download_error_code,
    _retry_download_completion_ack,
)
import pytest


def test_cached_files_are_counted_once_with_resumed_progress(tmp_path):
    task = ModelFileDownloadTask(
        ModelFile(id=24, source="model_scope", worker_id=1), SimpleNamespace(), None
    )
    task._speed_lock = threading.Lock()
    task._model_downloaded_size = 0
    cached = tmp_path / "cached.bin"
    cached.write_bytes(b"1234567890")
    task._initialize_file_progress({str(cached): 10, str(tmp_path / "active.bin"): 20})
    bar = SimpleNamespace(desc="active.bin", total=20, n=5, _gpustack_id=1)
    assert task._record_byte_progress(bar) == 15
    bar.n = 10
    assert task._record_byte_progress(bar) == 20
    assert task._record_byte_progress(bar) == 20


def test_pause_event_cancels_only_its_download():
    flag = Mock()
    future = Mock()
    manager = ModelFileManager.__new__(ModelFileManager)
    manager._worker_id = 1
    manager._active_downloads = {24: {"cancel_flag": flag, "future": future}}
    manager._handle_model_file_event(
        SimpleNamespace(type=EventType.UPDATED, data=ModelFile(
            id=24, source="model_scope", model_scope_model_id="test/model",
            worker_id=1, state="paused"
        ))
    )
    flag.set.assert_called_once()
    future.cancel.assert_called_once()


def test_download_task_keeps_original_failure_detail():
    task = ModelFileDownloadTask(
        ModelFile(id=24, source="model_scope", worker_id=1), SimpleNamespace(), None
    )
    task.prerun = Mock(side_effect=RuntimeError("revision main was not found"))
    task._update_model_file = Mock()
    result = task.run()
    assert (
        task._update_model_file.call_args.kwargs["state_message"]
        == "revision main was not found"
    )
    assert result["error_message"] == "revision main was not found"


def test_modelscope_revision_failure_uses_stable_error_code():
    error = ValueError(
        "The model: org/model has no revision: 0123456789abcdef0123456789abcdef01234567 !"
    )
    assert _download_error_code(error) == "revision_resolution_unavailable"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "conflict", ["execution_not_running", "execution_already_completed"]
)
async def test_failure_ack_conflict_does_not_overwrite_download_error(conflict):
    future = Future()
    future.set_result(
        {
            "error_code": "revision_resolution_unavailable",
            "error_message": "revision main was not found",
        }
    )
    files = SimpleNamespace(
        claim_download_execution=Mock(return_value=object()),
        fail_download_execution=Mock(
            side_effect=HTTPException(409, conflict, conflict)
        ),
    )
    manager = ModelFileManager.__new__(ModelFileManager)
    manager._active_downloads = {}
    manager._clientset = SimpleNamespace(model_files=files)
    manager._config = SimpleNamespace()
    manager._mp_manager = SimpleNamespace(
        Event=Mock(return_value=SimpleNamespace(is_set=lambda: False))
    )
    manager._download_pool = SimpleNamespace(submit=Mock(return_value=future))
    manager._update_model_file = Mock()
    manager._create_download_task(ModelFile(id=24, source="model_scope", worker_id=1))
    for _ in range(10):
        await asyncio.sleep(0)
        if not manager._active_downloads:
            break
    assert not manager._active_downloads
    manager._update_model_file.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("superseded", [False, True])
@pytest.mark.parametrize("failed", [False, True])
async def test_stale_or_cancelled_callback_does_not_report_or_update(
    superseded, failed
):
    future = Future()
    future.set_result(
        {"error_code": "worker_execution_failed", "error_message": "旧任务失败"}
        if failed
        else {"transfer_source": "current_node"}
    )
    files = SimpleNamespace(
        claim_download_execution=Mock(return_value=object()),
        fail_download_execution=Mock(),
        complete_download_execution=Mock(),
    )
    manager = ModelFileManager.__new__(ModelFileManager)
    manager._active_downloads = {}
    manager._clientset = SimpleNamespace(model_files=files)
    manager._config = SimpleNamespace()
    manager._mp_manager = SimpleNamespace(
        Event=Mock(return_value=SimpleNamespace(is_set=lambda: not superseded))
    )
    manager._download_pool = SimpleNamespace(submit=Mock(return_value=future))
    manager._update_model_file = Mock()
    manager._create_download_task(ModelFile(id=24, source="model_scope", worker_id=1))
    replacement = {"新版任务": True}
    if superseded:
        manager._active_downloads[24] = replacement
    for _ in range(10):
        await asyncio.sleep(0)
    files.fail_download_execution.assert_not_called()
    files.complete_download_execution.assert_not_called()
    manager._update_model_file.assert_not_called()
    if superseded:
        assert manager._active_downloads[24] is replacement
    else:
        assert not manager._active_downloads


def test_claim_failure_preserves_revision_error_when_ack_fails():
    files = SimpleNamespace(
        claim_download_execution=Mock(
            side_effect=HTTPException(
                503, "ServiceUnavailable", "revision_resolution_unavailable"
            )
        ),
        fail_download_execution=Mock(
            side_effect=HTTPException(
                409, "execution_not_running", "execution_not_running"
            )
        ),
    )
    manager = ModelFileManager.__new__(ModelFileManager)
    manager._active_downloads = {}
    manager._clientset = SimpleNamespace(model_files=files)
    manager._update_model_file = Mock()
    manager._create_download_task(ModelFile(id=24, source="model_scope", worker_id=1))
    files.fail_download_execution.assert_called_once_with(
        24, "revision_resolution_unavailable"
    )
    manager._update_model_file.assert_called_once_with(
        24,
        state=ModelFileStateEnum.ERROR,
        state_message="revision_resolution_unavailable",
    )


def test_manager_resumes_existing_downloading_files_before_watch():
    class ModelFiles:
        def __init__(self):
            self.params = []
            self.pages = [
                [
                    ModelFile(
                        id=7,
                        source="model_scope",
                        model_scope_model_id="Qwen/test",
                        worker_id=42,
                        state=ModelFileStateEnum.DOWNLOADING,
                    )
                ],
                [],
            ]

        def list(self, params):
            self.params.append(params)
            return SimpleNamespace(items=self.pages.pop(0))

    model_files = ModelFiles()
    manager = ModelFileManager(
        worker_id=42,
        clientset=SimpleNamespace(model_files=model_files),
        cfg=SimpleNamespace(),
    )
    resumed = []
    manager._create_download_task = lambda model_file: resumed.append(model_file.id)

    manager._resume_downloading_model_files()

    assert resumed == [7]
    assert model_files.params == [
        {"worker_id": 42, "state": "downloading", "page": 1, "perPage": 100},
        {"worker_id": 42, "state": "downloading", "page": 2, "perPage": 100},
    ]


def test_complete_download_execution_retries_idempotently():
    calls = []

    class ModelFiles:
        def complete_download_execution(self, model_file_id, completion):
            calls.append((model_file_id, completion))
            if len(calls) < 3:
                raise RuntimeError("temporary acknowledgement failure")

        def get(self, **kwargs):
            raise AssertionError("successful retry must not require coordination read")

    clientset = SimpleNamespace(model_files=ModelFiles())
    completion = SimpleNamespace(transfer_source="s3")

    assert _complete_download_execution_with_retries(clientset, 7, completion)

    assert len(calls) == 3


def test_persistent_complete_ack_failure_never_changes_local_ready_state():
    class ModelFiles:
        def complete_download_execution(self, model_file_id, completion):
            del model_file_id, completion
            raise RuntimeError("response lost after server commit")

    clientset = SimpleNamespace(model_files=ModelFiles())

    assert not _complete_download_execution_with_retries(
        clientset, 7, SimpleNamespace(transfer_source="s3")
    )


@pytest.mark.asyncio
async def test_background_completion_ack_retries_until_idempotent_success(monkeypatch):
    calls = 0

    class ModelFiles:
        def complete_download_execution(self, model_file_id, completion):
            nonlocal calls
            del model_file_id, completion
            calls += 1
            if calls == 1:
                raise RuntimeError("temporary failure")

    async def no_wait(_delay):
        return None

    monkeypatch.setattr("gpustack.worker.model_file_manager.asyncio.sleep", no_wait)
    clientset = SimpleNamespace(model_files=ModelFiles())

    await _retry_download_completion_ack(
        clientset, 7, SimpleNamespace(transfer_source="s3")
    )

    assert calls == 2


@pytest.mark.asyncio
async def test_background_completion_ack_stops_on_not_found(monkeypatch):
    calls = 0

    class ModelFiles:
        def complete_download_execution(self, model_file_id, completion):
            nonlocal calls
            del model_file_id, completion
            calls += 1
            raise NotFoundException(message="deleted")

    async def no_wait(_delay):
        return None

    monkeypatch.setattr("gpustack.worker.model_file_manager.asyncio.sleep", no_wait)
    clientset = SimpleNamespace(model_files=ModelFiles())

    await _retry_download_completion_ack(
        clientset, 7, SimpleNamespace(transfer_source="s3")
    )

    assert calls == 1
