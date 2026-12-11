"""验证 ModelScope 固定 commit 下载及文件清单保护。"""

from pathlib import Path
import hashlib
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gpustack.worker import downloaders
from gpustack.worker.model_preheat.identity import ModelPreheatIdentity


COMMIT = "6e218df9c23850fe143662112737b1fcb62ee880"
MODEL_ID = "Qwen/Qwen3.8-27B"


@pytest.fixture
def commit_api(monkeypatch, tmp_path):
    api = Mock()
    api.list_repo_files.return_value = [
        SimpleNamespace(path="config.json", type="blob", size=2, blob_id="a" * 64),
        SimpleNamespace(path="weights.bin", type="blob", size=10, blob_id="b" * 64),
        SimpleNamespace(path="subdir", type="tree", size=0),
        SimpleNamespace(path=".gitattributes", type="blob", size=1),
    ]

    def download_file(repo_id, repo_type, file_path, **kwargs):
        assert (repo_id, repo_type, kwargs["revision"]) == (MODEL_ID, "model", COMMIT)
        target = Path(kwargs["local_dir"]) / file_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"{}")
        return target

    api.download_file.side_effect = download_file
    monkeypatch.setattr(downloaders, "ModelScopeHubApi", lambda: api)
    monkeypatch.setattr(downloaders.ModelScopeDownloader, "_download_retries", 0)
    for name in ("modelscope_snapshot_download", "model_file_download"):
        monkeypatch.setattr(
            downloaders,
            name,
            Mock(
                side_effect=AssertionError("固定 commit 不应进入旧 SDK revision 校验")
            ),
        )
    return api


@pytest.mark.parametrize("progress", [False, True])
def test_commit_preheat_keeps_sha_and_selected_files(commit_api, tmp_path, progress):
    identity = ModelPreheatIdentity(
        source="modelscope",
        model_id=MODEL_ID,
        revision=COMMIT,
        requested_revision="master",
        file_patterns=("*.json",),
    )
    callback = Mock() if progress else None
    destination = tmp_path / "staging"

    result = downloaders.download_resolved_revision_to_staging(
        identity, destination, progress_callback=callback
    )

    assert result == str(destination)
    assert (destination / "config.json").read_bytes() == b"{}"
    assert not (destination / "weights.bin").exists()
    commit_api.list_repo_files.assert_called_once_with(
        MODEL_ID, "model", revision=COMMIT, recursive=True
    )
    commit_api.download_file.assert_called_once_with(
        MODEL_ID,
        "model",
        "config.json",
        revision=COMMIT,
        local_dir=str(destination),
        cache_dir=None,
        expected_sha256="a" * 64,
        force=False,
    )
    if progress:
        callback.assert_called_once_with(("config.json",), 2, 2)


def test_regular_model_download_uses_exact_commit(commit_api, tmp_path):
    destination = tmp_path / "model"
    result = downloaders.ModelScopeDownloader.download(
        MODEL_ID,
        file_path="*.json",
        extra_file_path=None,
        local_dir=str(destination),
        cache_dir=str(tmp_path / "cache"),
        revision=COMMIT,
    )

    assert result == [str(destination / "config.json")]
    assert commit_api.download_file.call_args.kwargs["revision"] == COMMIT
    assert commit_api.download_repo.call_count == 0


def test_regular_model_download_matches_nested_dict_paths_and_same_directory_mmproj(
    monkeypatch, tmp_path
):
    api = Mock()
    api.list_repo_files.return_value = [
        {"path": "UD-Q8_K_XL/model.gguf", "type": "blob"},
        {"path": "UD-Q8_K_XL/mmproj-model-f32.gguf", "type": "blob"},
        {"path": "UD-Q4_K_XL/mmproj-model-f16.gguf", "type": "blob"},
    ]
    monkeypatch.setattr(downloaders, "ModelScopeHubApi", lambda: api)

    destination = tmp_path / "model"
    with monkeypatch.context() as patch:
        snapshot = Mock(return_value=str(destination))
        patch.setattr(
            downloaders.ModelScopeDownloader,
            "_snapshot_download_with_retry",
            snapshot,
        )
        result = downloaders.ModelScopeDownloader.download(
            MODEL_ID,
            file_path="model.gguf",
            extra_file_path="*mmproj*.gguf",
            local_dir=str(destination),
            cache_dir=str(tmp_path / "cache"),
            revision=COMMIT,
        )

    assert result == [
        str(destination / "UD-Q8_K_XL/model.gguf"),
        str(destination / "UD-Q8_K_XL/mmproj-model-f32.gguf"),
    ]
    assert snapshot.call_args.kwargs["allow_patterns"] == [
        "UD-Q8_K_XL/model.gguf",
        "UD-Q8_K_XL/mmproj-model-f32.gguf",
    ]


@pytest.mark.parametrize("progress", [False, True])
def test_commit_download_failure_is_not_silently_accepted(
    commit_api, tmp_path, progress
):
    commit_api.download_file.side_effect = OSError("模型文件下载失败")
    identity = ModelPreheatIdentity(
        source="modelscope",
        model_id=MODEL_ID,
        revision=COMMIT,
        file_patterns=("config.json",),
    )
    with pytest.raises(OSError, match="模型文件下载失败"):
        downloaders.download_resolved_revision_to_staging(
            identity,
            tmp_path / "staging",
            progress_callback=Mock() if progress else None,
        )

    assert commit_api.download_repo.call_count == 0
    assert commit_api.download_file.call_args.kwargs["revision"] == COMMIT


def test_commit_without_sha256_does_not_reuse_unverified_local_file(
    commit_api, tmp_path
):
    commit_api.list_repo_files.return_value[0].blob_id = "a" * 40
    identity = ModelPreheatIdentity(
        source="modelscope",
        model_id=MODEL_ID,
        revision=COMMIT,
        file_patterns=("config.json",),
    )
    downloaders.download_resolved_revision_to_staging(identity, tmp_path / "staging")

    assert commit_api.download_file.call_args.kwargs["expected_sha256"] is None
    assert commit_api.download_file.call_args.kwargs["force"] is True


def test_invalid_commit_does_not_fall_back_to_master(commit_api, tmp_path):
    commit_api.list_repo_files.side_effect = downloaders.ModelScopeHubNotExistError(
        "commit 不存在"
    )
    identity = ModelPreheatIdentity(
        source="modelscope",
        model_id=MODEL_ID,
        revision=COMMIT,
        file_patterns=(),
    )
    with pytest.raises(downloaders.ModelScopeHubNotExistError):
        downloaders.download_resolved_revision_to_staging(
            identity, tmp_path / "staging"
        )

    commit_api.list_repo_files.assert_called_once_with(
        MODEL_ID, "model", revision=COMMIT, recursive=True
    )
    commit_api.download_file.assert_not_called()


def test_new_sdk_byte_progress_reaches_model_file_task(monkeypatch, tmp_path):
    from modelscope_hub.api import HubApi
    from tqdm import tqdm

    from gpustack.schemas.model_files import ModelFile
    from gpustack.worker.model_file_manager import ModelFileDownloadTask

    contents = {"config.json": b"{}", "weights.bin": b"123456"}
    api = HubApi()
    api._legacy = Mock()
    api._legacy.list_repo_files.return_value = [
        {
            "Path": path,
            "Type": "blob",
            "Size": len(content),
            "Sha256": hashlib.sha256(content).hexdigest(),
        }
        for path, content in contents.items()
    ]

    def download_stream(**kwargs):
        assert kwargs["revision"] == COMMIT
        content = contents[kwargs["file_path"]]
        return SimpleNamespace(
            headers={"Content-Length": str(len(content))},
            status_code=200,
            iter_content=lambda chunk_size: (content[:1], content[1:]),
        )

    api._legacy.download_stream.side_effect = download_stream
    monkeypatch.setattr(api.downloader, "_build_download_headers", lambda _: {})
    monkeypatch.setattr(api.downloader, "_get_inter_cloud_regions", lambda: [])
    monkeypatch.setattr(downloaders, "ModelScopeHubApi", lambda: api)

    # 让任务安装真实 tqdm 补丁，同时确保测试结束后恢复全局状态。
    monkeypatch.setattr(tqdm, "__init__", tqdm.__init__)
    monkeypatch.setattr(tqdm, "update", tqdm.update)
    monkeypatch.setattr(tqdm, "_original_init", tqdm.__init__, raising=False)
    monkeypatch.setattr(tqdm, "_original_update", tqdm.update, raising=False)
    task = ModelFileDownloadTask(
        ModelFile(id=1, source="model_scope", worker_id=1),
        SimpleNamespace(),
        threading.Event(),
    )
    task._model_file_size = sum(map(len, contents.values()))
    task._model_downloaded_size = 0
    task._speed_lock = threading.Lock()
    task._update_progress_func = Mock()
    task._write_progress_with_cursor_positioning = Mock()
    task._recover_cursor_to_end = Mock()
    task.hijack_tqdm_progress()

    downloaders._download_modelscope_snapshot(
        model_id=MODEL_ID,
        revision=COMMIT,
        local_dir=str(tmp_path / "model"),
        cache_dir=str(tmp_path / "cache"),
        max_workers=1,
    )

    # ModelScope 还会创建以文件数为单位的汇总进度条，不能把它计入字节数。
    with tqdm(total=2, desc="Fetching 2 files") as summary_bar:
        summary_bar.update(2)

    # 同一文件重试时不能把已下载字节重复累计。
    with tqdm(
        total=6,
        initial=0,
        unit="B",
        desc="weights.bin",
    ) as retry_bar:
        retry_bar.update(6)

    percentages = [call.args[0] for call in task._update_progress_func.call_args_list]
    assert any(0 < progress < 100 for progress in percentages)
    assert percentages[-1] == 100
    assert task._model_downloaded_size == 8
    assert api._legacy.download_stream.call_count == 2
    for path, content in contents.items():
        assert (tmp_path / "model" / path).read_bytes() == content
