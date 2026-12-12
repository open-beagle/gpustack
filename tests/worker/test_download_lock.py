"""下载锁在进程退出、等待超时和暂停时的回归验证。"""

import asyncio
import subprocess
import sys

import pytest
from filelock import FileLock

from gpustack.worker.download_lock import (
    DownloadLockTimeout,
    download_cancellation,
    download_file_lock,
)


def test_legacy_lock_from_removed_container_does_not_block(tmp_path):
    path = tmp_path / "model.lock"
    path.write_text(f"5219\nold-container\n123\n")
    with download_file_lock(path, timeout=0):
        assert path.exists()


def test_live_lock_is_not_removed_and_wait_has_clear_timeout(tmp_path):
    path = tmp_path / "model.lock"
    with FileLock(path):
        inode = path.stat().st_ino
        with pytest.raises(DownloadLockTimeout, match="等待.*下载锁.*超时"):
            with download_file_lock(path, timeout=0):
                pytest.fail("不能越过仍被占用的锁")
        assert path.stat().st_ino == inode


def test_waiting_lock_can_be_cancelled_without_unlocking_holder(tmp_path):
    path = tmp_path / "model.lock"

    def cancel():
        raise asyncio.CancelledError("下载已暂停")

    with FileLock(path):
        with download_cancellation(cancel):
            with pytest.raises(asyncio.CancelledError):
                with download_file_lock(path):
                    pytest.fail("暂停后不能进入下载")
        with pytest.raises(DownloadLockTimeout):
            with download_file_lock(path, timeout=0):
                pass


def test_killed_download_releases_kernel_lock(tmp_path):
    path = tmp_path / "model.lock"
    code = "\n".join(
        [
            "from filelock import FileLock",
            "import sys,time",
            "with FileLock(sys.argv[1]):",
            " print('locked',flush=True)",
            " time.sleep(60)",
        ]
    )
    process = subprocess.Popen(
        [sys.executable, "-c", code, str(path)], stdout=subprocess.PIPE, text=True
    )
    try:
        assert process.stdout.readline().strip() == "locked"
        with pytest.raises(DownloadLockTimeout):
            with download_file_lock(path, timeout=0):
                pass
        process.kill()
        process.wait(timeout=5)
        with download_file_lock(path, timeout=1):
            pass
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)


def test_cancellation_context_is_restored(tmp_path):
    def cancel():
        raise asyncio.CancelledError()

    with download_cancellation(cancel):
        pass
    with download_file_lock(tmp_path / "model.lock", timeout=0):
        pass
