"""模型下载共用的可取消内核文件锁。"""

from contextlib import contextmanager
from contextvars import ContextVar
import logging
import os
import time
from pathlib import Path
from typing import Callable, Optional, Union

from filelock import FileLock, Timeout

logger = logging.getLogger(__name__)
_cancel_check: ContextVar[Optional[Callable[[], None]]] = ContextVar(
    "download_cancel_check", default=None
)


class DownloadLockTimeout(TimeoutError):
    """等待另一项下载释放锁超过时限。"""


@contextmanager
def download_cancellation(cancel_check: Callable[[], None]):
    """将任务的取消检查传入底层锁等待，退出时恢复上下文。"""
    token = _cancel_check.set(cancel_check)
    try:
        yield
    finally:
        _cancel_check.reset(token)


def _lock_timeout() -> float:
    value = os.getenv("GPUSTACK_DOWNLOAD_LOCK_TIMEOUT", "120")
    try:
        timeout = float(value)
        if not 0 <= timeout < float("inf"):
            raise ValueError(value)
        return timeout
    except ValueError:
        logger.warning("下载锁等待时限配置无效，使用默认的 120 秒")
        return 120.0


@contextmanager
def download_file_lock(path: Union[str, Path], *, timeout: Optional[float] = None):
    """内核负责崩溃后的解锁；保留锁文件，避免删除活跃锁造成互斥失效。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(path))
    limit = _lock_timeout() if timeout is None else timeout
    deadline = time.monotonic() + limit
    waiting_logged = False
    while True:
        check = _cancel_check.get()
        if check is not None:
            check()
        try:
            lock.acquire(timeout=0)
            break
        except Timeout as exc:
            if time.monotonic() >= deadline:
                raise DownloadLockTimeout(
                    f"等待模型下载锁超时（{limit:g} 秒）：{path.name}。"
                    "请确认是否有其他下载或缓存发布任务正在运行，再继续下载。"
                ) from exc
            if not waiting_logged:
                logger.info("正在等待模型下载锁：%s，最多等待 %s 秒", path, limit)
                waiting_logged = True
            time.sleep(min(0.25, max(0, deadline - time.monotonic())))
    try:
        check = _cancel_check.get()
        if check is not None:
            check()
        yield lock
    finally:
        lock.release()
