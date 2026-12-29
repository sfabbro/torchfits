"""Portable low-level file I/O: POSIX calls, with a fallback where they are missing.

On Linux these are the ``os`` functions themselves (no wrapper, no cost).
macOS refuses to move more than ``INT_MAX`` bytes in one call, so there they
move the first GiB, as the kernel of Linux moves the first 2 GiB. On
Windows ``os.pread`` / ``os.pwrite`` / ``os.preadv`` do not exist and
``os.open`` defaults to text mode (CRLF translation would corrupt FITS
bytes): ``open`` adds ``O_BINARY``, and positional I/O is emulated with
``lseek`` + ``read`` / ``write`` under one lock (file descriptors are shared
by threads, and the emulation moves the file offset).

Torch-free and import-free, like :mod:`torchfits._errors`.
"""

from __future__ import annotations

import importlib
import os
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from pathlib import Path

O_BINARY: int = getattr(os, "O_BINARY", 0)

if hasattr(os, "pread") and hasattr(os, "pwrite") and not O_BINARY:
    open = os.open
    pread = os.pread
    pwrite = os.pwrite
else:  # pragma: no cover - exercised by tests/test_posix_fallback.py
    # The emulation moves a descriptor's file offset: one lock per descriptor
    # (threads reading different files never wait on each other).
    _locks: dict[int, threading.Lock] = {}
    _locks_guard = threading.Lock()

    def _fd_lock(fd: int) -> threading.Lock:
        lock = _locks.get(fd)
        if lock is None:
            with _locks_guard:
                lock = _locks.setdefault(fd, threading.Lock())
        return lock

    def open(path: Any, flags: int, mode: int = 0o777, *, dir_fd: Any = None) -> int:  # noqa: A001
        return os.open(path, flags | O_BINARY, mode, dir_fd=dir_fd)

    def pread(fd: int, n: int, offset: int) -> bytes:
        with _fd_lock(fd):
            os.lseek(fd, offset, os.SEEK_SET)
            return os.read(fd, n)

    def pwrite(fd: int, data: Any, offset: int) -> int:
        with _fd_lock(fd):
            os.lseek(fd, offset, os.SEEK_SET)
            return os.write(fd, data)


if sys.platform == "darwin":  # exercised by tests/test_posix_fallback.py
    _MOST = 1 << 30

    def pread(fd: int, n: int, offset: int) -> bytes:
        return os.pread(fd, min(n, _MOST), offset)

    def pwrite(fd: int, data: Any, offset: int) -> int:
        return os.pwrite(fd, memoryview(data).cast("B")[:_MOST], offset)

    def preadv(fd: int, buffers: Sequence[Any], offset: int) -> int:
        views, room = [], _MOST
        for buffer in buffers:
            views.append(memoryview(buffer).cast("B")[:room])
            room -= len(views[-1])
        return os.preadv(fd, views, offset)

elif hasattr(os, "preadv"):
    preadv = os.preadv
else:  # pragma: no cover - exercised by tests/test_posix_fallback.py

    def preadv(fd: int, buffers: Sequence[Any], offset: int) -> int:  # type: ignore[misc]
        """Fill *buffers* from *fd* at *offset*; bytes read (like os.preadv)."""
        total = 0
        for buf in buffers:
            view = memoryview(buf).cast("B")
            data = pread(fd, len(view), offset + total)
            view[: len(data)] = data
            total += len(data)
            if len(data) < len(view):
                break
        return total


def pread_all(fd: int, n: int, offset: int) -> bytes:
    """Bytes ``[offset, offset + n)``: fewer only where the file ends."""
    data = pread(fd, n, offset)
    if len(data) == n:
        return data
    parts = [data]
    done = len(data)
    while data:
        data = pread(fd, n - done, offset + done)
        parts.append(data)
        done += len(data)
    return b"".join(parts)


def pwrite_all(fd: int, data: Any, offset: int) -> None:
    """Write all of *data* at *offset* (``pwrite`` may write less)."""
    view = memoryview(data).cast("B")
    while len(view):
        n = pwrite(fd, view, offset)
        if n <= 0:
            raise OSError(f"pwrite wrote {n} bytes at offset {offset}")
        view = view[n:]
        offset += n


def hold_over_fork(lock: Any) -> Any:
    """Let every fork wait for *lock*, and return it.

    A child process has only the thread that forked. If another thread held the
    lock at that moment, nobody could ever release it in the child.
    """
    if hasattr(os, "register_at_fork"):
        os.register_at_fork(
            before=lock.acquire,
            after_in_parent=lock.release,
            after_in_child=lock.release,
        )
    return lock


class NoFork:
    """``with gate:`` lets a fork wait for the end of the block, and the block for a fork.

    Any number of threads can be in such a block at the same time."""

    def __init__(self) -> None:
        self._begin()
        if hasattr(os, "register_at_fork"):
            os.register_at_fork(
                before=self._stop,
                after_in_parent=self._go_on,
                after_in_child=self._begin,
            )

    def _begin(self) -> None:
        self._change = threading.Condition(threading.Lock())
        self._inside = 0
        self._forks = 0

    def _stop(self) -> None:
        with self._change:
            self._forks += 1
            self._change.wait_for(lambda: not self._inside, _MOST_WAIT_S)

    def _go_on(self) -> None:
        with self._change:
            self._forks -= 1
            self._change.notify_all()

    def __enter__(self) -> None:
        with self._change:
            self._change.wait_for(lambda: not self._forks)
            self._inside += 1

    def __exit__(self, *_error: Any) -> None:
        with self._change:
            self._inside -= 1
            if not self._inside:
                self._change.notify_all()


#: What this package loads when it is used for the first time, in any thread.
_LOADED_LATE = ("torchfits", "torch", "numpy", "pyarrow", "obstore")
_MOST_WAIT_S = 10.0


def _is_loading() -> bool:
    """Whether another thread is loading a module of one of these packages."""
    locks = getattr(getattr(importlib, "_bootstrap", None), "_module_locks", {})
    for name, known in list(locks.items()):
        if name.startswith(_LOADED_LATE):
            owner = getattr(known(), "owner", None)
            if owner is not None and owner != threading.get_ident():
                return True
    return False


def hold_imports_over_fork(lock: Any) -> Any:
    """:func:`hold_over_fork`, and no fork while another thread loads a module.

    Python has a lock for each module that is being loaded, and does not free it in a
    child. The first use of the module there would wait for ever.
    """

    def wait() -> None:
        end = time.monotonic() + _MOST_WAIT_S
        lock.acquire()
        while _is_loading() and time.monotonic() < end:
            lock.release()
            time.sleep(0.001)
            lock.acquire()

    if hasattr(os, "register_at_fork"):
        os.register_at_fork(
            before=wait, after_in_parent=lock.release, after_in_child=lock.release
        )
    return lock


def make_folder(path: Path) -> None:
    """``path.mkdir(parents=True, exist_ok=True)``, which fails if somebody removes this
    folder, or one above it, at the same moment."""
    for _ in range(20):
        try:
            return path.mkdir(parents=True, exist_ok=True)
        except FileNotFoundError:
            continue
        except FileExistsError:
            if path.exists() and not path.is_dir():
                raise
    path.mkdir(parents=True, exist_ok=True)


def owned_by_other_user(st: os.stat_result) -> bool:
    """*st* belongs to another user (always False where there are no uids)."""
    getuid = getattr(os, "getuid", None)
    return getuid is not None and st.st_uid != getuid()


__all__ = [
    "NoFork",
    "O_BINARY",
    "hold_imports_over_fork",
    "hold_over_fork",
    "make_folder",
    "open",
    "owned_by_other_user",
    "pread",
    "pread_all",
    "preadv",
    "pwrite",
    "pwrite_all",
]
