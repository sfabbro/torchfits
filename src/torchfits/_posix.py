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
import weakref
from collections import deque
from itertools import takewhile
from operator import methodcaller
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


class _Forks:
    """What a fork waits for, all in one pair of hooks.

    A child process has only the thread that forked. A lock that another thread held at
    that moment stays locked there for ever, and so does a module that another thread was
    loading: Python has a lock for each, and does not free it in a child.

    Python runs every hook that is there *after* a fork, also those that were registered
    while the hooks *before* it ran. With a pair for each lock, such a fork would release
    what it never took. This one notes what each fork has taken.
    """

    def __init__(self) -> None:
        self.locks: list[Any] = []
        self.gates: list[NoFork] = []
        self._taken: dict[int, list[Any]] = {}
        self._is_before_logging = False
        # Twice: a Ctrl-C during the fork ends the first hook before it has begun.
        self._register()
        self._register()

    def _register(self) -> None:
        """Any number of times: the first hook that Python calls does the work."""
        if hasattr(os, "register_at_fork"):
            os.register_at_fork(
                before=self._take_all,
                after_in_parent=self._free_all,
                after_in_child=self._begin_in_child,
            )

    def come_before_logging(self) -> None:
        """Wait for other threads before ``logging`` takes its lock for the fork.

        Hooks run in the reverse order of their registration, and the thread that a fork
        waits for may need that lock: ``import torch`` does."""
        if not self._is_before_logging:
            import logging  # noqa: F401 - registers its hooks

            self._register()
            self._is_before_logging = True

    def _threads(self) -> list[Any]:
        return [lock for gate in self.gates for lock in gate.locks()]

    def _take_all(self) -> None:
        me = threading.get_ident()
        if me in self._taken:
            return
        taken = self._taken[me] = []
        end = time.monotonic() + _MOST_WAIT_S
        while True:
            # All or none: a thread that has one of them may wait for the next.
            locks = list(self.locks)
            _take(locks, 0.001, taken)
            if len(taken) == len(locks) and not _is_loading():
                threads = self._threads()
                _take(threads, _MOST_WAIT_AT_GATE_S, taken)
                if len(taken) < len(locks) + len(threads) or not _is_loading():
                    return
            if time.monotonic() >= end:
                return
            _free(taken)
            time.sleep(0.001)

    def _free_all(self) -> None:
        me = threading.get_ident()
        taken = self._taken.get(me)
        if taken is not None:
            _free(taken)
            del self._taken[me]

    def _begin_in_child(self) -> None:
        taken = self._taken.get(threading.get_ident())
        if taken is not None:
            left = [lock for lock in self.locks + self._threads() if lock not in taken]
            _free(taken)
            for lock in left:  # after the longest wait: their threads are not here
                lock._at_fork_reinit()
            self._taken.clear()


def _take(locks: list[Any], wait_s: float, taken: list[Any]) -> None:
    """Take *locks* up to the first one that is not free within *wait_s* seconds.

    One call into C takes a lock and notes it, so that a Ctrl-C cannot come between."""
    taken.extend(takewhile(methodcaller("acquire", True, wait_s), locks))


def _free(taken: list[Any]) -> None:
    """Free these locks and forget them, also in one call into C."""
    try:
        deque(map(methodcaller("release"), iter(taken.pop, None)), 0)
    except IndexError:
        pass  # that was the last one


class NoFork:
    """``with gate():`` lets a fork wait for the end of the block, and the block for a fork.

    Any number of threads can be in such a block at the same time, since each has a lock
    of its own for it. Nothing inside may wait for another thread."""

    def __init__(self) -> None:
        self._mine = threading.local()
        self._known: list[Any] = []
        self._is_new = hold_over_fork(threading.RLock())
        _forks.gates.append(self)

    def __call__(self) -> Any:
        lock = getattr(self._mine, "lock", None)
        if lock is None:
            lock = threading.RLock()
            with self._is_new:
                self._known = [known for known in self._known if known() is not None]
                self._known.append(weakref.ref(lock))
                self._mine.lock = lock
        return lock

    def locks(self) -> list[Any]:
        """The lock of each thread that has been here and still runs."""
        return [lock for known in self._known if (lock := known()) is not None]


#: What this package loads when it is used for the first time, in any thread.
_LOADED_LATE = frozenset(("torchfits", "torch", "numpy", "pyarrow", "obstore"))
#: Loading PyTorch from a slow network drive can take this long.
_MOST_WAIT_S = 60.0
#: Opening one file takes this long if the file system does not answer.
_MOST_WAIT_AT_GATE_S = 10.0


def _is_loading() -> bool:
    """Whether another thread is loading a module of one of these packages."""
    locks = getattr(getattr(importlib, "_bootstrap", None), "_module_locks", {})
    for name, known in list(locks.items()):
        if name.partition(".")[0] in _LOADED_LATE:
            owner = getattr(known(), "owner", None)
            if owner is not None and owner != threading.get_ident():
                return True
    return False


_forks = _Forks()
come_before_logging = _forks.come_before_logging


def hold_over_fork(lock: Any) -> Any:
    """Let every fork wait for *lock* (for a minute at most), and return it."""
    _forks.locks.append(lock)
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
    "come_before_logging",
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
