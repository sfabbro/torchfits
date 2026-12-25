"""Filesystem source: local disks and shared filesystems (internal).

``$PROJECT`` / Lustre / GPFS / CephFS / CANFAR ``/arc`` paths are staged to
node-local storage with large copies: ``copy_file_range`` (in-kernel, and
server-side on filesystems that support it) where available, else
``sendfile``, else ``pread``/``pwrite`` with large aligned buffers; files of
:data:`PARALLEL_MIN_BYTES` or more are copied as several concurrent streams at
disjoint offsets. The version is ``(st_dev, st_ino, st_size, st_mtime_ns)``,
re-checked after the copy so a file rewritten underneath is never cached.
"""

from __future__ import annotations

import errno
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from torchfits import _posix
from torchfits._io_engine.paths import file_url_local_path
from .base import (
    O_CLOEXEC,
    O_NOFOLLOW,
    CancelCheck,
    durable,
    write_resume_state,
    FetchResult,
    Progress,
    Source,
    SourceVersion,
    TransientFetchError,
)

#: Copy unit for each stream (a multiple of every common stripe/page size).
CHUNK_BYTES = 64 * 1024 * 1024
#: Files at least this large are copied as several concurrent streams.
PARALLEL_MIN_BYTES = 256 * 1024 * 1024
#: Concurrent copy streams for one large file.
STREAMS = 4
#: Files up to this size are copied through memory in one read and write.
SMALL_BYTES = 1024 * 1024

_BUFFER = 8 * 1024 * 1024
#: Longest wait for the clock to leave the tick a copy's source last changed
#: in (see :func:`stamp_mtime`).
_TICK_WAIT_S = 0.05
_FALLBACK_ERRNOS = frozenset(
    {errno.EXDEV, errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP, errno.EBADF}
)


def stamp_mtime(
    fd: int, path: Path | str, mtime_ns: int, source_ctime_ns: int | None = None
) -> None:
    """Give a copy (open as *fd*) its source's mtime: the cache's version
    stamp of a filesystem entry (``_cache_store.file_entry_is_current``).

    *source_ctime_ns* is the source's inode change time when it was read.
    Inode times tick with the kernel's coarse clock (a few milliseconds), so
    a copy stamped in the tick its source last changed in has that same
    time, and a change of the source later in the tick would not show. The
    copy is stamped again until its own change time has moved past: only a
    copy of a file changed within the last tick waits, for at most
    ``_TICK_WAIT_S``. A source time from another clock (a file server's) is
    left as it is.
    """

    def stamp() -> None:
        if os.utime in os.supports_fd:
            os.utime(fd, ns=(time.time_ns(), mtime_ns))
        else:  # Windows
            os.utime(path, ns=(time.time_ns(), mtime_ns))

    stamp()
    if source_ctime_ns is None:
        return
    deadline = time.monotonic() + _TICK_WAIT_S
    while os.fstat(fd).st_ctime_ns == source_ctime_ns and time.monotonic() < deadline:
        time.sleep(0.001)
        stamp()


def _version_of(st: os.stat_result) -> SourceVersion:
    return SourceVersion(
        st.st_size, f"{st.st_dev}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}"
    )


class FileSource(Source):
    """A local or shared-filesystem path (``/path`` or ``file:///path``)."""

    def __init__(self, uri: str) -> None:
        super().__init__(uri)
        self.path = os.path.abspath(os.path.expanduser(file_url_local_path(uri)))

    @property
    def cache_key(self) -> str:
        return "file://" + self.path

    @property
    def display(self) -> str:
        return self.path

    def stat(self) -> SourceVersion:
        return _version_of(os.stat(self.path))

    def read_range(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        fd = _posix.open(self.path, os.O_RDONLY)
        try:
            return _posix.pread_all(fd, length, offset)
        finally:
            os.close(fd)

    def download(
        self,
        tmp: Path,
        *,
        check: CancelCheck | None = None,
        progress: Progress | None = None,
    ) -> FetchResult:
        meta_path = Path(str(tmp) + ".meta")
        src = _posix.open(self.path, os.O_RDONLY)
        try:
            before = os.fstat(src)
            version = _version_of(before)
            size = before.st_size
            if size <= SMALL_BYTES:
                return self._copy_small(src, tmp, version, size, before, progress)
            start = 0
            if tmp.is_file() and _resume_matches(meta_path, version):
                start = min(tmp.stat().st_size, size)
                # Resume on a chunk boundary: the tail of the partial may be
                # a half-written buffer from the interrupted copy.
                start -= start % CHUNK_BYTES
            remaining = size - start
            parallel = remaining >= PARALLEL_MIN_BYTES and STREAMS > 1
            if parallel:
                # Out-of-order streams leave holes in a partial that a kill
                # (no except clause runs) cannot clean: no resume record, so
                # the next attempt starts over instead of trusting it.
                meta_path.unlink(missing_ok=True)
            elif size >= CHUNK_BYTES:  # smaller copies restart, never resume
                write_resume_state(meta_path, json.dumps(version.to_json()))
            flags = os.O_WRONLY | os.O_CREAT | O_NOFOLLOW | O_CLOEXEC
            if start == 0:
                # A new file, never one cut to length 0: ext4 writes a file
                # truncated to 0 back to disk at close() (auto_da_alloc), so
                # every staged copy waited on the disk (185 ms against 15 ms
                # for cp on a GitHub runner, 55 MB).
                tmp.unlink(missing_ok=True)
            dst = _posix.open(tmp, flags, 0o644)
            try:
                if start:
                    os.ftruncate(dst, start)
                if progress is not None and start:
                    progress(start)
                if parallel:
                    try:
                        _copy_parallel(src, dst, start, size, check, progress)
                    except BaseException:
                        # Out-of-order streams leave holes: not resumable.
                        tmp.unlink(missing_ok=True)
                        meta_path.unlink(missing_ok=True)
                        raise
                else:
                    _copy_span(src, dst, start, remaining, check, progress)
                stamp_mtime(dst, tmp, before.st_mtime_ns, before.st_ctime_ns)
                if durable():
                    os.fsync(dst)
            finally:
                os.close(dst)
            after = os.stat(self.path)
        finally:
            os.close(src)
        if _version_of(after) != version:
            tmp.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
            raise TransientFetchError(f"{self.path}: file changed while being copied")
        if tmp.stat().st_size != size:
            raise TransientFetchError(
                f"{self.path}: short copy ({tmp.stat().st_size} of {size} bytes)"
            )
        return FetchResult(framed=True, version=version)

    def _copy_small(
        self,
        src: int,
        tmp: Path,
        version: SourceVersion,
        size: int,
        before: os.stat_result,
        progress: Progress | None,
    ) -> FetchResult:
        """A small file in one read and one write, handed back in memory so
        the cache validates it without reading the copy back."""
        data = _posix.pread(src, size + 1, 0)
        while len(data) < size + 1:
            more = _posix.pread(src, size + 1 - len(data), len(data))
            if not more:
                break
            data += more
        dst = _posix.open(
            tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0o644
        )
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(dst, view) :]
            stamp_mtime(dst, tmp, before.st_mtime_ns, before.st_ctime_ns)
            if durable():
                os.fsync(dst)
        finally:
            os.close(dst)
        if progress is not None:
            progress(len(data))
        if len(data) != size or _version_of(os.stat(self.path)) != version:
            tmp.unlink(missing_ok=True)
            raise TransientFetchError(f"{self.path}: file changed while being copied")
        return FetchResult(
            framed=True, version=version, payload=data, resume_state=False
        )


def _resume_matches(meta_path: Path, version: SourceVersion) -> bool:
    try:
        stored = SourceVersion.from_json(json.loads(meta_path.read_text()))
    except (OSError, ValueError):
        return False
    return stored == version


def _copy_parallel(
    src: int,
    dst: int,
    start: int,
    size: int,
    check: CancelCheck | None,
    progress: Progress | None,
) -> None:
    os.ftruncate(dst, size)
    spans = [
        (off, min(CHUNK_BYTES, size - off)) for off in range(start, size, CHUNK_BYTES)
    ]
    pool = ThreadPoolExecutor(STREAMS, thread_name_prefix="torchfits-copy")
    try:
        futures = [
            pool.submit(_copy_span, src, dst, off, n, check, progress, None, False)
            for off, n in spans
        ]
        for future in futures:
            future.result()
    finally:
        # A failed stream cancels the ones not started yet.
        pool.shutdown(wait=True, cancel_futures=True)


def _copy_span(
    src: int,
    dst: int,
    offset: int,
    count: int,
    check: CancelCheck | None,
    progress: Progress | None,
    dst_offset: int | None = None,
    allow_sendfile: bool = True,
) -> None:
    """Copy ``count`` bytes at ``offset`` (to ``dst_offset``, default same).

    ``sendfile`` writes at the destination's file position, so concurrent
    streams sharing one descriptor pass ``allow_sendfile=False``.
    """
    out = offset if dst_offset is None else dst_offset
    done = 0
    buffer: memoryview | None = None
    can_sendfile = allow_sendfile and sys.platform.startswith("linux")
    copy_file_range = getattr(os, "copy_file_range", None)
    while done < count:
        if check is not None:
            check()
        step = min(CHUNK_BYTES, count - done)
        moved = 0
        if copy_file_range is not None:
            try:
                moved = copy_file_range(src, dst, step, offset + done, out + done)
            except OSError as exc:
                if exc.errno not in _FALLBACK_ERRNOS:
                    raise
                copy_file_range = None
                continue
        elif can_sendfile:
            try:
                os.lseek(dst, out + done, os.SEEK_SET)
                moved = os.sendfile(dst, src, offset + done, step)
            except OSError as exc:
                if exc.errno not in _FALLBACK_ERRNOS:
                    raise
                can_sendfile = False
                continue
        else:
            if buffer is None:
                # One reused buffer per stream: a fresh 8 MiB bytes object per
                # read costs an allocation and page faults every time.
                buffer = memoryview(bytearray(_BUFFER))
            want = min(step, _BUFFER)
            moved = _posix.preadv(src, [buffer[:want]], offset + done)
            _posix.pwrite_all(dst, buffer[:moved], out + done)
        if moved == 0:
            break  # source shorter than expected: caught by the size check
        done += moved
        if progress is not None:
            progress(moved)


def copy_file(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
    """Fast whole-file copy used between cache tiers (no resume, no checks)."""
    sfd = _posix.open(src, os.O_RDONLY)
    try:
        size = os.fstat(sfd).st_size
        dfd = _posix.open(
            dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0o644
        )
        try:
            if size >= PARALLEL_MIN_BYTES and STREAMS > 1:
                _copy_parallel(sfd, dfd, 0, size, None, None)
            elif hasattr(os, "copy_file_range") or sys.platform.startswith("linux"):
                _copy_span(sfd, dfd, 0, size, None, None)
            else:
                os.close(dfd)
                dfd = -1
                shutil.copyfile(src, dst)
            if dfd >= 0 and durable():
                os.fsync(dfd)
        finally:
            if dfd >= 0:
                os.close(dfd)
    finally:
        os.close(sfd)
