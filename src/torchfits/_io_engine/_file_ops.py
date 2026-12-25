"""Torch-free file helpers shared by the write and HDU-edit paths.

Atomic publish of a rewritten file, cache invalidation after it, and the
``compress=`` flag normalisation. Kept apart from ``_write_helpers`` (which
imports torch) so metadata-only edits such as ``delete_hdu`` never load torch.
"""

from __future__ import annotations

import contextlib
import errno
import functools
import os
import re
import stat
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any, Optional, TypeVar, Union, cast

from torchfits import _posix
from torchfits._compression import STREAMED, open_wrapped, sniff
from torchfits._env import durable
from .caches import invalidate_path_caches as _invalidate_io_path_caches
from .paths import refuse_clobber_prefix


_Change = TypeVar("_Change", bound=Callable[..., Any])

# Files that threads change now or want to change: a lock, and how many they are.
_files_in_change: dict[str, list[Any]] = {}
_files_lock = _posix.hold_over_fork(threading.Lock())
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_files_in_change.clear)


def one_change_at_a_time(change: _Change) -> _Change:
    """Let threads that change the same file wait for each other.

    All handles that write to a file share one state of it in the library
    underneath, as in CFITSIO. Threads wait for each other there too, but only
    during a single call, and a change takes several. One that publishes a new
    file would undo what others did in the meantime.
    """

    @functools.wraps(change)
    def wait_and_change(path: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            name = os.path.realpath(path)
        except (TypeError, ValueError):
            return change(path, *args, **kwargs)  # which says what is wrong
        with _files_lock:
            entry = _files_in_change.setdefault(name, [threading.RLock(), 0])
            entry[1] += 1
        try:
            with entry[0]:
                return change(path, *args, **kwargs)
        except RuntimeError as error:
            raise _cut_off(path, error) or error
        finally:
            with _files_lock:
                entry[1] -= 1
                if entry[1] == 0:
                    del _files_in_change[name]

    return cast(_Change, wait_and_change)


def _cut_off(path: Any, error: RuntimeError) -> Optional[Exception]:
    """The error for a file whose data end too early to change them, if it is one."""
    from .._errors import TruncatedFITSError

    found = re.search(r"HDU (\d+): data truncated \(\d+ of \d+ bytes\)", str(error))
    if found is None or isinstance(error, TruncatedFITSError):
        return None
    cut_off = TruncatedFITSError.for_path(
        path,
        f"is truncated ({found[0]}): it is shorter than its headers declare, "
        "usually an interrupted download or copy; fetch or copy it again",
    )
    cut_off.hdu = int(found[1])
    return cut_off


def _invalidate_path_caches(path: str) -> None:
    """Invalidate Python-side caches and native metadata for a modified path."""
    _invalidate_io_path_caches(path)
    import torchfits._C as cpp

    cpp.invalidate_path_caches(path)


@contextlib.contextmanager
def _atomic_replace_target(
    path: str,
    *,
    gzip_gz: bool = True,
    target: Optional[str] = None,
    keep_gzip_body: bool = True,
) -> Iterator[str]:
    """Yield a temp path that is ``os.replace``d over ``path`` on clean exit.

    Every whole-file writer here reaches CFITSIO's ``fits_create_file("!path")``,
    whose leading ``!`` unlinks the target before a single byte of the payload is
    validated -- even a *successful* rewrite changes the inode. So the payload
    goes to a hidden temp file in the same directory (same filesystem, so the
    rename is atomic) and the target is replaced only once the write is known
    good: a rejected, failed or crashed write leaves any existing file
    byte-identical, and no reader ever observes a partial file at ``path``.

    ``path`` must already exist -- otherwise there is nothing to protect, and a
    caller that may be creating a new file should yield ``path`` directly. The
    temp file is created in the realpath's directory and renamed onto the
    realpath, so a symlinked target keeps its symlink and only the file it
    points to is replaced; the target's mode is carried over. A '.gz' target
    gets the temp gzip-compressed (FITS writers); ``gzip_gz=False`` publishes
    the bytes as written, for writers of other formats. An edit of a gzip- or
    bzip2-compressed file under any name (``x.fits``, a ``.gz`` symlink to
    such a file) keeps that compression; ``keep_gzip_body=False`` is for a
    whole-file overwrite, whose new contents do not inherit the old file's
    wrapping.

    This is the single copy of the recipe: ``atomic_write_target`` (below)
    and the edits that rewrite a file (``_hdu_splice.publish_spliced``, the
    header, pixel and table-row rewrites) all route through it, so a fix to
    the window cannot reach one site and miss the others.

    Callers must invalidate the path caches *after* the block -- see
    ``_invalidate_written_target``. Inside the block the rename has not happened
    yet, and invalidating early lets a concurrent reader cache the old contents
    under the path and keep serving them after the rename.
    """
    target = os.path.realpath(path) if target is None else target
    target_stat = os.stat(target)
    _require_regular_target(target_stat.st_mode, path)
    original_mode = stat.S_IMODE(target_stat.st_mode)
    wrapper = _body_wrapper(target) if gzip_gz and keep_gzip_body else None
    temp_path = _sibling_temp_path(target)
    publish = temp_path
    try:
        yield temp_path
        publish = (
            _publishable_temp(temp_path, target, wrapper) if gzip_gz else temp_path
        )
        os.chmod(publish, original_mode)
        durable = _sync_before_publish(publish)
        _publish_over(publish, target)
        _after_publish(target, durable)
    finally:
        for leftover in {temp_path, publish}:
            if os.path.exists(leftover):
                os.unlink(leftover)


def _publish_over(publish: str, target: str) -> None:
    """Atomically put ``publish`` in place of the existing ``target``.

    On Linux the two names are swapped (``renameat2(RENAME_EXCHANGE)``) and
    the old file, now under the temp name, is unlinked; elsewhere, or where
    the filesystem refuses the swap, ``os.replace``. Readers see the old or
    the new file under ``target``, never neither and never a partial one,
    either way. The swap exists because ext4 (``auto_da_alloc``) and btrfs
    start writeback of the new file on a rename *over* an existing one --
    about 1 ms per MB, so an overwrite cost 2-3x a fresh write. Without that
    flush a power loss soon after an overwrite can leave ``target`` empty
    with the old contents gone; ``TORCHFITS_FSYNC=1`` (``_fsync_requested``)
    syncs the file before and the directory after the publish instead.
    """
    from bolide import _native

    try:
        target_mode: Optional[int] = os.lstat(target).st_mode
    except FileNotFoundError:
        target_mode = None
    # Only a regular file is swapped: the exchange swaps *any* two names, so
    # a directory (or FIFO, device, symlink) at ``target`` would end up under
    # the hidden temp name with the payload at its path. Anything else takes
    # ``os.replace``, which refuses a directory without changing anything.
    if target_mode is not None and stat.S_ISREG(target_mode):
        try:
            _native.exchange_files(publish, target)
        except OSError:
            pass  # not every file system can
        else:
            # ``publish`` now names the old file -- unless ``target`` was
            # replaced by something else after the lstat above: swap back.
            old_mode = os.lstat(publish).st_mode
            if not stat.S_ISREG(old_mode):
                _native.exchange_files(publish, target)
                _require_regular_target(old_mode, target)
            os.unlink(publish)
            return
    elif target_mode is not None:
        _require_regular_target(target_mode, target)
    os.replace(publish, target)


def _require_regular_target(mode: int, path: str) -> None:
    """Refuse to publish over anything but a regular file (or a symlink to
    one, whose ``mode`` is the resolved file's): a directory, FIFO, socket or
    device at ``path`` is left as it is."""
    if stat.S_ISREG(mode):
        return
    if stat.S_ISDIR(mode):
        raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), path)
    raise OSError(
        errno.EINVAL,
        "not a regular file (FIFO, socket, device or symlink); refusing to replace it",
        path,
    )


def _fsync_requested() -> bool:
    """Whether ``TORCHFITS_FSYNC`` asks for durable publishes (read per write,
    so setting ``os.environ`` at run time takes effect)."""
    return durable()


def _sync_before_publish(publish: str) -> bool:
    """``fsync`` the finished temp file when durability is requested, so the
    name published next never points at data still only in the page cache.
    Returns whether durability is requested, for ``_after_publish``."""
    if not _fsync_requested():
        return False
    fd = _posix.open(publish, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return True


def _after_publish(target: str, durable: bool) -> None:
    """Make a publish durable (``fsync`` of the directory, which records the
    new name and the removal of the old file) when requested, then reclaim
    temp files that crashed writers left in that directory."""
    directory = os.path.dirname(target) or "."
    if durable and os.name != "nt":  # Windows cannot open a directory
        fd = _posix.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    _reclaim_stale_temps(directory)


# ``_sibling_temp_path`` names; the 16 hex digits make a user file unlikely
# to match. ``.gz`` and ``.bz2`` are the wrapped variants from
# ``_publishable_temp``.
_TEMP_NAME = re.compile(r"\..+\.[0-9a-f]{16}\.tmp\.fits(?:\.gz|\.bz2)?\Z")
STALE_TEMP_AGE_S = 24 * 3600.0
_reclaimed_dirs: set[str] = set()


def _reclaim_stale_temps(directory: str) -> None:
    """Remove temp files a crashed or killed writer left in ``directory``.

    A crash mid-write leaves the hidden temp file; one between the exchange
    and the unlink in ``_publish_over`` leaves the *old* file under the temp
    name. Neither is ever renamed again, so the first publish into a
    directory in each process removes those whose name matches
    ``_sibling_temp_path`` and whose newer of mtime and ctime is older than
    ``STALE_TEMP_AGE_S`` (a day: a live writer's temp file is written to, or
    renamed, far more recently; ctime also covers ``shutil.copy2``, which
    backdates mtime). Best effort: errors are ignored.
    """
    if directory in _reclaimed_dirs:
        return
    if len(_reclaimed_dirs) >= 4096:
        _reclaimed_dirs.clear()
    _reclaimed_dirs.add(directory)
    cutoff = time.time() - STALE_TEMP_AGE_S
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                name = entry.name
                if not (name.startswith(".") and _TEMP_NAME.match(name)):
                    continue
                try:
                    st = entry.stat(follow_symlinks=False)
                    if stat.S_ISREG(st.st_mode) and (
                        max(st.st_mtime, st.st_ctime) < cutoff
                    ):
                        os.unlink(entry.path)
                except OSError:
                    pass
    except OSError:
        pass


def _sibling_temp_path(target: str) -> str:
    """A fresh, non-existent hidden path next to ``target`` (same filesystem,
    so publishing it is atomic). CFITSIO creates the file itself.

    The temp file is always plain FITS (no '.gz' anywhere in its name, which
    CFITSIO would act on) so header-card replay and checksums can reopen it
    for writing; ``_publishable_temp`` compresses it for a '.gz' target or a
    compressed file's edit.
    """
    target_dir = os.path.dirname(target) or "."
    stem = os.path.basename(target).replace(".gz", "-gz")
    # A 64-bit random name that nothing has created yet (CFITSIO refuses to
    # create over an existing file). mkstemp created the file only for it to
    # be unlinked again, an inode allocation per write that cost more than
    # writing a small image, and it showed the name to the directory first.
    while True:
        temp_path = os.path.join(target_dir, f".{stem}.{os.urandom(8).hex()}.tmp.fits")
        if not os.path.lexists(temp_path):
            return temp_path


def _body_wrapper(path: str) -> Optional[str]:
    """``"gzip"`` or ``"bzip2"`` when the file at *path* is compressed whole
    with it, else None (also when it cannot be read)."""
    try:
        wrapper = sniff(path)
    except OSError:
        return None
    return wrapper if wrapper in STREAMED else None


def _publishable_temp(
    temp_path: str, target: str, wrapper: Optional[str] = None
) -> str:
    """The finished temp file to publish at ``target``: compressed with
    *wrapper* (``"gzip"`` or ``"bzip2"``, the compression of the file it
    replaces), or gzip-compressed when the target is named '.gz', so an
    edited x.fits.bz2 or an overwritten x.fits.gz keeps its compression
    instead of becoming plain FITS under a compressed name."""
    if wrapper is None:
        if not target.lower().endswith(".gz"):
            return temp_path
        wrapper = "gzip"
    import shutil

    packed_path = temp_path + (".gz" if wrapper == "gzip" else ".bz2")
    packed = open_wrapped(packed_path, wrapper, "wb")
    assert packed is not None
    with open(temp_path, "rb") as src, packed as dst:
        shutil.copyfileobj(src, dst)
    os.unlink(temp_path)
    return packed_path


@contextlib.contextmanager
def _atomic_create_target(
    path: str, *, replace: bool, gzip_gz: bool = True, target: Optional[str] = None
) -> Iterator[str]:
    """Yield a temp path published at ``path`` on clean exit, for a new file.

    The payload is written to a sibling temp file, so a failed write never
    creates -- or deletes -- anything at ``path``. With ``replace=False`` the
    temp file is published with ``os.link``, which refuses an existing target:
    a file another writer created after the caller's existence check is never
    clobbered and raises ``FileExistsError`` instead. ``replace=True``
    (overwrite requested) publishes with ``os.replace``.
    """
    target = os.path.realpath(path) if target is None else target
    temp_path = _sibling_temp_path(target)
    publish = temp_path
    try:
        yield temp_path
        publish = _publishable_temp(temp_path, target) if gzip_gz else temp_path
        durable = _sync_before_publish(publish)
        if replace:
            os.replace(publish, target)
        else:
            try:
                os.link(publish, target)
            except FileExistsError:
                raise FileExistsError(
                    f"File '{path}' already exists. Use overwrite=True to overwrite."
                ) from None
            except OSError:
                # No hard links on this filesystem: best effort, still never
                # replacing a file that is already there.
                if os.path.lexists(target):
                    raise FileExistsError(
                        f"File '{path}' already exists. "
                        "Use overwrite=True to overwrite."
                    ) from None
                os.rename(publish, target)
        _after_publish(target, durable)
    finally:
        for leftover in {temp_path, publish}:
            if os.path.exists(leftover):
                os.unlink(leftover)


@contextlib.contextmanager
def atomic_write_target(
    path: str, overwrite: bool, *, gzip_gz: bool = True, target: Optional[str] = None
) -> Iterator[str]:
    """Yield a temp path to write to, published at ``path`` only on clean exit.

    An existing file is replaced (``overwrite=True``) by
    ``_atomic_replace_target``; a new file is published by
    ``_atomic_create_target``, which never clobbers a file another writer
    created meanwhile when ``overwrite=False``. Either way a failed write
    leaves ``path`` untouched.

    ``gzip_gz=False`` publishes the temp file's bytes verbatim even for a
    '.gz' target -- for non-FITS writers (Parquet, CSV, Arrow IPC, PNG) that
    must not be wrapped in gzip.

    ``target`` is ``os.path.realpath(path)`` when the caller already has it
    (it also needs it for ``_invalidate_written_target``).

    Callers must invalidate the path caches *after* the block, not inside it;
    ``_atomic_replace_target`` documents why, and ``_table/write.py`` and
    ``write_api.write()`` both follow it.

    A missing or read-only parent directory is reported up front, naming the
    directory (CFITSIO's "failed to create new file (already exists?)" named
    the temp file instead).

    A leading ``!`` is refused for every writer, library or CLI: to CFITSIO
    it means "replace the file named after it", which torchfits spells
    ``overwrite=True``. An edit of an existing file publishes through
    ``_atomic_replace_target`` instead, since it opens such a name literally.
    """
    refuse_clobber_prefix(path, "" if overwrite else "; pass overwrite=True instead.")
    _require_writable_parent(path, target)
    if overwrite and os.path.exists(path):
        with _atomic_replace_target(
            path, gzip_gz=gzip_gz, target=target, keep_gzip_body=False
        ) as temp_path:
            yield temp_path
        return

    with _atomic_create_target(
        path, replace=overwrite, gzip_gz=gzip_gz, target=target
    ) as temp_path:
        yield temp_path


def _require_writable_parent(path: str, target: Optional[str]) -> None:
    """Raise a typed error when the directory that will hold ``path`` cannot."""
    from .._errors import FITSFileNotFoundError, FITSPermissionError

    parent = os.path.dirname(os.path.abspath(target or path)) or os.curdir
    if not os.path.isdir(parent):
        raise FITSFileNotFoundError(
            f"Cannot write {path}: directory {parent} does not exist; create it "
            "first (os.makedirs(directory, exist_ok=True))"
        )
    if not os.access(parent, os.W_OK | os.X_OK):
        raise FITSPermissionError(
            f"Cannot write {path}: permission denied on directory {parent}; "
            "write somewhere you can create files"
        )


def _invalidate_written_target(path: str, target: Optional[str] = None) -> None:
    """Invalidate the caches a just-renamed temp file has made stale.

    ``path`` and its realpath are the two spellings a reader can hold a cached
    handle under, and they differ whenever the target is a symlink, so both are
    invalidated. Must be called *after* ``_atomic_replace_target``'s block
    exits; see there for why. ``target``: ``os.path.realpath(path)``, if known.
    """
    target = os.path.realpath(path) if target is None else target
    _invalidate_path_caches(path)
    if target != path:
        _invalidate_path_caches(target)


def _resolve_compression_algorithm(compress: Union[bool, str]) -> Optional[str]:
    """Normalize compress flag to a backend algorithm string or None."""
    if compress is False:
        return None
    if compress is True:
        return "RICE_1"
    if isinstance(compress, str):
        algo = compress.strip()
        return algo if algo else "RICE_1"
    raise TypeError("compress must be bool or compression algorithm string")
