"""Torch-free file helpers shared by the write and HDU-edit paths.

Atomic publish of a rewritten file, cache invalidation after it, and the
``compress=`` flag normalisation. Kept apart from ``_write_helpers`` (which
imports torch) so metadata-only edits such as ``delete_hdu`` never load torch.
"""

from __future__ import annotations

import contextlib
import errno
import functools
import inspect
import os
import re
import shutil
import stat
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any, Optional, TypeVar, Union, cast

from torchfits import _native, _posix
from torchfits._compression import STREAMED, sniff
from torchfits._env import durable
from .caches import invalidate_path_caches, open_files_of
from .one_version import after_own_change, before_own_change
from .paths import coerce_fits_path, edit_path, refuse_clobber_prefix
from .which_hdu import whole_file, with_which_hdu


_Change = TypeVar("_Change", bound=Callable[..., Any])

# Files that threads change now or want to change: a lock, and how many they are.
_files_in_change: dict[str, list[Any]] = {}
_files_lock = _posix.hold_over_fork(threading.Lock())
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_files_in_change.clear)


def no_change_of(path: Any) -> contextlib.AbstractContextManager[str]:
    """Wait until no thread of this process changes the file, and let none begin. This
    gives the file without the links to it."""
    return _no_change_of(os.path.realpath(path))


def is_changing(path: Any) -> bool:
    """Whether this thread changes the file. Only inside of :func:`no_change_of`."""
    return bool(_files_in_change[os.path.realpath(path)][2])


@contextlib.contextmanager
def _no_change_of(name: str) -> Iterator[str]:
    with _files_lock:
        entry = _files_in_change.setdefault(name, [threading.RLock(), 0, 0])
        entry[1] += 1
    try:
        with entry[0]:
            yield name
    finally:
        with _files_lock:
            entry[1] -= 1
            if entry[1] == 0:
                del _files_in_change[name]


@contextlib.contextmanager
def _our_change_of(name: str) -> Iterator[None]:
    """A change of this file, or a part of one. Open lists of its HDUs look at the file
    before and after it, so that they know a change of another program from this one."""
    with _no_change_of(name):
        entry = _files_in_change[name]
        if entry[2] == 0:
            for file in open_files_of(name):
                file.before_our_change()
        entry[2] += 1
        try:
            yield
        finally:
            entry[2] -= 1
            if entry[2] == 0:
                for file in open_files_of(name):
                    file.after_our_change()


def hdus_moved(path: str, to: Callable[[int], Optional[int]]) -> None:
    """After a change that gives HDUs other numbers: *to* has the new one of each, or
    None. HDUs of open lists go with it. Only under the lock of the change."""
    for file in open_files_of(path):
        file.move(to)


@contextlib.contextmanager
def another_file(path: str) -> Iterator[None]:
    """Around the moment in which another file takes this name: no HDU of an open list
    is in that one."""
    if not open_files_of(path):
        yield
        return
    with _our_change_of(os.path.realpath(path)):
        yield
        hdus_moved(path, lambda hdu: None)


@contextlib.contextmanager
def hdus_written_again(path: str, hdus: Any) -> Iterator[None]:
    """Around the writing of a file that can have HDUs of its own among *hdus*: they are
    in the new file, too, at other places."""
    hdus = getattr(hdus, "_hdus", hdus)  # those of an HDUList
    files = open_files_of(path) if isinstance(hdus, (list, tuple)) else []
    places: dict[int, dict[int, int]] = {}
    for at, hdu in enumerate(hdus if files else ()):
        place_of = getattr(hdu, "_place_in", None)
        found = place_of() if place_of is not None else None
        if found is not None:
            places.setdefault(id(found[0]), {})[found[1]] = at
    if not places:
        yield
        return
    with _our_change_of(os.path.realpath(path)):
        # Another list has the same HDUs by their places in the old file.
        before = [file.places() for file in files]
        moved = {
            was[hdu]: at
            for file, was in zip(files, before)
            for hdu, at in places.get(id(file), {}).items()
        }
        yield
        # An empty primary HDU can have come in front.
        more = _native.read_num_hdus(path) - len(hdus)
        for file, was in zip(files, before):
            now = places.get(id(file))
            if now is None:
                new = [None if at is None else moved.get(at) for at in was]
                file.put_as_it_was([None if at is None else at + more for at in new])
            else:
                file.put({hdu: at + more for hdu, at in now.items()})


def one_change_at_a_time(change: _Change, *, moves_rows: bool = False) -> _Change:
    """Let threads that change the same file wait for each other.

    All handles that write to a file share one state of it in the library
    underneath, as in CFITSIO. Threads wait for each other there too, but only
    during a single call, and a change takes several. One that publishes a new
    file would undo what others did in the meantime.

    ``moves_rows`` is for changes after which a number means another row or HDU. A scan
    of the file cannot go on then.
    """

    @functools.wraps(change)
    def wait_and_change(path: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            name = os.path.realpath(path)
        except (TypeError, ValueError):
            return change(path, *args, **kwargs)  # which says what is wrong
        with _our_change_of(name):
            before = before_own_change(name)
            try:
                made = change(path, *args, **kwargs)
            except RuntimeError as error:
                raise _cut_off(path, error) or error
            if before is not None:
                after_own_change(name, before, moves_rows=moves_rows)
            return made

    if "hdu" not in inspect.signature(change).parameters:

        @functools.wraps(change)
        def change_file(path: Any, *args: Any, **kwargs: Any) -> Any:
            path = whole_file(coerce_fits_path(path), change.__name__)
            return wait_and_change(path, *args, **kwargs)

        return cast(_Change, change_file)
    # The lock is one of the file, and not of what an extension behind its name says.
    return cast(_Change, with_which_hdu(wait_and_change))


def one_move_at_a_time(change: _Change) -> _Change:
    """:func:`one_change_at_a_time` for a change that moves rows or HDUs."""
    return one_change_at_a_time(change, moves_rows=True)


# So long does a change wait for another one of the same file. _native waits as long.
PATIENCE_S = 10.0


@contextlib.contextmanager
def locked(path: Any) -> Iterator[None]:
    """Let no other program change this file until another one has taken its place.

    _native takes the same lock for each change that it makes in a file, so nothing in
    the block may change this one: that would wait for the block. Nobody who only reads
    the file waits, and nobody at all if the file system has no locks.
    """
    try:
        held = _native.hold_file(edit_path(path), PATIENCE_S)
    except (TypeError, ValueError):
        held = None  # the change says what is wrong with this name
    try:
        yield
    finally:
        if held is not None:
            held.release()


def in_a_copy(change: _Change) -> _Change:
    """Let no other program change the file while this change makes the new one that
    takes its place."""

    @functools.wraps(change)
    def lock_and_change(path: Any, *args: Any, **kwargs: Any) -> Any:
        with locked(path):
            return change(path, *args, **kwargs)

    return cast(_Change, lock_and_change)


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


def only_in_process(process: int, name: str) -> None:
    """Refuse to go on with *name* in a child of the process that has begun it."""
    if os.getpid() != process:
        raise RuntimeError(
            f"{name} belongs to the process that has opened it, and this is a child of "
            "that one"
        )


def _remove_own(process: int, paths: set[str]) -> None:
    """Remove files that *process* has made. A forked child that comes to the end of
    the same block leaves them to its parent, which still writes them."""
    if os.getpid() != process:
        return
    for path in paths:
        if os.path.exists(path):
            os.unlink(path)


@contextlib.contextmanager
def scratch_folder(prefix: str) -> Iterator[str]:
    """As ``tempfile.TemporaryDirectory``, whose folder a forked child of the process
    removes too when it comes to its own end."""
    process, folder = os.getpid(), tempfile.mkdtemp(prefix=prefix)
    try:
        yield folder
    finally:
        if os.getpid() == process:
            shutil.rmtree(folder, ignore_errors=True)


@contextlib.contextmanager
def _atomic_replace_target(
    path: str,
    *,
    gzip_gz: bool = True,
    target: Optional[str] = None,
    keep_gzip_body: bool = True,
) -> Iterator[str]:
    """Yield a temp path that is ``os.replace``d over ``path`` on clean exit.

    A writer that opened ``path`` itself would empty it before a single byte of
    the payload is validated. So the payload goes to a hidden temp file in the same directory (same filesystem, so the
    rename is atomic) and the target is replaced only once the write is known
    good: a rejected, failed or crashed write leaves any existing file
    byte-identical, and no reader ever observes a partial file at ``path``.

    An edit needs the permission to write ``path``, as one in its place does, and to
    make files beside it. Another one needs the latter only.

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
    if keep_gzip_body:
        require_editable(path, target)
    original_mode = stat.S_IMODE(target_stat.st_mode)
    wrapper = _body_wrapper(target) if gzip_gz and keep_gzip_body else None
    temp_path = _sibling_temp_path(target)
    finished, process = temp_path, os.getpid()
    try:
        yield temp_path
        only_in_process(process, f"The new {path}")
        finished = (
            _publishable_temp(temp_path, target, wrapper) if gzip_gz else temp_path
        )
        os.chmod(finished, original_mode)
        is_edit = keep_gzip_body
        with contextlib.nullcontext() if is_edit else another_file(target):
            publish(finished, target, replace=True)
    finally:
        _remove_own(process, {temp_path, finished})


def publish(path: str, target: str, *, replace: bool) -> None:
    """Give the finished file ``path`` the name ``target`` in one step.

    With ``replace``, a file at ``target`` goes; without it, a file there is a
    ``FileExistsError``. A directory, FIFO or device stays in any case.
    Readers find the old or the new file under ``target``, never neither and
    never a part of one. ``TORCHFITS_FSYNC=1`` makes it last through a power
    failure too. Then temp files that crashed writers left there are removed.
    """
    from torchfits import _native

    _native.publish_file(path, target, replace=replace, lasts=durable())
    _reclaim_stale_temps(os.path.dirname(target) or ".")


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


# ``_sibling_temp_path`` names; the 16 hex digits make a user file unlikely
# to match. ``.gz`` and ``.bz2`` are the wrapped variants from
# ``_publishable_temp``.
_TEMP_NAME = re.compile(r"\..+\.[0-9a-f]{16}\.tmp\.fits(?:\.gz|\.bz2)?\Z")
STALE_TEMP_AGE_S = 24 * 3600.0
_reclaimed_dirs: set[str] = set()


def _reclaim_stale_temps(directory: str) -> None:
    """Remove temp files a crashed or killed writer left in ``directory``.

    A crash mid-write leaves the hidden temp file; one while ``publish``
    replaces a file can leave the *old* file under the temp name. Neither is ever renamed again, so the first publish into a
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
    so publishing it is atomic). The writer creates the file itself.

    The temp file is always plain FITS (no '.gz' anywhere in its name) so header-card replay and checksums can reopen it
    for writing; ``_publishable_temp`` compresses it for a '.gz' target or a
    compressed file's edit.
    """
    target_dir = os.path.dirname(target) or "."
    stem = os.path.basename(target).replace(".gz", "-gz")
    # A 64-bit random name that nothing has created yet (the writers refuse to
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
    packed_path = temp_path + (".gz" if wrapper == "gzip" else ".bz2")
    if wrapper == "gzip":
        from torchfits import _native

        _native.pack_gzip(temp_path, packed_path)
    else:
        import bz2
        import shutil

        with _posix.open_file(temp_path) as src, bz2.open(packed_path, "wb") as dst:
            shutil.copyfileobj(src, dst)
    os.unlink(temp_path)
    return packed_path


@contextlib.contextmanager
def _atomic_create_target(
    path: str, *, replace: bool, gzip_gz: bool = True, target: Optional[str] = None
) -> Iterator[str]:
    """Yield a temp path published at ``path`` on clean exit, for a new file.

    The payload is written to a sibling temp file, so a failed write never
    creates -- or deletes -- anything at ``path``. With ``replace=False`` a file
    another writer created after the caller's existence check is never
    clobbered and raises ``FileExistsError`` instead.
    """
    target = os.path.realpath(path) if target is None else target
    temp_path = _sibling_temp_path(target)
    finished, process = temp_path, os.getpid()
    try:
        yield temp_path
        only_in_process(process, f"The new {path}")
        finished = _publishable_temp(temp_path, target) if gzip_gz else temp_path
        try:
            with another_file(target):
                publish(finished, target, replace=replace)
        except FileExistsError:
            raise already_exists(path) from None
    finally:
        _remove_own(process, {temp_path, finished})


def already_exists(path: str) -> FileExistsError:
    return FileExistsError(
        f"File '{path}' already exists. Use overwrite=True to overwrite."
    )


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


def require_editable(path: str, target: Optional[str] = None) -> None:
    """Raise :class:`FITSPermissionError` unless the user may write ``path``, and make
    the new file beside it that takes its place."""
    from .._errors import FITSPermissionError

    target = os.path.realpath(path) if target is None else target
    if not os.access(target, os.W_OK):
        raise FITSPermissionError(f"Cannot edit read-only FITS file: {path}")
    parent = os.path.dirname(target) or os.curdir
    if not os.access(parent, os.W_OK | os.X_OK):
        raise FITSPermissionError(
            f"Cannot edit {path}: this change makes a new file beside it, and you have "
            f"no permission to do that in {parent}"
        )


def _invalidate_written_target(path: str, target: Optional[str] = None) -> None:
    """Invalidate the caches a just-renamed temp file has made stale.

    ``path`` and its realpath are the two spellings a reader can hold a cached
    handle under, and they differ whenever the target is a symlink, so both are
    invalidated. Must be called *after* ``_atomic_replace_target``'s block
    exits; see there for why. ``target``: ``os.path.realpath(path)``, if known.
    """
    target = os.path.realpath(path) if target is None else target
    invalidate_path_caches(path)
    if target != path:
        invalidate_path_caches(target)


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
