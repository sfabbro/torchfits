"""Tiered, budgeted disk cache for fetched FITS files (internal).

Layout. Each managed cache directory (a *tier*) holds flat entries named
``<sha256(key)[:32]><suffix>`` -- the names earlier releases used, so existing
caches stay valid -- where ``key`` is the source's canonical, secret-free URI.
Beside an entry live its hidden sidecar ``.<name>.json`` (source URI, the
version it was fetched at, size, pin flag; its mtime is the LRU clock), its
lock ``.<name>.lock`` and, while a transfer runs, ``<name>[.<host>].partial``
plus ``.partial.meta`` (resume validators), or for a ``vos`` transfer the
``.<partial name>.work`` directory of its attempts (``_sources.base.work_root``).
An entry is identified by its source URI and validated against the source
version recorded in the sidecar; a filesystem copy is validated by its own
size and mtime (stamped with the source's, see :func:`file_entry_is_current`),
and a small FITS one has no sidecar unless pinned and no lock file of its own
(:func:`fill_small_file`).

Tiers. The *shared* tier is :func:`torchfits.cache.remote_cache_root`
(``TORCHFITS_REMOTE_CACHE`` or ``$TORCHFITS_CACHE_DIR/remote``): it persists
across jobs and may sit on a shared filesystem. The node-local *fast* tier is
``TORCHFITS_LOCAL_CACHE`` or, when unset, auto-detected: ``$SLURM_TMPDIR``, the
per-job ``$TMPDIR`` under PBS/LSF/SGE, or CANFAR's ``/scratch``. With a local
tier, a fetch lands in the shared tier once and is copied to the local tier;
reads use the local copy. A filesystem source is copied to the local tier
only. ``TORCHFITS_LOCAL_CACHE=off`` disables it.

Safety. A transfer writes a partial file under an exclusive ``flock`` on the
entry, so one process per node fetches and every other waits and then reuses
the result; except in the local tier, partial names carry the host name, so nodes
whose filesystem does not propagate ``flock`` never write one partial. A
payload is promoted with an atomic rename only after it is proven complete
(framing, FITS structure walk, ``DATASUM`` when present); a kill at any point
leaves the previous state or a resumable partial, never a corrupt entry.

Budget. ``TORCHFITS_CACHE_MAX_BYTES`` (``500G``, ``2T``, plain bytes) caps each
managed tier; after every promotion the least recently used unpinned entries
are evicted, after what killed programs have left. A full disk
(``ENOSPC``/``EDQUOT``) evicts and retries as long as that helps, then raises
:class:`CacheFullError`. ``TORCHFITS_OFFLINE=1`` serves cached entries and never
fetches.
"""

from __future__ import annotations

import errno
import fnmatch
import hashlib
import io
import json
import logging
import os
import secrets
import shutil
import stat as stat_module
import tempfile
import threading
import time
import urllib.parse
import zipfile
import zlib
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Collection, Iterator, TypeVar

try:
    import fcntl as _fcntl
except ImportError:  # e.g. Windows: isolation comes from unique temp names
    _fcntl = None  # type: ignore[assignment]

from torchfits import _posix
from torchfits._compression import WRAPPER_MAGIC, open_wrapped, wrapper_of
from torchfits._errors import FITSFormatError, TorchFitsError, TruncatedFITSError
from torchfits._fits_structure import FITS_BLOCK, FITS_CARD
from torchfits._fits_structure import FitsStructureError as _FitsStructureError
from torchfits._fits_structure import hdu_data_size as _hdu_data_size
from torchfits._fits_structure import walk_fits_hdus
from torchfits._sources import base as _base
from torchfits._sources.base import (
    CacheFullError,
    FetchResult,
    IntegrityError,
    OfflineError,
    Source,
    SourceVersion,
    is_disk_full,
    is_transient,
    redact_uri,
)
from torchfits.cache import remote_cache_root
from ._numpy import np

_log = logging.getLogger("torchfits.cache")

CancelCheck = Callable[[], None]
MakeDir = Callable[[Path], None]
Progress = Callable[[int], None]

# --------------------------------------------------------------------------
# Configuration (environment; ``torchfits.cache.set_cache_policy`` sets these).

_OFF = frozenset({"0", "off", "no", "false", "none", "disable", "disabled"})
_SIZE_UNITS = {
    "": 1,
    "B": 1,
    "K": 1024,
    "KB": 1024,
    "KIB": 1024,
    "M": 1024**2,
    "MB": 1024**2,
    "MIB": 1024**2,
    "G": 1024**3,
    "GB": 1024**3,
    "GIB": 1024**3,
    "T": 1024**4,
    "TB": 1024**4,
    "TIB": 1024**4,
}


def _walk_fits_hdus(handle: Any, size: int | None) -> int:
    """Walk a downloaded body: with no length to check against, a tail that
    is the start of ``XTENSION=`` was cut short, not padded with junk."""
    return walk_fits_hdus(handle, size, cut_header_prefix=True)


def parse_size(text: str | int | None) -> int | None:
    """``"500G"`` / ``"1.5T"`` / ``"1048576"`` -> bytes (binary units); None if blank."""
    if text is None:
        return None
    if isinstance(text, int):
        if text < 0:
            raise ValueError(f"size must be >= 0, got {text}")
        return text
    raw = str(text).strip().upper().replace(" ", "")
    if not raw:
        return None
    number = raw.rstrip("KMGTIB")
    unit = raw[len(number) :]
    if unit not in _SIZE_UNITS or not number:
        raise ValueError(f"cannot parse size {text!r} (use e.g. 500G, 2T, 1048576)")
    value = float(number)
    if value < 0:
        raise ValueError(f"size must be >= 0, got {text!r}")
    return int(value * _SIZE_UNITS[unit])


def max_bytes() -> int | None:
    """Per-tier budget from ``TORCHFITS_CACHE_MAX_BYTES`` (None: unlimited)."""
    raw = os.environ.get("TORCHFITS_CACHE_MAX_BYTES", "").strip()
    if not raw:
        return None
    try:
        return parse_size(raw)
    except ValueError:
        _log.warning("ignoring unusable TORCHFITS_CACHE_MAX_BYTES=%r", raw)
        return None


def offline() -> bool:
    if _base.env_snapshot(_OFFLINE_ENV)[0] is None:
        return False  # the common case, without decoding the environment
    return os.environ.get("TORCHFITS_OFFLINE", "").strip().lower() not in ("", *_OFF)


_OFFLINE_ENV = ("TORCHFITS_OFFLINE",)


def verify_datasum_enabled() -> bool:
    return os.environ.get("TORCHFITS_CACHE_VERIFY", "").strip().lower() not in _OFF


def require_online(display: str) -> None:
    if offline():
        raise OfflineError(
            errno.ENOENT,
            f"{display}: not in the torchfits cache and TORCHFITS_OFFLINE is set",
        )


# Fast-tier detection. Paths are module attributes so tests can redirect them.
_CANFAR_ARC = Path("/arc")
_CANFAR_SCRATCH = Path("/scratch")
_JOB_SCHEDULER_SENTINELS = ("PBS_JOBID", "LSB_JOBID", "SGE_JOB_ID")


def _writable_dir(path: Path) -> bool:
    return path.is_dir() and os.access(path, os.W_OK | os.X_OK)


_LOCAL_ENV = (
    "TORCHFITS_LOCAL_CACHE",
    "SLURM_TMPDIR",
    "TMPDIR",
    *_JOB_SCHEDULER_SENTINELS,
)
_local_memo: dict[tuple[Any, ...], tuple[Path | None, str]] = {}


def local_tier_root() -> tuple[Path | None, str]:
    """``(root, why)`` of the node-local fast tier, or ``(None, why-not)``.

    Memoized per environment snapshot: dataset items resolve through here,
    and the probe stats a few directories.
    """
    snapshot = (
        _base.env_snapshot(_LOCAL_ENV),
        str(_CANFAR_ARC),
        str(_CANFAR_SCRATCH),
    )
    hit = _local_memo.get(snapshot)
    if hit is not None:
        return hit
    result = _detect_local_tier_root()
    _local_memo[snapshot] = result
    return result


def _detect_local_tier_root() -> tuple[Path | None, str]:
    raw = os.environ.get("TORCHFITS_LOCAL_CACHE", "").strip()
    if raw.lower() in _OFF:
        return None, "TORCHFITS_LOCAL_CACHE=off"
    if raw:
        return Path(raw).expanduser(), "TORCHFITS_LOCAL_CACHE"
    slurm = os.environ.get("SLURM_TMPDIR", "").strip()
    if slurm and _writable_dir(Path(slurm)):
        return Path(slurm) / "torchfits-cache", "SLURM_TMPDIR"
    tmpdir = os.environ.get("TMPDIR", "").strip()
    if (
        tmpdir
        and any(os.environ.get(v) for v in _JOB_SCHEDULER_SENTINELS)
        and Path(tmpdir).resolve() != Path("/tmp")
        and _writable_dir(Path(tmpdir))
    ):
        return Path(tmpdir) / "torchfits-cache", "job TMPDIR"
    if _CANFAR_ARC.is_dir() and _writable_dir(_CANFAR_SCRATCH):
        return _CANFAR_SCRATCH / "torchfits-cache", "CANFAR /scratch"
    return None, "no node-local storage detected"


@dataclass(frozen=True)
class Tier:
    """One managed cache directory."""

    root: Path
    kind: str  # "local" | "shared" | "dir" (an explicit cache_dir)
    max_bytes: int | None = None


_TIER_ENV = (
    "TORCHFITS_CACHE_MAX_BYTES",
    "TORCHFITS_REMOTE_CACHE",
    "TORCHFITS_CACHE_DIR",
    "XDG_CACHE_HOME",
    "HOME",
    *_LOCAL_ENV,
)
_tiers_memo: dict[tuple[Any, ...], tuple[Tier, ...]] = {}


def tiers() -> list[Tier]:
    """Managed tiers, fastest first: ``[local?, shared]``.

    Memoized per environment snapshot: every fetch asks several times
    (partial name, upstream tier, budget), and each answer otherwise costs
    a dozen environment lookups and path constructions.
    """
    snapshot = (
        _base.env_snapshot(_TIER_ENV),
        str(_CANFAR_ARC),
        str(_CANFAR_SCRATCH),
    )
    hit = _tiers_memo.get(snapshot)
    if hit is not None:
        return list(hit)
    budget = max_bytes()
    shared = Tier(remote_cache_root(), "shared", budget)
    local_root, _why = local_tier_root()
    out: tuple[Tier, ...]
    if local_root is not None and not _same_dir(local_root, shared.root):
        out = (Tier(local_root, "local", budget), shared)
    else:
        out = (shared,)
    if len(_tiers_memo) > 64:
        _tiers_memo.clear()
    _tiers_memo[snapshot] = out
    return list(out)


_same_dir_memo: dict[tuple[str, str], bool] = {}


def _same_dir(a: Path, b: Path) -> bool:
    """*a* and *b* name one directory (memoized: every fetch asks which tier
    its entry is in several times, and each answer costs two ``realpath``)."""
    key = (str(a), str(b))
    hit = _same_dir_memo.get(key)
    if hit is not None:
        return hit
    try:
        same = a.resolve() == b.resolve()
    except OSError:
        return a == b
    if len(_same_dir_memo) > 4096:
        _same_dir_memo.clear()
    _same_dir_memo[key] = same
    return same


def tier_of(path: Path) -> Tier | None:
    parent = path.parent
    for tier in tiers():
        if _same_dir(parent, tier.root):
            return tier
    return None


# --------------------------------------------------------------------------
# Counters (merged into torchfits.cache.get_cache_stats()).

_stats: dict[str, float] = {
    "remote_hits": 0,
    "remote_misses": 0,
    "remote_fetches": 0,
    "remote_bytes_fetched": 0,
    "remote_fetch_seconds": 0.0,
    "remote_ttfb_seconds": 0.0,
    "remote_retries": 0,
    "remote_errors": 0,
    "remote_evictions": 0,
    "decoded_hits": 0,
    "decoded_derivations": 0,
}
# Per source (scheme://host): [transfers, bytes, seconds, ttfb sum, ttfb n].
# Written once per transfer (never on a cache hit), so the lock is never on a
# warm read's path.
_sources: dict[str, list[float]] = {}
_stats_lock = threading.Lock()


def count(name: str, amount: float = 1) -> None:
    with _stats_lock:
        _stats[name] = _stats.get(name, 0) + amount


def source_label(key: str) -> str:
    """``scheme://host[:port]`` of a cache key (never a path or credential);
    ``"file"`` for filesystem sources."""
    try:
        parts = urllib.parse.urlsplit(key)
        if parts.scheme in ("", "file"):
            return "file"
        host = parts.hostname or ""
        port = f":{parts.port}" if parts.port else ""
    except ValueError:
        return "unknown"
    return f"{parts.scheme}://{host}{port}"


def record_transfer(
    key: str,
    display: str,
    nbytes: int,
    seconds: float,
    *,
    ttfb: float | None = None,
    what: str = "fetched",
) -> None:
    """Account one completed transfer (a whole object or a byte range) under
    the :func:`source_label` of its cache *key*, and log it at ``DEBUG``
    (*display* is the redacted URI)."""
    label = source_label(key)
    with _stats_lock:
        row = _sources.get(label)
        if row is None:
            row = _sources[label] = [0, 0, 0.0, 0.0, 0]
        row[0] += 1
        row[1] += nbytes
        row[2] += seconds
        if ttfb is not None:
            row[3] += ttfb
            row[4] += 1
    if _log.isEnabledFor(logging.DEBUG):
        rate = nbytes / seconds / 1e6 if seconds > 0 else float("inf")
        first = "" if ttfb is None else f", first byte {ttfb * 1e3:.1f} ms"
        _log.debug(
            "%s %s: %d bytes in %.3f s (%.1f MB/s%s)",
            what,
            display,
            nbytes,
            seconds,
            rate,
            first,
        )


def evictions() -> int:
    """How many entries the budget has cost so far in this process."""
    return int(_stats["remote_evictions"])


def stats() -> dict[str, Any]:
    with _stats_lock:
        out: dict[str, Any] = dict(_stats)
        rows = {label: list(row) for label, row in _sources.items()}
    out["remote_sources"] = {
        label: {
            "transfers": int(n),
            "bytes": int(nbytes),
            "seconds": seconds,
            "bytes_per_second": nbytes / seconds if seconds > 0 else 0.0,
            "mean_ttfb_seconds": ttfb / n_ttfb if n_ttfb else None,
        }
        for label, (n, nbytes, seconds, ttfb, n_ttfb) in sorted(rows.items())
    }
    return out


def reset_stats() -> None:
    with _stats_lock:
        for name in _stats:
            _stats[name] = 0
        _sources.clear()


# --------------------------------------------------------------------------
# Names.


def entry_name(key: str) -> str:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
    suffix = Path(key.split("?", 1)[0]).suffix or ".fits"
    if len(suffix) > 16:
        suffix = ".fits"
    return f"{digest}{suffix}"


def entry_path(key: str, root: Path) -> Path:
    return root / entry_name(key)


def sidecar_path(entry: Path) -> Path:
    return entry.parent / f".{entry.name}.json"


def lock_path(entry: Path) -> Path:
    return entry.parent / f".{entry.name}.lock"


_HOST_TOKEN = _base.HOST_TOKEN


def partial_path(entry: Path) -> Path:
    """In-flight download file for *entry*.

    Shared canonical name under the cross-process lock so later processes
    can resume an interrupted transfer. It has the name of the host, as the
    filesystem may not carry ``flock`` between nodes, except in the node-local
    tier. Unique per-attempt names where no lock primitive exists (no
    ``fcntl``, or a filesystem that refuses ``flock``).
    """
    if _fcntl is not None and str(entry.parent) not in _lockless_dirs:
        tier = tier_of(entry)
        if _HOST_TOKEN and (tier is None or tier.kind != "local"):
            return entry.with_suffix(entry.suffix + f".{_HOST_TOKEN}.partial")
        return entry.with_suffix(entry.suffix + ".partial")
    token = f"{os.getpid()}.{threading.get_ident():x}"
    return entry.with_suffix(entry.suffix + f".{token}.partial")


def begins_like_an_entry(name: str) -> bool:
    """As the names of entries, of their parts and of what stands beside them do."""
    digits, dot = name[:32], name[32:33]
    return dot == "." and len(name) > 33 and not set(digits) - set("0123456789abcdef")


def entry_of_partial(name: str) -> str:
    """The entry of ``<digest>.<suffix>[.<host>].partial``. The suffix of a decoded one
    has two parts (``.decoded.fits``, ``.phys.tfblocks``)."""
    parts = name.split(".")
    return ".".join(parts[: 3 if parts[1] in ("decoded", "phys", "stored") else 2])


def is_entry_name(name: str) -> bool:
    return begins_like_an_entry(name) and not name.endswith((".partial", ".meta"))


# --------------------------------------------------------------------------
# Locks.

# Directories whose filesystem refused flock (see _sources.base.
# flock_unsupported): entries there use per-attempt partial names.
_lockless_dirs: set[str] = set()


def _lockless(entry: Path) -> bool:
    return _fcntl is None or str(entry.parent) in _lockless_dirs


def _knows_its_files(folder: Path) -> bool:
    """Whether the file system of *folder* says that a file that is open and the one of
    its name are the same. Its locks are of no use otherwise."""
    entry = folder / f"{os.urandom(16).hex()}.fits"  # nobody else removes this one
    fd = _open_lock(entry)
    try:
        return not _base.is_removed(fd, lock_path(entry))
    finally:
        _base.close_lock_file(_fcntl, fd)
        lock_path(entry).unlink(missing_ok=True)


_T = TypeVar("_T")

_LOCK_FLAGS = os.O_CREAT | os.O_RDWR | _base.O_NOFOLLOW | _base.O_CLOEXEC
_NEW_FILE_FLAGS = (
    os.O_WRONLY | os.O_CREAT | os.O_EXCL | _base.O_NOFOLLOW | _base.O_CLOEXEC
)
_thread_locks: dict[str, threading.Lock] = {}
_thread_locks_guard = threading.Lock()
#: The file of each lock that this process holds, by the path of its entry.
_held: dict[str, int] = {}
#: How often an entry is begun again that somebody removes while it is filled.
MOST_NEW_ENTRIES = 4


class HeldLock:
    """An acquired :func:`entry_lock`, releasable from any thread.

    A batch fetches a small object under the entry lock on a transfer thread
    and hands the body -- lock still held -- to the one thread that promotes
    it (:func:`promote_small`).
    """

    __slots__ = ("_lock", "_fd", "_entry")

    def __init__(self, lock: threading.Lock, fd: int | None, entry: str) -> None:
        self._lock: threading.Lock | None = lock
        self._fd = fd
        self._entry = entry
        if fd is not None:
            _held[entry] = fd

    def release(self) -> None:
        fd, self._fd = self._fd, None
        if fd is not None:
            _held.pop(self._entry, None)
            _base.close_lock_file(_fcntl, fd)
        lock, self._lock = self._lock, None
        if lock is not None:
            lock.release()


def _open_lock(entry: Path) -> int:
    """The file of the lock of *entry*. Others can use it as far as the umask allows it,
    and a user who may only read it can still take the lock on most file systems."""
    path = lock_path(entry)
    try:
        return _base.open_lock_file(path, _LOCK_FLAGS, 0o666)
    except PermissionError as error:
        flags = os.O_RDONLY | _base.O_NOFOLLOW | _base.O_CLOEXEC
        try:
            fd = _base.open_lock_file(path, flags, 0)
        except OSError:
            pass
        else:
            try:
                _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno == errno.EBADF:  # NFS wants one that is open for writing
                    _base.close_lock_file(_fcntl, fd)
                    raise error from exc
            return fd  # which the caller locks, or waits for
        raise


def acquire_entry_lock(entry: Path, make_dir: MakeDir | None = None) -> HeldLock:
    """Take :func:`entry_lock` without a ``with`` block (see :class:`HeldLock`)."""
    with _thread_locks_guard:
        lock = _thread_locks.setdefault(str(entry), threading.Lock())
    lock.acquire()
    try:
        left = _base.MOST_NEW_LOCKS
        while not _lockless(entry):
            path = lock_path(entry)

            def open_lock() -> int:
                _ensure_dir(entry.parent, make_dir)
                return _open_lock(entry)

            fd = with_room(entry, open_lock)
            try:
                locked = _base.flock_exclusive(_fcntl, fd, path)
                # The file can go away while this process waits for the lock. The next
                # process makes a new one, whose lock is free.
                is_there = not _base.is_removed(fd, path)
            except BaseException:
                _base.close_lock_file(_fcntl, fd)
                raise
            if locked and is_there:
                return HeldLock(lock, fd, str(entry))
            _base.close_lock_file(_fcntl, fd)
            left -= 1
            if not locked:
                _lockless_dirs.add(str(entry.parent))
            elif not left:
                if not _knows_its_files(entry.parent):
                    _lockless_dirs.add(str(entry.parent))
                    break
                _log.warning(
                    "others remove %s again and again: this process goes on without "
                    "that lock, and writes a file of its own",
                    path,
                )
                break
        return HeldLock(lock, None, str(entry))
    except BaseException:
        lock.release()
        raise


@contextmanager
def entry_lock(entry: Path, make_dir: MakeDir | None = None) -> Iterator[None]:
    """Exclusive in-process and cross-process lock on *entry* (``flock``).

    Only one writer at a time may touch an entry's partial file; every other
    process either finds the finished entry after acquiring the lock or joins
    the in-flight transfer. On platforms without ``fcntl`` (Windows) only the
    thread lock applies and writer isolation comes from unique temp names.
    """
    held = acquire_entry_lock(entry, make_dir)
    try:
        yield
    finally:
        held.release()


class EntryRemoved(FileNotFoundError, TorchFitsError):
    """Somebody has removed the files of an entry while it was filled."""


def begin_again_if_removed(entry: Path, fill_it: Callable[[], _T]) -> _T:
    """``fill_it()``, which takes the lock of *entry* and fills it. Once more, if somebody
    removes its files or the whole folder in the meantime: the lock goes with them."""
    for left in reversed(range(MOST_NEW_ENTRIES)):
        try:
            return fill_it()
        except FileNotFoundError as exc:
            is_of_entry = isinstance(exc, EntryRemoved) or (
                exc.errno == errno.ENOENT and entry.name in str(exc.filename)
            )
            if not left or not is_of_entry:
                raise
            _log.info("%s was removed while it was filled", entry)
    raise AssertionError("unreachable")


def check_lock(entry: Path) -> None:
    """Raise :class:`EntryRemoved` if the file of the lock is gone that this process holds
    for *entry*. Another process can hold a new one then, and write the same files."""
    fd = _held.get(str(entry))
    if fd is not None and _base.is_removed(fd, lock_path(entry)):
        raise EntryRemoved(errno.ENOENT, "removed while it was filled", str(entry))


def _reset_thread_locks_in_child() -> None:
    # A forked child (a DataLoader worker) inherits these locks in whatever
    # state the parent's threads held them, e.g. mid-prefetch: a held one
    # would block the child forever. The child has no such threads; start
    # with fresh locks (the cross-process flock still serialises writers).
    global _thread_locks_guard, _stats_lock, _verified_lock
    _thread_locks_guard = threading.Lock()
    _thread_locks.clear()
    _known_tiers.clear()
    _held.clear()
    _stats_lock = threading.Lock()
    _verified_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_thread_locks_in_child)


def _try_entry_lock(entry: Path, *, goes: bool = False) -> int | None:
    """Non-blocking flock for eviction; ``None`` when someone holds it. *goes* says that
    the caller removes the entry, and then the file of the lock in any case."""
    if _lockless(entry):
        return -1
    try:
        try:
            fd = _open_lock(entry)
        except OSError as exc:
            if not goes:
                raise
            _base.lock_file_without_room(lock_path(entry), entry, exc)
            fd = _open_lock(entry)
    except OSError:
        return None
    try:
        _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
    except OSError as exc:
        _base.close_lock_file(_fcntl, fd)
        if _base.flock_unsupported(exc, entry.parent):
            _lockless_dirs.add(str(entry.parent))
            return -1
        return None
    if _base.is_removed(fd, lock_path(entry)):  # another process can have the new one
        _base.close_lock_file(_fcntl, fd)
        return None
    return fd


def _release(fd: int | None) -> None:
    if fd is not None and fd >= 0:
        _base.close_lock_file(_fcntl, fd)


def _mkdir(directory: Path) -> None:
    _posix.make_folder(directory)


def _ensure_dir(directory: Path, make_dir: MakeDir | None) -> None:
    """*make_dir(directory)*, skipped for the default ``mkdir`` once this
    process saw the directory exist (every entry of a tier shares it); a
    caller's own *make_dir* (a cancellable scope) always runs."""
    if make_dir is not None:
        make_dir(directory)
        return
    key = str(directory)
    if key in _known_dirs and os.path.isdir(key):
        return
    _mkdir(directory)
    _base.check_cache_dir(directory)
    if len(_known_dirs) > 4096:
        _known_dirs.clear()
    _known_dirs.add(key)


_known_dirs: set[str] = set()


def _unlink(path: str | Path) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


# --------------------------------------------------------------------------
# Payload validation (complete FITS, DATASUM).

# Leading bytes of a FITS body: a primary header, or a whole-file compression
# wrapper (not an HTML error page).
FITS_PAYLOAD_MAGIC = (b"SIMPLE  =", *WRAPPER_MAGIC)


def looks_like_fits_payload(path: Path) -> bool:
    try:
        with _posix.open_file(path) as handle:
            head = handle.read(9)
    except OSError:
        return False
    return head.startswith(FITS_PAYLOAD_MAGIC)


@contextmanager
def _open_fits_body(path: Path, head: bytes) -> Iterator[Any]:
    """Yield the decompressed stream of a gzip/bzip2/pkzip *path*, else ``None``.

    *head* is the file's leading bytes; a zip yields its first member.
    """
    wrapper = wrapper_of(head)
    if wrapper == "zip":
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            if not members:
                raise _FitsStructureError("empty zip archive")
            with archive.open(members[0]) as stream:
                yield stream
        return
    unwrapped = open_wrapped(path, wrapper)
    if unwrapped is None:
        yield None
        return
    with unwrapped:
        yield unwrapped


def verify_fits_payload(path: Path, *, framed: bool) -> None:
    """Raise :class:`_FitsStructureError` unless *path* is a complete payload.

    A plain FITS body is always walked (a header-only scan with seeks). A
    compressed body is decompressed and walked only when the transfer had
    no length framing (*framed* false): a gzip/bzip2/pkzip stream that ends
    early fails its end-of-stream / CRC check; Unix ``compress`` and
    ``pack`` carry no such check and are refused as unverifiable.
    """
    with _posix.open_file(path) as handle:
        head = handle.read(9)
        if head.startswith(b"SIMPLE  ="):
            handle.seek(0)
            _walk_fits_hdus(handle, os.fstat(handle.fileno()).st_size)
            return
    if framed:
        return
    try:
        with _open_fits_body(path, head) as stream:
            if stream is not None:
                _walk_fits_hdus(stream, None)
                while stream.read(1 << 20):
                    pass
                return
    except (EOFError, OSError, zlib.error, zipfile.BadZipFile) as exc:
        raise _FitsStructureError(
            f"compressed stream is incomplete or corrupt ({exc})"
        ) from exc
    raise _FitsStructureError(
        "compression format carries no integrity check, so a body without "
        "Content-Length cannot be verified"
    )


def _datasum_value(raw: bytes | None) -> int | None:
    if raw is None:
        return None
    text = raw.split(b"/", 1)[0].strip().strip(b"'").strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _ones_complement_sum(handle: Any, offset: int, length: int) -> int:
    """32-bit ones' complement sum of *length* bytes (zero-padded to 2880)."""
    total = 0
    remaining = length
    pos = offset
    step = 64 * 1024 * 1024
    tail = b""
    while remaining > 0:
        handle.seek(pos)
        chunk = handle.read(min(step, remaining))
        if not chunk:
            break
        pos += len(chunk)
        remaining -= len(chunk)
        data = tail + chunk
        cut = len(data) - len(data) % 4
        tail = data[cut:]
        if cut:
            total += int(np.frombuffer(data[:cut], dtype=">u4").sum(dtype=np.uint64))
    if tail:
        total += int.from_bytes(tail.ljust(4, b"\0"), "big")
    while total >> 32:
        total = (total & 0xFFFFFFFF) + (total >> 32)
    return total


def check_datasums(path: Path) -> str:
    """``"ok"`` / ``"absent"`` / ``"not-fits"`` / ``"unchecked"``; raise
    IntegrityError on mismatch.

    Every HDU whose header carries a non-blank ``DATASUM`` has its data unit
    (with its fill to the 2880-byte record) summed and compared. A gzip,
    bzip2 or pkzip body is decompressed first (``"not-fits"`` when it holds
    no FITS); one compressed otherwise (Unix compress, pack, LZH) is
    ``"unchecked"``.
    """
    with _posix.open_file(path) as handle:
        head = handle.read(9)
        if head.startswith(b"SIMPLE  ="):
            return _check_datasums_handle(handle, os.fstat(handle.fileno()).st_size)
    try:
        with _open_fits_body(path, head) as stream:
            if stream is None:
                return "not-fits" if wrapper_of(head) is None else "unchecked"
            if not stream.read(9).startswith(b"SIMPLE  ="):
                return "not-fits"
            # Unknown decompressed size: the walk stops at the last HDU.
            return _check_datasums_handle(stream, 1 << 62)
    except (EOFError, zlib.error, zipfile.BadZipFile) as exc:
        raise _FitsStructureError(
            f"compressed stream is incomplete or corrupt ({exc})"
        ) from exc


def _check_datasums_handle(handle: Any, size: int) -> str:
    """:func:`check_datasums` on an open plain-FITS *handle* of *size* bytes."""
    pos = 0
    index = 0
    checked = 0
    while pos < size:
        handle.seek(pos)
        block = handle.read(FITS_BLOCK)
        if index > 0 and not block.startswith(b"XTENSION="):
            break
        cards: dict[str, bytes] = {}
        header_len = 0
        found_end = False
        while block and not found_end:
            for off in range(0, len(block) - FITS_CARD + 1, FITS_CARD):
                card = block[off : off + FITS_CARD]
                key = card[:8].rstrip().decode("ascii", "replace")
                if key == "END":
                    found_end = True
                    break
                if card[8:10] == b"= " and key not in cards:
                    cards[key] = card[10:]
            header_len += FITS_BLOCK
            if not found_end:
                block = handle.read(FITS_BLOCK)
        if not found_end:
            break
        data_size = _hdu_data_size(cards, index == 0)
        padded = data_size + (-data_size % FITS_BLOCK)
        expected = _datasum_value(cards.get("DATASUM"))
        if expected is not None:
            got = _ones_complement_sum(handle, pos + header_len, padded)
            if got != expected:
                raise IntegrityError(
                    errno.EIO,
                    f"HDU {index}: DATASUM mismatch (header {expected}, "
                    f"data sums to {got})",
                )
            checked += 1
        pos += header_len + padded
        index += 1
    return "ok" if checked else "absent"


# Entries already checked by entry_is_complete, keyed by path with the
# (size, mtime_ns) they had then, so the header walk runs once.
_verified: dict[str, tuple[int, int]] = {}
_verified_lock = threading.Lock()


# torchfits only ever creates, replaces (rename) or removes entries, never
# rewrites one in place, so while a tier directory's own (inode, mtime) is
# unchanged, no entry in it was replaced or removed. Warm epochs check that
# once per directory and second instead of stat-ing every file. Another
# program can still cut an entry short in place; datasets._read_item then
# resolves it again when its read fails (GitHub #298).
_DIR_RECHECK_S = 1.0
_dir_sigs: dict[str, tuple[tuple[int, int] | None, float]] = {}
# Entry -> (its directory, the directory signature under which it was last
# found unchanged). Every removal from _verified removes the entry here too.
_quiet_since: dict[str, tuple[str, tuple[int, int]]] = {}


def _dir_sig(directory: str) -> tuple[int, int] | None:
    """``(st_ino, st_mtime_ns)`` of *directory*, re-read at most once a second."""
    now = time.monotonic()
    hit = _dir_sigs.get(directory)
    if hit is not None and now - hit[1] < _DIR_RECHECK_S:
        return hit[0]
    try:
        st = os.stat(directory)
        sig: tuple[int, int] | None = (st.st_ino, st.st_mtime_ns)
    except OSError:
        sig = None
    if len(_dir_sigs) > 1024:
        _dir_sigs.clear()
    _dir_sigs[directory] = (sig, now)
    return sig


def is_verified(dest: Path | str) -> bool:
    """*dest* was proven complete by this process and is unchanged since
    (same size and mtime): one ``stat``, no read."""
    key = os.fspath(dest)
    stamp = _verified.get(key)
    if stamp is None:
        return False
    try:
        st = os.stat(key)
    except OSError:
        return False
    return stamp == (st.st_size, st.st_mtime_ns)


def quietly_verified(dest: Path | str) -> bool:
    """:func:`is_verified`, without the ``stat`` while *dest*'s directory has
    not changed since the entry was last found unchanged (see
    :func:`_dir_sig`): one ``stat`` of the directory a second, not one per
    entry. An entry removed in that second, or cut short in place at any
    time, is still answered verified; its reader then fails to read it and
    resolves it again."""
    key = os.fspath(dest)
    quiet = _quiet_since.get(key)
    if quiet is not None and _dir_sig(quiet[0]) == quiet[1]:
        return True
    if key not in _verified:
        return False
    directory = os.path.dirname(key)
    sig = _dir_sig(directory)
    if not is_verified(key):
        return False
    if sig is not None:
        if len(_quiet_since) > 65536:
            _quiet_since.clear()
        _quiet_since[key] = (directory, sig)
    return True


def probably_cached(dest: Path | str) -> bool:
    """Cheap hint that *dest* is a complete entry, for look-ahead prefetch
    (a wrong answer only costs a missed prefetch): :func:`quietly_verified`,
    else a ``stat`` of the file."""
    return quietly_verified(dest) or os.path.isfile(os.fspath(dest))


def forget_verified(dest: Path | str) -> None:
    """Drop *dest* from this process's verified entries (it vanished)."""
    key = os.fspath(dest)
    with _verified_lock:
        _verified.pop(key, None)
        _quiet_since.pop(key, None)
    _dir_sigs.pop(os.path.dirname(key), None)


def entry_is_complete(dest: Path) -> bool:
    """Cheap re-check of an existing entry (plain FITS header walk).

    Compressed entries are only checked for their magic: decompressing on
    every resolve would cost a full read of the file.
    """
    try:
        stat = dest.stat()
    except OSError:
        return False
    stamp = (stat.st_size, stat.st_mtime_ns)
    key = str(dest)
    with _verified_lock:
        if _verified.get(key) == stamp:
            return True
    if not looks_like_fits_payload(dest):
        return False
    try:
        verify_fits_payload(dest, framed=True)
    except _FitsStructureError as exc:
        _log.warning("cached copy %s is incomplete: %s", dest, exc)
        return False
    except OSError:
        return False
    with _verified_lock:
        _verified[key] = stamp
    return True


# --------------------------------------------------------------------------
# Sidecars and the LRU clock.


def read_sidecar(entry: Path) -> dict[str, Any]:
    """*entry*'s metadata (``{}`` when its sidecar is missing or unreadable)."""
    try:
        with _posix.open_file(sidecar_path(entry)) as handle:
            data = json.loads(handle.read())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_json_atomic(path: str, data: Any) -> None:
    """Write *data* as JSON to *path* by a temporary file and a rename: every
    byte written (a short write never reaches *path*), synced in durable mode,
    and the temporary file removed on any failure."""
    tmp = f"{path}.{secrets.token_hex(8)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _base.O_NOFOLLOW | _base.O_CLOEXEC
    view = memoryview(json.dumps(data, sort_keys=True).encode())
    try:
        fd = _posix.open(tmp, flags, 0o644)
        try:
            while view:
                view = view[os.write(fd, view) :]
            if _base.durable():
                os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
    except BaseException:
        _unlink(tmp)
        raise


# The sidecar this thread last wrote for a fetched entry (fresh_sidecar).
_fresh = threading.local()


def fresh_sidecar(entry: Path) -> dict[str, Any] | None:
    """The sidecar this thread just wrote for *entry* when it fetched it, so
    a caller recording the fetch need not read it back; else ``None``.

    The record is this thread's last fetch, which may be an older copy of
    *entry*: another thread can have fetched it again since. It counts only
    while the entry is the file it describes (same size and mtime)."""
    last = getattr(_fresh, "entry", None)
    _fresh.entry = None
    if last is None or last[0] != str(entry):
        return None
    try:
        st = os.stat(last[0])
    except OSError:
        return None
    if last[1] != (st.st_size, st.st_mtime_ns):
        return None
    return dict(last[2])


def write_sidecar(entry: Path, data: dict[str, Any], *, fresh: bool = False) -> None:
    """Write *entry*'s sidecar atomically (temporary file and rename).

    *fresh*: the entry was just promoted under its lock and has no sidecar
    yet, so it is written in place -- a reader racing the write sees no
    sidecar or an unparsable one, both read as "no metadata", exactly as
    before it existed -- saving a rename per fetched file.
    """
    target = str(sidecar_path(entry))
    body = json.dumps(data, sort_keys=True).encode()
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _base.O_NOFOLLOW | _base.O_CLOEXEC
    if fresh:
        # In place only when nothing is there yet: never truncate (or follow)
        # a file planted at the sidecar's name in a shared directory.
        try:
            fd = _posix.open(target, flags, 0o644)
        except FileExistsError:
            fresh = False
        except OSError as exc:
            _log.debug("could not write cache sidecar for %s: %s", entry, exc)
            return
        else:
            try:
                view = memoryview(body)
                while view:
                    view = view[os.write(fd, view) :]
            except OSError as exc:
                # A full disk: no half sidecar (it would read as "no
                # metadata" anyway); the entry itself is complete and valid.
                _log.debug("could not write cache sidecar for %s: %s", entry, exc)
                _unlink(target)
            finally:
                os.close(fd)
            return
    try:
        _write_json_atomic(target, data)
    except OSError as exc:
        # The sidecar is bookkeeping: an entry without one is still valid.
        _log.debug("could not write cache sidecar for %s: %s", entry, exc)


_TOUCH_INTERVAL = 60.0
_touched: dict[str, float] = {}


def touch(entry: Path | str) -> None:
    """Mark *entry* recently used, at most once a minute: its sidecar's
    mtime, or a bare entry's access time (its mtime is the version stamp of
    a filesystem copy, see :func:`file_entry_is_current`)."""
    now = time.monotonic()
    key = os.fspath(entry)
    last = _touched.get(key)
    if last is not None and now - last < _TOUCH_INTERVAL:
        return
    _touched[key] = now
    side = sidecar_path(Path(key))
    try:
        if side.exists():
            os.utime(side)
        else:
            os.utime(key, ns=(time.time_ns(), os.stat(key).st_mtime_ns))
    except OSError:
        pass


@dataclass
class EntryInfo:
    """One cache entry as ``torchfits cache ls`` shows it."""

    path: Path
    tier: str
    size: int
    last_used: float
    uri: str | None = None
    pinned: bool = False
    version: SourceVersion | None = None
    fetched: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def age_key(self) -> tuple[float, float]:
        """Sorts entries from the least recently used one to the newest."""
        return self.last_used, _time_of_making(self.extra)


def _time_of_making(meta: dict[str, Any]) -> float:
    """A file system moves its clock in steps of some milliseconds, or even seconds. The
    time that the sidecar names tells apart entries that were made within one step."""
    made = meta.get("derived", meta.get("fetched"))
    return made if isinstance(made, (int, float)) else 0.0


def list_entries(tier: Tier) -> list[EntryInfo]:
    out: list[EntryInfo] = []
    try:
        scan = list(os.scandir(tier.root))
    except OSError:
        return out
    names = {item.name for item in scan}
    for item in scan:
        if not is_entry_name(item.name):
            continue
        try:
            if not item.is_file(follow_symlinks=False):
                continue
            st = item.stat(follow_symlinks=False)
        except OSError:
            continue
        entry = Path(item.path)
        last_used = st.st_atime  # a bare entry's clock (see touch)
        meta: dict[str, Any] = {}
        if f".{item.name}.json" in names:  # no failed open per bare entry
            meta = read_sidecar(entry)
            try:
                last_used = sidecar_path(entry).stat().st_mtime
            except OSError:
                pass
        out.append(
            EntryInfo(
                path=entry,
                tier=tier.kind,
                size=st.st_size,
                last_used=last_used,
                uri=meta.get("uri") if isinstance(meta.get("uri"), str) else None,
                pinned=bool(meta.get("pinned")),
                version=SourceVersion.from_json(meta.get("version")),
                fetched=meta.get("fetched")
                if isinstance(meta.get("fetched"), (int, float))
                else None,
                extra=meta,
            )
        )
    return out


def _least_recently_used(tier: Tier) -> Iterator[tuple[Path, int]]:
    """The entries of *tier* in the order in which they go, with their sizes.

    :func:`list_entries` reads all sidecars, which takes a second for 30,000 entries on a
    local disk. This one reads those of entries with the same time only.
    """
    stats = {}
    try:
        for item in os.scandir(tier.root):
            name = item.name
            if is_entry_name(name) or name[:1] == "." and name.endswith(".json"):
                with suppress(OSError):
                    stats[name] = item.stat(follow_symlinks=False)
    except OSError:
        pass
    at_time: dict[float, list[tuple[Path, int]]] = {}
    for name, st in stats.items():
        if name[:1] != "." and stat_module.S_ISREG(st.st_mode):
            side = stats.get(f".{name}.json")
            last_used = st.st_atime if side is None else side.st_mtime
            at_time.setdefault(last_used, []).append((tier.root / name, st.st_size))
    for last_used in sorted(at_time):
        entries = at_time[last_used]
        if len(entries) > 1:
            entries.sort(key=lambda entry: _time_of_making(read_sidecar(entry[0])))
        yield from entries


def tier_usage(tier: Tier) -> int:
    """Bytes held by entries and in-flight partials of *tier*."""
    total = 0
    try:
        scan = list(os.scandir(tier.root))
    except OSError:
        return 0
    for item in scan:
        if item.name.startswith("."):
            # A vos download's attempts (_base.work_root) hold its partial.
            if item.name.endswith(_base.WORK_SUFFIX):
                total += _base.tree_bytes(item.path)
            continue
        if len(item.name) < 33:
            continue
        try:
            if item.is_file(follow_symlinks=False):
                total += item.stat(follow_symlinks=False).st_size
        except OSError:
            pass
    return total


#: After so many seconds without a new byte, a transfer of another computer counts as
#: over. If it goes on after all, it notices that its file is gone, and begins again.
_SILENCE = 60.0


def _partials(tier: Tier) -> Iterator[tuple[Path, os.stat_result]]:
    """The files and folders of unfinished transfers."""
    try:
        scan = list(os.scandir(tier.root))
    except OSError:
        return
    for item in scan:
        work = item.name.startswith(".") and item.name.endswith(_base.WORK_SUFFIX)
        name = item.name.removeprefix(".") if work else item.name
        if begins_like_an_entry(name) and (work or name.endswith(".partial")):
            try:
                yield Path(item.path), item.stat(follow_symlinks=False)
            except OSError:
                pass


def is_quiet(path: str | Path, seconds: float | None = None) -> bool:
    """Whether nothing has been written for so long, neither into the file *path* nor
    into a file of the folder *path*. What is not there any more is not quiet.

    A copy gets the time of its original before it is complete, so the time of the last
    change counts as well, which nobody can set.
    """
    seconds = _SILENCE if seconds is None else seconds
    newest = _last_change(path)
    if newest is None:
        return False
    age = time.time() - newest
    return age >= seconds and age - _ahead_of(os.path.dirname(path)) >= seconds


#: When the clock of a folder was looked at, and how far this one was ahead of it.
_clocks: dict[str, tuple[float, float]] = {}


def _ahead_of(folder: str) -> float:
    """Seconds by which the clock of this computer is ahead of the one that gives the
    files in *folder* their times, which can be that of a server."""
    now = time.monotonic()
    looked, ahead = _clocks.get(folder, (now - 1000, 0.0))
    if now - looked > 60:
        try:
            with tempfile.TemporaryFile(dir=folder) as new:
                ahead = time.time() - os.fstat(new.fileno()).st_mtime
        except OSError:
            ahead = 0.0
        if len(_clocks) > 100:
            _clocks.clear()
        _clocks[folder] = now, ahead
    return ahead


def _last_change(path: str | Path) -> float | None:
    try:
        st = os.lstat(path)
    except OSError:
        return None
    # On Windows, st_ctime is the time of birth.
    newest = max(st.st_mtime, st.st_ctime)
    if not stat_module.S_ISDIR(st.st_mode):
        return newest
    for top, _, files in os.walk(path):
        for name in files:
            try:
                st = os.lstat(os.path.join(top, name))
            except OSError:  # it has just become the next one, or is complete
                return time.time()
            newest = max(newest, st.st_mtime, st.st_ctime)
    return newest


def in_new_folder(root: Path, prefix: str) -> tuple[Path, Callable[[], None]]:
    """A new folder in *root* for the files of this process alone, and what says that it
    needs them no longer. Those of killed processes of this computer go away."""
    prefix = f"{prefix}{_HOST_TOKEN}-"
    try:
        left = [item for item in os.scandir(root) if item.name.startswith(prefix)]
    except OSError:
        left = []
    for item in left:
        # Without a lock in it, nobody knows whether somebody still uses it.
        fd = _try_lock(Path(item.path, ".lock")) if is_quiet(item.path) else None
        if fd is not None:
            shutil.rmtree(item.path, ignore_errors=True)
            _base.close_lock_file(_fcntl, fd)
    folder = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    fd = _try_lock(folder / ".lock", os.O_CREAT)

    def let_go() -> None:
        nonlocal fd
        if fd is not None:
            _base.close_lock_file(_fcntl, fd)
            fd = None

    return folder, let_go


def _try_lock(path: Path, more_flags: int = 0) -> int | None:
    """The file of a lock that nobody else has, now with the lock of this process."""
    if _fcntl is None:
        return None
    flags = os.O_RDWR | more_flags | _base.O_NOFOLLOW | _base.O_CLOEXEC
    try:
        fd = _base.open_lock_file(path, flags, 0o600)
    except OSError:
        return None
    try:
        _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
        return fd
    except OSError:
        _base.close_lock_file(_fcntl, fd)
        return None


def remove_abandoned(tier: Tier) -> tuple[list[Path], int]:
    """Remove what is left of transfers that have been cut short, and say which files
    that were, and how many bytes.

    Nobody has the lock of such a transfer. A file system may keep locks to one computer,
    so a transfer of another one also counts as alive as long as it writes.
    """
    removed: list[Path] = []
    freed = 0
    for path, st in _partials(tier):
        name = path.name.removeprefix(".")
        entry = path.with_name(entry_of_partial(name))
        rest = name[len(entry.name) :]
        is_ours = rest.startswith((".partial", f".{_HOST_TOKEN}.partial"))
        if not (is_ours and not _lockless(entry)) and not is_quiet(path):
            continue
        fd = _try_entry_lock(entry)
        if fd is None:
            continue
        try:
            if stat_module.S_ISDIR(st.st_mode):
                size = _base.tree_bytes(path)
                shutil.rmtree(path, ignore_errors=True)
            else:
                size = st.st_size
                path.unlink(missing_ok=True)
                Path(f"{path}.meta").unlink(missing_ok=True)
            removed.append(path)
            freed += size
        except OSError:
            continue
        finally:
            _release(fd)
    return removed, freed


def remove_entry(
    entry: Path, *, unless_pinned: bool = False, keep_pin: bool = False
) -> bool:
    """Unlink *entry* and its sidecar if nobody holds its lock. With *keep_pin*, the next
    file in its place is pinned if this one was."""
    fd = _try_entry_lock(entry, goes=True)
    if fd is None:
        return False
    try:
        if unless_pinned and is_pinned(entry):
            return False
        _unlink_entry(entry, keep_pin=keep_pin)
        return True
    except OSError:
        return False
    finally:
        # Who waits for the lock sees that its file is gone, and makes a new one. Without
        # this, each entry that ever was in the cache left a file for ever.
        if fd >= 0:
            with suppress(OSError):
                lock_path(entry).unlink()
        _release(fd)


def evict(
    tier: Tier,
    *,
    target_bytes: int | None = None,
    free_bytes: int = 0,
    keep: Collection[Path] = (),
) -> list[Path]:
    """What :func:`_evict` does. Returns the files that are gone."""
    return _evict(tier, target_bytes, free_bytes, keep)[0]


def _evict(
    tier: Tier, target_bytes: int | None, free_bytes: int, keep: Collection[Path]
) -> tuple[list[Path], bool]:
    """Evict what is left of unfinished transfers, and then the least recently used
    unpinned entries of *tier*. Returns the files that are gone, and whether those that
    have to stay are too much for *target_bytes* on their own.

    Stops once usage is at most *target_bytes* (when given) and at least
    *free_bytes* were released. Pinned entries, *keep*, entries whose lock
    is held (being fetched), and offline those that are nowhere else are never removed.

    To look at all entries takes the longer the more there are. So with
    :data:`MANY_ENTRIES`, a twentieth of what is there goes at once.
    """
    removed, freed = remove_abandoned(tier)
    entries = list(_least_recently_used(tier))
    usage = tier_usage(tier)
    to_free = free_bytes - freed
    if target_bytes is not None:
        to_free = max(to_free, usage - target_bytes)
    if to_free > 0 and len(entries) >= MANY_ENTRIES:
        to_free = max(to_free, usage // 20)
    kept = 0
    for path, size in entries:
        if to_free <= 0:
            break
        # Somebody may still pin it before this has its lock.
        if path in keep or is_pinned(path) or not can_refill(path):
            kept += size
            continue
        if remove_entry(path, unless_pinned=True):
            count("remote_evictions")
            usage -= size
            to_free -= size
            removed.append(path)
            _log.info("evicted %s (%d bytes) from %s cache", path, size, tier.kind)
    if target_bytes is not None and usage > target_bytes:
        _log.warning(
            "%s cache at %s holds %d bytes, over its %d-byte budget (pinned or "
            "in-use entries cannot be evicted)",
            tier.kind,
            tier.root,
            usage,
            target_bytes,
        )
    return removed, target_bytes is not None and kept > target_bytes


def can_refill(entry: Path) -> bool:
    """Whether *entry*, once removed, can be filled again: offline, only a
    local-tier copy that the shared tier still holds."""
    if not offline():
        return True
    managed = tiers()
    return (
        len(managed) == 2
        and _same_dir(entry.parent, managed[0].root)
        and (managed[1].root / entry.name).is_file()
    )


#: From so many entries on, an eviction makes room for more than the next one.
MANY_ENTRIES = 1000


class _Known:
    """What this process knows of a tier that has a budget: the bytes in it, and until
    when it can go without another look at all of its files."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.used = 0
        self.until = 0.0
        # Whether what has to stay, such as pinned files, is too much for the budget.
        self.is_stuck = False
        # The last entry of this process, which goes when the next one comes then.
        self.last: Path | None = None


_known_tiers: dict[str, _Known] = {}


def enforce_budget(entry: Path) -> None:
    """Evict what is too much for the budget now that there is a new *entry*.

    Other processes put files into the same tier, so each time is the time to add up all
    of them again. With very many, that would take longer than to fetch the next one. So
    it takes a twentieth of the time at the most, and the new files of this process count
    in between.
    """
    tier = tier_of(entry)
    if tier is None or tier.max_bytes is None:
        return
    known = _known_tiers.setdefault(str(tier.root), _Known())
    with known.lock:
        with suppress(OSError):
            known.used += os.stat(entry).st_size
        begin = time.monotonic()
        last, known.last = known.last, entry
        if begin < known.until:
            if known.used <= tier.max_bytes:
                return
            if known.is_stuck:
                # Another look would find that everything else has to go.
                if last not in (None, entry) and can_refill(last):
                    if remove_entry(last, unless_pinned=True):
                        count("remote_evictions")
                return
        known.used, known.is_stuck = tier_usage(tier), False
        if known.used > tier.max_bytes:
            known.is_stuck = _evict(tier, tier.max_bytes, 0, (entry,))[1]
            known.used = tier_usage(tier)
        now = time.monotonic()
        known.until = now + min(20 * (now - begin), 10.0)


def is_pinned(entry: Path) -> bool:
    """Whether somebody wants to keep *entry*, or this process cannot find it out."""
    try:
        with _posix.open_file(sidecar_path(entry)) as handle:
            data = json.loads(handle.read())
    except FileNotFoundError:
        return False
    except OSError:
        return True
    except ValueError:
        return False
    return isinstance(data, dict) and bool(data.get("pinned"))


def set_pinned(entry: Path, pinned: bool) -> None:
    """Say whether the budget may evict *entry*. This can come before the entry itself,
    which keeps what is said here when it arrives."""
    with entry_lock(entry):
        set_pinned_locked(entry, pinned)


def set_pinned_locked(entry: Path, pinned: bool) -> None:
    """:func:`set_pinned` for a caller that holds the lock of *entry*. A pin that has no
    room makes some, or is an error, unlike the rest of what a sidecar says."""
    meta = read_sidecar(entry)
    if bool(meta.get("pinned")) != pinned:
        meta["pinned"] = pinned
        target = str(sidecar_path(entry))
        try:
            with keeping() as entries:
                entries.add(entry)
                with_room(entry, lambda: _write_json_atomic(target, meta))
        except CacheFullError:
            if pinned:
                raise
            _unlink(target)  # all that is there is pinned, and this can go now


# --------------------------------------------------------------------------
# Fetch, validate, promote.


def forget_missing(entry: Path) -> None:
    """Remove the sidecar of an *entry* that is not there."""
    with entry_lock(entry):
        if not entry.is_file():
            sidecar_path(entry).unlink(missing_ok=True)
            _drop_unused_lock(entry)


def _drop_unused_lock(entry: Path) -> None:
    """Remove the file of the lock of an *entry* of which nothing else is here, so that
    not each URL that does not exist leaves one. The caller holds the lock."""
    lock = lock_path(entry)
    with suppress(OSError):
        for name in os.listdir(entry.parent):
            if name.removeprefix(".").startswith(entry.name) and name != lock.name:
                return
        lock.unlink(missing_ok=True)


def remove_incomplete(source: Source, entry: Path) -> bool:
    """Remove an *entry* that is no complete file of *source*. False if it is one by now:
    another process has fetched it again."""
    with entry_lock(entry):
        if entry.is_file():
            if entry_is_complete_for(source, entry):
                return False
            _log.warning(
                "discarding non-FITS or incomplete cached copy of %s at %s",
                source.display,
                entry,
            )
            remove_entry_locked(entry)
        return True


def _cleanup_partial(tmp: Path) -> None:
    tmp.unlink(missing_ok=True)
    Path(str(tmp) + ".meta").unlink(missing_ok=True)
    _base.remove_work_root(tmp)


# fetch_with_retries() installs a per-thread hook here that every
# fetch_once() of its attempts reports bytes to (time to first byte),
# whichever transport function the attempt went through.
_first_byte_probe = threading.local()


def _both(first: Progress, second: Progress) -> Progress:
    def report(n: int) -> None:
        first(n)
        second(n)

    return report


def _format_error(
    shown: str, what: str, kind: type[FITSFormatError] = FITSFormatError
) -> FITSFormatError:
    """What a source sent is no complete FITS file: the same type as for a local one."""
    error = kind(f"{shown}: {what}")
    error.path = shown
    return error


def _validate_payload(
    source: Source, tmp: Path, result: FetchResult
) -> tuple[int, Any]:
    """Prove a downloaded body (at *tmp*, or in ``result.payload``) is a
    complete FITS payload; ``(size, datasum status)``. Raises (removing the
    partial) for an error page, a truncated body or a DATASUM mismatch."""
    shown = source.display
    datasum: str | None = None
    payload = result.payload
    try:
        # A small body the source kept in memory is validated from
        # there: the bytes on disk are the ones it just wrote.
        handle: Any = (
            io.BytesIO(payload) if payload is not None else _posix.open_file(tmp)
        )
    except FileNotFoundError:
        what = f"{shown}: the file was removed while it arrived"
        raise EntryRemoved(errno.ENOENT, what, str(tmp)) from None
    with handle:
        there = (
            len(payload) if payload is not None else os.fstat(handle.fileno()).st_size
        )
        announced = result.version.size if result.version is not None else None
        if result.framed and announced is not None and there != announced:
            # Somebody else has written to it, too.
            _cleanup_partial(tmp)
            raise _base.TransientFetchError(
                errno.EIO, f"{shown}: {there} bytes arrived instead of {announced}"
            )
        head = handle.read(9)
        magic = head.startswith(FITS_PAYLOAD_MAGIC)
        plain = head.startswith(b"SIMPLE  =")
        if source.require_fits_magic and not magic:
            # A 200 error page (CDN outage, login wall, quota notice) is
            # not a FITS file; caching it would be trusted forever.
            _cleanup_partial(tmp)
            raise _format_error(
                shown,
                "response is not a FITS file (no 'SIMPLE  =' header or gzip/bzip2 "
                "signature); not cached",
            )
        size = there
        try:
            if plain:
                # One handle for the completeness walk and the DATASUMs.
                handle.seek(0)
                _walk_fits_hdus(handle, size)
            elif magic:
                verify_fits_payload(tmp, framed=result.framed)
        except _FitsStructureError as exc:
            # A truncated body promoted here would be trusted forever and
            # fail every later read.
            _cleanup_partial(tmp)
            is_cut = "truncated" in str(exc) or "ends before" in str(exc)
            raise _format_error(
                shown,
                f"incomplete FITS download ({exc}); not cached"
                + ("" if result.framed else " (server sent no usable Content-Length)"),
                TruncatedFITSError if is_cut else FITSFormatError,
            ) from exc
        if plain and payload is not None and b"DATASUM" not in payload:
            datasum = "absent"  # no HDU can carry one: nothing to sum
        elif plain and verify_datasum_enabled():
            try:
                datasum = _check_datasums_handle(handle, size)
            except IntegrityError as exc:
                _cleanup_partial(tmp)
                raise IntegrityError(
                    errno.EIO, f"{shown}: {exc.strerror}; not cached"
                ) from None
            except (OSError, ValueError, _FitsStructureError):
                datasum = None
        elif not plain:
            datasum = "not-fits"
    return size, datasum


def fetch_once(
    source: Source,
    dest: Path,
    *,
    check: CancelCheck | None = None,
    make_dir: MakeDir | None = None,
    progress: Progress | None = None,
    prefetched: FetchResult | None = None,
) -> Path:
    """One attempt: download into the partial, prove it complete, promote.

    The caller holds the entry lock. Raises on any failure without touching
    *dest*. With *prefetched* (a body :meth:`Source.fetch_small` already
    holds in memory) the partial is written from it instead of downloaded.
    """
    hook = getattr(_first_byte_probe, "hook", None)
    if hook is not None:
        progress = hook if progress is None else _both(hook, progress)
    lockless = _lockless(dest)
    if lockless:
        # Elsewhere the caller's entry lock already made the directory.
        _ensure_dir(dest.parent, make_dir)
    tmp = partial_path(dest)
    if tmp.exists() and not os.access(tmp, os.W_OK):
        _cleanup_partial(tmp)  # of another user, who may be able to go on with it
    try:
        if prefetched is not None and prefetched.payload is not None:
            _write_file(tmp, prefetched.payload)
            if progress is not None:
                progress(len(prefetched.payload))
            result = prefetched
        else:
            result = source.download(tmp, check=check, progress=progress)
        check_lock(dest)  # otherwise this may be what another process has begun
        size, datasum = _validate_payload(source, tmp, result)
        if check is not None:
            check()
        pinned = is_pinned(dest)
        check_lock(dest)
        os.replace(tmp, dest)
        if result.resume_state:
            _unlink(str(tmp) + ".meta")
        meta = _entry_meta(source, result, size, datasum, pinned=pinned)
        write_sidecar(dest, meta, fresh=True)
        _fresh.entry = (str(dest), _mark_verified(dest), meta)
        return dest
    finally:
        if lockless:
            # Token-named temporaries are unique per attempt and cannot be
            # resumed: never leave them behind on failure (on success they
            # were already promoted/removed, so this is a no-op).
            _cleanup_partial(tmp)


def _entry_meta(
    source: Source, result: FetchResult, size: int, datasum: Any, *, pinned: bool
) -> dict[str, Any]:
    """The sidecar metadata of a just-fetched entry."""
    meta = {
        "uri": redact_uri(source.cache_key),
        "version": result.version.to_json() if result.version else None,
        "size": size,
        "fetched": time.time(),
        "pinned": bool(pinned),
        "datasum": datasum,
    }
    # Some servers name a version, or name it well, only when they are asked for it.
    # The entry has the version that they named before the transfer, or a later one.
    if source.asked is not None and source.asked.same_as(result.version) is not False:
        meta["asked"] = source.asked.to_json()
    return meta


def _mark_verified(entry: Path) -> tuple[int, int]:
    """*entry* was just validated: skip its completeness walk until it
    changes. Returns its (size, mtime) stamp."""
    st = os.stat(entry)
    stamp = (st.st_size, st.st_mtime_ns)
    with _verified_lock:
        _verified[str(entry)] = stamp
    return stamp


def _record_fetch(
    source: Source, nbytes: int, seconds: float, ttfb: float | None = None
) -> None:
    """Count one completed transfer in the cache stats and the transfer log."""
    with _stats_lock:
        _stats["remote_fetches"] += 1
        _stats["remote_fetch_seconds"] += seconds
        _stats["remote_bytes_fetched"] += nbytes
        if ttfb is not None:
            _stats["remote_ttfb_seconds"] += ttfb
    record_transfer(source.cache_key, source.display, nbytes, seconds, ttfb=ttfb)


def _write_file(path: Path, data: bytes) -> None:
    fd = _posix.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC | _base.O_NOFOLLOW | _base.O_CLOEXEC,
        0o644,
    )
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view) :]
        if _base.durable():
            os.fsync(fd)
    finally:
        os.close(fd)


@dataclass
class SmallFetch:
    """Outcome of :func:`fetch_small_locked`.

    ``path`` is set when the entry is final (a hit, or a regular transfer
    ran); otherwise ``body`` holds the object and ``held`` its entry lock,
    both for :func:`promote_small`.
    """

    path: Path | None
    fetched: bool
    held: HeldLock | None = None
    body: FetchResult | None = None
    started: float | None = None  # perf_counter() before the body was asked for
    ttfb: float | None = None  # seconds until the body arrived


def fetch_small_locked(
    source: Source,
    dest: Path,
    *,
    limit: int,
    fallback: Callable[[], Path],
    make_dir: MakeDir | None = None,
) -> SmallFetch:
    """Transfer-thread half of a batched fetch of *source* into *dest*.

    A complete entry is a hit. Otherwise, under the entry lock (one fetch
    per node, as for :func:`ensure`), an object of at most *limit* bytes is
    fetched into memory and returned with the lock still held, for the
    caller's promoting thread; anything else -- a larger object, a failed
    small fetch -- runs *fallback* (the regular locked transfer, with
    retries) right here.
    """

    def fetch() -> SmallFetch:
        source.release()  # an answer that a transfer before this one has begun to read
        return _fetch_small_locked(source, dest, limit, fallback, make_dir)

    return begin_again_if_removed(dest, fetch)


def _fetch_small_locked(
    source: Source,
    dest: Path,
    limit: int,
    fallback: Callable[[], Path],
    make_dir: MakeDir | None,
) -> SmallFetch:
    if dest.is_file() and entry_is_complete_for(source, dest):
        touch(dest)
        count("remote_hits")
        return SmallFetch(dest, False)
    held: HeldLock | None = acquire_entry_lock(dest, make_dir)
    try:
        if dest.is_file():
            if entry_is_complete_for(source, dest):
                touch(dest)
                return SmallFetch(dest, False)
            remove_entry_locked(dest)
        if upstream_for(source.cache_key, dest) is not None:
            # A node-local entry fills the shared tier first (one fetch per
            # cluster, see fill()): the regular transfer does that.
            return SmallFetch(fallback(), True)
        require_online(source.display)
        started = time.perf_counter()
        try:
            body = source.fetch_small(limit)
        except Exception as exc:
            source.release()
            if not is_transient(exc):
                # A 404, a blocked address, ...: the regular transfer would
                # only send the same request again and fail the same way.
                count("remote_errors")
                raise
            body = None  # the regular transfer retries and reports it
        if body is not None:
            # The whole small body: its arrival bounds the first byte's.
            out = SmallFetch(
                None, True, held, body, started, time.perf_counter() - started
            )
            held = None
            return out
        return SmallFetch(fallback(), True)
    finally:
        if held is not None:
            held.release()


def promote_small(
    source: Source,
    dest: Path,
    pending: SmallFetch,
    *,
    make_dir: MakeDir | None = None,
    progress: Progress | None = None,
) -> Path:
    """Promoting-thread half: validate and promote a :func:`fetch_small_locked`
    body like a download (one attempt), then release its entry lock.

    Raises on failure (the caller falls back to a regular transfer).
    """
    try:
        return fetch_with_retries(
            source,
            dest,
            make_dir=make_dir,
            retries=0,
            started=pending.started,
            ttfb=pending.ttfb,
            attempt_fn=lambda target: fetch_once(
                source,
                target,
                make_dir=make_dir,
                progress=progress,
                prefetched=pending.body,
            ),
        )
    finally:
        if pending.held is not None:
            pending.held.release()


def fetch_with_retries(
    source: Source,
    dest: Path,
    *,
    check: CancelCheck | None = None,
    make_dir: MakeDir | None = None,
    progress: Progress | None = None,
    retries: int | None = None,
    attempt_fn: Callable[[Path], Path] | None = None,
    started: float | None = None,
    ttfb: float | None = None,
) -> Path:
    """:func:`fetch_once` with backoff + jitter on transient failures.

    Dropped connections, timeouts, throttling (429, honouring
    ``Retry-After``) and 5xx are retried ``TORCHFITS_FETCH_RETRIES`` times
    (default 3), resuming from the kept partial where the source allows. A
    full disk evicts least recently used entries of the tier and retries as
    long as that helps, then raises :class:`CacheFullError`
    (:func:`make_room`).
    """
    require_online(source.display)
    budget = _base.fetch_retries() if retries is None else retries
    count("remote_misses")
    if started is None:
        started = time.perf_counter()
    # Time to first byte: the first progress report of the attempt's
    # fetch_once (however the attempt reaches it); a small body fetched ahead
    # of the lock brings its own measurement.
    first_byte: list[float] = []

    def on_bytes(n: int) -> None:
        if n and not first_byte:
            first_byte.append(time.perf_counter())

    previous_hook = getattr(_first_byte_probe, "hook", None)
    _first_byte_probe.hook = on_bytes
    try:
        return _fetch_attempts(
            source,
            dest,
            check=check,
            make_dir=make_dir,
            progress=progress,
            attempt_fn=attempt_fn,
            budget=budget,
            started=started,
            ttfb=ttfb,
            first_byte=first_byte,
        )
    finally:
        _first_byte_probe.hook = previous_hook


def _fetch_attempts(
    source: Source,
    dest: Path,
    *,
    check: CancelCheck | None,
    make_dir: MakeDir | None,
    progress: Progress | None,
    attempt_fn: Callable[[Path], Path] | None,
    budget: int,
    started: float,
    ttfb: float | None,
    first_byte: list[float],
) -> Path:
    attempt = 0
    times_full = 0
    while True:
        attempt_started = time.perf_counter()
        first_byte.clear()
        try:
            if attempt_fn is not None:
                result = attempt_fn(dest)
            else:
                result = fetch_once(
                    source, dest, check=check, make_dir=make_dir, progress=progress
                )
            seconds = time.perf_counter() - started
            if ttfb is None and first_byte:
                ttfb = first_byte[0] - attempt_started
            try:
                nbytes = result.stat().st_size
            except OSError:
                nbytes = 0
            _record_fetch(source, nbytes, seconds, ttfb)
            enforce_budget(result)
            return result
        except Exception as exc:
            if is_disk_full(exc):
                tmp = partial_path(dest)
                partial_size = tmp.stat().st_size if tmp.exists() else 0
                _cleanup_partial(tmp)
                if make_room(dest, partial_size * 2, times_full):
                    times_full += 1
                    continue
                raise _is_full(source.display, dest, exc) from None
            if not is_transient(exc) or attempt >= budget:
                count("remote_errors")
                raise
            count("remote_retries")
            delay = _base.backoff_delay(attempt, _base.retry_after_of(exc))
            attempt += 1
            _log.warning(
                "transient failure fetching %s (%s); retry %d/%d in %.1fs",
                source.display,
                _base.scrub_secrets(str(exc)),
                attempt,
                budget,
                delay,
            )
            _base.sleep(delay)
            check_lock(dest)


def with_room(dest: Path, work: Callable[[], _T], needed: int = 1) -> _T:
    """``work()``, which writes *needed* bytes for *dest*. It begins again as long as the
    eviction of others makes room on a full disk."""
    times_full = 0
    while True:
        try:
            return work()
        except OSError as exc:
            if not is_disk_full(exc) or isinstance(exc, CacheFullError):
                raise
            if not make_room(dest, needed, times_full):
                raise _is_full(dest.name, dest, exc) from None
            times_full += 1


def _is_full(name: str, dest: Path, error: BaseException) -> CacheFullError:
    tier = tier_of(dest)
    variable = {"local": "TORCHFITS_LOCAL_CACHE", "shared": "TORCHFITS_CACHE_DIR"}
    larger = f"set {variable[tier.kind]} to" if tier else "choose a folder on"
    return CacheFullError(
        getattr(error, "errno", None) or errno.ENOSPC,
        f"{name}: cache disk full at {dest.parent}, where nothing is left "
        f"that can be evicted; free space, unpin entries, or {larger} a larger disk",
    )


#: So often does :func:`make_room` try it for one file.
MOST_TIMES_FULL = 60
_ahead = threading.local()
#: Entries that a call of stage() is making: a full disk does not evict them.
_wanted: list[set[Path]] = []


@contextmanager
def keeping() -> Iterator[set[Path]]:
    """A set for entries that a full disk must not evict while this goes on. Without it,
    a call that needs more than the disk evicts what it has just fetched."""
    entries: set[Path] = set()
    _wanted.append(entries)
    try:
        yield entries
    finally:
        # By its identity: two sets are equal when they have the same entries.
        _wanted[:] = [other for other in _wanted if other is not entries]


@contextmanager
def fetching_ahead() -> Iterator[None]:
    """What this thread fetches is not needed yet: it does not evict anything when the
    disk is full, but leaves the room to the files that somebody waits for."""
    _ahead.is_on = True
    try:
        yield
    finally:
        _ahead.is_on = False


def has_room_for(nbytes: int) -> bool:
    """Whether a file of so many bytes fits into the cache, once all that can go is
    gone."""
    for tier in tiers():
        if tier.max_bytes is not None and nbytes > tier.max_bytes:
            return False
        folder = tier.root
        while not folder.exists() and folder != folder.parent:
            folder = folder.parent
        free = shutil.disk_usage(folder).free
        if nbytes > free:
            for path, size in _least_recently_used(tier):
                free += 0 if is_pinned(path) or not can_refill(path) else size
            if nbytes > free:
                return False
    return True


def make_room(
    dest: Path, needed: int, times: int = 0, *, keep: Path | None = None
) -> bool:
    """Whether it is worth to fill *dest* once more after the disk was full, for the
    time after so many *times*.

    Other threads and processes take the room that an eviction has made, and there is
    nothing to evict while all of the room belongs to transfers that are not complete.
    Between their eviction and their first byte there is neither, so this looks a few
    times before it gives up.
    """
    if times >= MOST_TIMES_FULL or getattr(_ahead, "is_on", False):
        return False
    tier = tier_of(dest) or Tier(dest.parent, "dir")
    wanted = set().union(*[entries.copy() for entries in list(_wanted)])
    if keep is not None:
        wanted.add(keep)
    for wait in (0.05, 0.1, 0.2, None):
        removed = evict(tier, free_bytes=max(needed, 1), keep=wanted)
        if removed:
            _log.warning(
                "cache disk full at %s: evicted %d entries, retrying",
                dest.parent,
                len(removed),
            )
            return True
        if _evict_parts_beside(tier.root):
            return True
        if not all(is_quiet(path) for path, _ in _partials(tier)):
            _base.sleep(min(0.05 * 2**times, 2.0))
            return True
        if wait is not None:
            _base.sleep(wait)
    return False


def _is_beside(folder: Path, other: Path) -> bool:
    """Whether two folders are on the same disk. The first need not be there yet."""
    while not folder.exists() and folder != folder.parent:
        folder = folder.parent
    try:
        return os.stat(folder).st_dev == os.stat(other).st_dev
    except OSError:
        return False


def _evict_parts_beside(folder: Path) -> int:
    """Evict the parts of files on servers from the same disk."""
    from torchfits._io_engine.range_cache import default_range_cache

    with suppress(OSError):
        cache = default_range_cache()
        if _is_beside(folder, cache.root):
            return cache.evict_all() or cache.evict_all(grace=0)
    return 0


def evict_beside(folder: Path, nbytes: int) -> int:
    """Evict so many bytes of whole files from the same disk, for *folder*. Returns how
    many entries are gone."""
    wanted = set().union(*[entries.copy() for entries in list(_wanted)])
    for tier in tiers():
        if _is_beside(folder, tier.root):
            if removed := evict(tier, free_bytes=nbytes, keep=wanted):
                return len(removed)
    return 0


def copy_between_tiers(
    upstream: Path,
    dest: Path,
    *,
    check: CancelCheck | None = None,
    make_dir: MakeDir | None = None,
    has_lock: bool = False,
) -> Path:
    """Copy a validated *upstream* entry into *dest* (caller holds dest lock).

    Any number of nodes copy it at the same time, without its lock. If one of them
    replaces it meanwhile, the copy begins again, for it could have the bytes of one
    version and the name of another. The last attempt has the lock. *has_lock* says that
    the caller holds it already.
    """
    from torchfits._sources.fs import copy_file

    (make_dir or _mkdir)(dest.parent)
    tmp = partial_path(dest)
    for left in reversed(range(MOST_NEW_ENTRIES)):
        with nullcontext() if left or has_lock else entry_lock(upstream):
            check_lock(dest)  # otherwise another process can be writing to *tmp*
            before = _state_of(upstream)
            try:
                copy_file(upstream, tmp)
                if check is not None:
                    check()
                is_whole = (
                    tmp.stat().st_size == before[0] and _state_of(upstream) == before
                )
                check_lock(dest)
                if is_whole:
                    tmp.replace(dest)
                    break
            except EntryRemoved:
                raise  # *tmp* can be the file of another process now
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
    else:
        tmp.unlink(missing_ok=True)
        raise OSError(f"{upstream}: changed during each copy into {dest.parent}")
    meta = {**before[-1], "pinned": is_pinned(dest)}
    write_sidecar(dest, meta)
    enforce_budget(dest)
    return dest


def _state_of(entry: Path) -> tuple[int, int, int, dict[str, Any]]:
    """What is different when *entry* has been replaced: its size comes first, and what is
    known about it last."""
    st = os.stat(entry)
    return st.st_size, st.st_mtime_ns, st.st_ino, read_sidecar(entry)


def upstream_for(key: str, dest: Path) -> Path | None:
    """The shared-tier entry backing a local-tier *dest*, if tiers apply.

    Never for a filesystem source: it already sits on the shared filesystem,
    and a second copy in the shared tier is only a slower first stage."""
    if key.startswith("file://"):
        return None
    managed = tiers()
    if len(managed) < 2 or not _same_dir(dest.parent, managed[0].root):
        return None
    return entry_path(key, managed[1].root)


_MAY_NOT_WRITE = (errno.EACCES, errno.EPERM, errno.EROFS)
#: Folders of the shared tier in which this user cannot write.
_unwritable: set[str] = set()


def fill(
    source: Source,
    dest: Path,
    *,
    check: CancelCheck | None = None,
    make_dir: MakeDir | None = None,
    progress: Progress | None = None,
    attempt_fn: Callable[[Path], Path] | None = None,
    refresh: bool = False,
) -> Path:
    """Make *dest* hold *source* (caller holds *dest*'s lock).

    *attempt_fn(path)* replaces :func:`fetch_once` for one transfer attempt.

    For a local-tier *dest*, the shared tier is consulted first and filled
    (one fetch, under its own lock) before the copy to node-local storage. With
    *refresh*, what it holds has to be the source's current version.
    """
    upstream = upstream_for(source.cache_key, dest)
    if upstream is not None:
        for left in reversed(range(MOST_NEW_ENTRIES)):
            try:
                # Others can evict it before it has been copied, and with a small budget
                # they do so again and again. Nobody evicts what is locked.
                with nullcontext() if left else _lock_if_possible(upstream) as has_lock:
                    is_shared = _fill_shared(
                        source,
                        upstream,
                        dest,
                        check=check,
                        progress=progress,
                        attempt_fn=attempt_fn,
                        refresh=refresh,
                        has_lock=bool(has_lock),
                    )
                    if not is_shared:
                        break
                    return _copy_if_there_is_room(
                        source,
                        upstream,
                        dest,
                        check=check,
                        make_dir=make_dir,
                        has_lock=bool(has_lock),
                    )
            except FileNotFoundError as exc:
                if not _is_of_entry(exc, upstream):
                    raise
                _log.info("%s was removed before it was copied", upstream)
    return fetch_with_retries(
        source,
        dest,
        check=check,
        make_dir=make_dir,
        progress=progress,
        attempt_fn=attempt_fn,
    )


def _is_of_entry(exc: FileNotFoundError, entry: Path) -> bool:
    """Whether *exc* is about one of the files that belong to *entry*."""
    folder, name = os.path.split(str(exc.filename))
    return folder == str(entry.parent) and name.startswith(entry.name)


@contextmanager
def _lock_if_possible(entry: Path) -> Iterator[bool]:
    """:func:`entry_lock`, and whether it could be had: not where this user may only
    read."""
    try:
        held = acquire_entry_lock(entry)
    except OSError as exc:
        if exc.errno not in _MAY_NOT_WRITE:
            raise
        yield False
        return
    try:
        yield True
    finally:
        held.release()


def _copy_if_there_is_room(
    source: Source,
    upstream: Path,
    dest: Path,
    *,
    check: CancelCheck | None,
    make_dir: MakeDir | None,
    has_lock: bool,
) -> Path:
    """:func:`copy_between_tiers`, which evicts others from a full disk."""
    times_full = 0
    while True:
        try:
            return copy_between_tiers(
                upstream, dest, check=check, make_dir=make_dir, has_lock=has_lock
            )
        except OSError as exc:
            if not is_disk_full(exc):
                raise
            size = os.path.getsize(upstream) if os.path.isfile(upstream) else 0
            if not make_room(dest, size * 2, times_full):
                raise _is_full(source.display, dest, exc) from None
            times_full += 1


def _fill_shared(
    source: Source,
    upstream: Path,
    dest: Path,
    *,
    check: CancelCheck | None,
    progress: Progress | None,
    attempt_fn: Callable[[Path], Path] | None,
    refresh: bool,
    has_lock: bool,
) -> bool:
    """Make the entry *upstream* of the shared tier hold *source*, before it goes to
    *dest*. False if this user cannot write there, or if the disk is full."""
    # This user may be able to read what is there and no more, so not even to lock it.
    # (Path.is_file() is an error in a folder that this user cannot look into.)
    if (
        not refresh
        and os.path.isfile(upstream)
        and entry_is_complete_for(source, upstream)
    ):
        touch(upstream)
        return True
    try:
        with nullcontext() if has_lock else entry_lock(upstream):
            usable = upstream.is_file()
            if usable and not entry_is_complete_for(source, upstream):
                remove_entry_locked(upstream)
                usable = False
            if not usable or refresh and not revalidate(source, upstream):
                fetch_with_retries(
                    source,
                    upstream,
                    check=check,
                    progress=progress,
                    attempt_fn=attempt_fn,
                )
            else:
                touch(upstream)
    except OSError as exc:
        of_folder = exc.errno in _MAY_NOT_WRITE
        is_full = isinstance(exc, CacheFullError)
        if not is_full and (not of_folder or isinstance(exc, TorchFitsError)):
            raise
        is_new = str(upstream.parent) not in _unwritable
        _unwritable.add(str(upstream.parent))
        level = logging.WARNING if is_new else logging.DEBUG
        _log.log(level, "%s: fetching into %s only", exc, dest.parent)
        return False
    return True


def entry_is_complete_for(source: Source, entry: Path) -> bool:
    """A cached *entry* is usable for *source* (complete; current for files)."""
    from torchfits._sources.fs import FileSource

    if isinstance(source, FileSource):
        return file_entry_is_current(source.path, entry)
    # An entry this process proved complete and that has not changed since
    # (one stat) needs no magic read: warm stage() hits were paying one.
    if not is_verified(entry) and (
        source.require_fits_magic or looks_like_fits_payload(entry)
    ):
        if not entry_is_complete(entry):
            return False
    return True


def _same_mtime(entry: os.stat_result, source_ns: int) -> bool:
    """*entry*'s mtime is *source_ns* as the entry's filesystem stored it.

    Exact, unless that filesystem keeps only microseconds or whole seconds:
    then the stamp is the source's mtime truncated to that unit. Whether it
    does shows in the entry's atime, which :func:`stamp_mtime` takes from
    the clock and the filesystem truncates alike. Where it keeps finer
    times, a whole-second stamp is another version: the source was
    rewritten within that second.
    """
    entry_ns = entry.st_mtime_ns
    if entry_ns == source_ns:
        return True
    for unit in (1_000, 1_000_000_000):
        if (
            entry.st_atime_ns % unit == 0
            and entry_ns % unit == 0
            and entry_ns == source_ns - source_ns % unit
        ):
            return True
    return False


def _source_unchanged(entry: os.stat_result, src: os.stat_result) -> bool:
    """*src* has the size and mtime stamped on *entry*, and its inode last
    changed before *entry* was written or last marked used.

    Size and mtime alone (rsync's quick check) miss a different file put in
    the source's place with the same size and mtime: ``cp -p``, ``rsync -t``
    and ``tar x`` keep the mtime, and FITS files of one shape share a size.
    Such a file still gets a new inode change time, not earlier than the
    copy's. The times tick with the kernel's coarse clock, so equal times
    mean the source changed in the tick the copy was stamped in: changed,
    as far as the times tell. :func:`~torchfits._sources.fs.stamp_mtime`
    moves a new copy's time past its source's, so an unchanged source is
    still a hit. Both times come from the stat calls the check makes anyway.
    """
    return (
        entry.st_size == src.st_size
        and _same_mtime(entry, src.st_mtime_ns)
        and src.st_ctime_ns < entry.st_ctime_ns
    )


def file_entry_is_current(path: str, entry: Path | str) -> bool:
    """A filesystem copy is current while its source is unchanged since the
    copy (:func:`_source_unchanged`): every copy is stamped with the
    source's mtime and published by a rename, so this costs two ``stat``
    calls and no sidecar. A vanished source keeps serving its copy."""
    try:
        st = os.stat(entry)
    except OSError:
        return False
    try:
        src = os.stat(path)
    except OSError:
        return True
    return _source_unchanged(st, src)


def fill_small_file(
    source: Source,
    dest: Path,
    *,
    limit: int,
    pinned: bool = False,
    progress: Progress | None = None,
) -> bool | None:
    """Copy a filesystem file of at most *limit* bytes into *dest* without
    the entry lock: ``True`` when copied, ``False`` when *dest* already holds
    it, ``None`` for the regular path (:func:`ensure`) -- a larger or
    compressed file, an existing stale entry, or any failure, which that path
    retries and reports.

    The file is read whole, proven complete in memory, written under a name
    unique to this thread, stamped with the source's mtime (its version, see
    :func:`file_entry_is_current`) and renamed into place: concurrent copies
    of one file each publish a complete entry, and the last rename wins. No
    lock file and, unless *pinned*, no sidecar for a FITS file: on APFS each
    was a file creation as costly as the copy itself (#297). Another file's
    copy records its source, as its name (``.fits`` for a source without a
    suffix) does not tell it from a broken FITS copy.
    """
    from torchfits._sources.fs import FileSource, _version_of, stamp_mtime

    assert isinstance(source, FileSource)
    started = time.perf_counter()
    try:
        fd = _posix.open(source.path, os.O_RDONLY | _base.O_CLOEXEC)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if st.st_size > limit or not stat_module.S_ISREG(st.st_mode):
            return None
        try:
            have = os.stat(dest)
        except FileNotFoundError:
            have = None
        if have is not None:
            if _source_unchanged(have, st):
                return False
            return None  # stale: replaced (with its sidecar) under the lock
        data = _posix.pread(fd, st.st_size + 1, 0)
        while len(data) < st.st_size + 1:
            more = _posix.pread(fd, st.st_size + 1 - len(data), len(data))
            if not more:
                break
            data += more
    except OSError:
        return None
    finally:
        os.close(fd)
    if len(data) != st.st_size or (
        data[:9] != b"SIMPLE  =" and data.startswith(FITS_PAYLOAD_MAGIC)
    ):
        return None  # changing underneath, or compressed: the regular path
    tmp = Path(f"{dest}.{os.getpid()}.{threading.get_ident():x}.partial")
    try:
        _, datasum = _validate_payload(
            source, tmp, FetchResult(framed=True, payload=data)
        )
    except OSError:
        return None
    try:
        out = _posix.open(tmp, _NEW_FILE_FLAGS, 0o644)
    except OSError:
        return None
    try:
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(out, view) :]
            stamp_mtime(out, tmp, st.st_mtime_ns, st.st_ctime_ns)
            if _base.durable():
                os.fsync(out)
        finally:
            os.close(out)
        now = os.stat(source.path)
        if (now.st_size, now.st_mtime_ns, now.st_ino) != (
            st.st_size,
            st.st_mtime_ns,
            st.st_ino,
        ):
            raise OSError("changed while being copied")
        os.replace(tmp, dest)
    except OSError:
        _unlink(tmp)
        return None
    meta = _entry_meta(
        source,
        FetchResult(framed=True, version=_version_of(st)),
        st.st_size,
        datasum,
        pinned=pinned,
    )
    if pinned or datasum == "not-fits":
        write_sidecar(dest, meta, fresh=True)
    _fresh.entry = (str(dest), _mark_verified(dest), meta)
    count("remote_misses")
    _record_fetch(source, st.st_size, time.perf_counter() - started)
    if progress is not None:
        progress(st.st_size)
    return True


def _stat_with_retries(source: Source) -> SourceVersion:
    """``source.stat()``, again after a failure that can pass, as often as a transfer."""
    retries = _base.fetch_retries()
    for attempt in range(retries):
        try:
            return source.stat()
        except Exception as exc:
            if not is_transient(exc):
                raise
            count("remote_retries")
            delay = _base.backoff_delay(attempt, _base.retry_after_of(exc))
            _log.warning(
                "transient failure asking for the version of %s (%s); retry %d/%d in "
                "%.1fs",
                source.display,
                _base.scrub_secrets(str(exc)),
                attempt + 1,
                retries,
                delay,
            )
            _base.sleep(delay)
    return source.stat()


def revalidate(source: Source, entry: Path) -> bool:
    """True when *entry* still holds the source's current version."""
    from torchfits._sources.fs import FileSource

    if isinstance(source, FileSource):
        return file_entry_is_current(source.path, entry)
    return compare(source, entry) is True


def compare(source: Source, entry: Path) -> bool | None:
    """Ask *source* for its version, and whether *entry* has that one. ``None`` if nobody
    knows, for lack of a name that both have."""
    now = source.asked = _stat_with_retries(source)
    meta = read_sidecar(entry)
    known = (SourceVersion.from_json(meta.get(name)) for name in ("version", "asked"))
    answers = {now.same_as(version) for version in known}
    return False if False in answers else True if True in answers else None


def ensure(
    source: Source,
    *,
    cache_dir: Path | None = None,
    check: CancelCheck | None = None,
    make_dir: MakeDir | None = None,
    progress: Progress | None = None,
    refresh: bool = False,
) -> tuple[Path, bool]:
    """``(local path, fetched)`` for *source*: a cache hit or a locked fetch.

    *cache_dir* names an explicit single directory (no tiers, no budget).
    With *refresh*, a hit is revalidated against the source version first.
    """
    root = cache_dir if cache_dir is not None else tiers()[0].root
    dest = entry_path(source.cache_key, root)
    if (
        not refresh
        and (is_verified(dest) or dest.is_file())
        and entry_is_complete_for(source, dest)
    ):
        touch(dest)
        count("remote_hits")
        return dest, False
    return begin_again_if_removed(
        dest,
        lambda: _ensure_locked(source, dest, check, make_dir, progress, refresh),
    )


def _ensure_locked(
    source: Source,
    dest: Path,
    check: CancelCheck | None,
    make_dir: MakeDir | None,
    progress: Progress | None,
    refresh: bool,
) -> tuple[Path, bool]:
    with entry_lock(dest, make_dir):
        if dest.is_file():
            if not entry_is_complete_for(source, dest):
                remove_entry_locked(dest)
            elif not refresh or offline() or revalidate(source, dest):
                touch(dest)
                return dest, False
            # A complete copy of an older version stays until the new one is here.
        if offline():
            upstream = upstream_for(source.cache_key, dest)
            if (
                upstream is not None
                and upstream.is_file()
                and entry_is_complete_for(source, upstream)
            ):
                return _copy_if_there_is_room(
                    source,
                    upstream,
                    dest,
                    check=check,
                    make_dir=make_dir,
                    has_lock=False,
                ), True
            require_online(source.display)
        try:
            fill(
                source,
                dest,
                check=check,
                make_dir=make_dir,
                progress=progress,
                refresh=refresh,
            )
        except BaseException:
            _drop_unused_lock(dest)
            raise
        return dest, True


def remove_entry_locked(entry: Path) -> None:
    """Drop *entry* (the caller holds its lock), to have a better file there. That one is
    pinned if this one was."""
    _unlink_entry(entry, keep_pin=True)


def _unlink_entry(entry: Path, *, keep_pin: bool) -> None:
    pinned = keep_pin and is_pinned(entry)
    entry.unlink(missing_ok=True)
    sidecar_path(entry).unlink(missing_ok=True)
    if pinned:
        write_sidecar(entry, {"pinned": True})
    with _verified_lock:
        _verified.pop(str(entry), None)
        _quiet_since.pop(str(entry), None)


def match_entries(
    entries: list[EntryInfo], patterns: list[str] | None
) -> list[EntryInfo]:
    """Entries whose URI or file name matches any glob in *patterns*."""
    if not patterns:
        return entries
    out = []
    for info in entries:
        for pat in patterns:
            if fnmatch.fnmatchcase(info.uri or "", pat) or fnmatch.fnmatchcase(
                info.path.name, pat
            ):
                out.append(info)
                break
    return out
