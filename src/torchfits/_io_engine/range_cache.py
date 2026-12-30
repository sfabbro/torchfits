"""On-disk byte-range cache for partial remote reads.

Each remote object gets one **sparse local file** of the object's exact size:
only the byte ranges that were fetched are written, everything else stays a
hole. The ordinary local readers then read the
sparse file as if it were the whole object -- they only ever touch bytes the
partial-read planner fetched first. Next to it a small JSON index records
which ranges are present and which version of the object they belong to::

    {root}/{digest}.json                   index: key digest, size, validators, ranges
    {root}/{digest}-{version}-{nonce}.fits sparse data file of that version
    {root}/{digest}.lock             cross-process lock (flock)

* **Coalescing**: requested ranges are merged with their neighbours (gaps up
  to ``gap`` bytes are fetched too, to save round trips), cached ranges are
  subtracted, and what is left is split into pieces fetched concurrently by
  a bounded thread pool over keep-alive connections: one round of requests
  where the pool allows (see :func:`piece_bytes`).
* **File identity**: every data file gets a random nonce in its name, so a
  file evicted and re-created by another process (same object, same version)
  is a different file; a warm entry checks that the file it trusts is still
  the one at its path (device and inode) before answering from memory.
* **Versions**: the index stores the object's size, ``ETag`` and
  ``Last-Modified``. Every ranged GET carries ``If-Range`` and is checked
  against them, and an entry not checked for ``TORCHFITS_RANGE_CACHE_TTL``
  seconds is re-validated before use. A changed object gets a fresh, empty
  data file; bytes of two versions are never mixed. An object served
  without a strong ETag, and with no Last-Modified or one of the last minute, is
  not read partially: a rewrite in the same second could not be seen.
* **Integrity**: data is written with ``pwrite`` *before* the index (written
  to a temporary and renamed) says it is there, so an interrupted fetch
  leaves at worst unreferenced bytes. ``TORCHFITS_FSYNC=1`` also syncs the
  data before the index is published.
* **Budget**: ``TORCHFITS_RANGE_CACHE_BYTES`` (default 256 MiB) bounds the
  disk the cache keeps; least-recently used entries are evicted after a read
  (never the entry in use, nor one used in the last :data:`EVICT_GRACE_S`).
  Every process counts what it adds itself, and sees what others have added
  within :data:`LOOK_AGAIN_S`.
  A single read larger than the budget still completes and is evicted later. If it
  would also take much of the disk, the rows of a table come in parts, each of which
  goes before the next one comes (:meth:`RangeCache.room_for`).

The transport is any :class:`range_fetch.RangeSource`.
"""

from __future__ import annotations

from torchfits import _posix
from torchfits._errors import TorchFitsError
from torchfits._threads import DaemonPool
import contextlib
import errno
import functools
import hashlib
import itertools
import http.client
import json
import logging
import os
import re
import secrets
import shutil
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence, TypeVar

from torchfits._sources import base as _base
from torchfits._sources.base import (
    MOST_NEW_LOCKS,
    O_CLOEXEC,
    CacheFullError,
    TransientFetchError,
    scrub_secrets,
    O_NOFOLLOW,
    check_cache_dir,
    close_lock_file,
    flock_exclusive,
    is_removed,
    open_lock_file,
)

from .range_fetch import RangeSource, RangeSourceChanged, SourceStat

try:
    import fcntl as _fcntl
except ImportError:  # Windows: in-process locking only
    _fcntl = None  # type: ignore[assignment]

_log = logging.getLogger(__name__)

Range = tuple[int, int]  # half-open [start, end)
_T = TypeVar("_T")

DEFAULT_BUDGET_BYTES = 256 * 1024 * 1024
DEFAULT_TTL_S = 60.0
DEFAULT_WORKERS = 8
# Smallest piece a span is split into for concurrent ranged GETs.
CHUNK_BYTES = 8 * 1024 * 1024
# Largest piece: bounds the bytes a fetch holds in memory (one piece per
# worker in flight).
MAX_PIECE_BYTES = 4 * CHUNK_BYTES
# Gaps up to this size between wanted ranges are fetched rather than paying
# for another request. Requests run concurrently, so a gap costs bandwidth
# while a request mostly costs server work; 64 KiB merges row-by-row and
# tile-by-tile spans without dragging in much the read does not need.
DEFAULT_GAP_BYTES = 64 * 1024
# Upper bound on separate requests per ensure(); gaps widen to stay below it.
MAX_REQUESTS = 256
# Bytes fetched by the validating GET of a new entry (headers live there).
OPEN_HEAD_BYTES = 64 * 1024
# Entries used this recently are never evicted (another reader may be on them).
EVICT_GRACE_S = 30.0
# A look at all entries takes longer than a request when there are thousands of them. So
# there is one after so many seconds, or when this process has added this part of the
# budget. Before that, only entries of other processes could be too many.
LOOK_AGAIN_S = 10.0
LOOK_AGAIN_PART = 16
# An entry in use says so again after so many seconds, which keeps it from eviction.
TOUCH_AGAIN_S = 5.0
# So many entries keep their file open for the next read, and so many are known at all.
MOST_OPEN = 64
MOST_ENTRIES = 1024
# A range can take a block of the disk more at both ends.
BLOCKS = 8192
# A read of more than the budget may leave this part of what is free on the disk there.
PART_OF_DISK = 10
_BUDGETS = ("TORCHFITS_RANGE_CACHE_BYTES", "TORCHFITS_CACHE_MAX_BYTES")
# The errors of a disk without room, and of a user who may not have more of it.
_NO_ROOM = (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC))
_INDEX_VERSION = 1  # bump when the index layout changes


class PartialUnsupported(RuntimeError, TorchFitsError):
    """This object cannot be read partially here; use a full download."""


class _DataFileReplaced(RangeSourceChanged):
    """The data file was evicted or replaced while bytes were written to it:
    they landed in an unlinked file and must not be recorded."""


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------


def _env_number(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        _log.warning("%s=%r is not a number; using %g", name, raw, default)
        return default
    if value != value or value < minimum:  # NaN or below range
        _log.warning("%s=%r is out of range; using %g", name, raw, default)
        return default
    return value


#: What :func:`range_cache_root` goes by, the folder that it has found, and until when
#: nobody has to look again whether this user can keep files there.
_usable: tuple[tuple[object, ...], Path, float] | None = None


def range_cache_root() -> Path:
    """Directory of the byte-range cache (``TORCHFITS_RANGE_CACHE``)."""
    global _usable
    override = os.environ.get("TORCHFITS_RANGE_CACHE", "").strip()
    # Each read of a URL asks for this several times.
    names = ("TORCHFITS_CACHE_DIR", "XDG_CACHE_HOME", "HOME")
    user_id = os.geteuid() if hasattr(os, "geteuid") else 0
    basis = (override, *map(os.environ.get, names), user_id)
    known, now = _usable, time.monotonic()
    if known is not None and known[0] == basis and now < known[2]:
        return known[1]
    if override:
        folder = Path(override).expanduser()
    else:
        from torchfits.cache import cache_root

        folder = cache_root() / "ranges"
    is_there = is_of_other = False
    with contextlib.suppress(OSError):
        is_of_other = _posix.owned_by_other_user(os.stat(folder))
        is_there = True
    if not is_of_other and _can_write(folder):
        if is_there:
            _usable = (basis, folder, now + 1.0)
        return folder
    # A shared cache of someone else. The files here change all the time, so they are for
    # the one who has made them.
    from torchfits._cache_store import local_tier_root

    user = str(os.getuid()) if hasattr(os, "getuid") else ""
    others = [folder / user, folder.with_name(f"{folder.name}-{user}")]
    local, _ = local_tier_root()
    if local is not None:
        others.append(local / "ranges")
    return next(filter(_can_write, others), folder)


def _can_write(folder: Path) -> bool:
    """Whether this user can make files in *folder*, and *folder* if it is not there."""
    # (Path.exists() is an error in a folder that this user cannot look into.)
    while not os.path.exists(folder) and folder != folder.parent:
        folder = folder.parent
    return os.access(folder, os.W_OK)


# Consecutive "replaced" refusals that a remote scan retries
# (remote_partial.is_fill_race) before it gives up. Each refusal is
# another reader's fill of new bytes, and a version has finitely many; a busy
# neighbour on a loaded machine can land several in a row on one batch.
FILL_RACE_RETRIES = 10
# So often in a row can a local copy be gone before a read is through with it.
MOST_NEW_COPIES = 4


def range_cache_budget() -> int:
    """Byte budget of the range cache (``TORCHFITS_RANGE_CACHE_BYTES``)."""
    return int(_env_number("TORCHFITS_RANGE_CACHE_BYTES", DEFAULT_BUDGET_BYTES))


def range_cache_ttl() -> float:
    """Seconds an entry's version is trusted (``TORCHFITS_RANGE_CACHE_TTL``)."""
    return _env_number("TORCHFITS_RANGE_CACHE_TTL", DEFAULT_TTL_S)


def piece_bytes(total: int, workers: int) -> int:
    """Size of the pieces *total* missing bytes are fetched in.

    Pieces of ``ceil(total / workers)`` bytes, clamped to
    [:data:`CHUNK_BYTES`, :data:`MAX_PIECE_BYTES`]: a span of up to
    ``workers * MAX_PIECE_BYTES`` takes one round of concurrent requests and
    no request waits for a free worker. Fixed 8 MiB pieces left a 75 MB HDU
    one piece more than eight workers, fetched alone after the others.
    """
    return min(MAX_PIECE_BYTES, max(CHUNK_BYTES, -(-total // max(1, workers))))


def range_fetch_workers() -> int:
    """Concurrent ranged GETs per read (``TORCHFITS_HTTP_RANGE_WORKERS``)."""
    return max(
        1, int(_env_number("TORCHFITS_HTTP_RANGE_WORKERS", DEFAULT_WORKERS, minimum=1))
    )


def _offline() -> bool:
    """``TORCHFITS_OFFLINE``: cached ranges are served without revalidation
    and a missing range is an :class:`OfflineError` (no request goes out)."""
    flag = os.environ.get("TORCHFITS_OFFLINE", "").strip().lower()
    return flag not in ("", "0", "off", "no", "false", "none", "disable", "disabled")


def _fsync_enabled() -> bool:
    return _base.durable()


# ---------------------------------------------------------------------------
# interval arithmetic
# ---------------------------------------------------------------------------


def coalesce(ranges: Iterable[Range], gap: int = 0) -> list[Range]:
    """Sort and merge half-open ranges; gaps of at most *gap* bytes merge too."""
    items = sorted((int(s), int(e)) for s, e in ranges if e > s)
    out: list[Range] = []
    for start, end in items:
        if out and start <= out[-1][1] + gap:
            if end > out[-1][1]:
                out[-1] = (out[-1][0], end)
        else:
            out.append((start, end))
    return out


def subtract(wanted: Sequence[Range], have: Sequence[Range]) -> list[Range]:
    """Parts of the sorted, merged *wanted* not covered by sorted *have*."""
    out: list[Range] = []
    j = 0
    for start, end in wanted:
        cur = start
        while j < len(have) and have[j][1] <= cur:
            j += 1
        k = j
        while cur < end and k < len(have) and have[k][0] < end:
            hs, he = have[k]
            if hs > cur:
                out.append((cur, hs))
            cur = max(cur, he)
            k += 1
        if cur < end:
            out.append((cur, end))
    return out


def _covered(have: Sequence[Range], start: int, end: int) -> bool:
    return not subtract([(start, end)], have)


def _read_exactly(body: Any, n: int) -> bytes:
    """Read *n* bytes from a response (fewer only at the end of the body)."""
    parts: list[bytes] = []
    got = 0
    while got < n:
        piece = body.read(n - got)
        if not piece:
            break
        parts.append(piece)
        got += len(piece)
    return b"".join(parts)


def total_bytes(ranges: Iterable[Range]) -> int:
    return sum(e - s for s, e in ranges)


# ---------------------------------------------------------------------------
# statistics (process-local; tests and benchmarks read them)
# ---------------------------------------------------------------------------

_stats_lock = threading.Lock()
_stats = {
    "requests": 0,
    "bytes_fetched": 0,
    "ensure_calls": 0,
    "ensure_hits": 0,
    "retries": 0,
}


def range_cache_stats(reset: bool = False) -> dict[str, int]:
    """Counters of this process: ranged GETs, bytes fetched, cache hits."""
    with _stats_lock:
        out = dict(_stats)
        if reset:
            for key in _stats:
                _stats[key] = 0
    return out


def _count(**deltas: int) -> None:
    with _stats_lock:
        for key, value in deltas.items():
            _stats[key] += value


def _record(source: RangeSource, nbytes: int, started: float) -> None:
    """Per-source throughput of one ranged transfer (``get_cache_stats``)."""
    from torchfits._cache_store import record_transfer

    record_transfer(
        source.key,
        _shown(source),
        nbytes,
        time.perf_counter() - started,
        what="range",
    )


# ---------------------------------------------------------------------------
# thread pool (per process: a forked DataLoader worker builds its own)
# ---------------------------------------------------------------------------

_executor_lock = threading.Lock()
_executor: tuple[int, int, DaemonPool] | None = None


def _pool() -> DaemonPool:
    global _executor
    workers = range_fetch_workers()
    with _executor_lock:
        if _executor is None or _executor[0] != os.getpid() or _executor[1] != workers:
            _executor = (
                os.getpid(),
                workers,
                DaemonPool(workers, "torchfits-range"),
            )
        return _executor[2]


# ---------------------------------------------------------------------------
# entries
# ---------------------------------------------------------------------------


@contextmanager
def _flock(path: Path, going: Path | None = None) -> Iterator[None]:
    """The lock of an entry. Its file can be a second name of *going*, which the caller
    is about to remove, if the disk has no room for one more file."""
    if _fcntl is None:
        yield
        return
    flags = os.O_RDWR | os.O_CREAT | O_NOFOLLOW | O_CLOEXEC
    for left in reversed(range(MOST_NEW_LOCKS)):
        try:
            fd = open_lock_file(path, flags, 0o600)
        except FileNotFoundError:  # somebody has removed the whole folder meanwhile
            _posix.make_folder(path.parent)
            fd = open_lock_file(path, flags, 0o600)
        except OSError as exc:
            if going is None:
                raise
            _base.lock_file_without_room(path, going, exc)
            fd = open_lock_file(path, flags, 0o600)
        try:
            # False: no flock on this filesystem. Index updates are still atomic
            # renames and data only ever goes from hole to fetched, so the worst
            # case is ranges another process recorded being lost (fetched again
            # later), never wrong bytes.
            is_locked = flock_exclusive(_fcntl, fd, path)
            if left and is_locked and is_removed(fd, path):
                continue  # an eviction, and the next process makes a new one
            yield
            return
        finally:
            close_lock_file(_fcntl, fd)


@contextmanager
def _being_filled(fd: int) -> Iterator[None]:
    """Keep other programs from evicting this data file: a request can take longer than
    :data:`EVICT_GRACE_S`. The lock ends with this program, whatever happens to it."""
    is_locked = False
    if _fcntl is not None:
        with contextlib.suppress(OSError):  # e.g. a filesystem without locks
            _fcntl.flock(fd, _fcntl.LOCK_SH | _fcntl.LOCK_NB)
            is_locked = True
    try:
        yield
    finally:
        if is_locked:
            with contextlib.suppress(OSError):
                _fcntl.flock(fd, _fcntl.LOCK_UN)


def _is_being_filled(path: Path) -> bool:
    """Whether somebody fetches a part of this data file now."""
    if _fcntl is None:
        return False
    try:
        fd = _posix.open(path, os.O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
    except OSError:
        return False
    try:
        _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        return False
    finally:
        os.close(fd)
    return False


def _with_retries(call: Callable[[], _T], source: RangeSource) -> _T:
    """*call()* with the fetch retry policy of whole-file downloads.

    Dropped connections, timeouts, throttling (429, honouring
    ``Retry-After``) and 5xx are retried ``TORCHFITS_FETCH_RETRIES`` times
    with full-jitter exponential backoff; anything else (404, 401/403, a
    changed object, Range not supported) is raised at once.
    """
    budget = _base.fetch_retries()
    attempt = 0
    while True:
        try:
            return call()
        except Exception as exc:
            if attempt >= budget or not _base.is_transient(exc):
                if isinstance(exc, TorchFitsError) or not isinstance(
                    exc, (http.client.HTTPException, ConnectionError, TimeoutError)
                ):
                    raise
                raise _base.transport_error(_shown(source), exc) from exc
            delay = _base.backoff_delay(attempt, _base.retry_after_of(exc))
            attempt += 1
            _count(retries=1)
            _log.warning(
                "transient failure reading %s (%s); retry %d/%d in %.1fs",
                _shown(source),
                scrub_secrets(str(exc)),
                attempt,
                budget,
                delay,
            )
            _base.sleep(delay)


def _shown(source: RangeSource) -> str:
    """*source* for messages: redacted, never a signed URL's secrets."""
    shown = getattr(source, "display", None)
    if isinstance(shown, str):
        return shown
    from torchfits._sources.base import redact_uri

    return redact_uri(source.key)


def _room(st: os.stat_result) -> int:
    """How many bytes a file takes on the disk."""
    return int(getattr(st, "st_blocks", 0)) * 512


def _file_ident(path: Path) -> tuple[int, int] | None:
    """``(st_dev, st_ino)`` of *path*, or ``None`` when it is not a file."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino)


# The files of an entry: its bytes, its index (also a new one that is not complete yet),
# and its lock.
_OWN_NAME = re.compile(
    r"[0-9a-f]{32}(?:(?:-[0-9a-f]+)+\.fits|\.json(?:\.[0-9a-f]+\.tmp)?|\.lock)"
)


def _version_tag(stat: SourceStat) -> str:
    return hashlib.sha256(stat.version.encode("utf-8")).hexdigest()[:12]


class RangeEntry:
    """One remote object in the cache: a sparse file plus its range index."""

    def __init__(self, cache: RangeCache, source: RangeSource, name: str = "") -> None:
        self._cache = cache
        self.source = source
        key = source.key + name
        self.key_sha256 = hashlib.sha256(key.encode("utf-8")).hexdigest()
        self.digest = self.key_sha256[:32]
        self.index_path = cache.root / f"{self.digest}.json"
        self.lock_path = cache.root / f"{self.digest}.lock"
        self._lock = threading.RLock()
        self._fd: int | None = None
        self._fd_path: Path | None = None
        # (st_dev, st_ino) of the data file this entry trusts, once known.
        self._ident: tuple[int, int] | None = None
        # Wall time the data file was started (weak-validator check).
        self._created = 0.0
        self.stat: SourceStat | None = None
        self.data_path: Path | None = None
        self.ranges: list[Range] = []
        # When this process last validated the entry (monotonic seconds);
        # None: never (a monotonic 0 is the machine's boot, not "long ago").
        self._validated_at: float | None = None
        # An open-ended response positioned at an offset (see open()).
        self._stream: tuple[Any, int] | None = None
        # Fetched but not yet written (ensure(defer=True)): (offset, bytes).
        self._staged: list[tuple[int, bytes]] = []
        # When open() last found the entry current (monotonic seconds).
        self._checked_at = float("-inf")
        # When the index last got a new time (monotonic seconds).
        self._touched_at = float("-inf")
        # The entry from which one reader has made this one for itself (own_copy()).
        self._origin: RangeEntry | None = None
        # Nobody needs the files of this entry any more (see end()).
        self._is_over = False
        #: Bumped whenever new bytes land in the data file (readers holding
        #: buffered handles on it reopen when it changes).
        self.generation = 0

    def __del__(self) -> None:
        self._close_fd()

    # -- index ------------------------------------------------------------

    def _load_index(self) -> dict[str, Any] | None:
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(raw, dict) or raw.get("version") != _INDEX_VERSION:
            return None
        if raw.get("key_sha256") != self.key_sha256:
            return None
        data = raw.get("data")
        # Only a data file of this entry, in this directory: the index of a
        # shared cache directory must not steer writes or unlinks elsewhere.
        if not isinstance(data, str) or not re.fullmatch(
            rf"{self.digest}-[0-9a-f]{{12}}(?:-[0-9a-f]{{16}})?\.fits", data
        ):
            return None
        return raw

    def _write_index(
        self, stat: SourceStat, data_name: str, ranges: list[Range]
    ) -> None:
        payload = {
            "version": _INDEX_VERSION,
            # A digest, not the URL: a signed URL's query is a credential.
            "key_sha256": self.key_sha256,
            "size": stat.size,
            "etag": stat.etag,
            "last_modified": stat.last_modified,
            "has_old_time": stat.has_old_time,
            "data": data_name,
            "ranges": [[s, e] for s, e in ranges],
            "validated": time.time(),
            "created": self._created,
        }
        tmp = self.index_path.with_name(
            f"{self.index_path.name}.{secrets.token_hex(8)}.tmp"
        )
        fd = _posix.open(
            tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600
        )
        try:
            try:
                _posix.pwrite_all(fd, json.dumps(payload).encode("utf-8"), 0)
            finally:
                os.close(fd)
            os.replace(tmp, self.index_path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def _adopt(self, raw: dict[str, Any]) -> None:
        stat = SourceStat(
            size=int(raw["size"]),
            etag=raw.get("etag"),
            last_modified=raw.get("last_modified"),
            has_old_time=raw.get("has_old_time") is True,
        )
        data_path = self._cache.root / str(raw["data"])
        ranges = coalesce(
            (int(s), int(e)) for s, e in raw.get("ranges", []) if 0 <= s < e
        )
        ident = _file_ident(data_path)
        if ranges != self.ranges or data_path != self.data_path or ident != self._ident:
            # Bytes another process (or another entry object) fetched:
            # buffered readers of the data file must reopen, exactly as for
            # this entry's own fetches.
            self.generation += 1
        if ident != self._ident or data_path != self.data_path:
            # Another file (evicted and re-created elsewhere): the open
            # descriptor names the old one.
            self._close_fd()
        self._ident = ident
        if data_path != self.data_path:
            # Another version's file: bytes staged for the old one must
            # never be committed into it.
            self._staged = []
        self.stat = stat
        self.data_path = data_path
        self.ranges = ranges
        try:
            self._created = float(raw.get("created", 0.0))
        except (TypeError, ValueError):
            self._created = 0.0

    # -- data file --------------------------------------------------------

    def _data_name(self, stat: SourceStat) -> str:
        # The nonce makes every created file a new name: a reader holding the
        # old one never mistakes a re-created (empty) file for its own.
        return f"{self.digest}-{_version_tag(stat)}-{secrets.token_hex(8)}.fits"

    def _create_data_file(self, path: Path, size: int) -> None:
        fd = _posix.open(
            path, os.O_RDWR | os.O_CREAT | os.O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600
        )
        try:
            if os.fstat(fd).st_size != size:
                os.ftruncate(fd, size)
            st = os.fstat(fd)
            is_full = size > (4 << 20) and _room(st) >= min(size, 4 << 20)
            if is_full and not _posix.counts_holes(st.st_dev):
                raise PartialUnsupported(
                    f"{path.parent}: filesystem does not keep sparse files; "
                    "partial remote reads need one (set TORCHFITS_RANGE_CACHE)"
                )
        except BaseException:
            os.close(fd)
            path.unlink(missing_ok=True)
            raise
        os.close(fd)

    def let_go(self) -> None:
        """Close the file until the next read, unless somebody works with it now.

        Who does so finds out that the file is gone, if it is, and closes it then.
        """
        if self._lock.acquire(blocking=False):
            try:
                self._close_fd()
            finally:
                self._lock.release()

    def _close_fd(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
            self._fd_path = None

    def _open_fd(self) -> int:
        assert self.data_path is not None
        if self._fd is not None and self._fd_path == self.data_path:
            return self._fd
        self._close_fd()
        try:
            fd = _posix.open(self.data_path, os.O_RDWR | O_NOFOLLOW | O_CLOEXEC)
        except FileNotFoundError as exc:
            raise self._replaced() from exc
        st = os.fstat(fd)
        self._fd = fd
        self._fd_path = self.data_path
        self._ident = (st.st_dev, st.st_ino)
        self._cache.opened(self)
        return fd

    def _validators_trusted(self, stat: SourceStat) -> bool:
        """Whether *stat*'s validators can prove the cached bytes current
        (an index written without such ones is reset)."""
        return stat.pin is not None

    def _file_is_current(self) -> bool:
        """The data file at :attr:`data_path` is still the one this entry
        trusts (not evicted, not replaced by a re-created file)."""
        if self.data_path is None:
            return False
        ident = _file_ident(self.data_path)
        if ident is None:
            return False
        return self._ident is None or ident == self._ident

    def _resync(self) -> None:
        """Follow the index after the data file was evicted or replaced by
        another process: adopt the file it names now (its ranges, not ours),
        or start a fresh one for the same version."""
        if self._is_over:
            raise self._ended()
        assert self.stat is not None
        stat = self.stat
        self._close_fd()
        self._staged = []
        with _flock(self.lock_path):
            raw = self._load_index()
            if raw is not None:
                self._ident = None
                self._adopt(raw)
                self.generation += 1
            if raw is None or self.data_path is None or not self.data_path.is_file():
                self._reset_to(stat)
            elif self.stat is None or not self.stat.same_version(stat):
                raise RangeSourceChanged(
                    f"{_shown(self.source)}: remote file changed during the read"
                )

    def _reset_to(self, stat: SourceStat, head: bytes | None = None) -> None:
        """Start a fresh data file for *stat* (caller holds the flock),
        holding *head* (the object's leading bytes) when given: one index
        write for a new entry instead of two."""
        old = self.data_path
        # The descriptor may name an unlinked file.
        self._close_fd()
        name = self._data_name(stat)
        path = self._cache.root / name
        if old is not None and old != path:
            old.unlink(missing_ok=True)
        self._create_data_file(path, stat.size)
        self._ident = _file_ident(path)
        self._created = time.time()
        ranges: list[Range] = []
        if head:
            head = head[: stat.size]
            fd = _posix.open(path, os.O_WRONLY | O_NOFOLLOW | O_CLOEXEC)
            try:
                _posix.pwrite_all(fd, head, 0)
                if _fsync_enabled():
                    os.fsync(fd)
            finally:
                os.close(fd)
            ranges = [(0, len(head))]
        self._write_index(stat, name, ranges)
        self.stat = stat
        self.data_path = path
        self.ranges = ranges
        self._staged = []  # fetched for the old version
        self._validated_at = time.monotonic()
        self.generation += 1

    # -- public -----------------------------------------------------------

    @property
    def size(self) -> int:
        return self._version().size

    def open(self, *, stream: bool = False, head_bytes: int = 0) -> None:
        """Load (or create) the entry and make sure its version is current.

        Validation costs one small ranged GET; when the leading bytes of the
        object are not cached yet that GET fetches :data:`OPEN_HEAD_BYTES`
        of them (the primary header, usually more), so it is not wasted.

        With ``stream=True`` (a read that will want the object from its
        start, e.g. the primary HDU) that GET is open-ended: after the head
        the body stays open, and the next :meth:`ensure` that needs the
        bytes right after it reads them from the same response instead of
        paying another round trip. :meth:`close_stream` drops it.
        """
        added = self._with_files(lambda: self._open_once(stream, head_bytes))
        if added:
            self._cache.enforce_budget(keep=self.digest, added=added + BLOCKS)

    def _with_files(self, work: Callable[[], _T]) -> _T:
        """*work()*, which begins again when somebody removes the files of this entry, or
        the whole folder, in the meantime."""
        for _ in range(MOST_NEW_COPIES):
            try:
                return self._with_room(work)
            except FileNotFoundError as exc:
                is_ours = exc.errno == errno.ENOENT and self.digest in str(exc.filename)
                if not is_ours:
                    raise
                removed = exc
        raise self._always_removed() from removed

    def _always_removed(self) -> PartialUnsupported:
        return PartialUnsupported(
            f"{_shown(self.source)}: somebody removes the local copy again and again"
        )

    def _with_room(self, work: Callable[[], _T]) -> _T:
        """*work()*, again as long as others make room on a full disk."""
        steps = self._cache.make_room(keep=self.digest)
        for times_full in itertools.count():
            try:
                return work()
            except CacheFullError:
                raise
            except OSError as exc:
                if exc.errno not in _NO_ROOM:
                    raise
                if next(steps, None) is None:
                    raise CacheFullError(
                        exc.errno,
                        f"no room for the parts of {_shown(self.source)} that this "
                        f"read needs in {self._cache.root}, also without what was read "
                        "before (TORCHFITS_RANGE_CACHE names another folder)",
                    ) from exc
                if times_full:
                    # A file system can count late what has gone, above all for a quota.
                    _base.sleep(min(0.05 * 2**times_full, 1.0))
        raise AssertionError("unreachable")

    def _open_once(self, stream: bool, head_bytes: int) -> int:
        """How many bytes the cache has got by it."""
        with self._lock:
            ttl = range_cache_ttl()
            if (
                ttl > 0
                and self.stat is not None
                and self.data_path is not None
                and time.monotonic() - self._checked_at < ttl
                and self._file_is_current()
            ):
                # Checked recently in this process: the warm path costs no
                # request and no index read.
                self._touch()
                return 0
            _posix.make_folder(self._cache.root)
            check_cache_dir(self._cache.root)
            # A URL that does not exist shall not leave the file of a lock.
            is_known = self.index_path.exists()
            with _flock(self.lock_path) if is_known else contextlib.nullcontext():
                raw = self._load_index() if is_known else None
                if raw is not None:
                    self._adopt(raw)
                    fresh = _offline() or (
                        ttl > 0
                        and (
                            (
                                self._validated_at is not None
                                and time.monotonic() - self._validated_at < ttl
                            )
                            or time.time() - float(raw.get("validated", 0)) < ttl
                        )
                    )
                    if self.data_path is None or not self.data_path.is_file():
                        raw = None
                    elif fresh:
                        self._touch()
                        self._checked_at = time.monotonic()
                        return 0
            # Validate (or learn) the version: one small ranged GET.
            head: bytes | None = None
            head_written = False
            body: Any = None
            if raw is None or not self.ranges or self.ranges[0][0] != 0:
                opener = getattr(self.source, "open_stream", None)

                def probe() -> tuple[bytes, SourceStat, Any]:
                    if stream and opener is not None:
                        got, current = opener(0)
                        try:
                            head = _read_exactly(
                                got, min(OPEN_HEAD_BYTES, current.size)
                            )
                        except BaseException:
                            got.close()
                            raise
                        return head, current, got
                    head, current = self.source.read_range(
                        0, head_bytes or OPEN_HEAD_BYTES
                    )
                    return head, current, None

                started = time.perf_counter()
                head, current, body = _with_retries(probe, self.source)
                _count(requests=1, bytes_fetched=len(head))
                _record(self.source, len(head), started)
            else:
                current = _with_retries(self.source.stat, self.source)
                _count(requests=1)
            if current.pin is None:
                # A change of the object could not be seen: a rewrite that keeps the
                # size and the (one-second) Last-Modified reads as the same version,
                # and its bytes would be mixed with the old ones.
                if body is not None:
                    body.close()
                raise PartialUnsupported(
                    f"{_shown(self.source)}: neither a strong ETag nor a "
                    "Last-Modified of more than a minute ago to pin the version "
                    "of cached ranges"
                )
            with _flock(self.lock_path):
                raw = self._load_index()
                if raw is not None:
                    self._adopt(raw)
                if (
                    raw is None
                    or self.stat is None
                    or not self.stat.same_version(current)
                    or not self._validators_trusted(self.stat)
                    or self.data_path is None
                    or not self.data_path.is_file()
                ):
                    self._reset_to(current, head)
                    head_written = True  # in the new file and its index
                else:
                    self._write_index(self.stat, self.data_path.name, self.ranges)
                    self._validated_at = time.monotonic()
                self._touch()
                self._checked_at = time.monotonic()
            if head and not head_written:
                try:
                    fd = self._open_fd()
                    _posix.pwrite_all(fd, head, 0)
                    self._record([(0, len(head))])
                except _DataFileReplaced:
                    self._resync()  # the head is fetched again when needed
            if body is not None:
                self.close_stream()
                if head is not None and len(head) < self.size:
                    self._stream = (body, len(head))
                else:
                    body.close()
            return len(head or b"")

    def close_stream(self) -> None:
        """Close the open-ended response :meth:`open` kept, if any."""
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream[0].close()
            except Exception:  # noqa: BLE001 - closing a socket we abandon
                pass

    def invalidate(self) -> None:
        """Forget every cached byte of this object (it changed remotely)."""
        origin, stat = self._origin, self.stat
        if origin is not None and stat is not None:
            there = origin.stat
            if there is not None and there.same_version(stat):
                origin.invalidate()  # or the next read would trust it for a while
        with self._lock, _flock(self.lock_path):
            self.close_stream()
            self._staged = []
            if self.data_path is not None:
                self.data_path.unlink(missing_ok=True)
            self.index_path.unlink(missing_ok=True)
            self._close_fd()
            self._ident = None
            self.stat = None
            self.data_path = None
            self.ranges = []
            self._validated_at = None
            self._checked_at = float("-inf")
            self.generation += 1

    def begin_with(self, parts: Iterable[Range], of: RangeEntry) -> None:
        """Go on with a new file that only has these parts of what ``of`` has.

        ``of`` is this entry itself, or another one of the same object. This is for an
        entry of one reader alone (:meth:`own_copy`), who has read the others.
        """
        wanted = coalesce(parts)
        self._with_files(lambda: self._begin_with(wanted, of))

    def _begin_with(self, wanted: list[Range], of: RangeEntry) -> None:
        with of._lock, self._lock:
            stat = of._version()
            kept: list[tuple[int, bytes]] = []
            with contextlib.suppress(_DataFileReplaced):  # then they are fetched again
                fd = of._open_fd()
                for start, end in subtract(wanted, subtract(wanted, of.ranges)):
                    kept.append((start, _posix.pread_all(fd, end - start, start)))
            old, staged = self.data_path, self._staged
            with _flock(self.lock_path):
                self._reset_to(stat)
            # For the same version, and only in memory.
            self._staged = staged
            hook = self._cache.on_new_bytes
            if old is not None and hook is not None:
                hook(str(old))  # an open file keeps its room on the disk
            with contextlib.suppress(_DataFileReplaced):
                fd = self._open_fd()
                for start, data in kept:
                    _posix.pwrite_all(fd, data, start)
                self._record([(start, start + len(data)) for start, data in kept])

    def own_copy(self, parts: Iterable[Range]) -> RangeEntry:
        """Another entry of the same object for one reader alone, with these parts of
        what is here. The reader has to :meth:`end` it."""
        own = RangeEntry(self._cache, self.source, secrets.token_hex(16))
        own._origin = self
        own.begin_with(parts, of=self)
        return own

    def room_for(self, nbytes: int, readers: int = 1) -> int | None:
        return self._cache.room_for(nbytes, readers)

    def end(self) -> None:
        """Remove the files of an entry that one reader has had alone."""
        self._is_over = True
        path = self.data_path
        self._cache._evict(self.digest)
        hook = self._cache.on_new_bytes
        if path is not None and hook is not None:
            hook(str(path))

    def _ended(self) -> PartialUnsupported:
        return PartialUnsupported(f"{_shown(self.source)}: this read has ended")

    def _replaced(self) -> _DataFileReplaced:
        return _DataFileReplaced(
            f"{_shown(self.source)}: cache file replaced during the read"
        )

    def _version(self) -> SourceStat:
        """The version that the bytes here belong to."""
        if self._is_over:
            raise self._ended()
        if self.stat is None or self.data_path is None:
            # Another reader of the same URL has seen the change.
            raise RangeSourceChanged(
                f"{_shown(self.source)}: remote file changed during the read"
            )
        return self.stat

    def _touch(self) -> None:
        self._touched_at = time.monotonic()
        try:
            os.utime(self.index_path)
        except OSError:
            pass

    def missing(self, ranges: Iterable[Range], gap: int = 0) -> list[Range]:
        size = self.size
        wanted = coalesce(((max(0, s), min(size, e)) for s, e in ranges), gap=gap)
        have = self.ranges
        if self._staged:
            have = coalesce([*have, *((o, o + len(b)) for o, b in self._staged)])
        return subtract(wanted, have)

    def commit_staged(self, within: Iterable[Range] | None = None) -> None:
        """Write the bytes a deferred :meth:`ensure` fetched into the file.

        Writing changes the data file's mtime/ctime, which native readers
        holding it open treat as a replaced file; deferring lets a background
        prefetch run while such a reader is active and publish its bytes only
        once the reader is done. ``within``: only the staged pieces that
        overlap these ranges (the rest stay staged).
        """
        with self._lock:
            if within is None:
                staged, self._staged = self._staged, []
            else:
                spans = list(within)
                staged = []
                keep: list[tuple[int, bytes]] = []
                for piece in self._staged:
                    lo, hi = piece[0], piece[0] + len(piece[1])
                    hit = any(s < hi and lo < e for s, e in spans)
                    (staged if hit else keep).append(piece)
                self._staged = keep
            if staged:
                self._with_room(lambda: self._write_staged(staged))

    def _write_staged(self, staged: list[tuple[int, bytes]]) -> None:
        if self.stat is None or self.data_path is None:
            return
        try:
            fd = self._open_fd()
            for offset, data in staged:
                _posix.pwrite_all(fd, data, offset)
            self._record([(o, o + len(b)) for o, b in staged])
        except _DataFileReplaced:
            # Prefetched into a file that is gone: drop them (the read
            # fetches what it still needs).
            self._resync()

    def ensure(
        self,
        ranges: Iterable[Range],
        *,
        gap: int = DEFAULT_GAP_BYTES,
        defer: bool = False,
    ) -> int:
        """Fetch whatever part of *ranges* is not cached; return bytes fetched.

        ``defer=True`` keeps the fetched bytes in memory until
        :meth:`commit_staged` (see there). Raises :class:`RangeSourceChanged`
        (after dropping the entry) when the remote object changed under the
        cached version.
        """
        wanted = list(ranges)
        return self._with_files(lambda: self._ensure_here(wanted, gap, defer))

    def _ensure_here(self, wanted: list[Range], gap: int, defer: bool) -> int:
        for _ in range(MOST_NEW_COPIES):
            try:
                return self._ensure_once(wanted, gap, defer)
            except _DataFileReplaced:
                # Evicted (and maybe re-created) by another process while this
                # fetch wrote: follow the index and fetch again.
                with self._lock:
                    self._resync()
        try:
            return self._ensure_once(wanted, gap, defer)
        except _DataFileReplaced as exc:
            raise self._always_removed() from exc

    def _ensure_once(self, wanted: list[Range], gap: int, defer: bool) -> int:
        with self._lock:
            self._version()
            _count(ensure_calls=1)
            if time.monotonic() - self._touched_at > TOUCH_AGAIN_S:
                self._touch()  # a long scan may find all of its rows here
            if not defer and self._staged:
                # missing() counts staged bytes as cached, but the caller
                # reads the data file next: a background prefetch may have
                # staged these ranges after the caller's commit_staged().
                # Write them now, or they read back as holes (zeros).
                self.commit_staged(within=wanted)
            if not self._file_is_current():
                # Evicted (or evicted and re-created) by another process:
                # the in-memory ranges describe a file that is gone.
                self._resync()
            if not self.missing(wanted):
                # Ranges only grow within a version: nothing to fetch, and no
                # index read either (the warm path).
                _count(ensure_hits=1)
                return 0
            # Refresh from the index first: another process may have fetched.
            raw = self._load_index()
            assert self.data_path is not None
            if raw is not None and raw.get("data") == self.data_path.name:
                self._adopt(raw)
            missing = self.missing(wanted)
            if not missing:
                _count(ensure_hits=1)
                return 0
            # Coalesce the missing spans: small gaps are cheaper fetched than
            # paid for with a round trip; bound the number of requests.
            g = gap
            missing = coalesce(missing, gap=g)
            while len(missing) > MAX_REQUESTS:
                g = max(g * 2, 4096)
                missing = coalesce(missing, gap=g)
            # The open-ended response of open(), if the first span it can
            # serve starts at (or just past) its position: read it there.
            piece = piece_bytes(total_bytes(missing), range_fetch_workers())
            stream_job: Range | None = None
            if self._stream is not None and defer:
                self.close_stream()
            if self._stream is not None:
                at = self._stream[1]
                for i, (start, end) in enumerate(missing):
                    if end > at and start - at <= g:
                        # The stream serves a span of up to MAX_PIECE_BYTES
                        # whole: more connections only pay their handshakes
                        # and slow starts on a link they share (a cold 16 MB
                        # image over the harness's simulated WAN: 219 ms
                        # split, 188 ms on the stream). A larger span's first
                        # piece comes from the stream and ranged GETs fetch
                        # the rest alongside it: a whole 75 MB HDU on the one
                        # stream ran at a single connection's rate, 4.8 s
                        # from CANFAR to S3 us-east-1, where staging the
                        # whole 224 MB file with concurrent requests took
                        # 4.1 s.
                        whole = end - at <= MAX_PIECE_BYTES
                        stream_job = (at, end if whole else min(end, at + piece))
                        if stream_job[1] < end:
                            missing[i] = (stream_job[1], end)
                        else:
                            del missing[i]
                        break
                    if start > at:
                        break
                if stream_job is None:
                    self.close_stream()
            jobs: list[Range] = [] if stream_job is None else [stream_job]
            for start, end in missing:
                pos = start
                while pos < end:
                    stop = min(end, pos + piece)
                    jobs.append((pos, stop))
                    pos = stop
            fd = self._open_fd()
            stat = self._version()
            source = self.source
            stream = self._stream
            staged: list[tuple[int, bytes]] = []
            staged_lock = threading.Lock()

            def write(data: bytes | memoryview, at: int) -> None:
                _posix.pwrite_all(fd, data, at)

            stream_broken = False

            def read_exactly(start: int, stop: int) -> bytes:
                # Every job lies inside the object: a shorter body is a
                # dropped connection, never bytes to record as the range.
                data, _st = source.read_range(start, stop, expect=stat)
                if len(data) != stop - start:
                    raise TransientFetchError(
                        f"{_shown(source)}: short range body ({len(data)} of "
                        f"{stop - start} bytes at offset {start})"
                    )
                return data

            def fetch(job: Range) -> Range:
                nonlocal stream_broken
                started = time.perf_counter()
                if job is stream_job and stream is not None:
                    pos = job[0]
                    try:
                        while pos < job[1]:
                            piece = _read_exactly(stream[0], min(1 << 20, job[1] - pos))
                            if not piece:
                                raise TransientFetchError(
                                    f"{_shown(source)}: body ended at offset {pos}"
                                )
                            write(piece, pos)
                            pos += len(piece)
                    except Exception as exc:  # noqa: BLE001 - continued below
                        # A dropped, truncated or stalled stream: the rest of
                        # the span comes from ranged requests (retried, and
                        # pinned to the version) from where it stopped.
                        stream_broken = True
                        _log.debug(
                            "stream of %s broke at %d (%s); continuing with "
                            "ranged requests",
                            _shown(source),
                            pos,
                            scrub_secrets(str(exc)),
                        )
                        while pos < job[1]:
                            stop = min(job[1], pos + CHUNK_BYTES)
                            data = _with_retries(
                                functools.partial(read_exactly, pos, stop), source
                            )
                            write(data, pos)
                            _count(requests=1)
                            pos = stop
                    _count(bytes_fetched=job[1] - job[0])
                    _record(source, job[1] - job[0], started)
                    return job
                data = _with_retries(lambda: read_exactly(job[0], job[1]), source)
                if defer:
                    with staged_lock:
                        staged.append((job[0], data))
                else:
                    write(data, job[0])
                _count(requests=1, bytes_fetched=len(data))
                _record(source, len(data), started)
                return job

            done: list[Range] = []
            error: BaseException | None = None
            with _being_filled(fd):
                if len(jobs) == 1:
                    try:
                        done.append(fetch(jobs[0]))
                    except BaseException as exc:  # noqa: BLE001 - re-raised below
                        error = exc
                else:
                    futures = [_pool().submit(fetch, job) for job in jobs]
                    for future in futures:
                        try:
                            done.append(future.result())
                        except BaseException as exc:  # noqa: BLE001 - re-raised below
                            if error is None or isinstance(exc, RangeSourceChanged):
                                error = exc
            if stream_job is not None:
                if (
                    stream_job in done
                    and stream_job[1] < self.size
                    and not stream_broken
                ):
                    self._stream = (stream[0], stream_job[1]) if stream else None
                else:
                    self.close_stream()
            if isinstance(error, RangeSourceChanged):
                self.invalidate()
                raise error
            if defer:
                self._staged.extend(staged)
            elif done:
                self._record(done)
            if error is not None:
                raise error
            fetched = total_bytes(done)
        on_disk = fetched + BLOCKS * len(done)
        self._cache.enforce_budget(keep=self.digest, added=on_disk)
        return fetched

    def _record(self, done: list[Range]) -> None:
        assert self.stat is not None and self.data_path is not None
        if _fsync_enabled() and self._fd is not None:
            os.fsync(self._fd)
        with _flock(self.lock_path):
            if self._fd is not None:
                # The bytes went through the descriptor: they are only in
                # the cache if it still names the file at data_path (another
                # process may have evicted it, or evicted and re-created it,
                # meanwhile; NFS/Lustre can also serve a stale name).
                held = os.fstat(self._fd)
                ident = _file_ident(self.data_path)
                if held.st_nlink == 0 or ident != (held.st_dev, held.st_ino):
                    raise self._replaced()
            raw = self._load_index()
            have = self.ranges
            if raw is not None and raw.get("data") == self.data_path.name:
                have = coalesce(
                    (int(s), int(e)) for s, e in raw.get("ranges", []) if s < e
                )
            elif raw is not None:
                # Another process moved the entry to another file (a new
                # version, or the same one re-created); the bytes just
                # written belong to a file it already unlinked.
                self._adopt(raw)
                raise self._replaced()
            self.ranges = coalesce([*have, *done])
            self._write_index(self.stat, self.data_path.name, self.ranges)
        self.generation += 1
        self._bump_mtime()
        hook = self._cache.on_new_bytes
        if hook is not None:
            hook(str(self.data_path))

    def _bump_mtime(self) -> None:
        """Give the data file a new, strictly larger mtime.

        Native readers key cached handles by (inode, size, mtime_ns); file
        timestamps come from a coarse clock, so two writes a few
        milliseconds apart can otherwise share one mtime.
        """
        assert self.data_path is not None
        try:
            st = os.stat(self.data_path)
            now = time.time_ns()
            stamp = max(now, st.st_mtime_ns + 1000)
            os.utime(self.data_path, ns=(stamp, stamp))
        except OSError:
            pass

    def read(self, offset: int, n: int, *, readahead: int = 0) -> bytes:
        """Bytes ``[offset, offset+n)`` (clamped to the size), fetched if needed."""
        size = self.size
        end = min(size, offset + n)
        if end <= offset:
            return b""
        with self._lock:
            if not _covered(self.ranges, offset, end):
                self.ensure([(offset, min(size, offset + max(n, readahead)))], gap=0)
            try:
                fd = self._open_fd()
            except _DataFileReplaced:
                # Evicted while nobody had it open here.
                self.ensure([(offset, end)])
                fd = self._open_fd()
            return _posix.pread_all(fd, end - offset, offset)

    def reader(self, *, readahead: int = 64 * 1024) -> RangeReader:
        return RangeReader(self, readahead=readahead)


class RangeReader:
    """Read-only, seekable file object over a :class:`RangeEntry`."""

    def __init__(self, entry: RangeEntry, *, readahead: int) -> None:
        self._entry = entry
        self._pos = 0
        self._readahead = readahead

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self._entry.size - self._pos
        data = self._entry.read(self._pos, n, readahead=self._readahead)
        self._pos += len(data)
        return data

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 1:
            offset += self._pos
        elif whence == 2:
            offset += self._entry.size
        self._pos = max(0, offset)
        return self._pos

    def tell(self) -> int:
        return self._pos

    def set_readahead(self, nbytes: int) -> None:
        """Bytes a later miss fetches at once (at least what it reads)."""
        self._readahead = max(0, int(nbytes))


class RangeCache:
    """The directory of sparse entries, with its byte budget."""

    def __init__(self, root: Path, *, budget: int | None = None) -> None:
        self.root = root
        self._budget = budget
        # The one that was used longest ago comes first.
        self._entries: dict[tuple[int, str], RangeEntry] = {}
        # Those that have their file open, in the order in which they opened it.
        self._open: list[RangeEntry] = []
        self._lock = threading.Lock()
        # What this process has added, and what the last look at the directory found:
        # when it was, how much this process had added, and how much there was.
        self._added = 0
        self._looked: tuple[float, int, int] | None = None
        #: Called with the data-file path after new bytes land in it.
        self.on_new_bytes: Callable[[str], None] | None = None

    @property
    def budget(self) -> int:
        return self._budget if self._budget is not None else range_cache_budget()

    def entry(self, source: RangeSource) -> RangeEntry:
        key = (os.getpid(), source.key)
        with self._lock:
            found = self._entries.pop(key, None) or RangeEntry(self, source)
            self._entries[key] = found
            if len(self._entries) > MOST_ENTRIES:
                # Whoever still has it goes on with it. It is made again from its index.
                del self._entries[next(iter(self._entries))]
            return found

    def room_for(self, nbytes: int, readers: int = 1) -> int | None:
        """How many of so many bytes may be here at the same time, for a reader who does
        not need all of them together. None: all of them may stay.

        They may if they fit in the budget and into half of the room on the disk, so
        that whoever reads them again need not fetch them again. If nobody has set a
        budget, they may also if they do not take much of what is free. Each of
        *readers* has so many bytes, at the same time.
        """
        nbytes *= readers
        if not nbytes:
            return None
        budget, free = self.budget, shutil.disk_usage(self.root).free
        if nbytes > free // 2:
            free += sum(self._usage()[0].values())  # that goes when a disk is full
        if nbytes <= min(budget, free // 2):
            return None
        is_set = self._budget is not None or any(map(os.environ.get, _BUDGETS))
        if nbytes <= free // PART_OF_DISK and not is_set:
            return None
        return min(budget, free // PART_OF_DISK) // (2 * readers)

    def opened(self, entry: RangeEntry) -> None:
        """Remember that ``entry`` has opened its file. A process may only have so many
        open, so if there are too many now, the first ones are closed."""
        with self._lock:
            others = [e for e in self._open if e is not entry and e._fd is not None]
            self._open = [*others, entry]
            too_many = self._open[:-MOST_OPEN]
        for other in too_many:
            other.let_go()

    def enforce_budget(self, *, keep: str | None = None, added: int = 0) -> None:
        """Evict least-recently used entries until the cache fits its budget."""
        budget = self.budget
        with self._lock:
            self._added += added
            added = self._added
            if self._looked is not None:
                at, before, there = self._looked
                new = added - before
                fits = there + new <= budget and new < budget // LOOK_AGAIN_PART
                if fits and time.monotonic() - at < LOOK_AGAIN_S:
                    return
        usage, names = self._usage()
        total = sum(usage.values())
        if total > budget:
            total -= self._evict_until(budget, usage, names, total, keep)
        with self._lock:
            self._looked = (time.monotonic(), added, total)

    def make_room(self, *, keep: str | None = None) -> Iterator[int]:
        """Evict what is needed least, step by step, for a disk that is full. Each step
        says how many bytes that were.

        What nobody has read for a while goes first, then whole files beside it that
        nobody has pinned, and at last what others have just read, who fetch it again.
        """
        from torchfits import _cache_store as store

        if evicted := self.evict_all(keep=keep):
            yield evicted
        needed = 8 << 20
        while evicted := store.evict_beside(self.root, needed):
            yield evicted
            needed *= 2
        if evicted := self.evict_all(keep=keep, grace=0):
            yield evicted

    def evict_all(self, *, keep: str | None = None, grace: float | None = None) -> int:
        """Evict all that nobody is filling or has used for *grace* seconds, and say how
        many bytes that were."""
        usage, names = self._usage()
        evicted = self._evict_until(0, usage, names, sum(usage.values()), keep, grace)
        with self._lock:
            self._looked = None
        return evicted

    def _usage(self) -> tuple[dict[str, int], dict[str, list[str]]]:
        """The bytes on disk of each entry, by its digest, and the names of its data."""
        usage: dict[str, int] = {}
        names: dict[str, list[str]] = {}
        counts_holes = False
        with contextlib.suppress(OSError):
            counts_holes = _posix.counts_holes(os.stat(self.root).st_dev)
        with contextlib.suppress(OSError), os.scandir(self.root) as files:
            for file in files:
                own = _OWN_NAME.fullmatch(file.name)
                if own is None or not file.name.endswith(".fits"):
                    continue
                digest = file.name.split("-", 1)[0]
                with contextlib.suppress(OSError):  # another process has evicted it
                    size = _room(file.stat())
                    if counts_holes:
                        size = min(size, self._fetched(digest, file.name, size))
                    usage[digest] = usage.get(digest, 0) + size
                    names.setdefault(digest, []).append(file.name)
        return usage, names

    def _fetched(self, digest: str, data: str, size: int) -> int:
        """The bytes that the index says are in this data file of *size* bytes."""
        try:
            text = (self.root / f"{digest}.json").read_text(encoding="utf-8")
            raw = json.loads(text)
            if raw["data"] == data:
                return total_bytes(
                    (int(start), int(end)) for start, end in raw["ranges"]
                )
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return size

    def _evict_until(
        self,
        budget: int,
        usage: dict[str, int],
        names: dict[str, list[str]],
        total: int,
        keep: str | None,
        grace: float | None = None,
    ) -> int:
        """How much was evicted. It is some more than there has to be, so that the next
        fetch need not evict again."""
        now, grace = time.time(), EVICT_GRACE_S if grace is None else grace
        candidates: list[tuple[float, str]] = []
        for digest in usage:
            if digest == keep:
                continue
            try:
                used = os.stat(self.root / f"{digest}.json").st_mtime
            except OSError:
                used = 0.0
            if now - used < grace:
                continue
            candidates.append((used, digest))
        evicted = 0
        for _used, digest in sorted(candidates):
            if total - evicted <= budget - budget // LOOK_AGAIN_PART:
                break
            if any(_is_being_filled(self.root / name) for name in names[digest]):
                continue
            try:
                self._evict(digest, names[digest])
            except OSError as exc:
                if exc.errno not in _NO_ROOM:
                    raise
                continue  # not even for the file of its lock
            evicted += usage[digest]
        return evicted

    def _evict(self, digest: str, names: Iterable[str] = ()) -> None:
        """Remove an entry with these files of data, and the one that has come since."""
        lock, index = self.root / f"{digest}.lock", self.root / f"{digest}.json"
        with _flock(lock, index):
            try:
                last = json.loads(index.read_text(encoding="utf-8"))["data"]
            except (OSError, ValueError, KeyError, TypeError):
                last = None
            index.unlink(missing_ok=True)
            for name in {*names, last}:
                if isinstance(name, str) and name.startswith(f"{digest}-"):
                    (self.root / name).unlink(missing_ok=True)
            # Who waits for the lock sees that its file is gone.
            with contextlib.suppress(OSError):
                lock.unlink()
        with self._lock:
            gone = [key for key, e in self._entries.items() if e.digest == digest]
            # Who still has one of them sees that its file is gone, and fetches again.
            entries = [self._entries.pop(key) for key in gone]
            entries += [e for e in self._open if e.digest == digest]
        self._forget(entries)

    def _forget(self, entries: Iterable[RangeEntry]) -> None:
        """Close the files of these entries, which are not in the directory any more:
        they take room on the disk for as long as somebody has them open."""
        for entry in entries:
            path = entry.data_path
            entry.let_go()
            if path is not None and self.on_new_bytes is not None:
                self.on_new_bytes(str(path))

    def clear(self) -> None:
        """Remove every entry, and nothing else that somebody has in this folder."""
        with self._lock:
            entries = {*self._entries.values(), *self._open}
            self._entries.clear()
            self._looked = None
        with contextlib.suppress(OSError):
            for name in os.listdir(self.root):
                if _OWN_NAME.fullmatch(name):
                    (self.root / name).unlink(missing_ok=True)
        self._forget(entries)


_default_lock = threading.Lock()
_default: tuple[Path, RangeCache] | None = None


def default_range_cache() -> RangeCache:
    """The process-wide cache at :func:`range_cache_root` (re-read per call)."""
    global _default
    root = range_cache_root()
    with _default_lock:
        if _default is None or _default[0] != root:
            cache = RangeCache(root)
            cache.on_new_bytes = _invalidate_local_caches
            _default = (root, cache)
        return _default[1]


def _reset_locks_in_child() -> None:
    # A forked child (a DataLoader worker) inherits these locks in whatever
    # state the parent's threads held them -- a held one would block it
    # forever -- and the parent's cache object with its entries' locks: it
    # starts over with fresh ones (pools and entries are per pid anyway).
    global _stats_lock, _executor_lock, _default_lock, _default
    _stats_lock = threading.Lock()
    _executor_lock = threading.Lock()
    _default_lock = threading.Lock()
    _default = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_locks_in_child)


def _invalidate_local_caches(path: str) -> None:
    """Drop torchfits' handle/metadata caches for a data file that grew."""
    try:
        from .caches import invalidate_path_caches

        invalidate_path_caches(path, is_ours=False)
    except Exception:  # noqa: BLE001 - best effort; mtime bump covers natives
        _log.debug("cache invalidation for %s failed", path, exc_info=True)
