"""Remote download cache for Dataset / make_loader prefetch.

Local paths pass through. Remote URLs -- HTTP(S), VOSpace (``vos:`` /
``vault:``) and object stores (``s3://``, ``gs://``, ``az://``, with
``torchfits[cloud]``) -- are fetched into the torchfits disk cache so
DataLoader workers read from disk. Optional background prefetch overlaps the
next transfer with the current train step.

The byte sources live in ``torchfits._sources`` and the cache layout, locks,
validation, tiers and budget in ``torchfits._cache_store``; this module keeps
the per-process prefetch bookkeeping and the dataset-facing entry points.
"""

from __future__ import annotations

from torchfits._errors import TorchFitsError
import logging
import os
import queue
import tempfile
import threading
import warnings
import weakref
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

from torchfits import _cache_store as _store
from torchfits import _posix

# Re-exported for callers and tests of the pre-store layout.
from torchfits._cache_store import (  # noqa: F401
    FITS_PAYLOAD_MAGIC as _FITS_PAYLOAD_MAGIC,
    entry_is_complete as _cached_copy_is_complete,
    looks_like_fits_payload as _looks_like_fits_payload,
    verify_fits_payload as _verify_fits_payload,
)
from torchfits._sources import (
    CacheFullError,
    HttpSource,
    Source,
    VosSource,
    canonical_cache_key,
    is_object_store_url,
    open_source,
    redact_uri,
)
from torchfits._io_engine.paths import cfitsio_base_path
from torchfits._sources.base import env_snapshot
from torchfits._sources.http import (  # noqa: F401
    _read_resume_validators as _read_resume_validators,
)
from torchfits._sources.objstore import server_env
from torchfits._threads import DaemonPool
from torchfits.cache import remote_cache_root
from torchfits.vos_uri import is_vos_path as is_vos_path
from torchfits.vos_uri import normalize_vos_uri as normalize_vos_uri

__all__ = [
    "PrefetchCancelled",
    "PrefetchScope",
    "cache_path_for_url",
    "cleanup_downloaded_file",
    "ephemeral_scratch_dir",
    "is_http_url",
    "is_remote_url",
    "is_vos_path",
    "normalize_vos_uri",
    "prefetch_urls",
    "remote_cache_dir",
    "resolve_local_path",
    "retire_prefetches",
]
# ``None`` where the platform has no flock (Windows).
_fcntl = getattr(_store, "_fcntl")
_REMOTE_PREFIXES = ("http://", "https://")
# Prefetch/download bookkeeping is keyed by (cache key, destination path):
# the same URL staged into two cache directories is two independent
# transfers, and one's failure must not be reported for the other.
_StateKey = tuple[str, str]
_prefetch_lock = threading.Lock()
_prefetch_threads: dict[_StateKey, threading.Thread] = {}
_prefetch_errors: dict[_StateKey, BaseException] = {}
_prefetch_scopes: dict[_StateKey, "PrefetchScope"] = {}
_download_locks: dict[_StateKey, threading.Lock] = {}
#: Remote files a dataset prefetches ahead of the one it is reading (map-style
#: and streaming image/spectrum datasets; staged cutouts keep 2, since they
#: hold the staged copies on scratch).
PREFETCH_AHEAD = 16
#: The look-ahead once recent fetches were small objects (at most
#: SMALL_OBJECT_BYTES): those are latency-bound, so many must be in flight.
PREFETCH_AHEAD_SMALL = 64
#: Objects up to this size are prefetched into memory and promoted by one
#: committer thread per process; larger ones stream to disk in their thread.
SMALL_OBJECT_BYTES = 1024 * 1024
#: Background transfers running at once per process (the rest queue).
PREFETCH_CONCURRENCY = 64
_prefetch_slots = threading.BoundedSemaphore(PREFETCH_CONCURRENCY)
# Consecutive prefetches that were small objects (reset by a large one).
_small_streak = 0


def prefetch_window() -> int:
    """How many files a dataset prefetches ahead of the one it reads."""
    return PREFETCH_AHEAD_SMALL if _small_streak >= 2 else PREFETCH_AHEAD


def _note_fetched_size(path: Path) -> None:
    """Feed :func:`prefetch_window` from a fetch that did not go through a
    prefetch (the first item of an epoch is fetched on demand)."""
    global _small_streak
    try:
        small = path.stat().st_size <= SMALL_OBJECT_BYTES
    except OSError:
        return
    _small_streak = _small_streak + 1 if small else 0


_log = logging.getLogger(__name__)


class PrefetchCancelled(OSError, TorchFitsError):
    """A prefetch whose :class:`PrefetchScope` was retired before it finished."""


_scopes: "weakref.WeakSet[PrefetchScope]" = weakref.WeakSet()


class PrefetchScope:
    """Cancellation token for the prefetches one consumer (an iterator) starts.

    :func:`retire_prefetches` cancels every transfer started under the scope:
    each checks the token before creating directories, between body chunks
    and before promoting, so a retired transfer never recreates a staging
    directory its owner removed, and its error is dropped instead of being
    stored for the next consumer of the same URL.
    """

    def __init__(self) -> None:
        self._event = threading.Event()
        # Held while a transfer creates a directory, so retirement cannot
        # interleave between the cancellation check and the ``mkdir``.
        self._lock = threading.Lock()
        self._keys: set[_StateKey] = set()
        _scopes.add(self)

    def _forget_parent(self) -> None:
        """In a forked child: the transfers so far are of the parent process."""
        self._lock = threading.Lock()
        self._keys.clear()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self._event.is_set():
            raise PrefetchCancelled("prefetch retired by its owner")

    def make_dir(self, directory: Path) -> None:
        with self._lock:
            self.check()
            _posix.make_folder(directory)


def _make_dir(directory: Path, scope: PrefetchScope | None) -> None:
    if scope is None:
        _posix.make_folder(directory)
    else:
        scope.make_dir(directory)


def _state_key(cache_key: str, dest: Path | str) -> _StateKey:
    return (cache_key, os.fspath(dest))


def is_http_url(path: str) -> bool:
    lowered = path.lower()
    return lowered.startswith(_REMOTE_PREFIXES)


def is_remote_url(path: str) -> bool:
    """HTTP(S), VOSpace or object-store URL (fetched into the cache)."""
    # Datasets ask for every item several times an epoch: memoized per string.
    hit = _remote_memo.get(path)
    if hit is None:
        hit = is_http_url(path) or is_vos_path(path) or is_object_store_url(path)
        if len(_remote_memo) > 65536:
            _remote_memo.clear()
        _remote_memo[path] = hit
    return hit


_remote_memo: dict[str, bool] = {}


def remote_cache_dir() -> Path:
    return remote_cache_root()


def ephemeral_scratch_dir() -> Path:
    """Return local fast scratch directory for staging (e.g. SLURM_TMPDIR or TMPDIR)."""
    for env_var in ("SLURM_TMPDIR", "TMPDIR"):
        val = os.environ.get(env_var, "").strip()
        if val:
            path = Path(val) / "torchfits_staging"
            path.mkdir(parents=True, exist_ok=True)
            return path
    fallback = Path(tempfile.gettempdir()) / "torchfits_staging"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def cleanup_downloaded_file(path: str | Path) -> bool:
    """Unlink a downloaded copy; ``True`` if it was removed.

    A pinned cache entry is kept, and so is one that ``TORCHFITS_OFFLINE``
    would not let anyone fetch again.
    """
    p = Path(cfitsio_base_path(os.fspath(path)))
    if _store.read_sidecar(p).get("pinned") or not _store.can_refill(p):
        return False
    try:
        if p.is_file():
            p.unlink(missing_ok=True)
            return True
    except OSError as exc:
        _log.debug("cleanup_downloaded_file failed for %s: %s", path, exc)
    return False


def _cache_key(url: str) -> str:
    """Canonical, secret-free cache identity of a remote *url*.

    vos short and long forms share one entry; signed-URL signatures and URL
    credentials are not part of the identity (a re-signed URL hits).
    """
    if is_vos_path(url):
        return normalize_vos_uri(url)
    if is_object_store_url(url):
        return open_source(url).cache_key
    return canonical_cache_key(url)


def _default_cache_dir() -> Path:
    """Where default (no ``cache_dir``) resolves land: the fastest tier."""
    return _store.tiers()[0].root


def cache_path_for_url(url: str, *, cache_dir: Path | None = None) -> Path:
    return _placement(url, cache_dir)[1]


_CACHE_ENV = (
    "TORCHFITS_CACHE_KEY_IGNORE_PARAMS",
    "TORCHFITS_REMOTE_CACHE",
    "TORCHFITS_CACHE_DIR",
    "XDG_CACHE_HOME",
    "TORCHFITS_LOCAL_CACHE",
    "SLURM_TMPDIR",
    "TMPDIR",
    "HOME",
)
_placements: dict[tuple[object, ...], tuple[str, Path, str]] = {}


def _placement(url: str, cache_dir: Path | None) -> tuple[str, Path, str]:
    """``(cache key, entry path, entry path as str)`` of *url*, memoized per
    cache configuration.

    Datasets resolve every item (and its look-ahead window) through here on
    every epoch; the URL parsing, hashing and tier probing behind the answer
    only change with the URL, ``cache_dir`` and the cache environment. The
    str form keys the store's per-entry state without a ``Path`` conversion
    per call.
    """
    # An explicit cache_dir makes the answer independent of the environment.
    memo_key: tuple[object, ...] = (
        (url, os.fspath(cache_dir))
        if cache_dir is not None
        else (url, None, env_snapshot(_CACHE_ENV), str(_store._CANFAR_ARC))
    )
    if url[:4].lower() != "http":  # an object is on the server that is named there
        memo_key = (*memo_key, server_env(url))
    hit = _placements.get(memo_key)
    if hit is not None:
        return hit
    key = _cache_key(url)
    dest = _store.entry_path(key, cache_dir or _default_cache_dir())
    out = (key, dest, str(dest))
    if len(_placements) > 65536:
        _placements.clear()
    _placements[memo_key] = out
    return out


@contextmanager
def _cross_process_download_lock(
    dest: Path, scope: PrefetchScope | None = None
) -> Iterator[None]:
    """Serialize download-on-demand for *dest* across processes via ``flock``."""
    with _store.entry_lock(dest, lambda d: _make_dir(d, scope)):
        yield


def _partial_path_for(dest: Path) -> Path:
    return _store.partial_path(dest)


def _check_for(scope: PrefetchScope | None):  # type: ignore[no-untyped-def]
    return None if scope is None else scope.check


def _download_http(url: str, dest: Path, *, scope: PrefetchScope | None = None) -> Path:
    """One HTTP(S) transfer into *dest* (no retry): download, validate, promote."""
    _make_dir(dest.parent, scope)
    return _store.fetch_once(
        HttpSource(url),
        dest,
        check=_check_for(scope),
        make_dir=lambda d: _make_dir(d, scope),
    )


def _download_vos(path: str, dest: Path, *, scope: PrefetchScope | None = None) -> Path:
    """One VOSpace copy into *dest* (no retry)."""
    source = VosSource(path)
    from torchfits._sources.vos import _vos_module

    _vos_module()  # fail on a missing client before creating directories
    _make_dir(dest.parent, scope)
    return _store.fetch_once(
        source,
        dest,
        check=_check_for(scope),
        make_dir=lambda d: _make_dir(d, scope),
    )


def _download(
    url: str,
    dest: Path,
    *,
    scope: PrefetchScope | None = None,
    source: Source | None = None,
) -> Path:
    """Fill *dest* with *url*: retries, tiers, budget (caller holds the lock).

    *source* is the URL's already-opened source when a prefetch found the
    object too large to keep in memory: its first attempt continues the
    response it holds.
    """
    primed = source is not None
    if source is None:
        source = open_source(url)

    # One attempt per transport, through the module-level functions (so a
    # caller can substitute the transfer); retries and tiers wrap them.
    def attempt(target: Path) -> Path:
        nonlocal primed
        if primed:
            primed = False
            _make_dir(target.parent, scope)
            return _store.fetch_once(
                source,
                target,
                check=_check_for(scope),
                make_dir=lambda d: _make_dir(d, scope),
            )
        if isinstance(source, HttpSource):
            return _download_http(url, target, scope=scope)
        if isinstance(source, VosSource):
            return _download_vos(url, target, scope=scope)
        _make_dir(target.parent, scope)
        return _store.fetch_once(
            source,
            target,
            check=_check_for(scope),
            make_dir=lambda d: _make_dir(d, scope),
        )

    return _store.fill(
        source,
        dest,
        check=_check_for(scope),
        make_dir=lambda d: _make_dir(d, scope),
        attempt_fn=attempt,
    )


def _download_once(
    cache_key: str,
    url: str,
    dest: Path,
    *,
    scope: PrefetchScope | None = None,
    source: Source | None = None,
) -> Path:
    # Thread lock covers Dataset/prefetch threads; the flock serializes
    # DataLoader worker *processes* sharing one cache directory.
    with _prefetch_lock:
        lock = _download_locks.setdefault(_state_key(cache_key, dest), threading.Lock())
    if scope is not None:
        scope.check()

    def download() -> Path:
        with lock, _cross_process_download_lock(dest, scope):
            if scope is not None:
                scope.check()
            if dest.is_file():
                return dest
            return _download(url, dest, scope=scope, source=source)

    return _store.begin_again_if_removed(dest, download)


def _cleanup_state(key: _StateKey) -> None:
    """Remove per-transfer bookkeeping after a completed transfer.

    Does NOT pop from ``_download_locks`` — those Lock objects are tiny and
    removing them creates a race window where two threads could enter
    ``_download_once`` with different locks and download the same file in
    parallel, corrupting ``.partial``.
    """
    with _prefetch_lock:
        _prefetch_threads.pop(key, None)
        _prefetch_errors.pop(key, None)
        _prefetch_scopes.pop(key, None)


def _serve_cached(cache_key: str, dest: str) -> str:
    """Count and return the verified cached copy *dest*, dropping any
    finished prefetch state for it."""
    _store.touch(dest)
    _store.count("remote_hits")
    if _prefetch_threads or _prefetch_errors:
        key = _state_key(cache_key, dest)
        if key in _prefetch_threads or key in _prefetch_errors:
            _cleanup_state(key)
    return dest


def _quiet_cached_path(path: str, cache_dir: Path | None = None) -> str | None:
    """The cached copy of remote *path* if this process verified it and its
    directory has not changed since, found without a ``stat`` of it
    (:func:`_cache_store.quietly_verified`); else ``None``.

    A copy another process removed within the last second is still
    returned, so only a caller that resolves *path* again when the copy
    fails to open uses this (``datasets._read_item``).
    """
    if not is_remote_url(path):
        return None
    url = cfitsio_base_path(path)
    cache_key, _dest, dest_str = _placement(url, cache_dir)
    if not _store.quietly_verified(dest_str):
        return None
    return _serve_cached(cache_key, dest_str) + path[len(url) :]


def resolve_local_path(
    path: str,
    *,
    cache_dir: Path | None = None,
    download: bool = True,
    answer: Any = None,
) -> str:
    """Return a local filesystem path for *path* (fetch remote URLs if needed).

    With ``TORCHFITS_OFFLINE=1`` a cached copy is served and a miss raises
    :class:`torchfits.cache.OfflineError` instead of fetching. An HDU or a section
    behind the name (``url[1][1:10,1:10]``) stands behind the local one, too.
    *answer* is the unread response of a server that has already begun to send the file.
    """
    if answer is not None:
        source = HttpSource(path)
        source.go_on_with(answer)
        try:
            return _resolve_local_path(path, cache_dir, download, source)
        finally:
            source.release()
    return _resolve_local_path(path, cache_dir, download)


def _resolve_local_path(
    path: str, cache_dir: Path | None, download: bool, source: Source | None = None
) -> str:
    if not is_remote_url(path):
        return path
    url = cfitsio_base_path(path)
    if url != path:
        copy = resolve_local_path(url, cache_dir=cache_dir, download=download)
        return copy + path[len(url) :]
    # Cache key: normalized vos URI so short and long forms share one file;
    # signed-URL signatures are not part of it.
    cache_key, dest, dest_str = _placement(path, cache_dir)
    if _store.is_verified(dest_str):
        # Warm epochs: an entry this process already proved complete and
        # that has not changed since (one stat).
        return _serve_cached(cache_key, dest_str)
    key = _state_key(cache_key, dest)
    if dest.is_file():
        asked = open_source(path)
        if not _store.entry_is_complete_for(asked, dest) and _store.remove_incomplete(
            asked, dest
        ):
            # Poisoned by an earlier release that cached any 200 body, or a
            # truncated connection-close body: drop it and fetch again
            # instead of failing on it forever.
            _log.warning(
                "discarding non-FITS or incomplete cached copy of %s at %s",
                redact_uri(path),
                dest,
            )
        else:
            _store.touch(dest)
            _store.count("remote_hits")
            _cleanup_state(key)
            return str(dest)
    # Prefetch threads are keyed by (cache_key, dest) so vos:/vault: aliases
    # share one in-flight download and do not race the same ".partial".
    with _prefetch_lock:
        existing = _prefetch_threads.get(key)
        prefetch_error = _prefetch_errors.pop(key, None)
    if existing is not None and existing.is_alive():
        existing.join()
        with _prefetch_lock:
            prefetch_error = _prefetch_errors.pop(key, None)
        if dest.is_file():
            _cleanup_state(key)
            return str(dest)
    if prefetch_error is not None:
        raise prefetch_error
    if not download:
        return str(dest)
    fetched = _download_once(cache_key, path, dest, source=source)
    _note_fetched_size(fetched)
    _cleanup_state(key)
    return str(fetched)


def prefetch_urls(
    urls: Iterable[str],
    *,
    cache_dir: Path | None = None,
    scope: PrefetchScope | None = None,
) -> None:
    """Start background downloads for missing HTTP(S)/vos URLs (best-effort).

    With *scope*, the transfers can later be cancelled together by
    :func:`retire_prefetches` (their results and errors are then dropped).
    """
    offline: bool | None = None
    for name in urls:
        if not is_remote_url(name):
            continue
        url = cfitsio_base_path(name)
        if scope is not None and scope.cancelled:
            return
        cache_key, dest, dest_str = _placement(url, cache_dir)
        # Warm epochs: an entry this process verified needs no stat.
        if _store.probably_cached(dest_str):
            continue
        if offline is None:
            offline = _store.offline()
        if offline:
            return  # serve-from-cache only: misses surface at resolve time
        key = _state_key(cache_key, dest)
        with _prefetch_lock:
            existing = _prefetch_threads.get(key)
            if existing is not None and existing.is_alive():
                continue

            holder: list[Any] = []

            def _job(
                u: str = url,
                d: Path = dest,
                ck: str = cache_key,
                k: _StateKey = key,
                holder: list[Any] = holder,
            ) -> None:
                me = holder[0]
                try:
                    with _prefetch_slots, _store.fetching_ahead():
                        if scope is None:
                            _prefetch_one(ck, u, d)
                        else:
                            _download_once(ck, u, d, scope=scope)
                    with _prefetch_lock:
                        if _prefetch_threads.get(k) is me:
                            _prefetch_errors.pop(k, None)
                except Exception as exc:
                    if scope is not None and scope.cancelled:
                        # Retired by its owner: nobody will consume this
                        # transfer, and its error (often the removed
                        # staging directory) must not poison the next one.
                        _log.debug(
                            "retired prefetch for %s ended: %s", redact_uri(u), exc
                        )
                        return
                    if isinstance(exc, CacheFullError):
                        # Whoever needs the file makes room for it and fetches it.
                        _log.info("no room to fetch %s ahead: %s", redact_uri(u), exc)
                        return
                    # NOTE: best-effort prefetch; resolve_local_path re-raises
                    # the stored error instead of retrying opaquely.
                    with _prefetch_lock:
                        if _prefetch_threads.get(k) is me:
                            _prefetch_errors[k] = exc
                    _log.error("prefetch failed for %s: %s", redact_uri(u), exc)
                    warnings.warn(
                        f"prefetch failed for {redact_uri(u)}: {exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )

            handle: Any
            if scope is None:
                # Unscoped prefetches share one pool: starting a thread per
                # file costs more than a small transfer once the
                # interpreter is busy.
                handle = _PrefetchHandle()
            else:
                handle = threading.Thread(
                    target=_job, name="torchfits-prefetch", daemon=True
                )
            holder.append(handle)
            _prefetch_threads[key] = handle
            _prefetch_errors.pop(key, None)
            if scope is not None:
                _prefetch_scopes[key] = scope
                scope._keys.add(key)
                handle.start()
            else:
                _prefetch_scopes.pop(key, None)
                _prefetch_pool().submit(handle.run, _job)


class _PrefetchHandle:
    """A prefetch running on the shared pool, with a thread's ``join`` and
    ``is_alive`` (callers wait on prefetches without caring where they run)."""

    def __init__(self) -> None:
        self._done = threading.Event()

    def run(self, job: Any) -> None:
        try:
            job()
        finally:
            self._done.set()

    def is_alive(self) -> bool:
        return not self._done.is_set()

    def join(self, timeout: float | None = None) -> None:
        self._done.wait(timeout)


_pool: DaemonPool | None = None
_pool_pid = -1


def _prefetch_pool() -> DaemonPool:
    """The process's prefetch pool (a forked worker builds its own)."""
    global _pool, _pool_pid
    with _commit_guard:
        if _pool is None or _pool_pid != os.getpid():
            _pool = DaemonPool(PREFETCH_CONCURRENCY, "torchfits-prefetch-pool")
            _pool_pid = os.getpid()
        return _pool


def _prefetch_one(cache_key: str, url: str, dest: Path) -> None:
    """One unscoped prefetch: a small object is fetched into memory under its
    entry lock here and promoted by the committer thread; anything else (a
    large object, a failure, a source without :meth:`Source.fetch_small`)
    takes the regular transfer, continuing the response already opened."""
    global _small_streak
    source = open_source(url)
    small = [True]

    def regular() -> Path:
        primed = getattr(source, "_primed", None) is not None
        small[0] = False
        return _download(url, dest, source=source if primed else None)

    try:
        got = _store.fetch_small_locked(
            source, dest, limit=SMALL_OBJECT_BYTES, fallback=regular
        )
    finally:
        source.release()
    if got.held is None:
        if got.fetched:
            _small_streak = _small_streak + 1 if small[0] else 0
        return
    _small_streak += 1
    try:
        _commit_queued(source, dest, got)
    except Exception:
        # Promotion failed (and released the lock): the regular path
        # fetches again, with retries, and reports a lasting failure.
        _download_once(cache_key, url, dest)


_commit_queue: "queue.SimpleQueue[Any] | None" = None
_commit_pid = -1
_commit_guard = threading.Lock()


def _reset_in_child() -> None:
    # A forked DataLoader worker inherits what the parent knows about its transfers, but
    # none of the threads that do them: it would wait for their end forever, or for a
    # lock that one of them had. So it begins without any. Its pool and its committer
    # are made at the first use, because they belong to one process.
    global _commit_guard, _prefetch_lock, _prefetch_slots
    _commit_guard = threading.Lock()
    _prefetch_lock = threading.Lock()
    _prefetch_slots = threading.BoundedSemaphore(PREFETCH_CONCURRENCY)
    for of_parent in (_prefetch_threads, _prefetch_errors, _prefetch_scopes):
        of_parent.clear()
    _download_locks.clear()
    for scope in list(_scopes):
        scope._forget_parent()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_in_child)


def _commit_queued(source: Source, dest: Path, pending: Any) -> None:
    """Promote a prefetched body on the committer thread and wait for it.

    One thread doing the filesystem bookkeeping of every small prefetch
    (lock, partial, validation, rename, sidecar) avoids dozens of prefetch
    threads contending for the interpreter and the cache directory.
    """
    global _commit_queue, _commit_pid
    with _commit_guard:
        if _commit_queue is None or _commit_pid != os.getpid():
            _commit_queue = queue.SimpleQueue()
            _commit_pid = os.getpid()
            threading.Thread(
                target=_committer,
                args=(_commit_queue,),
                name="torchfits-commit",
                daemon=True,
            ).start()
        jobs = _commit_queue
    done = threading.Event()
    box: list[BaseException] = []
    jobs.put((source, dest, pending, done, box))
    done.wait()
    if box:
        raise box[0]


def _committer(jobs: "queue.SimpleQueue[Any]") -> None:
    while True:
        source, dest, pending, done, box = jobs.get()
        try:
            with _store.fetching_ahead():
                _store.promote_small(source, dest, pending)
        except BaseException as exc:  # handed back to the waiting prefetch
            box.append(exc)
        finally:
            done.set()


def retire_prefetches(scope: PrefetchScope) -> list[threading.Thread]:
    """Cancel every prefetch started under *scope* and forget its state.

    Returns the threads still running; they stop at their next cancellation
    check (or when their current network read returns) without creating
    directories, promoting files or recording errors.
    """
    with scope._lock:
        scope._event.set()
    alive: list[threading.Thread] = []
    with _prefetch_lock:
        for key in scope._keys:
            if _prefetch_scopes.get(key) is not scope:
                continue
            thread = _prefetch_threads.pop(key, None)
            _prefetch_errors.pop(key, None)
            _prefetch_scopes.pop(key, None)
            if thread is not None and thread.is_alive():
                alive.append(thread)
        scope._keys.clear()
    return alive
