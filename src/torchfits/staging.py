"""Stage a working set of FITS files to fast local storage.

:func:`stage` fetches remote URLs (HTTP(S), VOSpace, ``s3://``, ``gs://``,
``az://``) and copies shared-filesystem paths into the torchfits cache -- the
node-local tier when one is detected (``$SLURM_TMPDIR``, CANFAR ``/scratch``,
``TORCHFITS_LOCAL_CACHE``), else the shared cache -- or into an explicit
directory, in parallel, before training starts. Each transfer is the cache's
own: one fetch per node under a file lock (small filesystem files under one
lock on the directory), retried on transient failures, proven complete (and
``DATASUM``-checked) before it becomes visible.

Torch-free: ``torchfits cache stage`` uses it from the shell.
"""

from __future__ import annotations

import atexit
import errno
import json
import os
import stat as stat_module
import threading
import time
import warnings
from collections.abc import Iterable
from concurrent.futures import FIRST_COMPLETED, CancelledError, Future, wait
from pathlib import Path
from typing import Any, Callable

from . import _posix
from ._progress import StageProgress
from ._sources.base import CacheFullError
from ._threads import DaemonPool

__all__ = ["StageProgress", "StageResult", "stage"]

#: Remote objects up to this size are fetched into memory by the transfer
#: pool and promoted by the calling thread (see :func:`stage`).
SMALL_OBJECT_BYTES = 1024 * 1024
#: Filesystem files at least this large are copied side by side, up to
#: LOCAL_STREAMS at a time; smaller ones one after another, by the calling
#: thread, without entry locks (``_cache_store.fill_small_file``).
LOCAL_PARALLEL_BYTES = 4 * 1024 * 1024
LOCAL_STREAMS = 4


class StageResult(list[str]):
    """Local paths of a :func:`stage` call, in source order (a ``list``).

    ``mapping`` maps each staged source to its local path; ``fetched`` lists
    the sources this call transferred, ``bytes_fetched`` their size,
    ``seconds`` the wall time and ``manifest`` the manifest path. With
    ``stage(decode=...)``, ``decoded`` maps each source to its decoded cache
    entry. Use it as a context manager (or call :meth:`cleanup`) to remove
    what this call fetched or derived when ``stage(..., cleanup=True)``.
    """

    def __init__(
        self,
        mapping: dict[str, str],
        *,
        root: str,
        fetched: list[str],
        bytes_fetched: int,
        seconds: float,
        manifest: str | None,
        cleanup: bool,
        created: list[str],
        decoded: dict[str, str] | None = None,
    ) -> None:
        super().__init__(mapping.values())
        self.decoded = decoded or {}
        self.mapping = mapping
        self.root = root
        self.fetched = fetched
        self.bytes_fetched = bytes_fetched
        self.seconds = seconds
        self.manifest = manifest
        self._cleanup = cleanup
        self._created = created
        self._process = os.getpid()

    @property
    def paths(self) -> list[str]:
        return list(self)

    def cleanup(self) -> None:
        """Remove the files this call fetched (cache hits are left alone).

        Other processes that get a copy of this object, such as the forked children,
        leave the files alone.
        """
        if os.getpid() != self._process:
            return
        from torchfits import _cache_store as store

        for path in self._created:
            store.remove_entry(Path(path))
        self._created.clear()

    def __enter__(self) -> "StageResult":
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._cleanup:
            self.cleanup()


def _files_under(directory: str, sizes: dict[str, int]) -> list[str]:
    """Every regular file under *directory* (no symlinks), in path order,
    recording each size: one ``scandir`` per directory instead of three
    ``stat`` calls per file."""
    found: list[tuple[list[str], str]] = []
    pending = [directory]
    while pending:
        current = pending.pop()
        try:
            listing = list(os.scandir(current))
        except OSError:
            continue
        for item in listing:
            try:
                if item.is_dir(follow_symlinks=False):
                    pending.append(item.path)
                elif item.is_file(follow_symlinks=False):
                    sizes[item.path] = item.stat(follow_symlinks=False).st_size
                    found.append((item.path.split(os.sep), item.path))
            except OSError:
                continue
    found.sort()
    return [path for _, path in found]


def _expand_directories(items: list[str], sizes: dict[str, int]) -> list[str]:
    """A filesystem directory stands for every regular file under it;
    *sizes* receives the size of each file found or named."""
    from torchfits._io_engine.paths import file_url_local_path
    from torchfits._sources import is_fetchable_url

    out: list[str] = []
    for item in items:
        if not is_fetchable_url(item):
            # file:///dir, file://localhost/dir and FILE:///dir name /dir.
            path = os.path.expanduser(file_url_local_path(item))
            try:
                st = os.stat(path)
            except OSError:
                out.append(item)  # reported by its transfer
                continue
            if stat_module.S_ISDIR(st.st_mode):
                out.extend(_files_under(path, sizes))
                continue
            sizes[item] = st.st_size
        out.append(item)
    return out


def _files_of(names: list[str]) -> dict[str, str]:
    """The file of each name, which can end with an HDU or a section (``a.fits[1]``)."""
    from torchfits._io_engine.paths import cfitsio_base_path
    from torchfits._sources import is_fetchable_url

    return {
        name: name
        if not is_fetchable_url(name) and os.path.exists(name)
        else cfitsio_base_path(name)
        for name in names
    }


def _under_names(names: dict[str, str], local: dict[str, str]) -> dict[str, str]:
    """The local path of each file under the name that somebody gave, with the HDU or
    the section behind both."""
    return {
        name: local[file] + name[len(file) :]
        for name, file in names.items()
        if file in local
    }


# (source, its server, cache root) -> its cache entry path, for warm calls; see
# _verified_hits. Bounded: cleared past 65536 sources.
_entries: dict[tuple[Any, ...], Path] = {}


def _verified_hits(items: list[str], root: Path) -> dict[str, str] | None:
    """Each item's cache entry under *root*, when every item is a remote
    source whose entry this process proved complete and that is unchanged
    since (one ``stat`` each, like ``resolve_local_path``'s warm path).
    ``None`` sends the call down the regular path.

    A warm ``stage([url])`` paid ~160 us in the regular path (a sidecar read,
    a magic read, three stats) where 1.3.3's ``resolve_local_path`` paid 8 us,
    and a cached two-column table read over HTTP was 1.17x slower than 1.3.3.
    """
    from torchfits import _cache_store as store
    from torchfits._sources import is_fetchable_url, open_source
    from torchfits._sources.objstore import server_env

    key_root = os.fspath(root)
    hits: dict[str, Path] = {}
    for item in items:
        if not is_fetchable_url(item):
            return None
        known_as = (item, server_env(item), key_root)
        dest = _entries.get(known_as)
        if dest is None:
            try:
                source = open_source(item)
            except Exception:
                # The regular path stages the other items, then reports
                # this one in the error's ``failures``.
                return None
            try:
                dest = store.entry_path(source.cache_key, root)
            finally:
                source.release()
            if len(_entries) > 65536:
                _entries.clear()
            _entries[known_as] = dest
        if not store.is_verified(dest):
            return None
        hits[item] = dest
    for dest in hits.values():
        store.touch(dest)
        store.count("remote_hits")
    return {item: str(dest) for item, dest in hits.items()}


def _local_rank() -> int:
    for name in ("LOCAL_RANK", "SLURM_LOCALID", "OMPI_COMM_WORLD_LOCAL_RANK"):
        raw = os.environ.get(name, "")
        if raw.isdigit():
            return int(raw)
    return 0


def _rotate_for_rank(items: list[str]) -> list[str]:
    """Each local rank starts at a different offset, so ranks staging the
    same list on one node fetch different files first instead of queueing
    behind one lock."""
    rank = _local_rank()
    if rank == 0 or len(items) < 2:
        return items
    local_world = 0
    for name in ("LOCAL_WORLD_SIZE", "SLURM_NTASKS_PER_NODE"):
        raw = os.environ.get(name, "").split("(")[0]
        if raw.isdigit():
            local_world = int(raw)
            break
    step = len(items) // max(local_world, rank + 1)
    offset = (rank * max(step, 1)) % len(items)
    return items[offset:] + items[:offset]


def stage(
    sources: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
    to: str | os.PathLike[str] | None = None,
    *,
    workers: int = 32,
    pin: bool = False,
    refresh: bool = False,
    manifest: str | os.PathLike[str] | bool | None = None,
    progress: Callable[[StageProgress], None] | None = None,
    cleanup: bool = False,
    decode: bool | str = False,
) -> StageResult:
    """Fetch or copy *sources* to local storage; return their local paths.

    Parameters
    ----------
    sources
        URLs (``http(s)://``, ``vos:``/``vault:``, ``s3://``, ``gs://``,
        ``az://``) or filesystem paths (``$PROJECT``, Lustre, GPFS, CephFS,
        CANFAR ``/arc``); one or an iterable. A directory stands for every
        file under it. Duplicates are staged once.
    to
        Directory to stage into. ``None`` uses the torchfits cache: the
        node-local tier when one is detected, else the shared cache. Remote
        datasets and ``resolve`` calls then hit the staged copies; with
        ``to=``, pass the same directory as the dataset's ``cache_dir``.
    workers
        Concurrent remote transfers (large objects are additionally split
        into parallel streams). Small remote files are latency-bound, so the
        default keeps many requests in flight; one of 1 MiB or less is
        fetched into memory under its entry lock and promoted by the calling
        thread, which does the filesystem bookkeeping of every small file.
        Filesystem copies of 4 MiB or more run up to four side by side, the
        smaller ones one after another (a very large file as parallel
        in-kernel streams).
    pin
        Pin the staged entries so the cache budget never evicts them.
    refresh
        Revalidate cache hits against the source version (one metadata
        request each) and fetch changed sources again. Filesystem sources
        are always revalidated.
    manifest
        Write a JSON manifest (sources with credentials redacted, local path,
        size, version, whether fetched) to this path; ``True`` writes
        ``torchfits-manifest.json`` in the staging directory.
    progress
        Called with a :class:`StageProgress` (a :class:`torchfits.Progress`
        with ``unit="sources"``) after each source finishes.
    cleanup
        Remove the files this call fetched when the result's ``with`` block
        exits, or at interpreter exit (the end of a batch job) otherwise.
        Cache hits that were already present are never removed.
    decode
        Also derive a decoded cache entry from each staged file, so warm reads
        do no decompression or byte swapping: ``"fits"`` (an uncompressed
        FITS copy any tool reads) or ``"blocks"`` (native-endian,
        page-aligned arrays for datasets built with
        ``cache_layout="blocks"``). ``False`` (default) stages raw files only.
        Decoded entries sit beside the raw ones, are pinned with them, and
        are listed in ``result.decoded``.

    Raises
    ------
    OSError
        After every transfer has finished, when any source failed: the first
        failure, with a note counting the others and ``failures`` mapping each
        failed source to its exception. Successful transfers stay cached.
    """
    from torchfits._decoded import check_layout

    if decode is True:
        raise ValueError("decode must be 'fits', 'blocks' or False; got True")
    layout = check_layout(decode)
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    from torchfits import _cache_store as store
    from torchfits._sources import open_source, redact_uri

    if isinstance(sources, (str, os.PathLike)):
        items = [os.fspath(sources)]
    else:
        items = [os.fspath(s) for s in sources]
    sizes: dict[str, int] = {}
    names = _files_of(_expand_directories(items, sizes))
    unique = list(dict.fromkeys(names.values()))
    root = Path(to).expanduser() if to is not None else None
    target_root = root if root is not None else store.tiers()[0].root
    if (
        not (pin or refresh or manifest or cleanup or progress is not None)
        and layout is None
        and (root is not None or len(store.tiers()) == 1)
    ):
        started = time.perf_counter()
        hits = _verified_hits(unique, target_root)
        if hits is not None:
            return StageResult(
                _under_names(names, hits),
                root=str(target_root),
                fetched=[],
                bytes_fetched=0,
                seconds=time.perf_counter() - started,
                manifest=None,
                cleanup=False,
                created=[],
            )
    if root is not None and not root.is_dir():
        _posix.make_folder(root)

    lock = threading.Lock()
    results: dict[str, str] = {}
    failures: dict[str, BaseException] = {}
    records: dict[str, dict[str, Any]] = {}
    fetched_sources: list[str] = []
    created: list[str] = []
    decoded: dict[str, str] = {}
    counters = {"done": 0, "bytes": 0}
    evicted = store.evictions()
    started = time.perf_counter()

    stopped = threading.Event()
    # Other files of this call do not make room for more of them: if they do not fit onto
    # the disk, that is an error, and no more are fetched.
    is_full = False

    def check() -> None:
        if stopped.is_set():
            raise CancelledError("stage() has ended")

    def add_bytes(n: int) -> None:
        with lock:
            counters["bytes"] += n

    def finish(
        item: str, path: Path | None, fetched: bool, error: BaseException | None
    ) -> None:
        shown = redact_uri(item)
        record: dict[str, Any] = {}
        derived_path: Path | None = None
        derived = False
        if error is None:
            assert path is not None
            try:
                # The sidecar is read only for a pin or a manifest record: on
                # a warm hit it cost more than the rest of the call.
                meta: dict[str, Any] = {}
                if pin or manifest:
                    fresh = store.fresh_sidecar(path) if fetched else None
                    meta = fresh if fresh is not None else store.read_sidecar(path)
                if pin:
                    if not meta.get("pinned"):
                        store.set_pinned(path, True)
                        meta = store.read_sidecar(path)  # the sidecar just changed
                elif not fetched:
                    store.touch(path)  # a fresh entry's sidecar is already new
                if manifest:
                    size = meta.get("size")
                    version = meta.get("version")
                    if version is None and not is_fetchable_url(item):
                        # A filesystem copy hit has no sidecar: it matched the
                        # source's current version, or the source is gone and
                        # the copy serves without one.
                        try:
                            version = FileSource(item).stat().to_json()
                        except OSError:
                            version = None
                    record = {
                        "source": shown,
                        "path": str(path),
                        "size": size if isinstance(size, int) else path.stat().st_size,
                        "version": version,
                        "datasum": meta.get("datasum"),
                        "fetched": fetched,
                        "pinned": bool(meta.get("pinned")),
                    }
                if layout is not None:
                    from torchfits import _decoded

                    derived_path, derived = _decoded.ensure_derived(
                        _decoded.origin_of(str(path)), layout, pin=pin
                    )
                    wanted.add(derived_path)
                    record["decoded"] = str(derived_path)
                    record["layout"] = layout
            except Exception as exc:  # collected; raised after all transfers
                error = exc
        nonlocal is_full
        is_full = is_full or isinstance(error, CacheFullError)
        with lock:
            counters["done"] += 1
            if error is not None:
                failures[item] = error
            else:
                assert path is not None
                results[item] = str(path)
                records[item] = record
                if fetched:
                    fetched_sources.append(item)
                    created.append(str(path))
                if derived_path is not None:
                    decoded[item] = str(derived_path)
                    if derived:
                        created.append(str(derived_path))
            event = StageProgress(
                done=counters["done"],
                total=len(unique),
                unit="sources",
                source=shown,
                path="" if error is not None or path is None else str(path),
                fetched=fetched,
                bytes_done=counters["bytes"],
                error=error,
            )
        if progress is not None:
            progress(event)

    def claim(source: Any) -> None:
        """Say before the entry of *source* is there that this call wants it. Once it is
        there, a full disk or the budget could evict it at any time, also for other files
        of this call."""
        entry = store.entry_path(source.cache_key, fast_root)
        wanted.add(entry)
        if is_full and not entry.is_file():
            raise CacheFullError(
                errno.ENOSPC,
                f"{source.display}: not fetched, as the disk of {fast_root} is full",
            )
        if pin:
            store.set_pinned(entry, True)

    def unpin(source: Any) -> None:
        """Nothing is pinned for a file that did not arrive."""
        if pin and source is not None:
            store.forget_missing(store.entry_path(source.cache_key, fast_root))

    def transfer(item: str) -> tuple[Path | None, bool, BaseException | None]:
        """The regular transfer (any thread): lock, fetch (with retries),
        promote; ``(path, fetched, error)`` for :func:`finish`."""
        path: Path | None = None
        fetched = False
        error: BaseException | None = None
        source: Any = None
        try:
            source = open_source(item)
            claim(source)
            path, fetched = store.ensure(
                source,
                cache_dir=root,
                check=check,
                refresh=refresh,
                progress=add_bytes,
            )
        except Exception as exc:  # collected; raised after all transfers
            error = exc
            unpin(source)
        finally:
            if source is not None:
                source.release()
        return path, fetched, error

    def fetch_ahead(item: str) -> tuple[Any, Any]:
        """Transfer thread: a hit, a regular transfer, or a small body to
        promote on the calling thread (lock held), or the error."""
        source: Any = None
        try:
            source = open_source(item)
            claim(source)
            dest = store.entry_path(source.cache_key, fast_root)
            return source, store.fetch_small_locked(
                source,
                dest,
                limit=SMALL_OBJECT_BYTES,
                fallback=lambda: store.fill(
                    source, dest, check=check, progress=add_bytes
                ),
            )
        except Exception as exc:  # collected; raised after all transfers
            unpin(source)
            return source, exc
        finally:
            if source is not None:
                source.release()

    from torchfits._sources import is_fetchable_url

    order = _rotate_for_rank(unique)
    # Remote transfers wait on the network: many in flight. Filesystem copies
    # are syscall-bound Python, where threads only contend for the GIL, so
    # they run one after another (a large file is still copied as parallel
    # in-kernel streams) -- alongside the remote pool.
    remote_items = [i for i in order if is_fetchable_url(i)]
    local_items = [i for i in order if not is_fetchable_url(i)]
    # Large filesystem files are in-kernel copies that release the
    # interpreter: a few run side by side; small ones stay on this thread.
    large_local = [i for i in local_items if sizes.get(i, 0) >= LOCAL_PARALLEL_BYTES]
    if len(large_local) > 1:
        parallel = set(large_local)
        local_items = [i for i in local_items if i not in parallel]
    else:
        large_local = []
    pool_size = min(workers, len(remote_items))
    # Small objects: the pool only moves bytes, and this thread promotes
    # each body under its entry lock as it lands -- one thread doing the
    # filesystem bookkeeping of many small files instead of every worker
    # contending for the interpreter and the directory. Two-tier caches,
    # refreshes and offline runs take the regular path.
    fast_root = root if root is not None else target_root
    batch = (
        pool_size > 1
        and not refresh
        and not store.offline()
        and (root is not None or len(store.tiers()) == 1)
    )
    from torchfits._sources.fs import FileSource

    def copy_small_files(items: list[str]) -> set[str]:
        """Small filesystem files, copied by this thread without entry locks
        (``store.fill_small_file``) under one lock on the directory: processes
        staging the same files take turns, and the later ones find each copy
        made. Returns the items done; the rest take the regular path."""
        done: set[str] = set()
        last: Path | None = None
        with store.entry_lock(fast_root / "small-copies"):
            for item in items:
                source = FileSource(item)
                dest = store.entry_path(source.cache_key, fast_root)
                wanted.add(dest)
                copied = store.fill_small_file(
                    source,
                    dest,
                    limit=LOCAL_PARALLEL_BYTES,
                    pinned=pin,
                    progress=add_bytes,
                )
                if copied is None:
                    continue
                done.add(item)
                if copied:
                    last = dest
                finish(item, dest, copied, None)
        if last is not None:
            store.enforce_budget(last)  # once per call, not per file
        return done

    # Worker threads only transfer: this thread finishes every source (its
    # record, its decoded entry, the progress callback), so a callback runs
    # here and a raise from it stops the call -- nothing new starts.
    pools: list[DaemonPool] = []
    futures: dict[Future[Any], tuple[str, str]] = {}  # future -> (kind, item)
    queue = list(local_items)  # small local copies, on this thread
    try:
        with store.keeping() as wanted:
            if large_local:
                local_pool = DaemonPool(
                    min(LOCAL_STREAMS, workers, len(large_local)),
                    "torchfits-stage-copy",
                )
                pools.append(local_pool)
                for item in large_local:
                    futures[local_pool.submit(transfer, item)] = ("transfer", item)
            if pool_size <= 1:
                queue = remote_items + queue
            else:
                pool = DaemonPool(pool_size, "torchfits-stage")
                pools.append(pool)
                for item in remote_items:
                    if batch:
                        futures[pool.submit(fetch_ahead, item)] = ("ahead", item)
                    else:
                        futures[pool.submit(transfer, item)] = ("transfer", item)
            # Decoded staging and offline runs keep the regular path.
            if local_items and layout is None and not store.offline():
                copied = copy_small_files(local_items)
                queue = [item for item in queue if item not in copied]
            while futures or queue:
                done: set[Future[Any]] = set()
                if futures:
                    done, _ = wait(
                        futures,
                        timeout=0 if queue else None,
                        return_when=FIRST_COMPLETED,
                    )
                for landed in done:
                    kind, item = futures.pop(landed)
                    if kind == "transfer":
                        finish(item, *landed.result())
                        continue
                    source, got = landed.result()
                    if isinstance(got, BaseException):
                        finish(item, None, False, got)
                    elif got.held is None:
                        finish(item, got.path, got.fetched, None)
                    else:
                        dest = store.entry_path(source.cache_key, fast_root)
                        try:
                            path = store.promote_small(
                                source, dest, got, progress=add_bytes
                            )
                        except Exception:
                            futures[pool.submit(transfer, item)] = ("transfer", item)
                        else:
                            finish(item, path, True, None)
                if not done and queue:
                    item = queue.pop(0)
                    finish(item, *transfer(item))
    except BaseException:
        stopped.set()  # the running transfers end with their next piece
        for executor in pools:
            executor.shutdown(wait=False, cancel_futures=True)
        raise
    for executor in pools:
        executor.shutdown()

    manifest_path: str | None = None
    if manifest:
        manifest_path = (
            str(target_root / "torchfits-manifest.json")
            if manifest is True
            else os.fspath(manifest)
        )
        _write_manifest(
            Path(manifest_path),
            target_root,
            [records[i] for i in unique if i in records],
            [redact_uri(i) for i in unique if i in failures],
        )

    result = StageResult(
        _under_names(names, results),
        root=str(target_root),
        fetched=fetched_sources,
        bytes_fetched=counters["bytes"],
        seconds=time.perf_counter() - started,
        manifest=manifest_path,
        cleanup=cleanup,
        created=created,
        decoded=_under_names(names, decoded),
    )
    if cleanup and created:
        atexit.register(result.cleanup)
    if store.evictions() > evicted:
        gone = sum(not os.path.exists(path) for path in results.values())
        if gone:
            warnings.warn(
                f"{gone} of {len(results)} staged files are not there any more, because "
                "all of them take more than the budget of the cache "
                "(TORCHFITS_CACHE_MAX_BYTES). Datasets fetch them again; pin=True "
                "keeps them",
                RuntimeWarning,
                stacklevel=2,
            )
    if failures:
        first_source, first = next(iter(failures.items()))
        if len(failures) > 1:
            first.add_note(
                f"{len(failures)} of {len(unique)} sources failed to stage "
                f"(first shown: {redact_uri(first_source)})"
            )
        try:
            first.failures = {  # type: ignore[attr-defined]
                redact_uri(k): v for k, v in failures.items()
            }
            first.stage_result = result  # type: ignore[attr-defined]
        except AttributeError:
            pass
        raise first
    return result


def _write_manifest(
    path: Path, root: Path, entries: list[dict[str, Any]], failed: list[str]
) -> None:
    doc = {
        "format": "torchfits-stage-manifest",
        "version": 1,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "root": str(root),
        "entries": entries,
        "failed": failed,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True))
    os.replace(tmp, path)
