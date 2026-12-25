"""Python-side cache state for root FITS I/O dispatch."""

from __future__ import annotations

import logging
import os
import weakref
import warnings
from collections import OrderedDict
from types import MappingProxyType
from threading import RLock
from typing import Any

from .._posix import hold_over_fork
from .device import move_table_columns, to_device
from .paths import (
    cfitsio_base_path,
    cfitsio_open_name,
    file_url_local_path,
    has_url_scheme,
)

_log = logging.getLogger(__name__)

_CACHE_STATS_DEFAULT = {
    "total_requests": 0,
    "hits": 0,
    "misses": 0,
    "cache_size": 0,
}


cache_stats: dict[str, int] = dict(_CACHE_STATS_DEFAULT)
# OrderedDict operations are individually GIL-safe, but cache hit/move/evict
# sequences are not atomic across reader threads. Keep one re-entrant lock so
# callers can compose operations without exposing partially updated LRU state.
cache_lock = hold_over_fork(RLock())
file_cache: OrderedDict[Any, Any] = OrderedDict()
image_meta_cache: OrderedDict[tuple[str, int], Any] = OrderedDict()
# (path, hdu) -> (path_signature, parsed Header) for repeated read_header.
# The cached Header is never handed out or changed: read_header returns a
# clone of it.
header_cache: OrderedDict[tuple[str, int], tuple[Any, Any]] = OrderedDict()
hdu_type_cache: OrderedDict[tuple[str, int], str | None] = OrderedDict()
auto_hdu_cache: OrderedDict[Any, Any] = OrderedDict()
_HEADER_CACHE_MAX = 128
# Resolved plans for repeated plain image reads (the small-read fast path in
# ``torchfits.io.read``):
# (path, hdu) -> (native metadata generation, HDU index or tuple of indices);
# hdu is the caller's int index, EXTNAME or tuple of them. An index of None
# marks a generation whose replay failed.
# A plan is only served while the native shared-metadata generation it was
# recorded under is still current, so a rewrite (or any invalidation) of the
# file retires it without a Python-side stat. Plain dict: single get/set/pop
# operations are atomic, and a lost race only costs one slow-path read.
small_read_plans: dict[tuple[str, Any], tuple[int, Any]] = {}
SMALL_READ_PLANS_MAX = 4096

# Registry of open HDUList file handles, keyed by real path.
# NOTE: a list is sufficient while concurrent opens per path stay small;
# use weak references if long-lived high-fanout readers ever make this grow.
_open_hdulist_registry: dict[str, list[tuple[Any, Any]]] = {}

IO_CACHE_SUBSYSTEMS = MappingProxyType(
    {
        "fits_image_data": MappingProxyType(
            {
                "data": True,
                "meta": False,
                "hdu_types": False,
                "stats": False,
                "cpp": False,
            }
        ),
        "fits_table_data": MappingProxyType(
            {
                "data": True,
                "meta": False,
                "hdu_types": False,
                "stats": False,
                "cpp": False,
            }
        ),
        "fits_header_metadata": MappingProxyType(
            {
                "data": False,
                "meta": True,
                "hdu_types": True,
                "stats": False,
                "cpp": False,
            }
        ),
        "fits_header_hdu_metadata": MappingProxyType(
            {
                "data": False,
                "meta": True,
                "hdu_types": True,
                "stats": False,
                "cpp": False,
            }
        ),
        "all": MappingProxyType(
            {
                "data": True,
                "meta": True,
                "hdu_types": True,
                "stats": True,
                "cpp": True,
            }
        ),
    }
)


def cache_subsystem_policy(name: str) -> dict[str, bool]:
    """Return the concrete clear flags for a named FITS I/O cache subsystem."""
    try:
        return dict(IO_CACHE_SUBSYSTEMS[name])
    except KeyError as exc:
        valid = ", ".join(sorted(IO_CACHE_SUBSYSTEMS))
        raise KeyError(
            f"unknown FITS I/O cache subsystem {name!r}; valid: {valid}"
        ) from exc


def clear_cache_subsystem(
    name: str,
    *,
    cpp_module: Any = None,
) -> None:
    """Clear one named FITS I/O cache subsystem."""
    policy = cache_subsystem_policy(name)
    clear_file_cache(**policy, cpp_module=cpp_module)


def _stat_target(path: str) -> str | None:
    """The on-disk file CFITSIO opens for *path*, or None for a URL.

    ``mef.fits[1]``, ``" mef.fits"`` and ``file:///abs/mef.fits`` name a real
    file that can be stat'ed; treating them as unstattable kept their cache
    entries alive across rewrites. URLs have no local identity at all.
    """
    try:
        # The name the readers hand CFITSIO (guard_fits_path): a file: URL's
        # local path, so file://localhost/x, file:/x and %20 name it too.
        path = file_url_local_path(os.fspath(path))  # callers may pass a Path
    except ValueError:  # a file URL for another host: never opened
        return None
    target = cfitsio_open_name(path)
    if has_url_scheme(target):
        return None
    return cfitsio_base_path(target)


# Sentinel: "no signature captured, take one now" (None is a real signature).
UNSET_SIGNATURE: Any = object()


def path_signature(path: str) -> Any:
    """Return a compact file identity for stale-cache detection.

    ``(size, mtime_ns, ino, ctime_ns)``: ctime moves on every write, so an
    in-place rewrite that keeps the size and restores the mtime is still a
    new file. A network URL gets a fresh object on every call, which never
    compares equal, so its entries are never served.
    """
    target = _stat_target(path)
    if target is None:
        return object()
    try:
        st = os.stat(target)
    except (OSError, ValueError):  # ValueError: embedded NUL in the path
        return None
    return (
        int(st.st_size),
        int(st.st_mtime_ns),
        int(st.st_ino),
        int(st.st_ctime_ns),
    )


def path_version(path: str) -> Any:
    """Return the exact on-disk version *path* reads, for the data cache.

    ``(st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns)`` -- the format the
    native ``handle_file_version`` reports for an open handle, so a cached read
    is served only while the path still names the very file version its bytes
    were read from. ctime moves on every write, so an in-place rewrite that
    keeps the size and mtime is still a new version. A network URL gets a
    fresh object (never equal); a missing file is ``None``.
    """
    target = _stat_target(path)
    if target is None:
        return object()
    try:
        st = os.stat(target)
    except (OSError, ValueError):  # ValueError: embedded NUL in the path
        return None
    return (
        int(st.st_dev),
        int(st.st_ino),
        int(st.st_size),
        int(st.st_mtime_ns),
        int(st.st_ctime_ns),
    )


def handle_version(cpp_module: Any, handle: Any, fallback: Any) -> Any:
    """The version of the file an open native handle reads, else *fallback*.

    Taken from the handle's own descriptor, so it names the bytes the handle
    returns even when the path was rewritten or replaced around the open.
    *fallback* (a :func:`path_version` taken before the open) is used when the
    handle has no version to report.
    """
    getter = getattr(cpp_module, "handle_file_version", None)
    if getter is None:
        return fallback
    try:
        version = getter(handle)
    except (RuntimeError, TypeError, ValueError):
        return fallback
    return tuple(version) if isinstance(version, tuple) else fallback


def get_cached_handle(path: str) -> tuple[Any, bool]:
    """Open a fresh, privately-owned CFITSIO handle for this call.

    Per-path handle caching was removed: sharing one ``fitsfile*`` across threads
    corrupts CFITSIO's position state (§4 Option A). ``cached`` is always ``False``
    so every caller closes the handle it received.
    """
    import torchfits._C as cpp

    from .paths import guard_fits_path

    guard_fits_path(path)
    return cpp.open_fits_file(path, "r"), False


def get_cached_hdu_type(path: str, hdu: int) -> str | None:
    """Return a cached HDU payload type for path/HDU dispatch, if known."""
    value = signature_cached_get(hdu_type_cache, (path, hdu))
    return None if value is None else str(value)


def set_cached_hdu_type(
    path: str, hdu: int, hdu_type: str | None, signature: Any = UNSET_SIGNATURE
) -> None:
    """Record an HDU payload type for path/HDU dispatch."""
    if not hdu_type:
        return
    signature_cached_set(hdu_type_cache, (path, hdu), hdu_type, 512, signature)


# Sentinel default for signature_cached_get: lets a caller that stores None as
# a real answer (a negative lookup) tell it apart from a miss.
MISSING: Any = object()


def signature_cached_get(cache: Any, key: tuple[str, Any], default: Any = None) -> Any:
    """Get an entry validated against the file's current stat signature.

    Returns *default* on a miss (absent or stale entry). Pass ``MISSING`` when
    ``None`` is a value the cache stores, such as a negative lookup.

    ``key`` is ``(path, discriminator)``: an HDU index for the per-HDU caches,
    or the ``"payload"`` sentinel auto_hdu_cache keys its whole-file answer by.
    Only ``key[0]`` is stat'ed.

    Policy/meta caches must not outlive the file state they describe: a
    rewrite that swaps payloads in place would otherwise keep serving stale
    dispatch decisions. Entries store ``(signature, value)``; a mismatch
    drops the entry and reports a miss.

    The whole rule is ``stored != current``. ``path_signature`` returns
    ``None`` both for a path that has gone and for one that was never
    stat-able -- a CFITSIO extended-syntax path such as ``mef.fits[1]`` cannot
    be stat'ed by construction -- so the None cases have to be separated or
    they read as "fresh" and the cache answers for files that no longer exist.
    Comparing the two directly does that with no extra syscall and no
    filter-sniffing:

    * both ``None`` -- the path is permanently unstattable, so there is
      nothing to validate against and the entry stays live (this is what
      keeps ``mef.fits[1]`` cached at all);
    * stored only -- the entry was written while the path was missing (a
      probe that failed may still store a policy default), so it must not
      survive the file coming back;
    * current only -- the file was unlinked, renamed away, or lost access
      through its parent directory. This is the case that used to be served:
      read_header, read_shape, read_hdu_type, read_colnames, read_nrows and
      read_num_hdus all answered for a deleted file.
    """
    with cache_lock:
        entry = cache.get(key)
        if entry is None:
            return default
        cache.move_to_end(key)
        stored_sig, value = entry
        if stored_sig != path_signature(key[0]):
            del cache[key]
            return default
        return value


def signature_cached_set(
    cache: Any,
    key: tuple[str, Any],
    value: Any,
    max_size: int,
    signature: Any = UNSET_SIGNATURE,
) -> None:
    """Store ``(signature, value)`` for :func:`signature_cached_get`.

    Pass the ``signature`` taken *before* reading ``value``: taken after, a
    rewrite that lands mid-read pins the old value under the new file's
    signature, and it is then served as current.
    """
    if signature is UNSET_SIGNATURE:
        signature = path_signature(key[0])
    with cache_lock:
        cache[key] = (signature, value)
        cache.move_to_end(key)
        while len(cache) > max_size:
            cache.popitem(last=False)


def check_read_cache(
    *,
    path: str,
    hdu: Any,
    device: str,
    fp16: bool,
    bf16: bool,
    columns: Any,
    start_row: int,
    num_rows: int,
    return_header: bool,
    cache_capacity: int,
    invalidate_path: Any,
    mmap: bool | str = "auto",
    raw_scale: bool = False,
    mode: str = "auto",
) -> tuple[bool, Any, Any]:
    """Check the Python-side read cache under the cache lock."""
    with cache_lock:
        return _check_read_cache_locked(
            path=path,
            hdu=hdu,
            device=device,
            fp16=fp16,
            bf16=bf16,
            columns=columns,
            start_row=start_row,
            num_rows=num_rows,
            return_header=return_header,
            cache_capacity=cache_capacity,
            invalidate_path=invalidate_path,
            mmap=mmap,
            raw_scale=raw_scale,
            mode=mode,
        )


def _check_read_cache_locked(
    *,
    path: str,
    hdu: Any,
    device: str,
    fp16: bool,
    bf16: bool,
    columns: Any,
    start_row: int,
    num_rows: int,
    return_header: bool,
    cache_capacity: int,
    invalidate_path: Any,
    mmap: bool | str = "auto",
    raw_scale: bool = False,
    mode: str = "auto",
) -> tuple[bool, Any, Any]:
    """Check the Python-side read cache and update cache counters.

    ``mode`` is part of the key: an explicit ``mode='image'`` must never be
    answered with the table dict an auto-mode read of the same HDU stored.
    """
    import torch

    cache_stats["total_requests"] += 1
    use_cache = cache_capacity > 0

    cache_key = None
    if use_cache:
        try:
            cache_key = (
                path,
                hdu,
                device,
                fp16,
                bf16,
                tuple(columns) if columns else None,
                start_row,
                num_rows,
                return_header,
                mmap,
                raw_scale,
                mode,
            )
        except TypeError:
            cache_key = None

        if cache_key is not None:
            if cache_key in file_cache:
                cached_entry = file_cache.pop(cache_key)
                if isinstance(cached_entry, tuple) and len(cached_entry) == 3:
                    cached_data, cached_header, cached_sig = cached_entry
                else:
                    cached_data, cached_header = cached_entry
                    cached_sig = None

                # Entries carry the version of the file their bytes were read
                # from (the read handle's descriptor, see read_fallback), so
                # compare with the exact version the path names now. Same rule
                # as signature_cached_get (stored != current), and worse here:
                # this cache hands back the *bytes* of a file that is no
                # longer on disk.
                cur_sig = path_version(path)
                stale_cache_entry = cached_sig != cur_sig
                if stale_cache_entry:
                    invalidate_path(path)
                    cache_stats["misses"] += 1
                else:
                    cache_stats["hits"] += 1
                    file_cache[cache_key] = (cached_data, cached_header, cached_sig)

                    out_data: Any = cached_data
                    if str(device) != "cpu":
                        if isinstance(cached_data, torch.Tensor):
                            out_data = to_device(cached_data, device)
                        elif isinstance(cached_data, dict):
                            out_data = move_table_columns(cached_data, device)
                    else:
                        # Hand out a private copy so callers mutating their
                        # result cannot alias (and corrupt) the cached entry.
                        out_data = _clone_read_value(cached_data)
                    out_header = _clone_read_value(cached_header)
                    return (
                        True,
                        ((out_data, out_header) if return_header else out_data),
                        cache_key,
                    )
            else:
                cache_stats["misses"] += 1
        else:
            cache_stats["misses"] += 1
    else:
        cache_stats["misses"] += 1

    return False, None, cache_key


def _clone_read_value(value: Any) -> Any:
    """Deep-copy tensors inside a cached read result.

    The cache must never hand out (or hold) caller-owned buffers: a user who
    mutates ``result["flux"]`` in place would otherwise poison every later
    read served from the cache.
    """
    import torch

    from torchfits.hdu import Header

    if isinstance(value, Header):
        return Header(list(value.cards))
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if isinstance(item, torch.Tensor):
                out[key] = item.clone()
            elif isinstance(item, list):
                out[key] = [
                    entry.clone() if isinstance(entry, torch.Tensor) else entry
                    for entry in item
                ]
            else:
                out[key] = item
        return out
    if isinstance(value, list):
        return [_clone_read_value(entry) for entry in value]
    if isinstance(value, tuple):
        return tuple(_clone_read_value(entry) for entry in value)
    return value


def store_cached_read(cache_key: Any, value: Any, capacity: int) -> None:
    """Store one read result and evict the oldest entry under the cache lock.

    The stored copy is detached from the caller's tensors so later in-place
    mutation of the returned data cannot corrupt future cache hits.
    """
    if capacity <= 0 or cache_key is None:
        return
    with cache_lock:
        file_cache[cache_key] = _clone_read_value(value)
        while len(file_cache) > capacity:
            file_cache.popitem(last=False)
        cache_stats["cache_size"] = len(file_cache)


def _register_open_hdulist(path: str, handle: Any, hdulist: Any) -> None:
    """Register an HDUList's open file handle so mutations can close it."""
    try:
        real = os.path.realpath(path)
    except (OSError, ValueError):
        real = os.path.abspath(path)
    # Weak references: the registry exists so a mutation can close a list's
    # handle, not to keep the list alive. Strong ones pinned every HDUList
    # torchfits.open() returned (and its file descriptor) for the life of
    # the process unless the caller closed it explicitly.
    with cache_lock:
        _prune_dead_hdulists_locked()
        _open_hdulist_registry.setdefault(real, []).append(
            (_weak(handle), _weak(hdulist))
        )
    try:
        hdulist._registry_key = real
    except AttributeError:  # an object with __slots__ / read-only attributes
        pass


def _prune_dead_hdulists_locked() -> None:
    """Drop entries whose HDUList and handle were both collected without a
    ``close()``, so an empty registry lets writes skip the path lookup in
    :func:`_close_hdulist_for_path`. Caller holds ``cache_lock``."""
    for key, entries in list(_open_hdulist_registry.items()):
        alive = [e for e in entries if e[0]() is not None or e[1]() is not None]
        if not alive:
            del _open_hdulist_registry[key]
        elif len(alive) != len(entries):
            _open_hdulist_registry[key] = alive


def _weak(obj: Any) -> Any:
    """A zero-argument callable returning *obj* (a weakref when possible)."""
    try:
        return weakref.ref(obj)
    except TypeError:
        return lambda: obj


def _unregister_open_hdulist(key: str | None, handle: Any) -> None:
    """Drop *handle* from the open-HDUList registry under the registry lock.

    Called by ``HDUList.close`` so its deregistration cannot clobber a
    concurrent :func:`_register_open_hdulist` append or another close's
    write-back (lost update on the shared registry).
    """
    with cache_lock:
        if key is not None:
            entries = _open_hdulist_registry.get(key, [])
            remaining = [entry for entry in entries if entry[0]() is not handle]
            if len(remaining) != len(entries):
                if remaining:
                    _open_hdulist_registry[key] = remaining
                else:
                    _open_hdulist_registry.pop(key, None)
            return
        for real_path in list(_open_hdulist_registry.keys()):
            entries = _open_hdulist_registry.get(real_path, [])
            remaining = [entry for entry in entries if entry[0]() is not handle]
            if len(remaining) == len(entries):
                continue
            if remaining:
                _open_hdulist_registry[real_path] = remaining
            else:
                _open_hdulist_registry.pop(real_path, None)
            return


def _close_hdulist_for_path(path: str) -> None:
    """Close and unregister any open HDUList file handle for *path*.

    Called by :func:`invalidate_path_caches` before file mutations so that
    the C++ CFITSIO backend can open the file for writing.
    """
    if not _open_hdulist_registry:
        # Nothing is open (the common case for a write): skip the realpath,
        # a stat per path component. An HDUList registering concurrently
        # opens the file after this point and so sees the new contents.
        return
    try:
        real = os.path.realpath(path)
    except (OSError, ValueError):
        real = os.path.abspath(path)
    with cache_lock:
        entries = _open_hdulist_registry.pop(real, [])
        _prune_dead_hdulists_locked()
    if not entries:
        return
    for handle_ref, hdulist_ref in entries:
        handle, hdulist = handle_ref(), hdulist_ref()
        if handle is None:
            continue  # collected with its HDUs: nothing holds the file open
        try:
            handle.close()
        except Exception:
            # Cleanup before a mutation: the mutation's own open reports a
            # handle that is really still open.
            _log.debug(
                "closing an open HDUList handle for %r failed", path, exc_info=True
            )
        # Prevent double-close when HDUList.__exit__ calls close() later.
        if hdulist is None:
            continue
        try:
            hdulist._file_handle = None
            hdulist._lazy_handle = None
            hdulist._registry_key = None
        except AttributeError:
            pass


def invalidate_path_caches(path: str) -> None:
    """Invalidate Python-side caches and open handles for one path."""
    # Close any open HDUList file handle so mutations can open the file for writing.
    _close_hdulist_for_path(path)

    # Drop every thread's cached C++ TableReader for the path: a cached reader
    # holds the file open READONLY (CFITSIO refuses a READWRITE reopen while
    # registered) and its cached column metadata goes stale once the file is
    # mutated.
    try:
        import torchfits._C as cpp

        cpp.evict_cached_reader(path)
    except ImportError:
        pass  # torch-free / core-only process: no native readers to evict
    except Exception:
        # Best effort: a reader that stays cached is re-validated against
        # the file signature on its next use.
        _log.debug("evicting cached table readers for %r failed", path, exc_info=True)

    with cache_lock:
        _invalidate_path_caches_locked(path)

    from . import gz_index

    gz_index.invalidate(path)


def _drop_small_read_plans(same_file: Any) -> None:
    for key in [k for k in list(small_read_plans) if same_file(k[0])]:
        small_read_plans.pop(key, None)


def _invalidate_path_caches_locked(path: str) -> None:
    """Remove all Python cache entries for *path*; caller holds cache_lock."""

    # Entries keyed by an extended-syntax or file:// spelling of the same
    # file (mef.fits[1]) describe it too.
    target = _stat_target(path)

    def _same_file(key_path: Any) -> bool:
        if key_path == path:
            return True
        return (
            target is not None
            and isinstance(key_path, str)
            and _stat_target(key_path) == target
        )

    stale_data_keys = [
        key
        for key in list(file_cache.keys())
        if isinstance(key, tuple) and key and _same_file(key[0])
    ]
    for key in stale_data_keys:
        file_cache.pop(key, None)

    for key in [key for key in image_meta_cache.keys() if _same_file(key[0])]:
        image_meta_cache.pop(key, None)
    for key in [key for key in header_cache.keys() if _same_file(key[0])]:
        header_cache.pop(key, None)
    for key in [key for key in hdu_type_cache.keys() if _same_file(key[0])]:
        hdu_type_cache.pop(key, None)
    _drop_small_read_plans(_same_file)

    for key in [
        k for k in auto_hdu_cache.keys() if not isinstance(k, tuple) and _same_file(k)
    ]:
        auto_hdu_cache.pop(key, None)
    for key in [
        key
        for key in auto_hdu_cache.keys()
        if isinstance(key, tuple) and key and _same_file(key[0])
    ]:
        auto_hdu_cache.pop(key, None)


def get_cache_performance() -> dict[str, Any]:
    """Return root FITS I/O cache performance statistics."""
    with cache_lock:
        total = cache_stats["total_requests"]
        hits = cache_stats["hits"]
        misses = cache_stats["misses"]
        cache_size = cache_stats["cache_size"]

    return {
        "cache_size": cache_size,
        "hit_rate": hits / total if total > 0 else 0.0,
        "miss_rate": misses / total if total > 0 else 0.0,
        "total_requests": total,
        "hits": hits,
        "misses": misses,
    }


def clear_python_caches(
    *,
    data: bool = True,
    meta: bool = True,
    hdu_types: bool = True,
    stats: bool = True,
) -> None:
    """Clear Python-side root FITS I/O caches."""
    with cache_lock:
        if data:
            file_cache.clear()

        if meta:
            image_meta_cache.clear()
            header_cache.clear()
            small_read_plans.clear()
            from . import gz_index

            gz_index.invalidate(None)

        if hdu_types:
            hdu_type_cache.clear()
            auto_hdu_cache.clear()

        if stats:
            cache_stats.clear()
            cache_stats.update(_CACHE_STATS_DEFAULT)


def clear_file_cache(
    *,
    data: bool = True,
    meta: bool = True,
    hdu_types: bool = True,
    stats: bool = True,
    cpp: bool = True,
    cpp_module: Any = None,
) -> None:
    """Clear Python/C++ FITS I/O caches."""
    clear_python_caches(
        data=data,
        meta=meta,
        hdu_types=hdu_types,
        stats=stats,
    )
    if data:
        # Decoded copies of tile-compressed tables.
        from .._table import ztable

        ztable.clear_cache()

    if not cpp:
        return

    try:
        if cpp_module is None:
            # ImportError is not hypothetical: importing the native extension
            # runs a torch ABI check, so a torch-free or mismatched environment
            # fails here.  There is then no native cache to clear, which is
            # exactly what this hook is allowed to skip — including from the
            # interpreter-exit handler that calls it.
            import torchfits._C as _cpp

            cpp_module = _cpp

        # clear_file_cache() was removed with the shared-handle pool it used to
        # guard; SharedReadMeta is the native state that actually exists.
        cpp_module.clear_shared_read_meta_cache()
    except (AttributeError, RuntimeError, ImportError) as exc:
        warnings.warn(
            f"clear_file_cache: C++ cache clear skipped ({exc!s})",
            RuntimeWarning,
            stacklevel=2,
        )
