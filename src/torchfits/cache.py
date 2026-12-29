"""Cache clearing, statistics, and disk-root helpers for torchfits.

This is the public, torch-free façade of torchfits' caches. It owns the disk
layer (``cache_root`` / ``remote_cache_root`` / ``sample_cache_root`` and
their removal) and delegates the in-process layer to the I/O engine
(``torchfits._io_engine.caches``: cached reads, header/meta/HDU-type LRUs,
counters, and the native ``SharedReadMeta`` clear). The engine never touches
disk caches; this module never holds in-process state. See
docs/architecture.md, "Caching".
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import warnings
from pathlib import Path
from typing import Any, Dict

from ._sources.base import CacheFullError, IntegrityError, OfflineError

CACHE_ENV_SENTINELS: tuple[str, ...] = (
    "SLURM_JOB_ID",
    "PBS_JOBID",
    "LSB_JOBID",
    "SGE_JOB_ID",
    "AWS_EXECUTION_ENV",
    "AWS_LAMBDA_FUNCTION_NAME",
    "GOOGLE_CLOUD_PROJECT",
    "GCLOUD_PROJECT",
    "AZURE_FUNCTIONS_ENVIRONMENT",
    "WEBSITE_SITE_NAME",
    "KUBERNETES_SERVICE_HOST",
    "K_SERVICE",
)


def cache_root() -> Path:
    """Filesystem root for torchfits disk caches (remote downloads, samples)."""
    override = os.environ.get("TORCHFITS_CACHE_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser() / "torchfits"
    return Path.home() / ".cache" / "torchfits"


def remote_cache_root() -> Path:
    """Directory for HTTP(S) Dataset prefetch materialization."""
    override = os.environ.get("TORCHFITS_REMOTE_CACHE", "").strip()
    if override:
        return Path(override).expanduser()
    return cache_root() / "remote"


def sample_cache_root() -> Path:
    """Directory for example/gallery sample downloads."""
    override = os.environ.get("TORCHFITS_SAMPLE_CACHE", "").strip()
    if override:
        return Path(override).expanduser()
    return cache_root() / "samples"


class _Unset:
    def __repr__(self) -> str:
        return "unchanged"


_UNSET: Any = _Unset()


def set_cache_policy(
    *,
    max_bytes: int | str | None = _UNSET,
    local_dir: str | os.PathLike[str] | bool | None = _UNSET,
    offline: bool | None = _UNSET,
    verify: bool | None = _UNSET,
) -> None:
    """Set the remote-cache policy for this process and the workers it starts.

    Each argument sets the environment variable of the same meaning (so
    DataLoader workers and subprocesses inherit it); an omitted argument is
    left unchanged and ``None`` restores the default.

    max_bytes
        ``TORCHFITS_CACHE_MAX_BYTES``: budget per managed cache tier, as bytes
        or a size string (``"500G"``, ``"2T"``). Least recently used unpinned
        entries are evicted after each fetch.
    local_dir
        ``TORCHFITS_LOCAL_CACHE``: node-local fast tier directory; ``False``
        disables the tier, ``None`` restores auto-detection
        (``$SLURM_TMPDIR``, per-job ``$TMPDIR``, CANFAR ``/scratch``).
    offline
        ``TORCHFITS_OFFLINE``: serve cached files only, never fetch.
    verify
        ``TORCHFITS_CACHE_VERIFY``: ``False`` skips the ``DATASUM`` check of
        fetched files (the completeness check always runs).
    """
    if max_bytes is not _UNSET:
        if max_bytes is None:
            os.environ.pop("TORCHFITS_CACHE_MAX_BYTES", None)
        else:
            from ._cache_store import parse_size

            os.environ["TORCHFITS_CACHE_MAX_BYTES"] = str(parse_size(max_bytes))
    if local_dir is not _UNSET:
        if local_dir is None:
            os.environ.pop("TORCHFITS_LOCAL_CACHE", None)
        elif local_dir is False:
            os.environ["TORCHFITS_LOCAL_CACHE"] = "off"
        elif local_dir is True:
            raise ValueError("local_dir=True is ambiguous: pass a directory or None")
        else:
            os.environ["TORCHFITS_LOCAL_CACHE"] = os.fspath(local_dir)
    for name, value in (
        ("TORCHFITS_OFFLINE", offline),
        ("TORCHFITS_CACHE_VERIFY", verify),
    ):
        if value is _UNSET:
            continue
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = "1" if value else "0"


# get_cache_stats() key -> range_cache_stats() key (partial remote reads).
_RANGE_STATS = {
    "range_requests": "requests",
    "range_bytes_fetched": "bytes_fetched",
    "range_lookups": "ensure_calls",
    "range_hits": "ensure_hits",
    "range_retries": "retries",
}


def get_cache_stats() -> Dict[str, Any]:
    """Return in-process cache statistics.

    The I/O engine's counters, plus this process's remote-cache counters:
    ``remote_hits``, ``remote_misses``, ``remote_fetches``,
    ``remote_bytes_fetched``, ``remote_fetch_seconds``,
    ``remote_ttfb_seconds``, ``remote_retries``, ``remote_errors``,
    ``remote_evictions``, ``decoded_hits``, ``decoded_derivations``; the
    partial-read (byte-range) counters ``range_requests``,
    ``range_bytes_fetched``, ``range_lookups``, ``range_hits`` and
    ``range_retries``; and ``remote_sources``, the transfers, bytes, seconds,
    throughput and mean time to first byte per ``scheme://host``.
    """
    from ._cache_store import stats as remote_stats

    try:
        from ._io_engine.caches import get_cache_performance

        out = dict(get_cache_performance())
    except (ImportError, AttributeError):
        out = {}
    out.update(remote_stats())
    # Only a process that made a partial remote read has the module loaded.
    range_cache = sys.modules.get("torchfits._io_engine.range_cache")
    ranges = range_cache.range_cache_stats() if range_cache is not None else {}
    for name, key in _RANGE_STATS.items():
        out[name] = ranges.get(key, 0)
    return out


def clear_cache(*, disk: bool = False) -> None:
    """Clear in-process caches and optionally downloaded files."""
    ranges = sys.modules.get("torchfits._io_engine.range_cache")
    try:
        # One engine call clears every in-process layer, the native
        # SharedReadMeta included (it warns itself when the extension is
        # unavailable); it used to be cleared a second time here first.
        from ._io_engine.caches import clear_file_cache

        clear_file_cache()
        from ._cache_store import reset_stats

        reset_stats()
        if ranges is not None:
            ranges.range_cache_stats(reset=True)
    except Exception as exc:
        # Best effort: a failed in-process clear must not stop the disk clear.
        warnings.warn(
            f"clear_cache: I/O engine clear failed: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
    if disk:
        from ._io_engine.range_cache import default_range_cache, range_cache_root

        root = cache_root()
        # Where they are depends on whether this user can write into *root*.
        parts, folder_of_parts = default_range_cache(), range_cache_root()
        _remove_tree(root)
        # TORCHFITS_REMOTE_CACHE / TORCHFITS_SAMPLE_CACHE are user-configured
        # and may be shared (even $HOME): never delete them wholesale. Only
        # the hashed download files torchfits names itself are removed from a
        # remote override outside the root; a sample override is left alone.
        remote = remote_cache_root()
        if not _is_within(remote, root):
            _remove_remote_downloads(remote)
        # The node-local tier: its auto-detected directory is torchfits' own;
        # an explicit TORCHFITS_LOCAL_CACHE may be shared, so only torchfits'
        # entry files are removed from it.
        from ._cache_store import local_tier_root

        local, why = local_tier_root()
        if local is not None and not _is_within(local, root):
            if why != "TORCHFITS_LOCAL_CACHE" and local.name == "torchfits-cache":
                _remove_tree(local)
            else:
                _remove_remote_downloads(local)
        # Parts of remote files: their files are open in this process, or they are in
        # another folder, of which only they are removed.
        if ranges is not None or not _is_within(folder_of_parts, root):
            parts.clear()


def clear_all_caches() -> None:
    """Clear in-process caches and downloaded files."""
    clear_cache(disk=True)


def _remove_tree(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)


def _is_within(path: Path, root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(root.resolve())
    except OSError:
        return False


# Names data.remote creates: ``<sha256[:32]><suffix>`` plus its
# ``.partial``/``.partial.meta`` siblings, the ``.<name>.lock`` file and a
# vos download's ``.<name>.partial.work`` directory.
_REMOTE_DOWNLOAD_NAME = re.compile(r"^\.?[0-9a-f]{32}\.[^/]+$")


def _remove_remote_downloads(directory: Path) -> None:
    """Unlink torchfits download files directly inside *directory*."""
    try:
        entries = list(directory.iterdir())
    except OSError:
        return
    from torchfits._sources.base import WORK_SUFFIX

    for entry in entries:
        if not _REMOTE_DOWNLOAD_NAME.match(entry.name):
            continue
        try:
            if entry.is_symlink():
                continue
            if entry.is_file():
                entry.unlink()
            elif entry.name.endswith(WORK_SUFFIX) and entry.is_dir():
                # A vos download's attempts (see _sources.base.work_root).
                shutil.rmtree(entry, ignore_errors=True)
        except OSError:
            pass


__all__ = [
    "CacheFullError",
    "IntegrityError",
    "OfflineError",
    "clear_all_caches",
    "clear_cache",
    "set_cache_policy",
    "get_cache_stats",
]
