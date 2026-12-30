"""Limits of the native library: from the environment, and for threads per process (set_num_threads) and
per DataLoader worker."""

from __future__ import annotations

import os
import sys
from typing import Any

from torchfits import _native

# The WorkerInfo of the DataLoader worker this process last shared its CPUs
# for: one check per worker process, then an identity test per call.
_SHARED_FOR: Any = None

# True once set_num_threads() was called in this process (or in the parent it
# was forked from): the caller's cap then wins over the worker share.
_EXPLICIT = False


def _number_from_environment(name: str) -> int | None:
    text = os.environ.get(name, "").strip()
    if text.isascii() and text.isdigit():
        return min(int(text), sys.maxsize)
    return None


def _limits_from_environment() -> None:
    threads = _number_from_environment("TORCHFITS_NUM_THREADS")
    if threads is not None:
        _native.set_threads(threads)
    files = _number_from_environment("TORCHFITS_MAX_CACHED_FDS")
    if files is not None:
        _native.keep_files(files or sys.maxsize)
    memory = _number_from_environment("TORCHFITS_BLOCK_CACHE_BYTES")
    if memory is not None:
        _native.keep_memory(memory)
    unpacked = _number_from_environment("TORCHFITS_UNPACKED_CACHE_BYTES")
    if unpacked is not None:
        _native.keep_unpacked(unpacked)


_limits_from_environment()


def limit_threads(threads: int) -> None:
    """Let no native call have more threads than this."""
    _native.set_thread_limit(threads)


def set_num_threads(threads: int) -> None:
    """Cap the threads torchfits' native code uses in this process.

    Like ``torch.set_num_threads`` for torchfits' own pool, which runs the
    tile decode and encode of compressed images and the parallel table
    decodes; ``torch.set_num_threads`` does not size it. The cap applies to
    every call that starts afterwards, from any thread. It cannot raise the
    pool above the size fixed at its first use (``TORCHFITS_NUM_THREADS``,
    else the CPUs the process may use, at most 64).

    Unlike ``TORCHFITS_NUM_THREADS``, which is read once per process, this
    works in a worker forked after the parent has read: call it in the
    worker's initializer, e.g. ``max(1, torchfits.get_num_threads() //
    workers)`` computed in the parent. Once called, the automatic share
    torchfits applies in ``DataLoader`` workers is left alone.

    Raises ``ValueError`` unless *threads* is an integer >= 1.
    """
    global _EXPLICIT
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError(f"threads must be an integer >= 1, got {threads!r}")
    limit_threads(threads)
    _EXPLICIT = True


def get_num_threads() -> int:
    """Threads a native parallel call started now may use: the pool size,
    or the cap from ``set_num_threads`` (or a ``DataLoader`` worker's share)
    when lower."""
    return _native.threads()


def _worker_info() -> Any:
    """What the DataLoader says in one of its workers, None elsewhere. torch is not
    imported here: a process that has not loaded the DataLoader's worker module is not a
    worker."""
    worker = sys.modules.get("torch.utils.data._utils.worker")
    return None if worker is None else worker.get_worker_info()


def number_of_workers() -> int:
    """How many processes read for the DataLoader of this one."""
    info = _worker_info()
    return 1 if info is None else max(1, info.num_workers)


def ranks_here() -> int:
    """How many processes of a distributed job run on this computer, if whoever has
    started them says so."""
    for name in ("LOCAL_WORLD_SIZE", "SLURM_NTASKS_PER_NODE"):
        number = os.environ.get(name, "").split("(")[0]
        if number.isascii() and number.isdigit():
            return max(1, int(number))
    return 1


def share_cpus_in_worker() -> None:
    """In a DataLoader worker, cap torchfits' native threads at this worker's
    share of the CPUs (at least one), unless ``TORCHFITS_NUM_THREADS`` is set
    or ``set_num_threads`` was called.

    PyTorch runs each worker with one intra-op thread: the workers are the
    parallelism. torchfits' own pool would otherwise decode with every CPU
    the process may use in each worker, N workers running N times that many
    threads. Four workers on a 4-CPU runner read RICE frames 1.1x slower than
    1.3.3, which decoded them on one thread. Eight workers in an 8-CPU CANFAR
    session, each calling ``torchfits.read()`` from a plain ``Dataset``, read
    RICE frames at 0.58x of fitsio's rate.

    Every public read calls this, not only torchfits' datasets.
    """
    global _SHARED_FOR
    if _EXPLICIT:
        return
    info = _worker_info()
    if info is None or info is _SHARED_FOR:
        return
    _SHARED_FOR = info
    if os.environ.get("TORCHFITS_NUM_THREADS"):
        return
    limit_threads(max(1, _native.processors() // max(1, info.num_workers)))
