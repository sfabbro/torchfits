"""Map/iterable Datasets for IMAGE tensors, images, cubes, and spectra."""

from __future__ import annotations

import functools
import glob as _glob
import hashlib
import itertools
import multiprocessing.context
import operator
import os
import random
import shutil
import threading
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, NamedTuple, Sequence, TypeVar

import torch
from torchfits import _native
from torch.utils.data import Dataset, IterableDataset

from .._errors import TruncatedFITSError
from .._fits_structure import BINARY_TABLE_XTENSIONS
from .._cache_store import in_new_folder
from .._io_engine.one_version import (
    Watch,
    is_same,
    of_one_version,
    read_together,
    until_same,
)
from .._io_engine.paths import cfitsio_base_path, coerce_fits_path, name_address
from .._io_engine.which_hdu import PLAIN_HDUS, as_hdu
from .._sources.base import redact_uri
from .._worker_threads import share_cpus_in_worker
from ._made import Ask, MadeBatch, asked_for_batch, asked_for_items
from ._order import Order
from .collate import is_zero, room_for_batch
from .remote import (
    _quiet_cached_path,
    cleanup_downloaded_file,
    ephemeral_scratch_dir,
    is_remote_url,
    PrefetchScope,
    prefetch_urls,
    prefetch_window,
    resolve_local_path,
    retire_prefetches,
)
from .._numpy import array_tensor, np, tensor_array

# The name of a file, and the names that a dataset takes: one of them can be a pattern.
Name = str | os.PathLike[str]
Paths = Name | Sequence[Name]
HduRef = int | str | tuple[str, int]
HduSpec = HduRef | Sequence[HduRef]


# The number of a process and how many there are, as whoever starts them says it.
_RANK_VARIABLES = (
    ("RANK", "WORLD_SIZE"),  # torchrun, DeepSpeed, Accelerate
    ("OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_SIZE"),  # mpirun of Open MPI
    ("PMI_RANK", "PMI_SIZE"),  # and that of MPICH
    # srun. SLURM_NTASKS is also there in the script of a job and in the shell of salloc,
    # which are one process, whatever the job has asked for.
    ("SLURM_PROCID", "SLURM_STEP_NUM_TASKS"),
    ("LOCAL_RANK", "WORLD_SIZE"),
)

_Group = tuple[int, int]
"""The rank of a process and the size of the world."""


def _process_group() -> _Group | None:
    """The initialized process group of ``torch.distributed``."""
    distributed = torch.distributed
    if not (distributed.is_available() and distributed.is_initialized()):
        return None
    return distributed.get_rank(), distributed.get_world_size()


def _group_of_environment() -> _Group | None:
    for names in _RANK_VARIABLES:
        rank, world_size = (os.environ.get(name, "") for name in names)
        if rank.isdigit() and world_size.isdigit():
            return int(rank), int(world_size)
    return None


def _resolve_rank_and_world_size(
    rank: int | None, world_size: int | None, of_parent: _Group | None = None
) -> _Group:
    """The part of this process: what the user says, the process group, that of the
    process which has started this one (*of_parent*), or the environment."""
    if rank is None or world_size is None:
        found = _process_group() or of_parent or _group_of_environment() or (0, 1)
        rank = found[0] if rank is None else rank
        world_size = found[1] if world_size is None else world_size
    return _checked_rank_and_world_size(int(rank), int(world_size))


def _checked_rank_and_world_size(rank: int, world_size: int) -> tuple[int, int]:
    """Validate a resolved ``(rank, world_size)`` pair.

    Sharding partitions rows exactly only when ``0 <= rank < world_size``;
    silently clamping out-of-range ranks duplicates another rank's rows.
    """
    if not 0 <= rank < world_size:
        raise ValueError(
            f"rank must satisfy 0 <= rank < world_size; "
            f"got rank={rank}, world_size={world_size}"
        )
    return rank, world_size


def _shard_sequence(seq: list[Any], rank: int, world_size: int) -> list[Any]:
    """Partition a sequence across distributed ranks."""
    if world_size <= 1 or not seq:
        return seq
    return seq[rank::world_size]


def _worker_shard(
    seq: list[Any], rank: int, world_size: int, seed: int
) -> tuple[list[Any], list[int], int]:
    """Shard ``seq`` by rank, then by DataLoader worker.

    Returns ``(sharded, indices, worker_seed)`` where ``indices`` is this
    worker's contiguous slice of ``sharded`` (leftover rows go to the
    first workers) and ``worker_seed`` is ``seed + worker_id``.
    """
    sharded = _shard_sequence(seq, rank, world_size)
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is None:
        return sharded, list(range(len(sharded))), seed
    total = len(sharded)
    num_workers = worker_info.num_workers
    worker_id = worker_info.id
    per_worker = total // num_workers
    remainder = total % num_workers
    start = worker_id * per_worker + min(worker_id, remainder)
    size = per_worker + (1 if worker_id < remainder else 0)
    return sharded, list(range(start, start + size)), seed + worker_id


def _shard_work_plan(
    seq: list[Any],
    rank: int,
    world_size: int,
    seed: int,
    shuffle: bool,
) -> tuple[list[Any], list[int], int]:
    """Rank + DataLoader-worker shard of *seq* with this worker's yield order.

    Returns ``(sharded, indices, worker_seed)``: *indices* is this worker's
    contiguous slice of *sharded* (leftover rows go to the first workers),
    permuted when *shuffle*, and ``worker_seed`` is ``seed + worker_id`` so
    shuffles are deterministic per worker and epoch.
    """
    sharded, indices, worker_seed = _worker_shard(seq, rank, world_size, seed)
    if shuffle:
        g = torch.Generator()
        g.manual_seed(worker_seed)
        perm = torch.randperm(len(indices), generator=g).tolist()
        indices = [indices[i] for i in perm]
    return sharded, indices, worker_seed


class _Passes:
    """The number of the pass over an iterable dataset, and what is drawn from it.

    The numbers of a pass depend on ``seed``, on the pass, the rank and the worker. A hash
    mixes them: with sums of small numbers, two workers often had the same seed.

    A dataset counts its passes. This goes wrong in a worker that is started for one pass
    (``persistent_workers=False``): it always finds the number that the main process has,
    where nobody goes through the dataset. So a worker adds ``torch.initial_seed()``,
    which the ``DataLoader`` draws for each pass, from its own generator. That is another
    one in each run without a seed for the loader, and ``make_loader`` gives it that of
    the dataset. After :meth:`set_epoch` the number is known, and nothing else counts.

    Without a ``seed``, the numbers are as random as those of PyTorch: another order in
    each run, unless ``torch.manual_seed`` is called.
    """

    __slots__ = ("_seed", "_next", "_is_set", "_group")

    def __init__(self, seed: int | None) -> None:
        self._seed = None if seed is None else int(seed)
        self._next = 0
        self._is_set = False  # by set_epoch
        # That of the process which has started this one.
        self._group: _Group | None = None

    def __getstate__(self) -> tuple[Any, ...]:
        # A worker that starts fresh has no process group, and only the environment would
        # tell it the rank. A copy for later, such as in a file, may not have this one.
        group = self._group
        if multiprocessing.context.get_spawning_popen() is not None:
            group = _process_group() or group
        return self._seed, self._next, self._is_set, group

    def __setstate__(self, state: tuple[Any, ...]) -> None:
        self._seed, self._next, self._is_set, self._group = state

    def set_epoch(self, epoch: int) -> None:
        self._next, self._is_set = operator.index(epoch), True

    def group(self, rank: int | None, world_size: int | None) -> _Group:
        """The rank of this process and the size of the world, for what the user says."""
        return _resolve_rank_and_world_size(rank, world_size, self._group)

    def next_seed(self, rank: int = 0) -> int:
        """The seed of the pass that begins now."""
        worker = torch.utils.data.get_worker_info()
        is_known = self._is_set or (self._seed is not None and worker is None)
        sources = (
            self._seed or 0,
            self._next,
            rank,
            0 if worker is None else worker.id,
            None if is_known else torch.initial_seed(),
        )
        self._next += 1
        return _mixed(*sources)


def _mixed(*sources: int | None) -> int:
    """A seed that depends on all of these."""
    mixed = hashlib.blake2b(repr(sources).encode(), digest_size=8).digest()
    # PyTorch takes signed numbers of 64 bits, and the number of a worker is added.
    return int.from_bytes(mixed, "little") >> 2


def _buffered_shuffle(
    iterator: Iterator[Any], buffer_size: int = 1000, seed: int = 0
) -> Iterator[Any]:
    """Reservoir streaming shuffle buffer with O(buffer_size) memory.

    This is a reservoir shuffle, not a uniform permutation: an item's chance
    of landing in a given output slot rises with its position in the stream
    (measured over 20,000 seeds, N=8, buffer=3: the last input item ended up
    in the final slot 33.6% of the time, the first 4.4%). That is the
    standard streaming trade-off, identical to ``tf.data.Dataset.shuffle``
    and WebDataset, and is why the buffer size is the shuffle window.
    """
    if buffer_size <= 1:
        yield from iterator
        return

    rng = random.Random(seed)
    buffer: list[Any] = []

    for item in iterator:
        if len(buffer) < buffer_size:
            buffer.append(item)
        else:
            idx = rng.randint(0, len(buffer) - 1)
            yield buffer[idx]
            buffer[idx] = item

    rng.shuffle(buffer)
    yield from buffer


class _EpochStream:
    """``__iter__`` shared by the iterable datasets.

    Each ``__iter__`` is one epoch boundary: it draws the seed of the epoch (see
    :class:`_Passes`) that every stochastic stream in ``_generate`` reads
    from ``self._epoch``, so one pass is internally consistent. ``_stream``
    then applies the optional reservoir shuffle buffer to ``_items`` of it.
    """

    shuffle_buffer_size: int | None
    seed: int | None
    rank: int | None
    world_size: int | None
    _passes: _Passes
    _epoch: int

    def set_epoch(self, epoch: int) -> None:
        """Say which epoch the next pass is, before each pass.

        Its order depends on ``seed``, the epoch, the rank and the worker then, and on
        nothing else. So a job that goes on at some epoch has the same order in it as one
        that has not stopped, for the same number of ranks and workers. Persistent workers
        hear of it before the first pass only, and count on from there.
        """
        self._passes.set_epoch(epoch)

    def _part(self) -> _Group:
        """The rank of this process, and the size of the world."""
        return self._passes.group(self.rank, self.world_size)

    def _seed_of_workers(self, seed: int | None) -> int | None:
        """The seed for a ``DataLoader``, whose workers draw their random numbers from
        it: *seed* or that of the dataset, and another one for each rank."""
        if seed is None:
            seed = self.seed
        rank, _ = self._part()
        return seed if seed is None or rank == 0 else _mixed(seed, rank)

    def _generate(self) -> Iterator[Any]:
        raise NotImplementedError

    def _items(self, stream: Iterator[Any]) -> Iterator[Any]:
        """The items the shuffle buffer takes from *stream* (``_generate``'s
        output): that stream itself, unless a dataset finishes its items here."""
        return stream

    def _buffered(self) -> bool:
        return self.shuffle_buffer_size is not None and self.shuffle_buffer_size > 1

    def _stream(self) -> Iterator[Any]:
        """The items of this epoch as they leave the shuffle buffer."""
        stream = self._items(self._generate())
        size = self.shuffle_buffer_size
        if size is not None and size > 1:
            stream = _buffered_shuffle(stream, buffer_size=size, seed=self._epoch)
        return stream

    def __iter__(self) -> Iterator[Any]:
        self._begin()
        return self._stream()

    def _begin(self) -> None:
        share_cpus_in_worker()
        self._epoch = self._passes.next_seed(self._part()[0])


def _is_as_in(dataset: Any, owner: type, *names: str) -> bool:
    """Whether no subclass of *owner* has methods of its own with these names,
    so that a shortcut around them does the same."""
    return all(getattr(type(dataset), name) is getattr(owner, name) for name in names)


def _each_file(
    dataset: Any,
    read: Callable[[str, Callable[[], str]], Any],
    read_some: Callable[[list[str], Ask | None], Any] | None,
    finish: Callable[[Any], Any] | None,
    buffer: int | None = None,
) -> Iterator[Any]:
    """The items of an iterable dataset that makes one of each file.

    ``read(item, find)`` gives the payload of one file, whose local path is
    ``find()``, and ``finish`` makes the item of it. Without ``finish``, the
    payload is the item.

    A ``DataLoader`` with our own collate function tells how many items its batch
    still takes. ``read_some(paths, ask)`` reads the files for these together, as
    :func:`_payloads_at_once` does: straight into the batch, if nothing is left
    to finish.

    A shuffle ``buffer`` holds the numbers of the files, whose order does not
    depend on what is in them, and not what was read from them.
    """
    rank, world_size = dataset._part()
    files, indices, _ = _shard_work_plan(
        dataset.files, rank, world_size, dataset._epoch, dataset.shuffle
    )
    if buffer is not None and buffer > 1:
        indices = list(_buffered_shuffle(iter(indices), buffer, dataset._epoch))
    # Positional shard of the label list (same split as the files) so a label
    # follows its file through rank/worker sharding and shuffling.
    labels = dataset.labels
    if labels is not None:
        labels = _shard_sequence(labels, rank, world_size)

    mark = 0  # look-ahead positions already handed to prefetch

    def local(i: int) -> Callable[[], str]:
        """Finds the local path of item *i*, whenever that is needed."""
        nonlocal mark
        end = min(i + 1 + prefetch_window(), len(indices))
        ahead = [files[indices[j]] for j in range(max(i + 1, mark), end)]
        mark = max(mark, end)
        item = files[indices[i]]
        return lambda: _local_read_path(
            item, prefetch_ahead=ahead, cache_dir=dataset.cache_dir
        )

    def item_of(idx: int, payload: Any) -> Any:
        if finish is not None:
            payload = finish(payload)
        return payload if labels is None else (payload, _label_tensor(labels[idx]))

    alone = 0  # the items before this one are read one by one
    i = 0
    while i < len(indices):
        ask = None
        if read_some is not None and i >= alone:
            ask = asked_for_items(pads=True)
        if ask is not None and read_some is not None:
            part = indices[i : i + ask.wanted]
            finds = [local(j) for j in range(i, i + len(part))]
            made = _read_paths(read_some, finds, ask if finish is None else None)
            if made is None:
                alone = i + len(part)
            else:
                i += len(part)
                if finish is None:
                    batch = MadeBatch(made, _labels_of(labels, part))
                    for _ in part:
                        yield batch
                    continue
                for idx, payload in zip(part, made):
                    yield item_of(idx, payload)
                continue
        idx, find = indices[i], local(i)
        i += 1
        item = files[idx]
        yield item_of(idx, _read_again(item, functools.partial(read, item), find))


def _resolve_paths(paths: Paths) -> list[str]:
    """The names of the files that a dataset is for.

    A single name can be a pattern. If no file matches it, nobody could train, so this
    says it at once, and not the first worker that wants an item. An empty list is an
    error for the same reason: ``make_loader(..., shuffle=False)`` would make a loader
    without batches of it, and no error at all.
    """
    if isinstance(paths, (str, os.PathLike)):
        name = coerce_fits_path(paths)
        if is_remote_url(name):
            return [name]
        file = cfitsio_base_path(name)
        if not _glob.has_magic(file) or os.path.exists(file):
            return [name]
        extension = name[len(file) :]
        found = [match + extension for match in sorted(_glob.glob(file))]
        if not found:
            raise FileNotFoundError(f"no file matches {file}")
        return found
    resolved = [coerce_fits_path(path) for path in paths]
    if not resolved:
        raise ValueError("paths must be non-empty; got an empty list")
    return resolved


def _as_hdu_list(hdu: HduSpec) -> list[HduRef]:
    hdu = "auto" if hdu is None else as_hdu(hdu)
    if isinstance(hdu, (int, str)):
        return [hdu]
    out = [as_hdu(one) for one in hdu]
    if not out:
        raise ValueError("hdu sequence must be non-empty")
    return out


def _arm_name(hdu: HduRef) -> str:
    return str(hdu)


def _resolve_spectral_selection(
    slice_index: int | None, spectral_slice: tuple[int, int] | None
) -> tuple[int | None, tuple[int, int] | None]:
    """Validate the two mutually exclusive leading-axis selectors.

    Both cube peers used to carry a byte-identical copy of this logic, and both
    copies validated ``spectral_slice`` (``0 <= start < stop``) while leaving
    ``slice_index`` entirely unchecked. ``Tensor.select`` wraps a negative
    index, so ``slice_index=-1`` silently returned the **last** channel of the
    cube -- no error, wrong answer -- where ``spectral_slice=(-1, 2)``, six
    lines away in the same constructor, refused with a ``ValueError``. One
    helper, so the two peers cannot drift apart again.

    Deliberately *not* checked here: whether a non-negative index is within
    range. That needs the cube's depth, i.e. a header read, so it belongs at
    access -- and it already lands there as ``IndexError``, which is this
    class's existing convention for a bad index (``ds[99]`` raises
    ``IndexError`` too). Raising ``ValueError`` for one and not the other
    would be a new asymmetry rather than a fix.
    """
    if slice_index is not None and spectral_slice is not None:
        raise ValueError("pass slice_index= or spectral_slice=, not both")
    if slice_index is not None and slice_index < 0:
        raise ValueError(
            f"slice_index must be >= 0; got {slice_index!r}. A negative index "
            "would silently select a channel from the far end of the cube "
            "(spectral_slice refuses a negative start for the same reason)."
        )
    window: tuple[int, int] | None = None
    if spectral_slice is not None:
        start, stop = int(spectral_slice[0]), int(spectral_slice[1])
        if start < 0 or stop <= start:
            raise ValueError(
                "spectral_slice must be (start, stop) with 0 <= start < stop"
            )
        window = (start, stop)
    return slice_index, window


def _local_read_path(
    path: str,
    *,
    prefetch_ahead: Sequence[str] | None = None,
    cache_dir: Path | None = None,
    scope: PrefetchScope | None = None,
    quiet: bool = False,
) -> str:
    """Local path of *path*, after prefetching *prefetch_ahead*. With
    *quiet*, a copy this process verified is trusted without a ``stat``
    while its directory is unchanged (``remote._quiet_cached_path``): only
    for callers that resolve again when the copy has vanished."""
    if prefetch_ahead:
        prefetch_urls(prefetch_ahead, cache_dir=cache_dir, scope=scope)
    if quiet:
        cached = _quiet_cached_path(path, cache_dir)
        if cached is not None:
            return cached
    return resolve_local_path(path, cache_dir=cache_dir)


def _are_all_local(dataset: Any) -> bool:
    """Whether a map-style dataset has no remote file, an answer cached per
    file list (identity and length)."""
    files = dataset.files
    cached = dataset.__dict__.get("_all_local_files")
    if cached is None or cached[0] is not files or cached[1] != len(files):
        cached = (files, len(files), not any(is_remote_url(f) for f in files))
        dataset.__dict__["_all_local_files"] = cached
    return cached[2]  # type: ignore[no-any-return]


def _item_read_path(dataset: Any, idx: int, *, quiet: bool = False) -> str:
    """Local path of map-style item *idx*, prefetching the files that probably
    come next (see :class:`~torchfits.data._order.Order`).

    Whether *this* item is remote is checked on every call (a prefix test),
    so an entry edited in place (``ds.files[i] = "vos:..."``) is still
    downloaded instead of read as a local file. Only the look-ahead
    prefetch for a local item is skipped when every file was local, an
    answer cached per file list (identity and length): a stale answer can
    only cost a missed prefetch, never a wrong read.
    """
    files = dataset.files
    path = files[idx]
    if not is_remote_url(path) and _are_all_local(dataset):
        return path  # type: ignore[no-any-return]
    order = dataset.__dict__.get("_order")
    if order is None:
        order = dataset.__dict__["_order"] = Order()
    return _local_read_path(
        path,
        prefetch_ahead=[
            files[i] for i in order.after(idx, len(files), prefetch_window())
        ],
        cache_dir=dataset.cache_dir,
        quiet=quiet,
    )


def _fetch_batch(dataset: Any, sources: Sequence[str]) -> None:
    """Begin to fetch the remote files of a batch, all of them at the same time.

    A loader that shuffles, or that has a sampler, tells the next files only
    with each batch."""
    remote = [source for source in sources if is_remote_url(source)]
    layout = dataset.__dict__.get("cache_layout")
    if len(remote) > 1 and layout is not None:
        from .._decoded import probably_derived

        remote = [
            source
            for source in remote
            if not probably_derived(
                cfitsio_base_path(source), layout, cache_dir=dataset.cache_dir
            )
        ]
    if len(remote) > 1:
        prefetch_urls(remote, cache_dir=dataset.cache_dir)


_R = TypeVar("_R")
#: How often an item is read whose cached copy vanishes. Where the cache has room for a few
#: files only, other processes can evict it again before it is open.
MOST_READS = 4


def _read_item(dataset: Any, idx: int, load: Callable[[str], _R]) -> _R:
    """``load(local path of item idx)``, resolving a remote item again if
    its cached copy vanished in between (evicted or removed by another
    process) or was cut short in place.

    Warm epochs trust entries this process verified without a ``stat`` per
    item (see ``_cache_store.quietly_verified``), and a copy cut in place
    keeps its directory's signature. The resolve that follows checks the
    copy again, so a cut one is fetched again instead of failing every
    later read (GitHub #298)."""
    for times in itertools.count(1):
        path = _item_read_path(dataset, idx, quiet=times == 1)
        try:
            return load(path)
        except Exception as exc:
            is_gone = _is_gone(exc, dataset.files[idx], path)
            if not is_gone or times >= _most_reads(exc):
                raise
        _store_forget(path)
        # What was fetched ahead of this item can be gone as well, so that this begins
        # anew, and with few files.
        dataset.__dict__.pop("_order", None)
    raise AssertionError("unreachable")


def _most_reads(exc: Exception) -> int:
    """A file that is cut short again is so on its server."""
    return 2 if isinstance(exc, TruncatedFITSError) else MOST_READS


def _is_gone(exc: Exception, source: str, path: str | None) -> bool:
    """Whether *source* has to be fetched again, whose cached copy *path* could not be
    read. The error names the source from now on, and not a file in the cache."""
    if path is None or path == source or not is_remote_url(source):
        return False
    name_address(exc, cfitsio_base_path(path), redact_uri(cfitsio_base_path(source)))
    return isinstance(exc, (FileNotFoundError, TruncatedFITSError))


def _read_again(
    source: str,
    read: Callable[[Callable[[], str]], _R],
    find: Callable[[], str],
    find_again: Callable[[], Callable[[], str]] | None = None,
) -> _R:
    """``read(find)``, where ``find()`` gives the local path of ``source``, as
    :func:`_read_item` does it: again if the cached copy that it found vanished
    or was cut short. ``find_again()`` is for a ``find`` that keeps its answer."""
    # What a file was decoded from can be found, and vanish, before anybody asks.
    path: str | None = ""

    def found() -> str:
        nonlocal path
        path = None  # as long as nobody knows whether the server has it
        path = find()
        return path

    for times in itertools.count(1):
        try:
            return read(found)
        except Exception as exc:
            if not _is_gone(exc, source, path) or times >= _most_reads(exc):
                raise
        if path:
            _store_forget(path)
        if find_again is not None:
            find = find_again()
    raise AssertionError("unreachable")


def _label_tensor(value: Any) -> torch.Tensor:
    """``torch.tensor(value, dtype=torch.long)``, at half the cost for an int.

    ``torch.scalar_tensor`` builds the same 0-d int64 tensor (exact over the
    whole int64 range) without ``torch.tensor``'s type inference; any other
    label type keeps the general constructor and its conversion rules.
    """
    if type(value) is int:
        return torch.scalar_tensor(value, dtype=torch.long)
    return torch.tensor(value, dtype=torch.long)


def _labels_of(
    labels: Sequence[int] | None, indices: Sequence[int]
) -> torch.Tensor | None:
    """The labels of these items as one tensor, if there are any."""
    if labels is None:
        return None
    return torch.tensor([labels[i] for i in indices], dtype=torch.long)


def _store_forget(path: str) -> None:
    from torchfits._cache_store import forget_verified

    forget_verified(cfitsio_base_path(path))


def _read_image(
    path: str,
    hdu: HduRef,
    *,
    device: str,
    mmap: bool | str,
) -> torch.Tensor:
    from torchfits import read

    tensor = read(path, hdu=hdu, mode="image", device=device, mmap=mmap)
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(
            f"expected IMAGE tensor from {path} hdu={hdu!r}, got {type(tensor)}"
        )
    return tensor


def _read_flux(
    path: str, hdu: HduRef, *, device: str, mmap: bool | str
) -> torch.Tensor:
    """The flux of an item with one HDU, which has to have pixels."""
    flux = _read_image(path, hdu, device=device, mmap=mmap)
    if flux.shape == (0,):
        from .._io_engine._hdu_lookup import no_image_error

        # Batches of empty tensors would only fail inside of the model.
        error = no_image_error(path, hdu, 1)
        if error is not None:
            raise error
    return flux


def _read_images(
    path: str,
    hdus: Sequence[HduRef],
    *,
    device: str,
    mmap: bool | str,
) -> list[torch.Tensor]:
    """IMAGE tensors of several HDUs of one file, read with one call.

    A multi-HDU read opens the file once, and repeated reads of the same HDU
    list replay one native multi-HDU read (see ``torchfits.read``).
    """
    if len(hdus) == 1:
        return [_read_image(path, hdus[0], device=device, mmap=mmap)]
    from torchfits import read

    tensors = read(path, hdu=list(hdus), mode="image", device=device, mmap=mmap)
    for hdu, tensor in zip(hdus, tensors):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"expected IMAGE tensor from {path} hdu={hdu!r}, got {type(tensor)}"
            )
    return list(tensors)


def _read_decoded_images(
    entry: str,
    hdus: Sequence[HduRef],
    *,
    layout: str,
    device: str,
    mmap: bool | str,
    fallback: Callable[[], str],
) -> list[torch.Tensor]:
    """IMAGE tensors of *hdus* from a decoded cache entry.

    ``blocks``: each array maps the entry's pages (zero copy, no decode or
    byte swap); for a CUDA *device* it is read straight into pinned memory
    and copied with ``non_blocking=True``. ``fits``: a plain read of the
    uncompressed copy. An HDU the entry does not hold (a table, a name it
    cannot resolve) reads every HDU from the source instead; an entry that
    fails its checks is dropped (the next use derives it again) and the
    source is read.
    """
    from torchfits import _decoded
    from torchfits._sources.base import IntegrityError

    from .._errors import HDUNotFoundError

    if layout == "fits":
        try:
            return _read_images(entry, hdus, device=device, mmap=mmap)
        except HDUNotFoundError:
            raise  # the request's own error (the entry holds every HDU)
        except (OSError, RuntimeError, ValueError) as exc:
            _decoded.drop_corrupt(Path(entry), exc)
            return _read_images(fallback(), hdus, device=device, mmap=mmap)
    dev = torch.device(device)
    pinned = dev.type == "cuda" and torch.cuda.is_available()
    tensors: list[torch.Tensor] = []
    try:
        for hdu in hdus:
            tensor = _decoded.read_blocks(entry, hdu, pin_memory=pinned)
            if tensor is None:
                break  # not stored (a table, a name it cannot resolve)
            tensors.append(tensor)
    except HDUNotFoundError:
        raise
    except (IntegrityError, ValueError, FileNotFoundError) as exc:
        _decoded.drop_corrupt(Path(entry), exc)
        tensors = []
    if len(tensors) < len(hdus):
        # The source answers (and raises the request's own errors) outside
        # the entry's damage check: a missing HDU is not a damaged entry.
        return _read_images(fallback(), hdus, device=device, mmap=mmap)
    if dev.type == "cpu":
        return tensors
    from .._io_engine.device import to_device

    return [to_device(t, str(device), non_blocking=pinned) for t in tensors]


def _decoded_entry(
    item: str,
    layout: str,
    *,
    cache_dir: Path | None,
    fetch: Callable[[str], str],
) -> str | None:
    """The decoded cache entry for dataset item *item*, deriving it if needed.

    ``None`` when no entry can be derived (the source cannot be decoded into
    this layout): the caller reads the source as usual, so a decoded layout
    is never less available than the plain read.
    """
    from torchfits import _decoded
    from torchfits._sources import redact_uri

    # Behind the name of the file can be an HDU or a section, which a decoded FITS file
    # has as well, and an entry of arrays has not.
    file = cfitsio_base_path(item)
    if file != item and layout != "fits":
        return None

    def derive(find: Callable[[], str]) -> str:
        entry = _decoded.resolve(
            file,
            layout,
            cache_dir=cache_dir,
            fetch=lambda _file: cfitsio_base_path(find()),
        )
        return str(entry) + item[len(file) :]

    try:
        return _read_again(item, derive, lambda: fetch(item))
    except (FileNotFoundError, PermissionError):
        raise
    except Exception as exc:
        _decoded._log.warning(
            "cannot derive the %r cache layout of %s (%s); reading the source",
            layout,
            redact_uri(item),
            exc,
        )
        return None


def _decoded_item(
    dataset: Any, item: str, fetch: Callable[[str], str]
) -> tuple[str, str] | None:
    """``(entry, layout)`` of dataset *item*'s decoded cache entry when the
    dataset has a ``cache_layout``, else ``None`` (read the source itself).

    *fetch* resolves the raw source (``fetch(item)``), and is only called when
    the entry has to be derived; every image dataset reads through here.
    """
    layout = dataset.__dict__.get("cache_layout")
    if layout is None:
        return None
    entry = _decoded_entry(item, layout, cache_dir=dataset.cache_dir, fetch=fetch)
    return None if entry is None else (entry, layout)


def _promote_dtypes(dtypes: Sequence[torch.dtype]) -> torch.dtype:
    """``torch.promote_types`` over *dtypes*, also for the uint16, uint32 and
    uint64 torch refuses to promote with another integer type (a
    ``BZERO = 32768`` image reads as uint16): numpy's rule then, which keeps
    every value (uint16 with int16 is int32)."""
    result = dtypes[0]
    for dtype in dtypes[1:]:
        try:
            result = torch.promote_types(result, dtype)
        except RuntimeError:
            both = np.promote_types(
                tensor_array(torch.empty(0, dtype=result)).dtype,
                tensor_array(torch.empty(0, dtype=dtype)).dtype,
            )
            result = array_tensor(np.empty(0, dtype=both)).dtype
    return result


def _stack_flux(
    tensors: list[torch.Tensor],
    hdus: Sequence[Any] | None = None,
    path: str | None = None,
) -> torch.Tensor:
    if len(tensors) == 1:
        return tensors[0]
    shapes = {tuple(t.shape) for t in tensors}
    if len(shapes) != 1:
        where = ""
        if path is not None:
            per_hdu = ", ".join(
                f"{hdu!r}: {tuple(t.shape)}" for hdu, t in zip(hdus or (), tensors)
            )
            where = f" in {path} ({per_hdu})"
        raise ValueError(
            f"multi-HDU flux channels require identical shapes; got "
            f"{sorted(shapes)}{where}"
        )
    dtype = _promote_dtypes([t.dtype for t in tensors])
    return torch.stack([t.to(dtype) for t in tensors], dim=0)


def _pack_payload(
    flux: torch.Tensor,
    ivar: torch.Tensor | None,
    mask: torch.Tensor | None,
) -> torch.Tensor | dict[str, torch.Tensor]:
    if ivar is None and mask is None:
        return flux
    out: dict[str, torch.Tensor] = {"flux": flux}
    if ivar is not None:
        out["ivar"] = ivar
    if mask is not None:
        out["mask"] = mask
    return out


def _label_hdu(hdus: list[HduRef]) -> HduRef:
    """The HDU a ``label_key`` should be read from: the dataset's own first HDU.

    ``FitsTensorDataset`` has always passed its ``hdu`` here; the spectrum
    datasets did not, so ``label_key=`` silently read the *primary* header no
    matter which extension held the spectrum. On a table spectrum at
    ``hdu=1`` whose label lives in the table's own header that produced a bare
    ``KeyError``, and when the primary happened to carry the key it produced
    the primary's value with no complaint. A named HDU is read by its name,
    as the spectrum itself is.
    """
    return hdus[0] if hdus else 0


def _check_return_label(
    return_label: bool | None, labels: Any, label_key: str | None = None
) -> bool:
    """Resolve ``return_label=`` for the datasets that always paired a label.

    ``None`` keeps the historical ``(payload, label)`` item (label 0 when none
    is configured); ``False`` returns the payload alone, which contradicts
    asking for labels.
    """
    if return_label is None:
        return True
    if not isinstance(return_label, bool):
        raise TypeError("return_label must be a bool or None")
    if not return_label and (labels is not None or label_key is not None):
        raise ValueError("return_label=False cannot be combined with labels/label_key")
    return return_label


def _resolve_file_labels(
    files: list[str],
    *,
    label_key: str | None,
    labels: Sequence[int] | None,
    hdu: HduRef = 0,
    cache_dir: Path | None = None,
) -> list[int] | None:
    """Per-file integer labels from an explicit list or a key of header ``hdu``.

    Returns ``None`` when neither is supplied, which keeps the legacy
    label-free payload return for spectra.
    """
    if labels is not None:
        if len(labels) != len(files):
            raise ValueError(
                f"labels length {len(labels)} != files length {len(files)}"
            )
        return [int(v) for v in labels]
    if label_key is None:
        return None
    return _labels_from_headers(files, label_key, hdu, cache_dir)


def _labels_from_headers(
    files: list[str], label_key: str, hdu: HduRef, cache_dir: Path | None
) -> list[int]:
    """The integer that each file has under a key of header ``hdu``.

    A remote file comes through the download cache first, exactly like its data, so
    that it is fetched once. It is read before the next one can push it out of there.
    """
    from torchfits._io_engine.hdu_api import read_keys_of_files

    keys = [label_key]
    if any(map(is_remote_url, files)):
        copies = (_local_read_path(path, cache_dir=cache_dir) for path in files)
        found = [read_keys_of_files([copy], keys, hdu)[0] for copy in copies]
    else:
        found = read_keys_of_files(files, keys, hdu)
    return [int(of_file[label_key]) for of_file in found]


# Zeropoint header keys, most specific first. FITS files name the same
# quantity differently across surveys / instruments.
_ZEROPOINT_KEYS = (
    "PHOTZEROPOINT",
    "PHOTZP",
    "ZP",
    "MAGZERO",
    "MAGZP",
    "ABMAGZERO",
    "ZEROPOINT",
)
_IVAR_SUFFIXES = ("_IVAR", "IVAR")
_MASK_SUFFIXES = ("_MASK", "_DQ", "MASK", "DQ")
_DQ_SUFFIXES = ("_DQ", "DQ")
_WAVELENGTH_SUFFIXES = ("_WAVELENGTH", "_WAVE", "WAVELENGTH", "WAVE")
_BITPIX_DTYPES = {
    8: "uint8",
    16: "int16",
    32: "int32",
    64: "int64",
    -32: "float32",
    -64: "float64",
}


@dataclass(frozen=True)
class BandInfo:
    """One image extension found by :func:`discover_bands`.

    ``zeropoint`` follows the ``mag = -2.5 log10(counts) + ZP`` convention so
    that ``flux_scale()`` converts stored counts to physical flux.
    """

    index: int
    name: str
    shape: tuple[int, ...]
    dtype: str
    role: str = "flux"  # "flux" | "ivar" | "mask" | "wavelength"
    bitpix: int | None = None
    zeropoint: float | None = None
    photflam: float | None = None
    photplam: float | None = None
    exptime: float | None = None
    extname: str | None = None
    extver: int = 1
    # Another image extension of the file has the same EXTNAME.
    extname_shared: bool = False

    @property
    def selector(self) -> HduRef:
        """The HDU to read this band from: its ``EXTNAME`` when that names it
        alone, else its index (no ``EXTNAME``, or several ``EXTVER`` share it).
        """
        if self.extname and not self.extname_shared:
            return self.extname
        return self.index

    def flux_scale(self, *, exptime_normalized: bool = True) -> float | None:
        """Factor turning counts into flux: ``10**(-0.4 * ZP)``.

        Returns ``None`` when the header declares no zeropoint. With
        ``exptime_normalized=False`` the stored counts are exposure totals
        rather than per-second values, so the factor is divided by ``EXPTIME``
        to make the result per-second; a missing or non-positive ``EXPTIME``
        cannot be divided out and raises :class:`ValueError` instead of
        silently returning a non-per-second factor.
        """
        if self.zeropoint is None:
            return None
        scale = float(10.0 ** (-0.4 * float(self.zeropoint)))
        if not exptime_normalized:
            if self.exptime is None or self.exptime <= 0:
                raise ValueError(
                    f"exptime_normalized=False needs a positive EXPTIME; "
                    f"band {self.name!r} has EXPTIME={self.exptime!r}"
                )
            scale /= float(self.exptime)
        return scale

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "shape": self.shape,
            "dtype": self.dtype,
            "role": self.role,
            "bitpix": self.bitpix,
            "zeropoint": self.zeropoint,
            "photflam": self.photflam,
            "photplam": self.photplam,
            "exptime": self.exptime,
        }


def _band_role(name: str) -> str:
    """Classify an image extension by its companion-style name suffix."""
    upper = name.upper()
    for suffixes, role in (
        (_IVAR_SUFFIXES, "ivar"),
        (_MASK_SUFFIXES, "mask"),
        (_WAVELENGTH_SUFFIXES, "wavelength"),
    ):
        if any(upper.endswith(suffix) for suffix in suffixes):
            return role
    return "flux"


def discover_bands(
    path: str | Path,
    *,
    extra_keys: Sequence[str] = (),
) -> list[BandInfo]:
    """List the 2D+ image extensions of *path* with photometric metadata.

    Lets a multi-band dataset be built from names (``"G"``, ``"R"``, ``"Z"``)
    instead of hand-written HDU indices, and exposes the zeropoints so counts
    can be turned into physical flux with :meth:`BandInfo.flux_scale`.

    Parameters
    ----------
    path :
        Local path or remote URL for a FITS file.
    extra_keys :
        Additional header keywords to surface. Currently used only to pick a
        per-band ``FILTER``/``BAND`` label when ``EXTNAME`` is missing.

    Returns
    -------
    list[BandInfo]
        Image extensions in file order; table HDUs and 1D extensions are
        skipped.
    """
    resolved = resolve_local_path(str(path))
    return of_one_version(resolved, _bands_of, resolved, extra_keys)


def _bands_of(resolved: str, extra_keys: Sequence[str]) -> list[BandInfo]:
    import torchfits

    n_hdus = int(torchfits.read_num_hdus(resolved))
    label_keys = ("FILTER", "BAND", *extra_keys)
    bands: list[BandInfo] = []
    for index in range(n_hdus):
        try:
            bitpix, shape = torchfits.read_shape(resolved, index)
        except RuntimeError:
            # Table HDUs are not image extensions and are skipped by design;
            # surface every other failure instead of silently dropping a
            # band from the listing (which would build datasets with fewer
            # channels than the file has).
            header = torchfits.read_header(resolved, index)
            xtension = str(header.get("XTENSION") or "").upper()
            is_table = xtension == "TABLE" or xtension in BINARY_TABLE_XTENSIONS
            if is_table and not header.get("ZIMAGE"):
                continue
            raise
        if len(shape) < 2:
            continue
        header = torchfits.read_header(resolved, index)
        extname = header.get("EXTNAME")
        name = str(extname).strip() if extname else f"HDU{index}"
        if not extname:
            for key in label_keys:
                value = header.get(key)
                if value:
                    name = str(value).strip()
                    break
        zeropoint = None
        for key in _ZEROPOINT_KEYS:
            value = header.get(key)
            if value is not None:
                try:
                    zeropoint = float(value)
                except (TypeError, ValueError):
                    continue
                break

        def _float(key: str) -> float | None:
            value = header.get(key)
            try:
                return None if value is None else float(value)
            except (TypeError, ValueError):
                return None

        bands.append(
            BandInfo(
                index=index,
                name=name,
                shape=tuple(int(s) for s in shape),
                dtype=_BITPIX_DTYPES.get(int(bitpix), f"BITPIX{int(bitpix)}"),
                role=_band_role(name),
                bitpix=int(bitpix),
                zeropoint=zeropoint,
                photflam=_float("PHOTFLAM"),
                photplam=_float("PHOTPLAM"),
                exptime=_float("EXPTIME"),
                extname=(str(extname).strip() or None) if extname else None,
                extver=header.get("EXTVER", 1),
            )
        )
    shared = Counter(b.extname.upper() for b in bands if b.extname)
    return [
        replace(b, extname_shared=True)
        if b.extname and shared[b.extname.upper()] > 1
        else b
        for b in bands
    ]


def _slice_leading(
    payload: Any, *, index: int | None, window: tuple[int, int] | None, axis: int = 0
) -> Any:
    """Index and/or window the spectral axis of a cube payload.

    ``axis`` locates the spectral axis of each tensor: 0 for a single cube
    HDU, 1 when several cube HDUs were stacked on a leading channel axis. A
    companion with one axis fewer than the flux (an ivar or mask image every
    plane shares) has no spectral axis and is returned whole: cut, it gave
    the weights of one row of the image, without an error.
    """
    if index is None and window is None:
        return payload

    def _apply(tensor: torch.Tensor) -> torch.Tensor:
        if index is not None:
            tensor = tensor.select(axis, index)
        if window is not None:
            tensor = tensor[(slice(None),) * axis + (slice(window[0], window[1]),)]
        return tensor

    if isinstance(payload, dict):
        flux = payload.get("flux")
        ndim = flux.ndim if torch.is_tensor(flux) else None
        return {
            key: (
                _apply(value)
                if torch.is_tensor(value) and (ndim is None or value.ndim == ndim)
                else value
            )
            for key, value in payload.items()
        }
    return _apply(payload)


def _pick_hdu(hdus: list[HduRef], index: int) -> HduRef:
    """Companion HDUs may be a single shared extension or one per arm."""
    return hdus[index] if len(hdus) > 1 else hdus[0]


def _as_validity_mask(
    tensor: torch.Tensor, *, is_dq: bool, bad_bits: Any
) -> torch.Tensor:
    """Boolean ``True`` = valid. Integer DQ bitfields go through ``mask_from_dq``."""
    if not is_dq:
        return tensor.to(torch.bool)
    from torchfits.transforms import mask_from_dq

    return mask_from_dq(tensor, bad_bits=bad_bits)


def _check_companion_shape(
    flux: torch.Tensor,
    companion: torch.Tensor,
    kind: str,
    hdus: list[Any],
    path: str | None = None,
) -> None:
    """Reject a companion that is not pixel-aligned with *flux*.

    ``_stack_flux`` already refuses flux channels of differing shapes, so a
    mask that is one row shorter than the image is the one shape error that
    used to get through -- and it does not fail loudly, it *broadcasts*: a
    ``(3, 4)`` flux with a ``(1, 4)`` mask silently applies the mask to all
    three rows. Name both shapes and both HDUs instead.
    """
    # The same shape, or the flux's without its leading channel axis -- not
    # any trailing slice of it: a (4,) mask on a (3, 4) image broadcast
    # over its rows.
    if companion.shape == flux.shape or (
        companion.ndim == flux.ndim - 1 and companion.shape == flux.shape[1:]
    ):
        return
    where = "" if path is None else f" of {path}"
    raise ValueError(
        f"{kind} companion {hdus}{where} has shape {tuple(companion.shape)} but the "
        f"flux has {tuple(flux.shape)}; a companion must be pixel-aligned with its flux "
        f"image (the same shape, or the same shape without a leading channel axis)"
    )


def _load_image_payload(
    path: str,
    *,
    hdus: list[Any],
    ivar_hdus: list[Any] | None,
    mask_hdus: list[Any] | None,
    device: str,
    mmap: bool | str,
    add_channel_dim: bool,
    mask_is_dq: bool = False,
    bad_bits: Any = None,
    layout: str | None = None,
    fallback: Callable[[], str] | None = None,
) -> torch.Tensor | dict[str, torch.Tensor]:
    """An image item as read, before the dataset's ``transform``: the flux
    tensor, or a payload dict with its ivar / mask companions."""
    if (
        ivar_hdus is None
        and mask_hdus is None
        and len(hdus) == 1
        and (layout is None or fallback is None)
    ):
        # One flux HDU, no companions (the common image dataset): the same
        # tensor the general path below builds, without its bookkeeping.
        flux = _read_flux(path, hdus[0], device=device, mmap=mmap)
        if add_channel_dim and flux.ndim == 2:
            flux = flux.unsqueeze(0)
        return flux
    wanted = [*hdus, *(ivar_hdus or ()), *(mask_hdus or ())]
    if layout is not None and fallback is not None:
        tensors = _read_decoded_images(
            path, wanted, layout=layout, device=device, mmap=mmap, fallback=fallback
        )
    else:
        tensors = _read_images(path, wanted, device=device, mmap=mmap)
    n_flux, n_ivar = len(hdus), len(ivar_hdus or ())
    flux = _stack_flux(tensors[:n_flux], hdus, path)
    ivar = (
        None
        if ivar_hdus is None
        else _stack_flux(tensors[n_flux : n_flux + n_ivar], ivar_hdus, path)
    )
    mask = (
        None
        if mask_hdus is None
        else _stack_flux(tensors[n_flux + n_ivar :], mask_hdus, path)
    )
    return _finish_payload(
        flux,
        ivar,
        mask,
        ivar_hdus=ivar_hdus,
        mask_hdus=mask_hdus,
        path=path,
        add_channel_dim=add_channel_dim,
        mask_is_dq=mask_is_dq,
        bad_bits=bad_bits,
    )


def _finish_payload(
    flux: torch.Tensor,
    ivar: torch.Tensor | None,
    mask: torch.Tensor | None,
    *,
    ivar_hdus: list[Any] | None,
    mask_hdus: list[Any] | None,
    path: str | None,
    add_channel_dim: bool,
    mask_is_dq: bool,
    bad_bits: Any,
    lead: int = 0,
) -> torch.Tensor | dict[str, torch.Tensor]:
    """The payload of what was read. With ``lead=1``, every tensor has one more
    axis in front, which goes through the items of a batch."""

    def with_channel(tensor: torch.Tensor) -> torch.Tensor:
        # A single companion HDU has no channel axis, so it gets the same one
        # as the flux. Without this ``payload["mask"][0]`` on a one-band image
        # silently means "row 0" instead of "channel 0".
        is_image = add_channel_dim and tensor.ndim == lead + 2
        return tensor.unsqueeze(lead) if is_image else tensor

    flux = with_channel(flux)
    of_item = flux[0] if lead else flux
    if ivar is not None:
        _check_companion_shape(
            of_item, ivar[0] if lead else ivar, "ivar", ivar_hdus or [], path
        )
        ivar = with_channel(ivar)
    if mask is not None:
        _check_companion_shape(
            of_item, mask[0] if lead else mask, "mask", mask_hdus or [], path
        )
        # A companion ``*_MASK``/``*_DQ`` extension is delivered as a boolean
        # *validity* mask (``True`` = valid) — the one convention every
        # transform and statistic in torchfits shares.  Raw DQ bitfields must
        # be decoded (``mask_is_dq=True``); a perfectly clean, all-zero DQ
        # frame handed to the stats as an integer "mask" would mark *every*
        # pixel invalid and turn each reduction into NaN.
        mask = _as_validity_mask(
            with_channel(mask), is_dq=mask_is_dq, bad_bits=bad_bits
        )
    return _pack_payload(flux, ivar, mask)


def _reads_at_once(dataset: Any, *hdus: Sequence[Any] | None) -> bool:
    """Whether the options of a dataset leave its items to a read of many files
    at once: plain reads for the CPU, of HDUs by number or name."""
    return (
        dataset.__dict__.get("cache_layout") is None
        and dataset.device == "cpu"
        and (dataset.mmap is True or dataset.mmap is False or dataset.mmap == "auto")
        and all(type(hdu) in PLAIN_HDUS for role in hdus for hdu in role or ())
    )


class _Fields(NamedTuple):
    """The fields of a payload for some files, such as its flux and its ivar."""

    values: dict[str, Any]
    """For a batch, each is one tensor with one more axis in front. Otherwise it
    is a list with a tensor for each file, and each has memory of its own."""
    valid: torch.Tensor | None = None
    """With padding, what is no padding in the mask, or in the flux if there is
    no mask."""
    shapes: dict[str, list[tuple[int, ...]]] | None = None
    """With padding, the shape of each file's part of a field."""


def _fields_at_once(
    paths: list[str],
    hdus: Mapping[str, HduRef | list[HduRef]],
    ask: Ask | None,
    rows: Mapping[str, tuple[int, int]] | None = None,
) -> _Fields | None:
    """The images in these HDUs of some local files, read together.

    For an *ask*, they go straight into the memory of the batch. With *rows*,
    only these come of the first axis of a field. ``None`` if the files have to
    be read one by one, because their images are not alike, or because something
    is wrong with one of them. The read of that one says what.
    """
    # An entry of a file list can be anything, and can have been edited.
    if any(type(path) is not str or is_remote_url(path) for path in paths):
        return None
    room = None if ask is None else room_for_batch(ask.pin, ask.leaves)
    pad = None if ask is None else ask.pad
    values: dict[str, Any] = {}
    if pad is None:
        for field, hdu in hdus.items():
            tensors = _native.read_stack(
                paths,
                hdu,
                # What becomes a mask is no part of the batch yet.
                None if field == "mask" else room,
                apart=ask is None,
                rows=None if rows is None else rows.get(field),
            )
            if tensors is None:
                return None
            values[field] = tensors
        return _Fields(values)
    if rows:
        return None
    marks: dict[str, torch.Tensor] = {}
    shapes: dict[str, list[tuple[int, ...]]] = {}
    for field, hdu in hdus.items():
        wants_marks = field == "mask" or (
            field == "flux" and (not is_zero(pad) or "mask" not in hdus)
        )
        padded = _native.read_padded(
            paths, hdu, None if field == "mask" else room, marks=wants_marks
        )
        if padded is None:
            return None
        values[field], marked, shapes[field] = padded
        if marked is not None:
            marks[field] = marked
    if not is_zero(pad):
        flux = values["flux"]
        if not flux.is_floating_point():
            return None
        flux.masked_fill_(~marks["flux"], pad)
    return _Fields(values, marks.get("mask", marks.get("flux")), shapes)


def _mark_padding(payload: Any, valid: torch.Tensor | None) -> Any:
    """What ``fits_collate_fn(pad=True)`` makes of a padded batch: a dict whose
    ``mask`` says what is no padding."""
    if valid is None:
        return payload
    if not isinstance(payload, dict):
        payload = {"flux": payload}
    mask = payload.get("mask")
    if mask is None:
        payload["mask"] = valid.reshape(payload["flux"].shape)
    else:
        payload["mask"] = mask.logical_and_(valid.reshape(mask.shape))
    return payload


def _planes_of_fields(
    path: str,
    hdus: Mapping[str, HduRef | list[HduRef]],
    planes: tuple[int, int],
    add_channel_dim: bool,
) -> dict[str, tuple[int, int]] | None:
    """Which rows to read of each field for these planes of a cube, if the first
    file says that this gives the same as to cut the whole cubes: a companion is
    like the flux, or it is one image for all of its planes, which stays whole.
    """
    rows: dict[str, tuple[int, int]] = {}
    of_flux: tuple[int, ...] = ()
    for field, hdu in hdus.items():
        first = hdu[0] if isinstance(hdu, list) else hdu
        try:
            shape = _native.read_shape(path, first)[1]
        except Exception:  # the read of the whole cube says what is wrong
            return None
        if add_channel_dim and len(shape) == 2:
            return None
        if field == "flux":
            of_flux = shape
        if shape == of_flux:
            rows[field] = planes
        elif isinstance(hdu, list) or shape != of_flux[1:]:
            return None
    return rows


def _payloads_at_once(
    dataset: Any,
    paths: list[str],
    ask: Ask | None,
    *,
    index: int | None = None,
    window: tuple[int, int] | None = None,
) -> Any | list[Any] | None:
    """:func:`_read_payloads`, with all planes of an item from one version of its file.
    ``None`` as well if that has changed meanwhile."""
    read = functools.partial(
        _read_payloads, dataset, paths, ask, index=index, window=window
    )
    is_one_call = (
        dataset.ivar_hdus is None
        and dataset.mask_hdus is None
        and index is None
        and window is None
    )
    return read() if is_one_call else read_together(paths, read)


def _read_payloads(
    dataset: Any,
    paths: list[str],
    ask: Ask | None,
    *,
    index: int | None,
    window: tuple[int, int] | None,
) -> Any | list[Any] | None:
    """The payloads of an image dataset for these local files, read together.

    For an *ask* they are one payload, whose tensors have one more axis in
    front: the batch itself. Without one, they are a list, and every tensor in
    it has memory of its own. ``None`` as in :func:`_fields_at_once`.

    With *index* or *window*, only these planes of each cube are read, and the
    payloads are what :func:`_slice_leading` makes of whole cubes.
    """
    hdus = {
        field: of_field[0] if len(of_field) == 1 else of_field
        for field, of_field in (
            ("flux", dataset.hdus),
            ("ivar", dataset.ivar_hdus),
            ("mask", dataset.mask_hdus),
        )
        if of_field is not None
    }
    planes = window if index is None else (index, index + 1)
    rows = None
    if planes is not None:
        if type(paths[0]) is not str:
            return None
        rows = _planes_of_fields(paths[0], hdus, planes, dataset.add_channel_dim)
        if rows is None:
            return None
    fields = _fields_at_once(paths, hdus, ask, rows)
    if fields is None:
        return None
    shapes = fields.shapes
    if shapes is not None and any(of != shapes["flux"] for of in shapes.values()):
        return None

    def finish(values: dict[str, Any], path: str, lead: int) -> Any:
        payload = _finish_payload(
            values["flux"],
            values.get("ivar"),
            values.get("mask"),
            ivar_hdus=dataset.ivar_hdus,
            mask_hdus=dataset.mask_hdus,
            path=path,
            add_channel_dim=dataset.add_channel_dim,
            mask_is_dq=dataset.mask_is_dq,
            bad_bits=dataset.bad_bits,
            lead=lead,
        )
        if index is None:
            return payload
        axis = lead + (1 if len(dataset.hdus) > 1 else 0)
        return _slice_leading(payload, index=0, window=None, axis=axis)

    try:
        if ask is not None:
            return _mark_padding(finish(fields.values, paths[0], 1), fields.valid)
        items = zip(paths, *fields.values.values())
        return [finish(dict(zip(hdus, item)), path, 0) for path, *item in items]
    except ValueError:
        return None


def _read_paths(
    read_some: Callable[[list[str], Ask | None], Any],
    finds: Sequence[Callable[[], str]],
    ask: Ask | None,
) -> Any | None:
    """``read_some(paths, ask)`` of the paths that ``finds`` give, or ``None`` if one of
    the files is not there or is cut short: whoever reads them one by one can fetch it
    again."""
    try:
        return read_some([find() for find in finds], ask)
    except (FileNotFoundError, TruncatedFITSError):
        return None


def _items_at_once(
    dataset: Any,
    indices: Sequence[int],
    ask: Ask | None,
    labels: Sequence[int] | None,
    read_some: Callable[[list[str], Ask | None], Any],
) -> list[Any] | None:
    """The items of a map-style dataset that ``read_some(paths, ask)`` reads
    together. For an *ask*, they are one :class:`MadeBatch` in place of each."""
    if not indices or (ask is None and len(indices) < 2):
        return None
    find: Callable[[int], str] = dataset.files.__getitem__
    if not _are_all_local(dataset):
        find = functools.partial(_item_read_path, dataset, quiet=True)
    made = _read_paths(read_some, [functools.partial(find, i) for i in indices], ask)
    if made is None:
        return None
    if ask is not None:
        return [MadeBatch(made, _labels_of(labels, indices))] * len(indices)
    if dataset.transform is not None:
        made = map(dataset.transform, made)
    if labels is None:
        return list(made)
    return [(payload, _label_tensor(labels[i])) for payload, i in zip(made, indices)]


class FitsTensorDataset(Dataset[Any]):
    """General N-D IMAGE HDU → tensor (any rank).

    Multi-HDU ``hdu=[…]`` stacks **flux** channels on dim 0. Optional
    ``ivar_hdu`` / ``mask_hdu`` are companion tensors (never flux channels).

    A ``mask_hdu`` companion is returned under the ``mask`` key as a
    **boolean validity** mask (``True`` = valid), the convention every
    transform and statistic in torchfits uses. Set ``mask_is_dq=True`` for an
    integer FITS ``DQ`` bitfield so it is decoded through
    :func:`~torchfits.transforms.mask_from_dq` (name the fatal bits with
    ``bad_bits=``) rather than being reinterpreted as a validity array.
    """

    def __init__(
        self,
        paths: Paths,
        hdu: HduSpec = 0,
        ivar_hdu: HduSpec | None = None,
        mask_hdu: HduSpec | None = None,
        label_key: str | None = None,
        labels: list[int] | None = None,
        transform: Callable[..., Any] | None = None,
        device: str = "cpu",
        mmap: bool | str = "auto",
        add_channel_dim: bool = False,
        cache_dir: str | Path | None = None,
        *,
        mask_is_dq: bool = False,
        bad_bits: int | Sequence[int] | None = None,
        return_label: bool | None = None,
        cache_layout: str | None = None,
    ) -> None:
        from torchfits._decoded import check_layout

        self._return_label = _check_return_label(return_label, labels, label_key)
        self.cache_layout = check_layout(cache_layout)
        self.files = _resolve_paths(paths)
        self.hdus = _as_hdu_list(hdu)
        self.ivar_hdus = None if ivar_hdu is None else _as_hdu_list(ivar_hdu)
        self.mask_hdus = None if mask_hdu is None else _as_hdu_list(mask_hdu)
        if self.ivar_hdus is not None and len(self.ivar_hdus) != len(self.hdus):
            raise ValueError("ivar_hdu must match hdu arity")
        if self.mask_hdus is not None and len(self.mask_hdus) != len(self.hdus):
            raise ValueError("mask_hdu must match hdu arity")
        self.mask_is_dq = bool(mask_is_dq)
        self.bad_bits = bad_bits
        self.transform = transform
        self.device = device
        self.mmap = mmap
        self.add_channel_dim = add_channel_dim
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.hdu = self.hdus[0] if len(self.hdus) == 1 else self.hdus

        if labels is not None:
            if len(labels) != len(self.files):
                raise ValueError(
                    f"labels length {len(labels)} != files length {len(self.files)}"
                )
            self._labels = list(labels)
        elif label_key is not None:
            self._labels = _labels_from_headers(
                self.files, label_key, self.hdus[0], self.cache_dir
            )
        else:
            self._labels = [0] * len(self.files)

    def __len__(self) -> int:
        return len(self.files)

    def _load(
        self,
        path: str,
        *,
        layout: str | None = None,
        fallback: Callable[[], str] | None = None,
    ) -> Any:
        payload = _load_image_payload(
            path,
            hdus=self.hdus,
            ivar_hdus=self.ivar_hdus,
            mask_hdus=self.mask_hdus,
            device=self.device,
            mmap=self.mmap,
            add_channel_dim=self.add_channel_dim,
            mask_is_dq=self.mask_is_dq,
            bad_bits=self.bad_bits,
            layout=layout,
            fallback=fallback,
        )
        return self._finish(payload)

    def _finish(self, payload: Any) -> Any:
        """The item from its read payload: ``transform`` applied, if any."""
        return payload if self.transform is None else self.transform(payload)

    def _reads_at_once(self) -> bool:
        return _reads_at_once(self, self.hdus, self.ivar_hdus, self.mask_hdus)

    def __getitem__(self, idx: int) -> Any:
        share_cpus_in_worker()
        decoded = _decoded_item(
            self, self.files[idx], lambda _item: _item_read_path(self, idx)
        )
        if decoded is not None:
            entry, layout = decoded
            payload = self._load(
                entry, layout=layout, fallback=lambda: _item_read_path(self, idx)
            )
        else:
            payload = _read_item(self, idx, self._load)
        if not self._return_label:
            return payload
        label = _label_tensor(self._labels[idx])
        return payload, label

    def __getitems__(self, indices: Sequence[int]) -> list[Any]:
        """``[self[i] for i in indices]``, for ``DataLoader``'s batched fetch.

        All files are read together. Without a ``transform``, and if their images
        have one type and shape, for a ``DataLoader`` that collates with
        :func:`~torchfits.data.fits_collate_fn`, they are read straight into
        the batch, and the list has that batch in place of every item (see
        :mod:`torchfits.data._made`). Everybody else gets the items.

        Whatever cannot be read together is read one by one, and so is
        everything in a subclass that changes how an item is read.
        """
        share_cpus_in_worker()
        if not _are_all_local(self):
            _fetch_batch(self, [self.files[i] for i in indices])
        if not (
            _is_as_in(self, FitsTensorDataset, "__getitem__", "_load", "_finish")
            and self._reads_at_once()
        ):
            return [self[i] for i in indices]
        labels = self._labels if self._return_label else None
        ask = None
        if self.transform is None:
            ask = asked_for_batch(len(indices), pads=True)
        read_some = functools.partial(_payloads_at_once, self)
        items = _items_at_once(self, indices, ask, labels, read_some)
        if items is not None:
            return items
        if len(self.hdus) != 1 or self.ivar_hdus or self.mask_hdus:
            return [self[i] for i in indices]

        # One flux HDU for each item, without the detours of ``__getitem__``.
        files, all_local = self.files, _are_all_local(self)
        hdu, device, mmap = self.hdus[0], self.device, self.mmap

        def load(path: str) -> torch.Tensor:
            return _read_flux(path, hdu, device=device, mmap=mmap)

        out: list[Any] = []
        for i in indices:
            if all_local and not is_remote_url(files[i]):
                flux = load(files[i])
            else:
                flux = _read_item(self, i, load)
            if self.add_channel_dim and flux.ndim == 2:
                flux = flux.unsqueeze(0)
            payload = self._finish(flux)
            out.append(
                payload if labels is None else (payload, _label_tensor(labels[i]))
            )
        return out

    def __repr__(self) -> str:
        return (
            f"FitsTensorDataset(n={len(self.files)}, hdu={self.hdu!r}, "
            f"device={self.device!r})"
        )


class FitsImageDataset(FitsTensorDataset):
    """2D image peer: multi-band HDUs → ``[C,H,W]``; ``add_channel_dim`` default True."""

    def __init__(
        self,
        paths: Paths,
        hdu: HduSpec = 0,
        *,
        add_channel_dim: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(paths, hdu=hdu, add_channel_dim=add_channel_dim, **kwargs)

    @classmethod
    def from_bands(
        cls,
        paths: Paths,
        bands: Sequence[str] | None = None,
        *,
        ivar_suffixes: Sequence[str] = _IVAR_SUFFIXES,
        mask_suffixes: Sequence[str] = _MASK_SUFFIXES,
        mask_is_dq: bool | None = None,
        bad_bits: int | Sequence[int] | None = None,
        **kwargs: Any,
    ) -> "FitsImageDataset":
        """Build a multi-band dataset by discovering image extensions by name.

        ``bands=None`` selects every extension whose name does not look like a
        companion (``G``, ``R``, ``Z`` — not ``G_IVAR`` / ``G_DQ``). Companion
        IVAR / mask extensions are attached only when *every* selected band has
        one, matched by suffix (``"G"`` → ``"G_IVAR"``, ``"G_MASK"/"G_DQ"``).
        Band names come from ``EXTNAME``, falling back to
        ``FILTER``/``BAND``/``HDU<n>``. A band is read by its ``EXTNAME``
        when that names it alone, else by its HDU index (no ``EXTNAME``, or
        several ``EXTVER`` sharing it).

        A ``*_DQ`` companion is decoded as a FITS bitfield through
        :func:`~torchfits.transforms.mask_from_dq` (suffix-derived, so it needs
        no extra arguments); pass ``mask_is_dq=False`` to override, or
        ``bad_bits=`` to name the fatal bits. Either way the payload's
        ``mask`` is a boolean validity mask where ``True`` means valid.

        Use :func:`discover_bands` to inspect zeropoints before choosing
        bands; see :meth:`BandInfo.flux_scale` for counts→flux conversion.
        ``bands=None`` selects every extension whose name does not look like
        a companion; if *every* extension looks like a companion, all of them
        are selected.
        """
        files = _resolve_paths(paths)
        if not files:
            raise ValueError("no FITS paths matched")
        infos = discover_bands(files[0])
        available = [info.name for info in infos]
        if bands is None:
            chosen = [info for info in infos if info.role == "flux"]
            if not chosen:
                chosen = list(infos)
        else:
            missing = [b for b in bands if b not in set(available)]
            if missing:
                raise ValueError(
                    f"bands not found in {files[0]!r}: {missing}; "
                    f"available: {available}"
                )
            chosen = [next(i for i in infos if i.name == b) for b in bands]
        if not chosen:
            raise ValueError(f"no image bands found in {files[0]!r}")

        def _companion(
            band: BandInfo, suffixes: Sequence[str]
        ) -> tuple[HduRef, str] | None:
            for suffix in suffixes:
                hits = [i for i in infos if i.name == f"{band.name}{suffix}"]
                if hits:
                    same = [i for i in hits if i.extver == band.extver]
                    return (same or hits)[0].selector, suffix
            return None

        ivar_hits = [
            hit for hit in (_companion(b, ivar_suffixes) for b in chosen) if hit
        ]
        mask_hits = [
            hit for hit in (_companion(b, mask_suffixes) for b in chosen) if hit
        ]
        selected = [b.selector for b in chosen]
        attach_ivar = len(ivar_hits) == len(selected)
        attach_mask = len(mask_hits) == len(selected)

        # A ``*_DQ`` extension is a bitfield, not a validity mask. Decide from
        # the suffixes so the caller does not have to: mixing the two kinds
        # across bands is ambiguous, so say so instead of guessing.
        detected_is_dq: bool | None = None
        if attach_mask:
            kinds = {suffix in _DQ_SUFFIXES for _, suffix in mask_hits}
            if len(kinds) > 1:
                raise ValueError(
                    "mask companions mix DQ bitfields and plain masks across "
                    "bands; build the dataset with explicit mask_hdu=/"
                    "mask_is_dq= instead"
                )
            detected_is_dq = kinds.pop()

        return cls(
            files,
            hdu=selected,
            ivar_hdu=[name for name, _ in ivar_hits] if attach_ivar else None,
            mask_hdu=[name for name, _ in mask_hits] if attach_mask else None,
            mask_is_dq=detected_is_dq if mask_is_dq is None else mask_is_dq,
            bad_bits=bad_bits,
            **kwargs,
        )

    def band_zeropoints(self) -> dict[str, float | None]:
        """``{band_name: zeropoint}`` for this dataset's flux HDUs.

        Requires the flux HDUs to be named extensions (the ``from_bands``
        path); unnamed integer HDUs are reported under ``"HDU<n>"``.
        """
        if not self.files:
            return {}
        names = {str(h) for h in self.hdus if isinstance(h, str)}
        indices = {int(h) for h in self.hdus if isinstance(h, int)}
        return {
            info.name: info.zeropoint
            for info in discover_bands(self.files[0])
            if info.role == "flux" and (info.name in names or info.index in indices)
        }

    def __repr__(self) -> str:
        return (
            f"FitsImageDataset(n={len(self.files)}, hdu={self.hdu!r}, "
            f"device={self.device!r})"
        )


def _own_storage(payload: Any) -> Any:
    """*payload* with each tensor that views a larger storage copied out of
    it, so an item held for a while does not keep the rest alive."""

    def _own(tensor: torch.Tensor) -> torch.Tensor:
        held = tensor.untyped_storage().nbytes()
        return (
            tensor.clone() if held > tensor.numel() * tensor.element_size() else tensor
        )

    if isinstance(payload, dict):
        return {
            key: _own(value) if torch.is_tensor(value) else value
            for key, value in payload.items()
        }
    return _own(payload) if torch.is_tensor(payload) else payload


def _select_from_cube(dataset: Any, payload: Any) -> Any:
    """The channel or window of a whole cube that a cube dataset is about."""
    return _slice_leading(
        payload,
        index=dataset.slice_index,
        window=dataset.spectral_slice,
        axis=1 if len(dataset.hdus) > 1 else 0,
    )


def _finish_cube_item(dataset: Any, payload: Any) -> Any:
    """A cube dataset's item: the channel or window selected from the whole
    cube first, so ``transform`` sees the item the dataset returns."""
    sliced = _select_from_cube(dataset, payload)
    return sliced if dataset.transform is None else dataset.transform(sliced)


def _read_planes(
    dataset: Any, paths: list[str], ask: Ask | None
) -> Any | list[Any] | None:
    """:func:`_payloads_at_once` for a cube dataset, which only reads the planes
    that it is about."""
    return _payloads_at_once(
        dataset, paths, ask, index=dataset.slice_index, window=dataset.spectral_slice
    )


def _is_part_of_cube(dataset: Any) -> bool:
    return dataset.slice_index is not None or dataset.spectral_slice is not None


class FitsCubeDataset(FitsTensorDataset):
    """3D+ datacube peer (IFU / velocity / radio cubes).

    The leading axis is the spectral (or velocity/channel) axis. Pick a single
    channel with ``slice_index=`` or a contiguous band/IFU window with
    ``spectral_slice=(start, stop)`` — the latter is what most IFU pipelines
    want (e.g. a rest-wavelength range instead of the full cube). The two are
    mutually exclusive. Only these planes are read from an uncompressed cube,
    and of a compressed one the tiles that they lie in.
    """

    def __init__(
        self,
        paths: Paths,
        hdu: HduSpec = 0,
        slice_index: int | None = None,
        spectral_slice: tuple[int, int] | None = None,
        *,
        add_channel_dim: bool = False,
        **kwargs: Any,
    ) -> None:
        self.slice_index, self.spectral_slice = _resolve_spectral_selection(
            slice_index, spectral_slice
        )
        super().__init__(paths, hdu=hdu, add_channel_dim=add_channel_dim, **kwargs)

    def _finish(self, payload: Any) -> Any:
        # ``_load`` (or a subclass's override of it) hands over the whole
        # cube; __getitem__ selects from it, then applies ``transform``.
        return payload

    def __getitem__(self, idx: int) -> Any:
        if _is_part_of_cube(self) and self._reads_planes():
            share_cpus_in_worker()
            path = _item_read_path(self, idx, quiet=True)
            payloads = _read_planes(self, [path], None)
            if payloads is not None:
                payload = payloads[0]
                if self.transform is not None:
                    payload = self.transform(payload)
                if not self._return_label:
                    return payload
                return payload, _label_tensor(self._labels[idx])
        item = super().__getitem__(idx)
        payload, label = item if self._return_label else (item, None)
        finished = _finish_cube_item(self, payload)
        return (finished, label) if self._return_label else finished

    def _reads_planes(self) -> bool:
        """Whether nobody else has to see the whole cube."""
        as_ours = _is_as_in(self, FitsCubeDataset, "__getitem__", "_load", "_finish")
        return as_ours and self._reads_at_once()

    def __getitems__(self, indices: Sequence[int]) -> list[Any]:
        """``[self[i] for i in indices]``, read together as in
        :class:`FitsTensorDataset`."""
        share_cpus_in_worker()
        if not _are_all_local(self):
            _fetch_batch(self, [self.files[i] for i in indices])
        if self._reads_planes():
            labels = self._labels if self._return_label else None
            ask = None
            if self.transform is None:
                ask = asked_for_batch(len(indices), pads=True)
            read_some = functools.partial(_read_planes, self)
            items = _items_at_once(self, indices, ask, labels, read_some)
            if items is not None:
                return items
        return [self[i] for i in indices]

    def __repr__(self) -> str:
        return (
            f"FitsCubeDataset(n={len(self.files)}, hdu={self.hdu!r}, "
            f"slice_index={self.slice_index!r}, "
            f"spectral_slice={self.spectral_slice!r})"
        )


class FitsTensorIterableDataset(_EpochStream, IterableDataset[Any]):
    """Sharded iterable general N-D IMAGE reader."""

    def __init__(
        self,
        paths: Paths,
        hdu: HduSpec = 0,
        ivar_hdu: HduSpec | None = None,
        mask_hdu: HduSpec | None = None,
        transform: Callable[..., Any] | None = None,
        device: str = "cpu",
        mmap: bool | str = "auto",
        shuffle: bool = False,
        shuffle_buffer_size: int | None = None,
        seed: int | None = None,
        rank: int | None = None,
        world_size: int | None = None,
        add_channel_dim: bool = False,
        cache_dir: str | Path | None = None,
        *,
        mask_is_dq: bool = False,
        bad_bits: int | Sequence[int] | None = None,
        label_key: str | None = None,
        labels: Sequence[int] | torch.Tensor | None = None,
        cache_layout: str | None = None,
    ) -> None:
        from torchfits._decoded import check_layout

        self.cache_layout = check_layout(cache_layout)
        self.files = _resolve_paths(paths)
        self.hdus = _as_hdu_list(hdu)
        self.ivar_hdus = None if ivar_hdu is None else _as_hdu_list(ivar_hdu)
        self.mask_hdus = None if mask_hdu is None else _as_hdu_list(mask_hdu)
        if self.ivar_hdus is not None and len(self.ivar_hdus) != len(self.hdus):
            raise ValueError("ivar_hdu must match hdu arity")
        if self.mask_hdus is not None and len(self.mask_hdus) != len(self.hdus):
            raise ValueError("mask_hdu must match hdu arity")
        self.mask_is_dq = bool(mask_is_dq)
        self.bad_bits = bad_bits
        self.transform = transform
        self.device = device
        self.mmap = mmap
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        # Per-file labels, as in FitsImageDataset; None keeps the payload-only
        # stream. A label tensor is accepted and turned into a list of ints.
        self.labels = _resolve_file_labels(
            self.files,
            label_key=label_key,
            labels=labels.tolist() if isinstance(labels, torch.Tensor) else labels,
            cache_dir=self.cache_dir,
            hdu=self.hdus[0],
        )
        self.shuffle = shuffle
        self.shuffle_buffer_size = shuffle_buffer_size
        self.seed = seed
        self._passes = _Passes(seed)
        self.rank = rank
        self.world_size = world_size
        self.add_channel_dim = add_channel_dim
        self.hdu = self.hdus[0] if len(self.hdus) == 1 else self.hdus

    def _finish(self, payload: Any) -> Any:
        """The item from its read payload: ``transform`` applied, if any."""
        return payload if self.transform is None else self.transform(payload)

    def _read(self, item: str, find: Callable[[], str]) -> Any:
        """The payload of a file, whose local path is ``find()``."""
        decoded = _decoded_item(self, item, lambda _item: find())
        return _load_image_payload(
            decoded[0] if decoded is not None else find(),
            layout=decoded[1] if decoded is not None else None,
            fallback=find if decoded is not None else None,
            hdus=self.hdus,
            ivar_hdus=self.ivar_hdus,
            mask_hdus=self.mask_hdus,
            device=self.device,
            mmap=self.mmap,
            add_channel_dim=self.add_channel_dim,
            mask_is_dq=self.mask_is_dq,
            bad_bits=self.bad_bits,
        )

    def _reads_at_once(self) -> bool:
        return _reads_at_once(self, self.hdus, self.ivar_hdus, self.mask_hdus)

    def _generate(self, buffer: int | None = None) -> Iterator[Any]:
        is_plain = _is_as_in(self, FitsTensorIterableDataset, "_finish")
        return _each_file(
            self,
            self._read,
            functools.partial(_payloads_at_once, self)
            if self._reads_at_once()
            else None,
            self.transform if is_plain else self._finish,
            buffer,
        )

    def _stream(self) -> Iterator[Any]:
        if _is_as_in(self, FitsTensorIterableDataset, "_generate", "_items"):
            return self._generate(self.shuffle_buffer_size)
        return super()._stream()

    def __repr__(self) -> str:
        return (
            f"FitsTensorIterableDataset(n={len(self.files)}, hdu={self.hdu!r}, "
            f"device={self.device!r})"
        )


class FitsImageIterableDataset(FitsTensorIterableDataset):
    """2D image iterable peer (``add_channel_dim`` default True)."""

    def __init__(
        self,
        paths: Paths,
        hdu: HduSpec = 0,
        *,
        add_channel_dim: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(paths, hdu=hdu, add_channel_dim=add_channel_dim, **kwargs)

    def __repr__(self) -> str:
        return (
            f"FitsImageIterableDataset(n={len(self.files)}, hdu={self.hdu!r}, "
            f"device={self.device!r})"
        )


class FitsCubeIterableDataset(FitsTensorIterableDataset):
    """3D+ datacube streaming peer for IFU / velocity / radio cubes.

    Same leading-axis selection as :class:`FitsCubeDataset`:
    ``slice_index=`` for one channel, ``spectral_slice=(start, stop)`` for a
    contiguous spectral window (mutually exclusive).
    """

    def __init__(
        self,
        paths: Paths,
        hdu: HduSpec = 0,
        slice_index: int | None = None,
        spectral_slice: tuple[int, int] | None = None,
        *,
        add_channel_dim: bool = False,
        **kwargs: Any,
    ) -> None:
        self.slice_index, self.spectral_slice = _resolve_spectral_selection(
            slice_index, spectral_slice
        )
        super().__init__(paths, hdu=hdu, add_channel_dim=add_channel_dim, **kwargs)

    def _finish(self, payload: Any) -> Any:
        # ``_generate`` (or a subclass's override of it) yields whole cubes;
        # _items selects from each, then applies ``transform``.
        return payload

    def _stream(self) -> Iterator[Any]:
        if not _is_as_in(
            self, FitsCubeIterableDataset, "_generate", "_items", "_finish"
        ):
            return super()._stream()
        # Nobody has to see the whole cubes.
        read_some = None
        if self._reads_at_once():
            read_some = functools.partial(_read_planes, self)

        def read(item: str, find: Callable[[], str]) -> Any:
            if read_some is not None and _is_part_of_cube(self):
                path = find()
                payloads = read_some([path], None)
                if payloads is not None:
                    return payloads[0]
                return _select_from_cube(self, self._read(item, lambda: path))
            return _select_from_cube(self, self._read(item, find))

        size = self.shuffle_buffer_size
        return _each_file(self, read, read_some, self.transform, size)

    def _items(self, stream: Iterator[Any]) -> Iterator[Any]:
        # Before the shuffle buffer, which held whole cubes when this ran
        # after it. A buffered item is copied out of its cube too: a selected
        # channel is a view, and kept the whole cube alive in the buffer.
        buffered = self._buffered()
        for item in stream:
            payload, label = item if self.labels is not None else (item, None)
            finished = _finish_cube_item(self, payload)
            if buffered:
                finished = _own_storage(finished)
            yield finished if self.labels is None else (finished, label)

    def __repr__(self) -> str:
        return (
            f"FitsCubeIterableDataset(n={len(self.files)}, hdu={self.hdu!r}, "
            f"slice_index={self.slice_index!r}, "
            f"spectral_slice={self.spectral_slice!r})"
        )


class FitsSpectrumDataset(Dataset[Any]):
    """1D spectra (IMAGE or table column), optional multi-arm layouts.

    ``layout``:
    - ``dict`` (default): per-arm ``{name: {flux, ivar?, mask?, wavelength?}}``
      (flat keys for a single arm)
    - ``stack``: flux ``[C, nwave]`` when arms share length
    - ``concat``: one 1D flux with parallel ivar/mask/wavelength

    Optional ``wavelength_hdu`` / ``wavelength_column`` attach a parallel
    ``wavelength`` tensor so spectra can be resampled, rest-framed or
    interpolated downstream. ``mask_hdu`` / ``mask_column`` attach a validity
    mask; with ``mask_is_dq=True`` the integer extension is interpreted as a
    FITS ``DQ`` bitfield through :func:`torchfits.transforms.mask_from_dq`
    (see ``bad_bits``) instead of being used verbatim.

    Returns the payload alone, or ``(payload, label)`` when ``labels=`` or
    ``label_key=`` is supplied.
    """

    def __init__(
        self,
        paths: Paths,
        hdu: HduSpec = 0,
        ivar_hdu: HduSpec | None = None,
        mask_hdu: HduSpec | None = None,
        column: str | None = None,
        ivar_column: str | None = None,
        mask_column: str | None = None,
        wavelength_column: str | None = None,
        wavelength_hdu: HduSpec | None = None,
        row: int | None = None,
        layout: str = "dict",
        label_key: str | None = None,
        labels: list[int] | None = None,
        transform: Callable[..., Any] | None = None,
        device: str = "cpu",
        mmap: bool | str = "auto",
        cache_dir: str | Path | None = None,
        *,
        mask_is_dq: bool = False,
        bad_bits: int | Sequence[int] | None = None,
    ) -> None:
        if layout not in {"dict", "stack", "concat"}:
            raise ValueError("layout must be 'dict', 'stack', or 'concat'")
        if mask_is_dq and mask_hdu is None and mask_column is None:
            raise ValueError("mask_is_dq=True requires mask_hdu= or mask_column=")
        if column is not None and (
            wavelength_hdu is not None or mask_hdu is not None or ivar_hdu is not None
        ):
            # All three companions are read from columns on this path, so
            # naming the HDU form would silently drop it. ``ivar_hdu`` was
            # missing from this guard and was dropped without a word.
            raise ValueError(
                "table spectra read companions from columns; "
                "use ivar_column=/mask_column=/wavelength_column= instead of *_hdu="
            )
        self.files = _resolve_paths(paths)
        self.hdus = _as_hdu_list(hdu)
        if column is not None and len(self.hdus) > 1:
            raise ValueError("table column spectra only support a single arm")
        self.ivar_hdus = None if ivar_hdu is None else _as_hdu_list(ivar_hdu)
        self.mask_hdus = None if mask_hdu is None else _as_hdu_list(mask_hdu)
        if self.ivar_hdus is not None and len(self.ivar_hdus) != len(self.hdus):
            raise ValueError("ivar_hdu must match hdu arity")
        self.wavelength_hdus = (
            None if wavelength_hdu is None else _as_hdu_list(wavelength_hdu)
        )
        if self.wavelength_hdus is not None and len(self.wavelength_hdus) not in (
            1,
            len(self.hdus),
        ):
            raise ValueError("wavelength_hdu must be a single HDU or match hdu arity")
        if self.mask_hdus is not None and len(self.mask_hdus) not in (
            1,
            len(self.hdus),
        ):
            raise ValueError("mask_hdu must be a single HDU or match hdu arity")
        self.column = column
        self.ivar_column = ivar_column
        self.mask_column = mask_column
        self.wavelength_column = wavelength_column
        self.row = row
        self.layout = layout
        self.transform = transform
        self.device = device
        self.mmap = mmap
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.hdu = self.hdus[0] if len(self.hdus) == 1 else self.hdus
        self.mask_is_dq = bool(mask_is_dq)
        self.bad_bits = bad_bits
        resolved = _resolve_file_labels(
            self.files,
            label_key=label_key,
            labels=labels,
            cache_dir=self.cache_dir,
            hdu=_label_hdu(self.hdus),
        )
        self.labels = resolved

    def __len__(self) -> int:
        return len(self.files)

    def _to_1d(self, tensor: torch.Tensor, *, shared: bool = False) -> torch.Tensor:
        if self.row is not None:
            if shared and tensor.ndim == 1:
                # One wavelength grid for every row (DESI ``B_WAVELENGTH``):
                # it already is this row's grid.
                return tensor
            if tensor.ndim < 2:
                raise ValueError(
                    f"row={self.row} needs a multi-row HDU/column of rank >= 2, "
                    f"but this one has shape {tuple(tensor.shape)}. Drop row= "
                    "to read it as a single spectrum."
                )
            tensor = tensor[self.row]
        if tensor.ndim > 1:
            # Keep 2D [nspec, nwave] when row is unset; flatten true 1D leftovers.
            if tensor.ndim == 2 and self.row is None:
                return tensor
            return tensor.reshape(-1)
        return tensor

    def _read_table_arm(self, path: str) -> dict[str, torch.Tensor]:
        from torchfits import table as tf_table

        if self.column is None:
            raise ValueError("table spectrum path requires column=")
        hdu = self.hdus[0]
        names = [self.column]
        for extra in (
            self.ivar_column,
            self.mask_column,
            self.wavelength_column,
        ):
            if extra is not None:
                names.append(extra)
        cols = tf_table.read_torch(
            path, hdu=hdu, columns=names, device=self.device, mmap=self.mmap
        )
        out: dict[str, torch.Tensor] = {"flux": self._to_1d(cols[self.column])}
        if self.ivar_column is not None:
            out["ivar"] = self._to_1d(cols[self.ivar_column])
        if self.mask_column is not None:
            out["mask"] = _as_validity_mask(
                self._to_1d(cols[self.mask_column]),
                is_dq=self.mask_is_dq,
                bad_bits=self.bad_bits,
            )
        if self.wavelength_column is not None:
            out["wavelength"] = self._to_1d(cols[self.wavelength_column], shared=True)
        return out

    def _read_image_arms(self, path: str) -> list[dict[str, torch.Tensor]]:
        # Every HDU of every arm (flux and companions) in one multi-HDU read.
        wanted: list[tuple[int, str, HduRef]] = []
        for i, hdu in enumerate(self.hdus):
            wanted.append((i, "flux", hdu))
            if self.ivar_hdus is not None:
                wanted.append((i, "ivar", _pick_hdu(self.ivar_hdus, i)))
            if self.mask_hdus is not None:
                wanted.append((i, "mask", _pick_hdu(self.mask_hdus, i)))
            if self.wavelength_hdus is not None:
                wanted.append((i, "wavelength", _pick_hdu(self.wavelength_hdus, i)))
        tensors = _read_images(
            path, [h for _, _, h in wanted], device=self.device, mmap=self.mmap
        )
        arms: list[dict[str, torch.Tensor]] = [{} for _ in self.hdus]
        for (i, field, _), tensor in zip(wanted, tensors):
            value = self._to_1d(tensor, shared=field == "wavelength")
            if field == "mask":
                value = _as_validity_mask(
                    value, is_dq=self.mask_is_dq, bad_bits=self.bad_bits
                )
            arms[i][field] = value
        return arms

    def _as_1d(self, tensor: torch.Tensor, lead: int, is_row: bool) -> torch.Tensor:
        """:meth:`_to_1d` for a tensor with so many more axes in front, of which
        only the wanted row was read, or which has none."""
        if is_row:
            tensor = tensor.select(lead, 0)
        axes = 2 if self.row is None else 1
        return tensor.flatten(lead) if tensor.ndim - lead > axes else tensor

    def _rows_of(
        self, path: str, hdus: Mapping[str, HduRef | list[HduRef]]
    ) -> dict[str, tuple[int, int]] | None:
        """Where the wanted row is in each field, if the first file has it."""
        rows: dict[str, tuple[int, int]] = {}
        if self.row is None:
            return rows
        if type(self.row) is not int:
            return None
        for field, hdu in hdus.items():
            try:
                shape = _native.read_shape(
                    path, hdu[0] if isinstance(hdu, list) else hdu
                )[1]
            except Exception:  # the read of the whole image says what is wrong
                return None
            if field == "wavelength" and len(shape) == 1:
                continue  # one grid for every row
            row = self.row + shape[0] if self.row < 0 else self.row
            if len(shape) < 2 or not 0 <= row < shape[0]:
                return None
            rows[field] = (row, row + 1)
        return rows

    def _read_some(self, paths: list[str], ask: Ask | None) -> Any | list[Any] | None:
        """The payloads for these local files, read together: see
        :func:`_payloads_at_once`. Only the wanted row comes from each image."""
        roles = (self.hdus, self.ivar_hdus, self.mask_hdus, self.wavelength_hdus)
        own = ("_read_image_arms", "_layout_arms", "_to_1d")
        if (
            self.column is not None
            or not _is_as_in(self, FitsSpectrumDataset, *own)
            or not _reads_at_once(self, *roles)
            or type(paths[0]) is not str
        ):
            return None
        count = len(self.hdus)
        hdus = {
            field: [_pick_hdu(role, i) for i in range(count)]
            for field, role in zip(("flux", "ivar", "mask", "wavelength"), roles)
            if role is not None
        }
        read = functools.partial(self._read_arms, paths, hdus, ask)
        is_one_call = count == 1 and len(hdus) == 1 and self.row is None
        return read() if is_one_call else read_together(paths, read)

    def _read_arms(
        self,
        paths: list[str],
        hdus: Mapping[str, list[HduRef]],
        ask: Ask | None,
    ) -> Any | list[Any] | None:
        """The payloads from these HDUs of each arm."""
        count = len(self.hdus)
        # The arms of a stack are one array, and the others have one for each.
        is_stack = self.layout == "stack"
        arms: list[Any] = []
        for i in range(1 if is_stack else count):
            of_arm: dict[str, HduRef | list[HduRef]] = {
                field: of_field if is_stack else of_field[i]
                for field, of_field in hdus.items()
            }
            arm = self._read_arm(paths, of_arm, ask, 1 if is_stack else 0)
            if arm is None:
                return None
            arms.append(arm)
        if is_stack or (count == 1 and self.layout == "concat"):
            return arms[0]
        if ask is None:
            return [self._layout_arms(list(of_item)) for of_item in zip(*arms)]
        if ask.pad is not None and self.layout == "concat":
            return None  # padding comes behind the last arm
        return self._layout_arms(arms)

    def _read_arm(
        self,
        paths: list[str],
        hdus: Mapping[str, HduRef | list[HduRef]],
        ask: Ask | None,
        lead: int,
    ) -> Any | list[Any] | None:
        """One arm of these files, or all of them with one more axis (*lead*):
        a dict for the batch, or else a list with one for each file."""
        rows = self._rows_of(paths[0], hdus)
        fields = None if rows is None else _fields_at_once(paths, hdus, ask, rows)
        if fields is None or rows is None:
            return None

        def finish(values: Mapping[str, torch.Tensor], lead: int) -> Any:
            arm: dict[str, torch.Tensor] = {}
            for field, tensor in values.items():
                value = self._as_1d(tensor, lead, field in rows)
                if field == "mask":
                    value = _as_validity_mask(
                        value, is_dq=self.mask_is_dq, bad_bits=self.bad_bits
                    )
                arm[field] = value
            return arm

        if ask is None:
            items = zip(*fields.values.values())
            return [finish(dict(zip(hdus, item)), lead) for item in items]
        if fields.shapes is not None and any(
            len(shape) > lead + 2 for of in fields.shapes.values() for shape in of
        ):
            return None  # these are flattened first, and then padded
        return _mark_padding(finish(fields.values, lead + 1), fields.valid)

    def _layout_arms(self, arms: list[dict[str, torch.Tensor]]) -> Any:
        if self.layout == "dict":
            if len(arms) == 1:
                return arms[0]
            return {_arm_name(self.hdus[i]): arm for i, arm in enumerate(arms)}
        fluxes = [arm["flux"] for arm in arms]
        extra_fields = ("ivar", "mask", "wavelength")
        if self.layout == "stack":
            lengths = {int(f.shape[-1]) for f in fluxes}
            if len(lengths) != 1:
                raise ValueError(
                    "layout='stack' requires equal nwave per arm; "
                    f"got lengths {sorted(lengths)}"
                )
            flux = torch.stack(fluxes, dim=0)
            out: dict[str, torch.Tensor] = {"flux": flux}
            for field in extra_fields:
                if all(field in arm for arm in arms):
                    out[field] = torch.stack([arm[field] for arm in arms], dim=0)
            return out
        # concat
        flux = torch.cat(fluxes, dim=-1)
        out = {"flux": flux}
        for field in extra_fields:
            if all(field in arm for arm in arms):
                out[field] = torch.cat([arm[field] for arm in arms], dim=-1)
        return out

    def _read(self, path: str) -> Any:
        """The payload of one local file."""
        if self.column is not None:
            return self._read_table_arm(path)
        if self.row is not None:
            payloads = self._read_some([path], None)
            if payloads is not None:
                return payloads[0]
        return self._layout_arms(self._read_image_arms(path))

    def __getitems__(self, indices: Sequence[int]) -> list[Any]:
        """``[self[i] for i in indices]``, read together as in
        :class:`FitsTensorDataset`."""
        share_cpus_in_worker()
        if not _are_all_local(self):
            _fetch_batch(self, [self.files[i] for i in indices])
        if _is_as_in(self, FitsSpectrumDataset, "__getitem__", "_read"):
            ask = None
            if self.transform is None:
                ask = asked_for_batch(len(indices), pads=True)
            items = _items_at_once(self, indices, ask, self.labels, self._read_some)
            if items is not None:
                return items
        return [self[i] for i in indices]

    def __getitem__(self, idx: int) -> Any:
        share_cpus_in_worker()
        payload = _read_item(self, idx, self._read)
        if self.transform is not None:
            payload = self.transform(payload)
        if self.labels is None:
            return payload
        return payload, _label_tensor(self.labels[idx])

    def __repr__(self) -> str:
        return (
            f"FitsSpectrumDataset(n={len(self.files)}, hdu={self.hdu!r}, "
            f"layout={self.layout!r}, column={self.column!r})"
        )


class FitsSpectrumIterableDataset(_EpochStream, IterableDataset[Any]):
    """1D spectra streaming (IMAGE or table column), multi-arm layouts."""

    def __init__(
        self,
        paths: Paths,
        hdu: HduSpec = 0,
        ivar_hdu: HduSpec | None = None,
        mask_hdu: HduSpec | None = None,
        column: str | None = None,
        ivar_column: str | None = None,
        mask_column: str | None = None,
        wavelength_column: str | None = None,
        wavelength_hdu: HduSpec | None = None,
        row: int | None = None,
        layout: str = "dict",
        label_key: str | None = None,
        labels: list[int] | None = None,
        transform: Callable[..., Any] | None = None,
        device: str = "cpu",
        mmap: bool | str = "auto",
        shuffle: bool = False,
        shuffle_buffer_size: int | None = None,
        seed: int | None = None,
        rank: int | None = None,
        world_size: int | None = None,
        cache_dir: str | Path | None = None,
        *,
        mask_is_dq: bool = False,
        bad_bits: int | Sequence[int] | None = None,
    ) -> None:
        if layout not in {"dict", "stack", "concat"}:
            raise ValueError("layout must be 'dict', 'stack', or 'concat'")
        self.files = _resolve_paths(paths)
        self.hdus = _as_hdu_list(hdu)
        self.ivar_hdus = None if ivar_hdu is None else _as_hdu_list(ivar_hdu)
        self.mask_hdus = None if mask_hdu is None else _as_hdu_list(mask_hdu)
        if self.ivar_hdus is not None and len(self.ivar_hdus) != len(self.hdus):
            raise ValueError("ivar_hdu must match hdu arity")
        self.column = column
        self.ivar_column = ivar_column
        self.row = row
        self.layout = layout
        self.transform = transform
        self.device = device
        self.mmap = mmap
        self.shuffle = shuffle
        self.shuffle_buffer_size = shuffle_buffer_size
        self.seed = seed
        self._passes = _Passes(seed)
        self.rank = rank
        self.world_size = world_size
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.hdu = self.hdus[0] if len(self.hdus) == 1 else self.hdus
        resolved = _resolve_file_labels(
            self.files,
            label_key=label_key,
            labels=labels,
            cache_dir=self.cache_dir,
            hdu=_label_hdu(self.hdus),
        )
        self.labels = resolved
        self._spec_reader = FitsSpectrumDataset(
            self.files[:1],
            hdu=self.hdu,
            ivar_hdu=self.ivar_hdus,
            mask_hdu=self.mask_hdus,
            column=self.column,
            ivar_column=self.ivar_column,
            mask_column=mask_column,
            wavelength_column=wavelength_column,
            wavelength_hdu=wavelength_hdu,
            row=self.row,
            layout=self.layout,
            device=self.device,
            mmap=self.mmap,
            mask_is_dq=mask_is_dq,
            bad_bits=bad_bits,
        )

    def _generate(self, buffer: int | None = None) -> Iterator[Any]:
        reader = self._spec_reader
        return _each_file(
            self,
            lambda _item, find: reader._read(find()),
            reader._read_some if self.column is None else None,
            self.transform,
            buffer,
        )

    def _stream(self) -> Iterator[Any]:
        if _is_as_in(self, FitsSpectrumIterableDataset, "_generate", "_items"):
            return self._generate(self.shuffle_buffer_size)
        return super()._stream()

    def __repr__(self) -> str:
        return (
            f"FitsSpectrumIterableDataset(n={len(self.files)}, hdu={self.hdu!r}, "
            f"layout={self.layout!r}, column={self.column!r})"
        )


def _check_staged_geometry(
    flux_readers: Sequence[Any],
    companions: Sequence[tuple[str, list[Any] | None, Sequence[Any]]],
) -> None:
    """Refuse flux bands / companions that are not pixel-aligned.

    Cutout windows are drawn from the first flux band's geometry; a band or
    companion of another shape would be cut at the same coordinates and
    silently stacked (or clipped to an empty window), so mirror the
    map-style checks (``_stack_flux`` / ``_check_companion_shape``).
    """
    shapes = [tuple(r.shape) for r in flux_readers]
    if len(set(shapes)) != 1:
        raise ValueError(
            f"multi-HDU flux channels require identical shapes; got {sorted(set(shapes))}"
        )
    flux_shape = shapes[0]
    for kind, hdus, readers in companions:
        for hdu, reader in zip(hdus or [], readers):
            shape = tuple(reader.shape)
            if shape != flux_shape:
                raise ValueError(
                    f"{kind} companion {[hdu]} has shape {shape} but the flux has "
                    f"{flux_shape}; a companion must be pixel-aligned with its flux "
                    "image (the same shape)"
                )


def _reap_stage_dir(stage_root: Path, threads: list[threading.Thread]) -> None:
    for thread in threads:
        thread.join()
    shutil.rmtree(stage_root, ignore_errors=True)


class FitsStagedCutoutIterableDataset(_EpochStream, IterableDataset[Any]):
    """Streaming cutouts from large remote or local FITS mosaics with ephemeral staging."""

    def __init__(
        self,
        paths: Paths,
        cutouts_per_file: int = 100,
        cutout_size: int | tuple[int, int] = 128,
        hdu: HduSpec = 0,
        ivar_hdu: HduSpec | None = None,
        mask_hdu: HduSpec | None = None,
        *,
        staging_dir: str | Path | None = None,
        cleanup: bool = True,
        cutout_generator: (
            Callable[[int, int, int, int], tuple[int, int, int, int]] | None
        ) = None,
        transform: Callable[..., Any] | None = None,
        device: str = "cpu",
        add_channel_dim: bool = True,
        shuffle_files: bool = False,
        shuffle_buffer_size: int | None = None,
        seed: int | None = None,
        rank: int | None = None,
        world_size: int | None = None,
        mask_is_dq: bool = False,
        bad_bits: int | Sequence[int] | None = None,
    ) -> None:
        self.files = _resolve_paths(paths)
        self._url_counts = Counter(self.files)
        # Refuse, do not coerce. ``cutout_size`` two lines below already
        # rejects its degenerate value, and ``max(1, ...)`` here made a
        # dataset asked for zero cutouts per file hand back one per file
        # instead -- silently, and with a ``__repr__`` that reported the
        # coerced value as if it had been asked for.
        requested_cutouts = int(cutouts_per_file)
        if requested_cutouts < 1:
            raise ValueError(f"cutouts_per_file must be >= 1; got {cutouts_per_file!r}")
        self.cutouts_per_file = requested_cutouts
        if isinstance(cutout_size, int):
            self.cutout_size = (cutout_size, cutout_size)
        else:
            self.cutout_size = (int(cutout_size[0]), int(cutout_size[1]))
        if self.cutout_size[0] < 1 or self.cutout_size[1] < 1:
            raise ValueError(f"cutout_size must be positive; got {self.cutout_size!r}")
        self.hdus = _as_hdu_list(hdu)
        self.ivar_hdus = None if ivar_hdu is None else _as_hdu_list(ivar_hdu)
        self.mask_hdus = None if mask_hdu is None else _as_hdu_list(mask_hdu)
        if self.ivar_hdus is not None and len(self.ivar_hdus) != len(self.hdus):
            raise ValueError("ivar_hdu must match hdu arity")
        if self.mask_hdus is not None and len(self.mask_hdus) != len(self.hdus):
            raise ValueError("mask_hdu must match hdu arity")
        self.mask_is_dq = bool(mask_is_dq)
        self.bad_bits = bad_bits
        self.hdu = self.hdus[0] if len(self.hdus) == 1 else self.hdus
        self.staging_dir = Path(staging_dir) if staging_dir is not None else None
        self.cleanup = cleanup
        self.cutout_generator = cutout_generator
        self.transform = transform
        self.device = device
        self.add_channel_dim = add_channel_dim
        self.shuffle_files = shuffle_files
        self.shuffle_buffer_size = shuffle_buffer_size
        self.seed = seed
        self._passes = _Passes(seed)
        self.rank = rank
        self.world_size = world_size

    def _default_corner(self, height: int, width: int, rng: Any) -> tuple[int, int]:
        max_y = max(0, height - self.cutout_size[0])
        max_x = max(0, width - self.cutout_size[1])
        y1 = rng.randint(0, max_y) if max_y > 0 else 0
        x1 = rng.randint(0, max_x) if max_x > 0 else 0
        return x1, y1

    def _stage_root(self) -> tuple[Path, Path, Callable[[], None]]:
        """``(root, stage_root, let_go)`` for this iterator's staged downloads.

        With ``cleanup=True`` every iterator stages into a private directory
        that is removed at close: cleanup unlinks files, and a concurrent
        iterator over the same remote that resolved the same shared path
        would crash in its open window when the copy is unlinked. With
        ``cleanup=False`` the shared staging root is kept so copies are
        reused across iterators and epochs and nothing is ever deleted.
        ``let_go()`` says that this iterator needs its directory no longer: as long as
        it does not, the next iterator leaves it, and removes that of a killed one.
        """
        root = self.staging_dir or ephemeral_scratch_dir()
        if not self.cleanup:
            return root, root, lambda: None
        root.mkdir(parents=True, exist_ok=True)
        return root, *in_new_folder(root, "it-")

    def _generate(self) -> Iterator[Any]:
        root, stage_root, let_go = self._stage_root()
        scope, process = PrefetchScope(), os.getpid()
        try:
            yield from self._cutout_stream(stage_root, scope)
        finally:
            # Look-ahead prefetches belong to this iterator: cancel them so
            # they neither recreate the removed stage directory nor leave
            # their (staging-gone) errors behind for the next iterator.
            still_running = retire_prefetches(scope)
            # A forked child that drops this iterator leaves the files to its parent.
            is_own = os.getpid() == process
            if self.cleanup and stage_root != root and is_own:
                shutil.rmtree(stage_root, ignore_errors=True)
                let_go()
                if still_running:
                    # A transfer blocked in a network read stops at its next
                    # check; sweep again once it has, in case it created a
                    # file while the tree was being removed.
                    threading.Thread(
                        target=_reap_stage_dir,
                        args=(stage_root, still_running),
                        name="torchfits-stage-reaper",
                        daemon=True,
                    ).start()

    def _open_readers(self, path: str) -> list[Any]:
        """A reader for each HDU: the flux bands, those of ivar, and those of mask."""
        from torchfits.io import open_subset_reader

        def readers(hdus: list[Any] | None) -> list[Any]:
            return [
                open_subset_reader(path, hdu=h, device=self.device) for h in hdus or []
            ]

        flux, ivar, mask = map(readers, (self.hdus, self.ivar_hdus, self.mask_hdus))
        companions = [("ivar", self.ivar_hdus, ivar), ("mask", self.mask_hdus, mask)]
        _check_staged_geometry(flux, companions)
        return [*flux, *ivar, *mask]

    def _cuts(self, path: str, rng: Any) -> Iterator[list[torch.Tensor]]:
        """What the HDUs of one file have in each window, all of it from one version of the
        file. The next window can be of another one."""
        readers: list[Any] = []
        watch: Watch | None = None
        left, count = self.cutouts_per_file, 1

        def version() -> Any:
            first, *others = (reader.version() for reader in readers)
            is_one = all(is_same(first, other) for other in others)
            return first if is_one or first is None else (object(),)

        def read() -> list[list[torch.Tensor]]:
            nonlocal readers, watch
            if watch is None:
                close()
                with Watch(path):
                    readers = self._open_readers(path)
                now = Watch(path, version)
                now.check()  # they were opened one after the other
            else:
                now, watch = watch, None
            with now:
                cuts = self._read_windows(readers, rng, min(count, left))
            watch = now
            return cuts

        def close() -> None:
            for reader in readers:
                reader.close()

        try:
            while left > 0:
                cuts = until_same(path, read)
                yield from cuts
                left -= len(cuts)
                # The more in one call, the faster, up to 16 MiB for each reader.
                count = min(64, 1 + (1 << 24) // max(1, cuts[0][0].nbytes))
        finally:
            close()

    def _read_windows(
        self, readers: list[Any], rng: Any, count: int
    ) -> list[list[torch.Tensor]]:
        """What the readers have in each of the next windows."""
        height, width = readers[0].shape
        ch, cw = self.cutout_size
        if self.cutout_generator is not None:
            x1, y1, x2, y2 = self.cutout_generator(height, width, ch, cw)
            return [[r.read_subset(x1, y1, x2, y2) for r in readers]]
        corners = [self._default_corner(height, width, rng) for _ in range(count)]
        size = min(ch, height), min(cw, width)
        blocks = [r.read_cutouts(corners, size) for r in readers]
        return list(map(list, zip(*blocks)))

    def _channels(self, cuts: list[torch.Tensor]) -> torch.Tensor:
        # A copy, so that a shuffle buffer does not keep the other cutouts that
        # were read with this one.
        if len(cuts) > 1 or (self.add_channel_dim and cuts[0].ndim == 2):
            return torch.stack(cuts, dim=0)
        return cuts[0].clone()

    def _cutout_stream(self, stage_root: Path, scope: PrefetchScope) -> Iterator[Any]:
        sharded_files, indices, worker_seed = _shard_work_plan(
            self.files, *self._part(), self._epoch, self.shuffle_files
        )

        rng = random.Random(worker_seed)

        for i, idx in enumerate(indices):
            file_ref = sharded_files[idx]
            is_remote = is_remote_url(file_ref)
            ahead = [
                sharded_files[indices[j]]
                for j in range(i + 1, min(i + 3, len(indices)))
            ]
            local_path = _local_read_path(
                file_ref, prefetch_ahead=ahead, cache_dir=stage_root, scope=scope
            )

            try:
                bands = len(self.hdus)
                for cuts in self._cuts(local_path, rng):
                    flux, *others = (
                        self._channels(cuts[i : i + bands])
                        for i in range(0, len(cuts), bands)
                    )
                    mask = others.pop() if self.mask_hdus is not None else None
                    ivar = others.pop() if self.ivar_hdus is not None else None
                    if mask is not None:
                        # Same validity convention as the map-style readers.
                        mask = _as_validity_mask(
                            mask, is_dq=self.mask_is_dq, bad_bits=self.bad_bits
                        )

                    if ivar is not None or mask is not None:
                        payload: Any = {"flux": flux}
                        if ivar is not None:
                            payload["ivar"] = ivar
                        if mask is not None:
                            payload["mask"] = mask
                    else:
                        payload = flux

                    if self.transform is not None:
                        payload = self.transform(payload)
                    yield payload
            finally:
                # Keep the staged copy while another occurrence of the same
                # URL still needs it (later in this shard or a sibling
                # worker's); unlinking it there would race their open.
                if self.cleanup and is_remote and self._url_counts[file_ref] < 2:
                    cleanup_downloaded_file(local_path)

    def __repr__(self) -> str:
        return (
            f"FitsStagedCutoutIterableDataset(n_files={len(self.files)}, "
            f"cutouts_per_file={self.cutouts_per_file}, cutout_size={self.cutout_size})"
        )
