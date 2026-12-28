"""Batches on their way out of a DataLoader worker.

A DataLoader worker hands every tensor of a batch to the main process as its
own shared-memory segment, and the main process maps each one back: on Linux
(the ``file_descriptor`` strategy) one socket round trip per tensor. The system
sets every page of a new segment to zero first, which takes longer than to read
the pixels from the page cache.

A batch that goes straight from the collate into the queue (:data:`LEAVES`) can
lie in memory of ``_native`` instead (:func:`room_to_leave`, ``torchfits._native.leaving``).
That comes back to the worker as soon as the main process has dropped the batch,
and is filled again. The first batches of a worker go as PyTorch sends them,
until the main process has shown that it can open that memory. So do all
batches on systems without such memory.

:func:`pack_batch` (run in the worker, after the collate) copies a batch's
small tensors into one shared-memory buffer; the copy replaces the one each
tensor would get on its way into shared memory. Large tensors stay as they
are: ``default_collate`` already stacks them straight into shared memory, so
packing them would add a copy. :meth:`PackedBatch.unpack` rebuilds the batch
from views of that buffer, or of its device copy, so a CUDA batch is one
pinned buffer and one host-to-device copy.
"""

from __future__ import annotations

import contextvars
import sys
from collections.abc import Callable
from types import CodeType, FrameType
from typing import Any

import torch
from torchfits import _native
from torch.utils.data._utils import fetch as _fetch
from torch.utils.data._utils import worker as _worker

# Tensors up to this size are packed. Above it the per-tensor transfer cost
# is small next to the bytes, which default_collate already writes into
# shared memory.
_SMALL_BYTES = 256 * 1024
_ALIGN = 64
# From this size on, a tensor that leaves has a block of its own. All smaller
# ones are copied into one block together.
_OWN_BLOCK_BYTES = 64 * 1024
# Sub-byte integer dtypes (uint1..uint7, int1..int7) have no copy kernel:
# their bytes are copied as the pickler copies them, through the storage.
_RAW_COPY = frozenset(
    getattr(torch, f"{sign}int{bits}")
    for sign in ("u", "")
    for bits in range(1, 8)
    if hasattr(torch, f"{sign}int{bits}")
)


def _code_of(owner: Any, *names: str) -> CodeType | None:
    for name in names:
        owner = getattr(owner, name, None)
    return getattr(owner, "__code__", None)


FETCH_ITEMS = _code_of(_fetch, "_MapDatasetFetcher", "fetch")
FETCH_STREAM = _code_of(_fetch, "_IterableDatasetFetcher", "fetch")
_WORKER_LOOP = _code_of(_worker, "_worker_loop")

# Set in a worker while a batch is collated that nobody sees before it leaves.
LEAVES: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "torchfits_batch_leaves", default=False
)


def fetches_for_queue(frame: FrameType | None) -> bool:
    """Whether this is PyTorch's own method ``fetch`` in the loop of a worker. What it
    gets from the ``collate_fn`` goes straight into the queue to the main process."""
    return (
        frame is not None
        and frame.f_code in (FETCH_ITEMS, FETCH_STREAM)
        and frame.f_back is not None
        and frame.f_back.f_code is _WORKER_LOOP
    )


class _Slot:
    """Where one packed tensor lives in a :class:`PackedBatch` buffer."""

    __slots__ = ("offset", "dtype", "shape")

    def __init__(self, offset: int, dtype: torch.dtype, shape: torch.Size) -> None:
        self.offset = offset
        self.dtype = dtype
        self.shape = shape

    def __reduce__(self) -> Any:
        return (_Slot, (self.offset, self.dtype, tuple(self.shape)))


def _map(obj: Any, leaf: Callable[[Any], Any]) -> Any:
    """Apply *leaf* to every non-container in a batch of dicts, lists and
    tuples. Other containers (dataclasses, mappings other than dict) are
    leaves: they travel and come back as they are."""
    if type(obj) is dict:
        return {k: _map(v, leaf) for k, v in obj.items()}
    if type(obj) is list:
        return [_map(v, leaf) for v in obj]
    if type(obj) is tuple:
        return tuple(_map(v, leaf) for v in obj)
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):  # namedtuple
        return type(obj)(*(_map(v, leaf) for v in obj))
    return leaf(obj)


def _packable(t: Any) -> bool:
    return (
        type(t) is torch.Tensor
        and t.device.type == "cpu"
        and t.layout == torch.strided
        and not t.requires_grad
        and not t.is_quantized
        and 0 < t.nbytes <= _SMALL_BYTES
        and t.is_contiguous()
    )


class PackedBatch:
    """A collated batch whose small tensors share one buffer.

    ``skeleton`` is the batch with each packed tensor replaced by its slot in
    ``buffer``; tensors that were not packed are still in it.
    """

    __slots__ = ("buffer", "skeleton")

    def __init__(self, buffer: torch.Tensor, skeleton: Any) -> None:
        self.buffer = buffer
        self.skeleton = skeleton

    def __reduce__(self) -> Any:
        return (PackedBatch, (self.buffer, self.skeleton))

    def pin_memory(self) -> PackedBatch:
        """The batch in pinned host memory: what DataLoader's ``pin_memory``
        thread calls, one pinned copy of the buffer instead of one per
        tensor."""
        skeleton = _map(
            self.skeleton,
            lambda v: v.pin_memory() if isinstance(v, torch.Tensor) else v,
        )
        return PackedBatch(self.buffer.pin_memory(), skeleton)

    def unpack(self, buffer: torch.Tensor | None = None) -> Any:
        """The batch, its packed tensors as views of *buffer* (``self.buffer``
        or a copy of it on another device)."""
        buf = self.buffer if buffer is None else buffer

        def leaf(v: Any) -> Any:
            if type(v) is not _Slot:
                return v
            nbytes = v.dtype.itemsize
            for n in v.shape:
                nbytes *= n
            return buf[v.offset : v.offset + nbytes].view(v.dtype).view(v.shape)

        return _map(self.skeleton, leaf)

    def __repr__(self) -> str:
        return f"PackedBatch({self.buffer.numel()} bytes)"


def room_to_leave(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor | None:
    """An uninitialised contiguous tensor for a batch that leaves (:data:`LEAVES`),
    in memory that comes back. ``None`` if it is too small to have a block of its
    own, and as long as the main process has not shown that it can open one."""
    nbytes = dtype.itemsize
    for n in shape:
        nbytes *= n
    if nbytes < _OWN_BLOCK_BYTES:
        return None
    room: torch.Tensor | None = _native.shared_room(shape, str(dtype)[6:])
    return room


def shared_empty(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """An uninitialised contiguous tensor in shared memory.

    Pickled to another process (a DataLoader worker's batch) it is sent as
    it is; a tensor in private memory is first copied into shared memory.
    """
    numel = 1
    for n in shape:
        numel *= n
    nbytes = numel * dtype.itemsize
    storage = torch.UntypedStorage._new_shared(nbytes)  # type: ignore[no-untyped-call]
    flat = torch.empty(0, dtype=dtype).set_(storage, 0, (numel,), (1,))
    return flat.view(shape)


def pack_batch(batch: Any) -> Any:
    """*batch* as a :class:`PackedBatch` when it holds two or more small
    tensors, else *batch* itself."""
    found: list[tuple[torch.Tensor, int]] = []
    total = 0

    def leaf(v: Any) -> Any:
        nonlocal total
        if not _packable(v):
            return v
        offset = -(-total // _ALIGN) * _ALIGN
        total = offset + v.nbytes
        found.append((v, offset))
        return _Slot(offset, v.dtype, v.shape)

    skeleton = _map(batch, leaf)
    if len(found) < 2:
        return batch
    # Straight into shared memory, as default_collate allocates in a worker:
    # pickling a storage that is already shared copies nothing.
    buffer: torch.Tensor | None = None
    if LEAVES.get():
        buffer = _native.shared_room((total,), "uint8")
    if buffer is None:
        buffer = shared_empty((total,), torch.uint8)
    for tensor, offset in found:
        if tensor.dtype in _RAW_COPY:
            raw = torch.empty(0, dtype=torch.uint8).set_(
                tensor.untyped_storage(),
                tensor.storage_offset() * tensor.element_size(),
                (tensor.nbytes,),
                (1,),
            )
            buffer[offset : offset + tensor.nbytes].copy_(raw)
            continue
        dest = buffer[offset : offset + tensor.nbytes].view(tensor.dtype)
        dest.view(tensor.shape).copy_(tensor)
    return PackedBatch(buffer, skeleton)


class PackingCollate:
    """A ``collate_fn`` whose batches leave a DataLoader worker packed.

    In the main process (``num_workers=0``, or a direct call) it is the
    wrapped collate.
    """

    def __init__(self, collate_fn: Callable[[Any], Any]) -> None:
        self.collate_fn = collate_fn

    def __call__(self, batch: Any) -> Any:
        if torch.utils.data.get_worker_info() is None:
            return self.collate_fn(batch)
        if not fetches_for_queue(sys._getframe(1)):
            return pack_batch(self.collate_fn(batch))
        token = LEAVES.set(True)
        try:
            packed = pack_batch(self.collate_fn(batch))
        finally:
            LEAVES.reset(token)
        if type(packed) is PackedBatch:
            return _native.leaving((packed.buffer, packed.skeleton), PackedBatch)
        return _native.leaving(packed)

    def __repr__(self) -> str:
        return f"PackingCollate({self.collate_fn!r})"
