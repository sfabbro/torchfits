"""Batch collation for torchfits datasets: stacking, payloads and padding."""

from __future__ import annotations

import contextvars
import itertools
import math
import operator
import sys
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from typing import Any

import torch
from torchfits import _native
from torch.utils.data import RandomSampler, Sampler

from ._made import MadeBatch
from ._packed import (
    _SMALL_BYTES,
    LEAVES,
    fetches_for_queue,
    room_to_leave,
    shared_empty,
)

# Payload dict keys that are per-batch metadata, not per-sample tensors.
_STATE_KEY = "state"
_META_KEY = "meta"

# Set while fits_collate_fn(pin_memory=True) runs: stacked batches are
# allocated in page-locked memory.
_PIN_STACK: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "torchfits_pin_stack", default=False
)


def _pinned_empty(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    return torch.empty(shape, dtype=dtype, pin_memory=True)


def _batch_empty(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    leaves: bool | None = None,
) -> torch.Tensor | None:
    """Where a host batch tensor goes, when not ordinary memory.

    Under ``pin_memory=True``, page-locked memory: the batch is then the one
    host copy of the samples (a decoded ``blocks`` cache entry maps its
    pages, so that copy reads the page cache directly), and the DataLoader's
    own pinning and :class:`DevicePrefetcher` skip a second copy before the
    ``non_blocking`` transfer.

    In a DataLoader worker, shared memory for a large tensor, as
    ``default_collate`` allocates: a worker's batch leaves through shared
    memory, and a tensor in private memory is copied once more on its way
    (a 50 MB batch of 3-band 128 px cutouts). If nobody sees the batch before
    it *leaves* (as :data:`~torchfits.data._packed.LEAVES` says while it is
    collated), that is memory that comes back. Small tensors are packed into
    one buffer instead (:mod:`torchfits.data._packed`).
    """
    if device.type != "cpu":
        return None
    if _PIN_STACK.get():
        return _pinned_empty(shape, dtype)
    if LEAVES.get() if leaves is None else leaves:
        room = room_to_leave(shape, dtype)
        if room is not None:
            return room
    if (
        dtype.itemsize * math.prod(shape) > _SMALL_BYTES
        and torch.utils.data.get_worker_info() is not None
    ):
        return shared_empty(shape, dtype)
    return None


def room_for_batch(
    pin: bool, leaves: bool | None = None
) -> Callable[[tuple[int, ...], str], torch.Tensor | None]:
    """Where a tensor of a batch goes that is made before it is collated: into
    page-locked memory with *pin*, or else into the memory that
    :func:`_batch_empty` picks. The function gets a shape and the name of a
    dtype, and gives ``None`` for ordinary memory."""

    def room(shape: tuple[int, ...], dtype: str) -> torch.Tensor | None:
        of_type = getattr(torch, dtype)
        if pin:
            return _pinned_empty(shape, of_type)
        return _batch_empty(shape, of_type, torch.device("cpu"), leaves)

    return room


def _in_place(made: Any) -> Any:
    """A tensor of a batch that was made at once, or a dict of them, in
    page-locked memory if that is asked for. Mostly it is there already. On its
    way out of a worker, it is copied into shared memory if it has to be."""
    if isinstance(made, dict):
        return {key: _in_place(value) for key, value in made.items()}
    if not _PIN_STACK.get() or made.is_pinned():
        return made
    return _pinned_empty(tuple(made.shape), made.dtype).copy_(made)


_room_for_stack = room_for_batch(pin=False)


def _stack(values: list[torch.Tensor]) -> torch.Tensor:
    """``torch.stack``, into the memory :func:`_batch_empty` picks."""
    # Large ones go into memory that is used again, with several threads.
    stacked: torch.Tensor | None = None
    if type(values) is list:
        stacked = _native.stack_tensors(values, _room_for_stack)
    if stacked is not None:
        return stacked
    if _PIN_STACK.get() or torch.utils.data.get_worker_info() is not None:
        first = values[0]
        if all(
            v.device == first.device and v.dtype == first.dtype for v in values
        ) and all(v.shape == first.shape for v in values):
            out = _batch_empty((len(values), *first.shape), first.dtype, first.device)
            if out is not None:
                return torch.stack(values, out=out)
    return torch.stack(values)


def _payload_cls() -> Any:
    from ..transforms.state import Payload

    return Payload


def _is_payload_dict(sample: Any) -> bool:
    return isinstance(sample, Mapping) and torch.is_tensor(sample.get("flux"))


def is_zero(fill: float | bool) -> bool:
    """Whether every byte of this number is zero."""
    return fill == 0 and math.copysign(1.0, fill) > 0


def _pad_stack(
    values: list[torch.Tensor], fill: float | bool, name: str
) -> tuple[torch.Tensor, list[tuple[int, ...]] | None]:
    """Stack *values*, padding each trailing axis to the batch maximum.

    Returns the batch and, when padding happened, every sample's own shape.
    """
    first = values[0]
    shape = first.shape
    if all(v.shape == shape for v in values):
        return _stack(values), None
    ndims = {v.ndim for v in values}
    if len(ndims) != 1:
        raise ValueError(
            f"cannot pad {name!r}: samples have different ranks "
            f"{sorted({tuple(v.shape) for v in values})}"
        )
    sizes = [tuple(v.shape) for v in values]
    if type(values) is list:
        # In memory that is used again, and only the padding is filled.
        gap = None if is_zero(fill) else torch.full((1,), fill, dtype=first.dtype)
        padded: torch.Tensor | None = _native.pad_tensors(values, gap, _room_for_stack)
        if padded is not None:
            return padded, sizes
    max_shape = [max(v.shape[d] for v in values) for d in range(first.ndim)]
    batch_shape = (len(values), *max_shape)
    # The dtype torch.stack would give: the first sample's would wrap an
    # int64 sample after an int32 one.
    dtype = first.dtype
    for v in values[1:]:
        dtype = torch.promote_types(dtype, v.dtype)
    out = _batch_empty(batch_shape, dtype, first.device)
    if out is None:
        out = first.new_full(batch_shape, fill, dtype=dtype)
    else:
        out.fill_(fill)
    for i, v in enumerate(values):
        index: tuple[Any, ...] = (i, *(slice(0, s) for s in v.shape))
        out[index] = v
    return out, sizes


def _region_mask(
    sizes: list[tuple[int, ...]], max_shape: Sequence[int], device: torch.device
) -> torch.Tensor:
    if device.type == "cpu":
        marked: torch.Tensor = _native.mark_sizes(sizes, max_shape, _room_for_stack)
        return marked
    mask = torch.zeros((len(sizes), *max_shape), dtype=torch.bool, device=device)
    for i, s in enumerate(sizes):
        index: tuple[Any, ...] = (i, *(slice(0, n) for n in s))
        mask[index] = True
    return mask


def _stack_tensors(values: list[Any], name: str) -> torch.Tensor:
    try:
        return _stack(values)
    except (RuntimeError, TypeError, AttributeError) as exc:
        if not all(torch.is_tensor(v) for v in values):
            raise ValueError(
                f"Cannot collate non-tensor column {name!r}. "
                f"Drop string/VLA columns or supply a custom collate_fn."
            ) from None
        if not isinstance(exc, RuntimeError):
            raise
        shapes = sorted({tuple(v.shape) for v in values})
        raise ValueError(
            f"cannot stack {name!r}: samples have different shapes {shapes}; "
            "pass pad=True (make_loader(..., pad=True)) to pad them to the "
            "batch maximum with a validity mask, or bucket them by shape"
        ) from exc


def _same_value(values: list[Any], name: str) -> Any:
    first = values[0]
    for v in values[1:]:
        if v != first:
            raise ValueError(
                f"cannot collate {name!r}: samples disagree ({first!r} vs {v!r}); "
                "a batch carries one value"
            )
    return first


def _collate_meta(metas: list[Any], name: str) -> dict[str, Any]:
    """Per-key batch of payload ``meta`` dicts: tensors stacked, others listed."""
    out: dict[str, Any] = {}
    for key in metas[0]:
        try:
            values = [m[key] for m in metas]
        except KeyError:
            raise ValueError(f"{name}.{key} is missing from some samples") from None
        if all(torch.is_tensor(v) for v in values) and all(
            v.shape == values[0].shape for v in values
        ):
            out[key] = torch.stack(values)
        else:
            out[key] = values
    return out


def _collate_payload_fields(
    flux: list[torch.Tensor],
    ivar: list[torch.Tensor | None],
    mask: list[torch.Tensor | None],
    *,
    name: str,
    pad: bool,
    pad_value: float,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    has_ivar = [v is not None for v in ivar]
    if any(has_ivar) and not all(has_ivar):
        raise ValueError(f"{name}: 'ivar' is present in some samples only")
    has_mask = [m is not None for m in mask]
    if any(has_mask) and not all(has_mask):
        # A missing validity mask means "every pixel valid".
        mask = [
            m if m is not None else torch.ones_like(f, dtype=torch.bool)
            for f, m in zip(flux, mask)
        ]
        has_mask = [True] * len(mask)
    if not pad:
        out_flux = _stack_tensors(flux, f"{name}flux")
        out_ivar = _stack_tensors(ivar, f"{name}ivar") if all(has_ivar) else None
        out_mask = _stack_tensors(mask, f"{name}mask") if all(has_mask) else None
        return out_flux, out_ivar, out_mask
    out_flux, sizes = _pad_stack(flux, pad_value, f"{name}flux")
    out_ivar = None
    if all(has_ivar):
        out_ivar, _ = _pad_stack(ivar, 0, f"{name}ivar")  # type: ignore[arg-type]
    if all(has_mask):
        out_mask, _ = _pad_stack(
            [m.to(torch.bool) for m in mask],  # type: ignore[union-attr]
            False,
            f"{name}mask",
        )
    elif sizes is None:
        out_mask = torch.ones(out_flux.shape, dtype=torch.bool, device=out_flux.device)
    else:
        out_mask = _region_mask(sizes, out_flux.shape[1:], out_flux.device)
    return out_flux, out_ivar, out_mask


def _collate_payload_dicts(
    samples: list[Mapping[str, Any]], *, name: str, pad: bool, pad_value: float
) -> dict[str, Any]:
    flux, ivar, mask = _collate_payload_fields(
        [s["flux"] for s in samples],
        [s.get("ivar") for s in samples],
        [s.get("mask") for s in samples],
        name=name,
        pad=pad,
        pad_value=pad_value,
    )
    out: dict[str, Any] = {}
    for key in samples[0]:
        if key == "flux":
            out[key] = flux
        elif key == "ivar":
            out[key] = ivar
        elif key == "mask":
            out[key] = mask
        elif key == _STATE_KEY:
            out[key] = _same_value([s.get(key) for s in samples], f"{name}{key}")
        elif key == _META_KEY and isinstance(samples[0][key], Mapping):
            out[key] = _collate_meta([s.get(key, {}) for s in samples], f"{name}{key}")
        else:
            values = [s[key] for s in samples]
            if pad and all(torch.is_tensor(v) for v in values):
                # Companions such as a wavelength grid follow the flux layout.
                out[key], _ = _pad_stack(values, 0, f"{name}{key}")
            else:
                out[key] = _collate_column(values, f"{name}{key}", pad, pad_value)
    if mask is not None and "mask" not in out:
        out["mask"] = mask
    return out


def _collate_payloads(
    samples: list[Any], *, name: str, pad: bool, pad_value: float
) -> Any:
    payload = _payload_cls()
    flux, ivar, mask = _collate_payload_fields(
        [s.flux for s in samples],
        [s.ivar for s in samples],
        [s.mask for s in samples],
        name=name,
        pad=pad,
        pad_value=pad_value,
    )
    state = _same_value([s.state for s in samples], f"{name}state")
    meta = _collate_meta([s.meta for s in samples], f"{name}meta")
    return payload(flux=flux, ivar=ivar, mask=mask, state=state, meta=meta)


def _collate_column(values: list[Any], name: str, pad: bool, pad_value: float) -> Any:
    first = values[0]
    if isinstance(first, Mapping):
        return _collate_mapping(values, name=f"{name}.", pad=pad, pad_value=pad_value)
    if isinstance(first, _payload_cls()):
        return _collate_payloads(values, name=f"{name}.", pad=pad, pad_value=pad_value)
    return _stack_tensors(values, name)


def _collate_mapping(
    samples: list[Mapping[str, Any]], *, name: str, pad: bool, pad_value: float
) -> dict[str, Any]:
    """Stack a list of (possibly nested) ``dict`` samples per key."""
    if _is_payload_dict(samples[0]):
        return _collate_payload_dicts(samples, name=name, pad=pad, pad_value=pad_value)
    out: dict[str, Any] = {}
    for key in samples[0]:
        values = [sample[key] for sample in samples]
        col = f"{name}{key}"
        first = values[0]
        if pad and torch.is_tensor(first) and first.ndim >= 1:
            if not all(torch.is_tensor(v) for v in values):
                _stack_tensors(values, col)  # raises the non-tensor error
            # Per-row vector / variable-length columns: pad and say where.
            mask_key = f"{key}_mask"
            if mask_key in samples[0]:
                raise ValueError(
                    f"pad=True would add {name}{mask_key} but the sample already "
                    "has a column of that name"
                )
            out[key], sizes = _pad_stack(values, pad_value, col)
            out[mask_key] = (
                torch.ones(out[key].shape, dtype=torch.bool, device=out[key].device)
                if sizes is None
                else _region_mask(sizes, out[key].shape[1:], out[key].device)
            )
            continue
        out[key] = _collate_column(values, col, pad, pad_value)
    return out


def _collate_samples(samples: list[Any], *, pad: bool, pad_value: float) -> Any:
    first = samples[0]
    if isinstance(first, Mapping):
        return _collate_mapping(samples, name="", pad=pad, pad_value=pad_value)
    if torch.is_tensor(first):
        if not pad:
            return _stack_tensors(samples, "sample")
        flux, _, mask = _collate_payload_fields(
            samples,
            [None] * len(samples),
            [None] * len(samples),
            name="",
            pad=True,
            pad_value=pad_value,
        )
        return {"flux": flux, "mask": mask}
    if isinstance(first, _payload_cls()):
        return _collate_payloads(samples, name="", pad=pad, pad_value=pad_value)
    raise TypeError(f"Unsupported sample type for collation: {type(first)}")


def fits_collate_fn(
    batch: list[Any],
    *,
    pad: bool = False,
    pad_value: float = 0.0,
    pin_memory: bool = False,
) -> Any:
    """Collate a list of samples into a batch.

    - Lists of ``Tensor`` are stacked with ``torch.stack``.
    - Lists of ``dict[str, Tensor]`` are stacked per key; nested dicts (e.g.
      multi-arm spectra ``{arm: {"flux": ...}}``) are collated recursively.
    - Payload dicts (a tensor ``flux`` with optional ``ivar`` / ``mask`` /
      ``state`` / ``meta``) and :class:`~torchfits.transforms.Payload` objects
      collate to the same container: tensors stacked, one ``state`` per batch
      (samples must agree), ``meta`` per key (tensors stacked, other values
      listed). A ``mask`` present in some samples only is completed with
      "all valid".
    - ``(sample, label)`` pairs are collated into ``(batch, labels)``.
    - Ragged tensors raise ``ValueError`` unless ``pad=True``.

    With ``pad=True`` samples of different shapes (same rank) are padded at
    the end of every axis to the batch maximum, and the batch says which
    entries are real:

    - tensor samples become ``{"flux": padded, "mask": valid}``;
    - payloads always carry a boolean ``mask`` (padding is ``False``, combined
      with the samples' own masks); ``flux`` is padded with *pad_value*,
      ``ivar`` and other companion tensors with 0;
    - in a non-payload dict (table rows), every per-row vector or
      variable-length column ``name`` gets a ``name_mask`` companion.

    Use it through ``make_loader(..., pad=True)`` or
    ``functools.partial(fits_collate_fn, pad=True)``.

    With ``pin_memory=True`` (and CUDA available) same-shape tensors are
    stacked straight into page-locked memory, ready for a ``non_blocking``
    copy; :func:`make_loader` sets it when the loader pins batches in the
    main process (``num_workers=0``).
    """
    if not batch:
        return batch
    if fetches_for_queue(sys._getframe(1)):
        # In a worker, and nobody sees the batch before the main process.
        leaves = LEAVES.set(True)
        try:
            made = fits_collate_fn(
                batch, pad=pad, pad_value=pad_value, pin_memory=pin_memory
            )
        finally:
            LEAVES.reset(leaves)
        return _native.leaving(made)
    if pin_memory and torch.cuda.is_available() and not _PIN_STACK.get():
        token = _PIN_STACK.set(True)
        try:
            return fits_collate_fn(batch, pad=pad, pad_value=pad_value)
        finally:
            _PIN_STACK.reset(token)
    pad = bool(pad)
    gathered = getattr(batch, "_torchfits_collate", None)
    if gathered is not None and not pad and callable(gathered):
        # FitsTableDataset rows fetched by DataLoader in one __getitems__:
        # the columns are gathered once for the batch (None: the rows were
        # already built, and possibly changed, so collate those).
        collated = gathered()
        if collated is not None:
            return collated
    first = batch[0]
    if type(first) is MadeBatch:
        # The dataset has seen that they go nowhere else, and made them at once.
        if first.labels is None:
            return _in_place(first.payload)
        return _in_place(first.payload), _in_place(first.labels)
    if isinstance(first, tuple) and len(first) == 2:
        if not all(isinstance(s, tuple) and len(s) == 2 for s in batch):
            # A bare tensor is the image, not a pair to split by rows.
            raise ValueError(
                "batch mixes (sample, label) pairs and samples without a "
                "label; give every sample a label or none"
            )
        payloads = _collate_samples([s[0] for s in batch], pad=pad, pad_value=pad_value)
        labels = _stack_tensors([s[1] for s in batch], "label")
        return payloads, labels
    return _collate_samples(batch, pad=pad, pad_value=pad_value)


class ShuffledSampler(RandomSampler):
    """The sampler of ``DataLoader(shuffle=True)``, with the same order, which
    hands out its numbers without a step in Python for each of them."""

    def __iter__(self) -> Iterator[int]:
        n = len(self.data_source)
        if self.replacement or self.num_samples != n:
            return super().__iter__()
        generator = self.generator
        if generator is None:
            seed = int(torch.empty((), dtype=torch.int64).random_().item())
            generator = torch.Generator().manual_seed(seed)

        def last() -> Iterator[int]:
            # PyTorch draws once more at the end, and nothing is left for that.
            # The generator of a user has to be the same after every epoch.
            torch.randperm(n, generator=generator)
            return iter(())

        numbers = torch.randperm(n, generator=generator).tolist()
        return itertools.chain(numbers, _when_asked(last))


def _when_asked(make: Callable[[], Iterator[int]]) -> Iterator[int]:
    yield from make()


class ShapeBucketBatchSampler(Sampler[list[int]]):
    """Batch sampler that only puts samples with the same key in one batch.

    Use it to batch variable-shape spectra or cutouts without padding: give
    each dataset index a key (usually its shape) and every batch is drawn
    from one bucket. With ``shuffle=True`` the order within each bucket and
    the order of the batches change every epoch, reproducibly from ``seed``.

    Parameters
    ----------
    keys : sequence of hashable
        One key per dataset index (for example ``torchfits.read_shape(path)``).
    batch_size : int
        Samples per batch.
    shuffle : bool
        Shuffle within buckets and across batches each epoch (default True).
    drop_last : bool
        Drop each bucket's last incomplete batch.
    seed : int
        Base seed; epoch ``e`` uses ``seed + e``.
    rank, world_size : int
        The part of a distributed run: every ``world_size``-th batch, beginning
        with number ``rank``. All ranks get the same number of batches, for
        which some batches come twice, or are left out with ``drop_last=True``.
        They need the same ``seed``, and the same epoch.
    """

    def __init__(
        self,
        keys: Sequence[Hashable],
        batch_size: int,
        *,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise ValueError(f"batch_size must be a positive int, got {batch_size!r}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be a positive int, got {batch_size!r}")
        buckets: dict[Hashable, list[int]] = {}
        for idx, key in enumerate(keys):
            buckets.setdefault(key, []).append(idx)
        self._buckets = list(buckets.values())
        self.batch_size = batch_size
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.epoch = 0
        self.rank, self.world_size = operator.index(rank), operator.index(world_size)
        if not 0 <= self.rank < self.world_size:
            raise ValueError(
                f"rank must satisfy 0 <= rank < world_size; "
                f"got rank={rank}, world_size={world_size}"
            )

    def set_epoch(self, epoch: int) -> None:
        """Pin the epoch the next iteration shuffles for (e.g. under DDP)."""
        self.epoch = int(epoch)

    def __len__(self) -> int:
        if self.drop_last:
            batches = sum(len(b) // self.batch_size for b in self._buckets)
            return batches // self.world_size
        batches = sum(math.ceil(len(b) / self.batch_size) for b in self._buckets)
        return math.ceil(batches / self.world_size)

    def __iter__(self) -> Iterator[list[int]]:
        gen = torch.Generator().manual_seed(self.seed + self.epoch)
        self.epoch += 1
        batches: list[list[int]] = []
        for bucket in self._buckets:
            order = bucket
            if self.shuffle:
                perm = torch.randperm(len(bucket), generator=gen).tolist()
                order = [bucket[i] for i in perm]
            for start in range(0, len(order), self.batch_size):
                chunk = order[start : start + self.batch_size]
                if self.drop_last and len(chunk) < self.batch_size:
                    continue
                batches.append(chunk)
        if self.shuffle:
            perm = torch.randperm(len(batches), generator=gen).tolist()
            batches = [batches[i] for i in perm]
        if self.world_size > 1:
            # A few batches for many ranks: some of them can come more than twice.
            of_rank = range(self.rank, len(self) * self.world_size, self.world_size)
            batches = [batches[i % len(batches)] for i in of_rank]
        return iter(batches)
