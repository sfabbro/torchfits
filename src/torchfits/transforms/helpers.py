from __future__ import annotations

import itertools
import math
import threading
import weakref
from collections.abc import Iterator
from typing import Any, Callable, Sequence, Tuple

import torch
from torchfits import _native
from torch.autograd import forward_ad


class _ThreadedAttr:
    """Data descriptor routing ``self._x = v`` to per-(instance, thread) storage.

    Transforms cache their ``inverse()`` statistics in ``_last_*`` attributes
    during ``forward()``. Plain instance attributes make one instance unsafe
    under concurrent callers: the statistics a thread's ``inverse()`` needs get
    clobbered by another thread's ``forward()``, silently restoring the wrong
    values. This descriptor keeps the attribute contract (reads and writes look
    identical; the calling thread sees its own latest ``forward()``) while the
    instance ``__dict__`` is never mutated and no state is shared across
    threads.

    Only for call-time caches: a value written in ``__init__`` would be visible
    only on the constructing thread, so constructor-derived constants must stay
    plain instance attributes. The cache is intentionally not pickled — an
    unpickled instance behaves like a fresh one (``inverse()`` raises until the
    next ``forward()``). Assigning ``None`` clears the slot.
    """

    def __init__(self) -> None:
        self._local = threading.local()

    def _table(self) -> "weakref.WeakKeyDictionary[Any, Any]":
        table = getattr(self._local, "table", None)
        if table is None:
            table = weakref.WeakKeyDictionary()
            self._local.table = table
        return table

    def __get__(self, obj: Any, objtype: Any = None) -> Any:
        if obj is None:
            return self
        return self._table().get(obj)

    def __set__(self, obj: Any, value: Any) -> None:
        if value is None:
            self._table().pop(obj, None)
        else:
            self._table()[obj] = value


#: Early exits that read a value back from a tensor (convergence of an
#: iterative clip) are taken only for CPU tensors, where the read costs
#: nothing; on CUDA/MPS they would stall the device queue, so the loops run
#: their fixed number of passes instead (same result: a converged group no
#: longer changes). Tests switch this off to run the accelerator code path on
#: CPU under host-sync detection.
_ALLOW_HOST_SYNC = True


def _can_sync(t: torch.Tensor) -> bool:
    """True when reading a value of *t* back to Python is free (CPU, eager)."""
    return (
        _ALLOW_HOST_SYNC
        and t.device.type == "cpu"
        and not torch.compiler.is_compiling()
    )


def _is_plain(*values: Any) -> bool:
    """Whether these are tensors in the memory of the CPU, and nobody follows
    what happens to them: no gradients, no compiler and no ``torch.func``."""
    tensors = [v for v in values if v is not None]
    return (
        all(type(t) is torch.Tensor and _can_sync(t) for t in tensors)
        and not any(t.requires_grad for t in tensors)
        and forward_ad._current_level < 0
        and not torch._C._are_functorch_transforms_active()
    )


#: So many pixels go through all steps of a formula before the next ones do.
#: They fit into the caches of a processor, and each step still has enough of
#: them for several threads.
_PART = 1 << 18


def _parts(shape: Sequence[int]) -> Iterator[tuple[slice, ...]]:
    """Slices that cut an image of this shape into parts of about ``_PART``
    pixels, or of one row if that has more."""
    axis, size = len(shape), 1
    while axis > 0 and size * shape[axis - 1] <= _PART:
        axis -= 1
        size *= shape[axis]
    axis = max(axis - 1, 0)
    step = max(1, _PART // max(1, math.prod(shape[axis + 1 :])))
    before = (range(n) for n in shape[:axis])
    for lead in itertools.product(*before):
        for start in range(0, shape[axis], step):
            yield (*(slice(i, i + 1) for i in lead), slice(start, start + step))


def _cut(value: Any, part: tuple[slice, ...], ndim: int) -> Any:
    """This part of an image out of what is broadcast to it."""
    if not isinstance(value, torch.Tensor):
        return value
    skipped = ndim - value.ndim
    wanted = part[skipped:]
    return value[
        tuple(s if n > 1 else slice(None) for s, n in zip(wanted, value.shape))
    ]


def _goes_in_parts(flux: torch.Tensor, *others: Any) -> bool:
    """Whether :func:`_by_pixel` cuts this image into parts."""
    if flux.numel() <= _PART:
        return False
    tensors = [v for v in (flux, *others) if isinstance(v, torch.Tensor)]
    return _is_plain(*tensors) and (
        _broadcast_shape(*(t.shape for t in tensors)) == flux.shape
    )


def _room(like: torch.Tensor, shape: Sequence[int], dtype: torch.dtype) -> torch.Tensor:
    """A new tensor whose numbers can be anything, in the order of the axes that
    *like* has in memory, if they have the same shape."""
    if like.shape == shape and not like.is_contiguous():
        return torch.empty_like(like, dtype=dtype)
    # The system takes longer to give new memory than most formulas take.
    room = _native.room(shape, str(dtype).removeprefix("torch."))
    return torch.empty(shape, dtype=dtype) if room is None else room


def _by_pixel(
    f: Callable[..., torch.Tensor], flux: torch.Tensor, *others: Any
) -> torch.Tensor:
    """``f(flux, *others)``, where each pixel of the answer only depends on the
    same pixel of these tensors. It may be several numbers, on a last axis.

    On the CPU, a large image goes through *f* in parts, so that the steps of a
    formula find their numbers in the caches. The answer is the same.
    """
    if not _goes_in_parts(flux, *others):
        return f(flux, *others)
    out: torch.Tensor | None = None
    for part in _parts(flux.shape):
        done = f(flux[part], *(_cut(v, part, flux.ndim) for v in others))
        if out is None:
            shape = (*flux.shape, *done.shape[flux.ndim :])
            out = _room(flux, shape, done.dtype)
        out[part] = done
    assert out is not None
    return out


_SIGNED = {
    torch.uint16: torch.int16,
    torch.uint32: torch.int32,
    torch.uint64: torch.int64,
}


def _same_bits(t: torch.Tensor) -> torch.Tensor:
    """*t*, or its memory as signed integers, for operations that only move values:
    PyTorch 2.12 has no ``where`` and ``gather`` for unsigned ones."""
    signed = _SIGNED.get(t.dtype)
    return t if signed is None else t.view(signed)


def _where(keep: torch.Tensor, x: torch.Tensor, fill: torch.Tensor) -> torch.Tensor:
    """``torch.where(keep, x, fill)``, which takes ten times as long on the CPU."""
    if _is_plain(keep, x, fill) and keep.shape == x.shape:
        like_x = fill.reshape((1,) * x.ndim) if fill.ndim == 0 else fill
        out = _native.kept_or(x, keep, like_x)
        if out is not None:
            return out  # type: ignore[no-any-return]
    if x.dtype in _SIGNED and fill.dtype == x.dtype:
        return torch.where(keep, _same_bits(x), _same_bits(fill)).view(x.dtype)
    return torch.where(keep, x, fill)


def _all_finite(x: torch.Tensor) -> bool:
    """Whether a quick look says so. It does not if it could be otherwise."""
    # A NaN or an infinity is still there in the sum.
    return _is_plain(x) and math.isfinite(x.sum())


def _normalize_dims(ndim: int, dim: Tuple[int, ...]) -> Tuple[int, ...]:
    """Convert negative dims to positive and return sorted unique dims.

    Raises ValueError for dims outside ``[-ndim, ndim)``: an unchecked
    too-negative dim wraps forward (``-ndim - 1`` reduces the *last* axis
    instead of failing) and an unchecked too-large dim dies deep inside a
    torch kernel with an unrelated error.
    """
    out: set[int] = set()
    for d in dim:
        norm = d if d >= 0 else ndim + d
        if not 0 <= norm < ndim:
            raise ValueError(
                f"dim {d} out of range for {ndim}-D input (valid: {-ndim}..{ndim - 1})"
            )
        out.add(norm)
    return tuple(sorted(out))


def _stats_upcast(x: torch.Tensor) -> torch.Tensor:
    """Promote the input to the dtype stats reductions compute in.

    Complex dtypes are rejected: ordering-based statistics are undefined on
    them and silently dropping the imaginary part is data loss. float16 and
    bfloat16 promote to float32 (``torch.quantile`` rejects them and f16
    thresholds underflow the eps floors used across the normalizers).
    Integers promote like astropy: FITS subsets of BZERO-scaled data come
    back as UInt16, and torch ships no reduction kernels for the
    uint16/32/64 line; other integer dtypes reduce but produce integer stats
    that break downstream arithmetic (min/max sentinels, division). Float32
    is the stats dtype; int64 keeps precision as float64.
    """
    if x.dtype.is_complex:
        raise TypeError(
            f"stats transforms do not support complex dtypes (got {x.dtype}); "
            "reduce to a real component first"
        )
    if x.dtype in (torch.float16, torch.bfloat16):
        return x.float()
    if x.dtype.is_floating_point:
        return x
    return x.float() if x.dtype != torch.int64 else x.double()


def _as_float(x: torch.Tensor) -> torch.Tensor:
    """Integers as ``float32``, ``int64`` as ``float64``; anything else unchanged."""
    if x.dtype.is_floating_point or x.dtype.is_complex:
        return x
    is_wide = x.dtype == torch.int64 and x.device.type != "mps"
    return x.to(torch.float64 if is_wide else torch.float32)


def _half_up(x: torch.Tensor) -> torch.Tensor:
    """float16/bfloat16 -> float32 for the arithmetic (returned in the input
    dtype by ``PayloadView.replace``); anything else unchanged."""
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def _mask_fill(x: torch.Tensor, mode: str) -> torch.Tensor:
    """Dtype-safe fill for masked positions in stats reductions."""
    if x.dtype.is_floating_point:
        value = {"amin": float("inf"), "amax": float("-inf"), "nan": float("nan")}[mode]
        return torch.full((), value, dtype=x.dtype, device=x.device)
    if mode == "nan":
        raise ValueError("NaN sentinel requires a floating dtype; upcast first")
    info = torch.iinfo(x.dtype)
    return torch.full(
        (), info.max if mode == "amin" else info.min, dtype=x.dtype, device=x.device
    )


def _finite(
    x: torch.Tensor, mask: torch.Tensor | None = None, *, above: float | None = None
) -> torch.Tensor:
    """Where *x* is finite, greater than *above*, and *mask* does not say
    otherwise."""
    if _is_plain(x, mask) and (mask is None or mask.shape == x.shape):
        keep = None if mask is None else mask.to(torch.bool).contiguous()
        found: torch.Tensor | None = _native.valid(x.contiguous(), above, keep=keep)
        if found is not None:
            return found
    if not (x.dtype.is_floating_point or x.dtype.is_complex):
        good = torch.ones_like(x, dtype=torch.bool)
    else:
        # ``torch.isfinite`` in two elementwise passes instead of four: this
        # is False for NaN and for +-inf, True otherwise.
        good = x.abs() < float("inf")
    if above is not None:
        good = good & (x > above)
    return good if mask is None else good & mask.to(torch.bool)


def _get_valid_mask(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Combine an optional explicit mask with an implicit non-finite mask.

    Returns a boolean tensor where ``True`` indicates a valid (finite,
    non-masked) element. NaN *and* ±inf are invalid: an infinite pixel is
    not a measurement of the background, and letting one count as valid
    poisons mean/std into wiping the frame (and matches the ``isfinite``
    convention already used by the weighted stats and IRAF zscale paths).
    """
    return _finite(x, mask)


def _flatten_dims(x: torch.Tensor, dims: Tuple[int, ...]) -> torch.Tensor:
    """Collapse *dims* (sorted, positive) into a single trailing dim."""
    ndim = x.ndim
    keep = [d for d in range(ndim) if d not in dims]
    x_moved = x.permute(*keep, *dims)
    folded = 1
    for d in dims:
        folded *= x.shape[d]
    return x_moved.reshape(*x_moved.shape[: len(keep)], folded)


def _unflatten_result(
    reduced: torch.Tensor, shape: tuple[int, ...], dims: tuple[int, ...]
) -> torch.Tensor:
    """Reshape a reduced tensor back to *shape* with *dims* set to 1."""
    shape_out = list(shape)
    for d in dims:
        shape_out[d] = 1
    return reduced.reshape(shape_out)


def _reduce_keepdim(
    x: torch.Tensor,
    dim: Tuple[int, ...],
    func: Callable[[torch.Tensor, int, bool], torch.Tensor],
    *,
    empty_fill: float = float("nan"),
) -> torch.Tensor:
    """Reduce *x* over *dim* using *func* (single-dim reducer), keepdim.

    An empty reduction (zero-size tensor or empty reduced dims) yields
    *empty_fill* with the reduced shape instead of a torch kernel error —
    NaN matches the all-masked group result for medians/quantiles; the
    min/max helpers pass their ±inf sentinels instead.
    """
    ndim = x.ndim
    dims = _normalize_dims(ndim, dim)
    shape_out = list(x.shape)
    for d in dims:
        shape_out[d] = 1
    if x.numel() == 0:
        return torch.full(shape_out, empty_fill, dtype=x.dtype, device=x.device)
    if len(dims) == 1:
        return func(x, dims[0], True)
    x_flat = _flatten_dims(x, dims)
    result = func(x_flat, -1, True)
    # Reshape back to original ndim with reduced dims set to 1
    return result.reshape(shape_out)


# ---------------------------------------------------------------------------
# Robust statistics: one flattening, optional seeded subsample, nanquantile
# ---------------------------------------------------------------------------

#: Groups with more elements than this are summarised from a fixed, seeded
#: subsample of this many elements when a robust statistic runs with
#: ``exact=False`` (the default of the robust transforms and helpers).
#: Smaller groups -- every cutout up to 362 x 362 -- are always exact.
FAST_STATS_SAMPLES: int = 1 << 17

_SAMPLE_SEED = 0x7F175  # fixed: the subsample is the same on every call
_SAMPLE_CACHE: dict[tuple[int, int, str], torch.Tensor] = {}


_CONST_CACHE: dict[tuple[Any, ...], torch.Tensor] = {}


def _const_tensor(
    values: tuple[float, ...], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """A small constant tensor, built once per device.

    ``torch.tensor(list, device=cuda)`` copies from pageable host memory,
    which waits for the device queue; constants are therefore cached.
    """
    key = (values, dtype, str(device))
    out = _CONST_CACHE.get(key)
    if out is None:
        if len(_CONST_CACHE) >= 256:
            _CONST_CACHE.clear()
        out = torch.tensor(values, dtype=dtype).to(device)
        _CONST_CACHE[key] = out
    return out


def _max_samples(exact: bool) -> int | None:
    return None if exact else FAST_STATS_SAMPLES


def _sample_index(n: int, m: int, device: torch.device) -> torch.Tensor:
    """``m`` sorted, distinct indices into ``range(n)`` (``n > m``).

    Jittered stratified sampling: ``range(n)`` is cut into ``m`` near-equal
    strata and one position is drawn uniformly inside each, from a generator
    with a fixed seed. Every region of the frame is represented (no clumps,
    lower variance than i.i.d. draws) and, unlike a fixed stride, the sample
    cannot alias with row length or a periodic pattern such as bad columns.
    The indices depend only on ``(n, m)``, so results are deterministic and
    identical on every device; they are built once on the host and cached
    per device, so the hot path never touches the host.
    """
    key = (int(n), int(m), str(device))
    idx = _SAMPLE_CACHE.get(key)
    if idx is None:
        gen = torch.Generator().manual_seed(_SAMPLE_SEED)
        j = torch.arange(m + 1, dtype=torch.int64)
        edges = torch.div(j * n, m, rounding_mode="floor")
        width = (edges[1:] - edges[:-1]).to(torch.float64)
        jitter = torch.rand(m, generator=gen, dtype=torch.float64)
        idx = edges[:-1] + (jitter * width).floor().to(torch.int64)
        idx = idx.to(device)
        if len(_SAMPLE_CACHE) >= 64:
            _SAMPLE_CACHE.clear()
        _SAMPLE_CACHE[key] = idx
    return idx


def _broadcast_shape(*shapes: Any) -> torch.Size:
    """``torch.broadcast_shapes`` (untyped upstream)."""
    return torch.broadcast_shapes(*shapes)  # type: ignore[no-untyped-call,no-any-return]


def _groups(
    x: torch.Tensor, dim: Tuple[int, ...], mask: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor | None, list[int]]:
    """*x* and *mask* with the reduced *dim* as one trailing axis, and the
    keepdim shape of a result."""
    if mask is not None:
        shape = _broadcast_shape(x.shape, mask.shape)
        x = x.expand(shape)
        mask = mask.to(torch.bool).expand(shape)
    dims = _normalize_dims(x.ndim, dim)
    shape_out = [1 if d in dims else int(s) for d, s in enumerate(x.shape)]
    mflat = None if mask is None else _flatten_dims(mask, dims)
    return _flatten_dims(x, dims), mflat, shape_out


def _of_groups(
    f: Callable[..., Any],
    x: torch.Tensor,
    dim: Tuple[int, ...],
    mask: torch.Tensor | None,
    *numbers: Any,
    most: float = math.inf,
) -> tuple[Any, list[int]] | None:
    """``f(pixels, *numbers, keep)``, a function of _native for the rows of a
    tensor, which skips non-finite pixels by itself, and the keepdim shape of
    a result. ``None`` if it is not for these pixels: they are not in the
    memory of the CPU, or a group has none or more than *most* of them.

    Tensors among the *numbers* have a number for each pixel, such as a
    weight, and go to *f* as rows, too."""
    others = [v for v in numbers if isinstance(v, torch.Tensor)]
    if not _is_plain(x, mask, *others):
        return None
    flat, keep, shape_out = _groups(x, dim, mask)
    if flat.numel() == 0 or flat.shape[-1] > most:
        return None

    def rows(value: Any) -> Any:
        if not isinstance(value, torch.Tensor):
            return value
        flat, _, _ = _groups(value.expand(x.shape), dim, mask)
        return _stats_upcast(flat).contiguous()

    keep = None if keep is None else keep.contiguous()
    found = f(_stats_upcast(flat).contiguous(), *map(rows, numbers), keep)
    return None if found is None else (found, shape_out)


def _group_values(
    x: torch.Tensor,
    dim: Tuple[int, ...],
    mask: torch.Tensor | None = None,
    *,
    max_samples: int | None = None,
) -> tuple[torch.Tensor, list[int]]:
    """Flatten the reduced *dim* of *x* into one trailing axis for statistics.

    Returns ``(values, shape_out)``: ``values`` is ``(*kept, n)`` in the
    stats dtype with every invalid element (masked or non-finite) set to NaN,
    ready for ``nanquantile``; ``shape_out`` is the keepdim result shape.

    With ``max_samples`` set and more than that many elements per group, the
    groups are subsampled at the same fixed positions
    (:func:`_sample_index`) *before* anything else is computed, so the
    upcast, the validity test and the selection all run on the sample. For
    the usual trailing reduction dims the flattening is a view and the
    call reads only the sampled elements -- unless a group's sample holds
    fewer than :func:`_sample_floor` valid elements: that group is then
    sampled from its valid elements (:func:`_valid_sample`), which reads it
    all (on CUDA/MPS every group's is built, to avoid a host read-back).
    """
    flat, mflat, shape_out = _groups(x, dim, mask)
    n = int(flat.shape[-1])
    if max_samples is None or n <= max_samples:
        return _valid_or_nan(flat, mflat), shape_out
    idx = _sample_index(n, max_samples, flat.device)
    floor = _sample_floor(max_samples)
    found = None
    if _is_plain(flat, mflat) and all(
        t is None or t.is_contiguous() for t in (flat, mflat)
    ):
        found = _native.picked(flat, idx, mflat)
    # The fixed positions ignore validity: a mostly masked frame can have
    # few or no valid pixels among them (all-NaN statistics where exact=True
    # is finite). Such a group is summarised from its valid pixels instead.
    if found is not None:
        values, counts = found
        rows = torch.tensor([row for row, count in enumerate(counts) if count < floor])
    else:
        values = _valid_or_nan(
            flat.index_select(-1, idx),
            None if mflat is None else mflat.index_select(-1, idx),
        )
        sparse = (~torch.isnan(values)).sum(dim=-1, keepdim=True) < floor
        if not _can_sync(values):
            # Accelerators: no host read-back, so every group's valid-pixel
            # sample is built and the sparse groups take it.
            return torch.where(
                sparse, _valid_sample(flat, mflat, max_samples), values
            ), shape_out
        rows = sparse.reshape(-1).nonzero().squeeze(1)
    if rows.numel() == 0:
        return values, shape_out
    lead = values.shape[:-1]
    values = values.reshape(-1, max_samples).clone()
    values[rows] = _valid_sample(
        flat.reshape(-1, n).index_select(0, rows),
        None if mflat is None else mflat.reshape(-1, n).index_select(0, rows),
        max_samples,
    )
    return values.reshape(*lead, max_samples), shape_out


def _sample_floor(max_samples: int) -> int:
    """Fewest valid pixels a fixed-position sample must hold: 1/128 of it
    (1,024 of the default 131,072); fewer and the group's own valid pixels
    are sampled instead (:func:`_valid_sample`)."""
    return max(1, max_samples // 128)


def _valid_or_nan(flat: torch.Tensor, mflat: torch.Tensor | None) -> torch.Tensor:
    """*flat* in the stats dtype with masked and non-finite elements NaN."""
    flat = _stats_upcast(flat)
    valid = _finite(flat)
    if mflat is not None:
        valid = valid & mflat
    return torch.where(valid, flat, _mask_fill(flat, "nan"))


_JITTER_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def _valid_sample(
    flat: torch.Tensor, mflat: torch.Tensor | None, m: int
) -> torch.Tensor:
    """``(*kept, m)`` values drawn from the *valid* elements of each group.

    A group with at most ``m`` valid elements gets all of them (the rest of
    the row is NaN), so its statistics are exact; a larger one gets one
    element from each of ``m`` equal runs of its valid elements, in order,
    at the same seeded jitter as :func:`_sample_index`. Fixed shapes and no
    host read-back: the ``k``-th valid element is located by a search of the
    running count of valid elements.
    """
    n = int(flat.shape[-1])
    device = flat.device
    valid = _finite(flat)
    if mflat is not None:
        valid = valid & mflat
    count_dtype = torch.int32 if n < 2**31 else torch.int64
    running = valid.cumsum(dim=-1, dtype=count_dtype)
    n_valid = running[..., -1:].to(torch.int64)
    key = (m, str(device))
    jitter = _JITTER_CACHE.get(key)
    if jitter is None:
        # Fixed-point (24-bit) so the offsets are integer arithmetic: the
        # same on every device, MPS (no float64) included.
        gen = torch.Generator().manual_seed(_SAMPLE_SEED)
        draws = torch.rand(m, generator=gen, dtype=torch.float64)
        jitter = (draws * (1 << 24)).floor().to(torch.int64).to(device)
        if len(_JITTER_CACHE) >= 16:
            _JITTER_CACHE.clear()
        _JITTER_CACHE[key] = jitter
    k = torch.arange(m, dtype=torch.int64, device=device)
    lo = torch.div(k * n_valid, m, rounding_mode="floor")
    hi = torch.div((k + 1) * n_valid, m, rounding_mode="floor")
    strided = lo + torch.bitwise_right_shift((hi - lo) * jitter, 24)
    rank = torch.where(n_valid > m, strided, k)  # 0-based rank among valid
    present = k < n_valid
    pos = torch.searchsorted(running, (rank + 1).to(count_dtype))
    pos = pos.clamp_max(n - 1)
    picked = _stats_upcast(flat.gather(-1, pos))
    return torch.where(present, picked, _mask_fill(picked, "nan"))


#: Rank indices up to this are exact in float32.
_FLOAT32_RANKS = 2**24


def _nanquantile_last(
    values: torch.Tensor, q: float | tuple[float, ...]
) -> torch.Tensor:
    """``nanquantile`` over the last dim (keepdim); NaN for empty groups.

    *q* is a float or a tuple (one leading output row per quantile:
    several quantiles of one group cost one selection, not one each).
    """
    if values.shape[-1] == 0 or values.numel() == 0:
        shape = list(values.shape)
        shape[-1] = 1
        if isinstance(q, tuple):
            shape = [len(q), *shape]
        return torch.full(shape, float("nan"), dtype=values.dtype, device=values.device)
    # Old torch refused float32 quantiles over more elements; promote only in
    # that case.
    if values.dtype == torch.float32 and values.shape[-1] > _FLOAT32_RANKS:
        values = values.to(torch.float64)
    if _is_plain(values) and values.is_contiguous():
        # The numbers that torch.nanquantile finds, without sorting all others.
        found = _native.quantile_neighbours(values, q if isinstance(q, tuple) else [q])
        if found is not None:
            out = torch.lerp(*found)
            return out if isinstance(q, tuple) else out[0]
    if isinstance(q, tuple):
        of_type = _const_tensor(q, values.dtype, values.device)
        return torch.nanquantile(values, of_type, dim=-1, keepdim=True)
    return torch.nanquantile(values, q, dim=-1, keepdim=True)


def _median(
    x: torch.Tensor,
    dim: Tuple[int, ...],
    mask: torch.Tensor | None = None,
    *,
    max_samples: int | None = None,
) -> torch.Tensor:
    """Mask-aware *interpolated* median over tuple dim.

    Uses ``torch.nanquantile(0.5)`` so even-sized groups interpolate between
    the two central samples (matching numpy/astropy) instead of
    ``torch.median``'s lower-middle element. Masked-out pixels and non-finite
    values (NaN and ±inf) are excluded; an all-masked or empty group yields
    NaN. ``max_samples`` subsamples larger groups (see :func:`_group_values`).
    """
    return _quantile(x, 0.5, dim, mask, max_samples=max_samples)


def _quantile(
    x: torch.Tensor,
    q: float | Sequence[float],
    dim: Tuple[int, ...],
    mask: torch.Tensor | None = None,
    *,
    max_samples: int | None = None,
) -> torch.Tensor:
    """Mask-aware ``torch.nanquantile`` over tuple dim.

    Masked-out pixels and non-finite values are excluded; an all-masked or
    empty group yields NaN. A sequence *q* returns the quantiles stacked on
    a new leading dim, from one selection. ``max_samples`` subsamples larger
    groups (see :func:`_group_values`).
    """
    is_one = isinstance(q, (int, float))
    wanted = (float(q),) if is_one else tuple(float(v) for v in q)  # type: ignore
    most = min(max_samples or _FLOAT32_RANKS, _FLOAT32_RANKS)
    of_cpu = _of_groups(_native.quantile_neighbours, x, dim, mask, wanted, most=most)
    if of_cpu is not None:
        neighbours, shape_out = of_cpu
        out = torch.lerp(*neighbours)
    else:
        values, shape_out = _group_values(x, dim, mask, max_samples=max_samples)
        out = _nanquantile_last(values, wanted)
    return out.reshape(shape_out if is_one else [len(wanted), *shape_out])


def _amin_amax(
    x: torch.Tensor, dim: Tuple[int, ...], mask: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact mask-aware ``(amin, amax)`` over tuple dim, one validity pass.

    All-masked and empty groups yield ``(+inf, -inf)`` (the masked-fill
    sentinels), which callers treat as "no valid pixels".
    """
    of_cpu = _of_groups(_native.extremes, x, dim, mask)
    if of_cpu is not None:
        (lo, hi), shape_out = of_cpu
        return lo.reshape(shape_out), hi.reshape(shape_out)
    x = _stats_upcast(x)
    valid = _get_valid_mask(x, mask)
    lo = _reduce_keepdim(
        torch.where(valid, x, _mask_fill(x, "amin")),
        dim,
        lambda t, d, k: torch.amin(t, dim=d, keepdim=k),
        empty_fill=float("inf"),
    )
    hi = _reduce_keepdim(
        torch.where(valid, x, _mask_fill(x, "amax")),
        dim,
        lambda t, d, k: torch.amax(t, dim=d, keepdim=k),
        empty_fill=float("-inf"),
    )
    return lo, hi


def _amin(
    x: torch.Tensor,
    dim: Tuple[int, ...],
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mask-aware torch.amin over tuple dim.

    All-masked and empty groups yield +inf (the masked-fill sentinel), which
    callers treat as "no valid pixels".
    """
    x = _stats_upcast(x)
    valid = _get_valid_mask(x, mask)
    x_clean = torch.where(valid, x, _mask_fill(x, "amin"))
    return _reduce_keepdim(
        x_clean,
        dim,
        lambda t, d, k: torch.amin(t, dim=d, keepdim=k),
        empty_fill=float("inf"),
    )


def _amax(
    x: torch.Tensor,
    dim: Tuple[int, ...],
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mask-aware torch.amax over tuple dim.

    All-masked and empty groups yield -inf (the masked-fill sentinel), which
    callers treat as "no valid pixels".
    """
    x = _stats_upcast(x)
    valid = _get_valid_mask(x, mask)
    x_clean = torch.where(valid, x, _mask_fill(x, "amax"))
    return _reduce_keepdim(
        x_clean,
        dim,
        lambda t, d, k: torch.amax(t, dim=d, keepdim=k),
        empty_fill=float("-inf"),
    )


# ---------------------------------------------------------------------------
# Weighted (inverse-variance) statistics — opt-in
# ---------------------------------------------------------------------------


def _weight_flat(
    x_flat: torch.Tensor,
    *,
    dims: Tuple[int, ...],
    ivar: torch.Tensor | None,
) -> torch.Tensor:
    """Per-element weights on the flattened reduction plane.

    In float64 (float32 on MPS), whatever the flux dtype: an ivar of 1e39
    cast to float32 flux is inf and would be dropped as a zero weight.
    """
    if ivar is None:
        return torch.ones_like(x_flat)
    wdtype = torch.float32 if x_flat.device.type == "mps" else torch.float64
    w = _flatten_dims(_stats_upcast(ivar).to(wdtype), dims)
    w = torch.where(torch.isfinite(w), w, torch.zeros_like(w))
    return w.clamp_min(0.0)


def _weighted_quantile(
    x: torch.Tensor,
    q: float | Sequence[float],
    dim: Tuple[int, ...],
    mask: torch.Tensor | None = None,
    ivar: torch.Tensor | None = None,
) -> torch.Tensor:
    """Inverse-variance weighted quantile over tuple *dim*. A sequence *q*
    returns the quantiles stacked on a new leading dim.

    Uses the weighted inverted-CDF definition: the value at the first index
    where the cumulative weight reaches ``q * total_weight``. With uniform
    weights this returns the lower-middle element for even-sized groups —
    deliberately *not* the interpolated median used by :func:`_median`, so
    ``weighted=True`` is opt-in and documented as such.

    Non-finite (NaN/±inf), masked and non-positive-weight samples get zero
    weight; a group with zero total weight — all invalid, all zero-weight, or
    empty — yields NaN.
    """
    is_one = isinstance(q, (int, float))
    wanted = [float(q)] if is_one else [float(v) for v in q]  # type: ignore
    of_cpu = _of_groups(_native.weighted_quantiles, x, dim, mask, ivar, wanted)
    if of_cpu is not None:
        found, shape_out = of_cpu
        return found.reshape(shape_out if is_one else [len(wanted), *shape_out])  # type: ignore
    if not is_one:
        return torch.stack([_weighted_quantile(x, v, dim, mask, ivar) for v in wanted])
    xf = _stats_upcast(x)
    dims = _normalize_dims(xf.ndim, dim)
    flat = _flatten_dims(xf, dims)
    if flat.numel() == 0:
        return _unflatten_result(
            torch.full(
                (*flat.shape[:-1], 1), float("nan"), dtype=xf.dtype, device=xf.device
            ),
            xf.shape,
            dims,
        )
    valid = torch.isfinite(flat)
    if mask is not None:
        valid = valid & _flatten_dims(mask.to(torch.bool).expand_as(xf), dims)
    w = _weight_flat(flat, dims=dims, ivar=None if ivar is None else ivar.expand_as(xf))
    w = torch.where(valid, w, torch.zeros_like(w))
    values = torch.where(valid, flat, torch.full_like(flat, float("nan")))

    sorted_values, order = torch.sort(values, dim=-1)  # NaNs sort last
    sorted_w = torch.gather(w, -1, order)
    cumulative = torch.cumsum(sorted_w, dim=-1)
    total = cumulative[..., -1:]
    target = wanted[0] * total
    reached = cumulative >= target
    # argmax returns the first True; all-False (empty group) falls back to 0
    # and is overwritten with NaN below.
    index = torch.argmax(reached.to(torch.int8), dim=-1, keepdim=True)
    picked = torch.gather(sorted_values, -1, index)
    empty = total <= 0
    picked = torch.where(empty, torch.full_like(picked, float("nan")), picked)
    return _unflatten_result(picked, xf.shape, dims)


def _weighted_dispersion(
    x: torch.Tensor,
    center: torch.Tensor,
    dim: Tuple[int, ...],
    mask: torch.Tensor | None = None,
    ivar: torch.Tensor | None = None,
) -> torch.Tensor:
    """Weighted RMS about *center*: ``sqrt(sum w d^2 / sum w)``.

    Zero total weight (all invalid, all zero-weight, or empty groups) yields
    NaN; a constant group yields 0.
    """
    xf = _stats_upcast(x)
    dims = _normalize_dims(xf.ndim, dim)
    if _is_plain(center):

        def deviations(
            flat: torch.Tensor, weights: torch.Tensor | None, keep: torch.Tensor | None
        ) -> Any:
            rows = center.to(flat.dtype).reshape(*flat.shape[:-1], 1).contiguous()
            return _native.weighted_deviations(flat, weights, rows, keep)

        of_cpu = _of_groups(deviations, xf, dims, mask, ivar)
        if of_cpu is not None:
            return of_cpu[0].reshape(of_cpu[1])  # type: ignore[no-any-return]
    flat = _flatten_dims(xf, dims)
    valid = torch.isfinite(flat)
    if mask is not None:
        valid = valid & _flatten_dims(mask.to(torch.bool).expand_as(xf), dims)
    w = _weight_flat(flat, dims=dims, ivar=None if ivar is None else ivar.expand_as(xf))
    w = torch.where(valid, w, torch.zeros_like(w))
    c = _flatten_dims(center.to(xf.dtype), dims)
    # The square of a missing pixel would make NaN of every gradient.
    d2 = torch.where(valid, flat - c, torch.zeros_like(flat)) ** 2
    num = _unflatten_result((w * d2).sum(dim=-1, keepdim=True), xf.shape, dims)
    den = _unflatten_result(w.sum(dim=-1, keepdim=True), xf.shape, dims)
    var = torch.where(
        den > 0,
        num / den.clamp_min(torch.finfo(den.dtype).tiny),
        torch.full_like(num, float("nan")),
    )
    return torch.sqrt(torch.clamp_min(var, 0.0)).to(xf.dtype)


# ---------------------------------------------------------------------------
# Numerically stable primitives
# ---------------------------------------------------------------------------


def _upcast_for_precision(x: torch.Tensor, *, precision: str = "auto") -> torch.Tensor:
    """Upcast for numerical stability.

    ``precision="auto"`` (default): float32 stays float32 (sufficient for
    visualization stretches); float16/bfloat16 → float32; float64 unchanged.
    ``precision="float64"`` always upcasts non-float64 inputs to float64.
    Complex dtypes are rejected (silently dropping the imaginary part is
    data loss).
    """
    if x.dtype.is_complex:
        raise TypeError(
            f"stretch primitives do not support complex dtypes (got {x.dtype}); "
            "reduce to a real component first"
        )
    if precision not in ("auto", "float64"):
        raise ValueError("precision must be 'auto' or 'float64'")
    if x.dtype == torch.float64:
        return x
    if precision == "float64":
        return x.float() if x.device.type == "mps" else x.double()
    if x.dtype in (torch.float16, torch.bfloat16):
        return x.float()
    if x.dtype == torch.float32:
        return x
    return x.float()


def _for_gradients(x: torch.Tensor, *others: Any) -> torch.Tensor:
    """*x* with 0 for a missing pixel if there are gradients to come, of *x* or of
    the *others* that it meets. The answer is blanked there, and still it would give
    NaN to the gradient of that pixel, and of every tensor that all pixels share."""
    tensors = [t for t in (x, *others) if isinstance(t, torch.Tensor)]
    if not (torch.is_grad_enabled() and any(t.requires_grad for t in tensors)):
        return x
    return torch.where(torch.isfinite(x), x, torch.zeros_like(x))


def _stretch_dtype(x: torch.Tensor) -> torch.dtype:
    """Dtype a stretch should *return* for an input of dtype *x*.

    Float inputs keep their dtype; integer inputs promote to float (returning
    an integer would silently truncate the stretch to 0/1/2).
    """
    return x.dtype if x.dtype.is_floating_point else torch.float32


def safe_arcsinh(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Compute ``arcsinh(scale * x)`` with precision-aware upcasting.

    float16/bfloat16 inputs are computed in float32; float32 stays float32
    (``precision="float64"`` forces float64). Integer inputs return float32.
    Matches the LSST/SDSS asinh convention across large dynamic ranges
    without hidden dtype changes.
    """
    if _is_plain(x):
        out: torch.Tensor | None = _native.stretched(x.contiguous(), "arcsinh", scale)
        # (Infinity becomes NaN there, and stays infinity here.)
        if out is not None and _all_finite(out):
            return out
    dtype = _stretch_dtype(x)
    return _by_pixel(
        lambda part: torch.arcsinh(_upcast_for_precision(part) * scale).to(dtype), x
    )


def safe_log(x: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    """Compute ``log(x)`` with a floor at *eps* to avoid -inf.

    Upcasts per :func:`_upcast_for_precision` (see ``precision=`` there).
    Integer inputs return float32.
    """
    dtype = _stretch_dtype(x)
    if x.dtype == dtype and dtype.itemsize >= 4 and _is_plain(x):
        # In place, and in parts that fit into the caches.
        out = _room(x, x.shape, dtype)
        for part in _parts(x.shape):
            torch.clamp_min(x[part], eps, out=out[part]).log_()
        return out
    return torch.log(torch.clamp_min(_upcast_for_precision(x), eps)).to(dtype)


def estimate_background(
    x: torch.Tensor,
    dim: Tuple[int, ...] = (-2, -1),
    mask: torch.Tensor | None = None,
    *,
    ivar: torch.Tensor | None = None,
    weighted: bool = False,
    exact: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Robust background estimator: median and MAD-based dispersion.

    Parameters
    ----------
    mask :
        Optional boolean mask where ``True`` indicates a valid pixel.
        Masked-out pixels (and any non-finite values) are excluded from the
        median and MAD computation.
    ivar :
        Optional inverse-variance companion. Only used when ``weighted=True``.
    weighted :
        Use inverse-variance weighted statistics instead of the default
        interpolated median / MAD. Off by default so outputs stay identical
        to the unweighted path unless explicitly requested, and a **no-op when
        no ``ivar`` is supplied** (there is nothing to weight by). Note that
        the weighted median uses the inverted-CDF definition, so with uniform
        weights it returns the lower-middle element rather than the
        interpolated median — the two paths agree to within one order-statistic
        spacing, not bit-for-bit. Zero-information groups are defined: an
        empty group, a fully masked group, or a group with only non-positive /
        non-finite weights (e.g. ``ivar = inf``) yields ``(NaN, NaN)``; a
        constant group yields ``(c, 0)``. Weighted statistics are always
        exact.
    exact :
        ``False`` (default): a group with more than ``FAST_STATS_SAMPLES``
        (131072) elements is summarised from a fixed, seeded subsample of
        that many elements -- the same positions on every call and every
        device. ``True`` uses every element. Groups at or below the
        threshold are exact either way. See the accuracy notes in the
        transforms guide.

    Returns
    -------
    med : Tensor
        Per-pixel-group median (keepdim=True).
    std_approx : Tensor
        MAD × 1.4826 ≈ standard deviation of the background (unweighted), or
        the inverse-variance weighted RMS about the median (weighted).
    """
    with torch.no_grad():
        if weighted and ivar is not None:
            x = _stats_upcast(x)
            med = _weighted_quantile(x, 0.5, dim, mask=mask, ivar=ivar)
            std_approx = _weighted_dispersion(x, med, dim, mask=mask, ivar=ivar)
            return med, std_approx
        # One flattening (and, for large groups, one subsample) serves both
        # selections: the MAD is taken over the same values as the median.
        max_samples = _max_samples(exact)
        most = min(max_samples or _FLOAT32_RANKS, _FLOAT32_RANKS)
        both = _native.median_and_deviation
        of_cpu = _of_groups(both, x, dim, mask, most=most)
        if of_cpu is not None:
            (med, std_approx), shape_out = of_cpu
            return med.reshape(shape_out), std_approx.reshape(shape_out)
        values, shape_out = _group_values(x, dim, mask, max_samples=max_samples)
        if _is_plain(values) and 0 < values.shape[-1] <= most:
            found = both(values)
            if found is not None:
                med, std_approx = found
                return med.reshape(shape_out), std_approx.reshape(shape_out)
        med = _nanquantile_last(values, 0.5)
        mad = _nanquantile_last((values - med.to(values.dtype)).abs_(), 0.5)
        std_approx = mad.mul_(1.4826)
    return med.reshape(shape_out), std_approx.reshape(shape_out)


# ---------------------------------------------------------------------------
# IRAF zscale (faithful port of astropy.visualization.ZScaleInterval)
# ---------------------------------------------------------------------------


def _dilate_or(mask: torch.Tensor, width: torch.Tensor) -> torch.Tensor:
    """Row-wise boolean dilation matching ``np.convolve(mask, ones(w), "same")``.

    *width* holds one kernel width per row (``(G,)``). numpy's ``same`` mode
    takes the central window, which is left-biased for even widths;
    replicated here so the port matches astropy exactly. Entries of *mask*
    beyond a row's valid length must be ``False``.
    """
    n = mask.shape[-1]
    w = width.to(torch.long).clamp_min(1).unsqueeze(-1)
    off0 = -w + 1 + torch.div(w - 1, 2, rounding_mode="floor")
    idx = torch.arange(n, device=mask.device).unsqueeze(0)
    start = (idx + off0).clamp(0, n)
    stop = (idx + off0 + w).clamp(0, n)
    cs = torch.cumsum(mask.to(torch.long), dim=-1)
    cs = torch.cat([torch.zeros_like(cs[..., :1]), cs], dim=-1)
    return (cs.gather(-1, stop) - cs.gather(-1, start)) > 0


def _iraf_zscale_groups(
    samples: torch.Tensor,
    counts: torch.Tensor,
    *,
    contrast: float,
    max_reject: float,
    min_npixels: int,
    krej: float,
    max_iterations: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """IRAF zscale limits for a batch of pre-sorted sample rows.

    ``samples`` is ``(G, width)`` ascending with invalid entries (NaN) last;
    ``counts`` is the number of valid entries per row. Each row is fitted as
    if it held only its ``counts`` valid samples (astropy drops non-finite
    values before sampling), so ``npix``, the dilation width and the centre
    pixel are all per row.

    The fit runs in float64 (astropy's dtype) and the limits are cast back to
    the input dtype, so results match ``ZScaleInterval`` to float32 rounding.
    MPS has no float64, so the fit stays in float32 there.
    """
    out_dtype = samples.dtype
    fit_dtype = torch.float32 if samples.device.type == "mps" else torch.float64
    samples = samples.to(fit_dtype)
    groups, width = samples.shape
    dtype = samples.dtype
    device = samples.device
    x = torch.arange(width, dtype=dtype, device=device).expand(groups, width)

    valid = torch.isfinite(samples)
    # Invalid slots must not reach any weighted sum: 0 * NaN is NaN.
    samples_z = torch.where(valid, samples, torch.zeros_like(samples))
    npix = counts.to(torch.long)
    npix_f = npix.to(dtype)
    badpix = ~valid
    ngood = valid.sum(dim=-1)
    last_ngood = ngood + 1
    minpix = torch.maximum(
        torch.full_like(ngood, int(min_npixels)),
        (npix_f * float(max_reject)).floor().to(ngood.dtype),
    )
    ngrow = (npix_f * 0.01).floor().to(torch.long).clamp_min(1)

    slope_final = torch.zeros(groups, dtype=dtype, device=device)
    # A fixed number of passes, no early exit: a row whose fit has converged
    # (``cont`` False) is left untouched by every later pass, so the result
    # is the same as stopping when all rows converge -- without reading
    # ``cont`` back to the host on every pass.
    for _ in range(int(max_iterations)):
        cont = (ngood < last_ngood) & (ngood >= minpix)
        good = (~badpix).to(dtype)
        w = good * cont.to(dtype).unsqueeze(-1)
        sw = w.sum(dim=-1)
        swx = (w * x).sum(dim=-1)
        swy = (w * samples_z).sum(dim=-1)
        swxx = (w * x * x).sum(dim=-1)
        swxy = (w * x * samples_z).sum(dim=-1)
        denom = sw * swxx - swx * swx
        slope = torch.where(
            denom != 0,
            (sw * swxy - swx * swy)
            / torch.where(denom == 0, torch.ones_like(denom), denom),
            torch.zeros_like(denom),
        )
        intercept = torch.where(
            sw > 0,
            (swy - slope * swx) / torch.where(sw == 0, torch.ones_like(sw), sw),
            torch.zeros_like(sw),
        )
        fitted = slope.unsqueeze(-1) * x + intercept.unsqueeze(-1)
        flat = torch.where(valid, samples_z - fitted, torch.zeros_like(samples_z))
        # k-sigma threshold from the surviving residuals (population std).
        sg = good.sum(dim=-1)
        sg_safe = torch.where(sg == 0, torch.ones_like(sg), sg)
        mean_g = (flat * good).sum(dim=-1) / sg_safe
        var_g = (((flat - mean_g.unsqueeze(-1)) ** 2) * good).sum(dim=-1) / sg_safe
        threshold = float(krej) * torch.sqrt(torch.clamp_min(var_g, 0.0))
        newly_bad = (flat < -threshold.unsqueeze(-1)) | (flat > threshold.unsqueeze(-1))
        rejected = (badpix | newly_bad) & valid
        # Dilate only real rejections, within each row's valid length.
        grown = _dilate_or(rejected, ngrow) | ~valid
        badpix = torch.where(cont.unsqueeze(-1), grown, badpix)
        slope_final = torch.where(cont, slope, slope_final)
        last_ngood = torch.where(cont, ngood, last_ngood)
        ngood = torch.where(cont, (~badpix).sum(dim=-1), ngood)

    # Anchor limits: min/max of valid samples, tightened by the fitted slope.
    lo_idx = torch.div(npix - 1, 2, rounding_mode="floor").clamp_min(0)
    hi_idx = torch.div(npix, 2, rounding_mode="floor").clamp_max(width - 1)
    last_idx = (npix - 1).clamp_min(0)
    vmin = samples[:, 0]
    vmax = samples.gather(1, last_idx.unsqueeze(1)).squeeze(1)
    # Interpolated median (np.median) of each row's valid samples.
    median = 0.5 * (
        samples.gather(1, lo_idx.unsqueeze(1)).squeeze(1)
        + samples.gather(1, hi_idx.unsqueeze(1)).squeeze(1)
    )

    can_adjust = ngood >= minpix
    adjusted = slope_final / contrast if contrast > 0 else slope_final
    center_pixel = lo_idx.to(dtype)
    lo = median - (center_pixel - 1) * adjusted
    hi = median + (npix_f - center_pixel) * adjusted
    vmin = torch.where(can_adjust, torch.maximum(vmin, lo), vmin)
    vmax = torch.where(can_adjust, torch.minimum(vmax, hi), vmax)
    return vmin.to(out_dtype), vmax.to(out_dtype)


def zscale_limits(
    x: torch.Tensor,
    contrast: float = 0.25,
    dim: Tuple[int, ...] = (-2, -1),
    mask: torch.Tensor | None = None,
    *,
    ivar: torch.Tensor | None = None,
    weighted: bool = False,
    algorithm: str = "proxy",
    n_samples: int = 1000,
    exact: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """IRAF-style zscale auto-contrast limits.

    Parameters
    ----------
    mask :
        Optional boolean mask where ``True`` indicates a valid pixel.
        Masked-out pixels (and any NaN values) are excluded from the
        median, MAD, min, and max computations.
    ivar, weighted :
        Opt-in inverse-variance weighting. Non-positive / non-finite weights
        are treated as invalid samples.
    algorithm :
        ``"proxy"`` (default) — median ± (1.4826 × MAD) / contrast, fast and
        differentiable.
        ``"iraf"`` — the iterative line-fit IRAF zscale algorithm, matching
        ``astropy.visualization.ZScaleInterval``.
    exact :
        For ``"proxy"``: compute the median and MAD from every pixel instead
        of the seeded subsample used for groups larger than
        ``FAST_STATS_SAMPLES`` (see :func:`estimate_background`). The min/max
        clamps are always exact. ``"iraf"`` already samples ``n_samples``
        pixels exactly as astropy does and ignores this flag.

    Returns (z1, z2) clipped to [vmin, vmax] with a fallback when the image
    is constant (z1 == z2).
    """
    if algorithm not in ("proxy", "iraf"):
        raise ValueError(f"algorithm must be 'proxy' or 'iraf', got {algorithm!r}")
    if algorithm == "iraf":
        return _zscale_iraf(
            x,
            contrast=contrast,
            dim=dim,
            mask=mask,
            ivar=ivar,
            weighted=weighted,
            n_samples=n_samples,
        )
    with torch.no_grad():
        med, std = estimate_background(
            x, dim=dim, mask=mask, ivar=ivar, weighted=weighted, exact=exact
        )
        z1 = med - (std / max(contrast, 1e-5))
        z2 = med + (std / max(contrast, 1e-5))

        vmin, vmax = _amin_amax(x, dim, mask=mask)
        z1 = torch.where(std == 0, vmin, torch.maximum(z1, vmin))
        z2 = torch.where(
            std == 0, vmax, torch.minimum(z2, vmax)
        )  # Use a data-relative epsilon to avoid float32 underflow for large values.
        # 1e-6 relative guarantees >1 ULP margin even at float32 extremes.
        _eps = torch.maximum(
            torch.full((), 1e-6, device=x.device, dtype=z1.dtype), z1.abs() * 1e-6
        )
        z2 = torch.where(z1 == z2, z1 + _eps, z2)
    return z1, z2


def _screen_range(
    z1: torch.Tensor, z2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two limits that differ, also for a group without any valid pixel."""
    vmin, vmax = torch.nan_to_num(z1, nan=0.0), torch.nan_to_num(z2, nan=0.0)
    eps = torch.maximum(
        torch.full((), 1e-6, device=z1.device, dtype=z1.dtype), vmin.abs() * 1e-6
    )
    return vmin, torch.where(vmax <= vmin, vmin + eps, vmax)


def _zscale_iraf(
    x: torch.Tensor,
    *,
    contrast: float,
    dim: Tuple[int, ...],
    mask: torch.Tensor | None,
    ivar: torch.Tensor | None,
    weighted: bool,
    n_samples: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized IRAF zscale over tuple *dim* (one fit per group)."""
    with torch.no_grad():
        xf = _stats_upcast(x)
        dims = _normalize_dims(xf.ndim, dim)
        if weighted and ivar is not None:
            keep = _finite(_stats_upcast(ivar.expand_as(xf)), above=0.0)
            mask = keep if mask is None else keep & mask.to(torch.bool)
        number = float(contrast), int(n_samples)
        of_cpu = _of_groups(_native.zscale, xf, dims, mask, *number)
        if of_cpu is not None:
            (z1, z2), shape_out = of_cpu
            vmin, vmax = _screen_range(z1, z2)
            return vmin.reshape(shape_out), vmax.reshape(shape_out)
        flat = _flatten_dims(xf, dims)
        n = int(flat.shape[-1])
        groups = 1
        for size in flat.shape[:-1]:
            groups *= int(size)
        sample = flat.reshape(groups, n)
        valid = _finite(sample)
        if mask is not None:
            valid = valid & _flatten_dims(
                mask.to(torch.bool).expand_as(xf), dims
            ).reshape(groups, n)
        # astropy drops non-finite values first, then strides the remaining
        # values in their *original* order by ``n_finite / n_samples`` and
        # only then sorts (striding the sorted array would sample quantiles).
        # Do the same per group without compacting the frame: the k-th sample
        # is the valid pixel of rank ``k * stride``, found by a binary search
        # in the running count of valid pixels. Only the (<= n_samples)
        # samples are gathered and sorted, never the whole group, and every
        # shape is fixed by ``n_samples`` (no read-back of the valid counts).
        width = max(1, min(int(n_samples), n))
        n_valid = valid.sum(dim=-1, keepdim=True)
        stride = torch.div(n_valid, int(n_samples), rounding_mode="floor").clamp_min(1)
        count_dtype = torch.int32 if n < 2**31 - 1 else torch.int64
        stride = stride.to(count_dtype)
        k = torch.arange(width, device=sample.device, dtype=count_dtype)
        counts = torch.minimum(
            torch.div(n_valid + stride - 1, stride, rounding_mode="floor"),
            torch.full_like(n_valid, width),
        ).squeeze(-1)
        counts = counts.to(torch.int64)
        if n > 0:
            if _can_sync(valid) and bool(valid.all()):
                # Nothing to skip (CPU, where checking is free): the valid
                # pixel of rank r is pixel r.
                pos = (k.unsqueeze(0) * stride).clamp_max(n - 1).to(torch.int64)
            else:
                running = torch.cumsum(valid, dim=-1, dtype=count_dtype)
                wanted = k.unsqueeze(0) * stride + 1  # 1-based running count
                pos = torch.searchsorted(running, wanted).clamp_max(n - 1)
            picked = sample.gather(-1, pos)
        else:
            picked = sample.new_zeros((groups, width))
        taken = k.unsqueeze(0) < counts.unsqueeze(-1)
        picked = torch.where(taken, picked, torch.full_like(picked, float("nan")))
        sample, _ = torch.sort(picked, dim=-1)  # NaNs to the end

        z1, z2 = _iraf_zscale_groups(
            sample,
            counts,
            contrast=float(contrast),
            max_reject=0.5,
            min_npixels=5,
            krej=2.5,
            max_iterations=5,
        )
        vmin, vmax = _screen_range(z1, z2)
        return (
            _unflatten_result(vmin.unsqueeze(-1), xf.shape, dims),
            _unflatten_result(vmax.unsqueeze(-1), xf.shape, dims),
        )


__all__ = [
    "_normalize_dims",
    "_get_valid_mask",
    "_flatten_dims",
    "_unflatten_result",
    "_reduce_keepdim",
    "_median",
    "_amin",
    "_amax",
    "_quantile",
    "_weighted_quantile",
    "_weighted_dispersion",
    "_upcast_for_precision",
    "_stretch_dtype",
    "safe_arcsinh",
    "safe_log",
    "estimate_background",
    "zscale_limits",
]
