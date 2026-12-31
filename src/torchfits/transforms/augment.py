"""Astronomy-aware data augmentation.

Random flips, quarter turns and the full dihedral group, random crops and
cutouts, flux-conserving block rebinning and noise injection drawn from the
inverse variance. Every augmentation:

- runs on a whole ``(B, C, H, W)`` batch at once (one random draw per sample,
  shared by its bands), on CPU, CUDA or MPS, and there with no per-sample
  Python loop and no device-to-host read-back;
- moves the payload's per-pixel companions with the flux: ``ivar`` and
  ``mask`` of a dict payload or :class:`~torchfits.transforms.Payload`, a dict
  payload's ``dq`` bitfield, and any further dict keys named in
  ``extra_keys=`` (a target image for image-to-image training);
- is seedable: pass ``generator=`` (a :class:`torch.Generator` or an ``int``
  seed) for a reproducible stream; ``None`` uses torch's global RNG on the
  data's device, which a DataLoader seeds differently in every worker.

Pixels are pixels: the geometric augmentations know nothing about the WCS
(a flip mirrors the array, it does not update a header).
"""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import Any, Callable, Sequence

import torch
from torchfits import _native

from .base import FITSTransform, _to_input_dtype
from .helpers import (
    _by_pixel,
    _finite,
    _get_valid_mask,
    _is_plain,
    _room,
    _same_bits,
    _ThreadedAttr,
    _where,
)
from .state import Payload, get_flux

__all__ = [
    "RandomFlip",
    "RandomRot90",
    "RandomDihedral",
    "RandomCrop",
    "RandomCutout",
    "Rebin",
    "IvarNoise",
]

# Dict-payload keys that are per-pixel companions of the flux.
_COMPANION_KEYS = ("ivar", "mask", "dq")


def _as_generator(generator: Any) -> torch.Generator | None:
    if generator is None or isinstance(generator, torch.Generator):
        return generator
    if isinstance(generator, bool) or not isinstance(generator, int):
        raise TypeError(
            "generator must be a torch.Generator, an int seed or None, "
            f"got {type(generator).__name__}"
        )
    g = torch.Generator()
    g.manual_seed(int(generator))
    return g


def _pair(value: int | Sequence[int], name: str) -> tuple[int, int]:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be positive integers, got {value!r}")
    if isinstance(value, int):
        pair = (value, value)
    else:
        items = tuple(value)
        if len(items) != 2:
            raise ValueError(f"{name} must be an int or a (height, width) pair")
        pair = (items[0], items[1])
    for v in pair:
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ValueError(f"{name} must be positive integers, got {value!r}")
    return pair


def _fields(x: Any, extra_keys: tuple[str, ...]) -> dict[str, torch.Tensor]:
    """The flux and every per-pixel companion *x* carries, by key."""
    fields = {"flux": get_flux(x)}
    if isinstance(x, Payload):
        if x.ivar is not None:
            fields["ivar"] = x.ivar
        if x.mask is not None:
            fields["mask"] = x.mask
    elif isinstance(x, dict):
        for key in (*_COMPANION_KEYS, *extra_keys):
            value = x.get(key)
            if torch.is_tensor(value):
                fields[key] = value
    return fields


def _rebuild(x: Any, fields: dict[str, torch.Tensor]) -> Any:
    """The container *x* was, holding the transformed *fields*."""
    if torch.is_tensor(x):
        return fields["flux"]
    if isinstance(x, Payload):
        return dataclasses.replace(
            x,
            flux=fields["flux"],
            ivar=fields.get("ivar"),
            mask=fields.get("mask"),
            meta=dict(x.meta),
        )
    out = dict(x)
    out.update(fields)
    return out


def _batch_shape(flux: torch.Tensor, name: str) -> tuple[int, ...]:
    """Leading dims that index samples: everything before ``(C, H, W)``."""
    if flux.ndim < 2:
        raise ValueError(
            f"{name} needs an image (H, W), cube (C, H, W) or batch "
            f"(B, C, H, W); got shape {tuple(flux.shape)}"
        )
    return tuple(flux.shape[:-3]) if flux.ndim > 3 else ()


def _flat(
    t: torch.Tensor, flux: torch.Tensor, bshape: tuple[int, ...], key: str, name: str
) -> torch.Tensor:
    """View *t* as ``(samples, planes, H * W)`` for per-sample indexing."""
    nb = len(bshape)
    if t.ndim < 2 or t.shape[-2:] != flux.shape[-2:] or tuple(t.shape[:nb]) != bshape:
        raise ValueError(
            f"{name}: companion {key!r} has shape {tuple(t.shape)}, which is not "
            f"pixel-aligned with the flux {tuple(flux.shape)} (same trailing "
            "(H, W) and the same leading batch dims are required)"
        )
    n = math.prod(bshape)
    planes = math.prod(t.shape[nb:-2])
    h, w = t.shape[-2:]
    return t.reshape(n, planes, h * w)


def _refuse_mask_argument(name: str, mask: torch.Tensor | None) -> None:
    if mask is not None:
        raise ValueError(
            f"{name} moves or merges pixels, so a separate mask= argument would "
            "no longer line up with its result (Compose hands the same mask to "
            "every step). Carry the mask in the payload instead: "
            "{'flux': x, 'mask': mask} or Payload(flux=x, mask=mask)."
        )


def _float_dtype(t: torch.Tensor) -> torch.dtype:
    """Working dtype: float16/bfloat16 compute in float32, integers promote
    like :func:`~torchfits.transforms.apply_mask` (never truncated)."""
    if t.dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    if t.dtype.is_floating_point:
        return t.dtype
    if t.dtype.itemsize <= 2 or t.device.type == "mps":
        return torch.float32
    return torch.float64


def _output_dtype(t: torch.Tensor) -> torch.dtype:
    return t.dtype if t.dtype.is_floating_point else _float_dtype(t)


class _RandomAugment(FITSTransform):
    """Shared plumbing: the generator, the extra keys and the random draws."""

    propagates_ivar = True

    def __init__(
        self,
        *,
        generator: torch.Generator | int | None = None,
        extra_keys: Sequence[str] = (),
    ) -> None:
        self.generator = _as_generator(generator)
        if isinstance(extra_keys, str):
            extra_keys = (extra_keys,)
        self.extra_keys = tuple(str(k) for k in extra_keys)

    def _draw(
        self,
        fn: Callable[..., torch.Tensor],
        *args: Any,
        device: torch.device,
        **kwargs: Any,
    ) -> torch.Tensor:
        """``fn(*args)`` drawn from the generator, delivered on *device*.

        A generator lives on one device; the draw happens there and a small
        result is copied over (host-to-device, never a read-back). Pass a
        generator created on the data's device to avoid the copy.
        """
        g = self.generator
        out = fn(
            *args, generator=g, device=g.device if g is not None else device, **kwargs
        )
        return out.to(device)


# ---------------------------------------------------------------------------
# Dihedral group: flips and quarter turns
# ---------------------------------------------------------------------------

# Code c in 0..7 is ``rot90(flip_x^(c // 4)(x), k=c % 4)`` (np.rot90 sense:
# axis -2 towards axis -1). Flips map onto it: x (last axis) -> 4,
# y -> 6, both -> 2.
_FLIP_CODES = (0, 4, 6, 2)


def _dihedral_affine(code: int, h: int, w: int) -> tuple[int, ...]:
    """Source ``(row, col)`` of output pixel ``(i, j)`` as linear forms.

    Returns ``(ri, rj, r0, ci, cj, c0)`` with ``row = ri*i + rj*j + r0`` and
    ``col = ci*i + cj*j + c0`` for ``out = rot90(flip_x^f(x), k)``.
    """
    k, f = code % 4, code // 4
    shapes = [(h, w)]
    for _ in range(k):
        shapes.append((shapes[-1][1], shapes[-1][0]))
    row, col = (1, 0, 0), (0, 1, 0)
    for step in range(k, 0, -1):
        wz = shapes[step - 1][1]
        # y = rot90(z): y[i, j] = z[j, wz - 1 - i]
        row, col = col, (-row[0], -row[1], wz - 1 - row[2])
    if f:
        col = (-col[0], -col[1], w - 1 - col[2])
    return row + col


def _dihedral_index(
    codes: torch.Tensor, h: int, w: int, device: torch.device
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Per-sample flat gather index ``(N, Ho * Wo)`` for dihedral *codes*."""
    table = torch.tensor(
        [_dihedral_affine(c, h, w) for c in range(8)], dtype=torch.int64, device=device
    )
    coef = table[codes.reshape(-1)]  # (N, 6)
    # Quarter turns of a non-square image are refused upstream, so every
    # code in play keeps the shape.
    ho, wo = h, w
    i = torch.arange(ho, device=device).view(1, ho, 1)
    j = torch.arange(wo, device=device).view(1, 1, wo)
    c = coef.view(-1, 6, 1, 1)
    row = c[:, 0] * i + c[:, 1] * j + c[:, 2]
    col = c[:, 3] * i + c[:, 4] * j + c[:, 5]
    return (row * w + col).reshape(coef.shape[0], ho * wo), (ho, wo)


#: Where a window begins in its image, and how far away the next row and the next
#: pixel are: ``(first, by_row, by_column)``, in pixels.
_Window = tuple[int, int, int]


@functools.lru_cache(maxsize=64)
def _dihedral_windows(h: int, w: int) -> tuple[_Window, ...]:
    """The whole image as each code turns it."""
    forms = [_dihedral_affine(code, h, w) for code in range(8)]
    return tuple(
        (r0 * w + c0, ri * w + ci, rj * w + cj) for ri, rj, r0, ci, cj, c0 in forms
    )


def _window_fields(
    fields: dict[str, torch.Tensor],
    windows: Callable[[], list[_Window]],
    out_hw: tuple[int, int],
    bshape: tuple[int, ...],
    name: str,
) -> dict[str, torch.Tensor] | None:
    """Replace each image by the window of its sample. A gather reads one pixel
    after another, and takes several times as long on the CPU. ``None`` if the
    images are not there: an accelerator would need a read-back of the draws."""
    if not _is_plain(*fields.values()):
        return None
    flux = fields["flux"]
    out: dict[str, torch.Tensor] = {}
    for key, t in fields.items():
        flat = _flat(t, flux, bshape, key, name)
        images = flat.reshape(*flat.shape[:2], *t.shape[-2:]).contiguous()
        moved = _native.windows_of(images, windows(), out_hw)
        if moved is None:
            return None
        out[key] = moved.reshape(*t.shape[:-2], *out_hw)
    return out


def _gather_fields(
    fields: dict[str, torch.Tensor],
    index: torch.Tensor,
    out_hw: tuple[int, int],
    bshape: tuple[int, ...],
    name: str,
) -> dict[str, torch.Tensor]:
    """Apply one per-sample gather *index* to the flux and every companion."""
    flux = fields["flux"]
    out: dict[str, torch.Tensor] = {}
    for key, t in fields.items():
        flat = _flat(t, flux, bshape, key, name)
        idx = index.to(t.device).unsqueeze(1).expand(flat.shape[0], flat.shape[1], -1)
        bits = _same_bits(flat)
        moved = torch.gather(bits, 2, idx).reshape(*t.shape[:-2], *out_hw)
        out[key] = moved if bits is flat else moved.view(t.dtype)
    return out


class _Dihedral(_RandomAugment):
    """Base of the flips and quarter turns: one gather per payload field."""

    _last_codes = _ThreadedAttr()
    _turns = False  # True when the codes include odd quarter turns

    def _codes(self, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
        raise NotImplementedError

    def _apply(self, x: Any, codes: torch.Tensor) -> Any:
        name = type(self).__name__
        fields = _fields(x, self.extra_keys)
        flux = fields["flux"]
        bshape = _batch_shape(flux, name)
        h, w = flux.shape[-2:]
        if codes.numel() != math.prod(bshape):
            raise ValueError(
                f"{name}: {codes.numel()} recorded draws do not match the "
                f"{math.prod(bshape)} samples of shape {tuple(flux.shape)}"
            )

        def windows() -> list[_Window]:
            of_code = _dihedral_windows(h, w)
            return [of_code[code] for code in codes.reshape(-1).tolist()]

        moved = _window_fields(fields, windows, (h, w), bshape, name)
        if moved is not None:
            return _rebuild(x, moved)
        index, out_hw = _dihedral_index(codes, h, w, flux.device)
        return _rebuild(x, _gather_fields(fields, index, out_hw, bshape, name))

    def forward(self, x: Any, mask: torch.Tensor | None = None) -> Any:
        name = type(self).__name__
        _refuse_mask_argument(name, mask)
        flux = get_flux(x)
        bshape = _batch_shape(flux, name)
        if self._turns and flux.shape[-2] != flux.shape[-1]:
            raise ValueError(
                f"{name} turns images by 90 degrees, which needs square images; "
                f"got (H, W) = {tuple(flux.shape[-2:])}. Crop to a square first "
                "(RandomCrop) or use RandomFlip."
            )
        codes = self._codes(bshape, flux.device)
        self._last_codes = codes
        return self._apply(x, codes)

    def inverse(self, x: Any, mask: torch.Tensor | None = None) -> Any:
        """Undo the last ``forward()`` (or the one a ``Payload`` records).

        Useful for test-time augmentation: turn a model's prediction back
        into the frame of the original image.
        """
        _refuse_mask_argument(type(self).__name__, mask)
        codes = self._last_codes
        if codes is None:
            raise RuntimeError(
                f"{type(self).__name__}.inverse() requires a prior forward() pass."
            )
        # Quarter turns invert to the opposite turn; reflections are their
        # own inverse.
        inverse = torch.where(codes < 4, (4 - codes) % 4, codes)
        return self._apply(x, inverse)


class RandomFlip(_Dihedral):
    """Mirror each sample along ``x`` (last axis) and/or ``y`` at random.

    Each listed axis is flipped independently with probability *p*, once per
    sample: every band of a sample, and its companions, flip together.
    ``inverse()`` undoes the last draw.
    """

    def __init__(
        self,
        p: float = 0.5,
        axes: Sequence[str] = ("x", "y"),
        *,
        generator: torch.Generator | int | None = None,
        extra_keys: Sequence[str] = (),
    ) -> None:
        super().__init__(generator=generator, extra_keys=extra_keys)
        if not 0.0 <= float(p) <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p!r}")
        if isinstance(axes, str):
            axes = (axes,)
        axes = tuple(axes)
        unknown = [a for a in axes if a not in ("x", "y")]
        if unknown or not axes:
            raise ValueError(
                f"axes must be a non-empty subset of ('x', 'y'), got {axes!r}"
            )
        self.p = float(p)
        self.axes = axes

    def _codes(self, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
        draws = self._draw(torch.rand, (*shape, 2), device=device) < self.p
        fx = draws[..., 0] & ("x" in self.axes)
        fy = draws[..., 1] & ("y" in self.axes)
        table = torch.tensor(_FLIP_CODES, dtype=torch.int64, device=device)
        return table[fx.long() + 2 * fy.long()]

    def __repr__(self) -> str:
        return f"RandomFlip(p={self.p}, axes={self.axes!r})"


class RandomRot90(_Dihedral):
    """Turn each square sample by a random multiple of 90 degrees.

    The four turns are equally likely, drawn once per sample. Needs
    ``H == W``. ``inverse()`` undoes the last draw.
    """

    _turns = True

    def __init__(
        self,
        *,
        generator: torch.Generator | int | None = None,
        extra_keys: Sequence[str] = (),
    ) -> None:
        super().__init__(generator=generator, extra_keys=extra_keys)

    def _codes(self, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
        return self._draw(torch.randint, 0, 4, shape, device=device)

    def __repr__(self) -> str:
        return "RandomRot90()"


class RandomDihedral(_Dihedral):
    """One of the 8 flips/turns of a square sample, uniformly at random.

    The sky has no preferred orientation, so the dihedral group is the
    standard augmentation for survey cutouts. Needs ``H == W``.
    ``inverse()`` undoes the last draw.
    """

    _turns = True

    def __init__(
        self,
        *,
        generator: torch.Generator | int | None = None,
        extra_keys: Sequence[str] = (),
    ) -> None:
        super().__init__(generator=generator, extra_keys=extra_keys)

    def _codes(self, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
        return self._draw(torch.randint, 0, 8, shape, device=device)

    def __repr__(self) -> str:
        return "RandomDihedral()"


# ---------------------------------------------------------------------------
# Crops and cutouts
# ---------------------------------------------------------------------------


class RandomCrop(_RandomAugment):
    """Crop a random ``size`` window from each sample (bands share it).

    The window lies inside the image; ``size`` larger than the image raises.
    Not invertible.
    """

    def __init__(
        self,
        size: int | Sequence[int],
        *,
        generator: torch.Generator | int | None = None,
        extra_keys: Sequence[str] = (),
    ) -> None:
        super().__init__(generator=generator, extra_keys=extra_keys)
        self.size = _pair(size, "size")

    def _offsets(
        self, shape: tuple[int, ...], hw: tuple[int, int], device: torch.device
    ) -> torch.Tensor:
        """``(N, 2)`` window origins ``(row, col)``, one per sample."""
        (h, w), (ch, cw) = hw, self.size
        n = math.prod(shape)
        rows = self._draw(torch.randint, 0, h - ch + 1, (n,), device=device)
        cols = self._draw(torch.randint, 0, w - cw + 1, (n,), device=device)
        return torch.stack([rows, cols], dim=1)

    def _apply(self, x: Any, offsets: torch.Tensor) -> Any:
        name = type(self).__name__
        fields = _fields(x, self.extra_keys)
        flux = fields["flux"]
        bshape = _batch_shape(flux, name)
        w = flux.shape[-1]
        ch, cw = self.size

        def windows() -> list[_Window]:
            return [(row * w + col, w, 1) for row, col in offsets.tolist()]

        moved = _window_fields(fields, windows, (ch, cw), bshape, name)
        if moved is not None:
            return _rebuild(x, moved)
        device = flux.device
        offsets = offsets.to(device)
        rows = offsets[:, 0].view(-1, 1, 1) + torch.arange(ch, device=device).view(
            1, ch, 1
        )
        cols = offsets[:, 1].view(-1, 1, 1) + torch.arange(cw, device=device).view(
            1, 1, cw
        )
        index = (rows * w + cols).reshape(offsets.shape[0], ch * cw)
        return _rebuild(x, _gather_fields(fields, index, (ch, cw), bshape, name))

    def forward(self, x: Any, mask: torch.Tensor | None = None) -> Any:
        name = type(self).__name__
        _refuse_mask_argument(name, mask)
        flux = get_flux(x)
        bshape = _batch_shape(flux, name)
        h, w = flux.shape[-2:]
        if self.size[0] > h or self.size[1] > w:
            raise ValueError(
                f"{name}: crop size {self.size} is larger than the image "
                f"(H, W) = {(h, w)}"
            )
        return self._apply(x, self._offsets(bshape, (h, w), flux.device))

    def inverse(self, x: Any, mask: torch.Tensor | None = None) -> Any:
        raise RuntimeError(
            "RandomCrop.inverse() is not available: the cropped-away pixels are gone."
        )

    def __repr__(self) -> str:
        return f"RandomCrop(size={self.size})"


class RandomCutout(_RandomAugment):
    """Blank ``count`` random ``size`` rectangles per sample (bands share them).

    A mask-aware Cutout: the rectangle's flux becomes *fill* (``NaN`` by
    default), its ``ivar`` becomes ``0`` and its ``mask`` ``False`` -- "no
    data here", the convention every torchfits transform reads. A dict
    payload or ``Payload`` without a mask gets one, so a finite *fill* (``0``
    for a model input) still records which pixels are missing; a bare tensor
    carries the cutout as the *fill* value only. Each sample is cut with
    probability *p*; a *size* larger than the image cuts that whole axis.
    ``dq`` and ``extra_keys`` are left untouched. Not
    invertible.
    """

    def __init__(
        self,
        size: int | Sequence[int],
        *,
        count: int = 1,
        p: float = 1.0,
        fill: float = float("nan"),
        generator: torch.Generator | int | None = None,
    ) -> None:
        super().__init__(generator=generator)
        self.size = _pair(size, "size")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"count must be a positive int, got {count!r}")
        if not 0.0 <= float(p) <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p!r}")
        self.count = count
        self.p = float(p)
        self.fill = float(fill)

    def _corners(
        self, shape: tuple[int, ...], hw: tuple[int, int], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The first row and column of each cutout, both ``(N, count)``, and
        which samples are cut."""
        (h, w), (ch, cw) = hw, self._size_in(hw)
        n = math.prod(shape)
        rows = self._draw(torch.randint, 0, h - ch + 1, (n, self.count), device=device)
        cols = self._draw(torch.randint, 0, w - cw + 1, (n, self.count), device=device)
        cut = self._draw(torch.rand, (n,), device=device) < self.p
        return rows, cols, cut

    def _size_in(self, hw: tuple[int, int]) -> tuple[int, int]:
        return min(self.size[0], hw[0]), min(self.size[1], hw[1])

    def _regions(
        self, shape: tuple[int, ...], hw: tuple[int, int], device: torch.device
    ) -> torch.Tensor:
        """``(N, H, W)`` boolean: True inside a cutout."""
        (h, w), (ch, cw) = hw, self._size_in(hw)
        rows, cols, cut = self._corners(shape, hw, device)
        r = torch.arange(h, device=device).view(1, 1, h, 1)
        c = torch.arange(w, device=device).view(1, 1, 1, w)
        r0, c0 = rows[..., None, None], cols[..., None, None]
        inside = (r >= r0) & (r < r0 + ch) & (c >= c0) & (c < c0 + cw)
        return inside.any(dim=1) & cut.view(-1, 1, 1)

    def _apply(self, x: Any, regions: torch.Tensor) -> Any:
        fields = _fields(x, ())
        flux = fields["flux"]
        regions = regions.to(flux.device)

        def put(flat: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
            return _where(~regions.reshape(len(regions), 1, -1), flat, value)

        return self._put(x, fields, put)

    def _apply_at(self, x: Any, *corners: torch.Tensor) -> Any:
        """:meth:`_apply` without a look at the pixels that stay, on the CPU."""
        fields = _fields(x, ())
        h, w = fields["flux"].shape[-2:]
        ch, cw = self._size_in((h, w))
        rows, cols, cut = (t.tolist() for t in corners)

        def put(flat: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
            out = _room(flat, flat.shape, flat.dtype).copy_(flat)
            images = out.view(*out.shape[:2], h, w)
            for image, first_rows, first_cols, is_cut in zip(images, rows, cols, cut):
                for row, col in zip(first_rows, first_cols) if is_cut else ():
                    image[:, row : row + ch, col : col + cw] = value
            return out

        return self._put(x, fields, put)

    def _put(
        self,
        x: Any,
        fields: dict[str, torch.Tensor],
        put: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> Any:
        """*x* after ``put(pixels, value)`` of each field, whose axes are the
        samples, their planes and the pixels."""
        name = type(self).__name__
        flux = fields["flux"]
        bshape = _batch_shape(flux, name)

        def cut(t: torch.Tensor, key: str, value: Any) -> torch.Tensor:
            filler = torch.full((), value, dtype=t.dtype, device=t.device)
            return put(_flat(t, flux, bshape, key, name), filler).reshape(t.shape)

        out = dict(fields)
        flux_value = flux
        if not flux.dtype.is_floating_point and not (
            math.isfinite(self.fill) and self.fill.is_integer()
        ):
            flux_value = flux.to(_float_dtype(flux))
        out["flux"] = cut(flux_value, "flux", self.fill)
        if "ivar" in fields:
            out["ivar"] = cut(fields["ivar"], "ivar", 0)
        if "mask" in fields:
            out["mask"] = cut(fields["mask"].to(torch.bool), "mask", False)
        elif not torch.is_tensor(x):
            keep = torch.ones(flux.shape, dtype=torch.bool, device=flux.device)
            out["mask"] = cut(keep, "mask", False)
        return _rebuild(x, out)

    def forward(self, x: Any, mask: torch.Tensor | None = None) -> Any:
        flux = get_flux(x)
        bshape = _batch_shape(flux, type(self).__name__)
        h, w = flux.shape[-2:]
        if _is_plain(*_fields(x, ()).values()):
            return self._apply_at(x, *self._corners(bshape, (h, w), flux.device))
        return self._apply(x, self._regions(bshape, (h, w), flux.device))

    def inverse(self, x: Any, mask: torch.Tensor | None = None) -> Any:
        raise RuntimeError(
            "RandomCutout.inverse() is not available: the cut-out pixels are gone."
        )

    def __repr__(self) -> str:
        return (
            f"RandomCutout(size={self.size}, count={self.count}, p={self.p}, "
            f"fill={self.fill})"
        )


# ---------------------------------------------------------------------------
# Flux-conserving rebinning
# ---------------------------------------------------------------------------


class Rebin(FITSTransform):
    """Flux-conserving block rebinning by an integer *factor*.

    Each ``factor x factor`` block (or ``(fy, fx)``) of pixels becomes one
    pixel holding the block's **sum** (``reduce="sum"``, the default: total
    flux is conserved, the right choice for counts and fluxes) or its
    **mean** (``reduce="mean"``: surface brightness is conserved). The
    companions follow exactly:

    - ``ivar``: variances add, so ``ivar_out = 1 / sum(1 / ivar)`` (divided
      by ``n**2`` in variance for the mean). A pixel with ``ivar <= 0`` (no
      information) makes its block's ``ivar`` ``0``.
    - ``mask``: a block is valid when all its pixels are.
    - ``dq`` (dict payloads): the bitwise OR of the block's flags.
    - ``extra_keys``: rebinned like the flux, without masks.

    A block with an invalid pixel (``mask`` ``False`` or non-finite flux) is
    invalid -- ``NaN`` flux, ``ivar`` ``0`` -- with ``partial="invalid"``
    (default). ``partial="rescale"`` instead estimates the block from its
    valid pixels, ``sum_valid * n / n_valid`` (exact for a locally flat
    source), with the variance scaled the same way; only an all-invalid
    block is then invalid.

    ``H`` and ``W`` must be multiples of the factor (crop first).
    ``inverse()`` spreads each pixel back over its block (``value / n`` for
    the sum, the value itself for the mean; ``ivar`` scaled so independent
    sub-pixels add back up to the block's variance), a flux-conserving
    upsampling for which ``Rebin()(Rebin().inverse(y)) == y``, ``ivar``
    included -- the original sub-block structure is not recoverable.
    """

    propagates_ivar = True

    def __init__(
        self,
        factor: int | Sequence[int] = 2,
        *,
        reduce: str = "sum",
        partial: str = "invalid",
        extra_keys: Sequence[str] = (),
    ) -> None:
        self.factor = _pair(factor, "factor")
        if reduce not in ("sum", "mean"):
            raise ValueError(f"reduce must be 'sum' or 'mean', got {reduce!r}")
        if partial not in ("invalid", "rescale"):
            raise ValueError(f"partial must be 'invalid' or 'rescale', got {partial!r}")
        self.reduce = reduce
        self.partial = partial
        if isinstance(extra_keys, str):
            extra_keys = (extra_keys,)
        self.extra_keys = tuple(str(k) for k in extra_keys)

    def _blocks(self, t: torch.Tensor) -> torch.Tensor:
        fy, fx = self.factor
        h, w = t.shape[-2:]
        return t.reshape(*t.shape[:-2], h // fy, fy, w // fx, fx)

    def _check(self, flux: torch.Tensor) -> None:
        name = type(self).__name__
        _batch_shape(flux, name)
        fy, fx = self.factor
        h, w = flux.shape[-2:]
        if h % fy or w % fx:
            raise ValueError(
                f"{name}: image (H, W) = {(h, w)} is not a multiple of the factor "
                f"{self.factor}; crop it first (RandomCrop, or slice)"
            )

    @staticmethod
    def _aligned(t: torch.Tensor, flux: torch.Tensor, key: str) -> torch.Tensor:
        try:
            return torch.broadcast_to(t, flux.shape)
        except RuntimeError:
            raise ValueError(
                f"Rebin: companion {key!r} has shape {tuple(t.shape)}, which is "
                f"not pixel-aligned with the flux {tuple(flux.shape)}"
            ) from None

    def forward(self, x: Any, mask: torch.Tensor | None = None) -> Any:
        _refuse_mask_argument(type(self).__name__, mask)
        fields = _fields(x, self.extra_keys)
        flux = fields["flux"]
        self._check(flux)
        companions = [
            self._aligned(fields[key], flux, key) if key in fields else None
            for key in ("ivar", "mask")
        ]
        out: dict[str, torch.Tensor] = {}
        for key, t in zip(("flux", "ivar", "mask"), self._rebinned(flux, *companions)):
            if key in fields and t is not None:
                out[key] = t
        if "dq" in fields:
            out["dq"] = self._or_blocks(self._aligned(fields["dq"], flux, "dq"))
        for key in self.extra_keys:
            if key in fields:
                t = fields[key]
                s = self._blocks(t.to(_float_dtype(t))).sum(dim=(-3, -1))
                if self.reduce == "mean":
                    s = s / (self.factor[0] * self.factor[1])
                out[key] = _to_input_dtype(s, _output_dtype(t))
        return _rebuild(x, out)

    def _sums(
        self, x: torch.Tensor, keep: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The sum of each block without what is not finite or not to *keep*,
        and how many pixels that leaves."""
        if _is_plain(x, keep):
            keep = None if keep is None else keep.to(torch.bool).contiguous()
            found = _native.block_sums(x.contiguous(), self.factor, keep)
            if found is not None:
                return found
        valid = _get_valid_mask(x, keep)
        total = self._blocks(torch.where(valid, x, torch.zeros_like(x)))
        return total.sum(dim=(-3, -1)), self._blocks(valid).sum(dim=(-3, -1))

    def _rebinned(
        self,
        flux: torch.Tensor,
        ivar: torch.Tensor | None,
        mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """The flux, the ivar and the validity of all blocks."""
        n = self.factor[0] * self.factor[1]
        work = flux.to(_float_dtype(flux))
        value, n_valid = self._sums(work, mask)
        scale: Any = 1.0
        if self.partial == "invalid":
            ok = n_valid == n
        else:
            ok = n_valid > 0
            scale = n / n_valid.clamp_min(1).to(work.dtype)
            value = value * scale
        if self.reduce == "mean":
            value = value / n
        nan = torch.full((), float("nan"), dtype=work.dtype, device=work.device)
        value = _to_input_dtype(_where(ok, value, nan), _output_dtype(flux))
        if ivar is None:
            return value, None, ok
        iw = ivar.to(_float_dtype(ivar))
        # ivar <= 0 or NaN: infinite variance; +inf ivar: zero variance.
        infinite = torch.full((), float("inf"), dtype=iw.dtype, device=iw.device)
        var = _by_pixel(lambda iw: torch.where(iw > 0, 1.0 / iw, infinite), iw)
        vsum, n_known = self._sums(var, _get_valid_mask(work, mask))
        vsum = torch.where(n_known == n_valid, vsum, infinite)
        vsum = vsum * (scale * scale if torch.is_tensor(scale) else 1.0)
        if self.reduce == "mean":
            vsum = vsum / (n * n)
        ivar_out = torch.where(ok, 1.0 / vsum, torch.zeros_like(vsum))
        return value, _to_input_dtype(ivar_out, _output_dtype(ivar)), ok

    def _or_blocks(self, dq: torch.Tensor) -> torch.Tensor:
        blocks = self._blocks(dq)
        if dq.dtype == torch.bool:
            return blocks.any(dim=-1).any(dim=-2)
        if dq.dtype.is_floating_point or dq.dtype.is_complex:
            raise TypeError(f"Rebin: a 'dq' companion must be integer, got {dq.dtype}")
        fy, fx = self.factor
        acc = blocks[..., :, 0, :, 0].clone()
        for a in range(fy):
            for b in range(fx):
                if a or b:
                    acc |= blocks[..., :, a, :, b]
        return acc

    def inverse(self, x: Any, mask: torch.Tensor | None = None) -> Any:
        _refuse_mask_argument(type(self).__name__, mask)
        fields = _fields(x, self.extra_keys)
        fy, fx = self.factor
        n = fy * fx

        def up(t: torch.Tensor) -> torch.Tensor:
            return t.repeat_interleave(fy, dim=-2).repeat_interleave(fx, dim=-1)

        out: dict[str, torch.Tensor] = {}
        for key, t in fields.items():
            if key in ("mask", "dq"):
                out[key] = up(t)
                continue
            work = t.to(_float_dtype(t))
            if key == "ivar":
                # Sub-pixels are independent: n of them must add back up to
                # the block's variance (sum) or average to it (mean).
                spread = work * n if self.reduce == "sum" else work / n
            else:
                spread = work / n if self.reduce == "sum" else work
            out[key] = _to_input_dtype(up(spread), _output_dtype(t))
        return _rebuild(x, out)

    def __repr__(self) -> str:
        return (
            f"Rebin(factor={self.factor}, reduce={self.reduce!r}, "
            f"partial={self.partial!r})"
        )


# ---------------------------------------------------------------------------
# Noise injection
# ---------------------------------------------------------------------------


class IvarNoise(_RandomAugment):
    """Add Gaussian noise drawn from the payload's own inverse variance.

    Each pixel gets ``scale * N(0, 1) / sqrt(ivar)``: ``scale=1`` doubles
    the variance, i.e. simulates data about half as deep; a smaller *scale*
    is a gentle jitter. Pixels with no information (``ivar <= 0`` or
    non-finite), non-finite flux, ``mask`` ``False`` (payload field or
    ``mask=`` argument) get no noise. With ``propagate_ivar=True`` (default)
    the output ``ivar`` describes the noisier data,
    ``ivar / (1 + scale**2)``.

    Needs an ``ivar`` companion (dict payload or ``Payload``). Not invertible.
    """

    def __init__(
        self,
        scale: float = 1.0,
        *,
        propagate_ivar: bool = True,
        generator: torch.Generator | int | None = None,
    ) -> None:
        super().__init__(generator=generator)
        scale = float(scale)
        if not math.isfinite(scale) or scale < 0:
            raise ValueError(f"scale must be finite and >= 0, got {scale!r}")
        self.scale = scale
        self.propagate_ivar = bool(propagate_ivar)

    def _apply(
        self, x: Any, noise: torch.Tensor, mask: torch.Tensor | None = None
    ) -> Any:
        fields = _fields(x, ())
        flux = fields["flux"]
        ivar = fields.get("ivar")
        if ivar is None:
            raise ValueError(
                "IvarNoise draws its noise from the inverse variance and needs "
                "an 'ivar' companion: pass {'flux': x, 'ivar': ivar} or "
                "Payload(flux=x, ivar=ivar)"
            )
        name = type(self).__name__
        _batch_shape(flux, name)
        ivar_b = Rebin._aligned(ivar, flux, "ivar")
        work = flux.to(_float_dtype(flux))
        iw = ivar_b.to(work.dtype)
        noise = noise.to(device=work.device, dtype=work.dtype)
        keep = None
        for m in (fields.get("mask"), mask):
            if m is not None:
                valid = Rebin._aligned(m, flux, "mask").to(torch.bool)
                keep = valid if keep is None else keep & valid
        noisy = None
        if _is_plain(work, iw, noise, keep):
            noisy = _native.with_noise(
                work.contiguous(),
                iw.contiguous(),
                noise.contiguous(),
                self.scale,
                keep=None if keep is None else keep.contiguous(),
            )
        if noisy is None:
            usable = _finite(iw, keep, above=0.0) & _finite(work)
            sigma = torch.rsqrt(torch.where(usable, iw, torch.ones_like(iw)))
            sigma = torch.where(usable, sigma * self.scale, torch.zeros_like(sigma))
            noisy = work + noise * sigma
        out = dict(fields)
        out["flux"] = _to_input_dtype(noisy, _output_dtype(flux))
        if self.propagate_ivar:
            out["ivar"] = ivar / (1.0 + self.scale * self.scale)
        return _rebuild(x, out)

    def forward(self, x: Any, mask: torch.Tensor | None = None) -> Any:
        flux = get_flux(x)
        noise = self._draw(
            torch.randn, tuple(flux.shape), device=flux.device, dtype=_float_dtype(flux)
        )
        return self._apply(x, noise, mask)

    def inverse(self, x: Any, mask: torch.Tensor | None = None) -> Any:
        raise RuntimeError("IvarNoise.inverse() is not available: noise is random.")

    def __repr__(self) -> str:
        return f"IvarNoise(scale={self.scale}, propagate_ivar={self.propagate_ivar})"
