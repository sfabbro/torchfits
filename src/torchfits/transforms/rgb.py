"""Lupton asinh RGB plus auto-adaptive multi-band ``rgb()``.

``lupton_rgb`` matches Astropy's ``make_lupton_rgb`` / ``RGBImageMappingLupton``:
stretch intensity with ``LuptonAsinhStretch``, colour = band * f(I)/I, then
per-pixel peak clip when max(R,G,B) > 1. Never divide by the field-wide max
(that crushed midtones to near-black whenever one star saturated).

``rgb`` is the pretty default: fitspng-style MAD auto-scale, scarlet N-band
mix, optional per-band MAD equalize, coupled asinh, saturation, sRGB.
"""

from __future__ import annotations

import binascii
import ctypes
import math
import os
import struct
import zlib
from typing import Any, Final, NamedTuple, Sequence

import torch
from torchfits import _native

from .helpers import _by_pixel, _finite, _is_plain, _quantile, estimate_background
from .._numpy import np

# Astropy's LuptonAsinhStretch softens extreme Q to keep asinh(frac*Q) tame:
# near-zero Q (below float32 machine epsilon, 2**-23) is treated as zero and
# replaced by _LUPTON_Q_FLOOR; Q above _LUPTON_Q_MAX is capped.
_LUPTON_Q_EPS: Final = 1.0 / 2**23
_LUPTON_Q_FLOOR: Final = 0.1
_LUPTON_Q_MAX: Final = 1e10


def _require_float_dtype(dtype: torch.dtype | None) -> None:
    """Refuse integer ``dtype=`` requests: the [0, 1] floats would truncate
    to an all-zero image instead of a scaled one."""
    if dtype is not None and not dtype.is_floating_point:
        raise TypeError(
            f"dtype must be a floating dtype (e.g. torch.float32), got {dtype}: "
            "casting [0, 1] floats to an integer dtype truncates to zeros; "
            "scale to 0..255 and cast explicitly for integer output"
        )


def _native_band(band: Any) -> Any:
    """*band* in a form ``torch.as_tensor`` takes.

    A NumPy array in big-endian byte order (an astropy read of a FITS image)
    or with a negative stride (a flipped view) is copied to a native,
    contiguous array of the same shape; torch refused both.
    """
    if isinstance(band, torch.Tensor):
        return band
    if isinstance(band, np.ndarray) and (
        not band.dtype.isnative or any(step < 0 for step in band.strides)
    ):
        # astype, not ascontiguousarray: that returns at least 1-D, so a 0-d
        # band came back as (1,).
        array = np.asarray(band)
        return array.astype(array.dtype.newbyteorder("="), order="C")
    return band


def _is_float32_band(band: Any) -> bool:
    """A float32 tensor or NumPy array. A list or Python number of floats is
    float64 data, which ``torch.as_tensor`` would take as float32."""
    if isinstance(band, torch.Tensor):
        return band.dtype == torch.float32
    return bool(np.asarray(band).dtype == np.float32)


def lupton_rgb(
    r: Any,
    g: Any,
    b: Any,
    *,
    Q: float = 8.0,
    stretch: float = 0.5,
    minimum: float = 0.0,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Return float RGB tensor with shape ``(H, W, 3)`` in ``[0, 1]``.

    Parameters follow Astropy's Lupton asinh convention. ``stretch`` is the
    linear intensity scale (smaller → brighter preview); Astropy's default is
    ``5``, while ``0.5`` suits typical survey cutout previews.

    The stretch is computed in float32 when the three bands are float32
    tensors or arrays (or on MPS), and in float64 otherwise: mixed bands,
    integer bands, and lists or numbers of floats. ``dtype`` casts only the
    returned image; pass ``torch.float32`` when feeding a network so the
    preview does not cost 2× the memory of the data it came from. Must be a
    floating dtype — integer requests raise ``TypeError`` because an
    un-scaled float→int cast would truncate the image to zeros.
    """
    if Q < 0:
        raise ValueError(f"Q must be non-negative, got {Q}")
    if stretch <= 0:
        raise ValueError(f"stretch must be > 0, got {stretch}")
    _require_float_dtype(dtype)

    # Match Astropy's Q softening clamps (LuptonAsinhStretch.__init__).
    q = float(Q)
    if abs(q) < _LUPTON_Q_EPS:
        q = _LUPTON_Q_FLOOR
    elif q > _LUPTON_Q_MAX:
        q = _LUPTON_Q_MAX

    sources = [_native_band(band) for band in (r, g, b)]
    # Three float32 bands stay float32 (display path, full survey tiles);
    # anything else, mixed bands and lists of floats included, is computed in
    # float64 for accuracy (MPS has no float64). Each band is converted from
    # its source: a list taken through torch's float32 lost that precision.
    if any(
        isinstance(band, torch.Tensor) and band.device.type == "mps" for band in sources
    ) or all(_is_float32_band(band) for band in sources):
        work_dtype = torch.float32
    else:
        work_dtype = torch.float64
    red, green, blue = (torch.as_tensor(band, dtype=work_dtype) for band in sources)
    if not red.shape == green.shape == blue.shape:
        # Broadcasting would copy a shorter band into every row.
        raise ValueError(
            "lupton_rgb bands must have the same shape, got "
            f"{tuple(red.shape)}, {tuple(green.shape)}, {tuple(blue.shape)}"
        )

    if _is_plain(red, green, blue):
        done = _native.lupton_rgb(
            red.contiguous(),
            green.contiguous(),
            blue.contiguous(),
            q,
            float(stretch),
            float(minimum),
        )
        if done is not None:
            return done if dtype is None else done.to(dtype)  # type: ignore

    def colours(*bands: torch.Tensor) -> torch.Tensor:
        r, g, b = (band - float(minimum) for band in bands)
        out = _lupton_map(r, g, b, q, float(stretch))
        return out if dtype is None else out.to(dtype)

    return _by_pixel(colours, red, green, blue)


def _lupton_map(
    red: torch.Tensor,
    green: torch.Tensor,
    blue: torch.Tensor,
    q: float,
    stretch: float | torch.Tensor,
) -> torch.Tensor:
    """Lupton asinh colour mapping, elementwise: ``(..., 3)`` in ``[0, 1]``.

    *stretch* may be a tensor broadcastable against the bands (one stretch
    per image of a batch). Where a band is missing (NaN or infinite), the
    colour is unknown and all three channels are NaN, as in Astropy.
    """
    intensity = (red + green + blue) / 3.0

    # LuptonAsinhStretch: asinh(Q*I/stretch) * (frac / asinh(frac*Q)), frac=0.1
    soften = q / stretch
    frac = 0.1
    slope = frac / math.asinh(frac * q)
    f_intensity = torch.asinh(intensity * soften) * slope
    fac = torch.where(
        intensity > 0,
        f_intensity / intensity,
        torch.zeros_like(intensity),
    )
    fac = torch.where(torch.isfinite(intensity), fac, math.nan)
    channels = torch.stack((red * fac, green * fac, blue * fac), dim=-1)
    channels = torch.clamp(channels, min=0.0)

    # Per-pixel peak clip (not field-wide). Preserves colour on bright stars.
    if channels.numel() > 0:
        peak = channels.amax(dim=-1, keepdim=True)
        channels = torch.where(peak > 1.0, channels / peak, channels)
    return torch.clamp(channels, 0.0, 1.0)


# Scarlet ``channels_to_rgb`` matrices, bands short → long; row 0 = R.
# https://github.com/pmelchior/scarlet/blob/master/scarlet/display.py
_SCARLET_MAPS: Final[dict[int, tuple[tuple[float, ...], ...]]] = {
    1: ((1.0,), (1.0,), (1.0,)),
    2: (
        (0.0, 1.0),
        (0.333 / 0.667, 0.333 / 0.667),
        (1.0, 0.0),
    ),
    3: ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
    4: (
        (0.0, 0.0, 0.333 / 1.333, 1.0 / 1.333),
        (0.0, 0.667 / 1.333, 0.667 / 1.333, 0.0),
        (1.0 / 1.333, 0.333 / 1.333, 0.0, 0.0),
    ),
    5: (
        (0.0, 0.0, 0.0, 0.667 / 1.667, 1.0 / 1.667),
        (0.0, 0.333 / 1.667, 1.0 / 1.667, 0.333 / 1.667, 0.0),
        (1.0 / 1.667, 0.667 / 1.667, 0.0, 0.0, 0.0),
    ),
    6: (
        (0.0, 0.0, 0.0, 0.333 / 2.0, 0.667 / 2.0, 1.0 / 2.0),
        (0.0, 0.333 / 2.0, 0.667 / 2.0, 0.667 / 2.0, 0.333 / 2.0, 0.0),
        (1.0 / 2.0, 0.667 / 2.0, 0.333 / 2.0, 0.0, 0.0, 0.0),
    ),
    # 7-band extension of scarlet's scheme, rows normalized to sum 1 like
    # every other width (the reddest band contributes warm + a little grey).
    7: (
        (0.0, 0.0, 0.0, 1.0 / 8.0, 1.0 / 4.0, 3.0 / 8.0, 1.0 / 4.0),
        (0.0, 1.0 / 8.0, 1.0 / 4.0, 1.0 / 4.0, 1.0 / 8.0, 0.0, 1.0 / 4.0),
        (3.0 / 8.0, 1.0 / 4.0, 1.0 / 8.0, 0.0, 0.0, 0.0, 1.0 / 4.0),
    ),
}

_RGB_Q: Final = 8.0
_RGB_BLACK_MAD: Final = 3.0
_RGB_FILLED_FRAC: Final = 0.22
# A bright extended object (planet disk, nearby galaxy core) towers above
# its noise: after MAD equalize its p90 sits orders of magnitude past a
# few sigma, while star-rich/deep fields top out near single digits.
# Classify those as filled so the faint-feature stretch cannot blow the
# object out (measured: Jupiter disk p90 ~= 1200 sigma vs <= 6 elsewhere).
_RGB_OBJECT_SPAN_SIGMAS: Final = 50.0
_RGB_FILLED_TARGET: Final = 0.72
_RGB_NMGY_ZP: Final = 22.5
_MAD_SCALE: Final = 1.4826  # estimate_background returns MAD × this


def _as_bands(*bands: Any) -> tuple[list[torch.Tensor], bool]:
    """The bands (1 to 7), shortest-λ first, and whether the input was batched:
    either one ``(B, C, H, W)`` tensor, or ``(B, H, W)`` for each band."""
    if not bands:
        raise ValueError("rgb() needs at least one band")
    batched = False
    if len(bands) == 1:
        tensor = torch.as_tensor(_native_band(bands[0]))
        if tensor.ndim not in (2, 3, 4):
            raise ValueError(
                "single-argument rgb() expects (H, W), (C, H, W) or "
                f"(B, C, H, W), got {tuple(tensor.shape)}"
            )
        batched = tensor.ndim == 4
        tensors = [tensor.reshape((1,) * (4 - tensor.ndim) + tuple(tensor.shape))]
        channels = int(tensors[0].shape[1])
    else:
        tensors = [torch.as_tensor(_native_band(band)) for band in bands]
        if any(item.ndim not in (2, 3) for item in tensors):
            raise ValueError(
                "each rgb() band must be a 2-D image (or a (B, H, W) batch)"
            )
        shape = tuple(tensors[0].shape)
        if any(tuple(item.shape) != shape for item in tensors):
            raise ValueError("rgb() bands must share the same spatial shape")
        batched = tensors[0].ndim == 3
        if not batched:
            tensors = [item.unsqueeze(0) for item in tensors]
        channels = len(tensors)
    if not 1 <= channels <= 7:
        raise ValueError(f"rgb() supports 1–7 bands, got C={channels}")
    # Display RGB ends as 8-bit; float32 halves memory and is ~2x faster on
    # full survey tiles (10k x 10k x 4 bands). Statistics use subsamples.
    return [item.to(torch.float32) for item in tensors], batched


def _joined(bands: Sequence[torch.Tensor]) -> torch.Tensor:
    """What :func:`_as_bands` gives as one ``(B, C, H, W)`` tensor."""
    return bands[0] if bands[0].ndim == 4 else torch.stack(tuple(bands), dim=1)


def _subsample(image: torch.Tensor) -> torch.Tensor:
    if image.numel() == 0:
        return image
    height, width = int(image.shape[-2]), int(image.shape[-1])
    stride = 10 if min(height, width) >= 32 else 1
    return image[..., ::stride, ::stride]


def _image_stats(
    sample: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Median, raw MAD, p0.5, p99.5 per ``(..., H, W)`` image (NaNs ignored).

    Each comes back with shape ``(..., 1, 1)``; undefined statistics fall
    back the way a single image always did (median 0, MAD 0, p0.5 the
    median, p99.5 one above p0.5) -- with tensor ``where``s, never a
    read-back, so a batch is one pass.
    """
    med, std = estimate_background(sample, dim=(-2, -1), exact=True)
    lo, hi = _quantile(sample, (0.005, 0.995), (-2, -1))
    mad = std / _MAD_SCALE
    med = torch.where(torch.isfinite(med), med, torch.zeros_like(med))
    mad = torch.where(torch.isfinite(mad) & (mad >= 0.0), mad, torch.zeros_like(mad))
    lo = torch.where(torch.isfinite(lo), lo, med)
    hi = torch.where(torch.isfinite(hi) & (hi > lo), hi, lo + 1.0)
    return med, mad, lo, hi


class _Mix(NamedTuple):
    """How ``(B, C, H, W)`` bands become linear red, green and blue."""

    #: Rows R, G, B: the weights of the bands.
    matrix: Any
    #: One factor per band first, such as that of its zero point.
    gains: list[float] | None
    #: Then the sky is subtracted, and the band divided by its noise, both
    #: ``(B, C, 1, 1)``, so that ADU scale and pedestal do not paint colour.
    sky: torch.Tensor | None = None
    noise: torch.Tensor | None = None

    def scaled(self, stack: torch.Tensor) -> torch.Tensor:
        """The bands before their colours are mixed."""
        # Keep NaN through stats / equalize so mosaic holes are not a fake sky
        # floor (zero-fill made HiPS footprints look filled and washed-out).
        # Out of place: never mutate a caller's tensor that came through as-is.
        stack = torch.where(_finite(stack), stack, float("nan"))
        if self.gains is not None:
            # One Python-float scale per band (no host-to-device copy).
            planes = [stack[:, c] * gain for c, gain in enumerate(self.gains)]
            stack = torch.stack(planes, dim=1)
        if self.sky is not None:
            stack = stack - self.sky
        return stack if self.noise is None else stack / self.noise

    def linear(self, stack: torch.Tensor) -> torch.Tensor:
        """``(B, H, W, 3)`` linear RGB."""
        stack = self.scaled(stack)
        # An explicit sum over the (<= 7) bands rather than a matmul: the
        # accumulation order then never depends on the batch size, so an image
        # mixes bit-identically alone or inside a batch.
        rows = []
        for r in range(3):
            acc = stack[:, 0] * self.matrix[r][0]
            for c in range(1, int(stack.shape[1])):
                acc = acc + stack[:, c] * self.matrix[r][c]
            rows.append(acc)
        return torch.stack(rows, dim=-1)

    def shown(
        self,
        bands: list[torch.Tensor],
        black: torch.Tensor,
        stretch: torch.Tensor,
        saturation: float,
    ) -> torch.Tensor | None:
        """:func:`_shown` of all pixels, in one pass of _native. ``None`` if the
        bands are not in the memory of the CPU."""
        if not _is_plain(*bands, black, stretch, self.sky, self.noise):
            return None
        rows = [[float(weight) for weight in row] for row in self.matrix]
        images = range(int(black.numel()))
        ones = [[1.0] * len(rows[0]) for _ in images]
        noise = ones if self.noise is None else self.noise.flatten(1).tolist()
        zeros = [[0.0] * len(rows[0]) for _ in images]
        sky = zeros if self.sky is None else self.sky.flatten(1).tolist()
        gains = self.gains or ones[0]
        factors, offsets = [], []
        for i, dark in enumerate(black.flatten().tolist()):
            for row in rows:
                weights = [weight / n for weight, n in zip(row, noise[i])]
                factors += [weight * gain for weight, gain in zip(weights, gains)]
                skies = (weight * level for weight, level in zip(weights, sky[i]))
                offsets.append(-sum(skies) - dark)
        planes = [band.contiguous() for band in bands]
        stretches = stretch.flatten().tolist()
        return _native.mixed_rgb(
            planes, factors, offsets, stretches, _RGB_Q, saturation
        )


def _mix_for(
    sample: torch.Tensor,
    weights: Any | None,
    zeropoints: Sequence[float] | None,
    calibrated: bool,
) -> _Mix:
    """The mix for the bands with this *sample* ``(B, C, h, w)`` of pixels."""
    channels = int(sample.shape[1])
    gains = None
    if zeropoints is not None:
        zps = [float(z) for z in zeropoints]
        if len(zps) != channels:
            raise ValueError(
                f"zeropoints length must equal number of bands ({channels}), got {len(zps)}"
            )
        gains = [10.0 ** (-0.4 * (zp - _RGB_NMGY_ZP)) for zp in zps]
    matrix: Any
    if weights is None:
        # Python floats: no host-to-device copy of the default mix.
        matrix = _SCARLET_MAPS[channels]
    else:
        matrix = torch.as_tensor(weights, dtype=sample.dtype, device=sample.device)
        if tuple(matrix.shape) != (3, channels):
            raise ValueError(
                f"weights must have shape (3, {channels}), got {tuple(matrix.shape)}"
            )
    mix = _Mix(matrix, gains)
    if calibrated or sample.numel() == 0:
        return mix
    med, mad, _lo, _hi = _image_stats(mix.scaled(sample))
    return mix._replace(sky=med, noise=torch.where(mad > 0.0, mad, 1.0))


def _stretch_for_target(i_ref: torch.Tensor, target: float, q: float) -> torch.Tensor:
    """Lupton stretch so ``f(i_ref) ≈ target`` (``f`` = asinh mapping).

    Elementwise over *i_ref*; 1.0 wherever the reference is not a finite
    positive intensity.
    """
    frac = 0.1
    slope = frac / math.asinh(frac * q)
    goal = min(max(target, 1e-4), 0.99)
    denom = math.sinh(goal / slope)
    stretch = q * i_ref / denom
    ok = (
        (i_ref > 0.0)
        & torch.isfinite(i_ref)
        & torch.isfinite(stretch)
        & (stretch > 0.0)
        & (denom > 0.0)
    )
    return torch.where(ok, stretch, torch.ones_like(stretch))


def _srgb_oetf(linear: torch.Tensor) -> torch.Tensor:
    linear = torch.clamp(linear, 0.0, 1.0)
    low = linear * 12.92
    high = 1.055 * torch.pow(linear.clamp(min=0.0), 1.0 / 2.4) - 0.055
    return torch.where(linear <= 0.0031308, low, high)


def _apply_saturation(rgb: torch.Tensor, saturation: float) -> torch.Tensor:
    if saturation == 1.0:
        return rgb
    luma = (
        0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    ).unsqueeze(-1)
    return luma + float(saturation) * (rgb - luma)


def rgb(
    *bands: Any,
    brightness: float = 0.15,
    saturation: float = 2.0,
    scene: str = "auto",
    weights: Any | None = None,
    calibrated: bool = False,
    zeropoints: Sequence[float] | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Auto RGB from 1–7 aligned bands (shortest wavelength first).

    Parameters
    ----------
    bands :
        One ``(H, W)`` image, one ``(C, H, W)`` cube with ``C`` in 1..7, or
        1–7 separate ``(H, W)`` tensors. Order is **blue → red**
        (``rgb(g, r, i)``), unlike :func:`lupton_rgb` which is reddest first.
        A batch -- one ``(B, C, H, W)`` tensor, or separate ``(B, H, W)``
        bands -- returns ``(B, H, W, 3)``, every image scaled on its own
        statistics exactly as if it were passed alone, in one pass.
    brightness :
        Display value of sky + 1σ on empty fields (default ``0.15``).
    saturation :
        STIFF-style chroma boost around luma. ``1`` is photometric.
    scene :
        ``"empty"``, ``"filled"``, or ``"auto"`` (median in the 0.5–99.5
        percentile span; filled when that fraction exceeds 0.22), decided
        per image.
    weights :
        Optional ``(3, C)`` mix (rows R, G, B). Default is scarlet's map.
    calibrated :
        If true, bands are already on one flux scale; skip per-band
        sky-median subtract and MAD equalize. Implied when ``zeropoints``
        is set.
    zeropoints :
        AB magnitude of 1 count per band. Converted to nanomaggies with
        ``counts * 10**(-0.4*(zp - 22.5))``.
    dtype :
        Cast the returned image to this dtype (math stays in the working
        dtype). Use ``torch.float32`` when the preview feeds a network. Must
        be a floating dtype — integer requests raise ``TypeError``.

    Returns
    -------
    Tensor
        Display-referred ``(H, W, 3)`` (or ``(B, H, W, 3)``) in ``[0, 1]``
        after sRGB OETF.
    """
    if brightness <= 0.0 or brightness >= 1.0:
        raise ValueError(f"brightness must be in (0, 1), got {brightness}")
    if saturation < 0.0:
        raise ValueError(f"saturation must be >= 0, got {saturation}")
    if scene not in ("auto", "empty", "filled"):
        raise ValueError(f"scene must be 'auto', 'empty', or 'filled', got {scene!r}")
    _require_float_dtype(dtype)

    planes, batched = _as_bands(*bands)
    # All statistics come from a sample of the pixels.
    sample = _joined([_subsample(plane) for plane in planes])
    use_calibrated = bool(calibrated) or zeropoints is not None
    mix = _mix_for(sample, weights, zeropoints, use_calibrated)
    if sample.numel() == 0:
        images, height, width = int(sample.shape[0]), *planes[0].shape[-2:]
        out = sample.new_zeros((images, int(height), int(width), 3))
        out = out if batched else out[0]
        return out if dtype is None else out.to(dtype)

    luma = mix.linear(sample).mean(dim=-1)
    med, mad, p_lo, p_hi = _image_stats(luma)  # (B, 1, 1) each
    span = p_hi - p_lo
    frac = torch.where(span > 0.0, (med - p_lo) / span, torch.ones_like(span))

    p90 = _quantile(luma, 0.90, (-2, -1))
    p90_sigma = torch.where(torch.isfinite(p90), p90, torch.zeros_like(p90))
    object_span_sigmas = torch.where(
        mad > 0.0, (p90_sigma - med) / torch.where(mad > 0.0, mad, 1.0), 0.0
    )
    if scene == "filled":
        filled = torch.ones_like(med, dtype=torch.bool)
    elif scene == "empty":
        filled = torch.zeros_like(med, dtype=torch.bool)
    else:
        filled = (frac > _RGB_FILLED_FRAC) | (
            object_span_sigmas > _RGB_OBJECT_SPAN_SIGMAS
        )

    # Filled scenes anchor the stretch near the bright structure (p90), not
    # the top quantile of the whole range: for extreme dynamic ranges
    # (Jupiter disks, saturated cores) p99.5 sits deep in the
    # asinh-saturated zone and every extended pixel clips.
    anchor = torch.maximum(
        torch.maximum(p90_sigma - p_lo.clamp_min(0.0), mad),
        torch.full_like(mad, 1e-12),
    )
    stretch_filled = _stretch_for_target(anchor, _RGB_FILLED_TARGET, _RGB_Q)
    i_ref = (_RGB_BLACK_MAD * mad) + (_MAD_SCALE * mad)
    stretch_empty = _stretch_for_target(
        i_ref.clamp_min(1e-12), float(brightness), _RGB_Q
    )
    black = torch.where(filled, p_lo, med - _RGB_BLACK_MAD * mad)
    stretch = torch.where(filled, stretch_filled, stretch_empty)

    done = mix.shown(planes, black, stretch, float(saturation))
    if done is None:
        linear = mix.linear(_joined(planes)).unbind(-1)
        done = _by_pixel(_shown, *linear, black, stretch, float(saturation))
    out = done if batched else done[0]
    return out if dtype is None else out.to(dtype)


def _shown(
    red: torch.Tensor,
    green: torch.Tensor,
    blue: torch.Tensor,
    black: torch.Tensor,
    stretch: torch.Tensor,
    saturation: float,
) -> torch.Tensor:
    """Linear channels as a screen shows them: ``(..., 3)`` in ``[0, 1]``."""
    shifted = (torch.clamp(band - black, min=0.0) for band in (red, green, blue))
    r, g, b = (torch.nan_to_num(s, nan=0.0, posinf=0.0) for s in shifted)
    mapped = _apply_saturation(_lupton_map(r, g, b, _RGB_Q, stretch), saturation)
    return _srgb_oetf(torch.clamp(mapped, 0.0, 1.0))


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = binascii.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def _tensor_bytes(t: torch.Tensor) -> bytes:
    """Raw bytes of a contiguous CPU tensor in one copy (stdlib only).

    ``bytes(t.untyped_storage())`` iterates element by element in Python and
    dominated PNG export (~100 s for a 3000x3000 RGB).
    """
    t = t.contiguous()
    return ctypes.string_at(t.data_ptr(), t.numel() * t.element_size())


def write_rgb_image(path: str, rgb: torch.Tensor) -> None:
    """Write RGB float image as PNG (stdlib only; no Pillow / NumPy import)."""
    if rgb.dim() != 3 or int(rgb.shape[-1]) != 3:
        raise ValueError("rgb must have shape (H, W, 3)")
    height, width, _ = map(int, rgb.shape)
    if height == 0 or width == 0:
        raise ValueError(f"cannot write an empty {height}x{width} image as PNG")
    flat = (
        torch.nan_to_num(torch.clamp(rgb, 0.0, 1.0), nan=0.0)
        .mul(255.0)
        .round()
        .to(dtype=torch.uint8)
        .cpu()
        .contiguous()
        .reshape(-1)
    )
    row_bytes = width * 3
    rows = flat.reshape(height, row_bytes)
    scanlines = torch.cat(
        (torch.zeros(height, 1, dtype=torch.uint8), rows), dim=1
    ).contiguous()
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(_tensor_bytes(scanlines), level=6))
        + _png_chunk(b"IEND", b"")
    )
    from .._io_engine._file_ops import atomic_write_target

    # Temp-then-rename: a failed write never truncates an existing PNG.
    with atomic_write_target(os.fspath(path), True, gzip_gz=False) as temp_path:
        with open(temp_path, "wb") as handle:
            handle.write(png)
