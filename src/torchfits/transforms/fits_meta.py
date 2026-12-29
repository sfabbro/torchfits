from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, cast

import torch
from torchfits import _native

from .base import FITSTransform, PayloadView
from .helpers import _amin_amax, _by_pixel, _is_plain, _ThreadedAttr
from .state import (
    SCALABLE,
    DataState,
    as_state,
    check_state,
    set_state,
    stamp_state,
)


def _in_float64(
    x: torch.Tensor, scale: float, zero: float, tnull: int | None = None
) -> torch.Tensor | None:
    """``x.double() * scale + zero`` for a column in the memory of the CPU, and
    NaN where it is *tnull*. ``None`` for any other column."""
    if not _is_plain(x) or x.dtype == torch.uint64:
        return None
    out: torch.Tensor | None = _native.scaled_back(
        x.contiguous(), scale, zero, none=tnull, is_strict=False, wide=True
    )
    return out


def _table_linear_apply(x: torch.Tensor, scale: float, zero: float) -> torch.Tensor:
    """Compute ``TSCAL * x + TZERO`` at the reader's table convention.

    ``table.read_torch`` delivers TSCAL/TZERO columns computed in **float64**
    (integer codes above 2**24 stay exact); hand-built column dicts must replay
    that bit-for-bit or they disagree with reader output. The scaling of an
    image stays in float32 (:class:`FITSHeaderScale`) — the two readers'
    conventions really do differ.
    """
    out = _in_float64(x, scale, zero)
    return x.double() * scale + zero if out is None else out


def _table_linear_remove(x: torch.Tensor, scale: float, zero: float) -> torch.Tensor:
    """Compute ``(x - zero) / TSCAL`` — inverse of :func:`_table_linear_apply`."""
    return _by_pixel(lambda part: (part.double() - zero) / scale, x)


def _require_columns(x: Any, who: str) -> Any:
    """Column transforms act on ``{column: tensor}`` dicts only."""
    if not isinstance(x, dict):
        raise TypeError(
            f"{who} expects a dict of column tensors (like table.read_torch "
            f"output), got {type(x)}"
        )
    return x


def _read_image_header(
    path: str, hdu: int | str | tuple[str, int]
) -> Mapping[str, object]:
    """The header of an image, whose cards show a repeated BSCALE/BZERO.

    It has the cards that are in the file, since those of a compressed image are read
    by other rules.

    An unreadable file or a missing HDU raises (a ``RuntimeError``), never an
    identity scaling.
    """
    import torchfits

    try:
        return torchfits.read_header(path, hdu, decompress=False)
    except OSError as exc:
        if isinstance(exc, RuntimeError):
            raise
        raise RuntimeError(str(exc)) from exc


def _is_compressed_image(header: Mapping[str, object]) -> bool:
    """The header of a tile-compressed image HDU (``ZIMAGE = T``)."""
    zimage = header.get("ZIMAGE")
    return zimage is True or (
        isinstance(zimage, str) and zimage.strip().upper() in {"T", "TRUE"}
    )


def _image_bitpix(header: Mapping[str, object]) -> int:
    """BITPIX of the image the read returns: a tile-compressed HDU's own
    BITPIX (8) is its table's, the image's is ``ZBITPIX``."""
    compressed = _is_compressed_image(header) and "ZBITPIX" in header
    value: Any = header.get("ZBITPIX" if compressed else "BITPIX", -32)
    return int(value)


def _image_scale(header: Mapping[str, object], where: str = "") -> tuple[float, float]:
    """BSCALE and BZERO as the image read applies them to stored values.

    The read takes a card as CFITSIO does (``scale_card_number``): an empty
    BSCALE is 0, and a tile-compressed HDU (``ZIMAGE = T``) also reads a
    logical and a number in quotes. Any other card that is no number to it
    (``BSCALE = F``, a quoted ``'2.0'``) counts as the card's default there,
    which a transform built from the card would not apply: that raises
    ``ValueError`` (*where* names the file in the message). Of a repeated
    name it takes the card the read does (``scale_card_values``).
    """
    from .._hdu.dataview import ABSENT, scale_card_number, scale_card_values

    compressed = _is_compressed_image(header)
    cards = scale_card_values(header, compressed=compressed)
    pair = []
    for (name, default), raw in zip((("BSCALE", 1.0), ("BZERO", 0.0)), cards):
        number = (
            default if raw is ABSENT else scale_card_number(raw, compressed=compressed)
        )
        if number is None:
            shown = ("T" if raw else "F") if isinstance(raw, bool) else repr(raw)
            raise ValueError(
                f"header keyword {name}={shown}{where} is not numeric (the image "
                f"read applies {name} = {default:g} for it)"
            )
        pair.append(number)
    return pair[0], pair[1]


class FITSHeaderScale(FITSTransform):
    """Apply or remove BSCALE/BZERO scaling using FITS header keywords.

    ``forward`` applies the scaling tensor → physical (BSCALE * tensor + BZERO).
    ``inverse`` removes it: (physical − BZERO) / BSCALE.

    .. warning::
       This transform expects **stored** (unscaled) values. ``read_tensor``
       already applies BSCALE/BZERO by default, so applying this to its output
       would scale twice. Read with ``raw_scale=True`` for stored codes, or use
       :class:`FITSHeaderNormalize`, which is written for physical values.
       A payload that explicitly declares ``state="physical"`` is rejected.

    Parameters
    ----------
    bscale : float
        FITS BSCALE keyword value.  Default 1.0.  Must be non-zero (a zero
        scale flattens ``forward`` and makes ``inverse`` NaN).
    bzero : float
        FITS BZERO keyword value.  Default 0.0.
    state : str or DataState or None
        Declared state of the ``forward()`` input, when it is not carried by a
        payload. A payload that carries its own state must agree with it;
        ``inverse()`` inputs are validated against the state ``forward()``
        produced instead.

    Example
    -------
    >>> header = {"BSCALE": 0.5, "BZERO": 100.0}
    >>> scaler = FITSHeaderScale.from_header(header)
    >>> physical = scaler(raw_counts)   # raw stored codes → physical
    >>> raw = scaler.inverse(physical)  # physical → stored codes
    """

    expects = frozenset({DataState.STORED})
    produces = DataState.PHYSICAL
    strict_inverse_state = True
    propagates_ivar = True

    def __init__(
        self,
        bscale: float = 1.0,
        bzero: float = 0.0,
        *,
        state: DataState | str | None = None,
    ) -> None:
        self.bscale = float(bscale)
        # A zero scale is the only divisor in the package with no floor:
        # forward() collapses the frame to ``bzero`` and inverse() computes
        # ``(x - bzero) / 0`` -- NaN for every pixel -- with no error.
        # AffineTransform already refuses ``scale=0`` for exactly this reason.
        if self.bscale == 0.0:
            raise ValueError(f"FITSHeaderScale bscale must be non-zero, got {bscale!r}")
        self.bzero = float(bzero)
        self.state = as_state(state)

    @classmethod
    def from_header(
        cls, header: dict[str, object], *, state: DataState | str | None = None
    ) -> FITSHeaderScale:
        """Construct from a FITS header dict-like object.

        BSCALE/BZERO are read as the image read takes them; a card that is
        no number to it (``BSCALE = F``, a quoted ``'2.0'``) raises
        :class:`ValueError`.
        """
        bscale, bzero = _image_scale(header)
        return cls(bscale=bscale, bzero=bzero, state=state)

    @classmethod
    def from_path(
        cls,
        path: str,
        hdu: int | str | tuple[str, int] = 0,
        *,
        state: DataState | str | None = None,
    ) -> FITSHeaderScale:
        """Construct from the HDU's header (``read_header``, cached).

        Absent BSCALE/BZERO cards default to 1.0 / 0.0 (the FITS standard);
        IO failures and non-numeric keyword values (see :meth:`from_header`)
        raise instead of silently producing an identity scaler.
        """
        header = _read_image_header(path, hdu)
        bscale, bzero = _image_scale(header, f" in {path}")
        return cls(bscale=bscale, bzero=bzero, state=state)

    def forward(self, x: Any, mask: torch.Tensor | None = None) -> Any:
        identity = self.bscale == 1.0 and self.bzero == 0.0
        if identity:
            # The view() path below validates the state once itself.
            check_state(x, self.expects, type(self).__name__, state=self.state)
        # The FITSTransform wrapper also stamps the produced state; stamping
        # here as well keeps a scaled payload from passing as STORED to a
        # second forward(), the silent double-scaling this class guards.
        if identity:
            return stamp_state(x, self.produces)
        # Bare tensors take the same path: a mask (or a non-finite value)
        # means no data whatever the container.
        view = self._wide(self.view(x, mask=mask, state=self.state))
        return stamp_state(view.scaled_back(self.bscale, self.bzero), self.produces)

    def inverse(self, x: Any, mask: torch.Tensor | None = None) -> Any:
        # No state= prior here: the prior describes forward() inputs, while an
        # inverse() input carries whatever forward() produced. Injecting the
        # forward prior would reject the transform's own output.
        identity = self.bscale == 1.0 and self.bzero == 0.0
        if identity:
            return stamp_state(x, DataState.STORED)
        view = self._wide(self.view(x, mask=mask, expects=None))
        return stamp_state(view.scaled(self.bzero, self.bscale), DataState.STORED)

    @staticmethod
    def _wide(view: PayloadView) -> PayloadView:
        """float64/int64 compute in float64, everything else in float32;
        float16/bfloat16 are cast back. Integers become float and **stay**
        float: squeezing physical values back into the storage dtype wraps
        around (BZERO=32768 on int16 overflows to negative) and truncates
        fractional BSCALE."""
        if view.flux.dtype == torch.int64:
            view.flux = view.flux.double()
        return view

    def __repr__(self) -> str:
        state = self.state.value if self.state is not None else None
        return (
            f"FITSHeaderScale(bscale={self.bscale}, bzero={self.bzero}, "
            f"state={state!r})"
        )


class FITSScaleColumns(FITSTransform):
    """Apply or remove TSCAL/TZERO scaling to table column tensors.

    Reads TSCAL and TZERO keywords for each column from a FITS table header
    and applies ``physical = TSCAL * stored + TZERO``.  Columns with default
    values (TSCAL=1.0, TZERO=0.0) are passed through unchanged.  Scaling
    computes in **float64**, matching ``table.read_torch``'s table convention
    bit-for-bit (the image convention of :class:`FITSHeaderScale` is float32).

    ``forward`` applies scaling: stored → physical.
    ``inverse`` removes it: ``(physical - TZERO) / TSCAL``.

    .. warning::
       Expects **stored** column values. ``table.read_torch`` already returns
       physical values (TSCAL/TZERO applied), so guard with ``state="stored"``
       semantics: the transform only acts on data that has not been scaled yet.

    Parameters
    ----------
    scales : dict[str, tuple[float, float]]
        Mapping of column name → (TSCAL, TZERO).  A zero TSCAL is rejected
        (it makes ``inverse`` NaN for that column).
    state : str or DataState or None
        Declared state of the ``forward()`` input, when it is not carried by a
        payload. A payload that carries its own state must agree with it;
        ``inverse()`` inputs are validated against the state ``forward()``
        produced instead.
    """

    expects = frozenset({DataState.STORED})
    produces = DataState.PHYSICAL
    strict_inverse_state = True
    propagates_ivar = True

    def __init__(
        self,
        scales: dict[str, tuple[float, float]],
        *,
        state: DataState | str | None = None,
    ) -> None:
        self.scales: dict[str, tuple[float, float]] = {
            name: (float(ts), float(tz))
            for name, (ts, tz) in scales.items()
            if ts != 1.0 or tz != 0.0
        }
        # Same degenerate divisor as FITSHeaderScale.bscale: TSCAL=0 makes
        # forward() write a constant column and inverse() return NaN for it.
        for name, (ts, _tz) in self.scales.items():
            if ts == 0.0:
                raise ValueError(
                    f"FITSScaleColumns TSCAL for column {name!r} must be "
                    f"non-zero, got {ts!r}"
                )
        self.state = as_state(state)

    @classmethod
    def from_header(
        cls, header: dict[str, object], *, state: DataState | str | None = None
    ) -> FITSScaleColumns:
        """Construct from a FITS table header dict-like object."""
        from ..fits_schema import iter_table_columns  # noqa: PLC0415

        scales: dict[str, tuple[float, float]] = {}
        for col in iter_table_columns(header):
            tscal = float(col.tscal) if col.tscal is not None else 1.0
            tzero = float(col.tzero) if col.tzero is not None else 0.0
            scales[col.name] = (tscal, tzero)
        return cls(scales, state=state)

    def forward(
        self, x: dict[str, torch.Tensor], mask: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        x = _require_columns(x, type(self).__name__)
        check_state(x, self.expects, type(self).__name__, state=self.state)
        if not self.scales:
            return cast("dict[str, torch.Tensor]", stamp_state(x, self.produces))
        out = dict(x)
        for name, (tscal, tzero) in self.scales.items():
            if name not in out:
                continue
            # Functional ops: never mutate the caller's tensor.
            out[name] = _table_linear_apply(out[name], tscal, tzero)
        return cast("dict[str, torch.Tensor]", stamp_state(out, self.produces))

    def inverse(
        self, x: dict[str, torch.Tensor], mask: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        # The inverse wrapper has already returned a payload declaring any
        # state but the produced one (FITSTransform._wrap_inverse).
        x = _require_columns(x, type(self).__name__)
        if not self.scales:
            return cast("dict[str, torch.Tensor]", stamp_state(x, DataState.STORED))
        out = dict(x)
        for name, (tscal, tzero) in self.scales.items():
            if name not in out:
                continue
            out[name] = _table_linear_remove(out[name], tscal, tzero)
        return cast("dict[str, torch.Tensor]", stamp_state(out, DataState.STORED))

    def __repr__(self) -> str:
        items = ", ".join(
            f"{n!r}: ({ts}, {tz})" for n, (ts, tz) in sorted(self.scales.items())
        )
        return f"FITSScaleColumns({{{items}}})"


def _integer_sentinel(dtype: torch.dtype, tnull: Any) -> int | None:
    """The integer of this *dtype* that *tnull* means.

    A sentinel that is not an integer, or lies outside the dtype's range,
    matches no cell: comparing it in the column's dtype would wrap it onto a
    valid code (32768 onto int16 -32768, 256 onto uint8 0).
    """
    if isinstance(tnull, int):
        code = tnull
    else:
        number = float(tnull)
        if not math.isfinite(number) or number != int(number):
            return None
        code = int(number)
    if dtype == torch.bool:
        return code
    info = torch.iinfo(dtype)
    return code if info.min <= code <= info.max else None


class TNullToNan(FITSTransform):
    """Replace FITS TNULL sentinel values with NaN.

    Reads TNULL keywords from a FITS table header and replaces the
    corresponding sentinel values in each tensor column with NaN.
    Integer columns are promoted to float64 so NaN can be represented and the
    surrounding codes stay exact — the same convention ``table.read_torch``
    uses for its NaN-carrying columns. Floating columns keep their dtype.
    The sentinel comparison runs in the column's own dtype first, so valid
    rows that round onto the sentinel in a narrower float cannot be NaNed.

    .. note::
       The table reader already turns TNULL into missing values, so this is a
       **stored**-state utility for hand-built column dicts or foreign readers.

    Parameters
    ----------
    nulls : dict[str, float or int]
        Mapping of column name → TNULL value.
    """

    expects = frozenset({DataState.STORED})

    def __init__(
        self,
        nulls: dict[str, Any],
        *,
        state: DataState | str | None = None,
    ) -> None:
        self.nulls: dict[str, Any] = {}
        for name, value in nulls.items():
            float(value)  # reject non-numeric sentinels at construction
            self.nulls[name] = value
        self.state = as_state(state)

    @classmethod
    def from_header(
        cls, header: dict[str, object], *, state: DataState | str | None = None
    ) -> TNullToNan:
        """Construct from a FITS table header dict-like object.

        The sentinels are the stored values of the columns' nulls, compared
        before ``TSCALn`` / ``TZEROn``, like the tensors this transform
        expects: the header's ``TNULLn`` cards as written, and in an ASCII
        table what ``read_torch`` gives an integer field's null -- its
        ``TNULLn`` is the null fields' text, such as 'NULL', which raised
        ``ValueError`` here (a floating-point field's null is NaN already).
        """
        from ..fits_schema import stored_null_map  # noqa: PLC0415

        return cls(stored_null_map(header), state=state)

    def forward(
        self, x: dict[str, torch.Tensor], mask: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        _require_columns(x, type(self).__name__)
        check_state(x, self.expects, type(self).__name__, state=self.state)
        if not self.nulls:
            return x
        out = dict(x)
        for name, tnull in self.nulls.items():
            if name not in out:
                continue
            val = out[name]
            # Sentinel comparison runs in the column's own dtype: promoting
            # first rounds int32/int64 codes into each other (float32 has a
            # 24-bit mantissa) and would NaN valid rows that round onto the
            # sentinel — or miss the sentinel itself.
            if val.dtype.is_floating_point or val.dtype.is_complex:
                is_null = val.eq(float(tnull))
            else:
                # Reader convention: NaN-carrying table columns are float64,
                # keeping integer codes exact up to 2**53.
                code = _integer_sentinel(val.dtype, tnull)
                clean = _in_float64(val, 1.0, 0.0, code)
                if clean is not None:
                    out[name] = clean
                    continue
                is_null = torch.zeros_like(val, dtype=torch.bool)
                if code is not None:
                    is_null = val.eq(code)
                val = val.double()
            nan = torch.full((), float("nan"), dtype=val.dtype, device=val.device)
            out[name] = torch.where(is_null, nan, val)
        return out

    def inverse(
        self, x: dict[str, torch.Tensor], mask: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        raise RuntimeError(
            "TNullToNan.inverse() is not available — null replacement is lossy."
        )

    def __repr__(self) -> str:
        items = ", ".join(f"{n!r}: {v}" for n, v in sorted(self.nulls.items()))
        return f"TNullToNan({{{items}}})"


class FITSHeaderNormalize(FITSTransform):
    """Auto-detect and apply normalization from FITS header keywords.

    Inspects BITPIX (``ZBITPIX`` of a tile-compressed HDU), BSCALE, and
    BZERO to determine the best normalization strategy:

    - **Integer types** (BITPIX 8/16/32): scales to [0, 1] using the
      integer range, optionally compensating for BZERO offset.
    - **Float types** (BITPIX -32/-64): applies no scaling by default
      (floats are already in physical units).  Set *scale_floats=True*
      to normalize to [0, 1] via min-max.

    ``inverse`` reverses the normalization using the cached parameters.

    This transform is written for **physical** values — the shape of
    ``read_tensor``'s output, including the unsigned-convention case where it
    returns ``uint16``/``uint32`` directly. It rescales flux, so it accepts
    every state except ``CONTINUUM_NORMALIZED`` (see ``SCALABLE``).

    Inverse limits computed by ``forward`` (``scale_floats=True`` on float
    headers) are cached **per thread**: one instance is safe to share across
    ``-J`` worker threads, but ``inverse()`` must run on the thread whose
    ``forward()`` produced its input.

    Parameters
    ----------
    header : dict
        FITS header dict-like with BITPIX, BSCALE, BZERO keywords.
    scale_floats : bool
        If True, min-max normalize floating-point data.  Default False.
    """

    expects = SCALABLE
    produces: DataState | None = DataState.NORMALIZED
    strict_inverse_state = True

    # BITPIX → (dtype, signed, bits)
    _BITPIX_MAP: dict[int, tuple[torch.dtype, bool, int]] = {
        8: (torch.uint8, False, 8),
        16: (torch.int16, True, 16),
        32: (torch.int32, True, 32),
        64: (torch.int64, True, 64),
        -32: (torch.float32, False, 32),
        -64: (torch.float64, False, 64),
    }

    # forward() limits for the scale_floats path: per-(instance, thread)
    # storage so one instance stays correct under -J worker threads, __call__
    # never mutates instance state, and instances stay picklable (the cache is
    # transient and intentionally not pickled — a fresh worker re-runs
    # forward()).
    _fit_range = _ThreadedAttr()

    def __init__(
        self, header: Mapping[str, object], scale_floats: bool = False
    ) -> None:
        self.bitpix = _image_bitpix(header)
        self.bscale, self.bzero = _image_scale(header)
        self.scale_floats = bool(scale_floats)

        info = self._BITPIX_MAP.get(self.bitpix)
        self._is_integer = info is not None and info[1]
        self._is_unsigned = info is not None and not info[1] and self.bitpix > 0
        self._bits = info[2] if info else 32
        # Header-derived physical range — a per-header constant, immutable
        # after construction.
        self._in_range: tuple[float, float] | None = None
        # A float header without scale_floats is an identity pass: it does not
        # normalize anything, so it must not relabel the payload.
        self.produces = (
            DataState.NORMALIZED
            if (self._is_integer or self._is_unsigned or self.scale_floats)
            else None
        )

        # Pre-compute the physical value range for integer types
        if self._is_integer:
            raw_min = -(2 ** (self._bits - 1))
            raw_max = (2 ** (self._bits - 1)) - 1
            phys_min = raw_min * self.bscale + self.bzero
            phys_max = raw_max * self.bscale + self.bzero
            self._in_range = (phys_min, phys_max)
        elif self._is_unsigned and self.bitpix == 8:
            phys_min = self.bzero
            phys_max = 255.0 * self.bscale + self.bzero
            self._in_range = (phys_min, phys_max)

    @classmethod
    def from_path(
        cls,
        path: str,
        hdu: int | str | tuple[str, int] = 0,
        *,
        scale_floats: bool = False,
    ) -> FITSHeaderNormalize:
        """Construct from the HDU's header (``read_header``, cached).

        Absent BSCALE/BZERO cards default to 1.0 / 0.0 (the FITS standard);
        IO failures and non-numeric keyword values (see
        :meth:`FITSHeaderScale.from_header`) raise instead of silently
        producing an identity normalization.
        """
        header = _read_image_header(path, hdu)
        _image_scale(header, f" in {path}")  # names the file in the error
        return cls(header, scale_floats=scale_floats)

    def forward(self, x: Any, mask: torch.Tensor | None = None) -> Any:
        view = self.view(x, mask=mask)
        flux = view.flux
        if self._is_integer or self._is_unsigned:
            vmin, vmax = self._in_range  # type: ignore[misc]
            if vmax == vmin:
                return stamp_state(view.replace(torch.zeros_like(flux)), self.produces)
            # float32 mantissa is 24 bits: int32/int64 counts above 2**24
            # round, so the [0, 1] map collapses neighboring integers.
            if not flux.dtype.is_floating_point and flux.element_size() >= 4:
                xf = flux.double()
            elif flux.dtype in (torch.float16, torch.bfloat16):
                xf = flux.float()  # returned in the input dtype by replace()
            else:
                xf = flux
            span = vmax - vmin
            out = (xf - vmin) / span
            return stamp_state(
                view.replace(out, ivar=self.divide_ivar(view.ivar, span)),
                self.produces,
            )
        if self.scale_floats:
            # Tensor limits (no read-back to the host): a frame with no
            # valid pixel comes back all-NaN, a constant one as zeros.
            vmin, vmax = _amin_amax(
                flux, tuple(range(flux.ndim)), mask=view.effective_mask(mask)
            )
            self._fit_range = (vmin, vmax)
            finite = torch.isfinite(vmin) & torch.isfinite(vmax)
            constant = vmax == vmin
            usable = finite & ~constant
            span = torch.where(usable, vmax - vmin, torch.ones_like(vmin))
            low = torch.where(usable, vmin, torch.zeros_like(vmin))
            # (A missing pixel would make NaN of the gradients of both limits.)
            seen = torch.where(torch.isfinite(flux), flux, low)
            out = (seen - low) / span
            out = torch.where(constant, torch.zeros_like(out), out)
            out = torch.where(finite, out, torch.full_like(out, float("nan")))
            return stamp_state(
                view.replace(out, ivar=self.divide_ivar(view.ivar, span)),
                self.produces,
            )
        # Float types, no scaling requested — identity. ``produces`` is None
        # for this case (see __init__), so an identity pass does not relabel.
        return x

    def inverse(self, x: Any, mask: torch.Tensor | None = None) -> Any:
        if not (self._is_integer or self._is_unsigned or self.scale_floats):
            return x
        limits = self._in_range if self._in_range is not None else self._fit_range
        if limits is None:
            raise RuntimeError(
                "FITSHeaderNormalize.inverse() requires a prior forward() pass "
                "on this thread when scale_floats=True."
            )
        view = self.view(x, mask=mask, expects=None)
        vmin, vmax = limits
        span = vmax - vmin
        out = view.flux * span + vmin
        # A zero span (BSCALE 0, or a constant frame) sent every pixel to one
        # value and left ivar as it was: give back the zero point, and the
        # ivar unscaled, as forward() did (no division by zero).
        ivar_span: Any
        if torch.is_tensor(span):
            usable = torch.isfinite(span) & (span != 0)
            ivar_span = torch.where(usable, span, torch.ones_like(span))
        else:
            ivar_span = span if span != 0 else 1.0
        # Undoing a normalization cannot claim any particular state; drop the
        # declared one rather than leaving a stale "normalized" label behind.
        return set_state(
            view.replace(out, ivar=self.scale_ivar(view.ivar, ivar_span)), None
        )

    def __repr__(self) -> str:
        return (
            f"FITSHeaderNormalize(bitpix={self.bitpix}, "
            f"bscale={self.bscale}, bzero={self.bzero}, "
            f"scale_floats={self.scale_floats})"
        )
