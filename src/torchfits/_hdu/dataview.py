"""Lazy data accessor for image/cube HDUs and BITPIX-to-dtype mapping."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterator
from functools import cache, partial
from typing import TYPE_CHECKING, Any, Tuple, cast

from ..header_parser import _parse_fits_number
from .header import Header
from .open_file import OpenFile, read_of
from .._numpy import tensor_array

if TYPE_CHECKING:
    import torch
    from torch import Tensor


def _torch() -> Any:
    """Resolve PyTorch lazily.

    Importing it costs about a second, and ``DataView`` is reachable from
    metadata-only paths (``torchfits.open`` on an image), so it must not be
    imported at module scope.
    """
    import torch

    return torch


# Storage BITPIX -> dtype *name*.  Names instead of ``torch.dtype`` objects so
# building this table does not force the import; ``bitpix_to_dtype`` resolves
# them on access.
_BITPIX_TO_KIND: dict[int, str] = {
    8: "uint8",
    16: "int16",
    32: "int32",
    64: "int64",
    -32: "float32",
    -64: "float64",
}


@cache
def _dtype(name: str) -> torch.dtype:
    """Resolve a torch dtype by name, importing torch on first use."""
    return cast("torch.dtype", getattr(_torch(), name))


def bitpix_to_dtype(bitpix: int) -> torch.dtype | None:
    """Return the torch dtype tag for a storage BITPIX, or ``None`` if unknown."""
    kind = _BITPIX_TO_KIND.get(bitpix)
    return None if kind is None else _dtype(kind)


# A header lookup's default that no card value can be: tells a missing
# BSCALE / BZERO card from one with an empty value.
ABSENT: Any = object()


def scale_pair(
    bscale_raw: Any, bzero_raw: Any, *, compressed: bool = False
) -> tuple[float, float]:
    """BSCALE and BZERO as CFITSIO reads the pixels with them.

    Each is a typed card value, or ABSENT when there is no card. A value
    that is no number to CFITSIO (``BSCALE = F``) counts as that card's
    default while the other card still applies, as every reader does; a
    warning says so (see scale_card_number).
    """
    values = []
    for name, raw, default in (
        ("BSCALE", bscale_raw, 1.0),
        ("BZERO", bzero_raw, 0.0),
    ):
        if raw is ABSENT:
            values.append(default)
            continue
        number = scale_card_number(raw, compressed=compressed)
        if number is None:
            shown = ("T" if raw else "F") if isinstance(raw, bool) else repr(raw)
            warnings.warn(
                f"{name} = {shown} is not a number; the pixels are read with "
                f"{name} = {default:g}",
                stacklevel=3,
            )
            number = default
        values.append(number)
    return values[0], values[1]


def scale_card_number(value: Any, *, compressed: bool = False) -> float | None:
    """The number CFITSIO scales an image with for a BSCALE / BZERO value.

    ``value`` is the typed value of a card that is present; None means
    CFITSIO reads no number from it and uses the card's default (BSCALE 1,
    BZERO 0) while the other card still applies. For an image HDU it parses
    both as bare numbers when it opens the HDU (ffgphd): a logical, a quoted
    string, a complex pair or an overflow is no number, and an empty value
    is 0. A tile-compressed image reads them with fits_read_key, which also
    takes a logical (F is 0, T is 1) and a number in a quoted string, and
    reads no number from an empty value.
    """
    if isinstance(value, bool):
        return float(value) if compressed else None
    if value is None:
        return None if compressed else 0.0
    if isinstance(value, str) and compressed:
        value = _parse_fits_number(value)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def repeated_scale_cards(header: Any) -> dict[str, Any]:
    """The last card of each BSCALE / BZERO / BLANK a Header repeats, by name.

    CFITSIO opens an image HDU with that card (ffgphd keeps each one it
    reads), where the Header maps the name to its first card. Another
    mapping has one value per name: no repeats.
    """
    if not isinstance(header, Header):
        return {}
    cards = header.cards
    keys = [card.key for card in cards]
    return {
        name: cards[len(keys) - 1 - keys[::-1].index(name)]
        for name in ("BSCALE", "BZERO", "BLANK")
        if keys.count(name) > 1
    }


def scale_card_values(header: Any, *, compressed: bool = False) -> tuple[Any, Any]:
    """The BSCALE and BZERO values (ABSENT: no card) an image read scales by.

    The last card of a repeated name (``repeated_scale_cards``), but for a
    tile-compressed HDU, which CFITSIO reads with fits_read_key: the first.
    """
    bscale = header.get("BSCALE", ABSENT)
    bzero = header.get("BZERO", ABSENT)
    if compressed or (bscale is ABSENT and bzero is ABSENT):
        return bscale, bzero
    last = repeated_scale_cards(header)
    if "BSCALE" in last:
        bscale = last["BSCALE"].value
    if "BZERO" in last:
        bzero = last["BZERO"].value
    return bscale, bzero


def blank_card_value(header: Any) -> Any:
    """The BLANK value (ABSENT: no card) CFITSIO nulls an image's pixels by.

    The last card of a repeated BLANK, as for BSCALE and BZERO
    (repeated_scale_cards). Only an integer is a code.
    """
    blank = header.get("BLANK", ABSENT)
    last = repeated_scale_cards(header).get("BLANK") if blank is not ABSENT else None
    return blank if last is None else last.value


def _scale(value: Any, default: float, compressed: bool) -> float:
    if value is ABSENT:
        return default
    number = scale_card_number(value, compressed=compressed)
    return default if number is None else number


def decoded_kind(bitpix: int, header: Any, *, compressed: bool = False) -> str:
    """Name of the dtype an image read decodes storage ``bitpix`` to.

    ``bitpix`` is one of the six FITS values; ``header`` (``None``: the
    storage dtype) supplies BSCALE / BZERO / BLANK. The header of a *compressed* image
    does not say that it was one, unless it is the one in the file.
    """
    base = _BITPIX_TO_KIND[bitpix]
    # Respect the FITS integer conventions so metadata matches the
    # tensors the readers actually produce (uint16/uint32/int8), not the
    # raw storage BITPIX (L1).
    if header is None or bitpix not in (8, 16, 32, 64):
        return base
    zimage = header.get("ZIMAGE")
    compressed = (
        compressed
        or zimage is True
        or (isinstance(zimage, str) and zimage.strip().upper() in {"T", "TRUE"})
    )
    bscale_card, bzero_card = scale_card_values(header, compressed=compressed)
    bscale = _scale(bscale_card, 1.0, compressed)
    bzero = _scale(bzero_card, 0.0, compressed)
    # Mirror image_read_type (fits_detail.h), which decides the dtype of
    # every image read, and the scale detection that feeds it
    # (detect_scale_info_fast): the scale is the pair CFITSIO reads the
    # pixels with (scale_card_number), scaled when "BSCALE != 1 or BZERO
    # != 0" with no tolerance, BSCALE must be exactly 1 for every integer
    # convention, and only the uint16 / uint32 offsets get
    # is_unsigned_*_offset's 1e-5 slack. Only an integer BLANK is a code
    # (BLANK = T, 3.0, '3' or no value marks no pixel); it reads every
    # convention as float, NaN for BLANK. A plain image takes the last card
    # of a repeated BLANK, a tile-compressed one the first (as for BSCALE).
    # tests/test_dataview_dtype_parity.py checks the two agree.
    blank = header.get("BLANK") if compressed else blank_card_value(header)
    has_blank = (
        isinstance(blank, int)
        and not isinstance(blank, bool)
        and -(2**63) <= blank < 2**63
    )
    if bscale == 1.0 and not has_blank:
        if bitpix == 8 and bzero == -128.0:
            return "int8"
        if bitpix == 16 and abs(bzero - 32768.0) < 1e-5:
            return "uint16"
        if bitpix == 32 and abs(bzero - 2147483648.0) < 1e-5:
            return "uint32"
        # FITS 4.0 unsigned 64-bit convention; 2**63 is exact in float64.
        if bitpix == 64 and bzero == 9223372036854775808.0:
            return "uint64"
    # Anything else with a scale or BLANK is the scaled-float read.
    # BITPIX=8/16 stay float32 (those codes are exact). BITPIX=32/64
    # are float64 so values above 2^24 do not round.
    scaled = bscale != 1.0 or bzero != 0.0
    if scaled or has_blank:
        return "float32" if bitpix in (8, 16) else "float64"
    return base


def _normalize_index(s: Any, dim: int) -> tuple[int, int]:
    """The half-open pixel range ``[start, stop)`` an int or a slice selects."""
    if isinstance(s, int):
        if s < -dim or s >= dim:
            raise IndexError(f"index {s} out of range for dimension size {dim}")
        idx = s + dim if s < 0 else s
        return idx, idx + 1
    if isinstance(s, slice):
        if s.step not in (None, 1):
            raise ValueError("Only step=1 slices are supported")
        start = 0 if s.start is None else s.start
        stop = dim if s.stop is None else s.stop
        if start < 0:
            start += dim
        if stop < 0:
            stop += dim
        start = max(0, min(dim, start))
        stop = max(0, min(dim, stop))
        return start, stop
    raise TypeError("Slice spec must be int or slice")


def _refuse(self: Any, *_: Any) -> Any:
    raise TypeError(
        "hdu.data reads pixels from the file each time that it is asked for some, and "
        "is no array itself: calculate with hdu.data[...] or hdu.to_tensor()"
    )


class DataView:
    """The pixels of an image in a file, which are read when somebody asks for some:
    ``hdu.data[10:20, 5:9]`` reads a part, and ``hdu.data[...]`` or
    ``numpy.asarray(hdu.data)`` all of them.
    """

    def __init__(
        self,
        file_handle: Any,
        hdu_index: int,
        header: Any = None,
        opened: OpenFile | None = None,
        compressed: bool = False,
    ):
        self._compressed = compressed
        self._first_handle = file_handle
        self._opened = opened
        self._first_index = hdu_index
        self._header = header
        # What the header in the list says, which stays true for as long as the list is
        # open. Without a list, the file says it each time.
        self._shape: tuple[int, ...] | None = None
        self._bitpix: int | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        if state["_opened"] is not None:
            state["_first_handle"] = None  # another process opens the file again
        return state

    @property
    def _handle(self) -> Any:
        opened = self._opened
        return self._first_handle if opened is None else opened.get()

    @property
    def _index(self) -> int:
        """The number that this HDU has in its file now."""
        opened, first = self._opened, self._first_index
        return first if opened is None else opened.place(first)

    def _read(self, work: Callable[[], Any]) -> Any:
        return read_of(self._opened, self._first_index, work, by_name=False)

    @property
    def shape(self) -> Tuple[int, ...]:
        opened = self._opened
        shape = self._shape
        if shape is None or opened is None or opened.is_closed:
            shape = tuple(self._read(lambda: self._handle.shape(self._index)))
            self._shape = shape
        return shape

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def __len__(self) -> int:
        shape = self.shape
        if not shape:
            raise TypeError("an HDU without pixels has no length")
        if len(shape) > 2:
            # Python takes it for the number of the parts data[0], data[1], ...
            raise TypeError(
                f"an image with {len(shape)} axes has no single length: hdu.data[y, x] "
                f"cuts all of its planes, hdu.data[...] has all pixels, and "
                f"hdu.data.shape is {tuple(shape)}"
            )
        return shape[0]

    def __bool__(self) -> bool:
        return bool(self.shape) and 0 not in self.shape

    def __iter__(self) -> Iterator[Tensor]:
        return (self[i] for i in range(len(self)))

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> Any:
        """All pixels for ``numpy.asarray``, which each call reads again."""
        if copy is False:
            raise ValueError(
                "an array of these pixels is always a new one, so copy should not be "
                "False"
            )
        pixels = tensor_array(self._whole())
        return pixels if dtype is None else pixels.astype(dtype, copy=False)

    def __dlpack__(self, **options: Any) -> Any:
        """All pixels for ``torch.as_tensor``, which each call reads again."""
        return self._whole().__dlpack__(**options)

    def __dlpack_device__(self) -> Any:
        return self._whole().__dlpack_device__()

    def _whole(self) -> Tensor:
        if not self.shape:
            raise ValueError("The HDU has no data (NAXIS = 0): nothing to read")
        read = self._read(lambda: self._handle.read_image(self._index))
        return cast("Tensor", read)

    def __getattr__(self, name: str) -> Any:
        message = f"'DataView' object has no attribute {name!r}"
        if not name.startswith("_"):
            message += (
                ". hdu.data reads pixels when it is asked for some: hdu.data[...] or "
                f"hdu.to_tensor() has all of them, and may have {name!r}"
            )
        raise AttributeError(message)

    def __setitem__(self, place: Any, pixels: Any) -> None:
        raise TypeError(
            "hdu.data does not write to the file. torchfits.write_subset(path, pixels, "
            "start, hdu=n) writes a part of an image, and torchfits.replace_hdu(path, n, "
            "pixels) the whole one"
        )

    # Python looks for these in the class, and not with __getattr__.
    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = _refuse
    __truediv__ = __rtruediv__ = __floordiv__ = __rfloordiv__ = _refuse
    __mod__ = __pow__ = __matmul__ = __neg__ = __abs__ = _refuse
    __lt__ = __le__ = __gt__ = __ge__ = _refuse
    # Without this, an array of NumPy would read the pixels for each calculation.
    __array_ufunc__ = None

    @property
    def dtype(self) -> torch.dtype:
        opened = self._opened
        bitpix = self._bitpix
        if bitpix is None or opened is None or opened.is_closed:
            bitpix = int(self._read(lambda: self._handle.bitpix(self._index)))
            self._bitpix = bitpix
        if bitpix not in _BITPIX_TO_KIND:
            return _dtype("float32")
        kind = decoded_kind(bitpix, self._header, compressed=self._compressed)
        return _dtype(kind)

    def __getitem__(self, slice_spec: Any) -> Tensor:
        """Read a rectangular cutout: a range of a 1-D image, or a 2-D window.

        Deliberately *not* a numpy-array emulation: the underlying primitive is
        ``read_subset``, which returns a block, so an integer index becomes a
        length-1 slice (``data[0]`` has shape ``(1, n)`` where numpy would give
        ``(n,)``) and only ``step=1`` slices are accepted. Values are always
        correct; the kept axis is what makes one code path serve both. Use
        ``torchfits.read`` when numpy-style indexing semantics are wanted.
        """
        # The handle has a quick way, as long as its file is the one that it opened.
        opened, handle = self._opened, self._first_handle
        if handle is None:
            handle = self._first_handle = self._handle
        if opened is None or opened.has_first_version:
            try:
                window = handle.cut(self._first_index, slice_spec)
            except RuntimeError:
                if opened is None or opened.has_first_version:
                    raise
                window = None  # another thread changes the file
            if window is not None:
                return cast("Tensor", window)
        return cast("Tensor", self._read(partial(self._cut, slice_spec)))

    def _cut(self, slice_spec: Any) -> Tensor:
        shape = tuple(self._handle.shape(self._index))
        if not shape:
            raise ValueError("The HDU has no data (NAXIS = 0): nothing to read")
        if len(shape) == 1:
            # One index or slice (alone, in a 1-tuple, or ``...``) over the
            # only axis; the native read takes the image as a single row.
            if isinstance(slice_spec, tuple):
                if len(slice_spec) != 1:
                    raise ValueError(
                        f"A 1-D image takes one index or slice, got {len(slice_spec)}"
                    )
                slice_spec = slice_spec[0]
            if slice_spec is Ellipsis:
                slice_spec = slice(None)
            x1, x2 = _normalize_index(slice_spec, shape[0])
            return cast("Tensor", self._handle.read_window(self._index, x1, 0, x2, 1))

        if slice_spec is Ellipsis:
            slice_spec = (slice(None), slice(None))
        elif not isinstance(slice_spec, tuple):
            slice_spec = (slice_spec, slice(None))

        if len(slice_spec) != 2:
            raise ValueError(
                "Subset slicing supports exactly 2 dimensions (y, x); "
                "N-D cubes should use read_subset / open_subset_reader"
            )

        # (y, x) are the trailing FITS plane. On a cube, shape[0] is NAXIS3;
        # bounding the window with it clips NAXIS2/NAXIS1 and still returns
        # every higher plane.
        y1, y2 = _normalize_index(slice_spec[0], shape[-2])
        x1, x2 = _normalize_index(slice_spec[1], shape[-1])

        return cast("Tensor", self._handle.read_window(self._index, x1, y1, x2, y2))
