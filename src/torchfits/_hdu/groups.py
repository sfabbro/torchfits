"""Random groups primary HDUs (``GROUPS = T``, ``NAXIS1 = 0``; e.g. UVFITS).

A random-groups primary array holds ``GCOUNT`` groups, each made of
``PCOUNT`` group parameters followed by an array of shape
``(NAXIS2, ..., NAXISn)``, all of the ``BITPIX`` type (FITS 4.0 §6).
``torchfits.read(path, hdu=0)`` returns such an HDU as :class:`RandomGroups`;
``torchfits.open`` lists it as a :class:`GroupsHDU`.

Only the Python standard library and NumPy are needed to decode the bytes;
PyTorch is imported when the tensors are built.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Iterator, Optional

from .._compression import open_wrapped, sniff
from .._fits_structure import FitsStructureError, iter_fits_hdus
from .._int_codes import CODE_BITPIX, CONVENTION_DTYPE, CONVENTION_OFFSET
from ._repr import render_html_table
from .dataview import blank_card_value, scale_card_values, scale_pair
from .header import Header

if TYPE_CHECKING:
    import numpy as np
    from torch import Tensor

_BITPIX_DTYPE = {8: "u1", 16: "i2", 32: "i4", 64: "i8", -32: "f4", -64: "f8"}
# BZERO of the integer conventions an image read decodes to an integer
# dtype (with BSCALE = 1), the unsigned view of the stored code, and that
# dtype ("i1", "u2", ...): flipping the sign bit of the code gives the value.
_CONVENTION_BZERO = {
    CODE_BITPIX[code]: (
        float(offset),
        f"u{CODE_BITPIX[code] // 8}",
        f"{CONVENTION_DTYPE[code][0]}{CODE_BITPIX[code] // 8}",
    )
    for code, offset in CONVENTION_OFFSET.items()
}
_BITPIX_KIND = {
    8: "uint8",
    16: "int16",
    32: "int32",
    64: "int64",
    -32: "float32",
    -64: "float64",
}


def _flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().upper() in {"T", "TRUE"}
    return False


def _int(header: Any, key: str, default: int | None = None) -> int:
    value = header.get(key, default)
    if value is None or isinstance(value, bool):
        raise ValueError(f"random groups header lacks an integer {key}")
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError(f"random groups header {key} is not an integer: {value!r}")


def _float(header: Any, key: str, default: float) -> float:
    value = header.get(key, default)
    if value is None or isinstance(value, bool):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"random groups header {key} is not a number: {value!r}")


def is_random_groups_header(header: Any) -> bool:
    """``True`` for a primary header with ``GROUPS = T`` and ``NAXIS1 = 0``."""
    try:
        if "XTENSION" in header or not _flag(header.get("GROUPS")):
            return False
        return int(header.get("NAXIS", 0)) >= 1 and int(header.get("NAXIS1", -1)) == 0
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True)
class GroupsGeometry:
    """What a random-groups header declares (``axes`` in row-major order)."""

    bitpix: int
    axes: tuple[int, ...]
    pcount: int
    gcount: int
    parnames: tuple[str, ...]

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of :attr:`RandomGroups.data`: ``(GCOUNT, NAXISn, ..., NAXIS2)``."""
        return (self.gcount, *self.axes)

    @property
    def group_elements(self) -> int:
        count = 1
        for n in self.axes:
            count *= n
        return self.pcount + count

    @property
    def nbytes(self) -> int:
        return abs(self.bitpix) // 8 * self.gcount * self.group_elements


def groups_geometry(header: Any) -> GroupsGeometry:
    """Parse BITPIX / NAXISn / PCOUNT / GCOUNT / PTYPEn of a groups header."""
    bitpix = _int(header, "BITPIX")
    if bitpix not in _BITPIX_DTYPE:
        raise ValueError(f"random groups header has an invalid BITPIX = {bitpix}")
    naxis = _int(header, "NAXIS")
    axes = tuple(_int(header, f"NAXIS{i}") for i in range(naxis, 1, -1))
    if any(n < 0 for n in axes):
        raise ValueError(f"random groups header has a negative axis: {axes}")
    pcount = _int(header, "PCOUNT", 0)
    gcount = _int(header, "GCOUNT", 1)
    if pcount < 0 or gcount < 0:
        raise ValueError(
            f"random groups header has PCOUNT = {pcount}, GCOUNT = {gcount}"
        )
    names = []
    for i in range(1, pcount + 1):
        name = header.get(f"PTYPE{i}")
        name = str(name).strip() if name not in (None, "") else ""
        names.append(name or f"PAR{i}")
    return GroupsGeometry(bitpix, axes, pcount, gcount, tuple(names))


@dataclass(frozen=True, eq=False)
class RandomGroups:
    """A random-groups primary HDU, decoded.

    ``data`` has shape ``(GCOUNT, NAXISn, ..., NAXIS2)`` with ``BSCALE`` /
    ``BZERO`` applied (and integer ``BLANK`` as NaN), following the image
    dtype rules. ``par_array`` is ``(GCOUNT, PCOUNT)``: column ``i`` is
    parameter ``PTYPE{i+1}`` with its own ``PSCALn`` / ``PZEROn`` applied
    (float64 once any parameter is scaled). ``parnames`` lists the
    ``PTYPEn`` names in order (``PAR<n>`` for a blank one) and may repeat:
    :attr:`params` and :meth:`par` sum the parameters that share a name, the
    random-groups convention for carrying extra precision (UVFITS ``DATE``).
    """

    data: "Tensor"
    par_array: "Tensor"
    parnames: tuple[str, ...]
    header: Header = field(default_factory=Header, repr=False)

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def par(self, key: int | str) -> "Tensor":
        """One parameter by 0-based index, or the sum of all named *key*."""
        if isinstance(key, int) and not isinstance(key, bool):
            return self.par_array[:, key]
        wanted = str(key).strip().upper()
        idx = [i for i, n in enumerate(self.parnames) if n.upper() == wanted]
        if not idx:
            raise KeyError(f"no random-groups parameter named {key!r}")
        if len(idx) == 1:
            return self.par_array[:, idx[0]]
        import torch

        total = self.par_array[:, idx[0]].to(torch.float64)
        for i in idx[1:]:
            total = total + self.par_array[:, i].to(torch.float64)
        return total

    @property
    def params(self) -> dict[str, "Tensor"]:
        """``{name: (GCOUNT,) tensor}`` per distinct ``PTYPEn`` (see :meth:`par`)."""
        out: dict[str, Tensor] = {}
        for name in self.parnames:
            if name not in out:
                out[name] = self.par(name)
        return out

    def to(self, device: Any) -> "RandomGroups":
        return RandomGroups(
            self.data.to(device), self.par_array.to(device), self.parnames, self.header
        )

    def __repr__(self) -> str:
        return (
            f"RandomGroups(groups={len(self)}, parnames={list(self.parnames)}, "
            f"data_shape={tuple(self.data.shape)}, dtype={self.data.dtype})"
        )


def _open_stream(path: str) -> Any:
    stream = open_wrapped(path, sniff(path))
    if stream is not None:
        return stream, None
    handle = open(path, "rb")
    return handle, os.fstat(handle.fileno()).st_size


def _read_raw(path: str, geometry: GroupsGeometry) -> "np.ndarray":
    """The data unit as a native-endian ``(GCOUNT, PCOUNT + N)`` array."""
    import numpy as np

    from .._io_engine.paths import local_read_path

    handle, size = _open_stream(local_read_path(path))
    with handle:
        walk: Iterator[Any] = iter_fits_hdus(handle, size, check_data=False)
        try:
            extent = next(walk)
        except (StopIteration, FitsStructureError) as exc:
            raise ValueError(f"{path}: cannot locate the primary data unit: {exc}")
        handle.seek(extent.data_start)
        dtype = np.dtype(">" + _BITPIX_DTYPE[geometry.bitpix])
        count = geometry.gcount * geometry.group_elements
        if size is not None:
            raw = np.fromfile(handle, dtype=dtype, count=count)
        else:
            raw = np.frombuffer(handle.read(count * dtype.itemsize), dtype=dtype)
    if raw.size != count:
        raise ValueError(
            f"{path}: truncated random groups data: expected {count} elements, "
            f"found {raw.size}"
        )
    if size is None:
        raw = raw.copy()  # frombuffer of bytes is read-only
    raw = raw.byteswap(inplace=True).view(dtype.newbyteorder("="))
    return raw.reshape(geometry.gcount, geometry.group_elements)


def read_random_groups(
    path: str, header: Optional[Header] = None, device: Any = "cpu"
) -> RandomGroups:
    """Decode the random-groups primary HDU of *path* (a local file)."""
    import numpy as np
    import torch

    if header is None:
        from ..io import read_header

        header = read_header(path, 0)
    assert header is not None
    if not is_random_groups_header(header):
        raise ValueError(f"{path}: HDU 0 is not a random groups array")
    geo = groups_geometry(header)
    raw = _read_raw(path, geo)

    params = raw[:, : geo.pcount]
    scales = [
        (_float(header, f"PSCAL{i}", 1.0), _float(header, f"PZERO{i}", 0.0))
        for i in range(1, geo.pcount + 1)
    ]
    if any(s != (1.0, 0.0) for s in scales):
        par = params.astype(np.float64)
        for i, (scale, zero) in enumerate(scales):
            if (scale, zero) != (1.0, 0.0):
                par[:, i] = par[:, i] * scale + zero
    else:
        par = np.ascontiguousarray(params)

    data = raw[:, geo.pcount :]
    # The cards CFITSIO reads the array with (ffgphd): the last of a
    # repeated BSCALE, BZERO or BLANK, where the header mapping shows the
    # first, and a BSCALE or BZERO that is no number to it (a quoted
    # '2.0') counts as 1 or 0, with a warning, as for an image.
    bscale, bzero = scale_pair(*scale_card_values(header))
    integer = geo.bitpix > 0
    blank = blank_card_value(header) if integer else None
    # A logical BLANK (T/F) is not a pixel code: bool is an int subclass,
    # so BLANK = T used to turn every stored 1 into NaN.
    if isinstance(blank, bool) or not isinstance(blank, int):
        blank = None
    # Same dtype rules as an image read (DataView.dtype): the integer
    # conventions give int8/uint16/uint32/uint64, any other scale or an
    # integer BLANK card gives float32 (8/16-bit) or float64 (32/64-bit).
    convention = _CONVENTION_BZERO.get(geo.bitpix)
    if (
        bscale == 1.0
        and blank is None
        and convention is not None
        and abs(bzero - convention[0]) < 1e-5
    ):
        storage = np.dtype(convention[1])
        sign = storage.type(1 << (8 * storage.itemsize - 1))
        flipped = np.ascontiguousarray(data).view(storage) ^ sign
        data = flipped.view(convention[2])
    elif (bscale, bzero) != (1.0, 0.0) or blank is not None:
        out_dtype = np.float32 if geo.bitpix in (8, 16, -32) else np.float64
        values: Any = data.astype(out_dtype)
        if (bscale, bzero) != (1.0, 0.0):
            values *= out_dtype(bscale)
            values += out_dtype(bzero)
        if blank is not None:
            values[data == blank] = np.nan
        data = values
    else:
        data = np.ascontiguousarray(data)
    data = data.reshape(geo.shape)

    result = RandomGroups(
        torch.from_numpy(data), torch.from_numpy(par), geo.parnames, header
    )
    if str(device) != "cpu":
        result = result.to(device)
    return result


class GroupsHDU:
    """``torchfits.open`` entry for a random-groups primary HDU.

    ``.header`` is the header; ``.data`` reads the HDU as
    :class:`RandomGroups` on first access (``.to_tensor()`` is its ``data``).
    """

    def __init__(self, header: Header, source_path: Optional[str] = None) -> None:
        self.header = header
        self._source_path = source_path
        self._data: Optional[RandomGroups] = None

    @property
    def geometry(self) -> GroupsGeometry:
        return groups_geometry(self.header)

    @property
    def data(self) -> RandomGroups:
        if self._data is None:
            if self._source_path is None:
                raise ValueError("GroupsHDU has no file to read from")
            self._data = read_random_groups(self._source_path, self.header)
        return self._data

    def to_tensor(self, device: Any = "cpu") -> "Tensor":
        return self.data.data.to(device)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.geometry.shape

    def _get_shape_str(self) -> str:
        try:
            geo = self.geometry
        except ValueError:
            return "unknown"
        return f"{geo.gcount} x {geo.axes} + {geo.pcount}P"

    def _get_dtype_str(self) -> str:
        bitpix = self.header.get("BITPIX")
        return _BITPIX_KIND.get(bitpix, str(bitpix)) if isinstance(bitpix, int) else ""

    @property
    def shape_str(self) -> str:
        return self._get_shape_str()

    @property
    def dtype_str(self) -> str:
        return self._get_dtype_str()

    def __repr__(self) -> str:
        return (
            f"GroupsHDU(name='PRIMARY', groups={self._get_shape_str()}, "
            f"dtype={self._get_dtype_str()})"
        )

    def _repr_html_(self) -> str:
        return render_html_table(
            "GroupsHDU",
            ["Name", "Groups", "Dtype"],
            [["PRIMARY", self._get_shape_str(), self._get_dtype_str()]],
        )
