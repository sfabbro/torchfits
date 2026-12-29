"""Write a random-groups primary HDU (``GROUPS = T``; FITS 4.0 section 6).

``torchfits.write(path, groups)`` with a :class:`~torchfits.hdu.RandomGroups`,
or an ``HDUList`` whose primary is a ``GroupsHDU`` (a UVFITS file opened with
``torchfits.open``) followed by extensions.

The structural cards and the data unit are assembled here; the user cards
(and any extensions) go through the ordinary writer into a scratch file
first, so they get its keyword checks and card formatting, and are then
spliced in after the random-groups cards.
"""

from __future__ import annotations

import math
import os
import re
from typing import Any

from .. import _posix
from .._fits_structure import iter_fits_hdus
from .._hdu.card import written_key_name, written_values
from .._hdu.groups import GroupsHDU, RandomGroups
from .._int_codes import CODE_BITPIX
from ..hdu import Header, HDUList, TensorHDU
from .._numpy import np, tensor_array

_DTYPE_BITPIX = {
    "uint8": 8,
    "int16": 16,
    "int32": 32,
    "int64": 64,
    "float32": -32,
    "float64": -64,
}
_BITPIX_CODE = {8: "u1", 16: "i2", 32: "i4", 64: "i8", -32: "f4", -64: "f8"}
# Cards this writer derives from the payload (or that describe a scaling the
# decoded data no longer carries); they are dropped from the user header.
# Matched against the keyword the writers write (card.written_key_name), to
# the end of it (\Z: "$" also matches before a trailing newline). An index
# is 1 to 3 ASCII digits, as an 8-character keyword holds: "PTYPE1000" is
# written as a HIERARCH card of its own, and \d also matches a non-ASCII
# digit, which the writers refuse.
_DERIVED = re.compile(
    r"^(SIMPLE|XTENSION|BITPIX|NAXIS(?:[0-9]{1,3})?|EXTEND|GROUPS|PCOUNT|GCOUNT"
    r"|PTYPE[0-9]{1,3}|PSCAL[0-9]{1,3}|PZERO[0-9]{1,3}|BSCALE|BZERO|BLANK"
    r"|CHECKSUM|DATASUM|END)\Z"
)
_MANDATORY = re.compile(r"^(SIMPLE|BITPIX|NAXIS\d*|EXTEND|END)$")
_PSCALES = ("PSCAL", "PZERO")
_BLOCK = 2880


def is_random_groups_payload(data: Any) -> bool:
    if isinstance(data, HDUList):
        return len(data) > 0 and isinstance(data[0], GroupsHDU)
    return isinstance(data, RandomGroups)


def _card(key: str, value: Any, comment: str = "") -> str:
    if isinstance(value, bool):
        text = ("T" if value else "F").rjust(20)
    elif isinstance(value, int):
        text = str(value).rjust(20)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{key} = {value!r}: FITS cards hold finite numbers")
        text = repr(
            value
        ).upper()  # all of its digits: a card has room for more than 20
        if "." not in text and "E" not in text:
            text += ".0"
        text = text.rjust(20)
    else:
        raw = str(value)
        if any(not 32 <= ord(c) <= 126 for c in raw):
            raise ValueError(f"{key} = {raw!r}: FITS text must be printable ASCII")
        text = "'" + raw.replace("'", "''").ljust(8) + "'"
        if len(text) > 70:
            raise ValueError(f"{key} = {raw!r} is too long for one card")
        text = text.ljust(20)
    card = f"{key:<8}= {text}"
    if comment:
        card += f" / {comment}"
    return card[:80].ljust(80)


def _numpy(value: Any) -> Any:
    if hasattr(value, "detach"):
        value = tensor_array(value)
    return np.asarray(value)


def _user_cards(raw: bytes, extent: Any) -> list[str]:
    """The scratch primary's cards minus the mandatory ones."""
    block = raw[extent.header_start : extent.data_start].decode("ascii")
    cards = [block[i : i + 80] for i in range(0, len(block), 80)]
    out = []
    for card in cards:
        key = card[:8].strip()
        if key == "END":
            break
        if _MANDATORY.match(key) and card[8:10] == "= ":
            continue
        if not card.strip():
            continue
        out.append(card)
    return out


def _stored_parameter(
    values: Any, storage: Any, scale: float, zero: float, name: str, number: int
) -> Any:
    """The parameter of all groups as the file has it, in the type of the data."""
    is_scaled = (scale, zero) != (1.0, 0.0)
    column = values
    if is_scaled or column.dtype.kind not in "iu":
        column = column.astype(np.float64)
    if is_scaled:
        column = (column - zero) / scale
    if not column.size:
        return column.astype(storage)
    where = f"random groups parameter {name}"
    scaling = f"PSCAL{number}/PZERO{number}"
    if storage.kind == "f":
        with np.errstate(over="ignore"):
            stored = column.astype(storage)
        if (np.isinf(stored) & ~np.isinf(values)).any():
            raise ValueError(
                f"{where} does not fit BITPIX = {-8 * storage.itemsize} after {scaling}"
            )
        return stored
    bits = 8 * storage.itemsize
    if column.dtype.kind == "f":
        if not np.isfinite(column).all():
            raise ValueError(
                f"{where} has a value that is infinite or not a number, which the "
                f"integers of BITPIX = {bits} cannot hold; use floating-point data"
            )
        whole = np.rint(column)
        if not is_scaled and (whole != column).any():
            raise ValueError(
                f"{where} has fractions, which the integers of BITPIX = {bits} cannot "
                f"hold; give {scaling} in the header, or use floating-point data"
            )
        column = whole
    info = np.iinfo(storage)
    # As integers of Python: 2**63 - 1 is no float64.
    if int(column.min()) < info.min or int(column.max()) > info.max:
        raise ValueError(f"{where} does not fit BITPIX = {bits} after {scaling}")
    return column.astype(storage)


def write_random_groups(
    path: str, data: Any, header: Any, *, checksum: bool, compress: Any
) -> None:
    """Write *data* (``RandomGroups`` or a groups ``HDUList``) to *path*."""
    from ._write_helpers import (
        _convention_storage,
        _merged_write_header,
    )

    if compress:
        raise ValueError(
            "random groups cannot be tile-compressed; write them without compress="
        )
    rest: list[Any] = []
    if isinstance(data, HDUList):
        hdus = list(data)
        groups_hdu, rest = hdus[0], hdus[1:]
        groups = groups_hdu.data
        base = groups_hdu.header
    else:
        groups = data
        base = groups.header
    if not isinstance(groups, RandomGroups):
        raise TypeError(f"expected RandomGroups, got {type(groups).__name__}")
    merged = _merged_write_header(base, header) if header else Header(base or {})

    values = _numpy(groups.data)
    name = values.dtype.name
    converted = _convention_storage(values)
    if converted is not None:
        # int8 / uint16 / uint32 / uint64 take the image BZERO conventions
        # (BSCALE = 1): the reader decodes them to these dtypes, as it does
        # an image. The stored code plus BZERO is the value.
        values, code, bzero = converted
        bitpix = CODE_BITPIX[code]
    elif name not in _DTYPE_BITPIX:
        raise TypeError(
            f"random groups data of dtype {name} cannot be written; use uint8, "
            "int8, int16, uint16, int32, uint32, int64, uint64, float32 or "
            "float64"
        )
    else:
        bitpix, bzero = _DTYPE_BITPIX[name], None
    if values.ndim < 1:
        raise ValueError("random groups data must have a leading group axis")
    gcount = int(values.shape[0])
    axes = tuple(int(n) for n in values.shape[1:])
    params = _numpy(groups.par_array)
    parnames = [str(n) for n in groups.parnames]
    if params.ndim != 2 or params.shape[0] != gcount:
        raise ValueError(
            f"par_array must be (GCOUNT, PCOUNT) = ({gcount}, {len(parnames)}); "
            f"got {tuple(params.shape)}"
        )
    pcount = int(params.shape[1])
    if pcount != len(parnames):
        raise ValueError(
            f"par_array has {pcount} parameters but parnames names {len(parnames)}"
        )

    # Parameters are stored in the data's type; PSCALn / PZEROn from the
    # header are inverted, so a RandomGroups read from a file (whose
    # par_array has them applied) writes back its stored values. They are
    # read by the keyword written, as _DERIVED drops them: "pscal1" or
    # "HIERARCH PSCAL1" was dropped there without being applied.
    storage = np.dtype(_BITPIX_CODE[bitpix])
    stored = np.empty((gcount, pcount), dtype=storage)
    scales: list[tuple[float, float]] = []
    given = written_values(
        merged,
        frozenset(f"{stem}{i}" for i in range(1, pcount + 1) for stem in _PSCALES),
    )
    for i in range(pcount):
        scale = float(given.get(f"PSCAL{i + 1}", 1.0) or 1.0)
        zero = float(given.get(f"PZERO{i + 1}", 0.0) or 0.0)
        scales.append((scale, zero))
        stored[:, i] = _stored_parameter(
            params[:, i], storage, scale, zero, f"{parnames[i]!r}", i + 1
        )

    cards = [
        _card("SIMPLE", True, "file does conform to FITS standard"),
        _card("BITPIX", bitpix, "number of bits per data pixel"),
        _card("NAXIS", len(axes) + 1, "number of data axes"),
        _card("NAXIS1", 0, "random groups: no image in axis 1"),
    ]
    cards += [
        _card(f"NAXIS{i + 2}", n, f"length of data axis {i + 2}")
        for i, n in enumerate(reversed(axes))
    ]
    cards += [
        _card("EXTEND", True, "FITS dataset may contain extensions"),
        _card("GROUPS", True, "random group records are present"),
        _card("PCOUNT", pcount, "number of random group parameters"),
        _card("GCOUNT", gcount, "number of random groups"),
    ]
    for i, (pname, (scale, zero)) in enumerate(zip(parnames, scales), start=1):
        cards.append(_card(f"PTYPE{i}", pname))
        if scale != 1.0:
            cards.append(_card(f"PSCAL{i}", scale))
        if zero != 0.0:
            cards.append(_card(f"PZERO{i}", zero))
    if bzero is not None:
        cards.append(_card("BZERO", bzero, "data offset (unsigned convention)"))

    user = Header(
        [c for c in merged.cards if not _DERIVED.match(written_key_name(c.key))]
    )
    scratch = f"{path}.groups-scratch.fits"
    from .write_api import _write_new_file

    try:
        _write_new_file(
            scratch,
            HDUList([TensorHDU(header=user), *rest]),
            header=None,
            compress=False,
            quantize=None,
            checksum=False,
            options=None,
        )
        with _posix.open_file(scratch) as handle:
            raw = handle.read()
    finally:
        if os.path.exists(scratch):
            os.unlink(scratch)
    import io

    walk = iter_fits_hdus(io.BytesIO(raw), len(raw))
    primary = next(walk)
    second = next(walk, None)
    tail = raw[second.header_start :] if second is not None else b""
    cards += _user_cards(raw, primary)

    text = "".join(cards) + "END".ljust(80)
    head = text.encode("ascii")
    head += b" " * (-len(head) % _BLOCK)
    # An explicit group size: reshape(0, -1) cannot infer it for zero groups.
    group_size = math.prod(int(n) for n in axes)
    rows = np.concatenate(
        [stored, values.reshape(gcount, group_size).astype(storage)], axis=1
    )
    body = rows.astype(storage.newbyteorder(">")).tobytes()
    body += b"\0" * (-len(body) % _BLOCK)
    with open(path, "wb") as out:
        out.write(head)
        out.write(body)
        out.write(tail)
    if checksum:
        from .write_api import _write_all_checksums

        _write_all_checksums(path)
