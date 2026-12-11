"""BLANK of an image written from int8 or unsigned pixels.

FITS ``BLANK`` is a stored code: the reader compares it with the integer in
the file, before ``BSCALE``/``BZERO``. int8 and uint16/32/64 images are stored
offset by ``BZERO`` (-128, 2**15, 2**31, 2**63), so a caller's ``BLANK`` given
in the pixels' own values names a different stored code. Written unchanged,
int8 ``[-1, 7]`` with ``BLANK = -1`` never matched (the stored byte of -1 is
127), and uint16 ``BLANK = 0`` matched the stored 0, which is pixel 32768.
"""

from __future__ import annotations

from typing import Any

from .._native_arrays import dtype_name
from ..hdu import Header

# Storage offset (the BZERO card) and value range of each offset dtype.
_OFFSETS = {
    "int8": (-128, -128, 127),
    "uint16": (32768, 0, 2**16 - 1),
    "uint32": (2**31, 0, 2**32 - 1),
    "uint64": (2**63, 0, 2**64 - 1),
}


def _integer(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not number.is_integer():
        return None
    return int(value) if isinstance(value, int) else int(number)


def blank_as_stored_code(header: Any, data: Any) -> Any:
    """*header* with a value-domain ``BLANK`` moved to the stored code.

    A header that already carries the dtype's own ``BZERO`` describes stored
    codes (one copied from a file of this storage, or one this function
    returned), so its ``BLANK`` is one and stays. A ``BLANK`` outside the dtype's values raises ``ValueError``.
    """
    if not header:
        return header
    offsets = _OFFSETS.get(dtype_name(data))
    getter = getattr(header, "get", None)
    if offsets is None or getter is None:
        return header
    offset, low, high = offsets
    blank = _integer(getter("BLANK"))
    if blank is None or _integer(getter("BZERO")) == offset:
        return header
    if not low <= blank <= high:
        raise ValueError(
            f"BLANK = {blank} is outside the {dtype_name(data)} pixel values "
            f"[{low}, {high}]"
        )
    out = Header(header)
    for key in [k for k in out.keys() if str(k).strip().upper() == "BLANK"]:
        out[key] = blank - offset
    # The header now describes stored codes: a later pass over it (the
    # compressed writers build the HDU, then its payload) must not move
    # BLANK again.
    out["BZERO"] = offset
    return out
