"""Table columns stored with an offset the caller chose.

uint16/uint32/uint64 and int8 columns are stored through the FITS offset
conventions (``TZERO`` = 32768, 2**31, 2**63, -128). A caller who gives
another ``TZERO`` (``schema={"c": {"bzero": 0}}`` or a ``TZEROn`` header card)
means it: the stored integers are ``value - TZERO`` and the card says so.
Shifting by the convention offset and then writing the caller's card made
uint16 ``[0, 1, 32768, 65535]`` with ``TZERO = 0`` read back as
``[-32768, -32767, 0, 32767]``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from .._native_arrays import is_tensor

# Signed storage per binary TFORM code, narrowest first ('B' is unsigned).
_CODE_RANGE = {
    "B": (0, 2**8 - 1),
    "I": (-(2**15), 2**15 - 1),
    "J": (-(2**31), 2**31 - 1),
    "K": (-(2**63), 2**63 - 1),
}
_CODE_DTYPE = {"B": "uint8", "I": "int16", "J": "int32", "K": "int64"}


def caller_zero(meta: Dict[str, Any], header: Any, index: int) -> Optional[int]:
    """The integral ``TZERO`` the caller set for column ``index`` (1-based).

    The schema's ``bzero`` wins over a ``TZEROn`` header card, as it does when
    the native writer stamps the column. A fractional offset is a scaled
    column, not an integer storage offset: ``None``.
    """
    value = meta.get("bzero")
    if value is None and header is not None:
        getter = getattr(header, "get", None)
        value = getter(f"TZERO{index}") if getter is not None else None
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not number.is_integer():
        return None
    return int(value) if isinstance(value, int) else int(number)


def offset_storage(
    name: str, value: Any, zero: int, code: Optional[str]
) -> Tuple[Any, str]:
    """``value - zero`` as the stored integers of TFORM ``code``.

    ``code`` is the caller's TFORM letter, or ``None`` to choose the
    narrowest signed storage that holds every value of the column's dtype
    (uint16 with ``TZERO = 0`` is ``J``), or failing that every value
    present. A value that does not fit raises before anything is written.
    """
    import numpy as np

    arr = value.detach().cpu().numpy() if is_tensor(value) else np.asarray(value)
    info = np.iinfo(arr.dtype)
    dtype_lo, dtype_hi = int(info.min), int(info.max)
    if arr.size:
        data_lo, data_hi = int(arr.min()), int(arr.max())
    else:
        data_lo, data_hi = 0, 0
    if code is None:
        for candidate in ("I", "J", "K"):
            low, high = _CODE_RANGE[candidate]
            if low <= dtype_lo - zero and dtype_hi - zero <= high:
                code = candidate
                break
        else:
            code = "K"
    if code not in _CODE_RANGE:
        raise ValueError(
            f"column {name!r}: TZERO = {zero} needs an integer TFORM "
            f"(B, I, J or K), not {code!r}"
        )
    low, high = _CODE_RANGE[code]
    if not (low <= data_lo - zero and data_hi - zero <= high):
        raise ValueError(
            f"column {name!r}: values [{data_lo}, {data_hi}] minus TZERO = "
            f"{zero} do not fit TFORM {code} [{low}, {high}]"
        )
    # Modulo 2**64 and reinterpreted as int64: exact, since every result was
    # just checked to fit (no float64 round trip for uint64 values).
    shifted = arr.astype(np.uint64) - np.uint64(zero % 2**64)
    stored = shifted.view(np.int64).astype(_CODE_DTYPE[code])
    return np.ascontiguousarray(stored), code


def offset_tnull(name: str, tnull: Any, zero: int, code: str) -> int:
    """Stored ``TNULL`` for a value-domain null of an offset column."""
    stored = int(tnull) - zero
    low, high = _CODE_RANGE[code]
    if not low <= stored <= high:
        raise ValueError(
            f"TNULL {tnull!r} for column {name!r} minus TZERO = {zero} is "
            f"outside TFORM {code} [{low}, {high}]"
        )
    return stored


def store_with_caller_offset(
    name: str, value: Any, meta: Dict[str, Any], zero: int
) -> Any:
    """Stored column for ``value`` under the caller's ``TZERO``; fills ``meta``.

    ``meta`` gains the TFORM (when the caller gave none), ``bscale`` 1 and the
    caller's ``bzero``; a ``null``/``tnull`` given in the value domain moves
    to the stored domain, as the convention path does.
    """
    from ..fits_schema import parse_tform
    from ._write_helpers import _unsigned_table_tform

    fmt = meta.get("format", meta.get("tform"))
    code = parse_tform(str(fmt)).code if fmt is not None else None
    stored, code = offset_storage(name, value, zero, code)
    if fmt is None:
        meta["format"] = _unsigned_table_tform(value, code)
    meta.setdefault("bscale", 1.0)
    meta["bzero"] = zero
    for key in ("null", "tnull"):
        if meta.get(key) is not None:
            meta[key] = offset_tnull(name, meta[key], zero, code)
    return stored
