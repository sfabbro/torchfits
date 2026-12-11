"""Exact stored codes for integer payloads of scaled 64-bit (``K``) columns.

CFITSIO, and the float64 checks in front of it, compute
``(value - TZERO) / TSCAL`` in double precision. Past 2**53 that rounds:
``2**62 - 1`` with TSCAL 0.5 becomes 2**63, which int64 cannot hold, while the
exact code ``2**63 - 2`` fits. For an integer payload that needs it, these
helpers compute the codes with integers; the writers then store the codes as
given instead of letting CFITSIO scale them again.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    import numpy as np

# float64 represents every integer up to this magnitude.
_FLOAT_EXACT = 2**53
INT64_MIN, INT64_MAX = -(2**63), 2**63 - 1


def exact_stored_codes(
    arr: "np.ndarray", scale: float, zero: float
) -> Optional[list[int]]:
    """``(value - zero) / scale`` of integer *arr*, computed exactly.

    Rounds half away from zero, as CFITSIO does. Returns None when the
    payload is not integer, or when float64 already gives every code (no
    value or code past 2**53), so the usual float path still applies.
    """
    import numpy as np

    if arr.dtype.kind not in "iu" or arr.size == 0 or scale == 0.0:
        return None
    as_float = arr.astype(np.float64)
    approx = (as_float - zero) / scale
    if (
        float(np.abs(as_float).max()) <= _FLOAT_EXACT
        and float(np.abs(approx).max()) < _FLOAT_EXACT
    ):
        return None
    tscal, tzero, half = Fraction(scale), Fraction(zero), Fraction(1, 2)
    codes = []
    for value in arr.reshape(-1).tolist():
        exact = (value - tzero) / tscal
        magnitude = math.floor(abs(exact) + half)
        codes.append(magnitude if exact >= 0 else -magnitude)
    return codes


def count_outside_int64(codes: list[int]) -> int:
    return sum(1 for code in codes if not INT64_MIN <= code <= INT64_MAX)


def exact_scaled_columns(
    normalized: dict[str, Any],
    tform_map: dict[str, Any],
    scaling: dict[str, tuple[float, float]],
) -> list[str]:
    """Replace scaled ``K`` columns that need exact codes by those codes.

    Runs after the payload was checked (every code fits int64). Returns the
    names replaced: the writer must store them without TSCAL/TZERO.
    """
    import numpy as np

    from ..fits_schema import parse_tform

    names: list[str] = []
    for name, (scale, zero) in scaling.items():
        arr = normalized.get(name)
        info = parse_tform(str(tform_map.get(name) or ""))
        if not isinstance(arr, np.ndarray) or info.vla or info.code != "K":
            continue
        codes = exact_stored_codes(arr, scale, zero)
        if codes is None:
            continue
        normalized[name] = np.array(codes, dtype=np.int64).reshape(arr.shape)
        names.append(name)
    return names
