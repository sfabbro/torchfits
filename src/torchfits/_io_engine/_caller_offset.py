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

import numbers
import sys
from typing import Any, Dict, List, Optional, Tuple

from .._int_codes import (
    CODE_DTYPE,
    CODE_RANGE,
    CONVENTION_DTYPE,
    as_integral,
    dtype_convention,
    shifted_range,
)
from .._native_arrays import is_tensor
from ..fits_schema import parse_tform
from .._numpy import np, tensor_array


def caller_zero(
    meta: Dict[str, Any], zeros: Dict[str, Any], index: int
) -> Optional[int]:
    """The integral ``TZERO`` the caller set for column ``index`` (1-based).

    *zeros* holds the header's ``TZEROn`` values, keyed ``TZERO<index>`` for
    the column they offset (``_header_zeros``). The schema's ``bzero`` wins over a
    ``TZEROn`` header card, as it does when the native writer stamps the
    column. A fractional offset is a scaled column, not an integer storage
    offset: ``None``.
    """
    value = meta.get("bzero")
    if value is None:
        value = zeros.get(f"TZERO{index}")
    # An integer (numpy's too) or integer text is kept exact, past float64's
    # 2**53 included, so that a TZERO float64 cannot hold can be refused.
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            pass
    return as_integral(value)


def check_zero_is_exact(name: str, zero: Optional[int]) -> None:
    """Refuse an integral TZERO that float64 cannot hold, for a column it
    offsets: a schema ``bzero`` (the writer writes it on any column) or a
    caller's TZERO ``caller_offset_storage`` stores a column with.

    CFITSIO (and torchfits) read ``TZEROn`` as a float64: a card of
    ``2**63 + 1`` reads as ``2**63``, so every value of the column read back
    one less than written; the card itself was written rounded as well.
    """
    if zero is not None and float(zero) != zero:
        raise ValueError(
            f"column {name!r}: TZERO = {zero} cannot be read back: FITS "
            f"readers read TZERO as a float64, which holds {int(float(zero))}, "
            "so every value would read back shifted; choose a TZERO within "
            "float64's integer precision"
        )


def narrowest_code(low: int, high: int) -> str:
    """The narrowest signed TFORM code ('B' is unsigned) whose range holds
    ``[low, high]``, else ``'K'``."""
    for code in ("I", "J", "K"):
        code_low, code_high = CODE_RANGE[code]
        if code_low <= low and high <= code_high:
            return code
    return "K"


def offset_storage(
    name: str, value: Any, zero: int, code: Optional[str]
) -> Tuple[Any, str]:
    """``value - zero`` as the stored integers of TFORM ``code``.

    ``code`` is the caller's TFORM letter, or ``None`` to choose the
    narrowest signed storage that holds every value of the column's dtype
    (uint16 with ``TZERO = 0`` is ``J``), or failing that every value
    present. A value that does not fit raises before anything is written.
    """
    arr = tensor_array(value) if is_tensor(value) else np.asarray(value)
    info = np.iinfo(arr.dtype)
    dtype_lo, dtype_hi = int(info.min), int(info.max)
    if arr.size:
        data_lo, data_hi = int(arr.min()), int(arr.max())
    else:
        data_lo, data_hi = 0, 0
    if code is None:
        code = narrowest_code(dtype_lo - zero, dtype_hi - zero)
    if code not in CODE_RANGE:
        raise ValueError(
            f"column {name!r}: TZERO = {zero} needs an integer TFORM "
            f"(B, I, J or K), not {code!r}"
        )
    low, high = CODE_RANGE[code]
    if not (low <= data_lo - zero and data_hi - zero <= high):
        shift = f" minus TZERO = {zero}" if zero else ""
        raise ValueError(
            f"column {name!r}: values [{data_lo}, {data_hi}]{shift} do not "
            f"fit TFORM {code} [{low}, {high}]"
        )
    # Modulo 2**64 and reinterpreted as int64: exact, since every result was
    # just checked to fit (no float64 round trip for uint64 values).
    shifted = arr.astype(np.uint64) - np.uint64(zero % 2**64)
    stored = shifted.view(np.int64).astype(CODE_DTYPE[code])
    return np.ascontiguousarray(stored), code


def scaled_storage(
    name: str, value: Any, tform: Any
) -> Optional[Tuple[Any, Optional[str]]]:
    """The stored values of a scaled column (a ``bscale`` other than 1, or a
    ``bzero`` that is no integer) of int8 / uint16 / uint32 / uint64 values,
    or variable-length cells of those, with their TFORM code: the values as
    given, which such a column holds as any other dtype's (they are not
    shifted by an offset). Under an integer TFORM they are its integers (a
    value that does not fit raises before anything is written), without
    one those of the narrowest signed code that holds every value of the
    dtype (``J`` for uint16); under ``E`` / ``D`` they are float64, which
    the writer converts (code None). None for any other column or TFORM."""
    code = parse_tform(tform).code if tform is not None else None
    if code in ("E", "D"):
        found = convention_cells(value)
        if found is not None:
            return [cell.astype(np.float64) for cell in found[0]], None
        if (is_tensor(value) or isinstance(value, np.ndarray)) and dtype_convention(
            value.dtype
        ) is not None:
            arr = tensor_array(value) if is_tensor(value) else value
            return np.asarray(arr, dtype=np.float64), None
        return None
    if code is not None and code not in CODE_RANGE:
        return None
    return caller_offset_storage(name, value, tform, 0)


def stored_integer_code(dtype: Any) -> Optional[str]:
    """The TFORM code a scaled column of int8 / uint16 / uint32 / uint64
    values takes without a format (:func:`scaled_storage`): the narrowest
    signed one that holds every value of the dtype. None for any other
    dtype."""
    convention = dtype_convention(dtype)
    if convention is None:
        return None
    return narrowest_code(*shifted_range(*convention))


def convention_cells(value: Any) -> Optional[Tuple[List[Any], Tuple[str, int]]]:
    """The cells of a variable-length column of int8 / uint16 / uint32 /
    uint64 values, as 1-D native-order numpy arrays of that dtype, with its
    offset convention; None for any other value.

    *value* is a list, tuple or 1-D object array (a pandas, polars or Arrow
    list column arrives as one) of arrays, tensors, numpy scalars (one-value
    cells) or None. The column has the dtype the native writer gives it:
    that of its non-empty cells (all one dtype), or with no element at all
    that of its first cell that is not None. A None cell, and an empty cell
    of any dtype, is an empty cell.
    """
    if isinstance(value, np.ndarray):
        if value.dtype != np.object_ or value.ndim != 1:
            return None
    elif isinstance(value, (list, tuple)):
        # A list of numpy scalars alone is a scalar column.
        torch = sys.modules.get("torch")
        arrays = (np.ndarray,) if torch is None else (np.ndarray, torch.Tensor)
        if not any(issubclass(kind, arrays) for kind in set(map(type, value))):
            return None
    else:
        return None
    if not len(value):
        return None
    cells: List[Any] = []
    convention: Optional[Tuple[str, int]] = None
    first: Optional[Tuple[str, int]] = None  # types a column with no element
    is_typed = False
    for cell in value:
        if cell is None:
            cells.append(None)
            continue
        if not (is_tensor(cell) or isinstance(cell, (np.ndarray, np.generic))):
            return None
        if cell.ndim > 1:
            return None  # the native writer refuses it
        found = dtype_convention(cell.dtype)
        if not is_typed:
            first, is_typed = found, True
        if (cell.numel() if is_tensor(cell) else cell.size) == 0:
            cells.append(None)
            continue
        if found is None or (convention is not None and found != convention):
            return None  # another dtype, or mixed ones (which are refused)
        convention = found
        if is_tensor(cell):
            cell = tensor_array(cell)
        dtype = cell.dtype.newbyteorder("=")
        cells.append(np.ascontiguousarray(np.asarray(cell).reshape(-1), dtype=dtype))
    convention = convention or first
    if convention is None:
        return None
    empty = np.empty(0, dtype=CONVENTION_DTYPE[convention[0]])
    return [empty if c is None else c for c in cells], convention


def caller_offset_storage(
    name: str, value: Any, tform: Any, zero: int
) -> Optional[Tuple[Any, str]]:
    """``offset_storage`` of an int8 / uint16 / uint32 / uint64 array or
    tensor, or of each variable-length cell of those (``convention_cells``;
    a list back), whose convention offset is not the caller's *zero*, in the
    code of the caller's TFORM (*tform*, or None); None for any other
    column. A *zero* float64 cannot hold is refused (``check_zero_is_exact``)
    before the values are checked against the code."""
    found = convention_cells(value)
    convention: Optional[Tuple[str, int]]
    cells: Optional[List[Any]] = None
    if found is not None:
        cells, convention = found
    elif is_tensor(value) or isinstance(value, np.ndarray):
        convention = dtype_convention(value.dtype)
    else:
        return None
    if convention is None or convention[1] == zero:
        return None
    check_zero_is_exact(name, zero)
    code = parse_tform(tform).code if tform is not None else None
    if cells is None:
        return offset_storage(name, value, zero, code)
    # Every cell gets the same code: it is chosen from the dtype's range.
    stored = [offset_storage(name, cell, zero, code) for cell in cells]
    return [cell for cell, _ in stored], stored[0][1]
