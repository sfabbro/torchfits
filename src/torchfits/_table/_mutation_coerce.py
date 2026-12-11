"""Table mutation coercion helpers and internal normalization."""

from __future__ import annotations

import math
import os

from typing import TYPE_CHECKING, Any, NamedTuple, Optional

import torch

if TYPE_CHECKING:
    import numpy as np

from .._errors import UnknownColumnError
from .._io_engine.caches import invalidate_path_caches as _invalidate_path_caches
from .._table.utils import (
    _arrow_column_to_python,
    _parse_tform,
)
from ._scaled_int import count_outside_int64, exact_stored_codes

# -- module-level dtype maps (populated once on first use) -----------------------

_VLA_DTYPE_MAP: dict[str, Any] = {}
_COMPLEX_DTYPE_MAP: dict[str, Any] = {}
_COMPLEX_TFORM_CODES: frozenset[str] = frozenset({"C", "M"})
_UNSIGNED_TZERO = {"B": -128, "I": 32768, "J": 2**31, "K": 2**63}
# Fixed-width dtypes FITS stores through the TZERO convention (numpy dtype
# str without byte order -> stored TFORM code).
_OFFSET_CONVENTION_CODE = {"i1": "B", "u2": "I", "u4": "J", "u8": "K"}


def _flat_cells(value: Any) -> Any:
    """``(N, d1, d2, ...)`` -> ``(N, d1*d2*...)``; unlike ``reshape(N, -1)``
    this also works for ``N == 0`` (a zero-row append of N-D cells)."""
    return value.reshape(value.shape[0], math.prod(value.shape[1:]))


def _ensure_dtype_maps() -> None:
    """Fill ``_VLA_DTYPE_MAP`` / ``_COMPLEX_DTYPE_MAP`` once (numpy-backed)."""
    global _VLA_DTYPE_MAP, _COMPLEX_DTYPE_MAP
    if _COMPLEX_DTYPE_MAP:
        return
    import numpy as np

    _VLA_DTYPE_MAP = {
        "L": np.bool_,
        "B": np.uint8,
        "I": np.int16,
        "J": np.int32,
        "K": np.int64,
        "E": np.float32,
        "D": np.float64,
        "C": np.complex64,
        "M": np.complex128,
    }
    _COMPLEX_DTYPE_MAP = {"C": np.complex64, "M": np.complex128}


def _mutation_cache_barrier(path: str) -> None:
    """Invalidate path-local caches around a table mutation.

    Called once before and once after the on-disk rewrite/append/delete op
    in each mutation function below, so callers never observe a stale
    handle or cached read for ``path``. Does not clear unrelated paths.
    """
    _invalidate_path_caches(path)


# -- helpers moved from write section (used only by mutation) --------------------


def _infer_fits_scalar_code(arr: "np.ndarray") -> str:
    kind = arr.dtype.kind
    itemsize = arr.dtype.itemsize
    if kind == "b":
        return "L"
    if kind == "u" and itemsize == 1:
        return "B"
    if kind == "u" and itemsize in (2, 4, 8):
        signed = {2: "int16", 4: "int32", 8: "int64"}[itemsize]
        raise TypeError(
            f"Cannot infer FITS TFORM for dtype={arr.dtype}: FITS has no native "
            f"unsigned {itemsize * 8}-bit integer format. Cast the column to "
            f"{signed} (values will be reinterpreted, not rescaled), or write it "
            "explicitly as a signed column with a BZERO offset (the FITS unsigned "
            "convention) instead of relying on format inference."
        )
    if kind == "i" and itemsize == 2:
        return "I"
    if kind == "i" and itemsize == 4:
        return "J"
    if kind == "i" and itemsize == 8:
        return "K"
    if kind == "f" and itemsize == 4:
        return "E"
    if kind == "f" and itemsize == 8:
        return "D"
    if kind == "c" and itemsize == 8:
        return "C"
    if kind == "c" and itemsize == 16:
        return "M"
    raise TypeError(f"Cannot infer FITS TFORM for dtype={arr.dtype}")


def _infer_fits_format(arr: "np.ndarray") -> str:
    import numpy as np

    if arr.ndim == 0:
        arr = arr.reshape(1)

    if arr.ndim == 1 and arr.dtype.kind in {"U", "S"}:
        if arr.dtype.kind == "U":
            width = max(1, int(max((len(x) for x in arr.tolist()), default=1)))
        else:
            width = max(1, int(arr.dtype.itemsize))
        return f"{width}A"

    if arr.dtype == np.object_:
        raise TypeError("Object/VLA columns require explicit schema['format']")

    # uint16/32/64 and int8 take the FITS offset convention (I/J/K/B plus
    # TZERO), as table.write does; the rewrite applies the offset.
    base = _OFFSET_CONVENTION_CODE.get(arr.dtype.str[1:]) or _infer_fits_scalar_code(
        arr
    )
    if arr.ndim == 1:
        return f"1{base}"
    repeat = int(np.prod(arr.shape[1:]))
    return f"{repeat}{base}"


def _prepare_array_for_column(arr: "np.ndarray", fmt: str) -> "np.ndarray":
    import numpy as np

    if arr.ndim == 0:
        return arr.reshape(1)

    tform = str(fmt).strip().upper()
    if tform.endswith("A") and arr.ndim == 2 and arr.dtype == np.uint8:
        width = int(arr.shape[1])
        return (
            np.ascontiguousarray(arr).view(np.dtype(f"S{width}")).reshape(arr.shape[0])
        )

    if arr.ndim > 2:
        flat: "np.ndarray" = _flat_cells(arr)
        return flat

    return arr


# -- row/value normalization ----------------------------------------------------


def _default_table_column_values(
    name: str,
    tform: str,
    num_rows: int,
    tnull: Any = None,
    unsigned_dtype: str | None = None,
) -> Any:
    import numpy as np

    _ensure_dtype_maps()

    is_vla, code, repeat = _parse_tform(tform)
    if repeat <= 0:
        repeat = 1

    if is_vla:
        dtype = _VLA_DTYPE_MAP.get(code, np.float32)
        return [np.asarray([], dtype=dtype) for _ in range(num_rows)]

    if code == "A":
        return [""] * num_rows

    if code in _COMPLEX_TFORM_CODES:
        dtype = _COMPLEX_DTYPE_MAP[code]
        shape = (num_rows,) if repeat == 1 else (num_rows, repeat)
        return np.zeros(shape, dtype=dtype)

    dtype_map = {
        "L": np.bool_,
        "X": np.uint8,
        "B": np.uint8,
        "I": np.int16,
        "J": np.int32,
        "K": np.int64,
        "E": np.float32,
        "D": np.float64,
    }
    dtype = dtype_map.get(code, np.float32)
    if unsigned_dtype is not None:
        # Unsigned-convention columns take their values (raw + TZERO), so the
        # default and its TNULL must be in that domain too.
        dtype = np.dtype(unsigned_dtype)
        if tnull is not None:
            from ..fits_schema import decoded_tnull

            tnull = decoded_tnull(tnull, tform, 1.0, _UNSIGNED_TZERO[code])
    shape = (num_rows,) if repeat == 1 else (num_rows, repeat)

    if tnull is not None and code not in {"A", "C", "M"}:
        try:
            fill: Any = np.asarray(tnull, dtype=dtype).item()
            return np.full(shape, fill, dtype=dtype)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"cannot coerce TNULL={tnull!r} for column {name!r} dtype {dtype}"
            ) from exc
    return np.zeros(shape, dtype=dtype)


def _column_scaling_map(
    header_map: dict[str, Any], unsigned: dict[str, str]
) -> dict[str, tuple[float, float]]:
    """``{name: (TSCAL, TZERO)}`` of the scaled, non-unsigned-convention columns."""
    from ..fits_schema import iter_table_columns

    out: dict[str, tuple[float, float]] = {}
    for col in iter_table_columns(header_map):
        if col.name in unsigned:
            continue
        # TSCAL 0 is a scale (every cell reads as TZERO), not a missing card.
        tscal = 1.0 if col.tscal is None else float(col.tscal)
        tzero = 0.0 if col.tzero is None else float(col.tzero)
        if tscal != 1.0 or tzero != 0.0:
            out[col.name] = (tscal, tzero)
    return out


# CFITSIO's accepted double range for each stored integer type (fitsio2.h
# DUCHAR/DSHRT/DINT/DLONGLONG_MIN/MAX). The 64-bit upper bound is 2**63 in
# float64, which CFITSIO lets through to an overflowing cast; it is refused
# here (exclusive bound) instead.
_STORED_DOUBLE_WINDOW: dict[str, tuple[float, float, bool]] = {
    "B": (-0.49, 255.49, False),
    "I": (-32768.49, 32767.49, False),
    "J": (-2147483648.49, 2147483647.49, False),
    "K": (-9.2233720368547758e18, 2.0**63, True),
}


def _ascii_integer_field_bounds(tform: Any) -> tuple[int, int] | None:
    """``(low, high)`` of an ASCII-table ``Iw`` field: the integers whose text
    fits in ``w`` characters (within int64), or None for any other TFORM.

    The code-first ``Iw`` form is the ASCII one; a binary TFORM puts its
    repeat first (``1I``), so ``I8`` is not a 16-bit integer.
    """
    import re

    match = re.fullmatch(r"\s*I\s*(\d+)\s*", str(tform), re.IGNORECASE)
    if match is None or int(match.group(1)) < 1:
        return None
    width = int(match.group(1))
    return max(1 - 10 ** (width - 1), -(2**63)), min(10**width - 1, 2**63 - 1)


def _check_numeric_coercion(
    col_name: str,
    arr: Any,
    tform: Any,
    unsigned_dtype: str | None = None,
    scaling: tuple[float, float] | None = None,
    *,
    stacklevel: int = 3,
) -> Any:
    """Check *arr* against an integer-TFORM column before anything is written.

    A value the column cannot hold is refused with ValueError: CFITSIO writes
    the rows before it reports the overflow, which left the file modified
    behind the error (update_rows) or failed with an opaque RuntimeError
    (append_rows / insert_rows). Float values (and any value for a scaled
    column) are checked the way CFITSIO converts them: ``(value - TZERO) /
    TSCAL`` must fall in the stored type's range, then is truncated toward
    zero (unscaled column, warned about when it drops a fraction) or rounded
    half away from zero (TSCAL/TZERO, including the unsigned conventions).

    Returns the exact int64 stored codes when an integer payload of a scaled
    ``K`` column needs them (see ``exact_stored_codes``), else None: the
    writers must store those codes as given, without TSCAL/TZERO.
    """
    if not tform:
        return None
    is_vla, code, _repeat = _parse_tform(str(tform))
    if is_vla or code not in {"B", "I", "J", "K"}:
        return None
    if arr.dtype.kind not in {"f", "i", "u"}:
        return None
    import numpy as _np

    ascii_bounds = _ascii_integer_field_bounds(tform)
    if arr.dtype.kind == "f" or scaling is not None:
        exact = None
        if scaling is not None:
            scale, zero = scaling
            exact = exact_stored_codes(arr, scale, zero) if code == "K" else None
        elif unsigned_dtype is not None:
            scale, zero = 1.0, float(_UNSIGNED_TZERO[code])
        else:
            scale, zero = 1.0, 0.0
        if exact is not None:
            # Integers past 2**53: judged on the exact codes, which the
            # writers then store as given.
            out_of_range = count_outside_int64(exact)
        else:
            values = _np.asarray(arr, dtype=_np.float64)
            finite = values[_np.isfinite(values)]
            n_nonfinite = int(values.size - finite.size)
            lo, hi, hi_exclusive = _STORED_DOUBLE_WINDOW[code]
            if ascii_bounds is not None:
                lo, hi, hi_exclusive = (
                    ascii_bounds[0] - 0.49,
                    ascii_bounds[1] + 0.49,
                    False,
                )
            truncates = scale == 1.0 and zero == 0.0
            if code == "K" and scale == 1.0 and zero == 2.0**63:
                # uint64: CFITSIO truncates the value and flips the sign bit.
                stored, lo, hi, truncates = finite, -0.49, 2.0**64, True
            elif truncates:
                stored = finite
            elif scale == 0.0:
                # Every stored code reads back as TZERO, and CFITSIO divides by
                # the zero scale: no value can be written.
                stored = _np.full(finite.shape, _np.inf)
            else:
                stored = (finite - zero) / scale
            too_high = stored >= hi if hi_exclusive or hi == 2.0**64 else stored > hi
            out_of_range = int(_np.count_nonzero((stored < lo) | too_high))
        if out_of_range:
            if unsigned_dtype is not None and scaling is None:
                bits = {"B": 8, "I": 16, "J": 32, "K": 64}[code]
                low, high = (
                    (-128, 127) if unsigned_dtype == "int8" else (0, (1 << bits) - 1)
                )
                where = f"[{low}, {high}] ({unsigned_dtype})"
            elif scaling is not None:
                where = (
                    f"the stored range of '{tform}' once scaled as "
                    f"(value - {zero!r}) / {scale!r}"
                )
            elif ascii_bounds is not None:
                where = f"[{ascii_bounds[0]}, {ascii_bounds[1]}]"
            else:
                bits = {"B": 8, "I": 16, "J": 32, "K": 64}[code]
                low, high = (
                    (0, 255)
                    if code == "B"
                    else (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
                )
                where = f"[{low}, {high}]"
            raise ValueError(
                f"Column '{col_name}' has integer FITS format '{tform}': "
                f"{out_of_range} value(s) fall outside {where}; nothing was written"
            )
        if exact is not None:
            return _np.array(exact, dtype=_np.int64).reshape(arr.shape)
        parts = []
        if arr.dtype.kind == "f" and (truncates or scaling is None):
            non_integral = int(_np.count_nonzero(finite != _np.trunc(finite)))
            if non_integral:
                how = "truncated toward zero" if truncates else "rounded to an integer"
                parts.append(f"{non_integral} non-integral value(s) will be {how}")
        if n_nonfinite:
            parts.append(f"{n_nonfinite} non-finite value(s) will become undefined")
        if parts:
            import warnings

            warnings.warn(
                f"Column '{col_name}' has integer FITS format '{tform}': "
                + " and ".join(parts)
                + ". Cast explicitly to silence this warning.",
                RuntimeWarning,
                stacklevel=stacklevel,
            )
        return None

    bits = {"B": 8, "I": 16, "J": 32, "K": 64}[code]
    if ascii_bounds is not None:
        low, high = ascii_bounds
    elif unsigned_dtype == "int8":
        # Signed-byte convention: 'B' with TZERO = -128.
        low, high = -128, 127
    elif code == "B" or unsigned_dtype is not None:
        # 'B' is unsigned bytes; TZERO = 2**(bits-1) makes I/J/K unsigned.
        low, high = 0, (1 << bits) - 1
    else:
        low, high = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    if arr.dtype.kind == "u":
        out_of_range = int(_np.count_nonzero(arr > high))
    else:
        out_of_range = int(_np.count_nonzero((arr > high) | (arr < low)))
    if out_of_range:
        raise ValueError(
            f"Column '{col_name}' has integer FITS format '{tform}': "
            f"{out_of_range} value(s) fall outside [{low}, {high}]; "
            "nothing was written"
        )
    return None


def _fills_as_undefined(tform: str, tnull: Any) -> bool:
    """Whether an omitted binary-table column is filled with its undefined value.

    Integer columns have one only with a ``TNULL`` card; floating-point and
    complex columns use NaN.
    """
    if not tform:
        return False
    is_vla, code, _repeat = _parse_tform(tform)
    if is_vla:
        return False
    if code in {"E", "D", "C", "M"}:
        return True
    return code in {"B", "I", "J", "K"} and tnull is not None


def _normalize_mutation_rows(
    rows: dict[str, Any],
    columns: list[str],
    tform_map: dict[str, str],
    tnull_map: dict[str, Any],
    *,
    allow_partial: bool,
    unsigned_dtypes: Optional[dict[str, str]] = None,
    scaling: Optional[dict[str, tuple[float, float]]] = None,
    binary_table: bool = False,
) -> tuple[dict[str, Any], int, list[str]]:
    """Coerce an ``append_rows`` / ``insert_rows`` payload to the table.

    Returns ``(normalized, expected_rows, stored)``: ``stored`` names the
    columns replaced by exact stored codes, which the writer must store
    without TSCAL/TZERO.
    """
    rows_by_name = {str(k): v for k, v in rows.items()}
    input_columns = set(rows_by_name)
    expected_columns = set(columns)
    extra = sorted(input_columns - expected_columns)
    if extra:
        raise UnknownColumnError.for_names(extra, columns)
    if not input_columns:
        raise ValueError("rows must include at least one column")

    if not allow_partial and input_columns != expected_columns:
        missing = sorted(expected_columns - input_columns)
        raise ValueError(
            "Mutation payload must provide every table column; "
            f"missing={missing}, extra={extra}"
        )

    string_widths: dict[str, int] = {}
    vla_codes: dict[str, str] = {}
    complex_codes: dict[str, str] = {}
    for col_name in input_columns:
        tform = tform_map.get(col_name, "")
        if not tform:
            continue
        is_vla, code, repeat = _parse_tform(tform)
        if is_vla:
            vla_codes[col_name] = code
        elif code in _COMPLEX_TFORM_CODES:
            complex_codes[col_name] = code
        elif code == "A":
            string_widths[col_name] = repeat

    normalized: dict[str, Any] = {}
    expected_rows: Optional[int] = None
    deferred_defaults: list[str] = []
    stored: list[str] = []

    for col_name in columns:
        if col_name not in rows_by_name:
            deferred_defaults.append(col_name)
            continue

        value = rows_by_name[col_name]
        if col_name in vla_codes:
            values = _coerce_table_vla_values(
                col_name, value, vla_codes[col_name], expected_rows=expected_rows
            )
            if expected_rows is None:
                expected_rows = len(values)
            normalized[col_name] = values
        elif col_name in string_widths:
            values = _clip_strings_to_width(  # type: ignore[assignment]
                col_name,
                _coerce_table_string_values(
                    col_name, value, expected_rows=expected_rows
                ),
                string_widths[col_name],
            )
            if expected_rows is None:
                expected_rows = len(values)
            normalized[col_name] = values
        elif col_name in complex_codes:
            arr = _coerce_table_complex_values(
                col_name,
                value,
                complex_codes[col_name],
                expected_rows=expected_rows,
                allow_2d=True,
            )
            if expected_rows is None:
                expected_rows = int(arr.shape[0])
            normalized[col_name] = arr
        else:
            arr = _coerce_table_column_array(
                col_name,
                value,
                expected_rows=expected_rows,
                allow_2d=True,
                logical=_is_logical_tform(tform_map.get(col_name, "")),
            )
            if expected_rows is None:
                expected_rows = int(arr.shape[0])
            # user -> append_rows/insert_rows -> here -> check: stacklevel 4.
            exact = _check_numeric_coercion(
                col_name,
                arr,
                tform_map.get(col_name),
                (unsigned_dtypes or {}).get(col_name),
                (scaling or {}).get(col_name),
                stacklevel=4,
            )
            if exact is not None:
                arr = exact
                stored.append(col_name)
            normalized[col_name] = arr

    if expected_rows is None:
        raise ValueError("Could not infer row count from mutation payload")
    if expected_rows <= 0:
        return {}, 0, []

    for col_name in deferred_defaults:
        tform = tform_map.get(col_name, "")
        if binary_table and _fills_as_undefined(tform, tnull_map.get(col_name)):
            # The native writer stores the column's undefined value as-is
            # (TNULL for integers, NaN for floats). Handing it TNULL as data
            # applied TSCAL/TZERO to it, so the row did not read back null.
            normalized[col_name] = None
            continue
        default_value = _default_table_column_values(
            col_name,
            tform,
            expected_rows,
            tnull=tnull_map.get(col_name),
            unsigned_dtype=(unsigned_dtypes or {}).get(col_name),
        )
        normalized[col_name] = _normalize_column_values_for_format(
            col_name,
            default_value,
            tform,
            expected_rows,
        )

    return normalized, expected_rows, stored


def _is_object_payload(value: Any) -> bool:
    """A list / tuple / object array (cells a numpy array cannot type)."""
    import numpy as np

    if isinstance(value, np.ndarray):
        return bool(value.dtype == np.object_)
    return isinstance(value, (list, tuple))


def _is_logical_tform(tform: Any) -> int:
    """The repeat of a fixed-width logical (``L``) TFORM, else 0."""
    if not tform:
        return 0
    is_vla, code, repeat = _parse_tform(str(tform))
    return int(repeat or 1) if not is_vla and code == "L" else 0


class _UpdateColumnCodes(NamedTuple):
    """Per-column storage class for an ``update_rows`` payload."""

    vla: dict[str, str]  # name -> VLA element code
    complex: dict[str, str]  # name -> complex TFORM code (C / M)
    string_widths: dict[str, int]  # name -> fixed A width


def _update_column_codes(tform_map: dict[str, Any]) -> _UpdateColumnCodes:
    """Classify the table's columns by how ``update_rows`` coerces them."""
    codes = _UpdateColumnCodes({}, {}, {})
    _ensure_dtype_maps()
    for name, tform in tform_map.items():
        if not tform:
            continue
        is_vla, code, repeat = _parse_tform(tform)
        if is_vla:
            codes.vla[name] = code
        elif code in _COMPLEX_TFORM_CODES:
            codes.complex[name] = code
        elif code == "A":
            codes.string_widths[name] = repeat
    return codes


def _normalize_update_rows(
    rows: dict[str, Any],
    codes: _UpdateColumnCodes,
    tform_map: dict[str, Any],
    unsigned_names: dict[str, str],
    scaling: dict[str, Any],
) -> tuple[dict[str, Any], Optional[int], list[str]]:
    """Coerce an ``update_rows`` payload to the writer's column layout.

    Returns ``(normalized, expected_rows, stored)``; ``expected_rows`` is
    ``None`` when the payload has no columns, and ``stored`` names the
    columns replaced by exact stored codes (see ``_check_numeric_coercion``).
    Every column must have the same row count as the first one.
    """
    normalized: dict[str, Any] = {}
    expected_rows: Optional[int] = None
    stored: list[str] = []
    for name, value in rows.items():
        col_name = str(name)
        if col_name in codes.vla:
            values = _coerce_table_vla_values(
                col_name, value, codes.vla[col_name], expected_rows=expected_rows
            )
            if expected_rows is None:
                expected_rows = len(values)
            normalized[col_name] = values
        elif col_name in codes.string_widths:
            width = codes.string_widths[col_name]
            texts = _clip_strings_to_width(
                col_name,
                _coerce_table_string_values(
                    col_name, value, expected_rows=expected_rows
                ),
                width,
            )
            if expected_rows is None:
                expected_rows = len(texts)
            import numpy as _np

            arr = _np.full((expected_rows, width), 0x20, dtype=_np.uint8)
            for i, text in enumerate(texts):
                if text:
                    arr[i, : len(text)] = _np.frombuffer(
                        text.encode("ascii"), dtype=_np.uint8
                    )
            normalized[col_name] = arr
        elif col_name in codes.complex:
            arr = _coerce_table_complex_values(
                col_name,
                value,
                codes.complex[col_name],
                expected_rows=expected_rows,
                allow_2d=True,
            )
            if expected_rows is None:
                expected_rows = int(arr.shape[0])
            normalized[col_name] = arr
        else:
            arr = _coerce_table_column_array(
                col_name,
                value,
                expected_rows=expected_rows,
                allow_2d=True,
                logical=_is_logical_tform(tform_map.get(col_name, "")),
            )
            if expected_rows is None:
                expected_rows = int(arr.shape[0])
            exact = _check_numeric_coercion(
                col_name,
                arr,
                tform_map.get(col_name),
                unsigned_names.get(col_name),
                scaling.get(col_name),
            )
            if exact is not None:
                arr = exact
                stored.append(col_name)
            elif unsigned_names.get(col_name) == "uint64" and arr.dtype.kind == "i":
                # Physical uint64 values (negatives refused above): send them
                # as uint64 so every writer applies the TZERO = 2**63 offset.
                arr = arr.astype("uint64")
            normalized[col_name] = arr
    return normalized, expected_rows, stored


# Bytes per element of each binary-table TFORM code (X is per 8 bits, P/Q
# are heap descriptors).
_TFORM_BYTES = {
    "L": 1,
    "B": 1,
    "A": 1,
    "I": 2,
    "J": 4,
    "K": 8,
    "E": 4,
    "D": 8,
    "C": 8,
    "M": 16,
    "P": 8,
    "Q": 16,
}


def _logical_null_masks(path: str, hdu: int, names: list[str]) -> dict[str, Any]:
    """``{column: (nrows, repeat) bool mask}`` of the FITS logical nulls (byte
    0) of the fixed-width logical columns *names* of BINTABLE *hdu*, read
    from the data unit: the decoded columns read them as False, and a table
    rewritten from those reads would store them as 'F'."""
    import numpy as np

    from .._fits_structure import iter_fits_hdus
    from ..fits_schema import iter_table_columns
    import torchfits

    header = torchfits.read_header(path, hdu)
    if str(header.get("XTENSION", "")).strip().upper() != "BINTABLE" or header.get(
        "ZTABLE"
    ):
        return {}
    offsets: dict[str, tuple[int, int]] = {}
    at = 0
    for col in iter_table_columns(header):
        info = col.tform_info
        code = (info.vla_descriptor or info.code or "").upper()
        repeat = 1 if info.vla else int(info.repeat)
        width = (repeat + 7) // 8 if code == "X" else repeat * _TFORM_BYTES.get(code, 0)
        if code == "L" and not info.vla and col.name in names and repeat:
            offsets[col.name] = (at, repeat)
        at += width
    if not offsets:
        return {}
    nrows, row_bytes = int(header.get("NAXIS2", 0)), int(header.get("NAXIS1", 0))
    if not nrows or at != row_bytes:
        return {}  # a layout this walk does not account for: keep the reads
    with open(path, "rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        extent = next(
            (
                e
                for e in iter_fits_hdus(handle, size, check_data=False)
                if e.index == hdu
            ),
            None,
        )
    if extent is None:
        return {}
    rows = np.memmap(
        path, np.uint8, "r", offset=extent.data_start, shape=(nrows, row_bytes)
    )
    masks = {}
    for name, (start, repeat) in offsets.items():
        mask = np.asarray(rows[:, start : start + repeat] == 0)
        if mask.any():
            masks[name] = mask
    del rows
    return masks


def _read_table_for_rewrite(path: str, hdu: int, columns: list[str]) -> dict[str, Any]:
    import numpy as np
    import torchfits

    with torchfits.open(path) as hdul:
        table_hdu = hdul[hdu]
        schema = table_hdu.schema if hasattr(table_hdu, "schema") else {}
        string_cols = set(schema.get("string_columns", []))
        vla_cols = set(schema.get("vla_columns", []))

        out: dict[str, Any] = {}
        for name in columns:
            if name in vla_cols:
                values = table_hdu.get_vla_column(name)  # type: ignore[union-attr]
                converted = []
                for item in values:
                    if isinstance(item, torch.Tensor):
                        t = item.detach()
                        if t.device.type != "cpu":
                            t = t.cpu()
                        converted.append(np.ascontiguousarray(t.numpy()))
                    else:
                        converted.append(np.ascontiguousarray(np.asarray(item)))
                out[name] = converted
            elif name in string_cols:
                out[name] = table_hdu.get_string_column(name)  # type: ignore[union-attr]
            else:
                value = table_hdu[name]  # type: ignore[index]
                if isinstance(value, torch.Tensor):
                    t = value.detach()
                    if t.device.type != "cpu":
                        t = t.cpu()
                    if not t.is_contiguous():
                        t = t.contiguous()
                    out[name] = np.ascontiguousarray(t.numpy())
                else:
                    out[name] = np.ascontiguousarray(np.asarray(value))
    # Logical nulls read as False: keep them nulls in the rewritten table.
    from .._io_engine._write_helpers import logical_nulls

    bools = [n for n, v in out.items() if getattr(v, "dtype", None) == np.bool_]
    if bools:
        try:
            masks = _logical_null_masks(path, hdu, bools)
        except (OSError, ValueError):
            masks = {}
        for name, mask in masks.items():
            out[name] = logical_nulls(out[name], mask.reshape(out[name].shape))
    return out


def _merge_insert_column(existing: Any, inserted: Any, row: int) -> Any:
    import numpy as np

    if isinstance(existing, list):
        if isinstance(inserted, list):
            values = inserted
        elif isinstance(inserted, np.ndarray):
            values = inserted.tolist()
        else:
            values = [inserted]
        return list(existing[:row]) + values + list(existing[row:])

    old_arr = np.asarray(existing)
    new_arr = np.asarray(inserted, dtype=old_arr.dtype)
    if old_arr.ndim == 2 and new_arr.ndim == 1 and old_arr.shape[1] == 1:
        new_arr = new_arr.reshape(-1, 1)
    if old_arr.ndim == 1 and new_arr.ndim == 2 and new_arr.shape[1] == 1:
        new_arr = new_arr.reshape(-1)
    out = np.concatenate([old_arr[:row], new_arr, old_arr[row:]], axis=0)
    return np.ascontiguousarray(out)


def _delete_column_rows(existing: Any, start0: int, num_rows: int) -> Any:
    import numpy as np

    if isinstance(existing, list):
        return list(existing[:start0]) + list(existing[start0 + num_rows :])

    arr = np.asarray(existing)
    out = np.concatenate([arr[:start0], arr[start0 + num_rows :]], axis=0)
    return np.ascontiguousarray(out)


def _coerce_rows_from_arrow(rows: Any) -> Any:
    try:
        import pyarrow as pa
    except ImportError:
        return rows

    if isinstance(rows, pa.RecordBatch):
        rows = pa.Table.from_batches([rows])
    if isinstance(rows, pa.Table):
        out: dict[str, Any] = {}
        for field in rows.schema:
            name = field.name
            out[name] = _arrow_column_to_python(pa, rows[name], name)
        return out
    return rows


# -- column value coercion helpers ----------------------------------------------


def _coerce_table_column_array(
    name: str,
    value: Any,
    *,
    expected_rows: Optional[int] = None,
    allow_2d: bool = True,
    logical: int = 0,
) -> "np.ndarray":
    """*value* as the numpy array a fixed-width column write takes.

    ``logical``: the repeat of the target logical (``L``) column (0: not a
    logical column). Booleans with nulls -- cells of any one shape, a null
    cell, or nulls only -- are then FITS logical nulls, as ``table.write``
    stores them; other columns have no undefined boolean.
    """
    import numpy as np

    _ensure_dtype_maps()
    from .._io_engine._write_helpers import is_logical_nulls

    encoded: Any = value if logical and is_logical_nulls(value) else None
    if logical and _is_object_payload(value):
        from .._io_engine._write_helpers import (
            _is_null,
            logical_nulls,
            logical_with_nulls,
        )

        encoded = logical_with_nulls(value, name)
        if encoded is None and len(value) and all(_is_null(x) for x in value):
            shape = (len(value),) if logical == 1 else (len(value), logical)
            encoded = logical_nulls(np.zeros(shape, bool), np.ones(shape, bool))
    if encoded is not None:
        # A boolean column with logical nulls stays one (see
        # split_logical_nulls): only its geometry is checked here.
        if encoded.ndim > 2:
            encoded = encoded.reshape(len(encoded), -1)
        if encoded.ndim == 2 and not allow_2d:
            raise ValueError(f"Column '{name}' must be 1D for this operation")
        if expected_rows is not None and encoded.shape[0] != expected_rows:
            raise ValueError(
                f"Column '{name}' has {encoded.shape[0]} rows, expected {expected_rows}"
            )
        return np.asanyarray(encoded)  # the masked array itself
    if isinstance(value, torch.Tensor):
        tensor = value.detach()
        if tensor.device.type != "cpu":
            tensor = tensor.cpu()
        if tensor.dim() == 0:
            tensor = tensor.reshape(1)
        if tensor.dim() == 2 and not allow_2d:
            raise ValueError(f"Column '{name}' must be 1D for this operation")
        if tensor.dim() > 2 and allow_2d:
            # N-D cells (a TDIM column) are stored flat, row by row.
            tensor = _flat_cells(tensor)
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        arr = tensor.numpy()
    else:
        # Python ints past int64 stay exact uint64, not float64.
        arr = np.asarray(_exact_int_list(value))
        if arr.ndim == 0:
            arr = arr.reshape(1)

    if arr.dtype == np.object_:
        raise TypeError(f"Column '{name}' with object dtype is not supported")
    if arr.dtype.kind in {"U", "S"}:
        raise TypeError(f"Column '{name}' string dtype is not supported")
    if arr.dtype.kind == "c":
        raise TypeError(f"Column '{name}' complex dtype is not supported")

    if arr.ndim == 2 and not allow_2d:
        raise ValueError(f"Column '{name}' must be 1D for this operation")
    if arr.ndim > 2 and allow_2d:
        arr = _flat_cells(arr)
    if arr.ndim > 2:
        raise ValueError(f"Column '{name}' must be 1D or 2D, got {arr.ndim}D")
    if expected_rows is not None and arr.shape[0] != expected_rows:
        raise ValueError(
            f"Column '{name}' has {arr.shape[0]} rows, expected {expected_rows}"
        )

    if arr.dtype.kind not in {"b", "i", "u", "f"}:
        raise TypeError(f"Column '{name}' dtype {arr.dtype} is not supported")
    if not arr.dtype.isnative:
        # A big-endian (astropy) column: the native writer takes native order.
        arr = arr.astype(arr.dtype.newbyteorder("="))
    return np.ascontiguousarray(arr)


def _coerce_table_string_values(
    name: str,
    value: Any,
    *,
    expected_rows: Optional[int] = None,
) -> list[str]:
    import numpy as np

    if isinstance(value, (list, tuple)):
        values = list(value)
    elif isinstance(value, np.ndarray):
        if value.dtype.kind not in {"U", "S"}:
            raise TypeError(f"Column '{name}' string dtype is not supported")
        values = value.astype(str).tolist()
    else:
        values = [value]

    out: list[str] = []
    for item in values:
        text: str | None
        if item is None:
            # A missing string is blank in a fixed-width FITS column, not the
            # text "None".
            text = ""
        elif isinstance(item, (bytes, bytearray, np.bytes_)):
            try:
                text = bytes(item).decode("ascii")
            except UnicodeDecodeError:
                text = None
        else:
            text = str(item)
        if text is None or not text.isascii():
            # Same rule as table.write: FITS 'A' columns hold ASCII. Writing
            # the UTF-8 bytes (or silently dropping characters) corrupts it.
            raise ValueError(
                f"Column '{name}' is a FITS string column and takes ASCII text "
                f"only; got {item!r}"
            )
        out.append(text)

    if expected_rows is not None and len(out) != expected_rows:
        raise ValueError(
            f"Column '{name}' has {len(out)} rows, expected {expected_rows}"
        )
    return out


def _clip_strings_to_width(name: str, values: list[str], width: int) -> list[str]:
    """Clip ASCII values to a fixed-width 'A' column, warning when any is cut."""
    import warnings

    clipped = sum(1 for text in values if len(text) > width)
    if clipped:
        warnings.warn(
            f"Column '{name}' has width {width}: "
            f"{clipped} value(s) were silently clipped to fit. "
            "Shorten values or widen the column to silence.",
            RuntimeWarning,
            stacklevel=4,
        )
        return [text[:width] for text in values]
    return values


def _coerce_table_vla_values(
    name: str,
    value: Any,
    base_code: str,
    *,
    expected_rows: Optional[int] = None,
) -> "list[np.ndarray]":
    import numpy as np

    _ensure_dtype_maps()
    code = base_code.upper()
    if code not in _VLA_DTYPE_MAP:
        raise TypeError(f"Column '{name}' VLA code '{code}' is not supported")
    dtype = _VLA_DTYPE_MAP[code]

    if isinstance(value, np.ndarray) and value.dtype == np.object_:
        items = list(value)
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        raise TypeError(f"Column '{name}' VLA values must be a list/tuple of arrays")

    if expected_rows is not None and len(items) != expected_rows:
        raise ValueError(
            f"Column '{name}' has {len(items)} rows, expected {expected_rows}"
        )

    out: list[np.ndarray] = []
    for item in items:
        if item is None:
            arr = np.asarray([], dtype=dtype)
        elif isinstance(item, torch.Tensor):
            t = item.detach()
            if t.device.type != "cpu":
                t = t.cpu()
            if t.dim() == 0:
                t = t.reshape(1)
            arr = t.numpy().astype(dtype, copy=False)
        else:
            if code == "L" and not isinstance(item, np.ndarray):
                from .._io_engine._write_helpers import _is_null

                if any(_is_null(x) for x in np.ravel(np.asarray(item, dtype=object))):
                    # np.asarray(..., bool) made None False and NaN True.
                    raise ValueError(
                        f"column {name!r}: a null inside a variable-length "
                        "logical cell cannot be written (a whole null cell is "
                        "written as an empty cell); fill the nulls"
                    )
            arr = np.asarray(item, dtype=dtype)

        if arr.ndim > 1:
            arr = arr.reshape(-1)
        out.append(np.ascontiguousarray(arr))

    return out


def _coerce_table_complex_values(
    name: str,
    value: Any,
    code: str,
    *,
    expected_rows: Optional[int] = None,
    allow_2d: bool = True,
) -> "np.ndarray":
    import numpy as np

    _ensure_dtype_maps()
    base = code.upper()
    if base not in _COMPLEX_TFORM_CODES:
        raise TypeError(f"Column '{name}' complex code '{base}' is not supported")
    dtype = _COMPLEX_DTYPE_MAP[base]

    if isinstance(value, torch.Tensor):
        tensor = value.detach()
        if tensor.device.type != "cpu":
            tensor = tensor.cpu()
        if not tensor.is_complex():
            raise TypeError(f"Column '{name}' must be complex")
        if tensor.dim() == 0:
            tensor = tensor.reshape(1)
        if tensor.dim() == 2 and not allow_2d:
            raise ValueError(f"Column '{name}' must be 1D for this operation")
        if tensor.dim() > 2 and allow_2d:
            # N-D cells (a TDIM column) are stored flat, row by row.
            tensor = _flat_cells(tensor)
        arr = tensor.numpy().astype(dtype, copy=False)
    else:
        arr = np.asarray(value, dtype=dtype)
        if arr.ndim == 0:
            arr = arr.reshape(1)

    if arr.ndim == 2 and not allow_2d:
        raise ValueError(f"Column '{name}' must be 1D for this operation")
    if arr.ndim > 2 and allow_2d:
        arr = _flat_cells(arr)
    if arr.ndim > 2:
        raise ValueError(f"Column '{name}' must be 1D or 2D, got {arr.ndim}D")
    if expected_rows is not None and arr.shape[0] != expected_rows:
        raise ValueError(
            f"Column '{name}' has {arr.shape[0]} rows, expected {expected_rows}"
        )
    return np.ascontiguousarray(arr)


# -- column format inference (from write section) --------------------------------


# ASCII-table TFORMs for the binary codes inference produces; the same widths
# the table writer picks for a new ASCII table.
_ASCII_TFORM_FOR_BINARY = {
    "B": "I3",
    "I": "I6",
    "J": "I11",
    "K": "I20",
    "E": "E15.7",
    "D": "E25.15",
}


def _infer_column_format_for_insert(
    name: str, values: Any, *, ascii_table: bool = False
) -> str:
    fmt = _infer_binary_column_format(name, values)
    if not ascii_table:
        return fmt
    dtype = getattr(values, "dtype", None)
    if isinstance(dtype, torch.dtype):
        dtype = torch.empty(0, dtype=dtype).numpy().dtype
    if dtype is not None and getattr(dtype, "str", "")[1:] in _OFFSET_CONVENTION_CODE:
        # The TZERO convention is a binary-table one, and the column's
        # ASCII TFORM is the caller's to give.
        raise ValueError(
            f"Column '{name}' has dtype {dtype}, which an ASCII table cannot hold "
            "without a TZERO offset. Pass format= with an ASCII TFORM (e.g. "
            "'I11') and values of a signed dtype."
        )
    # An ASCII table holds scalar I/F/E/D/A fields only; a binary TFORM such
    # as '1D' made the rewrite fail with "Failed to create table".
    repeat, code = fmt[:-1], fmt[-1]
    if code == "A":
        return f"A{repeat or 1}"
    if repeat in ("", "1") and code in _ASCII_TFORM_FOR_BINARY:
        return _ASCII_TFORM_FOR_BINARY[code]
    raise ValueError(
        f"Column '{name}' (inferred binary TFORM '{fmt}') has no ASCII-table "
        "format: ASCII tables hold scalar integer, float and string fields only. "
        "Pass format= with an ASCII TFORM (e.g. 'I11', 'E15.7', 'A8')."
    )


_PLAIN_STORAGE_DTYPE = {
    "B": "uint8",
    "I": "int16",
    "J": "int32",
    "K": "int64",
    "E": "float32",
    "D": "float64",
}


def _offset_convention_dtype(values: Any) -> Any:
    """numpy dtype of ``values`` when FITS stores it via the TZERO convention
    (uint16/32/64, int8), else None."""
    dtype = getattr(values, "dtype", None)
    if isinstance(dtype, torch.dtype):
        dtype = torch.empty(0, dtype=dtype).numpy().dtype
    if dtype is not None and getattr(dtype, "str", "")[1:] in _OFFSET_CONVENTION_CODE:
        return dtype
    return None


def _replacement_column_layout(
    name: str,
    values: Any,
    *,
    format: Optional[str],
    existing_meta: dict[str, Any],
) -> tuple[Optional[str], Any, bool]:
    """Layout for replace_column when ``values`` use the TZERO convention.

    Returns ``(fmt, values, reset_scaling)``. ``fmt`` None keeps the caller's
    default. ``reset_scaling`` drops the column's old TZERO/TSCAL/TNULL, which
    describe the previous storage and would turn the new cells into floats
    (a 1K column replaced by uint16 kept 1K and gained TZERO=32768).
    """
    import numpy as np

    dtype = _offset_convention_dtype(values)
    if dtype is None:
        return None, values, False
    code = _OFFSET_CONVENTION_CODE[dtype.str[1:]]
    offset = _UNSIGNED_TZERO[code]

    if format is None:
        _vla, old_code, _repeat = _parse_tform(str(existing_meta.get("format", "")))
        old_bzero = existing_meta.get("bzero")
        old_bscale = existing_meta.get("bscale")
        already = (
            old_code == code
            and old_bzero is not None
            and float(old_bzero) == float(offset)
            and float(1.0 if old_bscale is None else old_bscale) == 1.0
        )
        if already:
            return None, values, False
        # The values' dtype wins: replace the layout as table.write would.
        return _infer_binary_column_format(name, values), values, True

    is_vla, fmt_code, _repeat = _parse_tform(format)
    if is_vla:
        return None, values, False
    if fmt_code == code:
        # Same storage code: the TZERO convention for that code applies.
        return None, values, True
    plain = _PLAIN_STORAGE_DTYPE.get(fmt_code)
    if plain is None:
        raise ValueError(
            f"Column '{name}' has dtype {dtype}, which format '{format}' cannot "
            "hold; use a numeric TFORM (B, I, J, K, E or D)"
        )
    arr = values.detach().cpu().numpy() if isinstance(values, torch.Tensor) else values
    arr = np.asarray(arr)
    target = np.dtype(plain)
    if target.kind in "iu" and arr.size:
        info = np.iinfo(target)
        lo, hi = int(arr.min()), int(arr.max())
        if lo < info.min or hi > info.max:
            raise ValueError(
                f"Column '{name}' values span [{lo}, {hi}], which format "
                f"'{format}' (range [{info.min}, {info.max}]) cannot hold; "
                f"use format '{code}' for {dtype} with TZERO={offset}"
            )
    return None, arr.astype(target), True


_OFFSET_CONVENTION_DTYPE = {"B": "int8", "I": "uint16", "J": "uint32", "K": "uint64"}
_STORED_INT_DTYPE = {"B": "uint8", "I": "int16", "J": "int32", "K": "int64"}


def _exact_int_list(values: Any) -> Any:
    """A flat list of Python ints as an exact uint64/int64 array.

    ``np.asarray`` turns ``[2**63 + 1, 2]`` into float64 and loses the low
    bits a uint64 column needs. Anything else is returned unchanged.
    """
    import numpy as np

    if not isinstance(values, (list, tuple)) or not values:
        return values
    if not all(type(v) is int for v in values):
        return values
    lo, hi = min(values), max(values)
    if lo >= 0 and hi > 2**63 - 1 and hi < 2**64:
        return np.array(values, dtype=np.uint64)
    return values


def _physical_to_stored_column(
    name: str,
    arr: "np.ndarray",
    fmt: str,
    meta: dict[str, Any],
    *,
    ascii_table: bool = False,
) -> "np.ndarray":
    """Turn replace_column's physical values into what the rewrite writes.

    ``replace_column`` takes the values a read returns. When the column keeps
    its TSCAL/TZERO layout, the rewrite expects an unsigned-convention column
    as values of its dtype (``uint16`` for ``I`` / ``TZERO = 32768``) and any
    other scaled column as stored codes, ``(value - TZERO) / TSCAL`` (rounded
    half away from zero for integer TFORMs, as CFITSIO does). A value the
    column cannot hold raises ``ValueError`` naming it; nothing is written.
    """
    import numpy as np

    bscale_raw = meta.get("bscale")
    bscale = float(bscale_raw) if bscale_raw is not None else 1.0
    bzero_raw = meta.get("bzero")
    bzero = float(bzero_raw) if bzero_raw is not None else 0.0
    if bscale == 1.0 and bzero == 0.0:
        return arr
    if not isinstance(arr, np.ndarray) or arr.dtype.kind not in "biuf":
        return arr
    if ascii_table:
        # ASCII TFORMs are Iw / Fw.d / Ew.d / Dw.d; integers are stored as
        # text, so int64 bounds them, and there is no unsigned convention.
        first = str(fmt).strip().upper()[:1]
        is_vla, code = False, {"I": "K", "F": "D", "E": "D", "D": "D"}.get(first, "")
    else:
        is_vla, code, _repeat = _parse_tform(fmt)
    if is_vla or code not in {"B", "I", "J", "K", "E", "D"}:
        return arr
    where = f"Column '{name}' (TFORM {fmt}, TSCAL={bscale:g}, TZERO={bzero_raw})"

    offset = None if ascii_table else _UNSIGNED_TZERO.get(code)
    if bscale == 1.0 and offset is not None and bzero == float(offset):
        target = np.dtype(_OFFSET_CONVENTION_DTYPE[code])
        info = np.iinfo(target)
        if arr.dtype.kind == "f":
            if not np.all(np.isfinite(arr)) or np.any(arr != np.trunc(arr)):
                raise ValueError(
                    f"{where} holds {target} values; non-integral or non-finite "
                    "values cannot be stored; nothing was written"
                )
        if arr.size:
            lo, hi = arr.min().item(), arr.max().item()
            if lo < info.min or hi > info.max:
                raise ValueError(
                    f"{where} holds {target} values in [{info.min}, {info.max}]; "
                    f"got values in [{lo}, {hi}]; nothing was written"
                )
        return arr.astype(target)

    if code in {"E", "D"}:
        stored = (arr.astype(np.float64) - bzero) / bscale
        return stored.astype(np.float32 if code == "E" else np.float64)

    stored_dtype = np.dtype(_STORED_INT_DTYPE[code])
    info = np.iinfo(stored_dtype)
    exact = exact_stored_codes(arr, bscale, bzero) if code == "K" else None
    if exact is not None:
        if count_outside_int64(exact):
            hi = float(info.max) * bscale + bzero
            lo = float(info.min) * bscale + bzero
            raise ValueError(
                f"{where} can hold values in [{min(lo, hi):g}, {max(lo, hi):g}]; "
                "nothing was written"
            )
        return np.array(exact, dtype=np.int64).reshape(arr.shape)
    stored = (arr.astype(np.float64) - bzero) / bscale
    finite = np.isfinite(stored)
    tnull = meta.get("tnull")
    if not np.all(finite) and tnull is None:
        raise ValueError(
            f"{where} has no TNULL, so non-finite values cannot be stored; "
            "nothing was written"
        )
    stored = np.where(stored >= 0, np.floor(stored + 0.5), np.ceil(stored - 0.5))
    # stored is integral here; float(2**63 - 1) is 2**63, so the int64 bound
    # is checked as >= max + 1 (2**63 used to pass and wrap to -2**63).
    if np.any(finite & ((stored < info.min) | (stored >= float(info.max) + 1.0))):
        lo = float(info.min) * bscale + bzero
        hi = float(info.max) * bscale + bzero
        raise ValueError(
            f"{where} can hold values in [{min(lo, hi):g}, {max(lo, hi):g}]; "
            "nothing was written"
        )
    out = np.where(finite, stored, 0).astype(stored_dtype)
    if not np.all(finite):
        out[~finite] = int(str(tnull).strip())
    return out


def _infer_binary_column_format(name: str, values: Any) -> str:
    import numpy as np

    if isinstance(values, torch.Tensor):
        tensor = values.detach()
        if tensor.device.type != "cpu":
            tensor = tensor.cpu()
        if tensor.dim() == 0:
            tensor = tensor.reshape(1)
        arr = tensor.numpy()
        return _infer_fits_format(arr)

    if isinstance(values, np.ndarray):
        arr = values
        if arr.ndim == 0:
            arr = arr.reshape(1)
        return _infer_fits_format(arr)

    if isinstance(values, (list, tuple)):
        items = list(values)
        if not items:
            raise ValueError(
                f"Cannot infer FITS format for empty column '{name}'; provide format=..."
            )
        if all(
            isinstance(item, (str, bytes, np.str_, np.bytes_)) or item is None
            for item in items
        ):
            max_len = 1
            for item in items:
                if item is None:
                    continue
                if isinstance(item, bytes):
                    max_len = max(max_len, len(item))
                else:
                    max_len = max(max_len, len(str(item)))
            return f"{max_len}A"

        if any(
            isinstance(item, (list, tuple, np.ndarray, torch.Tensor)) for item in items
        ):
            sample = None
            for item in items:
                if item is None:
                    continue
                if isinstance(item, torch.Tensor):
                    t = item.detach()
                    if t.device.type != "cpu":
                        t = t.cpu()
                    if t.numel() == 0:
                        continue
                    sample = t.numpy()
                    break
                arr_item = np.asarray(item)
                if arr_item.size == 0:
                    continue
                sample = arr_item
                break
            if sample is None:
                raise ValueError(
                    f"Cannot infer VLA base dtype for column '{name}'; provide format=..."
                )
            code = _infer_fits_scalar_code(np.asarray(sample).reshape(-1))
            return f"1P{code}"

        arr = np.asarray(items)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        return _infer_fits_format(arr)

    arr = np.asarray(values)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    return _infer_fits_format(arr)


def _normalize_column_values_for_format(
    name: str,
    values: Any,
    fmt: str,
    expected_rows: int,
) -> Any:
    import numpy as np

    is_vla, code, repeat = _parse_tform(fmt)
    if repeat <= 0:
        repeat = 1

    if is_vla:
        return _coerce_table_vla_values(name, values, code, expected_rows=expected_rows)

    if code == "A":
        return _coerce_table_string_values(name, values, expected_rows=expected_rows)

    if code in _COMPLEX_TFORM_CODES:
        arr = _coerce_table_complex_values(
            name, values, code, expected_rows=expected_rows, allow_2d=True
        )
    else:
        arr = _coerce_table_column_array(
            name,
            values,
            expected_rows=expected_rows,
            allow_2d=True,
            logical=int(repeat or 1) if code == "L" else 0,
        )

    if repeat > 1 and arr.ndim == 1:
        if expected_rows == 1 and arr.size == repeat:
            arr = arr.reshape(1, repeat)
        elif expected_rows > 0 and arr.size == expected_rows * repeat:
            arr = arr.reshape(expected_rows, repeat)

    from .._io_engine._write_helpers import is_logical_nulls

    if not is_logical_nulls(arr):  # a logical column with nulls stays one
        arr = _prepare_array_for_column(np.ascontiguousarray(arr), fmt)
    if (
        isinstance(arr, np.ndarray)
        and arr.ndim > 0
        and int(arr.shape[0]) != expected_rows
    ):
        raise ValueError(
            f"Column '{name}' has {arr.shape[0]} rows, expected {expected_rows}"
        )
    return arr


# -- public column mutation API --------------------------------------------------
