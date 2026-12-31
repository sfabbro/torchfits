"""Table mutation coercion helpers and internal normalization."""

from __future__ import annotations

import functools
import math
import os
import re
import sys

from typing import Any, NamedTuple, Optional

import torch
from .. import _posix
from .._warn import warn_caller


from .._errors import UnknownColumnError
from .._int_codes import (
    ASCII_INT_EXACT,
    CODE_DTYPE,
    CODE_RANGE,
    CONVENTION_DTYPE,
    CONVENTION_OFFSET,
    OFFSET_CONVENTION,
    ascii_integer_storage,
    convention_dtype_of,
    exact_integer_dtype,
    number_array,
)
from .._native_arrays import dtype_name
from .._io_engine._ragged import VLA_DTYPES, Ragged, expand, joined_arrow, ragged
from .._io_engine.caches import invalidate_path_caches
from .._table._cell_shape import numbers_in_cells
from .._table.utils import _arrow_column_to_python, arrow_lists
from ..fits_schema import parse_tform
from ._scaled_int import count_outside_int64, exact_stored_codes
from ._int_checks import (
    _ascii_integer_field_bounds,
    _check_numeric_coercion,
    _check_vla_integers,
    _warn_vla_fractions,
)
from .._numpy import arrow_array, in_one_piece, np, tensor_array

# -- module-level dtype maps (populated once on first use) -----------------------

_VLA_DTYPE_MAP: dict[str, Any] = {}
_COMPLEX_DTYPE_MAP: dict[str, Any] = {}
_COMPLEX_TFORM_CODES: frozenset[str] = frozenset({"C", "M"})


def _flat_cells(value: Any) -> Any:
    """``(N, d1, d2, ...)`` -> ``(N, d1*d2*...)``; unlike ``reshape(N, -1)``
    this also works for ``N == 0`` (a zero-row append of N-D cells)."""
    return value.reshape(value.shape[0], math.prod(value.shape[1:]))


def _writable_contiguous(value: Any, dtype: Any = None) -> "np.ndarray":
    """*value* as a C-contiguous, writable numpy array (of *dtype* if given).

    The native row writers do not take a read-only array: an Arrow column's
    ``to_numpy`` view or a ``np.frombuffer`` array failed with
    ``RuntimeError: std::bad_cast``. Copied only when it is read-only.
    """
    out = np.ascontiguousarray(value, dtype=dtype)
    return out if out.flags.writeable else out.copy()


def _ensure_dtype_maps() -> None:
    """Fill ``_VLA_DTYPE_MAP`` / ``_COMPLEX_DTYPE_MAP`` once (numpy-backed)."""
    global _VLA_DTYPE_MAP, _COMPLEX_DTYPE_MAP
    if _COMPLEX_DTYPE_MAP:
        return
    _VLA_DTYPE_MAP = {
        "L": np.bool_,
        "X": np.bool_,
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
    invalidate_path_caches(path)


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
    convention = OFFSET_CONVENTION.get(arr.dtype.name)
    base = convention[0] if convention else _infer_fits_scalar_code(arr)
    if arr.ndim == 1:
        return f"1{base}"
    repeat = int(np.prod(arr.shape[1:]))
    return f"{repeat}{base}"


def _prepare_array_for_column(arr: "np.ndarray", fmt: str) -> "np.ndarray":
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
    _ensure_dtype_maps()

    info = parse_tform(tform)
    code, repeat = info.code or "", max(info.repeat, 1)

    if info.vla:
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

            tnull = decoded_tnull(tnull, tform, 1.0, CONVENTION_OFFSET[code])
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


def _column_maps(
    header_map: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str], dict[str, tuple[float, float]]]:
    """What the cards of a table say of its columns, by name, in one pass:
    ``TNULLn``; the dtype name of the unsigned conventions
    (``unsigned_column_dtype_names_from_header``); and ``(TSCAL, TZERO)`` of
    the other scaled columns."""
    from ..fits_schema import iter_table_columns

    tnull: dict[str, Any] = {}
    unsigned: dict[str, str] = {}
    scaling: dict[str, tuple[float, float]] = {}
    keys = "".join(header_map).upper()
    if not ("TNULL" in keys or "TSCAL" in keys or "TZERO" in keys):
        return tnull, unsigned, scaling
    binary = str(header_map.get("XTENSION", "")).strip().upper() != "TABLE"
    for col in iter_table_columns(header_map):
        if col.tnull is not None:
            tnull[col.name] = col.tnull
        # TSCAL 0 is a scale (every cell reads as TZERO), not a missing card.
        tscal = 1.0 if col.tscal is None else float(col.tscal)
        tzero = 0.0 if col.tzero is None else float(col.tzero)
        if tscal == 1.0 and tzero == 0.0:
            continue
        dtype = None
        if binary and tscal == 1.0:
            dtype = convention_dtype_of(col.tform_info.code, tzero)
        if dtype is None:
            scaling[col.name] = (tscal, tzero)
        else:
            unsigned[col.name] = dtype
    return tnull, unsigned, scaling


# The dtype of the values that a column of each TFORM code stores as they are.
_STORED_DTYPES = {**CODE_DTYPE, "E": "float32", "D": "float64"}


@functools.cache
def _native_dtype(name: str) -> Any:
    return np.dtype(name)


def _stored_as_given(value: Any, tform: str | None) -> Any:
    """A tensor or array with one value for each row, of the dtype that a
    column of TFORM *tform* without a scale stores, as the array to write:
    nothing about it is left to check. None for any other value."""
    info = parse_tform(tform or "")
    if info.vla or info.repeat != 1 or value.ndim != 1:
        return None
    stored = _STORED_DTYPES.get(info.code or "")
    if type(value) is np.ndarray:
        # Two dtypes are compared in a fraction of the time that a name takes.
        return value if stored and value.dtype == _native_dtype(stored) else None
    if dtype_name(value) != stored:
        return None
    return value.detach().cpu()


# An ASCII-table integer field, ``Iw``. Only the table type tells it apart:
# in a binary table ``I8`` is one 16-bit integer (``rTa``, the characters
# after the code reserved).
def nulls_of_format(name: str, value: Any, tform: Any, *, ascii_table: bool) -> Any:
    """A column write's *value* (any form, :func:`column_write_cells`) as
    the nulls of its column's format *tform* when it holds nulls only
    (``nulls_for_format``; a variable-length column's as empty cells of
    its element type), else unchanged. ``[None]`` into a ``2E`` or an
    ``8X`` column was a payload of one element (an opaque repeat mismatch),
    and ``[None, None]`` replacing a character or variable-length column
    a float64 one (``TypeError``)."""
    from .._io_engine._write_helpers import null_only_rows, nulls_for_format

    value = column_write_cells(name, value)
    rows = null_only_rows(value)
    if not rows or not tform:
        return value
    info = parse_tform(str(tform))
    if info.vla and not ascii_table:
        # None cells of a column write are typed as zeros (_split_null_cells).
        element = _VLA_NULL_CELL_DTYPES.get(info.code or "", "uint8")
        return [np.empty(0, dtype=element) for _ in range(rows)]
    nulls = nulls_for_format(name, rows, tform, ascii_table=ascii_table)
    return value if nulls is None else nulls


# The element dtype of a variable-length column's empty cells, by code.
_VLA_NULL_CELL_DTYPES = {
    "L": "bool",
    "B": "uint8",
    "I": "int16",
    "J": "int32",
    "K": "int64",
    "E": "float32",
    "D": "float64",
    "C": "complex64",
    "M": "complex128",
}


def column_write_cells(name: str, value: Any) -> Any:
    """A column write's *value* as the cells the writes take: a pandas or
    polars Series as NumPy (nulls masked, booleans with nulls logical
    nulls, a column of nulls only ``None`` cells; ``_frame_column``), an
    Arrow array as a list of strings (a null ``None``), ``None`` cells (an
    Arrow ``null`` array, which was refused) or masked cells. Any other
    value unchanged."""
    module = type(value).__module__
    if module.startswith(("pandas", "polars")):
        from .._io_engine._write_helpers import _frame_column

        return _frame_column(value)
    if not module.startswith("pyarrow"):
        from .._io_engine._write_helpers import plain_objects

        return plain_objects(value)
    import pyarrow as pa

    from .arrow_types import plain_column
    from .utils import _masked_arrow_cells, arrow_rows

    if isinstance(value, (pa.Array, pa.ChunkedArray)):
        value = in_one_piece(plain_column(pa, value, name))
    if not isinstance(value, pa.Array):
        return value
    if pa.types.is_null(value.type):
        return [None] * len(value)
    if (
        pa.types.is_string(value.type)
        or pa.types.is_large_string(value.type)
        or pa.types.is_binary(value.type)
        or pa.types.is_large_binary(value.type)
    ):
        return value.to_pylist()  # a null string: None, blank later
    if (pa.types.is_list(value.type) or pa.types.is_large_list(value.type)) and (
        value.null_count or value.flatten().null_count
    ):
        from .._io_engine._write_helpers import _arrow_column_values

        # A null row has no values, and a list with a null in it the same as elsewhere.
        return _arrow_column_values(pa.chunked_array([value]))
    if (rows := arrow_rows(pa, value)) is not None:
        return rows
    if value.null_count:
        cells = _masked_arrow_cells(pa, value)
        if cells is None:
            raise ValueError(
                f"Arrow column '{name}' contains nulls, which a FITS column "
                "of its type cannot store"
            )
        return cells
    return value


def _split_null_cells(
    name: str, value: Any, logical: int, *, booleans: bool = False
) -> tuple[Any, Any]:
    """``(values, null mask)`` of a mutation's column: the cells it marks
    null (a masked element, ``None`` or ``pandas.NA`` among numbers, a
    pandas / polars / Arrow null; :func:`null_marked_column`) come back as a
    bool mask, None when there is none, with the values 0 there. A null
    string is blank. For a logical column (*logical*, its repeat; or, with
    *booleans*, a column of booleans) the nulls are logical nulls in the
    values instead."""
    from .._io_engine._write_helpers import (
        _is_null,
        is_logical_nulls,
        logical_nulls,
        logical_with_nulls,
        null_marked_column,
    )

    if is_logical_nulls(value):
        return value, None
    value = column_write_cells(name, value)
    if is_logical_nulls(value):
        return value, None
    marked = null_marked_column(value, name)
    if not isinstance(marked, np.ma.MaskedArray):
        if (logical or booleans) and _is_object_payload(value):
            encoded = logical_with_nulls(value, name)
            if encoded is not None:
                return encoded, None
        if logical:
            return value, None  # nulls only: _coerce_table_column_array
        items = value
        if isinstance(value, np.ndarray) and value.dtype == np.object_:
            items = value.tolist() if value.ndim == 1 else None
        if (
            isinstance(items, (list, tuple))
            and items
            and all(_is_null(item) for item in items)
        ):
            # Nulls only: the column's own type takes them.
            return np.zeros(len(items)), np.ones(len(items), dtype=bool)
        return value, None
    mask = np.ma.getmaskarray(marked)
    data = np.asarray(marked.data)
    if data.dtype == np.object_ and data.ndim == 1:
        # A masked object array: its unmasked cells type it.
        again = null_marked_column(
            [None if null else item for item, null in zip(data.tolist(), mask)],
            name,
        )
        if isinstance(again, np.ma.MaskedArray):
            mask, data = np.ma.getmaskarray(again), np.asarray(again.data)
        elif mask.all():
            data = np.zeros(len(data))
    if not mask.any():
        return data, None
    if data.dtype.kind in "US":
        filled = np.array(data, copy=True)
        filled[mask] = ""
        return filled, None
    if logical or (booleans and data.dtype.kind == "b"):
        return logical_nulls(data, mask), None
    return data, mask


def _vla_column_nulls(name: str, value: Any, tform: Any) -> Optional[tuple[Any, None]]:
    """``(values, None)`` of a column write to a variable-length format
    *tform*: its nulls stay in the values, as the cells the writes make
    empty (a None or ``pandas.NA`` cell, a masked or Arrow null value:
    ``_vla_items``); split off as null cells (:func:`_split_null_cells`),
    the write refused them ("has no null"). None for any other format."""
    if not tform:
        return None
    info = parse_tform(str(tform))
    if not info.vla:
        return None
    return column_write_cells(name, value), None


def _integer_target_code(tform: Any, binary_table: bool) -> str:
    """The integer code (``B``/``I``/``J``/``K``) of a fixed-width column's
    TFORM, ``"I"`` for an ASCII ``Iw`` field; ``""`` for any other."""
    if not tform:
        return ""
    if not binary_table:
        return "I" if _ascii_integer_field_bounds(tform) is not None else ""
    info = parse_tform(tform)
    code = "" if info.vla else info.code or ""
    return code if code in CODE_RANGE else ""


def _numeric_null_cells(arr: Any, nulls: Any, tform: Any, binary_table: bool) -> Any:
    """The null cells of payload *arr*: *nulls* (marked by the input), and
    its NaN elements when the column stores no NaN (an integer column, or
    any ASCII field). None when there is none."""
    if arr.dtype.kind == "f" and (
        not binary_table or _integer_target_code(tform, binary_table)
    ):
        nan = np.isnan(arr)
        if nan.any():
            nulls = nan if nulls is None else (nulls | nan)
    return nulls


def _without_null_cells(arr: Any, nulls: Any) -> Any:
    """*arr* with each null cell holding one of its other values, for the
    checks of the values written; None when every cell is null."""
    if nulls is None:
        return arr
    valid = arr[~nulls]
    if valid.size == 0:
        return None
    filled = np.array(arr, copy=True)
    filled[nulls] = valid.reshape(-1)[0]
    return filled


def _stored_integer_codes(
    arr: Any,
    code: str,
    unsigned_dtype: str | None,
    scaling: tuple[float, float] | None,
    exact: Any,
) -> Any:
    """The stored codes (int64) CFITSIO writes for the values *arr* (checked
    already) of an integer column: ``(value - TZERO) / TSCAL`` rounded half
    away from zero for a scaled column or an unsigned convention (uint64
    truncates), the values truncated toward zero for a plain column."""
    if exact is not None:
        return np.asarray(exact, dtype=np.int64).reshape(arr.shape)
    if scaling is not None:
        scale, zero = scaling
        stored = (np.asarray(arr, dtype=np.float64) - zero) / scale
        return _round_half_away(stored).astype(np.int64)
    if unsigned_dtype is not None:
        offset = CONVENTION_OFFSET[code]
        if code == "K":
            # In integers, since float64 does not hold 9 - 2**63.
            whole = np.trunc(arr) if arr.dtype.kind == "f" else arr
            return (whole.astype(np.uint64) ^ np.uint64(1 << 63)).view(np.int64)
        if arr.dtype.kind == "f":
            shifted = arr.astype(np.float64) - float(offset)
            return _round_half_away(shifted).astype(np.int64)
        return arr.astype(np.int64) - offset
    if arr.dtype.kind == "f":
        return np.trunc(arr).astype(np.int64)
    return arr.astype(np.int64)


def _with_null_cells(
    col_name: str,
    arr: Any,
    nulls: Any,
    exact: Any,
    tform: Any,
    tnull: Any,
    unsigned_dtype: str | None,
    scaling: tuple[float, float] | None,
    binary_table: bool,
) -> tuple[Any, bool]:
    """``(payload, stored)`` of a row-mutation column with null cells.

    In an ASCII table a null is the column's TNULLn text, which the native
    writer writes for a NaN of a float64 payload (it refuses a column with
    no TNULLn). In a binary table a floating-point column stores NaN, and an
    integer one its TNULL, stored as-is: the payload is then the column's
    stored codes (``stored``, written without TSCAL/TZERO). An integer
    column without TNULL has no null and refuses them, before anything is
    written.
    """
    from .._io_engine._write_helpers import null_float

    code = _integer_target_code(tform, binary_table)
    if not binary_table or not code:
        # A float payload (float64 for an integer one): a NaN is the null.
        dtype = arr.dtype if arr.dtype.kind in "fc" else np.dtype(np.float64)
        payload = np.array(arr, dtype=dtype, copy=True)
        payload[nulls] = null_float(dtype)
        return payload, False
    if tnull is None:
        raise ValueError(
            f"Column '{col_name}' has null values, and its integer FITS format "
            f"'{tform}' has no TNULL to store them as; nothing was written"
        )
    if bool(nulls.all()):
        codes = np.zeros(arr.shape, dtype=np.int64)
    else:
        codes = np.array(
            _stored_integer_codes(arr, code, unsigned_dtype, scaling, exact),
            dtype=np.int64,
            copy=True,
        )
    codes[nulls] = int(str(tnull).strip())
    return codes, True


def _numeric_column_payload(
    col_name: str,
    arr: Any,
    nulls: Any,
    tform: Any,
    tnull: Any,
    unsigned_dtype: str | None,
    scaling: tuple[float, float] | None,
    *,
    binary_table: bool,
) -> tuple[Any, bool]:
    """``(payload, stored)`` of a fixed-width numeric row-mutation column:
    *arr* checked against the column (``_check_numeric_coercion``, on the
    values that are not null) with its null cells -- *nulls*, the cells the
    input marked (``_split_null_cells``), and a NaN of a column that stores
    none -- written as the column's null (``_with_null_cells``). ``stored``:
    the payload is the column's stored codes, written without TSCAL/TZERO."""
    if nulls is not None:
        nulls = np.asarray(nulls, dtype=bool).reshape(arr.shape)
    nulls = _numeric_null_cells(arr, nulls, tform, binary_table)
    valid = arr if nulls is None else arr[~nulls]
    exact = None
    if valid.size:
        exact = _check_numeric_coercion(
            col_name,
            valid,
            tform,
            unsigned_dtype,
            scaling,
            ascii_table=not binary_table,
        )
    if nulls is None:
        return (arr, False) if exact is None else (exact, True)
    if exact is not None:
        full = np.zeros(arr.shape, dtype=np.int64)
        full[~nulls] = np.asarray(exact).reshape(-1)
        exact = full
    filled = _without_null_cells(arr, nulls)
    return _with_null_cells(
        col_name,
        arr if filled is None else filled,
        nulls,
        exact,
        tform,
        tnull,
        unsigned_dtype,
        scaling,
        binary_table,
    )


def _column_null_cells(
    name: str, values: Any, nulls: Any, fmt: str, *, ascii_table: bool
) -> Any:
    """The null cells of an ``insert_column`` / ``replace_column`` payload
    *values* (rows of cells, as ``flatten_cells`` lays them out): *nulls*,
    the cells its input marked (``_split_null_cells``), and for an integer
    column of TFORM *fmt* (binary ``B``/``I``/``J``/``K``, ASCII ``Iw``) the
    NaN elements of a floating-point payload. An infinity has no integer
    form: ValueError. None when there is none."""
    arr: Any = None
    if isinstance(values, torch.Tensor):
        arr = tensor_array(values)
    elif isinstance(values, np.ndarray):
        arr = values
    elif isinstance(values, (list, tuple)):
        try:
            arr = np.asarray(values)
        except (TypeError, ValueError):
            arr = None
    if nulls is not None:
        nulls = np.asarray(nulls, dtype=bool)
        if arr is not None and nulls.size == arr.size:
            nulls = nulls.reshape(arr.shape)
    if arr is not None and arr.dtype.kind == "f":
        integer = _integer_target_code(fmt, not ascii_table)
        info = parse_tform(fmt)
        # A complex column's null is NaN in both parts: a NaN of real values
        # written there is one (it was nan+0j).
        complex_target = (
            not ascii_table and not info.vla and info.code in _COMPLEX_TFORM_CODES
        )
        if integer and bool(np.isinf(arr).any()):
            raise ValueError(
                f"Column '{name}' has integer FITS format '{fmt}': infinite "
                "values cannot be stored; nothing was written"
            )
        if integer or complex_target:
            nan = np.isnan(arr)
            if nan.any():
                nulls = nan if nulls is None else (nulls | nan)
    return nulls if nulls is not None and bool(nulls.any()) else None


def _widened_for_nulls(values: Any, nulls: Any) -> tuple[Any, Any]:
    """An ``insert_column`` integer payload with nulls and no ``tnull``, as
    ``table.write`` stores one: float64 with NaN at the nulls, when float64
    holds every value of the column (one value per row). Any other comes
    back as given (:func:`_picked_tnull` picks its ``tnull``)."""
    from .._io_engine._write_helpers import _float64_holds

    arr = tensor_array(values) if isinstance(values, torch.Tensor) else values
    if not isinstance(arr, np.ndarray) or arr.dtype.kind not in "iu" or arr.ndim != 1:
        return values, nulls
    mask = np.asarray(nulls, dtype=bool).reshape(arr.shape)
    if not _float64_holds(arr[~mask]):
        return values, nulls
    widened = arr.astype(np.float64)
    widened[mask] = np.nan
    return widened, None


def _check_column_codes(
    name: str,
    values: Any,
    fmt: str,
    *,
    ascii_table: bool,
    scaled: bool = False,
    nulls: Any = None,
) -> None:
    """Check the payload ``insert_column`` / ``replace_column`` writes into
    an integer column -- its stored values, after any ``TSCAL`` / ``TZERO``
    conversion -- as the row mutations check theirs
    (:func:`_check_numeric_coercion`), before anything is written: a value
    the column cannot hold raises ``ValueError`` naming the column (CFITSIO
    failed with "datatype conversion overflow", or, for a float64 past
    int64, the value wrapped), an infinity too, and a fraction a plain
    column drops warns. A payload of the offset-convention dtype of its
    code (``uint16`` for ``I``) is judged as values of that dtype, unless
    the column is scaled (*scaled*, :func:`_scales`): its values are then
    stored integers. The cells of *nulls* hold no values."""
    arr = tensor_array(values) if isinstance(values, torch.Tensor) else values
    if not isinstance(arr, np.ndarray) or arr.dtype.kind not in "iuf" or not arr.size:
        return
    unsigned = None
    if not ascii_table and not scaled:
        info = parse_tform(fmt)
        convention = OFFSET_CONVENTION.get(arr.dtype.name)
        if convention is not None and not info.vla and convention[0] == info.code:
            unsigned = arr.dtype.name
    if nulls is not None:
        arr = arr[~np.asarray(nulls, dtype=bool).reshape(arr.shape)]
    _check_numeric_coercion(name, arr, fmt, unsigned, None, ascii_table=ascii_table)


def _picked_tnull(values: Any, nulls: Any, fmt: str, *, ascii_table: bool) -> Any:
    """The ``TNULL`` ``table.write`` picks (:func:`pick_integer_tnull`, within
    the column's field in an ASCII table) for an ``insert_column`` integer
    payload with nulls *nulls* that has none and keeps its integers (float64
    does not hold them, :func:`_widened_for_nulls`, or the table is ASCII);
    None for any other payload."""
    from .._io_engine._write_helpers import _ascii_field_width, pick_integer_tnull

    arr = tensor_array(values) if isinstance(values, torch.Tensor) else values
    if not isinstance(arr, np.ndarray) or arr.dtype.kind not in "iu":
        return None
    mask = np.asarray(nulls, dtype=bool).reshape(arr.shape)
    width = _ascii_field_width({"format": fmt}, arr.dtype) if ascii_table else None
    return pick_integer_tnull(arr[~mask], arr.dtype, width=width)


def _with_null_placeholders(values: Any, nulls: Any, fill: float) -> Any:
    """*values* (as NumPy) with each null cell holding one of the others --
    *fill* when every cell is null -- so the checks and conversions of the
    values written see values only (``_apply_column_nulls`` then writes the
    nulls)."""
    if isinstance(values, torch.Tensor):
        values = tensor_array(values)
    arr = np.array(_exact_int_list(values), copy=True)
    valid = arr[~nulls.reshape(arr.shape)]
    if not valid.size and arr.dtype.kind in "iu" and float(fill).is_integer():
        limits = np.iinfo(arr.dtype)
        if not limits.min <= fill <= limits.max:
            return np.full(arr.shape, int(fill))  # of a type that holds 2**63
    arr[nulls.reshape(arr.shape)] = valid.reshape(-1)[0] if valid.size else fill
    return arr


def _apply_column_nulls(
    name: str,
    payload: Any,
    nulls: Any,
    fmt: str,
    tnull: Any,
    *,
    ascii_table: bool,
) -> Any:
    """*payload* -- an ``insert_column`` / ``replace_column`` column in the
    domain the rewrite stores it in -- with its null cells written as the
    column's null, which its TFORM *fmt* decides: NaN for a floating-point
    or complex column, for any ASCII field (the writer writes its
    ``TNULLn`` text for a NaN), and for an integer column given as floating
    point (the writer stores its ``TNULL`` there); the ``tnull`` of an
    integer column given as integers. A mutation does not make a null up:
    an integer column (or any ASCII field) without one is refused, nothing
    written."""
    from .._io_engine._write_helpers import _past_ascii_int_exact, null_float

    arr = np.asarray(payload)
    nulls = np.asarray(nulls, dtype=bool).reshape(arr.shape)
    integer = _integer_target_code(fmt, not ascii_table)
    if ascii_table:
        if tnull is None:
            raise ValueError(
                f"Column '{name}' has null values, which an ASCII table stores as "
                "the column's TNULLn text, and it has no TNULLn; pass tnull= "
                "(for example tnull='NULL'); nothing was written"
            )
        if arr.dtype.kind in "iu" and _past_ascii_int_exact(arr[~nulls]):
            raise ValueError(
                f"Column '{name}': an ASCII table holds integers up to "
                f"{ASCII_INT_EXACT} in magnitude exactly (they are written "
                "through float64); nothing was written"
            )
        out = arr.astype(np.float64)
        out[nulls] = np.nan
        return out
    if integer:
        if tnull is None:
            raise ValueError(
                f"Column '{name}' has null values, and its integer FITS format "
                f"'{fmt}' has no TNULL to store them as; pass tnull= (a value "
                "the column does not hold); nothing was written"
            )
        if arr.dtype.kind == "f":
            out = np.trunc(arr)  # _check_column_codes has warned about fractions
            out[nulls] = np.nan
            return out
        out = np.array(arr, copy=True)
        # The column's range, of values when the payload holds an unsigned
        # convention's (int8 for B), else of stored codes.
        lo, hi = CODE_RANGE[integer]
        if CONVENTION_DTYPE.get(integer) == out.dtype.name:
            lo += CONVENTION_OFFSET[integer]
            hi += CONVENTION_OFFSET[integer]
        value = int(str(tnull).strip())
        if not lo <= value <= hi:
            raise ValueError(
                f"Column '{name}': its TNULL {tnull!r} is outside [{lo}, {hi}], "
                f"the range of its FITS format '{fmt}'; nothing was written"
            )
        out[nulls] = value
        return out
    code = parse_tform(fmt).code or ""
    if parse_tform(fmt).vla or code not in {"E", "D", "C", "M"}:
        raise ValueError(
            f"Column '{name}' of FITS format '{fmt}' has no null for its null "
            "values; nothing was written"
        )
    if arr.dtype.kind in "fc":
        out = np.array(arr, copy=True)
    else:
        out = arr.astype(np.complex128 if code in "CM" else np.float64)
    out[nulls] = null_float(out.dtype)
    return out


def _check_tnull_column(name: str, fmt: str, tnull: Any, *, ascii_table: bool) -> None:
    """Refuse a ``TNULL`` for a binary-table column that is not an integer
    one: its null is NaN (floating point, complex), the logical null, or
    none (string, bit), and a ``TNULLn`` on it is not FITS (``torchfits
    verify --strict`` flags it). An ASCII field may have one (any text)."""
    from ..fits_schema import NON_INTEGER_TFORM_CODES

    if tnull is None or ascii_table or not fmt:
        return
    if (parse_tform(fmt).code or "") in NON_INTEGER_TFORM_CODES:
        raise ValueError(
            f"Column '{name}' has FITS format '{fmt}', which takes no TNULL "
            "(a TNULL is the null of an integer column; a floating-point "
            "column's null is NaN); nothing was written"
        )


def _fills_as_undefined(tform: str, tnull: Any) -> bool:
    """Whether an omitted binary-table column is filled with its undefined value.

    Integer columns have one only with a ``TNULL`` card; floating-point and
    complex columns use NaN.
    """
    if not tform:
        return False
    info = parse_tform(tform)
    if info.vla:
        return False
    if info.code in {"E", "D", "C", "M"}:
        return True
    return info.code in CODE_RANGE and tnull is not None


def ascii_fields(header_map: dict[str, Any], columns: list[str]) -> dict[str, range]:
    """Where the columns of an ASCII table are in a row, counted from 1."""
    found = {}
    for number, name in enumerate(columns, 1):
        width = re.match(r"\s*[A-Za-z](\d+)", str(header_map.get(f"TFORM{number}")))
        start = str(header_map.get(f"TBCOL{number}")).strip()
        if width is not None and start.isdecimal():
            found[name] = range(int(start), int(start) + int(width[1]))
    return found


def _with_bytes_of_their_own(names: list[str], fields: dict[str, range]) -> list[str]:
    """Which of the columns *names*, which a new row says nothing about, can get a
    default. Columns of an ASCII table can have the same bytes, such as a date and its
    month: the default of the one would go over the value of the other."""
    taken = [field for name, field in fields.items() if name not in names]
    own = set()
    for name in sorted(names, key=lambda name: -len(fields.get(name, ()))):
        field = fields.get(name, range(0))
        if not any(
            max(field.start, it.start) < min(field.stop, it.stop) for it in taken
        ):
            own.add(name)
            taken.append(field)
    return [name for name in names if name in own]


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
    fields: Optional[dict[str, range]] = None,
) -> tuple[dict[str, Any], int, list[str]]:
    """Coerce an ``append_rows`` / ``insert_rows`` payload to the table.

    ``fields`` are the bytes of each column of an ASCII table (``ascii_fields``).

    Returns ``(normalized, expected_rows, stored)``: ``stored`` names the
    columns replaced by exact stored codes, which the writer must store
    without TSCAL/TZERO.
    """
    from .._io_engine._write_helpers import check_column_kind, text_bytes_for_format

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
        info = parse_tform(tform)
        code = info.code or ""
        if info.vla:
            vla_codes[col_name] = code
        elif code in _COMPLEX_TFORM_CODES:
            complex_codes[col_name] = code
        elif code == "A":
            string_widths[col_name] = info.repeat

    normalized: dict[str, Any] = {}
    expected_rows: Optional[int] = None
    deferred_defaults: list[str] = []
    stored: list[str] = []

    for col_name in columns:
        if col_name not in rows_by_name:
            deferred_defaults.append(col_name)
            continue

        value = rows_by_name[col_name]
        if (
            binary_table
            and type(value) in (torch.Tensor, np.ndarray)
            and col_name not in (scaling or {})
            and col_name not in (unsigned_dtypes or {})
        ):
            arr = _stored_as_given(value, tform_map.get(col_name))
            if arr is not None and expected_rows in (None, len(arr)):
                expected_rows = len(arr)
                normalized[col_name] = arr
                continue
        convention = (
            (unsigned_dtypes or {}).get(col_name),
            (scaling or {}).get(col_name),
        )
        joined = _coerce_joined_rows(
            col_name, value, vla_codes.get(col_name), tform_map, *convention
        )
        if joined is not None and expected_rows in (None, len(joined[0])):
            normalized[col_name], as_stored = joined
            expected_rows = len(joined[0])
            if as_stored:
                stored.append(col_name)
            continue
        # A string column as read_torch returns it, bytes, is text.
        value = text_bytes_for_format(expand(value), tform_map.get(col_name))
        check_column_kind(
            col_name, value, tform_map.get(col_name), ascii_table=not binary_table
        )
        if col_name in vla_codes:
            values, as_stored = _coerce_vla_rows(
                col_name,
                value,
                tform_map[col_name],
                *convention,
                expected_rows=expected_rows,
            )
            if expected_rows is None:
                expected_rows = len(values)
            normalized[col_name] = values
            if as_stored:
                stored.append(col_name)
        elif col_name in string_widths:
            values = _clip_strings_to_width(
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
            arr = _complex_rows(
                col_name,
                value,
                complex_codes[col_name],
                expected_rows,
                tform_map.get(col_name),
            )
            if expected_rows is None:
                expected_rows = int(arr.shape[0])
            normalized[col_name] = arr
        else:
            logical = _is_logical_tform(tform_map.get(col_name, ""))
            if _is_object_payload(value) and not len(value):
                value = np.zeros(0)  # the rows that are to be added are none
            value = numbers_in_cells(value, are_logical=bool(logical))
            value = nulls_of_format(
                col_name, value, tform_map.get(col_name), ascii_table=not binary_table
            )
            value, nulls = _split_null_cells(col_name, value, logical)
            arr = _coerce_table_column_array(
                col_name,
                value,
                expected_rows=expected_rows,
                allow_2d=True,
                logical=logical,
                tform=tform_map.get(col_name),
            )
            if expected_rows is None:
                expected_rows = int(arr.shape[0])
            arr, as_stored = _numeric_column_payload(
                col_name,
                arr,
                nulls,
                tform_map.get(col_name),
                tnull_map.get(col_name),
                (unsigned_dtypes or {}).get(col_name),
                (scaling or {}).get(col_name),
                binary_table=binary_table,
            )
            if as_stored:
                stored.append(col_name)
            normalized[col_name] = arr

    if expected_rows is None:
        raise ValueError("Could not infer row count from mutation payload")
    if expected_rows <= 0:
        return {}, 0, []

    if fields:
        deferred_defaults = _with_bytes_of_their_own(deferred_defaults, fields)
    for col_name in deferred_defaults:
        tform = tform_map.get(col_name, "")
        if binary_table and _fills_as_undefined(tform, tnull_map.get(col_name)):
            # The native writer stores the column's undefined value as-is
            # (TNULL for integers, NaN for floats). Handing it TNULL as data
            # applied TSCAL/TZERO to it, so the row did not read back null.
            normalized[col_name] = None
            continue
        if (
            not binary_table
            and tnull_map.get(col_name) is not None
            and not tform.strip().upper().startswith("A")
        ):
            # An ASCII field's null is its TNULLn text, which the native
            # writer writes (as text: no TSCAL/TZERO applies to it).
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
    if isinstance(value, np.ndarray):
        return bool(value.dtype == np.object_)
    return isinstance(value, (list, tuple))


def _is_logical_tform(tform: Any) -> int:
    """The repeat of a fixed-width logical (``L``) TFORM, else 0."""
    if not tform:
        return 0
    info = parse_tform(tform)
    return int(info.repeat or 1) if not info.vla and info.code == "L" else 0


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
        info = parse_tform(tform)
        code = info.code or ""
        if info.vla:
            codes.vla[name] = code
        elif code in _COMPLEX_TFORM_CODES:
            codes.complex[name] = code
        elif code == "A":
            codes.string_widths[name] = info.repeat
    return codes


def _normalize_update_rows(
    rows: dict[str, Any],
    codes: _UpdateColumnCodes,
    tform_map: dict[str, Any],
    unsigned_names: dict[str, str],
    scaling: dict[str, Any],
    *,
    ascii_table: bool = False,
    tnull_map: Optional[dict[str, Any]] = None,
) -> tuple[dict[str, Any], Optional[int], list[str]]:
    """Coerce an ``update_rows`` payload to the writer's column layout.

    Returns ``(normalized, expected_rows, stored)``; ``expected_rows`` is
    ``None`` when the payload has no columns, and ``stored`` names the
    columns replaced by exact stored codes (see ``_check_numeric_coercion``).
    Every column must have the same row count as the first one.
    """
    from .._io_engine._write_helpers import check_column_kind, text_bytes_for_format

    normalized: dict[str, Any] = {}
    expected_rows: Optional[int] = None
    stored: list[str] = []
    for name, value in rows.items():
        col_name = str(name)
        convention = (unsigned_names.get(col_name), scaling.get(col_name))
        joined = _coerce_joined_rows(
            col_name, value, codes.vla.get(col_name), tform_map, *convention
        )
        if joined is not None and expected_rows in (None, len(joined[0])):
            normalized[col_name], as_stored = joined
            expected_rows = len(joined[0])
            if as_stored:
                stored.append(col_name)
            continue
        value = text_bytes_for_format(expand(value), tform_map.get(col_name))
        check_column_kind(
            col_name, value, tform_map.get(col_name), ascii_table=ascii_table
        )
        if col_name in codes.vla:
            values, as_stored = _coerce_vla_rows(
                col_name,
                value,
                tform_map[col_name],
                *convention,
                expected_rows=expected_rows,
            )
            if expected_rows is None:
                expected_rows = len(values)
            normalized[col_name] = values
            if as_stored:
                stored.append(col_name)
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
            arr = np.full((expected_rows, width), 0x20, dtype=np.uint8)
            for i, text in enumerate(texts):
                if text:
                    arr[i, : len(text)] = np.frombuffer(
                        text.encode("ascii"), dtype=np.uint8
                    )
            normalized[col_name] = arr
        elif col_name in codes.complex:
            arr = _complex_rows(
                col_name,
                value,
                codes.complex[col_name],
                expected_rows,
                tform_map.get(col_name),
            )
            if expected_rows is None:
                expected_rows = int(arr.shape[0])
            normalized[col_name] = arr
        else:
            logical = _is_logical_tform(tform_map.get(col_name, ""))
            if _is_object_payload(value) and not len(value):
                value = np.zeros(0)  # the rows that are to be added are none
            value = numbers_in_cells(value, are_logical=bool(logical))
            value = nulls_of_format(
                col_name, value, tform_map.get(col_name), ascii_table=ascii_table
            )
            value, nulls = _split_null_cells(col_name, value, logical)
            arr = _coerce_table_column_array(
                col_name,
                value,
                expected_rows=expected_rows,
                allow_2d=True,
                logical=logical,
                tform=tform_map.get(col_name),
            )
            if expected_rows is None:
                expected_rows = int(arr.shape[0])
            arr, as_stored = _numeric_column_payload(
                col_name,
                arr,
                nulls,
                tform_map.get(col_name),
                (tnull_map or {}).get(col_name),
                unsigned_names.get(col_name),
                scaling.get(col_name),
                binary_table=not ascii_table,
            )
            if as_stored:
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
    from .._fits_structure import iter_fits_hdus
    from ..fits_schema import iter_table_columns
    import torchfits

    header = torchfits.read_header(path, hdu, decompress=False)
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
    parts: dict[str, list[Any]] = {name: [] for name in offsets}
    with _posix.open_file(path) as handle:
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
        handle.seek(extent.data_start)
        while piece := handle.read(max(1, (4 << 20) // row_bytes) * row_bytes):
            piece = piece[: nrows * row_bytes]
            rows = np.frombuffer(piece, np.uint8).reshape(-1, row_bytes)
            nrows -= len(rows)
            for name, (start, repeat) in offsets.items():
                parts[name].append(rows[:, start : start + repeat] == 0)
            if not nrows:
                break
    masks = {name: np.concatenate(found) for name, found in parts.items()}
    return {name: mask for name, mask in masks.items() if mask.any()}


def _read_table_for_rewrite(path: str, hdu: int, columns: list[str]) -> dict[str, Any]:
    import torchfits

    from ._cell_shape import blank_ends, widths_of_texts

    with torchfits.open(path) as hdul:
        table_hdu = hdul[hdu]
        widths = widths_of_texts(table_hdu.header)
        schema = table_hdu.schema if hasattr(table_hdu, "schema") else {}
        string_cols = set(schema.get("string_columns", []))
        vla_cols = set(schema.get("vla_columns", []))

        # Those of numbers come in one read, which takes far less time in a small table.
        numbers = [n for n in columns if n not in vla_cols and n not in string_cols]
        read = table_hdu.read(columns=numbers) if numbers else {}  # type: ignore[union-attr]

        out: dict[str, Any] = {}
        for name in columns:
            if name in vla_cols:
                out[name] = table_hdu.get_vla_column(name)  # type: ignore[union-attr]
            elif name in string_cols:
                # What is behind the end of a text means nothing, and no writer takes it.
                out[name] = [
                    blank_ends(cell, widths.get(name, len(cell)))
                    for cell in table_hdu.get_string_column(name)  # type: ignore[union-attr]
                ]
            else:
                value = read[name]
                if isinstance(value, torch.Tensor):
                    t = value.detach()
                    if t.device.type != "cpu":
                        t = t.cpu()
                    if not t.is_contiguous():
                        t = t.contiguous()
                    out[name] = np.ascontiguousarray(tensor_array(t))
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


def _lists_of(rows: dict[str, Any]) -> dict[str, Any]:
    """Those of these columns that are lists of Arrow, pandas or polars, as the rows of
    an Arrow table. Lists of numbers without a null stay a column of Arrow."""
    found = {}
    for name, value in rows.items():
        column = arrow_lists(value)
        if column is None:
            continue
        pa = sys.modules["pyarrow"]
        column = in_one_piece(column)
        is_plain = (
            (pa.types.is_list(column.type) or pa.types.is_large_list(column.type))
            and (
                pa.types.is_integer(column.type.value_type)
                or pa.types.is_floating(column.type.value_type)
            )
            and not column.null_count + column.flatten().null_count
        )
        found[name] = (
            column if is_plain else _arrow_column_to_python(pa, column, str(name))
        )
    return found


def _coerce_rows_from_arrow(rows: Any) -> Any:
    """Row-mutation *rows* as a dict of columns: an Arrow table or batch
    through :func:`_arrow_column_to_python`, a pandas / polars DataFrame or
    an astropy Table as ``table.write`` takes it (``_normalize_table_input``;
    nulls per column, see :func:`_split_null_cells`). Any other value comes
    back as given."""
    from ._cell_shape import is_series_of_nulls
    from .arrow_types import plain_columns

    if isinstance(rows, dict):
        rows = plain_columns(rows)
        # The column of the table, and not this one, says what a missing cell is.
        nulls = {
            name: [None] * len(value)
            for name, value in rows.items()
            if is_series_of_nulls(value)
        }
        found = {**_lists_of(rows), **nulls}
        return {**rows, **found} if found else rows
    if type(rows).__module__.startswith(("pandas", "polars", "astropy")) or getattr(
        getattr(rows, "dtype", None), "names", None
    ):
        from .._io_engine._write_helpers import _normalize_table_input

        columns = _normalize_table_input(rows)
        if isinstance(columns, dict):
            columns = {**columns, **_lists_of({name: rows[name] for name in columns})}
            return {
                str(name): [None] * len(value)
                if is_series_of_nulls(rows[name])
                else value
                for name, value in columns.items()
            }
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
            joined = None if rows[name].null_count else joined_arrow(rows[name])
            if joined is None:
                out[name] = _arrow_column_to_python(pa, rows[name], name)
            else:
                out[name] = joined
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
    tform: Any = None,
) -> "np.ndarray":
    """*value* as the numpy array a fixed-width column write takes.

    ``logical``: the repeat of the target logical (``L``) column (0: not a
    logical column). Booleans with nulls -- cells of any one shape, a null
    cell, or nulls only -- are then FITS logical nulls, as ``table.write``
    stores them; other columns have no undefined boolean.
    """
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
        checked: np.ndarray = np.asanyarray(encoded)  # the masked array itself
        return checked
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
        arr = tensor_array(tensor)
    else:
        # Python ints past int64 stay exact uint64, not float64.
        arr = np.asarray(_exact_int_list(value))
        if arr.ndim == 0:
            arr = arr.reshape(1)

    if arr.dtype == np.object_:
        # Numbers NumPy leaves as objects: integers past uint64 (named,
        # ValueError) and floats among them ([1.5, 2**64], float64).
        exact = exact_integer_dtype(arr.ravel().tolist(), arr, name)
        if exact is None:
            raise TypeError(f"Column '{name}' with object dtype is not supported")
        arr = np.array(arr.tolist(), dtype=exact)
    if arr.dtype.kind in {"U", "S"}:
        raise TypeError(f"Column '{name}' string dtype is not supported")
    if arr.dtype.kind == "c":
        target = f"its FITS format '{str(tform).strip()}'" if tform else "its column"
        raise TypeError(
            f"Column '{name}' holds complex values, which {target} cannot store "
            "(a complex column is C or M); nothing was written"
        )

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
    return _writable_contiguous(arr)


def _coerce_table_string_values(
    name: str,
    value: Any,
    *,
    expected_rows: Optional[int] = None,
) -> list[str]:
    from .._io_engine._write_helpers import _is_null

    module = type(value).__module__
    if module.startswith(("pandas", "polars")) and hasattr(value, "to_list"):
        value = value.to_list()  # a Series: one cell per row, not one row
    elif module.startswith("pyarrow") and hasattr(value, "to_pylist"):
        value = value.to_pylist()  # an Array / ChunkedArray (nulls: None)
    if isinstance(value, (list, tuple)):
        values = list(value)
    elif isinstance(value, np.ndarray):
        if value.dtype.kind in {"U", "S"}:
            values = value.astype(str).tolist()
            if isinstance(value, np.ma.MaskedArray):
                mask = np.ma.getmaskarray(value).tolist()
                values = [None if null else v for v, null in zip(values, mask)]
        elif value.dtype == np.object_ and (value.ndim == 1 or not len(value)):
            values = value.tolist()
        else:
            raise TypeError(f"Column '{name}' string dtype is not supported")
    else:
        values = [value]

    out: list[str] = []
    for item in values:
        text: str | None
        if _is_null(item):
            # A missing string (None, pandas.NA, or the NaN pandas marks it
            # with) is blank in a fixed-width FITS column, not the text
            # "None", "<NA>" or "nan".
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
    clipped = sum(1 for text in values if len(text) > width)
    if clipped:
        warn_caller(
            f"Column '{name}' has width {width}: "
            f"{clipped} value(s) were silently clipped to fit. "
            "Shorten values or widen the column to silence.",
        )
        return [text[:width] for text in values]
    return values


def _cell_list(value: Any) -> Optional[list[Any]]:
    """The cells of *value* when it is a list, tuple or 1-D object array, or
    an Arrow / pandas / polars column whose ``to_numpy`` is one (a list
    column); None for anything else."""
    if isinstance(value, (list, tuple)):
        return list(value)
    if (
        not isinstance(value, (np.ndarray, torch.Tensor))
        and hasattr(value, "to_numpy")
        and hasattr(value, "__len__")
    ):
        try:
            value = arrow_array(value)
        except TypeError:
            value = value.to_numpy()
    if isinstance(value, np.ndarray) and value.dtype == np.object_ and value.ndim == 1:
        return list(value)
    return None


def _vla_items(name: str, value: Any) -> list[Any]:
    """The cells of a variable-length column payload: a sequence of cells
    (``_cell_list``), or a 1-D array or tensor of values -- a cell of one
    value per row, a masked value an empty cell -- or a 2-D one, a cell
    per row (``vla_value_cells``), as ``table.write`` takes them (the row
    mutations and column writes refused both)."""
    from .._io_engine._write_helpers import vla_value_cells

    items = vla_value_cells(value)
    if items is None:
        items = _cell_list(value)
    if items is None:
        raise TypeError(f"Column '{name}' VLA values must be a list/tuple of arrays")
    return items


def _coerce_table_vla_values(
    name: str,
    value: Any,
    base_code: str,
    *,
    expected_rows: Optional[int] = None,
    dtype: Any = None,
) -> "list[np.ndarray]":
    """The cells of a variable-length column payload as 1-D numpy arrays of
    *dtype* (default: the stored dtype of *base_code*); a null cell (None,
    ``pandas.NA``) is empty. Values of an integer code must fit *dtype*: a
    cast wrapped them (int8 -1 into a ``PB`` column was stored as 255). The
    NaN of a real cell in a complex column is the complex null, NaN in both
    parts (``nan+0j`` before), as ``table.write`` writes it."""
    _ensure_dtype_maps()
    code = base_code.upper()
    if code == "A":
        return _characters_of_rows(name, value, expected_rows)
    if code not in _VLA_DTYPE_MAP:
        raise TypeError(f"Column '{name}' VLA code '{code}' is not supported")
    dtype = np.dtype(_VLA_DTYPE_MAP[code] if dtype is None else dtype)
    from .._io_engine._write_helpers import null_element_cells

    # A null element is NaN (which an integer column refuses below); a
    # logical cell has none.
    are_true = code in ("L", "X")
    items = null_element_cells(name, _vla_items(name, value), booleans=are_true)

    if expected_rows is not None and len(items) != expected_rows:
        raise ValueError(
            f"Column '{name}' has {len(items)} rows, expected {expected_rows}"
        )

    from .._io_engine._write_helpers import cell_shape_error

    cells: list[np.ndarray] = []
    for index, item in enumerate(items):
        if item is None or type(item).__name__ == "NAType":
            arr = np.asarray([], dtype=dtype)
        elif isinstance(item, torch.Tensor):
            t = item.detach()
            if t.device.type != "cpu":
                t = t.cpu()
            if t.dim() == 0:
                t = t.reshape(1)
            arr = tensor_array(t)
        else:
            if are_true and not isinstance(item, np.ndarray):
                from .._io_engine._write_helpers import _is_null

                if any(_is_null(x) for x in np.ravel(np.asarray(item, dtype=object))):
                    # np.asarray(..., bool) made None False and NaN True.
                    raise ValueError(
                        f"column {name!r}: a null inside a variable-length "
                        "logical cell cannot be written (a whole null cell is "
                        "written as an empty cell); fill the nulls"
                    )
            try:
                arr = np.asarray(item)
                if arr.dtype == np.object_:
                    arr = np.asarray(item, dtype=dtype)
            except ValueError:  # a ragged nested cell
                raise cell_shape_error(name, index, None) from None
            if arr.dtype.kind == "f":
                arr = number_array(item, name)
            if arr.dtype == np.object_ and arr.ndim:
                raise cell_shape_error(name, index, None)
        if arr.ndim > 1:
            # A variable-length cell is 1-D: an N-D one was flattened, its
            # shape lost (table.write refused it).
            raise cell_shape_error(name, index, arr.shape)
        cells.append(arr.reshape(-1))

    if dtype.kind in "iu" and code in CODE_RANGE:
        _check_vla_integers(name, cells, dtype)
    if dtype.kind == "c":
        from .._io_engine._write_helpers import _complex_cells

        cells = _complex_cells(cells, "C" if dtype.itemsize == 8 else "M")
    return [_writable_contiguous(cell, dtype) for cell in cells]


def _characters_of_rows(
    name: str, value: Any, expected_rows: Optional[int]
) -> "list[np.ndarray]":
    """The bytes of each text for a column whose cells have as many characters as they
    need. The texts can also be bytes already, as ``table.read_torch`` gives them."""
    from .._io_engine._write_helpers import is_character_codes

    cells = value if isinstance(value, np.ndarray) else _cell_list(value)
    if isinstance(cells, list) and cells and all(map(is_character_codes, cells)):
        texts = [np.asarray(cell).astype(np.uint8) for cell in cells]
        if expected_rows is not None and len(texts) != expected_rows:
            raise ValueError(
                f"Column '{name}' has {len(texts)} rows, expected {expected_rows}"
            )
        return [_writable_contiguous(text) for text in texts]
    for cell in cells if isinstance(cells, list) else ():
        if not (
            cell is None
            or isinstance(cell, (str, bytes, bytearray))
            or type(cell).__name__ == "NAType"
        ):
            raise TypeError(
                f"Column '{name}' is a FITS string column and takes text, not a cell of "
                f"type {type(cell).__name__}"
            )
    words = _coerce_table_string_values(name, value, expected_rows=expected_rows)
    return [np.frombuffer(word.encode(), np.uint8).copy() for word in words]


def _coerce_vla_rows(
    name: str,
    value: Any,
    tform: str,
    unsigned_dtype: Optional[str],
    scaling: Any,
    *,
    expected_rows: Optional[int],
) -> tuple[list[Any], bool]:
    """The cells of an ``append_rows`` / ``insert_rows`` / ``update_rows``
    payload for variable-length column *tform*, and whether they are stored
    codes the writer must store as given.

    Cells of an offset-convention column (int8 in ``PB`` with ``TZERO =
    -128``, uint16 / uint32 / uint64 in ``PI`` / ``PJ`` / ``PK``) are values
    of that dtype, turned into its stored codes here: the writers handed
    the values' raw bytes to CFITSIO, which then subtracted TZERO again
    (int8 -1 failed with "datatype conversion overflow"). So are the
    physical values of any other scaled integer column (``_scaled_vla_codes``).
    """
    from .._io_engine._write_helpers import _convention_storage

    code = (parse_tform(tform).code or "").upper()
    if scaling is not None and code in CODE_RANGE:
        return _scaled_vla_codes(name, value, tform, scaling, expected_rows), True
    if unsigned_dtype is None or code not in CODE_RANGE:
        cells = _coerce_table_vla_values(name, value, code, expected_rows=expected_rows)
        return cells, False
    dtype = np.dtype(unsigned_dtype)
    items = _vla_items(name, value)
    if unsigned_dtype != "uint64":  # CFITSIO truncates into 2**63-offset K
        fractions = 0
        for item in items:
            arr = None if item is None else np.asarray(item)
            if arr is not None and arr.dtype.kind == "f":
                finite = arr[np.isfinite(arr)]
                fractions += int(np.count_nonzero(finite != np.trunc(finite)))
        if fractions:
            _warn_vla_fractions(name, dtype, fractions, "rounded to an integer")
        items = [_round_half_away(item) for item in items]
    cells = _coerce_table_vla_values(
        name, items, code, expected_rows=expected_rows, dtype=dtype
    )
    out = []
    for cell in cells:
        converted = _convention_storage(cell)
        assert converted is not None  # a cell of the convention's dtype
        out.append(converted[0])
    return out, True


def _coerce_joined_rows(
    name: str,
    value: Any,
    code: Optional[str],
    tform_map: dict[str, Any],
    unsigned_dtype: Optional[str],
    scaling: Any,
) -> Optional[tuple[Ragged, bool]]:
    """:func:`_coerce_vla_rows` for a payload whose rows can be joined, or None
    for any other one. The values of all rows pass as one cell through the
    checks and changes that each row alone would."""
    from .._io_engine._write_helpers import check_column_kind

    column = ragged(value) if code in VLA_DTYPES else None
    if column is None:
        return None
    check_column_kind(name, [column.values], tform_map[name])
    (values,), as_stored = _coerce_vla_rows(
        name,
        [column.values],
        tform_map[name],
        unsigned_dtype,
        scaling,
        expected_rows=1,
    )
    return column.with_values(values), as_stored


def _scaled_vla_codes(
    name: str,
    value: Any,
    tform: str,
    scaling: tuple[float, float],
    expected_rows: Optional[int],
) -> list[Any]:
    """The physical values of a scaled (``TSCAL`` / ``TZERO``) integer
    variable-length column as its stored codes, ``(value - TZERO) / TSCAL``
    rounded half away from zero, as CFITSIO rounds them.

    Cast to the stored dtype first, the values lost their fraction before
    CFITSIO scaled them: 10.5 in a ``PI`` column with ``TSCAL = 0.5``,
    ``TZERO = 10`` read back 10.0. A value whose code the column cannot
    hold raises ValueError; nothing is written.
    """
    code = (parse_tform(tform).code or "").upper()
    scale, zero = scaling
    stored_dtype = np.dtype(CODE_DTYPE[code])
    low, high = CODE_RANGE[code]
    items = _vla_items(name, value)
    if expected_rows is not None and len(items) != expected_rows:
        raise ValueError(
            f"Column '{name}' has {len(items)} rows, expected {expected_rows}"
        )
    where = f"Column '{name}' (TFORM {tform}, TSCAL={scale:g}, TZERO={zero:g})"
    out: list[Any] = []
    for item in items:
        if isinstance(item, torch.Tensor):
            item = tensor_array(item)
        arr = number_array([] if item is None else item, name)
        if arr.dtype == np.object_:
            arr = np.asarray(item, dtype=np.float64)
        arr = arr.reshape(-1)
        if arr.dtype.kind == "b":
            arr = arr.astype(np.uint8)
        if arr.dtype.kind not in "iuf":
            raise TypeError(
                f"{where} holds numbers; got variable-length cells of dtype {arr.dtype}"
            )
        exact = exact_stored_codes(arr, scale, zero) if code == "K" else None
        if exact is not None:
            # Integers past 2**53: their exact codes (see exact_stored_codes).
            if count_outside_int64(exact):
                raise ValueError(
                    f"{where}: a value falls outside the column's stored range; "
                    "nothing was written"
                )
            out.append(np.array(exact, dtype=np.int64))
            continue
        values = arr.astype(np.float64)
        if not np.isfinite(values).all():
            raise ValueError(
                f"{where}: a missing number (null or NaN) or an infinity cannot be "
                "stored in its integer variable-length cells; nothing was written"
            )
        if scale == 0.0 and values.size:
            raise ValueError(
                f"{where}: TSCAL = 0 maps every code to TZERO, so no value can "
                "be stored; nothing was written"
            )
        stored = (values - zero) / scale if values.size else values
        stored = np.where(stored >= 0, np.floor(stored + 0.5), np.ceil(stored - 0.5))
        # float(2**63 - 1) is 2**63: the int64 bound is checked as >= max + 1.
        if np.any((stored < low) | (stored >= float(high) + 1.0)):
            raise ValueError(
                f"{where}: a value falls outside the column's stored range "
                f"[{low}, {high}] once scaled; nothing was written"
            )
        out.append(np.ascontiguousarray(stored.astype(stored_dtype)))
    return out


def _round_half_away(item: Any) -> Any:
    """A float cell rounded half away from zero, as CFITSIO rounds a value
    into a column with a TZERO; any other cell as given."""
    if isinstance(item, torch.Tensor):
        if not item.is_floating_point():
            return item
        item = tensor_array(item)
    if item is None:
        return item
    arr = np.asarray(item)
    if arr.dtype.kind != "f":
        return item
    return np.where(arr >= 0, np.floor(arr + 0.5), np.ceil(arr - 0.5))


def _complex_rows(
    name: str, value: Any, code: str, expected_rows: Optional[int], tform: Any
) -> "np.ndarray":
    """A row mutation's complex column *value*, with its null cells (a
    masked element, ``None`` or ``pandas.NA``: :func:`_split_null_cells`;
    the NaN of real values) NaN in both parts. A masked element was written
    as its underlying value, ``pandas.NA`` raised ``TypeError``, and a NaN
    of real values was ``nan+0j``."""
    from .._io_engine._write_helpers import null_float

    value = numbers_in_cells(value)
    value = nulls_of_format(name, value, tform, ascii_table=False)
    value, nulls = _split_null_cells(name, value, 0)
    arr = _coerce_table_complex_values(
        name, value, code, expected_rows=expected_rows, allow_2d=True
    )
    real = value
    if isinstance(real, torch.Tensor):
        real = tensor_array(real) if real.is_floating_point() else None
    if isinstance(real, np.ndarray) and real.dtype.kind == "f":
        # A real column's NaN is its null: the complex null here, as
        # table.write writes it under a complex format.
        nan = np.isnan(real)
        if bool(nan.any()):
            nulls = nan if nulls is None else (np.asarray(nulls, dtype=bool) | nan)
    if nulls is None:
        return arr
    out = np.array(arr, copy=True)  # never the caller's array
    out[np.asarray(nulls, dtype=bool).reshape(out.shape)] = null_float(out.dtype)
    return out


def _coerce_table_complex_values(
    name: str,
    value: Any,
    code: str,
    *,
    expected_rows: Optional[int] = None,
    allow_2d: bool = True,
) -> "np.ndarray":
    _ensure_dtype_maps()
    base = code.upper()
    if base not in _COMPLEX_TFORM_CODES:
        raise TypeError(f"Column '{name}' complex code '{base}' is not supported")
    dtype = _COMPLEX_DTYPE_MAP[base]

    if isinstance(value, torch.Tensor):
        tensor = value.detach()
        if tensor.device.type != "cpu":
            tensor = tensor.cpu()
        if tensor.dtype == torch.bool:
            raise TypeError(f"Column '{name}' must be complex")
        # Real numbers as a NumPy array of them is taken: a zero imaginary
        # part (a real tensor was refused).
        if tensor.dim() == 0:
            tensor = tensor.reshape(1)
        if tensor.dim() == 2 and not allow_2d:
            raise ValueError(f"Column '{name}' must be 1D for this operation")
        if tensor.dim() > 2 and allow_2d:
            # N-D cells (a TDIM column) are stored flat, row by row.
            tensor = _flat_cells(tensor)
        arr = tensor_array(tensor).astype(dtype, copy=False)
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
    return _writable_contiguous(arr)


# -- column format inference (from write section) --------------------------------


# ASCII-table TFORMs for the float codes inference produces; the same the
# table writer picks for a new ASCII table: 9 and 17 significant digits, the
# ones that give every float32 and float64 value back.
_ASCII_FLOAT_TFORM = {"E": "E16.8", "D": "E24.16"}


def _scales(tscal: Any, tzero: Any) -> bool:
    """Whether ``insert_column`` / ``replace_column``'s ``tscal=`` /
    ``tzero=`` scale the column -- a TSCAL other than 1, or a TZERO that is
    no integer -- rather than offset it, as ``_schema_scaled`` decides for
    ``table.write``: its values are then the stored integers, whatever their
    dtype."""
    if tscal is not None and float(tscal) != 1.0:
        return True
    return tzero is not None and not float(tzero).is_integer()


def _scaled_column_format(fmt: str, values: Any) -> str:
    """*fmt*, inferred for int8 / unsigned values (or variable-length cells
    of those) as their offset convention's code, with the code a scaled
    column of them takes instead (:func:`stored_integer_code`, ``J`` for
    uint16): it holds them as stored integers, not shifted by an offset."""

    from .._io_engine._caller_offset import convention_cells, stored_integer_code

    dtype = _offset_convention_dtype(values)
    if dtype is None:
        found = convention_cells(values)
        dtype = found[0][0].dtype if found is not None else None
    code = stored_integer_code(dtype) if dtype is not None else None
    if code is None:
        return fmt
    return re.sub(r"[BIJK](?=(\(\d*\))?$)", code, fmt, count=1)


def _infer_column_format_for_insert(
    name: str, values: Any, *, ascii_table: bool = False, scaled: bool = False
) -> str:
    fmt = _infer_binary_column_format(name, values)
    if not ascii_table:
        return _scaled_column_format(fmt, values) if scaled else fmt
    # An ASCII table holds scalar I/F/E/D/A fields only; a binary TFORM such
    # as '1D' made the rewrite fail with "Failed to create table".
    repeat, code = fmt[:-1], fmt[-1]
    if code == "A":
        return f"A{repeat or 1}"
    if repeat in ("", "1"):
        # int8 and the unsigned dtypes (inferred above as their binary TZERO
        # convention) take the field table.write gives them.
        dtype = _offset_convention_dtype(values)
        storage = ascii_integer_storage(
            CODE_DTYPE.get(code, "") if dtype is None else dtype.name
        )
        if storage is not None:
            return storage[1]
        if code in _ASCII_FLOAT_TFORM:
            return _ASCII_FLOAT_TFORM[code]
    raise ValueError(
        f"Column '{name}' (inferred binary TFORM '{fmt}') has no ASCII-table "
        "format: ASCII tables hold scalar integer, float and string fields only. "
        "Pass format= with an ASCII TFORM (e.g. 'I11', 'E16.8', 'A8')."
    )


_PLAIN_STORAGE_DTYPE = {**CODE_DTYPE, "E": "float32", "D": "float64"}


def _offset_convention_dtype(values: Any) -> Any:
    """numpy dtype of ``values`` when FITS stores it via the TZERO convention
    (uint16/32/64, int8), else None."""
    dtype = getattr(values, "dtype", None)
    if isinstance(dtype, torch.dtype):
        dtype = tensor_array(torch.empty(0, dtype=dtype)).dtype
    if dtype is not None and getattr(dtype, "name", None) in OFFSET_CONVENTION:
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
    dtype = _offset_convention_dtype(values)
    if dtype is None:
        return None, values, False
    code, offset = OFFSET_CONVENTION[dtype.name]

    if format is None:
        old_code = parse_tform(existing_meta.get("format", "")).code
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

    parsed = parse_tform(format)
    fmt_code = parsed.code or ""
    if parsed.vla:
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
    arr = tensor_array(values) if isinstance(values, torch.Tensor) else values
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


def _exact_int_list(values: Any) -> Any:
    """A list or tuple of integers as the int64 or uint64 array that holds
    them exactly (:func:`exact_integer_dtype`), for a column whose type is
    set: ``np.asarray`` turns ``[2**63 + 1, 2]`` into float64 and loses the
    low bits a uint64 column needs. Any other list of numbers or booleans,
    one per row, is the array NumPy makes of it, so the checks after this
    one take one array (each converted the list again: six times in
    replace_column); a list of cells stays a list of cells.
    Integers neither type holds, and anything else, come back unchanged:
    the column's own checks decide (a float column stores them rounded, an
    integer one refuses them).
    """
    if not isinstance(values, (list, tuple)) or not values:
        return values
    try:
        arr = np.asarray(values)
        dtype = exact_integer_dtype(values, arr)
    except (TypeError, ValueError, OverflowError):
        return values
    if dtype is not None:
        return np.array(values, dtype=dtype)
    return arr if arr.ndim == 1 and arr.dtype.kind in "biufc" else values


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
        code = {"I": "K", "F": "D", "E": "D", "D": "D"}.get(first, "")
    else:
        parsed = parse_tform(fmt)
        code = "" if parsed.vla else parsed.code or ""
    if code not in {"B", "I", "J", "K", "E", "D"}:
        return arr
    where = f"Column '{name}' (TFORM {fmt}, TSCAL={bscale:g}, TZERO={bzero_raw})"

    offset = None if ascii_table else CONVENTION_OFFSET.get(code)
    if bscale == 1.0 and offset is not None and bzero == float(offset):
        target = np.dtype(CONVENTION_DTYPE[code])
        info = np.iinfo(target)
        if arr.dtype.kind == "f":
            if not np.all(np.isfinite(arr)) or np.any(arr != np.trunc(arr)):
                raise ValueError(
                    f"{where} holds {target} values; non-integral or non-finite "
                    "values cannot be stored; nothing was written"
                )
        if arr.size:
            lo, hi = arr.min(), arr.max()
            if lo < info.min or hi > info.max:
                raise ValueError(
                    f"{where} holds {target} values in [{info.min}, {info.max}]; "
                    f"got values in [{lo}, {hi}]; nothing was written"
                )
        return arr.astype(target)

    if code in {"E", "D"}:
        stored = (arr.astype(np.float64) - bzero) / bscale
        return stored.astype(np.float32 if code == "E" else np.float64)

    stored_dtype = np.dtype(CODE_DTYPE[code])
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
    if not np.all(finite):
        # A NaN is a null (the callers write the column's TNULL there:
        # _apply_column_nulls); an infinity has no stored form.
        raise ValueError(
            f"{where}: non-finite values cannot be stored; nothing was written"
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
    return stored.astype(stored_dtype)


def _infer_binary_column_format(name: str, values: Any) -> str:
    if isinstance(values, torch.Tensor):
        tensor = values.detach()
        if tensor.device.type != "cpu":
            tensor = tensor.cpu()
        if tensor.dim() == 0:
            tensor = tensor.reshape(1)
        arr = tensor_array(tensor)
        return _infer_fits_format(arr)

    if isinstance(values, np.ndarray) and not (
        values.dtype == np.object_ and values.ndim == 1
    ):
        arr = values
        if arr.ndim == 0:
            arr = arr.reshape(1)
        return _infer_fits_format(arr)

    cells = _cell_list(values)
    if cells is not None:
        items = cells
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
            from .._io_engine._write_helpers import null_element_cells

            # Null elements as table.write types them; a variable-length
            # logical cell has none (cells of one shape with one were made
            # a fixed logical column above).
            items = null_element_cells(name, items, booleans=True)
            sample = None
            empty = None  # the first cell with a type, though without any value
            for item in items:
                if item is None:
                    continue
                if isinstance(item, torch.Tensor):
                    t = item.detach()
                    if t.device.type != "cpu":
                        t = t.cpu()
                    if t.numel() == 0:
                        empty = tensor_array(t) if empty is None else empty
                        continue
                    sample = tensor_array(t)
                    break
                arr_item = np.asarray(item)
                if arr_item.size == 0:
                    if empty is None and isinstance(item, np.ndarray):
                        empty = arr_item
                    continue
                sample = arr_item
                break
            sample = empty if sample is None else sample
            if sample is None:
                raise ValueError(
                    f"Cannot infer VLA base dtype for column '{name}'; provide format=..."
                )
            sample = np.asarray(sample).reshape(-1)
            # int8 / uint16 / uint32 / uint64 cells take their offset
            # convention's code (the write applies its TZERO), as table.write
            # lays them out.
            convention = OFFSET_CONVENTION.get(sample.dtype.name)
            code = convention[0] if convention else _infer_fits_scalar_code(sample)
            return f"1P{code}"

        arr = np.asarray(items)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        return _infer_fits_format(arr)

    arr = np.asarray(values)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    return _infer_fits_format(arr)


def _vla_column_dtype(name: str, values: Any, code: str, vla_dtype: Any) -> Any:
    """The dtype the cells of a new variable-length column of *code* are
    written in: *vla_dtype* (the column's offset-convention dtype, which
    the write stores with its TZERO), or the cells' own int8 / uint16 /
    uint32 / uint64 dtype when its convention stores it in *code*; None
    for the code's stored dtype. Cast to that dtype, int8 cells in a ``PB``
    column were stored as their raw bytes with no TZERO (-1 read 255)."""
    if vla_dtype is not None or code.upper() not in CODE_RANGE:
        return vla_dtype
    first = None  # the type of a column without any value
    for item in _vla_items(name, values):
        if item is None:
            continue
        if isinstance(item, torch.Tensor):
            dtype = tensor_array(torch.empty(0, dtype=item.dtype)).dtype
            size = item.numel()
        else:
            arr = np.asarray(item)
            dtype, size = arr.dtype, arr.size
        if size:
            first = dtype
            break
        if first is None and not isinstance(item, (list, tuple)):
            first = dtype
    convention = None if first is None else OFFSET_CONVENTION.get(first.name)
    return first if convention and convention[0] == code.upper() else None


def _normalize_column_values_for_format(
    name: str,
    values: Any,
    fmt: str,
    expected_rows: int,
    *,
    vla_dtype: Any = None,
) -> Any:
    """*values* laid out for a new column of TFORM *fmt*; *vla_dtype* is the
    offset-convention dtype a variable-length column keeps (see
    ``_vla_column_dtype``)."""
    info = parse_tform(fmt)
    code, repeat = info.code or "", max(info.repeat, 1)

    if info.vla:
        return _coerce_table_vla_values(
            name,
            values,
            code,
            expected_rows=expected_rows,
            dtype=_vla_column_dtype(name, values, code, vla_dtype),
        )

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
            tform=fmt,
        )

    if repeat > 1 and arr.ndim == 1:
        if expected_rows == 1 and arr.size == repeat:
            arr = arr.reshape(1, repeat)
        elif expected_rows > 0 and arr.size == expected_rows * repeat:
            arr = arr.reshape(expected_rows, repeat)
        elif code == "X":
            from .._io_engine._write_helpers import check_bit_rows

            check_bit_rows(name, arr, fmt)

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
