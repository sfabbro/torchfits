"""Private helpers for table I/O."""

from __future__ import annotations

import itertools
import operator
from collections.abc import Sequence
from typing import Any, Optional

from .. import fits_schema
from .._numpy import arrow_array, arrow_dtype, in_one_piece, np


# One column, or several.
Columns = str | Sequence[str]


def column_list(columns: Columns | None) -> list[str] | None:
    """``columns=`` as a list. ``"RA"`` is the column RA, and not R and A."""
    if columns is None:
        return None
    return [columns] if isinstance(columns, str) else list(columns)


_TABLE_IO_KEYS = {
    "hdu",
    "columns",
    "row_slice",
    "rows",
    "where",
    "batch_size",
    "mmap",
    "decode_bytes",
    "encoding",
    "decode_errors",
    "strip",
    "include_fits_metadata",
    "apply_fits_nulls",
    "backend",
    "shape_cells",
    "time_columns",
}


def _normalize_cpp_table_data(data: Any) -> Any:
    from torchfits.io import _normalize_cpp_table_data as normalize

    return normalize(data)


def _write_header_cards_if_supported(path: str, hdu: int, hdr: Any) -> None:
    from torchfits.io import _write_header_cards_if_supported as write_hdr

    write_hdr(path, hdu, hdr)


def _column_tnull_map(header_map: dict[str, Any]) -> dict[str, Any]:
    return fits_schema.column_tnull_map(header_map)


def _naxis2_row_count(header_map: dict[str, Any], path: str) -> int:
    """Return the table row count from the NAXIS2 card.

    A missing NAXIS2 legitimately means zero rows.  A present-but-malformed
    value is a corrupt header and raises instead of being silently coerced to
    zero rows (which would turn row mutations into silent no-ops).
    """
    try:
        return int(header_map.get("NAXIS2", 0))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"cannot parse NAXIS2 row count {header_map.get('NAXIS2')!r} for {path!r}"
        ) from exc


def _require_pyarrow() -> Any:
    try:
        import pyarrow as pa
        import pyarrow.compute as pc  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "pyarrow is required for torchfits.table APIs. Install pyarrow to use Arrow-native tables."
        ) from exc
    return pa


def _masked_arrow_cells(pa: Any, column: Any) -> Any:
    """An Arrow column of numbers or booleans with nulls -- flat, or of
    fixed-size list cells (a null cell nulls each of its elements) -- as a
    NumPy masked array of its element dtype (0 / False under the mask); None
    for any other column."""
    from ._cell_shape import flat_slots

    typ = column.type
    shape = [len(column)]
    while pa.types.is_fixed_size_list(typ):
        shape.append(typ.list_size)
        typ = typ.value_type
    if not (
        pa.types.is_integer(typ)
        or pa.types.is_floating(typ)
        or pa.types.is_boolean(typ)
    ):
        return None
    fill: Any = False if pa.types.is_boolean(typ) else 0
    values, missing = flat_slots(pa, column)
    data = np.array(arrow_array(values.fill_null(fill)), dtype=arrow_dtype(typ))
    mask = np.asarray(missing, dtype=bool)
    data[mask] = fill
    return np.ma.MaskedArray(data.reshape(shape), mask=mask.reshape(shape))


def arrow_lists(value: Any) -> Any:
    """A column of lists of Arrow, pandas or polars as one of Arrow, else None."""
    from .._io_engine._write_helpers import _LISTS_OF_FRAMES

    module = type(value).__module__.partition(".")[0]
    if module not in ("pyarrow", "pandas", "polars"):
        return None
    kind = getattr(value, "type", None) or getattr(value, "dtype", None)
    if not str(kind).startswith(_LISTS_OF_FRAMES):
        return None
    if module == "pyarrow":
        return value
    import pyarrow as pa

    return value.to_arrow() if hasattr(value, "to_arrow") else pa.array(value)


def arrow_rows(pa: Any, column: Any) -> list[Any] | None:
    """The rows of an Arrow column whose cells have a fixed number of numbers, with None
    for each that is missing: a column of variable length has an empty cell for it. None
    for any other column, and for one without such a row."""
    if not pa.types.is_fixed_size_list(column.type) or not column.null_count:
        return None
    column = in_one_piece(column)
    masked = _masked_arrow_cells(pa, column)
    if masked is None:
        return None
    is_missing = arrow_array(column.is_null()).tolist()
    has_gaps = np.ma.getmaskarray(masked).reshape(len(column), -1).any(1).tolist()
    numbers = masked.data
    return [
        None if missing else masked[row] if has_gap else numbers[row]
        for row, (missing, has_gap) in enumerate(zip(is_missing, has_gaps))
    ]


def _arrow_column_to_python(pa: Any, column: Any, name: str) -> Any:
    from ._cell_shape import (
        _has_nulls,
        arrow_cell_values,
        flat_slots,
        lists_with_gaps,
        nan_in_lists,
    )
    from .arrow_types import plain_column

    column = in_one_piece(plain_column(pa, column, name))

    typ = column.type
    of = typ
    while (
        pa.types.is_fixed_size_list(of)
        or pa.types.is_list(of)
        or pa.types.is_large_list(of)
    ):
        of = of.value_type
    if (
        pa.types.is_string(of)
        or pa.types.is_large_string(of)
        or pa.types.is_binary(of)
        or pa.types.is_large_binary(of)
    ):
        # A null is a blank string. The texts of a cell stay in their lists, which
        # with_joined_texts() puts into the places that the column has for them.
        return column.to_pylist()
    if isinstance(typ, pa.FixedShapeTensorType):
        cells = arrow_cell_values(pa, column)
        return column.to_pylist() if cells is None else cells
    column = nan_in_lists(column)
    if (lists := lists_with_gaps(column)) is not None:
        return lists

    # A null cell element counts too: a fixed-size int32 cell [1, None] went
    # through float64 NaN and was stored as -2147483648 with no TNULL. Nulls
    # of numbers and booleans come back as a masked array, the null cells
    # the row writers store as the column's null.
    is_list = pa.types.is_list(typ) or pa.types.is_large_list(typ)
    if is_list and typ.value_type == of:
        # In the type of the column: NumPy makes float64 of 2**64 - 1 beside 3.
        numbers = arrow_array(column.flatten())
        lengths = column.value_lengths().to_pylist()
        ends = itertools.accumulate(length or 0 for length in lengths)
        return [
            None if length is None else numbers[end - length : end]
            for length, end in zip(lengths, ends)
        ]
    if is_list and column.null_count:
        return column.to_pylist()
    if (rows := arrow_rows(pa, column)) is not None:
        return rows
    if _has_nulls(pa, column):
        masked = _masked_arrow_cells(pa, column)
        if masked is None:
            raise ValueError(
                f"Arrow column '{name}' contains nulls, which a FITS column of "
                f"type {typ} cannot store"
            )
        return masked

    if pa.types.is_fixed_size_list(typ):
        shape = [len(column)]
        inner = typ
        while pa.types.is_fixed_size_list(inner):
            shape.append(inner.list_size)
            inner = inner.value_type
        if inner == of:
            return arrow_array(flat_slots(pa, column)[0]).reshape(shape)
    if pa.types.is_list(column.type) or pa.types.is_large_list(column.type):
        pylist_values: list[Any] = column.to_pylist()
        out: list[Any] = []
        for item in pylist_values:
            if item is None:
                out.append([])
            else:
                out.append(np.asarray(item))
        return out

    return arrow_array(column)


def _normalize_row_slice(
    row_slice: Optional[slice | tuple[int, int]],
) -> tuple[int, int]:
    if row_slice is None:
        return 1, -1

    if isinstance(row_slice, tuple):
        if len(row_slice) != 2:
            raise ValueError("row_slice tuple must be (start, stop)")
        start, stop = row_slice
        step = 1
    elif isinstance(row_slice, slice):
        start = 0 if row_slice.start is None else row_slice.start
        stop = row_slice.stop
        step = 1 if row_slice.step is None else row_slice.step
    else:
        raise ValueError("row_slice must be a slice, (start, stop), or None")

    if step != 1:
        raise ValueError("row_slice step must be 1 for FITS row streaming")
    # A tensor or an array with one number is one that whoever has it may change.
    start = operator.index(start)
    stop = None if stop is None else operator.index(stop)
    if start < 0:
        raise ValueError("row_slice start must be >= 0")
    if stop is not None and stop < 0:
        raise ValueError(
            "row_slice negative stop is not supported (total row count is "
            "unknown at parse time); use a non-negative stop or None"
        )

    start_row = start + 1
    if stop is None:
        return start_row, -1
    if stop < start:
        return start_row, 0
    return start_row, stop - start


def _fits_tform_is_bit(tform: Any) -> bool:
    return fits_schema.tform_is_bit(tform)
