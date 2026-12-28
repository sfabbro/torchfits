"""Private helpers for table I/O."""

from __future__ import annotations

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
    typ = column.type
    size = 0
    if pa.types.is_fixed_size_list(typ):
        size = typ.list_size
        typ = typ.value_type
    if not (
        pa.types.is_integer(typ)
        or pa.types.is_floating(typ)
        or pa.types.is_boolean(typ)
    ):
        return None
    fill: Any = False if pa.types.is_boolean(typ) else 0
    dtype = arrow_dtype(typ)
    if not size:
        values = arrow_array(column.fill_null(fill))
        mask = arrow_array(column.is_null())
        return np.ma.MaskedArray(
            np.asarray(values, dtype=dtype), mask=np.asarray(mask, dtype=bool)
        )
    flat = [
        item
        for cell in column.to_pylist()
        for item in ([None] * size if cell is None else cell)
    ]
    shape = (len(column), size)
    mask = np.array([item is None for item in flat], dtype=bool).reshape(shape)
    data = np.array([fill if item is None else item for item in flat], dtype=dtype)
    return np.ma.MaskedArray(data.reshape(shape), mask=mask)


def _arrow_column_to_python(pa: Any, column: Any, name: str) -> Any:
    column = in_one_piece(column)

    typ = column.type
    if pa.types.is_string(typ) or pa.types.is_large_string(typ):
        return column.to_pylist()  # a null is a blank string
    if pa.types.is_binary(typ) or pa.types.is_large_binary(typ):
        return column.to_pylist()

    # A null cell element counts too: a fixed-size int32 cell [1, None] went
    # through float64 NaN and was stored as -2147483648 with no TNULL. Nulls
    # of numbers and booleans come back as a masked array, the null cells
    # the row writers store as the column's null.
    nested = (
        pa.types.is_fixed_size_list(typ)
        or pa.types.is_list(typ)
        or pa.types.is_large_list(typ)
    )
    if column.null_count or (nested and column.flatten().null_count):
        masked = _masked_arrow_cells(pa, column)
        if masked is None:
            raise ValueError(
                f"Arrow column '{name}' contains nulls, which a FITS column of "
                f"type {typ} cannot store"
            )
        return masked

    if pa.types.is_fixed_size_list(column.type):
        values = arrow_array(column.values)
        size = column.type.list_size
        return values.reshape((len(column), size))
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
