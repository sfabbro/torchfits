"""Table mutation: row/column insert, replace, delete, update, rename."""

from __future__ import annotations

import os
import shutil
from typing import Any, Callable, Optional

from .._compression import sniff
from .._errors import ColumnExistsError, UnknownColumnError
from ._cell_shape import flatten_cells
from .._io_engine._file_ops import one_change_at_a_time
from .._io_engine._write_helpers import (
    _validate_schema_numerics,
    check_column_kind,
    empty_cells_format,
    empty_list_column,
    text_bytes_for_format,
    null_only_rows,
    nulls_for_format,
    split_logical_nulls,
    typed_list_column,
)
from .._io_engine.paths import edit_path
from .._int_codes import convention_dtype_of
from ..fits_schema import (
    NON_INTEGER_TFORM_CODES,
    parse_tform,
    unsigned_column_dtype_names_from_header,
)
from .._table.utils import (
    _column_tnull_map,
    _naxis2_row_count,
    _normalize_row_slice,
)
from .._table.write import (
    _scaled_columns_as_stored,
    _extract_table_schema_from_header,
    _ordered_dict_for_columns,
    _resolve_table_hdu_index_and_columns,
    _rewrite_table_hdu_with_schema,
    _rewrite_table_header,
    _synthesized_column_ttypes,
)

from ._mutation_coerce import (
    _apply_column_nulls,
    _check_column_codes,
    _check_tnull_column,
    _column_null_cells,
    _column_scaling_map,
    _coerce_rows_from_arrow,
    _exact_int_list,
    nulls_of_format,
    _infer_column_format_for_insert,
    _is_logical_tform,
    _scales,
    _split_null_cells,
    _vla_column_nulls,
    _picked_tnull,
    _widened_for_nulls,
    _with_null_placeholders,
    _mutation_cache_barrier,
    _normalize_column_values_for_format,
    _normalize_mutation_rows,
    _normalize_update_rows,
    _physical_to_stored_column,
    _read_table_for_rewrite,
    _replacement_column_layout,
    _update_column_codes,
)


def _resolve_mutable_table(
    path: str, hdu: int | str, *, in_place: bool = True
) -> tuple[int, dict[str, Any], list[str], dict[str, str]]:
    """:func:`_resolve_table_hdu_index_and_columns` for an edit, which a
    tile-compressed table (``ZTABLE``) refuses. An *in_place* edit also
    refuses a file compressed as a whole (:func:`_refuse_wrapped_file`);
    ``insert_column`` / ``replace_column`` rewrite such a file and compress
    it again."""
    from .ztable import reject_mutation

    if in_place:
        _refuse_wrapped_file(path)
    found = _resolve_table_hdu_index_and_columns(path, hdu)
    reject_mutation(found[1], path, hdu, "table edit")
    return found


def _refuse_wrapped_file(path: str) -> None:
    """Refuse a file compressed as a whole (gzip, bzip2, zip, ...), as
    ``update_header`` and ``write_subset`` do: an offset into it is not a
    FITS offset, so the native row and column editors cannot change it in
    place. They failed with CFITSIO's ``RuntimeError`` ("cannot write to
    readonly file"), or a read error for the wrappers CFITSIO cannot open.
    A file that cannot be opened is left to the edit to report."""
    try:
        wrapper = sniff(path)
    except OSError:
        return
    if wrapper is not None:
        raise ValueError(
            f"{path} is {wrapper}-compressed as a whole, so its table cannot be "
            "edited in place: decompress it, edit the .fits file, and "
            "recompress it"
        )


def _reject_unknown_columns(
    rows: dict[str, Any], columns: list[str], path: str, hdu: int, action: str
) -> None:
    """:class:`UnknownColumnError` naming the file, HDU and the table's columns."""
    unknown = sorted({str(name) for name in rows} - set(columns))
    if unknown:
        raise UnknownColumnError.for_names(
            unknown, columns, path=path, hdu=hdu, prefix=f"{action}: "
        )


def _is_binary_table(header_map: dict[str, Any]) -> bool:
    return str(header_map.get("XTENSION", "")).strip().upper() != "TABLE"


@one_change_at_a_time
def insert_column(
    path: str,
    name: str,
    values: Any,
    *,
    hdu: int | str = 1,
    index: Optional[int] = None,
    format: Optional[str] = None,
    unit: Optional[str] = None,
    dim: Optional[str] = None,
    tnull: Optional[Any] = None,
    tscal: Optional[float] = None,
    tzero: Optional[float] = None,
) -> None:
    path = edit_path(path)
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")

    target_hdu, header_map, columns, _tform_map = _resolve_mutable_table(
        path, hdu, in_place=False
    )
    # An ASCII table's TNULL may be any text (the field a null holds).
    _validate_schema_numerics(
        name,
        {"tnull": tnull, "tscal": tscal, "tzero": tzero},
        ascii_table=not _is_binary_table(header_map),
    )
    if name in columns:
        raise ColumnExistsError.for_names(
            [name],
            path=path,
            hdu=target_hdu,
            hint="choose a new name, or use torchfits.table.replace_column() to "
            "overwrite it",
        )

    if index is None:
        index = len(columns)
    if not isinstance(index, int) or index < 0 or index > len(columns):
        raise ValueError(f"index must be in [0, {len(columns)}]")

    num_rows = _naxis2_row_count(header_map, path)
    table_type = (
        "ascii"
        if str(header_map.get("XTENSION", "")).strip().upper() == "TABLE"
        else "binary"
    )
    ascii_table = table_type == "ascii"
    values, format, tzero = _empty_list_layout(values, format, tscal, tzero)
    # Nulls only, which have no type of their own, are the nulls of format=,
    # else blank strings, as table.write writes them (nulls_for_format; a
    # list went in as float64 NaN, and Arrow nulls were refused).
    values = nulls_of_format(name, values, format, ascii_table=ascii_table)
    if format is None and null_only_rows(values):
        values = nulls_for_format(name, null_only_rows(values), None)
    # Null cells (masked, None, Arrow / pandas / polars nulls; NaN of an
    # integer column): see _apply_column_nulls. A variable-length column's
    # null is an empty cell (_vla_column_nulls).
    values, nulls = _vla_column_nulls(name, values, format) or _split_null_cells(
        name,
        values,
        _is_logical_tform(format) if format is not None else 0,
        booleans=format is None,
    )
    if nulls is not None and format is None and tnull is None and not ascii_table:
        values, nulls = _widened_for_nulls(values, nulls)
    if format is None:
        # The values set the column's type: a list of numbers as table.write
        # types it, its integers exactly ([1, 2**64 - 1] went to float64 and
        # was stored under the uint64 TZERO, so 1 read back as 0.0), and
        # Python-list cells together ([[1, 2**64 - 1], [3]] went to float64).
        values = typed_list_column(name, values)
    # (nrows, *cell) values are stored flat with TDIM.
    values, cell_tdim = flatten_cells(name, values, dim)
    if dim is None:
        dim = cell_tdim

    scaled = _scales(tscal, tzero)
    fmt = (
        str(format).strip().upper()
        if format is not None
        else _infer_column_format_for_insert(
            name, values, ascii_table=ascii_table, scaled=scaled
        )
    )
    _check_tnull_column(name, fmt, tnull, ascii_table=ascii_table)
    values = text_bytes_for_format(values, fmt)  # (read_torch's strings)
    check_column_kind(name, values, fmt, ascii_table=ascii_table)
    nulls = _column_null_cells(name, values, nulls, fmt, ascii_table=ascii_table)
    if nulls is not None and tnull is None and format is None:
        # Integers with nulls that keep their integers (float64 does not
        # hold them, or an ASCII table): under the TNULL table.write picks.
        tnull = _picked_tnull(values, nulls, fmt, ascii_table=ascii_table)
    if nulls is not None:
        values = _with_null_placeholders(values, nulls, 0.0)
    normalized_values = _normalize_column_values_for_format(name, values, fmt, num_rows)
    _check_column_codes(
        name, normalized_values, fmt, ascii_table=ascii_table, scaled=scaled
    )
    if nulls is not None:
        normalized_values = _apply_column_nulls(
            name, normalized_values, nulls, fmt, tnull, ascii_table=ascii_table
        )

    existing_data = _read_table_for_rewrite(path, target_hdu, columns)
    existing_data.update(_scaled_columns_as_stored(path, target_hdu, header_map))
    existing_schema = _extract_table_schema_from_header(header_map, columns)

    new_columns = list(columns)
    new_columns.insert(index, name)
    table_header = _rewrite_table_header(path, target_hdu, header_map, new_columns)
    data_by_name = dict(existing_data)
    data_by_name[name] = normalized_values
    rewritten_data = _ordered_dict_for_columns(new_columns, data_by_name)

    new_meta: dict[str, Any] = {"format": fmt}
    if unit is not None:
        new_meta["unit"] = str(unit)
    if dim is not None:
        new_meta["dim"] = str(dim)
    if tnull is not None:
        new_meta["tnull"] = tnull
    if tscal is not None:
        new_meta["bscale"] = float(tscal)
    if tzero is not None:
        new_meta["bzero"] = float(tzero)

    schema_by_name = dict(existing_schema)
    schema_by_name[name] = new_meta
    rewritten_schema = _ordered_dict_for_columns(new_columns, schema_by_name)

    _mutation_cache_barrier(path)
    _rewrite_table_hdu_with_schema(
        path,
        target_hdu,
        rewritten_data,
        rewritten_schema,
        table_header,
        table_type,
        restamp_checksums="CHECKSUM" in header_map or "DATASUM" in header_map,
        source_ttypes=_synthesized_column_ttypes(header_map),
    )
    _mutation_cache_barrier(path)


def _empty_list_layout(
    values: Any, format: Optional[str], tscal: Any, tzero: Any
) -> tuple[Any, Optional[str], Any]:
    """A list column of no rows (an Arrow array, a polars or pandas Series)
    with no ``format=`` as the format and TZERO a column of cells of its
    element dtype takes, as table.write lays it out; any other column as
    given. It has no cell to type it: an Arrow one was refused ("object
    dtype"), and a polars one lost its offset (uint16 read back int16)."""
    if format is not None:
        return values, format, tzero
    no_rows = empty_list_column(values)
    if no_rows is None:
        return values, format, tzero
    import numpy as np

    fmt, offset = empty_cells_format(no_rows)
    if tzero is None and tscal is None:
        tzero = offset
    return np.asarray(no_rows), fmt, tzero


@one_change_at_a_time
def replace_column(
    path: str,
    name: str,
    values: Any,
    *,
    hdu: int | str = 1,
    format: Optional[str] = None,
    unit: Optional[str] = None,
    dim: Optional[str] = None,
    tnull: Optional[Any] = None,
    tscal: Optional[float] = None,
    tzero: Optional[float] = None,
) -> None:
    path = edit_path(path)
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")

    target_hdu, header_map, columns, _tform_map = _resolve_mutable_table(
        path, hdu, in_place=False
    )
    _validate_schema_numerics(
        name,
        {"tnull": tnull, "tscal": tscal, "tzero": tzero},
        ascii_table=not _is_binary_table(header_map),
    )
    if name not in columns:
        raise UnknownColumnError.for_names(
            [name], columns, path=path, hdu=target_hdu, prefix="replace_column: "
        )

    num_rows = _naxis2_row_count(header_map, path)
    existing_schema = _extract_table_schema_from_header(header_map, columns)
    existing_meta = dict(existing_schema.get(name, {}))
    values, format, tzero = _empty_list_layout(values, format, tscal, tzero)
    fmt = (
        str(format).strip().upper()
        if format is not None
        else str(existing_meta.get("format", "")).strip().upper()
    )
    table_type = (
        "ascii"
        if str(header_map.get("XTENSION", "")).strip().upper() == "TABLE"
        else "binary"
    )
    ascii_table = table_type == "ascii"
    # Nulls only take the column's format (a character, variable-length or
    # vector column refused them).
    values = nulls_of_format(name, values, fmt, ascii_table=ascii_table)
    # Null cells (masked, None, Arrow / pandas / polars nulls; NaN of an
    # integer column): see _apply_column_nulls. A variable-length column's
    # null is an empty cell (_vla_column_nulls).
    values, nulls = _vla_column_nulls(name, values, fmt) or _split_null_cells(
        name, values, _is_logical_tform(fmt), booleans=not fmt
    )
    values, cell_tdim = flatten_cells(name, values, dim)
    if dim is None:
        dim = cell_tdim
    reset_scaling = False
    # A list goes into the column as the Python numbers it holds: a list of
    # np.uint16 was taken as a uint16 array, which put TZERO = 32768 on an
    # E or J column it went into, or replaced a C column with a 1I one.
    if isinstance(values, (list, tuple)):
        import numpy as np

        number = (np.integer, np.floating, np.complexfloating, np.bool_)
        values = [v.item() if isinstance(v, number) else v for v in values]
    # A Python int list is the array it makes, its integers exact (numpy
    # makes [1, 2**64 - 1] float64): a uint64 one lays the column out as a
    # uint64 array does.
    values = _exact_int_list(values)
    if table_type == "binary" and tscal is None and tzero is None:
        layout_fmt, values, reset_scaling = _replacement_column_layout(
            name,
            values,
            format=fmt if format is not None else None,
            existing_meta=existing_meta,
        )
        if layout_fmt is not None:
            fmt = layout_fmt
    if reset_scaling:
        for key in ("bzero", "bscale", "tnull"):
            existing_meta.pop(key, None)
    if not fmt:
        fmt = _infer_column_format_for_insert(name, values, ascii_table=ascii_table)
    _check_tnull_column(name, fmt, tnull, ascii_table=ascii_table)
    code = parse_tform(fmt).code or ""
    if not ascii_table and code in NON_INTEGER_TFORM_CODES:
        # Only an integer column has a TNULL: the replaced column's goes
        # with its integer format.
        existing_meta.pop("tnull", None)
    if code in ("A", "L", "X"):
        # Nor do these take a TSCALn / TZEROn (FITS 4.0 sec. 7.2.2, 7.3.2).
        existing_meta.pop("bscale", None)
        existing_meta.pop("bzero", None)
    values = text_bytes_for_format(values, fmt)  # (read_torch's strings)
    check_column_kind(name, values, fmt, ascii_table=ascii_table)
    nulls = _column_null_cells(name, values, nulls, fmt, ascii_table=ascii_table)
    keeps_scaling = tscal is None and tzero is None
    if nulls is not None:
        # A null cell's placeholder value: one of the others, else the one
        # stored as 0 (TZERO, when the values are physical).
        fill = float(existing_meta.get("bzero") or 0.0) if keeps_scaling else 0.0
        values = _with_null_placeholders(values, nulls, fill)

    vla_dtype = None
    info = parse_tform(fmt)
    if info.vla and format is None and tscal is None and tzero is None:
        # An int8 / unsigned variable-length column keeps its convention:
        # the cells are its values (a read's dtype), stored with its TZERO.
        if float(existing_meta.get("bscale") or 1.0) == 1.0:
            vla_dtype = convention_dtype_of(
                info.code, float(existing_meta.get("bzero") or 0.0)
            )
    normalized_values = _normalize_column_values_for_format(
        name, values, fmt, num_rows, vla_dtype=vla_dtype
    )
    if keeps_scaling:
        # The column keeps its TSCAL/TZERO: values are physical, as a read
        # returns them and update_rows takes them.
        normalized_values = _physical_to_stored_column(
            name,
            normalized_values,
            fmt,
            existing_meta,
            ascii_table=ascii_table,
        )
    _check_column_codes(
        name,
        normalized_values,
        fmt,
        ascii_table=ascii_table,
        scaled=_scales(tscal, tzero),
    )
    if nulls is not None:
        # The column's TNULL, in the domain of the values the rewrite gets
        # (the unsigned conventions': a value; any other scaled column's: a
        # stored code).
        normalized_values = _apply_column_nulls(
            name,
            normalized_values,
            nulls,
            fmt,
            tnull if tnull is not None else existing_meta.get("tnull"),
            ascii_table=ascii_table,
        )

    table_header = _rewrite_table_header(path, target_hdu, header_map, columns)
    rewritten_data = _read_table_for_rewrite(path, target_hdu, columns)
    rewritten_data.update(_scaled_columns_as_stored(path, target_hdu, header_map))
    rewritten_data[name] = normalized_values

    merged_meta = dict(existing_meta)
    merged_meta["format"] = fmt
    if unit is not None:
        merged_meta["unit"] = str(unit)
    if dim is not None:
        merged_meta["dim"] = str(dim)
    if tnull is not None:
        merged_meta["tnull"] = tnull
    if tscal is not None:
        merged_meta["bscale"] = float(tscal)
    if tzero is not None:
        merged_meta["bzero"] = float(tzero)
    existing_schema[name] = merged_meta
    rewritten_schema = _ordered_dict_for_columns(columns, existing_schema)
    rewritten_data = _ordered_dict_for_columns(columns, rewritten_data)

    _mutation_cache_barrier(path)
    _rewrite_table_hdu_with_schema(
        path,
        target_hdu,
        rewritten_data,
        rewritten_schema,
        table_header,
        table_type,
        restamp_checksums="CHECKSUM" in header_map or "DATASUM" in header_map,
        source_ttypes=_synthesized_column_ttypes(header_map),
    )
    _mutation_cache_barrier(path)


# -- public row mutation API -----------------------------------------------------


def _restamp_checksums(path: str, hdu: int, header_map: dict[str, Any]) -> None:
    """Re-stamp CHECKSUM/DATASUM after an in-place edit of a stamped HDU.

    The row and column edits change the HDU's bytes in place; a checksum left
    from before the edit makes verify_checksums report corruption.
    """
    if "CHECKSUM" in header_map or "DATASUM" in header_map:
        from .._io_engine.checksum_api import write_checksums

        write_checksums(path, hdu=hdu)


def _commit_rows(path: str, write: Callable[[str, bool], bool]) -> None:
    """Run a native row mutator (``write(target, widen_in_place)``) on ``path``.

    The mutators edit the file in place, except when the payload needs the
    table's 32-bit ``P`` heap descriptors widened to ``Q`` (the heap would
    pass 2 GiB): that rewrites every row and shifts the whole heap, so a
    crash in the middle would lose the existing rows. The mutator then
    returns False without touching the file, and the edit is redone on a
    temp copy -- widened and written there -- that is published atomically
    (``_atomic_replace_target``, ``TORCHFITS_FSYNC`` honoured): ``path``
    holds the old table or the new one, never a half-widened one.
    """
    if write(path, False):
        return
    from .._io_engine._file_ops import (
        _atomic_replace_target,
        _invalidate_written_target,
    )

    # A file compressed as a whole never gets here: _resolve_mutable_table
    # refused it before the first call.
    target = os.path.realpath(path)
    with _atomic_replace_target(path, target=target) as temp_path:
        shutil.copyfile(target, temp_path)
        if not write(temp_path, True):  # pragma: no cover - widen_in_place=True
            raise RuntimeError("table row write refused on its temp copy")
    _invalidate_written_target(path, target)


def _most_heap() -> int:
    """How large a heap gets before its descriptors need 64 bits.

    Tests set the variable, because the real limit takes a file of 2 GB."""
    return int(os.environ.get("TORCHFITS_TEST_VLA_WIDEN_AT", 2**31 - 1))


@one_change_at_a_time
def append_rows(
    path: str,
    rows: dict[str, Any],
    hdu: int | str = 1,
) -> None:
    path = edit_path(path)
    rows = _coerce_rows_from_arrow(rows)
    if not isinstance(rows, dict) or not rows:
        raise ValueError("rows must be a non-empty dictionary")
    from bolide import _native

    target_hdu, header_map, columns, tform_map = _resolve_mutable_table(path, hdu)
    _reject_unknown_columns(rows, columns, path, target_hdu, "append_rows")
    tnull_map = _column_tnull_map(header_map)
    unsigned = unsigned_column_dtype_names_from_header(header_map)
    scaling = _column_scaling_map(header_map, unsigned)
    normalized, expected_rows, stored = _normalize_mutation_rows(
        rows,
        columns,
        tform_map,
        tnull_map,
        allow_partial=True,
        unsigned_dtypes=unsigned,
        scaling=scaling,
        binary_table=_is_binary_table(header_map),
    )
    if expected_rows <= 0:
        return
    data, nulls = split_logical_nulls(normalized)
    _mutation_cache_barrier(path)
    _commit_rows(
        path,
        lambda target, widen: _native.append_rows(
            target,
            target_hdu,
            data,
            logical_nulls=nulls,
            stored=stored,
            may_widen=widen,
            most_heap=_most_heap(),
        ),
    )
    _mutation_cache_barrier(path)
    _restamp_checksums(path, target_hdu, header_map)


@one_change_at_a_time
def insert_rows(
    path: str,
    rows: dict[str, Any],
    *,
    row: int,
    hdu: int | str = 1,
) -> None:
    path = edit_path(path)
    rows = _coerce_rows_from_arrow(rows)
    if not isinstance(rows, dict) or not rows:
        raise ValueError("rows must be a non-empty dictionary")
    if not isinstance(row, int) or row < 0:
        raise ValueError("row must be a non-negative integer")

    from bolide import _native

    target_hdu, header_map, columns, tform_map = _resolve_mutable_table(path, hdu)
    total_rows = _naxis2_row_count(header_map, path)
    if row > total_rows:
        raise ValueError(
            f"row index {row} is out of range for insert (num_rows={total_rows})"
        )

    _reject_unknown_columns(rows, columns, path, target_hdu, "insert_rows")
    tnull_map = _column_tnull_map(header_map)
    unsigned = unsigned_column_dtype_names_from_header(header_map)
    scaling = _column_scaling_map(header_map, unsigned)
    normalized, expected_rows, stored = _normalize_mutation_rows(
        rows,
        columns,
        tform_map,
        tnull_map,
        allow_partial=True,
        unsigned_dtypes=unsigned,
        scaling=scaling,
        binary_table=_is_binary_table(header_map),
    )
    if expected_rows <= 0:
        return
    data, nulls = split_logical_nulls(normalized)
    _mutation_cache_barrier(path)
    _commit_rows(
        path,
        lambda target, widen: _native.insert_rows(
            target,
            target_hdu,
            row,
            data,
            logical_nulls=nulls,
            stored=stored,
            may_widen=widen,
            most_heap=_most_heap(),
        ),
    )
    _mutation_cache_barrier(path)
    _restamp_checksums(path, target_hdu, header_map)


@one_change_at_a_time
def delete_rows(
    path: str,
    row_slice: int | slice | tuple[int, int],
    *,
    hdu: int | str = 1,
) -> None:
    path = edit_path(path)
    if row_slice is None:
        # None used to mean "every row"; deleting a whole table must be asked
        # for explicitly, e.g. slice(0, None).
        raise ValueError("row_slice is required for delete_rows")
    if isinstance(row_slice, int):
        if row_slice < 0:
            raise ValueError("row index must be >= 0")
        norm_slice: slice | tuple[int, int] = slice(row_slice, row_slice + 1)
    else:
        norm_slice = row_slice

    start_row, num_rows = _normalize_row_slice(norm_slice)
    if num_rows == 0:
        return

    from bolide import _native

    target_hdu, header_map, _columns, _tform_map = _resolve_mutable_table(path, hdu)
    total_rows = _naxis2_row_count(header_map, path)
    if total_rows <= 0:
        return
    if start_row > total_rows:
        raise ValueError(
            f"row_slice start is out of range for delete (start={start_row - 1}, num_rows={total_rows})"
        )
    if num_rows < 0:
        num_rows = total_rows - start_row + 1
    if num_rows <= 0:
        return

    _mutation_cache_barrier(path)
    _native.delete_rows(path, target_hdu, start_row - 1, num_rows)
    _mutation_cache_barrier(path)
    _restamp_checksums(path, target_hdu, header_map)


@one_change_at_a_time
def update_rows(
    path: str,
    rows: dict[str, Any],
    row_slice: slice | tuple[int, int],
    hdu: int | str = 1,
    *,
    mmap: bool | str = "auto",
) -> None:
    """Write ``rows`` over those of ``row_slice``. ``mmap`` has no effect."""
    path = edit_path(path)
    rows = _coerce_rows_from_arrow(rows)
    if not isinstance(rows, dict) or not rows:
        raise ValueError("rows must be a non-empty dictionary")
    if row_slice is None:
        raise ValueError("row_slice is required for update_rows")

    target_hdu, header_map, columns, tform_map = _resolve_mutable_table(path, hdu)
    _reject_unknown_columns(rows, columns, path, target_hdu, "update_rows")
    from ..fits_schema import unsigned_column_dtype_names_from_header

    unsigned_names = unsigned_column_dtype_names_from_header(header_map)
    scaling = _column_scaling_map(header_map, unsigned_names)

    codes = _update_column_codes(tform_map)

    start_row, num_rows = _normalize_row_slice(row_slice)
    if num_rows == 0:
        return

    normalized, expected_rows, stored = _normalize_update_rows(
        rows,
        codes,
        tform_map,
        unsigned_names,
        scaling,
        ascii_table=not _is_binary_table(header_map),
        tnull_map=_column_tnull_map(header_map),
    )
    if expected_rows is None:
        return
    if num_rows < 0:
        num_rows = expected_rows
    if expected_rows != num_rows:
        raise ValueError(
            f"row_slice expects {num_rows} rows, but update payload has {expected_rows}"
        )

    # The native writer would append rows past the end of the table.
    total_rows = _naxis2_row_count(header_map, path)
    if start_row > total_rows:
        raise ValueError(
            "row_slice start is out of range for update "
            f"(start={start_row - 1}, num_rows={total_rows}); "
            "use append_rows to add rows"
        )
    if start_row - 1 + num_rows > total_rows:
        raise ValueError(
            "row_slice end is out of range for update "
            f"(start={start_row - 1}, end={start_row - 1 + num_rows - 1}, "
            f"num_rows={total_rows}); update_rows never extends a table, "
            "use append_rows to add rows"
        )

    from bolide import _native

    _mutation_cache_barrier(path)
    normalized, nulls = split_logical_nulls(normalized)
    _commit_rows(
        path,
        lambda target, widen: _native.update_rows(
            target,
            target_hdu,
            start_row - 1,
            normalized,
            logical_nulls=nulls,
            stored=stored,
            may_widen=widen,
            most_heap=_most_heap(),
        ),
    )
    _mutation_cache_barrier(path)
    _restamp_checksums(path, target_hdu, header_map)


@one_change_at_a_time
def rename_columns(
    path: str,
    mapping: dict[str, str],
    hdu: int | str = 1,
) -> None:
    path = edit_path(path)
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("mapping must be a non-empty dictionary")

    normalized: dict[str, str] = {}
    for old, new in mapping.items():
        old_name = str(old)
        new_name = str(new)
        if not old_name or not new_name:
            raise ValueError("column names must be non-empty strings")
        normalized[old_name] = new_name

    if len(set(normalized.values())) != len(normalized.values()):
        raise ValueError("rename_columns mapping has duplicate target names")

    target_hdu, header_map, columns, _tform_map = _resolve_mutable_table(path, hdu)
    existing = set(columns)
    missing = sorted(set(normalized) - existing)
    if missing:
        raise UnknownColumnError.for_names(
            missing, columns, path=path, hdu=target_hdu, prefix="rename_columns: "
        )
    conflicts = sorted(set(normalized.values()) & (existing - set(normalized)))
    if conflicts:
        raise ColumnExistsError.for_names(
            conflicts,
            path=path,
            hdu=target_hdu,
            prefix="rename_columns: ",
            hint="pick target names the table does not use, or rename or drop "
            "the existing columns in the same call",
        )

    from bolide import _native

    _mutation_cache_barrier(path)
    _native.rename_columns(path, target_hdu, normalized)
    _mutation_cache_barrier(path)
    _restamp_checksums(path, target_hdu, header_map)


@one_change_at_a_time
def drop_columns(
    path: str,
    columns: list[str] | tuple[str, ...],
    hdu: int | str = 1,
) -> None:
    path = edit_path(path)
    if not isinstance(columns, (list, tuple)) or not columns:
        raise ValueError("columns must be a non-empty list of column names")

    normalized = [str(name) for name in columns]
    if any(not name for name in normalized):
        raise ValueError("column names must be non-empty strings")
    if len(set(normalized)) != len(normalized):
        raise ValueError("drop_columns received duplicate column names")

    target_hdu, header_map, existing_columns, _tform_map = _resolve_mutable_table(
        path, hdu
    )
    missing = sorted(set(normalized) - set(existing_columns))
    if missing:
        raise UnknownColumnError.for_names(
            missing,
            existing_columns,
            path=path,
            hdu=target_hdu,
            prefix="drop_columns: ",
        )

    from bolide import _native

    _mutation_cache_barrier(path)
    _native.drop_columns(path, target_hdu, normalized)
    _mutation_cache_barrier(path)
    _restamp_checksums(path, target_hdu, header_map)
