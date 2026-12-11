"""Table mutation: row/column insert, replace, delete, update, rename."""

from __future__ import annotations

import os
import shutil
from typing import Any, Callable, Optional

from .._errors import ColumnExistsError, UnknownColumnError
from ._cell_shape import flatten_cells
from .._io_engine._write_helpers import _validate_schema_numerics, split_logical_nulls
from .._io_engine.paths import coerce_fits_path
from ..fits_schema import unsigned_column_dtype_names_from_header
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
    _column_scaling_map,
    _coerce_rows_from_arrow,
    _exact_int_list,
    _infer_column_format_for_insert,
    _mutation_cache_barrier,
    _normalize_column_values_for_format,
    _normalize_mutation_rows,
    _normalize_update_rows,
    _physical_to_stored_column,
    _read_table_for_rewrite,
    _replacement_column_layout,
    _update_column_codes,
)
from ._scaled_int import exact_scaled_columns


def _resolve_mutable_table(
    path: str, hdu: int | str
) -> tuple[int, dict[str, Any], list[str], dict[str, str]]:
    """:func:`_resolve_table_hdu_index_and_columns` for an in-place edit,
    which a tile-compressed table (``ZTABLE``) refuses."""
    from .ztable import reject_mutation

    found = _resolve_table_hdu_index_and_columns(path, hdu)
    reject_mutation(found[1], path, hdu, "table edit")
    return found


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
    path = coerce_fits_path(path)
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")
    _validate_schema_numerics(name, {"tnull": tnull, "tscal": tscal, "tzero": tzero})

    target_hdu, header_map, columns, _tform_map = _resolve_mutable_table(path, hdu)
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
    # (nrows, *cell) values are stored flat with TDIM.
    values, cell_tdim = flatten_cells(name, values, dim)
    if dim is None:
        dim = cell_tdim

    fmt = (
        str(format).strip().upper()
        if format is not None
        else _infer_column_format_for_insert(
            name, values, ascii_table=table_type == "ascii"
        )
    )
    normalized_values = _normalize_column_values_for_format(name, values, fmt, num_rows)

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
    path = coerce_fits_path(path)
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")
    _validate_schema_numerics(name, {"tnull": tnull, "tscal": tscal, "tzero": tzero})

    target_hdu, header_map, columns, _tform_map = _resolve_mutable_table(path, hdu)
    if name not in columns:
        raise UnknownColumnError.for_names(
            [name], columns, path=path, hdu=target_hdu, prefix="replace_column: "
        )

    num_rows = _naxis2_row_count(header_map, path)
    values, cell_tdim = flatten_cells(name, values, dim)
    if dim is None:
        dim = cell_tdim

    existing_schema = _extract_table_schema_from_header(header_map, columns)
    existing_meta = dict(existing_schema.get(name, {}))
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
    reset_scaling = False
    if format is None and float(existing_meta.get("bzero") or 0.0) == 2.0**63:
        # A uint64 column: keep a Python int list exact (numpy makes it float).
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
        fmt = _infer_column_format_for_insert(
            name, values, ascii_table=table_type == "ascii"
        )

    normalized_values = _normalize_column_values_for_format(name, values, fmt, num_rows)
    if tscal is None and tzero is None:
        # The column keeps its TSCAL/TZERO: values are physical, as a read
        # returns them and update_rows takes them.
        scaling = dict(existing_meta)
        if tnull is not None:
            scaling["tnull"] = tnull
        normalized_values = _physical_to_stored_column(
            name,
            normalized_values,
            fmt,
            scaling,
            ascii_table=table_type == "ascii",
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
    from .._io_engine._hdu_splice import open_fits_bytes

    target = os.path.realpath(path)
    with _atomic_replace_target(path, target=target) as temp_path:
        with open(target, "rb") as probe:
            gzipped = probe.read(2) == b"\x1f\x8b"
        if gzipped:
            # Edited as plain FITS; the publish gzips it again.
            with open_fits_bytes(target) as src, open(temp_path, "xb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
        else:
            shutil.copyfile(target, temp_path)
        if not write(temp_path, True):  # pragma: no cover - widen_in_place=True
            raise RuntimeError("table row write refused on its temp copy")
    _invalidate_written_target(path, target)


def append_rows(
    path: str,
    rows: dict[str, Any],
    hdu: int | str = 1,
) -> None:
    path = coerce_fits_path(path)
    rows = _coerce_rows_from_arrow(rows)
    if not isinstance(rows, dict) or not rows:
        raise ValueError("rows must be a non-empty dictionary")
    import torchfits._C as cpp

    target_hdu, header_map, columns, tform_map = _resolve_mutable_table(path, hdu)
    _reject_unknown_columns(rows, columns, path, target_hdu, "append_rows")
    tnull_map = _column_tnull_map(header_map)
    unsigned = unsigned_column_dtype_names_from_header(header_map)
    scaling = _column_scaling_map(header_map, unsigned)
    normalized, expected_rows = _normalize_mutation_rows(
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
    stored = exact_scaled_columns(normalized, tform_map, scaling)

    data, nulls = split_logical_nulls(normalized)
    _mutation_cache_barrier(path)
    _commit_rows(
        path,
        lambda target, widen: cpp.append_fits_table_rows(
            target, target_hdu, data, widen, nulls, stored
        ),
    )
    _mutation_cache_barrier(path)
    _restamp_checksums(path, target_hdu, header_map)


def insert_rows(
    path: str,
    rows: dict[str, Any],
    *,
    row: int,
    hdu: int | str = 1,
) -> None:
    path = coerce_fits_path(path)
    rows = _coerce_rows_from_arrow(rows)
    if not isinstance(rows, dict) or not rows:
        raise ValueError("rows must be a non-empty dictionary")
    if not isinstance(row, int) or row < 0:
        raise ValueError("row must be a non-negative integer")

    import torchfits._C as cpp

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
    normalized, expected_rows = _normalize_mutation_rows(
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
    stored = exact_scaled_columns(normalized, tform_map, scaling)

    start_row = row + 1
    data, nulls = split_logical_nulls(normalized)
    _mutation_cache_barrier(path)
    _commit_rows(
        path,
        lambda target, widen: cpp.insert_fits_table_rows(
            target, target_hdu, data, start_row, widen, nulls, stored
        ),
    )
    _mutation_cache_barrier(path)
    _restamp_checksums(path, target_hdu, header_map)


def delete_rows(
    path: str,
    row_slice: int | slice | tuple[int, int],
    *,
    hdu: int | str = 1,
) -> None:
    path = coerce_fits_path(path)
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

    import torchfits._C as cpp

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
    cpp.delete_fits_table_rows(path, target_hdu, start_row, num_rows)
    _mutation_cache_barrier(path)
    _restamp_checksums(path, target_hdu, header_map)


def update_rows(
    path: str,
    rows: dict[str, Any],
    row_slice: slice | tuple[int, int],
    hdu: int | str = 1,
    *,
    mmap: bool | str = "auto",
) -> None:
    path = coerce_fits_path(path)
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

    normalized, expected_rows = _normalize_update_rows(
        rows, codes, tform_map, unsigned_names, scaling
    )
    if expected_rows is None:
        return
    if num_rows < 0:
        num_rows = expected_rows
    if expected_rows != num_rows:
        raise ValueError(
            f"row_slice expects {num_rows} rows, but update payload has {expected_rows}"
        )

    # update_rows updates existing rows; it never creates them. Checked up
    # front, before the cache barrier and either writer, because the two
    # writers disagree here: the mmap writer refuses a window that runs past
    # the end ("Row range exceeds table length") while the CFITSIO writer
    # grows NAXIS2 and writes the payload past the last row. Before this
    # check the refusal below was caught by the layout fallback and retried
    # through the writer that grows, so on a 6-row table
    # update_rows(..., slice(4, 10)) with 6 rows of payload silently produced
    # 10 rows and overwrote the last real value. insert_rows and
    # delete_rows already refuse the same mistake.
    total_rows = _naxis2_row_count(header_map, path)
    # Two branches, one condition: for every reachable window num_rows >= 1
    # here (num_rows == 0 returned earlier), so `start_row > total_rows`
    # implies `start_row - 1 + num_rows > total_rows`. The start check is
    # therefore *subsumed* by the end check and is kept only to name the
    # mistake; break-it BI-51a confirms dropping it changes nothing, while
    # BI-51b (dropping the end check) turns 8 guards red.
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

    stored = exact_scaled_columns(normalized, tform_map, scaling)
    _write_row_update(
        path,
        target_hdu,
        header_map,
        normalized,
        start_row,
        num_rows,
        mmap=mmap,
        vla_names=set(codes.vla),
        stored=stored,
    )


def _write_row_update(
    path: str,
    target_hdu: int,
    header_map: dict[str, Any],
    normalized: dict[str, Any],
    start_row: int,
    num_rows: int,
    *,
    mmap: bool | str,
    vla_names: set[str],
    stored: list[str] | None = None,
) -> None:
    """Write a validated, normalized update window (mmap writer, then CFITSIO).

    ``stored`` names columns that already hold stored codes (see
    ``exact_scaled_columns``).
    """
    import torchfits._C as cpp

    _mutation_cache_barrier(path)
    normalized, nulls = split_logical_nulls(normalized)

    use_mmap = mmap in (True, "auto", "mmap")
    forced_mmap = mmap in (True, "mmap")
    unsupported_mmap = sorted(name for name in normalized if name in vla_names)
    if forced_mmap and unsupported_mmap:
        raise ValueError(
            "mmap table updates do not support variable-length-array columns; "
            f"unsupported columns={unsupported_mmap}"
        )
    if use_mmap:
        has_string = any(isinstance(v, (list, tuple)) for v in normalized.values())
        if not has_string:
            try:
                cpp.update_fits_table_rows_mmap(
                    path, target_hdu, normalized, start_row, num_rows, nulls
                )
                _mutation_cache_barrier(path)
                _restamp_checksums(path, target_hdu, header_map)
                return
            except RuntimeError as exc:
                # The mmap writer raises RuntimeError for both column layouts
                # it cannot write and genuine failures.  Only the decode/layout
                # condition warrants a non-mmap fallback; IO and other
                # non-RuntimeError exceptions are re-raised above this handler,
                # and truncation is re-raised below rather than masked by a
                # fallback that could corrupt the file. A row range past the end
                # is re-raised for the same reason: the fallback writer does not
                # refuse it, it grows the table.
                lowered = str(exc).lower()
                if (
                    forced_mmap
                    or "truncat" in lowered
                    or "exceeds table length" in lowered
                ):
                    raise

    _commit_rows(
        path,
        lambda target, widen: cpp.update_fits_table_rows(
            target,
            target_hdu,
            normalized,
            start_row,
            num_rows,
            widen,
            nulls,
            stored or [],
        ),
    )
    _mutation_cache_barrier(path)
    _restamp_checksums(path, target_hdu, header_map)


def rename_columns(
    path: str,
    mapping: dict[str, str],
    hdu: int | str = 1,
) -> None:
    path = coerce_fits_path(path)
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

    import torchfits._C as cpp

    _mutation_cache_barrier(path)
    cpp.rename_fits_table_columns(path, target_hdu, normalized)
    _mutation_cache_barrier(path)
    _restamp_checksums(path, target_hdu, header_map)


def drop_columns(
    path: str,
    columns: list[str] | tuple[str, ...],
    hdu: int | str = 1,
) -> None:
    path = coerce_fits_path(path)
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

    import torchfits._C as cpp

    _mutation_cache_barrier(path)
    cpp.drop_fits_table_columns(path, target_hdu, normalized)
    _mutation_cache_barrier(path)
    _restamp_checksums(path, target_hdu, header_map)
