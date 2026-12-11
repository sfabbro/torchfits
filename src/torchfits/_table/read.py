"""Table read path: scans, reads, WHERE filtering, schema inference, torch streaming."""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, Optional

from .._io_engine.paths import coerce_fits_path, guard_fits_path, is_remote_read_url

if TYPE_CHECKING:
    from .time_columns import TimeColumnsSpec
    from .._io_engine.remote_partial import RemoteScan
from .._string_decode import DecodeSpec
from .._table.utils import _require_pyarrow
from .._table.write import _resolve_table_hdu_index_and_columns
from .._table_engine import should_skip_cpp_for_where, validate_table_backend

from ._read_scan import (
    _read_cpp_table_chunk,
    _read_table_from_scan_batches,
    _scan_iter,
    _scan_torch_iter,
    _validate_scan_request,
)
from ._read_schema import (
    _empty_table_with_schema,
    _time_header,
    _validate_projection_columns,
    _validate_where_columns,
    schema,
)
from ._read_where import _read_table_with_where
from .._worker_threads import share_cpus_in_worker


def _localize_remote_table(
    path: Any,
    hdu: Any,
    *,
    columns: Optional[list[str]] = None,
    row_slice: Optional[slice | tuple[int, int]] = None,
    rows: Optional[list[int]] = None,
    where: Optional[str] = None,
    start_row: int = 1,
    num_rows: int = -1,
) -> tuple[Any, Any]:
    """``(path, hdu)`` for a table read of a possibly remote *path*.

    An http(s) URL becomes its sparse local copy holding the headers and the
    requested row window of the projected (and ``where=``) columns, plus
    their heap cells; ``hdu`` becomes an index. Anything else is unchanged.
    """
    if not is_remote_read_url(path):
        return path, hdu
    from .._io_engine.remote_partial import (
        is_partial_url,
        localize_table,
        partial_enabled,
        row_ranges_for,
        whole_file,
    )

    if not (partial_enabled() and is_partial_url(path)):
        return whole_file(path), hdu
    from .utils import _normalize_row_slice

    if row_slice is not None:
        start_row, num_rows = _normalize_row_slice(row_slice)
    ranges = row_ranges_for(start_row=start_row, num_rows=num_rows)
    if rows is not None:
        picked = row_ranges_for(rows=rows)
        if picked is None:
            ranges = None
        elif row_slice is None:
            ranges = picked
        elif ranges is not None:
            ranges = [*ranges, *picked]
    found = localize_table(
        path, hdu, columns=columns or None, row_ranges=ranges, where=where
    )
    if found is None:
        return whole_file(path), hdu
    local, index = found
    return local.path, index


def _localize_remote_scan(
    path: Any,
    hdu: Any,
    *,
    columns: Optional[list[str]],
    row_slice: Optional[slice | tuple[int, int]],
    where: Optional[str],
    batch_size: int,
    lazy: bool = True,
) -> tuple[Any, Any, RemoteScan | None]:
    """``(path, hdu, windows)`` for a scan of a possibly remote *path*.

    Without ``where=`` (and when *lazy*), a remote scan fetches its rows one
    window at a time, the next window in the background, instead of all of
    them before the first batch: ``windows`` is then a
    :class:`remote_partial.RemoteScan` whose ``iterate`` drives the scan.
    Otherwise this is :func:`_localize_remote_table` and ``windows`` is None.
    """
    if not (lazy and where is None and is_remote_read_url(path)):
        local_path, index = _localize_remote_table(
            path, hdu, columns=columns, row_slice=row_slice, where=where
        )
        return local_path, index, None
    from .._io_engine.remote_partial import remote_scan

    found = remote_scan(
        path,
        hdu,
        columns=columns or None,
        row_slice=row_slice,
        batch_size=batch_size,
    )
    if found is None:
        from .._io_engine.remote_partial import whole_file

        return whole_file(path), hdu, None
    return found.path, found.index, found


def _localize_compressed_table(path: Any, hdu: Any, **request: Any) -> tuple[Any, Any]:
    """``(path, hdu)`` of a decoded copy of a tile-compressed (``ZTABLE``)
    table HDU, holding the row tiles and columns the read needs; anything
    else is unchanged (see :mod:`._table.ztable`)."""
    from . import ztable

    return ztable.localize(path, hdu, **request)


_COMPLEX_ERR = (
    "complex table columns (TFORM 'C'/'M') are not supported by the Arrow "
    "table APIs (pyarrow has no complex type); use torchfits.table.read_torch() "
    "or torchfits.read(..., mode='table') for torch complex tensors"
)


def _reject_complex_columns(
    header: Any,
    columns: Optional[list[str]] = None,
    where: Optional[str] = None,
) -> None:
    """Raise a clear error when the read would surface complex columns.

    Column projection past complex columns is fine — only columns the result
    would actually contain (projection plus WHERE predicates) are checked.
    """
    from .._where import parse_where_expression, where_columns_from_ast
    from ..fits_schema import complex_column_names

    names = complex_column_names(header)
    if not names:
        return
    if columns is None:
        touching = names
    else:
        wanted = set(columns)
        if where is not None:
            try:
                wanted |= set(where_columns_from_ast(parse_where_expression(where)))
            except ValueError:
                pass  # unparseable predicates fail in the read bodies
        touching = names & wanted
    if touching:
        raise NotImplementedError(f"{_COMPLEX_ERR} (columns: {sorted(touching)})")


def _cell_shapes(
    path: str, hdu: Any, header: Any, columns: Optional[list[str]]
) -> dict[str, tuple[int, ...]]:
    """TDIM cell shapes of the projected columns (``shape_cells=True``)."""
    from ._cell_shape import header_cell_shapes

    if header is None:
        import torchfits

        header = torchfits.read_header(path, hdu)
    return header_cell_shapes(header, set(columns) if columns else None)


def _raw_shaped_strings(
    path: str,
    hdu: Any,
    header: Any,
    shapes: dict[str, tuple[int, ...]],
    where: Optional[str],
    decode_bytes: bool,
) -> bool:
    """Whether a ``shape_cells`` read takes its string columns raw.

    A shaped string column is cut into elements from its raw bytes (a plain
    decode stops at the first ASCII NUL, which pads astropy's elements), and
    decoded after the cut. ``where=`` compares decoded strings, so a
    predicate on a string column keeps the decoded read.
    """
    from .. import fits_schema

    if not decode_bytes or not shapes:
        return False
    if header is None:
        import torchfits

        header = torchfits.read_header(path, hdu)
    strings = {
        col.name
        for col in fits_schema.iter_table_columns(header)
        if col.tform_info.code == "A" and not col.tform_info.vla
    }
    if not strings & set(shapes):
        return False
    if where is None:
        return True
    from .._where import parse_where_expression, where_columns_from_ast

    try:
        referenced = set(where_columns_from_ast(parse_where_expression(where)))
    except ValueError:
        return False
    return not referenced & strings


def _read_prelude(
    path: str,
    hdu: int | str,
    columns: Optional[list[str]],
    where: Optional[str] = None,
    *,
    arrow_api: bool = True,
) -> tuple[Any, Optional[list[str]]]:
    """One eager header read validates the projection and rejects complex columns.

    Returns the header for reuse by the read bodies (one header read per
    call). Unknown projected columns raise ``KeyError`` naming the
    column, identically for empty and non-empty results.
    ``columns=[]`` projects like ``columns=None``. Header decode
    failures skip the checks (the read bodies surface them); IO errors
    propagate.
    """
    import torchfits

    from .._errors import HDUNotFoundError
    from .._io_engine._hdu_lookup import raise_hdu_index_error

    # Same contract as read()/read_header(): a negative index is an
    # HDUNotFoundError, not CFITSIO's "illegal HDU number" RuntimeError.
    if isinstance(hdu, int) and not isinstance(hdu, bool) and hdu < 0:
        raise_hdu_index_error(path, hdu)
    if not columns:
        columns = None
    else:
        # A repeated name selects the column once, on every read path (the
        # unfiltered read already did; filtered reads returned it twice).
        columns = list(dict.fromkeys(columns))
    try:
        header = torchfits.read_header(path, hdu)
    except HDUNotFoundError:
        raise
    except (ValueError, RuntimeError, TypeError):
        return None, columns
    columns = _validate_projection_columns(header, columns, path=path, hdu=hdu)
    _validate_where_columns(header, where, path=path, hdu=hdu)
    if arrow_api:
        _reject_complex_columns(header, columns, where)
    return header, columns


def _wants_time_columns(spec: Any) -> bool:
    from .time_columns import check_spec

    return check_spec(spec)


def scan(
    path: str,
    hdu: int | str = 1,
    columns: Optional[list[str]] = None,
    row_slice: Optional[slice | tuple[int, int]] = None,
    where: Optional[str] = None,
    batch_size: int = 65536,
    mmap: bool = True,
    decode_bytes: bool = True,
    encoding: str = "ascii",
    strip: bool = True,
    include_fits_metadata: bool = False,
    apply_fits_nulls: bool = True,
    backend: str = "auto",
    *,
    decode_errors: str = "strict",
    shape_cells: bool = False,
    time_columns: TimeColumnsSpec = None,
) -> Iterator[Any]:
    # Eager guard: a generator body would defer this until first next().
    share_cpus_in_worker()
    path = coerce_fits_path(path)
    guard_fits_path(path)
    if _wants_time_columns(time_columns):
        header = _time_header(path, hdu)
        batches = scan(
            path,
            hdu=hdu,
            columns=columns,
            row_slice=row_slice,
            where=where,
            batch_size=batch_size,
            mmap=mmap,
            decode_bytes=decode_bytes,
            encoding=encoding,
            strip=strip,
            include_fits_metadata=include_fits_metadata,
            apply_fits_nulls=apply_fits_nulls,
            backend=backend,
            decode_errors=decode_errors,
            shape_cells=shape_cells,
        )
        from .time_columns import convert_time_columns

        return (convert_time_columns(b, header, time_columns) for b in batches)
    _validate_scan_request(row_slice=row_slice, batch_size=batch_size, backend=backend)
    encoding = DecodeSpec(encoding, decode_errors)
    path, hdu, windows = _localize_remote_scan(
        path,
        hdu,
        columns=columns,
        row_slice=row_slice,
        where=where,
        batch_size=batch_size,
        # The shape_cells branch re-enters scan() on the local copy.
        lazy=not shape_cells,
    )
    local, hdu = _localize_compressed_table(
        path, hdu, columns=columns, row_slice=row_slice, where=where
    )
    if local is not path:
        path, windows = local, None
    if isinstance(hdu, str):
        hdu = _resolve_table_hdu_index_and_columns(path, hdu)[0]
    header, columns = _read_prelude(path, hdu, columns, where)
    if shape_cells:
        shapes = _cell_shapes(path, hdu, header, columns)
        if shapes:
            from ._cell_shape import shape_arrow_data

            pa = _require_pyarrow()
            raw = _raw_shaped_strings(path, hdu, header, shapes, where, decode_bytes)
            batches = scan(
                path,
                hdu=hdu,
                columns=columns,
                row_slice=row_slice,
                where=where,
                batch_size=batch_size,
                mmap=mmap,
                decode_bytes=decode_bytes and not raw,
                encoding=encoding,
                strip=strip,
                include_fits_metadata=include_fits_metadata,
                apply_fits_nulls=apply_fits_nulls,
                backend=backend,
                decode_errors=decode_errors,
            )
            return (
                shape_arrow_data(
                    pa,
                    batch,
                    shapes,
                    encoding=encoding,
                    strip=strip,
                    decode_bytes=decode_bytes,
                )
                for batch in batches
            )

    def run(rows: Optional[slice | tuple[int, int]]) -> Iterator[Any]:
        return _scan_iter(
            path,
            hdu=hdu,
            columns=columns,
            row_slice=rows,
            where=where,
            batch_size=batch_size,
            mmap=mmap,
            decode_bytes=decode_bytes,
            encoding=encoding,
            strip=strip,
            include_fits_metadata=include_fits_metadata,
            apply_fits_nulls=apply_fits_nulls,
            backend=backend,
            header=header,
        )

    if windows is not None:
        return windows.iterate(run, row_slice)
    return run(row_slice)


def read(
    path: str,
    hdu: int | str = 1,
    columns: Optional[list[str]] = None,
    row_slice: Optional[slice | tuple[int, int]] = None,
    rows: Optional[list[int]] = None,
    where: Optional[str] = None,
    batch_size: int = 65536,
    mmap: bool = True,
    decode_bytes: bool = True,
    encoding: str = "ascii",
    strip: bool = True,
    include_fits_metadata: bool = False,
    apply_fits_nulls: bool = True,
    backend: str = "auto",
    *,
    decode_errors: str = "strict",
    shape_cells: bool = False,
    time_columns: TimeColumnsSpec = None,
) -> Any:
    share_cpus_in_worker()
    path = coerce_fits_path(path)
    guard_fits_path(path)
    if _wants_time_columns(time_columns):
        from .time_columns import convert_time_columns

        header = _time_header(path, hdu)
        table = read(
            path,
            hdu=hdu,
            columns=columns,
            row_slice=row_slice,
            rows=rows,
            where=where,
            batch_size=batch_size,
            mmap=mmap,
            decode_bytes=decode_bytes,
            encoding=encoding,
            strip=strip,
            include_fits_metadata=include_fits_metadata,
            apply_fits_nulls=apply_fits_nulls,
            backend=backend,
            decode_errors=decode_errors,
            shape_cells=shape_cells,
        )
        return convert_time_columns(table, header, time_columns)
    backend = validate_table_backend(backend)
    encoding = DecodeSpec(encoding, decode_errors)
    pa = _require_pyarrow()
    path, hdu = _localize_remote_table(
        path, hdu, columns=columns, row_slice=row_slice, rows=rows, where=where
    )
    path, hdu = _localize_compressed_table(
        path, hdu, columns=columns, row_slice=row_slice, rows=rows, where=where
    )
    if isinstance(hdu, str):
        hdu = _resolve_table_hdu_index_and_columns(path, hdu)[0]
    header, columns = _read_prelude(path, hdu, columns, where)
    if shape_cells:
        from ._cell_shape import shape_arrow_data

        shapes = _cell_shapes(path, hdu, header, columns)
        raw = _raw_shaped_strings(path, hdu, header, shapes, where, decode_bytes)
        return shape_arrow_data(
            pa,
            read(
                path,
                hdu=hdu,
                columns=columns,
                row_slice=row_slice,
                rows=rows,
                where=where,
                batch_size=batch_size,
                mmap=mmap,
                decode_bytes=decode_bytes and not raw,
                encoding=encoding,
                strip=strip,
                include_fits_metadata=include_fits_metadata,
                apply_fits_nulls=apply_fits_nulls,
                backend=backend,
                decode_errors=decode_errors,
            ),
            shapes,
            encoding=encoding,
            strip=strip,
            decode_bytes=decode_bytes,
        )

    # rows= is a scatter selection only the C++ range engine can honor —
    # route it there for every backend.
    if (
        backend in {"auto", "cpp"} or rows is not None
    ) and not should_skip_cpp_for_where(backend, where):
        single = _read_cpp_table_chunk(
            path=path,
            hdu=hdu,
            columns=columns,
            row_slice=row_slice,
            rows=rows,
            where=where,
            mmap=mmap,
            decode_bytes=decode_bytes,
            encoding=encoding,
            strip=strip,
            include_fits_metadata=include_fits_metadata,
            apply_fits_nulls=apply_fits_nulls,
            header=header,
        )
        if single is not None:
            return single

    if where is not None:
        return _read_table_with_where(
            pa=pa,
            path=path,
            hdu=hdu,
            columns=columns,
            row_slice=row_slice,
            rows=rows,
            where=where,
            batch_size=batch_size,
            mmap=mmap,
            decode_bytes=decode_bytes,
            encoding=encoding,
            strip=strip,
            include_fits_metadata=include_fits_metadata,
            apply_fits_nulls=apply_fits_nulls,
            backend=backend,
            header=header,
        )

    return _read_table_from_scan_batches(
        path=path,
        hdu=hdu,
        columns=columns,
        row_slice=row_slice,
        batch_size=batch_size,
        mmap=mmap,
        decode_bytes=decode_bytes,
        encoding=encoding,
        strip=strip,
        include_fits_metadata=include_fits_metadata,
        apply_fits_nulls=apply_fits_nulls,
        backend=backend,
        header=header,
    )


def read_torch(
    path: str,
    hdu: int | str = 1,
    columns: Optional[list[str]] = None,
    start_row: int = 1,
    num_rows: int = -1,
    device: str = "cpu",
    mmap: bool | str = "auto",
    cache_capacity: int = 10,
    fast_header: bool = True,
    return_header: bool = False,
    where: str | None = None,
    *,
    row_slice: Optional[slice | tuple[int, int]] = None,
    shape_cells: bool = False,
) -> Any:
    """Read a FITS table as dataframe columns mapped to ``torch.Tensor`` values.

    Prefer this ``table.read_torch`` entry point for new code. For Arrow
    dataframes use :func:`read` / :func:`read_arrow`.

    ``row_slice`` selects rows as in :func:`read` and :func:`scan`: a
    0-based ``slice(start, stop)`` or ``(start, stop)`` pair. The older
    ``start_row`` (1-based) / ``num_rows`` pair selects the same rows
    (``row_slice=(a, b)`` is ``start_row=a + 1, num_rows=b - a``); pass one
    form or the other.

    ``hdu`` is an index or EXTNAME (not ``None`` / ``\"auto\"``). Optional
    ``where`` accepts only simple numeric predicates (compare / ``BETWEEN`` /
    ``AND``). ``OR`` / ``IN`` / ``NOT`` / ``IS NULL`` raise ``ValueError``;
    use :func:`read` for the full dialect. TNULL sentinels never match.

    TNULL is *not* applied to the returned values: a torch integer tensor has no
    null, so the sentinel comes back verbatim (astropy's ``getdata`` behaves the
    same way). Use :func:`torchfits.table.read` when TNULL must read as null.

    ``shape_cells=True`` reads a column with a multi-axis ``TDIMn`` as a
    tensor of shape ``(nrows, *cell)``: ``TDIM = '(a,b)'`` gives
    ``(nrows, b, a)``.
    """
    share_cpus_in_worker()
    if row_slice is not None:
        if start_row != 1 or num_rows != -1:
            raise ValueError(
                "read_torch() takes row_slice= or start_row=/num_rows=, not both"
            )
        from .utils import _normalize_row_slice

        start_row, num_rows = _normalize_row_slice(row_slice)
    path = coerce_fits_path(path)
    guard_fits_path(path)
    path, hdu = _localize_remote_table(
        path,
        hdu,
        columns=columns,
        where=where,
        start_row=start_row,
        num_rows=num_rows,
    )
    path, hdu = _localize_compressed_table(
        path,
        hdu,
        columns=columns,
        where=where,
        start_row=start_row,
        num_rows=num_rows,
    )
    if not (isinstance(hdu, int) and columns is None):
        _header, columns = _read_prelude(path, hdu, columns, None, arrow_api=False)
    import torchfits

    if row_slice is not None and start_row > 1:
        # A window that starts past the last row is empty, as in read() and
        # scan(); the engine's 1-based reader refuses it.
        if start_row > torchfits.read_nrows(path, hdu):
            start_row, num_rows = 1, 0

    # Lazy import: table_api path must not pull hdu during _table.read import.
    from .._io_engine.table_api import read_table as _engine_read_table

    result = _engine_read_table(
        torchfits.read,
        path,
        hdu=hdu,
        columns=columns,
        start_row=start_row,
        num_rows=num_rows,
        device=device,
        mmap=mmap,
        cache_capacity=cache_capacity,
        fast_header=fast_header,
        return_header=return_header,
        where=where,
    )
    if not shape_cells:
        return result
    from ._cell_shape import shape_torch_columns

    shapes = _cell_shapes(path, hdu, None, columns)
    if isinstance(result, tuple):
        return (shape_torch_columns(result[0], shapes), *result[1:])
    return shape_torch_columns(result, shapes)


def scan_torch(
    path: str,
    hdu: int | str = 1,
    columns: Optional[list[str]] = None,
    row_slice: Optional[slice | tuple[int, int]] = None,
    batch_size: int = 65536,
    mmap: bool = True,
    device: str = "cpu",
    non_blocking: bool = True,
    pin_memory: bool = False,
    *,
    where: Optional[str] = None,
    shape_cells: bool = False,
) -> Iterator[dict[str, Any]]:
    # Eager guard: a generator body would defer this until first next().
    share_cpus_in_worker()
    path = coerce_fits_path(path)
    guard_fits_path(path)
    _validate_scan_request(row_slice=row_slice, batch_size=batch_size, device=device)
    if where is not None:
        from .._where import parse_where_expression

        parse_where_expression(where)  # a malformed predicate fails here
    path, hdu, windows = _localize_remote_scan(
        path,
        hdu,
        columns=columns,
        row_slice=row_slice,
        where=where,
        batch_size=batch_size,
    )
    local, hdu = _localize_compressed_table(
        path, hdu, columns=columns, row_slice=row_slice, where=where
    )
    if local is not path:
        path, windows = local, None
    if isinstance(hdu, str):
        hdu = _resolve_table_hdu_index_and_columns(path, hdu)[0]
    # Torch dict scans serve complex columns, so only the projection is
    # validated here.
    header, columns = _read_prelude(path, hdu, columns, None, arrow_api=False)
    shapes = _cell_shapes(path, hdu, header, columns) if shape_cells else {}

    def run(rows: Optional[slice | tuple[int, int]]) -> Iterator[dict[str, Any]]:
        return _scan_torch_iter(
            path,
            hdu=hdu,
            columns=columns,
            row_slice=rows,
            batch_size=batch_size,
            mmap=mmap,
            device=device,
            non_blocking=non_blocking,
            pin_memory=pin_memory,
            header=header,
            where=where,
        )

    batches = windows.iterate(run, row_slice) if windows is not None else run(row_slice)
    if not shapes:
        return batches
    from ._cell_shape import shape_torch_columns

    return (shape_torch_columns(batch, shapes) for batch in batches)


def reader(
    path: str,
    hdu: int | str = 1,
    columns: Optional[list[str]] = None,
    row_slice: Optional[slice | tuple[int, int]] = None,
    where: Optional[str] = None,
    batch_size: int = 65536,
    mmap: bool = True,
    decode_bytes: bool = True,
    encoding: str = "ascii",
    strip: bool = True,
    include_fits_metadata: bool = True,
    apply_fits_nulls: bool = True,
    backend: str = "auto",
    *,
    decode_errors: str = "strict",
    shape_cells: bool = False,
    time_columns: TimeColumnsSpec = None,
) -> Any:
    share_cpus_in_worker()
    pa = _require_pyarrow()
    backend = validate_table_backend(backend)
    path = coerce_fits_path(path)
    time_header = _time_header(path, hdu) if _wants_time_columns(time_columns) else None
    # A compressed table is decoded here, so the empty-result fallback below
    # types its schema from the uncompressed header.
    if not (isinstance(path, str) and "://" in path):  # URLs: scan() decodes
        path, hdu = _localize_compressed_table(
            path, hdu, columns=columns, row_slice=row_slice, where=where
        )
    if isinstance(hdu, str):
        # Resolve now: the empty-result fallback must type the schema from
        # the requested HDU, not from HDU 1.
        hdu = _resolve_table_hdu_index_and_columns(path, hdu)[0]
    scan_backend = backend
    batches = scan(
        path,
        hdu=hdu,
        columns=columns,
        row_slice=row_slice,
        where=where,
        batch_size=batch_size,
        mmap=mmap,
        decode_bytes=decode_bytes,
        encoding=encoding,
        strip=strip,
        include_fits_metadata=include_fits_metadata,
        apply_fits_nulls=apply_fits_nulls,
        backend=scan_backend,
        decode_errors=decode_errors,
        shape_cells=shape_cells,
    )
    if time_header is not None:
        from .time_columns import convert_time_columns

        batches = (convert_time_columns(b, time_header, time_columns) for b in batches)
    it = iter(batches)
    first = next(it, None)
    if first is None:
        empty = _empty_table_with_schema(
            pa,
            path,
            int(hdu),
            columns,
            decode_bytes,
            include_fits_metadata,
        )
        schema = empty.schema if empty is not None else pa.schema([])
        if shape_cells:
            from ._cell_shape import shape_arrow_schema

            schema = shape_arrow_schema(
                pa, schema, _cell_shapes(path, int(hdu), None, columns)
            )
        if time_header is not None:
            from .time_columns import convert_time_columns

            schema = convert_time_columns(
                schema.empty_table(), time_header, time_columns
            ).schema
        return pa.RecordBatchReader.from_batches(schema, [])
    return pa.RecordBatchReader.from_batches(first.schema, itertools.chain([first], it))


def dataset(
    data: str | Any,
    **kwargs: Any,
) -> Any:
    try:
        import pyarrow.dataset as ds
    except ImportError as exc:
        raise ImportError("pyarrow.dataset is required for dataset conversion") from exc

    if isinstance(data, str):
        # In older pyarrow versions, ds.dataset() does not accept RecordBatchReader directly.
        # We read all batches into a Table first.
        return ds.dataset(reader(data, **kwargs).read_all())
    return ds.dataset(data)


def scanner(
    data: str | Any,
    *,
    columns: Optional[list[str]] = None,
    where: Optional[str] = None,
    filter: Any = None,
    batch_size: int = 65536,
    use_threads: bool = True,
    **kwargs: Any,
) -> Any:
    share_cpus_in_worker()
    try:
        import pyarrow.dataset as ds
    except ImportError as exc:
        raise ImportError("pyarrow.dataset is required for scanner") from exc

    if where is not None:
        kwargs = dict(kwargs)
        kwargs["where"] = where

    if isinstance(data, str):
        rdr = reader(data, **kwargs)
        return ds.Scanner.from_batches(
            rdr,
            columns=columns,
            filter=filter,
            batch_size=batch_size,
            use_threads=use_threads,
        )
    elif hasattr(data, "scanner"):
        dset = data
    else:
        dset = ds.dataset(data)
    return dset.scanner(
        columns=columns, filter=filter, batch_size=batch_size, use_threads=use_threads
    )


__all__ = [
    "dataset",
    "read",
    "read_torch",
    "reader",
    "scan",
    "scan_torch",
    "scanner",
    "schema",
]
