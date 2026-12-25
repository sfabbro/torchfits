"""Scan/chunk read bodies for table I/O."""

from __future__ import annotations

import logging
from typing import Any, Callable, Iterator, NamedTuple, Optional

from .._io_engine.device import validate_device
from .._table.utils import _normalize_row_slice, _require_pyarrow
from .._table.arrow_convert import _chunk_to_record_batch
from .._table_engine import validate_table_backend
from .._table.write import _resolve_table_hdu_index_and_columns
from .._where import parse_where_expression, where_columns_from_ast
from ._read_schema import (
    _build_fits_metadata,
    _column_tforms_for_decode,
    _empty_table_with_schema,
    _is_ascii_table,
    _row_slice_from_start_num,
    _unsigned_column_dtypes,
)

from ._read_strategies import (
    _reraise_invalid_geometry as _reraise_invalid_geometry,
    read_row_window,
    read_selected_rows,
)

logger = logging.getLogger(__name__)


def _iter_chunks_cpp_table(
    path: str,
    hdu: int,
    columns: Optional[list[str]],
    start_row: int,
    num_rows: int,
    batch_size: int,
    mmap: bool,
    header: Any = None,
) -> Any:
    import torchfits
    import torchfits._C as cpp

    if header is None:
        header = torchfits.read_header(path, hdu)
    total_rows = header.get("NAXIS2", 0)
    try:
        total_rows = (
            int(float(total_rows)) if isinstance(total_rows, str) else int(total_rows)
        )
    except (TypeError, ValueError):
        total_rows = 0
    if total_rows <= 0:
        return iter(())

    end_row = (
        total_rows if num_rows == -1 else min(total_rows, start_row + num_rows - 1)
    )

    def _generator() -> Any:
        # Open once: opening the file and parsing its header for each batch
        # would take most of the time.
        reader = cpp.TableReader(path, hdu)
        # The header may be that of a file which has been replaced since then.
        last = min(end_row, reader.num_rows) if num_rows != -1 else reader.num_rows
        for row in range(start_row, last + 1, batch_size):
            size = min(batch_size, last - row + 1)
            yield reader.read_rows_raw(columns or [], row, size, mmap)

    return _generator()


def _read_table_from_scan_batches(
    *,
    path: str,
    hdu: int,
    columns: Optional[list[str]],
    row_slice: Optional[slice | tuple[int, int]],
    batch_size: int,
    mmap: bool,
    decode_bytes: bool,
    encoding: str,
    strip: bool,
    include_fits_metadata: bool,
    apply_fits_nulls: bool,
    backend: str,
    header: Any = None,
) -> Any:
    pa = _require_pyarrow()

    # Straight to the scan body: re-entering the public scan() wrapper here
    # re-ran the path guards and the complex/header prelude on every fallback
    # (a second header read per call).
    batches = list(
        _scan_iter(
            path,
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
    )
    if not batches:
        return _empty_table_with_schema(
            pa, path, hdu, columns, decode_bytes, include_fits_metadata
        )
    return pa.Table.from_batches(batches)


def _read_table_unfiltered(
    *,
    path: str,
    hdu: int,
    columns: Optional[list[str]],
    row_slice: Optional[slice | tuple[int, int]],
    rows: Optional[list[int]],
    batch_size: int,
    mmap: bool,
    decode_bytes: bool,
    encoding: str,
    strip: bool,
    include_fits_metadata: bool,
    apply_fits_nulls: bool,
    backend: str,
    header: Any = None,
) -> Any:
    if backend in {"auto", "cpp"} or rows is not None:
        single = _read_cpp_table_chunk(
            path=path,
            hdu=hdu,
            columns=columns,
            row_slice=row_slice,
            rows=rows,
            where=None,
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


def _table_row_range(header: Any, row_slice: Any) -> Optional[tuple[int, int]]:
    """1-based inclusive ``(first, last)`` rows a row_slice covers, or None.

    None when the header gives no usable NAXIS2; ``last < first`` for an
    empty range.
    """
    if header is None:
        return None
    try:
        total = header.get("NAXIS2", 0)
        total = int(float(total)) if isinstance(total, str) else int(total)
    except (TypeError, ValueError):
        return None
    start_row, num_rows = _normalize_row_slice(row_slice)
    end_row = total if num_rows == -1 else min(total, start_row + num_rows - 1)
    return start_row, end_row


class _NativeScan(NamedTuple):
    """A scan of which the native reader evaluates the ``where=`` itself."""

    table: Any
    header: Any
    columns: list[str]
    filters: list[tuple[str, str, Any]]
    first: int  # row, from 1
    last: int


def _native_scan(
    path: str,
    hdu: int,
    columns: Optional[list[str]],
    row_slice: Optional[slice | tuple[int, int]],
    where: str,
    header: Any,
    *,
    apply_fits_nulls: bool,
) -> Optional[_NativeScan]:
    """What such a scan needs, or None when the evaluator has to do it.

    The table stays open for the whole scan, because somebody can replace the
    file at any time.
    """
    from ._read_where import (
        _native_read_failed,
        _native_where_filters,
        _native_where_output_columns,
    )
    from .cache import header_of

    def plan(header: Any) -> Any:
        rows = _table_row_range(header, row_slice)
        if rows is None or rows[1] < rows[0]:
            return None
        names = _native_where_output_columns(header, columns)
        if not names:
            return None
        filters = _native_where_filters(
            header, where, names, apply_fits_nulls=apply_fits_nulls
        )
        return None if filters is None else (names, filters, *rows)

    if header is None or plan(header) is None:
        return None
    import torchfits._C as cpp

    try:
        table = cpp.OpenTable(path, hdu)
        header, _version = header_of(table)
    except (RuntimeError, OSError, ValueError, TypeError) as exc:
        _native_read_failed(exc)
        return None
    found = plan(header)
    return None if found is None else _NativeScan(table, header, *found)


def _scan_where_iter(
    path: str,
    *,
    hdu: int,
    columns: Optional[list[str]],
    row_slice: Optional[slice | tuple[int, int]],
    where: str,
    batch_size: int,
    mmap: bool,
    decode_bytes: bool,
    encoding: str,
    strip: bool,
    include_fits_metadata: bool,
    apply_fits_nulls: bool,
    backend: str,
    header: Any,
) -> Iterator[Any]:
    """Filtered Arrow scan: native per-window filtering, else the evaluator.

    Each ``batch_size`` window of the scanned range is read once: the native
    predicate scan selects its rows and gathers only those (torch-free raw
    buffers, converted like an unfiltered scan). A request the native scan
    cannot serve -- or a native refusal mid-scan -- continues on the streaming
    Arrow evaluator from the first unserved row. Empty windows are skipped; a
    scan that matched nothing still yields one typed empty batch.
    """
    import torchfits

    from ._read_where import _native_read_failed

    hdr = header
    if hdr is None:
        try:
            hdr = torchfits.read_header(path, hdu)
        except ValueError:
            hdr = None

    native = None
    if backend in {"auto", "cpp"} and (mmap or backend == "cpp"):
        native = _native_scan(
            path,
            hdu,
            columns,
            row_slice,
            where,
            hdr,
            apply_fits_nulls=apply_fits_nulls,
        )
    if native is None:
        yield from _scan_where_evaluator(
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
            header=hdr,
        )
        return

    import torchfits._C as cpp

    convert = _raw_chunk_converter(
        path,
        hdu,
        columns,
        native.header,
        decode_bytes=decode_bytes,
        encoding=encoding,
        strip=strip,
        include_fits_metadata=include_fits_metadata,
        apply_fits_nulls=apply_fits_nulls,
    )
    row, end_row = native.first, native.last
    empty_batch = None
    yielded = False
    while row <= end_row:
        size = min(batch_size, end_row - row + 1)
        try:
            chunk = cpp.read_fits_table_filtered_raw(
                native.table, hdu, native.columns, native.filters, row, size
            )
        except (RuntimeError, OSError, ValueError, TypeError) as exc:
            _native_read_failed(exc)
            for batch in _scan_where_evaluator(
                path,
                hdu=hdu,
                columns=columns,
                row_slice=(row - 1, end_row),
                where=where,
                batch_size=batch_size,
                mmap=mmap,
                decode_bytes=decode_bytes,
                encoding=encoding,
                strip=strip,
                include_fits_metadata=include_fits_metadata,
                apply_fits_nulls=apply_fits_nulls,
                backend=backend,
                header=hdr,
            ):
                if batch.num_rows:
                    yielded = True
                    yield batch
                elif empty_batch is None:
                    empty_batch = batch
            break
        row += size
        batch = convert(chunk)
        if batch.num_rows:
            yielded = True
            yield batch
        elif empty_batch is None:
            empty_batch = batch
    if not yielded and empty_batch is not None:
        yield empty_batch


def _scan_where_evaluator(
    path: str,
    *,
    hdu: int,
    columns: Optional[list[str]],
    row_slice: Optional[slice | tuple[int, int]],
    where: str,
    batch_size: int,
    mmap: bool,
    decode_bytes: bool,
    encoding: str,
    strip: bool,
    include_fits_metadata: bool,
    apply_fits_nulls: bool,
    backend: str,
    header: Any,
) -> Iterator[Any]:
    """Stream unfiltered batches and filter each with the Arrow evaluator."""
    from ._read_where import _where_mask_for_table

    pa = _require_pyarrow()

    try:
        where_cols = where_columns_from_ast(parse_where_expression(where))
    except ValueError:
        where_cols = []

    # Predicate columns outside the projection are read too, then dropped
    # after filtering (mirrors read()'s column-union behavior).
    read_columns: Optional[list[str]] = columns
    drop_after: list[str] = []
    if columns is not None:
        seen = set(columns)
        merged = list(columns)
        for name in where_cols:
            if name not in seen:
                merged.append(name)
                drop_after.append(name)
                seen.add(name)
        read_columns = merged

    # Stream unfiltered batches and evaluate the predicate per batch so
    # peak memory stays bounded by batch_size rather than table size.
    # (The old path materialized the entire filtered result via read()
    # and then re-batched it — defeating the point of scan().)
    source = _scan_iter(
        path,
        hdu=hdu,
        columns=read_columns,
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

    yielded = False
    empty_batch = None
    for batch in source:
        tbl = pa.Table.from_batches([batch])
        mask = _where_mask_for_table(tbl, where)
        filtered = tbl.filter(mask)
        if drop_after:
            keep = [n for n in filtered.column_names if n not in set(drop_after)]
            filtered = filtered.select(keep)
        out_batches = filtered.to_batches(max_chunksize=batch_size)
        if out_batches:
            yielded = True
            yield from out_batches
        elif empty_batch is None and filtered.schema.names:
            # Remember the projected schema so a fully-filtered-out scan
            # still hands consumers a typed empty batch at the end.
            empty_batch = pa.RecordBatch.from_pylist([], schema=filtered.schema)
    if not yielded and empty_batch is not None:
        yield empty_batch


# Sentinel, not None: `scan(backend=None)` is a real (bad) call that
# `validate_table_backend` rejects, so "argument absent" cannot be spelled None.
_VALIDATE_SCAN_UNSET: Any = object()


def _validate_scan_request(
    *,
    row_slice: Any,
    batch_size: int,
    backend: Any = _VALIDATE_SCAN_UNSET,
    device: Any = _VALIDATE_SCAN_UNSET,
) -> None:
    """Validate scan parameters eagerly, at the public entry point.

    ``scan``/``scan_torch`` return generators, so anything checked only inside
    ``_scan_iter``/``_scan_torch_iter`` is deferred to the first ``next()`` --
    after the caller has already built a pipeline around the scan. Both carry
    the comment *"Eager guard: a generator body would defer this until first
    next()"* above the path handling, so the intent is explicit, but only
    ``path`` was hoisted: ``backend``, ``batch_size``, ``row_slice`` and
    ``device`` were all generator-local. ``table.read`` raises for the same
    arguments at call time, so the entry points disagreed about *when* a bad
    request was rejected.

    The checks are repeated in the generator bodies, which is deliberate: they
    also protect the internal recursive call from the ``where=`` branch, and
    they are pure and cheap.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    if backend is not _VALIDATE_SCAN_UNSET:
        validate_table_backend(backend)
    if device is not _VALIDATE_SCAN_UNSET:
        validate_device(device)
    _normalize_row_slice(row_slice)


def _scan_iter(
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
    header: Any = None,
) -> Iterator[Any]:
    if isinstance(hdu, str):
        hdu = _resolve_table_hdu_index_and_columns(path, hdu)[0]

    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    backend = validate_table_backend(backend)

    if where is not None:
        yield from _scan_where_iter(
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
            header=header,
        )
        return

    import torchfits

    pa = _require_pyarrow()
    start_row, num_rows = _normalize_row_slice(row_slice)
    if num_rows == 0:
        empty = _empty_table_with_schema(
            pa,
            path,
            hdu,
            columns,
            decode_bytes,
            include_fits_metadata,
        )
        if empty is not None and empty.schema.names:
            yield from empty.to_batches()
        return
    selected = set(columns) if columns else None

    # Read the header once and pass it to all helper functions to avoid
    # redundant read_header() calls. Decode failures degrade to a
    # metadata-free read; IO errors propagate.
    _hdr = header
    if _hdr is None:
        try:
            _hdr = torchfits.read_header(path, hdu)
        except ValueError:
            _hdr = None

    col_tforms = (
        _column_tforms_for_decode(path, hdu, selected, header=_hdr)
        if decode_bytes
        else None
    )
    unsigned_dtypes = _unsigned_column_dtypes(path, hdu, selected, header=_hdr)
    field_meta: dict[str, dict[str, str]] = {}
    table_meta: dict[str, str] = {}
    need_field_meta = include_fits_metadata or apply_fits_nulls
    if need_field_meta:
        try:
            field_meta, table_meta = _build_fits_metadata(
                path, hdu, selected, header=_hdr
            )
        except ValueError:
            field_meta, table_meta = {}, {}
    if columns:
        preferred_order = columns[:]
    elif field_meta:
        preferred_order = list(field_meta.keys())
    else:
        preferred_order = None

    chunk_iter = None
    if backend in {"auto", "cpp"}:
        chunk_iter = _iter_chunks_cpp_table(
            path, hdu, columns, start_row, num_rows, batch_size, mmap, header=_hdr
        )
    if chunk_iter is None or backend == "torch":
        # Lazy import: table_streaming → hdu at module import time is cyclic.
        from .._io_engine.table_streaming import stream_table as _engine_stream_table

        chunk_iter = _engine_stream_table(
            torchfits.read_header,
            path,
            hdu=hdu,
            columns=columns,
            start_row=start_row,
            num_rows=num_rows,
            chunk_rows=batch_size,
            mmap=mmap,
            header=_hdr,
        )

    for chunk in chunk_iter:
        yield _chunk_to_record_batch(
            chunk,
            decode_bytes,
            encoding,
            strip,
            field_meta=field_meta if include_fits_metadata else None,
            table_meta=table_meta if include_fits_metadata else None,
            preferred_order=preferred_order,
            null_meta=field_meta,
            apply_fits_nulls=apply_fits_nulls,
            column_tforms=col_tforms,
            unsigned_dtypes=unsigned_dtypes,
            ascii_table=_is_ascii_table(_hdr),
        )


def _raw_chunk_converter(
    path: str,
    hdu: int,
    columns: Optional[list[str]],
    header: Any,
    *,
    decode_bytes: bool,
    encoding: str,
    strip: bool,
    include_fits_metadata: bool,
    apply_fits_nulls: bool,
) -> Callable[[dict[str, Any]], Any]:
    """Chunk -> RecordBatch with the unfiltered raw read's conversion rules.

    The header-derived inputs (TFORMs for string decoding, TNULL / FITS field
    metadata, unsigned dtypes, column order) are resolved once, so a windowed
    scan converts each chunk exactly as :func:`_read_cpp_table_chunk` converts
    a whole read.
    """
    selected = set(columns) if columns else None
    col_tforms = (
        _column_tforms_for_decode(path, hdu, selected, header=header)
        if decode_bytes
        else None
    )
    field_meta: dict[str, dict[str, str]] = {}
    table_meta: dict[str, str] = {}
    if include_fits_metadata or apply_fits_nulls:
        try:
            field_meta, table_meta = _build_fits_metadata(
                path, hdu, selected, header=header
            )
        except ValueError:
            pass
    if columns:
        preferred_order: Optional[list[str]] = columns[:]
    elif field_meta:
        preferred_order = list(field_meta.keys())
    else:
        preferred_order = None
    unsigned_dtypes = _unsigned_column_dtypes(path, hdu, selected, header=header)

    def convert(chunk: dict[str, Any]) -> Any:
        return _chunk_to_record_batch(
            chunk,
            decode_bytes,
            encoding,
            strip,
            field_meta=field_meta if include_fits_metadata else None,
            table_meta=table_meta if include_fits_metadata else None,
            preferred_order=preferred_order,
            null_meta=field_meta,
            apply_fits_nulls=apply_fits_nulls,
            column_tforms=col_tforms,
            unsigned_dtypes=unsigned_dtypes,
            ascii_table=_is_ascii_table(header),
        )

    return convert


def _row_index_0(row: Any) -> int:
    """Convert one ``rows=`` entry to a 0-based index, rejecting negatives.

    ``int()`` truncates toward zero, so checking the *converted* value let a
    negative fractional index slip through: ``rows=[-0.5]`` became ``0``, which
    passed the non-negativity guard and silently read row 0. The guard has to
    test the un-converted value, or the same coercion that produces the index
    defeats the check that validates it.
    """
    index = int(row)
    try:
        negative = bool(row < 0)
    except TypeError:
        # A value int() accepted but that cannot be ordered against 0 (e.g.
        # the string "3"); the converted index is all we can validate.
        negative = False
    if index < 0 or negative:
        raise ValueError(f"rows must be non-negative (0-based), got {row!r}")
    return index


def _validate_row_selection(rows: Any, header: Any) -> None:
    """Reject invalid ``rows=`` indices with sequence semantics.

    A ``rows=`` selection has no full-table fallback, so out-of-range indices
    must fail loudly (``IndexError`` naming the row) instead of being silently
    dropped into a full-table read.
    """
    if header is None:
        return
    try:
        n_rows = int(header.get("NAXIS2", 0))
    except (TypeError, ValueError):
        return
    for row in rows:
        index = _row_index_0(row)
        if index >= n_rows:
            raise IndexError(f"row {index} out of range for a {n_rows}-row table")


def _read_cpp_table_chunk(
    path: str,
    hdu: int,
    columns: Optional[list[str]],
    row_slice: Optional[slice | tuple[int, int]],
    rows: Optional[list[int]],
    where: Optional[str],
    mmap: bool,
    decode_bytes: bool,
    encoding: str,
    strip: bool,
    include_fits_metadata: bool,
    apply_fits_nulls: bool,
    header: Any = None,
) -> Any:
    """Read a table chunk via C++ TableReader (torch tensors) and convert to Arrow."""
    import numpy as np
    import torchfits._C as cpp

    if rows is not None and row_slice is not None:
        raise ValueError("Only one of rows or row_slice may be provided")

    start_row, num_rows = _normalize_row_slice(row_slice)
    if num_rows == 0:
        pa = _require_pyarrow()
        return _empty_table_with_schema(
            pa, path, hdu, columns, decode_bytes, include_fits_metadata
        )

    # Read the header lazily and at most once, reusing it across every helper.
    # Deferring the read lets a read that fails or returns empty before any
    # header consumer runs skip the header I/O entirely — the common numeric
    # path (no decode/metadata/nulls) only touches the header via the
    # full-read capability check (P2-1). A caller-provided header seeds the
    # memo so one read() call performs one header read.
    import torchfits

    _hdr_memo: list[Any] = [header] if header is not None else []

    def _get_hdr() -> Any:
        if not _hdr_memo:
            try:
                _hdr_memo.append(torchfits.read_header(path, hdu))
            except ValueError:
                _hdr_memo.append(None)
        return _hdr_memo[0]

    if rows is not None:
        _validate_row_selection(rows, _get_hdr())

    if where is not None and rows is None:
        # backend="cpp": the fused native pushdown first (windowed, raw).
        from ._read_where import _try_native_where_read

        pushed = _try_native_where_read(
            pa=_require_pyarrow(),
            path=path,
            hdu=hdu,
            columns=columns,
            where=where,
            row_slice=row_slice,
            decode_bytes=decode_bytes,
            encoding=encoding,
            strip=strip,
            header=_get_hdr(),
            apply_fits_nulls=apply_fits_nulls,
            include_fits_metadata=include_fits_metadata,
        )
        if pushed is not None:
            return pushed

    if where is not None:
        where_rows = _resolve_rows_from_where_cpp(
            path=path,
            hdu=hdu,
            where=where,
            start_row=start_row,
            num_rows=num_rows,
            mmap=mmap,
            apply_fits_nulls=apply_fits_nulls,
            encoding=encoding,
            strip=strip,
        )
        if where_rows is None:
            return None
        if rows is not None:
            where_set = set(where_rows)
            rows = [int(r) for r in rows if int(r) in where_set]
        else:
            rows = where_rows
        start_row = 1
        num_rows = -1

    selected = set(columns) if columns else None

    col_tforms = (
        _column_tforms_for_decode(path, hdu, selected, header=_get_hdr())
        if decode_bytes
        else None
    )
    field_meta: dict[str, dict[str, str]] = {}
    table_meta: dict[str, str] = {}
    need_field_meta = include_fits_metadata or apply_fits_nulls
    if need_field_meta:
        try:
            field_meta, table_meta = _build_fits_metadata(
                path, hdu, selected, header=_get_hdr()
            )
        except ValueError:
            pass
    if columns:
        preferred_order = columns[:]
    elif field_meta:
        preferred_order = list(field_meta.keys())
    else:
        preferred_order = None

    # One chunk holds whole columns straight from the C++ engine, so the value
    # type is the union of what the native and numpy paths return; each
    # strategy returns None when the next one should be tried.
    chunk: dict[str, Any] | None = None
    if rows is not None:
        # Convert through _row_index_0 so the non-negativity guard sees the
        # un-truncated value; np.asarray(..., dtype=int64) would truncate a
        # negative fraction to 0 and let it through. This branch also runs
        # when the header read failed and _validate_row_selection was skipped,
        # so the two checks must agree.
        rows_arr = np.asarray([_row_index_0(r) for r in rows], dtype=np.int64)
        if rows_arr.size == 0:
            pa = _require_pyarrow()
            return _empty_table_with_schema(
                pa, path, hdu, columns, decode_bytes, include_fits_metadata
            )

        # A rows= selection has no fallback that could honor it: the scan
        # fallback would silently return the full table, so ranged
        # read failures propagate untouched.
        chunk = read_selected_rows(cpp, path, hdu, columns, rows_arr, _get_hdr())

    else:
        chunk = read_row_window(cpp, path, hdu, columns, start_row, num_rows, mmap=mmap)
    if chunk is None:
        return None

    pa = _require_pyarrow()
    if not chunk:
        return _empty_table_with_schema(
            pa, path, hdu, columns, decode_bytes, include_fits_metadata
        )

    unsigned_dtypes = _unsigned_column_dtypes(path, hdu, selected, header=_get_hdr())
    batch = _chunk_to_record_batch(
        chunk,
        decode_bytes,
        encoding,
        strip,
        field_meta=field_meta if include_fits_metadata else None,
        table_meta=table_meta if include_fits_metadata else None,
        preferred_order=preferred_order,
        null_meta=field_meta,
        apply_fits_nulls=apply_fits_nulls,
        column_tforms=col_tforms,
        unsigned_dtypes=unsigned_dtypes,
        ascii_table=_is_ascii_table(_get_hdr()),
    )
    return pa.Table.from_batches([batch])


def _scan_torch_iter(
    path: str,
    hdu: int = 1,
    columns: Optional[list[str]] = None,
    row_slice: Optional[slice | tuple[int, int]] = None,
    batch_size: int = 65536,
    mmap: bool = True,
    device: str = "cpu",
    non_blocking: bool = True,
    pin_memory: bool = False,
    header: Any = None,
    where: Optional[str] = None,
) -> Iterator[dict[str, Any]]:
    import torchfits

    from .._io_engine.device import move_table_columns

    def _move(chunk: dict[str, Any]) -> dict[str, Any]:
        return move_table_columns(
            chunk, device, non_blocking=non_blocking, pin_memory=pin_memory
        )

    if where is not None:
        for chunk in _scan_torch_where_chunks(
            path,
            hdu=hdu,
            columns=columns,
            row_slice=row_slice,
            where=where,
            batch_size=batch_size,
            mmap=mmap,
            header=header,
        ):
            yield _move(chunk)
        return

    start_row, num_rows = _normalize_row_slice(row_slice)

    # Lazy import: table_streaming → hdu at module import time is cyclic.
    from .._io_engine.table_streaming import stream_table as _engine_stream_table

    for chunk in _engine_stream_table(
        torchfits.read_header,
        path,
        hdu=hdu,
        columns=columns,
        start_row=start_row,
        num_rows=num_rows,
        chunk_rows=batch_size,
        mmap=mmap,
        header=header,
    ):
        yield _move(chunk)


def _chunk_num_rows(chunk: dict[str, Any]) -> int:
    for value in chunk.values():
        shape = getattr(value, "shape", None)
        if shape is not None and len(shape) > 0:
            return int(shape[0])
        if isinstance(value, list):
            return len(value)
    return 0


def _scan_torch_where_chunks(
    path: str,
    *,
    hdu: int,
    columns: Optional[list[str]],
    row_slice: Optional[slice | tuple[int, int]],
    where: str,
    batch_size: int,
    mmap: bool,
    header: Any,
) -> Iterator[dict[str, Any]]:
    """``scan_torch(where=...)``: each window read once, filtered, on the CPU.

    Rows keep exactly the representation an unfiltered ``scan_torch`` gives
    them; ``where`` selects rows with the ``table.read`` dialect and defaults
    (TNULL never matches, character columns decoded as strict ASCII). The
    native predicate scan serves what it can (``mmap=True``, a conjunction of
    numeric comparisons, columns it gathers as raw cells); otherwise each
    unfiltered window, predicate columns included, is filtered by the Arrow
    evaluator. Windows with no selected row are skipped.
    """
    import torchfits

    from .._io_engine.table_api import _squeeze_scalar_columns
    from ._read_where import _native_read_failed

    hdr = header
    if hdr is None:
        try:
            hdr = torchfits.read_header(path, hdu)
        except ValueError:
            hdr = None
    native = None
    if mmap:
        native = _native_scan(
            path, hdu, columns, row_slice, where, hdr, apply_fits_nulls=True
        )
    if native is None:
        yield from _scan_torch_where_evaluator(
            path,
            hdu=hdu,
            columns=columns,
            row_slice=row_slice,
            where=where,
            batch_size=batch_size,
            mmap=mmap,
            header=hdr,
        )
        return

    import torchfits._C as cpp

    row, end_row = native.first, native.last
    while row <= end_row:
        size = min(batch_size, end_row - row + 1)
        try:
            chunk = cpp.read_fits_table_filtered(
                native.table, hdu, native.columns, native.filters, row, size
            )
        except (RuntimeError, OSError, ValueError, TypeError) as exc:
            _native_read_failed(exc)
            yield from _scan_torch_where_evaluator(
                path,
                hdu=hdu,
                columns=columns,
                row_slice=(row - 1, end_row),
                where=where,
                batch_size=batch_size,
                mmap=mmap,
                header=hdr,
            )
            return
        row += size
        chunk = _squeeze_scalar_columns(dict(chunk))
        if _chunk_num_rows(chunk):
            yield chunk


def _scan_torch_where_evaluator(
    path: str,
    *,
    hdu: int,
    columns: Optional[list[str]],
    row_slice: Optional[slice | tuple[int, int]],
    where: str,
    batch_size: int,
    mmap: bool,
    header: Any,
) -> Iterator[dict[str, Any]]:
    """Filter each unfiltered ``scan_torch`` window with the Arrow evaluator.

    The window is read once with the predicate columns added to the
    projection; those columns are converted to Arrow the way ``table.read``
    converts them, masked, and dropped again if the caller did not ask for
    them.
    """
    import numpy as np
    import torch

    from .._string_decode import DecodeSpec
    from ._read_where import _where_mask_for_table

    pa = _require_pyarrow()
    ast = parse_where_expression(where)
    pred_cols = where_columns_from_ast(ast)
    read_cols: Optional[list[str]] = None
    drop: set[str] = set()
    if columns:
        read_cols = list(dict.fromkeys(list(columns) + pred_cols))
        drop = {name for name in pred_cols if name not in columns}
    pred_set = set(pred_cols)
    col_tforms = _column_tforms_for_decode(path, hdu, pred_set, header=header)
    try:
        field_meta, _table_meta = _build_fits_metadata(
            path, hdu, pred_set, header=header
        )
    except ValueError:
        field_meta = {}
    unsigned_dtypes = _unsigned_column_dtypes(path, hdu, pred_set, header=header)
    encoding = DecodeSpec("ascii", "strict")

    for chunk in _scan_torch_iter(
        path,
        hdu=hdu,
        columns=read_cols,
        row_slice=row_slice,
        batch_size=batch_size,
        mmap=mmap,
        header=header,
    ):
        batch = _chunk_to_record_batch(
            {name: chunk[name] for name in pred_cols if name in chunk},
            True,
            encoding,
            True,
            null_meta=field_meta,
            apply_fits_nulls=True,
            column_tforms=col_tforms,
            unsigned_dtypes=unsigned_dtypes,
            ascii_table=_is_ascii_table(header),
        )
        # A pyarrow BooleanArray (the annotation says ndarray).
        mask: Any = _where_mask_for_table(
            pa.Table.from_batches([batch]), where, parsed_ast=ast
        )
        keep = np.flatnonzero(np.asarray(mask.to_numpy(zero_copy_only=False)))
        if keep.size == 0:
            continue
        index = torch.from_numpy(keep)
        picked = keep.tolist()
        out: dict[str, Any] = {}
        for name, value in chunk.items():
            if name in drop:
                continue
            if isinstance(value, torch.Tensor):
                # Advanced indexing, not index_select: torch < 2.14 has no
                # index_select kernel for uint16/uint32/uint64 columns.
                out[name] = value[index]
            elif isinstance(value, list):
                out[name] = [value[i] for i in picked]
            else:
                out[name] = value
        yield out


def _resolve_rows_from_where_cpp(
    path: str,
    hdu: int,
    where: str,
    start_row: int,
    num_rows: int,
    mmap: bool,
    apply_fits_nulls: bool,
    encoding: str = "utf-8",
    strip: bool = True,
) -> Optional[list[int]]:
    """Resolve WHERE predicate to a sorted list of 0-based row indices via C++ chunk read.

    String predicates see the values the caller reads (same ``encoding`` and
    ``strip``), as on every other backend.
    """
    where_ast = parse_where_expression(where)
    where_columns = where_columns_from_ast(where_ast)
    predicate_table = _read_cpp_table_chunk(
        path=path,
        hdu=hdu,
        columns=where_columns,
        row_slice=_row_slice_from_start_num(start_row, num_rows),
        rows=None,
        where=None,
        mmap=mmap,
        decode_bytes=True,
        encoding=encoding,
        strip=strip,
        include_fits_metadata=False,
        apply_fits_nulls=apply_fits_nulls,
    )
    if predicate_table is None:
        return None
    if predicate_table.num_rows == 0:
        return []

    # Lazy import: _where_mask_for_table lives in _read_where, which imports
    # _read_table_unfiltered from this module lazily.
    from ._read_where import _where_mask_for_table

    import pyarrow.compute as _pc

    pc: Any = _pc

    mask = _where_mask_for_table(predicate_table, where, parsed_ast=where_ast)
    if len(mask) == 0 or pc.sum(mask).as_py() == 0:
        return []

    base_row0 = start_row - 1
    selected = pc.indices_nonzero(mask).to_numpy()
    if selected.size == 0:
        return []
    return (selected + base_row0).tolist()  # type: ignore[no-any-return]
