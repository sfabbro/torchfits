"""Reads of tables: as tensors, for Arrow, whole or in batches."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import partial
from typing import TYPE_CHECKING, Any, Optional, TypeVar

from .._io_engine.device import validate_device
from .._errors import FileChangedError
from .._io_engine.one_version import Watch, until_same
from .._io_engine.paths import coerce_fits_path, guard_fits_path, is_remote_read_url
from .._io_engine.which_hdu import which_hdu
from .._numpy import np

if TYPE_CHECKING:
    from .time_columns import TimeColumnsSpec
    from .._io_engine.remote_partial import RemoteScan
from .._string_decode import DecodeSpec
from .._table.utils import Columns, _require_pyarrow, column_list
from .._table_engine import validate_table_backend

from .rows import OpenTable, Scan, Text, open_table, row_window, window_in
from .._worker_threads import share_cpus_in_worker

_T = TypeVar("_T")


def _localize_remote_table(
    path: Any,
    hdu: Any,
    *,
    columns: Columns | None = None,
    row_slice: Optional[slice | tuple[int, int]] = None,
    rows: Optional[list[int]] = None,
    where: Optional[str] = None,
    start_row: int = 1,
    num_rows: int = -1,
) -> tuple[Any, Any]:
    """``(path, hdu)`` for the read of a table on a server.

    That is its sparse local copy, which has the headers and the requested rows of
    the columns that are read (also those in ``where=``) with their cells in the heap,
    and the number of the HDU. It raises ``TooLarge`` if they should come in parts.
    """
    path, hdu = which_hdu(path, hdu, usual=1)
    from .._io_engine.remote_partial import (
        localize_table,
        reads_parts,
        row_ranges_for,
        whole_file,
    )

    if not reads_parts(path):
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
        path,
        hdu,
        columns=columns or None,
        row_ranges=ranges,
        where=where,
        can_be_in_parts=rows is None,
    )
    return (whole_file(path), hdu) if found is None else found


def _of_local_table(
    read: Callable[[Any, Any], _T],
    in_parts: Callable[[int], _T],
    path: Any,
    hdu: Any,
    **wanted: Any,
) -> _T:
    """``read(path, hdu)``, for a table on a server with the local copy and the number
    from :func:`_localize_remote_table`.

    If that would take much of the disk, it is ``in_parts(rows)`` instead, which reads
    about so many rows at a time.
    """
    if not is_remote_read_url(path):
        return read(*which_hdu(path, hdu, usual=1))
    from .._io_engine.range_fetch import RangeSourceChanged
    from .._io_engine.remote_partial import TooLarge, read_fetched

    try:
        return read_fetched(lambda: _localize_remote_table(path, hdu, **wanted), read)
    except TooLarge as large:
        rows = large.rows
    try:
        return in_parts(rows)
    except RangeSourceChanged:
        return in_parts(rows)


def _begin_scan(
    path: Any,
    hdu: Any,
    prepare: Callable[[OpenTable], Callable[[int, int], Any]],
    **wanted: Any,
) -> tuple[Scan, RemoteScan | None]:
    """The scan of a table, and for one on a server what fetches its rows."""
    if not is_remote_read_url(path):
        return Scan(*which_hdu(path, hdu, usual=1), prepare), None
    from .._io_engine.remote_partial import read_fetched

    def fetch() -> tuple[str, tuple[Any, RemoteScan | None]]:
        local, index, remote = _localize_remote_scan(path, hdu, **wanted)
        return local, (index, remote)

    scan, remote = read_fetched(
        fetch, lambda local, found: (Scan(local, found[0], prepare), found[1])
    )
    if remote is not None:
        remote.again = lambda: _begin_scan(path, hdu, prepare, **wanted)
    return scan, remote


def _localize_remote_scan(
    path: Any,
    hdu: Any,
    *,
    columns: Optional[list[str]],
    row_slice: Any,
    where: Optional[str],
    batch_size: int,
    readers: int = 1,
) -> tuple[str, Any, RemoteScan | None]:
    """``(path, hdu, windows)`` for a scan of a table on a server.

    It fetches its rows one window at a time, the next window in the background,
    instead of all of them before the first batch: ``windows`` is a
    :class:`remote_partial.RemoteScan` whose ``iterate`` drives the scan. It is None if
    the whole file had to be fetched.
    """
    path, hdu = which_hdu(path, hdu, usual=1)
    from .._io_engine.remote_partial import remote_scan

    found = remote_scan(
        path,
        hdu,
        columns=columns or None,
        row_slice=row_slice,
        batch_size=batch_size,
        where=where,
        readers=readers,
    )
    if found is None:
        from .._io_engine.remote_partial import whole_file

        return whole_file(path), hdu, None
    return found.path, found.index, found


def _cell_shapes(
    table: OpenTable, columns: Optional[list[str]]
) -> dict[str, tuple[int, ...]]:
    """TDIM cell shapes of the projected columns (``shape_cells=True``)."""
    from ._cell_shape import header_cell_shapes

    return header_cell_shapes(table.header(), set(columns) if columns else None)


def _time_spec(spec: Any) -> Any:
    """The ``time_columns=`` spec read once (``None``: no conversion)."""
    from .time_columns import resolved_spec

    return resolved_spec(spec)


class _Batches:
    """The rows of a table that is open, as the readers for Arrow give them."""

    def __init__(
        self,
        table: OpenTable,
        columns: Optional[list[str]],
        where: Optional[str],
        text: Text,
        nulls: bool,
        *,
        has_metadata: bool = False,
        shape_cells: bool = False,
        time_columns: Any = None,
    ) -> None:
        self.table = table
        self.columns = columns
        self.where = where
        self.text = text
        self.nulls = nulls
        needs_header = has_metadata or time_columns is not None
        self.header = table.header() if needs_header else None
        self.has_metadata = has_metadata
        self.time_columns = time_columns
        self.shapes = _cell_shapes(table, columns) if shape_cells else {}

    def get(self, start: int = 0, stop: Optional[int] = None, rows: Any = None) -> Any:
        """A ``RecordBatch``. One without rows has the types of all others."""
        text = self.text
        if self.shapes:
            # A cell with several strings is cut before they lose the blanks and
            # zeros at their ends.
            text = text._replace(decodes=False)
        batch = self.table.arrow(
            self.columns,
            start,
            stop,
            rows=rows,
            where=self.where,
            text=text,
            nulls=self.nulls,
            header=self.header if self.has_metadata else None,
        )
        if self.shapes:
            from ._cell_shape import shape_batch

            batch = shape_batch(_require_pyarrow(), batch, self.shapes, self.text)
        if self.time_columns is not None and self.header is not None:
            from .time_columns import convert_time_columns

            batch = convert_time_columns(batch, self.header, self.time_columns)
        return batch


def scan(
    path: str,
    hdu: int | str | tuple[str, int] = 1,
    columns: Columns | None = None,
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
    """The rows of a table as ``pyarrow.RecordBatch`` objects of ``batch_size`` rows.

    The arguments are those of :func:`read`. A wrong one raises here, and not
    when the first batch is asked for.
    """
    _batches, batches = _scan(
        path,
        hdu,
        columns,
        row_slice,
        where,
        batch_size,
        Text(decode_bytes, DecodeSpec(encoding, decode_errors), strip),
        apply_fits_nulls,
        backend,
        has_metadata=include_fits_metadata,
        shape_cells=shape_cells,
        time_columns=time_columns,
    )
    return batches


def _scan(
    path: Any,
    hdu: Any,
    columns: Columns | None,
    row_slice: Any,
    where: Optional[str],
    batch_size: int,
    text: Text,
    nulls: bool,
    backend: str,
    *,
    time_columns: Any,
    **options: Any,
) -> tuple[Any, Iterator[Any]]:
    """A batch without rows, and the batches."""
    share_cpus_in_worker()
    _require_pyarrow()
    columns = column_list(columns)
    path = coerce_fits_path(path)
    guard_fits_path(path)
    options["time_columns"] = _time_spec(time_columns)
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    validate_table_backend(backend)
    row_window(row_slice)  # says what is wrong
    empty: Any = None

    def prepare(table: OpenTable) -> Callable[[int, int], Any]:
        nonlocal empty
        batches = _Batches(table, columns, where, text, nulls, **options)
        empty = batches.get(0, 0)
        if where is None:
            return batches.get

        def get(first: int, last: int) -> Any:
            batch = batches.get(first, last)
            return batch if batch.num_rows else None

        return get

    scan, remote = _begin_scan(
        path,
        hdu,
        prepare,
        columns=columns,
        row_slice=row_slice,
        where=where,
        batch_size=batch_size,
    )

    batches = _parts_of(scan, remote, row_slice, batch_size)
    return empty, batches if where is None else _or_empty(batches, empty)


def _parts_of(
    scan: Scan, remote: RemoteScan | None, row_slice: Any, batch_size: int
) -> Iterator[Any]:
    """The parts of a scan, which :func:`_begin_scan` has begun. It begins once more if
    the file changes on its server before somebody has a part."""
    if remote is None:
        yield from scan.parts(window_in(row_slice), batch_size)
        return
    from .._io_engine.range_fetch import RangeSourceChanged

    parts = _remote_parts(scan, remote, row_slice, batch_size)
    try:
        first = next(parts, None)
    except RangeSourceChanged:
        scan, again = remote.again()
        if again is None:
            parts = scan.parts(window_in(row_slice), batch_size)
        else:
            parts = _remote_parts(scan, again, row_slice, batch_size)
    else:
        if first is not None:
            yield first
        del first
    yield from parts


def _remote_parts(
    scan: Scan, remote: RemoteScan, row_slice: Any, batch_size: int
) -> Iterator[Any]:
    def run(rows: Any) -> Iterator[tuple[Any, int]]:
        return scan.numbered(window_in(rows), batch_size)

    return remote.iterate(run, row_slice, scan.follow)


def _or_empty(batches: Iterator[Any], empty: Any) -> Iterator[Any]:
    """These batches, or if there is none, the one without rows."""
    found = False
    for batch in batches:
        found = True
        yield batch
    if not found:
        yield empty


def read(
    path: str,
    hdu: int | str | tuple[str, int] = 1,
    columns: Columns | None = None,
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
    """The rows of a table as a ``pyarrow.Table``.

    ``row_slice`` is a window and ``rows`` has the numbers of any rows, counted
    from 0; ``where`` keeps those of them that pass a test. ``batch_size``,
    ``mmap`` and ``backend`` have no effect on a read: they are checked, and kept
    for programs that were written for earlier versions.
    """
    share_cpus_in_worker()
    pa = _require_pyarrow()
    columns = column_list(columns)
    path = coerce_fits_path(path)
    guard_fits_path(path)
    time_columns = _time_spec(time_columns)
    validate_table_backend(backend)
    if rows is not None and row_slice is not None:
        raise ValueError("Only one of rows or row_slice may be provided")
    text = Text(decode_bytes, DecodeSpec(encoding, decode_errors), strip)
    start, stop = row_window(row_slice)

    def read_rows(path: str, hdu: Any) -> Any:
        table = open_table(path, hdu)
        with Watch(path, table.version):
            batches = _Batches(
                table,
                columns,
                where,
                text,
                apply_fits_nulls,
                has_metadata=include_fits_metadata,
                shape_cells=shape_cells,
                time_columns=time_columns,
            )
            return batches.get(start, stop, rows)

    def in_parts(rows: int) -> Any:
        empty, batches = _scan(
            path,
            hdu,
            columns,
            row_slice,
            where,
            rows,
            text,
            apply_fits_nulls,
            backend,
            has_metadata=include_fits_metadata,
            shape_cells=shape_cells,
            time_columns=time_columns,
        )
        return _joined_batches(pa, batches, empty)

    return _of_local_table(
        lambda path, hdu: pa.Table.from_batches(
            [until_same(path, partial(read_rows, path, hdu))]
        ),
        in_parts,
        path,
        hdu,
        columns=columns,
        row_slice=row_slice,
        rows=rows,
        where=where,
    )


def _joined_batches(pa: Any, batches: Iterator[Any], empty: Any) -> Any:
    """A ``pyarrow.Table`` with the rows of all batches, each column in one piece."""
    table = pa.Table.from_batches(list(batches) or [empty])
    schema, columns = table.schema, table.columns
    del table
    for number, column in enumerate(columns):
        # One after the other, so that only one of them is there twice.
        one = pa.table([column], names=["column"]).combine_chunks()
        columns[number] = one.column(0)
        del column, one
    return pa.Table.from_arrays(columns, schema=schema)


def read_torch(
    path: str,
    hdu: int | str | tuple[str, int] = 1,
    columns: Columns | None = None,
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

    ``hdu`` is an index or EXTNAME (not ``None`` / ``"auto"``). ``where`` keeps
    the rows of the window that pass a test, as in :func:`read`. A missing
    number (TNULL) passes none but ``IS NULL``.

    TNULL is *not* applied to the returned values: a torch integer tensor has no
    null, so the sentinel comes back verbatim (astropy's ``getdata`` behaves the
    same way). Use :func:`torchfits.table.read` when TNULL must read as null.

    ``shape_cells=True`` reads a column with a multi-axis ``TDIMn`` as a
    tensor of shape ``(nrows, *cell)``: ``TDIM = '(a,b)'`` gives
    ``(nrows, b, a)``.

    ``mmap``, ``cache_capacity`` and ``fast_header`` have no effect, and are kept
    for programs that were written for earlier versions.
    """
    share_cpus_in_worker()
    if not (isinstance(mmap, bool) or str(mmap).strip().lower() == "auto"):
        raise ValueError("mmap must be bool or 'auto'")
    if row_slice is not None:
        if start_row != 1 or num_rows != -1:
            raise ValueError(
                "read_torch() takes row_slice= or start_row=/num_rows=, not both"
            )
        start, stop = row_window(row_slice)
    else:
        start, stop = _window_of(start_row, num_rows)
    columns = column_list(columns)
    path = coerce_fits_path(path)
    guard_fits_path(path)
    window = (start, stop) if stop is not None else slice(start, None)

    def read_data(path: str, hdu: Any) -> Any:
        if shape_cells or return_header:
            return until_same(path, partial(read_both, path, hdu))
        table = open_table(path, hdu)
        return table.tensors(columns, start, stop, where=where, device=device)

    def read_both(path: str, hdu: Any) -> Any:
        table = open_table(path, hdu)
        with Watch(path, table.version):
            data = table.tensors(columns, start, stop, where=where, device=device)
            if shape_cells:
                from ._cell_shape import shape_torch_columns

                data = shape_torch_columns(data, _cell_shapes(table, columns))
            if not return_header:
                return data
            return data, table.header()

    def in_parts(rows: int) -> Any:
        header = None
        reader = tensor_reader(
            columns, where=where, shape_cells=shape_cells, device=device
        )

        def prepare(table: OpenTable) -> Any:
            nonlocal header
            header = table.header() if return_header else None
            return reader(table)

        wanted = {"columns": columns, "row_slice": window, "where": where}
        scan, remote = _begin_scan(path, hdu, prepare, batch_size=rows, **wanted)
        data = _joined_tensors(list(_parts_of(scan, remote, window, rows)))
        if data is None:
            data = read_torch(path, hdu, columns, 1, 0, device, shape_cells=shape_cells)
        return (data, header) if return_header else data

    return _of_local_table(
        read_data, in_parts, path, hdu, columns=columns, row_slice=window, where=where
    )


def _joined_tensors(parts: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The rows of all parts together, or None without a part."""
    if len(parts) < 2:
        return parts[0] if parts else None
    joined: dict[str, Any] = {}
    for name in list(parts[0]):
        # One column after the other, so that only one of them is there twice.
        values = [part.pop(name) for part in parts]
        if isinstance(values[0], list):
            joined[name] = [cell for cells in values for cell in cells]
        elif hasattr(values[0], "detach"):
            import torch

            joined[name] = torch.cat(values)
        else:
            joined[name] = np.concatenate(values)
    return joined


def _window_of(start_row: int, num_rows: int) -> tuple[int, Optional[int]]:
    """The rows that ``start_row`` (from 1) and ``num_rows`` mean, counted from 0."""
    if int(start_row) < 1:
        raise ValueError("start_row must be >= 1 (FITS uses 1-based indexing)")
    if int(num_rows) < -1:
        raise ValueError("num_rows must be >= 0, or -1 for all rows")
    start = int(start_row) - 1
    return start, None if num_rows == -1 else start + int(num_rows)


def scan_torch(
    path: str,
    hdu: int | str | tuple[str, int] = 1,
    columns: Columns | None = None,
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
    """The rows of a table in batches, each as :func:`read_torch` gives it.

    ``where`` keeps the rows that pass a test. A batch without any is left out. A
    wrong argument raises here, and not when the first batch is asked for.
    """
    share_cpus_in_worker()
    columns = column_list(columns)
    path = coerce_fits_path(path)
    guard_fits_path(path)
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    device = validate_device(device)
    row_window(row_slice)  # says what is wrong
    prepare = tensor_reader(
        columns,
        where=where,
        shape_cells=shape_cells,
        device=device,
        non_blocking=non_blocking,
        pin_memory=pin_memory,
    )
    scan, remote = _begin_scan(
        path,
        hdu,
        prepare,
        columns=columns,
        row_slice=row_slice,
        where=where,
        batch_size=batch_size,
    )

    return _parts_of(scan, remote, row_slice, batch_size)


def tensor_reader(
    columns: Columns | None,
    *,
    where: Optional[str] = None,
    shape_cells: bool = False,
    **options: Any,
) -> Callable[[OpenTable], Callable[[int, int], dict[str, Any] | None]]:
    """What a :class:`Scan` needs to give rows as :func:`read_torch` does, without the
    parts in which no row passes the test."""

    names = column_list(columns)

    def prepare(table: OpenTable) -> Callable[[int, int], dict[str, Any] | None]:
        from ._cell_shape import shape_torch_columns

        table.tensors(names, 0, 0, where=where)  # says what is wrong
        shapes = _cell_shapes(table, names) if shape_cells else {}

        def read(first: int, last: int) -> dict[str, Any] | None:
            batch = table.tensors(names, first, last, where=where, **options)
            if where is not None and not any(len(value) for value in batch.values()):
                return None
            shaped: dict[str, Any] = shape_torch_columns(batch, shapes)
            return shaped

        return read

    return prepare


def reader(
    path: str,
    hdu: int | str | tuple[str, int] = 1,
    columns: Columns | None = None,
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
    """The batches of :func:`scan` as a ``pyarrow.RecordBatchReader``."""
    pa = _require_pyarrow()
    empty, batches = _scan(
        path,
        hdu,
        columns,
        row_slice,
        where,
        batch_size,
        Text(decode_bytes, DecodeSpec(encoding, decode_errors), strip),
        apply_fits_nulls,
        backend,
        has_metadata=include_fits_metadata,
        shape_cells=shape_cells,
        time_columns=time_columns,
    )

    def of_schema() -> Iterator[Any]:
        for batch in batches:
            # The scan has begun again, and the reader has the schema already.
            if not batch.schema.equals(empty.schema, check_metadata=True):
                raise FileChangedError.for_path(
                    path, "the table has changed since this reader was made"
                )
            yield batch

    return pa.RecordBatchReader.from_batches(empty.schema, of_schema())


def schema(
    path: str,
    hdu: int | str | tuple[str, int] = 1,
    columns: Columns | None = None,
    where: Optional[str] = None,
    decode_bytes: bool = True,
    encoding: str = "ascii",
    strip: bool = True,
    include_fits_metadata: bool = False,
    apply_fits_nulls: bool = False,
    backend: str = "auto",
    *,
    decode_errors: str = "strict",
    shape_cells: bool = False,
    time_columns: TimeColumnsSpec = None,
) -> Any:
    """The names and types of the columns that :func:`read` gives, from the header."""
    empty, _batches = _scan(
        path,
        hdu,
        columns,
        (0, 0),
        where,
        1,
        Text(decode_bytes, DecodeSpec(encoding, decode_errors), strip),
        apply_fits_nulls,
        backend,
        has_metadata=include_fits_metadata,
        shape_cells=shape_cells,
        time_columns=time_columns,
    )
    return empty.schema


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


def _with_time_columns(columns: list[str], spec: Any) -> list[str]:
    """*columns* plus the column names a resolved ``time_columns`` spec
    (see :func:`_time_spec`) gives."""
    if spec is None or spec is True:
        return columns
    named = [spec] if isinstance(spec, str) else spec
    extra = [name for name in named if isinstance(name, str) and name not in columns]
    return [*columns, *extra] if extra else columns


def scanner(
    data: str | Any,
    *,
    columns: Columns | None = None,
    where: Optional[str] = None,
    filter: Any = None,
    batch_size: int = 65536,
    use_threads: bool = True,
    **kwargs: Any,
) -> Any:
    """A ``pyarrow.dataset.Scanner`` over a FITS table, a dataset or a table.

    For a path, :func:`reader` streams the table (``where=`` and ``**kwargs``
    go to it) and the scanner applies ``columns=`` and the Arrow ``filter=``
    expression to each batch. A list of column names without ``filter=`` is
    read alone, as by :func:`scan`, with any column ``time_columns=`` names;
    with ``filter=``, which may test other columns, every column is read.
    """
    share_cpus_in_worker()
    try:
        import pyarrow.dataset as ds
    except ImportError as exc:
        raise ImportError("pyarrow.dataset is required for scanner") from exc

    if where is not None:
        kwargs = dict(kwargs)
        kwargs["where"] = where
    if isinstance(columns, str):  # and not a dict of expressions
        columns = [columns]

    if isinstance(data, str):
        if "time_columns" in kwargs:
            # Read once: the projection below and the reader both use it.
            kwargs = {**kwargs, "time_columns": _time_spec(kwargs["time_columns"])}
        if (
            filter is None
            and isinstance(columns, list)
            and all(isinstance(c, str) for c in columns)
            and "columns" not in kwargs
        ):
            # Read only the projection: a column it leaves out (a complex
            # one the Arrow readers refuse, a wide one) is never read. The
            # named time_columns are read as well: the reader converts them,
            # and the scanner's own projection then drops those not asked for.
            kwargs = {
                **kwargs,
                "columns": _with_time_columns(columns, kwargs.get("time_columns")),
            }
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
