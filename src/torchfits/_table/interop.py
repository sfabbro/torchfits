"""Table interop: Arrow-native conversion to pandas, polars, DuckDB, parquet."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from itertools import chain
from typing import Any, Optional

from torchfits import _native

# -- helpers shared with table.py ------------------------------------------------

from .._io_engine.one_version import of_one_version  # noqa: E402
from .._io_engine.paths import at_home, has_url_scheme  # noqa: E402
from .._table.utils import _require_pyarrow, _TABLE_IO_KEYS  # noqa: E402
from .._table.read import read, scan, reader  # noqa: E402
from .._numpy import in_one_piece, np


# -- internal helpers (only used by the functions below) -------------------------


def _split_io_kwargs(kwargs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    io_kwargs = {k: v for k, v in kwargs.items() if k in _TABLE_IO_KEYS}
    other_kwargs = {k: v for k, v in kwargs.items() if k not in _TABLE_IO_KEYS}
    return io_kwargs, other_kwargs


def _as_input_path(data: Any) -> Optional[str]:
    """Return *data* as a filesystem path string, or None for in-memory inputs."""
    if isinstance(data, os.PathLike):
        data = os.fsdecode(data)
    return at_home(data) if isinstance(data, str) else None


def _reject_detached_kwargs(fn: str, kwargs: dict[str, Any]) -> None:
    """Raise when I/O keyword arguments have no file path to act on.

    In-memory inputs (Arrow tables, batches, tensors) cannot honor ``hdu`` /
    ``columns`` / ``where`` / ... ; silently ignoring them would be a no-op.
    """
    if kwargs:
        raise TypeError(
            f"{fn}() got keyword arguments that require a file path: "
            f"{', '.join(sorted(kwargs))}"
        )


class _NoOutput(Exception):
    """Internal: the writer produced no file, so there is nothing to publish."""


@contextlib.contextmanager
def _atomic_output(dest: Any) -> Iterator[Any]:
    """Yield where a whole-file writer should write ``dest``.

    A local path gets a sibling temp file that is renamed onto ``dest`` only
    after the writer returns, so a failed export leaves any existing file
    byte-identical and never leaves a partial file behind. File objects,
    Arrow streams and filesystem URIs are passed through unchanged.
    """
    path = _as_input_path(dest)
    if path is None or has_url_scheme(path):
        yield dest
        return
    from .._io_engine._file_ops import atomic_write_target

    try:
        with atomic_write_target(path, True, gzip_gz=False) as temp_path:
            yield temp_path
            if not os.path.exists(temp_path):
                # Nothing was written (an empty, schema-less batch stream):
                # keep the historical no-op instead of publishing nothing.
                raise _NoOutput
    except _NoOutput:
        pass


def _column_dict_to_arrow(data: Any) -> Any:
    """A column mapping (as ``table.write`` accepts) as a ``pyarrow.Table``.

    Anything else is returned unchanged. Iterating a dict would otherwise
    yield its keys, which Arrow then rejects as record batches.
    """
    if isinstance(data, Mapping):
        from ..interop import to_arrow

        return to_arrow(dict(data))
    return data


def _materialize_arrow_table(data: str | Any | Iterable[Any], **kwargs: Any) -> Any:
    """Normalize path/reader/batches into a single pyarrow.Table.

    A path input (``str`` or ``os.PathLike``) reads through :func:`read`;
    keyword arguments are forwarded verbatim so unknown ones raise.  A
    zero-batch reader contributes its schema so empty sources materialize
    to an empty table instead of raising.
    """
    pa = _require_pyarrow()

    path = _as_input_path(data)
    if path is not None:
        return read(path, **kwargs)

    if hasattr(data, "to_batches"):
        return data

    if hasattr(data, "read_next_batch"):
        return pa.Table.from_batches(list(data), schema=getattr(data, "schema", None))

    if hasattr(pa, "RecordBatch") and isinstance(data, pa.RecordBatch):
        return pa.Table.from_batches([data])

    return pa.Table.from_batches(list(data))


def _as_batch_iter(data: Any) -> Any:
    """Return *data* as an iterator of :class:`pyarrow.RecordBatch`.

    A ``pyarrow.Table`` is a documented input to every interop function here,
    and it *is* iterable -- but iterating a Table yields its **columns**, not
    record batches.  The streaming branches below write each item straight to
    a writer, so a Table has to be converted first; a ``RecordBatch`` is not
    iterable-as-batches either and is wrapped.  ``RecordBatchReader`` objects
    and plain batch iterables are returned untouched, so a streaming FITS
    reader still streams instead of being buffered.
    """
    pa = _require_pyarrow()
    if hasattr(data, "to_batches"):
        return iter(data.to_batches())
    if isinstance(data, pa.RecordBatch):
        return iter((data,))
    return data


# -- public interop functions ----------------------------------------------------


def write_parquet(
    dest: str,
    data: str | Any | Iterable[Any],
    *,
    stream: bool = False,
    compression: str = "zstd",
    row_group_size: Optional[int] = None,
    **kwargs: Any,
) -> None:
    """
    Write Arrow-native table data to parquet.

    Args:
        dest: Destination parquet file path.
        data: FITS file path, Arrow Table, RecordBatchReader, iterable of
            RecordBatch, or a column dict as accepted by ``table.write``.
        stream: Enable streaming parquet writes (bounded memory).
    """
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("pyarrow.parquet is required for parquet export") from exc

    _require_pyarrow()

    path = _as_input_path(data)
    if path is not None:
        if stream:
            data = reader(path, **kwargs)
        else:
            data = read(path, **kwargs)
    else:
        _reject_detached_kwargs("write_parquet", kwargs)
        data = _column_dict_to_arrow(data)

    if not stream:
        # A RecordBatch iterates as columns; this wraps it as one batch.
        table = _materialize_arrow_table(data)
        with _atomic_output(dest) as out:
            pq.write_table(
                table, out, compression=compression, row_group_size=row_group_size
            )
        return

    with _atomic_output(dest) as out:
        _stream_parquet(out, data, pq, compression, row_group_size)


def _stream_parquet(
    dest: Any,
    data: Any,
    pq: Any,
    compression: str,
    row_group_size: Optional[int],
) -> None:
    # The schema comes from the original input (a Table and a RecordBatch both
    # expose one) so an empty source still produces a valid file, while the
    # loop below iterates normalized record batches rather than columns.
    schema = getattr(data, "schema", None)
    data_iter = _as_batch_iter(data)
    writer = None
    if schema is not None:
        # Eager writer so empty sources still produce a valid file.
        writer = pq.ParquetWriter(dest, schema, compression=compression)
    try:
        if hasattr(data_iter, "read_next_batch"):
            while True:
                try:
                    batch = data_iter.read_next_batch()
                except StopIteration:
                    break
                if writer is None:
                    writer = pq.ParquetWriter(
                        dest, batch.schema, compression=compression
                    )
                writer.write_batch(batch, row_group_size=row_group_size)
        else:
            for batch in data_iter:
                if writer is None:
                    writer = pq.ParquetWriter(
                        dest, batch.schema, compression=compression
                    )
                writer.write_batch(batch, row_group_size=row_group_size)
    finally:
        if writer is not None:
            writer.close()


def write_csv(
    dest: str,
    data: str | Any | Iterable[Any],
    *,
    delimiter: str = ",",
    stream: bool = False,
    **kwargs: Any,
) -> None:
    """Write table data to CSV or TSV via PyArrow.

    Args:
        dest: Destination path.
        data: FITS path, Arrow Table, reader, batch iterable, or column dict.
        delimiter: Field separator (``,`` for CSV, ``\\t`` for TSV).
        stream: Write batches without materializing the full table.
    """
    try:
        import pyarrow.csv as pacsv
    except ImportError as exc:
        raise ImportError("pyarrow.csv is required for CSV/TSV export") from exc

    write_options = pacsv.WriteOptions(delimiter=delimiter)

    path = _as_input_path(data)
    if path is not None:
        data = reader(path, **kwargs) if stream else read(path, **kwargs)
    else:
        _reject_detached_kwargs("write_csv", kwargs)
        data = _column_dict_to_arrow(data)

    batches = iter(_as_batch_iter(data))
    # The schema comes from the original input (a Table and a RecordBatch both
    # expose one) so an empty source still produces a valid file.
    schema = getattr(data, "schema", None)
    with _atomic_output(dest) as out:
        if schema is None:
            first = next(batches, None)
            if first is None:
                return
            schema, batches = first.schema, chain((first,), batches)
        if out is dest or not _write_lines(out, schema, batches, delimiter):
            with pacsv.CSVWriter(out, schema, write_options=write_options) as writer:
                for batch in batches:
                    writer.write(batch)


def _write_lines(
    path: str, schema: Any, batches: Iterable[Any], delimiter: str
) -> bool:
    """Let _native write the text that ``pyarrow.csv`` would write, on all threads.

    ``False`` if a column has a type that it does not know, before anything
    is written.
    """
    pa = _require_pyarrow()
    nothing = pa.RecordBatch.from_arrays(
        [pa.array([], field.type) for field in schema], schema=schema
    )
    if not _native.append_csv(path, nothing, delimiter=delimiter, names=True):
        return False
    for batch in batches:
        if not batch.schema.equals(schema):
            raise ValueError("the batches of a CSV file need the same columns")
        _native.append_csv(path, batch, delimiter=delimiter)
    return True


_FEATHER_CODECS = ("lz4", "zstd", "uncompressed")
_FEATHER_CHUNK_ROWS = 64 * 1024


def _feather_compression(compression: Optional[str]) -> Optional[str]:
    """``write_feather``'s ``compression=`` as an ``IpcWriteOptions`` codec.

    ``None`` means LZ4 when the codec is built in (else uncompressed) and
    ``"uncompressed"`` means none, as for ``pyarrow.feather.write_feather``.
    """
    pa = _require_pyarrow()
    if compression is None:
        return "lz4" if pa.Codec.is_available("lz4_frame") else None
    if compression not in _FEATHER_CODECS:
        raise ValueError(
            f'compression="{compression}" not supported, must be one of '
            f"{set(_FEATHER_CODECS)}"
        )
    return None if compression == "uncompressed" else compression


def write_votable(
    dest: str,
    data: str | Any | Iterable[Any],
    *,
    stream: bool = False,
    name: Optional[str] = None,
    **kwargs: Any,
) -> None:
    """Write table data as a VOTable 1.4 document (``TABLEDATA``).

    Args:
        dest: Destination path (published atomically) or a text file object.
        data: FITS path, Arrow Table, reader, batch iterable, or column dict.
        stream: Write batches without materializing the full table.
        name: The ``<TABLE name=>``; defaults to a FITS input's ``EXTNAME``.

    FITS units (``TUNITn``) become ``unit=`` attributes and vector / N-D
    cells ``arraysize``; nulls are empty cells. Keyword arguments select from
    a FITS path as :func:`torchfits.table.read` does.
    """
    import itertools

    from . import votable

    path = _as_input_path(data)
    if path is not None:
        kwargs.setdefault("include_fits_metadata", True)
        if name is None:
            name = _extname_of(path, kwargs.get("hdu", 1))
        data = reader(path, **kwargs) if stream else read(path, **kwargs)
    else:
        _reject_detached_kwargs("write_votable", kwargs)
        data = _column_dict_to_arrow(data)
    if not stream:
        data = _materialize_arrow_table(data)
    schema = getattr(data, "schema", None)
    # A RecordBatchReader iterates its batches; a Table / batch is wrapped.
    batches: Iterator[Any] = iter(_as_batch_iter(data))
    if schema is None:
        first = next(batches, None)
        if first is None:
            raise ValueError("write_votable: an empty batch stream has no schema")
        schema = first.schema
        batches = itertools.chain([first], batches)
    out_target = _as_input_path(dest)
    if out_target is None:  # a text file object
        votable.write_batches(dest, schema, batches, name=name)  # type: ignore[arg-type]
        return
    if has_url_scheme(out_target):
        raise ValueError("write_votable writes a local path or a text file object")
    with _atomic_output(dest) as temp_path:
        with open(temp_path, "a", encoding="utf-8", newline="\n") as out:
            votable.write_batches(out, schema, batches, name=name, path=temp_path)


def _extname_of(path: str, hdu: Any) -> Optional[str]:
    """The ``EXTNAME`` of *path*'s HDU *hdu*, when it has one."""
    from ..io import read_extname

    try:
        value = read_extname(path, hdu)
    except (OSError, ValueError, KeyError, RuntimeError):
        return None
    return str(value).strip() if isinstance(value, str) and value.strip() else None


def write_ipc(
    dest: str,
    data: str | Any | Iterable[Any],
    *,
    stream: bool = False,
    compression: Optional[str] = "zstd",
    **kwargs: Any,
) -> None:
    """Write Arrow IPC / Feather V2 (``.arrow``) — native for Polars and Arrow.

    Args:
        dest: Destination path (typically ``.arrow`` or ``.feather``).
        data: FITS path, Arrow Table, reader, batch iterable, or column dict.
        stream: Write batches without materializing the full table.
        compression: Feather/IPC compression (``zstd``, ``lz4``, or ``None``).
    """
    try:
        import pyarrow.ipc as ipc
    except ImportError as exc:
        raise ImportError("pyarrow.ipc is required for Arrow IPC export") from exc

    path = _as_input_path(data)
    if path is not None:
        data = reader(path, **kwargs) if stream else read(path, **kwargs)
    else:
        _reject_detached_kwargs("write_ipc", kwargs)
        data = _column_dict_to_arrow(data)

    if not stream:
        table = _materialize_arrow_table(data)
        # pyarrow.feather.write_feather is deprecated (Feather V2 *is* the IPC
        # file format); write the same file with the IPC writer, keeping its
        # compression and 64Ki-row chunking.
        options = ipc.IpcWriteOptions(compression=_feather_compression(compression))
        with _atomic_output(dest) as out:
            with ipc.new_file(out, table.schema, options=options) as writer:
                writer.write_table(table, max_chunksize=_FEATHER_CHUNK_ROWS)
        return

    # The same codec map as the file path: None is LZ4, "uncompressed" none.
    write_options = ipc.IpcWriteOptions(compression=_feather_compression(compression))
    with _atomic_output(dest) as out:
        _stream_ipc(out, data, ipc, write_options)


def _stream_ipc(dest: Any, data: Any, ipc: Any, write_options: Any) -> None:
    # The schema comes from the original input (a Table and a RecordBatch both
    # expose one) so an empty source still produces a valid file, while the
    # loop below iterates normalized record batches rather than columns.
    schema = getattr(data, "schema", None)
    data_iter: Any = _as_batch_iter(data)
    writer = None
    if schema is not None:
        # Eager writer so empty sources still produce a valid file.
        writer = ipc.new_file(dest, schema, options=write_options)
    try:
        if hasattr(data_iter, "read_next_batch"):
            while True:
                try:
                    batch = data_iter.read_next_batch()
                except StopIteration:
                    break
                if writer is None:
                    writer = ipc.new_file(dest, batch.schema, options=write_options)
                writer.write_batch(batch)
        else:
            for batch in data_iter:
                if writer is None:
                    writer = ipc.new_file(dest, batch.schema, options=write_options)
                writer.write_batch(batch)
    finally:
        if writer is not None:
            writer.close()


def _large_integers_with_nulls(table: Any) -> list[str]:
    """The columns of integers, or of cells with several of them, with nulls that
    ``float64``, which pandas takes for them, cannot hold: beyond 2**53 it has not every
    integer."""
    import pyarrow as pa
    import pyarrow.compute as pc

    found = []
    for about, column in zip(table.schema, table.columns):
        while pa.types.is_nested(column.type) and hasattr(column.type, "value_type"):
            column = pc.list_flatten(column)
        if column.null_count and column.type in (pa.int64(), pa.uint64()):
            ends = pc.min_max(column).as_py()
            if ends["max"] is not None and (
                ends["max"] > 2**53 or ends["min"] < -(2**53)
            ):
                found.append(about.name)
    return found


def _set_index_level(frame: Any, level: int, values: Any) -> None:
    """Give one level of the index of a frame these values."""
    import pandas as pd

    index = frame.index
    if index.nlevels == 1:
        frame.index = pd.Index(values.array, name=index.name)
        return
    levels = [index.get_level_values(at) for at in range(index.nlevels)]
    levels[level] = values.array
    frame.index = pd.MultiIndex.from_arrays(levels, names=index.names)


def _pandas_with_time_scales(table: Any, pandas_kwargs: dict[str, Any]) -> Any:
    """``table.to_pandas()``; converted time columns' scales (which pandas
    drops with the Arrow field metadata) go to ``DataFrame.attrs``. Large integers
    with nulls get a nullable type of pandas, or are Python's own in cells with several
    of them, and keep their values."""
    from .time_columns import time_scales

    # With ``self_destruct=True``, nobody may look at the table after pandas has it.
    scales, columns = time_scales(table), {}
    in_index = (table.schema.pandas_metadata or {}).get("index_columns") or []
    if not {"types_mapper", "integer_object_nulls"} & pandas_kwargs.keys():
        for name in _large_integers_with_nulls(table):
            import pandas as pd
            import pyarrow as pa

            column = table.column(name)
            if column.type in (pa.int64(), pa.uint64()):
                nullable = {pa.int64(): pd.Int64Dtype(), pa.uint64(): pd.UInt64Dtype()}
                columns[name] = column.to_pandas(types_mapper=nullable.get)
            else:
                columns[name] = column.to_pandas(integer_object_nulls=True)
    frame = table.to_pandas(**pandas_kwargs)
    for name, column in columns.items():
        if name in in_index:
            _set_index_level(frame, in_index.index(name), column)
    for name, column in columns.items():
        if name not in in_index:
            column.index = frame.index
            frame[name] = column
    if scales:
        frame.attrs["fits_time_scales"] = scales
    return frame


def to_pandas(
    data: str | Any | Iterable[Any],
    stream: bool = False,
    **kwargs: Any,
) -> Any:
    """
    Convert Arrow table data to pandas.

    Args:
        data: FITS file path, pyarrow.Table, or iterable of pyarrow.RecordBatch.
        stream: When True, return an iterator of DataFrames.
    """
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("pandas is required for to_pandas conversion") from exc

    pa = _require_pyarrow()

    path = _as_input_path(data)
    if path is not None:
        io_kwargs, pandas_kwargs = _split_io_kwargs(kwargs)
        if stream:
            return (
                _pandas_with_time_scales(pa.Table.from_batches([batch]), pandas_kwargs)
                for batch in scan(path, **io_kwargs)
            )
        return _pandas_with_time_scales(read(path, **io_kwargs), pandas_kwargs)

    # Batch/table inputs must not receive I/O kwargs (hdu, columns, ...);
    # forward only the pandas-valid remainder.
    io_kwargs, pandas_kwargs = _split_io_kwargs(kwargs)
    if io_kwargs:
        raise TypeError(
            "to_pandas() got I/O keyword arguments that require a file path: "
            f"{', '.join(sorted(io_kwargs))}"
        )

    # stream=True is checked first: a Table/RecordBatch has `.to_pandas` too, and
    # taking that shortcut would return one DataFrame instead of the documented
    # iterator of per-batch DataFrames.
    # Converted time columns keep their scales in DataFrame.attrs, as for a
    # path (read(..., time_columns=) returns such a table).
    if stream:
        return (
            _pandas_with_time_scales(pa.Table.from_batches([batch]), pandas_kwargs)
            for batch in _as_batch_iter(data)
        )

    if isinstance(data, (pa.Table, pa.RecordBatch)):
        return _pandas_with_time_scales(data, pandas_kwargs)

    if hasattr(data, "to_pandas"):
        return data.to_pandas(**pandas_kwargs)

    batches: list[Any] = list(data)
    if not batches:
        schema = getattr(data, "schema", None)
        if schema is not None:
            return pa.Table.from_batches([], schema=schema).to_pandas(**pandas_kwargs)
        return pd.DataFrame()
    # At once: which type a column gets in pandas depends on all of its values.
    if all(batch.schema.equals(batches[0].schema) for batch in batches):
        table = pa.Table.from_batches(batches)
    else:
        tables = [pa.Table.from_batches([batch]) for batch in batches]
        table = pa.concat_tables(tables, promote_options="permissive")
    return _pandas_with_time_scales(table, pandas_kwargs)


def to_polars(
    data: str | Any | Iterable[Any],
    stream: bool = False,
    *,
    rechunk: bool = False,
    **kwargs: Any,
) -> Any:
    """
    Convert Arrow table data to polars DataFrame(s).

    Args:
        data: FITS file path, pyarrow.Table, or iterable of pyarrow.RecordBatch.
        stream: When True, return an iterator of polars DataFrames.
        rechunk: When True (default False), force Polars to concatenate chunks
            into a single contiguous block.  Leaving this False avoids an
            unnecessary copy when the Arrow data is already a single chunk.
    """
    try:
        import polars as pl
    except ImportError as exc:
        raise ImportError("polars is required for to_polars conversion") from exc

    path = _as_input_path(data)
    if path is not None:
        if stream:
            return (
                pl.from_arrow(batch, rechunk=rechunk) for batch in scan(path, **kwargs)
            )
        return _polars_frame(pl, read(path, **kwargs), rechunk)

    _reject_detached_kwargs("to_polars", kwargs)

    if stream:
        return (pl.from_arrow(batch, rechunk=rechunk) for batch in _as_batch_iter(data))

    return pl.from_arrow(data, rechunk=rechunk)


def _polars_frame(pl: Any, table: Any, rechunk: bool) -> Any:
    """A table of Arrow as a DataFrame. ``from_arrow`` gives the same, but takes twice as
    long for one with many columns and a single batch."""
    batches = table.to_batches()
    if rechunk or len(batches) != 1 or not (table.num_rows and table.num_columns):
        return pl.from_arrow(table, rechunk=rechunk)
    return pl.DataFrame(batches[0])


def _astropy_fits_column_meta(
    data: Any, kwargs: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Per-column ``unit`` / ``tdim`` from the source file's FITS header.

    Only available when *data* is a path; pure Arrow input carries no FITS
    metadata and gets an empty mapping.
    """
    import os

    if not isinstance(data, (str, os.PathLike)):
        return {}
    try:
        import torchfits
        from .. import fits_schema

        hdu = kwargs.get("hdu", 1)
        header = torchfits.read_header(str(data), hdu)
        meta: dict[str, dict[str, Any]] = {}
        for col in fits_schema.iter_table_columns(header):
            entry: dict[str, Any] = {}
            tunit = header.get(f"TUNIT{col.index}")
            if isinstance(tunit, str) and tunit.strip():
                entry["unit"] = tunit.strip()
            if col.tdim:
                entry["tdim"] = col.tdim
            if entry:
                meta[col.name] = entry
        return meta
    except (KeyError, IndexError, TypeError, ValueError):
        # Header/column metadata shape oddities lose only the extras;
        # IO and decode failures propagate.
        return {}


def _null_fill_for(pa: Any, value_type: Any) -> Any:
    """Typed fill used under masked slots (invisible to MaskedColumn users)."""
    if pa.types.is_floating(value_type):
        return float("nan")
    if pa.types.is_boolean(value_type):
        return False
    if pa.types.is_integer(value_type):
        return 0
    return ""


class _Changeable:
    """Numbers of Arrow for a NumPy array that can be changed.

    The arrays that Arrow gives cannot, because others may use the same memory.
    This is only for rows that nobody else has.
    """

    def __init__(self, numbers: Any) -> None:
        self._owner = numbers
        about = dict(numbers.__array_interface__)
        about["data"] = (about["data"][0], False)
        self.__array_interface__ = about


def _arrow_to_numpy(values: Any, own: bool) -> Any:
    """The values of an Arrow array, which can be changed if we *own* them."""
    numbers = values.to_numpy(zero_copy_only=False)
    if own and not numbers.flags.writeable:
        numbers = np.asarray(_Changeable(numbers))
    return numbers


def _fixed_size_list_to_astropy(
    pa: Any, MaskedColumn: Any, chunked_arr: Any, own: bool
) -> Any:
    """Convert a FixedSizeList column to a numpy array or astropy MaskedColumn.

    Nulls at any level (list slots or vector elements) become a first-class
    mask — the astropy ground truth for TNULL vector columns — instead of
    degrading to NaN/object values.  Width-1 lists surface as scalars (FITS
    repeat==1 columns map to scalar).
    """
    arr_type = chunked_arr.type
    list_size = int(arr_type.list_size)
    n_rows = int(len(chunked_arr))
    squeeze = list_size == 1

    arr = in_one_piece(chunked_arr)
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.chunk(0) if arr.num_chunks else None

    if arr is None:
        value_dtype = (
            pa.array([], type=arr_type.value_type).to_numpy(zero_copy_only=False).dtype
        )
        np_arr = np.empty((n_rows, list_size), dtype=value_dtype)
        if squeeze:
            np_arr = np_arr.reshape(n_rows)
        return np_arr

    child = arr.values.slice(int(arr.offset) * list_size, n_rows * list_size)
    # Most columns have no nulls, and a mask takes as long as the rest together.
    mask_np: Any = None
    if child.null_count:
        mask_np = child.is_null().to_numpy(zero_copy_only=False)
        mask_np = mask_np.reshape(n_rows, list_size)
    row_mask = None
    if arr.null_count:
        row_mask = arr.is_null().to_numpy(zero_copy_only=False)
        of_rows = np.broadcast_to(row_mask[:, None], (n_rows, list_size))
        mask_np = of_rows.copy() if mask_np is None else mask_np | of_rows
    is_masked = mask_np is not None and mask_np.any()

    data_np = None
    try:
        if is_masked:
            fill = _null_fill_for(pa, arr_type.value_type)
            data_np = _arrow_to_numpy(child.fill_null(fill), own)
        else:
            data_np = _arrow_to_numpy(child, own)
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError):
        data_np = None

    if data_np is None:
        # Exotic value type: object rows (None where the whole row is masked);
        # element-level Nones are preserved inside the row lists.
        pylist = chunked_arr.to_pylist()
        rows_mask = row_mask if row_mask is not None else np.zeros(n_rows, dtype=bool)
        values = np.array(
            [None if m else v for v, m in zip(pylist, rows_mask.tolist())],
            dtype=object,
        )
        return MaskedColumn(data=values, mask=rows_mask)

    shape = (n_rows,) if squeeze else (n_rows, list_size)
    data_np = np.asarray(data_np).reshape(shape)
    if is_masked:
        return MaskedColumn(data=data_np, mask=mask_np.reshape(shape))
    return data_np


def _arrow_column_to_astropy(
    pa: Any, MaskedColumn: Any, chunked_arr: Any, own: bool
) -> Any:
    """Convert one Arrow column to a numpy array or astropy MaskedColumn."""
    arr_type = chunked_arr.type

    if pa.types.is_fixed_size_list(arr_type) and pa.types.is_fixed_size_list(
        arr_type.value_type
    ):
        # N-D cells (``shape_cells=True``): convert the flat cells, then give
        # each row its (nested) cell shape.
        from ._cell_shape import arrow_unnest

        shape: list[int] = []
        inner = arr_type
        while pa.types.is_fixed_size_list(inner):
            shape.append(int(inner.list_size))
            inner = inner.value_type
        flat = _fixed_size_list_to_astropy(
            pa, MaskedColumn, arrow_unnest(pa, chunked_arr), own
        )
        if flat.dtype == np.object_:
            return flat
        rows = (len(flat), *shape)
        if isinstance(flat, MaskedColumn):
            return MaskedColumn(
                data=np.asarray(flat.data).reshape(rows),
                mask=np.asarray(flat.mask).reshape(rows),
            )
        return flat.reshape(rows)

    if pa.types.is_fixed_size_list(arr_type):
        return _fixed_size_list_to_astropy(pa, MaskedColumn, chunked_arr, own)

    if chunked_arr.null_count == 0:
        try:
            return _arrow_to_numpy(chunked_arr, own)
        except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError):
            return np.asarray(chunked_arr.to_pylist(), dtype=object)

    # Null-bearing column: fill, mask, and hand astropy a MaskedColumn so
    # TNULL sentinels survive as first-class missing values instead of
    # degrading to object dtype.
    if pa.types.is_floating(arr_type):
        filled = chunked_arr.fill_null(float("nan"))
    elif pa.types.is_integer(arr_type):
        filled = chunked_arr.fill_null(0)
    elif pa.types.is_boolean(arr_type):
        filled = chunked_arr.fill_null(False)
    elif pa.types.is_timestamp(arr_type):
        # The smallest number is NumPy's "not a time".
        filled = chunked_arr.fill_null(pa.scalar(-(2**63), pa.int64()).cast(arr_type))
    elif pa.types.is_string(arr_type) or pa.types.is_large_string(arr_type):
        filled = chunked_arr.fill_null("")
    else:
        filled = None

    mask_np = np.asarray(chunked_arr.is_null())
    if filled is not None:
        try:
            data_np = _arrow_to_numpy(filled, own)
        except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError):
            data_np = None
    else:
        data_np = None
    if data_np is None:
        pylist = chunked_arr.to_pylist()
        data_np = np.array(
            [None if m else v for v, m in zip(pylist, mask_np.tolist())], dtype=object
        )
    return MaskedColumn(data=data_np, mask=mask_np)


def to_astropy(
    data: str | Any | Iterable[Any],
    **kwargs: Any,
) -> Any:
    """Convert FITS table path, Arrow Table, or record batches to an Astropy Table.

    Args:
        data: FITS file path (``str`` or ``os.PathLike``), pyarrow.Table, or
            iterable of pyarrow.RecordBatch.
        **kwargs: Additional I/O keyword arguments passed to :func:`read` when
            data is a file path.  Unknown keyword arguments — or any keyword
            arguments when data is in-memory — raise :class:`TypeError` rather
            than being silently ignored.

    Returns:
        astropy.table.Table: An Astropy Table containing the data. Columns
        with Arrow nulls (including vector element nulls) become
        :class:`astropy.table.MaskedColumn`; when the input is a file path,
        TUNIT maps to ``.unit`` and fixed-size vector columns keep their
        ``(N, repeat)`` shape — except width-1 columns, which surface as
        scalars (FITS repeat==1 maps to scalar).
    """
    _astropy_table()
    if _as_input_path(data) is None:
        _reject_detached_kwargs("to_astropy", kwargs)

    def rows_and_units() -> tuple[Any, dict[str, dict[str, Any]]]:
        rows = _materialize_arrow_table(data, **kwargs)
        return rows, _astropy_fits_column_meta(data, kwargs)

    path = _as_input_path(data)
    if path is None:
        pa_table, field_meta = rows_and_units()
    else:
        pa_table, field_meta = of_one_version(path, rows_and_units)
    # Nobody else has the rows of a file, so Astropy can have their memory.
    return arrow_to_astropy(pa_table, field_meta, own=path is not None)


def _astropy_table() -> Any:
    """The module ``astropy.table``."""
    import importlib

    try:
        return importlib.import_module("astropy.table")
    except ImportError as exc:
        raise ImportError("astropy is required for to_astropy conversion") from exc


def arrow_to_astropy(table: Any, meta: dict[str, dict[str, Any]], *, own: bool) -> Any:
    """An Arrow table for Astropy, with what the header says about its columns. If
    we *own* the numbers, because nobody else has them, they are not copied."""
    import pyarrow as pa

    module = _astropy_table()
    columns = {
        column.name: _arrow_column_to_astropy(
            pa, module.MaskedColumn, table[column.name], own
        )
        for column in table.schema
    }
    made = module.Table(columns, copy=not own)
    for column in table.schema:
        if pa.types.is_timestamp(column.type):
            # Dates, whatever unit the numbers of the file have. NumPy knows no scale.
            notes = {
                key.decode(): value.decode("utf-8", "replace")
                for key, value in (column.metadata or {}).items()
                if key in (b"fits_timesys", b"fits_trefpos", b"fits_trefdir")
            }
            made[column.name].meta.update(notes)
            continue
        unit = meta.get(column.name, {}).get("unit")
        if unit is None and column.metadata:
            unit = column.metadata.get(b"fits_tunit", b"").decode("utf-8").strip()
        if unit:
            made[column.name].unit = unit
    return made


def read_astropy(
    path: str,
    hdu: int | str | tuple[str, int] = 1,
    **kwargs: Any,
) -> Any:
    """Read a FITS table directly into an Astropy Table.

    Args:
        path: FITS file path.
        hdu: Table HDU index or EXTNAME (default 1).
        **kwargs: Additional keyword arguments passed to :func:`read`
            (e.g. ``columns``, ``where``, ``mmap``, ``decode_bytes``).

    Returns:
        astropy.table.Table: An Astropy Table containing the read data.
    """
    return to_astropy(path, hdu=hdu, **kwargs)


def scan_polars(
    path: str,
    *,
    batch_size: int = 65536,
    rechunk: bool = False,
    **kwargs: Any,
) -> Iterator[Any]:
    """Stream FITS table data as Polars DataFrames, one batch at a time.

    This is a genuine streaming path: it yields one ``pl.DataFrame`` per
    internal batch without materializing the entire table.  Use this for large
    FITS tables that do not fit comfortably in memory or when you want to
    process chunks incrementally.

    Args:
        path: FITS file path.
        batch_size: Maximum number of rows per yielded DataFrame.
        rechunk: When True (default False), force Polars to concatenate chunks.
        **kwargs: Additional keyword arguments passed to :func:`scan`
            (e.g. ``hdu``, ``columns``, ``where``, ``mmap``, ``decode_bytes``).

    Yields:
        polars.DataFrame: One batch of rows as a Polars DataFrame.
    """
    from .._io_engine.paths import guard_fits_path

    # Fail closed on private URLs before the optional polars import.
    guard_fits_path(path)
    try:
        import polars as pl
    except ImportError as exc:
        raise ImportError("polars is required for scan_polars conversion") from exc

    kwargs.setdefault("batch_size", batch_size)
    # Call scan() before creating the generator so remaining setup runs eagerly.
    batches = scan(path, **kwargs)
    return _scan_polars_iter(batches, rechunk=rechunk, pl=pl)


def _scan_polars_iter(
    batches: Iterator[Any], *, rechunk: bool, pl: Any
) -> Iterator[Any]:
    for batch in batches:
        yield pl.from_arrow(batch, rechunk=rechunk)


@dataclass
class FITSPolarsFrame:
    """A Polars DataFrame paired with FITS column/schema metadata.

    Returned by :func:`read_polars` so that FITS-specific metadata (TFORM,
    TUNIT, TDIM, TNULL, TSCAL, TZERO, HDU identity) is preserved alongside
    the Polars DataFrame.  The metadata is stored as a plain dict mapping
    column names to dicts of FITS keyword-value strings, plus a top-level
    ``table_meta`` dict for HDU-level information.

    Attribute access (``.height``, ``.columns``, ``.filter()``, etc.) delegates
    to the wrapped ``frame`` so the wrapper can be used like a regular
    ``pl.DataFrame`` in most contexts.
    """

    frame: Any
    field_meta: dict[str, dict[str, str]] = field(default_factory=dict)
    table_meta: dict[str, str] = field(default_factory=dict)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.frame, name)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, key: Any) -> Any:
        return self.frame[key]

    def __repr__(self) -> str:
        meta_str = f", field_meta={self.field_meta!r}" if self.field_meta else ""
        if self.table_meta:
            meta_str += f", table_meta={self.table_meta!r}"
        return f"FITSPolarsFrame(frame={self.frame!r}{meta_str})"


def read_polars(
    path: str,
    *,
    rechunk: bool = False,
    **kwargs: Any,
) -> FITSPolarsFrame:
    """Read a FITS table directly as a Polars DataFrame with FITS metadata.

    This is a convenience wrapper that calls :func:`read`, converts the table to
    Polars, and returns a :class:`FITSPolarsFrame` with both the DataFrame and the
    FITS metadata that ``include_fits_metadata=True`` gives.

    Unlike :func:`to_polars`, this preserves FITS metadata (TFORM, TUNIT,
    TDIM, TNULL, TSCAL, TZERO, HDU identity) that would otherwise be lost
    when Polars consumes the Arrow table.

    Args:
        path: FITS file path.
        rechunk: When True (default False), force Polars to concatenate chunks.
        **kwargs: Additional I/O keyword arguments passed to :func:`read`
            (e.g. ``hdu``, ``columns``, ``where``, ``mmap``, ``decode_bytes``,
            ``encoding``, ``strip``, ``apply_fits_nulls``, ``backend``).

    Returns:
        FITSPolarsFrame: A wrapper around a ``polars.DataFrame`` with
        ``.field_meta`` and ``.table_meta`` attributes.  The wrapper delegates
        attribute access to the DataFrame, so it can be used like a regular
        Polars DataFrame in most contexts.
    """
    try:
        import polars as pl
    except ImportError as exc:
        raise ImportError("polars is required for read_polars conversion") from exc

    name = _as_input_path(path)
    changes_columns = {"include_fits_metadata", "shape_cells", "time_columns"}
    if name is None or has_url_scheme(name) or changes_columns & kwargs.keys():
        kwargs.setdefault("include_fits_metadata", True)
        arrow_table = read(path, **kwargs)
        # Extract FITS metadata from the Arrow schema before conversion.
        meta = _fits_meta_from_arrow_schema(arrow_table.schema)
    else:
        # The same without the way through the schema, which has to pack all of it.
        from .rows import notes_of, open_table

        def rows_and_notes() -> tuple[Any, Any]:
            rows = read(name, **kwargs)
            table = open_table(name, kwargs.get("hdu", 1))
            names = rows.schema.names
            notes, of_table = notes_of(table.header(), table.hdu, names)
            notes = {name: notes[name] for name in names if notes.get(name)}
            return rows, (notes, of_table)

        arrow_table, meta = of_one_version(name, rows_and_notes)
    return FITSPolarsFrame(_polars_frame(pl, arrow_table, rechunk), *meta)


def _fits_meta_from_arrow_schema(
    schema: Any,
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """Decode Arrow schema/field metadata into FITS string maps."""
    table_meta: dict[str, str] = {}
    field_meta: dict[str, dict[str, str]] = {}

    md = schema.metadata
    if md:
        decode = _decode_meta_bytes
        table_meta = {decode(k): decode(v) for k, v in md.items()}

    names = schema.names
    for i, name in enumerate(names):
        fmd = schema.field(i).metadata
        if not fmd:
            continue
        entry = {_decode_meta_bytes(k): _decode_meta_bytes(v) for k, v in fmd.items()}
        if entry:
            field_meta[name] = entry
    return field_meta, table_meta


def _decode_meta_bytes(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def to_duckdb(
    data: str | Any | Iterable[Any],
    relation_name: str = "fits_table",
    connection: Any = None,
    **kwargs: Any,
) -> Any:
    """
    Register table data in DuckDB and return a relation.

    This is intended for SQL-style joins/group-bys/windows while keeping torchfits
    focused on FITS-native I/O and conversion.
    """
    try:
        import duckdb
    except ImportError as exc:
        raise ImportError("duckdb is required for to_duckdb conversion") from exc

    if not isinstance(relation_name, str) or not relation_name:
        raise ValueError("relation_name must be a non-empty string")

    if _as_input_path(data) is None:
        _reject_detached_kwargs("to_duckdb", kwargs)
    arrow_table = _materialize_arrow_table(data, **kwargs)
    con = connection if connection is not None else duckdb.connect()
    con.register(relation_name, arrow_table)
    return con.table(relation_name)


def duckdb_query(
    data: str | Any | Iterable[Any],
    query: str,
    relation_name: str = "fits_table",
    connection: Any = None,
    return_arrow: bool = True,
    **kwargs: Any,
) -> Any:
    """
    Execute a DuckDB SQL query over table data.
    """
    try:
        import duckdb
    except ImportError as exc:
        raise ImportError("duckdb is required for duckdb_query") from exc

    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty SQL string")

    con = connection if connection is not None else duckdb.connect()
    _ = to_duckdb(
        data,
        relation_name=relation_name,
        connection=con,
        **kwargs,
    )
    # Prevent SQL injection by strictly enforcing exactly one SELECT or EXPLAIN statement
    statements = duckdb.extract_statements(query)
    if len(statements) != 1:
        raise ValueError("query must contain exactly one SQL statement")

    stmt_type = statements[0].type
    if stmt_type not in {duckdb.StatementType.SELECT, duckdb.StatementType.EXPLAIN}:
        raise ValueError(
            f"query must be a SELECT or EXPLAIN statement, got {stmt_type}"
        )

    result = con.sql(query)
    if return_arrow:
        return result.arrow()
    return result
