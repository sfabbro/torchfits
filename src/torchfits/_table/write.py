"""Table write path: table writes, header management, schema rewrite."""

from __future__ import annotations

import logging
import os
import re
import tempfile
from dataclasses import replace
from typing import Any, Callable

from .._errors import HDUNotFoundError
from .._io_engine._hdu_lookup import call_with_lookup
from .._io_engine.caches import invalidate_path_caches
from .._progress import Progress
from .arrow_types import refuse_unwritable
from .write_stream import TableWriter, _StreamTableWriter

# Internal write/mutation helpers re-exported on torchfits.io (not a public API).
# Crossing _table → io → _io_engine is intentional package-internal wiring.
from ..io import _normalize_cpp_table_data, _write_header_cards_if_supported
from .._numpy import np, tensor_array

_log = logging.getLogger(__name__)


def write(
    path: str,
    data: Any,
    *,
    schema: dict[str, dict[str, Any]] | None = None,
    header: dict[str, Any] | None = None,
    overwrite: bool = False,
    extname: str | None = None,
    table_type: str = "binary",
    quantize: Any = None,
    checksum: bool = False,
    compress: Any = False,
    tile_rows: int | None = None,
    progress: Callable[[Progress], None] | None = None,
) -> None:
    """Write a columnar dict, table/dataframe, or stream of batches as a FITS table.

    ``data`` is a column dict, an Arrow/pandas/polars/astropy table, or a
    stream of batches -- a ``pyarrow.RecordBatchReader`` or an iterable of
    record batches / tables / column dicts -- which is written incrementally
    with memory bounded by the batch size (see :func:`writer`).

    ``quantize=\"robust\"`` packs all float columns to ``TFORM=I`` with
    ``TSCAL``/``TZERO``. Pass ``{\"col\": \"robust\"}`` (or per-column option
    dicts) to select columns. Default keeps native float ``TFORM``.  When
    ``quantize`` is set but no column qualifies (e.g. an integer-only table),
    a ``QuantizeError`` is raised rather than silently writing unpacked.
    For a stream, the first batch with rows fixes each column's scale (see
    :func:`writer`). ``checksum=True`` stamps DATASUM/CHECKSUM on every HDU of
    the new file.

    ``compress=`` writes a tile-compressed table (``ZTABLE``, FITS 4.0
    section 10.3, what ``fpack -table`` writes): ``True`` picks fpack's codec
    per column, a codec name (``"GZIP_1"``, ``"GZIP_2"``, ``"RICE_1"``)
    applies to every column that supports it, and a ``{column: codec}`` dict
    sets columns one by one (the others keep the default). ``tile_rows`` is
    the rows per tile (default: about 10 MB of rows, as fpack).

    ``progress`` is called with a :class:`torchfits.Progress` (``unit="rows"``,
    ``total=None``) after each batch of a stream, and once (``total`` set)
    after a single table is written. An exception it raises during a stream
    (``KeyboardInterrupt`` included) cancels the write: ``path`` is left
    untouched and no temp file remains.
    """
    from .._io_engine.paths import guard_write_path
    from ._schema_keys import checked_schema
    from .write_stream import is_batch_stream, write_batches

    path = guard_write_path(path)
    schema = checked_schema(schema)
    if compress is not None and compress is not False:
        _check_table_compression(compress, tile_rows, table_type)
        _write_compressed(
            path,
            overwrite,
            compress,
            tile_rows,
            lambda plain: write(
                plain,
                data,
                schema=schema,
                header=header,
                overwrite=True,
                extname=extname,
                table_type=table_type,
                quantize=quantize,
                checksum=checksum,
                progress=None
                if progress is None
                else lambda event: progress(replace(event, path=os.fspath(path))),
            ),
        )
        return
    if tile_rows is not None:
        raise ValueError("tile_rows= applies only with compress=")
    if is_batch_stream(data):
        write_batches(
            path,
            data,
            schema=schema,
            header=header,
            extname=extname,
            overwrite=overwrite,
            checksum=checksum,
            table_type=table_type,
            quantize=quantize,
            progress=None
            if progress is None
            else lambda rows: progress(Progress(rows, None, "rows", os.fspath(path))),
        )
        return
    _write_single_table(
        path,
        data,
        schema=schema,
        header=header,
        overwrite=overwrite,
        extname=extname,
        table_type=table_type,
        quantize=quantize,
        checksum=checksum,
    )
    if progress is not None:
        from .._io_engine.hdu_api import read_nrows

        rows = int(read_nrows(path, 1))
        progress(Progress(rows, rows, "rows", os.fspath(path)))


def _write_single_table(
    path: str,
    data: Any,
    *,
    schema: dict[str, dict[str, Any]] | None,
    header: dict[str, Any] | None,
    overwrite: bool,
    extname: str | None,
    table_type: str,
    quantize: Any,
    checksum: bool,
    checked: bool = False,
) -> None:
    """:func:`write` of one in-memory table (not a stream, not compressed).
    *checked*: the caller (a column write) has checked the values of its
    integer columns, and warned about them (``_check_integer_payload``)."""
    from .._io_engine._write_helpers import (
        _normalize_table_input,
        plain_layout,
        with_typed_lists,
    )
    from .._io_engine.write_api import write_plain_table
    from ._cell_shape import cells_of_schema, without_columns

    if str(path).rstrip().lower().endswith(".bz2"):
        # A plain FITS file under this name would mislead every reader.
        raise ValueError(
            "Writing bzip2-wrapped FITS files ('.bz2') is not supported; "
            "use compress='BZIP2_1' for tile compression inside the file."
        )
    fixed = cells_of_schema(data, schema)
    if fixed and isinstance(data, dict):
        data = {**data, **fixed}
    elif fixed:
        data = without_columns(data, fixed)
    data = with_typed_lists(data)
    not_packed = quantize is None or quantize is False
    table_kind = str(table_type).lower().strip()
    if (
        table_kind == "binary"
        and not_packed
        and schema is None
        and not header
        and extname is None
        and plain_layout(data) is not None
        and write_plain_table(path, data, overwrite=overwrite, checksum=checksum)
    ):
        return

    import torchfits

    from .._io_engine._ragged import join_rows
    from ._cell_shape import fill_table_cell_nulls
    from .described import header_of, no_table, with_notes

    # Its units and keywords, before the columns are plain arrays.
    schema = with_notes(schema, data)
    header = header_of(header, data)

    # Nulls in vector / N-D Arrow cells: NaN or a TNULL sentinel, so the
    # column keeps its fixed TFORM instead of turning variable-length.
    data, schema = fill_table_cell_nulls(data, schema)
    data = _normalize_table_input(data, ragged=True)
    if not isinstance(data, dict) or not data:
        raise no_table(data, "data")
    data = {**data, **fixed} if fixed else data
    refuse_unwritable(data)
    from ._schema_keys import warn_unknown_schema_columns

    warn_unknown_schema_columns(schema, data)
    from .._io_engine._write_helpers import encode_logical_nulls

    if table_kind not in {"binary", "ascii"}:
        raise ValueError("table_type must be 'binary' or 'ascii'")
    if schema is not None and not isinstance(schema, dict):
        raise TypeError("schema must be a dictionary when provided")
    data = join_rows(data, schema, can=table_kind == "binary" and not_packed)
    # Booleans with nulls (any cell shape) before cells are shaped for TDIM.
    data = encode_logical_nulls(data)
    from ._cell_shape import shape_cells_for_write

    # (nrows, *cell) columns are stored flat with TDIM.
    data, schema = shape_cells_for_write(data, schema)
    if quantize is not None and table_kind == "ascii":
        raise ValueError("quantize= is only supported for binary tables")
    from .._io_engine._write_helpers import _aligned_table_header

    # A header that names its columns annotates the columns of those names.
    header = _aligned_table_header(header, list(data))
    hdr: dict[str, Any] | None = None
    if extname is not None:
        from .._io_engine._write_helpers import _header_with_extname

        hdr = _header_with_extname(header, extname)
    else:
        hdr = header
    if table_kind == "ascii":
        from .._io_engine._write_helpers import _ascii_table_header

        hdr = _ascii_table_header(hdr)
    from .._io_engine._write_helpers import QuantizeError
    from .._io_engine._write_helpers import (
        _prepare_quantized_table_data_for_write,
        _prepare_unsigned_table_data_for_write,
    )

    data = _encode_text_vla_cells(data, schema)
    given = dict(data)
    data, schema, unsigned_converted = _prepare_unsigned_table_data_for_write(
        data,
        schema,
        ascii_table=table_kind == "ascii",
        header=hdr,
        check_payloads=not checked,
    )
    unpacked = dict(data)
    data, schema, quantized = _prepare_quantized_table_data_for_write(
        data, quantize, schema, given=given
    )
    if quantized:
        from .._io_engine.quantize import without_quantized_column_cards

        packed = {n for n in data if data[n] is not unpacked.get(n)}
        hdr = without_quantized_column_cards(hdr, list(data), packed)
    if quantize is not None and quantize is not False and not quantized:
        raise QuantizeError(
            f"quantize={quantize!r} requested but no table column qualifies for "
            "packing (only floating-point columns can be quantized)"
        )

    from .._io_engine._write_helpers import is_logical_nulls, split_logical_nulls

    nulls_here = any(is_logical_nulls(v) for v in data.values())
    # torchfits.write reads a dict with a "data" key as the image form
    # {"data", "header"}: a table with a column of that name is written here.
    if (
        schema
        or unsigned_converted
        or quantized
        or table_kind == "ascii"
        or nulls_here
        or "data" in data
    ):
        from torchfits import _native
        from .._io_engine.write_api import atomic_write_target

        invalidate_path_caches(path)
        data, nulls = split_logical_nulls(
            _normalize_cpp_table_data(data, fixed_strings=True)
        )
        from .._io_engine._write_helpers import _warn_clipped_string_columns

        _warn_clipped_string_columns(data, schema)
        # This branch does not pass through write()'s temp-file-and-rename
        # wrapper, so it has its own: a refused overwrite leaves the old file.
        from .._io_engine._write_helpers import (
            _replay_cards,
            _without_unfit_column_cards,
            _write_boundary_header,
            is_unnamed_table,
        )

        # The cards torchfits.write keeps: a header copied from another table
        # must not rename the columns (TTYPEn) or leave cards for columns the
        # new table lacks, and HISTORY/COMMENT go in by replay only (the card
        # loop wrote them as value cards as well).
        header_obj = _without_unfit_column_cards(
            _write_boundary_header(hdr),
            data,
            schema,
            source=hdr,
            ascii_table=table_kind == "ascii",
        )
        with atomic_write_target(path, overwrite) as write_path:
            _native.write_table(
                write_path,
                data,
                schema=schema or None,
                ascii=table_kind == "ascii",
                cards=_replay_cards(header_obj),
                checksum=checksum,
                logical_nulls=nulls,
                unnamed=is_unnamed_table(hdr),
            )
        invalidate_path_caches(path)
        return

    torchfits.write(
        path,
        data,
        header=hdr if hdr else None,
        overwrite=overwrite,
        quantize=quantize,
        checksum=checksum,
    )


def _encode_text_vla_cells(
    data: dict[str, Any], schema: dict[str, dict[str, Any]] | None
) -> dict[str, Any]:
    """Text cells of a variable-length ``PA`` / ``QA`` (or ``PB``) column.

    The native writer takes array cells only: ``str`` / ``bytes`` cells of a
    column the schema declares variable-length failed with a bare
    ``std::bad_cast``. They are now stored as their ASCII bytes (what a
    ``PA`` heap holds); text cells for any other variable-length element type
    raise a ``TypeError`` naming the column. Bool cells for a variable-length
    bit column (``PX`` / ``QX``), which CFITSIO refused with "not a logical
    (L) column", raise a ``ValueError`` naming the column.
    """
    if not schema:
        return data
    from .._io_engine._ragged import is_ragged
    from ..fits_schema import parse_tform

    out: dict[str, Any] | None = None
    for name, meta in schema.items():
        fmt = meta.get("format", meta.get("tform")) if isinstance(meta, dict) else None
        if not isinstance(fmt, str) or name not in data:
            continue
        info = parse_tform(fmt)
        cells = data[name]
        if not info.vla or isinstance(cells, (str, bytes)) or is_ragged(cells):
            continue
        if info.code == "X" and _has_bool_cells(cells):
            raise ValueError(
                f"column {name!r} has format {fmt!r}: bool cells cannot be "
                "written to a variable-length bit column; drop the format to "
                "write them as variable-length logicals ('PL'), which every "
                "torchfits reader reads back"
            )
        if isinstance(cells, np.ndarray) and cells.dtype.kind not in "OSU":
            continue
        try:
            seq = list(cells)
        except TypeError:
            continue
        if not any(isinstance(c, (str, bytes, bytearray)) for c in seq):
            continue
        if info.code not in ("A", "B"):
            raise TypeError(
                f"column {name!r} has format {fmt!r}: text cells need a "
                "variable-length character format ('PA' or 'QA')"
            )
        encoded = []
        for row, cell in enumerate(seq):
            if isinstance(cell, str):
                try:
                    cell = cell.encode("ascii")
                except UnicodeEncodeError as exc:
                    raise ValueError(
                        f"column {name!r} row {row}: FITS strings are ASCII, "
                        f"got {cell!r}"
                    ) from exc
            if isinstance(cell, (bytes, bytearray)):
                cell = np.frombuffer(bytes(cell), dtype=np.uint8)
            encoded.append(cell)
        out = dict(data) if out is None else out
        out[name] = encoded
    return data if out is None else out


def _has_bool_cells(cells: Any) -> bool:
    """True when a variable-length column's cells hold booleans."""
    dtype = getattr(cells, "dtype", None)
    if dtype is not None and str(dtype) in ("bool", "torch.bool"):
        return True
    try:
        seq = list(cells)
    except TypeError:
        return False
    for cell in seq:
        kind = getattr(cell, "dtype", None)
        if kind is not None:
            if str(kind) in ("bool", "torch.bool"):
                return True
        elif isinstance(cell, (list, tuple)) and any(
            isinstance(v, (bool, np.bool_)) for v in cell
        ):
            return True
    return False


def writer(
    path: str,
    *,
    schema: dict[str, dict[str, Any]] | None = None,
    header: dict[str, Any] | None = None,
    overwrite: bool = False,
    extname: str | None = None,
    table_type: str = "binary",
    checksum: bool = False,
    quantize: Any = None,
    append: bool = False,
    compress: Any = False,
    tile_rows: int | None = None,
) -> TableWriter:
    """Open an incremental FITS table writer (the write-side ``reader()``).

    Returns a :class:`torchfits.table.TableWriter`; call its
    ``write(batch)`` per batch and ``close()``, or use it as a context
    manager. The table is built in a temp file next to ``path`` and published
    atomically on a clean close; an exception or ``abort()`` leaves ``path``
    untouched. The first batch with rows (or ``schema=``) fixes the layout.

    ``append=True`` adds the table as a new HDU after the last HDU of an
    existing ``path`` (atomically: the file is replaced by its old bytes plus
    the new HDU at close; a missing ``path`` is created). ``quantize=`` packs
    float columns to int16 like ``write(quantize=)``, with the scale fixed by
    the first batch. An integer column with nulls in the first batch gets a
    TNULL chosen automatically (see the Tables reference).

    ``compress=`` / ``tile_rows=`` tile-compress the table on close, as in
    :func:`write`.
    """
    if compress is not None and compress is not False:
        _check_table_compression(compress, tile_rows, table_type)
        if append:
            raise ValueError(
                "append= cannot be combined with compress=: write the "
                "compressed table to its own file, or append uncompressed "
                "and run `torchfits compress --table` afterwards"
            )
        return _CompressingTableWriter(
            path,
            overwrite=overwrite,
            compress=compress,
            tile_rows=tile_rows,
            schema=schema,
            header=header,
            extname=extname,
            checksum=checksum,
            table_type=table_type,
            quantize=quantize,
        )
    if tile_rows is not None:
        raise ValueError("tile_rows= applies only with compress=")
    return _StreamTableWriter(
        path,
        schema=schema,
        header=header,
        extname=extname,
        overwrite=overwrite,
        checksum=checksum,
        table_type=table_type,
        quantize=quantize,
        append=append,
    )


def _check_table_compression(compress: Any, tile_rows: Any, table_type: str) -> None:
    from .ztable import CODECS

    if str(table_type).lower().strip() == "ascii":
        raise ValueError(
            "compress= applies to binary tables only (table_type='binary')"
        )
    if isinstance(compress, str) and compress.strip().upper() not in (
        *CODECS,
        "GZIP",
        "AUTO",
    ):
        raise ValueError(
            f"unsupported table compression {compress!r}; choose from "
            f"{', '.join(CODECS)} (or True for fpack's per-column defaults)"
        )
    if not isinstance(compress, (bool, str, dict)):
        raise TypeError(
            "compress= must be True, a codec name or a {column: codec} dict, "
            f"got {type(compress).__name__}"
        )
    if tile_rows is not None and (
        isinstance(tile_rows, bool) or not isinstance(tile_rows, int) or tile_rows < 1
    ):
        raise ValueError(f"tile_rows must be a positive integer, got {tile_rows!r}")


def _plain_temp_path(path: str) -> str:
    """An unused temp file name next to ``path`` (the uncompressed stage)."""
    from .._io_engine._file_ops import _require_writable_parent, _sibling_temp_path

    target = os.path.realpath(path)
    _require_writable_parent(path, target)
    return _sibling_temp_path(target)


def _publish_compressed(
    plain: str, path: str, overwrite: bool, compress: Any, tile_rows: Any
) -> None:
    from .._io_engine._file_ops import _invalidate_written_target, atomic_write_target
    from . import ztable

    with atomic_write_target(path, overwrite) as out:
        ztable.compress_file(plain, out, compress=compress, tile_rows=tile_rows)
    invalidate_path_caches(out)
    _invalidate_written_target(path)


def _check_compressed_target(path: str, overwrite: bool) -> None:
    """Refuse what every writer refuses about its target, for a table that
    is written to a temp file first and tile-compressed into ``path``."""
    if path.rstrip().lower().endswith(".bz2"):
        raise ValueError(
            "Writing bzip2-wrapped FITS files ('.bz2') is not supported; "
            "compress= tile-compresses the table inside a plain FITS file."
        )
    if os.path.isdir(path):
        raise IsADirectoryError(path)
    if not overwrite and os.path.exists(path):
        raise FileExistsError(
            f"File '{path}' already exists. Use overwrite=True to overwrite."
        )


def _write_compressed(
    path: str, overwrite: bool, compress: Any, tile_rows: Any, write_plain: Any
) -> None:
    """Write the table uncompressed to a temp file, then tile-compress it."""
    path = os.fspath(path)
    _check_compressed_target(path, overwrite)
    plain, process = _plain_temp_path(path), os.getpid()
    try:
        write_plain(plain)
        _publish_compressed(plain, path, overwrite, compress, tile_rows)
    finally:
        _remove_plain(plain, process)


def _remove_plain(plain: str, process: int) -> None:
    """Remove the uncompressed file of *process*, and not in a child of it."""
    if os.getpid() != process:
        return
    invalidate_path_caches(plain)
    try:
        os.unlink(plain)
    except OSError:
        pass


class _CompressingTableWriter(TableWriter):
    """A :class:`TableWriter` whose table is tile-compressed on ``close()``."""

    def __init__(
        self,
        path: str,
        *,
        overwrite: bool,
        compress: Any,
        tile_rows: Any,
        **kwargs: Any,
    ) -> None:
        from .._io_engine.paths import guard_write_path

        # The inner writer only sees the temp file: check the target here,
        # before any byte is written, as every other writer does.
        path = guard_write_path(path)
        _check_compressed_target(path, overwrite)
        self._path = path
        self._overwrite = overwrite
        self._compress = compress
        self._tile_rows = tile_rows
        self._plain = _plain_temp_path(path)
        self._process = os.getpid()
        self._inner = _StreamTableWriter(self._plain, overwrite=True, **kwargs)

    @property
    def path(self) -> str:
        return self._path

    @property
    def num_rows(self) -> int:
        return int(self._inner.num_rows)

    @property
    def closed(self) -> bool:
        return bool(self._inner.closed)

    @property
    def hdu(self) -> int:
        """Index of the table HDU in the published file (compression keeps
        the HDU layout, and ``append=`` is refused with ``compress=``)."""
        return int(self._inner.hdu)

    def write(self, batch: Any) -> None:
        self._inner.write(batch)

    def close(self) -> None:
        if self._inner.closed:
            return
        self._inner._check_process()
        try:
            self._inner.close()
            _publish_compressed(
                self._plain,
                self._path,
                self._overwrite,
                self._compress,
                self._tile_rows,
            )
        finally:
            self._cleanup()

    def abort(self) -> None:
        try:
            self._inner.abort()
        finally:
            self._cleanup()

    def _cleanup(self) -> None:
        _remove_plain(self._plain, self._process)


def _column_name_index_map(header_map: dict[str, Any]) -> dict[int, str]:
    """Column index -> name, as every reader names the columns.

    A column with no (or an empty) ``TTYPE`` card is named ``COL<i>`` like the
    readers do; skipping it here made the column rewrites (insert/replace
    column) silently drop it and the row mutations refuse its name.
    """
    from ..fits_schema import _iter_tfields_indexed

    return {idx: name for idx, name, _tform, _tdim in _iter_tfields_indexed(header_map)}


def _synthesized_column_ttypes(header_map: dict[str, Any]) -> dict[str, str | None]:
    """``{read name: original TTYPE}`` of the columns readers call ``COL<i>``.

    That is a column with no (``None``), an empty, or a repeated ``TTYPE``.
    """
    from ..fits_schema import _iter_tfields_indexed, _kw_lookup

    get = _kw_lookup(header_map)
    out: dict[str, str | None] = {}
    for idx, name, _tform, _tdim in _iter_tfields_indexed(header_map):
        ttype = get(f"TTYPE{idx}")
        if ttype is None or str(ttype) != name:
            out[name] = None if ttype is None or not str(ttype) else str(ttype)
    return out


def _extract_table_schema_from_header(
    header_map: dict[str, Any], columns: list[str]
) -> dict[str, dict[str, Any]]:
    from .._int_codes import OFFSET_CONVENTION
    from ..fits_schema import (
        NON_INTEGER_TFORM_CODES,
        decoded_tnull,
        parse_tform,
        unsigned_column_dtype_names_from_header,
    )

    binary_table = str(header_map.get("XTENSION", "")).strip().upper() != "TABLE"
    name_by_idx = _column_name_index_map(header_map)
    index_by_name = {name: idx for idx, name in name_by_idx.items()}
    unsigned = unsigned_column_dtype_names_from_header(header_map)
    schema: dict[str, dict[str, Any]] = {}
    for name in columns:
        idx = index_by_name.get(name)
        if idx is None:
            continue
        meta: dict[str, Any] = {}
        tform = header_map.get(f"TFORM{idx}")
        if tform is not None:
            meta["format"] = str(tform)
        tunit = header_map.get(f"TUNIT{idx}")
        if tunit is not None:
            meta["unit"] = str(tunit)
        tdim = header_map.get(f"TDIM{idx}")
        if tdim is not None:
            meta["dim"] = str(tdim)
        tnull = header_map.get(f"TNULL{idx}")
        if (
            tnull is not None
            and binary_table
            and (parse_tform(str(tform or "")).code or "") in NON_INTEGER_TFORM_CODES
        ):
            # Not the column's: only an integer column has a TNULL, and the
            # writers refuse one on any other (_check_stored_tnull). The
            # rewrite drops the card.
            tnull = None
        if tnull is not None and _text_tnull(header_map, tnull):
            # An ASCII null string ('NULL'): the text the writer writes the
            # column's null fields as (_rewrite_table_header keeps its card).
            meta["tnull"] = str(tnull)
        elif tnull is not None:
            # Unsigned columns are read back as values (raw + TZERO); the
            # writer moves their TNULL by the same offset, so hand it over in
            # that domain too (decoded_tnull also reads a 1.3.1 value-domain
            # TNULL, which the rewrite then stores the standard way).
            convention = OFFSET_CONVENTION.get(unsigned.get(name, ""))
            meta["tnull"] = (
                decoded_tnull(tnull, tform, 1.0, convention[1]) if convention else tnull
            )
        tscal = header_map.get(f"TSCAL{idx}")
        if tscal is not None:
            meta["bscale"] = tscal
        tzero = header_map.get(f"TZERO{idx}")
        if tzero is not None:
            meta["bzero"] = tzero
        schema[name] = meta
    return schema


# Structural FITS keywords that must not be copied into rewritten table headers.
_TABLE_STRUCTURAL_SKIP_KEYS: frozenset[str] = frozenset(
    {
        "SIMPLE",
        "XTENSION",
        "BITPIX",
        "NAXIS",
        "NAXIS1",
        "NAXIS2",
        "PCOUNT",
        "GCOUNT",
        "TFIELDS",
        "CHECKSUM",
        "DATASUM",
        "EXTEND",
        "THEAP",
    }
)
# Column cards the writer re-derives from the schema; TBCOL is recomputed for
# the new ASCII-table layout.
_TABLE_COLUMN_REDERIVED: frozenset[str] = frozenset(
    {"TTYPE", "TFORM", "TUNIT", "TDIM", "TNULL", "TSCAL", "TZERO", "TBCOL"}
)
_DERIVED_CARD = re.compile(rf"({'|'.join(sorted(_TABLE_COLUMN_REDERIVED))})[1-9]\d*")


def _rewrite_table_header(
    path: str,
    hdu: int,
    header_map: dict[str, Any],
    new_columns: list[str],
    *,
    is_copy: bool = False,
) -> Any:
    """Header cards to carry onto a table rewritten with ``new_columns``.

    Typed cards from ``read_header`` (numbers stay numbers, every HISTORY /
    COMMENT line survives), minus structural keywords and the column cards
    the writer re-derives; other column-indexed cards (TDISPn, TLMINn,
    TCTYPn, ...) are renumbered by column name. If the columns are stored as
    they were (*is_copy*), those that the writer derives stay when they have
    a comment, which it does not know.
    """
    import torchfits
    from .._io_engine._write_helpers import _NO_COMMENT
    from ..fits_schema import remap_table_column_cards

    def stays(card: Any) -> bool:
        key = str(card.key).upper()
        if key in _TABLE_STRUCTURAL_SKIP_KEYS:
            return False
        match = _DERIVED_CARD.fullmatch(key)
        if match is None:
            return True
        if match.group(1) == "TNULL" and _text_tnull(header_map, card.value):
            return True  # it is no schema null
        return is_copy and not _NO_COMMENT.fullmatch(card.comment)

    return torchfits.Header(
        remap_table_column_cards(
            [card for card in torchfits.read_header(path, hdu).cards if stays(card)],
            _column_name_index_map(header_map),
            new_columns,
            drop=frozenset({"TBCOL"}),
        )
    )


def _ordered_dict_for_columns(
    columns: list[str], data_by_name: dict[str, Any]
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in columns:
        out[name] = data_by_name[name]
    return out


_BINTABLE_CELL_BYTES = {
    "L": 1,
    "B": 1,
    "I": 2,
    "J": 4,
    "K": 8,
    "A": 1,
    "E": 4,
    "D": 8,
    "C": 8,
    "M": 16,
    "P": 8,
    "Q": 16,
}


def _table_column_spans(
    header_map: dict[str, Any],
) -> dict[str, tuple[int, int]] | None:
    """``{name: (byte offset, byte width)}`` of each column in a stored row.

    Binary-table cells follow one another in TFORM order (a variable-length
    column holds its descriptor); ASCII-table fields sit at ``TBCOLn``.
    ``None`` when a column's width cannot be told from its TFORM.
    """
    import re

    from .. import fits_schema

    ascii_table = str(header_map.get("XTENSION", "")).strip().upper() == "TABLE"
    out: dict[str, tuple[int, int]] = {}
    offset = 0
    for col in fits_schema.iter_table_columns(header_map):
        info = col.tform_info
        if ascii_table:
            tbcol = header_map.get(f"TBCOL{col.index}")
            match = re.match(r"^[A-Z]\s*(\d+)", str(col.tform).strip().upper())
            if tbcol is None or match is None:
                return None
            out[col.name] = (int(tbcol) - 1, int(match.group(1)))
            continue
        code = info.code or ""
        if info.vla:
            width = _BINTABLE_CELL_BYTES[info.vla_descriptor or "P"]
        elif code == "X":
            width = (info.repeat + 7) // 8
        elif code in _BINTABLE_CELL_BYTES:
            width = info.repeat * _BINTABLE_CELL_BYTES[code]
        else:
            return None
        out[col.name] = (offset, width)
        offset += width
    return out


def _vla_cells_as_stored(path: str, hdu: int, col: Any) -> list[Any]:
    """Stored codes of a scaled variable-length column, cell by cell."""
    import torchfits

    cells = torchfits.table.read_torch(path, hdu=hdu, columns=[col.name])[col.name]
    integer = col.tform_info.code in {"B", "I", "J", "K"}
    out = []
    for cell in cells:
        phys = np.asarray(tensor_array(cell), dtype=np.float64)
        stored = (phys - (col.tzero or 0.0)) / (col.tscal or 1.0)
        if integer:
            if col.tnull is not None:
                stored = np.where(np.isnan(stored), float(col.tnull), stored)
            stored = np.rint(stored).astype(np.int64)
        out.append(stored)
    return out


def _text_tnull(header_map: dict[str, Any], tnull: Any) -> bool:
    """Whether ``tnull`` is an ASCII-table null string that is not a number."""
    ascii_table = str(header_map.get("XTENSION", "")).strip().upper() == "TABLE"
    return ascii_table and _numeric_ascii_tnull(tnull) is None


def _numeric_ascii_tnull(tnull: Any) -> float | None:
    """An ASCII-table ``TNULL`` as a number, or None when it is other text."""
    if tnull is None:
        return None
    try:
        return float(str(tnull).strip())
    except ValueError:
        return None


def _scaled_columns_as_stored(
    path: str, hdu: int, header_map: dict[str, Any]
) -> dict[str, Any]:
    """Stored (pre-TSCAL/TZERO) cells of every scaled numeric column.

    A rewrite hands its columns back to ``write``, whose schema
    ``bscale``/``bzero`` describe stored values; passing the decoded physical
    values scaled them a second time. Binary-table cells are read from the
    file as-is; ASCII-table cells are recovered by inverting the scaling.
    Unsigned-convention columns are left to the unsigned write path.
    """
    from .. import fits_schema

    unsigned = fits_schema.unsigned_column_dtype_names_from_header(header_map)
    ascii_table = str(header_map.get("XTENSION", "")).strip().upper() == "TABLE"
    columns = list(fits_schema.iter_table_columns(header_map))
    all_scaled = [
        col
        for col in columns
        if col.name not in unsigned
        and col.tform_info.code in {"B", "I", "J", "K", "E", "D", "F"}
        and ((col.tscal or 1.0) != 1.0 or (col.tzero or 0.0) != 0.0)
    ]
    scaled = [col for col in all_scaled if not col.tform_info.vla]
    out: dict[str, Any] = {}
    # Variable-length cells live in the heap: recover their stored integers
    # by inverting the scaling of the decoded cells, as for ASCII columns.
    for col in all_scaled:
        if col.tform_info.vla:
            out[col.name] = _vla_cells_as_stored(path, hdu, col)
    if not scaled:
        return out

    if ascii_table:
        import torchfits

        for col in scaled:
            read = torchfits.table.read_torch(path, hdu=hdu, columns=[col.name])
            phys = tensor_array(read[col.name]).astype(np.float64)
            stored = (phys - (col.tzero or 0.0)) / (col.tscal or 1.0)
            if col.tform_info.code == "I":
                # An ASCII TNULL is the text of an undefined field ('NULL',
                # '*'); only a numeric one can stand in for NaN here.
                tnull = _numeric_ascii_tnull(col.tnull)
                if tnull is not None:
                    stored = np.where(np.isnan(stored), tnull, stored)
                if not np.isnan(stored).any():
                    stored = np.rint(stored).astype(np.int64)
            out[col.name] = stored
        return out

    nrows = int(header_map.get("NAXIS2", 0) or 0)
    width = int(header_map.get("NAXIS1", 0) or 0)
    offsets: dict[str, int] = {}
    offset = 0
    for col in columns:
        offsets[col.name] = offset
        code = col.tform_info.code or ""
        repeat = col.tform_info.repeat
        if col.tform_info.vla:
            offset += _BINTABLE_CELL_BYTES[col.tform_info.vla_descriptor or "P"]
        elif code == "X":
            offset += (repeat + 7) // 8
        else:
            offset += repeat * _BINTABLE_CELL_BYTES.get(code, 0)
    from .._io_engine._hdu_splice import hdu_byte_spans, open_fits_bytes

    # Offsets are into the FITS byte stream, which for x.fits.gz is the
    # decompressed one: read through the same opener, not the raw file.
    data_start = hdu_byte_spans(path)[hdu][1]
    nbytes = nrows * width
    with open_fits_bytes(path) as fh:
        fh.seek(data_start)
        raw = fh.read(nbytes)
    if len(raw) != nbytes:
        raise OSError(f"{path}: table HDU {hdu} data is truncated")
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(nrows, width)
    big_endian = {"B": "u1", "I": ">i2", "J": ">i4", "K": ">i8", "E": ">f4", "D": ">f8"}
    for col in scaled:
        dtype = np.dtype(big_endian[col.tform_info.code or ""])
        repeat = col.tform_info.repeat
        start = offsets[col.name]
        cells = np.ascontiguousarray(rows[:, start : start + repeat * dtype.itemsize])
        values = cells.view(dtype).astype(dtype.newbyteorder("="))
        out[col.name] = values.reshape(nrows) if repeat == 1 else values
    return out


# A table with fewer bytes than this is read and written as a whole.
_LARGE_TABLE = 1 << 20


def _put_column(
    path: str,
    hdu: int,
    header_map: dict[str, Any],
    columns: list[str],
    new_columns: list[str],
    column: dict[str, Any],
    schema: dict[str, dict[str, Any]],
    table_type: str,
) -> None:
    """Rewrite the table at *hdu* with the one *column* (its name and its
    values) put in, as the *new_columns* of the *schema*; all other columns
    keep what they hold."""
    from ._mutation_coerce import _mutation_cache_barrier

    _mutation_cache_barrier(path)
    if not _put_column_by_bytes(
        path, hdu, header_map, columns, new_columns, column, schema, table_type
    ):
        _put_column_by_values(
            path, hdu, header_map, columns, new_columns, column, schema, table_type
        )
    _mutation_cache_barrier(path)


def _put_column_by_values(
    path: str,
    hdu: int,
    header_map: dict[str, Any],
    columns: list[str],
    new_columns: list[str],
    column: dict[str, Any],
    schema: dict[str, dict[str, Any]],
    table_type: str,
    *,
    is_copy: bool = False,
) -> None:
    """:func:`_put_column` for any table: every column is read, and written
    again. *is_copy*: nobody sees the file, so its checksums can stay wrong."""
    from ._mutation_coerce import _read_table_for_rewrite

    header = _rewrite_table_header(path, hdu, header_map, new_columns)
    data = _read_table_for_rewrite(path, hdu, columns)
    data.update(_scaled_columns_as_stored(path, hdu, header_map))
    data.update(column)
    has_checksums = "CHECKSUM" in header_map or "DATASUM" in header_map
    _rewrite_table_hdu_with_schema(
        path,
        hdu,
        _ordered_dict_for_columns(new_columns, data),
        schema,
        header,
        table_type,
        restamp_checksums=has_checksums and not is_copy,
        source_ttypes=_synthesized_column_ttypes(header_map),
    )


def _put_column_by_bytes(
    path: str,
    hdu: int,
    header_map: dict[str, Any],
    columns: list[str],
    new_columns: list[str],
    column: dict[str, Any],
    schema: dict[str, dict[str, Any]],
    table_type: str,
) -> bool:
    """:func:`_put_column` for a large binary table without a heap: the cells
    of the other columns are copied as they are, in one pass over the rows.
    False: this is another table, and nothing has happened.

    The new header is the one that :func:`_put_column_by_values` gives to a
    table of the first row alone.
    """
    from torchfits import _native

    from .._compression import sniff
    from .._io_engine._file_ops import scratch_folder
    from .._io_engine._hdu_splice import (
        FITS_BLOCK,
        Piece,
        _header_cards,
        _int_card,
        publish_spliced,
        scan_hdus,
        with_integer_cards,
    )
    from ..fits_schema import parse_tform

    ((name, values),) = column.items()
    rows = int(header_map.get("NAXIS2", 0) or 0)
    width = int(header_map.get("NAXIS1", 0) or 0)
    spans = _table_column_spans(header_map) if table_type == "binary" else None
    if (
        rows * width < _LARGE_TABLE
        or int(header_map.get("PCOUNT", 0) or 0) != 0
        or spans is None
        or list(spans) != columns
        or not isinstance(values, (np.ndarray, list))
        or getattr(values, "dtype", None) == np.object_
        or len(values) != rows
        or any(parse_tform(str(meta.get("format", ""))).vla for meta in schema.values())
        or sniff(path) is not None
    ):
        return False
    start, data, end, raw = scan_hdus(path)[hdu]
    with scratch_folder("torchfits-column-") as scratch:
        first = os.path.join(scratch, "first.fits")
        alone = os.path.join(scratch, "alone.fits")
        _write_single_table(
            alone,
            column,
            schema={name: schema[name]},
            header=None,
            overwrite=False,
            extname=None,
            table_type=table_type,
            quantize=None,
            checksum=False,
            checked=True,
        )
        primary, (_start, cells, _end, new_raw) = scan_hdus(alone)
        new_width = _int_card(_header_cards(new_raw), "NAXIS1")
        padding = bytes(-width % FITS_BLOCK)
        _native.assemble_file(
            first,
            [
                primary[3],
                with_integer_cards(raw, NAXIS2=1),
                (path, data, data + width),
                padding,
            ],
        )
        _put_column_by_values(
            first,
            1,
            header_map,
            columns,
            new_columns,
            {name: values[:1]},
            schema,
            table_type,
            is_copy=True,
        )
        new_header = scan_hdus(first)[1][3]
        at = new_columns.index(name)
        before = spans[columns[at]][0] if at < len(columns) else width
        behind = before + (spans[name][1] if name in spans else 0)
        total = width - (behind - before) + new_width
        if _int_card(_header_cards(new_header), "NAXIS1") != total:
            return False
        taken = [(0, 0, before), (1, 0, new_width), (0, behind, width - behind)]
        tables = [(path, data, width), (alone, cells, new_width)]
        pieces: list[Piece] = [
            (path, 0, start),
            with_integer_cards(new_header, NAXIS2=rows),
            (rows, tables, [part for part in taken if part[2]]),
            bytes(-rows * total % FITS_BLOCK),
            (path, end, None),
        ]
        has_checksums = "CHECKSUM" in header_map or "DATASUM" in header_map
        publish_spliced(path, pieces, restamp=[hdu] if has_checksums else [])
    return True


def _rewrite_table_hdu_with_schema(
    path: str,
    target_hdu: int,
    data: dict[str, Any],
    schema: dict[str, dict[str, Any]],
    header: dict[str, Any],
    table_type: str,
    *,
    restamp_checksums: bool = False,
    source_ttypes: dict[str, str | None] | None = None,
) -> None:
    """Splice a rewritten table over HDU ``target_hdu`` of ``path``.

    ``source_ttypes`` maps the ``COL<i>`` read names of columns with no, an
    empty or a repeated ``TTYPE`` to that original card value (``None`` when
    absent); see ``_synthesized_column_ttypes``. Such a column keeps its
    original card while it keeps its position; a column that moved is written
    with its old read name as ``TTYPE`` so the name a read returns does not
    change under the caller.
    """
    from .._io_engine._hdu_splice import Piece, hdu_byte_spans, publish_spliced
    from .._io_engine._write_helpers import _delete_header_key_if_supported

    # Stage the single-HDU file in a temp path. The new HDU's bytes are
    # then spliced in place of the old ones: decoding the table back into a
    # TableHDU for replace_hdu stored scaled columns as float and dropped
    # their TSCAL/TZERO, and re-encoded every other HDU of the file.
    tmp = tempfile.NamedTemporaryFile(suffix=".fits", delete=False)
    tmp_path = tmp.name
    tmp.close()
    try:
        # The column writes checked (and warned about) their values.
        _write_single_table(
            tmp_path,
            data,
            schema=schema,
            header=None,
            overwrite=True,
            extname=None,
            table_type=table_type,
            quantize=None,
            checksum=False,
            checked=True,
        )
        # Replayed card by card: the mapping write path re-emits HISTORY and
        # COMMENT as valued cards and collapses repeated lines.
        _write_header_cards_if_supported(tmp_path, 1, header)
        if "EXTNAME" not in header:
            _delete_header_key_if_supported(tmp_path, 1, "EXTNAME")
        for pos, col_name in enumerate(data, start=1):
            if col_name not in (source_ttypes or {}) or col_name != f"COL{pos}":
                continue
            original = (source_ttypes or {})[col_name]
            if original is None:
                _delete_header_key_if_supported(tmp_path, 1, f"TTYPE{pos}")
            else:
                _write_header_cards_if_supported(tmp_path, 1, {f"TTYPE{pos}": original})
        new_start, _new_data, new_end = hdu_byte_spans(tmp_path)[1]
        spans = hdu_byte_spans(path)
        old_start, _old_data, old_end = spans[target_hdu]
        pieces: list[Piece] = [
            (path, 0, old_start),
            (tmp_path, new_start, new_end),
            (path, old_end, None),
        ]
        publish_spliced(
            path,
            pieces,
            restamp=[target_hdu] if restamp_checksums else [],
        )
    finally:
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass
        except OSError as exc:
            # The rewrite itself succeeded (or its error is propagating);
            # a stray temp file is worth a warning, not a failure.
            _log.warning(
                "table rewrite: could not remove temp file %r: %s", tmp_path, exc
            )


_TABLES = frozenset({"BINARY_TABLE", "ASCII_TABLE"})


def _resolve_table_hdu_index_and_columns(
    path: str, hdu: Any, *, in_place: bool = False
) -> tuple[int, dict[str, Any], list[str], dict[str, str]]:
    """Resolve table HDU index + column metadata for write/mutation/read helpers.
    With *in_place*, a file that is compressed as a whole is an error.

    Lives in ``_table.write`` (not ``_table.read``) so ``read`` / ``mutation``
    can import it without a write↔read cycle. Keep it here; do not move to
    ``read.py``.
    """
    from torchfits import _native

    from .._io_engine.paths import guard_fits_path

    guard_fits_path(path)
    handle = call_with_lookup(path, None, _native.FitsFile, path)
    try:
        if in_place and handle.is_packed():
            raise ValueError(f"a table in {path} cannot be edited in place")
        num_hdus = handle.num_hdus()
        if num_hdus <= 0:
            raise RuntimeError(f"No HDUs found in '{path}'")

        target_idx: int | None = None
        if isinstance(hdu, int):
            target_idx = hdu
        elif isinstance(hdu, str):
            if not hdu.strip():
                raise ValueError("hdu name cannot be empty")
            try:
                target_idx = handle.find_table(hdu)
            except RuntimeError:
                pass  # there is none
            if target_idx is None or handle.hdu_type(target_idx) not in _TABLES:
                raise HDUNotFoundError(
                    f"Table HDU {hdu!r} not found in {path} ({num_hdus} HDUs). "
                    f"{_native.names_of_hdus(path)}",
                    hdu=hdu,
                    path=path,
                    n_hdus=num_hdus,
                )
        else:
            raise TypeError("hdu must be an int index or EXTNAME string")

        if target_idx is None or target_idx < 0 or target_idx >= num_hdus:
            raise HDUNotFoundError.for_request(path, hdu, num_hdus)

        hdu_type = handle.hdu_type(target_idx)
        if hdu_type not in _TABLES:
            raise ValueError(f"HDU {target_idx} is not a table (type={hdu_type})")

        header_map = handle.header_values(target_idx)
        info = handle.table_info(target_idx)
        columns = info["colnames"]
        return target_idx, header_map, columns, dict(zip(columns, info["tforms"]))
    finally:
        try:
            handle.close()
        except Exception as exc:
            _log.warning("table write: failed to close handle for %r: %s", path, exc)
