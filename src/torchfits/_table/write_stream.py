"""Incremental FITS table writes: ``table.writer()`` and ``table.write()`` of batches.

A stream of record batches (Arrow batches or tables, column dicts, or
dataframes) is written into one table HDU of a new file without ever holding
more than one batch. The file is built under a temp name next to the target
and published only when the stream completes; any failure (a bad batch, an
exception in the producer, an IO error) leaves an existing destination
byte-identical and no partial file behind.

The first batch with rows fixes the FITS layout -- column names and order,
TFORM (including string widths), TSCAL/TZERO/TNULL -- exactly as the one-shot
``table.write`` would lay it out for that batch, unless ``schema=`` pins it.
Later batches must match: same names in the same order, values safely
castable to the first batch's dtypes, and strings that fit the fixed width.

``append=True`` adds the table as a new HDU after the last HDU of an existing
file: the table is built in a scratch file and the destination is replaced
atomically by its old bytes followed by the new HDU. ``quantize=`` packs float
columns to int16 with the scale the first batch's robust range gives, and an
integer column with nulls in the first batch gets an automatic TNULL.
"""

from __future__ import annotations

import abc
import os
import re
from collections.abc import Iterable, Mapping
from typing import Any, Callable, NoReturn, Optional, Self

__all__ = ["TableWriter", "is_batch_stream", "write_batches"]

_EMPTY_STREAM = (
    "no batches were written: an empty stream with no schema cannot define the "
    "table layout"
)


def _raise_tnull_exhausted(name: str, typ: Any) -> NoReturn:
    raise ValueError(
        f"column {name!r} has null values and uses every {typ} value; "
        f"pass schema={{{name!r}: {{'tnull': <sentinel>}}}} or a wider type"
    )


class _Abandoned(Exception):
    """Internal: the stream was abandoned, so the temp file is discarded."""


def is_batch_stream(data: Any) -> bool:
    """True for inputs ``table.write`` streams instead of materializing.

    A ``pyarrow.RecordBatchReader``, a generator/iterator, or a list/tuple of
    batches. Mappings, table/dataframe objects and arrays are single tables.
    """
    if isinstance(data, (Mapping, str, bytes)):
        return False
    if hasattr(data, "read_next_batch"):
        return True
    if any(hasattr(data, a) for a in ("column_names", "colnames", "columns")):
        return False
    if hasattr(data, "__array__") or hasattr(data, "__dlpack__"):
        return False
    return isinstance(data, Iterable)


def _is_string_list(values: Any) -> bool:
    return any(isinstance(v, (str, bytes)) for v in values) and all(
        v is None or isinstance(v, (str, bytes)) for v in values
    )


def _canonical_column(value: Any) -> Any:
    """One batch column as a numpy array, or a list for string / VLA cells."""
    import numpy as np
    import torch

    if isinstance(value, torch.Tensor):
        value = value.detach()
        if value.device.type != "cpu":
            value = value.cpu()
        return value.numpy()
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, (list, tuple)):
        items = list(value)
        if any(isinstance(v, (list, tuple, np.ndarray, torch.Tensor)) for v in items):
            # A sequence of arrays is a VLA column for table.write even when
            # every cell has the same length; lay it out the same way.
            return items
        if items and not _is_string_list(items):
            try:
                arr = np.asarray(items)
            except ValueError:
                return items
            if arr.dtype != np.object_:
                return arr
        return items
    if isinstance(value, (str, bytes)):
        return [value]
    return np.asarray(value)


def _column_kind(value: Any) -> tuple[Any, ...]:
    """``("num", dtype, cell_shape)``, ``("str",)`` or ``("vla",)``."""
    import numpy as np

    if isinstance(value, np.ndarray):
        if value.dtype.kind in "US":
            return ("str",)
        if value.dtype == np.object_:
            return ("str",) if _is_string_list(value.tolist()) else ("vla",)
        return ("num", value.dtype, tuple(value.shape[1:]))
    return ("str",) if _is_string_list(value) else ("vla",)


def _all_null_logical(name: str, value: Any, cell: tuple[int, ...]) -> Any:
    """*value* as logical nulls of cell shape *cell* when it is a list or
    object array of nulls only, else unchanged."""
    import numpy as np

    from .._io_engine._write_helpers import _is_null, logical_nulls

    if isinstance(value, np.ndarray) and value.dtype != np.object_:
        return value
    if not isinstance(value, (list, tuple, np.ndarray)) or not len(value):
        return value
    if not all(_is_null(item) for item in value):
        return value
    shape = (len(value), *cell)
    return logical_nulls(np.zeros(shape, dtype=bool), np.ones(shape, dtype=bool))


def _column_len(value: Any) -> int:
    import numpy as np

    if isinstance(value, np.ndarray):
        return 1 if value.ndim == 0 else int(value.shape[0])
    return len(value)


def _string_width(tform: str, ascii_table: bool) -> int:
    """Characters a string column's TFORM holds ('20A' binary, 'A20' ASCII)."""
    text = str(tform).strip().upper()
    match = re.match(r"^A(\d+)", text) if ascii_table else re.match(r"^(\d*)A", text)
    if match is None:
        return 1
    return int(match.group(1) or 1)


class TableWriter(abc.ABC):
    """Incremental FITS table writer returned by :func:`torchfits.table.writer`.

    The public type of every ``table.writer()`` result, plain or
    ``compress=``. Call :meth:`write` once per batch, then :meth:`close` (or
    use it as a context manager: ``close()`` on a clean exit, ``abort()`` on
    an exception). Nothing appears at ``path`` until :meth:`close` succeeds;
    :meth:`abort`, an exception inside the ``with`` block, or a failed
    :meth:`write` discard the stream and leave ``path`` untouched.
    """

    @property
    @abc.abstractmethod
    def path(self) -> str:
        """The destination file."""

    @property
    @abc.abstractmethod
    def num_rows(self) -> int:
        """Rows written so far (after :meth:`close`, the published table's)."""

    @property
    @abc.abstractmethod
    def closed(self) -> bool:
        """``True`` once :meth:`close` or :meth:`abort` has run."""

    @property
    @abc.abstractmethod
    def hdu(self) -> int:
        """Index of the table HDU in the published file."""

    @abc.abstractmethod
    def write(self, batch: Any) -> None:
        """Append one batch; a batch that cannot be written abandons the stream."""

    @abc.abstractmethod
    def close(self) -> None:
        """Finish the table and publish ``path`` atomically."""

    @abc.abstractmethod
    def abort(self) -> None:
        """Discard the stream: nothing is published and ``path`` is untouched."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None:
            self.abort()
        else:
            self.close()


class _StreamTableWriter(TableWriter):
    """The plain (uncompressed) :class:`TableWriter`: one native table stream."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        schema: Optional[dict[str, dict[str, Any]]] = None,
        header: Optional[Mapping[str, Any]] = None,
        extname: Optional[str] = None,
        overwrite: bool = False,
        checksum: bool = False,
        table_type: str = "binary",
        quantize: Any = None,
        append: bool = False,
    ) -> None:
        from .._io_engine._file_ops import _sibling_temp_path, atomic_write_target
        from .._io_engine._write_helpers import _write_boundary_header
        from .._io_engine.paths import guard_write_path

        self._closed = True  # until the temp target is set up
        path = os.fspath(path)
        guard_write_path(path)
        if str(path).rstrip().lower().endswith(".bz2"):
            raise ValueError(
                "Writing bzip2-wrapped FITS files ('.bz2') is not supported; "
                "use compress='BZIP2_1' for tile compression inside the file."
            )
        kind = str(table_type).lower().strip()
        if kind not in {"binary", "ascii"}:
            raise ValueError("table_type must be 'binary' or 'ascii'")
        if schema is not None and not isinstance(schema, dict):
            raise TypeError("schema must be a dictionary when provided")
        if os.path.isdir(path):
            raise IsADirectoryError(path)
        if append and overwrite:
            raise ValueError(
                "append=True adds a table HDU to the existing file and "
                "overwrite=True replaces it; pass only one"
            )
        if quantize is not None and quantize is not False and kind == "ascii":
            raise ValueError("quantize= is only supported for binary tables")
        if quantize is not None and quantize is not False:
            from .._io_engine.quantize import parse_table_quantize_spec

            if not isinstance(quantize, Mapping):
                parse_table_quantize_spec(quantize, [])  # type errors now
        # Appending to a file that does not exist yet creates it.
        append = bool(append) and os.path.exists(path)
        if append and not os.access(path, os.W_OK):
            raise PermissionError(f"Cannot append to read-only FITS file: {path}")
        if not overwrite and not append and os.path.exists(path):
            raise FileExistsError(
                f"File '{path}' already exists. Use overwrite=True to overwrite."
            )
        hdr: Any = header
        if extname is not None:
            hdr = dict(header or {})
            hdr["EXTNAME"] = str(extname)
        self._path = path
        self._ascii = kind == "ascii"
        self._table_type = kind
        self._schema = (
            {str(k): dict(v or {}) for k, v in schema.items()} if schema else None
        )
        if kind == "ascii":
            from .._io_engine._write_helpers import _ascii_table_header

            hdr = _ascii_table_header(hdr)
        self._header = _write_boundary_header(hdr) if hdr else None
        self._checksum = bool(checksum)
        self._user_schema = schema is not None
        self._quantize = None if quantize is False else quantize
        # name -> (scale, zero, lo, hi, keep_zero), fixed by the first batch.
        self._qparams: Optional[dict[str, tuple[float, float, float, float, bool]]] = (
            None
        )
        # Integer columns whose nulls are stored as a TNULL this writer chose.
        self._auto_tnull: dict[str, int] = {}
        self._native: Any = None
        self._columns: Optional[list[str]] = None
        self._kinds: dict[str, tuple[Any, ...]] = {}
        self._widths: dict[str, int] = {}
        self._pending_empty: Optional[dict[str, Any]] = None
        self._append_hdu = append
        self._hdu = 1
        self._rows_published = 0
        self._target: Any = None
        if append:
            # The new HDU is built in a scratch file next to the target; the
            # target is replaced by its own bytes plus that HDU at close.
            self._temp = _sibling_temp_path(os.path.realpath(path))
        else:
            self._target = atomic_write_target(path, overwrite)
            self._temp = self._target.__enter__()
        self._closed = False

    # -- public API ----------------------------------------------------------

    @property
    def path(self) -> str:
        return self._path

    @property
    def num_rows(self) -> int:
        """Rows written so far (after :meth:`close`, the published table's)."""
        if self._native is not None:
            return int(self._native.num_rows)
        return self._rows_published

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def hdu(self) -> int:
        """Index of the table HDU in the published file (1 for a new file;
        known once the writer has closed when appending)."""
        return self._hdu

    def write(self, batch: Any) -> None:
        """Append one batch: a ``pyarrow.RecordBatch`` / ``Table``, a column
        dict as ``table.write`` accepts, or a pandas/polars/astropy table.

        A batch that cannot be written raises and abandons the whole stream.
        """
        self._check_open()
        try:
            self._write(batch)
        except BaseException:
            self.abort()
            raise

    def close(self) -> None:
        """Finish the table (NAXIS2, checksums) and publish it at ``path``."""
        if self._closed:
            return
        from .._io_engine._file_ops import (
            _invalidate_path_caches,
            _invalidate_written_target,
        )

        try:
            if self._native is None:
                if self._pending_empty is None:
                    raise ValueError(_EMPTY_STREAM)
                self._begin(self._pending_empty)
            self._native.close()
            if self._checksum:
                if self._append_hdu:
                    # Only the new HDU: the file's own HDUs are copied as
                    # they are.
                    from .._io_engine.checksum_api import write_checksums

                    write_checksums(self._temp, hdu=1)
                else:
                    from .._io_engine.write_api import _write_all_checksums

                    _write_all_checksums(self._temp)
            _invalidate_path_caches(self._temp)
            if self._append_hdu:
                self._publish_appended()
        except BaseException:
            self.abort()
            raise
        self._rows_published = int(self._native.num_rows)
        self._closed = True
        self._native = None
        if self._append_hdu:
            self._remove_scratch()
            return
        self._target.__exit__(None, None, None)
        # After the rename, never before: see atomic_write_target.
        _invalidate_written_target(self._path)

    def _publish_appended(self) -> None:
        """Replace the target by its HDUs followed by the new table HDU."""
        from .._io_engine._hdu_splice import publish_spliced, scan_hdus

        existing = scan_hdus(self._path)
        if not existing:
            raise ValueError(f"'{self._path}' holds no FITS HDU to append to")
        scratch = scan_hdus(self._temp)
        publish_spliced(
            self._path,
            [(self._path, 0, existing[-1][2]), (self._temp, scratch[1][0], None)],
        )
        self._hdu = len(existing)

    def _remove_scratch(self) -> None:
        try:
            os.unlink(self._temp)
        except FileNotFoundError:
            pass

    def abort(self) -> None:
        """Discard the stream: nothing is published and ``path`` is untouched."""
        if self._closed:
            return
        self._closed = True
        self._native = None  # closes the handle; the file is discarded anyway
        try:
            from .._io_engine._file_ops import _invalidate_path_caches

            _invalidate_path_caches(self._temp)
        finally:
            if self._append_hdu:
                self._remove_scratch()
            else:
                self._target.__exit__(_Abandoned, _Abandoned(), None)

    def __del__(self) -> None:
        try:
            self.abort()
        except Exception:
            pass  # finalizer: exceptions here are only printed as noise

    # -- internals -------------------------------------------------------------

    def _check_open(self) -> None:
        if self._closed:
            raise ValueError("TableWriter is closed")

    def _user_tnull(self, name: str) -> Any:
        meta = (self._schema or {}).get(name) or {}
        for key in ("tnull", "null"):
            if meta.get(key) is not None:
                return meta[key]
        return None

    def _null_sentinel(self, name: str, col: Any) -> int:
        """TNULL for the nulls of integer Arrow column ``col``.

        The schema's ``tnull`` when given; else the one this writer chose for
        the column; else (first batch only) a new one: the dtype's most
        negative value (largest for unsigned types), or the other extreme,
        or a value just outside the batch's range -- the first that no
        non-null value of the batch uses.
        """
        import numpy as np
        import pyarrow as pa
        import pyarrow.compute as pc

        tnull = self._known_tnull(name)
        if tnull is not None:
            return tnull
        info = np.iinfo(col.type.to_pandas_dtype())
        bounds = pc.min_max(col)
        lo, hi = bounds["min"].as_py(), bounds["max"].as_py()
        extremes = (info.max, info.min) if info.min == 0 else (info.min, info.max)
        candidates = list(extremes)
        if lo is not None:
            candidates += [lo - 1, hi + 1]
        for value in candidates:
            if not info.min <= value <= info.max:
                continue
            # A typed scalar: pyarrow cannot infer one for ints past int64
            # (a uint64 column's extremes).
            probe = pa.scalar(int(value), type=col.type)
            if lo is None or not pc.any(pc.equal(col, probe)).as_py():
                self._auto_tnull[name] = int(value)
                return int(value)
        if info.bits <= 16:
            used = np.unique(col.drop_null().to_numpy())
            free = np.setdiff1d(np.arange(info.min, info.max + 1, dtype=np.int64), used)
            if free.size:
                self._auto_tnull[name] = int(free[0])
                return int(free[0])
        _raise_tnull_exhausted(name, col.type)

    def _known_tnull(self, name: str) -> Optional[int]:
        """The TNULL of column *name*: the schema's, else the one this writer
        chose; ``None`` while the first batch can still choose one."""
        tnull = self._user_tnull(name)
        if tnull is not None:
            return int(tnull)
        if name in self._auto_tnull:
            return self._auto_tnull[name]
        if self._native is not None:
            raise ValueError(
                f"column {name!r} has null values but no TNULL: its first batch "
                "had no nulls, so the column was laid out without one; pass "
                f"schema={{{name!r}: {{'tnull': <sentinel>}}}} to store them"
            )
        return None

    def _fill_vector_nulls(self, name: str, col: Any) -> Any:
        """A vector / N-D numeric column's nulls, stored as ``table.write`` does:
        NaN for floats, a TNULL for integers -- the schema's, or the one this
        writer chose from the first batch with nulls."""
        import pyarrow as pa

        from ._cell_shape import _has_nulls, fill_cell_nulls

        if not _has_nulls(pa, col):
            return col
        inner = col.type
        while pa.types.is_fixed_size_list(inner):
            inner = inner.value_type
        if pa.types.is_floating(inner):
            return fill_cell_nulls(pa, col)[0]
        if not pa.types.is_integer(inner):
            return col  # booleans and strings: handled by the generic path
        tnull = self._known_tnull(name)
        filled, sentinel = fill_cell_nulls(pa, col, tnull)
        if filled is col:
            _raise_tnull_exhausted(name, inner)
        if tnull is None and sentinel is not None:
            self._auto_tnull[name] = int(sentinel)
        return filled

    def _check_auto_tnull(self, name: str, values: Any) -> None:
        """A value equal to an automatic TNULL would read back as null."""
        import numpy as np

        tnull = self._auto_tnull.get(name)
        if tnull is None:
            return
        if hasattr(values, "type"):  # Arrow array: compare the non-null values
            import pyarrow as pa
            import pyarrow.compute as pc

            if pa.types.is_fixed_size_list(values.type):
                if isinstance(values, pa.ChunkedArray):
                    values = values.combine_chunks()
                while pa.types.is_fixed_size_list(values.type):
                    values = values.flatten()  # vector cells: every element

            try:
                probe = pa.scalar(int(tnull), type=values.type)
            except (OverflowError, pa.ArrowInvalid):
                return  # the column's type cannot hold the sentinel at all
            hit = bool(pc.any(pc.equal(values, probe)).as_py())
        else:
            arr = np.asarray(values)
            hit = arr.dtype.kind in "iu" and bool((arr == tnull).any())
        if hit:
            raise ValueError(
                f"column {name!r} holds the value {tnull}, which this stream "
                "chose as the column's TNULL from the first batch (it would read "
                f"back as null); pass schema={{{name!r}: {{'tnull': <sentinel>}}}} "
                "with a value the column never holds"
            )

    def _batch_columns(self, batch: Any) -> dict[str, Any]:
        from .._io_engine._write_helpers import encode_logical_nulls

        return encode_logical_nulls(self._raw_batch_columns(batch))

    def _raw_batch_columns(self, batch: Any) -> dict[str, Any]:
        if hasattr(batch, "column_names") and hasattr(batch, "column"):
            return self._arrow_columns(batch)
        if isinstance(batch, Mapping):
            out = {str(k): _canonical_column(v) for k, v in batch.items()}
        else:
            from .._io_engine._write_helpers import _normalize_table_input

            cols = _normalize_table_input(batch)
            if not isinstance(cols, dict):
                raise TypeError(
                    "each batch must be a pyarrow RecordBatch/Table, a column "
                    f"dictionary, or a dataframe; got {type(batch).__name__}"
                )
            out = {str(k): _canonical_column(v) for k, v in cols.items()}
        for name, value in out.items():
            self._check_auto_tnull(name, value)
        return out

    def _arrow_columns(self, batch: Any) -> dict[str, Any]:
        """Arrow batch -> columns, with the one-shot writer's null handling.

        Float nulls become NaN and string nulls blank, as ``table.write``
        writes them. An integer column cannot widen to float mid-stream the
        way the one-shot writer widens it, so its nulls are stored as a TNULL
        sentinel: the one ``schema=`` gives, or one chosen from the first
        batch (``_null_sentinel``); boolean nulls have no stored form at all.
        """
        import numpy as np
        import pyarrow as pa
        import pyarrow.compute as pc

        from .._io_engine._write_helpers import _arrow_column_values

        names = [str(n) for n in batch.column_names]
        if len(set(names)) != len(names):
            raise ValueError(f"batch has duplicate column names: {names}")
        out: dict[str, Any] = {}
        for i, name in enumerate(names):
            col = batch.column(i)
            typ = col.type
            if pa.types.is_fixed_size_list(typ):
                self._check_auto_tnull(name, col)
                col = self._fill_vector_nulls(name, col)
            elif pa.types.is_integer(typ):
                self._check_auto_tnull(name, col)
                if col.null_count:
                    tnull = self._null_sentinel(name, col)
                    col = pc.fill_null(col, pa.scalar(int(tnull), type=typ))
            if len(col) == 0 and (
                pa.types.is_string(typ)
                or pa.types.is_large_string(typ)
                or pa.types.is_binary(typ)
                or pa.types.is_large_binary(typ)
            ):
                out[name] = np.array([], dtype="S1")
                continue
            out[name] = _canonical_column(
                _arrow_column_values(col, batch.schema.field(i))
            )
        return out

    def _write(self, batch: Any) -> None:
        cols = self._batch_columns(batch)
        names = list(cols)
        if not names:
            raise ValueError("a batch must have at least one column")
        expected = self._columns or (
            list(self._pending_empty) if self._pending_empty is not None else None
        )
        if expected is not None and names != expected:
            raise ValueError(
                f"batch columns {names} do not match the table's columns {expected}"
            )
        lengths = {_column_len(v) for v in cols.values()}
        if len(lengths) != 1:
            raise ValueError("batch columns have different lengths")
        nrows = lengths.pop()
        if self._quantize is not None and nrows:
            cols = self._quantize_columns(cols)
        if self._native is None:
            if nrows == 0:
                # Zero-row batches (a filtered scan yields them) do not fix
                # the layout; they only define it if no row ever arrives.
                self._pending_empty = cols
                return
            self._begin(cols)
            return
        if nrows:
            self._append(cols)

    def _quantize_columns(self, cols: dict[str, Any]) -> dict[str, Any]:
        """Float columns selected by ``quantize=`` as int16 codes.

        The first batch with rows fixes each column's TSCAL/TZERO from its
        robust range (exactly as ``table.write(quantize=)`` packs that batch);
        later batches are packed with the same scale, values outside the
        first batch's range clipped to it. Non-finite values are stored as
        TNULL = -32767, which every quantized column of a stream declares.
        """
        import numpy as np
        import torch

        from .._io_engine._write_helpers import QuantizeError, _unsigned_table_tform
        from .._io_engine.quantize import (
            BLANK_CODE,
            _pack_codes,
            parse_table_quantize_spec,
            quantize_int16_robust,
        )

        out = dict(cols)
        if self._qparams is None:
            # dtype probes only: Arrow-backed arrays are read-only, which
            # torch.as_tensor warns about.
            probes = {
                name: np.empty(0, dtype=v.dtype) if isinstance(v, np.ndarray) else v
                for name, v in cols.items()
            }
            per_col = parse_table_quantize_spec(self._quantize, list(cols), data=probes)
            if not per_col:
                raise QuantizeError(
                    f"quantize={self._quantize!r} requested but no table column "
                    "qualifies for packing (only floating-point columns can be "
                    "quantized)"
                )
            params: dict[str, tuple[float, float, float, float, bool]] = {}
            schema = {str(k): dict(v or {}) for k, v in (self._schema or {}).items()}
            for name, opts in per_col.items():
                values = torch.as_tensor(np.require(cols[name], requirements="W"))
                if values.numel() and not bool(torch.isfinite(values).any()):
                    raise QuantizeError(
                        f"quantize=: column {name!r} has no finite value in the "
                        "first batch, which fixes the column's scale for the "
                        "whole stream; start the stream with a batch holding "
                        "finite values, or leave the column out of quantize="
                    )
                packed = quantize_int16_robust(
                    values, lo_q=opts.lo_q, hi_q=opts.hi_q, keep_zero=opts.keep_zero
                )
                if packed.hi <= packed.lo:
                    import warnings

                    warnings.warn(
                        f"quantize=: column {name!r} holds a single value "
                        f"({packed.lo:g}) in the first batch, which fixes the "
                        "column's scale for the whole stream: every later value "
                        f"is stored as {packed.lo:g}. Start the stream with a "
                        "representative batch, or leave the column out of "
                        "quantize=",
                        UserWarning,
                        stacklevel=4,
                    )
                params[name] = (
                    packed.scale,
                    packed.zero,
                    packed.lo,
                    packed.hi,
                    opts.keep_zero,
                )
                codes = packed.codes.numpy()
                out[name] = codes
                meta = schema.setdefault(name, {})
                meta["format"] = _unsigned_table_tform(packed.codes, "I")
                meta["bscale"] = float(packed.scale)
                meta["bzero"] = float(packed.zero)
                meta["null"] = BLANK_CODE
                meta.pop("tnull", None)
            ordered = {name: schema[name] for name in cols if name in schema}
            ordered.update({k: v for k, v in schema.items() if k not in ordered})
            self._schema = ordered
            self._qparams = params
            return out
        for name, (scale, zero, lo, hi, keep_zero) in self._qparams.items():
            if name not in cols:
                continue  # the column-name check reports it
            arr = np.asarray(cols[name])
            if arr.dtype.kind != "f":
                raise TypeError(
                    f"quantize column {name!r} must be floating-point, got "
                    f"dtype={arr.dtype}"
                )
            values = torch.as_tensor(np.require(arr, requirements="W")).to(
                torch.float64
            )
            finite = torch.isfinite(values)
            clipped = values.clamp(0.0 if keep_zero else lo, hi)
            clipped = torch.where(finite, clipped, torch.full_like(clipped, lo))
            packed_codes = _pack_codes(clipped, scale, zero)
            out[name] = torch.where(
                finite, packed_codes, torch.full_like(packed_codes, BLANK_CODE)
            ).numpy()
        return out

    def _begin(self, cols: dict[str, Any], *, replay_header: Any = None) -> None:
        """Create the table HDU from the first batch and open the stream."""
        import torchfits._C as cpp

        from .._io_engine._write_helpers import (
            _can_use_cpp_table_writer,
            _cpp_header_mapping,
            _normalize_cpp_table_data,
            _prepare_unsigned_table_data_for_write,
            _warn_clipped_string_columns,
            _write_header_cards_if_supported,
            split_logical_nulls,
        )
        from .write import _encode_text_vla_cells, _resolve_table_hdu_index_and_columns

        from ._cell_shape import shape_cells_for_write

        cols = _encode_text_vla_cells(cols, self._schema)

        if self._auto_tnull:
            merged = {str(k): dict(v or {}) for k, v in (self._schema or {}).items()}
            for name, tnull in self._auto_tnull.items():
                merged.setdefault(name, {})["tnull"] = tnull
            self._schema = merged
        given = dict(cols)
        flat, self._schema = shape_cells_for_write(given, self._schema)
        prepared, schema, _ = _prepare_unsigned_table_data_for_write(
            flat, self._schema, ascii_table=self._ascii
        )
        # A schema (the caller's, or the TDIM of N-D cells) may lay out what
        # the native writer would not infer on its own.
        if (
            not self._user_schema
            and flat is given
            and not _can_use_cpp_table_writer(prepared)
        ):
            raise ValueError(
                "Dictionary table writes currently require CFITSIO-native column "
                "types (numeric/bool/complex, strings, or VLA lists). Unsupported "
                "object/structure columns should be converted before writing."
            )
        data, nulls = split_logical_nulls(_normalize_cpp_table_data(prepared))
        _warn_clipped_string_columns(data, schema, stacklevel=5)
        header = self._header
        if self._qparams:
            from .._io_engine.quantize import without_quantized_column_cards

            header = without_quantized_column_cards(
                header, list(cols), set(self._qparams)
            )
            replay_header = without_quantized_column_cards(
                replay_header, list(cols), set(self._qparams)
            )
        cpp.write_fits_table(
            self._temp,
            data,
            _cpp_header_mapping(header) if header else {},
            False,
            schema if schema else None,
            self._table_type,
            logical_nulls=nulls,
        )
        for cards in (header, replay_header):
            if cards:
                _write_header_cards_if_supported(self._temp, 1, cards)

        _, header_map, _, tforms = _resolve_table_hdu_index_and_columns(self._temp, 1)
        self._columns = list(cols)
        for name, value in cols.items():
            kind = _column_kind(value)
            self._kinds[name] = kind
            if kind[0] == "str":
                self._widths[name] = _string_width(tforms.get(name, ""), self._ascii)
        self._pending_empty = None
        self._native = cpp.TableStreamWriter(self._temp, 1)

    def _append(self, cols: dict[str, Any]) -> None:
        import numpy as np

        from .._io_engine._write_helpers import (
            _normalize_cpp_table_data,
            _prepare_unsigned_table_data_for_write,
            is_logical_nulls,
            split_logical_nulls,
        )
        from .write import _encode_text_vla_cells

        cols = _encode_text_vla_cells(cols, self._schema)

        for name, value in cols.items():
            want = self._kinds[name]
            if want[0] == "num" and want[1] == np.bool_:
                # A logical column: a batch with no value but nulls is all
                # logical nulls (Arrow batches arrive typed and encoded).
                value = cols[name] = _all_null_logical(name, value, want[2])
            got = _column_kind(value)
            if want[0] == "num":
                if got[0] != "num":
                    raise TypeError(
                        f"column {name!r}: batch holds {got[0]} values, but the "
                        f"column was laid out as {want[1]} by the first batch"
                    )
                if got[2] != want[2]:
                    raise ValueError(
                        f"column {name!r}: cell shape {got[2]} does not match "
                        f"the column's {want[2]}"
                    )
                if got[1] != want[1]:
                    if is_logical_nulls(value):
                        # Logical nulls have no form in a numeric column; a
                        # cast would write their values (False: 0).
                        raise TypeError(
                            f"column {name!r}: booleans with nulls cannot be "
                            f"stored in the column's {want[1]} (laid out by "
                            "the first batch or schema); fill the nulls"
                        )
                    if not np.can_cast(got[1], want[1], "safe"):
                        raise TypeError(
                            f"column {name!r}: dtype {got[1]} cannot be stored "
                            f"in the column's {want[1]} (fixed by the first "
                            "batch or schema) without loss"
                        )
                    cols[name] = value.astype(want[1])
            elif got[0] != want[0] and not (
                want[0] == "vla" and _column_len(value) == 0
            ):
                raise TypeError(
                    f"column {name!r}: batch holds {got[0]} values, but the "
                    f"column was laid out for {want[0]} values by the first batch"
                )

        from ._cell_shape import flatten_cells

        cols = {name: flatten_cells(name, value)[0] for name, value in cols.items()}
        prepared, _, _ = _prepare_unsigned_table_data_for_write(
            cols, ascii_table=self._ascii
        )
        data, nulls = split_logical_nulls(_normalize_cpp_table_data(prepared))
        for name, width in self._widths.items():
            self._check_strings(name, data[name], width)
        self._native.write_rows(data, nulls)

    def _check_strings(self, name: str, values: list[str], width: int) -> None:
        longest = 0
        for value in values:
            if not value.isascii():
                raise ValueError(
                    f"column {name!r}: string {value!r} is not ASCII; FITS "
                    "string columns hold ASCII text"
                )
            longest = max(longest, len(value))
        if longest > width:
            spec = f"A{longest}" if self._ascii else f"{longest}A"
            raise ValueError(
                f"column {name!r}: a {longest}-character string does not fit the "
                f"column's {width} characters, fixed by the first batch; pass "
                f"schema={{{name!r}: {{'format': {spec!r}}}}} (or wider) to size it"
            )

    def _write_raw_rows(self, rows: Any) -> None:
        """Append rows already in this table's stored FITS row layout."""
        self._check_open()
        try:
            self._native.write_raw_rows(rows)
        except BaseException:
            self.abort()
            raise


def write_batches(
    path: str | os.PathLike[str],
    batches: Any,
    *,
    schema: Optional[dict[str, dict[str, Any]]] = None,
    header: Optional[Mapping[str, Any]] = None,
    extname: Optional[str] = None,
    overwrite: bool = False,
    checksum: bool = False,
    table_type: str = "binary",
    quantize: Any = None,
    append: bool = False,
    progress: Optional[Callable[[int], None]] = None,
) -> int:
    """Stream ``batches`` into a new FITS table at ``path`` (or a new table HDU
    of it, with ``append=True``); returns rows written. ``progress`` gets the
    row count after each batch; an exception it raises abandons the file."""
    arrow_schema = (
        getattr(batches, "schema", None)
        if hasattr(batches, "read_next_batch")
        else None
    )
    with _StreamTableWriter(
        path,
        schema=schema,
        header=header,
        extname=extname,
        overwrite=overwrite,
        checksum=checksum,
        table_type=table_type,
        quantize=quantize,
        append=append,
    ) as writer:
        for batch in batches:
            writer.write(batch)
            if progress is not None:
                progress(writer.num_rows)
        if (
            writer._native is None
            and writer._pending_empty is None
            and arrow_schema is not None
            and len(arrow_schema)
        ):
            writer.write(arrow_schema.empty_table())
        rows = writer.num_rows
    return rows
