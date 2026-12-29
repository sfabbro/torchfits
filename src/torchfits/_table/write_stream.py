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
import math
import os
import re
from collections.abc import Iterable, Mapping
from typing import Any, Callable, NoReturn, Optional, Self

from .._int_codes import number_array
from .._io_engine._ragged import VLA_DTYPES, is_ragged, ragged
from .._native_arrays import dtype_name, is_tensor
from .._warn import warn_caller
from .._numpy import (
    array_tensor,
    arrow_array,
    arrow_dtype,
    in_one_piece,
    np,
    tensor_array,
    to_arrow,
)
from .utils import arrow_lists, arrow_rows

__all__ = ["TableWriter", "is_batch_stream", "write_batches"]

_EMPTY_STREAM = (
    "no batches were written: an empty stream with no schema cannot define the "
    "table layout"
)


def _raise_tnull_exhausted(
    name: str, typ: Any, width: Optional[int] = None
) -> NoReturn:
    held = "" if width is None else f" its {width}-character field holds"
    raise ValueError(
        f"column {name!r} has null values and uses every {typ} value{held}; "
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


def _canonical_column(value: Any, name: str = "") -> Any:
    """One batch column as a numpy array, or a list for string / VLA cells.

    Torch-free for numpy and list columns: a tensor exists only once its
    caller has imported torch (``torchfits compress -T`` writes its warm-up
    table through here without it).
    """
    if is_tensor(value):
        value = value.detach()
        if value.device.type != "cpu":
            value = value.cpu()
        return tensor_array(value)
    is_array = isinstance(value, np.ndarray)
    if is_array and (value.dtype != np.object_ or value.ndim != 1):
        return value
    if is_array or isinstance(value, (list, tuple)):
        from .._io_engine._write_helpers import typed_list_column

        # Typed as table.write types a list: numbers as a NumPy array, its
        # integers exactly ([1, 2**64 - 1] went to float64), and a sequence
        # of arrays as a VLA column even when every cell has the same length,
        # its Python-list cells typed together.
        typed = typed_list_column(name, value)
        return typed if isinstance(typed, np.ndarray) else list(typed)
    if isinstance(value, (str, bytes)):
        return [value]
    return np.asarray(value)


def _vla_batch_cells(name: str, value: Any) -> Any:
    """A batch's values of a variable-length column given flat -- an array,
    tensor or list of values, or a pandas, polars or Arrow column of them --
    as its cells, as ``table.write`` takes them (``values_for_format``): a
    value per row a cell of one, a 2-D array's row a cell, a null (None,
    ``pandas.NA``, an Arrow null, a masked value) an empty cell. None for
    cells, which the stream takes as they are, and for values of no kind
    here (``value_kind``)."""
    from .._io_engine._write_helpers import (
        _frame_column,
        _typed_cells,
        value_kind,
        vla_value_cells,
    )

    if value_kind(value) not in ("bool", "number", "complex"):
        return None
    module = type(value).__module__
    if module.startswith("pyarrow"):
        value = value.to_pylist()
    elif module.startswith(("pandas", "polars")):
        value = _frame_column(value)
    if isinstance(value, (list, tuple)) or (
        isinstance(value, np.ndarray) and value.dtype == np.object_
    ):
        items = [
            None if x is None or type(x).__name__ == "NAType" else x for x in value
        ]
        return list(_typed_cells(name, items))
    cells = vla_value_cells(value)
    # Typed too, which turns the masked values of a row into NaN.
    return None if cells is None else list(_typed_cells(name, cells))


def _arrow_of_frame_column(value: Any, name: str) -> Any:
    """Batch column *value* as Arrow when it is an Arrow array or chunked
    array, or a pandas or polars Series Arrow holds; None for any other
    column (a pandas object column of mixed types goes the NumPy way, and
    is refused there)."""
    package = type(value).__module__.split(".")[0]
    if package not in ("pyarrow", "pandas", "polars"):
        return None
    import pyarrow as pa

    from .arrow_types import plain_column

    if type(value).__name__ == "Series":
        try:
            if package == "polars":
                value = value.to_arrow()
            else:
                value = pa.Array.from_pandas(value)
        except (
            pa.ArrowInvalid,
            pa.ArrowTypeError,
            pa.ArrowNotImplementedError,
            OverflowError,  # an integer beyond 2**63 in a column of objects
        ):
            return None
    if not isinstance(value, (pa.Array, pa.ChunkedArray)):
        return None
    return plain_column(pa, value, name)


def _is_untyped(value: Any) -> bool:
    """Whether a column has the numbers of Python, which have no type of FITS."""
    if type(value) in (list, tuple):
        return True
    return str(getattr(value, "dtype", None)) == "object"


def _is_list(cell: Any) -> bool:
    return isinstance(cell, (list, tuple))


def _fits(numbers: Any, dtype: Any) -> bool:
    """Whether a column of *dtype* can hold these numbers of a list. Those with a point
    get its precision, as in the first batch. The others stay what they are."""
    kind = np.dtype(dtype).kind
    if numbers.dtype.kind == "c" and kind == "c":
        parts = numbers.reshape(-1).view(numbers.real.dtype)
        return _fits(parts, np.finfo(dtype).dtype)
    if numbers.dtype.kind not in "iuf" or kind not in "iufc":
        return False
    if not numbers.size:
        return True
    if numbers.dtype.kind == "f":
        most = np.abs(numbers[np.isfinite(numbers)]).max(initial=0)
        return kind in "fc" and bool(most <= np.finfo(dtype).max)
    lowest, highest = int(numbers.min()), int(numbers.max())
    if kind in "fc":
        whole = 2 ** (np.finfo(dtype).nmant + 1)
        if -whole <= lowest and highest <= whole:
            return True
        flat = numbers.reshape(-1)
        return bool(flat.tolist() == flat.astype(dtype).tolist())  # (exact in Python)
    limits = np.iinfo(dtype)
    return bool(limits.min <= lowest and highest <= limits.max)


def _floating_type(format: Any, is_ascii: bool) -> Any:
    """The type that a floating point or complex format takes, else None."""
    from ..fits_schema import parse_tform

    if format is None:
        return None
    code = str(format).strip().upper()[:1] if is_ascii else parse_tform(format).code
    if code in ("C", "M"):
        return np.dtype("c16")
    return np.dtype("f8") if code in ("E", "D", "F") else None


def _keeps_digits(dtype: Any, wanted: Any, arrays: Any) -> bool:
    """Whether numbers of *dtype* can become some of *wanted* and lose nothing. NumPy
    says so of the 64-bit integers and float64, which only holds those with up to 53
    bits: it is the *arrays* of this dtype that decide."""
    if not np.can_cast(dtype, wanted, "safe"):
        return False
    if dtype.kind not in "iu" or dtype.itemsize < 8 or wanted.kind not in "fc":
        return True
    return all(_fits(array, wanted) for array in arrays if array.dtype == dtype)


def _null_marked_arrow(value: Any, name: str = "") -> Any:
    """Batch column *value* as an Arrow array with nulls when it marks null
    cells (a masked array, a list of numbers with ``None``:
    :func:`null_marked_column`), vector and N-D cells as nested fixed-size
    lists; None for any other column."""
    from .._io_engine._write_helpers import null_marked_column

    return _masked_arrow(null_marked_column(value, name))


def _masked_arrow(marked: Any) -> Any:
    """Masked array *marked* (:func:`null_marked_column`'s) as an Arrow
    array with nulls, vector and N-D cells as nested fixed-size lists; None
    for any other column, and for a complex one, which Arrow has no type
    for (``_raw_batch_columns`` fills its nulls)."""
    from .._io_engine._write_helpers import is_logical_nulls

    if not isinstance(marked, np.ma.MaskedArray) or is_logical_nulls(marked):
        return None
    if marked.dtype.kind == "c":
        return None
    mask = np.ma.getmaskarray(marked)
    if not mask.any():
        return None
    import pyarrow as pa

    data = np.asarray(marked.data)
    if not data.dtype.isnative:
        # Arrow takes native byte order only: a column read from a FITS file
        # (astropy's are big-endian) failed with ArrowNotImplementedError.
        data = data.astype(data.dtype.newbyteorder("="))
    arr = to_arrow(data.reshape(-1), mask=mask.reshape(-1))
    for size in reversed(data.shape[1:]):
        arr = pa.FixedSizeListArray.from_arrays(arr, int(size))
    return arr


def _is_text_type(pa: Any, typ: Any) -> bool:
    return bool(
        pa.types.is_string(typ)
        or pa.types.is_large_string(typ)
        or pa.types.is_binary(typ)
        or pa.types.is_large_binary(typ)
    )


def _column_kind(value: Any) -> tuple[Any, ...]:
    """``("num", dtype, cell_shape)``, ``("str",)`` or ``("vla", dtype)``."""
    if is_ragged(value):
        return ("vla", value.dtype)
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "US":
            return ("str",)
        if value.dtype == np.object_:
            if _is_string_list(value.tolist()):
                return ("str",)
            return ("vla", _vla_dtype(value))
        return ("num", value.dtype, tuple(value.shape[1:]))
    return ("str",) if _is_string_list(value) else ("vla", _vla_dtype(value))


def _vla_dtype(cells: Any) -> Any:
    """The numpy dtype of a VLA column's cells: that of its first non-empty
    cell (the native writer types the column from it), else of its first
    cell; None for a column of None cells."""
    first = None
    for cell in cells:
        if cell is None:
            continue
        if is_tensor(cell):
            dtype, size = _tensor_numpy_dtype(cell), cell.numel()
        else:
            arr = np.asarray(cell)
            dtype, size = arr.dtype, arr.size
        if first is None:
            first = dtype
        if size:
            return dtype
    return first


def _tensor_numpy_dtype(cell: Any) -> Any:
    """The numpy dtype of tensor *cell*'s elements (torch is loaded: *cell*
    is a tensor)."""
    import torch

    return tensor_array(torch.empty(0, dtype=cell.dtype)).dtype


def _laid_out_vla_dtype(header: Any, name: str, tforms: dict[str, str]) -> Any:
    """The numpy dtype of variable-length column *name*'s cells as the
    written header lays it out: its offset convention's (int8, uint16, ...),
    else its TFORM code's; None for a character or bit column."""
    from ..fits_schema import parse_tform, unsigned_column_dtype_names_from_header

    convention = unsigned_column_dtype_names_from_header(header).get(name)
    if convention is not None:
        return np.dtype(convention)
    dtype = VLA_DTYPES.get((parse_tform(tforms.get(name, "")).code or "").upper())
    return None if dtype is None else np.dtype(dtype)


def _vla_element_dtypes(cells: Any, wanted: Any) -> set[Any]:
    """The numpy dtypes of a VLA column's non-empty cells (a cell with no
    element has nothing to lose, whatever its dtype). *wanted* is the type for
    cells that were lists, if it holds their numbers."""
    found = set()
    for cell in cells:
        if cell is None:
            continue
        if is_tensor(cell):
            dtype, size = _tensor_numpy_dtype(cell), cell.numel()
        else:
            arr = number_array(cell)
            dtype, size = arr.dtype, arr.size
            if wanted is not None and _fits(arr, wanted):
                dtype = np.dtype(wanted)
        if size:
            found.add(dtype)
    return found


def _of_type(numbers: Any, dtype: Any) -> Any:
    """An array in this type. NaN is a missing number, so that it becomes NaN in both
    parts of a complex one."""
    if numbers.dtype.kind != "f" or np.dtype(dtype).kind != "c":
        return numbers.astype(dtype)
    from .._io_engine._write_helpers import _complex_cells

    return _complex_cells(numbers, "C" if np.dtype(dtype).itemsize == 8 else "M")


def _cast_vla_cells(cells: Any, dtype: Any) -> list[Any]:
    """Every cell of a VLA column as a numpy array of *dtype* (None kept)."""
    out: list[Any] = []
    for cell in cells:
        if is_tensor(cell):
            cell = tensor_array(cell)
        out.append(None if cell is None else _of_type(number_array(cell), dtype))
    return out


def _all_null_logical(name: str, value: Any, cell: tuple[int, ...]) -> Any:
    """*value* as logical nulls of cell shape *cell* when it is a list or
    object array of nulls only, else unchanged."""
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
        from .._io_engine._file_ops import (
            _sibling_temp_path,
            atomic_write_target,
            require_editable,
        )
        from .._io_engine._write_helpers import _write_boundary_header
        from .._io_engine.paths import edit_path, guard_edit_path, guard_write_path

        self._closed = True  # until the temp target is set up
        # Appending to an existing file edits it, and an edit opens "!x.fits"
        # as a file of that name; anything else creates the file.
        if append and not overwrite and os.path.exists(edit_path(path)):
            path = guard_edit_path(path)
        else:
            path = guard_write_path(path)
        if str(path).rstrip().lower().endswith(".bz2"):
            raise ValueError(
                "Writing bzip2-wrapped FITS files ('.bz2') is not supported; "
                "use compress='BZIP2_1' for tile compression inside the file."
            )
        kind = str(table_type).lower().strip()
        if kind not in {"binary", "ascii"}:
            raise ValueError("table_type must be 'binary' or 'ascii'")
        from ._schema_keys import checked_schema

        schema = checked_schema(schema)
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
        if append:
            require_editable(path)
        if not overwrite and not append and os.path.exists(path):
            raise FileExistsError(
                f"File '{path}' already exists. Use overwrite=True to overwrite."
            )
        hdr: Any = header
        if extname is not None:
            from .._io_engine._write_helpers import _header_with_extname

            hdr = _header_with_extname(header, extname)
        self._path = path
        self._ascii = kind == "ascii"
        self._table_type = kind
        self._schema = schema or None
        if kind == "ascii":
            from .._io_engine._write_helpers import _ascii_table_header

            hdr = _ascii_table_header(hdr)
        self._header = _write_boundary_header(hdr) if hdr else None
        # Its TZEROn cards, which the boundary drops, still set the offset a
        # column is stored with, as in table.write.
        self._caller_header = hdr
        # The header's TZEROn of the columns, by place: the first batch
        # names the columns, which every batch repeats in order.
        self._zeros: dict[str, Any] = {}
        self._checksum = bool(checksum)
        self._user_schema = schema is not None
        self._quantize = None if quantize is False else quantize
        # name -> (scale, zero, lo, hi, keep_zero), fixed by the first batch.
        self._qparams: Optional[dict[str, tuple[float, float, float, float, bool]]] = (
            None
        )
        # Integer columns whose nulls are stored as a TNULL this writer chose.
        self._auto_tnull: dict[str, int] = {}
        # Integer columns stored as floats under a floating-point schema
        # format (their nulls are NaN): integers to quantize=, which skips them.
        self._float_integers: set[str] = set()
        self._native: Any = None
        self._columns: Optional[list[str]] = None
        self._kinds: dict[str, tuple[Any, ...]] = {}
        self._widths: dict[str, int] = {}
        # The shapes of the characters of its columns of text (layout_of_texts).
        self._cells_of_text: dict[str, tuple[int, ...] | None] = {}
        # Those columns of a batch that are lists, whose numbers have no type.
        self._untyped: set[str] = set()
        self._listed: set[str] = set()  # columns with lists of numbers as cells
        # Those of a schema's floating point format, and the type that this can take.
        self._floating: dict[str, Any] = {}
        # Each column's TFORM as the first batch laid it out: a later batch
        # holds values of a kind it stores (check_column_kind).
        self._tforms: dict[str, str] = {}
        # Byte-matrix columns of a character format, written as text
        # (text_byte_formats): fixed by the first batch.
        self._text_formats: Optional[dict[str, str]] = None
        self._text_widths: dict[str, int] = {}
        self._pending_empty: Optional[dict[str, Any]] = None
        # The layout of the first batch, if later ones like it go to the file
        # as they are.
        self._plain: Optional[tuple[Any, ...]] = None
        self._append_hdu = append
        self._process = os.getpid()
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
        self._check_process()
        from .._io_engine._file_ops import _invalidate_written_target
        from .._io_engine.caches import invalidate_path_caches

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
            invalidate_path_caches(self._temp)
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
        from .._io_engine._file_ops import locked, no_change_of
        from .._io_engine._hdu_splice import publish_spliced, scan_hdus

        with no_change_of(self._path), locked(self._path):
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
        if os.getpid() != self._process:
            return  # the parent of this process still writes it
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
            from .._io_engine.caches import invalidate_path_caches

            invalidate_path_caches(self._temp)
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

    def _check_process(self) -> None:
        from .._io_engine._file_ops import only_in_process

        only_in_process(self._process, "TableWriter")

    def _check_open(self) -> None:
        if self._closed:
            raise ValueError("TableWriter is closed")
        self._check_process()

    def _user_tnull(self, name: str) -> Any:
        meta = (self._schema or {}).get(name) or {}
        for key in ("tnull", "null"):
            if meta.get(key) is not None:
                return meta[key]
        return None

    def _null_sentinel(
        self, name: str, col: Any, header_tnull: Optional[int] = None
    ) -> int:
        """TNULL for the nulls of integer Arrow column ``col``.

        The schema's ``tnull`` when given; else the one this writer chose for
        the column; else (first batch only) a new one: *header_tnull* (an
        ASCII stream's header card for the column) when no non-null value of
        the batch holds it, else the one ``table.write`` would pick
        (:func:`pick_integer_tnull`; in an ASCII table, one its field holds).
        """
        from .._io_engine._write_helpers import (
            _ascii_field_width,
            dtype_of_nulls,
            pick_integer_tnull,
        )

        tnull = self._known_tnull(name)
        if tnull is not None:
            return tnull
        dtype = arrow_dtype(col.type)
        if not self._ascii:
            dtype = dtype_of_nulls(dtype, (self._schema or {}).get(name))
        values = np.asarray(arrow_array(col.drop_null()))
        info = np.iinfo(dtype)
        picked: Optional[int] = None
        if (
            header_tnull is not None
            and info.min <= header_tnull <= info.max
            and not bool((values == dtype.type(header_tnull)).any())
        ):
            picked = int(header_tnull)
        width = None
        if picked is None:
            if self._ascii:
                meta = (self._schema or {}).get(name) or {}
                width = _ascii_field_width(meta, dtype)
            picked = pick_integer_tnull(values, dtype, width=width)
        if picked is None:
            _raise_tnull_exhausted(name, col.type, width)
        self._auto_tnull[name] = picked
        return picked

    def _ascii_tnull(self, name: str, names: list[str]) -> Any:
        """The TNULLn of column *name* of an ASCII stream: the schema's
        ``null``/``tnull``, else the header's card for the column (the
        header aligned to the batch's columns *names*); None without one."""
        from .._io_engine._write_helpers import _aligned_table_header, _as_card_header
        from .._hdu.card import written_values

        tnull = self._user_tnull(name)
        if tnull is None and self._caller_header and name in names:
            key = f"TNULL{names.index(name) + 1}"
            cards = _as_card_header(_aligned_table_header(self._caller_header, names))
            tnull = written_values(cards, frozenset({key})).get(key)
        return tnull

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

    def _column_nulls(self, name: str, rows: int) -> Any:
        """*rows* nulls of column *name*, for a batch whose column holds
        nulls only: of the type the first batch laid the column out with,
        or, for the first batch, of the column's schema format (blank
        strings without one; :func:`nulls_for_format`). None when that
        format cannot be read. A later batch of nulls was refused (``batch
        holds vla values``) by a string or numeric column, and failed with
        ``std::bad_cast`` in a variable-length one."""
        from .._io_engine._write_helpers import (
            logical_nulls,
            null_float,
            nulls_for_format,
        )

        kind = self._kinds.get(name)
        if kind is None:
            meta = (self._schema or {}).get(name) or {}
            return nulls_for_format(
                name,
                rows,
                meta.get("format", meta.get("tform")),
                ascii_table=self._ascii,
            )
        if kind[0] == "str":
            return np.full(rows, "", dtype="U1")
        if kind[0] == "vla":
            return [None] * rows
        shape = (rows, *kind[2])
        dtype = np.dtype(kind[1])
        if dtype == np.bool_:
            return logical_nulls(np.zeros(shape, bool), np.ones(shape, bool))
        if dtype.kind in "fc":
            return np.full(shape, null_float(dtype), dtype=dtype)
        return np.ma.MaskedArray(
            np.zeros(shape, dtype), mask=np.ones(shape, dtype=bool)
        )

    def _floating_dtype(self, name: str) -> Any:
        """The type for the numbers of a column of floating point or complex ones. None
        for any other column, and for one of which nobody has said so yet."""
        from .._io_engine._write_helpers import float_format_code

        kind, *types = self._kinds.get(name, (None,))
        dtype = self._floating.get(name, types[0] if kind == "num" else None)
        if dtype is None and kind is None:
            code = float_format_code((self._schema or {}).get(name))
            dtype = None if code is None else "c16" if code in ("C", "M") else "f8"
        found = None if dtype is None else np.dtype(dtype)
        return found if found is not None and found.kind in "fc" else None

    def _floats_for_nulls(self, name: str, col: Any) -> Any:
        """An Arrow column of integers with nulls as an array with NaN for these (in
        both parts of a complex number), as ``table.write`` stores them, if they are for
        a column of floating point numbers: only one of integers has a TNULL. None for
        any other column."""
        import pyarrow as pa

        from .._io_engine._write_helpers import null_float
        from ._cell_shape import _has_nulls, flat_slots

        shape = [len(col)]
        inner = col.type
        while pa.types.is_fixed_size_list(inner):
            shape.append(inner.list_size)
            inner = inner.value_type
        if self._ascii or not pa.types.is_integer(inner) or not _has_nulls(pa, col):
            return None
        dtype = self._floating_dtype(name)
        if dtype is None:
            return None
        values, missing = flat_slots(pa, in_one_piece(col))
        numbers = np.asarray(arrow_array(values.fill_null(0)))
        missing = np.asarray(missing, dtype=bool)
        there = numbers[~missing]
        if name in self._kinds and name not in self._floating:
            if not self._holds(name, there, dtype):
                raise self._loss(name, there.dtype, dtype)
        self._float_integers.add(name)
        made = numbers.astype(dtype)
        made[missing] = null_float(dtype)
        return made.reshape(shape)

    def _holds(self, name: str, numbers: Any, dtype: Any) -> bool:
        """Whether a column of this type can have these numbers as they are."""
        # (The numbers of an ASCII table are texts.)
        is_untyped = name in self._untyped or self._ascii
        return _keeps_digits(numbers.dtype, dtype, [numbers]) or (
            is_untyped and _fits(numbers, dtype)
        )

    def _loss(self, name: str, dtype: Any, wanted: Any) -> TypeError:
        return TypeError(
            f"column {name!r}: dtype {dtype} cannot be stored in the column's {wanted} "
            "(fixed by the first batch or schema) without loss"
        )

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
        meta = (self._schema or {}).get(name)
        filled, sentinel = fill_cell_nulls(pa, col, tnull, meta)
        if filled is col:
            _raise_tnull_exhausted(name, inner)
        if tnull is None and sentinel is not None:
            self._auto_tnull[name] = int(sentinel)
        return filled

    def _keep_picked_tnulls(
        self, flat: dict[str, Any], schema: Optional[dict[str, Any]]
    ) -> None:
        """Keep the TNULL the first batch's write picked for a floating-point
        column with NaN stored in an integer TFORM (``_integer_format_nulls``):
        later batches store their NaN under it, and one holding it as a value
        is refused (``_check_auto_tnull``). So is the null text an ASCII
        table's floating-point column with nulls got (``'NULL'``,
        ``_ascii_null_cells``): a later batch's nulls are written as it."""
        from .._io_engine._write_helpers import _column_dtype_kind

        given = self._schema or {}
        picked = {}
        texts = {}
        for name, meta in (schema or {}).items():
            before = given.get(name) or {}
            if (
                self._ascii
                and (meta or {}).get("null") is not None
                and before.get("null") is None
                and before.get("tnull") is None
                and _column_dtype_kind(flat.get(name)) == "f"
            ):
                texts[name] = meta["null"]
                continue
            tnull = (meta or {}).get("tnull")
            if (
                tnull is None
                or before.get("tnull") is not None
                or before.get("null") is not None
                or name in self._auto_tnull
                or _column_dtype_kind(flat.get(name)) != "f"
            ):
                continue
            picked[name] = int(tnull)
        if picked or texts:
            merged = {str(k): dict(v or {}) for k, v in given.items()}
            for name, tnull in picked.items():
                merged.setdefault(name, {})["tnull"] = tnull
                self._auto_tnull[name] = tnull
            for name, text in texts.items():
                merged.setdefault(name, {})["null"] = text
            self._schema = merged

    def _check_auto_tnull(self, name: str, values: Any) -> None:
        """A value equal to an automatic TNULL would read back as null."""
        tnull = self._auto_tnull.get(name)
        if tnull is None:
            return
        if hasattr(values, "type"):  # Arrow array: compare the non-null values
            import pyarrow as pa
            import pyarrow.compute as pc

            if pa.types.is_fixed_size_list(values.type):
                values = in_one_piece(values)
                while pa.types.is_fixed_size_list(values.type):
                    values = values.flatten()  # vector cells: every element

            try:
                probe = pa.scalar(int(tnull), type=values.type)
            except (OverflowError, pa.ArrowInvalid):
                return  # the column's type cannot hold the sentinel at all
            hit = bool(pc.any(pc.equal(values, probe)).as_py())
        else:
            arr = (
                tensor_array(values) if hasattr(values, "numpy") else np.asarray(values)
            )
            if arr.dtype.kind == "f":
                # Stored in an integer TFORM: truncated, as CFITSIO does.
                hit = bool((np.trunc(arr[~np.isnan(arr)]) == tnull).any())
            else:
                hit = arr.dtype.kind in "iu" and bool((arr == tnull).any())
        if hit:
            raise ValueError(
                f"column {name!r} holds the value {tnull}, which this stream "
                "chose as the column's TNULL from the first batch (it would read "
                f"back as null); pass schema={{{name!r}: {{'tnull': <sentinel>}}}} "
                "with a value the column never holds"
            )

    def _is_vla_column(self, name: str) -> bool:
        """Column *name* holds variable-length cells of numbers or booleans:
        laid out so by the first batch, or by its ``schema=`` format."""
        kind = self._kinds.get(name)
        if kind is not None:
            return bool(kind[0] == "vla")
        meta = (self._schema or {}).get(name)
        fmt = meta.get("format", meta.get("tform")) if isinstance(meta, dict) else None
        if not isinstance(fmt, str):
            return False
        from ..fits_schema import parse_tform

        info = parse_tform(fmt)
        return bool(info.vla) and (info.code or "").upper() not in ("A", "X")

    def _ragged(self, name: str, value: Any) -> Any:
        """Arrays of different lengths in one, if the column has them, and of this type."""
        if self._ascii or self._quantize is not None:
            return None
        joined = ragged(value, (self._schema or {}).get(name))
        if joined is None or self._kinds.get(name, _column_kind(joined)) != (
            "vla",
            joined.dtype,
        ):
            return None
        return joined

    def _batch_columns(self, batch: Any) -> dict[str, Any]:
        from .._io_engine._write_helpers import encode_logical_nulls

        return encode_logical_nulls(self._raw_batch_columns(batch))

    def _axes_of(self, name: str) -> tuple[int, ...] | None:
        """The shape of the cells of a column of numbers that has a ``TDIMn``."""
        from ._cell_shape import parse_tdim

        meta = (self._schema or {}).get(name) or {}
        dims = parse_tdim(meta.get("dim", meta.get("tdim")))
        return None if dims is None else tuple(reversed(dims))

    def _schema_format(self, name: str) -> Any:
        from .._io_engine._write_helpers import _schema_format

        return _schema_format((self._schema or {}).get(name))

    def _format_of(self, name: str) -> Any:
        """What the table, or the schema of one without rows, says of a column."""
        if self._native is None:
            return self._schema_format(name)
        return self._tforms.get(name)

    def _columns_of_arrow_batch(self, batch: Any) -> dict[str, Any]:
        """Lists for a column of fixed cells go the way of lists of Python: their type
        does not say that they are all as long."""
        import pyarrow as pa

        from .arrow_types import plain_batch

        batch = plain_batch(pa, batch)
        names = [str(name) for name in batch.column_names]
        lists = {}
        for at, name in enumerate(names):
            if self._has_lists_for_fixed_cells(name, batch.column(at).type):
                lists[name] = batch.column(at).to_pylist()
        if not lists or len(set(names)) != len(names):
            return self._arrow_columns(batch)
        found = self._raw_batch_columns(lists)
        others = [name for name in names if name not in lists]
        if others:
            found |= self._arrow_columns(batch.select(others), names)
        return {name: found[name] for name in names}

    def _has_lists_for_fixed_cells(self, name: str, typ: Any) -> bool:
        """Whether this is a type of Arrow for lists of any length, and the cells of the
        column all have the same one."""
        import pyarrow as pa

        from ..fits_schema import parse_tform

        if not (pa.types.is_list(typ) or pa.types.is_large_list(typ)):
            return False
        format = self._format_of(name)
        return format is not None and not parse_tform(str(format)).vla

    def _raw_batch_columns(self, batch: Any) -> dict[str, Any]:
        self._untyped = set()
        self._listed = set()
        if hasattr(batch, "column_names") and hasattr(batch, "column"):
            return self._columns_of_arrow_batch(batch)
        if isinstance(batch, Mapping):
            from .._io_engine._write_helpers import plain_objects

            cols = {str(k): plain_objects(v) for k, v in batch.items()}
        else:
            from .._io_engine._write_helpers import _normalize_table_input

            given = _normalize_table_input(batch)
            if not isinstance(given, dict):
                raise TypeError(
                    "each batch must be a pyarrow RecordBatch/Table, a column "
                    "dictionary, a dataframe, or a NumPy array with named fields; "
                    f"got {type(batch).__name__}"
                )
            cols = {str(k): v for k, v in given.items()}
            if type(batch).__module__.startswith(("pandas", "polars")):
                lists = {str(k): arrow_lists(batch[k]) for k in given}
                cols |= {k: v for k, v in lists.items() if v is not None}
        names = list(cols)
        out: dict[str, Any] = {}
        self._untyped = {name for name, value in cols.items() if _is_untyped(value)}
        self._listed = {
            name
            for name in self._untyped
            if self._is_vla_column(name)
            and all(cell is None or _is_list(cell) for cell in cols[name])
        }
        from .._io_engine._write_helpers import (
            _frame_column,
            filled_float_nulls,
            null_marked_column,
            null_only_rows,
        )
        from ._cell_shape import cells_for_format

        for name, value in cols.items():
            joined = self._ragged(name, value)
            if joined is not None:
                out[name] = joined
                continue
            if (lists := arrow_lists(value)) is not None:
                value = lists
            elif self._is_vla_column(name):
                cells = _vla_batch_cells(name, value)
                if cells is not None:
                    out[name] = cells
                    continue
            rows = null_only_rows(value)
            if rows:
                nulls = self._column_nulls(name, rows)
                value = value if nulls is None else nulls
            arrow = _arrow_of_frame_column(value, name)
            if arrow is not None and self._has_lists_for_fixed_cells(name, arrow.type):
                # Their type does not say that they are all as long.
                self._untyped.add(name)
                value, arrow = arrow.to_pylist(), None
            if arrow is not None:
                # An Arrow array or a pandas / polars Series goes the way an
                # Arrow batch's column goes. Converted to numpy, an integer
                # column with nulls became float64 (rounding values past
                # 2**53) and a boolean one of nulls a string column.
                import pyarrow as pa

                out[name] = self._arrow_columns(pa.table({name: arrow}), names)[name]
                continue
            if type(value).__name__ == "Series":
                # A Series Arrow cannot hold (a complex one): as table.write
                # takes a dict's Series, its nulls masked.
                value = _frame_column(value)
            # Cells of which some, or some parts, can be missing.
            format = self._format_of(name)
            value = cells_for_format(name, value, format, keeps_integers=True)
            marked = null_marked_column(value, name)
            if isinstance(marked, np.ma.MaskedArray) and marked.dtype.kind == "c":
                # Arrow has no complex type: the nulls are filled here, NaN
                # in both parts, as table.write fills them (a masked complex
                # column failed with ArrowNotImplementedError).
                out[name] = filled_float_nulls(marked)
                continue
            nulls = _masked_arrow(marked)
            if nulls is not None:
                # Null cells go the way an Arrow batch's go: one TNULL for
                # the stream, chosen by its first batch.
                import pyarrow as pa

                out[name] = self._arrow_columns(pa.table({name: nulls}), names)[name]
                continue
            out[name] = _canonical_column(value, name)
            self._check_auto_tnull(name, out[name])
        return out

    def _arrow_columns(
        self, batch: Any, all_names: Optional[list[str]] = None
    ) -> dict[str, Any]:
        """Arrow batch -> columns, with the one-shot writer's null handling.

        Float nulls become NaN and string nulls blank, as ``table.write``
        writes them. An integer column cannot widen to float mid-stream the
        way the one-shot writer widens it, so its nulls are stored as a TNULL
        sentinel: the one ``schema=`` gives, or one chosen from the first
        batch (``_null_sentinel``); boolean nulls have no stored form at all.
        """
        import pyarrow as pa
        import pyarrow.compute as pc

        from .._io_engine._write_helpers import _arrow_column_values
        from ..fits_schema import _ASCII_INTEGER_TNULL_RE
        from ._cell_shape import nan_in_lists

        names = [str(n) for n in batch.column_names]
        if len(set(names)) != len(names):
            raise ValueError(f"batch has duplicate column names: {names}")
        # The batch's columns, which the header's column cards align to (a
        # dict batch hands its null-marked columns here one at a time).
        header_names = all_names if all_names is not None else names
        out: dict[str, Any] = {}
        for i, name in enumerate(names):
            col = nan_in_lists(batch.column(i))
            typ = col.type
            joined = self._ragged(name, col)
            if joined is not None:
                out[name] = joined
                continue
            if (
                self._is_vla_column(name)
                and not pa.types.is_list(typ)
                and not pa.types.is_large_list(typ)
                and not pa.types.is_fixed_size_list(typ)
            ):
                cells = _vla_batch_cells(name, col)
                if cells is not None:
                    out[name] = cells
                    continue
            if col.null_count == len(col) and (
                name in self._kinds
                or (len(col) and (pa.types.is_null(typ) or _is_text_type(pa, typ)))
            ):
                # Nulls only: of the column's type (_column_nulls). A typed
                # column of a later batch takes it too, as it has no value
                # to lose: an int64 batch of nulls into an int16 column.
                nulls = self._column_nulls(name, len(col))
                arrow = None if nulls is None else _null_marked_arrow(nulls, name)
                if arrow is None:
                    if nulls is not None:
                        out[name] = _canonical_column(nulls, name)
                        continue
                else:
                    col, typ = arrow, arrow.type
            if self._is_vla_column(name) and (rows := arrow_rows(pa, col)) is not None:
                out[name] = _canonical_column(rows, name)
                continue
            widened = self._floats_for_nulls(name, col)
            if widened is not None:
                out[name] = widened
                continue
            if pa.types.is_fixed_size_list(typ):
                self._check_auto_tnull(name, col)
                col = self._fill_vector_nulls(name, col)
            elif pa.types.is_integer(typ):
                self._check_auto_tnull(name, col)
                header_tnull = None
                if col.null_count and self._ascii:
                    tnull = self._ascii_tnull(name, header_names)
                    if tnull is not None and (
                        _ASCII_INTEGER_TNULL_RE.fullmatch(str(tnull)) is None
                    ):
                        # A null string such as 'NULL': the null fields are
                        # written as its text (_ascii_null_cells).
                        out[name] = _arrow_column_values(col, batch.schema.field(i))
                        continue
                    if tnull is not None and self._user_tnull(name) is None:
                        # The header's card: the column's TNULL unless a
                        # valid value of the first batch holds it.
                        header_tnull = int(str(tnull))
                if col.null_count:
                    tnull = self._null_sentinel(name, col, header_tnull)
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
                _arrow_column_values(col, batch.schema.field(i)), name
            )
        return out

    def _write(self, batch: Any) -> None:
        from .._io_engine._write_helpers import _normalize_cpp_table_data, plain_layout

        if self._plain is not None and plain_layout(batch) == self._plain:
            # The columns of the first batch, with nothing to prepare.
            if len({len(value) for value in batch.values()}) == 1:
                self._native.write(_normalize_cpp_table_data(batch))
                return
        if self._native is None:
            from .described import nulls_of, with_notes

            # A null that the table names is no null that the caller chose: a value of a
            # later batch that equals it is refused.
            given = {name for name in nulls_of(batch) if self._user_tnull(name) is None}
            self._schema = with_notes(self._schema, batch)
            for name in given:
                self._auto_tnull[name] = self._user_tnull(name)
        cols = self._batch_columns(batch)
        names = list(cols)
        if not names:
            raise ValueError("a batch must have at least one column")
        if self._text_formats is None:
            self._text_formats = {}
            if any(
                isinstance(value, list)
                or is_ragged(value)
                or (getattr(value, "ndim", 0) == 2 and dtype_name(value) == "uint8")
                for value in cols.values()
            ):
                # (Only then: _begin names the header's columns once.)
                from .._io_engine._write_helpers import (
                    _aligned_table_header,
                    long_texts,
                    text_byte_formats,
                    text_byte_widths,
                )

                header = _aligned_table_header(self._caller_header, names)
                formats = text_byte_formats(cols, self._schema, header)
                self._text_formats = formats
                self._text_widths = text_byte_widths(
                    formats, cols, self._schema, header
                )
                cols, of_long_texts = long_texts(cols, self._schema, header)
                for name, form in of_long_texts.items():
                    meta = (self._schema or {}).get(name) or {}
                    self._schema = {
                        **(self._schema or {}),
                        name: {**meta, "format": form},
                    }
        if self._text_formats:
            from .._io_engine._write_helpers import _char_matrices_as_strings

            cols = _char_matrices_as_strings(
                cols, self._text_formats, self._text_widths
            )[0]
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
        if not nrows:
            self._text_formats = None  # the first batch with rows says it
        if self._quantize is not None and nrows:
            cols = self._quantize_columns(cols)
        if self._native is None:
            if nrows == 0:
                # Zero-row batches (a filtered scan yields them) do not fix
                # the layout; they only define it if no row ever arrives.
                self._pending_empty = cols
                return
            # The caller can say more about the columns than their values do.
            told = self._ascii or self._schema or self._caller_header or self._quantize
            self._begin(cols)
            self._plain = None if told else plain_layout(batch)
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
            per_col = parse_table_quantize_spec(
                self._quantize, list(cols), data=probes, integers=self._float_integers
            )
            if not per_col:
                raise QuantizeError(
                    f"quantize={self._quantize!r} requested but no table column "
                    "qualifies for packing (only floating-point columns can be "
                    "quantized)"
                )
            params: dict[str, tuple[float, float, float, float, bool]] = {}
            schema = {str(k): dict(v or {}) for k, v in (self._schema or {}).items()}
            for name, opts in per_col.items():
                values = array_tensor(np.require(cols[name], requirements="W"))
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
                    warn_caller(
                        f"quantize=: column {name!r} holds a single value "
                        f"({packed.lo:g}) in the first batch, which fixes the "
                        "column's scale for the whole stream: every later value "
                        f"is stored as {packed.lo:g}. Start the stream with a "
                        "representative batch, or leave the column out of "
                        "quantize=",
                        UserWarning,
                    )
                params[name] = (
                    packed.scale,
                    packed.zero,
                    packed.lo,
                    packed.hi,
                    opts.keep_zero,
                )
                codes = tensor_array(packed.codes)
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
            values = array_tensor(np.require(arr, requirements="W")).to(torch.float64)
            finite = torch.isfinite(values)
            clipped = values.clamp(0.0 if keep_zero else lo, hi)
            clipped = torch.where(finite, clipped, torch.full_like(clipped, lo))
            packed_codes = _pack_codes(clipped, scale, zero)
            blank = torch.full_like(packed_codes, BLANK_CODE)
            out[name] = tensor_array(torch.where(finite, packed_codes, blank))
        return out

    def _begin(self, cols: dict[str, Any], *, replay_header: Any = None) -> None:
        """Create the table HDU from the first batch and open the stream."""
        from ._schema_keys import warn_unknown_schema_columns

        warn_unknown_schema_columns(self._schema, cols)
        from torchfits import _native

        from .._io_engine._write_helpers import (
            _aligned_table_header,
            _caller_zeros,
            _can_use_cpp_table_writer,
            unwritable_columns_error,
            _normalize_cpp_table_data,
            _prepare_unsigned_table_data_for_write,
            _replay_cards,
            _warn_clipped_string_columns,
            _without_unfit_column_cards,
            _write_boundary_header,
            _write_header_cards_if_supported,
            is_unnamed_table,
            split_logical_nulls,
        )
        from .write import _encode_text_vla_cells, _resolve_table_hdu_index_and_columns

        from ._cell_shape import layout_of_texts, shape_cells_for_write
        from .arrow_types import refuse_unwritable

        refuse_unwritable(cols)
        cols = _encode_text_vla_cells(cols, self._schema)

        if self._auto_tnull:
            merged = {str(k): dict(v or {}) for k, v in (self._schema or {}).items()}
            for name, tnull in self._auto_tnull.items():
                merged.setdefault(name, {})["tnull"] = tnull
            self._schema = merged
        given = dict(cols)
        flat, self._schema = shape_cells_for_write(given, self._schema)
        # A header that names its columns annotates the columns of those
        # names; the first batch names the columns.
        aligned = _aligned_table_header(self._caller_header, list(cols))
        if aligned is not self._caller_header:
            self._caller_header = aligned
            self._header = _write_boundary_header(aligned)
        self._zeros = _caller_zeros(self._caller_header, list(flat))
        prepared, schema, _ = _prepare_unsigned_table_data_for_write(
            flat,
            self._schema,
            ascii_table=self._ascii,
            zeros=self._zeros,
            # An ASCII column's TNULLn: the text its null fields are written as.
            header=self._caller_header if self._ascii else None,
        )
        self._keep_picked_tnulls(flat, schema)
        # A schema (the caller's, or the TDIM of N-D cells) may lay out what
        # the native writer would not infer on its own.
        if (
            not self._user_schema
            and flat is given
            and not _can_use_cpp_table_writer(prepared)
        ):
            raise unwritable_columns_error(prepared)
        data, nulls = split_logical_nulls(
            _normalize_cpp_table_data(prepared, fixed_strings=True)
        )
        _warn_clipped_string_columns(data, schema)
        header = self._header
        if self._qparams:
            from .._io_engine.quantize import without_quantized_column_cards

            header = without_quantized_column_cards(
                header, list(cols), set(self._qparams)
            )
            replay_header = without_quantized_column_cards(
                replay_header, list(cols), set(self._qparams)
            )
        # The TDIM of an N-D cell column is the writer's, not the header's,
        # and one that does not fit a flat column is dropped.
        # So is a TNULLn that is not the null the column is stored with: the
        # sentinel this writer stores the nulls under is in the schema.
        header = _without_unfit_column_cards(
            header,
            data,
            schema,
            source=self._caller_header,
            ascii_table=self._ascii,
        )
        replay_header = _without_unfit_column_cards(
            replay_header,
            data,
            schema,
            source=self._caller_header,
            ascii_table=self._ascii,
        )
        _native.write_table(
            self._temp,
            data,
            schema=schema or None,
            ascii=self._ascii,
            cards=_replay_cards(header),
            logical_nulls=nulls,
            unnamed=is_unnamed_table(self._caller_header),
        )
        if replay_header:
            _write_header_cards_if_supported(self._temp, 1, replay_header)

        _, header_map, _, tforms = _resolve_table_hdu_index_and_columns(self._temp, 1)
        self._columns = list(cols)
        self._tforms = {name: tforms[name] for name in cols if name in tforms}
        if not self._ascii:
            texts = layout_of_texts(header_map, set(cols))
            self._cells_of_text = {name: shape for name, (_, shape) in texts.items()}
        for name, value in cols.items():
            is_text = name in self._cells_of_text
            kind = ("str",) if is_text else _column_kind(value)
            if (
                kind[0] == "vla"
                and not is_ragged(value)
                and not _vla_element_dtypes(value, None)
            ):
                # No number typed the column, which holds what the writer laid
                # out (1PE, or the schema's format). Unchecked, later int8 cells
                # went in as their convention codes (-1 read 127), complex ones
                # lost their imaginary part, and int64 cells after an empty list
                # went through float64.
                dtype = _laid_out_vla_dtype(header_map, name, tforms)
                kind = ("vla", dtype)
            self._kinds[name] = kind
            held = _floating_type(self._schema_format(name), self._ascii)
            if held is not None:  # as table.write, whatever the first batch has had
                self._floating[name] = held
            if kind[0] == "str":
                self._widths[name] = _string_width(tforms.get(name, ""), self._ascii)
        self._pending_empty = None
        self._native = _native.TableStream(self._temp, 1)

    def _append(self, cols: dict[str, Any]) -> None:
        from .._io_engine._write_helpers import (
            _FixedWidthStrings,
            _normalize_cpp_table_data,
            _prepare_unsigned_table_data_for_write,
            _stacked_cells,
            check_column_kind,
            is_logical_nulls,
            split_logical_nulls,
            text_bytes_for_format,
        )
        from ._cell_shape import flatten_cells, joined_texts
        from .write import _encode_text_vla_cells

        cols = _encode_text_vla_cells(cols, self._schema)
        for name, shape in self._cells_of_text.items():
            # The texts of a cell have their places in it, whatever their lengths.
            texts = joined_texts(name, cols[name], shape, self._fitting_texts)
            if texts is not None:
                cols[name] = texts

        for name, value in cols.items():
            if is_ragged(value):
                continue  # (_ragged has compared the types)
            # Values of a kind the column's format stores, as the first
            # batch's are: booleans after numbers were written as 1 and 0.
            shape = self._cells_of_text.get(name)
            value = cols[name] = text_bytes_for_format(
                value, self._tforms.get(name), shape[-1] if shape else None
            )
            check_column_kind(
                name, value, self._tforms.get(name), ascii_table=self._ascii
            )
            want = self._kinds[name]
            if want[0] == "num" and want[1] == np.bool_:
                # A logical column: a batch with no value but nulls is all
                # logical nulls (Arrow batches arrive typed and encoded).
                value = cols[name] = _all_null_logical(name, value, want[2])
            got = _column_kind(value)
            if want[0] == "num" and got[0] == "vla":
                # Cells of a fixed-width column are its rows, as table.write
                # stacks them under a schema format (cells of different
                # lengths were refused above).
                stacked = _stacked_cells(value)
                if stacked is not None:
                    if not want[2] and stacked.shape[1:] == (1,):
                        stacked = stacked.reshape(len(stacked))
                    value = cols[name] = stacked
                    got = _column_kind(value)
            if want[0] == "num":
                if got[0] != "num":
                    raise TypeError(
                        f"column {name!r}: batch holds {got[0]} values, but the "
                        f"column was laid out as {want[1]} by the first batch"
                    )
                if got[2] != want[2] and math.prod(got[2]) == math.prod(want[2]) == 1:
                    # One value in each row, with and without a bracket.
                    value = cols[name] = value.reshape(len(value), *want[2])
                    got = _column_kind(value)
                if got[2] != want[2] and got[2] != self._axes_of(name):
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
                    held = self._floating.get(name)
                    if held is not None and np.can_cast(got[1], held, "safe"):
                        cols[name] = _of_type(value, held)
                        continue
                    if not self._holds(name, value, want[1]):
                        raise self._loss(name, got[1], want[1])
                    cols[name] = _of_type(value, want[1])
            elif got[0] != want[0] and not (
                want[0] == "vla" and _column_len(value) == 0
            ):
                raise TypeError(
                    f"column {name!r}: batch holds {got[0]} values, but the "
                    f"column was laid out for {want[0]} values by the first batch"
                )
            elif got[0] == want[0] == "vla" and want[1] is not None:
                # The column's storage (int8 cells in the signed-byte
                # convention, uint8 ones plain) was fixed by the first
                # batch: cells of another dtype were stored as their raw
                # codes in it, int8 -1 into a uint8 column read 255. Every
                # cell with elements is judged: judging the first one only
                # let a float64 2.5 after an int16 cell be stored as 2, and
                # refused a batch of empty float64 cells.
                if (held := self._floating.get(name)) is not None:
                    want = ("vla", held)
                is_listed = name in self._listed
                found = _vla_element_dtypes(value, want[1] if is_listed else None)
                if is_listed or found - {want[1]}:
                    arrays = [
                        tensor_array(cell) if is_tensor(cell) else number_array(cell)
                        for cell in value
                        if cell is not None
                    ]
                    for dtype in sorted(found, key=str):
                        if held is not None and np.can_cast(dtype, held, "safe"):
                            continue
                        if not _keeps_digits(dtype, want[1], arrays):
                            if np.dtype(want[1]).kind in "iu" and not all(
                                array.dtype.kind != "f" or np.isfinite(array).all()
                                for array in arrays
                            ):
                                from ._int_checks import not_finite_error

                                raise not_finite_error(name, want[1])
                            raise TypeError(
                                f"column {name!r}: variable-length cells of "
                                f"dtype {dtype} cannot be stored in the "
                                f"column's {want[1]} cells (fixed by the first "
                                "batch) without loss"
                            )
                    cols[name] = _cast_vla_cells(value, want[1])

        cols = {name: flatten_cells(name, value)[0] for name, value in cols.items()}
        # The first batch's schema and the header's TZEROn: a caller's TZERO
        # stores every batch alike. Looked up again per batch, a header of
        # many cards was searched for every batch.
        prepared, _, _ = _prepare_unsigned_table_data_for_write(
            cols,
            self._schema,
            ascii_table=self._ascii,
            zeros=self._zeros,
            header=self._caller_header if self._ascii else None,
            laid_out=True,
        )
        data, nulls = split_logical_nulls(
            _normalize_cpp_table_data(prepared, fixed_strings=True)
        )
        for name, width in self._widths.items():
            values = data[name]
            if isinstance(values, _FixedWidthStrings):  # which are ASCII
                if values.width <= width:
                    continue
                # Most of it can be padding.
                values = data[name] = values.tolist()
            self._check_strings(name, values, width)
        self._native.write(data, nulls)

    def _fitting_texts(self, name: str, values: list[str], width: int) -> list[str]:
        """*values*, which are texts of cells that have several of them."""
        longest = max(map(len, values), default=0)
        if longest > width:
            raise ValueError(
                f"column {name!r}: a {longest}-character string does not fit the "
                f"{width} characters that each text of a cell has, fixed by the first "
                "batch or the schema"
            )
        return values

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
            self._native.write_bytes(rows)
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
