"""Rows of tables, as tensors or for Arrow.

Every read of a table goes through :func:`open_table`. The rows, the filters and
the decoding of text are in the native library.
"""

from __future__ import annotations

import codecs
import functools
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple, cast

from torchfits import _native

from .._errors import FileChangedError, HDUTypeError, UnknownColumnError
from .._io_engine._hdu_lookup import call_with_lookup
from .._io_engine.one_version import Changed, ScanWatch, Watch, until_same
from .._io_engine.which_hdu import is_auto, which_hdu
from .._string_decode import column_decode_context, decode_errors_of
from .._where import (
    columns_for,
    parse_for,
    parse_where_expression,
    subjects_of,
    where_columns_from_ast,
)
from ._cell_shape import (
    blank_byte_ends,
    blank_ends,
    shape_for_places,
    widths_of_texts,
)
from .utils import _normalize_row_slice

if TYPE_CHECKING:
    from ..hdu import Header

# The encodings that the native library knows, by the names that Python has.
_NATIVE_ENCODINGS = {"ascii": "ascii", "utf-8": "utf-8", "iso8859-1": "latin-1"}

COMPLEX_ERROR = (
    "complex table columns (TFORM 'C'/'M') are not supported by the Arrow "
    "table APIs (pyarrow has no complex type); use torchfits.table.read_torch() "
    "or torchfits.read(..., mode='table') for torch complex tensors"
)


class Text(NamedTuple):
    """What the readers for Arrow make of a column of text."""

    decodes: bool = True
    encoding: str = "ascii"
    strips: bool = True

    @property
    def codec(self) -> str:
        return codecs.lookup(str(self.encoding)).name


def row_window(row_slice: Any) -> tuple[int, int | None]:
    """The first row and the one behind the last, counted from 0."""
    start_row, num_rows = _normalize_row_slice(row_slice)
    return start_row - 1, None if num_rows == -1 else start_row - 1 + num_rows


def window_in(row_slice: Any) -> Callable[[int], tuple[int, int]]:
    """:func:`row_window` for a table with any number of rows. A function that does the
    same is one already."""
    if callable(row_slice):
        return cast("Callable[[int], tuple[int, int]]", row_slice)
    start, stop = row_window(row_slice)
    return lambda count: (start, count if stop is None else min(stop, count))


def _row_numbers(rows: Any, count: int) -> list[int]:
    """The rows as integers, after a check of each of them."""
    numbers = []
    for row in rows:
        number = int(row)
        # int() makes 0 out of -0.5. A text has no order.
        if number < 0 or not isinstance(row, str) and row < 0:
            raise ValueError(f"rows must be non-negative (0-based), got {row!r}")
        if number >= count:
            raise IndexError(f"row {number} out of range for a {count}-row table")
        numbers.append(number)
    return numbers


# A header can say that a table has 2**63 rows without any bytes, and a scan of them
# would never end. _native reads as many of them in one call.
MOST_WITHOUT_BYTES = 1 << 25


class OpenTable:
    """A table that stays open, whatever its name leads to later."""

    def __init__(self, native: Any, path: str) -> None:
        self.native = native
        self.path = path
        self.hdu: int = native.hdu
        # The header, a schema, and the same schema with the notes of this header.
        self._noted: tuple[Any, Any, Any] = (None, None, None)

    @property
    def num_rows(self) -> int:
        return int(self.native.num_rows)

    @property
    def row_bytes(self) -> int:
        return int(self.native.row_bytes)

    def version(self) -> Any:
        """The version of its file, as ``path_version`` gives it."""
        return self.native.version

    def header(self) -> Header:
        from ..hdu import Header

        return Header._from_text(self.native.header_text())

    def tensors(
        self,
        columns: Sequence[str] | None = None,
        start: int = 0,
        stop: int | None = None,
        *,
        rows: Any = None,
        where: str | None = None,
        device: Any = "cpu",
        **moves: bool,
    ) -> dict[str, Any]:
        """The columns as tensors. One with arrays of different lengths becomes a
        list with the tensor of each row."""
        # The native library brings rows to a GPU while it reads the next ones.
        is_gpu = str(device).startswith("cuda")
        native = {"device": device} if is_gpu else {}
        found = self._ask(self.native.read, columns, start, stop, rows, where, **native)
        is_moved = not is_gpu and str(device) != "cpu"
        for name, value in found.items():
            if isinstance(value, tuple):
                values, offsets = value
                if is_moved:
                    values = _moved(values, device, **moves)
                sizes = offsets.diff().tolist()
                # It is safe, because nobody has the tensor of all values, which
                # split() would tell of every change in the others.
                found[name] = list(values.unsafe_split_with_sizes(sizes))
            elif is_moved:
                found[name] = _moved(value, device, **moves)
        return dict(found)

    def arrow(
        self,
        columns: Sequence[str] | None = None,
        start: int = 0,
        stop: int | None = None,
        *,
        rows: Any = None,
        where: str | None = None,
        text: Text = Text(),
        nulls: bool = True,
        header: Header | None = None,
    ) -> Any:
        """The columns as a ``pyarrow.RecordBatch``, with what ``header`` says about
        them in the metadata."""
        import pyarrow as pa

        encoding = _NATIVE_ENCODINGS.get(text.codec) if text.decodes else None
        options: dict[str, Any] = {
            "nulls": nulls,
            "strip": text.strips,
            "encoding": encoding,
        }
        window = (start, stop, rows)
        try:
            if where is not None and text.decodes and encoding is None:
                raise UnicodeError(f"the filters do not know {text.codec}")
            native = self._ask(
                self.native.read_arrow, columns, *window, where, **options
            )
        except UnicodeError:
            if where is None:
                raise
            test = where

            def find_and_read() -> Any:
                with Watch(self.path, self.version):
                    found = self._find_decoded(test, *window, text, nulls)
                    read = self.native.read_arrow
                    return self._ask(read, columns, 0, None, found, None, **options)

            native = until_same(self.path, find_and_read)
        batch = pa.record_batch(native)
        if text.decodes:
            # The native library knows the cells of several texts, where a zero byte
            # ends only one of them.
            split = {} if encoding is not None else widths_of_texts(self.header())
            batch = _decoded(pa, batch, text, split)
        if header is None:
            return batch
        # All batches of a scan have the same columns.
        known, plain, noted = self._noted
        if known is not header or not batch.schema.equals(plain):
            noted = _noted(pa, batch.schema, header, self.hdu)
            self._noted = (header, batch.schema, noted)
        return pa.RecordBatch.from_arrays(batch.columns, schema=noted)

    def find(
        self, where: str, start: int = 0, stop: int | None = None, *, rows: Any = None
    ) -> Any:
        """The numbers of the rows for which ``where`` holds: a tensor of int64, or an
        array of NumPy inside of ``numpy_export()``."""

        def find(_columns: None, start: int, stop: int | None, **options: Any) -> Any:
            return self.native.find(options.pop("where"), start, stop, **options)

        return self._ask(find, None, start, stop, rows, where)

    def _find_decoded(
        self,
        where: str,
        start: int,
        stop: int | None,
        rows: Any,
        text: Text,
        nulls: bool,
    ) -> list[int]:
        """The same after Python has decoded the text that ``where`` compares."""
        import pyarrow as pa

        from ..fits_schema import iter_table_columns

        test = self._test(where)
        names = where_columns_from_ast(test)
        data: dict[Any, Any] = self.tensors(names, start, stop, rows=rows)
        header = self.header()
        described = iter_table_columns(header, selected=set(names))
        texts = [column.name for column in described if column.tform_info.is_string]
        widths = widths_of_texts(header)
        for subject in subjects_of(test):
            if isinstance(subject, tuple) and subject[1] in texts:
                name = subject[1]
                cells = _of_cells(data[name], subject, widths.get(name), True)
                binary = pa.array(
                    map(bytes, cells.flatten(0, -2).tolist()),
                    pa.binary(cells.shape[-1]),
                )
                found = decode(pa, binary, text, name).to_pylist()
                data[subject] = _cells(found, name, False)[0]
                if subject[0] == "each":
                    data[subject] = data[subject].unflatten(0, cells.shape[:-1])
        if texts:
            decoded = self.arrow(texts, start, stop, rows=rows, text=text)
            data.update((name, decoded.column(name).to_pylist()) for name in texts)
        found = matching_rows(data, where, header, nulls=nulls).tolist()
        return [int(rows[at]) if rows is not None else start + at for at in found]

    def _ask(
        self,
        method: Any,
        columns: Sequence[str] | None,
        start: int,
        stop: int | None,
        rows: Any,
        where: str | None,
        **options: Any,
    ) -> Any:
        names = list(columns) if columns else None
        test = None if where is None else self._test(where)
        try:
            return method(names, start, stop, rows=rows, where=test, **options)
        except NotImplementedError as exc:
            raise NotImplementedError(f"{COMPLEX_ERROR}: {exc}") from exc
        except UnicodeError:
            raise
        except (ValueError, TypeError):
            self._check_names(names, where)
            if rows is None:
                raise
            checked = _row_numbers(rows, self.num_rows)
            return method(names, start, stop, rows=checked, where=test, **options)

    def _test(self, where: str) -> tuple[Any, ...]:
        """The parts of a condition on the columns of this table."""
        from ..fits_schema import iter_table_columns

        def numbers() -> list[str]:
            columns = iter_table_columns(self.header())
            return [c.name for c in columns if c.tform_info.code not in ("A", "L")]

        def shape(name: str) -> tuple[int, ...]:
            for column in iter_table_columns(self.header(), selected={name}):
                return shape_for_places(column)
            self._check_names([], where)
            raise ValueError(f"where cannot take a value out of column '{name}'")

        return parse_for(where, self.native.columns, numbers, shape)

    def _check_names(self, columns: list[str] | None, where: str | None) -> None:
        """Say which columns the table lacks."""
        known = self.native.columns
        wanted = [("", columns or [])]
        if where is not None:
            tested = where_columns_from_ast(parse_where_expression(where))
            wanted.append((f"where={where!r}: ", tested))
        for prefix, names in wanted:
            missing = [name for name in names if name not in known]
            if missing:
                raise UnknownColumnError.for_names(
                    missing, known, path=self.path, hdu=self.hdu, prefix=prefix
                )


def open_table(path: str, hdu: Any = 1) -> OpenTable:
    """Open the table with this number or name, compressed or not. With None or
    ``"auto"``, that is the first table of the file."""
    path, hdu = which_hdu(path, hdu, usual=1)
    hdu = None if is_auto(hdu) else hdu
    try:
        table = call_with_lookup(path, hdu, _native.Table, path, hdu, expect="table")
    except RuntimeError as error:
        if hdu is None and str(error).endswith("the file has no table"):
            raise HDUTypeError.without_tables(path) from None
        raise
    return OpenTable(table, path)


class Scan:
    """The rows of a table in parts, all of them from one version of its file.

    It begins again if another program changes the file before somebody has a part, and
    fails if one does so later. ``prepare`` gets the open table, checks what somebody
    wants of it, and returns what reads the rows from a first to a last one. That gives
    None for a part that nobody needs.
    """

    def __init__(
        self,
        path: str,
        hdu: Any,
        prepare: Callable[[OpenTable], Callable[[int, int], Any]],
    ) -> None:
        self._path = path
        self._hdu = hdu
        self._prepare = prepare
        until_same(path, self._begin)

    def _begin(self) -> None:
        self._is_fresh = False
        self._table = open_table(self._path, self._hdu)
        self._watch = ScanWatch(self._path, self._table.version)
        with self._watch:
            self._read = self._prepare(self._table)
        self._is_fresh = True

    def follow(self, path: str | None) -> None:
        """Take the next parts from ``path``, another copy of the same file. With None,
        close the one that is open: a file that is gone keeps its room on the disk for as
        long as somebody has it open."""
        if path is None:
            if self._path:
                del self._table, self._watch, self._read
            self._path = ""
        elif path != self._path:
            self._path = path
            until_same(path, self._begin)

    def header(self) -> Header:
        """The header of the table that is open now."""
        return self._table.header()

    def parts(
        self, window: Callable[[int], tuple[int, int]], size: int
    ) -> Iterator[Any]:
        """The rows in parts of ``size``. ``window`` gives the first row and the one
        behind the last, for the number of rows that the table has."""
        for part, _ in self.numbered(window, size):
            yield part

    def numbered(
        self, window: Callable[[int], tuple[int, int]], size: int
    ) -> Iterator[tuple[Any, int]]:
        """The :meth:`parts`, each with the number of the row behind it."""

        def first() -> tuple[Any, int, int]:
            if not self._is_fresh:
                self._begin()
            self._is_fresh = False
            with self._watch:
                start, last = window(self._table.num_rows)
                if last - start > MOST_WITHOUT_BYTES and not self._table.row_bytes:
                    raise RuntimeError(
                        "Invalid table geometry: there are no bytes for "
                        f"{last - start} rows"
                    )
                for row in range(start, last, size):
                    part = self._read(row, min(row + size, last))
                    if part is not None:
                        break
                else:
                    row, part = last, None
            self._is_fresh = True
            return part, row + size, last

        part, row, last = until_same(self._path, first)
        while part is not None:
            yield part, min(row, last)
            part = None
            while part is None and row < last:
                try:
                    with self._watch:
                        part = self._read(row, min(row + size, last))
                except Changed as changed:
                    raise FileChangedError.for_path(
                        self._path,
                        "the file has changed since this scan gave its first rows; "
                        "scan it again",
                    ) from changed.__cause__
                row += size


def matching_rows(
    data: Mapping[Any, Any],
    where: str,
    header: Mapping[str, Any] | None = None,
    *,
    nulls: bool = True,
) -> Any:
    """The numbers of the rows of columns in memory that pass a test, as an int64
    tensor.

    A tensor of bytes with two axes is text, unless ``header`` says otherwise. The
    header also says which numbers stand for missing values, which counts with ``nulls``.
    What a test takes of the cells of a column can be there by itself, with its tuple as
    key.
    """
    import torch

    from ..fits_schema import column_null_sentinel_map, iter_table_columns

    names = columns_for(where, data)
    missing = [name for name in names if name not in data]
    if missing:
        prefix = f"where={where!r}: "
        known = [name for name in data if isinstance(name, str)]
        raise UnknownColumnError.for_names(missing, known, prefix=prefix)
    header = header or {}
    described = {
        column.name: column
        for column in iter_table_columns(header, selected=set(names))
    }
    vectors = {c.name for c in described.values() if not c.tform_info.is_string}
    widths = widths_of_texts(header)
    cells = functools.cache(lambda name: _cells(data[name], name, name in vectors))

    def has_numbers(name: str) -> bool:
        try:
            values, is_text = cells(name)
        except ValueError:  # there will be an error for its arrays
            return True
        return not is_text and values.dtype is not torch.bool

    def shape(name: str) -> tuple[int, ...]:
        values, is_text = cells(name)
        axes = tuple(values.shape[1:-1] if is_text else values.shape[1:])
        if name in described and len(axes) < 2:
            said = shape_for_places(described[name])
            if is_text or math.prod(said) == math.prod(axes):
                return said
        return axes

    test = parse_for(where, data, lambda: filter(has_numbers, names), shape)
    sentinels = column_null_sentinel_map(header) if nulls else {}
    columns, missing_values = {}, {}
    for subject in subjects_of(test):
        name = subject if isinstance(subject, str) else subject[1]
        if name == subject:
            values = comparable(data[name], name, name in vectors)
            if name in widths and values.dim() == 2:
                values = blank_byte_ends(values, widths[name])
        elif subject in data:
            values = data[subject]
        else:
            values, is_text = cells(name)
            values = _of_cells(values, subject, widths.get(name), is_text)
        columns[subject] = values
        if type(sentinels.get(name)) is int:
            missing_values[subject] = sentinels[name]
    return _native.matching_rows(columns, test, missing_values)


def _of_cells(
    values: Any, subject: tuple[Any, ...], width: int | None, is_text: bool
) -> Any:
    """What a test takes of the cells of a tensor: one of the values, or all along one
    axis. Texts have another axis for their bytes, and *width* of them if the axes of
    the tensor do not say it."""
    if not is_text:
        values = values.reshape(len(values), math.prod(values.shape[1:]))
    else:
        width = values.shape[-1] if values.dim() > 2 or width is None else width
        count = math.prod(values.shape[1:]) // max(width, 1)
        values = values.flatten(1)[:, : count * width].unflatten(1, (count, width))
    return values if subject[0] == "each" else values[:, subject[2]]


def _cells(value: Any, name: str, is_vector: bool) -> tuple[Any, bool]:
    """A column in memory as a tensor, and whether that is the bytes of a text."""
    import torch

    if isinstance(value, (list, tuple)):
        if any(
            isinstance(cell, (list, tuple)) or hasattr(cell, "ndim") for cell in value
        ):
            raise ValueError(f"where does not support list/VLA column '{name}'")
        if not any(isinstance(cell, (str, bytes)) for cell in value):
            return torch.tensor(value), False
        cells = [
            cell if isinstance(cell, bytes) else str(cell).encode() for cell in value
        ]
        width = max(1, *map(len, cells))
        text = bytearray(b"".join(cell.ljust(width, b"\0") for cell in cells))
        return torch.frombuffer(text, dtype=torch.uint8).view(-1, width), True
    if not isinstance(value, torch.Tensor):
        if value.dtype.kind in "SUO":
            return _cells(value.tolist(), name, is_vector)
        value = torch.as_tensor(value)
    value = value.detach().cpu()
    return value, value.dtype == torch.uint8 and not is_vector and value.dim() > 1


def comparable(value: Any, name: str, is_vector: bool) -> Any:
    """A column in memory as a tensor with a value for each row, or with text."""
    value, is_text = _cells(value, name, is_vector)
    if value.dim() == 2 and value.shape[1] == 1 and not is_text:
        return value[:, 0]
    if value.dim() > (2 if is_text else 1):
        raise ValueError(
            f"where does not support fixed-size vector column '{name}' by itself: take "
            f"one of its values, such as {name}[0], or all of them in any(...), "
            f"all(...), sum({name}) and the like"
        )
    return value


def take_rows(data: Mapping[str, Any], rows: Any) -> dict[str, Any]:
    """A copy of these rows of columns in memory. What has no rows stays as it is."""
    import torch

    tensors = {k: v for k, v in data.items() if isinstance(v, torch.Tensor)}
    # It is None for tensors on another device, or with gradients.
    taken = _native.take_rows([list(tensors.values())], rows) if tensors else []
    if taken is None:
        # No index_select, which older versions of torch have not for uint16,
        # uint32 and uint64.
        taken = [value[rows.to(value.device)] for value in tensors.values()]
    found = dict(zip(tensors, taken))
    picked = rows.tolist() if len(tensors) < len(data) else []

    def some(value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            return type(value)(value[row] for row in picked)
        return value[picked]

    return {
        name: found[name] if name in found else some(value)
        for name, value in data.items()
    }


def _moved(value: Any, device: Any, **moves: bool) -> Any:
    from .._io_engine.device import move_table_columns

    return move_table_columns({"": value}, device, **moves)[""]


def _decoded(pa: Any, batch: Any, text: Text, split: Mapping[str, int]) -> Any:
    """Decode the text that the native library has left as bytes. The columns in *split*
    have several texts of this width in each cell."""

    of_bytes = (
        pa.lib.Type_FIXED_SIZE_BINARY,
        pa.lib.Type_BINARY,
        pa.lib.Type_LARGE_BINARY,
    )
    schema = batch.schema
    is_bytes = [typ.id in of_bytes for typ in schema.types]
    if True not in is_bytes:
        return batch
    columns = [
        decode(pa, column, text, name, split.get(name)) if has_bytes else column
        for name, column, has_bytes in zip(schema.names, batch.columns, is_bytes)
    ]
    return pa.RecordBatch.from_arrays(columns, schema.names)


def decode(pa: Any, cells: Any, text: Text, name: str, split: int | None = None) -> Any:
    """Strings from a column of bytes, whose cells can have the same length or not. If
    each is *split* into texts of so many bytes, all of these stay in the string."""
    codec, is_fixed = text.codec, pa.types.is_fixed_size_binary(cells.type)
    width = cells.type.byte_width if is_fixed else 0
    if codec in _NATIVE_ENCODINGS and len(cells) and width:
        start = cells.offset * width
        data = memoryview(cells.buffers()[1])[start : start + len(cells) * width]
        batch = _native.decode_text(
            data.cast("B", (len(cells), width)),
            _NATIVE_ENCODINGS[codec],
            strip=text.strips,
        )
        strings = pa.record_batch(batch).column(0)
        if not pa.types.is_fixed_size_binary(strings.type):
            return strings
    # An encoding that it does not know, or bytes that are wrong in it.
    errors = decode_errors_of(text.encoding)
    parts = [
        blank_ends(cell, split) if split else cell.split(b"\0", 1)[0]
        for cell in cells.to_pylist()
    ]
    with column_decode_context(name):
        found = [part.decode(codec, errors) for part in parts]
    if text.strips:
        found = [string.rstrip(" ") for string in found]
    return pa.array(found, pa.string())


# The keywords of a column that its field in Arrow has as metadata.
_NOTES = ("tform", "tunit", "tdim", "tnull", "tscal", "tzero")


def _noted(pa: Any, schema: Any, header: Header, hdu: int) -> Any:
    """The schema of a batch, with what the header says about its columns."""
    notes, of_table = notes_of(header, hdu, schema.names)
    fields = [field.with_metadata(notes.get(field.name)) for field in schema]
    return pa.schema(fields, metadata=of_table)


def notes_of(
    header: Header, hdu: int, names: Sequence[str]
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """What the header says about the columns with these names, and about the table."""
    from ..fits_schema import iter_table_columns

    # A blank field is a missing value in a table of text whose TNULLn is empty.
    is_text = str(header.get("XTENSION", "")).strip().upper() == "TABLE"
    notes: dict[str, dict[str, str]] = {}
    for column in iter_table_columns(header, selected=set(names)):
        found = notes[column.name] = {}
        for key in _NOTES:
            if key == "tunit":
                value = header.get(f"TUNIT{column.index}")
            else:
                value = getattr(column, key)
            if value is None or value == "" and not (key == "tnull" and is_text):
                continue
            found[f"fits_{key}"] = str(value)
    return notes, {"fits_hdu": str(hdu)}
