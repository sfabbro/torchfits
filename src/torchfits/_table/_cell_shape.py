"""N-D table cells: ``TDIMn`` on read (``shape_cells=True``) and on write.

FITS ``TDIMn = '(a,b,c)'`` describes a cell of ``a*b*c`` elements in which
``a`` varies fastest (Fortran order). In C order -- numpy, torch, Arrow's
nested lists -- that cell has shape ``(c, b, a)``. A column of such cells
reads as a tensor of shape ``(nrows, c, b, a)`` / an Arrow
``FixedSizeList<FixedSizeList<FixedSizeList<T>[a]>[b]>[c]``, and an array of
shape ``(nrows, c, b, a)`` is written as ``TFORM = 'a*b*c<code>'`` with
``TDIM = '(a,b,c)'``.

A string (``A``) column's ``TDIM = '(w,a,b)'`` describes an ``(b, a)``
array of strings of ``w`` characters each: with ``shape_cells=True`` it reads
as nested lists of strings (Arrow) or a ``(nrows, b, a, w)`` ``uint8`` tensor,
and an ``(nrows, b, a)`` array of strings is written as ``TFORM = 'n A'`` with
that ``TDIM``. Without ``shape_cells`` it stays one string per row.
"""

from __future__ import annotations

import itertools
import math
import re
from typing import Any, Callable, Mapping, Optional

from .. import fits_schema
from .._native_arrays import is_tensor
from .._numpy import arrow_array, arrow_dtype, in_one_piece, np, tensor_array

_TDIM_RE = re.compile(r"^\s*\(\s*(\d+(?:\s*,\s*\d+)*)\s*\)\s*$")


def parse_tdim(tdim: Any) -> Optional[tuple[int, ...]]:
    """``'(a,b,c)'`` -> ``(a, b, c)`` (FITS order), or None when malformed."""
    if tdim is None:
        return None
    match = _TDIM_RE.match(str(tdim))
    if match is None:
        return None
    dims = tuple(int(part) for part in match.group(1).split(","))
    if any(dim <= 0 for dim in dims):
        return None
    return dims


def tdim_for_cell_shape(shape: tuple[int, ...]) -> str:
    """C-order cell shape ``(c, b, a)`` -> ``'(a,b,c)'``."""
    return "(" + ",".join(str(int(dim)) for dim in reversed(shape)) + ")"


def cell_shape_from_tdim(tdim: Any, repeat: int) -> Optional[tuple[int, ...]]:
    """The C-order cell shape a ``TDIM`` gives a column of ``repeat`` elements.

    None when the TDIM is missing or malformed, has fewer than two axes (the
    cell is already a vector) or does not describe the whole cell.
    """
    dims = parse_tdim(tdim)
    if dims is None or len(dims) < 2 or math.prod(dims) != int(repeat):
        return None
    return tuple(reversed(dims))


_SHAPED_CODES = frozenset({"L", "X", "B", "I", "J", "K", "E", "D", "C", "M", "A"})


def header_cell_shapes(
    header: Mapping[str, Any], selected: Optional[set[str]] = None
) -> dict[str, tuple[int, ...]]:
    """``{column: C-order cell shape}`` of the header's shapeable TDIM columns.

    A string column's shape ends with the string width (``'(5,2)'`` ->
    ``(2, 5)``): its ``uint8`` tensor takes that shape, and Arrow nests the
    strings over the leading axes.
    """
    out: dict[str, tuple[int, ...]] = {}
    for col in fits_schema.iter_table_columns(header, selected=selected):
        info = col.tform_info
        if info.vla or info.code not in _SHAPED_CODES or not col.tdim:
            continue
        shape = cell_shape_from_tdim(col.tdim, info.repeat)
        if shape is not None:
            out[col.name] = shape
    return out


_SPLIT_FORMAT_RE = re.compile(r"\d*A(\d+)")


def is_format_of_texts(format: Any) -> bool:
    """Whether a column with this ``TFORM`` has texts of a fixed length."""
    info = None if format is None else fits_schema.parse_tform(str(format))
    return info is not None and info.code == "A" and not info.vla


def width_of_each_text(format: Any, dim: str | None) -> int | None:
    """How long each text is in cells with this ``TFORM`` and ``TDIM`` that hold
    several. None for one text in each cell."""
    if format is None or not is_format_of_texts(format):
        return None
    info = fits_schema.parse_tform(str(format))
    shape = shape_of_texts(fits_schema.TableColumnMeta(1, "", str(format), info, dim))
    return shape[-1] if shape else None


def shape_of_texts(column: fits_schema.TableColumnMeta) -> tuple[int, ...] | None:
    """The shape of the characters in a cell that has several texts, each of which has
    its own end, as ``TDIMn`` or a format such as ``15A5`` says. The last axis is the
    length of a text. None for a column with one text in each cell."""
    info = column.tform_info
    if info.code != "A" or info.vla:
        return None
    dims = parse_tdim(column.tdim)
    if dims is None:
        match = _SPLIT_FORMAT_RE.fullmatch(info.tform)
        dims = (int(match[1]),) if match else (0,)
    width = dims[0]
    if not 0 < width < info.repeat:
        return None
    if len(dims) == 1 or math.prod(dims) > info.repeat:
        return (info.repeat // width, width)
    return tuple(reversed(dims))


def widths_of_texts(header: Mapping[str, Any]) -> dict[str, int]:
    """How long each text is, for the columns that have several in each cell."""
    found = {}
    for column in fits_schema.iter_table_columns(header):
        shape = shape_of_texts(column)
        if shape is not None:
            found[column.name] = shape[-1]
    return found


def shape_for_places(column: fits_schema.TableColumnMeta) -> tuple[int, ...]:
    """The axes along which ``where=`` counts the values of a cell, or its texts. One
    value in a row has none."""
    info = column.tform_info
    if info.vla:
        raise ValueError(f"where does not support list/VLA column '{column.name}'")
    if info.code == "A":
        return (shape_of_texts(column) or ())[:-1]
    shape = cell_shape_from_tdim(column.tdim, info.repeat)
    return shape or (() if info.repeat == 1 else (info.repeat,))


def blank_ends(cell: Any, width: int) -> Any:
    """A cell, as ``str`` or ``bytes``, whose texts have so many characters each, with
    blanks for zero bytes: these end a text, and what is behind them means nothing."""
    zero = "\0" if isinstance(cell, str) else b"\0"
    if zero not in cell:
        return cell
    texts = (cell[start : start + width] for start in range(0, len(cell), width))
    return cell[:0].join(text.split(zero, 1)[0].ljust(len(text)) for text in texts)


def blank_byte_ends(value: Any, width: int) -> Any:
    """:func:`blank_ends` for the bytes of the texts of each row, as an array or a
    tensor with a row for each cell."""
    rows = value.reshape(len(value), math.prod(value.shape[1:]))
    is_zero = rows == 0
    if not is_zero.any():
        return rows
    count = rows.shape[1] // width
    whole = count * width
    texts = is_zero[:, :whole].reshape(len(rows), count, width)
    rows = rows.clone() if is_tensor(rows) else np.array(rows)
    rows[:, :whole][(texts.cumsum(2) > 0).reshape(len(rows), whole)] = 32
    rows[:, whole:][is_zero[:, whole:].cumsum(1) > 0] = 32
    return rows


def shape_batch(
    pa: Any, batch: Any, shapes: Mapping[str, tuple[int, ...]], text: Any
) -> Any:
    """Nest the TDIM columns of a ``RecordBatch`` whose text is still bytes.

    A cell of text is cut into its strings first, and then they are decoded as
    :class:`.rows.Text` says.
    """
    from .rows import decode

    columns, fields = [], []
    for field, column in zip(batch.schema, batch.columns):
        shape = shapes.get(field.name, ())
        if pa.types.is_fixed_size_binary(field.type):
            count = math.prod(shape[:-1])
            is_shaped = len(shape) > 1 and field.type.byte_width == math.prod(shape)
            shape = shape[:-1] if is_shaped and count else ()
            if shape:
                column = pa.FixedSizeBinaryArray.from_buffers(
                    pa.binary(field.type.byte_width // count),
                    len(column) * count,
                    [None, column.buffers()[1]],
                    offset=column.offset * count,
                )
            if text.decodes:
                column = decode(pa, column, text, field.name)
        elif pa.types.is_binary(field.type) or pa.types.is_large_binary(field.type):
            shape = ()  # texts of any length (``PA``)
            if text.decodes:
                column = decode(pa, column, text, field.name)
        elif (
            pa.types.is_fixed_size_list(field.type)
            and field.type.list_size == math.prod(shape)
            and shape
        ):
            column = column.flatten()
        else:
            shape = ()
        for size in reversed(shape):
            column = pa.FixedSizeListArray.from_arrays(column, size)
        columns.append(column)
        fields.append(field.with_type(column.type))
    schema = pa.schema(fields, metadata=batch.schema.metadata)
    return pa.RecordBatch.from_arrays(columns, schema=schema)


# -- read side: torch -------------------------------------------------------------


def shape_torch_columns(data: Any, shapes: Mapping[str, tuple[int, ...]]) -> Any:
    """Reshape ``(nrows, prod)`` tensors of a column dict to ``(nrows, *shape)``."""
    if not shapes or not isinstance(data, dict):
        return data
    out = dict(data)
    for name, shape in shapes.items():
        value = out.get(name)
        if value is None or not hasattr(value, "reshape") or not hasattr(value, "dim"):
            continue
        if value.dim() == 0:
            continue
        nrows = int(value.shape[0])
        if value.numel() != nrows * math.prod(shape):
            continue
        out[name] = value.reshape(nrows, *shape)
    return out


# -- write side -------------------------------------------------------------------


def _ndim(value: Any) -> int:
    ndim = getattr(value, "ndim", None)
    if ndim is None and hasattr(value, "dim"):
        ndim = value.dim()
    return int(ndim or 0)


def _is_string_array(value: Any) -> bool:
    kind = getattr(getattr(value, "dtype", None), "kind", None)
    return kind in ("U", "S", "O")


def _string_width(value: Any) -> int:
    """Declared character width of a numpy ``U``/``S`` array (at least 1)."""
    dtype = value.dtype
    width = dtype.itemsize // 4 if dtype.kind == "U" else dtype.itemsize
    return max(int(width), 1)


def flatten_string_cells(
    name: str, value: Any, dim: Any = None
) -> tuple[Any, Optional[str]]:
    """``(nrows, *cell)`` strings -> ``(nrows,)`` strings of ``prod(cell) * w``.

    Each element is blank-padded to the width ``w`` -- the array's declared
    width, or the first ``TDIM`` axis of ``dim`` -- and the elements of a cell
    are concatenated, the layout a ``TFORM = 'nA'`` / ``TDIM = '(w,...)'``
    column stores. Arrays with fewer than two axes are returned unchanged.
    """
    if _ndim(value) < 2:
        return value, None
    arr = np.asarray(value)
    if arr.dtype.kind == "O":
        # A missing (None) element is a blank one, not the text 'None'.
        blank = np.frompyfunc(lambda v: "" if v is None else v, 1, 1)
        arr = blank(arr).astype(str)
    shape = tuple(int(d) for d in arr.shape[1:])
    width = _string_width(arr)
    if dim is not None:
        given = parse_tdim(dim)
        if given is None or tuple(reversed(given[1:])) != shape:
            raise ValueError(
                f"Column '{name}' holds string cells of shape {shape}, which "
                f"dim={dim!r} does not describe (expected '(width,"
                + ",".join(str(d) for d in reversed(shape))
                + ")')"
            )
        if given[0] < width:
            longest = int(np.char.str_len(arr).max(initial=0))
            if longest > given[0]:
                raise ValueError(
                    f"Column '{name}' has a {longest}-character string, wider "
                    f"than the {given[0]} characters dim={dim!r} gives each element"
                )
        width = int(given[0])
    nrows = int(arr.shape[0])
    count = math.prod(shape)
    if count == 0:
        # No 0-width column to store, as for a numeric one.
        raise ValueError(
            f"Column '{name}' has zero elements per row (shape {arr.shape}); "
            "zero-width vector columns are not supported: drop the column or "
            "give it at least one element"
        )
    kind = "S" if arr.dtype.kind == "S" else "U"
    padded = arr.reshape(nrows * count).astype(f"{kind}{width}")
    if nrows:
        # np.char.ljust takes the max of the widths: none in a 0-size array.
        padded = np.char.ljust(padded, width)
    joined = padded.view(f"{kind}{width * count}").reshape(nrows)
    tdim = "(" + ",".join(str(d) for d in (width, *reversed(shape))) + ")"
    return joined, tdim


def with_joined_texts(rows: Any, header: Mapping[str, Any]) -> Any:
    """*rows* for a table with this *header*, in which the texts of one cell, such as
    ``["r", "i"]``, are one text, where each is as long as ``TDIMn`` says. ``ValueError``
    if a cell has more or fewer of them than the column."""
    from ._mutation_coerce import _clip_strings_to_width

    if not isinstance(rows, Mapping):
        return rows
    names = {str(name) for name, value in rows.items() if _can_be_texts(value)}
    layout = layout_of_texts(header, names) if names else {}
    joined = {}
    for name, (repeat, shape) in layout.items():
        value = rows.get(name)
        if value is None:
            continue
        if not _is_byte_matrix(value):
            texts = joined_texts(name, value, shape, _clip_strings_to_width)
            if texts is not None:
                joined[name] = texts
        elif shape is not None and math.prod(value.shape[1:]) == repeat:
            joined[name] = blank_byte_ends(value, shape[-1])
    return {**rows, **joined} if joined else rows


def _can_be_texts(value: Any) -> bool:
    """False for arrays and tensors of numbers, which most columns are."""
    dtype = getattr(value, "dtype", None)
    kind = getattr(dtype, "kind", None)
    if isinstance(kind, str):
        return kind in "USO" or _is_byte_matrix(value)
    return not is_tensor(value) or _is_byte_matrix(value)


def layout_of_texts(
    header: Mapping[str, Any], names: set[str]
) -> dict[str, tuple[int, tuple[int, ...] | None]]:
    """The columns of text among the *names*: how many characters their cells have, and
    the shape of these characters if a cell has several texts."""
    return {
        column.name: (column.tform_info.repeat, shape_of_texts(column))
        for column in fits_schema.iter_table_columns(header, selected=names)
        if column.tform_info.code == "A" and not column.tform_info.vla
    }


def joined_texts(
    name: str,
    value: Any,
    shape: tuple[int, ...] | None,
    fit: Callable[[str, list[str], int], list[str]],
) -> list[str] | None:
    """One text for each row of *value*, whose cells have several texts, for a column in
    which a cell has characters of this *shape*. None if *value* has one text per row.
    *fit* returns the texts of a column in no more than so many characters."""
    found = _texts_in_cells(name, value, are_texts=True)
    if found is None:
        return None
    texts, cell = found
    count, wanted = math.prod(cell), math.prod((shape or ())[:-1])
    if count != wanted:
        raise ValueError(
            f"Column '{name}' has {_so_many_texts(wanted)} in each row, and these "
            f"rows have {count}"
        )
    flat = [_plain_text(text) for text in texts]
    if shape is None:
        return flat
    width = shape[-1]
    flat = fit(name, flat, width)
    return [
        "".join(text.ljust(width) for text in flat[start : start + count])
        for start in range(0, len(flat), count)
    ]


def _so_many_texts(count: int) -> str:
    return "one text" if count == 1 else f"{count} texts"


def _is_byte_matrix(value: Any) -> bool:
    """Whether these are the bytes of texts, as ``read_torch`` has them."""
    return _ndim(value) >= 2 and str(value.dtype).endswith("uint8")


def _rows_of_texts(value: Any, are_texts: bool = False) -> Any:
    """The rows of *value*, as an array of NumPy or a list, if their cells have several
    texts, and None if not. It looks at the first one that is there, unless the caller
    knows that they *are_texts*: then all of them can be missing."""
    if not isinstance(value, (np.ndarray, list, tuple)):
        value = _nested_list(value)
    if value is None or len(getattr(value, "shape", (1,))) == 0:
        return None
    if isinstance(value, np.ndarray) and value.dtype.kind != "O":
        return value if value.dtype.kind in "US" and value.ndim > 1 else None
    row = next((cell for cell in value if cell is not None), None)
    if not _is_nest(row):
        return None
    first = _first_part(value)
    if not isinstance(first, (str, bytes)) and not (are_texts and first is None):
        return None
    return value if getattr(value, "ndim", 1) > 1 else list(value)


def _first_part(cells: Any) -> Any:
    """What is not missing and no list, in a list of lists. None without such a part."""
    if not _is_nest(cells):
        return None if cells is np.ma.masked else cells
    return next((p for p in map(_first_part, cells) if p is not None), None)


def _texts_in_cells(
    name: str, value: Any, *, are_texts: bool = False
) -> tuple[list[Any], tuple[int, ...]] | None:
    """The texts of *value* one after the other, and the shape of its cells, if these
    are lists of texts. None for one text per row, and for anything that is no text."""
    rows = _rows_of_texts(value, are_texts)
    if rows is None:
        return None
    if isinstance(rows, np.ndarray):
        texts = np.asarray(rows).ravel().tolist()
        if isinstance(rows, np.ma.MaskedArray):
            masks = np.ma.getmaskarray(rows).ravel().tolist()
            texts = [None if mask else text for mask, text in zip(masks, texts)]
        return texts, tuple(rows.shape[1:])
    cells = [cell.tolist() if hasattr(cell, "tolist") else cell for cell in rows]
    shapes = {_shape_of(cell) for cell in cells if cell is not None}
    shape = shapes.pop()
    if shapes or shape is None:
        raise ValueError(
            f"Column '{name}' takes cells of the same shape, and these rows have "
            "different numbers of texts"
        )
    missing = [None] * math.prod(shape)
    parts = (missing if cell is None else _parts_of(cell) for cell in cells)
    return list(itertools.chain.from_iterable(parts)), shape


def _parts_of(cell: Any) -> list[Any]:
    """What is in a nested list, without its brackets."""
    if not _is_nest(cell):
        return [cell]
    return list(itertools.chain.from_iterable(map(_parts_of, cell)))


def cells_for_format(
    name: str, value: Any, format: Any, *, keeps_integers: bool = False
) -> Any:
    """*value* as one array if its cells are lists of texts, or lists of numbers for a
    column whose *format* gives every cell the same length. Without a format, lists of
    numbers of which some are missing make a column of variable length, unless they are
    nested, for which only a fixed one can be meant.

    Integers become floating point numbers if the format is one for these, unless the
    caller *keeps_integers* to look at them first."""
    info = None if format is None else fits_schema.parse_tform(str(format))
    is_vla = info is not None and info.vla
    if is_vla and _has_fixed_lists(value):
        import pyarrow as pa

        from .utils import arrow_lists, arrow_rows

        rows = arrow_rows(pa, arrow_lists(value))
        return value if rows is None else rows
    if not is_vla and info is not None and is_series_of_nulls(value):
        value = [None] * len(value)
    if not is_vla:
        value = _cells_of_arrow(name, value)
    is_text = is_format_of_texts(format)
    value = with_plain_texts(name, value, are_texts=is_text)
    if is_vla or not _are_cells(value):
        return value
    if is_text:  # nothing but nulls can still be here
        return value.to_pylist() if hasattr(value, "to_pylist") else value
    if hasattr(value, "to_pylist") and info is None:
        return value  # whose type says that the lengths differ
    if hasattr(value, "to_pylist"):
        value = value.to_pylist()
    first = next((cell for cell in value if cell is not None), None)
    if info is None and len(_shape_of(first) or ()) < 2:
        return value
    code = None if info is None else info.code
    value = numbers_in_cells(value, are_logical=None if info is None else code == "L")
    if not isinstance(value, np.ndarray):
        return value
    if info is not None and info.repeat == 1 and value.shape[1:] == (1,):
        value = value.reshape(len(value))  # one value in each row, in brackets
    if keeps_integers or code not in ("E", "D", "C", "M"):
        return value
    if value.dtype.kind == "f" and not isinstance(value, np.ma.MaskedArray):
        return value
    if value.dtype.kind not in "iuf":
        return value
    # Such a column has no integers, and NaN for what is missing.
    return np.asarray(np.ma.filled(value.astype("f8"), np.nan))


def is_series_of_nulls(value: Any) -> bool:
    """Whether this is a column of pandas or polars for lists that has none. The writers
    make empty cells of it, for which only a column of variable length has a place."""
    if not type(value).__module__.startswith(("pandas", "polars")):
        return False
    from .._io_engine._write_helpers import _LISTS_OF_FRAMES

    kind = str(getattr(value, "dtype", "")).lower()
    if not kind.startswith((*map(str.lower, _LISTS_OF_FRAMES), "category")):
        return False
    is_null = value.is_null() if hasattr(value, "is_null") else value.isna()
    return bool(len(value)) and bool(is_null.all())


def _cells_of_arrow(name: str, value: Any) -> Any:
    """A column of Arrow or polars as an array, if its type says that all of its cells
    have the same shape."""
    package = type(value).__module__.partition(".")[0]
    if package == "polars" and str(getattr(value, "dtype", "")).startswith("Array("):
        value = value.to_arrow()
    elif package != "pyarrow":
        return value
    import pyarrow as pa

    from .._io_engine._write_helpers import _arrow_column_values

    column = value if isinstance(value, pa.ChunkedArray) else pa.chunked_array([value])
    is_fixed = pa.types.is_fixed_size_list(column.type)
    if not is_fixed and not isinstance(column.type, pa.FixedShapeTensorType):
        return value
    return _arrow_column_values(column, name=name)


def nan_in_lists(column: Any, *, of_integers: bool = False) -> Any:
    """An Arrow column with NaN for each missing number of its lists, if they have
    floating point numbers, or if the caller wants the same *of_integers* and float64
    holds them. Any other column stays what it is."""
    import pyarrow as pa

    typ = column.type
    if not (pa.types.is_list(typ) or pa.types.is_large_list(typ)) or not len(column):
        return column
    is_integer = of_integers and pa.types.is_integer(typ.value_type)
    if not (is_integer or pa.types.is_floating(typ.value_type)):
        return column
    column = in_one_piece(column)
    parts = column.flatten()
    if not parts.null_count:
        return column
    if is_integer:
        there = arrow_array(parts.drop_null())
        if there.size and (int(there.max()) > 2**53 or int(there.min()) < -(2**53)):
            return column
    column = column.take(pa.array(np.arange(len(column))))  # (starts at its first row)
    kind = pa.ListArray if pa.types.is_list(typ) else pa.LargeListArray
    numbers = column.values
    if is_integer:
        # What a null row has instead of numbers can be anything.
        numbers = numbers.cast(pa.float64(), safe=False)
    numbers = numbers.fill_null(float("nan"))
    mask = column.is_null() if column.null_count else None
    return kind.from_arrays(column.offsets, numbers, mask=mask)


def lists_with_gaps(column: Any) -> list[Any] | None:
    """The rows of an Arrow column of nested lists, or of lists in which numbers are
    missing, as lists of Python: arrays of NumPy would have integers with nulls as
    floating point numbers. None for any other column."""
    import pyarrow as pa

    def is_open(typ: Any) -> bool:
        return bool(pa.types.is_list(typ) or pa.types.is_large_list(typ))

    typ = column.type
    if not is_open(typ):
        return None
    inner = typ.value_type
    if not is_open(inner) and not pa.types.is_fixed_size_list(inner):
        parts = in_one_piece(column).flatten()
        if not pa.types.is_primitive(inner) or not parts.null_count:
            return None
    return column.to_pylist()  # type: ignore[no-any-return]


def cells_of_schema(data: Any, schema: Any) -> dict[str, Any]:
    """Those columns of a table whose cells are lists of numbers or texts that the
    formats in *schema* give a fixed length, as arrays."""
    found: dict[str, Any] = {}
    if not (schema and isinstance(schema, dict)):
        return found
    names = getattr(data, "column_names", None) or getattr(data, "columns", None)
    names = data if isinstance(data, dict) else names if names is not None else ()
    for name in names:
        meta = schema.get(name)
        format = isinstance(meta, dict) and meta.get("format", meta.get("tform"))
        if format and (_are_cells(data[name]) or _has_fixed_lists(data[name])):
            given = data[name]
            value = cells_for_format(name, given, format)
            if value is not given:
                found[name] = value
    return found


def without_columns(data: Any, names: Any) -> Any:
    """An Arrow table with nothing in these columns. Other tables stay what they are."""
    if type(data).__module__.partition(".")[0] != "pyarrow":
        return data
    import pyarrow as pa

    arrays = [
        pa.nulls(len(data)) if name in names else data.column(at)
        for at, name in enumerate(data.column_names)
    ]
    fields = [
        pa.field(name, array.type, metadata=data.schema.field(at).metadata)
        for at, (name, array) in enumerate(zip(data.column_names, arrays))
    ]
    return pa.table(arrays, schema=pa.schema(fields, metadata=data.schema.metadata))


def _has_fixed_lists(value: Any) -> bool:
    """Whether this is a column of Arrow, pandas or polars whose type says how many
    numbers each cell has."""
    if type(value).__module__.partition(".")[0] not in ("pyarrow", "pandas", "polars"):
        return False
    kind = getattr(value, "type", None) or getattr(value, "dtype", None)
    return str(kind).startswith(("fixed_size_list<", "Array("))


def _are_cells(value: Any) -> bool:
    """Whether *value* can hold a list in each row, and has a first row."""
    kind = getattr(value, "type", None) or getattr(value, "dtype", None)
    if type(value).__name__ == "Series" or hasattr(value, "to_pylist"):
        is_cells = str(kind).startswith(("object", "list<", "large_list<", "List("))
        return is_cells and len(value) > 0
    is_objects = isinstance(value, np.ndarray) and value.dtype.kind == "O"
    return (is_objects or isinstance(value, (list, tuple))) and len(value) > 0


def numbers_in_cells(value: Any, *, are_logical: bool | None = False) -> Any:
    """Lists of numbers or booleans, all of the same shape, as an array with a mask for
    those that are missing (``None``, or masked in a cell that is a masked array), or
    NaN for complex ones. Anything else comes back as it is. *are_logical*
    is what the column has to be, None for a new one: others have no place for booleans
    that are missing, and without a single value a new one has no type."""
    if not _are_cells(value):
        return value
    from .._io_engine._write_helpers import _is_null
    from ._mutation_coerce import _exact_int_list

    given = value
    if type(value).__name__ == "Series":
        given = value = value.to_list()
    value = [None if _is_null(cell) else cell for cell in value]
    there = [cell for cell in value if cell is not None]
    if not there or not _is_nest(there[0]):
        return given
    typed = [tensor_array(cell) if is_tensor(cell) else cell for cell in value]
    stacked = _stacked_arrays(typed)
    if stacked is None:
        stacked = _array_of_lists(there)
        if stacked is not None:
            stacked = _with_missing_rows(stacked, False, value)
    if stacked is not None:
        mask = np.ma.getmaskarray(stacked)
        if stacked.dtype.kind == "c":
            stacked[mask] = complex(math.nan, math.nan)
        elif mask.any():
            return given if stacked.dtype.kind == "b" and not are_logical else stacked
        return np.asarray(stacked)

    cells = [cell.tolist() if hasattr(cell, "tolist") else cell for cell in typed]
    shapes = {_shape_of(cell) for cell in cells if cell is not None}
    shape = shapes.pop()
    if shapes or shape is None:
        return given
    missing = [None] * math.prod(shape)
    flat = list(
        itertools.chain.from_iterable(
            missing if cell is None else _parts_of(cell) for cell in cells
        )
    )
    # A NaN is a number here.
    gaps = [_is_null(one) and not isinstance(one, float) for one in flat]
    there = [one for one, gap in zip(flat, gaps) if not gap]
    if are_logical is None and not there:
        return given
    is_logical = isinstance(there[0], bool) if there else are_logical
    fill: Any = False if is_logical else 0
    filled = [fill if gap else one for one, gap in zip(flat, gaps)]
    numbers = np.asarray(_exact_int_list(filled))
    if numbers.dtype.kind not in "biufc":
        return given
    if numbers.dtype.kind == "c":
        numbers[np.array(gaps, dtype=bool)] = complex(math.nan, math.nan)
    numbers = numbers.reshape(len(cells), *shape)
    if not any(gaps) or numbers.dtype.kind == "c":
        return numbers
    if numbers.dtype.kind == "b" and are_logical is False:
        return given
    return np.ma.MaskedArray(numbers, mask=np.array(gaps).reshape(numbers.shape))


def _stacked_arrays(cells: list[Any]) -> Any:
    """Arrays of the same shape and type as a masked array with a row for each of them.
    All of a row is masked for a cell that is None. None if these are other cells."""
    there = [cell for cell in cells if cell is not None]
    if not all(isinstance(cell, np.ndarray) for cell in there):
        return None
    kinds = {(cell.shape, cell.dtype) for cell in there}
    if len(kinds) != 1 or there[0].dtype.kind not in "biufc":
        return None
    numbers = np.stack([np.ma.getdata(cell) for cell in there])
    are_masked = any(isinstance(cell, np.ma.MaskedArray) for cell in there)
    mask: Any = False
    if are_masked:
        mask = np.stack([np.ma.getmaskarray(cell) for cell in there])
    return _with_missing_rows(numbers, mask, cells)


def _array_of_lists(cells: list[Any]) -> Any:
    """Lists of the same shape as an array, if there is a number everywhere and NumPy
    does not change any."""
    parts = cells
    while (types := set(map(type, parts))) and types <= {list, tuple}:
        parts = list(itertools.chain.from_iterable(parts))
    if not all(issubclass(kind, (int, float, complex, np.number)) for kind in types):
        return None
    try:
        numbers = np.asarray(cells)
    except (ValueError, OverflowError):  # e.g. cells of different shapes
        return None
    if numbers.dtype.kind in "biuc":
        return numbers
    # It takes large integers for floating point numbers at times.
    is_exact = numbers.dtype.kind == "f" and not np.any(np.abs(numbers) >= 2.0**53)
    return numbers if is_exact else None


def _with_missing_rows(numbers: Any, mask: Any, cells: list[Any]) -> Any:
    """*numbers* and *mask* have a row for each of these *cells* that is not None. This
    is a masked array with a row for each of all."""
    if len(numbers) == len(cells):
        return np.ma.MaskedArray(numbers, mask=mask)
    is_there = np.array([cell is not None for cell in cells])
    shape = (len(cells), *numbers.shape[1:])
    all_numbers = np.zeros(shape, dtype=numbers.dtype)
    all_numbers[is_there] = numbers
    whole = np.ones(shape, dtype=bool)
    whole[is_there] = mask
    return np.ma.MaskedArray(all_numbers, mask=whole)


def _nested_list(value: Any) -> list[Any] | None:
    """The cells of a column of Arrow, pandas or polars that can have several texts."""
    kind = str(getattr(value, "type", None) or getattr(value, "dtype", None))
    if hasattr(value, "to_pylist"):
        return value.to_pylist() if "list" in kind and "string" in kind else None
    if hasattr(value, "to_list"):
        is_nested = kind == "object" or "String" in kind and kind != "String"
        return value.to_list() if is_nested else None
    return None


def _shape_of(cell: Any) -> tuple[int, ...] | None:
    """The shape of a nested list. None if its parts have different ones."""
    if not _is_nest(cell):
        return ()
    shapes = {_shape_of(part) for part in cell}
    inner = shapes.pop() if len(shapes) == 1 else None
    return None if inner is None else (len(cell), *inner)


def _is_nest(value: Any) -> bool:
    if isinstance(value, (list, tuple)):
        return True
    return (isinstance(value, np.ndarray) or is_tensor(value)) and value.ndim > 0


def _plain_text(text: Any) -> str:
    from .._io_engine._write_helpers import _is_null

    if _is_null(text):
        return ""
    return (text.decode("latin-1") if isinstance(text, bytes) else str(text)).rstrip(
        "\0"
    )


def with_plain_texts(name: str, value: Any, *, are_texts: bool = False) -> Any:
    """*value*, in which cells of several texts are an array of NumPy without nulls,
    whatever they have been. Without a single text, they are something else, unless the
    caller knows that they *are_texts*."""
    if isinstance(value, np.ndarray) and value.dtype.kind in "US" and value.ndim > 1:
        if not isinstance(value, np.ma.MaskedArray):
            return np.asarray(value)
    found = _texts_in_cells(name, value, are_texts=are_texts)
    if found is None:
        return value
    texts, cell = found
    return np.array([_plain_text(text) for text in texts], str).reshape(-1, *cell)


def texts_for_column(
    name: str, value: Any, header: Mapping[str, Any], dim: str | None = None
) -> tuple[Any, str | None, str | None]:
    """The *value* that replaces a column of text of the table with this *header*, as one
    text per row, with a new ``TFORM`` and ``TDIM`` if it has other cells than before,
    or if the caller gives a *dim* for others."""
    columns = fits_schema.iter_table_columns(header, selected={name})
    column = next((column for column in columns if column.name == name), None)
    if column is None or column.tform_info.code != "A" or column.tform_info.vla:
        return value, None, dim
    if dim is not None:
        size = math.prod(parse_tdim(dim) or (0,))
        is_new = _is_string_array(value) and _ndim(value) > 1 and size
        return value, f"{size}A" if is_new else None, dim
    if _is_string_array(value) and _ndim(value) > 1:
        shape = shape_of_texts(column) or ()
        if shape[:-1] != value.shape[1:]:
            flat, dim = flatten_string_cells(name, value)
            return flat, f"{_string_width(flat)}A", dim
    return with_joined_texts({name: value}, header)[name], None, None


def flatten_cells(
    name: str, value: Any, dim: Any = None, format: Any = None
) -> tuple[Any, Optional[str]]:
    """``(nrows, *cell)`` -> ``((nrows, prod(cell)), TDIM)`` for N-D cells.

    Values with at most two axes are returned unchanged (TDIM ``None``). A
    ``dim`` given by the caller must describe the same cell, else
    ``ValueError``. String arrays of two or more axes become one string per
    row (:func:`flatten_string_cells`), which fills a column of this *format*.
    ``ValueError`` for a ``dim`` that needs more than the *format* has.
    """
    needs = math.prod(parse_tdim(dim) or (0,)) if dim is not None else 0
    has = fits_schema.parse_tform(str(format)) if needs and format else None
    if has is not None and has.code is not None and not has.vla and needs > has.repeat:
        raise ValueError(
            f"Column '{name}': dim={dim!r} needs {needs} elements in a cell, and the "
            f"format {str(format)!r} has {has.repeat}"
        )
    if _is_string_array(value):
        if dim is None and _ndim(value) > 1:
            dim = _string_cells_dim(name, value, {"format": format})
        return flatten_string_cells(name, value, dim)
    if _ndim(value) <= 2:
        return value, None
    shape = tuple(int(d) for d in value.shape[1:])
    tdim = tdim_for_cell_shape(shape)
    if dim is not None:
        given = parse_tdim(dim)
        if given is None or tuple(reversed(given)) != shape:
            raise ValueError(
                f"Column '{name}' has cells of shape {shape} (TDIM {tdim!r}), "
                f"which dim={dim!r} does not describe"
            )
    nrows = int(value.shape[0])
    flat = value.reshape(nrows, math.prod(shape))
    return flat, tdim


def shape_cells_for_write(
    data: dict[str, Any], schema: Optional[dict[str, dict[str, Any]]]
) -> tuple[dict[str, Any], Optional[dict[str, dict[str, Any]]]]:
    """Flatten N-D cell columns of a write payload and record their TDIM."""
    out: Optional[dict[str, Any]] = None
    new_schema = schema
    for name, value in data.items():
        meta = (schema or {}).get(name) or {}
        given = meta.get("dim", meta.get("tdim"))
        format = meta.get("format", meta.get("tform"))
        value = cells_for_format(str(name), value, format)
        flat, tdim = flatten_cells(str(name), value, given, format)
        if tdim is None:
            continue
        if out is None:
            out = dict(data)
            new_schema = {k: dict(v) for k, v in (schema or {}).items()}
        out[name] = flat
        entry = new_schema.setdefault(name, {})  # type: ignore[union-attr]
        if "dim" not in entry and "tdim" not in entry:
            entry["dim"] = tdim
        if _is_string_array(flat) and "format" not in entry and "tform" not in entry:
            # The joined cells keep their element padding: write every byte.
            entry["format"] = f"{_string_width(flat)}A"
    if out is None:
        return data, schema
    return out, new_schema


def _string_cells_dim(name: str, value: Any, meta: Mapping[str, Any]) -> Optional[str]:
    """The ``dim`` that fits string cells *value* (``(nrows, *cell)``) to
    the ``rA`` format of schema entry *meta* when the elements at their
    declared width do not fit it: ``r // prod(cell)`` characters each, the
    width every element then gets; None when they fit, or without such a
    format. Elements longer than that raise ``ValueError``, as numeric cells
    the format's repeat does not hold do: the cells were written with a
    TDIM wider than the format (``(4,2)`` under ``4A``), so every element
    past the first was lost. So does a format whose characters cannot be shared
    equally, which no TDIM describes."""
    fmt = meta.get("format", meta.get("tform"))
    if fmt is None:
        return None
    info = fits_schema.parse_tform(str(fmt))
    if (info.code or "").upper() != "A" or info.vla:
        return None
    arr = np.asarray(value)
    shape = tuple(int(d) for d in arr.shape[1:])
    count = math.prod(shape)
    if count == 0 or info.repeat == count * _string_width(arr):
        return None
    each = info.repeat // count
    if arr.dtype.kind == "O":
        arr = np.frompyfunc(lambda v: "" if v is None else v, 1, 1)(arr).astype(str)
    longest = int(np.char.str_len(arr).max(initial=0))
    if each == 0 or longest > each:
        raise ValueError(
            f"Column '{name}' holds {count} strings per row, up to "
            f"{max(longest, 1)} characters long, which format {fmt!r} "
            f"({info.repeat} characters) does not hold; pass format "
            f"'{count * max(longest, 1)}A' or wider"
        )
    if each * count != info.repeat:
        raise ValueError(
            f"Column '{name}' holds {count} strings per row, which cannot share "
            f"format {fmt!r} ({info.repeat} characters) equally; pass format "
            f"'{count * each}A' or '{count * (each + 1)}A'"
        )
    return "(" + ",".join(str(d) for d in (each, *reversed(shape))) + ")"


def shape_rows_for_write(
    data: dict[str, Any],
) -> tuple[dict[str, Any], Optional[dict[str, dict[str, Any]]]]:
    """The columns of *data* whose cells the native writer does not take, for the
    writers without ``schema=`` (``torchfits.write``, ``HDUList``), with the schema
    entries that store them as ``table.write`` does (:func:`shape_cells_for_write`):
    numbers in cells of two or more axes, and strings in cells of any. *data* and None
    without such a column."""

    def needs_shape(value: Any) -> bool:
        if isinstance(value, np.ndarray) and value.dtype.kind in "US":
            return bool(value.ndim >= 2)
        if _rows_of_texts(value) is not None:
            return True
        return hasattr(value, "dtype") and _ndim(value) >= 3

    cells = {name: value for name, value in data.items() if needs_shape(value)}
    if not cells:
        return data, None
    shaped, schema = shape_cells_for_write(cells, None)
    return {**data, **shaped}, schema


def _arrow_string_cells(pa: Any, arr: Any, field: Any = None) -> Any:
    """Fixed-size lists (any depth) of strings as an ``(nrows, *cell)`` array.

    The element width is the ``fits_tdim`` metadata's first axis when the
    field carries one that fits every element, else the longest element.
    """

    shape: list[int] = []
    inner = arr.type
    while pa.types.is_fixed_size_list(inner):
        shape.append(int(inner.list_size))
        inner = inner.value_type
    if not shape or not (pa.types.is_string(inner) or pa.types.is_large_string(inner)):
        return None
    # A text that is null is a blank one, as in a column with one text in each cell.
    flat = flat_slots(pa, arr)[0].fill_null("")
    values = arrow_array(flat).astype(str)
    width = _string_width(values)
    metadata = getattr(field, "metadata", None) or {}
    dims = parse_tdim(metadata.get(b"fits_tdim", b"").decode("utf-8", "replace"))
    if dims is not None and tuple(reversed(dims[1:])) == tuple(shape):
        width = max(width, int(dims[0]))
    return values.astype(f"U{width}").reshape(len(arr), *shape)


def arrow_cell_values(pa: Any, column: Any, field: Any = None) -> Any:
    """A nested fixed-size-list or ``fixed_shape_tensor`` column as an N-D array.

    Fixed-size lists of strings (any depth) become an ``(nrows, *cell)``
    string array. Returns None for any other column, or when the column has
    nulls (the caller's generic conversion handles those).
    """
    typ = column.type
    arr = in_one_piece(column)
    if pa.types.is_fixed_size_list(typ):
        strings = _arrow_string_cells(pa, arr, field)
        if strings is not None:
            return strings
    if isinstance(typ, pa.FixedShapeTensorType):
        if arr.null_count or (arr.storage.flatten().null_count):
            return None
        if typ.permutation is not None and list(typ.permutation) != sorted(
            typ.permutation
        ):
            return None
        return arrow_array(arr.storage.flatten()).reshape(len(arr), *typ.shape)
    if not (
        pa.types.is_fixed_size_list(typ) and pa.types.is_fixed_size_list(typ.value_type)
    ):
        return None
    shape: list[int] = []
    inner = typ
    while pa.types.is_fixed_size_list(inner):
        shape.append(int(inner.list_size))
        inner = inner.value_type
    if not (
        pa.types.is_integer(inner)
        or pa.types.is_floating(inner)
        or pa.types.is_boolean(inner)
    ):
        return None
    flat = arr
    for _ in shape:
        if flat.null_count:
            return None
        flat = flat.flatten()
    if flat.null_count:
        return None
    return arrow_array(flat).reshape(len(arr), *shape)


def arrow_unnest(pa: Any, column: Any) -> Any:
    """A nested fixed-size-list column as one flat ``FixedSizeList<T>[prod]``.

    Used when :func:`arrow_cell_values` declines (nulls), so the column takes
    the same conversion as a flat vector column would.
    """
    typ = column.type
    if not (
        pa.types.is_fixed_size_list(typ) and pa.types.is_fixed_size_list(typ.value_type)
    ):
        return column
    arr = in_one_piece(column)
    size = 1
    values = arr
    # ``.values`` ignores the list's own offset, and a sliced child carries
    # one too: each level adds its offset before scaling to the level below.
    start = 0
    while pa.types.is_fixed_size_list(values.type):
        list_size = int(values.type.list_size)
        size *= list_size
        start = (start + values.offset) * list_size
        values = values.values
    return pa.FixedSizeListArray.from_arrays(
        values.slice(start, len(arr) * size),
        size,
        mask=arr.is_null() if arr.null_count else None,
    )


def arrow_metadata_cells(value: Any, field: Any) -> Any:
    """Reshape a flat vector column by its ``fits_tdim`` field metadata.

    A table read with ``include_fits_metadata=True`` (and without
    ``shape_cells``) carries ``TDIM`` as metadata on a flat vector column;
    writing it back keeps that TDIM.
    """
    metadata = getattr(field, "metadata", None) if field is not None else None
    if not metadata:
        return value
    raw = metadata.get(b"fits_tdim")
    if raw is None:
        return value
    if _is_string_array(value) and _ndim(value) == 1:
        first = next((cell for cell in value.tolist() if cell is not None), None)
        if not isinstance(first, (str, bytes)):  # cells of numbers, with nulls
            return value
        return _split_metadata_strings(value, raw.decode("utf-8", "replace"))
    if _ndim(value) != 2 or _is_string_array(value):
        return value
    shape = cell_shape_from_tdim(raw.decode("utf-8", "replace"), int(value.shape[1]))
    if shape is None:
        return value
    return value.reshape(int(value.shape[0]), *shape)


def _split_metadata_strings(value: Any, tdim: str) -> Any:
    """One string per row with ``fits_tdim = '(w,a,...)'`` -> ``(nrows, ..., a)``.

    A flat string column read with ``include_fits_metadata=True`` carries its
    string-array TDIM as metadata; cutting each row back into its ``w``-wide
    elements lets the writer store the same ``TFORM`` / ``TDIM``.
    """
    dims = parse_tdim(tdim)
    if dims is None or len(dims) < 2:
        return value
    arr = np.asarray(value)
    if arr.dtype.kind == "O":
        arr = arr.astype(str)
    width, shape = int(dims[0]), tuple(reversed(dims[1:]))
    total = width * math.prod(shape)
    if arr.size and int(np.char.str_len(arr).max()) > total:
        return value
    kind = "S" if arr.dtype.kind == "S" else "U"
    padded = np.char.ljust(arr.astype(f"{kind}{total}"), total)
    cells = padded.view(f"{kind}{width}").reshape(len(arr), *shape)
    return np.char.rstrip(cells).astype(f"{kind}{width}")


# -- nulls in vector / N-D cells -------------------------------------------


def flat_slots(pa: Any, arr: Any) -> tuple[Any, Any]:
    """``(leaf values, missing mask)`` of a (nested) fixed-size-list array.

    Null cells keep their slots (``flatten()`` drops them, shifting every
    later row), so ``len(values) == len(arr) * cell size``; a leaf is missing
    when it is null or any cell holding it is. Other arrays come back as
    they are, with their null mask.
    """
    values = arr
    level_nulls = []
    while pa.types.is_fixed_size_list(values.type):
        size = int(values.type.list_size)
        level_nulls.append(arrow_array(values.is_null()))
        values = values.values.slice(values.offset * size, len(values) * size)
    missing = np.asarray(arrow_array(values.is_null()))
    for nulls in level_nulls:
        if len(nulls) and nulls.any():
            missing = missing | np.repeat(nulls, len(values) // len(nulls))
    return values, missing


def fill_cell_nulls(
    pa: Any, column: Any, tnull: Any = None, meta: Any = None
) -> tuple[Any, Any]:
    """A fixed-size-list (any depth) numeric column with nulls, made null-free.

    Float elements -- and every element of a null cell -- become NaN; integer
    ones become a ``TNULL`` sentinel: *tnull* when given (the same logical
    value ``schema={'tnull': ...}`` takes), else the one ``table.write``
    picks for a scalar column (:func:`pick_integer_tnull`), which the format
    in the schema entry *meta* holds. Returns
    ``(column, sentinel)`` with ``sentinel`` ``None`` for floats; returns
    ``(column, None)`` unchanged for any other column, a column without
    nulls, or an integer column whose dtype has no free value.
    """
    import pyarrow.compute as pc

    typ = column.type
    if not pa.types.is_fixed_size_list(typ):
        return column, None
    shape: list[int] = []
    inner = typ
    while pa.types.is_fixed_size_list(inner):
        shape.append(int(inner.list_size))
        inner = inner.value_type
    is_float = pa.types.is_floating(inner)
    if not (is_float or pa.types.is_integer(inner)):
        return column, None
    arr = in_one_piece(column)
    # The slots of null cells (whose values are unspecified) stay, so the
    # layout stays fixed.
    values, missing = flat_slots(pa, arr)
    if not missing.any():
        return column, None
    if is_float:
        filled = pc.if_else(pa.array(missing), pa.scalar(np.nan, type=inner), values)
        sentinel = None
    else:
        dtype = arrow_dtype(inner)
        present = arrow_array(values.filter(pa.array((~missing).tolist())))
        if tnull is not None:
            sentinel = int(tnull)
            if sentinel in set(np.unique(present).tolist()):
                raise ValueError(
                    f"TNULL {sentinel} is also a value of the column; pass a "
                    "tnull= the data never holds"
                )
        else:
            from .._io_engine._write_helpers import dtype_of_nulls, pick_integer_tnull

            sentinel = pick_integer_tnull(present, dtype_of_nulls(dtype, meta))
            if sentinel is None:
                return column, None
        filled = pc.if_else(pa.array(missing), pa.scalar(sentinel, type=inner), values)
    out = filled
    for dim in reversed(shape):
        out = pa.FixedSizeListArray.from_arrays(out, int(dim))
    return out, sentinel


def fill_table_cell_nulls(
    data: Any, schema: Optional[dict[str, Any]]
) -> tuple[Any, Any]:
    """:func:`fill_cell_nulls` over an Arrow table / batch about to be written.

    Integer columns get their ``tnull`` in the returned *schema* (a ``tnull``
    the caller gave is kept and used); every other input is returned as is.
    """
    try:
        import pyarrow as pa
    except ImportError:
        return data, schema
    if not isinstance(data, (pa.Table, pa.RecordBatch)):
        return data, schema
    new_schema = schema
    for i, field in enumerate(data.schema):
        column = data.column(i)
        if not pa.types.is_fixed_size_list(field.type) or not _has_nulls(pa, column):
            continue
        meta = (schema or {}).get(field.name) or {}
        given = meta.get("tnull", meta.get("null"))
        filled, sentinel = fill_cell_nulls(pa, column, given, meta)
        if filled is column:
            continue
        if isinstance(data, pa.Table):
            data = data.set_column(i, field, pa.chunked_array([filled]))
        else:
            data = data.set_column(i, field, filled)
        if sentinel is not None and given is None:
            new_schema = {k: dict(v) for k, v in (new_schema or {}).items()}
            new_schema.setdefault(field.name, {})["tnull"] = sentinel
    return data, new_schema


def _has_nulls(pa: Any, column: Any) -> bool:
    arr = in_one_piece(column)
    while True:
        if arr.null_count:
            return True
        if not pa.types.is_fixed_size_list(arr.type):
            return False
        arr = arr.flatten()
