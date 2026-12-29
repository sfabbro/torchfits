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
from .._numpy import arrow_array, arrow_dtype, in_one_piece, np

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
        elif shape is not None:
            joined[name] = _blank_padded(value, repeat)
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
        column.name: (
            column.tform_info.repeat,
            cell_shape_from_tdim(column.tdim, column.tform_info.repeat),
        )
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
    found = _texts_in_cells(name, value)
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


def _blank_padded(value: Any, width: int) -> Any:
    """The bytes of several texts per row as those of one, whose end is no zero byte."""
    rows = value.reshape(len(value), -1)
    if rows.shape[1] != width:
        return value
    if isinstance(rows, np.ndarray):
        return np.where(rows == 0, np.uint8(32), rows)
    return rows.where(rows != 0, rows.new_full((), 32))


def _rows_of_texts(value: Any) -> Any:
    """The rows of *value*, as an array of NumPy or a list, if their cells have several
    texts, and None if not. It looks at the first one that is there."""
    if not isinstance(value, (np.ndarray, list, tuple)):
        value = _nested_list(value)
    if value is None or len(getattr(value, "shape", (1,))) == 0:
        return None
    if isinstance(value, np.ndarray) and value.dtype.kind != "O":
        return value if value.dtype.kind in "US" and value.ndim > 1 else None
    row = next((cell for cell in value if cell is not None), None)
    if not _is_nest(row) or not isinstance(_first_part(value), (str, bytes)):
        return None
    return value if getattr(value, "ndim", 1) > 1 else list(value)


def _first_part(cells: Any) -> Any:
    """What is not None and no list, in a list of lists. None without such a part."""
    if not _is_nest(cells):
        return cells
    return next((p for p in map(_first_part, cells) if p is not None), None)


def _texts_in_cells(name: str, value: Any) -> tuple[list[Any], tuple[int, ...]] | None:
    """The texts of *value* one after the other, and the shape of its cells, if these
    are lists of texts. None for one text per row, and for anything that is no text."""
    rows = _rows_of_texts(value)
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
    return isinstance(value, (list, tuple, np.ndarray))


def _plain_text(text: Any) -> str:
    from .._io_engine._write_helpers import _is_null

    if _is_null(text):
        return ""
    return (text.decode("latin-1") if isinstance(text, bytes) else str(text)).rstrip(
        "\0"
    )


def with_plain_texts(name: str, value: Any) -> Any:
    """*value*, in which cells of several texts are an array of NumPy without nulls,
    whatever they have been."""
    if isinstance(value, np.ndarray) and value.dtype.kind in "US" and value.ndim > 1:
        if not isinstance(value, np.ma.MaskedArray):
            return np.asarray(value)
    found = _texts_in_cells(name, value)
    if found is None:
        return value
    texts, cell = found
    return np.array([_plain_text(text) for text in texts], str).reshape(-1, *cell)


def texts_for_column(
    name: str, value: Any, header: Mapping[str, Any]
) -> tuple[Any, str | None, str | None]:
    """The *value* that replaces a column of text of the table with this *header*, as one
    text per row, with a new ``TFORM`` and ``TDIM`` if it has other cells than before."""
    columns = fits_schema.iter_table_columns(header, selected={name})
    column = next((column for column in columns if column.name == name), None)
    if column is None or column.tform_info.code != "A" or column.tform_info.vla:
        return value, None, None
    if _is_string_array(value) and _ndim(value) > 1:
        shape = cell_shape_from_tdim(column.tdim, column.tform_info.repeat) or ()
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
    """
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
        value = with_plain_texts(str(name), value)
        format = meta.get("format", meta.get("tform"))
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
    flat = arr
    for _ in shape:
        if flat.null_count:
            return None
        flat = flat.flatten()
    if flat.null_count:
        return None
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


def fill_cell_nulls(pa: Any, column: Any, tnull: Any = None) -> tuple[Any, Any]:
    """A fixed-size-list (any depth) numeric column with nulls, made null-free.

    Float elements -- and every element of a null cell -- become NaN; integer
    ones become a ``TNULL`` sentinel: *tnull* when given (the same logical
    value ``schema={'tnull': ...}`` takes), else the one ``table.write``
    picks for a scalar column (:func:`pick_integer_tnull`). Returns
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
            from .._io_engine._write_helpers import pick_integer_tnull

            sentinel = pick_integer_tnull(present, dtype)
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
        filled, sentinel = fill_cell_nulls(pa, column, given)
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
