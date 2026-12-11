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

import math
import re
from typing import Any, Mapping, Optional

from .. import fits_schema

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


def _is_text_type(pa: Any, typ: Any) -> bool:
    return bool(
        pa.types.is_string(typ)
        or pa.types.is_large_string(typ)
        or pa.types.is_fixed_size_binary(typ)
    )


def _string_element_type(pa: Any, typ: Any, width: int) -> Any:
    return pa.binary(width) if pa.types.is_fixed_size_binary(typ) else pa.string()


def _uint8_rows(pa: Any, arr: Any, width: int) -> Any:
    """The ``(nrows, width)`` byte matrix of a ``fixed_size_binary`` array."""
    import numpy as np

    raw = np.frombuffer(arr.buffers()[1], dtype=np.uint8)
    n = len(arr)
    return raw[arr.offset * width : (arr.offset + n) * width].reshape(n, width)


def _split_string_array(
    pa: Any,
    arr: Any,
    shape: tuple[int, ...],
    encoding: str,
    strip: bool,
    decode: bool,
) -> Any:
    """One string cell per row (``prod(shape)`` bytes) -> nested string arrays.

    A ``fixed_size_binary`` column (the raw bytes) is cut into
    ``shape[-1]``-byte elements, each decoded and stripped like a whole
    string cell (``decode=True``) or kept as ``binary(width)``. A column that
    was already decoded is re-encoded with *encoding* first; its elements are
    exact unless the strings were cut at an ASCII NUL by that decode.
    """
    import numpy as np

    from .._string_decode import decode_errors_of
    from .arrow_convert import (
        _decode_uint8_matrix_to_arrow,
        _uint8_matrix_to_fixed_binary,
    )

    width = int(shape[-1])
    total = math.prod(shape)
    mask = arr.is_null() if arr.null_count else None
    if pa.types.is_fixed_size_binary(arr.type):
        matrix = _uint8_rows(pa, arr, total)
    else:
        errors = "strict" if decode_errors_of(encoding) == "strict" else "replace"
        texts = arr.fill_null("").to_numpy(zero_copy_only=False).astype(str)
        encoded = np.char.encode(texts, str(encoding), errors)
        if encoded.dtype.itemsize != total:
            encoded = encoded.astype(f"S{max(total, encoded.dtype.itemsize)}")
        matrix = np.frombuffer(
            np.ascontiguousarray(encoded).tobytes(), dtype=np.uint8
        ).reshape(len(arr), encoded.dtype.itemsize)[:, :total]
        # Encoded strings are NUL padded; FITS pads with blanks.
        matrix = np.where(matrix == 0, np.uint8(32), matrix) if not strip else matrix
    cells = np.ascontiguousarray(matrix).reshape(-1, width)
    if decode:
        values = _decode_uint8_matrix_to_arrow(pa, cells, encoding, strip)
    else:
        values = _uint8_matrix_to_fixed_binary(pa, cells)
    for dim in reversed(shape[1:-1]):
        values = pa.FixedSizeListArray.from_arrays(values, int(dim))
    return pa.FixedSizeListArray.from_arrays(values, int(shape[0]), mask=mask)


def _decode_binary_array(pa: Any, arr: Any, encoding: str, strip: bool) -> Any:
    """A raw ``fixed_size_binary`` string column decoded like a plain read."""
    from .arrow_convert import _decode_uint8_matrix_to_arrow

    width = int(arr.type.byte_width)
    return _decode_uint8_matrix_to_arrow(
        pa, _uint8_rows(pa, arr, width), encoding, strip
    )


def _nested_type(pa: Any, value_type: Any, shape: tuple[int, ...]) -> Any:
    out = value_type
    for dim in reversed(shape):
        out = pa.list_(out, int(dim))
    return out


def _shape_array(pa: Any, arr: Any, shape: tuple[int, ...]) -> Any:
    """A flat ``FixedSizeList<T>[prod(shape)]`` array as nested fixed-size lists."""
    size = math.prod(shape)
    n = len(arr)
    if arr.null_count:
        values = arr.values.slice(arr.offset * size, n * size)
        mask = arr.is_null()
    else:
        values = arr.flatten()
        mask = None
    for dim in reversed(shape[1:]):
        values = pa.FixedSizeListArray.from_arrays(values, int(dim))
    return pa.FixedSizeListArray.from_arrays(values, int(shape[0]), mask=mask)


def _shapeable(pa: Any, typ: Any, shape: tuple[int, ...]) -> bool:
    if _is_text_type(pa, typ):
        return len(shape) >= 2 and (
            not pa.types.is_fixed_size_binary(typ) or typ.byte_width == math.prod(shape)
        )
    return (
        pa.types.is_fixed_size_list(typ)
        and typ.list_size == math.prod(shape)
        and not pa.types.is_fixed_size_list(typ.value_type)
    )


def _shaped_type(pa: Any, typ: Any, shape: tuple[int, ...], decode: bool = True) -> Any:
    if _is_text_type(pa, typ):
        element = (
            pa.string() if decode else _string_element_type(pa, typ, int(shape[-1]))
        )
        return _nested_type(pa, element, shape[:-1])
    return _nested_type(pa, typ.value_type, shape)


def shape_arrow_schema(
    pa: Any, schema: Any, shapes: Mapping[str, tuple[int, ...]]
) -> Any:
    if not shapes:
        return schema
    fields = []
    for field in schema:
        shape = shapes.get(field.name)
        if shape is not None and _shapeable(pa, field.type, shape):
            field = field.with_type(_shaped_type(pa, field.type, shape))
        fields.append(field)
    return pa.schema(fields, metadata=schema.metadata)


def shape_arrow_data(
    pa: Any,
    data: Any,
    shapes: Mapping[str, tuple[int, ...]],
    *,
    encoding: str = "ascii",
    strip: bool = True,
    decode_bytes: Optional[bool] = None,
) -> Any:
    """Nest the TDIM columns of a ``pyarrow.Table`` or ``RecordBatch``.

    *encoding* / *strip* are the read's string decoding, applied to each
    element of a shaped string column. With ``decode_bytes=True`` a raw
    string column (``fixed_size_binary``, read so that shaped string cells
    can be cut from their bytes) is decoded here: a shaped one per element,
    any other whole. ``decode_bytes=False`` keeps the elements as bytes.
    """
    if not shapes or data is None:
        return data
    is_batch = isinstance(data, pa.RecordBatch)
    decode = decode_bytes is not False
    columns = []
    fields = []
    changed = False
    for i, field in enumerate(data.schema):
        col = data.column(i)
        shape = shapes.get(field.name)
        convert: Any = None
        new_type = None
        if shape is not None and _shapeable(pa, field.type, shape):
            new_type = _shaped_type(pa, field.type, shape, decode)
            if _is_text_type(pa, field.type):

                def convert(chunk: Any, shape: tuple[int, ...] = shape) -> Any:
                    return _split_string_array(
                        pa, chunk, shape, encoding, strip, decode
                    )

            else:

                def convert(chunk: Any, shape: tuple[int, ...] = shape) -> Any:
                    return _shape_array(pa, chunk, shape)

        elif decode_bytes and pa.types.is_fixed_size_binary(field.type):
            new_type = pa.string()

            def convert(chunk: Any) -> Any:
                return _decode_binary_array(pa, chunk, encoding, strip)

        if convert is not None:
            if isinstance(col, pa.ChunkedArray):
                col = pa.chunked_array(
                    [convert(chunk) for chunk in col.chunks], type=new_type
                )
            else:
                col = convert(col)
            field = field.with_type(new_type)
            changed = True
        columns.append(col)
        fields.append(field)
    if not changed:
        return data
    schema = pa.schema(fields, metadata=data.schema.metadata)
    if is_batch:
        return pa.RecordBatch.from_arrays(columns, schema=schema)
    return pa.Table.from_arrays(columns, schema=schema)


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
    import numpy as np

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


def flatten_cells(name: str, value: Any, dim: Any = None) -> tuple[Any, Optional[str]]:
    """``(nrows, *cell)`` -> ``((nrows, prod(cell)), TDIM)`` for N-D cells.

    Values with at most two axes are returned unchanged (TDIM ``None``). A
    ``dim`` given by the caller must describe the same cell, else
    ``ValueError``. String arrays of two or more axes become one string per
    row (:func:`flatten_string_cells`).
    """
    if _is_string_array(value):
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
        flat, tdim = flatten_cells(str(name), value, given)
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
    values = flat.to_numpy(zero_copy_only=False).astype(str)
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
    import numpy as np

    typ = column.type
    arr = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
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
        return np.ascontiguousarray(arr.to_numpy_ndarray())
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
    return flat.to_numpy(zero_copy_only=False).reshape(len(arr), *shape)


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
    arr = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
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
    import numpy as np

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


def _free_sentinel(values: Any, dtype: Any) -> Optional[int]:
    """An integer of *dtype* that *values* never holds (TNULL candidate)."""
    import numpy as np

    info = np.iinfo(dtype)
    present = np.unique(values) if values.size else values
    for candidate in (info.min, info.max) if info.min < 0 else (info.max, info.min):
        if not np.isin(candidate, present):
            return int(candidate)
    if present.size >= int(info.max) - int(info.min) + 1:
        return None  # every value is used
    # The smallest value above the minimum that is not present.
    expected = np.arange(int(info.min), int(info.min) + present.size + 1)
    missing = np.setdiff1d(expected, present, assume_unique=True)
    return int(missing[0]) if missing.size else None


def flat_slots(pa: Any, arr: Any) -> tuple[Any, Any]:
    """``(leaf values, missing mask)`` of a (nested) fixed-size-list array.

    Null cells keep their slots (``flatten()`` drops them, shifting every
    later row), so ``len(values) == len(arr) * cell size``; a leaf is missing
    when it is null or any cell holding it is. Other arrays come back as
    they are, with their null mask.
    """
    import numpy as np

    values = arr
    level_nulls = []
    while pa.types.is_fixed_size_list(values.type):
        size = int(values.type.list_size)
        level_nulls.append(values.is_null().to_numpy(zero_copy_only=False))
        values = values.values.slice(values.offset * size, len(values) * size)
    missing = np.asarray(values.is_null().to_numpy(zero_copy_only=False))
    for nulls in level_nulls:
        if len(nulls) and nulls.any():
            missing = missing | np.repeat(nulls, len(values) // len(nulls))
    return values, missing


def fill_cell_nulls(pa: Any, column: Any, tnull: Any = None) -> tuple[Any, Any]:
    """A fixed-size-list (any depth) numeric column with nulls, made null-free.

    Float elements -- and every element of a null cell -- become NaN; integer
    ones become a ``TNULL`` sentinel: *tnull* when given (the same logical
    value ``schema={'tnull': ...}`` takes), else a value of the column's dtype
    that it never holds. Returns ``(column, sentinel)`` with ``sentinel``
    ``None`` for floats; returns ``(column, None)`` unchanged for any other
    column, a column without nulls, or an integer column whose dtype has no
    free value.
    """
    import numpy as np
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
    arr = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    # The slots of null cells (whose values are unspecified) stay, so the
    # layout stays fixed.
    values, missing = flat_slots(pa, arr)
    if not missing.any():
        return column, None
    if is_float:
        filled = pc.if_else(pa.array(missing), pa.scalar(np.nan, type=inner), values)
        sentinel = None
    else:
        dtype = np.dtype(inner.to_pandas_dtype())
        present = values.filter(pa.array(~missing)).to_numpy(zero_copy_only=False)
        if tnull is not None:
            sentinel = int(tnull)
            if sentinel in set(np.unique(present).tolist()):
                raise ValueError(
                    f"TNULL {sentinel} is also a value of the column; pass a "
                    "tnull= the data never holds"
                )
        else:
            sentinel = _free_sentinel(present.astype(dtype), dtype)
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
    arr = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    while True:
        if arr.null_count:
            return True
        if not pa.types.is_fixed_size_list(arr.type):
            return False
        arr = arr.flatten()
