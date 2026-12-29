"""Which types of Arrow a column of a FITS table takes, and what becomes of the others."""

from __future__ import annotations

from typing import Any


def refusal(name: Any, typ: Any) -> ValueError:
    """The error for a column of a type that no FITS column has."""
    return ValueError(
        f"cannot write column {str(name)!r} of the type {typ}: a table column holds "
        "numbers, booleans or strings, or lists of numbers or booleans (a "
        "variable-length column); convert dates, objects and structured values before "
        "writing"
    )


def refuse_unwritable(columns: dict[str, Any]) -> None:
    """Dates, durations, records and float16 have no FITS format. The writers have
    errors of their own for a column that they do not know, which speak of buffers."""
    for name, value in columns.items():
        dtype = getattr(value, "dtype", None)
        if getattr(dtype, "kind", "") in ("M", "m", "V"):
            raise refusal(name, dtype)


def plain_column(pa: Any, column: Any, name: Any) -> Any:
    """An Arrow array or chunked array in the plain type of its values.

    Categories (dictionaries) and runs become what they stand for, with their nulls:
    NumPy takes the last category for a missing one. Views become the types that own
    their bytes. A column of any other type that FITS lacks (dates, maps, structures,
    decimals, float16) is a :class:`ValueError`.
    """
    typ = column.type
    wanted = _plain_type(pa, typ)
    if wanted is None:
        raise refusal("?" if name is None else name, typ)
    if wanted == typ:
        return column
    if _can_cast(pa, typ):
        return column.cast(wanted)
    if isinstance(column, pa.ChunkedArray):
        chunks = [_from_values(pa, chunk, wanted) for chunk in column.chunks]
        return pa.chunked_array(chunks, type=wanted)
    return _from_values(pa, column, wanted)


def plain_columns(columns: dict[str, Any]) -> dict[str, Any]:
    """The same with each array of Arrow as a :func:`plain_column`."""
    plain = {}
    for name, value in columns.items():
        if type(value).__module__.startswith("pyarrow") and hasattr(value, "type"):
            import pyarrow as pa

            if isinstance(value, (pa.Array, pa.ChunkedArray)):
                value = plain_column(pa, value, name)
        plain[name] = value
    return plain


def plain_batch(pa: Any, batch: Any) -> Any:
    """A record batch or a table whose columns are all :func:`plain_column`."""
    names = [str(name) for name in batch.column_names]
    columns = [batch.column(i) for i in range(len(names))]
    plain = [plain_column(pa, *of) for of in zip(columns, names)]
    if all(one is other for one, other in zip(columns, plain)):
        return batch
    fields = [
        field if one.type == field.type else field.with_type(one.type)
        for field, one in zip(batch.schema, plain)
    ]
    schema = pa.schema(fields, metadata=batch.schema.metadata)
    return type(batch).from_arrays(plain, schema=schema)


def _from_values(pa: Any, array: Any, wanted: Any) -> Any:
    return pa.array(array.to_pylist(), type=wanted)


def _is_view_of_lists(pa: Any, typ: Any) -> bool:
    return bool(pa.types.is_list_view(typ) or pa.types.is_large_list_view(typ))


def _can_cast(pa: Any, typ: Any) -> bool:
    """Whether Arrow has a cast from this type. The one from views of lists loses
    values (Arrow 27)."""
    of = pa.types
    if of.is_run_end_encoded(typ) or _is_view_of_lists(pa, typ):
        return False
    if of.is_dictionary(typ):
        return not _is_nested(pa, typ.value_type)
    if of.is_list(typ) or of.is_large_list(typ) or of.is_fixed_size_list(typ):
        return _can_cast(pa, typ.value_type)
    return True


def _is_nested(pa: Any, typ: Any) -> bool:
    return bool(pa.types.is_nested(typ))


def _plain_type(pa: Any, typ: Any) -> Any:
    """The type of FITS' values for this one, which is *typ* itself if it has them
    already, or None."""
    of = pa.types
    if of.is_integer(typ) or of.is_float64(typ) or of.is_float32(typ):
        return typ
    if of.is_string(typ) or of.is_large_string(typ) or of.is_boolean(typ):
        return typ
    if of.is_dictionary(typ) or of.is_run_end_encoded(typ):
        return _plain_type(pa, typ.value_type)
    if of.is_string_view(typ):
        return pa.large_string()
    if of.is_binary_view(typ):
        return pa.large_binary()
    if of.is_fixed_size_binary(typ):
        return pa.binary()
    if of.is_fixed_size_list(typ):
        return _of_lists(pa, typ, lambda inner: pa.list_(inner, typ.list_size))
    if of.is_list(typ) or of.is_list_view(typ):
        return _of_lists(pa, typ, pa.list_)
    if of.is_large_list(typ) or of.is_large_list_view(typ):
        return _of_lists(pa, typ, pa.large_list)
    if isinstance(typ, pa.BaseExtensionType):
        return typ  # their own arrays know what to do, as those of tensors
    is_plain = of.is_null(typ) or of.is_binary(typ) or of.is_large_binary(typ)
    return typ if is_plain else None


def _of_lists(pa: Any, typ: Any, lists: Any) -> Any:
    inner = _plain_type(pa, typ.value_type)
    if inner is None:
        return None
    if inner == typ.value_type and not _is_view_of_lists(pa, typ):
        return typ
    return lists(inner)
