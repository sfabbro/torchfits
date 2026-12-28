"""What a table of another library says about itself: units, nulls and keywords.

An astropy ``Table`` has a unit for each column, and so has a ``Quantity``. An
Arrow table that ``table.read(..., include_fits_metadata=True)`` has made names
the ``TUNITn`` and ``TNULLn`` of each field. The writers take the columns as
arrays, so what the table says about them is asked here first. A file written
from such a table lost its units without a word, and rows in other units were
appended as if they were in those of the file.

Nothing here needs astropy or pyarrow. If astropy is there, it knows whether two units
that are written in different ways are the same.
"""

from __future__ import annotations

import importlib
import math
import re
from collections.abc import Iterable, Iterator, Mapping
from numbers import Number
from typing import Any

# The keys of an Arrow field, see rows.notes_of.
_UNIT, _NULL = b"fits_tunit", b"fits_tnull"
_SCALING = (b"fits_tscal", 1.0), (b"fits_tzero", 0.0)


def no_table(data: Any, name: str) -> ValueError:
    """What is wrong if the argument *name* of a writer has no columns."""
    given = "one without columns" if isinstance(data, dict) else type(data).__name__
    return ValueError(
        f"{name} must be a table with at least one column, not {given}: a dict of "
        "columns, a NumPy array with named fields, or a table of Astropy, Arrow, "
        "pandas or polars"
    )


def unit_text(unit: Any) -> str | None:
    """A unit as ``TUNITn`` has it, or None if there is none."""
    if unit is None:
        return None
    if isinstance(unit, str):
        return unit.strip() or None
    try:
        text = unit.to_string("fits")
    except Exception:  # FITS has no name for it, as astropy.table writes it too
        text = str(unit)
    return text.strip() or None


def unit_of(values: Any) -> str | None:
    """The unit of one column: of an astropy ``Column`` or ``Quantity``."""
    # Not getattr(values, "unit"): a pandas Series can have a row of that name.
    if not hasattr(type(values), "unit"):
        return None
    unit = values.unit
    is_unit = isinstance(unit, str) or hasattr(unit, "to_string")
    return unit_text(unit) if is_unit else None


def _fields(data: Any) -> Iterator[tuple[str, dict[bytes, bytes], Any]]:
    """Name, metadata and type of the fields of an Arrow table, batch or reader."""
    schema = getattr(data, "schema", None)
    if schema is None or not type(data).__module__.startswith("pyarrow"):
        return
    for field in schema:
        if field.metadata:
            yield str(field.name), field.metadata, field.type


def units_of(data: Any) -> dict[str, str]:
    """The units that a table, or a dict of columns, has for its columns."""
    columns: Iterable[tuple[Any, Any]]
    if isinstance(data, Mapping):
        columns = data.items()
    elif hasattr(data, "colnames") and hasattr(data, "columns"):
        columns = ((name, data[name]) for name in data.colnames)
    elif _is_fits_rec(data):
        units = ((column.name, unit_text(column.unit)) for column in data.columns)
        return {name: unit for name, unit in units if unit}
    else:
        found = (
            (name, notes[_UNIT].decode("utf-8", "replace").strip())
            for name, notes, _ in _fields(data)
            if _UNIT in notes
        )
        return {name: unit for name, unit in found if unit}
    pairs = ((str(name), unit_of(values)) for name, values in columns)
    return {name: unit for name, unit in pairs if unit}


def _is_fits_rec(data: Any) -> bool:
    """Whether this is a table as ``astropy.io.fits`` returns it."""
    return type(data).__name__ == "FITS_rec" and hasattr(data, "columns")


def nulls_of(data: Any) -> dict[str, int]:
    """The ``TNULLn`` that an Arrow table, or a table of ``astropy.io.fits``, names for
    columns of plain integers."""
    nulls = {}
    if _is_fits_rec(data):
        for column in data.columns:
            scale = (column.bscale or 1, column.bzero or 0)  # None or "" without one
            is_integer = data.dtype[column.name].base.kind in "iu"
            if type(column.null) is int and scale == (1, 0) and is_integer:
                nulls[column.name] = column.null
        return nulls
    for name, notes, kind in _fields(data):
        if _NULL not in notes or not str(kind).startswith("int"):
            continue
        try:
            # Of a scaled or an unsigned column, it is a stored number, and no value.
            if all(float(notes.get(key, usual)) == usual for key, usual in _SCALING):
                nulls[name] = int(notes[_NULL])
        except ValueError:  # the text of an ASCII table
            pass
    return nulls


# Keywords that say how a table is stored, which the writers know better.
_OF_LAYOUT = re.compile(
    r"T[A-Z]{3,4}[0-9]+|XTENSION|SIMPLE|EXTEND|BITPIX|NAXIS[0-9]*|[PG]COUNT|TFIELDS"
    r"|THEAP|END|CHECKSUM|DATASUM|CONTINUE"
)


def _as_card_value(value: Any) -> Any:
    """A value that a card can have, or None."""
    if hasattr(value, "dtype") and hasattr(value, "item") and not value.shape:
        value = value.item()
    if isinstance(value, str):
        return value if value.isascii() and value.isprintable() else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value if isinstance(value, Number) else None


def header_of(header: Any, data: Any) -> Any:
    """``header=`` of a writer. Without one, the keywords in the ``meta`` of an astropy
    table, as astropy writes them: ``comments`` as COMMENT. The first value of a list
    counts otherwise, as for any keyword that repeats. What no card can hold stays
    away."""
    meta = getattr(data, "meta", None) if hasattr(data, "colnames") else None
    if header or not isinstance(meta, Mapping):
        return header
    cards = []
    for key, value in meta.items():
        name = str(key).upper()
        if not (name.isascii() and name.isprintable()) or len(name) > 40:
            continue
        if name.startswith("__") or "=" in name or _OF_LAYOUT.fullmatch(name):
            continue
        name = "COMMENT" if name == "COMMENTS" else name
        values = value if isinstance(value, (list, tuple)) else [value]
        cards += [(name, one) for one in map(_as_card_value, values) if one is not None]
    return cards or header


def with_notes(
    schema: dict[str, dict[str, Any]] | None, data: Any
) -> dict[str, dict[str, Any]] | None:
    """``schema=`` of a writer, with what *data* says about its columns where the
    caller says nothing."""
    units, nulls = units_of(data), nulls_of(data)
    if not units and not nulls:
        return schema
    merged = {name: dict(entry) for name, entry in (schema or {}).items()}
    for name, unit in units.items():
        entry = merged.setdefault(name, {})
        if "unit" not in entry and "tunit" not in entry:
            entry["unit"] = unit
    for name, null in nulls.items():
        entry = merged.setdefault(name, {})
        if not entry.keys() & {"null", "tnull", "format", "tform"}:
            entry["tnull"] = null
    return {
        name: entry for name, entry in merged.items() if entry or name in (schema or {})
    }


def with_unit_cards(header: Any, units: Mapping[str, str], names: list[str]) -> Any:
    """A header with a ``TUNITn`` for the columns that have a unit in *units* and none
    in the header. *names* are the columns in the order in which they are written."""
    if not units:
        return header
    from .._hdu.header import Header
    from .._io_engine._write_helpers import _aligned_table_header

    # The header can name the same columns in another order.
    aligned = Header(_aligned_table_header(header, names) or None)
    for number, name in enumerate(names, 1):
        if name in units and f"TUNIT{number}" not in aligned:
            aligned[f"TUNIT{number}"] = units[name]
    return aligned


def _is_same_unit(one: str, other: str) -> bool:
    if one == other:
        return True
    try:
        unit = importlib.import_module("astropy.units").Unit
        return bool(unit(one, format="fits") == unit(other, format="fits"))
    except Exception:  # no astropy, or nothing that it knows
        return one.replace(" ", "") == other.replace(" ", "")


def check_units(units: Mapping[str, str], header: Mapping[str, Any], what: str) -> None:
    """Refuse values in another unit than that of their column in the file, whose
    table *header* describes. ``ValueError`` names the column and both units."""
    if not units:
        return
    from ..fits_schema import iter_table_columns

    for column in iter_table_columns(header, selected=set(units)):
        there = unit_text(header.get(f"TUNIT{column.index}"))
        here = units.get(column.name)
        if here and there and not _is_same_unit(here, there):
            raise ValueError(
                f"{what}: the values of column {column.name!r} are in {here}, and the "
                f"file has this column in {there}. Convert them first, with "
                f".to({there!r}) for astropy, or pass plain numbers without a unit"
            )
