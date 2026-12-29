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


def nulls_in_rec(data: Any) -> dict[str, int | float]:
    """The value that stands for a null in each column of a ``FITS_rec`` with a
    ``TNULLn``. It has the scale of the column by now: an integer, also in an unsigned
    column, or a float."""
    nulls: dict[str, int | float] = {}
    if not _is_fits_rec(data):
        return nulls
    for column in data.columns:
        if type(column.null) is not int:
            continue
        scale, zero = column.bscale or 1, column.bzero or 0  # None or "" without one
        kind = data[column.name].dtype.kind
        if kind in "iu":
            null = column.null + int(zero)
            bits = 8 * data[column.name].dtype.itemsize
            least = 0 if kind == "u" else -(1 << (bits - 1))
            if least <= null < least + (1 << bits):  # or else, no cell can have it
                nulls[column.name] = null
        elif kind == "f":
            nulls[column.name] = float(column.null) * scale + zero
    return nulls


def is_null_in_rec(data: Any, name: str, values: Any, null: int | float) -> Any:
    """Which *values* of a column of a ``FITS_rec`` are its *null* (:func:`nulls_in_rec`),
    as an array of booleans."""
    is_null = values == null
    if isinstance(null, float) and is_null.any():
        # A float cannot tell large integers apart, which the stored numbers can.
        import numpy

        stored = data.view(numpy.ndarray)[name]
        if stored.dtype.kind in "iu" and stored.shape == is_null.shape:
            is_null &= stored == data.columns[name].null
    return is_null


def nulls_of(data: Any) -> dict[str, int]:
    """The ``TNULLn`` that an Arrow table, or a table of ``astropy.io.fits``, names for
    columns of integers, as ``schema=`` has it. The one of an Arrow table stays away if
    a cell with this value is no null, as after a calculation."""
    nulls = {}
    for name, null in nulls_in_rec(data).items():
        if isinstance(null, int):
            nulls[name] = null
    for name, notes, kind in _fields(data):
        if _NULL not in notes or _INTEGERS.match(str(kind)) is None:
            continue
        try:
            # Of a scaled or an unsigned column, it is a stored number, and no value.
            if all(float(notes.get(key, usual)) == usual for key, usual in _SCALING):
                nulls[name] = int(notes[_NULL])
        except ValueError:  # the text of an ASCII table
            pass
    if nulls and hasattr(data, "column"):  # and no reader, which has no rows yet
        for name in [n for n, null in nulls.items() if not _is_free(data, n, null)]:
            del nulls[name]
    return nulls


# The types of Arrow for integers, and for cells with a fixed number of them.
_INTEGERS = re.compile(r"(?:fixed_size_list<[^:]*: )*u?int[0-9]+")


def _is_free(data: Any, name: str, value: int) -> bool:
    """Whether a column of an Arrow table could have this number, and no cell has."""
    import pyarrow as pa
    import pyarrow.compute as pc

    from .._numpy import in_one_piece
    from ._cell_shape import flat_slots

    numbers, missing = flat_slots(pa, in_one_piece(data.column(name)))
    try:
        wanted = pa.scalar(value, numbers.type)
    except (pa.ArrowInvalid, OverflowError):
        return False
    is_wanted = pc.equal(numbers, wanted).fill_null(False)
    return not pc.any(pc.and_not(is_wanted, pa.array(missing))).as_py()


# Keywords that say how a table is stored, which the writers know better.
_OF_LAYOUT = re.compile(
    r"T(?:TYPE|FORM|UNIT|NULL|SCAL|ZERO|DISP|DIM|BCOL|RPOS)[0-9]+"
    r"|TC(?:TYP|UNI|RPX|RVL|DLT|ROT)[0-9]+"  # by the number of a column
    r"|XTENSION|SIMPLE|EXTEND|BITPIX|NAXIS[0-9]*|[PG]COUNT|TFIELDS"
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


def _without_spare_blanks(unit: str) -> str:
    """A blank between two names is a product: ``m s`` is no ``ms``. Those around other
    signs mean nothing."""
    return re.sub(r" *([*/^()]) *", r"\1", " ".join(unit.split()))


def _is_same_unit(one: str, other: str) -> bool:
    """Whether two texts name one unit, by the rules of FITS or, as in
    ``read_astropy()``, by those of astropy: files have ``1/s`` and ``Msun`` as well."""
    if _without_spare_blanks(one) == _without_spare_blanks(other):
        return True
    ours, theirs = _readings(one), _readings(other)
    return any(bool(here == there) for here in ours for there in theirs)


def _readings(text: str) -> list[Any]:
    """The units of astropy that a text can stand for. None without astropy."""
    try:
        unit = importlib.import_module("astropy.units").Unit
    except ImportError:
        return []
    found = []
    for rules in ("fits", None):
        try:
            found.append(unit(text, format=rules))
        except Exception:  # not by these rules
            pass
    return found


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
