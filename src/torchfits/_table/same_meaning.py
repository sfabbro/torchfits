"""Whether columns of one name in two tables hold the same quantity.

Rows of several files become one table only if their numbers mean the same: a flux in
``mJy`` behind one in ``Jy``, or times from another reference date, are wrong without
a word. A card that is not there says nothing, except that FITS gives times without
one a meaning (UTC, seconds, MJD 0).
"""

from __future__ import annotations

from typing import Any, Mapping

from .described import _is_same_unit, unit_text
from .time_columns import TimeAxis, columns_by_name, time_axis

# How the columns of an event list become places on the sky, one card for each column.
_PLACES = ("TCTYP", "TCUNI", "TCRPX", "TCRVL", "TCDLT")
# What says how the numbers of a time column count.
_TIMES = ("TUNIT", "TCTYP", "TRPOS")
_ALL_TIMES = (
    *("TIMESYS", "TREFPOS", "TIMEUNIT", "TIMEZERO", "TIMEOFFS", "MJDREF", "MJDREFI"),
    *("MJDREFF", "JDREF", "JDREFI", "JDREFF", "DATEREF"),
)
# Days. A single MJDREF is a number of 64 bits, which has steps of 0.6 microseconds,
# and other files have the same date as MJDREFI and MJDREFF.
_SAME_DATE = 1e-11


def difference(
    header: Mapping[str, Any], first: Mapping[str, Any], name: str
) -> str | None:
    """What sets the column *name* of the table with this *header* apart from the one
    of the table with the header *first*, as ``"is in Jy, but in mJy"``. None if
    nothing does, or if one of them has no such column."""
    here, there = columns_by_name(header).get(name), columns_by_name(first).get(name)
    if here is None or there is None:
        return None
    unit = unit_text(header.get(f"TUNIT{here}"))
    unit_there = unit_text(first.get(f"TUNIT{there}"))
    if unit and unit_there and not _is_same_unit(unit, unit_there):
        return f"is in {unit}, but in {unit_there}"
    try:
        axis, axis_there = time_axis(header, name), time_axis(first, name)
    except ValueError:  # nobody can read them, but they can say the same
        keys = [(f"{key}{here}", f"{key}{there}") for key in _TIMES]
        for key, key_there in keys + [(key, key) for key in _ALL_TIMES]:
            value, value_there = header.get(key), first.get(key_there)
            if value is None or value_there is None:
                is_same = value is value_there
            else:
                is_same = _is_same(value, value_there)
            if not is_same:
                told = f"no {key}" if value is None else f"{key} = {value!r}"
                told_there = f"no {key_there}"
                if value_there is not None:
                    told_there = f"{key_there} = {value_there!r}"
                return f"has {told}, but {told_there}"
        return None
    if axis is not None or axis_there is not None:
        if axis is None or axis_there is None or not _is_same_time(axis, axis_there):
            return f"holds {axis or 'no times'}, but {axis_there or 'no times'}"
        return None
    for key in _PLACES:
        value, value_there = header.get(f"{key}{here}"), first.get(f"{key}{there}")
        if None not in (value, value_there) and not _is_same(value, value_there):
            return f"has {key}{here} = {value!r}, but {key}{there} = {value_there!r}"
    return None


def _is_same_time(one: TimeAxis, other: TimeAxis) -> bool:
    if one.scale != other.scale or one.unit != other.unit:
        return False
    if one.place and other.place and one.place[:8] != other.place[:8]:
        return False  # FITS compares the first eight characters
    if one.start is None or other.start is None:
        return one.start is other.start
    days = one.start[0] - other.start[0] + (one.start[1] - other.start[1])
    return abs(days) < _SAME_DATE


def _is_same(one: Any, other: Any) -> bool:
    if isinstance(one, str) or isinstance(other, str):
        return str(one).strip().upper() == str(other).strip().upper()
    return bool(abs(one - other) <= 1e-12 * max(abs(one), abs(other)))
