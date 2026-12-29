"""FITS time columns as Arrow timestamps (``time_columns=``; FITS 4.0 section 9).

Metadata interpretation only: a numeric column is mapped to an Arrow
``timestamp("ns")`` from the header's time keywords, no WCS.

- ``TIMESYS`` (default ``UTC``) or a column's ``TCTYPn`` time scale. Arrow
  timestamps carry no time scale: ``UTC`` (and ``GMT``) map to
  ``timestamp("ns", tz="UTC")``; the uniform scales ``TT``, ``TAI``,
  ``TDB``, ``TCG``, ``TCB`` and ``GPS`` (and the old spellings ``TDT``,
  ``ET``, ``IAT``) map to a timezone-naive timestamp that reads the calendar
  of that scale, with the scale kept in the field metadata
  (``fits_timesys``). ``UT1``, ``LOCAL`` and anything else are refused.
- The reference time: ``MJDREFI`` + ``MJDREFF``, else ``MJDREF``, else
  ``JDREFI`` + ``JDREFF``, else ``JDREF``, else ``DATEREF``, else MJD 0 (the
  standard's default). Half of a split pair counts only without the
  single-value keyword (``MJDREFI`` alone does not replace ``MJDREF``).
- The unit: the column's ``TUNITn``, else ``TIMEUNIT``, else seconds
  (``s``, ``min``, ``h``, ``d``, ``a`` = 365.25 d, ``cy`` = 36525 d).
- A ``TUNITn`` with a date, as in light curves of Kepler (``BJD - 2454833``) and TESS
  (``BJD - 2457000, days``): days from that date, whatever the other cards say.
- ``TIMEZERO`` and ``TIMEOFFS`` are added to relative times, in that unit.

A column named ``MJD`` (or ``JD``) holds absolute Modified (or plain) Julian
Dates in days and ignores the reference, ``TIMEZERO`` and ``TIMEOFFS``; any
other time column is relative to the reference. ``time_columns=True``
converts the columns named ``TIME``, ``MJD`` or ``JD`` and those whose
``TCTYPn`` is a time scale or ``TIME``. Like astropy's FITS time reader, offsets are added to
the reference with 86400-second days: for ``UTC`` a leap second between the
reference and the value is not counted (POSIX time).
"""

from __future__ import annotations

import datetime as _dt
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, NamedTuple, Union

from .. import fits_schema
from .._errors import UnknownColumnError
from .._numpy import arrow_array, in_one_piece, np, to_arrow

_NS_PER_S = 1_000_000_000
_NS_PER_DAY = 86_400 * _NS_PER_S
_MJD_UNIX_EPOCH = 40587  # 1970-01-01 is MJD 40587
_JD_MINUS_MJD = 2_400_000.5

_UTC_SCALES = {"UTC": "UTC", "GMT": "UTC"}
_NAIVE_SCALES = {
    "TT": "TT",
    "TDT": "TT",
    "ET": "TT",
    "TAI": "TAI",
    "IAT": "TAI",
    "TDB": "TDB",
    "TCG": "TCG",
    "TCB": "TCB",
    "GPS": "GPS",
}
_REFUSED_SCALES = {"UT1", "UT()", "LOCAL"}
_UNIT_NS = {
    "s": _NS_PER_S,
    "min": 60 * _NS_PER_S,
    "h": 3600 * _NS_PER_S,
    "d": _NS_PER_DAY,
    "a": 36525 * _NS_PER_DAY // 100,  # Julian year, 365.25 d
    "cy": 36525 * _NS_PER_DAY,  # Julian century
}
# As files spell them, too.
_OTHER_NAMES = {
    **{"sec": "s", "second": "s", "seconds": "s", "minute": "min", "minutes": "min"},
    **{"hr": "h", "hour": "h", "hours": "h", "day": "d", "days": "d", "yr": "a"},
}
_ABSOLUTE_NAMES = {"MJD": 0.0, "JD": _JD_MINUS_MJD}
_AUTO_NAMES = {"TIME", *_ABSOLUTE_NAMES}
_INTERVAL_NAMES = {"START", "STOP", "TSTART", "TSTOP"}
_TIME_CTYPES = frozenset({"TIME", *_UTC_SCALES, *_NAIVE_SCALES})


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _number(header: Mapping[str, Any], key: str) -> float | None:
    value = header.get(key)
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"time keyword {key} = {value!r} is not a number") from None


# TAI - UTC in seconds from each date (UTC midnight) on: the leap seconds
# since UTC became an integer-second offset of TAI in 1972 (IERS Bulletin C;
# none was inserted after 2016-12-31). Checked against ERFA's table in the
# tests when astropy is installed.
_LEAP_SECONDS = (
    ((1972, 1, 1), 10),
    ((1972, 7, 1), 11),
    ((1973, 1, 1), 12),
    ((1974, 1, 1), 13),
    ((1975, 1, 1), 14),
    ((1976, 1, 1), 15),
    ((1977, 1, 1), 16),
    ((1978, 1, 1), 17),
    ((1979, 1, 1), 18),
    ((1980, 1, 1), 19),
    ((1981, 7, 1), 20),
    ((1982, 7, 1), 21),
    ((1983, 7, 1), 22),
    ((1985, 7, 1), 23),
    ((1988, 1, 1), 24),
    ((1990, 1, 1), 25),
    ((1991, 1, 1), 26),
    ((1992, 7, 1), 27),
    ((1993, 7, 1), 28),
    ((1994, 7, 1), 29),
    ((1996, 1, 1), 30),
    ((1997, 7, 1), 31),
    ((1999, 1, 1), 32),
    ((2006, 1, 1), 33),
    ((2009, 1, 1), 34),
    ((2012, 7, 1), 35),
    ((2015, 7, 1), 36),
    ((2017, 1, 1), 37),
)


def _leap_table(np: Any) -> tuple[Any, Any]:
    """POSIX nanoseconds of each leap-second date and TAI - UTC from it."""
    epoch = _dt.date(1970, 1, 1)
    starts = np.array(
        [(_dt.date(*ymd) - epoch).days * _NS_PER_DAY for ymd, _ in _LEAP_SECONDS],
        dtype=np.int64,
    )
    offsets = np.array([dat for _, dat in _LEAP_SECONDS], dtype=np.int64) * _NS_PER_S
    return starts, offsets


def _utc_after_elapsed(np: Any, ref_ns: int, naive: Any, valid: Any, name: str) -> Any:
    """UTC (POSIX) instants *naive* - *ref_ns* SI nanoseconds after *ref_ns*.

    Offsets from a UTC reference count elapsed SI seconds (as astropy adds
    them), so every leap second inside the span moves the calendar reading
    back by one second. UTC before 1972 had no integer offset from TAI and
    is refused.
    """
    starts, offsets = _leap_table(np)
    if ref_ns < starts[0] or (valid.any() and naive[valid].min() < starts[0]):
        raise ValueError(
            f"time column {name!r}: UTC times before 1972 are not converted "
            "(UTC had no fixed offset from TAI then)"
        )
    ref_dat = offsets[np.searchsorted(starts, ref_ns, side="right") - 1]
    tai = naive + ref_dat  # TAI on the POSIX axis
    # TAI from which each new offset applies: the leap date plus that offset.
    i = np.searchsorted(starts + offsets, tai, side="right") - 1
    return tai - offsets[np.maximum(i, 0)]


def _scale_of(raw: str | None, what: str) -> str:
    code = (raw or "UTC").strip().upper()
    if code in _UTC_SCALES:
        return _UTC_SCALES[code]
    if code in _NAIVE_SCALES:
        return _NAIVE_SCALES[code]
    reason = (
        "it is not a uniform scale an Arrow timestamp can label"
        if code in _REFUSED_SCALES
        else "it is not a FITS time scale"
    )
    raise ValueError(
        f"{what} = {raw!r} cannot be converted to a timestamp: {reason}; "
        "supported: UTC, TT, TAI, TDB, TCG, TCB, GPS. Read the column "
        "without time_columns= to get its raw values"
    )


def _split_days(value: float) -> tuple[int, float]:
    whole = int(value // 1)
    return whole, value - whole


def _reference_mjd(header: Mapping[str, Any]) -> tuple[int, float, str]:
    """``(integer MJD, fraction of a day, the keyword used)``."""
    # A complete split pair wins; half of one (MJDREFI alone) does not
    # replace the single-value keyword it would truncate.
    refi, reff = _number(header, "MJDREFI"), _number(header, "MJDREFF")
    mjdref = _number(header, "MJDREF")
    split = refi is not None and reff is not None
    if split or ((refi is not None or reff is not None) and mjdref is None):
        whole, frac = _split_days(refi or 0.0)
        extra, frac2 = _split_days(frac + (reff or 0.0))
        return whole + extra, frac2, "MJDREFI/MJDREFF"
    if mjdref is not None:
        return (*_split_days(mjdref), "MJDREF")
    jdi, jdf = _number(header, "JDREFI"), _number(header, "JDREFF")
    jdref = _number(header, "JDREF")
    if jdi is not None or jdf is not None or jdref is not None:
        split = jdi is not None and jdf is not None
        used = "JDREFI/JDREFF" if split or jdref is None else "JDREF"
        whole, frac = _split_days((jdref if used == "JDREF" else jdi) or 0.0)
        if used != "JDREF":
            extra, frac = _split_days(frac + (jdf or 0.0))
            whole += extra
        # JD = MJD + 2400000.5: shift by 2400001 days and add half a day back.
        extra, frac = _split_days(frac + 0.5)
        return whole - 2_400_001 + extra, frac, used
    dateref = _text(header.get("DATEREF"))
    if dateref is not None:
        when, _leap = _parse_iso(dateref)
        days = (when - _dt.datetime(1858, 11, 17)).days
        midnight = when.replace(hour=0, minute=0, second=0, microsecond=0)
        frac = (when - midnight).total_seconds() / 86400.0
        return days, frac, "DATEREF"
    return 0, 0.0, "default (MJD 0)"


# FITS datetime (4.0 section 9.1.1): a year of four digits, or a sign and
# five or more.
_ISO = re.compile(
    r"^(\d{4}|[+-]\d{5,})-(\d{2})-(\d{2})"
    r"(?:T(\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?)?$"
)


def _parse_iso(text: str) -> tuple[_dt.datetime, int]:
    """``(time, leap)``: a UTC leap second ``23:59:60`` is returned as
    ``23:59:59`` and ``leap`` 1, the second still to elapse."""
    match = _ISO.match(text)
    if match is None:
        raise ValueError(f"DATEREF = {text!r} is not an ISO-8601 date")
    y, mo, d, h, mi, s, frac = match.groups()
    year = int(y)
    if not 1 <= year <= 9999:
        raise ValueError(
            f"DATEREF = {text!r} is outside the nanosecond timestamp range "
            "(years 1677-2262)"
        )
    second = int(s or 0)
    leap = 1 if second == 60 and (h, mi) == ("23", "59") else 0
    micro = int((frac or "0")[:6].ljust(6, "0"))
    when = _dt.datetime(
        year, int(mo), int(d), int(h or 0), int(mi or 0), second - leap, micro
    )
    return when, leap


# Light curves of Kepler and TESS count days from a date that only their unit tells:
# ``BJD - 2454833`` and ``BJD - 2457000, days``.
_DATE_IN_UNIT = re.compile(
    r"^([BHM]?)JD\s*-\s*(\d+(?:\.\d+)?)\s*(?:,?\s*d(?:ays?)?)?$", re.IGNORECASE
)

#: Where such times are measured, if the date says it: not a card but its first letter.
_PLACE_OF_DATE = {"B": "BARYCENTER", "H": "HELIOCENTER"}


def _unit_and_reference(
    header: Mapping[str, Any], index: int | None, column: str
) -> tuple[int, int, float, str]:
    """``(nanoseconds, integer MJD, fraction of a day, the keyword used)`` of a column
    that counts from a date."""
    unit = _text(header.get(f"TUNIT{index}")) if index is not None else None
    match = _DATE_IN_UNIT.match(unit or "")
    if match is None:
        unit_ns = _unit_ns(unit or _text(header.get("TIMEUNIT")), column)
        return (unit_ns, *_reference_mjd(header))
    whole, rest = _split_days(float(match[2]))
    if match[1].upper() != "M":
        extra, rest = _split_days(rest + 0.5)
        whole += extra - 2_400_001
    return _NS_PER_DAY, whole, rest, f"TUNIT{index}"


def _known_unit(raw: str) -> int | None:
    unit = raw.strip().lower()
    return _UNIT_NS.get(_OTHER_NAMES.get(unit, unit))


def _unit_ns(raw: str | None, column: str) -> int:
    found = _known_unit(raw or "s")
    if found is None:
        raise ValueError(
            f"time column {column!r} has unit {raw!r}; supported time units: "
            f"{', '.join(_UNIT_NS)}"
        )
    return found


#: What ``time_columns=`` accepts: ``True`` (every column FITS marks as a
#: time), one column name, a sequence of names, or ``None`` / ``False`` (off).
TimeColumnsSpec = Union[bool, str, Sequence[str], None]


def columns_by_name(header: Mapping[str, Any]) -> dict[str, int]:
    return {col.name: col.index for col in fits_schema.iter_table_columns(header)}


def _wanted(spec: Any, names: list[str], header: Mapping[str, Any]) -> list[str]:
    """The column names *spec* selects among *names* (a table's columns)."""
    index = columns_by_name(header)
    if spec is True:
        picked = []
        for name in names:
            n = index.get(name)
            ctype = _text(header.get(f"TCTYP{n}")) if n is not None else None
            if name.strip().upper() in _AUTO_NAMES or (
                ctype is not None and ctype.upper() in _TIME_CTYPES
            ):
                picked.append(name)
        return picked
    if isinstance(spec, str):
        spec = [spec]
    if not isinstance(spec, Iterable):
        raise TypeError(
            "time_columns must be True, a column name or a list of column names; "
            f"got {type(spec).__name__}"
        )
    requested = [str(name) for name in spec]
    missing = [name for name in requested if name not in names]
    if missing:
        raise UnknownColumnError.for_names(missing, names, prefix="time_columns: ")
    return list(dict.fromkeys(requested))


class TimeAxis(NamedTuple):
    """What the numbers of a time column mean, for a comparison."""

    scale: str
    #: Nanoseconds, or None for a column of texts.
    unit: int | None
    #: Whole days (MJD) and the rest of a day at which the column counts from 0,
    #: with TIMEZERO and TIMEOFFS. None for dates themselves (MJD, JD, texts).
    start: tuple[int, float] | None
    place: str | None

    def __str__(self) -> str:
        parts = [f"{self.scale} times"]
        if self.unit is not None:
            parts.append(f"in {_unit_name(self.unit)}")
        if self.start is not None:
            parts.append(f"from MJD {sum(self.start)!r}")
        if self.place is not None:
            parts.append(f"at {self.place}")
        return " ".join(parts)


def time_axis(header: Mapping[str, Any], name: str) -> TimeAxis | None:
    """The meaning of the column *name* if FITS or its name marks it as a time.

    Also of ``START``, ``STOP``, ``TSTART`` and ``TSTOP``, the times of intervals,
    if their unit is one of time. ``ValueError`` for cards that make no sense.
    """
    index = columns_by_name(header).get(name)
    if index is None:
        return None
    upper = name.strip().upper()
    unit = _text(header.get(f"TUNIT{index}"))
    if not _wanted(True, [name], header):
        if upper not in _INTERVAL_NAMES or unit and _known_unit(unit) is None:
            return None
        if unit is None and _reference_mjd(header)[2].startswith("default"):
            return None  # numbers of anything
    ctype = (_text(header.get(f"TCTYP{index}")) or "").upper()
    scale = ctype if ctype in _TIME_CTYPES - {"TIME"} else None
    scale = (scale or _text(header.get("TIMESYS")) or "UTC").upper()
    scale = {**_UTC_SCALES, **_NAIVE_SCALES}.get(scale, scale)
    place = _text(header.get(f"TRPOS{index}")) or _text(header.get("TREFPOS"))
    if place is None and (date := _DATE_IN_UNIT.match(unit or "")) is not None:
        place = _PLACE_OF_DATE.get(date[1].upper())
    place = place.upper() if place else None
    if fits_schema.parse_tform(str(header.get(f"TFORM{index}", ""))).code == "A":
        return TimeAxis(scale, None, None, place)
    if upper in _ABSOLUTE_NAMES:
        return TimeAxis(scale, _NS_PER_DAY, None, place)
    unit_ns, whole, rest, _ = _unit_and_reference(header, index, name)
    zero = (_number(header, "TIMEZERO") or 0.0) + (_number(header, "TIMEOFFS") or 0.0)
    more, rest = _split_days(rest + zero * (unit_ns / _NS_PER_DAY))
    return TimeAxis(scale, unit_ns, (whole + more, rest), place)


def _unit_name(unit_ns: int) -> str:
    return next(name for name, size in _UNIT_NS.items() if size == unit_ns)


def check_spec(spec: Any) -> bool:
    """True when *spec* asks for a conversion (``None`` / ``False`` do not)."""
    if spec is None or spec is False:
        return False
    if spec is True or isinstance(spec, str):
        return True
    if isinstance(spec, Iterable):
        return True
    raise TypeError(
        "time_columns must be True, a column name or a list of column names; "
        f"got {type(spec).__name__}"
    )


def resolved_spec(spec: Any) -> Any:
    """*spec* checked and read once: ``None`` when it asks for no conversion,
    else ``True``, a column name or a list of names. A reader converts each
    batch with it, so a one-shot iterator read per batch converted the first
    batch only."""
    if not check_spec(spec):
        return None
    if spec is True or isinstance(spec, str):
        return spec
    return list(spec)


def _convert_column(
    pa: Any, array: Any, name: str, header: Mapping[str, Any]
) -> tuple[Any, Any]:
    """``(timestamp array, field)`` for one column."""
    index = columns_by_name(header).get(name)
    array = in_one_piece(array)
    if not (pa.types.is_floating(array.type) or pa.types.is_integer(array.type)):
        raise TypeError(
            f"time column {name!r} is {array.type}, not a numeric column; only "
            "numeric time columns convert (ISO-8601 string columns do not)"
        )
    ctype = _text(header.get(f"TCTYP{index}")) if index is not None else None
    if ctype is not None and ctype.upper() not in _TIME_CTYPES - {"TIME"}:
        ctype = None  # TIME, or a spatial/spectral axis type: not a scale
    scale = (
        _scale_of(ctype, f"TCTYP{index}")
        if ctype is not None
        else _scale_of(_text(header.get("TIMESYS")), "TIMESYS")
    )
    tunit = _text(header.get(f"TUNIT{index}")) if index is not None else None
    absolute = _ABSOLUTE_NAMES.get(name.strip().upper())
    values = arrow_array(array).astype(np.float64, copy=False)
    valid = np.isfinite(values)
    if array.null_count:
        valid &= ~np.asarray(arrow_array(array.is_null()))
    clean = np.where(valid, values, 0.0)
    meta: dict[str, str] = {"fits_timesys": scale}
    if absolute is not None:
        if tunit is not None and _known_unit(tunit) != _NS_PER_DAY:
            raise ValueError(
                f"time column {name!r} holds Julian Dates but has unit {tunit!r} "
                "(expected 'd')"
            )
        # MJD = JD - 2400000.5: shift the whole days, keep the fraction exact.
        whole = np.floor(clean)
        frac = clean - whole + (0.5 if absolute else 0.0)
        carry = np.floor(frac)
        days = whole + carry - (2_400_001 if absolute else 0)
        frac = frac - carry
        unit_ns, base_ns, base_days = _NS_PER_DAY, 0, 0
        meta["fits_time_kind"] = "jd" if absolute else "mjd"
    else:
        unit_ns, ref_days, ref_frac, ref_key = _unit_and_reference(header, index, name)
        # A leap-second DATEREF is 23:59:59 plus one elapsed second.
        leap = (
            _parse_iso(_text(header.get("DATEREF")) or "")[1]
            if ref_key == "DATEREF"
            else 0
        )
        shifted = clean + (
            (_number(header, "TIMEZERO") or 0.0)
            + (_number(header, "TIMEOFFS") or 0.0)
            + leap * (_NS_PER_S / unit_ns)
        )
        days = np.floor(shifted)  # whole units, not days, in this branch
        frac = shifted - days
        base_days = ref_days
        base_ns = int(round(ref_frac * _NS_PER_DAY))
        meta["fits_time_kind"] = "relative"
        meta["fits_time_reference"] = f"MJD {ref_days + ref_frac!r} ({ref_key})"
        meta["fits_timeunit"] = _unit_name(unit_ns)
    # Range check before any integer arithmetic (int64 nanoseconds cover
    # 1677-09-21 .. 2262-04-11).
    approx_days = base_days + days * (unit_ns / _NS_PER_DAY) - _MJD_UNIX_EPOCH
    if valid.any() and np.abs(approx_days[valid]).max() > 106_000:
        raise ValueError(
            f"time column {name!r} has times outside the nanosecond timestamp "
            "range (years 1677-2262)"
        )
    # Whole days and the nanoseconds left over, so no int64 product
    # overflows before the final sum (which the range check bounds).
    count = days.astype(np.int64)
    per_day, rest = divmod(unit_ns, _NS_PER_DAY)
    if per_day:  # d, a, cy: whole days per unit plus a small remainder
        whole_days = count * per_day
        left_ns = count * rest
    else:  # s, min, h: a whole number of units per day
        units = _NS_PER_DAY // unit_ns
        whole_days = count // units
        left_ns = (count - whole_days * units) * unit_ns
    ns = (
        (whole_days + (base_days - _MJD_UNIX_EPOCH)) * _NS_PER_DAY
        + left_ns
        + base_ns
        + np.rint(frac * unit_ns).astype(np.int64)
    )
    if scale == "UTC" and absolute is None:
        ref_ns = (base_days - _MJD_UNIX_EPOCH) * _NS_PER_DAY + base_ns
        ns = _utc_after_elapsed(np, ref_ns, ns, valid, name)
    for key in ("TREFPOS", "TREFDIR", "PLEPHEM"):
        text = _text(header.get(key))
        if text is not None:
            meta[f"fits_{key.lower()}"] = text
    tz = "UTC" if scale == "UTC" else None
    out = to_arrow(ns, type=pa.timestamp("ns", tz=tz), mask=~valid)
    return out, pa.field(name, out.type, nullable=True, metadata=meta)


def convert_time_columns(data: Any, header: Mapping[str, Any], spec: Any) -> Any:
    """*data* (a ``pyarrow.Table`` or ``RecordBatch``) with time columns as
    timestamps; see the module docstring for the rules."""
    if not check_spec(spec):
        return data
    import pyarrow as pa

    names = list(data.schema.names)
    wanted = _wanted(spec, names, header)
    if not wanted:
        return data
    arrays = list(data.columns)
    fields = list(data.schema)
    for name in wanted:
        i = names.index(name)
        arrays[i], fields[i] = _convert_column(pa, arrays[i], name, header)
    schema = pa.schema(fields, metadata=data.schema.metadata)
    if isinstance(data, pa.RecordBatch):
        return pa.RecordBatch.from_arrays(arrays, schema=schema)
    return pa.Table.from_arrays(arrays, schema=schema)


def time_scales(data: Any) -> dict[str, str]:
    """``{column: time scale}`` of the converted columns of an Arrow table."""
    out: dict[str, str] = {}
    for field in data.schema:
        meta = field.metadata or {}
        scale = meta.get(b"fits_timesys")
        if scale is not None:
            out[field.name] = scale.decode()
    return out
