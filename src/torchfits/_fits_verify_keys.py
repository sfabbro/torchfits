"""What ``torchfits verify --strict`` knows about reserved keywords: the kind of value that
each has, dates, display formats, and coordinates.

The rules are those of the FITS standard, 4.0, as ``fitsverify`` applies them. Where the two
differ, a comment says so.
"""

from __future__ import annotations

import calendar
import re
from collections.abc import Collection, Iterator
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._fits_verify import _Hdu

KIND_NAMES = {
    "integer": "an integer",
    "logical": "a logical",
    "real": "a number",
    "string": "a string",
}


def _names(text: str, more: str = "") -> re.Pattern[str]:
    """Any of these names, with *more* behind it."""
    return re.compile(f"(?:{'|'.join(text.split())}){more}")


# The names, the kind of value, and the HDUs where they are reserved (all if there are none).
_KINDS: list[tuple[re.Pattern[str], str, tuple[str, ...]]] = [
    (_names("PCOUNT GCOUNT GROUPS"), "", ()),  # another check is about them
    (
        _names(
            "EXTNAME ORIGIN AUTHOR CREATOR REFERENC TELESCOP INSTRUME OBSERVER OBJECT "
            "BUNIT DATE.*"
        ),
        "string",
        (),
    ),
    (_names("EXTVER EXTLEVEL BLANK WCSAXES[A-Z]? THEAP"), "integer", ()),
    (
        _names("EQUINOX EPOCH MJD-OBS MJD-AVG BSCALE BZERO DATAMAX DATAMIN"),
        "real",
        (),
    ),
    (_names("EXTEND BLOCKED INHERIT"), "logical", ()),
    (_names("TTYPE TFORM TUNIT TDISP TDIM TCTYP TCUNI", "[0-9]+"), "string", ()),
    (_names("TSCAL TZERO TCRVL TCDLT TCRPX TCROT", "[0-9]+"), "real", ()),
    (_names("TBCOL", "[0-9]+"), "integer", ()),
    (_names("TNULL", "[0-9]+"), "string", ("table",)),
    (_names("TNULL", "[0-9]+"), "integer", ()),
    (_names("PTYPE", "[0-9]+"), "string", ()),
    (_names("PSCAL PZERO", "[0-9]+"), "real", ()),
    # coordinates
    (_names("CTYPE CUNIT CNAME PS", "[0-9].*"), "string", ()),
    (_names("RADESYS RADECSYS SPECSYS SSYSOBS SSYSSRC", "[A-Z]?"), "string", ()),
    (_names("CRPIX CRVAL CDELT CROTA CRDER CSYER PV", "[0-9].*"), "real", ()),
    (_names("PC CD", "[0-9]+_[0-9]+[A-Z]?"), "real", ()),
    (
        _names(
            "RESTFRQ RESTFREQ RESTWAV VELOSYS ZSOURCE VELANGL LONPOLE LATPOLE",
            "[A-Z]?",
        ),
        "real",
        (),
    ),
    (_names("OBSGEO-X OBSGEO-Y OBSGEO-Z"), "real", ()),
]


def kind_of(key: str, hdu_kind: str) -> str:
    """What kind of value this keyword has, or nothing if it is not a reserved one."""
    for names, kind, where in _KINDS:
        if (not where or hdu_kind in where) and names.fullmatch(key):
            return kind
    return ""


def check_kinds(hdu: _Hdu, hdu_kind: str) -> None:
    for key, (kind, text) in hdu.values.items():
        want = kind_of(key, hdu_kind)
        if not want and kind == "undefined" and not text:
            hdu.warn(f"{key} (card {hdu.position[key]}) has no value")
        if not want or kind == "undefined" and text:
            continue  # its value is an error already
        # An empty display format says nothing, and does no harm.
        if key.startswith("TDISP") and not text.strip():
            continue
        if kind != want and (want, kind) != ("real", "integer"):
            place = f"{key} (card {hdu.position[key]})"
            named = KIND_NAMES[want]
            if kind == "undefined":
                hdu.error(f"{place} has no value; it must be {named}")
            else:
                hdu.error(f"{place} must be {named}, not {KIND_NAMES.get(kind, kind)}")


# -- dates --------------------------------------------------------------------

_TIME = r"(?P<hour>\d\d):(?P<minute>\d\d):(?P<second>\d\d(?:\.\d*)?)"
_DATES = [
    re.compile(
        rf"(?:[+-]\d)?(?P<year>\d{{4}})-(?P<month>\d\d)-(?P<day>\d\d)(?:T{_TIME})?"
    ),
    re.compile(r"(?P<day>\d\d)/(?P<month>\d\d)/(?P<short>\d\d)"),
    re.compile(_TIME),
]


def is_date(text: str) -> bool:
    """Whether *text* is ``2027-01-31``, ``2027-01-31T23:59:59.5``, ``31/01/99`` or, as
    fitsverify has it, ``23:59:59``."""
    found = next(filter(None, (form.fullmatch(text) for form in _DATES)), None)
    if found is None or not text.isascii():
        return False
    parts = found.groupdict()
    if parts.get("day"):
        year = int(parts.get("year") or 1900 + int(parts["short"]))
        month = int(parts["month"])
        # The calendar module has no year 0, which was a leap year.
        if not 1 <= month <= 12:
            return False
        if not 1 <= int(parts["day"]) <= calendar.monthrange(year or 4, month)[1]:
            return False
    if parts.get("hour"):
        # The last minute of a day can have a leap second.
        return (
            int(parts["hour"]) < 24
            and int(parts["minute"]) < 60
            and float(parts["second"]) < 61
        )
    return True


def check_dates(hdu: _Hdu) -> None:
    for key in hdu.values:
        text = hdu.str_value(key) if key.startswith("DATE") else None
        if text is None:
            continue
        text = text.rstrip(" ")
        if not is_date(text):
            hdu.error(f"{key} (card {hdu.position[key]}): {text!r} is not a date")
        elif text[2] == "/" and int(text[6:]) <= 10:
            hdu.warn(f"{key} = {text!r} is a date of 19{text[6:]}, not of 20{text[6:]}")


# -- display formats of columns -------------------------------------------------

_DISPLAYS = [
    # the codes of columns that they can show, and the form
    ("A", re.compile(r"A(?P<w>\d+)")),
    ("L", re.compile(r"L(?P<w>\d+)")),
    ("BIJKX", re.compile(r"[IBOZ](?P<w>\d+)(?:\.(?P<least>\d+))?")),
    ("BIJKXFEDCM", re.compile(r"F(?P<w>\d+)\.(?P<d>\d+)")),
    ("BIJKXFEDCM", re.compile(r"[ED][NS]?(?P<w>\d+)\.(?P<d>\d+)(?:E(?P<e>\d+))?")),
    ("BIJKXFEDCMAL", re.compile(r"G(?P<w>\d+)\.(?P<d>\d+)(?:E(?P<e>\d+))?")),
]


def check_display(hdu: _Hdu, n: int, code: str) -> None:
    """``TDISPn`` of a column with this *code*."""
    key = f"TDISP{n}"
    text = (hdu.str_value(key) or "").rstrip(" ")
    if not text or text[0] == " ":
        return  # leading spaces are an error already
    codes, form = next(
        ((codes, form) for codes, form in _DISPLAYS if form.fullmatch(text)), ("", None)
    )
    if form is None or not text.isascii():
        hdu.error(f"{key} = {text!r} is not a valid display format")
        return
    parts = {
        name: int(value)
        for name, value in form.fullmatch(text).groupdict().items()  # type: ignore[union-attr]
        if value
    }
    width = parts["w"]
    needs = max(1, parts.get("least", 0))
    if text[0] == "F":
        needs = parts["d"] + 1
    elif text[0] in "ED":
        # A sign, a digit, the point, and an exponent.
        needs = parts["d"] + parts.get("e", 2) + 3
    is_wrong = text[0] in "EDG" and 0 in (parts["d"], parts.get("e", 2))
    if width < needs or not width or is_wrong:
        hdu.error(f"{key} = {text!r} is not a valid display format")
    if code not in codes:
        hdu.error(f"{key} = {text!r} cannot show a {code} column")


# -- coordinates ------------------------------------------------------------------

_AXIS = re.compile(
    r"(CRPIX|CRVAL|CDELT|CROTA|CRDER|CSYER|PV|CTYPE|CUNIT|CNAME|PS)([0-9]+)(.*)"
)
_MATRIX = re.compile(r"(PC|CD)([0-9]+)_([0-9]+)([A-Z]?)")
_CELESTIAL = frozenset({"ICRS", "FK5", "FK4", "FK4-NO-E", "GAPPT"})
_SPECTRAL = frozenset(
    "TOPOCENT GEOCENTR BARYCENT HELIOCEN LSRK LSRD GALACTOC LOCALGRP CMBDIPOL "
    "SOURCE".split()
)
_FRAMES: list[tuple[re.Pattern[str], Collection[str]]] = [
    (_names("RADESYS RADECSYS", "[A-Z]?"), _CELESTIAL),
    (_names("SPECSYS SSYSOBS SSYSSRC", "[A-Z]?"), _SPECTRAL),
]


def _axes_of(hdu: _Hdu) -> Iterator[tuple[str, str, list[int], str]]:
    """The name, its root, the axes in it, and the version, for each keyword of an axis."""
    for key, (kind, _) in hdu.values.items():
        if found := _MATRIX.fullmatch(key):
            root, first, second, version = found.groups()
            axes = [int(first), int(second)]
        elif found := _AXIS.fullmatch(key):
            root, axis, version = found.groups()
            axes = [int(axis)]
        else:
            continue
        if kind == kind_of(key, "") or kind == "integer":
            yield key, root, axes, version if re.fullmatch("[A-Z]", version) else ""


def check_coordinates(hdu: _Hdu) -> None:
    naxis = hdu.int_value("NAXIS") or 0
    if hdu.values.get("ZIMAGE", ("", ""))[1] == "T":
        naxis = hdu.int_value("ZNAXIS") or naxis
    counts = {
        key[7:]: hdu.int_value(key) or 0
        for key in hdu.values
        if re.fullmatch("WCSAXES[A-Z]?", key) and hdu.int_value(key) is not None
    }
    most = max(counts.values(), default=naxis)
    first: dict[str, str] = {}  # the first keyword of each version
    seen: dict[str, set[int]] = {}  # the axes of the first version, by root
    for key, root, axes, version in _axes_of(hdu):
        place = f"{key} (card {hdu.position[key]})"
        if version not in first:
            first[version] = key
        if not version:
            seen.setdefault(root, set()).add(axes[0])
        value = hdu.real_value(key)
        if root == "CDELT" and value == 0:
            hdu.error(f"{place} must not be 0")
        if root in ("CRDER", "CSYER") and value is not None and value < 0:
            hdu.error(f"{place} must not be negative")
        for axis in axes:
            if 1 <= axis <= most:
                continue
            if counts:
                hdu.error(f"{place}: there is no axis {axis}, as WCSAXES = {most}")
            else:
                hdu.warn(f"{place}: there is no axis {axis}, as NAXIS = {naxis}")
    for version, key in first.items():
        axes_key = f"WCSAXES{version}"
        if version in counts and hdu.position[axes_key] > hdu.position[key]:
            hdu.error(
                f"{axes_key} (card {hdu.position[axes_key]}) must stand before {key} "
                f"(card {hdu.position[key]})"
            )
    if "PC" in seen and "CD" in seen:
        hdu.error("PCi_j and CDi_j must not be in the same header")
    if "PC" in seen and "CROTA2" in hdu.values:
        hdu.error("PCi_j and CROTA2 must not be in the same header")
    numbered = {"CRPIX", "CRVAL", "CDELT", "CROTA", "CRDER", "CSYER", "PV"}
    named = set().union(*(axes for root, axes in seen.items() if root in numbered))
    expected = min(max([counts.get("", 0), *named]), counts.get("") or naxis)
    for root in ("CTYPE", "CRPIX", "CRVAL"):
        if len(seen.get(root, ())) < expected:
            hdu.warn(f"there is no {root}i for some of the {expected} axes")
    for names, frames in _FRAMES:
        for key in filter(names.fullmatch, hdu.values):
            frame = hdu.str_value(key)
            if frame is not None and frame.rstrip(" ") not in frames:
                hdu.warn(f"{key} = {frame.rstrip(' ')!r} is not a known frame")
