"""Torch-free FITS checks behind ``torchfits verify``.

Two levels, both on the raw bytes of a local file (plain, gzip or bzip2):

* :func:`walk_structure` -- does the file hold every HDU its headers
  declare? (A missing final 2880-byte pad is tolerated, as CFITSIO
  tolerates it.) Always run by ``verify``.
* :func:`check_standard` -- ``verify --strict``: the header and structure
  conditions ``fitsverify`` reports as errors or warnings (mandatory
  keywords and their order, fixed-format values, value syntax and types,
  keyword placement, table column consistency, header and data fill bytes,
  bytes after the last HDU). Data *content* checks of fitsverify (ASCII
  table cell syntax, logical/bit cell values, variable-length descriptors)
  are not made.

Only the Python standard library is used, so ``verify`` stays free of the
tensor runtime.
"""

from __future__ import annotations

from . import _posix
from torchfits._errors import TorchFitsError
import gzip
import os
import re
import zlib
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterator

from . import _fits_verify_keys as keys
from ._compression import open_wrapped, wrapper_of
from ._fits_structure import (
    BINARY_TABLE_XTENSIONS,
    FITS_BLOCK,
    FITS_CARD,
    FitsStructureError,
    hdu_data_size,
    header_int,
    skip_bytes,
    walk_fits_hdus,
)

if TYPE_CHECKING:
    from ._fits_structure import ByteStream

ERROR = "error"
WARNING = "warning"


@dataclass(frozen=True)
class Issue:
    """One finding of :func:`check_standard` (``hdu`` is its index)."""

    severity: str
    hdu: int
    message: str


@contextmanager
def open_fits_stream(
    path: str | os.PathLike[str],
) -> Iterator[tuple[ByteStream, int | None]]:
    """``(stream, size)`` of the FITS bytes at ``path``.

    gzip and bzip2 files are decompressed on the fly (``size`` is ``None``);
    a plain file is seekable with its byte length. Anything else (``.Z``,
    zip, not FITS) raises :class:`NotFitsBytes`.
    """
    with _posix.open_file(path) as probe:
        magic = probe.read(9)
    unwrapped = open_wrapped(path, wrapper_of(magic))
    if unwrapped is not None:
        with unwrapped as stream, _decompression_errors():
            yield stream, None
        return
    if not magic.startswith(b"SIMPLE  ="):
        raise NotFitsBytes(str(path))
    with _posix.open_file(path) as stream:
        yield stream, os.fstat(stream.fileno()).st_size


class NotFitsBytes(ValueError, TorchFitsError):
    """Not a plain, gzip or bzip2 FITS file (left to the readers)."""


@contextmanager
def _decompression_errors() -> Iterator[None]:
    try:
        yield
    except EOFError as exc:
        raise FitsStructureError(f"compressed stream ends early ({exc})") from exc
    except (zlib.error, gzip.BadGzipFile, OSError) as exc:
        raise FitsStructureError(f"corrupt compressed stream: {exc}") from exc


def walk_structure(path: str | os.PathLike[str]) -> bool:
    """Raise :class:`FitsStructureError` when the FITS file at ``path`` is
    shorter than its headers declare (gzip and bzip2 are decompressed).

    Returns ``False`` for a file this check cannot read (see
    :func:`open_fits_stream`), ``True`` once walked.
    """
    try:
        with open_fits_stream(path) as (stream, size):
            walk_fits_hdus(stream, size)
    except NotFitsBytes:
        return False
    return True


# -- raw HDU walk ---------------------------------------------------------


@dataclass
class _RawHdu:
    index: int
    cards: list[bytes]  # every card before END, in order
    end_card: bytes
    header_fill: bytes  # bytes after the END card in its block
    data_size: int
    data_fill: bytes  # padding read after the data unit
    fill_missing: int  # padding bytes the file does not have
    first: dict[str, bytes] = field(default_factory=dict)


def _walk_raw(stream: ByteStream, size: int | None) -> tuple[list[_RawHdu], int]:
    """Every HDU's raw header and fill bytes, plus the bytes after the last.

    Truncation raises :class:`FitsStructureError` exactly like
    ``walk_fits_hdus`` (same messages).
    """
    hdus: list[_RawHdu] = []
    index = 0
    while True:
        block = stream.read(FITS_BLOCK)
        if index == 0:
            if not block.startswith(b"SIMPLE  ="):
                raise FitsStructureError("no primary header")
        elif not block:
            return hdus, 0
        elif not block.startswith(b"XTENSION="):
            trailing = len(block) + skip_bytes(stream, 1 << 62, size)
            return hdus, trailing
        cards: list[bytes] = []
        first: dict[str, bytes] = {}
        end_card = b""
        fill = b""
        while True:
            found = False
            for off in range(0, len(block) - FITS_CARD + 1, FITS_CARD):
                card = block[off : off + FITS_CARD]
                if card[:8].rstrip() == b"END":
                    end_card = card
                    fill = block[off + FITS_CARD :]
                    found = True
                    break
                cards.append(card)
                key = card[:8].rstrip().decode("ascii", "replace")
                if card[8:10] == b"= " and key not in first:
                    first[key] = card[10:]
            if found:
                break
            if len(block) < FITS_BLOCK:
                raise FitsStructureError(f"HDU {index}: header ends before END card")
            block = stream.read(FITS_BLOCK)
        if len(block) < FITS_BLOCK:
            raise FitsStructureError(f"HDU {index}: header record truncated")
        size_cards = first
        if header_int(first, "GCOUNT", 1) < 0:
            # Reported by _check_mandatory. Walked as one group, so the HDUs
            # after it are still found instead of a negative data size.
            size_cards = {**first, "GCOUNT": b"1"}
        data_size = hdu_data_size(size_cards, index == 0)
        got = skip_bytes(stream, data_size, size)
        if got < data_size:
            raise FitsStructureError(
                f"HDU {index}: data truncated ({got} of {data_size} bytes)"
            )
        pad = -data_size % FITS_BLOCK
        data_fill = stream.read(pad) if pad else b""
        hdus.append(
            _RawHdu(
                index,
                cards,
                end_card,
                fill,
                data_size,
                data_fill,
                pad - len(data_fill),
                first,
            )
        )
        if len(data_fill) < pad:
            return hdus, 0
        index += 1


# -- value syntax -----------------------------------------------------------

_INT = re.compile(r"[+-]?[0-9]+")
_REAL = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[EeDd][+-]?[0-9]+)?")
_KEYWORD = re.compile(r"[A-Z0-9_-]*")
_COMMENTARY = frozenset({"", "COMMENT", "HISTORY"})


def parse_value(field_text: str) -> tuple[str, str, str | None]:
    """``(kind, text, problem)`` of a card's value field (columns 11-80).

    ``kind`` is ``string``, ``logical``, ``integer``, ``real``, ``complex``
    or ``undefined``; ``text`` is the value as written (a string without its
    quotes); ``problem`` describes a syntax error, else ``None``.
    """
    stripped = field_text.lstrip(" ")
    if not stripped or stripped[0] == "/":
        return "undefined", "", None
    if stripped[0] == "'":
        pos = 1
        close = -1
        while True:
            close = stripped.find("'", pos)
            if close < 0:
                return "string", stripped[1:], "string value has no closing quote"
            if stripped[close + 1 : close + 2] == "'":
                pos = close + 2
                continue
            break
        kind, text, rest = "string", stripped[1:close], stripped[close + 1 :]
    elif stripped[0] == "(":
        close = stripped.find(")")
        parts = stripped[1:close].split(",") if close > 0 else []
        if len(parts) != 2 or not all(_REAL.fullmatch(p.strip()) for p in parts):
            return "complex", stripped, f"illegal complex value {stripped.strip()!r}"
        kind, text, rest = "complex", stripped[: close + 1], stripped[close + 1 :]
    else:
        text = stripped.split("/", 1)[0].split(" ", 1)[0]
        rest = stripped[len(text) :]
        if text in ("T", "F"):
            kind = "logical"
        elif _INT.fullmatch(text):
            kind = "integer"
        elif _REAL.fullmatch(text):
            kind = "real"
        else:
            return (
                "undefined",
                text,
                f"illegal value {stripped.split('/', 1)[0].strip()!r}",
            )
    if rest.strip(" ") and not rest.lstrip(" ").startswith("/"):
        return kind, text, "value and comment are not separated by '/'"
    return kind, text, None


# -- keyword rules ------------------------------------------------------------

_COLUMN_KEY = re.compile(
    r"^(TTYPE|TFORM|TBCOL|TUNIT|TSCAL|TZERO|TNULL|TDISP|TDIM|TDMIN|TDMAX|TLMIN|TLMAX)"
    r"([0-9]+)$"
)
_PARAMETER_KEY = re.compile(r"(?:PTYPE|PSCAL|PZERO)([0-9]+)")
_IMAGE_ONLY = ("BSCALE", "BZERO", "BUNIT", "BLANK", "DATAMAX", "DATAMIN")
# The extensions that are registered, https://fits.gsfc.nasa.gov/xtension.html.
_XTENSIONS = frozenset("IMAGE TABLE BINTABLE IUEIMAGE A3DTABLE FOREIGN DUMP".split())
_BINARY_WIDTH = {
    "L": 1,
    "B": 1,
    "I": 2,
    "J": 4,
    "K": 8,
    "A": 1,
    "E": 4,
    "D": 8,
    "C": 8,
    "M": 16,
    "P": 8,
    "Q": 16,
}
_BINARY_TFORM = re.compile(
    r"^([0-9]*)([LXBIJKAEDCM]|[PQ][LXBIJKAEDCM](?:\([0-9]+\))?)(.*)$"
)
_ASCII_TFORM = re.compile(r"^([AI])([0-9]+)$|^([FED])([0-9]+)\.([0-9]+)$")
_TDIM = re.compile(r"^\(\s*[0-9]+\s*(?:,\s*[0-9]+\s*)*\)$")
_TTYPE_CHARS = re.compile(r"^[A-Za-z0-9_]+$")


class _Hdu:
    """The parsed cards of one HDU and the issues found in it."""

    def __init__(self, raw: _RawHdu) -> None:
        self.raw = raw
        self.index = raw.index
        self.issues: list[Issue] = []
        self.keys: list[str] = []
        self.values: dict[str, tuple[str, str]] = {}
        self.position: dict[str, int] = {}
        for number, card in enumerate(raw.cards, start=1):
            text = card.decode("latin-1")
            key = text[:8].rstrip()
            self.keys.append(key)
            self._check_card(number, card, text, key)
            if text[8:10] == "= " and key not in _COMMENTARY:
                kind, value, problem = parse_value(text[10:])
                if (
                    not problem
                    and kind in ("real", "complex")
                    and value.upper() != value
                ):
                    problem = f"{value} has an exponent in lower case"
                if problem:
                    self.error(f"{key} (card {number}): {problem}")
                if key not in self.values:
                    self.values[key] = (kind, value)
                    self.position[key] = number

    def error(self, message: str) -> None:
        self.issues.append(Issue(ERROR, self.index, message))

    def warn(self, message: str) -> None:
        self.issues.append(Issue(WARNING, self.index, message))

    def _check_card(self, number: int, card: bytes, text: str, key: str) -> None:
        if any(byte < 32 or byte > 126 for byte in card):
            self.error(
                f"card {number} ({key or 'blank'}) contains illegal characters "
                "(not ASCII 32-126)"
            )
        name = text[:8]
        if not _KEYWORD.fullmatch(key) or name[len(key) :].strip():
            self.error(f"card {number}: keyword name {name!r} has illegal characters")

    def int_value(self, key: str) -> int | None:
        kind, text = self.values.get(key, ("", ""))
        return int(text) if kind == "integer" else None

    def str_value(self, key: str) -> str | None:
        kind, text = self.values.get(key, ("", ""))
        return text.replace("''", "'") if kind == "string" else None

    def real_value(self, key: str) -> float | None:
        kind, text = self.values.get(key, ("", ""))
        if kind in ("integer", "real"):
            return float(text.upper().replace("D", "E"))
        return None


def _fixed_format(hdu: _Hdu, number: int, kind: str) -> None:
    """fitsverify's ``check_fixed_*``: mandatory values in fixed format."""
    card = hdu.raw.cards[number - 1].decode("latin-1")
    key = card[:8].rstrip()
    if kind == "string":
        ok = card[10] == "'" and card.find("'", 11) >= 19
    else:
        pos = 10
        while pos < FITS_CARD and card[pos] == " ":
            pos += 1
        if kind == "logical":
            ok = pos == 29 and card[pos] in "TF"
        else:
            if card[pos : pos + 1] in ("+", "-"):
                pos += 1
            while pos < FITS_CARD and card[pos].isdigit():
                pos += 1
            ok = pos == 30
    if not ok:
        hdu.error(f"{key} (card {number}): mandatory keyword is not in fixed format")


def _check_mandatory(hdu: _Hdu) -> str:
    """Mandatory keywords, order, fixed format and values; returns the
    HDU kind: ``primary``, ``image``, ``table``, ``bintable`` or ``other``."""
    primary = hdu.index == 0
    first = "SIMPLE" if primary else "XTENSION"
    kind = "primary"
    xtension = ""
    if not primary:
        xtension = (hdu.str_value("XTENSION") or "").rstrip()
        if xtension.startswith(" "):
            hdu.error("XTENSION value has leading spaces")
        xtension = xtension.strip().upper()
        if xtension in ("IMAGE", "IUEIMAGE"):
            kind = "image"
        elif xtension == "TABLE":
            kind = "table"
        elif xtension in BINARY_TABLE_XTENSIONS:
            kind = "bintable"
        else:
            kind = "other"
        card = hdu.raw.cards[0].decode("latin-1")
        name, end = card[11:19], card[19:20]
        if xtension and name.rstrip(" ") not in _XTENSIONS:
            hdu.error(f"XTENSION = '{xtension}' is not a registered extension type")
        elif xtension and end not in ("'", ""):
            hdu.error(f"XTENSION has {end!r} behind the 8 characters of its value")
    naxis = hdu.int_value("NAXIS")
    expected = [first, "BITPIX", "NAXIS"]
    expected += [f"NAXIS{i}" for i in range(1, (naxis or 0) + 1)]
    if not primary:
        expected += ["PCOUNT", "GCOUNT"]
    if kind in ("table", "bintable"):
        expected.append("TFIELDS")
    for number, want in enumerate(expected, start=1):
        got = hdu.keys[number - 1] if number <= len(hdu.keys) else "END"
        if got != want:
            where = "is missing" if want not in hdu.keys else "is out of order"
            hdu.error(f"mandatory keyword {want} {where} (card {number} is {got})")
            break
        fmt = (
            "logical"
            if want == "SIMPLE"
            else "string"
            if want == "XTENSION"
            else "integer"
        )
        if hdu.values.get(want, ("",))[0] != fmt:
            hdu.error(f"{want} (card {number}) must be {keys.KIND_NAMES[fmt]}")
            continue
        _fixed_format(hdu, number, fmt)
    for key in expected:
        count = hdu.keys.count(key)
        if count > 1:
            hdu.error(f"mandatory keyword {key} appears {count} times")
    if primary and hdu.values.get("SIMPLE", ("", ""))[1] == "F":
        hdu.warn("SIMPLE = F: the file does not claim to conform to FITS")
    bitpix = hdu.int_value("BITPIX")
    if naxis is not None and not 0 <= naxis <= 999:
        hdu.error(f"NAXIS = {naxis} is outside 0-999")
    for i in range(1, (naxis or 0) + 1):
        value = hdu.int_value(f"NAXIS{i}")
        if value is not None and value < 0:
            hdu.error(f"NAXIS{i} = {value} is negative")
    for key in hdu.position:
        match = re.fullmatch(r"NAXIS([0-9]+)", key)
        if match and naxis is not None and int(match.group(1)) > naxis:
            hdu.error(f"{key} is not allowed with NAXIS = {naxis}")
    pcount, gcount = hdu.int_value("PCOUNT"), hdu.int_value("GCOUNT")
    if primary:
        is_groups = (
            hdu.values.get("GROUPS", ("", ""))[1] == "T"
            and hdu.int_value("NAXIS1") == 0
        )
        for key in hdu.position:
            if key in ("PCOUNT", "GCOUNT"):
                if not is_groups:
                    hdu.error(f"{key} is not allowed in a primary array")
                elif hdu.values[key][0] != "integer":
                    hdu.error(f"{key} must be an integer")
                elif int(hdu.values[key][1]) < 0:
                    hdu.error(f"{key} = {hdu.values[key][1]} is negative")
                else:
                    _fixed_format(hdu, hdu.position[key], "integer")
            elif found := _PARAMETER_KEY.fullmatch(key):
                if not is_groups:
                    hdu.error(f"{key} is only allowed with random groups")
                elif not 1 <= int(found[1]) <= (pcount or 0):
                    hdu.error(
                        f"{key}: there is no such parameter, as PCOUNT = {pcount}"
                    )
    if not primary:
        if pcount is not None and pcount < 0:
            hdu.error(f"PCOUNT = {pcount} is negative")
        if kind in ("image", "table", "bintable") and gcount not in (None, 1):
            hdu.error(f"GCOUNT = {gcount} must be 1 in an {xtension} extension")
        if kind in ("image", "table") and pcount not in (None, 0):
            hdu.error(f"PCOUNT = {pcount} must be 0 in an {xtension} extension")
    if kind in ("table", "bintable"):
        if bitpix not in (None, 8):
            hdu.error(f"BITPIX = {bitpix} must be 8 in a table")
        if naxis not in (None, 2):
            hdu.error(f"NAXIS = {naxis} must be 2 in a table")
    return kind


def _check_placement(hdu: _Hdu, kind: str) -> None:
    present = set(hdu.position) | set(hdu.keys)
    if kind == "primary":
        if "XTENSION" in present:
            hdu.error("XTENSION is not allowed in the primary header")
        if "INHERIT" in present and hdu.int_value("NAXIS"):
            hdu.warn("INHERIT is for the extensions of a file without a primary image")
    else:
        for key in ("SIMPLE", "EXTEND", "BLOCKED"):
            if key in present:
                hdu.error(f"{key} is not allowed in an extension")
        for key in filter(_PARAMETER_KEY.fullmatch, hdu.position):
            hdu.error(f"{key} is only allowed with random groups")
    for key in ("BLOCKED", "EPOCH"):
        if key in present:
            hdu.warn(
                f"{key} is deprecated" + (" (use EQUINOX)" if key == "EPOCH" else "")
            )
    image = kind in ("primary", "image")
    if image:
        for key in sorted(present):
            if key in ("TFIELDS", "THEAP") or _COLUMN_KEY.match(key):
                hdu.error(f"{key} is not allowed in an image HDU")
        bitpix = hdu.int_value("BITPIX")
        if "BLANK" in present and bitpix is not None and bitpix < 0:
            hdu.error(
                f"BLANK is not allowed in a floating-point image (BITPIX = {bitpix})"
            )
    elif kind in ("table", "bintable"):
        # A compressed image has the cards of the image.
        compressed = hdu.values.get("ZIMAGE", ("", ""))[1] == "T"
        for key in _IMAGE_ONLY:
            if key in present and not compressed:
                hdu.error(f"{key} is not allowed in a table")
        if kind == "table":
            for key in sorted(present):
                if key == "THEAP" or key.startswith("TDIM") and _COLUMN_KEY.match(key):
                    hdu.error(f"{key} is not allowed in an ASCII table")
        else:
            for key in sorted(present):
                if key.startswith("TBCOL") and _COLUMN_KEY.match(key):
                    hdu.error(f"{key} is not allowed in a binary table")
            if "THEAP" in present and hdu.int_value("PCOUNT") == 0:
                hdu.error("THEAP is not allowed when PCOUNT = 0")
    if hdu.real_value("BSCALE") == 0.0:
        hdu.warn("BSCALE = 0")


def _check_types(hdu: _Hdu, kind: str) -> None:
    keys.check_kinds(hdu, kind)
    for key in ("TFORM", "TDISP", "TDIM"):
        for name in hdu.values:
            text = hdu.str_value(name) if name.startswith(key) else None
            # A blank value has no other space in front.
            if text is not None and text.strip(" ") and text[0] == " ":
                hdu.error(f"{name} value has leading spaces")


def _binary_width(hdu: _Hdu, n: int, tform: str) -> tuple[int, str, int] | None:
    """``(byte width, type code, repeat)`` of a binary-table TFORM."""
    match = _BINARY_TFORM.match(tform.strip())
    if match is None:
        hdu.error(f"TFORM{n} = '{tform}' is not a valid binary table format")
        return None
    repeat = int(match.group(1)) if match.group(1) else 1
    code = match.group(2)[0]
    # Only a character column takes text after the code: the 'rAw'
    # substring width (or a ':' convention such as 'rA:SSTRw').
    if match.group(3) and not (
        code == "A" and re.fullmatch(r"[0-9]+|:.*", match.group(3))
    ):
        hdu.error(f"TFORM{n} = '{tform}' is not a valid binary table format")
        return None
    if code == "X":
        return (repeat + 7) // 8, code, repeat
    if code == "A" and match.group(3):
        width = re.match(r"([0-9]+)", match.group(3))
        if width and int(width.group(1)) and repeat % int(width.group(1)):
            hdu.warn(
                f"TFORM{n} = '{tform}': repeat {repeat} is not a multiple of "
                f"the substring width {width.group(1)}"
            )
    return repeat * _BINARY_WIDTH[code], code, repeat


def _check_columns(hdu: _Hdu, kind: str) -> None:
    tfields = hdu.int_value("TFIELDS")
    if tfields is None:
        return
    if not 0 <= tfields <= 999:
        hdu.error(f"TFIELDS = {tfields} is outside 0-999")
        return
    for key in sorted(hdu.position):
        match = _COLUMN_KEY.match(key)
        if match and int(match.group(2)) > tfields:
            # The keywords for limits only inform, and fitsverify doesn't know them.
            report = hdu.warn if match.group(1)[2:] in ("MIN", "MAX") else hdu.error
            report(f"{key}: column index {match.group(2)} exceeds TFIELDS = {tfields}")
        elif match and int(match.group(2)) == 0:
            hdu.error(f"{key}: column index 0 is not allowed")
    naxis1 = hdu.int_value("NAXIS1")
    total = 0
    complete = True
    has_arrays = False
    seen: dict[str, int] = {}
    for n in range(1, tfields + 1):
        tform = hdu.str_value(f"TFORM{n}")
        ttype = hdu.str_value(f"TTYPE{n}")
        if ttype is None or not _TTYPE_CHARS.match(ttype.strip()):
            hdu.warn(
                f"TTYPE{n} is missing"
                if ttype is None
                else f"TTYPE{n} = '{ttype.strip()}' has characters other than "
                "letters, digits and underscores"
            )
        if ttype is not None and ttype.strip():
            other = seen.setdefault(ttype.strip().upper(), n)
            if other != n:
                hdu.warn(
                    f"columns {other} and {n} have the same name '{ttype.strip()}'"
                )
        if tform is None:
            hdu.error(f"mandatory keyword TFORM{n} is missing")
            complete = False
            continue
        if kind == "table":
            _check_ascii_column(hdu, n, tform, naxis1)
            continue
        parsed = _binary_width(hdu, n, tform)
        if parsed is None:
            complete = False
            continue
        width, code, repeat = parsed
        total += width
        has_arrays = has_arrays or code in "PQ"
        element = tform.strip().lstrip("0123456789")[code in "PQ"]
        null = hdu.int_value(f"TNULL{n}")
        if f"TNULL{n}" in hdu.position and element not in "BIJK":
            hdu.error(f"TNULL{n} is only allowed for a column of integers, not {tform}")
        elif null is not None and not _in_range(null, element):
            hdu.warn(f"TNULL{n} = {null} is no number that a {element} column can have")
        keys.check_display(hdu, n, element)
        for scale in (f"TSCAL{n}", f"TZERO{n}"):
            if scale in hdu.position and element in "ALX":
                hdu.error(f"{scale} is not allowed for a {element} column ({tform})")
        tdim = hdu.str_value(f"TDIM{n}")
        # A blank one says nothing, and does no harm.
        if tdim is not None and tdim.strip() and code not in "PQ":
            text = tdim.strip()
            if not _TDIM.match(text):
                hdu.error(f"TDIM{n} = '{tdim}' is not a valid dimension list")
            else:
                product = 1
                for part in text[1:-1].split(","):
                    product *= int(part)
                if product > repeat:
                    hdu.error(
                        f"TDIM{n} = '{text}' holds {product} elements, more than "
                        f"the {repeat} of TFORM{n} = '{tform}'"
                    )
    if kind == "bintable" and complete and naxis1 is not None and total != naxis1:
        hdu.error(
            f"sum of the TFORMn widths ({total} bytes) differs from NAXIS1 = {naxis1}"
        )
    if kind == "bintable" and hdu.int_value("PCOUNT") and complete and not has_arrays:
        hdu.warn("PCOUNT is not 0, but no column has arrays of variable length")
    for n in range(1, tfields + 1):
        if hdu.real_value(f"TSCAL{n}") == 0.0:
            hdu.warn(f"TSCAL{n} = 0")


def _in_range(null: int, code: str) -> bool:
    """Whether a column with this code can hold the number."""
    first, last = {"B": (0, 255), "I": (-(2**15), 2**15 - 1)}.get(
        code, (-(2**63), 2**63 - 1)
    )
    return first <= null <= last


def _check_ascii_column(hdu: _Hdu, n: int, tform: str, naxis1: int | None) -> None:
    match = _ASCII_TFORM.match(tform.strip())
    if match is None:
        hdu.error(f"TFORM{n} = '{tform}' is not a valid ASCII table format")
        return
    width = int(match.group(2) or match.group(4))
    tbcol = hdu.int_value(f"TBCOL{n}")
    if tbcol is None:
        hdu.error(f"mandatory keyword TBCOL{n} is missing")
        return
    if tbcol < 1 or (naxis1 is not None and tbcol + width - 1 > naxis1):
        hdu.error(
            f"TBCOL{n} = {tbcol} with TFORM{n} = '{tform}' does not fit in "
            f"NAXIS1 = {naxis1}"
        )
    for scale in (f"TSCAL{n}", f"TZERO{n}"):
        if scale in hdu.position and tform.strip().startswith("A"):
            hdu.error(f"{scale} is not allowed for a character column ({tform})")
    keys.check_display(hdu, n, tform.strip()[0])


def _check_fill(hdu: _Hdu, kind: str) -> None:
    raw = hdu.raw
    if raw.end_card[8:].strip(b" "):
        hdu.error("END card is not blank in columns 9-80")
    if raw.header_fill.strip(b" "):
        hdu.error("header fill bytes after the END card are not all blanks")
    blank = b" " if kind == "table" else b"\0"
    if raw.data_fill.strip(blank):
        what = "blanks" if kind == "table" else "zeros"
        hdu.error(f"data fill bytes after the data unit are not all {what}")
    if raw.fill_missing:
        hdu.error(
            f"the file ends {raw.fill_missing} bytes short of the 2880-byte "
            "padding of this HDU's data unit"
        )


def check_standard(path: str | os.PathLike[str]) -> list[Issue] | None:
    """fitsverify-style findings for the FITS file at ``path``.

    Returns ``None`` when the file is not plain, gzip or bzip2 FITS; raises
    :class:`FitsStructureError` when it is truncated (as
    :func:`walk_structure` does).
    """
    try:
        with open_fits_stream(path) as (stream, size):
            raws, trailing = _walk_raw(stream, size)
    except NotFitsBytes:
        return None
    issues: list[Issue] = []
    seen_names: dict[tuple[str, int, int], int] = {}
    for raw in raws:
        hdu = _Hdu(raw)
        kind = _check_mandatory(hdu)
        _check_placement(hdu, kind)
        _check_types(hdu, kind)
        keys.check_dates(hdu)
        keys.check_coordinates(hdu)
        if (
            raw is raws[0]
            and len(raws) > 1
            and hdu.values.get("EXTEND", "T")[1:] == ("F",)
        ):
            hdu.error("EXTEND = F, but there are extensions")
        if "CONTINUE" in hdu.keys and "LONGSTRN" not in hdu.keys:
            hdu.warn("there are long strings (CONTINUE), but no LONGSTRN")
        if kind in ("table", "bintable"):
            _check_columns(hdu, kind)
        _check_fill(hdu, kind)
        _check_duplicates(hdu)
        name = hdu.str_value("EXTNAME")
        if name is not None:
            ident = (
                name.strip().upper(),
                hdu.int_value("EXTVER") or 1,
                hdu.int_value("EXTLEVEL") or 1,
            )
            if ident in seen_names:
                hdu.warn(
                    f"HDUs {seen_names[ident]} and {hdu.index} have the same "
                    "EXTNAME, EXTVER and EXTLEVEL"
                )
            else:
                seen_names[ident] = hdu.index
        issues.extend(hdu.issues)
    if trailing and raws:
        issues.append(
            Issue(
                ERROR,
                raws[-1].index,
                f"{trailing} extraneous bytes after the last HDU",
            )
        )
    return issues


_MANDATORY = re.compile(
    r"^(SIMPLE|XTENSION|BITPIX|NAXIS[0-9]*|PCOUNT|GCOUNT|TFIELDS|END)$"
)


def _check_duplicates(hdu: _Hdu) -> None:
    seen: dict[str, int] = {}
    reported: set[str] = set()
    for number, key in enumerate(hdu.keys, start=1):
        if key in _COMMENTARY or key in ("CONTINUE", "HIERARCH"):
            continue
        if hdu.raw.cards[number - 1][8:10] != b"= ":
            continue
        if key in seen and key not in reported and not _MANDATORY.match(key):
            hdu.warn(f"keyword {key} is duplicated (cards {seen[key]} and {number})")
            reported.add(key)
        seen.setdefault(key, number)
