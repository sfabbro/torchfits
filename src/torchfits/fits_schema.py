"""Shared FITS binary-table header parsing (TFORM, VLA, string, bit, unsigned)."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
import functools
import itertools
import re
from typing import TYPE_CHECKING, Any, Callable, NamedTuple, Optional

from ._hdu.card import written_key_name
from ._int_codes import CODE_RANGE, CONVENTION_OFFSET, convention_dtype_of

if TYPE_CHECKING:
    import torch

_TFORM_RE = re.compile(r"^\s*(\d+)?\s*([A-Za-z])")
_TFORM_VLA_RE = re.compile(r"^\s*(\d+)?\s*([PQ])\s*([A-Za-z])")
# ASCII-table string fields use the code-first "Aw" form (e.g. TFORM='A6').
_TFORM_AW_RE = re.compile(r"^[A-Za-z]\s*(\d+)")


@dataclass(frozen=True)
class TformInfo:
    """Parsed FITS TFORM descriptor."""

    tform: str
    repeat: int
    vla: bool
    code: str | None
    vla_descriptor: str | None = None

    @property
    def is_string(self) -> bool:
        return self.code == "A"

    @property
    def is_bit(self) -> bool:
        return self.code == "X"


class TableColumnMeta(NamedTuple):
    """One binary-table column inferred from header cards."""

    index: int  # type: ignore[assignment]  # hides tuple.index
    name: str
    tform: str
    tform_info: TformInfo
    tdim: str | None = None
    tnull: Any = None
    tscal: float | None = None
    tzero: float | None = None


def parse_tform(tform: str) -> TformInfo:
    """Parse a FITS TFORM string into structured metadata."""
    return _parse_tform_text(str(tform))


# Every schema pass (unsigned, complex, null and decode maps; several per
# read) parses every column's TFORM, and a wide catalog repeats a handful of
# distinct TFORM strings hundreds of times. TformInfo is immutable, so the
# parse is shared.
@functools.lru_cache(maxsize=4096)
def _parse_tform_text(raw: str) -> TformInfo:
    text = raw.strip().upper()
    if not text:
        return TformInfo(tform="", repeat=1, vla=False, code=None)

    m = _TFORM_VLA_RE.match(text)
    if m:
        repeat = int(m.group(1)) if m.group(1) else 1
        descriptor = m.group(2).upper()
        code = m.group(3).upper()
        return TformInfo(
            tform=text,
            repeat=repeat,
            vla=True,
            code=code,
            vla_descriptor=descriptor,
        )

    m = _TFORM_RE.match(text)
    if m:
        repeat = int(m.group(1)) if m.group(1) else 1
        code = m.group(2).upper()
        if repeat == 1 and code == "A":
            aw = _TFORM_AW_RE.match(text)
            if aw:
                repeat = int(aw.group(1))
        return TformInfo(tform=text, repeat=repeat, vla=False, code=code)

    return TformInfo(tform=text, repeat=1, vla=False, code=None)


def tform_code_and_repeat(tform: Any) -> tuple[str, int] | None:
    """Return (code, repeat) for a non-VLA TFORM, or None if unparseable or VLA."""
    if not isinstance(tform, str):
        return None
    info = parse_tform(tform)
    if info.vla or info.code is None:
        return None
    return info.code, info.repeat


def tform_is_bit(tform: Any) -> bool:
    parsed = tform_code_and_repeat(tform)
    return parsed is not None and parsed[0] == "X"


def _tfields_count(header: Mapping[str, Any]) -> int:
    # In any spelling the writers write as TFIELDS: a "tfields" card read as
    # absent sent a hand-built header to the card scan, which counted the
    # TTYPEn cards past TFIELDS that the plain spelling leaves out.
    try:
        count = int(header.get("TFIELDS") or _kw_lookup(header)("TFIELDS") or 0)
    except (TypeError, ValueError):
        return 0
    # FITS allows at most 999 columns: a larger TFIELDS, in a hand-built or
    # damaged header, was looped over to its value (10**6 took seconds).
    return min(count, 999)


def _kw_lookup(header: Mapping[str, Any]) -> Callable[[str], Any]:
    """Return a FITS keyword getter for ``header`` that finds a keyword in
    any spelling the writers write as it.

    That is ``header.get`` when every key is spelled as the writers write it,
    as in a header read from a file.  Otherwise an exact lookup, and then one
    in the mapping folded to the names the writers write
    (:func:`written_key_name`), so a lowercase, padded or ``HIERARCH``
    spelling still resolves: dropping a lowercase ``TZERO``/``TNULL`` silently
    changes dtype / null interpretation, and a padded ``TTYPE1`` (folded to
    upper case only) was not found, so ``TableHDU.to_fits`` dropped the cards
    of the column it names.
    """
    if _spelled_as_written(header):
        return header.get
    folded = {written_key_name(k): v for k, v in header.items()}

    def get(key: str) -> Any:
        val = header.get(key)
        return folded.get(key) if val is None else val

    return get


def _spelled_as_written(keys: Any) -> bool:
    """True when every key is already the keyword the writers write it as:
    no lowercase letter, no blank around it and no leading ``HIERARCH``.

    One pass over the joined keys. A call of :func:`written_key_name` per key
    (its cache holds 4096 names) recomputed every name of a wider header on
    each pass, as a table read's lookups of the TDIMn or TNULLn it lacks.
    """
    try:
        text = "\n".join(keys)
    except TypeError:  # a key that is not a string
        return False
    return not (
        text != text.upper()
        or text[:1] == " "
        or text[-1:] == " "
        or "\n " in text
        or " \n" in text
        or text.startswith("HIERARCH ")
        or "\nHIERARCH " in text
    )


def _same_name(key: Any) -> str:
    return str(key)


def reader_column_names(ttypes: Mapping[int, Any]) -> dict[int, str]:
    """The name that every reader gives each column, by its number.

    *ttypes* has the ``TTYPEn`` of each column in order, None for one without that
    card. A name in the file is that of the first column that has it, because
    readers key columns by name. Any other column is ``COL<n>``, or ``COL<n>_1``,
    ``COL<n>_2`` and so on if one is called that already. _native applies the same rule.
    """
    names = {
        number: "" if name is None else str(name) for number, name in ttypes.items()
    }
    taken = set(names.values())
    if len(taken) == len(names) and "" not in taken:
        return names
    seen: set[str] = set()
    for number, name in names.items():
        if not name or name in seen:
            made = f"COL{number}"
            more = (f"{made}_{k}" for k in itertools.count(1))
            free = (made for made in itertools.chain([made], more) if made not in taken)
            names[number] = next(free)
            taken.add(names[number])
        seen.add(name)
    return names


def table_column_names(header: Mapping[str, Any]) -> list[str]:
    """Reader column names in file order (``COL<i>`` fallbacks included)."""
    return [name for _idx, name, _tform, _tdim in _iter_tfields_indexed(header)]


_CARD_SCAN_RE = re.compile(r"(TTYPE|TFORM|TDIM)([0-9]{1,3})\Z")


def _iter_tfields_indexed(
    header: Mapping[str, Any],
) -> Iterator[tuple[int, str, str, str | None]]:
    """Yield (index, name, tform, tdim) using TFIELDS fast-path or card scan.

    A column without a usable ``TTYPE`` card is still yielded, with the name
    that the readers give it (see ``reader_column_names``). Dropping it shifted
    every later column's index, so ``schema`` addressed the wrong
    ``TFORM``/``TNULL`` cards.
    """
    tfields = _tfields_count(header)
    if tfields > 0:
        get = _kw_lookup(header)
        names = reader_column_names(
            {i: get(f"TTYPE{i}") for i in range(1, tfields + 1)}
        )
        for i, name in names.items():
            tform = get(f"TFORM{i}")
            tdim = get(f"TDIM{i}")
            yield (
                i,
                name,
                str(tform) if tform is not None else "",
                (str(tdim) if tdim is not None else None),
            )
        return

    name_by_idx: dict[int, str] = {}
    tform_by_idx: dict[int, str] = {}
    tdim_by_idx: dict[int, str] = {}
    by_stem = {"TTYPE": name_by_idx, "TFORM": tform_by_idx, "TDIM": tdim_by_idx}
    keys = [key for key in header if isinstance(key, str)]
    name_of = _same_name if _spelled_as_written(keys) else written_key_name
    for key, value in header.items():
        if not isinstance(key, str):
            continue
        # As written: " TDIM2" and "HIERARCH TTYPE2" are those cards, and
        # "TDIM\u0662" (a non-ASCII digit) none, as the writers have it.
        match = _CARD_SCAN_RE.match(name_of(key))
        if match is not None:
            by_stem[match.group(1)][int(match.group(2))] = str(value)

    all_indices = sorted({*name_by_idx, *tform_by_idx, *tdim_by_idx})
    names = reader_column_names({idx: name_by_idx.get(idx) for idx in all_indices})
    for idx, name in names.items():
        yield idx, name, tform_by_idx.get(idx, ""), tdim_by_idx.get(idx)


def _scale_card(key: str, raw: Any, default: float) -> float:
    """A TSCALn/TZEROn card as a float; a non-numeric card names itself."""
    if raw is None:
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{key} = {raw!r} is not a number") from None


def iter_table_columns(
    header: Mapping[str, Any],
    *,
    selected: set[str] | None = None,
) -> Iterator[TableColumnMeta]:
    """Walk table columns from a FITS header mapping."""
    get = _kw_lookup(header)
    for idx, name, tform, tdim in _iter_tfields_indexed(header):
        if selected is not None and name not in selected:
            continue
        scale, zero = f"TSCAL{idx}", f"TZERO{idx}"
        yield TableColumnMeta(
            index=idx,
            name=name,
            tform=tform,
            tform_info=parse_tform(tform),
            tdim=tdim,
            tnull=get(f"TNULL{idx}"),
            tscal=_scale_card(scale, get(scale), 1.0),
            tzero=_scale_card(zero, get(zero), 0.0),
        )


def table_columns(
    header: Mapping[str, Any],
    *,
    selected: set[str] | None = None,
) -> list[TableColumnMeta]:
    return list(iter_table_columns(header, selected=selected))


def _tform_might_be_vla(raw: Any) -> bool:
    raw_str = str(raw)
    return any(ch in raw_str for ch in "PpQq")


def table_has_vla(header: Mapping[str, Any]) -> bool:
    """True if any column uses FITS P/Q variable-length array heap storage."""
    for _idx, _name, tform, _tdim in _iter_tfields_indexed(header):
        if not tform or not _tform_might_be_vla(tform):
            continue
        if parse_tform(tform).vla:
            return True
    return False


def column_is_vla(header: Mapping[str, Any], col_name: str) -> bool:
    want = str(col_name)
    for _idx, name, tform, _tdim in _iter_tfields_indexed(header):
        if name != want:
            continue
        if not tform or not _tform_might_be_vla(tform):
            return False
        return parse_tform(tform).vla
    return False


def selected_includes_vla(
    header: Mapping[str, Any],
    columns: Optional[list[str]],
) -> bool:
    """True when the read projection would include at least one VLA column."""
    if columns is None:
        return table_has_vla(header)
    want = set(columns)
    for _idx, name, tform, _tdim in _iter_tfields_indexed(header):
        if name not in want:
            continue
        if tform and _tform_might_be_vla(tform) and parse_tform(tform).vla:
            return True
    return False


def string_column_names(
    header: Mapping[str, Any],
    *,
    selected: set[str] | None = None,
) -> list[str]:
    """Return column names whose TFORM code is character ('A')."""
    out: list[str] = []
    for col in iter_table_columns(header, selected=selected):
        if col.tform_info.is_string:
            out.append(col.name)
    return sorted(set(out))


def bit_column_names(header: Mapping[str, Any]) -> set[str]:
    """Return column names encoded as FITS bit arrays (TFORM ... X)."""
    out: set[str] = set()
    for col in iter_table_columns(header):
        if col.tform_info.is_bit:
            out.add(col.name)
    return out


def unsigned_column_dtype_names_from_header(
    header: Mapping[str, Any],
) -> dict[str, str]:
    """Map standard unsigned FITS conventions to dtype names without torch.

    The conventions belong to binary-table integer columns: an ASCII table's
    ``Iw`` field is a decimal number, and ``TZERO = 32768`` on it is a plain
    offset (its values read as float64, like any other scaled field).
    """
    out: dict[str, str] = {}
    # Runs on every table read over every column, so it reads only the cards
    # it needs (no TableColumnMeta, no TNULL) -- but still validates TSCAL /
    # TZERO exactly like iter_table_columns.
    get = _kw_lookup(header)
    if str(get("XTENSION") or "").strip().upper() == "TABLE":
        return out
    for idx, name, tform, _tdim in _iter_tfields_indexed(header):
        tscal = _scale_card(f"TSCAL{idx}", get(f"TSCAL{idx}"), 1.0)
        tzero = _scale_card(f"TZERO{idx}", get(f"TZERO{idx}"), 0.0)
        if tzero == 0.0 or tscal != 1.0:  # exact, as the native reader's
            continue
        dtype = convention_dtype_of(parse_tform(tform).code, tzero)
        if dtype is not None:
            out[name] = dtype
    return out


def unsigned_column_dtypes_from_header(
    header: Mapping[str, Any],
) -> dict[str, torch.dtype]:
    """Map standard unsigned FITS table conventions to explicit torch dtypes.

    Header parsing is shared with the torch-free Arrow path. Only this tensor
    destination converts the stable names to runtime ``torch.dtype`` objects.
    """
    import torch

    names = unsigned_column_dtype_names_from_header(header)
    return {name: getattr(torch, dtype_name) for name, dtype_name in names.items()}


def column_tnull_map(header_map: Mapping[str, Any]) -> dict[str, Any]:
    """Map column name -> TNULL value from a flat header dict."""
    out: dict[str, Any] = {}
    get = _kw_lookup(header_map)
    for idx, name, _, _ in _iter_tfields_indexed(header_map):
        tnull = get(f"TNULL{idx}")
        if tnull is not None:
            out[name] = tnull
    return out


def stored_null_map(header_map: Mapping[str, Any]) -> dict[str, Any]:
    """Map column name -> the value a null of the column is stored as in
    ``read_torch``'s tensors.

    In a binary table that is the ``TNULLn`` card as written (a stored code,
    compared before ``TSCALn`` / ``TZEROn``): :func:`column_tnull_map`. In an
    ASCII table ``TNULLn`` is the text of the null fields ('NULL'), and the
    stored value is what a null field of an unscaled ``Iw`` column reads as
    (:func:`ascii_null_field_value`); a floating-point or scaled field's null
    is NaN already, and a character field has no stored null.
    """
    get = _kw_lookup(header_map)
    if str(get("XTENSION") or "").strip().upper() != "TABLE":
        return column_tnull_map(header_map)
    out: dict[str, Any] = {}
    for idx, name, tform, _ in _iter_tfields_indexed(header_map):
        tnull = get(f"TNULL{idx}")
        if tnull is None:
            continue
        if get(f"TSCAL{idx}") not in (None, 1, 1.0) or get(f"TZERO{idx}") not in (
            None,
            0,
            0.0,
        ):
            continue  # a scaled field's null reads as NaN
        value = ascii_null_field_value(tform, tnull)
        if isinstance(value, int) and not isinstance(value, bool):
            out[name] = value
    return out


# Keywords indexed by table column (FITS 4.0 sec. 7.2-7.3 and table 22, and the
# description, UCD and utype of a column that VizieR and STILTS write), optionally
# followed by a WCS alternate-version letter. Such a keyword has
# at most 8 characters and a column index of 1 to 3 ASCII digits (TFIELDS
# <= 999): a longer name is written as a HIERARCH card of its own, and \d
# also matches a non-ASCII digit, which the writers refuse ("TNULL\u0663").
# \Z, not $: "$" also matches before a trailing newline, so "TUNIT9\n" was
# taken for column 9's card and dropped, where the writers refuse the key.
_COLUMN_CARD_RE = re.compile(
    r"""(?x) ^(?=.{1,8}\Z) (?:
    (TTYPE|TFORM|TUNIT|TNULL|TSCAL|TZERO|TDISP|TDIM|TBCOL|TLMIN|TLMAX|TDMIN|TDMAX
      |TCTYP|TCUNI|TCRPX|TCRVL|TCDLT|TCROT|TCRDE|TCSYE|TCNAM|TCRD|TCSY|TCNA|TWCS
      |TRPOS|TRDIR|TCOMM|TUCD|TUTYP
      # axis 1 of the images in column 5 (1CTYP5), and its axes 1 and 2 (12PC5)
      |[1-9][0-9]?(?:CTYP|CUNI|CRPX|CRVL|CDLT|CROT|CNA|CRD|CSY)|[1-9][1-9](?:PC|CD)
    ) ([0-9]{1,3}) ([A-Z]?)
    # Short ones, which need the letter.
    |(T(?:CTY|CUN|CRP|CRV|CDE)|[1-9][0-9]?(?:CTY|CUN|CRP|CRV|CDE)
    ) ([0-9]{1,3}) ([A-Z])
    # Parameter 1 of the projection of column 5: TPV5_1, 2PV5_1.
    |((?:T|[1-9][0-9]?)(?:PV|V|PS|S)) ([0-9]{1,3}) (_[0-9]{1,2}[A-Z]?)
    # Columns 5 and 6 are the axes of a plane: TPC5_6, TCD5_6.
    |(TPC?|TCD?) ([0-9]{1,3}) (_[0-9]{1,3}[A-Z]?)
    )\Z"""
)
_PAIR_STEMS = frozenset(("TP", "TPC", "TC", "TCD"))
# The other names of table 22, for column numbers that leave no room for these: behind
# the T or the number of an axis, and whole ones.
_SHORTER_ENDS = {
    **{"CTYP": "CTY", "CUNI": "CUN", "CRPX": "CRP", "CRVL": "CRV", "CDLT": "CDE"},
    **{"PV": "V", "PS": "S"},
}
_SHORTER_STEMS = {
    **{
        f"{axis}{end}": f"{axis}{short}"
        for axis in ("T", *map(str, range(1, 100)))
        for end, short in _SHORTER_ENDS.items()
    },
    **{"TPC": "TP", "TCD": "TC", "TCNAM": "TCNA", "TCRDE": "TCRD", "TCSYE": "TCSY"},
}
# The frame, the times and the place of the observer. These names of table 22 begin
# with neither a T nor the number of an axis, so other programs may have cards of the
# same name for something else. They are about a column if this has axes of its own.
_FRAME_CARD_RE = re.compile(
    r"(?=.{1,8}\Z)(LONP|LATP|WCAX|WCSN|RADE|EQUI|SPEC|SSYS|SOBS|SSRC|VSYS|ZSOU|VANG"
    r"|RFRQ|RWAV|MJDOB|MJDA|DAVG|DOBS|OBSG[XYZ])([0-9]{1,3})([A-Z]?)\Z"
)
_AXIS_STEM_RE = re.compile(r"(?:T|[1-9][0-9]?)(?:CTYP?|CRVL?|CRPX?)\Z")


class ColumnCard(NamedTuple):
    """The name of a card that is about a column, in its parts."""

    stem: str
    column: int
    #: A letter, or ``_`` and the number of a parameter, or of the second column.
    rest: str

    @property
    def columns(self) -> tuple[int, ...]:
        """This column, and the one behind the ``_`` of ``TPCn_k`` and ``TCDn_k``."""
        if self.stem not in _PAIR_STEMS:
            return (self.column,)
        return (self.column, int(self.rest.strip("_ABCDEFGHIJKLMNOPQRSTUVWXYZ")))

    def for_columns(self, columns: Sequence[int]) -> str:
        """The name of this card if its columns had these numbers."""
        column, rest = columns[0], self.rest
        if self.stem in _PAIR_STEMS:
            letter = rest[-1] if rest[-1].isalpha() else ""
            rest = f"_{columns[1]}{letter}"
        name = f"{self.stem}{column}{rest}"
        if len(name) > 8 and self.stem in _SHORTER_STEMS:
            name = f"{_SHORTER_STEMS[self.stem]}{column}{rest}"
        return name


def columns_with_axes(keys: Iterable[Any]) -> frozenset[int]:
    """The columns that have cards about their axes, among cards with these keys."""
    keys = list(map(str, keys))
    text = "\n".join(keys).upper()
    if not ("CTY" in text or "CRV" in text or "CRP" in text):
        return frozenset()
    cards = (column_card(written_key_name(key)) for key in keys)
    abouts = [about for about in cards if about is not None]
    return frozenset(it.column for it in abouts if _AXIS_STEM_RE.match(it.stem))


@functools.lru_cache(maxsize=4096)
def column_card(
    name: str, with_axes: frozenset[int] = frozenset()
) -> ColumnCard | None:
    """The parts of the name of a card, as the writers write it, if it is about a
    column, so that it goes with this column. *with_axes* has the
    :func:`columns_with_axes` of the table."""
    match = _COLUMN_CARD_RE.match(name)
    if match is None:
        frame = _FRAME_CARD_RE.match(name) if with_axes else None
        if frame is not None and int(frame[2]) in with_axes:
            return ColumnCard(frame[1], int(frame[2]), frame[3])
        return None
    stem, column, rest = (part for part in match.groups() if part is not None)
    return ColumnCard(stem, int(column), rest)


def remap_table_column_cards(
    cards: Any,
    old_names: Mapping[int, str],
    new_names: list[str],
    *,
    drop: frozenset[str] = frozenset(),
) -> list[Any]:
    """Renumber column-indexed cards by column name.

    ``old_names`` maps the source header's column index to its name and
    ``new_names`` lists the output columns in order. A card for a column that
    is not kept, or whose keyword stem is in ``drop``, is left out; any other
    card (HISTORY/COMMENT included) passes through unchanged. Cards are
    ``(key, value, comment)`` records and keep their type.
    """
    new_index = {name: idx for idx, name in enumerate(new_names, start=1)}
    out: list[Any] = []
    keys = [str(card[0]) for card in cards]
    name_of = _same_name if _spelled_as_written(keys) else written_key_name
    with_axes = columns_with_axes(keys)
    for card in cards:
        key, value, comment = card[0], card[1], card[2]
        # Matched by the keyword the writers write: a padded or HIERARCH
        # spelling is that column's card too, and a key that is not printable
        # ASCII is none ("tunıt1".upper() is "TUNIT1"); the writers refuse it.
        about = column_card(name_of(key), with_axes)
        if about is None:
            out.append(card)
            continue
        if about.stem in drop:
            continue
        targets = [
            place
            for column in about.columns
            if (place := new_index.get(old_names.get(column, ""))) is not None
        ]
        if len(targets) == len(about.columns):
            out.append(type(card)(about.for_columns(targets), value, comment))
    return out


# An ASCII table's TNULLn that is an integer: blanks, a sign and decimal
# digits, as the native reader parses it.
_ASCII_INTEGER_TNULL_RE = re.compile(r" *[+-]?[0-9]+ *", re.ASCII)

# The range of the integer dtype an ASCII ``Iw`` field reads as: CFITSIO's
# TSHORT up to ``I4``, TLONG up to ``I9``, and int64 from ``I10``.
_ASCII_FIELD_RANGE = (
    (4, -(2**15), 2**15 - 1),
    (9, -(2**31), 2**31 - 1),
    (None, -(2**63), 2**63 - 1),
)


def ascii_null_field_value(tform: Any, tnull: Any) -> Any:
    """What a null field of an ASCII-table column reads as, before scaling.

    The native reader's rule: in an integer
    (``Iw``) field whose ``TNULLn`` is an integer of the field's dtype, the
    fields holding that integer are null and keep it. Under any other
    ``TNULLn`` ('NULL', '*', '', a number in an ``F``, ``E`` or ``D`` field, an
    integer past the dtype) the fields whose text is the ``TNULLn``'s, blanks
    aside, are null: NaN in a floating-point column, the dtype's smallest value
    in an integer one (a value too long for any field narrower than 20
    characters). Any other column (``Aw``) gets *tnull* back.
    """
    text = str(tform or "").strip().upper()
    code, width = text[:1], text[1:].split(".")[0]
    if code in ("F", "E", "D"):
        return float("nan")
    if code != "I" or not width.isdigit():
        return tnull
    lo, hi = ascii_field_range(int(width))
    if _ASCII_INTEGER_TNULL_RE.fullmatch(str(tnull)) is not None:
        value = int(str(tnull))
        if lo <= value <= hi:
            return value
    return lo


def ascii_field_range(width: int) -> tuple[int, int]:
    """``(min, max)`` of the integer dtype an ASCII-table ``Iw`` field of
    *width* characters reads as (``_ASCII_FIELD_RANGE``)."""
    for widest, lo, hi in _ASCII_FIELD_RANGE:
        if widest is None or width <= widest:
            return lo, hi
    raise AssertionError("unreachable: the last range has no width limit")


# Binary-table TFORM codes of columns with no TNULL (FITS 4.0, 7.3.2: only
# integer columns have one).
NON_INTEGER_TFORM_CODES = frozenset("EDCMLAX")


def decoded_tnull(
    tnull: Any,
    tform: Any,
    tscal: Any,
    tzero: Any,
    *,
    unsigned: bool | None = None,
    ascii_table: bool = False,
) -> Any:
    """TNULL in the domain of the decoded column values.

    ``TNULLn`` is the raw stored integer, compared before ``TSCALn`` /
    ``TZEROn`` (FITS standard, CFITSIO). Unscaled columns decode to the stored
    value; unsigned-convention columns decode to ``raw + TZERO``; other scaled
    columns decode a TNULL cell to NaN, so the sentinel is NaN. A non-integer
    TNULL (ASCII-table null strings) is returned unchanged, unless
    *ascii_table*: then it is the value the column's null fields read as
    (:func:`ascii_null_field_value`; NaN in a scaled column). In a binary
    table only an integer column (``B``/``I``/``J``/``K``, fixed or
    variable-length) has a TNULL: a floating-point or complex column's null
    is NaN, a logical column's its null byte, and a string or bit (``X``)
    column has none, so their TNULL is ignored (None), as CFITSIO and
    astropy ignore it.

    *unsigned* says whether the column follows an unsigned convention; None
    works it out from TFORM and TZERO, which is right for a binary table only
    (an ASCII ``I10`` field with ``TZERO = 32768`` is a scaled field).

    torchfits 1.3.1 wrote an unsigned-convention TNULL as the decoded value
    (``TNULL1 = 65535`` on ``I`` / ``TZERO = 32768``). Such a TNULL lies
    outside the stored integer range, so as a raw value it could never match a
    cell; when it lies inside the decoded range it is read as that legacy
    decoded value instead.
    """
    if tnull is None:
        return None
    code = parse_tform(str(tform or "")).code or ""
    if code == "X" or (not ascii_table and code in NON_INTEGER_TFORM_CODES):
        return None  # no integer null: the TNULL is not the column's
    scal = float(tscal) if tscal not in (None, "") else 1.0
    zero = float(tzero) if tzero not in (None, "") else 0.0
    if ascii_table:
        # What the native reader gives a null field of this column. A null
        # field of a scaled column is NaN, whatever its stored value.
        if scal != 1.0 or zero != 0.0:
            return float("nan")
        return ascii_null_field_value(tform, tnull)
    try:
        raw = int(str(tnull).strip())
    except (TypeError, ValueError):
        return tnull
    if scal == 1.0 and zero == 0.0:
        return raw
    offset = CONVENTION_OFFSET.get(code)
    if unsigned is None:
        unsigned = scal == 1.0 and offset is not None and zero == float(offset)
    if unsigned and offset is not None:
        lo, hi = CODE_RANGE[code]
        if not lo <= raw <= hi and lo <= raw - offset <= hi:
            return raw  # legacy (1.3.1) TNULL written in the decoded domain
        return raw + offset
    return float("nan")


def column_null_sentinel_map(header_map: Mapping[str, Any]) -> dict[str, Any]:
    """Map column name -> TNULL as it appears in decoded values.

    See :func:`decoded_tnull`; :func:`column_tnull_map` keeps the raw cards.
    """
    out: dict[str, Any] = {}
    unsigned = unsigned_column_dtype_names_from_header(header_map)
    ascii_table = str(header_map.get("XTENSION", "")).strip().upper() == "TABLE"
    for col in iter_table_columns(header_map):
        if col.tnull is not None:
            out[col.name] = decoded_tnull(
                col.tnull,
                col.tform,
                col.tscal,
                col.tzero,
                unsigned=col.name in unsigned,
                ascii_table=ascii_table,
            )
    return out


def complex_column_names(header: Mapping[str, Any]) -> set[str]:
    """Names of columns with FITS complex TFORM codes (``C`` / ``M``).

    Arrow has no complex scalar type, so the Arrow table APIs cannot serve
    these columns; callers use this to raise a clear error instead of a
    cryptic conversion failure.
    """
    out: set[str] = set()
    for _idx, name, tform, _tdim in _iter_tfields_indexed(header):
        if tform and parse_tform(tform).code in ("C", "M"):
            out.add(name)
    return out


def build_table_schema_dict(
    header: Mapping[str, Any],
    *,
    selected_columns: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Return schema summary used by TableHDU and TableHDURef."""
    if not header:
        return {"columns": [], "string_columns": [], "vla_columns": []}

    selected = set(selected_columns) if selected_columns is not None else None
    columns: list[dict[str, Any]] = []
    string_cols: list[str] = []
    vla_cols: list[str] = []

    for col in iter_table_columns(header, selected=selected):
        info = col.tform_info
        if info.is_string:
            string_cols.append(col.name)
        if info.vla:
            vla_cols.append(col.name)
        entry: dict[str, Any] = {
            "name": col.name,
            "tform": info.tform,
            "repeat": info.repeat,
            "code": info.code,
            "string": info.is_string,
            "vla": info.vla,
            "tdim": col.tdim,
        }
        if info.vla and info.vla_descriptor is not None:
            entry["vla_descriptor"] = info.vla_descriptor
        columns.append(entry)

    return {
        "columns": columns,
        "string_columns": string_cols,
        "vla_columns": vla_cols,
    }
