"""Shared FITS binary-table header parsing (TFORM, VLA, string, bit, unsigned)."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
import functools
import re
from typing import TYPE_CHECKING, Any, Callable, Optional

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


@dataclass(frozen=True)
class TableColumnMeta:
    """One binary-table column inferred from header cards."""

    index: int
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
    try:
        return int(header.get("TFIELDS", 0))
    except (TypeError, ValueError):
        return 0


def _kw_lookup(header: Mapping[str, Any]) -> Callable[[str], Any]:
    """Return a case-insensitive FITS keyword getter for ``header``.

    Exact-case ``dict.get`` first (the hot path).  A miss folds the mapping to
    uppercase once so case-variant keyword spellings still resolve: FITS
    keywords are case-insensitive, and dropping a lowercase ``TZERO``/``TNULL``
    silently changes dtype / null interpretation.
    """
    folded: dict[str, Any] | None = None

    def get(key: str) -> Any:
        val = header.get(key)
        if val is not None:
            return val
        nonlocal folded
        if folded is None:
            folded = {str(k).upper(): v for k, v in header.items()}
        return folded.get(key)

    return get


def _default_column_name(index: int) -> str:
    """Name every reader uses for a column with no (or an empty) ``TTYPE`` card.

    FITS permits a column without a ``TTYPE`` card.  The native readers
    (``cpp_src/table_reader_layout.cpp``) and the metadata API
    (``cpp_src/core/metadata_api.cpp``) synthesize ``COL<i>`` in that case, so
    the Python schema has to agree: naming the column ``""`` here made
    ``schema`` disagree with ``read``/``read_torch`` and left no way to address
    the column by name.
    """
    return f"COL{index}"


def _reader_column_name(raw: Any, index: int, seen: set[str]) -> str:
    """The name every reader gives column ``index`` whose ``TTYPE`` is ``raw``.

    ``COL<i>`` replaces a missing or empty ``TTYPE``, and also one that repeats
    an earlier column's name (exact match): readers key columns by name, so a
    second ``AA`` used to be dropped from ``read()`` while the header-only
    ``schema()`` listed it. ``seen`` carries the names of the earlier columns
    (updated here); the native readers apply the same rule.
    """
    name = "" if raw is None else str(raw)
    if not name or name in seen:
        name = _free_column_name(index, seen)
    seen.add(name)
    return name


def _free_column_name(index: int, seen: set[str]) -> str:
    """``COL<i>``, or ``COL<i>_<k>`` when an earlier column already has it.

    ``TTYPE1 = 'COL2'`` and no ``TTYPE2`` name the columns ``COL2`` and
    ``COL2_1``; reusing ``COL2`` made every reader return one of the two.
    """
    base = name = _default_column_name(index)
    k = 1
    while name in seen:
        name = f"{base}_{k}"
        k += 1
    return name


def table_column_names(header: Mapping[str, Any]) -> list[str]:
    """Reader column names in file order (``COL<i>`` fallbacks included)."""
    return [name for _idx, name, _tform, _tdim in _iter_tfields_indexed(header)]


def _iter_tfields_indexed(
    header: Mapping[str, Any],
) -> Iterator[tuple[int, str, str, str | None]]:
    """Yield (index, name, tform, tdim) using TFIELDS fast-path or card scan.

    A column without a usable ``TTYPE`` card is still yielded, with the same
    ``COL<i>`` fallback the readers use.  Dropping it shifted every later
    column's index, so ``schema`` addressed the wrong ``TFORM``/``TNULL`` cards.
    A repeated name gets the same fallback (see ``_reader_column_name``).
    """
    tfields = _tfields_count(header)
    seen: set[str] = set()
    if tfields > 0:
        get = _kw_lookup(header)
        for i in range(1, tfields + 1):
            si = str(i)
            name = get("TTYPE" + si)
            tform = get("TFORM" + si)
            tdim = get("TDIM" + si)
            # _reader_column_name, inlined: this loop runs per column on
            # every schema pass.
            label = "" if name is None else str(name)
            if not label or label in seen:
                label = _free_column_name(i, seen)
            seen.add(label)
            yield (
                i,
                label,
                str(tform) if tform is not None else "",
                (str(tdim) if tdim is not None else None),
            )
        return

    name_by_idx: dict[int, str] = {}
    tform_by_idx: dict[int, str] = {}
    tdim_by_idx: dict[int, str] = {}
    for key, value in header.items():
        if not isinstance(key, str):
            continue
        key_u = key.upper()
        if key_u.startswith("TTYPE"):
            suffix = key_u[5:]
            if suffix.isdigit():
                name_by_idx[int(suffix)] = str(value)
        elif key_u.startswith("TFORM"):
            suffix = key_u[5:]
            if suffix.isdigit():
                tform_by_idx[int(suffix)] = str(value)
        elif key_u.startswith("TDIM"):
            suffix = key_u[4:]
            if suffix.isdigit():
                tdim_by_idx[int(suffix)] = str(value)

    all_indices = (
        set(name_by_idx.keys()) | set(tform_by_idx.keys()) | set(tdim_by_idx.keys())
    )
    for idx in sorted(all_indices):
        yield (
            idx,
            _reader_column_name(name_by_idx.get(idx), idx, seen),
            tform_by_idx.get(idx, ""),
            tdim_by_idx.get(idx),
        )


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
        info = parse_tform(tform) if tform else parse_tform("")
        tnull = get(f"TNULL{idx}")
        tscal_raw = get(f"TSCAL{idx}")
        tzero_raw = get(f"TZERO{idx}")
        tscal = _scale_card(f"TSCAL{idx}", tscal_raw, 1.0)
        tzero = _scale_card(f"TZERO{idx}", tzero_raw, 0.0)
        yield TableColumnMeta(
            index=idx,
            name=name,
            tform=tform,
            tform_info=info,
            tdim=tdim,
            tnull=tnull,
            tscal=tscal,
            tzero=tzero,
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
        if tzero == 0.0 or abs(tscal - 1.0) > 1e-5:
            continue
        code = parse_tform(tform).code
        if code == "B" and tzero == -128.0:
            # Signed-byte convention: uint8 storage, TZERO = -128.
            out[name] = "int8"
        elif code == "I" and abs(tzero - 32768.0) < 1e-5:
            out[name] = "uint16"
        elif code == "J" and abs(tzero - 2147483648.0) < 1e-5:
            out[name] = "uint32"
        elif code == "K" and tzero == 9223372036854775808.0:
            out[name] = "uint64"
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


_UNSIGNED_TZERO = {"B": -128, "I": 32768, "J": 2147483648, "K": 2**63}
# Range of the integer actually stored for each TFORM code (B is unsigned).
_STORED_INT_RANGE = {
    "B": (0, 255),
    "I": (-(2**15), 2**15 - 1),
    "J": (-(2**31), 2**31 - 1),
    "K": (-(2**63), 2**63 - 1),
}

# Keywords indexed by table column (FITS 4.0 sec. 7.2-7.3, WCS paper III),
# optionally followed by a WCS alternate-version letter.
_COLUMN_CARD_RE = re.compile(
    r"^(TTYPE|TFORM|TUNIT|TNULL|TSCAL|TZERO|TDISP|TDIM|TBCOL|TLMIN|TLMAX|TDMIN"
    r"|TDMAX|TCTYP|TCUNI|TCRPX|TCRVL|TCDLT|TCROT|TCRDE|TCSYE|TCNAM|TRPOS)"
    r"(\d+)([A-Z]?)$"
)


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
    for card in cards:
        key, value, comment = card[0], card[1], card[2]
        match = _COLUMN_CARD_RE.match(str(key).upper())
        if match is None:
            out.append(card)
            continue
        stem, index, alt = match.groups()
        if stem in drop:
            continue
        target = new_index.get(old_names.get(int(index), ""))
        if target is None:
            continue
        out.append(type(card)(f"{stem}{target}{alt}", value, comment))
    return out


def decoded_tnull(
    tnull: Any,
    tform: Any,
    tscal: Any,
    tzero: Any,
    *,
    unsigned: bool | None = None,
) -> Any:
    """TNULL in the domain of the decoded column values.

    ``TNULLn`` is the raw stored integer, compared before ``TSCALn`` /
    ``TZEROn`` (FITS standard, CFITSIO). Unscaled columns decode to the stored
    value; unsigned-convention columns decode to ``raw + TZERO``; other scaled
    columns decode a TNULL cell to NaN, so the sentinel is NaN. A non-integer
    TNULL (ASCII-table null strings) is returned unchanged. A bit (``X``)
    column has no undefined value, so its TNULL is ignored (None).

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
    if code == "X":
        return None  # bit columns have no undefined value
    try:
        raw = int(str(tnull).strip())
    except (TypeError, ValueError):
        return tnull
    scal = float(tscal) if tscal not in (None, "") else 1.0
    zero = float(tzero) if tzero not in (None, "") else 0.0
    if scal == 1.0 and zero == 0.0:
        return raw
    offset = _UNSIGNED_TZERO.get(code)
    if unsigned is None:
        unsigned = scal == 1.0 and offset is not None and zero == float(offset)
    if unsigned and offset is not None:
        lo, hi = _STORED_INT_RANGE[code]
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
    for col in iter_table_columns(header_map):
        if col.tnull is not None:
            out[col.name] = decoded_tnull(
                col.tnull,
                col.tform,
                col.tscal,
                col.tzero,
                unsigned=col.name in unsigned,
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
