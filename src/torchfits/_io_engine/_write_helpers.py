"""Write-path normalization helpers for FITS I/O."""

from __future__ import annotations

import contextlib
import functools
import logging
import math
import numbers
import re
import sys
from typing import (
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    Optional,
    TYPE_CHECKING,
    cast,
)

from .._int_codes import (
    ASCII_INT_EXACT,
    CODE_DTYPE,
    CODE_RANGE,
    INT64_MAX,
    INT64_MIN,
    OFFSET_CONVENTION,
    UINT64_MAX,
    ascii_integer_storage,
    dtype_convention,
    exact_integer_dtype,
    exact_integers,
    integer_range_error,
    leaves,
    shifted_range,
)
from .._native_arrays import LazyModule, dtype_name, is_floating, is_tensor, numel
from .._warn import warn_caller

if TYPE_CHECKING:
    import torch
    from torch import Tensor
else:
    # Torch-free at import: rewriting file-backed images moves numpy arrays
    # (``_native_arrays``); torch loads only for tensor payloads.
    torch = LazyModule("torch")

from ..fits_schema import (
    _ASCII_INTEGER_TNULL_RE,
    ColumnCard,
    column_card,
    columns_with_axes,
    _tfields_count,
    ascii_field_range,
    parse_tform,
    reader_column_names,
)
from ..hdu import Header
from .._hdu.card import _COMMENTARY_KEYS as _COMMENTARY_HEADER_KEYS
from .._hdu.card import (
    Card,
    named_written_cards,
    written_cards,
    written_key_name,
    written_keys,
    written_values,
)
from .caches import invalidate_path_caches
from .._errors import QuantizeError as QuantizeError
from ._caller_offset import (
    caller_offset_storage,
    caller_zero,
    check_zero_is_exact,
    convention_cells,
    scaled_storage,
)
from ._blank_code import blank_as_stored_code
from ._ragged import expand, is_ragged, joined_arrow
from .._errors import TorchFitsError, _ColumnKindError
from .quantize import (
    parse_image_quantize_spec,
    parse_table_quantize_spec,
    quantize_int16_robust,
)
from .._numpy import (
    array_tensor,
    arrow_array,
    arrow_dtype,
    has_numpy,
    in_one_piece,
    list_array,
    np,
    tensor_array,
)


_log = logging.getLogger(__name__)


class UInt64WriteError(ValueError, TorchFitsError):
    """Kept for compatibility; uint64 is now written with the FITS 4.0
    BZERO/TZERO = 2**63 convention and this is no longer raised."""


# The two-line COMMENT block CFITSIO stamps on every primary HDU it creates.
_CFITSIO_STANDARD_COMMENTS = frozenset(
    {
        "FITS (Flexible Image Transport System) format is defined in 'Astronomy",
        "and Astrophysics', volume 376, page 359; bibcode: 2001A&A...376..359H",
    }
)

# CHECKSUM/DATASUM describe one payload byte-for-byte; replaying a copy from a
# source header makes a freshly written file fail verification. Fresh keywords
# are stamped by write(..., checksum=True) / restamp after rewrites.
_STALE_CHECKSUM_KEYS = frozenset({"CHECKSUM", "DATASUM"})

# Table cards the writer derives from the payload (column names/formats and
# TSCAL/TZERO rescale). A stale copy in a user header -- typically one read
# from a different table -- must never override the derived cards: a wrong
# TFORM relabels the stored bytes, a wrong NAXIS2 forges rows and a wrong
# TBCOL (an ASCII table's field start) reads each field from the wrong bytes.
# TUNIT/TDIM/TNULL are annotations and are kept, except a TDIM over a column
# the writer shapes itself or one that does not fit its column
# (_without_unfit_column_cards).
_TABLE_DERIVED_KEYS = frozenset(
    {
        "SIMPLE",
        "XTENSION",
        "BITPIX",
        "NAXIS",
        "EXTEND",
        "PCOUNT",
        "GCOUNT",
        "TFIELDS",
        "THEAP",
    }
)
_TABLE_DERIVED_KEY_PREFIXES = ("NAXIS", "TTYPE", "TFORM", "TSCAL", "TZERO", "TBCOL")

# CompImage compression metadata: the compressed writer derives these from the
# tiles it stores. A compressed image extension read back as raw cards carries
# Z* and tile-column TFORM/TTYPE cards of its bintable skeleton; replaying them
# onto a fresh write corrupts the new tile layout (the reader then surfaces the
# mangled extension as a table).
_COMPRESSION_CARD_KEYS = frozenset(
    {
        "ZIMAGE",
        "ZCMPTYPE",
        "ZBITPIX",
        "ZNAXIS",
        "ZPCOUNT",
        "ZGCOUNT",
        "ZCHECKSUM",
        "ZHECKSUM",
        "ZDATASUM",
        "ZQUANTIZ",
        "ZBLANK",
        # A tile-compressed table's own cards (ZTABLE, ZTILELEN, ZTHEAP and,
        # below, ZFORMn/ZCTYPn). Replayed onto a fresh table they declared it
        # tile-compressed, and every reader refused the file.
        "ZTABLE",
        "ZTILELEN",
        "ZTHEAP",
    }
)
# ZDITHER<n> is the subtractive-dither offset CFITSIO stamps for the
# SUBTRACTIVE_DITHER_1 quantizer. It is neither in the exact set nor covered by
# any other prefix, so reading a tile-compressed MEF and writing it back
# uncompressed used to leave a ZDITHER0 card on an IMAGE extension that has no
# tiles and no dither. Drop it as a prefix so every n is covered.
_COMPRESSION_CARD_PREFIXES = (
    "ZNAXIS",
    "ZTILE",
    "ZNAME",
    "ZVAL",
    "ZDITHER",
    "ZFORM",
    "ZCTYP",
)

_WRITE_BOUNDARY_DROP_KEYS = (
    _STALE_CHECKSUM_KEYS | _TABLE_DERIVED_KEYS | _COMPRESSION_CARD_KEYS
)
_WRITE_BOUNDARY_DROP_PREFIXES = _TABLE_DERIVED_KEY_PREFIXES + _COMPRESSION_CARD_PREFIXES


def _filter_header_cards(
    header: Any,
    drop_keys: frozenset[str],
    drop_prefixes: tuple[str, ...] = (),
) -> Header:
    """Card-faithful copy of *header* minus the matching cards (duplicates and
    card order preserved).

    A key matches under the name the writers give it
    (:func:`written_key_name`): a padded ``"TSCAL1  "`` (a name cut from a
    card image) kept its card past every drop and rescaled the column, and
    so did ``"HIERARCH TSCAL1"``, which the writers write as ``TSCAL1``.
    """
    source = header if isinstance(header, Header) else Header(header or {})
    drops = _dropped(drop_keys, drop_prefixes)
    kept = [card for card in source.cards if not drops[card[0]]]
    # One bulk Header build of the cards of a Header: appending card by card
    # cost ~3 us per card, parsing each again ~0.4 us.
    return Header._from_cards(kept)


class _Dropped(Dict[Any, bool]):
    """Whether :func:`_filter_header_cards` drops the cards of a key, for every
    key it has met. Most headers have the same ones."""

    MOST = 4096

    def __init__(self, keys: frozenset[str], prefixes: tuple[str, ...]) -> None:
        super().__init__()
        self._names = keys
        self._prefixes = prefixes

    def __missing__(self, key: Any) -> bool:
        name = written_key_name(key)
        is_one = name in self._names or _is_indexed_header_key(name, self._prefixes)
        if len(self) >= self.MOST:
            self.clear()
        self[key] = is_one
        return is_one


_dropped = functools.lru_cache(maxsize=16)(_Dropped)


def _is_indexed_header_key(key: str, prefixes: tuple[str, ...]) -> bool:
    """Match indexed FITS names like NAXIS2 without matching NAXISERR.

    An indexed keyword has at most 8 characters and an index of 1 to 3
    ASCII digits: a longer name (``"HIERARCH TTYPE1000"``) is written as a
    HIERARCH card of its own, which no writer derives, so it is kept, as
    1.4.0 kept it.
    """
    if not prefixes or len(key) > 8:
        return False
    stem = key.rstrip("0123456789")
    return 1 <= len(key) - len(stem) <= 3 and stem in prefixes


def is_unnamed_table(header: Any) -> bool:
    """Whether *header* is that of a table in a file, which has no name. A copy of the
    table has none either: a new table without a name gets "Table", as from CFITSIO."""
    if not header:
        return False
    given = header if isinstance(header, dict) else Header(header)
    names = {written_key_name(str(key)) for key in given}
    return "XTENSION" in names and "EXTNAME" not in names


def _write_boundary_header(header: Any) -> Header:
    """Write-boundary header for one HDU.

    Cards the writer derives from the payload are dropped so stale copies in
    a user header can never relabel or rescale the new data: the structural
    block, CHECKSUM/DATASUM, the Z* metadata of a tile-compressed image or
    table and the table column descriptors (TTYPE/TFORM/TSCAL/TZERO/TBCOL).
    HISTORY/COMMENT cards are kept here (the replay step writes them
    faithfully). Rewrites re-add the source TFORM spelling per column via
    _preserved_table_tform_cards.
    """
    kept = _filter_header_cards(
        _as_card_header(header),
        _WRITE_BOUNDARY_DROP_KEYS,
        _WRITE_BOUNDARY_DROP_PREFIXES,
    )
    if "" in kept and any(
        card.key == "" and not isinstance(card.value, str) for card in kept.cards
    ):
        raise ValueError("a header keyword is empty and has no commentary text")
    # A dict shows how a name was written: with HIERARCH before it, any will do.
    names: Any = kept
    if isinstance(header, dict) and not isinstance(header, Header):
        names = [key for key in header if written_key_name(key) in kept]
    is_typed = isinstance(header, (list, tuple)) or names is not kept
    for key in names:
        _check_keyword_name(str(key), is_typed)
    return kept


def _as_card_header(header: Any) -> Any:
    """*header* in a form whose values the write helpers can read.

    A Header, or a dict of plain values, comes back as given. A dict that
    holds ``(value, comment)`` pairs, or a list of cards, comes back as a
    Header: read as given, ``{"BITPIX": (16, "...")}`` gave the stale-scale
    check a tuple for BITPIX (the source's BSCALE/BZERO stayed over float
    pixels), and a list has no ``get`` or ``keys``.
    """
    if not header or isinstance(header, Header):
        return header
    if isinstance(header, dict) and not any(
        isinstance(value, tuple) for value in header.values()
    ):
        return header
    return Header(header)


def _header_with_extname(header: Any, extname: Any) -> Header:
    """*header* with ``EXTNAME`` set, copied card by card, and without
    another card the writer writes as ``EXTNAME``.

    A ``dict(header)`` copy kept one value per keyword: every HISTORY and
    COMMENT card but the last was lost whenever ``extname=`` was given.
    """
    out = Header(header) if header else Header()
    # Every spelling the writer writes as EXTNAME goes (written_key_name):
    # a lowercase "extname" card stayed and its value won on disk.
    for key in written_keys(out, frozenset({"EXTNAME"})):
        if key != "EXTNAME":
            out.remove(key, remove_all=True)
    out["EXTNAME"] = str(extname)
    return out


def _without_unfit_column_cards(
    header: Any,
    data: Dict[str, Any],
    schema: Optional[Dict[str, Any]],
    *,
    source: Any = None,
    ascii_table: bool = False,
) -> Any:
    """*header* without the column cards the written columns cannot take.

    A column with N-D cells (or a schema ``dim``) gets its ``TDIMn`` from
    the writer. A ``TDIMn`` in the caller's header, typically copied from
    another table, was replayed over it and relabeled the cell shape:
    (3, 2) cells were stored as (2, 3). Over a flat numeric column a copied
    ``TDIMn`` stays as the cell shape only when it describes exactly the
    column's elements: ``'(3,2)'`` over a 4-element column asked every
    reader for six. *data* is the prepared columns, in order. String, bit
    and variable-length columns keep the caller's ``TDIMn`` unchecked.

    Every card that annotates a column past the last one written goes too
    (``TDIMn``, ``TNULLn``, ``TUNITn``, ``TCNAMn``, ``TCTYPnA``, ...):
    copied from a wider table it described no column, and a column added
    later took it over (a stale ``TNULL3`` read its values as null).

    So does a ``TNULLn`` that is not the null the column is stored with
    (:func:`_stale_tnull_keys`). *source* is the header as given, before the
    write boundary dropped its ``TFORMn`` and ``TZEROn``; *ascii_table*
    says the columns go to an ASCII table, whose ``TNULLn`` is a string. A
    binary table's ``TNULLn`` is an integer: one the header gives as text
    is written as an integer or goes (:func:`_binary_tnull_cards`).

    What *source* says about a column in the comment of its ``TTYPEn`` stays.
    """
    kept = _fitting_column_cards(header, data, schema, source, ascii_table)
    told = _column_name_cards(source, list(data))
    if not told:
        return kept
    given = kept.cards if isinstance(kept, Header) else Header(kept or {}).cards
    return Header._from_cards([*given, *told])


# The writers give each TTYPEn this comment, with the number of the column in it.
_NO_COMMENT = re.compile(r"(?:label for field\s*\d*)?\s*")
_TTYPE_KEY = re.compile(r"TTYPE([1-9][0-9]{0,2})")


def _column_name_cards(source: Any, columns: List[str]) -> List[Card]:
    """The ``TTYPEn`` cards of *source* that name the written column in their place and
    have a comment, which often says what the column holds."""
    named = _as_card_header(source)
    if not isinstance(named, Header):  # a dict of values has no comments
        return []
    found = []
    for card in named.cards:
        if not card[0].startswith("TTYPE"):  # there can be 100,000 cards
            continue
        match = _TTYPE_KEY.fullmatch(card[0])
        if match is None or not card[2] or _NO_COMMENT.fullmatch(card[2]):
            continue
        index = int(match.group(1))
        if index <= len(columns) and card[1] == columns[index - 1]:
            found.append(card)
    return found


def _fitting_column_cards(
    header: Any,
    data: Dict[str, Any],
    schema: Optional[Dict[str, Any]],
    source: Any,
    ascii_table: bool,
) -> Any:
    if not header:
        return header
    ncols = len(data)
    tdims: Dict[str, Any] = {}
    # Column index -> the TNULLn value written: of two spellings of the
    # keyword, the later one's (written_values).
    tnulls: Dict[int, Any] = {}
    dropped = set()
    with_axes = columns_with_axes(header.keys())
    for key, value in header.items():
        card = _column_annotation(key, with_axes)
        if card is None:
            continue
        key_u, (index, *_) = card
        if max(card[1]) > ncols:
            dropped.add(key_u)
        elif key_u == f"TDIM{index}":
            tdims[key_u] = value
        elif key_u == f"TNULL{index}":
            tnulls[index] = value
    integers: Dict[str, int] = {}
    if tnulls:
        dropped |= _stale_tnull_keys(
            set(tnulls), data, schema, source, ascii_table=ascii_table
        )
        kept = {n: v for n, v in tnulls.items() if f"TNULL{n}" not in dropped}
        if kept and not ascii_table:
            integers, unfit = _binary_tnull_cards(kept, data, source)
            dropped |= unfit
    if not tdims and not dropped and not integers:
        return header
    from .._table._cell_shape import parse_tdim

    for index, (name, value) in enumerate(data.items(), start=1):
        key = f"TDIM{index}"
        if key not in tdims:
            continue
        meta = schema.get(name) if schema else None
        if isinstance(meta, dict) and (
            meta.get("dim") is not None or meta.get("tdim") is not None
        ):
            dropped.add(key)
            continue
        size = _numeric_cell_size(value, meta)
        if size is not None:
            dims = parse_tdim(tdims[key])
            if dims is None or math.prod(dims) != size:
                dropped.add(key)
    if not dropped and not integers:
        return header
    out = _filter_header_cards(header, frozenset(dropped))
    if not integers:
        return out
    return Header._from_cards(
        [
            Card(card[0], integers[name], card[2])
            if (name := written_key_name(card[0])) in integers
            else card
            for card in out.cards
        ]
    )


def _binary_tnull_cards(
    values: Dict[int, Any], data: Dict[str, Any], source: Any
) -> tuple[Dict[str, int], set[str]]:
    """A binary table's ``TNULLn`` cards as integers (FITS 4.0, sec. 7.3.2:
    the stored value of an integer column's null).

    *values* maps a written column's index to the value of the ``TNULLn``
    its header keeps for it. An integer stays. An integer's text (``'-5'``)
    or an integral float (``-5.0``) is written as the integer. The null
    string of an ASCII table's header (``XTENSION = 'TABLE'``: ``'NULL'``,
    ``'*'``) over a signed integer column the header does not scale is
    written as the value ``read_torch`` reads the null fields as (the
    dtype's minimum, :func:`fits_schema.ascii_null_field_value` of the
    header's ``TFORMn``; the column's own minimum without one), when the
    column holds it. Any other card goes: no binary-table reader takes it
    for a null. A text card was written as text, which torchfits read as its
    integer and astropy as no null, and an ASCII table's null fields read
    back as numbers. Returns ``({"TNULLn": integer}, {"TNULLn" to drop})``.
    """
    names = list(data)
    integers: Dict[str, int] = {}
    drop: set[str] = set()
    given: Optional[Dict[str, Any]] = None
    for index, value in values.items():
        key = f"TNULL{index}"
        if isinstance(value, (bool, np.bool_)):
            drop.add(key)
        elif isinstance(value, (int, np.integer)):
            continue
        elif isinstance(value, (float, np.floating)):
            if math.isfinite(value) and float(value).is_integer():
                integers[key] = int(value)
            else:
                drop.add(key)
        elif not isinstance(value, str):
            drop.add(key)
        elif _ASCII_INTEGER_TNULL_RE.fullmatch(value) is not None:
            integers[key] = int(value)
        else:
            if given is None:
                keys = {
                    k for n in values for k in (f"TFORM{n}", f"TSCAL{n}", f"TZERO{n}")
                }
                given = (
                    written_values(
                        _as_card_header(source), frozenset(keys | {"XTENSION"})
                    )
                    if source
                    else {}
                )
            null = _ascii_null_as_stored(given, index, data[names[index - 1]], value)
            if null is None:
                drop.add(key)
            else:
                integers[key] = null
    return integers, drop


def _ascii_null_as_stored(
    given: Dict[str, Any], index: int, column: Any, text: str
) -> Optional[int]:
    """The integer an ASCII table's null string *text* (``TNULLn`` of column
    *index* of the header whose cards *given* holds) is stored as in a
    binary table: the value ``read_torch`` reads the null fields as, if the
    header is an ASCII table's, does not scale the column, and the written
    *column* is of a signed integer dtype that holds it; else None."""
    from ..fits_schema import ascii_null_field_value

    if str(given.get("XTENSION", "")).strip().upper() != "TABLE":
        return None
    try:
        tscal = float(given.get(f"TSCAL{index}", 1.0))
        tzero = float(given.get(f"TZERO{index}", 0.0))
        dtype = np.dtype(dtype_name(column))
    except (AttributeError, TypeError, ValueError):
        return None
    if tscal != 1.0 or tzero != 0.0 or dtype.kind != "i" or dtype.itemsize < 2:
        return None
    info = np.iinfo(dtype)
    tform = given.get(f"TFORM{index}")
    null = ascii_null_field_value(tform, text) if tform is not None else info.min
    if isinstance(null, int) and info.min <= null <= info.max:
        return null
    return None


# The binary-table columns a TNULLn may annotate (FITS 4.0, sec. 7.3.2):
# integers, in fixed or variable-length cells.
_TNULL_TFORM_CODES = frozenset("BIJK")
_FLOAT_FIELD_CODES = frozenset("EDF")


def _column_form_key(given: Dict[str, Any]) -> str:
    """The key that gives a source header's column layouts: ``ZFORM`` for a
    header read from a tile-compressed table (``ZTABLE = T``), whose
    ``TFORMn`` lay down the compressed tiles (``'1QB(36)'``), else
    ``TFORM``. *given* holds the header's ``ZTABLE`` value, if any."""
    value = given.get("ZTABLE")
    if isinstance(value, str):
        value = value.strip().upper() in {"T", "TRUE"}
    return "ZFORM" if value is True else "TFORM"


def _written_cell_layout(value: Any, meta: Any) -> Optional[tuple[int, str]]:
    """``(repeat, element code)`` of a prepared column as the writer lays it
    down: the schema's ``format`` if it gives one, else the one the writer
    derives from the column. A variable-length column's code is its element
    type's, with a repeat of 1. None when unknown."""
    fmt = None
    if isinstance(meta, dict):
        fmt = meta.get("format", meta.get("tform"))
    if fmt is not None:
        parsed = _parse_binary_tform(fmt)
        if parsed is None:
            return None
        repeat, code, rest = parsed
        if code in ("P", "Q"):
            element = rest.strip()[:1].upper()
            return (1, element) if element else None
        return repeat, code
    derived = _derived_column_layout(value)
    if derived is None:
        return None
    kind, repeat, code = derived
    return (1, code) if kind == "vla" else (repeat, code)


def _stale_tnull_keys(
    indices: set[int],
    data: Dict[str, Any],
    schema: Optional[Dict[str, Any]],
    source: Any,
    *,
    ascii_table: bool = False,
) -> set[str]:
    """The ``TNULLn`` (n in *indices*) a header gives the written columns
    that do not name how a column stores its nulls.

    * The schema gives the column a null (``null``/``tnull``, or the
      sentinel ``table.writer`` chose for a column with nulls): the writer
      stores the nulls under it and writes it as ``TNULLn``. The header's
      card, written over it, named another value: under a read header's
      ``TNULL1 = -1``, table.writer stored its nulls as -32768, which read
      back as numbers, and a valid -1 read back as null.
    * In a binary table, the column is not stored as integers (FITS takes
      ``TNULLn`` on B, I, J and K columns only): a float column, as the
      one-shot writers store a nullable integer column, read a valid value
      equal to the card as null.
    * The header gives the column a ``TFORMn`` (a header read from a binary
      table): the card is the stored null of the column the header was read
      with, and goes when the column is stored with another type, cell or
      ``TZERO``. An ``int16`` column's ``TNULL1 = -1`` on an ``int32``
      column, or on a ``uint16`` one stored under ``TZERO = 32768``, made a
      valid value null. The HDU rewrites dropped it already when the type
      changed (_preserved_table_tform_cards). A header read from a
      tile-compressed table gives the column's layout as ``ZFORMn``.

    An ASCII table takes a ``TNULLn`` (a null string) on any field, so only
    the first rule and this one apply there: a header ``TFORMn`` of an
    integer column, on a column written as a floating-point field, whose
    valid ``-1.0`` read back as null under the integer column's
    ``TNULL1 = -1``. A null string such as ``'NULL'`` is no value of the
    field, so it stays. An ASCII table's header (whose ``TFORMn`` is no binary
    layout) gives a binary table's integer column its ``TNULLn``: the value
    a null field reads as (:func:`_binary_tnull_cards` writes
    ``TNULL1 = 'NULL'`` as it).
    """
    names = list(data)
    stale: set[str] = set()
    given: Dict[str, Any] = {}
    if source:
        keys = {
            k
            for n in indices
            for k in (f"TFORM{n}", f"ZFORM{n}", f"TZERO{n}", f"TNULL{n}")
        }
        given = written_values(
            _as_card_header(source), frozenset(keys | {"XTENSION", "ZTABLE"})
        )
    # An ASCII table's TFORMn ('I6', 'F8.2') is no binary layout to compare.
    ascii_source = str(given.get("XTENSION", "")).strip().upper() == "TABLE"
    form = _column_form_key(given)
    for index in sorted(indices):
        name = names[index - 1]
        meta = schema.get(name) if schema else None
        meta = meta if isinstance(meta, dict) else {}
        if meta.get("null") is not None or meta.get("tnull") is not None:
            stale.add(f"TNULL{index}")
            continue
        layout = _written_cell_layout(data[name], meta)
        if layout is None:
            continue
        repeat, code = layout
        if ascii_table:
            tform = given.get(f"{form}{index}")
            if (
                tform is not None
                and code in _FLOAT_FIELD_CODES
                and parse_tform(str(tform)).code in _TNULL_TFORM_CODES
                # A null string ('NULL') is no value of a float field.
                and _ASCII_INTEGER_TNULL_RE.fullmatch(str(given.get(f"TNULL{index}")))
                is not None
            ):
                stale.add(f"TNULL{index}")
            continue
        if code not in _TNULL_TFORM_CODES:
            stale.add(f"TNULL{index}")
            continue
        if ascii_source:
            # The null of the column's values (what a null field reads as):
            # _binary_tnull_cards writes it as an integer, or drops it.
            continue
        tform = given.get(f"{form}{index}")
        if tform is None:
            # A hand-built header: its TNULLn is the caller's null for the
            # column written in its place.
            continue
        if _written_cell_layout(None, {"format": tform}) != (repeat, code):
            stale.add(f"TNULL{index}")
            continue
        try:
            offset = float(given.get(f"TZERO{index}", 0) or 0)
            stored = float(meta.get("bzero", 0) or 0)
        except (TypeError, ValueError):
            continue
        if offset != stored:
            stale.add(f"TNULL{index}")
    return stale


_FIXED_NUMERIC_TFORM_CODES = frozenset("LBIJKEDCM")


def _numeric_cell_size(value: Any, meta: Any) -> Optional[int]:
    """Elements per cell of a fixed-width numeric column as it is written.

    The schema's ``format``/``tform``, when given, is the TFORM the writer
    stores (a 0-row ``(0,)`` column under ``'4E'`` holds four per cell);
    otherwise the prepared column's shape. None for strings, bits,
    variable-length or unknown columns, without scanning their rows.
    """
    from ..fits_schema import tform_code_and_repeat

    tform = (
        (meta.get("format") or meta.get("tform")) if isinstance(meta, dict) else None
    )
    if tform is not None:
        parsed = tform_code_and_repeat(tform)
        if parsed is None or parsed[0] not in _FIXED_NUMERIC_TFORM_CODES:
            return None
        return parsed[1]
    if _prepared_tform_code(value) is None:
        return None
    return math.prod(int(n) for n in value.shape[1:])


@functools.lru_cache(maxsize=4096)
def _check_keyword_name(key: str, is_typed: bool = True) -> None:
    """Refuse a ``header=`` keyword that is no name of a card (``BAD=K``).

    The same rule as ``update_header`` / ``torchfits setkey``, except that a
    short name with a ``.`` is accepted (it is written as a ``HIERARCH``
    card, and ``read_header`` returns such cards under their bare name). So is
    any that a file can have, such as ``IPPS-B/P``, if nobody has typed it here.
    """
    from ._header_edit import normalize_keyword

    if not (key.isascii() and key.isprintable()):
        # The native writers refuse it and name the byte; strip() would take
        # "HISTORY\t" for a HISTORY key and refuse it for the wrong reason.
        return
    bare = key.strip()
    if key == "" or written_key_name(key) in {"HISTORY", "COMMENT", "CONTINUE"}:
        # Text and CONTINUE cards, however spelled: the replay appends them.
        return
    if not bare:
        raise ValueError("a header keyword is empty")
    try:
        normalize_keyword(bare)
    except ValueError:
        if ("." in bare or not is_typed) and len(bare) <= 8 and " " not in bare:
            normalize_keyword(f"HIERARCH {bare}")
            return
        raise


def _prepared_tform_code(value: Any) -> Optional[str]:
    """TFORM type char matching a prepared column's storage, or None when the
    storage is not a plain numeric/bool cell (strings, VLA, bits)."""
    if is_tensor(value):
        mapping: Dict[Any, str] = {
            torch.int8: "B",
            torch.uint8: "B",
            torch.int16: "I",
            torch.int32: "J",
            torch.int64: "K",
            torch.float32: "E",
            torch.float64: "D",
            torch.bool: "L",
            torch.complex64: "C",
            torch.complex128: "M",
        }
        return mapping.get(value.dtype)
    if isinstance(value, np.ndarray):
        mapping = {
            np.dtype("int8"): "B",
            np.dtype("uint8"): "B",
            np.dtype("int16"): "I",
            np.dtype("int32"): "J",
            np.dtype("int64"): "K",
            np.dtype("float32"): "E",
            np.dtype("float64"): "D",
            np.dtype("bool"): "L",
            np.dtype("complex64"): "C",
            np.dtype("complex128"): "M",
        }
        return mapping.get(value.dtype)
    return None


_VLA_SIGNATURE_CODES: Dict[Any, str] = {
    ("b", 1): "L",
    ("u", 1): "B",
    ("i", 1): "B",
    ("i", 2): "I",
    ("i", 4): "J",
    ("i", 8): "K",
    ("f", 4): "E",
    ("f", 8): "D",
    ("c", 8): "C",
    ("c", 16): "M",
}

# Column cards the writer derives from the columns themselves (the write
# boundary drops them). Every other card fits_schema indexes by column
# annotates column n by position (TUNITn, TNULLn, TDIMn, TCNAMn, TRPOSn,
# the alternate-WCS TCTYPnA, ...): it is stale once column n is a different
# column, and TDIM/TNULL also when its cell layout or type changes.
_DERIVED_COLUMN_STEMS = frozenset(("TTYPE", "TFORM", "TSCAL", "TZERO", "TBCOL"))


@functools.lru_cache(maxsize=4096)
def _column_annotation(
    key: Any, with_axes: frozenset[int]
) -> Optional[tuple[str, tuple[int, ...]]]:
    """``(KEY, (n,))`` of a card that annotates table column *n*, ``(KEY, (n, k))`` if
    two of them, else None (``fits_schema.column_card``, the derived stems left out).
    Cached: every table write with a header asks for each of its keys."""
    key_u = written_key_name(key)
    about = column_card(key_u, with_axes)
    if about is None or about.stem in _DERIVED_COLUMN_STEMS:
        return None
    return key_u, about.columns


def _parse_binary_tform(tform: Any) -> Optional[tuple[int, str, str]]:
    """(repeat, code, rest) of a binary-table TFORM, or None if malformed."""
    m = re.fullmatch(r"\s*(\d*)\s*([A-Za-z])(.*?)\s*", str(tform))
    if m is None:
        return None
    return (int(m.group(1)) if m.group(1) else 1, m.group(2).upper(), m.group(3))


def _derived_column_layout(value: Any) -> Optional[tuple[str, int, str]]:
    """(kind, repeat, code) the table writer derives for a prepared column.

    ``kind`` is 'num' (fixed-width numeric/bool), 'str' (repeat = max string
    length) or 'vla' (repeat = max row length). None when unknown.
    """
    code = _prepared_tform_code(value)
    if code is not None:
        shape = tuple(value.shape)
        repeat = 1
        for size in shape[1:]:
            repeat *= int(size)
        return ("num", repeat, code)
    if isinstance(value, np.ndarray) and value.dtype.kind in {"U", "S"}:
        lengths = [len(x) for x in value.reshape(-1).tolist()]
        return ("str", max([1, *lengths]), "A")
    if isinstance(value, (list, tuple)) or (
        isinstance(value, np.ndarray) and value.dtype == np.object_
    ):
        items = list(value)
        if any(isinstance(x, (str, bytes, np.str_, np.bytes_)) for x in items):
            lengths = [len(x) for x in items if x is not None]
            return ("str", max([1, *lengths]), "A")
        sig = None
        max_len = 0
        for item in items:
            s = _vla_item_signature(item)
            if s is None:
                return None
            if s == ("none",):
                continue
            n = int(np.asarray(item).size) if not is_tensor(item) else item.numel()
            max_len = max(max_len, n)
            if n and sig is None:
                sig = s
        letter = _VLA_SIGNATURE_CODES.get(sig) if sig is not None else None
        return ("vla", max_len, letter) if letter else None
    return None


def _preserved_table_tform_cards(
    source_header: Any, prepared_data: Dict[str, Any]
) -> tuple[Dict[str, Any], Dict[str, str], set[str]]:
    """Source ``TFORMn`` spellings a rewrite may keep, by column.

    Returns ``(tform_cards, schema_formats, stale_keys)``:

    * ``tform_cards`` -- source TFORMn kept verbatim (astropy spells repeat-1
      formats as bare 'J'; the writer derives '1J'). A source spelling is
      kept only when TTYPEn names the same column and it describes exactly
      the cells the writer lays down: the same repeat and type code, so a
      6J column replaced by a scalar, or a 10A column replaced by int64,
      never gets relabeled (the replay step writes these cards verbatim). A
      column whose data left its storage domain (TSCAL/TZERO-scaled ints
      decoded to floats) does not keep its TFORM either.
    * ``schema_formats`` -- spellings the writer must lay down itself
      because the derived layout differs in bytes: 'rX' bits from a bool
      payload, a wider 'wA' than the longest string, and 'wA' over the
      (rows, width) uint8 matrix a string column reads back as (an ASCII
      table's 'Aw' too; see _char_matrices_as_strings).
    * ``stale_keys`` -- per-column annotation cards (TDIM/TNULL/TUNIT/...)
      describing a column that is no longer at that position or whose cells
      changed.
    """

    src = (
        source_header
        if isinstance(source_header, Header)
        else Header(source_header or {})
    )
    cards: Dict[str, Any] = {}
    formats: Dict[str, str] = {}
    stale: set[str] = set()
    ncols = len(prepared_data)
    # TTYPEn, TFORMn and XTENSION as written: a "ttype1" or "HIERARCH TTYPE1"
    # card names column 1 as "TTYPE1" does, yet only the plain spelling was
    # read, so the cards of a column the header names otherwise were kept.
    given = written_values(
        src,
        frozenset(
            {
                "XTENSION",
                "ZTABLE",
                *(f"TTYPE{i}" for i in range(1, ncols + 1)),
                *(f"TFORM{i}" for i in range(1, ncols + 1)),
                *(f"ZFORM{i}" for i in range(1, ncols + 1)),
            }
        ),
    )
    ascii_source = str(given.get("XTENSION", "")).strip().upper() == "TABLE"
    # A header read from a tile-compressed table gives the column layouts as
    # ZFORMn: its TFORMn ('1QB(36)') described no column's cells.
    form = _column_form_key(given)
    by_index: Dict[int, list[str]] = {}
    with_axes = columns_with_axes(src.keys())
    for key in src.keys():
        card = _column_annotation(key, with_axes)
        if card is None:
            continue
        if max(card[1]) > ncols:
            stale.add(card[0])
        else:
            for index in card[1]:
                by_index.setdefault(index, []).append(card[0])

    for i, (name, value) in enumerate(prepared_data.items(), start=1):
        source_name = given.get(f"TTYPE{i}")
        # No TTYPEn: a hand-built header annotating the new columns.
        same_column = (
            source_name is None or str(source_name).strip() == str(name).strip()
        )
        if not same_column:
            stale.update(by_index.get(i, ()))
            continue
        tform = given.get(f"{form}{i}")
        if tform is None:
            continue  # nothing describes the old cells; annotations stand
        parsed = _parse_binary_tform(tform)
        derived = _derived_column_layout(value)
        keep = False
        same_cells = False
        if parsed is not None and derived is not None:
            s_repeat, s_code, s_rest = parsed
            kind, d_repeat, d_code = derived
            is_u8_matrix = d_code == "B" and getattr(value, "ndim", 1) == 2
            if kind == "num":
                if s_code == d_code and s_repeat == d_repeat and not s_rest:
                    keep = True
                elif s_code == "A" and is_u8_matrix and s_repeat == d_repeat:
                    # Strings read back as (rows, width) uint8: same bytes.
                    # The writer derives 'wB' from them and the replay never
                    # relabels a layout, so the caller lays them down as
                    # fixed-width strings (_char_matrices_as_strings).
                    keep = True
                    if _character_width(tform):
                        formats[str(name)] = f"{s_repeat}A"
                elif (
                    ascii_source
                    and s_code == "A"
                    and is_u8_matrix
                    and s_rest.strip() == str(d_repeat)
                ):
                    # An ASCII table's 'Aw' field, written as binary 'wA'.
                    formats[str(name)] = f"{d_repeat}A"
                elif s_code == "X" and d_code == "L" and s_repeat == d_repeat:
                    keep = True
                    formats[str(name)] = str(tform).strip()
            elif kind == "str":
                if s_code == "A" and s_repeat >= d_repeat and _character_width(tform):
                    keep = True
                    formats[str(name)] = f"{s_repeat}A"
            elif kind == "vla":
                rest = s_rest.strip().upper()
                if (text := _text_of_any_length(tform)) and d_code == "B":
                    # They are read as lists of bytes. The writer decides between 'P'
                    # and 'Q', and says how long the longest one is.
                    formats[str(name)] = text
                    same_cells = True
                elif s_code in ("P", "Q") and s_repeat in (0, 1) and rest[:1] == d_code:
                    bound = rest[1:].strip()
                    if bound == "" or bound == f"({d_repeat})":
                        # The same cells. A 'Q' TFORM is the writer's to
                        # give ('P' unless the heap needs 'Q': a header
                        # never relabels the descriptors), but its TNULL and
                        # TDIM stand: the rewrite dropped them, so a 1QJ
                        # column's nulls read back as numbers.
                        keep = s_code == "P"
                        same_cells = True
        if keep:
            cards[f"TFORM{i}"] = tform
        elif not same_cells:
            # Cell type/shape changed: TNULL and TDIM no longer describe it.
            # An ASCII table's TNULLn is the value a null field reads as, no
            # stored layout's (_stale_tnull_keys keeps it on integers).
            stale.add(f"TDIM{i}")
            if not ascii_source:
                stale.add(f"TNULL{i}")
            if (
                parsed is not None
                and derived is not None
                and derived[0] == "num"
                and parsed[0] == derived[1]
            ):
                # Same element count (e.g. scaled ints decoded to floats):
                # TDIM still describes the cell shape.
                stale.discard(f"TDIM{i}")
    return cards, formats, stale


def _char_matrices_as_strings(
    prepared_data: Dict[str, Any],
    formats: Dict[str, str],
    widths: Mapping[str, int] | None = None,
) -> tuple[Dict[str, Any], Dict[str, str]]:
    """``(data, formats)`` with each (rows, width) uint8 column that
    *formats* lays down as 'wA' given as fixed-width byte strings.

    A string column reads back as such a matrix. The writer refuses it under
    an 'A' format and derives 'wB' without one, so a table HDU copied from a
    file stored its strings as byte vectors. The writer takes printable
    ASCII only (NUL padding ends a cell): a matrix holding other bytes stays
    one and loses its format (it is laid down as 'wB', its bytes kept). In a
    column with *widths*, NULs end each text of so many characters.
    """
    from .._table._cell_shape import blank_byte_ends

    data = dict(prepared_data)
    kept = dict(formats)
    for name, tform in formats.items():
        parsed = _parse_binary_tform(tform)
        value = data.get(name)
        if (
            value is None
            or parsed is None
            or parsed[1] != "A"
            or getattr(value, "ndim", 0) != 2
        ):
            continue
        arr = tensor_array(value) if is_tensor(value) else np.asarray(value)
        if arr.dtype != np.uint8:
            continue
        if widths and name in widths:
            arr = blank_byte_ends(arr, widths[name])
        rows, width = arr.shape
        # A cell ends at its last non-NUL byte; the NULs after it are padding.
        at = np.arange(1, width + 1)
        ends = np.where(arr != 0, at, 0).max(axis=1) if arr.size else np.zeros(rows)
        text = at <= ends[:, None]
        if width < 1 or (text & ((arr < 32) | (arr > 126))).any():
            del kept[name]
            continue
        cells = np.ascontiguousarray(arr).view(np.dtype(f"S{width}"))
        data[name] = cells.reshape(arr.shape[0])
    return data, kept


_CHARACTER_TFORM_RE = re.compile(r"\s*(\d*)\s*[Aa](\d*)\s*")


def _character_width(tform: Any) -> Optional[int]:
    """The width of a fixed character format, a binary ``wA``, also as ``12A4`` for
    texts of 4 characters, or an ASCII ``Aw``; None for any other format."""
    match = None if tform is None else _CHARACTER_TFORM_RE.fullmatch(str(tform))
    if match is None:
        return None
    return int(match.group(1) or match.group(2) or 1)


def text_bytes_for_format(value: Any, tform: Any, each: int | None = None) -> Any:
    """*value* as text when *tform* is a fixed character format and *value*
    a uint8 byte matrix of text (:func:`text_byte_formats`), as the column
    writes and row mutations take it; else *value*. A cell can hold several
    texts of *each* so many characters."""
    if getattr(value, "ndim", 0) != 2 or dtype_name(value) != "uint8":
        return value
    width = _character_width(tform)
    if width is None:
        return value
    widths = None if each is None else {"v": each}
    return _char_matrices_as_strings({"v": value}, {"v": f"{width}A"}, widths)[0]["v"]


_LONG_TEXT_TFORM_RE = re.compile(r"\s*[01]?\s*([PQ])\s*A\s*(\(.*)?", re.IGNORECASE)


def _text_of_any_length(tform: Any) -> str | None:
    """``PA`` or ``QA`` for the TFORM of a column whose texts lie in the heap."""
    match = None if tform is None else _LONG_TEXT_TFORM_RE.fullmatch(str(tform))
    return None if match is None else f"{match.group(1).upper()}A"


def _cells_of_any_length(tform: Any) -> str | None:
    """``PE`` or ``QJ`` for the TFORM of a column whose cells lie in the heap."""
    if tform is None:
        return None
    match = re.match(r"\s*[01]?([PQ][A-Z])", str(tform), re.IGNORECASE)
    return None if match is None else match[1].upper()


def is_character_codes(cell: Any) -> bool:
    """Whether a cell has the bytes of a text. One without any has any type."""
    if isinstance(cell, np.ndarray) or is_tensor(cell):
        return cell.ndim == 1 and (len(cell) == 0 or dtype_name(cell) == "uint8")
    return False


def long_texts(
    table_dict: Dict[str, Any], schema: Any, header: Any
) -> tuple[Dict[str, Any], Dict[str, str]]:
    """``(data, {name: "PA"})`` for the columns with a list of bytes in each row, as text
    of any length is read, that have no format in the *schema* and are text by their
    ``TFORMn`` in *header* (aligned to the columns). In a table without rows, only the
    header knows what the cells of a list would be, also if they are numbers."""
    from ._ragged import Ragged

    numbers = {
        number: str(name)
        for number, (name, value) in enumerate(table_dict.items(), 1)
        if isinstance(value, (list, tuple, Ragged))
        or getattr(getattr(value, "dtype", None), "kind", "") == "O"
    }
    if not numbers or not header:
        return table_dict, {}
    keys = frozenset(f"TFORM{number}" for number in numbers)
    cards = written_values(_as_card_header(header), keys)
    data, formats = table_dict, {}
    for number, name in numbers.items():
        value, tform = table_dict.get(name), cards.get(f"TFORM{number}")
        text = _text_of_any_length(tform)
        if value is None:
            continue
        if text is None and not len(value):
            text = _cells_of_any_length(tform)
        if text is None or _schema_format((schema or {}).get(name)) is not None:
            continue
        if not len(value):
            value = []
        elif isinstance(value, Ragged):
            value = value.cells() if value.dtype == np.uint8 else None
        if value is not None and all(map(is_character_codes, value)):
            data = {**data, name: value}
            formats[name] = text
    return data, formats


def text_byte_formats(
    table_dict: Dict[str, Any], schema: Any, header: Any
) -> Dict[str, str]:
    """``{name: 'wA'}`` for each column of *table_dict* given as a uint8
    byte matrix -- how ``read_torch`` returns a string column -- whose
    format is a character one: its ``schema=`` format, else its ``TFORMn``
    in *header* (aligned to the columns), a binary ``wA`` or an ASCII
    ``Aw``. :func:`_char_matrices_as_strings` writes such a matrix as text
    when its bytes are. The dict writers and ``table.writer`` wrote it as a
    ``wB`` byte vector (an ASCII table refused it), so a table read with
    ``read_torch`` and written under its header lost its strings, and an
    HDU rewrite missed an ASCII ``A1`` field's."""
    names = [str(name) for name in table_dict]
    candidates = {}
    for index, (name, value) in enumerate(table_dict.items(), 1):
        if getattr(value, "ndim", 0) == 2 and dtype_name(value) == "uint8":
            candidates[index] = str(name)
    if not candidates:
        return {}
    keys = frozenset(f"TFORM{index}" for index in candidates)
    cards = written_values(_as_card_header(header), keys) if header else {}
    formats: Dict[str, str] = {}
    for index, name in candidates.items():
        fmt = _schema_format((schema or {}).get(name))
        width = _character_width(cards.get(f"TFORM{index}") if fmt is None else fmt)
        if width is not None:
            formats[names[index - 1]] = f"{width}A"
    return formats


def text_byte_widths(
    formats: Mapping[str, str], columns: Iterable[Any], schema: Any, header: Any
) -> Dict[str, int]:
    """How long each text is in those columns of *formats* (:func:`text_byte_formats`)
    whose cells have several, as the ``schema=`` says, or else the *header* of all the
    *columns*."""
    from ..fits_schema import TableColumnMeta, parse_tform
    from .._table._cell_shape import shape_of_texts

    numbers = {str(name): number for number, name in enumerate(columns, 1)}
    keys = [f"{key}{numbers[name]}" for name in formats for key in ("TFORM", "TDIM")]
    cards = written_values(_as_card_header(header), frozenset(keys)) if header else {}
    widths = {}
    for name in formats:
        number, entry = numbers[name], (schema or {}).get(name)
        tform = _schema_format(entry) or cards.get(f"TFORM{number}")
        given = entry if isinstance(entry, Mapping) else {}
        tdim = given.get("dim", given.get("tdim", cards.get(f"TDIM{number}")))
        column = TableColumnMeta(
            number, name, str(tform), parse_tform(str(tform)), tdim
        )
        shape = shape_of_texts(column)
        if shape is not None:
            widths[name] = shape[-1]
    return widths


def text_byte_columns(
    table_dict: Dict[str, Any], schema: Any, header: Any
) -> Dict[str, Any]:
    """*table_dict* with its byte matrices under a character format as text
    (:func:`text_byte_formats`)."""
    formats = text_byte_formats(table_dict, schema, header)
    if not formats:
        return table_dict
    widths = text_byte_widths(formats, table_dict, schema, header)
    return _char_matrices_as_strings(table_dict, formats, widths)[0]


# Keys the dict writers leave to the replay step, which appends their cards:
# HISTORY/COMMENT and blank-key text, and CONTINUE value cards (read_header
# keeps a detached one so). Updated in place, a CONTINUE card rewrote the
# first CONTINUE card of the header, the continuation of another key's long
# string. Keys compare as the writers name them (written_key_name): a padded
# "COMMENT " was written as a value card over the first line of CFITSIO's
# standard COMMENT block, and "HIERARCH HISTORY" as a HISTORY value card
# beside the HISTORY line the replay wrote.
_NOT_UPDATED_KEYS = _COMMENTARY_HEADER_KEYS | {"CONTINUE"}


def _is_not_updated_key(key: Any) -> bool:
    """Whether a card named *key* stays out of the ``fits_update_key`` writers."""
    return written_key_name(key) in _NOT_UPDATED_KEYS


def _header_mapping(header: Header) -> Dict[str, Any]:
    """Mapping view of a write-boundary header for the native writers.

    HISTORY/COMMENT are excluded, because the native writers take values only
    (the replay step writes the commentary), and so are
    CONTINUE value cards (see ``_NOT_UPDATED_KEYS``).

    Two spellings of one keyword are one entry, the later value under the
    first key (:func:`written_cards`). Given both, the writer updated the
    keyword in place, and a long value overwritten by a short one left its
    LONGSTRN card behind.
    """
    out = dict(header)
    names: set[str] = set()
    respelled = False
    for key in list(out):
        name = written_key_name(key)
        if name in _NOT_UPDATED_KEYS:
            del out[key]
        elif name in names:
            respelled = True
        else:
            names.add(name)
    if respelled:
        cards = header.cards if isinstance(header, Header) else Header(header).cards
        out = {
            card[0]: card[1]
            for card in written_cards(cards)
            if not _is_not_updated_key(card[0])
        }
    return out


def _merged_write_header(base: Any, overlay: Any) -> Header:
    """Card-faithful header merge for write(header=) semantics.

    Overlay value cards replace the base's cards of their keyword in every
    spelling (:func:`written_key_name`); HISTORY/COMMENT and CONTINUE cards
    append (see ``_NOT_UPDATED_KEYS``). Card order and comments are kept, and an
    overlay card without a comment takes that of the card it replaces.

    An overlay "object" card stayed beside the base's "OBJECT", and the
    replay (one card per upper-cased key) wrote the base's value; an
    overlay CONTINUE card dropped the base's detached ones.
    """
    merged = Header(base) if isinstance(base, Header) else Header(base or {})
    user = overlay if isinstance(overlay, Header) else Header(overlay or {})
    # The base's spellings of each keyword, taken before any overlay card
    # goes in: a keyword the overlay repeats replaces the base's once
    # (removing again dropped the overlay's own first card, whose value
    # the overlay shows and the writers keep, as read_header does).
    spellings: Dict[str, List[str]] = {}
    for key in merged:
        spellings.setdefault(written_key_name(key), []).append(key)
    for card in user.cards:
        name = written_key_name(card.key)
        if name not in _NOT_UPDATED_KEYS:
            for key in spellings.pop(name, ()):
                if not card.comment:
                    card = card._replace(comment=merged.card(key).comment)
                merged.remove(key, ignore_missing=True, remove_all=True)
        merged.append(card)
    return merged


def _require_image_hdu_dict_keys(item: Dict[str, Any]) -> None:
    """Image dict-HDUs carry exactly 'data' and 'header'; extra keys would be
    silently dropped from the written file."""
    extra = sorted(str(k) for k in item if k != "data" and k != "header")
    if extra:
        raise ValueError(
            "HDU dictionary may contain only 'data' and 'header' keys; "
            f"unexpected keys: {extra!r} (a table with a column named 'data' "
            "is written by torchfits.table.write)"
        )


def _ndarray_to_tensor(arr: Any) -> Tensor:
    """``torch.as_tensor`` for numpy images; torch cannot view negative
    strides (``a[::-1]``), so those are copied to a contiguous array first."""
    if any(stride < 0 for stride in getattr(arr, "strides", ())):
        arr = np.ascontiguousarray(arr)
    return cast("Tensor", array_tensor(_native_byte_order(arr)))


def _native_byte_order(arr: Any) -> Any:
    """*arr* in native byte order (one copy for a big-endian ``>f4`` array,
    e.g. data read by astropy); native arrays are returned unchanged.

    FITS stores big-endian, but CFITSIO swaps from native order itself, so
    the payload must be native: torch refuses non-native arrays outright.
    """
    dtype: Any = getattr(arr, "dtype", None)
    if getattr(dtype, "isnative", True):  # native numpy, a tensor, a list
        return arr
    return arr.astype(dtype.newbyteorder("="))


# The numpy image dtypes the writers take: the ones torch.as_tensor accepts
# (numpy images used to be converted with it), so both routes refuse alike.
_NUMPY_IMAGE_DTYPES = frozenset(
    {
        "bool",
        "uint8",
        "int8",
        "int16",
        "uint16",
        "int32",
        "uint32",
        "int64",
        "uint64",
        "float16",
        "float32",
        "float64",
        "complex64",
        "complex128",
    }
)


def _ndarray_for_write(arr: Any) -> Any:
    """A numpy image as the native writer takes it, without importing torch.

    Same dtypes as the former ``torch.as_tensor`` conversion
    (``_NUMPY_IMAGE_DTYPES``); a big-endian array is swapped to native order
    and the payload is then made C-contiguous by
    ``_host_tensor_for_fits_write``.
    """
    name = dtype_name(arr)
    if arr.dtype.kind == "O" or name not in _NUMPY_IMAGE_DTYPES:
        raise TypeError(
            f"can't convert np.ndarray of type numpy.{arr.dtype.type.__name__}. "
            "The only supported types are: float64, float32, float16, complex64, "
            "complex128, int64, int32, int16, int8, uint64, uint32, uint16, "
            "uint8, and bool."
        )
    return _native_byte_order(arr)


def _host_tensor_for_fits_write(tensor: Tensor) -> Tensor:
    """Move image tensors to CPU and make them contiguous for the native writers.

    They take one run of elements, so a sliced, transposed, or negative-stride
    view must be materialized first. GPU tensors are unsupported.
    A numpy image (a file-backed HDU read without torch) is made C-contiguous.
    """
    if not is_tensor(tensor):
        return np.ascontiguousarray(tensor)  # type: ignore[return-value]
    if tensor.device.type != "cpu":
        tensor = tensor.detach().cpu()
    return tensor.contiguous()


def _element_nulls(pa: Any, column: Any) -> bool:
    """A list column holds a null below its own cells (an element, or an
    inner cell of a nested list)."""
    arr = column
    while (
        pa.types.is_list(arr.type)
        or pa.types.is_large_list(arr.type)
        or (pa.types.is_fixed_size_list(arr.type))
    ):
        arr = arr.flatten()  # the values of the non-null cells
        if arr.null_count:
            return True
    return False


def _arrow_column_values(
    column: Any, field: Any = None, name: Any = None, *, ragged: bool = False
) -> Any:
    """One Arrow column as the writer's column value.

    A fixed-size list of numbers or booleans with no nulls -- how every
    torchfits reader returns a vector column (TFORM ``rX``) -- becomes a 2-D
    array, so it is written back as a fixed-width vector column instead of a
    variable-length one. Nested fixed-size lists and ``fixed_shape_tensor``
    columns (N-D cells) become ``(nrows, *cell)`` arrays, as does a vector
    column whose ``field`` carries ``fits_tdim`` metadata; the writer stores
    those with ``TDIM``. Anything else goes through ``to_numpy`` (nullable
    integers widen to float with NaN, string nulls are blank) or, failing
    that, ``to_pylist``. *name* names the column in an error when there is
    no *field*. With *ragged*, lists of different lengths become a
    :class:`Ragged` column.
    """
    from .._table._cell_shape import (
        _has_nulls,
        arrow_cell_values,
        arrow_metadata_cells,
        arrow_unnest,
        flat_slots,
        lists_with_gaps,
        nan_in_lists,
    )
    from .._table.arrow_types import plain_column

    try:
        import pyarrow as pa

        name = field.name if field is not None else name
        column = plain_column(pa, column, name)
        inner = column.type
        levels = []
        while pa.types.is_fixed_size_list(inner) or pa.types.is_list(inner):
            levels.append(getattr(inner, "list_size", None))
            inner = inner.value_type
        if pa.types.is_boolean(inner):
            name = "?" if name is None else name
            column = in_one_piece(column)
            if None in levels:
                # A variable-length axis: its null cells are empty cells (the
                # variable-length path below); a null element has no form.
                if _element_nulls(pa, column):
                    raise _variable_logical_nulls_error(name)
            elif _has_nulls(pa, column):
                # Scalar, vector or N-D cells: nulls become FITS logical nulls
                # (see logical_with_nulls); a TDIM in the metadata still shapes
                # a flat vector.
                values, missing = flat_slots(pa, column)
                truth = arrow_array(values.fill_null(False))
                shape = [len(column), *(int(n) for n in levels if n is not None)]
                encoded = logical_nulls(
                    np.asarray(truth, dtype=bool).reshape(shape),
                    np.asarray(missing, dtype=bool).reshape(shape),
                )
                return arrow_metadata_cells(encoded, field)
        column = nan_in_lists(column, of_integers=True)
        if (lists := lists_with_gaps(column)) is not None:
            return lists
        cells = arrow_cell_values(pa, column, field)
        if cells is None and None not in levels:
            cells = _arrow_cells_with_nulls(pa, column, levels, inner)
            if cells is not None:
                cells = arrow_metadata_cells(cells, field)
        if cells is not None:
            return cells
        column = arrow_unnest(pa, column)
        if pa.types.is_integer(column.type) and column.null_count:
            # Each writer decides how to store the nulls (null_marked_cells):
            # to_numpy would widen to float64, rounding values past 2**53.
            return _masked_arrow_integers(pa, column)
        if ragged and (joined := joined_arrow(column)) is not None:
            return joined
    except ImportError:
        pass
    return arrow_metadata_cells(_arrow_flat_column_values(column), field)


def _arrow_cells_with_nulls(pa: Any, column: Any, shape: list[Any], of: Any) -> Any:
    """A column whose cells have this *shape* and numbers of the type *of*, some of
    them null, as an array: masked integers, and floating point numbers with NaN. None
    for a column without nulls, and for other types."""
    from .._table._cell_shape import _has_nulls, flat_slots

    is_float = pa.types.is_floating(of)
    if not shape or not (is_float or pa.types.is_integer(of)):
        return None
    if not _has_nulls(pa, column):
        return None
    numbers, missing = flat_slots(pa, in_one_piece(column))
    values = np.array(arrow_array(numbers.fill_null(0))).reshape(len(column), *shape)
    missing = np.asarray(missing, dtype=bool).reshape(values.shape)
    values[missing] = np.nan if is_float else 0
    return values if is_float else np.ma.MaskedArray(values, mask=missing)


def _masked_arrow_integers(pa: Any, column: Any) -> Any:
    """An integer Arrow column with nulls as a NumPy masked array of its
    dtype (0 under the mask)."""
    column = in_one_piece(column)
    values = arrow_array(column.fill_null(0))
    mask = arrow_array(column.is_null())
    return np.ma.MaskedArray(values, mask=np.asarray(mask, dtype=bool))


def _arrow_flat_column_values(column: Any) -> Any:
    try:
        import pyarrow as pa
    except ImportError:  # not an Arrow column after all
        return arrow_array(column)
    # Conversion failures of this column (types to_numpy cannot express);
    # anything else is a real error and propagates.
    conversion_errors = (pa.ArrowException, ValueError, TypeError, NotImplementedError)
    try:
        typ = column.type
        if (
            pa.types.is_fixed_size_list(typ)
            and column.null_count == 0
            and (
                pa.types.is_integer(typ.value_type)
                or pa.types.is_floating(typ.value_type)
                or pa.types.is_boolean(typ.value_type)
            )
        ):
            arr = in_one_piece(column)
            flat = arr.flatten()
            if flat.null_count == 0:
                return arrow_array(flat).reshape(len(arr), typ.list_size)
    except conversion_errors:
        _log.debug("fixed-size-list fast path failed; using to_numpy", exc_info=True)
    typ = getattr(column, "type", None)
    if (
        typ is not None
        and (
            pa.types.is_string(typ)
            or pa.types.is_large_string(typ)
            or pa.types.is_binary(typ)
            or pa.types.is_large_binary(typ)
        )
        and len(column) == 0
    ):
        # to_numpy gives an empty object array, from which the writer cannot
        # tell a character column (std::bad_cast before).
        return np.array([], dtype="<U1")
    if (
        typ is not None
        and (pa.types.is_list(typ) or pa.types.is_large_list(typ))
        and len(column) == 0
    ):
        no_rows = _arrow_empty_list_cells(pa, typ)
        if no_rows is not None:
            return no_rows
    empty_cells = _all_null_list_cells(pa, column)
    if empty_cells is not None:
        return empty_cells
    texts = _arrow_texts(pa, column)
    if texts is not None:
        return texts
    try:
        return arrow_array(column)
    except conversion_errors:
        return column.to_pylist()


def _arrow_texts(pa: Any, column: Any) -> Any:
    """An Arrow column of printable ASCII texts without nulls as a NumPy array
    of bytes (``S``), or None for any other column. ``to_numpy`` makes a
    ``str`` of every cell, which took most of the time of a write."""
    if not has_numpy():
        return None
    from torchfits import _native

    typ = column.type
    if typ not in (pa.string(), pa.large_string()) or column.null_count:
        return None
    column = in_one_piece(column)
    if not isinstance(column, pa.Array):  # too long for one array
        return None
    _missing, ends, cells = column.buffers()
    if cells is None:
        return None
    ends = np.frombuffer(ends, np.int32 if typ == pa.string() else np.int64)
    ends = ends[column.offset : column.offset + len(column) + 1]
    padded = _native.pad_arrow_texts(ends, cells)
    return None if padded is None else _byte_strings(padded)


def _byte_strings(padded: np.ndarray) -> np.ndarray:
    """The rows of an array of bytes as cells of type ``S``."""
    return padded.view(f"S{padded.shape[1]}")[:, 0]


@functools.lru_cache(maxsize=1)
def _empty_cells_type() -> Any:
    class EmptyCells(np.ndarray):
        """A variable-length column of no rows, of a known element dtype."""

    return EmptyCells


def empty_cells(dtype: Any) -> Any:
    """A variable-length column of no rows whose cells are of *dtype*.

    An Arrow or polars list column of no rows has no cell to type it, so
    every writer failed ("cannot infer a FITS format from an empty
    sequence"); this zero-length array of the element dtype is laid out as
    the column its cells would be (:func:`empty_cells_format`).
    """
    return np.empty(0, dtype=dtype).view(_empty_cells_type())


def is_empty_cells(value: Any) -> bool:
    """Whether *value* is an :func:`empty_cells` column."""
    return type(value).__name__ == "EmptyCells" and isinstance(
        value, _empty_cells_type()
    )


def empty_cells_format(value: Any) -> tuple[str, Optional[int]]:
    """The TFORM and TZERO of an :func:`empty_cells` column: those of a
    column of cells of its dtype (int8 / uint16 / uint32 / uint64 cells take
    their offset convention)."""
    from .._table._mutation_coerce import _infer_fits_scalar_code

    convention = OFFSET_CONVENTION.get(value.dtype.name)
    if convention is not None:
        return f"1P{convention[0]}", int(convention[1])
    return f"1P{_infer_fits_scalar_code(value)}", None


def _arrow_empty_list_cells(pa: Any, typ: Any) -> Any:
    """An :func:`empty_cells` column for a list column type of numbers or
    booleans, else None."""
    if typ is None or not (pa.types.is_list(typ) or pa.types.is_large_list(typ)):
        return None
    value_type = typ.value_type
    if not (
        pa.types.is_integer(value_type)
        or pa.types.is_floating(value_type)
        or pa.types.is_boolean(value_type)
    ):
        return None
    cells = empty_cells(arrow_dtype(value_type))
    try:
        empty_cells_format(cells)
    except TypeError:  # an element type no FITS format holds (float16)
        return None
    return cells


def empty_list_column(value: Any) -> Any:
    """An Arrow array or a polars or pandas Series that is a list column of
    no rows as an :func:`empty_cells` column, else None."""
    package = type(value).__module__.split(".")[0]
    if package == "pyarrow":
        try:
            import pyarrow as pa
        except ImportError:
            return None
        if isinstance(value, (pa.Array, pa.ChunkedArray)) and not len(value):
            return _arrow_empty_list_cells(pa, value.type)
        return None
    if package in ("pandas", "polars") and type(value).__name__ == "Series":
        return _frame_empty_list_cells(value)
    return None


def _frame_empty_list_cells(series: Any) -> Any:
    """An :func:`empty_cells` column for a polars or pandas (Arrow-backed)
    list column of no rows, else None."""
    if len(series):
        return None
    try:
        import pyarrow as pa
    except ImportError:
        return None
    typ = getattr(getattr(series, "dtype", None), "pyarrow_dtype", None)
    if typ is None and hasattr(series, "to_arrow"):  # polars
        try:
            typ = series.to_arrow().type
        except Exception:  # polars errors derive from Exception only
            return None
    return _arrow_empty_list_cells(pa, typ)


def _all_null_list_cells(pa: Any, column: Any) -> Optional[List[Any]]:
    """A list column of numbers or booleans whose every cell is null, as
    empty cells of its element type; None for any other column.

    ``to_numpy`` gives ``[None, ...]``, from which the writer cannot tell the
    element type: it wrote a character column ('1A'), and a stream then
    refused the next batch's numbers (``std::bad_cast``).
    """
    typ = getattr(column, "type", None)
    if typ is None or not (pa.types.is_list(typ) or pa.types.is_large_list(typ)):
        return None
    if len(column) == 0 or column.null_count != len(column):
        return None
    value_type = typ.value_type
    if not (
        pa.types.is_integer(value_type)
        or pa.types.is_floating(value_type)
        or pa.types.is_boolean(value_type)
    ):
        return None
    dtype = arrow_dtype(value_type)
    return [np.empty(0, dtype=dtype) for _ in range(len(column))]


def _normalize_table_input(data: Any, *, ragged: bool = False) -> Any:
    """Normalize Table/DataFrame inputs (Astropy, Arrow, Polars, Pandas) and NumPy
    arrays with named fields into a columnar dict. In a dict, a pandas or polars Series and an Arrow array
    become what a DataFrame's or an Arrow table's column does
    (:func:`_dict_column`); a dict with neither comes back as given. With
    *ragged*, Arrow lists of different lengths become :class:`Ragged` columns."""
    if isinstance(data, dict):
        columns = {
            name: _dict_column(value, name, ragged=ragged)
            for name, value in data.items()
        }
        if all(columns[name] is value for name, value in data.items()):
            return data
        return columns
    # Astropy Table / QTable
    if hasattr(data, "colnames") and hasattr(data, "columns"):
        return {str(col): data[col] for col in data.colnames}
    # A NumPy array with named fields, as fitsio returns a table, and the FITS_rec
    # of Astropy, whose columns have their scale and their booleans applied.
    fields = getattr(getattr(data, "dtype", None), "names", None)
    if fields:
        if len(data.shape) != 1:
            raise ValueError(
                "a table is an array of rows, and this one with the fields "
                f"{', '.join(map(str, fields))} has the shape {tuple(data.shape)}"
            )
        from .._table.described import is_null_in_rec, nulls_in_rec

        columns = {str(name): data[name] for name in fields}
        for name, null in nulls_in_rec(data).items():
            values = columns[name]
            is_null = is_null_in_rec(data, name, values, null)
            if not is_null.any():
                continue
            if isinstance(null, int):
                columns[name] = np.ma.masked_array(values, is_null)
            else:
                columns[name] = np.where(is_null, values.dtype.type("nan"), values)
        return columns
    # PyArrow Table / RecordBatch
    if hasattr(data, "column_names") and hasattr(data, "column"):
        _refuse_duplicate_names(list(data.column_names))
        fields = getattr(data, "schema", None)
        return {
            name: _arrow_column_values(
                data.column(i),
                fields.field(i) if fields is not None else None,
                ragged=ragged,
            )
            for i, name in enumerate(data.column_names)
        }
    if hasattr(data, "columns") and hasattr(data, "to_dict"):
        _refuse_duplicate_names(list(data.columns))
    # Polars DataFrame
    if hasattr(data, "columns") and hasattr(data, "to_dict"):
        try:
            return {col: _frame_column(data[col]) for col in data.columns}
        except Exception:
            # Polars errors derive from Exception only (PolarsError), so no
            # narrower clause catches a column to_numpy cannot express.
            _log.debug("DataFrame to_numpy failed; using to_dict", exc_info=True)
            return dict(data.to_dict(as_series=False))
    # Pandas DataFrame
    if hasattr(data, "columns") and hasattr(data, "to_dict"):
        return {col: _frame_column(data[col]) for col in data.columns}
    return data


def _refuse_duplicate_names(names: list[Any]) -> None:
    """Refuse a table (an Arrow table, a pandas DataFrame) with two columns
    of one name, as ``table.writer`` refuses such a batch: a FITS column is
    written under its name, and the writers kept the last such Arrow column
    and joined pandas ones into one vector column."""
    keys = [str(n) for n in names]
    if len(set(keys)) != len(keys):
        raise ValueError(f"table has duplicate column names: {keys}")


def _dict_column(value: Any, name: Any = None, *, ragged: bool = False) -> Any:
    """A column given in a dict as the table forms give theirs: an Arrow array
    or chunked array as an Arrow table's column (:func:`_arrow_column_values`),
    a pandas or polars Series as a DataFrame's (:func:`_frame_column`); any
    other value as given. Only ``table.writer`` converted them: the other
    writers refused a dict of Series or Arrow arrays, or failed in the
    native writer ("Unsupported table dtype"). Texts become an array of bytes at
    once (:func:`_joined_texts`)."""
    if type(value) in (list, np.ndarray):
        value = plain_objects(value)
        if type(value) is list:
            value = _without_masked_constants(value)
        return _joined_texts(value)
    package = type(value).__module__.split(".")[0]
    if package == "pyarrow" and not hasattr(value, "column_names"):
        import pyarrow as pa

        if isinstance(value, pa.Array):
            value = pa.chunked_array([value], type=value.type)
        if isinstance(value, pa.ChunkedArray):
            return _arrow_column_values(value, name=name, ragged=ragged)
        return value
    if package in ("pandas", "polars") and type(value).__name__ == "Series":
        return _frame_column(value)
    if package == "pandas":
        import pandas as pd

        if isinstance(value, pd.api.extensions.ExtensionArray):
            # pd.array(..., dtype="Int64") and the like: as a Series of it
            # (every writer but table.writer refused one).
            return _frame_column(pd.Series(value, copy=False))
    return value


def plain_objects(value: Any) -> Any:
    """An array of objects that are all numbers or booleans as a list of them, which
    the writers know how to type (pandas has such columns after some merges, and NumPy
    makes float64 of integers). Any other value as given."""
    if type(value) is not np.ndarray or value.dtype != np.object_ or value.ndim != 1:
        return value
    plain = (bool, int, float, complex, np.generic)
    if not len(value) or not isinstance(value[0], plain):
        return value
    cells = value.tolist()
    is_plain = all(
        isinstance(cell, plain) and not isinstance(cell, (str, bytes)) for cell in cells
    )
    return cells if is_plain else value


def _joined_texts(value: Any) -> Any:
    """A list or an array of objects which has nothing but printable ASCII
    texts, as an array of bytes, without a look at each from here. Any other
    value as given."""
    from torchfits import _native

    if type(value) is np.ndarray and (value.dtype != np.object_ or value.ndim != 1):
        return value
    if not has_numpy() or not len(value) or type(value[0]) is not str:
        return value
    texts = _native.pad_texts(value if type(value) is list else value.tolist())
    return value if texts is None else _byte_strings(texts)


# How polars, and the Arrow types of pandas, name the types of cells with several values.
_LISTS_OF_FRAMES = ("Array(", "List(", "list<", "large_list<", "fixed_size_list<")


def _frame_column(series: Any) -> Any:
    """A pandas / polars column as numpy. A nullable boolean column with
    nulls comes back encoded as logical nulls (see :func:`logical_with_nulls`)
    straight from its dtype, so a column of nulls only stays logical."""
    if not has_numpy():  # polars, as pandas needs it
        import pyarrow as pa

        return _arrow_column_values(pa.chunked_array([series.to_arrow()]))
    if str(getattr(series, "dtype", "")).startswith(_LISTS_OF_FRAMES):
        # Cells with several numbers or texts, as those of Arrow: NumPy would make floats
        # of integers with nulls, and forget the type of a column without any cell.
        import pyarrow as pa

        lists = series.to_arrow() if hasattr(series, "to_arrow") else pa.array(series)
        if isinstance(lists, pa.Array):
            lists = pa.chunked_array([lists])
        return _arrow_column_values(lists)
    masked = _masked_frame_column(series)
    if masked is None and str(getattr(series, "dtype", "")) == "category":
        masked = _masked_categories(series)
    if masked is not None:
        return masked
    no_rows = _frame_empty_list_cells(series)
    if no_rows is not None:
        return no_rows
    dtype = getattr(series, "dtype", None)
    if str(dtype) == "Null":
        # A polars column of nulls only: None cells, as an Arrow null
        # column's (to_numpy gave float32 NaN, a '1E' column, where
        # table.writer, through to_arrow, wrote blank strings).
        return np.full(len(series), None, dtype=object)
    if type(dtype).__name__ == "StringDtype" or str(dtype) == "String":
        if not len(series):
            # No rows: a string column all the same, as an Arrow one.
            return np.array([], dtype="U1")
        polars = hasattr(series, "is_null") and hasattr(series, "fill_null")
        if (series.null_count() if polars else int(series.isna().sum())) == len(series):
            # Nulls only: None cells, as an Arrow string column's (pandas.NA
            # or NaN cells, which pandas 'string' and 'str' columns give,
            # were refused).
            return np.full(len(series), None, dtype=object)
        with contextlib.suppress(ImportError):
            import pyarrow as pa

            texts = _arrow_texts(pa, series.to_arrow() if polars else pa.array(series))
            if texts is not None:
                return texts
    if str(dtype) == "category" and series.isna().all():
        # Its categories, if any, say nothing of the values.
        return np.full(len(series), None, dtype=object)
    values = series.to_numpy()
    if str(getattr(series, "dtype", "")).lower() != "boolean":
        if type(values) is np.ndarray:
            return _joined_texts(plain_objects(values))
        return values
    if not (isinstance(values, np.ndarray) and values.dtype == np.object_):
        return values  # no nulls: a plain bool array
    nulls = [_is_null(v) for v in values]
    return logical_nulls([not m and bool(v) for v, m in zip(values, nulls)], nulls)


def _masked_categories(series: Any) -> Any:
    """A pandas column of categories that are integers, with missing cells, as a NumPy
    masked array, None for any other. ``to_numpy`` gives ``float64``, which has not
    every integer beyond 2**53."""
    kinds, codes = series.cat.categories, np.asarray(series.cat.codes)
    dtype = getattr(kinds.dtype, "numpy_dtype", kinds.dtype)
    missing = codes < 0
    if not len(kinds) or getattr(dtype, "kind", "") not in "iu" or not missing.any():
        return None
    return np.ma.MaskedArray(kinds.to_numpy(dtype=dtype)[codes], mask=missing)


def _masked_frame_column(series: Any) -> Any:
    """A pandas or polars integer or floating-point column with nulls
    (``pandas.NA``, a polars null) as a NumPy masked array of its dtype;
    None for any other column. ``to_numpy`` gave an object array (pandas),
    which no writer takes, or float64 with NaN (polars), rounding integers
    past 2**53. A pandas complex column marks a missing value NaN with a
    zero imaginary part (``nan+0j``): it is masked too, so that it is
    written as a complex null, NaN in both parts (:func:`null_float`)."""
    try:
        if hasattr(series, "is_null") and hasattr(series, "fill_null"):  # polars
            # A Boolean column filled with 0 came back as integers.
            if not series.dtype.is_numeric() or not series.null_count():
                return None
            mask = np.asarray(series.is_null().to_numpy(), dtype=bool)
            values = np.asarray(series.fill_null(0).to_numpy())
        elif hasattr(series, "isna") and hasattr(series, "array"):  # pandas
            numpy_dtype = getattr(series.dtype, "numpy_dtype", None)
            if numpy_dtype is None and getattr(series.dtype, "kind", "") == "c":
                numpy_dtype = series.dtype
            if numpy_dtype is None or numpy_dtype.kind not in "iufc":
                return None
            mask = np.asarray(series.isna().to_numpy(), dtype=bool)
            if not mask.any():
                return None
            values = series.to_numpy(dtype=numpy_dtype, na_value=0)
        else:
            return None
    except (TypeError, ValueError, AttributeError):
        return None
    if values.ndim != 1 or values.dtype.kind not in "iufc":
        return None
    return np.ma.MaskedArray(values, mask=mask)


def _merge_fits_write_header(
    header: Optional[Dict[str, Any]], extra: Dict[str, Any]
) -> Header:
    """Copy a header and overlay write-time FITS convention metadata.

    A convention card replaces the header's cards of its keyword in every
    spelling (:func:`written_key_name`). Left beside the writer's BZERO, a
    lowercase ``"bzero"`` card was the one the replay kept (it wrote the
    first card of each upper-cased key) and shifted every unsigned value,
    and ``int_to_float`` applied a padded ``"BZERO   "`` over it.
    """
    out = Header(header or {})
    by_name = {written_key_name(key): key for key in extra}
    spelled = written_keys(out, frozenset(by_name))
    if any(key not in extra for key in spelled):
        # The card goes where the first card of its keyword is, whatever its
        # spelling, as ``out[key] = value`` puts it for the plain one: a
        # "bzero" card was dropped and BZERO appended after BSCALE.
        replaced: set[str] = set()
        cards = []
        others = frozenset(spelled)
        for card in out.cards:
            if card.key not in others:
                cards.append(card)
                continue
            name = written_key_name(card.key)
            if name not in replaced:
                replaced.add(name)
                cards.append(Card(by_name[name], extra[by_name[name]], ""))
        cards.extend(
            Card(key, value, "")
            for key, value in extra.items()
            if written_key_name(key) not in replaced
        )
        return Header(cards)
    for key, value in extra.items():
        out[key] = value
    return out


def _unsigned_image_storage_for_fits_write(
    tensor: Tensor,
) -> tuple[Tensor, Dict[str, Any]]:
    """Convert unsigned image tensors to FITS-standard signed storage.

    FITS image HDUs do not have native uint16/uint32 BITPIX values. Astropy and
    fitsio represent those logical dtypes with signed storage plus BSCALE/BZERO.
    Convert before delegating to the native writer so torchfits emits files those
    libraries read back as unsigned data.
    """
    tensor = _host_tensor_for_fits_write(tensor)
    cards = _UNSIGNED_OFFSET_CARDS.get(dtype_name(tensor))
    converted = None if cards is None else _convention_storage(tensor)
    if cards is None or converted is None:
        return tensor, {}
    return converted[0], dict(cards)


# FITS stores unsigned images as signed storage offset by BZERO. The exact
# integer 2**63 card (not a float spelling) is what FITS 4.0 §5.3 and other
# readers write; the native card writer takes big ints. int8 images are
# CFITSIO's own signed-byte convention, written natively.
# Keyed by dtype name (``_native_arrays.dtype_name``): tensor or numpy image.
_UNSIGNED_OFFSET_CARDS: Dict[str, Dict[str, Any]] = {
    name: {"BSCALE": 1.0, "BZERO": offset if offset > INT64_MAX else float(offset)}
    for name, (_code, offset) in OFFSET_CONVENTION.items()
    if name != "int8"
}


_INTEGER_STORAGE_SCALE_KEYS = ("BSCALE", "BZERO", "BLANK")

# BITPIX each tensor dtype is stored with (unsigned/int8 via their BZERO
# conventions), keyed by dtype name.
_STORAGE_BITPIX = {
    "uint8": 8,
    "int8": 8,
    "int16": 16,
    "uint16": 16,
    "int32": 32,
    "uint32": 32,
    "int64": 64,
    "uint64": 64,
    "float32": -32,
    "float64": -64,
}


def _without_cards(header: Any, names: tuple[str, ...]) -> Header:
    """A copy of *header* without the cards *names* (any key spelling the
    writer would upper-case to one of them)."""
    source = header if isinstance(header, Header) else Header(header)
    dropped = set(written_keys(source, frozenset(names)))
    return Header._from_cards([card for card in source.cards if card[0] not in dropped])


def _without_float_blank(header: Any) -> Any:
    """*header* without ``BLANK``, which FITS forbids on a floating-point
    image (NaN marks its undefined pixels; fitsverify rejects the file).

    Dropped silently when the header's own ``BITPIX`` is an integer one (a
    header copied from integer data, whose scale cards go the same way),
    with a ``UserWarning`` otherwise.
    """
    if not written_keys(header, frozenset({"BLANK"})):
        return header
    bitpix = written_values(header, frozenset({"BITPIX"})).get("BITPIX")
    try:
        integer_source = bitpix is not None and int(bitpix) > 0
    except (TypeError, ValueError):
        integer_source = False
    if not integer_source:
        warn_caller(
            "dropped BLANK from the header of a floating-point image: FITS "
            "allows BLANK only on integer images (NaN marks undefined pixels)",
            UserWarning,
        )
    return _without_cards(header, ("BLANK",))


def _stale_int8_scale_cards(header: Any) -> Iterator[str]:
    """The keys of *header*'s BSCALE/BZERO cards, in every spelling, of a
    keyword written with a value that is not int8's own (1 and -128).

    Judged by the value the keyword is written with (:func:`written_values`),
    not each spelling's own: of ``BSCALE = 1`` then ``bscale = 2`` the first
    was kept and replayed as ``BSCALE = 1.``, where the header that gave
    ``BSCALE = 2`` alone got CFITSIO's ``BSCALE = 1``. The BZERO marker of
    ``blank_as_stored_code`` is the BZERO a header it returns is written
    with, so it stays.
    """
    own = {"BSCALE": 1, "BZERO": OFFSET_CONVENTION["int8"][1]}
    names = frozenset(own)
    stale = set()
    for name, value in written_values(header, names).items():
        try:
            if float(value) == own[name] and not isinstance(value, bool):
                continue
        except (TypeError, ValueError):
            pass
        stale.add(name)
    for key in written_keys(header, names):
        if written_key_name(key) in stale:
            yield key


def _drop_stale_integer_scale_cards(
    header: Optional[Dict[str, Any]],
    tensor: Tensor,
) -> Optional[Dict[str, Any]]:
    """Drop scale cards copied from a header whose storage the tensor left.

    CFITSIO applies BSCALE/BZERO to every payload. Replaying a quantized
    source header (BITPIX=16 plus a tiny BSCALE) onto physical floats
    double-scales on the next read, and a uint16 header's BZERO=32768 on an
    int32 tensor (user arithmetic promoted the dtype) shifts every value. So
    BSCALE/BZERO/BLANK go whenever the header BITPIX is not the tensor's
    storage BITPIX; the unsigned/int8 conventions then add their own cards.
    Float headers (BITPIX < 0) keep an explicit BSCALE on floats; quantize
    stamps BITPIX=16 on its own header, so those writes keep the cards.

    An int8 tensor always loses the header's BSCALE/BZERO: its storage is
    the signed-byte convention (BITPIX = 8, BZERO = -128) that CFITSIO
    writes itself, and a replayed ``BZERO = 0`` (a header copied from a
    uint8 file) would shift every value by 128 -- the unsigned dtypes'
    convention cards override the header the same way.

    A ``BLANK`` given in an int8/unsigned tensor's own values becomes the
    stored code first (``_blank_code``), while the header's ``BZERO`` still
    tells which domain it is in.
    """
    if header is None:
        return header
    header = _as_card_header(header)
    header = blank_as_stored_code(header, tensor)
    name = dtype_name(tensor)
    floating = is_floating(tensor)
    if name == "int8" and header:
        stale = list(_stale_int8_scale_cards(header))
        if stale:
            header = Header(header)
            for key in stale:
                header.remove(key, remove_all=True)
    if floating and header:
        header = _without_float_blank(header)
    # Every card is found and dropped under the name the writer gives it:
    # a padded "BZERO   " or a lowercase "bzero" left behind still wrote
    # BZERO and shifted every value.
    bitpix = written_values(header, frozenset({"BITPIX"})).get("BITPIX")
    try:
        bp = int(bitpix) if bitpix is not None else None
    except (TypeError, ValueError):
        bp = None
    if bp is None:
        return header
    if floating:
        if bp < 0:
            return header
    elif _STORAGE_BITPIX.get(name, bp) == bp:
        return header
    # BITPIX goes too: it no longer describes this payload, and a later pass
    # on the converted storage must not mistake the convention cards for
    # stale ones.
    return _without_cards(header, (*_INTEGER_STORAGE_SCALE_KEYS, "BITPIX"))


def _apply_image_quantize(
    tensor: Tensor,
    header: Optional[Dict[str, Any]],
    quantize: Any,
) -> tuple[Tensor, Optional[Dict[str, Any]]]:
    """Opt-in robust int16 pack for float images (any NAXIS).

    Returns storage int16 codes plus BSCALE/BZERO. Default ``quantize=None``
    leaves float tensors as BITPIX=-32/-64.
    """
    opts = parse_image_quantize_spec(quantize)
    if opts is None:
        return tensor, header
    if not is_tensor(tensor):
        raise QuantizeError("quantize= requires a torch.Tensor image")
    if not tensor.is_floating_point():
        raise QuantizeError(
            f"quantize= requires a floating-point image tensor, got dtype={tensor.dtype}"
        )
    packed = quantize_int16_robust(
        tensor, lo_q=opts.lo_q, hi_q=opts.hi_q, keep_zero=opts.keep_zero
    )
    extra = {"BITPIX": 16, "BSCALE": packed.scale, "BZERO": packed.zero}
    if packed.blank_code is not None:
        extra["BLANK"] = int(packed.blank_code)
    return packed.codes, _merge_fits_write_header(header, extra)


def _image_hdu_dict_for_fits_write(
    tensor: Tensor,
    header: Optional[Dict[str, Any]] = None,
    *,
    quantize: Any = None,
    native: bool = False,
) -> Dict[str, Any]:
    """The payload dict for one image HDU.

    ``native=True`` is for the uncompressed writer (``write_fits_file``): it
    stores unsigned tensors with their BZERO offset itself (no signed copy of
    the image) and writes ``_cards`` -- the full card list -- in the same
    handle, so the caller must not replay ``_replay`` again. Without it the
    payload holds signed storage and the caller replays ``_replay``.
    """
    if native and not header and quantize is None:
        return {"data": _host_tensor_for_fits_write(tensor)}
    tensor, header = _apply_image_quantize(tensor, header, quantize)
    header = _drop_stale_integer_scale_cards(header, tensor)
    if native:
        data = _host_tensor_for_fits_write(tensor)
        extra_header = dict(_UNSIGNED_OFFSET_CARDS.get(dtype_name(data), {}))
    else:
        data, extra_header = _unsigned_image_storage_for_fits_write(tensor)
    full = _write_boundary_header(header)
    if extra_header:
        full = _merge_fits_write_header(full, extra_header)
    hdu_dict: Dict[str, Any] = {"data": data}
    if full:
        hdu_dict["_replay"] = full
        # The uncompressed writer takes all from the card list, first the
        # values and then the text. The others see the mapping (no
        # HISTORY/COMMENT), and their caller replays ``_replay`` after it.
        if native:
            hdu_dict["_cards"] = _replay_cards(full)
        else:
            hdu_dict["header"] = _header_mapping(full)
    return hdu_dict


_NAXIS_NAME = frozenset({"NAXIS"})
_PRIMARY_NAMES = frozenset({"NAXIS", "XTENSION"})


def _has_no_axes(hdu: Any) -> bool:
    """Whether this is an HDU of a file that has ``NAXIS = 0``."""
    axes = written_values(hdu.header or {}, _NAXIS_NAME).get("NAXIS", 1)
    return hdu._data is None and axes == 0


def _is_header_only_image_hdu(hdu: Any, header: Any = None) -> bool:
    """True for a ``TensorHDU(header=...)`` built without data or a file.

    Such an HDU has no pixels to read; it is written as ``NAXIS = 0``. A
    header that declares axes (``NAXIS`` > 0) with no data is refused rather
    than written without the data it describes. *header* is the header the
    HDU is written with, its own by default: a ``header=`` that replaces it
    or is merged into it decides, not the one it no longer carries.
    """
    if getattr(hdu, "_data", None) is not None:
        return False
    for attr in ("_source_path", "_file_handle", "_lazy_handle"):
        if getattr(hdu, attr, None):
            return False
    if not hasattr(hdu, "_read_native"):
        return False
    if header is None:
        header = getattr(hdu, "header", None)
    # NAXIS as written: "naxis" or "HIERARCH NAXIS" is the NAXIS card.
    declared = written_values(header or {}, _NAXIS_NAME).get("NAXIS", 0)
    try:
        naxis = int(declared or 0)
    except (TypeError, ValueError, OverflowError):
        naxis = 0
    if naxis > 0:
        raise ValueError(
            f"TensorHDU has no data but its header declares NAXIS = {naxis}; "
            "pass the pixels as data=, or drop the NAXIS cards to write a "
            "header-only HDU"
        )
    return True


def _header_only_hdu_dict(header: Any, *, native: bool = False) -> Dict[str, Any]:
    """The payload dict for an image HDU with no data (``NAXIS = 0``)."""
    full = _write_boundary_header(header or {})
    hdu_dict: Dict[str, Any] = {}
    if full:
        hdu_dict["_replay"] = full
        if native:
            hdu_dict["_cards"] = _replay_cards(full)
        else:
            hdu_dict["header"] = _header_mapping(full)
    return hdu_dict


def _payload_replay_header(payload: Any) -> Optional[Header]:
    """Full replay header stashed on a write payload (see _replay)."""
    if isinstance(payload, dict):
        return payload.get("_replay")
    return getattr(payload, "_replay", None)


def _prepare_quantized_table_data_for_write(
    table_dict: Dict[str, Any],
    quantize: Any,
    schema: Optional[Dict[str, Dict[str, Any]]] = None,
    given: Optional[Dict[str, Any]] = None,
) -> tuple[Dict[str, Any], Optional[Dict[str, Dict[str, Any]]], bool]:
    """Pack selected float columns to int16 + TSCAL/TZERO via robust quantize.

    *given* holds the columns as the caller gave them: one given as
    integers (:func:`quantize.is_integer_column`) is not packed, though its
    nulls made it float64 in *table_dict*.
    """
    if quantize is None or quantize is False:
        return table_dict, schema, False

    from .quantize import is_integer_column

    columns = [str(name) for name in table_dict.keys()]
    integers = {str(n) for n, v in (given or {}).items() if is_integer_column(v)}
    per_col = parse_table_quantize_spec(
        quantize, columns, data=table_dict, integers=integers
    )
    if not per_col:
        return table_dict, schema, False

    out: Dict[str, Any] = dict(table_dict)
    prepared_schema: Dict[str, Dict[str, Any]] = {
        str(name): dict(meta or {}) for name, meta in (schema or {}).items()
    }
    changed = False

    for name, opts in per_col.items():
        value = out[name]
        if is_tensor(value):
            tensor = value
        else:
            arr = np.asarray(value)
            if not np.issubdtype(arr.dtype, np.floating):
                raise TypeError(
                    f"quantize column {name!r} must be floating-point, got dtype={arr.dtype}"
                )
            tensor = array_tensor(arr).to(torch.float64)
        if not tensor.is_floating_point():
            raise TypeError(
                f"quantize column {name!r} must be floating-point, got dtype={tensor.dtype}"
            )
        packed = quantize_int16_robust(
            tensor, lo_q=opts.lo_q, hi_q=opts.hi_q, keep_zero=opts.keep_zero
        )
        out[name] = packed.codes
        meta = prepared_schema.setdefault(name, {})
        meta["format"] = _unsigned_table_tform(packed.codes, "I")
        meta["bscale"] = float(packed.scale)
        meta["bzero"] = float(packed.zero)
        if packed.blank_code is not None:
            # native writer emits TNULLn from this key (B4).
            meta["null"] = int(packed.blank_code)
        changed = True

    if not changed:
        return table_dict, schema, False

    ordered_schema: Dict[str, Dict[str, Any]] = {}
    for name in out:
        ordered_schema[name] = prepared_schema.get(name, {})
    return out, ordered_schema, True


def _is_skippable_empty_primary(idx: int, hdu: Any) -> bool:
    """True for a leading empty primary HDU the compressed writer re-creates itself.

    The compressed writer always emits its own empty primary at HDU 0, so a
    leading empty primary in the input -- a ``NAXIS=0`` header card, or
    in-memory 0-/1-D data with no elements such as
    ``TensorHDU(torch.empty(0))`` --
    must be skipped both when writing and when replaying per-HDU header cards;
    otherwise the output HDU indices shift by one and header-card replay runs
    off the end ("Could not move to HDU").
    """
    if idx != 0:
        return False
    data = getattr(hdu, "_data", None)
    has_dtype = data is not None and hasattr(data, "dtype")
    if has_dtype and numel(data) != 0:
        # Pixels are an image whatever a header copied onto them says: the
        # NAXIS = 0 of an MEF's empty primary (read_header(mef, 0)) skipped
        # the image and wrote an empty file.
        return False
    # Read as written: an "xtension" or "HIERARCH NAXIS" card is that card.
    given = written_values(getattr(hdu, "header", {}) or {}, _PRIMARY_NAMES)
    if str(given.get("XTENSION", "")).strip().upper():
        return False
    try:
        naxis = int(given.get("NAXIS", -1))
    except (TypeError, ValueError, OverflowError):
        naxis = -1
    if naxis == 0 or _is_header_only_image_hdu(hdu):
        return True
    if data is None or not has_dtype:
        return False
    # Only a shapeless placeholder (``torch.empty(0)``): an image that
    # declares more axes, such as ``torch.zeros(3, 0, 12)``, is data whose
    # shape must survive (it is stored uncompressed, like fpack does).
    return len(data.shape) <= 1


def _replay_cards(header: Optional[Dict[str, Any]]) -> Optional[List[Any]]:
    """The cards of ``header`` to write after the payload, or None."""
    if not header:
        return None
    header_obj = header if isinstance(header, Header) else Header(header)
    given = header_obj.cards
    names = [written_key_name(card[0]) for card in given]
    valued = [name for name in names if name not in _NOT_UPDATED_KEYS]
    if len(set(valued)) == len(valued):
        # Each keyword has one card, as usual. What follows gives the same.
        if "COMMENT" not in names:
            return list(given) or None
        standard = _CFITSIO_STANDARD_COMMENTS
        return [
            card
            for card, name in zip(given, names)
            if name != "COMMENT" or str(card[1]).strip() not in standard
        ] or None
    # One card per keyword, as the writer leaves it (written_cards): a repeat
    # keeps the first card, read_header's value, where the in-place replay
    # kept the last; a later spelling gives the first card its value (and
    # comment, unless empty), where replaying both spellings left a long
    # value overwritten by a short one a LONGSTRN card.
    # HISTORY, CONTINUE and blank cards are appended, each once, padded
    # names included (see _NOT_UPDATED_KEYS for CONTINUE).
    # In one pass, as named_written_cards merges (which pairs every card with
    # its name: a header of 100k HISTORY cards took twice the time). Started
    # over with it at a keyword's second spelling, such a header was read
    # twice, and its replay took five times as long.
    cards: List[Any] = []
    append = cards.append
    first: Dict[str, int] = {}  # keyword -> the place of its card in cards
    later: Dict[str, set[Any]] = {}  # keyword -> its later spellings (rare)
    for card, name in zip(given, names):
        key = card[0]
        if name in _NOT_UPDATED_KEYS:
            if name == "COMMENT" and (
                str(card[1]).strip() in _CFITSIO_STANDARD_COMMENTS
            ):
                # CFITSIO writes its standard COMMENT block into every
                # primary it creates; replaying the source copy appended one
                # more per rewrite.
                continue
            append(card)
            continue
        at = first.get(name)
        if at is None:
            first[name] = len(cards)
            append(card)
            continue
        kept = cards[at]
        if key == kept[0]:
            continue
        seen = later.setdefault(name, set())
        if key in seen:
            continue
        seen.add(key)
        cards[at] = type(kept)(kept[0], card[1], card[2] or kept[2])
    return cards or None


def _write_header_cards_if_supported(
    path: str,
    hdu: int,
    header: Optional[Dict[str, Any]],
    *,
    invalidate: bool = True,
) -> None:
    """Replay header cards for one HDU.

    ``invalidate=False`` defers cache invalidation to the caller — multi-HDU
    writers batch the path invalidation once after their loop instead of
    paying two full invalidations per HDU.
    """
    cards = _replay_cards(header)
    if not cards:
        return
    from torchfits import _native

    writer = _native.write_cards
    if invalidate:
        # Invalidate both before and after the native header-card write:
        #  - Before: ensure no stale handle/metadata races with writing new cards.
        #  - After:  ensure the next reader picks up the freshly-written header.
        invalidate_path_caches(path)
        writer(path, int(hdu), cards)
        invalidate_path_caches(path)
        return
    writer(path, int(hdu), cards)


def _delete_header_key_if_supported(path: str, hdu: int, key: str) -> None:
    """Delete one non-structural header keyword."""
    from torchfits import _native

    deleter = _native.delete_key
    invalidate_path_caches(path)
    deleter(path, int(hdu), str(key))
    invalidate_path_caches(path)


def _vla_item_signature(item: Any) -> tuple[Any, ...] | None:
    """Return a comparable dtype signature for a ragged/VLA column item.

    Signatures are ``(kind, itemsize)`` tuples (plus ``("str",)``/``("none",)``
    markers) so callers can enforce a single dtype per VLA column — the native
    writer infers the type of the column from the first non-empty row. ``None``
    means the item type is unsupported.
    """
    if item is None:
        return ("none",)
    if isinstance(item, (str, bytes, np.str_, np.bytes_)):
        return ("str",)
    if is_tensor(item):
        mapping = {
            torch.bool: ("b", 1),
            torch.uint8: ("u", 1),
            torch.int8: ("i", 1),
            torch.int16: ("i", 2),
            torch.int32: ("i", 4),
            torch.int64: ("i", 8),
            torch.float32: ("f", 4),
            torch.float64: ("f", 8),
            torch.complex64: ("c", 8),
            torch.complex128: ("c", 16),
        }
        if item.dim() > 1:
            return None
        return mapping.get(item.dtype)
    if isinstance(item, (list, tuple, np.ndarray)):
        try:
            arr = np.asarray(item)
        except (TypeError, ValueError):  # ragged / non-numeric sequence
            return None
        if arr.ndim > 1 or arr.dtype == np.object_:
            return None
        kind = arr.dtype.kind
        itemsize = arr.dtype.itemsize
        if kind == "b":
            return ("b", 1)
        if kind == "c" and itemsize in (8, 16):
            return ("c", itemsize)
        if kind == "u" and itemsize == 1:
            return ("u", 1)
        if kind == "i" and itemsize in (1, 2, 4, 8):
            return ("i", itemsize)
        if kind == "f" and itemsize in (4, 8):
            return ("f", itemsize)
    return None


def _only_text_types(items: Any) -> bool:
    """Whether every item of *items* is a string (``str``, ``bytes`` or
    their numpy scalars) or None, judged by the set of their types: a
    pass at C speed over a million-row string column, where per-item
    ``isinstance`` checks took a second."""
    return all(
        issubclass(t, (str, bytes)) or t is type(None) for t in set(map(type, items))
    )


def _vla_column_items_ok(items: Any) -> bool:
    """Validate ragged/VLA column items: supported types, 1-D, uniform dtype.

    String items are only allowed when *every* non-None item is a string
    (CFITSIO has no string VLA); array items must all share one dtype so the
    native writer never reinterprets a row buffer under a foreign type.
    """
    if _only_text_types(items):
        return True  # strings and nulls: one pass by type, not per item
    saw_str = False
    saw_data = False
    sig: tuple[Any, ...] | None = None
    for item in items:
        s = _vla_item_signature(item)
        if s is None:
            return False
        if s == ("none",):
            continue
        if s == ("str",):
            saw_str = True
            if saw_data:
                return False
            continue
        saw_data = True
        if saw_str:
            return False
        if sig is None:
            sig = s
        elif s != sig:
            return False
    return True


def _decode_col_string(x: Any) -> str:
    """Decode an object/string-column entry to a plain str for the native writer."""
    if x is None:
        return ""
    if isinstance(x, bytes):
        return x.decode("ascii", "replace")
    if isinstance(x, np.bytes_):
        return bytes(x).decode("ascii", "replace")
    return str(x)


def _is_null(value: Any) -> bool:
    """A null cell or element: ``None``, ``pandas.NA``, ``numpy.ma.masked``, or a
    float NaN (how pandas marks a missing value in an object column)."""
    if value is None or type(value).__name__ in ("NAType", "MaskedConstant"):
        return True
    return isinstance(value, float) and value != value  # np.float64 too


# A boolean column with nulls travels to the native writers as a plain bool
# array (a null's value is False) and a null mask: in Python as a
# LogicalNulls array (a numpy masked array of the private type below, which
# a user's own masked array of booleans is turned into: null_marked_column,
# _binary_null_cells), and across the binding as the writers'
# ``logical_nulls`` argument (see split_logical_nulls). The FITS logical
# null is byte 0.
_LOGICAL_NULLS_TYPE: Any = None


def _logical_nulls_type() -> Any:
    """The carrier type, created on first use (numpy.ma costs ~5 ms to
    import, and most writes never hold a boolean null)."""
    global _LOGICAL_NULLS_TYPE
    if _LOGICAL_NULLS_TYPE is None:

        class LogicalNulls(np.ma.MaskedArray):
            """A boolean column holding FITS logical nulls (masked
            elements); ``numpy.asarray`` of it is its values, False at a
            null -- what every reader returns for one."""

        _LOGICAL_NULLS_TYPE = LogicalNulls
    return _LOGICAL_NULLS_TYPE


def logical_nulls(values: Any, nulls: Any) -> Any:
    """A boolean column with logical nulls: *values* (bool) where *nulls*
    (bool, same shape) is False, a null where it is True."""
    mask = np.asarray(nulls, dtype=bool)
    data = np.where(mask, False, np.asarray(values, dtype=bool))
    return _logical_nulls_type()(data, mask=mask.copy())


def is_logical_nulls(value: Any) -> bool:
    """*value* is a boolean column carrying logical nulls."""
    cls = _LOGICAL_NULLS_TYPE
    return cls is not None and isinstance(value, cls)


def split_logical_nulls(
    table_dict: Dict[str, Any],
) -> tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """The native writers' arguments for *table_dict*: its columns, a
    logical-null column as its plain values (contiguous bool, False at a
    null), and ``{name: null mask}`` for those columns (``None`` when there
    are none)."""
    if _LOGICAL_NULLS_TYPE is None:
        return table_dict, None
    nulls: Dict[str, Any] = {}
    out: Dict[str, Any] = {}
    for name, value in table_dict.items():
        if is_logical_nulls(value):
            out[name] = np.ascontiguousarray(value.filled(False), dtype=bool)
            nulls[name] = np.ascontiguousarray(
                np.ma.getmaskarray(value), dtype=bool
            ).reshape(out[name].shape)
        else:
            out[name] = value
    return (out, nulls) if nulls else (table_dict, None)


def _boolean_nulls_error(name: str) -> ValueError:
    return ValueError(
        f"column {name!r}: booleans with nulls are written as FITS logical "
        "nulls only when every value is a bool or a null (None, pandas.NA, "
        "NaN), in cells of one shape; fill the nulls or write the column as "
        "an integer type"
    )


def _variable_logical_nulls_error(name: str) -> ValueError:
    return ValueError(
        f"column {name!r}: a null inside a variable-length boolean cell cannot "
        "be written (a whole null cell is written as an empty cell); fill the "
        "nulls, or give every cell one shape (a NumPy array, or an Arrow "
        "fixed_size_list) to write them as FITS logical nulls"
    )


def null_element_cells(name: str, cells: Any, *, booleans: bool = False) -> Any:
    """Variable-length cells *cells* (a list, tuple or 1-D object array) with
    their null elements written as an Arrow list column's are.

    A null element -- ``None``, ``pandas.NA`` or NaN in a list, tuple or
    object-array cell, a masked element of a masked-array cell -- is NaN in
    a floating-point cell and the complex null (NaN in both parts) in a
    complex one; an integer cell with one is float64 with NaN for it (a
    ``ValueError`` naming the column when float64 does not hold its
    integers), and a cell of nulls only is float64 NaN. A cell of booleans
    with a null is left to the logical-null path (:func:`logical_with_nulls`)
    when every cell but the null ones has one length, and with *booleans* (a
    variable-length column) or cells of different lengths raises
    ``ValueError``: a
    variable-length logical cell has no null element. A masked cell with
    nothing masked is its data. *cells* comes back as given when no cell
    changes.
    """
    if isinstance(cells, np.ndarray):
        if cells.dtype != np.object_ or cells.ndim != 1:
            return cells
    elif not isinstance(cells, (list, tuple)):
        return cells
    out: Optional[List[Any]] = None
    logical = False
    for index, cell in enumerate(cells):
        filled = _null_element_cell(name, cell)
        if filled is _LOGICAL_CELL:
            if booleans:
                raise _variable_logical_nulls_error(name)
            logical = True
            continue
        if filled is not cell:
            if out is None:
                out = list(cells)
            out[index] = filled
    # A whole null cell nulls every element of a fixed logical cell: only the
    # other cells' lengths say whether the column is ragged.
    if logical and len({_cell_length(c) for c in cells if not _is_null(c)}) > 1:
        raise _variable_logical_nulls_error(name)
    if out is None:
        return cells
    if isinstance(cells, np.ndarray):
        array = np.empty(len(out), dtype=object)
        array[:] = out
        return array
    return out


_LOGICAL_CELL = object()  # a cell of booleans with a null (null_element_cells)


def _cell_length(cell: Any) -> Optional[int]:
    """The length of a list, tuple or 1-D array cell; None for any other."""
    if isinstance(cell, (list, tuple)):
        return len(cell)
    if isinstance(cell, np.ndarray) and cell.ndim == 1:
        return int(cell.shape[0])
    return None


def _null_element_cell(name: str, cell: Any) -> Any:
    """One cell of :func:`null_element_cells`: *cell* with its null elements
    as NaN, *cell* itself when it has none (or holds no numbers), or
    ``_LOGICAL_CELL`` for booleans with a null."""
    if isinstance(cell, np.ma.MaskedArray):
        mask = np.ma.getmaskarray(cell)
        data = np.ma.getdata(cell)
        if not mask.any():
            return data
        if data.ndim != 1:
            return cell  # a cell of more dimensions: refused later
        if data.dtype.kind == "b":
            return _LOGICAL_CELL
        if data.dtype.kind not in "iufc":
            return cell
        return _nan_cell(name, data, mask)
    if isinstance(cell, np.ndarray):
        if cell.dtype != np.object_ or cell.ndim != 1:
            return cell
    elif not isinstance(cell, (list, tuple)):
        return cell
    nulls = [_is_null(x) or x is np.ma.masked for x in cell]
    if not any(nulls):
        return cell
    rest = [x for x, null in zip(cell, nulls) if not null]
    if any(isinstance(x, (bool, np.bool_)) for x in rest):
        return (
            _LOGICAL_CELL
            if all(isinstance(x, (bool, np.bool_)) for x in rest)
            else cell
        )
    if any(isinstance(x, (list, tuple, np.ndarray)) for x in rest):
        return cell  # a cell of more dimensions: refused later
    try:
        values = exact_integers(rest, np.asarray(rest), name) if rest else None
    except (TypeError, ValueError, OverflowError):
        return cell
    if values is not None and values.dtype.kind not in "iufc":
        return cell
    data = np.zeros(len(cell), dtype=np.float64 if values is None else values.dtype)
    mask = np.asarray(nulls, dtype=bool)
    if values is not None:
        data[~mask] = values
    return _nan_cell(name, data, mask)


def _rounded_cells_error(name: Any, wide: int) -> ValueError:
    return ValueError(
        f"column {name!r}: an integer variable-length cell with a null "
        f"is written as float64, the null as NaN, and float64 does not "
        f"hold {wide}; write the cell without its null, or cells of one "
        "length as a NumPy masked array"
    )


def _nan_cell(name: str, data: Any, mask: Any) -> Any:
    """1-D numeric *data* with NaN where *mask* is set: in its own dtype when
    floating-point or complex (the complex null is NaN in both parts), else
    float64, which must hold its integers exactly."""
    kind = data.dtype.kind
    if kind in "iu":
        values = data[~mask]
        if values.size and (int(values.max()) > 2**53 or int(values.min()) < -(2**53)):
            wide = next(int(v) for v in values if abs(int(v)) > 2**53)
            raise _rounded_cells_error(name, wide)
        out = data.astype(np.float64)
    else:
        out = data.astype(data.dtype, copy=True)
    out[mask] = complex(np.nan, np.nan) if kind == "c" else np.nan
    return out


def _logical_cell(item: Any) -> tuple[Any, tuple[int, ...], bool, bool] | None:
    """``(codes, shape, has_null, has_bool)`` of one list / array cell of
    booleans and nulls (any depth, one shape; codes 0 false, 1 true, 2
    null), or ``None`` when it holds anything else or is ragged."""
    if is_logical_nulls(item):
        carried = np.where(np.ma.getmaskarray(item), 2, item.filled(False))
        return carried.astype(np.uint8).ravel(), item.shape, bool(item.mask.any()), True
    if isinstance(item, np.ma.MaskedArray) and item.dtype == np.bool_:
        # A user's masked array: its masked elements are nulls.
        mask = np.ma.getmaskarray(item)
        carried = np.where(mask, 2, np.ma.getdata(item))
        return carried.astype(np.uint8).ravel(), item.shape, bool(mask.any()), True
    if isinstance(item, np.ndarray) and item.dtype == np.bool_:
        return item.astype(np.uint8).ravel(), item.shape, False, item.size > 0
    codes: list[int] = []
    has_null = has_bool = False

    def walk(node: Any) -> tuple[int, ...] | None:
        nonlocal has_null, has_bool
        if isinstance(node, np.ndarray) and node.ndim == 0:
            # An element of an array cell: a masked one is a null.
            node = None if node is np.ma.masked else node[()]
        if isinstance(node, (list, tuple, np.ndarray)):
            shape = None
            for child in node:
                inner = walk(child)
                if inner is None or shape not in (None, inner):
                    return None
                shape = inner
            return (len(node), *(shape or ()))
        if isinstance(node, (bool, np.bool_)):
            codes.append(int(node))
            has_bool = True
        elif _is_null(node):
            codes.append(2)
            has_null = True
        else:
            return None
        return ()

    shape = walk(item)
    if shape is None:
        return None
    return np.asarray(codes, dtype=np.uint8), shape, has_null, has_bool


def logical_with_nulls(value: Any, name: str = "?") -> Any:
    """A boolean column holding nulls as a :func:`logical_nulls` array, else None.

    ``value`` is a list / object array whose values are all booleans or
    nulls (``None``, ``pandas.NA``, NaN): scalars, or cells of one fixed
    shape (lists or bool arrays, any depth), where a null cell nulls every
    element. The result is ``(n, *cell shape)``; the native writers store its
    nulls as the FITS logical null (byte 0), as CFITSIO's
    ``fits_write_colnull`` does. Readers (torchfits, astropy, fitsio) read it
    back as ``False``.

    ``None`` -- the column is not this function's -- when there is no null,
    no boolean, or only whole cells of array values are null (a
    variable-length column's empty cells). A column of booleans and nulls
    mixed with other values, or with ragged cells holding null elements,
    raises a ``ValueError`` naming *name*. One pass over the values.
    """
    if isinstance(value, np.ndarray) and value.dtype != np.object_:
        return None
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) == 0:
        return None
    if not any(
        issubclass(t, (bool, np.bool_, list, tuple, np.ndarray))
        for t in set(map(type, value))
    ):
        return None  # no boolean and no cell: what the pass below finds
    scalars: list[int] = []
    cells: list[Any] = []  # (codes, shape) per vector cell, None per null cell
    any_bool = element_null = cell_null = other = False
    shapes: set[tuple[int, ...]] = set()
    for item in value:
        if is_tensor(item):
            item = tensor_array(item.detach().cpu())
        if isinstance(item, (bool, np.bool_)):
            scalars.append(int(item))
            any_bool = True
        elif _is_null(item):
            scalars.append(2)
            cells.append(None)
            cell_null = True
        elif isinstance(item, (list, tuple, np.ndarray)):
            found = _logical_cell(item)
            if found is None:
                other = True
                continue
            codes, shape, has_null, has_bool = found
            cells.append((codes, shape))
            shapes.add(shape)
            element_null |= has_null
            any_bool |= has_bool
        else:
            other = True
    vector = any(c is not None for c in cells)
    if not any_bool or not (cell_null or element_null):
        return None  # no nulls, or nothing says the column is boolean
    if vector and not element_null and not other:
        return None  # only whole cells null: a variable-length column
    n_scalars = len(value) - len(cells)
    if other or (vector and n_scalars):
        raise _boolean_nulls_error(name)
    if len(shapes) > 1:
        raise _variable_logical_nulls_error(name)
    if not vector:
        codes = np.asarray(scalars, dtype=np.uint8)
        return logical_nulls(codes == 1, codes == 2)
    (shape,) = shapes
    out = np.full((len(value), int(np.prod(shape))), 2, dtype=np.uint8)
    for row, cell in enumerate(cells):
        if cell is not None:
            out[row] = cell[0]
    out = out.reshape((len(value), *shape))
    return logical_nulls(out == 1, out == 2)


def encode_logical_nulls(table_dict: Dict[str, Any]) -> Dict[str, Any]:
    """*table_dict* with its boolean columns holding nulls encoded once (see
    :func:`logical_with_nulls`), before the writer checks and normalizes it."""
    out = dict(table_dict)
    for name, value in table_dict.items():
        encoded = logical_with_nulls(value, name)
        if encoded is not None:
            out[name] = encoded
    return out


def unwritable_columns_error(data: Dict[str, Any]) -> ValueError:
    """The error for a table that :func:`_can_use_cpp_table_writer` refuses."""
    from .._table.arrow_types import refusal

    for name, value in data.items():
        if not _can_use_cpp_table_writer({name: value}):
            return refusal(name, getattr(value, "dtype", type(value).__name__))
    return ValueError("a table needs at least one column")


def _can_use_cpp_table_writer(table_dict: Dict[str, Any]) -> bool:
    """Return True when all table columns can use the fast native writer.

    A boolean column with nulls is accepted (see :func:`logical_with_nulls`).
    """
    if not table_dict:
        return False

    for name, value in table_dict.items():
        if is_ragged(value) or logical_with_nulls(value, name) is not None:
            continue
        if is_tensor(value):
            if value.dim() > 2:
                return False
            if value.is_complex():
                if value.dtype not in {torch.complex64, torch.complex128}:
                    return False
                continue
            if value.dtype not in {
                torch.bool,
                torch.uint8,
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
                torch.float32,
                torch.float64,
            }:
                return False
            continue

        if isinstance(value, (list, tuple)):
            try:
                arr = np.asarray(value)
            except ValueError:
                arr = np.asarray(value, dtype=object)
            if arr.dtype != np.object_:
                value = arr
            else:
                if not _vla_column_items_ok(value):
                    return False
                continue

        if not isinstance(value, np.ndarray):
            return False
        if value.ndim > 2:
            return False
        if np.iscomplexobj(value):
            if value.dtype not in (np.complex64, np.complex128):
                return False
            continue
        if value.dtype == np.object_:
            if value.ndim == 1 and _vla_column_items_ok(value):
                continue
            return False
        if value.dtype.kind in {"U", "S"}:
            continue
        kind = value.dtype.kind
        itemsize = value.dtype.itemsize
        if kind == "b":
            continue
        if kind == "u" and itemsize == 1:
            continue
        if kind == "i" and itemsize in (1, 2, 4, 8):
            continue
        if kind == "f" and itemsize in (4, 8):
            continue
        return False

    return True


def _normalize_vla_item(item: Any) -> np.ndarray:
    """Normalize a single VLA item."""
    if is_tensor(item):
        t = item.detach()
        if t.device.type != "cpu":
            t = t.cpu()
        if t.dim() == 0:
            t = t.reshape(1)
        out = np.ascontiguousarray(tensor_array(t))
    elif isinstance(item, np.ndarray):
        out = np.ascontiguousarray(item)
    elif item is None:
        return np.asarray([], dtype=np.float32)
    elif isinstance(item, (str, bytes, np.str_, np.bytes_)):
        raise ValueError(
            "VLA columns accept numeric/bool/complex array items, not strings; "
            "mixed string/array columns are not writable"
        )
    else:
        out = np.asarray(item)
        if out.ndim == 0:
            out = out.reshape(1)
        out = np.ascontiguousarray(out)
    if not out.flags.writeable:
        out = out.copy()
    return out


def typed_list_column(name: str, value: Any) -> Any:
    """List or tuple column *value* typed as the writers store it.

    A list of numbers is the NumPy array it makes (``numpy.asarray``), with
    its integers typed exactly (:func:`exact_integers`): ``[1, 2**64 - 1]``
    is uint64, not a float64 that rounds 2**64 - 1. A list of Python-list
    cells (a variable-length column) has those cells typed together, so
    ``[[1.5, 2], [3, 4]]`` is two float64 cells and ``[[], [7]]`` two int64
    ones (each cell typed alone, their dtypes differed and the write was
    refused). Any other value comes back as given: strings, and nulls among
    the numbers (:func:`null_marked_column`), take their own paths.
    """
    if (
        isinstance(value, np.ndarray)
        and value.dtype == np.object_
        and value.ndim == 1
        and _has_array_cells(value)
    ):
        return _typed_cells(name, value)  # a pandas, polars or Arrow list column
    numbers = list_array(value)
    if numbers is not None:
        return numbers
    if not isinstance(value, (list, tuple)) or not value:
        return value
    probe = next((x for x in value if x is not None), None)
    if probe is None or isinstance(probe, (str, bytes, np.str_, np.bytes_)):
        return value
    if _has_array_cells(value):
        return _typed_cells(name, value)
    try:
        arr = np.asarray(value)
    except (TypeError, ValueError, OverflowError):
        return value
    if arr.dtype.kind not in "biufcO":
        return value
    arr = exact_integers(value, arr, name)
    return arr if arr.dtype.kind in "biufc" else value


def _cell_dtype(cell: Any) -> Any:
    """The numpy dtype of an array, tensor or NumPy scalar cell; None for
    any other cell, and for a tensor dtype numpy has not (bfloat16)."""
    if not (is_tensor(cell) or isinstance(cell, (np.ndarray, np.generic))):
        return None
    try:
        return np.dtype(dtype_name(cell))
    except TypeError:
        return None


def _exact_cells_dtype(name: str, cells: List[Any]) -> Any:
    """int64 when it holds every value of integer *cells* (arrays), else
    uint64; ValueError naming the column when neither does (NumPy makes
    int64 and uint64 cells float64, rounding them)."""
    filled = [cell for cell in cells if cell.size]
    low = min((int(cell.min()) for cell in filled), default=0)
    high = max((int(cell.max()) for cell in filled), default=0)
    if INT64_MIN <= low and high <= INT64_MAX:
        return np.dtype(np.int64)
    if 0 <= low and high <= UINT64_MAX:
        return np.dtype(np.uint64)
    raise integer_range_error(name, low, high)


def cell_shape_error(name: str, index: int, shape: Any) -> ValueError:
    """The error for variable-length cell *index* of column *name* that is
    not 1-D: of *shape*, or nested lists of different lengths (*shape*
    None). FITS stores a variable-length cell as a flat run of values, with
    no shape of its own."""
    what = (
        "is nested lists of different lengths"
        if shape is None
        else (f"has shape {tuple(shape)}")
    )
    return ValueError(
        f"column {name!r}: cell {index} {what}, and a variable-length cell is "
        "1-D; flatten the cells, or give cells of one shape as one "
        "(rows, ...) array"
    )


def _uniform_numpy_cells(cells: Any) -> Any:
    """The dtype that every cell of *cells* -- a 1-D numpy array, or None
    -- shares (``object`` when every cell is None); None when a cell is
    anything else, or the dtypes differ."""
    shared = None
    for cell in cells:
        if cell is None:
            continue
        if type(cell) is not np.ndarray or cell.ndim != 1:
            return None
        if shared is None:
            shared = cell.dtype
        elif cell.dtype != shared:
            return None
    return np.dtype(object) if shared is None else shared


def _typed_by_first_cell(value: Any, cells: List[Any], dtype: Any) -> Any:
    """*value*, whose *cells* are arrays or tensors of one *dtype* or None. If none of
    them has a number and the first is None, the others are what types the column: an
    empty array takes the place of None, from which the writer would make a ``1PE``."""
    if not cells or cells[0] is not None or dtype == np.object_:
        return value
    if any(cell is not None and len(cell) for cell in cells):
        return value
    return [np.empty(0, dtype=dtype) for _ in cells]


def _typed_cells(name: str, value: Any) -> Any:
    """The cells of variable-length column *value* (a list, tuple or 1-D
    object array with an array, tensor, list or tuple cell) as 1-D arrays of
    one dtype, as every writer stores them; *value* as given when its cells
    already are, or when one is not numbers (a string), which the writers
    refuse or take on their own paths.

    Python-list and tuple cells, and Python numbers, are typed together by
    their numbers, as a list column is (integers exactly). Array, tensor and
    NumPy-scalar cells keep their dtype when they all share it. Cells of
    different dtypes take NumPy's promotion of them (``numpy.result_type``),
    except that integer cells stay integers: int64 when it holds them all,
    else uint64, else ``ValueError`` (NumPy makes int64 and uint64 cells
    float64). A number is a cell of one value, None an empty cell. A cell
    of more than one dimension raises ``ValueError`` naming the column: a
    variable-length cell is 1-D (insert_column flattened it, and the other
    writers refused it as a column type they do not take).
    """
    items = list(value)
    if (dtype := _uniform_numpy_cells(items)) is not None:
        # the common case, kept to one cheap pass
        return _typed_by_first_cell(value, items, dtype)
    given, filled = items, null_element_cells(name, items)
    if filled is not items:
        value = items = filled
    numbers: List[Any] = []
    dtypes: List[Any] = []
    flat = True  # every cell an array or tensor, 1-D, of one dtype
    for cell in items:
        if cell is None:
            continue
        if isinstance(cell, (list, tuple)):
            numbers.extend(leaves([cell]))
            flat = False
            continue
        if isinstance(cell, (bool, int, float, complex)):
            numbers.append(cell)
            flat = False
            continue
        dtype = _cell_dtype(cell)
        if dtype is None or dtype.kind not in "biufc":
            return value
        if (cell.dim() if is_tensor(cell) else np.ndim(cell)) != 1:
            flat = False
        if dtypes and dtype != dtypes[0]:
            flat = False
        dtypes.append(dtype)
    if flat:
        return _typed_by_first_cell(value, items, dtypes[0]) if dtypes else value
    number_dtype = None  # the dtype the Python numbers are typed to
    if numbers:
        try:
            arr = np.asarray(numbers)
        except (TypeError, ValueError, OverflowError):
            return value
        if arr.dtype.kind not in "biufcO":
            return value
        exact = exact_integer_dtype(numbers, arr, name)
        number_dtype = arr.dtype if exact is None else exact
        if number_dtype.kind not in "biufc":
            return value
        dtypes.append(number_dtype)
    if not dtypes:
        return value  # None and empty cells only
    common = np.result_type(*dtypes)

    cells: List[Any] = []
    for index, cell in enumerate(items):
        if cell is None:
            cells.append(None)
            continue
        if is_tensor(cell):
            cell = tensor_array(cell)
        # Python numbers as typed together: alone, NumPy makes [1, 2**64 - 1]
        # float64 (stored as [1, 0]) and [1.5, 2**64] an object array.
        number = isinstance(cell, (list, tuple, bool, int, float, complex))
        try:
            arr = np.asarray(cell, dtype=number_dtype if number else None)
        except ValueError:  # a ragged nested cell
            raise cell_shape_error(name, index, None) from None
        if arr.dtype == np.object_:
            raise cell_shape_error(name, index, None)
        if arr.ndim > 1:
            raise cell_shape_error(name, index, arr.shape)
        cells.append(arr.reshape(-1))
    if filled is not given and common == np.float64:
        # The nulls of other cells make float64 of the integers of this one.
        for cell in cells:
            if cell is not None and cell.dtype.kind in "iu" and cell.size:
                for wide in (int(cell.max()), int(cell.min())):
                    if abs(wide) > 2**53:
                        raise _rounded_cells_error(name, wide)
    if common.kind in "fc" and all(dtype.kind in "biu" for dtype in dtypes):
        common = _exact_cells_dtype(name, [c for c in cells if c is not None])
    if common.kind == "c":
        cells = _complex_cells(cells, "C" if common.itemsize == 8 else "M")
    try:
        cells = [None if c is None else c.astype(common, copy=False) for c in cells]
    except (TypeError, ValueError, OverflowError):
        return value
    if isinstance(value, np.ndarray):
        out = np.empty(len(cells), dtype=object)
        for index, cell in enumerate(cells):
            out[index] = cell
        return out
    return cells


def _normalize_list_sequence(items: list[Any]) -> Any:
    """Normalize a list or tuple sequence."""
    if not items:
        return np.asarray(items)
    if set(map(type, items)) == {str}:
        return list(items)
    has_str = any(isinstance(item, (str, bytes, np.str_, np.bytes_)) for item in items)
    has_array = any(
        isinstance(item, (list, tuple, np.ndarray)) or is_tensor(item) for item in items
    )
    if has_str and has_array:
        raise ValueError(
            "Mixed string and array items in one table column are not writable"
        )
    if has_str:
        return [_decode_col_string(item) for item in items]
    if has_array or all(item is None for item in items):
        return [_normalize_vla_item(item) for item in items]
    return np.asarray(items)


class _FixedWidthStrings:
    """A 1-D ASCII numpy string column for the native table writer.

    ``_fits_fixed_bytes`` is a ``(rows, itemsize)`` uint8 view of the cells
    (trailing NULs are padding, as in numpy), so ``write_table_hdu`` packs
    the rows without a Python ``str`` -- and a ``std::string`` -- per cell.
    ``tolist()`` is the list of ``str`` the generic string path takes.
    """

    __slots__ = ("_array", "_fits_fixed_bytes")

    def __init__(self, array: np.ndarray):
        self._array = array
        self._fits_fixed_bytes = array.view(np.uint8).reshape(
            array.shape[0], array.dtype.itemsize
        )

    def __len__(self) -> int:
        return int(self._array.shape[0])

    @property
    def width(self) -> int:
        return int(self._array.dtype.itemsize)

    def tolist(self) -> list[str]:
        values: list[str] = self._array.astype(str).tolist()
        return values

    def str_lengths(self) -> np.ndarray:
        return np.char.str_len(self._array)


def _fixed_width_strings(value: np.ndarray) -> Optional[_FixedWidthStrings]:
    """``value`` as fixed-width ASCII bytes, or None for the generic path
    (non-ASCII text keeps raising the error it always raised)."""
    if not has_numpy() or value.ndim != 1 or value.dtype.itemsize == 0:
        return None
    if value.dtype.kind == "U":
        # numpy casts U to S one cell at a time (about 110 ns a cell, most of
        # a 2000-row write): an ASCII cell is its UCS-4 code units, each
        # narrowed to a byte, NUL padding included.
        units = np.ascontiguousarray(value).view(
            np.dtype(np.uint32).newbyteorder(value.dtype.byteorder)
        )
        if units.size and int(units.max()) >= 128:
            return None
        return _FixedWidthStrings(
            units.astype(np.uint8).view(f"S{value.dtype.itemsize // 4}")
        )
    value = np.ascontiguousarray(value)
    if value.size and int(value.view(np.uint8).max()) >= 128:
        return None
    return _FixedWidthStrings(value)


def _normalize_ndarray_column(value: np.ndarray, *, fixed_strings: bool = False) -> Any:
    """Normalize an ndarray column.

    ``fixed_strings``: return ASCII ``S``/``U`` columns as
    :class:`_FixedWidthStrings` (only ``write_table_hdu`` takes them).
    """
    if value.dtype == np.object_:
        if value.ndim == 1 and _only_text_types(value):
            if all(t is str for t in set(map(type, value))):
                return value.tolist()  # what _decode_col_string gives each
            return [_decode_col_string(x) for x in value]
        return [_normalize_vla_item(item) for item in value]
    if value.dtype.kind in {"U", "S"}:
        fixed = _fixed_width_strings(value) if fixed_strings else None
        return fixed if fixed is not None else value.astype(str).tolist()
    if not value.flags.writeable:
        return np.ascontiguousarray(value).copy()
    return np.ascontiguousarray(value)


def _convention_storage(value: Any) -> tuple[Any, str, int] | None:
    """An int8 / uint16 / uint32 / uint64 tensor or numpy array as the stored
    codes of its offset convention, with their code and offset; None for any
    other value.

    ``value - offset`` in the code's dtype is a sign-bit flip (int8 goes to
    unsigned bytes: FITS has no signed-byte code): one output buffer, no
    widened temporaries.
    """
    if not (is_tensor(value) or isinstance(value, np.ndarray)):
        return None
    convention = dtype_convention(value.dtype)
    if convention is None:
        return None
    code, offset = convention
    if is_tensor(value):
        stored = getattr(torch, CODE_DTYPE[code])
        return value.detach().contiguous().view(stored) ^ -offset, code, offset
    dtype = np.dtype(CODE_DTYPE[code])
    raw = np.ascontiguousarray(value).view(dtype) ^ dtype.type(-offset)
    return raw, code, offset


def _ascii_signed_integer_column(name: str, value: Any) -> Any | None:
    """An int8/uint16/uint32/uint64 column in a signed dtype that holds its
    values, for an ASCII table (``ascii_integer_storage``); None for any
    other column."""
    if not (is_tensor(value) or isinstance(value, np.ndarray)):
        return None
    dtype = dtype_name(value)
    storage = ascii_integer_storage(dtype)
    if storage is None or storage[0] == dtype:
        return None
    if is_tensor(value):
        value = tensor_array(value)
    # No uint64 value past int64 reaches here: _check_ascii_table_columns
    # refuses those past ASCII_INT_EXACT.
    return value.astype(storage[0])


def _convention_vla_storage(value: Any) -> tuple[Any, str, int] | None:
    """Variable-length int8 / uint16 / uint32 / uint64 cells (whatever form
    they come in, see ``convention_cells``) as the stored codes of their
    dtype's offset convention, as a fixed-width column of that dtype stores
    them, with the code and offset; None for any other column."""
    if is_ragged(value):
        joined = _convention_storage(value.values)
        if joined is None:
            return None
        stored, code, offset = joined
        return value.with_values(stored), code, offset
    found = convention_cells(value)
    if found is None:
        return None
    cells, (code, offset) = found
    dtype = np.dtype(CODE_DTYPE[code])
    flip = dtype.type(-offset)
    return [cell.view(dtype) ^ flip for cell in cells], code, offset


def _unsigned_table_tform(value: Any, code: str) -> str:
    """Infer a TFORM repeat for an unsigned column that was converted to signed storage."""
    if is_tensor(value):
        if value.dim() <= 1:
            repeat = 1
        else:
            repeat = 1
            for size in value.shape[1:]:
                repeat *= int(size)
        return code if repeat == 1 else f"{repeat}{code}"

    arr = np.asarray(value)
    if arr.ndim <= 1:
        repeat = 1
    else:
        repeat = int(np.prod(arr.shape[1:]))
    return code if repeat == 1 else f"{repeat}{code}"


_SCHEMA_NUMERIC_FIELDS = {
    "null": "TNULL",
    "tnull": "TNULL",
    "bscale": "TSCAL",
    "tscal": "TSCAL",
    "bzero": "TZERO",
    "tzero": "TZERO",
}


def _validate_schema_numerics(
    name: str, meta: Dict[str, Any], *, ascii_table: bool = False
) -> None:
    """Reject a non-numeric TNULL/TSCAL/TZERO before the native writer sees it.

    ``null``/``tnull`` must be an integer (or an integer string, as header
    cards give it) within int64, or within uint64 when it is a value of an
    unsigned column (:func:`_check_stored_tnull` checks the stored card once
    the column's layout is known); in an ASCII table (*ascii_table*) it may
    be any string, the text of a null field. ``bscale``/``bzero`` must be a
    number or a numeric string. The native writer only raised an unnamed
    RuntimeError.
    """
    import numbers

    for field, card in _SCHEMA_NUMERIC_FIELDS.items():
        if field not in meta or meta[field] is None:
            continue
        value = meta[field]
        what = f"{field}={value!r} ({card}) for column {name!r}"
        if isinstance(value, bool):
            raise ValueError(f"{what} must be a number, not a bool")
        if card == "TNULL" and ascii_table and isinstance(value, str):
            continue
        if card == "TNULL":
            parsed: Any = None
            if isinstance(value, numbers.Integral):
                parsed = int(value)
            elif isinstance(value, numbers.Real) and float(value).is_integer():
                parsed = int(float(value))
            elif isinstance(value, str):
                try:
                    parsed = int(value.strip())
                except ValueError:
                    parsed = None
            if parsed is None:
                raise ValueError(f"{what} must be an integer")
            if not INT64_MIN <= parsed < 2**64:
                raise ValueError(f"{what} is outside the 64-bit integer range")
        else:
            try:
                ok = isinstance(value, (numbers.Real, str)) and math.isfinite(
                    float(value)
                )
            except ValueError:
                ok = False
            if not ok:
                raise ValueError(f"{what} must be a finite number")


def _check_stored_tnull(
    name: str, meta: Dict[str, Any], *, ascii_table: bool = False, value: Any = None
) -> None:
    """Reject a TNULL card value outside int64 (the native card type), and,
    in a binary table, a TNULL for a column that is not an integer one --
    by its ``format`` in *meta*, else by its *value*'s dtype: its null is
    NaN (floating point, complex), the logical null, or none (string, bit),
    and a ``TNULLn`` on it is not FITS (``torchfits verify --strict`` flags
    it; 1.4.0 wrote one).

    Runs after unsigned-convention columns moved their TNULL to the stored
    domain, so only a value no column dtype can hold is left to fail here.
    An ASCII table's string TNULL is text (*ascii_table*): written as given.
    """
    from ..fits_schema import NON_INTEGER_TFORM_CODES, parse_tform

    for key in ("null", "tnull"):
        value_ = meta.get(key)
        if value_ is None or ascii_table:
            continue
        tform = meta.get("format", meta.get("tform"))
        if tform is not None:
            integer = (
                parse_tform(str(tform)).code or ""
            ) not in NON_INTEGER_TFORM_CODES
        else:
            integer = _column_dtype_kind(value) not in ("f", "c", "b", "U", "S")
        if not integer:
            raise ValueError(
                f"{key}={value_!r} (TNULL) for column {name!r}: only an integer "
                "column has a TNULL (a floating-point column's null is NaN)"
            )
    for key in ("null", "tnull"):
        value = meta.get(key)
        if value is None or (ascii_table and isinstance(value, str)):
            continue
        stored = int(str(value).strip()) if isinstance(value, str) else int(value)
        if not INT64_MIN <= stored <= INT64_MAX:
            raise ValueError(
                f"{key}={value!r} (TNULL) for column {name!r} is outside the "
                "64-bit integer range"
            )


def _column_dtype_kind(value: Any) -> Optional[str]:
    """The dtype kind (``i``, ``f``, ``b``, ``U``...) of a column value -- a
    NumPy array or a tensor -- None for any other (a list: not settled)."""
    if is_tensor(value):
        if value.is_floating_point():
            return "f"
        if value.is_complex():
            return "c"
        return "b" if str(value.dtype) == "torch.bool" else "i"
    if isinstance(value, np.ndarray):
        return str(value.dtype.kind)
    return None


def _stored_tnull(name: str, tnull: Any, code: str, offset: int) -> int:
    """Stored TNULL of a column written as ``value - offset`` in TFORM *code*.

    ``TNULLn`` is compared with the raw stored integer, before ``TZEROn``
    (FITS standard). The schema gives it in the column's own value domain, as
    the data is, so it moves by the same offset (``TNULL = value - TZERO``).
    """
    low, high = shifted_range(code, offset)
    value = int(tnull)
    if not low <= value <= high:
        raise ValueError(
            f"TNULL {tnull!r} for column '{name}' is outside the column's "
            f"value range [{low}, {high}]"
        )
    return value - offset


def _string_column_width(value: Any) -> Optional[int]:
    """Character width of a 1-D numpy 'S'/'U' column's dtype, else None.

    The dtype is the declared width: ``np.array(['ab', 'c'], dtype='S3')``
    is a 3-character column even though no cell uses all 3 characters, and
    a 0-row column has no cell to infer from at all.
    """
    if not (
        isinstance(value, np.ndarray)
        and value.dtype.kind in {"U", "S"}
        and value.ndim == 1
    ):
        return None
    chars = int(value.dtype.itemsize) // (4 if value.dtype.kind == "U" else 1)
    return max(1, chars)


def _warn_clipped_string_columns(
    data: Dict[str, Any],
    schema: Optional[Dict[str, Any]],
) -> None:
    """Warn when a string value is longer than its column's schema width.

    CFITSIO clips such a value to the ``TFORM`` width (``'3A'`` binary,
    ``'A3'`` ASCII). The row mutations already warn when they clip; the
    whole-table writers (``table.write`` with ``schema=``, ``insert_column`` /
    ``replace_column`` with ``format=``, the first streamed batch) clipped
    silently. ``data`` is the normalized payload (string columns are
    lists of ``str``).
    """
    from ..fits_schema import parse_tform

    if not schema:
        return
    for name, value in data.items():
        fixed = isinstance(value, _FixedWidthStrings)
        if not (fixed or isinstance(value, list)) or not len(value):
            continue
        meta = schema.get(name) or {}
        tform = meta.get("format") or meta.get("tform")
        if not tform:
            continue
        info = parse_tform(str(tform))
        if info.vla or info.code != "A":
            continue
        width = info.repeat
        if fixed and value.width <= width:
            continue
        if fixed:
            clipped = int((value.str_lengths() > width).sum())
        else:
            clipped = sum(
                1 for text in value if isinstance(text, str) and len(text) > width
            )
        if clipped:
            warn_caller(
                f"Column '{name}' has width {width}: "
                f"{clipped} value(s) were silently clipped to fit. "
                "Shorten values or widen the column to silence.",
            )


def _ascii_integer_tform(dtype: Any) -> str:
    """The ``Iw`` field an integer column of *dtype* is written in, in an
    ASCII table (:func:`ascii_integer_storage`)."""
    storage = ascii_integer_storage(np.dtype(dtype).name)
    return "I20" if storage is None else storage[1]


def _ascii_tnull_text(value: Any) -> str:
    """The text an ASCII table's ``TNULLn`` card holds for *value*: CFITSIO
    drops a string's trailing blanks (its leading ones are part of it)."""
    import numbers

    if isinstance(value, str):
        return value.rstrip(" ")
    if isinstance(value, numbers.Integral):
        return str(int(value))
    return str(value)


def dtype_of_nulls(dtype: Any, meta: Any) -> Any:
    """The dtype among whose values one for the nulls of an integer column (of
    *dtype*) is picked: that of the binary integer format which the schema entry
    *meta* gives it when that is narrower. A null picked as an int64 value, such
    as ``-2**63``, did not fit a ``schema={"N": {"format": "I"}}`` column."""
    from .._int_codes import CODE_DTYPE
    from ..fits_schema import parse_tform

    tform = _schema_format(meta)
    if dtype.kind != "i" or tform is None:
        return dtype
    info = parse_tform(str(tform))
    code = (info.code or "").upper()
    if info.vla or code not in CODE_DTYPE:
        return dtype
    stored = np.dtype(CODE_DTYPE[code])
    return stored if stored.itemsize < dtype.itemsize else dtype


def pick_integer_tnull(
    values: Any, dtype: Any, *, width: Optional[int] = None
) -> Optional[int]:
    """The ``TNULL`` a writer gives an integer column with nulls that has
    none, whose other values are *values* (an array of integer *dtype*): the
    first of the dtype's most negative value (its largest for an unsigned
    dtype), its other extreme, and its smallest value, that no value holds.
    None when the values hold every value of the dtype, which only an 8- or
    16-bit column can.

    *width* is the field of an ASCII-table column (``Iw``), whose ``TNULLn``
    is text: the pick is then among the values whose text fits the field
    and that the field reads as (:func:`fits_schema.ascii_field_range`), and
    passes over a value whose text begins a value's full-width field, which
    CFITSIO reads as null (it takes ``TNULLn`` for a prefix: ``'1'`` makes
    ``199`` in an ``I3`` field null). None when no such value is free.
    """
    info = np.iinfo(dtype)
    dtype = info.dtype
    values = np.asarray(values)
    if values.dtype != dtype:
        values = values.astype(dtype)
    lo, hi = int(info.min), int(info.max)
    if width is not None:
        field_lo, field_hi = ascii_field_range(width)
        lo = max(lo, field_lo, 1 - 10 ** (width - 1))
        hi = min(hi, field_hi, 10**width - 1)
        if lo > hi:
            return None

    def holds(a: int, b: int) -> bool:
        # Whether a value lies in [a, b] (taken within the dtype).
        a, b = max(a, int(info.min)), min(b, int(info.max))
        if a > b or not values.size:
            return False
        return bool(((values >= dtype.type(a)) & (values <= dtype.type(b))).any())

    def begins_a_field(v: int) -> bool:
        # Whether *v*'s text begins the full-width field of a value.
        digits = width - len(str(v)) if width is not None else 0
        if digits <= 0 or v == 0:
            return False
        scale = 10**digits
        if v < 0:
            return holds(v * scale - (scale - 1), v * scale)
        return holds(v * scale, v * scale + scale - 1)

    for v in (hi, lo) if info.min == 0 else (lo, hi):
        if not holds(v, v) and not begins_a_field(v):
            return v
    # Both ends are held: the smallest value no value holds. Runs of held
    # values are skipped whole (*ends*: the index each run ends at).
    used = np.unique(values)
    ends = np.flatnonzero(used[1:] - 1 != used[:-1])
    v = lo
    while v <= hi:
        i = int(np.searchsorted(used, dtype.type(v)))
        if i < used.size and int(used[i]) == v:
            k = int(np.searchsorted(ends, i))
            v = int(used[ends[k] if k < ends.size else used.size - 1]) + 1
        elif begins_a_field(v):
            v += 1
        else:
            return v
    return None


def null_float(dtype: Any) -> Any:
    """The null of a floating-point or complex *dtype*: NaN, and in a complex
    one NaN in both parts (``nan+nanj``), as the row mutations write it; a
    complex NaN with one finite part (``nan+0j``, what ``np.nan`` gives a
    complex array) reads back as a value with a finite part."""
    if np.dtype(dtype).kind == "c":
        return complex(np.nan, np.nan)
    return np.nan


def filled_float_nulls(marked: Any) -> Any:
    """Masked floating-point or complex array *marked* as a plain array with
    its masked elements the column's null (:func:`null_float`); its data is
    copied, never written."""
    filled = np.array(marked.data, copy=True)
    filled[np.ma.getmaskarray(marked)] = null_float(filled.dtype)
    return filled


def null_only_rows(value: Any) -> int:
    """The rows of *value* when it is a column of nulls only with no type of
    its own: a list, tuple or 1-D object array of ``None`` and
    ``pandas.NA`` (as an Arrow ``null``, a polars ``Null`` and a pandas
    ``object`` column of them arrive); 0 for any other value. A NaN is a
    float, so ``[nan, None]`` is typed by it."""
    if isinstance(value, np.ndarray):
        if value.dtype != np.object_ or value.ndim != 1:
            return 0
        items: Any = value.tolist()
    elif isinstance(value, (list, tuple)):
        items = value
    else:
        return 0
    for item in items:
        if item is not None and type(item).__name__ != "NAType":
            return 0
    return len(items)


# The dtype a column of each binary TFORM code is written from.
_FORMAT_NULL_DTYPES = {
    "B": "uint8",
    "I": "int16",
    "J": "int32",
    "K": "int64",
    "E": "float32",
    "D": "float64",
    "C": "complex64",
    "M": "complex128",
}


def nulls_for_format(
    name: str, rows: int, tform: Any, *, ascii_table: bool = False
) -> Any:
    """*rows* null cells of a column of format *tform*, in the form the
    writers store as that column's nulls: NaN in a floating-point or
    complex column, masked integers (stored as the column's ``TNULLn``),
    logical nulls, blank strings, or null variable-length cells (``None``,
    which the column's own layout types). With no format (*tform* None),
    blank one-character strings: nothing says what a column of nulls only
    holds. A bit column (``X``) has no null, so it is refused. None for a
    format this cannot read, which the writer then refuses."""
    if tform is None:
        return np.full(rows, "", dtype="U1")
    text = str(tform).strip().upper()
    if ascii_table:
        letter = text[:1]
        if letter == "A":
            return np.full(rows, "", dtype="U1")
        if letter == "I":
            return np.ma.MaskedArray(
                np.zeros(rows, np.int64), mask=np.ones(rows, dtype=bool)
            )
        if letter in ("F", "E", "D"):
            return np.full(rows, np.nan)
        return None
    info = parse_tform(text)
    code = info.code or ""
    if info.vla:
        return [None] * rows
    if code == "A":
        return np.full(rows, "", dtype="U1")
    if code == "X":
        raise ValueError(
            f"Column '{name}' of FITS format '{str(tform).strip()}' has no null "
            "for its null values; nothing was written"
        )
    shape = (rows,) if info.repeat == 1 else (rows, info.repeat)
    if code == "L":
        return logical_nulls(np.zeros(shape, bool), np.ones(shape, bool))
    dtype = _FORMAT_NULL_DTYPES.get(code)
    if dtype is None:
        return None
    if code in ("E", "D", "C", "M"):
        return np.full(shape, null_float(dtype), dtype=dtype)
    return np.ma.MaskedArray(np.zeros(shape, dtype), mask=np.ones(shape, dtype=bool))


def typed_null_column(
    name: str, value: Any, meta: Optional[Dict[str, Any]], *, ascii_table: bool
) -> Any:
    """Column *value* as the nulls of its format (:func:`nulls_for_format`,
    the ``format``/``tform`` of its schema entry *meta*) when it holds
    nulls only and has no type of its own (:func:`null_only_rows`); any
    other value unchanged. ``[None, None]`` under ``format='J'`` was
    written as zeros, and with no format as variable-length cells
    (``1PE``) by a list and as blanks (``1A``) by an object array."""
    rows = null_only_rows(value)
    if not rows:
        return value
    meta = meta or {}
    nulls = nulls_for_format(
        name, rows, meta.get("format", meta.get("tform")), ascii_table=ascii_table
    )
    return value if nulls is None else nulls


def null_marked_column(value: Any, name: Optional[str] = None) -> Any:
    """Column *value* as a NumPy masked array when it marks null cells the
    writers store as nulls: a masked array, a list / object array of
    numbers (real or complex) with ``None`` or ``pandas.NA`` among them (0
    under the mask; integers typed exactly, :func:`exact_integer_dtype`),
    or one of strings
    with ``None``, ``pandas.NA`` or NaN among them (how pandas marks a
    missing string; blank under the mask). Any other value comes back as
    given (booleans with nulls are logical nulls:
    :func:`logical_with_nulls`). *name* is the column an error names."""
    if isinstance(value, np.ma.MaskedArray):
        return value
    if isinstance(value, np.ndarray):
        if value.dtype != np.object_ or value.ndim != 1:
            return value
        items = value.tolist()
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        return value
    if (rest := _without_masked_constants(items)) is not items:
        items = value = rest
    if not _may_mark_nulls(items) or _has_array_cells(items):
        return value
    text = _null_marked_text(items)
    if text is not None:
        return text
    nulls = [x is None or type(x).__name__ == "NAType" for x in items]
    if not any(nulls) or all(nulls):
        return value
    import numbers

    rest = [x for x, null in zip(items, nulls) if not null]
    # Complex numbers as the real ones: [1+2j, None] was refused where
    # [1.5, None] was written.
    if any(isinstance(x, (bool, np.bool_)) for x in rest) or not all(
        isinstance(x, numbers.Complex) for x in rest
    ):
        return value
    filled = [0 if null else x for x, null in zip(items, nulls)]
    try:
        data = np.asarray(filled)
    except (TypeError, ValueError, OverflowError):
        return value
    # [2**63 + 1, None] went to float64, rounding the value.
    exact = exact_integer_dtype(rest, data, name)
    if exact is not None:
        data = np.array(filled, dtype=exact)
    if data.dtype.kind not in "iufc":
        return value
    return np.ma.MaskedArray(data, mask=np.asarray(nulls, dtype=bool))


def _without_masked_constants(items: list[Any]) -> list[Any]:
    """*items* with None for each ``numpy.ma.masked``, which ``list()`` of a
    masked array has: NumPy makes NaN of it, and rounds the integers beside it."""
    if not any(t.__name__ == "MaskedConstant" for t in set(map(type, items))):
        return items
    return [None if x is np.ma.masked else x for x in items]


def _may_mark_nulls(items: list[Any]) -> bool:
    """Whether *items* can mark a null cell for :func:`null_marked_column`:
    it holds None or ``pandas.NA``, or a float (NaN) among strings. One
    pass over the items' types, in C: a long list of numbers or of strings
    went through three Python loops per write."""
    types = set(map(type, items))
    if type(None) in types or any(t.__name__ == "NAType" for t in types):
        return True
    return any(issubclass(t, float) for t in types) and any(
        issubclass(t, (str, bytes)) for t in types
    )


def _null_marked_text(items: list[Any]) -> Any:
    """*items*, strings (all ``str`` or all ``bytes``) with nulls among them
    (:func:`_is_null`), as a masked string array blank under the mask; None
    for any other list. A NaN is no string, so it is null here."""
    nulls = [_is_null(x) for x in items]
    if not any(nulls) or all(nulls):
        return None
    rest = [x for x, null in zip(items, nulls) if not null]
    if all(isinstance(x, (str, np.str_)) for x in rest):
        fill: Any = ""
    elif all(isinstance(x, (bytes, np.bytes_)) for x in rest):
        fill = b""
    else:
        return None
    data = np.asarray([fill if null else x for x, null in zip(items, nulls)])
    return np.ma.MaskedArray(data, mask=np.asarray(nulls, dtype=bool))


def _is_masked_text(value: Any) -> bool:
    """*value* is a masked array of strings (``U`` or ``S``)."""
    return isinstance(value, np.ma.MaskedArray) and value.dtype.kind in "US"


def _float64_holds(values: Any) -> bool:
    """Whether float64 holds every integer of *values* exactly."""

    if values.size == 0:
        return True
    return max(abs(int(values.min())), abs(int(values.max()))) <= 2**53


def _binary_null_cells(
    table_dict: Dict[str, Any], schema: Dict[str, Dict[str, Any]]
) -> tuple[Dict[str, Any], bool]:
    """The null-marked cells of a binary-table write (:func:`null_marked_column`),
    as the stored forms every reader reads as nulls.

    A floating-point or complex cell becomes NaN, a boolean one a logical
    null, a string one blank. An integer column with nulls takes the
    schema's ``null``/``tnull`` at them; without one it is widened to
    float64 with NaN, as an Arrow integer column with nulls always was,
    under a floating-point schema format (:func:`float_format_code`) or
    when float64 holds its values, and otherwise -- or for vector and N-D
    cells, which keep their TFORM -- it gets a ``tnull`` in *schema*, as
    ``table.writer`` picks one (:func:`pick_integer_tnull`). Returns the
    columns and whether any changed.
    """
    out = dict(table_dict)
    changed = False
    for name, raw in table_dict.items():
        value = null_marked_column(raw, str(name))
        if not isinstance(value, np.ma.MaskedArray) or is_logical_nulls(value):
            continue
        col_name = str(name)
        mask = np.ma.getmaskarray(value)
        data = np.asarray(value.data)
        changed = True
        if not mask.any():
            out[name] = data
            continue
        kind = data.dtype.kind
        if kind in "fc":
            out[name] = filled_float_nulls(value)
        elif kind == "b":
            out[name] = logical_nulls(data, mask)
        elif kind in "US":
            filled = np.array(data, copy=True)
            filled[mask] = ""
            out[name] = filled
        elif kind in "iu":
            meta = schema.setdefault(col_name, {})
            given = next(
                (meta[k] for k in ("null", "tnull") if meta.get(k) is not None), None
            )
            info = np.iinfo(data.dtype)
            if given is not None:
                tnull = int(str(given).strip())
                if not info.min <= tnull <= info.max:
                    raise ValueError(
                        f"column {col_name!r}: its null {given!r} is not a "
                        f"{data.dtype} value"
                    )
            elif float_format_code(meta) is not None or (
                data.ndim == 1 and _float64_holds(data[~mask])
            ):
                # Under a floating-point format the values are stored as
                # floats whatever float64 holds of them.
                widened = data.astype(np.float64)
                widened[mask] = np.nan
                out[name] = widened
                continue
            else:
                dtype = dtype_of_nulls(data.dtype, meta)
                picked = pick_integer_tnull(data[~mask], dtype)
                if picked is None:
                    raise ValueError(
                        f"column {col_name!r} has null values and uses every "
                        f"{data.dtype} value; give it a null "
                        f"(schema={{{col_name!r}: {{'tnull': <value>}}}}) "
                        "it does not hold"
                    )
                tnull = picked
                meta["tnull"] = tnull
            filled = np.array(data, copy=True)
            filled[mask] = tnull
            out[name] = filled
        else:
            raise ValueError(
                f"column {col_name!r}: masked {data.dtype} values have no "
                "FITS null; fill them before writing"
            )
    return out, changed


# -- the kinds of value a column's format stores (one rule, every writer) ------

# The kinds of value each FITS format code stores, binary and ASCII tables
# alike (an ASCII ``F`` field holds a real number, as ``E`` and ``D`` do).
# A bit (``X``) column also stores uint8 values, one per bit.
_CODE_TAKES: Dict[str, frozenset[str]] = {
    "L": frozenset({"bool"}),
    "X": frozenset({"bool"}),
    "C": frozenset({"number", "complex"}),
    "M": frozenset({"number", "complex"}),
    "A": frozenset({"text"}),
    **{code: frozenset({"number"}) for code in "BIJKEDF"},
}
# The elements of a variable-length column's cells: as above, except that
# a ``PA`` cell also holds bytes (uint8 numbers) and a ``PB`` one text,
# stored as its bytes.
_CELL_TAKES: Dict[str, frozenset[str]] = {
    **_CODE_TAKES,
    "A": frozenset({"text", "number"}),
    "B": frozenset({"number", "text"}),
}
_KIND_WORDS = {
    "bool": "booleans",
    "number": "numbers",
    "complex": "complex values",
    "text": "text",
    "cells": "cells",
    "ragged": "cells of different lengths",
}
# A value's kind by its type alone: no NaN to skip, no shape to look at.
_KIND_OF_TYPE: Dict[type, str] = {
    bool: "bool",
    int: "number",
    complex: "complex",
    str: "text",
    bytes: "text",
    list: "cells",
    tuple: "cells",
}
_DTYPE_KINDS = {
    "b": "bool",
    "i": "number",
    "u": "number",
    "f": "number",
    "c": "complex",
    "U": "text",
    "S": "text",
}


def _dtype_kind(value: Any) -> Optional[str]:
    """The kind of an array's or tensor's values, by its dtype; None for an
    object array, or a dtype of no kind here (datetime)."""
    if is_tensor(value):
        if dtype_name(value) == "bool":
            return "bool"
        return "complex" if value.is_complex() else "number"
    return _DTYPE_KINDS.get(value.dtype.kind)


def _element_kind(item: Any) -> Optional[str]:
    """The kind of one value of a column: ``"cells"`` for an array, tensor,
    list or tuple of values (a cell), None for a value of another type."""
    kind = _KIND_OF_TYPE.get(type(item))
    if kind is not None:
        return kind
    if isinstance(item, (np.ndarray, np.generic)) or is_tensor(item):
        ndim = item.dim() if is_tensor(item) else np.ndim(item)
        return _dtype_kind(item) if ndim == 0 else "cells"
    if isinstance(item, (str, bytes, bytearray)):
        return "text"
    if isinstance(item, bool):
        return "bool"
    if isinstance(item, numbers.Real):
        return "number"
    if isinstance(item, numbers.Complex):
        return "complex"
    if isinstance(item, (list, tuple)):
        return "cells"
    return None


def _container_values(value: Any) -> Any:
    """A pandas or polars Series, or an Arrow array, as NumPy (its nulls
    None, pandas.NA or NaN); any other value as given."""
    module = type(value).__module__
    if not module.startswith(("pandas", "polars", "pyarrow")) or not hasattr(
        value, "to_numpy"
    ):
        return value
    try:
        return arrow_array(value)
    except TypeError:
        return value.to_numpy()


def _kind_items(value: Any) -> Optional[List[Any]]:
    """The values of a list, tuple or object-array column (an N-D object
    array's in order); None for any other value."""
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, np.ndarray) and value.dtype == np.object_:
        return list(value.ravel())
    return None


def _merged_kind(kinds: Any) -> Optional[str]:
    """The kind of values of the kinds *kinds*, as NumPy reads a list of
    them: text with anything else is text (``[1, "a"]`` is ``["1",
    "a"]``), complex numbers with real ones complex, booleans with numbers
    numbers; a value among cells is a cell of one value."""
    for kind in ("cells", "text", "complex", "number", "bool"):
        if kind in kinds:
            return kind
    return None


def value_kind(value: Any) -> Optional[str]:
    """The kind of a column's values: ``"bool"``, ``"number"``,
    ``"complex"``, ``"text"`` or ``"cells"`` (an array, tensor, list or
    tuple per row). None for a column of nulls only or of no value, and
    for values of a type of no kind here, which the writers take or refuse
    on their own paths. Nulls (None, pandas.NA, a float NaN, a masked
    element) are of no kind: ``[None, True]`` is booleans."""
    if value is None:
        return None
    value = _container_values(value)
    if is_tensor(value) or (
        isinstance(value, np.ndarray) and value.dtype != np.object_
    ):
        return _dtype_kind(value) if numel(value) else None
    items = _kind_items(value)
    if items is None:
        return None if _is_null(value) else _element_kind(value)
    # The kinds of the items' types, in one pass in C when the table names
    # them all; floats alone are numbers unless every one is a NaN (a null).
    types = set(map(type, items))
    if types == {float}:
        return None if np.isnan(np.asarray(items, dtype=np.float64)).all() else "number"
    known = {_KIND_OF_TYPE.get(t) for t in types}
    if None not in known:
        return "cells" if "cells" in known else _merged_kind(known)
    kinds = set()
    for item in items:
        kind = _KIND_OF_TYPE.get(type(item))
        if kind is None:
            if _is_null(item):
                continue
            kind = _element_kind(item)
            if kind is None:
                return None
        if kind == "cells":
            return kind  # a value among cells is a cell: no need to look on
        kinds.add(kind)
    return _merged_kind(kinds)


def _cells_element_kind(value: Any, *, lengths: bool) -> tuple[Optional[str], bool]:
    """``(kind, same)`` of a column of cells: the kind of their values (None
    when it is of no kind, or when a cell is itself cells -- an N-D cell,
    which the writers shape or refuse) and, with *lengths*, whether every
    cell that is not null has as many values as the others."""
    items = _kind_items(_container_values(value))
    if items is None:
        return None, True
    if not lengths:
        shared = _uniform_numpy_cells(items)  # the common case: one pass
        if shared is not None and shared != np.object_:
            return _DTYPE_KINDS.get(shared.kind), True
    kinds = set()
    sizes = set()
    for cell in items:
        if _is_null(cell):
            continue
        kind = value_kind(cell)
        if kind == "cells":
            return None, True
        if kind is not None:
            kinds.add(kind)
        if lengths:
            if is_tensor(cell) or isinstance(cell, np.ndarray):
                sizes.add(numel(cell))
            else:
                sizes.add(len(cell) if isinstance(cell, (list, tuple)) else 1)
    return _merged_kind(kinds), len(sizes) <= 1


def _uint8_values(value: Any) -> bool:
    """*value* is uint8 numbers: a uint8 array or tensor, or cells that all
    are (a null cell aside)."""
    value = _container_values(value)
    if is_tensor(value) or (
        isinstance(value, np.ndarray) and value.dtype != np.object_
    ):
        return dtype_name(value) == "uint8"
    items = _kind_items(value)
    if not items:
        return False
    return all(
        _is_null(cell)
        or (
            (is_tensor(cell) or isinstance(cell, np.ndarray))
            and dtype_name(cell) == "uint8"
        )
        for cell in items
    )


def _column_kind_error(name: str, what: str, tform: Any) -> "_ColumnKindError":
    """The error for column *name* holding values of kind *what* (or
    ``"ragged"``: cells of different lengths) that its format *tform*
    cannot store; its hint says where they go, or what the format takes."""
    from ..fits_schema import parse_tform

    code = (parse_tform(str(tform)).code or "").upper()
    if what == "bool":
        hint = "booleans are written only to a logical (L) or bit (X) column"
    elif what == "complex":
        hint = "a complex column is C or M"
    elif what == "text":
        hint = "text is written only to a character (A) column"
    elif what == "ragged":
        hint = (
            "cells of different lengths are written only to a "
            "variable-length (P or Q) column"
        )
    elif code == "L":
        hint = "a logical (L) column takes booleans"
    elif code == "X":
        hint = "a bit (X) column takes booleans, or uint8 values one per bit"
    else:
        hint = "a character TFORM ('A') takes text"
    return _ColumnKindError(
        f"Column '{name}' holds {_KIND_WORDS[what]}, which its FITS format "
        f"'{str(tform).strip()}' cannot store ({hint}); nothing was written"
    )


def check_column_kind(
    name: str, value: Any, tform: Any, *, ascii_table: bool = False
) -> None:
    """Refuse column *name* when its values are of a kind its FITS format
    *tform* cannot store, before anything is written (``_ColumnKindError``,
    which is also a ``ValueError`` and a ``RuntimeError``).

    ``L`` stores booleans; ``X`` booleans, or uint8 values one per bit;
    ``B``, ``I``, ``J``, ``K``, ``E``, ``D`` (and an ASCII ``F``) numbers;
    ``C`` and ``M`` numbers and complex values; ``A`` text. A fixed-width
    format stores a value, or a cell of its repeat, per row: cells of
    different lengths go only in a variable-length (``P``/``Q``) column,
    whose cells hold values of the kinds its element code stores (a ``PA``
    cell bytes too, a ``PB`` one text), a value for a row being a cell of
    one. An ASCII table stores no cells. Values of no kind (nulls only, no
    value, another type: :func:`value_kind`) are left to the writers.

    CFITSIO refused booleans, text or numbers in a column of another kind
    with an opaque error, or wrote them wrong: text in an ASCII number
    field as a file neither torchfits nor astropy reads, real cells in a
    ``PC`` one as complex pairs; the row mutations wrote
    numbers, booleans and cells into a character column as their text,
    and anything into a variable-length logical one as True; cells of
    different lengths were written as extra rows."""
    if tform is None:
        return
    from ..fits_schema import parse_tform

    info = parse_tform(str(tform))
    code = (info.code or "").upper()
    takes = (_CELL_TAKES if info.vla else _CODE_TAKES).get(code)
    if takes is None:
        return
    kind = value_kind(value)
    if kind is None:
        return
    if kind == "cells":
        if ascii_table:
            raise _ColumnKindError(
                f"column {name!r}: ASCII tables have no variable-length (array) "
                "cells; write a binary table (table_type='binary') instead"
            )
        if code == "A" and not info.vla:
            raise _column_kind_error(name, "cells", tform)
        element, same = _cells_element_kind(value, lengths=not info.vla)
        if not same:
            raise _column_kind_error(name, "ragged", tform)
        if element is None:
            return
        kind = element
    if kind in takes or (code == "X" and _uint8_values(value)):
        return
    raise _column_kind_error(name, kind, tform)


def vla_value_cells(value: Any, *, rows: bool = True) -> Optional[List[Any]]:
    """The cells of a variable-length column given as a 1-D array or tensor
    of values -- a cell of one value per row, a masked value an empty cell
    (None) -- or, with *rows*, a 2-D one (a cell per row); None for any
    other value (a sequence of cells is taken as it is)."""
    value = _container_values(value)
    if is_tensor(value):
        if value.dim() not in (1, 2):
            return None
        try:
            value = tensor_array(value)
        except TypeError:  # a dtype NumPy has not (bfloat16)
            return None
    elif not isinstance(value, np.ndarray) or value.dtype == np.object_:
        return None
    if value.dtype.kind not in "biufc":  # text: the string paths
        return None
    mask = np.ma.getmaskarray(value) if np.ma.isMaskedArray(value) else None
    data = np.asarray(value.data if mask is not None else value)
    if data.ndim == 2 and rows and (mask is None or not mask.any()):
        return [data[i] for i in range(len(data))]
    if data.ndim == 2 and mask is not None and mask.any():
        # Rows with masked elements: cells with null elements
        # (null_element_cells).
        return [value[i] for i in range(len(data))]
    if data.ndim != 1:
        return None
    if mask is None or not mask.any():
        return [data[i : i + 1] for i in range(len(data))]
    return [None if null else data[i : i + 1] for i, null in enumerate(mask)]


def _complex_cells(value: Any, code: str) -> Any:
    """The cells of a complex variable-length column (*code* ``C`` or
    ``M``) in its complex dtype: a real cell's values with a zero imaginary
    part, its NaN the complex null (:func:`null_float`). CFITSIO wrote real
    cells' bytes as complex ones: ``[1.5]`` read as an empty cell."""
    dtype = np.dtype(np.complex64 if code == "C" else np.complex128)

    def one(cell: Any) -> Any:
        if cell is None:
            return None
        if is_tensor(cell):
            try:
                cell = tensor_array(cell)
            except TypeError:
                return cell
        arr = np.asarray(cell)
        if arr.dtype.kind not in "iufc" or arr.dtype == dtype:
            return cell
        out = arr.astype(dtype)
        if arr.dtype.kind == "f":
            out[np.isnan(arr)] = null_float(dtype)
        return out

    if is_tensor(value) or (
        isinstance(value, np.ndarray) and value.dtype != np.object_
    ):
        return one(value)  # a 2-D array: a cell per row
    items = _kind_items(value)
    if items is None:
        return value
    cells = [one(cell) for cell in items]
    if isinstance(value, np.ndarray):
        out = np.empty(len(cells), dtype=object)
        out[:] = cells
        return out
    return cells


def _stacked_cells(value: Any) -> Any:
    """Cells of one shape, none of them null, as one ``(rows, ...)`` array;
    None when *value* is not such cells."""
    items = _kind_items(value)
    if not items:
        return None
    cells = []
    for cell in items:
        if is_tensor(cell):
            try:
                cell = tensor_array(cell)
            except TypeError:
                return None
        elif not isinstance(cell, np.ndarray):
            return None
        if cell.ndim == 0 or cell.dtype == np.object_:
            return None
        cells.append(cell)
    try:
        return np.stack(cells)
    except ValueError:  # (cells of different shapes are refused before)
        return None


def _schema_format(meta: Any) -> Any:
    """The ``format`` (or ``tform``) of a schema entry; None without one."""
    if not isinstance(meta, dict):
        return None
    return meta.get("format", meta.get("tform"))


def float_format_code(meta: Any) -> Optional[str]:
    """The code of schema entry *meta*'s format when it stores
    floating-point or complex values in fixed-width cells (``E``, ``D``,
    ``C``, ``M``); None for any other format, a variable-length one, or
    none. An integer column with nulls under such a format stores them as
    NaN (a complex one as NaN in both parts): only an integer column has a
    ``TNULL``, and a picked one failed the write."""
    from ..fits_schema import parse_tform

    fmt = _schema_format(meta)
    if fmt is None:
        return None
    try:
        info = parse_tform(str(fmt))
    except ValueError:
        return None  # refused where the format is checked
    code = (info.code or "").upper()
    return code if code in ("E", "D", "C", "M") and not info.vla else None


def check_bit_rows(name: str, value: Any, tform: Any) -> None:
    """Refuse a flat (1-D) array, tensor or list of values for a bit column
    of more than one bit per row (``rX``), whose rows are ``(rows, r)``
    bits: CFITSIO's "element count exceeds array size" said neither. A
    column of no row or nulls only is left as it is."""
    from ..fits_schema import parse_tform

    repeat = parse_tform(str(tform)).repeat
    if is_tensor(value):
        ndim = value.dim()
    elif hasattr(value, "ndim"):
        ndim = int(value.ndim)
    else:
        ndim = 1 if isinstance(value, (list, tuple)) else 0
    # (No row, no kind: a zero-row column declares the column's layout.)
    if repeat > 1 and ndim == 1 and value_kind(value) not in (None, "cells"):
        raise ValueError(
            f"Column '{name}': schema format '{str(tform).strip()}' has {repeat} "
            f"bits per row but the data has 1; pass a (rows, {repeat}) array"
        )


def values_for_format(
    name: str, value: Any, tform: Any, *, ascii_table: bool = False
) -> Any:
    """*value* checked against its schema format *tform*
    (:func:`check_column_kind`) and laid out as the native writer takes it:
    cells of a fixed-width format as one ``(rows, repeat)`` array (the
    writer wrote their values as rows, so cells of two values under ``E``
    were two rows each); the values of a variable-length format its cells,
    a value per row a cell of one (:func:`vla_value_cells`, a list of
    numbers typed together: ``std::bad_cast`` before), and the real cells
    of a ``PC`` / ``PM`` one complex (:func:`_complex_cells`). A ragged
    column has the type of its format already (:func:`join_rows`)."""
    if tform is None or is_ragged(value):
        return value
    check_column_kind(name, value, tform, ascii_table=ascii_table)
    if ascii_table:
        return value
    from ..fits_schema import parse_tform

    info = parse_tform(str(tform))
    code = (info.code or "").upper()
    if not info.vla:
        stacked = _stacked_cells(value) if code != "A" else None
        if stacked is not None:
            return stacked
        if code == "X" and info.repeat > 1:
            check_bit_rows(name, value, tform)
        return value
    # A 2-D NumPy array is cells to the native writer as it is; a 2-D
    # tensor's rows are made so (it failed with std::bad_cast).
    cells = vla_value_cells(value, rows=is_tensor(value))
    if cells is not None:
        value = null_element_cells(name, cells, booleans=code in ("L", "X"))
    elif (
        isinstance(value, (list, tuple))
        and value
        and value_kind(value) in ("bool", "number", "complex")
    ):
        value = _typed_cells(name, value)  # a number per row: a cell of one
    if code in ("C", "M"):
        value = _complex_cells(value, code)
    return value


def _complex_format_values(
    table_dict: Dict[str, Any], schema: Dict[str, Dict[str, Any]]
) -> tuple[Dict[str, Any], bool]:
    """Columns whose schema ``format`` or values are complex, made to agree
    before the native writer reads them. Real numbers given a complex TFORM
    (``C``/``M``) become complex values with a zero imaginary part, and
    their nulls (a masked element, ``None``, a NaN) the complex null,
    NaN in both parts (:func:`null_float`): the native writer read their
    bytes as (real, imaginary) pairs, so ``[1, 2]`` under ``C`` was one
    cell ``1+2j`` and a zero. Complex values given a fixed-width TFORM
    that is not complex raise ``TypeError``: the native writer wrote their
    two parts as two rows, doubling the table and padding the other
    columns with zeros. Returns the columns and whether any changed."""
    from ..fits_schema import parse_tform

    out = dict(table_dict)
    changed = False
    for name, value in table_dict.items():
        col_name = str(name)
        meta = schema.get(col_name) or {}
        tform = meta.get("format", meta.get("tform"))
        if tform is None:
            continue
        info = parse_tform(str(tform))
        if info.vla:
            continue
        target_complex = (info.code or "").upper() in ("C", "M")
        if is_tensor(value):
            if value.is_complex():
                marked: Any = None if target_complex else value
            elif target_complex:
                marked = tensor_array(value)
            else:
                continue
        else:
            marked = null_marked_column(value, col_name)
        if (
            marked is None
            or not isinstance(marked, np.ndarray)
            and not is_tensor(marked)
        ):
            continue
        kind = "c" if is_tensor(marked) else marked.dtype.kind
        if kind == "c":
            if target_complex:
                continue
            raise _column_kind_error(col_name, "complex", tform)
        if not target_complex or kind not in "iuf":
            continue
        data = np.asarray(marked.data if np.ma.isMaskedArray(marked) else marked)
        nulls = np.ma.getmaskarray(marked)
        if kind == "f":
            nulls = nulls | np.isnan(data)
        converted = data.astype(
            np.complex64 if (info.code or "").upper() == "C" else np.complex128
        )
        if bool(nulls.any()):
            converted[nulls] = null_float(converted.dtype)
        out[name] = converted
        changed = True
    return out, changed


def _integer_format_nulls(
    table_dict: Dict[str, Any], schema: Dict[str, Dict[str, Any]]
) -> tuple[Dict[str, Any], bool]:
    """Floating-point columns written to an integer TFORM (a schema
    ``format`` ``B``/``I``/``J``/``K``) with NaN elements: those are nulls,
    stored as the column's ``TNULL`` -- the schema's ``null``/``tnull``,
    else one picked as ``table.writer`` picks one
    (:func:`pick_integer_tnull`) -- and the other values are converted as
    CFITSIO converts them (truncated toward zero; the stored values when the
    schema gives a ``bscale``/``bzero``). CFITSIO stored a NaN as an
    arbitrary integer (-2147483648 for ``J``) whatever the ``TNULL``. An
    infinity is refused (CFITSIO failed with an opaque overflow error), as
    is a value outside the TFORM's range. Returns the columns and whether
    any changed."""
    from ..fits_schema import parse_tform

    out = dict(table_dict)
    changed = False
    for name, value in table_dict.items():
        col_name = str(name)
        meta = schema.get(col_name) or {}
        tform = meta.get("format", meta.get("tform"))
        if tform is None:
            continue
        info = parse_tform(str(tform))
        code = info.code or ""
        if info.vla or code not in CODE_RANGE:
            continue
        if is_tensor(value):
            if not value.is_floating_point():
                continue
            data = tensor_array(value)
        elif isinstance(value, np.ndarray) and value.dtype.kind == "f":
            data = value
        else:
            continue
        if bool(np.isinf(data).any()):
            raise ValueError(
                f"column {col_name!r}: infinite values cannot be stored in its "
                f"integer FITS format {tform!r}"
            )
        nulls = np.isnan(data)
        if not bool(nulls.any()):
            continue
        lo, hi = CODE_RANGE[code]
        valid = np.trunc(data[~nulls].astype(np.float64))
        # float(2**63 - 1) is 2**63: the upper bound is exclusive at hi + 1.
        if valid.size and (
            bool((valid < float(lo)).any()) or bool((valid >= float(hi) + 1.0).any())
        ):
            raise ValueError(
                f"column {col_name!r}: values fall outside [{lo}, {hi}], the "
                f"range of its integer FITS format {tform!r}"
            )
        fractions = int(np.count_nonzero(valid != data[~nulls]))
        if fractions:
            warn_caller(
                f"Column '{col_name}' has integer FITS format '{tform}': "
                f"{fractions} non-integral value(s) will be truncated toward "
                "zero. Cast explicitly to silence this warning."
            )
        dtype = np.dtype(CODE_DTYPE[code])
        ints = np.zeros(data.shape, dtype=dtype)
        ints[~nulls] = valid.astype(dtype)
        meta = schema.setdefault(col_name, meta)
        given = next(
            (meta[k] for k in ("null", "tnull") if meta.get(k) is not None), None
        )
        if given is not None:
            tnull = int(str(given).strip())
            if not lo <= tnull <= hi:
                raise ValueError(
                    f"column {col_name!r}: its null {given!r} is not a value of "
                    f"its integer FITS format {tform!r}"
                )
        else:
            picked = pick_integer_tnull(ints[~nulls], dtype)
            if picked is None:
                raise ValueError(
                    f"column {col_name!r} has null values (NaN) and uses every "
                    f"value of its integer FITS format {tform!r}; give it a null "
                    f"(schema={{{col_name!r}: {{'tnull': <value>}}}}) it does "
                    "not hold"
                )
            tnull = picked
            meta["tnull"] = tnull
        ints[nulls] = tnull
        out[name] = ints
        changed = True
    return out, changed


def _check_integer_payload(
    name: str,
    value: Any,
    tform: Any,
    *,
    ascii_table: bool,
    mask: Any = None,
    shifted: Optional[tuple[str, int]] = None,
) -> Any:
    """Check column *value*, the payload written to *tform*, against the
    range of an integer TFORM (``B``/``I``/``J``/``K``, an ASCII ``Iw``
    field, or variable-length cells of those), as the row mutations and the
    column writes check theirs: a value it cannot hold raises ``ValueError``
    naming the column (CFITSIO failed with "datatype conversion overflow"),
    and a dropped fraction warns (CFITSIO truncated it, or rounded it into
    an ASCII field, silently). The payload is the stored values: the data
    as given (under a schema ``bscale``/``bzero`` too), or what
    :func:`_column_storage` made of it: *shifted* is ``(dtype, offset)`` for
    int8 or unsigned data stored as ``value - offset``. *mask* marks an
    ASCII column's null cells, written as its ``TNULLn``. Returns *value*,
    with variable-length cells cast to the TFORM's dtype, as the column
    writes store them.
    """
    if tform is None:
        return value

    from ..fits_schema import parse_tform
    from .._table._int_checks import _check_numeric_coercion, _check_vla_integers

    info = parse_tform(str(tform))
    code = (info.code or "").upper()
    if code not in CODE_RANGE or (info.vla and ascii_table):
        return value
    dtype = np.dtype(CODE_DTYPE[code])
    try:
        if info.vla:
            if not isinstance(value, (list, tuple, np.ndarray)):
                return value
            shared = _uniform_numpy_cells(value)
            if shared is not None and (
                shared.kind == "O" or np.can_cast(shared, dtype, "safe")
            ):
                return value  # None cells, or cells the TFORM's dtype holds
            cells = [None if cell is None else _numpy_cell(cell) for cell in value]
            filled = [cell for cell in cells if cell is not None]
            if any(cell.dtype.kind not in "biuf" for cell in filled):
                return value
            if all(np.can_cast(cell.dtype, dtype, "safe") for cell in filled):
                return value
            _check_vla_integers(name, filled, dtype)
            typed = [
                np.asarray([], dtype=dtype)
                if cell is None
                else np.array(cell, dtype=dtype, order="C")
                for cell in cells
            ]
            if isinstance(value, np.ndarray):
                out = np.empty(len(typed), dtype=object)
                out[:] = typed
                return out
            return typed
        arr = _numpy_cell(value) if is_tensor(value) else value
        if not isinstance(arr, np.ndarray) or arr.dtype.kind not in "iuf":
            return value
        if (
            not ascii_table
            and arr.dtype.kind in "iu"
            and np.can_cast(arr.dtype, dtype, "safe")
        ):
            return value
        if mask is not None:
            arr = arr[~np.asarray(mask, dtype=bool)]
        _check_numeric_coercion(
            name,
            arr,
            str(tform),
            ascii_table=ascii_table,
        )
    except ValueError as exc:
        if shifted is None:
            raise
        source, offset = shifted
        sign = "-" if offset > 0 else "+"
        raise ValueError(
            f"{exc}. Its {source} values are stored as value {sign} "
            f"{abs(offset)} (TZERO = {offset}, the {source} offset "
            "convention): omit the format, or give bzero=0 to store them as "
            "they are."
        ) from None
    return value


def _payload_dtype_label(value: Any) -> str:
    """The dtype name of column *value*, or of its first variable-length
    cell."""
    for cell in [value] if not isinstance(value, (list, tuple)) else value:
        dtype = _cell_dtype(cell)
        if dtype is not None and dtype.kind != "O":
            return str(dtype)
        if isinstance(value, np.ndarray) and value.dtype.kind == "O":
            return _payload_dtype_label(list(value))
    return "unsigned"


def _numpy_cell(cell: Any) -> Any:
    """*cell* (an array, tensor, list or number) as a 1-D-or-more numpy
    array, on the host."""
    if is_tensor(cell):
        return np.asarray(tensor_array(cell))
    return np.asarray(cell)


def _integer_tnull(tnull: Any, dtype: Any) -> Optional[int]:
    """*tnull* as an integer of integer *dtype*: the value whose fields an
    ASCII table's readers take for null; None for a null string such as
    ``'NULL'``, an integer *dtype* cannot hold, and a *dtype* that is not an
    integer one (``np.iinfo`` refused a masked float column's ``-99``)."""
    if tnull is None or np.dtype(dtype).kind not in "iu":
        return None  # a float column's null fields hold its text only
    text = tnull if isinstance(tnull, str) else str(tnull)
    if _ASCII_INTEGER_TNULL_RE.fullmatch(text) is None:
        return None
    info = np.iinfo(dtype)
    value = int(text)
    return value if info.min <= value <= info.max else None


def _ascii_null_cells(
    table_dict: Dict[str, Any],
    schema: Dict[str, Dict[str, Any]],
    header: Any,
    *,
    pick: bool = True,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """The null cells of the numeric columns of an ASCII-table write.

    An ASCII table (``XTENSION = 'TABLE'``) stores a null as its column's
    ``TNULLn`` text. A floating-point column's null cells are its NaN (and
    masked) elements. An integer column given as a masked array (as an
    Arrow column with nulls is converted, :func:`_masked_arrow_integers`, or
    a list with ``None``, :func:`null_marked_column`) has its masked
    elements; any other holds the values torchfits reads a
    null field of the column as (``read_torch``): under an integer
    ``TNULLn`` its dtype holds, that integer, and under any other ``TNULLn``
    a signed dtype's minimum (:func:`fits_schema.ascii_null_field_value`).

    The ``TNULLn`` is the schema's ``null``/``tnull``, else the header's card
    for the column (*header* aligned to the columns), unless the header's
    card would not be written with the column (:func:`_stale_tnull_keys`) or
    is an integer that a valid value of a column marking its nulls holds
    (the stored null of the column the header was read with): then the
    column gets one of its own, as ``table.writer`` picks one
    (:func:`pick_integer_tnull`). So does an integer column with nulls and
    no ``TNULLn``, and a floating-point one gets ``'NULL'`` (``'*'`` in a
    field narrower than four characters), which no number's text begins
    with: it was refused, so an ASCII table whose scaled integer field held
    nulls could not be written back under its own header, whose integer
    ``TNULLn`` a float field cannot take (:func:`_stale_tnull_keys`).
    Without *pick* (a stream's later batch, whose header is written), a
    column with nulls and no ``TNULLn`` is refused, as is a ``TNULLn`` that
    does not fit the column's field. Returns *table_dict* with every null
    cell 0 (the value checks and storage conversions that follow see values
    only) and the null mask of each column that has nulls, for
    :func:`_ascii_null_payload`.
    """
    tnull_keys = frozenset(f"TNULL{n}" for n in range(1, len(table_dict) + 1))
    cards = _as_card_header(header)
    header_tnulls = written_values(cards, tnull_keys) if cards else {}
    if header_tnulls:
        stale = _stale_tnull_keys(
            {int(key[5:]) for key in header_tnulls},
            table_dict,
            schema,
            header,
            ascii_table=True,
        )
        header_tnulls = {k: v for k, v in header_tnulls.items() if k not in stale}
    out = dict(table_dict)
    masks: Dict[str, Any] = {}
    for colnum, (name, value) in enumerate(table_dict.items(), 1):
        col_name = str(name)
        mask: Any = None
        if isinstance(value, np.ma.MaskedArray):
            mask = np.ma.getmaskarray(value)
            data = np.asarray(value.data)
        elif is_tensor(value):
            data = tensor_array(value)
        elif isinstance(value, np.ndarray):
            data = value
        elif isinstance(value, (list, tuple)) and not _has_array_cells(value):
            try:
                data = np.asarray(value)
            except (ValueError, TypeError):
                continue  # the checks that follow name what is wrong
        else:
            continue
        if data.ndim != 1 or data.dtype.kind not in "iuf":
            continue
        marked = mask is not None
        meta = schema.setdefault(col_name, {})
        given = next(
            (meta[k] for k in ("null", "tnull") if meta.get(k) is not None), None
        )
        tnull = given if given is not None else header_tnulls.get(f"TNULL{colnum}")
        if data.dtype.kind == "f":
            nan = np.isnan(data)
            mask = nan if mask is None else (mask | nan)
        elif tnull is not None and not marked:
            sentinel = _integer_tnull(tnull, data.dtype)
            if sentinel is None and data.dtype.kind == "i":
                sentinel = int(np.iinfo(data.dtype).min)
            if sentinel is not None:
                mask = data == sentinel
        if mask is None or not bool(mask.any()):
            if isinstance(value, np.ma.MaskedArray):
                out[name] = np.array(data)
            continue
        stored_null = _integer_tnull(tnull, data.dtype) if marked else None
        if (
            given is None
            and stored_null is not None
            and bool((data[~mask] == stored_null).any())
        ):
            # The header's integer TNULLn is a valid value of this column,
            # which marks its nulls: the column gets a TNULLn of its own.
            tnull = None
        field = _ascii_field_width(meta, data.dtype)
        if tnull is None and pick and data.dtype.kind == "f":
            tnull = "NULL" if field is None or field >= 4 else "*"
        if tnull is None:
            if data.dtype.kind == "f" or not pick:
                raise ValueError(
                    f"column {col_name!r} has null values, which an ASCII table "
                    "stores as the column's TNULLn text, and the column has no "
                    f"TNULLn; give it one (schema={{{col_name!r}: {{'null': "
                    "'NULL'}}) or write a binary table (table_type='binary')"
                )
            tnull = pick_integer_tnull(data[~mask], data.dtype, width=field)
            if tnull is None:
                held = "" if field is None else f" its {field}-character field holds"
                raise ValueError(
                    f"column {col_name!r} has null values and uses every "
                    f"{data.dtype} value{held}; pass "
                    f"schema={{{col_name!r}: {{'null': 'NULL'}}}} to store them"
                )
        if given is None:
            # The TNULLn the null fields hold is the column's, whatever the
            # header's card becomes on the way to the file.
            meta["null"] = tnull
        text = _ascii_tnull_text(tnull)
        if field is not None and len(text) > field:
            raise ValueError(
                f"column {col_name!r}: its TNULLn {text!r} ({len(text)} "
                f"characters) does not fit its {field}-character field, so a "
                "null cannot be written; give the column a shorter TNULLn or a "
                "wider field (schema 'format')"
            )
        filled = np.array(data, copy=True)
        filled[mask] = 0
        out[name] = filled
        masks[col_name] = mask
    return out, masks


def _ascii_field_width(meta: Dict[str, Any], dtype: Any) -> Optional[int]:
    """The width of the field an ASCII-table column of *dtype* is written in:
    the schema's ``format`` if it gives one, else the one the writer derives."""
    fmt = meta.get("format", meta.get("tform"))
    if fmt is None:
        dtype = np.dtype(dtype)
        if dtype.kind == "f":
            fmt = "E16.8" if dtype.itemsize == 4 else "E24.16"
        else:
            fmt = _ascii_integer_tform(dtype)
    match = re.match(r"\s*[A-Za-z](\d+)", str(fmt))
    return int(match.group(1)) if match else None


def _ascii_null_payload(value: Any, mask: Any, meta: Dict[str, Any]) -> Any:
    """Column *value* (null cells 0) with a NaN at each null cell: what the
    native writers write as the column's TNULLn text. An integer column
    keeps its integer field (``Iw``): its values go as float64, exact up to
    ``ASCII_INT_EXACT``, which CFITSIO formats them through in any case."""
    data = np.asarray(value)
    if data.dtype.kind in "iu":
        if meta.get("format", meta.get("tform")) is None:
            meta["format"] = _ascii_integer_tform(data.dtype)
        payload = data.astype(np.float64)
    else:
        payload = np.array(data, copy=True)
    payload[mask] = np.nan
    return payload


def _check_ascii_table_columns(
    table_dict: Dict[str, Any], schema: Dict[str, Dict[str, Any]]
) -> None:
    """Refuse what an ASCII table (``XTENSION = 'TABLE'``) cannot store.

    Its cells are single values in fixed-width text: a vector or N-D cell
    (CFITSIO wrote its elements as extra rows) and a ``TDIM`` are not part
    of the format, an infinity is written as text that no FITS reader --
    torchfits included -- can parse back, and an integer past 2**53 is
    rounded (``ASCII_INT_EXACT``). A binary table stores all of them. (A
    NaN is a null, written as the column's ``TNULLn`` text:
    :func:`_ascii_null_cells` runs first.)
    """
    from ..fits_schema import parse_tform

    hint = "; write a binary table (table_type='binary') instead"
    for name, value in table_dict.items():
        meta = schema.get(str(name)) or {}
        tform = meta.get("format", meta.get("tform"))
        if (tform is not None and parse_tform(str(tform)).vla) or _has_array_cells(
            value
        ):
            # CFITSIO refused it with an opaque "Failed to create table".
            raise ValueError(
                f"column {name!r}: ASCII tables have no variable-length "
                f"(array) cells{hint}"
            )
        if meta.get("dim") is not None or meta.get("tdim") is not None:
            raise ValueError(
                f"column {name!r}: ASCII tables have no TDIM (cell shape){hint}"
            )
        shape = getattr(value, "shape", None)
        if shape is not None and len(shape) > 1:
            raise ValueError(
                f"column {name!r}: ASCII tables hold one value per cell, got "
                f"cells of shape {tuple(shape[1:])}{hint}"
            )
        if is_tensor(value):
            bad = value.is_floating_point() and bool(torch.isinf(value).any())
        elif isinstance(value, np.ndarray):
            bad = value.dtype.kind == "f" and bool(np.isinf(value).any())
        elif isinstance(value, (list, tuple)):
            bad = any(
                isinstance(v, (float, np.floating)) and math.isinf(v) for v in value
            )
        else:
            continue
        if bad:
            raise ValueError(
                f"column {name!r}: an ASCII table cannot store infinite values "
                f"(no field reads back as one){hint}"
            )
        if _past_ascii_int_exact(value):
            raise ValueError(
                f"column {name!r}: an ASCII table holds integers up to "
                f"{ASCII_INT_EXACT} in magnitude exactly (they are written "
                f"through float64){hint}"
            )


def _has_array_cells(value: Any) -> bool:
    """Whether a list, tuple or object-array column holds an array cell."""
    if isinstance(value, np.ndarray):
        if value.dtype != np.object_:
            return False
    elif not isinstance(value, (list, tuple)):
        return False
    cell_types: tuple[type, ...] = (list, tuple, np.ndarray)
    torch_module = sys.modules.get("torch")
    if torch_module is not None:
        cell_types += (torch_module.Tensor,)
    # By the set of the cells' types: a pass at C speed, not one isinstance
    # call per cell.
    return any(issubclass(t, cell_types) for t in set(map(type, value)))


def _past_ascii_int_exact(value: Any) -> bool:
    """Whether integer column *value* holds a value past ``ASCII_INT_EXACT``
    in magnitude (only 64-bit dtypes and Python ints can)."""
    if isinstance(value, (list, tuple)):
        return any(
            isinstance(v, (int, np.integer))
            and not isinstance(v, bool)
            and abs(int(v)) > ASCII_INT_EXACT
            for v in value
        )
    if is_tensor(value):
        if value.dtype not in (torch.int64, torch.uint64):
            return False
        value = tensor_array(value)
    if value.dtype.kind not in "iu" or value.dtype.itemsize < 8 or not value.size:
        return False
    return int(value.max()) > ASCII_INT_EXACT or int(value.min()) < -ASCII_INT_EXACT


_ASCII_TDIM_RE = re.compile(r"TDIM[0-9]{1,3}\Z")


def _ascii_table_header(header: Any) -> Any:
    """*header* without ``TDIMn`` cards, which an ASCII table may not carry
    (a header copied from a binary table has them); warns when it drops one."""
    if not header:
        return header
    header = _as_card_header(header)
    # TDIMn as written: "HIERARCH TDIM1000" (no column has that index) is a
    # card of its own, and "TDIM\u0661" is refused by the writers (str.isdigit
    # took both for a TDIM card).
    stale = [k for k in header.keys() if _ASCII_TDIM_RE.match(written_key_name(k))]
    if not stale:
        return header
    warn_caller(
        f"dropped {', '.join(str(k) for k in stale)} from the header: ASCII "
        "tables have no TDIM (cell shape) keywords",
        UserWarning,
    )
    out = Header(header)
    for key in stale:
        if key in out:
            del out[key]
    return out


class _Storage(NamedTuple):
    """How one table column is written (``_column_storage``).

    An offset column (``code`` set) holds ``value - offset`` in TFORM code
    ``code``, under ``TSCAL = 1`` and ``TZERO = offset``. ``infer_format`` is
    the TFORM the column takes when the caller gave none (None: the native
    writer infers it from ``value``).
    """

    value: Any
    code: Optional[str] = None
    offset: int = 0
    infer_format: Optional[str] = None


def _schema_scaled(meta: Dict[str, Any], zero: Optional[int]) -> bool:
    """Whether a column's schema scales it -- a ``bscale`` other than 1, or a
    ``bzero`` that is no integer (*zero*, ``caller_zero``, is then None) --
    rather than offsetting it: its values are then the stored integers,
    whatever their dtype. An integral ``bzero`` alone is the offset of an
    int8 or unsigned column (``value - TZERO`` is stored)."""
    scale = meta.get("bscale")
    if scale is not None and float(scale) != 1.0:
        return True
    return meta.get("bzero") is not None and zero is None


def _floating_storage(
    name: str, value: Any, tform: Any, zero: Optional[int]
) -> Optional[_Storage]:
    """Numbers of int8, uint16, uint32 or uint64 under a floating-point format: the
    numbers themselves, as those of any other integer type. An offset would cost their
    last digits: of uint64 numbers stored as ``value - 2**63``, a 3 came back as 0. With
    a schema's own *zero*, ``value - zero`` is stored, if that gives every number back.
    None for a column of another type."""
    plain = scaled_storage(name, value, tform)
    if plain is None or zero is None:
        return None if plain is None else _Storage(plain[0])
    stored = _convention_storage(value) or _convention_vla_storage(value)
    if stored is None or stored[2] != zero:
        caller_offset_storage(name, value, tform, zero)  # (refuses this offset)
        return _Storage(plain[0])
    held = "float32" if parse_tform(str(tform)).code == "E" else "float64"
    pairs = [(stored[0], plain[0])]
    if isinstance(plain[0], list):
        pairs = list(zip(stored[0], plain[0], strict=True))
    for shifted, number in pairs:
        shifted = tensor_array(shifted) if is_tensor(shifted) else np.asarray(shifted)
        if not (shifted.astype(held).astype(np.float64) + zero == number).all():
            raise ValueError(
                f"column {name!r}: its numbers less TZERO = {zero} do not fit "
                f"{held}, the type of its format {tform!r}; leave out bzero"
            )
    return _Storage(stored[0], stored[1], zero)


def _wider_storage(name: str, value: Any, tform: Any) -> Optional[_Storage]:
    """Numbers of int8, uint16, uint32 or uint64 under the format of another integer
    type: the numbers themselves, which have to fit. Only one format has an offset for
    each of these types, and with it in a wider one Astropy cannot read the column, and
    others have floating point numbers. None for any other column."""
    code = parse_tform(str(tform)).code
    if code not in CODE_RANGE:
        return None
    values = value.values if is_ragged(value) else value
    cells = convention_cells(values)
    own = cells[1] if cells else dtype_convention(getattr(values, "dtype", None))
    if own is None or own[0] == code:
        return None
    found = scaled_storage(name, values, tform)
    if found is None:
        return None
    return _Storage(value.with_values(found[0]) if is_ragged(value) else found[0])


def _column_storage(
    name: str,
    value: Any,
    tform: Any,
    *,
    ascii_table: bool,
    zero: Optional[int],
    scaled: bool = False,
    is_offset: bool = False,
) -> Optional[_Storage]:
    """How ``_prepare_unsigned_table_data_for_write`` writes a column, or
    None to write it as given. *tform* is the caller's TFORM, *zero* the
    caller's integral TZERO (``caller_zero``), or None, *scaled* whether
    the caller scales the column (:func:`_schema_scaled`), and *is_offset*
    whether *zero* is the schema's, and not that of a header.

    The first strategy that applies wins: a numpy string dtype's width; in
    an ASCII table, int8 and unsigned values in a signed dtype that holds
    them (an ``Iw`` field is text, with no offset convention) and nothing
    else; in a scaled column, int8 and unsigned values as the stored
    integers they are (:func:`scaled_storage`); under a floating-point format,
    their values as floating-point numbers (:func:`_floating_storage`); the caller's
    TZERO on an
    int8 / uint16 / uint32 / uint64 column or variable-length cells of those
    dtypes; that dtype's offset convention, for the column or for its
    variable-length cells.
    """
    if is_empty_cells(value):
        # A list column of no rows: the column its cells' dtype lays out, or
        # the caller's format.
        plain = np.asarray(value)
        if tform is not None:
            return _Storage(plain)
        fmt, offset = empty_cells_format(value)
        if offset is None:
            return _Storage(plain, infer_format=fmt)
        stored = plain.astype(CODE_DTYPE[fmt[-1]])
        return _Storage(stored, fmt[-1], offset if zero is None else zero, fmt)
    width = _string_column_width(value)
    if width is not None:
        # The dtype width is the column's TFORM (inferring from the cells
        # shrank 'S3' holding ['ab', 'c'] to 2A, and a 0-row column has no
        # cell at all: the writer raised std::bad_cast).
        width_tform = f"A{width}" if ascii_table else f"{width}A"
        return _Storage(value, infer_format=width_tform)
    if ascii_table:
        widened = _ascii_signed_integer_column(name, value)
        return None if widened is None else _Storage(widened)
    if scaled:
        # Shifting the values by an offset the TSCAL then multiplied made
        # uint16 [100, 1] under bscale 2 read back as [-32568, -32766].
        found = scaled_storage(name, value, tform)
        if found is None:
            return None
        stored, code = found
        if isinstance(stored, list) or code is None:
            return _Storage(stored)
        return _Storage(stored, infer_format=_unsigned_table_tform(value, code))
    if tform is not None and parse_tform(str(tform)).code in ("E", "D"):
        return _floating_storage(name, value, tform, zero if is_offset else None)
    if zero is None and tform is not None:
        as_they_are = _wider_storage(name, value, tform)
        if as_they_are is not None:
            return as_they_are
    if zero is not None:
        caller = caller_offset_storage(name, value, tform, zero)
        if caller is not None:
            stored, code = caller
            if isinstance(stored, list):
                # Variable-length cells: the writer infers their 'P' TFORM.
                return _Storage(stored, code, zero)
            return _Storage(stored, code, zero, _unsigned_table_tform(value, code))
    converted = _convention_storage(value)
    if converted is not None:
        raw, code, offset = converted
        return _Storage(raw, code, offset, _unsigned_table_tform(value, code))
    vla = _convention_vla_storage(value)
    if vla is not None:
        # The writer infers the 'P' TFORM from the stored cells' dtype.
        return _Storage(*vla)
    return None


_NAMING_KEY_PARTS = ("TTYPE", "TFORM", "TDIM", "TFIELDS")
_NAMING_CARD_RE = re.compile(r"(TTYPE|TFORM|TDIM)([0-9]{1,3})\Z")


@functools.lru_cache(maxsize=4096)
def _columns_of_card(
    key: str, with_axes: frozenset[int]
) -> tuple[tuple[int, ...], bool]:
    """The columns that a card of this name is about, and whether the name has
    one of ``_NAMING_KEY_PARTS`` in it."""
    about = column_card(written_key_name(key), with_axes)
    numbers = () if about is None else about.columns
    return numbers, any(part in key.upper() for part in _NAMING_KEY_PARTS)


def _header_column_positions(
    header: Any, columns: List[str]
) -> Optional[tuple[Dict[int, int], Dict[int, Any], set[int]]]:
    """``({header column: written column}, {header column: TTYPE value},
    {column with a card})`` for a header that names its columns; None for
    one that annotates the written columns by position.

    *header* is a Header or a dict of plain values (``_as_card_header``).
    Its columns are named from the cards the writers write (of two
    spellings of ``TTYPE1``, the later) as the readers name them: ``TTYPEn``,
    or ``COL<n>`` for a column with no, an empty or a repeated name. Every
    ``TTYPEn`` names column n, past the header's ``TFIELDS`` too: that counts
    the columns of the file the header was read from, and the writer counts
    the written ones. Read as the readers read a file, a header given the
    ``TTYPE3 = 'c'``, ``TUNIT3`` and ``TNULL3`` of a column added since kept
    ``TFIELDS = 2``, and its cards for ``c`` were dropped.

    A header column goes to the written column of its name: matched
    exactly, else without case or outer blanks when that singles out one
    column on each side (FITS 4.0 compares TTYPE values without case). A
    column the header does not name (no usable ``TTYPEn``, or a card such as
    ``TUNIT3`` set by index on a header of two columns) goes, failing a
    written column of its ``COL<n>`` name, to the written column in its
    place, unless that one is another header column's by name: a header
    column's cards then go with the written column they were set for, as
    they did before the columns were matched by name. A header column that
    the header names and no written column has (dropped, or renamed) goes.
    """
    # The distinct keys (a Header maps each to its first card's value): a
    # header of thousands of HISTORY cards has one HISTORY key.
    keys = [key for key in header if isinstance(key, str)]
    if not any(part in "\n".join(keys).upper() for part in _NAMING_KEY_PARTS):
        return None
    named: List[Any] = []
    carded: set[int] = set()
    with_axes = columns_with_axes(keys)
    for key in keys:
        numbers, is_naming = _columns_of_card(key, with_axes)
        carded.update(numbers)
        if is_naming:
            named.append(Card(key, header[key], ""))
    naming = Header(written_cards(named))
    ttypes: Dict[int, Any] = {}
    indexed: set[int] = set()
    for card in naming.cards:
        match = _NAMING_CARD_RE.match(written_key_name(card[0]))
        if match is not None:
            indexed.add(int(match.group(2)))
            if match.group(1) == "TTYPE":
                ttypes[int(match.group(2))] = card[1]
    # The readers name columns 1 to TFIELDS. Past TFIELDS a column has a name
    # only from its TTYPE, TFORM or TDIM card. Indices have at most three
    # digits: a TFIELDS of 10**6 is no loop of a million.
    tfields = _tfields_count(naming)
    named_by_readers = reader_column_names(
        {
            idx: ttypes.get(idx)
            for idx in range(1, max(carded | indexed, default=0) + 1)
            if idx <= tfields or idx in indexed
        }
    )
    unnamed = {i for i, name in named_by_readers.items() if name != str(ttypes.get(i))}
    names = {i: name for i, name in named_by_readers.items() if i in carded | indexed}
    position: Dict[str, int] = {}
    for n, column in enumerate(columns, 1):
        position.setdefault(column, n)
    found = {idx: position[name] for idx, name in names.items() if name in position}
    taken = set(found.values())
    wanted: Dict[str, List[int]] = {}
    for idx, name in names.items():
        if idx not in found:
            wanted.setdefault(name.strip().casefold(), []).append(idx)
    free: Dict[str, List[int]] = {}
    for n, column in enumerate(columns, 1):
        if n not in taken:
            free.setdefault(column.strip().casefold(), []).append(n)
    for key, idxs in wanted.items():
        if len(idxs) == 1 and len(free.get(key, ())) == 1:
            found[idxs[0]] = free[key][0]
    taken = set(found.values())
    for idx in sorted(carded - set(found)):
        if (
            (idx in unnamed or idx not in names)
            and 0 < idx <= len(columns)
            and idx not in taken
        ):
            found[idx] = idx
            taken.add(idx)
    if not found and not ttypes:
        return None
    return found, ttypes, carded


# The cards _aligned_table_header moves: the column cards, and a
# tile-compressed table's ZFORMn and ZCTYPn, the layout _stale_tnull_keys
# compares each written column with (the write drops them afterwards).
# Left in place, a reordered or subset table's TNULLn was checked against
# another column's ZFORMn.
_ZTABLE_CARD_RE = re.compile(r"(ZFORM|ZCTYP)([0-9]{1,3})\Z")


def _aligned_card(name: str, with_axes: frozenset[int]) -> Optional[ColumnCard]:
    match = _ZTABLE_CARD_RE.match(name)
    if match is not None:
        return ColumnCard(match.group(1), int(match.group(2)), "")
    return column_card(name, with_axes)


@functools.lru_cache(maxsize=4096)
def _is_aligned_card(key: str, with_axes: frozenset[int]) -> bool:
    return _aligned_card(written_key_name(key), with_axes) is not None


def _aligned_table_header(header: Any, columns: List[Any]) -> Any:
    """*header* with each column card on the written column it annotates.

    A header that names its columns (``TTYPEn``, as one read from a file
    does) annotates the written columns it names: the cards of a header
    column (``TUNITn``, ``TNULLn``, ``TDISPn``, ``TZEROn``, ...) go to the
    written column of its name, renumbered to its place, and those of a
    named column not written go. Taken by position, a subset or reordered
    table took another column's cards: under the source's ``TNULL1 = 7``
    the valid 7s of the column written first read back as null. A column
    the header does not name (``TUNIT3`` set by index past ``TFIELDS = 2``)
    annotates the written column in its place, as every column of a header
    without names (a hand-built ``{"TUNIT1": "m"}``) does. See
    :func:`_header_column_positions`.
    """
    if not header:
        return header
    columns = [str(column) for column in columns]
    # Its cards as the writers read them: a dict of (value, comment) pairs
    # named its column "('flux', 'name')", which no written column has, so
    # every column card went; a list's tuples gave no key at all, so its
    # cards went by position while its TZEROn went by name.
    found = _header_column_positions(_as_card_header(header), columns)
    if found is None:
        return header
    positions, ttypes, carded = found
    ncols = len(columns)
    if (
        all(target == idx for idx, target in positions.items())
        and all(idx in positions for idx in carded if idx <= ncols)
        and all(
            str(ttypes[idx]) == columns[idx - 1] for idx in positions if idx in ttypes
        )
    ):
        # Each column card is on the written column it annotates (a table
        # written back as read). Cards past the last column the writers drop
        # (_without_unfit_column_cards).
        return header
    source = header if isinstance(header, Header) else Header(header)
    cards = source.cards
    # Only the column cards move: every other card stays as given, for the
    # writers to write as they write a header returned above. Rebuilding
    # the whole header cost about 80 ms for 100k HISTORY cards.
    with_axes = columns_with_axes(source.keys())
    column_keys = {
        key
        for key in source
        if isinstance(key, str) and _is_aligned_card(key, with_axes)
    }
    slots = [at for at, card in enumerate(cards) if card[0] in column_keys]
    # Of two spellings of TUNIT1, the later gives its value to the first
    # card, in its place (written_cards).
    first: Dict[str, int] = {}
    for at in slots:
        first.setdefault(written_key_name(cards[at][0]), at)
    moved = []
    for name, card in named_written_cards([cards[at] for at in slots]):
        about = _aligned_card(name, with_axes)
        if about is None:
            continue
        targets = [positions[n] for n in about.columns if n in positions]
        if len(targets) < len(about.columns):
            continue
        target = targets[0]
        # The column's own name: the writer writes TTYPEn from the data,
        # and the rewrites match a source card to its column by it.
        named = about.stem == "TTYPE" and not about.rest
        value = columns[target - 1] if named else card[1]
        moved.append(
            (target, first[name], Card(about.for_columns(targets), value, card[2]))
        )
    # The cards kept take the places of the cards kept, in the order of the
    # written columns: renumbered in place, TUNIT2 came before TUNIT1.
    out: List[Any] = list(cards)
    for at in slots:
        out[at] = None
    places = sorted(at for _target, at, _card in moved)
    for at, (_target, _at, card) in zip(places, sorted(moved)):
        out[at] = card
    if len(moved) < len(slots):
        out = [card for card in out if card is not None]
    return Header._from_cards(out)


def _header_zeros(header: Any, columns: List[Any]) -> Dict[str, Any]:
    """The header's ``TZEROn`` values, keyed ``TZERO<n>`` for the n-th of *columns*.

    *header* is the header written, its column cards already on the written
    columns they annotate (:func:`_aligned_table_header`, which every table
    writer runs first), so its ``TZEROn`` is the n-th column's. A header
    that names its columns gives a column the TZERO of the header column of
    its name: ``select()`` and ``drop_columns()`` keep the source header,
    whose ``TZERO1`` belongs to the source's first column. Taken by
    position, a uint16 column's ``TZERO1 = 32768`` offset the uint64 column
    written first, which then read back as float64, its low bits lost.
    Aligned again here, the header's columns were named twice a write.

    A TZEROn whose column the header also gives a ``TFORMn`` is none: it is
    the card of the column the header was read with. Taken as the offset of
    a column of that name and another dtype, uint32's ``TZERO = 2**31``
    stored a uint64 column as ``K`` under 2**31, which every reader reads as
    float64.
    """
    try:
        keys = "\n".join(header).upper()
    except TypeError:
        keys = "\n".join(map(str, header)).upper()
    if "TZERO" not in keys:
        # No key writes a TZEROn (the usual header): nothing to look up.
        return {}
    count = range(1, len(columns) + 1)
    values = written_values(
        header,
        frozenset(key for n in count for key in (f"TZERO{n}", f"TFORM{n}")),
    )
    return {
        f"TZERO{n}": values[f"TZERO{n}"]
        for n in count
        if f"TZERO{n}" in values and f"TFORM{n}" not in values
    }


def _caller_zeros(header: Any, columns: List[Any]) -> Dict[str, Any]:
    """The ``TZEROn`` *header*, aligned to *columns*, gives them
    (:func:`_header_zeros`).

    A TZEROn given as a (value, comment) pair, or in a list of cards, and
    in any key spelling: the write boundary drops a "tzero1" or
    "HIERARCH TZERO1" card as TZERO1, and the column took the convention
    offset instead of the caller's.
    """
    header = _as_card_header(header)
    return _header_zeros(header, columns) if header else {}


# Numbers of these types go to a binary table as they are, bit by bit.
_PLAIN_DTYPES = frozenset(
    {"bool", "uint8", "int16", "int32", "int64", "float32", "float64"}
)
_NATIVE = "<" if sys.byteorder == "little" else ">"
# The same by what NumPy says a lot sooner than the name of a type.
_PLAIN_CODES = {"|b1": "bool", "|u1": "uint8"} | {
    _NATIVE + code: name
    for code, name in (
        ("i2", "int16"),
        ("i4", "int32"),
        ("i8", "int64"),
        ("f4", "float32"),
        ("f8", "float64"),
    )
}


def with_typed_lists(data: Any) -> Any:
    """*data* with arrays in place of the lists of a dict which have nothing but
    numbers (:func:`typed_list_column` makes the same of them later), so that
    nothing has to look at each number again."""
    if type(data) is not dict or list not in map(type, data.values()):
        return data
    typed = {name: list_array(value) for name, value in data.items()}
    if all(array is None for array in typed.values()):
        return data
    return {
        name: value if typed[name] is None else typed[name]
        for name, value in data.items()
    }


def plain_layout(data: Any) -> Optional[tuple[Any, ...]]:
    """Name, type and cell shape of each column, if *data* is a dict of tensors
    and arrays which go to a binary table as they are: one or more numbers in
    each row, of a type that needs no offset. None for anything else.

    Without a schema and a header there is nothing to check or to prepare for
    such columns, which takes longer than to write a small table.
    """
    if type(data) is not dict or not data or "data" in data:
        return None
    torch, numpy = sys.modules.get("torch"), sys.modules.get("numpy")
    out = []
    dtype: Optional[str]
    for name, value in data.items():
        if torch is not None and type(value) is torch.Tensor:
            dtype, size = str(value.dtype).removeprefix("torch."), value.numel()
        elif numpy is not None and type(value) is numpy.ndarray:
            dtype, size = _PLAIN_CODES.get(value.dtype.str), value.size
        else:
            return None
        if (
            type(name) is not str
            or dtype not in _PLAIN_DTYPES
            or value.ndim not in (1, 2)
            or size == 0
        ):
            return None
        out.append((name, dtype, tuple(value.shape[1:])))
    return tuple(out)


def _prepare_unsigned_table_data_for_write(
    table_dict: Dict[str, Any],
    schema: Optional[Dict[str, Dict[str, Any]]] = None,
    *,
    ascii_table: bool = False,
    header: Any = None,
    zeros: Optional[Dict[str, Any]] = None,
    check_payloads: bool = True,
    laid_out: bool = False,
) -> tuple[Dict[str, Any], Optional[Dict[str, Dict[str, Any]]], bool]:
    """Convert uint16/uint32 table columns to FITS pseudo-unsigned storage.

    A ``TZERO`` the caller set (schema ``bzero`` or a ``TZEROn`` card in
    ``header``, see ``_header_zeros``) replaces the convention offset (see
    ``_caller_offset``). *header* is the header written, aligned to the
    columns (:func:`_aligned_table_header`). *zeros*, the header's
    (:func:`_caller_zeros`), is for a caller that writes the same columns
    again (table.writer's batches). Also types 0-row numpy string columns,
    which carry no cell to infer from, and checks each column written to an
    integer TFORM (:func:`_check_integer_payload`) unless *check_payloads*
    is false (a column write, which checked its values). A column of nulls
    only becomes the nulls of its format (:func:`typed_null_column`) unless
    *laid_out*: a stream's later batch, whose columns the first one laid out.
    """
    out: Dict[str, Any] = {}
    prepared_schema: Dict[str, Dict[str, Any]] = {
        str(name): dict(meta or {}) for name, meta in (schema or {}).items()
    }
    for col_name, meta in prepared_schema.items():
        _validate_schema_numerics(col_name, meta, ascii_table=ascii_table)
    null_masks: Dict[str, Any] = {}
    # A list column is typed once, here, for every writer: its integers
    # exactly (a list past int64 went to float64, rounding them), and a
    # column of nulls only as the nulls of its format (typed_null_column).
    # Its values must then be of a kind its schema format stores, laid out
    # as the native writer takes them (values_for_format). A byte matrix
    # under a character format is text (text_byte_columns).
    table_dict = text_byte_columns(table_dict, prepared_schema, header)
    table_dict, of_long_texts = long_texts(table_dict, prepared_schema, header)
    for name, form in of_long_texts.items():
        prepared_schema.setdefault(name, {})["format"] = form
    table_dict = {
        name: values_for_format(
            str(name),
            typed_list_column(
                str(name),
                value
                if laid_out
                else typed_null_column(
                    str(name),
                    value,
                    prepared_schema.get(str(name)),
                    ascii_table=ascii_table,
                ),
            ),
            _schema_format(prepared_schema.get(str(name))),
            ascii_table=ascii_table,
        )
        for name, value in table_dict.items()
    }
    changed = bool(of_long_texts)
    if ascii_table:
        table_dict = {
            name: null_marked_column(value, str(name))
            for name, value in table_dict.items()
        }
        table_dict, null_masks = _ascii_null_cells(
            table_dict, prepared_schema, header, pick=not laid_out
        )
        # String nulls are blanks, as in a binary table; a numeric column's
        # nulls are null_masks' fields (and its N-D cells are refused).
        for name, value in list(table_dict.items()):
            if _is_masked_text(value):
                table_dict[name] = _binary_null_cells({name: value}, prepared_schema)[
                    0
                ][name]
        _check_ascii_table_columns(table_dict, prepared_schema)
    else:
        table_dict, complexed = _complex_format_values(table_dict, prepared_schema)
        table_dict, marked = _binary_null_cells(table_dict, prepared_schema)
        table_dict, converted = _integer_format_nulls(table_dict, prepared_schema)
        changed = changed or marked or converted or complexed
    if zeros is None:
        zeros = _caller_zeros(header, list(table_dict))

    for colnum, (name, value) in enumerate(table_dict.items(), 1):
        col_name = str(name)
        value = _native_byte_order(value)  # a big-endian (astropy) column
        # Every column is in the synthesized schema: the native writer requires
        # schema size == data size when a schema is present.
        meta = prepared_schema.setdefault(col_name, {})
        tform = meta.get("format", meta.get("tform"))
        zero = caller_zero(meta, zeros, colnum)
        if meta.get("bzero") is not None:
            # The writer writes a schema bzero as the TZERO of any column. A
            # header TZEROn offsets only an int8 or unsigned column, which
            # caller_offset_storage checks; the card of any other column is
            # dropped, and 1.4.0 wrote those tables.
            check_zero_is_exact(col_name, zero)
        if zero is not None:
            value = expand(value)
        storage = _column_storage(
            col_name,
            value,
            tform,
            ascii_table=ascii_table,
            zero=zero,
            scaled=_schema_scaled(meta, zero),
            is_offset=meta.get("bzero") is not None,
        )
        payload = value if storage is None else storage.value
        if check_payloads and not is_ragged(payload):
            shifted = None
            if storage is not None and storage.code is not None and storage.offset:
                shifted = (_payload_dtype_label(value), int(storage.offset))
            payload = _check_integer_payload(
                col_name,
                payload,
                tform,
                ascii_table=ascii_table,
                mask=null_masks.get(col_name),
                shifted=shifted,
            )
        out[col_name] = payload
        if storage is None:
            continue
        changed = True
        if tform is None and storage.infer_format is not None:
            meta["format"] = storage.infer_format
        if storage.code is None:
            continue
        offset = storage.offset
        meta.setdefault("bscale", 1.0)
        # 2**63 does not fit the native int64 card path; it is exact as a float.
        meta.setdefault("bzero", offset if offset <= INT64_MAX else float(offset))
        for key in ("null", "tnull"):
            if meta.get(key) is not None:
                meta[key] = _stored_tnull(col_name, meta[key], storage.code, offset)

    for col_name, mask in null_masks.items():
        out[col_name] = _ascii_null_payload(
            out[col_name], mask, prepared_schema[col_name]
        )
        changed = True

    for col_name, meta in prepared_schema.items():
        _check_stored_tnull(
            col_name, meta, ascii_table=ascii_table, value=out.get(col_name)
        )

    if schema is None and not changed:
        return out, None, False

    # Keep schema column order aligned with input data for callers that did not
    # provide a complete schema.
    ordered_schema: Dict[str, Dict[str, Any]] = {}
    for name in out:
        if name in prepared_schema:
            ordered_schema[name] = prepared_schema[name]
        elif schema is not None:
            ordered_schema[name] = {}
    return out, ordered_schema if (changed or schema is not None) else None, changed


def _table_schema_scale_header_cards(
    schema: Optional[Dict[str, Dict[str, Any]]],
) -> Dict[str, Any]:
    """Convert table scaling schema metadata into header cards for HDU-list writes."""
    if not schema:
        return {}
    out: Dict[str, Any] = {}
    for idx, meta in enumerate(schema.values(), start=1):
        if "bscale" in meta:
            out[f"TSCAL{idx}"] = float(meta["bscale"])
        if "bzero" in meta:
            bzero = meta["bzero"]
            # Integral offsets (including the uint64 offset 2**63, beyond long
            # long) are written as exact integer cards by the native writer.
            out[f"TZERO{idx}"] = (
                int(bzero)
                if float(bzero).is_integer() and abs(float(bzero)) <= 2**63
                else float(bzero)
            )
        if "null" in meta:
            out[f"TNULL{idx}"] = int(meta["null"])
    return out


def _normalize_cpp_table_data(
    table_dict: Dict[str, Any], *, fixed_strings: bool = False
) -> Dict[str, Any]:
    """Normalize table data for the native writer (strings/VLA/object arrays).

    ``fixed_strings=True`` is for payloads bound for ``write_table_hdu``
    (``write_fits_table``, ``write_fits_file*``), which take numpy string
    columns as fixed-width bytes; the row mutations take lists of ``str``.
    """
    out: Dict[str, Any] = {}
    numpy = sys.modules.get("numpy")
    for name, value in table_dict.items():
        if (
            numpy is not None
            and type(value) is numpy.ndarray
            and value.dtype.str in _PLAIN_CODES
            and value.flags.c_contiguous
        ):
            out[name] = value
            continue
        logical = value if is_logical_nulls(value) else logical_with_nulls(value, name)
        if logical is not None:
            out[name] = logical
        elif isinstance(value, (list, tuple)):
            out[name] = _normalize_list_sequence(list(value))
        elif is_tensor(value):
            if value.device.type != "cpu":
                value = value.detach().cpu()
            out[name] = value
        elif isinstance(value, np.ndarray) or hasattr(value, "__array__"):
            arr = _native_byte_order(np.asarray(value))
            if not arr.flags.writeable or not arr.flags.c_contiguous:
                arr = np.ascontiguousarray(arr.copy())
            out[name] = _normalize_ndarray_column(arr, fixed_strings=fixed_strings)
        else:
            out[name] = value
    return out


class _TableHDUWriteProxy:
    """Small table-HDU proxy for internal writer paths.

    ``header`` is the mapping view for the native writers; ``_replay``
    carries the full card list for the replay step.
    """

    def __init__(self, raw_data: Dict[str, Any], header: Any, quantize: Any = None):
        # What the proxy is built from, for _with_header.
        self._source = dict(raw_data)
        self._given = header
        self._quantize = quantize
        header = _aligned_table_header(header, list(raw_data))
        # The caller's TZEROn decides an unsigned column's storage, as in
        # table.write (see _write_dict_table).
        from .._table._cell_shape import shape_rows_for_write

        shaped, cell_schema = shape_rows_for_write(dict(raw_data))
        prepared, schema, _ = _prepare_unsigned_table_data_for_write(
            shaped, cell_schema, header=header
        )
        unpacked = dict(prepared)
        prepared, schema, quantized = _prepare_quantized_table_data_for_write(
            prepared, quantize, schema, given=dict(raw_data)
        )
        if quantized:
            # The schema's scale cards win the merge below in any case; the
            # caller's go with the warning the other writers give.
            from .quantize import without_quantized_column_cards

            packed = {n for n in prepared if prepared[n] is not unpacked.get(n)}
            header = without_quantized_column_cards(header, list(prepared), packed)
        # Logical nulls go to the native writer as their own mapping.
        self._raw_data, self._logical_nulls = split_logical_nulls(
            _normalize_cpp_table_data(prepared, fixed_strings=True)
        )
        self._schema = schema
        full = _merge_fits_write_header(
            _without_unfit_column_cards(
                _write_boundary_header(header),
                self._raw_data,
                schema,
                source=header,
            ),
            _table_schema_scale_header_cards(schema),
        )
        self._replay = full
        self.header = _header_mapping(full)
        self._unnamed = is_unnamed_table(header)

    def _with_header(self, header: Any) -> "_TableHDUWriteProxy":
        """The proxy of the same columns under *header* (never mutates the
        caller's data).

        Built again from the columns: the header's ``TZEROn`` decide how an
        unsigned column is stored. Laid over the columns as stored, a list
        written with ``compress=`` and ``header={"TZERO1": 0}`` kept its
        uint16 column as 1I + 32768.
        """
        return _TableHDUWriteProxy(self._source, header, self._quantize)


def _hdu_with_header(hdu: Any, header: Any) -> Any:
    """Shallow copy of an HDU carrying a replacement header.

    User HDU objects are never mutated; internal write proxies copy by
    value.
    """
    from ..hdu import TableHDU, TableHDURef, TensorHDU

    if isinstance(hdu, TensorHDU):
        if _is_header_only_image_hdu(hdu, header):
            # No pixels and no file (the usual empty primary): to_tensor
            # raised "No file handle available". Written as NAXIS = 0, as
            # without header=, unless the new header declares axes.
            return TensorHDU(header=header)
        if _has_no_axes(hdu):
            return TensorHDU(header=header)
        return TensorHDU(data=hdu.to_tensor("cpu"), header=header)
    if isinstance(hdu, TableHDU):
        return TableHDU(dict(getattr(hdu, "_raw_data", {})), header=header)
    if isinstance(hdu, TableHDURef):
        mat = hdu.materialize(device="cpu")
        return TableHDU(dict(getattr(mat, "_raw_data", {})), header=header)
    if isinstance(hdu, _TableHDUWriteProxy):
        return hdu._with_header(header)
    if isinstance(hdu, dict):
        out = dict(hdu)
        out["header"] = header
        return out
    raise TypeError(f"cannot replace the header of {type(hdu).__name__}")


def _coerce_compressed_hdu_item(item: Any) -> Any:
    """Normalize compressed-write inputs to TensorHDU/TableHDU objects."""
    from ..hdu import TableHDU, TableHDURef, TensorHDU

    if isinstance(item, (TensorHDU, TableHDU)):
        return item
    if isinstance(item, TableHDURef):
        return item.materialize(device="cpu")
    if is_tensor(item):
        img, img_header = _unsigned_image_storage_for_fits_write(item)
        return TensorHDU(data=img, header=Header(img_header))
    if isinstance(item, dict):
        if "data" in item:
            _require_image_hdu_dict_keys(item)
            img = item["data"]
            if not is_tensor(img):
                try:
                    if isinstance(img, np.ndarray):
                        img = _ndarray_to_tensor(img)
                    elif isinstance(img, (list, tuple)):
                        img = torch.tensor(img)
                    else:
                        img = torch.as_tensor(img)
                except Exception:
                    # Translated, not swallowed: torch raises TypeError,
                    # ValueError or RuntimeError for unconvertible payloads.
                    raise NotImplementedError(
                        "Compressed FITS writing supports tensor image payloads"
                        " for dict HDUs. Could not convert"
                        f" {type(img).__name__} to a tensor."
                    ) from None
            header = _drop_stale_integer_scale_cards(item.get("header", {}), img)
            img, img_header = _unsigned_image_storage_for_fits_write(img)
            return TensorHDU(
                data=img,
                header=_merge_fits_write_header(
                    _write_boundary_header(header), img_header
                ),
            )
        return _TableHDUWriteProxy(item, Header())
    raise NotImplementedError(
        f"Unsupported HDU payload for compressed write: {type(item)}"
    )
