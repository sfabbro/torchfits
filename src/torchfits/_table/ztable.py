"""Tiled table compression (FITS 4.0 section 10.3; ``fpack -table``).

A *compressed table* (``ZTABLE = T``) is a binary table stored as row tiles
of ``ZTILELEN`` rows: each tile is one row of a ``BINTABLE`` whose columns
(``1QB``) hold that tile's bytes of the original column, transposed to
column-major order, optionally byte-shuffled, and compressed with ``ZCTYPn``
(``GZIP_1``, ``GZIP_2`` or ``RICE_1``). The original column formats live in
``ZFORMn`` and the original geometry in ``ZNAXIS1`` / ``ZNAXIS2`` /
``ZPCOUNT``. This is what ``fpack -table`` writes and ``funpack`` expands.

Reads
    Every table read of a compressed HDU is turned into a read of a
    *decoded local copy*: an uncompressed FITS file holding the same table at
    the same HDU index (the HDUs before it are empty placeholders), whose
    header is the one ``funpack`` restores. Only the row tiles a read touches
    and the columns it projects (plus its ``where=`` columns) are decoded
    (native, :mod:`torchfits._C` ``ztable_decode``, tiles and columns spread
    over the core thread pool); the rest of the copy is a hole of a sparse
    file. Everything after that -- the native table reader, scaling, nulls,
    strings, ``where=`` -- is the ordinary uncompressed read, so results are
    identical to a read of the ``funpack`` output. Copies live in a private
    temporary directory, are reused by later reads that need no more than
    they hold (one decode for a whole scan), and are removed at exit.

Writes
    :func:`compress_file` rewrites a FITS file with selected binary-table
    HDUs tile-compressed (``ztable_encode``, parallel per tile and column);
    :func:`decompress_file` restores them. Both copy every other HDU byte for
    byte. Codec defaults are fpack's (``fits_compress_table``): ``RICE_1``
    for 32-bit integers, ``GZIP_2`` (byte-shuffled) for 16/64-bit integers
    and floats, ``GZIP_1`` for bytes, logicals, bits and strings -- except
    complex columns, which get ``GZIP_1``: CFITSIO labels them ``GZIP_2``
    without shuffling them and then cannot expand its own output.
"""

from __future__ import annotations

import atexit
import os
import re
import shutil
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

FITS_BLOCK = 2880
CODECS = ("GZIP_1", "GZIP_2", "RICE_1")
# fpack's default: tiles of about 10 MB of uncompressed rows.
DEFAULT_TILE_BYTES = 10_000_000

# Keywords of a compressed table that the uncompressed table does not carry.
_DROPPED = ("ZTABLE", "ZTILELEN", "ZNAXIS1", "ZNAXIS2", "ZPCOUNT")

_FORM_RE = re.compile(r"^\s*(\d*)\s*([A-Za-z])\s*([A-Za-z]?)")


# ---------------------------------------------------------------------------
# header cards
# ---------------------------------------------------------------------------


def _key(card: str) -> str:
    return card[:8].rstrip()


def _cards(text: str | bytes) -> list[str]:
    """The 80-character cards of a header, up to (excluding) ``END``."""
    if isinstance(text, (bytes, bytearray)):
        text = bytes(text).decode("ascii", errors="replace")
    out: list[str] = []
    for i in range(0, len(text) - len(text) % 80, 80):
        card = text[i : i + 80]
        if card.startswith("END") and card[3:8].strip() == "":
            break
        out.append(card)
    return out


def _value_text(card: str) -> str:
    """The value field of a ``KEY = value / comment`` card (unparsed)."""
    if card[8:10] != "= ":
        return ""
    body = card[10:]
    if body.lstrip().startswith("'"):
        start = body.index("'")
        i = start + 1
        while i < len(body):
            if body[i] == "'":
                if i + 1 < len(body) and body[i + 1] == "'":
                    i += 2
                    continue
                return body[start : i + 1]
            i += 1
        return body[start:]
    return body.split("/", 1)[0].strip()


def _string_value(card: str) -> str:
    raw = _value_text(card).strip()
    if raw.startswith("'"):
        raw = raw[1:]
        if raw.endswith("'"):
            raw = raw[:-1]
        return raw.replace("''", "'").rstrip()
    return raw


def _int_value(cards: Sequence[str], key: str, default: Optional[int] = None) -> int:
    for card in cards:
        if _key(card) == key:
            try:
                return int(float(_value_text(card)))
            except ValueError:
                raise ValueError(f"invalid {key} value in header") from None
    if default is None:
        raise ValueError(f"missing {key} keyword")
    return default


def _logical_value(cards: Sequence[str], key: str) -> bool:
    for card in cards:
        if _key(card) == key:
            return _value_text(card).strip().upper() == "T"
    return False


def _find(cards: Sequence[str], key: str) -> int:
    for i, card in enumerate(cards):
        if _key(card) == key:
            return i
    return -1


def _comment(card: str) -> str:
    value = _value_text(card)
    rest = card[10:]
    pos = rest.find(value) + len(value) if value else 0
    tail = rest[pos:]
    if "/" in tail:
        return tail.split("/", 1)[1].strip()
    return ""


def _card(key: str, value: str, comment: str = "") -> str:
    """A fixed-format card: ``value`` already formatted (right-justified ints)."""
    text = f"{key:<8}= {value:>20}"
    if comment:
        text += f" / {comment}"
    return text[:80].ljust(80)


def _int_card(key: str, value: int, comment: str = "") -> str:
    return _card(key, str(int(value)), comment)


def _str_card(key: str, value: str, comment: str = "") -> str:
    quoted = "'" + value.replace("'", "''").ljust(8) + "'"
    text = f"{key:<8}= {quoted:<20}"
    if comment:
        text += f" / {comment}"
    return text[:80].ljust(80)


def _renamed(card: str, key: str) -> str:
    return f"{key:<8}" + card[8:]


def header_block(cards: Iterable[str]) -> bytes:
    """Header bytes: the cards, ``END``, blank padding to a FITS block."""
    text = "".join(c[:80].ljust(80) for c in cards) + "END".ljust(80)
    text += " " * (-len(text) % FITS_BLOCK)
    return text.encode("ascii", errors="replace")


def is_ztable_cards(cards: Sequence[str]) -> bool:
    if not cards or _string_value(cards[0]).upper() != "BINTABLE":
        return False
    return _logical_value(cards, "ZTABLE")


def is_ztable_header(header: Any) -> bool:
    """True for the header (dict-like) of a tile-compressed table HDU."""
    try:
        value = header.get("ZTABLE")
        xtension = str(header.get("XTENSION", "")).strip().upper()
    except AttributeError:
        return False
    if xtension != "BINTABLE":
        return False
    if isinstance(value, bool):
        return value
    return isinstance(value, str) and value.strip().upper() in {"T", "TRUE"}


def uncompressed_cards(cards: Sequence[str]) -> list[str]:
    """The header ``funpack`` (``fits_uncompress_table``) restores."""
    out = list(cards)
    for plain, packed in (("NAXIS1", "ZNAXIS1"), ("NAXIS2", "ZNAXIS2")):
        src = _find(out, packed)
        dst = _find(out, plain)
        if src < 0 or dst < 0:
            raise ValueError(f"tile-compressed table without {packed}")
        out[dst] = _renamed(out[src], plain)
    src = _find(out, "ZPCOUNT")
    dst = _find(out, "PCOUNT")
    if src >= 0 and dst >= 0:
        out[dst] = _renamed(out[src], "PCOUNT")
    ncols = _int_value(out, "TFIELDS", 0)
    for n in range(1, ncols + 1):
        zform = _find(out, f"ZFORM{n}")
        tform = _find(out, f"TFORM{n}")
        if zform < 0 or tform < 0:
            raise ValueError(f"tile-compressed table without ZFORM{n}")
        out[tform] = _renamed(out[zform], f"TFORM{n}")
    drop = set(_DROPPED) | {"CHECKSUM", "DATASUM"}
    drop |= {f"ZFORM{n}" for n in range(1, ncols + 1)}
    drop |= {f"ZCTYP{n}" for n in range(1, ncols + 1)}
    if _find(out, "THEAP") >= 0:
        try:
            theap = _int_value(out, "THEAP")
        except ValueError:
            theap = None  # the reads report it
        if theap is not None and theap < _int_value(out, "NAXIS1") * _int_value(
            out, "NAXIS2"
        ):
            # A THEAP inside the stored rows places the compressed table's
            # heap, not the restored one's (which then follows its rows).
            drop.add("THEAP")
    out = [c for c in out if _key(c) not in drop]
    for i, card in enumerate(out):
        if _key(card) == "ZHECKSUM":
            out[i] = _renamed(card, "CHECKSUM")
        elif _key(card) == "ZDATASUM":
            out[i] = _renamed(card, "DATASUM")
    return out


def stored_table_header(path: str, hdu: int) -> Any:
    """``read_header(path, hdu)``, except that a tile-compressed table is
    described by the header of the table it stores, as funpack restores it
    (what every reader of its columns expects: TFORMn, TNULLn, NAXISn)."""
    import torchfits

    header = torchfits.read_header(path, hdu)
    if not is_ztable_header(header):
        return header
    from .. import _core_api as core
    from .._hdu.card import _reassemble_longstr_cards
    from .._hdu.header import Header
    from ..header_parser import fast_parse_header_cards

    text = core.read_header_string(path, int(hdu))
    return Header(
        _reassemble_longstr_cards(
            fast_parse_header_cards(uncompressed_header_text(text))
        )
    )


def uncompressed_header_text(text: str) -> str:
    """:func:`uncompressed_cards` on a header string (cards + ``END``)."""
    cards = _cards(text)
    if not is_ztable_cards(cards):
        return text
    try:
        return "".join(uncompressed_cards(cards)) + "END".ljust(80)
    except ValueError:
        return text  # a damaged ZTABLE header: its reads report the damage


# ---------------------------------------------------------------------------
# codecs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Form:
    letter: str  # type letter (P/Q for variable-length arrays)
    elem: str  # element letter
    repeat: int

    @property
    def vla(self) -> bool:
        return self.letter in ("P", "Q")


def _parse_form(text: str) -> _Form:
    m = _FORM_RE.match(text)
    if not m:
        raise ValueError(f"invalid TFORM {text!r}")
    repeat = int(m.group(1)) if m.group(1) else 1
    letter = m.group(2).upper()
    elem = m.group(3).upper() if letter in ("P", "Q") else letter
    return _Form(letter, elem, repeat)


def default_codec(form: _Form) -> str:
    """fpack's per-type default (complex columns: GZIP_1, see module doc)."""
    t = form.elem
    if t == "J":
        return "RICE_1"
    if t in ("I", "K", "E", "D"):
        return "GZIP_2"
    if t in ("C", "M"):
        return "GZIP_2" if form.vla else "GZIP_1"
    return "GZIP_1"


def _fit_codec(form: _Form, codec: str, *, strict: bool, name: str) -> str:
    """``codec`` adjusted to what the column type supports."""
    if codec == "RICE_1" and form.elem not in ("B", "I", "J"):
        if strict:
            raise ValueError(
                f"RICE_1 cannot compress column {name!r} (TFORM type "
                f"{form.elem!r}); RICE_1 takes 8/16/32-bit integer columns"
            )
        return default_codec(form)
    if (
        codec == "GZIP_2"
        and not form.vla
        and form.elem not in ("I", "J", "K", "E", "D")
    ):
        # Byte shuffling is a no-op for 1-byte types, and CFITSIO cannot
        # expand GZIP_2 complex columns: store the same bytes as GZIP_1.
        return "GZIP_1"
    return codec


def _normalize_codec(value: Any) -> str:
    text = str(value).strip().upper()
    if text == "GZIP":
        text = "GZIP_1"
    if text not in CODECS:
        raise ValueError(
            f"unsupported table compression {value!r}; choose from "
            f"{', '.join(CODECS)} (or True for fpack's per-column defaults)"
        )
    return text


def resolve_codecs(
    names: Sequence[str], tforms: Sequence[str], compress: Any
) -> list[str]:
    """One ``ZCTYPn`` per column for ``compress=`` (True, a codec, or a dict)."""
    forms = [_parse_form(t) for t in tforms]
    if compress is True or (isinstance(compress, str) and compress.lower() == "auto"):
        return [default_codec(f) for f in forms]
    if isinstance(compress, str):
        codec = _normalize_codec(compress)
        return [
            _fit_codec(f, codec, strict=False, name=n) for f, n in zip(forms, names)
        ]
    if isinstance(compress, dict):
        from .._errors import UnknownColumnError

        unknown = [k for k in compress if k not in names]
        if unknown:
            raise UnknownColumnError(
                f"compress= names unknown column(s) {unknown}; table columns: "
                f"{list(names)}"
            )
        out = []
        for f, n in zip(forms, names):
            if n in compress:
                out.append(
                    _fit_codec(f, _normalize_codec(compress[n]), strict=True, name=n)
                )
            else:
                out.append(default_codec(f))
        return out
    raise TypeError(
        "compress= must be True, a codec name ('GZIP_1', 'GZIP_2', 'RICE_1') "
        f"or a {{column: codec}} dict, got {type(compress).__name__}"
    )


def default_tile_rows(naxis1: int, nrows: int) -> int:
    rows = max(1, DEFAULT_TILE_BYTES // max(1, naxis1))
    return max(1, min(rows, nrows))


def compressed_cards(
    cards: Sequence[str],
    *,
    codecs: Sequence[str],
    tile_rows: int,
    ntiles: int,
    heap_size: int,
    max_len: Sequence[int],
) -> list[str]:
    """The compressed-table header of an uncompressed one (CFITSIO layout)."""
    out = list(cards)
    ncols = _int_value(out, "TFIELDS")
    naxis1 = _int_value(out, "NAXIS1")
    naxis2 = _int_value(out, "NAXIS2")
    theap = _find(out, "THEAP")
    if theap >= 0:
        if _int_value(out, "THEAP") != naxis1 * naxis2:
            raise ValueError(
                "tables whose heap does not follow the rows (THEAP gap) cannot "
                "be tile-compressed"
            )
        del out[theap]
    extra = [
        _card("ZTABLE", "T", "this is a compressed table"),
        _int_card("ZTILELEN", tile_rows, "number of rows in each tile"),
        _renamed(out[_find(out, "NAXIS1")], "ZNAXIS1"),
        _renamed(out[_find(out, "NAXIS2")], "ZNAXIS2"),
        _renamed(out[_find(out, "PCOUNT")], "ZPCOUNT"),
    ]
    for key, value in (
        ("NAXIS1", ncols * 16),
        ("NAXIS2", ntiles),
        ("PCOUNT", heap_size),
    ):
        i = _find(out, key)
        out[i] = _int_card(key, value, _comment(out[i]))
    for i, card in enumerate(out):
        if _key(card) == "CHECKSUM":
            out[i] = _renamed(card, "ZHECKSUM")
        elif _key(card) == "DATASUM":
            out[i] = _renamed(card, "ZDATASUM")
    for n in range(1, ncols + 1):
        i = _find(out, f"TFORM{n}")
        extra.append(_renamed(out[i], f"ZFORM{n}"))
        out[i] = _str_card(f"TFORM{n}", f"1QB({int(max_len[n - 1])})", _comment(out[i]))
    for n in range(1, ncols + 1):
        extra.append(
            _str_card(f"ZCTYP{n}", codecs[n - 1], "compression algorithm for column")
        )
    return out + extra


# ---------------------------------------------------------------------------
# file layout helpers
# ---------------------------------------------------------------------------

_PRIMARY = header_block(
    [
        _card("SIMPLE", "T", "file does conform to FITS standard"),
        _int_card("BITPIX", 8),
        _int_card("NAXIS", 0),
        _card("EXTEND", "T"),
    ]
)
_PLACEHOLDER = header_block(
    [
        _str_card("XTENSION", "IMAGE", "empty placeholder HDU"),
        _int_card("BITPIX", 8),
        _int_card("NAXIS", 0),
        _int_card("PCOUNT", 0),
        _int_card("GCOUNT", 1),
    ]
)


@dataclass(frozen=True)
class _TableGeometry:
    naxis1: int
    naxis2: int
    pcount: int
    theap: int
    ncols: int
    tile_rows: int

    @property
    def data_size(self) -> int:
        return self.naxis1 * self.naxis2 + self.pcount

    @property
    def heap_size(self) -> int:
        return self.pcount - (self.theap - self.naxis1 * self.naxis2)

    @property
    def ntiles(self) -> int:
        if self.naxis2 == 0:
            return 0
        return (self.naxis2 - 1) // self.tile_rows + 1

    def rows_in_tiles(self, tiles: Sequence[int]) -> int:
        """Rows the tiles numbered ``tiles`` hold (the last one may be short)."""
        return sum(min(self.tile_rows, self.naxis2 - t * self.tile_rows) for t in tiles)


def _geometry(packed: Sequence[str], plain: Sequence[str]) -> _TableGeometry:
    naxis1 = _int_value(plain, "NAXIS1")
    naxis2 = _int_value(plain, "NAXIS2")
    pcount = _int_value(plain, "PCOUNT", 0)
    theap = _int_value(plain, "THEAP", naxis1 * naxis2)
    tile = _int_value(packed, "ZTILELEN")
    # The packed THEAP places the compressed heap: it is checked against the
    # compressed rows (uncompressed_cards keeps it only when it also fits
    # the restored rows, as fpack's THEAP gap does).
    stored = _int_value(packed, "NAXIS1", 0) * _int_value(packed, "NAXIS2", 0)
    if (
        min(naxis1, naxis2, pcount) < 0
        or theap < naxis1 * naxis2
        or _int_value(packed, "THEAP", stored) < stored
    ):
        raise ValueError("corrupt tile-compressed table: invalid ZNAXISn/ZPCOUNT")
    if theap - naxis1 * naxis2 > pcount:
        raise ValueError("corrupt tile-compressed table: THEAP past ZPCOUNT")
    if naxis2 > 0 and tile < 1:
        raise ValueError("corrupt tile-compressed table: ZTILELEN must be positive")
    tile = min(max(tile, 1), max(naxis2, 1))
    return _TableGeometry(
        naxis1, naxis2, pcount, theap, _int_value(plain, "TFIELDS", 0), tile
    )


def _stored_limit(src: str) -> Optional[int]:
    """Upper bound of the bytes ``src`` can hold (None: unknown)."""
    try:
        size = os.path.getsize(src)
        with open(src, "rb") as f:
            magic = f.read(2)
    except (OSError, TypeError, ValueError):
        return None
    # CFITSIO expands a wrapped file in memory: its FITS bytes exceed the
    # file size by up to the wrapper's ratio (deflate: 1032:1; compress and
    # bzip2 have no useful bound).
    if magic == b"\x1f\x8b":
        return size * 1032
    if magic in (b"\x1f\x9d", b"BZ"):
        return None
    return size


def _check_plausible(
    packed: Sequence[str],
    geom: _TableGeometry,
    src: Optional[str] = None,
    tiles: Optional[Sequence[int]] = None,
) -> None:
    """Refuse a decoded size no compression ratio could explain.

    zlib's ratio is at most about 1032:1 and RICE_1 about 200:1; a header
    claiming more is corrupt (and would otherwise reserve a huge file).
    The header's sizes must explain the whole table; what the file can hold
    (a header may claim a heap the file does not have) must explain the
    rows of the tiles read (``tiles``; None: every tile), since a file cut
    after them still serves them.
    """
    stored = _int_value(packed, "NAXIS1", 0) * _int_value(packed, "NAXIS2", 0)
    stored += _int_value(packed, "PCOUNT", 0)
    _refuse_implausible("ZNAXIS1 x ZNAXIS2 + ZPCOUNT", geom.data_size, stored)
    limit = _stored_limit(src) if src is not None else None
    if limit is None or limit >= stored:
        return
    # The file holds less than the header claims: what it holds must explain
    # what this read decodes. The rows of requested tiles leave out the VLA
    # heap they point into, so for ``tiles`` this is a lower bound; a header
    # that lies about its heap is bounded only by its own claim above.
    if tiles is None:
        _refuse_implausible("ZNAXIS1 x ZNAXIS2 + ZPCOUNT", geom.data_size, limit)
    else:
        rows = geom.naxis1 * geom.rows_in_tiles(tiles)
        _refuse_implausible("the rows of the tiles read", rows, limit)


def _refuse_implausible(what: str, decoded: int, stored: int) -> None:
    if decoded > 4096 * stored + (1 << 20):
        raise ValueError(
            f"corrupt tile-compressed table: {what} = {decoded} bytes cannot "
            f"come from {stored} compressed bytes"
        )


def _native() -> Any:
    import torchfits._C as cpp

    return cpp


def _write_decoded(
    src: str,
    index: int,
    packed: Sequence[str],
    out_path: str,
    *,
    columns: Optional[Sequence[int]] = None,
    tiles: Optional[Sequence[int]] = None,
    placeholders: bool = True,
) -> None:
    """Write an uncompressed copy of HDU ``index`` of ``src`` to ``out_path``.

    With ``placeholders`` the table lands at the same HDU index behind empty
    HDUs; otherwise it is appended to ``out_path`` (which must exist) as is.
    """
    plain = uncompressed_cards(packed)
    geom = _geometry(packed, plain)
    _check_plausible(packed, geom, src, tiles)
    mode = "wb" if placeholders else "r+b"
    with open(out_path, mode) as f:
        if placeholders:
            f.write(_PRIMARY)
            for _ in range(index - 1):
                f.write(_PLACEHOLDER)
        else:
            f.seek(0, os.SEEK_END)
        f.write(header_block(plain))
        data_offset = f.tell()
        end = data_offset + geom.data_size
        f.truncate(end + (-end % FITS_BLOCK))
    if (tiles is not None and not tiles) or (columns is not None and not columns):
        return
    _native().ztable_decode(
        src,
        index,
        out_path,
        data_offset,
        data_offset + geom.theap,
        geom.heap_size,
        list(columns) if columns is not None else [],
        list(tiles) if tiles is not None else [],
    )


# ---------------------------------------------------------------------------
# reads: the decoded local copy
# ---------------------------------------------------------------------------


@dataclass
class _Entry:
    path: str
    columns: Optional[frozenset[int]]  # None: every column
    tiles: Optional[frozenset[int]]  # None: every tile
    pid: int
    nbytes: int = 0  # allocated (a partial copy is sparse)
    pinned: bool = False  # kept until exit (datasets hand it to workers)
    used_ns: int = field(default_factory=time.monotonic_ns)  # last handed out

    def covers(
        self, columns: Optional[frozenset[int]], tiles: Optional[frozenset[int]]
    ) -> bool:
        if self.columns is not None and (
            columns is None or not columns <= self.columns
        ):
            return False
        if self.tiles is not None and (tiles is None or not tiles <= self.tiles):
            return False
        return True


# Decoded copies kept per process (least recently used dropped first). A
# reader that reopens its copy per batch (scans) relies on it staying put,
# so copies are never dropped just because a newer one covers them.
_MAX_ENTRIES = 16
_MAX_BYTES = 4 << 30
# A copy handed out this recently may not be open yet (another thread's
# read is between localize() and its open): it outlives the budgets.
_GRACE_NS = 10_000_000_000
_lock = threading.Lock()
_flags: "OrderedDict[tuple[Any, ...], Optional[tuple[int, tuple[str, ...]]]]" = (
    OrderedDict()
)
_entries: "OrderedDict[tuple[Any, ...], list[_Entry]]" = OrderedDict()
_key_locks: dict[tuple[Any, ...], threading.Lock] = {}
_tmpdir: dict[int, str] = {}


# A file version is only trusted for caching once its timestamps are this
# old: a rewrite within one timestamp tick (2 s on FAT) keeps the same
# (size, mtime, ctime), so a younger file is looked at again on every read
# (the native metadata cache applies the same rule).
_MIN_AGE_NS = 3_000_000_000


def _identity(path: str) -> Optional[tuple[Any, ...]]:
    """A cache key for the version of ``path``; None when it has none (a URL)
    or is too young to be told from a same-tick rewrite."""
    try:
        st = os.stat(path)
    except (OSError, ValueError, TypeError):
        return None
    if time.time_ns() - max(st.st_mtime_ns, st.st_ctime_ns) < _MIN_AGE_NS:
        return None
    return (
        os.path.abspath(path),
        st.st_dev,
        st.st_ino,
        st.st_size,
        st.st_mtime_ns,
        st.st_ctime_ns,
    )


def _resolve_index(path: str, hdu: Any) -> Optional[int]:
    if isinstance(hdu, bool):
        return None
    if isinstance(hdu, int):
        return hdu if hdu >= 1 else None
    if isinstance(hdu, str) and hdu.strip() and hdu.strip().lower() != "auto":
        from .write import _resolve_table_hdu_index_and_columns

        try:
            return int(_resolve_table_hdu_index_and_columns(path, hdu)[0])
        except Exception:  # noqa: BLE001 - the read itself reports the lookup error
            return None
    return None


def _packed_cards(path: str, index: int) -> Optional[tuple[str, ...]]:
    from .. import _core_api as core

    try:
        text = core.read_header_string(path, index)
    except Exception:  # noqa: BLE001 - the read itself reports a bad HDU/file
        return None
    cards = _cards(text)
    return tuple(cards) if is_ztable_cards(cards) else None


def ztable_info(path: Any, hdu: Any) -> Optional[tuple[int, tuple[str, ...]]]:
    """``(index, compressed header cards)`` when ``hdu`` of ``path`` is a
    tile-compressed table, else ``None`` (cached per file version)."""
    if isinstance(path, os.PathLike):
        path = os.fspath(path)
    if not isinstance(path, str):
        return None
    ident = _identity(path)
    if ident is None:
        index = _resolve_index(path, hdu)
        if index is None:
            return None
        cards = _packed_cards(path, index)
        return None if cards is None else (index, cards)
    key = (ident, hdu)
    with _lock:
        if key in _flags:
            _flags.move_to_end(key)
            return _flags[key]
    index = _resolve_index(path, hdu)
    found: Optional[tuple[int, tuple[str, ...]]] = None
    if index is not None:
        cards = _packed_cards(path, index)
        if cards is not None:
            found = (index, cards)
    with _lock:
        _flags[key] = found
        while len(_flags) > 512:
            _flags.popitem(last=False)
    return found


def _private_dir() -> str:
    pid = os.getpid()
    with _lock:
        path = _tmpdir.get(pid)
        if path is None or not os.path.isdir(path):
            path = tempfile.mkdtemp(prefix="torchfits-ztable-")
            _tmpdir[pid] = path
            # multiprocessing children (DataLoader workers) leave through
            # os._exit, which skips atexit but runs these finalizers.
            from multiprocessing import util

            util.Finalize(None, _cleanup, exitpriority=0)
        return path


def _after_fork_in_child() -> None:
    global _lock
    _lock = threading.Lock()
    _key_locks.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


@atexit.register
def _cleanup() -> None:
    path = _tmpdir.pop(os.getpid(), None)
    if path:
        shutil.rmtree(path, ignore_errors=True)


def clear_cache() -> None:
    """Drop the decoded copies this process made (and the detection cache)."""
    with _lock:
        _flags.clear()
        stale = [e for entries in _entries.values() for e in entries]
        _entries.clear()
    for entry in stale:
        if entry.pid == os.getpid():
            try:
                os.unlink(entry.path)
            except OSError:
                pass


def _column_indices(
    plain: Sequence[str], names: Optional[Iterable[str]]
) -> Optional[frozenset[int]]:
    """0-based indices of the named columns (reader names), or None for all."""
    if names is None:
        return None
    from ..fits_schema import _reader_column_name

    ncols = _int_value(plain, "TFIELDS", 0)
    ttype = {}
    for card in plain:
        key = _key(card)
        if key.startswith("TTYPE") and key[5:].isdigit():
            ttype[int(key[5:])] = _string_value(card)
    seen: set[str] = set()
    by_name = {
        _reader_column_name(ttype.get(i), i, seen): i - 1 for i in range(1, ncols + 1)
    }
    wanted = set()
    for name in names:
        if name not in by_name:
            return None  # the read reports the unknown column
        wanted.add(by_name[name])
    return frozenset(wanted)


def tile_spans(
    nrows: int, tile_rows: int, row_ranges: Sequence[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Half-open, sorted, merged row-tile ranges holding *row_ranges* of a
    table of *nrows* rows tiled every *tile_rows* rows (the decoder and the
    remote prefetcher map rows to tiles through this one function)."""
    from .._io_engine.range_cache import coalesce

    clipped = ((max(0, int(a)), min(nrows, int(b))) for a, b in row_ranges)
    return coalesce(
        (a // tile_rows, (b - 1) // tile_rows + 1) for a, b in clipped if b > a
    )


def _tile_set(
    geom: _TableGeometry, row_ranges: Optional[Sequence[tuple[int, int]]]
) -> Optional[frozenset[int]]:
    if row_ranges is None:
        return None
    tiles = {
        t
        for first, stop in tile_spans(geom.naxis2, geom.tile_rows, row_ranges)
        for t in range(first, stop)
    }
    if len(tiles) >= geom.ntiles:
        return None
    return frozenset(tiles)


def _evict_locked(newest: _Entry) -> list[_Entry]:
    """Drop least recently used copies beyond the count and byte budgets."""
    me = os.getpid()
    dropped: list[_Entry] = []
    while True:
        live = [e for es in _entries.values() for e in es if not e.pinned]
        total = sum(e.nbytes for e in live)
        if len(live) <= _MAX_ENTRIES and total <= _MAX_BYTES:
            return dropped
        now = time.monotonic_ns()
        victim = next(
            (e for e in live if e is not newest and now - e.used_ns >= _GRACE_NS),
            None,
        )
        if victim is None:
            return dropped
        for key, entries in list(_entries.items()):
            if victim in entries:
                entries.remove(victim)
                if not entries:
                    del _entries[key]
                break
        if victim.pid == me:
            dropped.append(victim)


def row_ranges_for(
    *,
    row_slice: Any = None,
    rows: Optional[Sequence[int]] = None,
    start_row: int = 1,
    num_rows: int = -1,
) -> Optional[list[tuple[int, int]]]:
    """0-based half-open row spans of a read's row arguments (None: all)."""
    if row_slice is not None:
        from .utils import _normalize_row_slice

        start_row, num_rows = _normalize_row_slice(row_slice)
    if rows is not None:
        try:
            picked = sorted({int(r) for r in rows})
        except (TypeError, ValueError):
            return None
        if any(r < 0 for r in picked):
            return None
        spans = [(r, r + 1) for r in picked]
        if row_slice is None:
            return spans
        first = max(0, int(start_row) - 1)
        stop = (
            (1 << 62)
            if num_rows is None or int(num_rows) < 0
            else first + int(num_rows)
        )
        return [(first + a, first + b) for a, b in spans if first + a < stop]
    first = max(0, int(start_row) - 1)
    if num_rows is None or int(num_rows) < 0:
        return None if first == 0 else [(first, 1 << 62)]
    return [(first, first + int(num_rows))]


def localize(
    path: Any,
    hdu: Any,
    *,
    columns: Optional[Sequence[str]] = None,
    row_slice: Any = None,
    rows: Optional[Sequence[int]] = None,
    start_row: int = 1,
    num_rows: int = -1,
    where: Optional[str] = None,
    row_ranges: Any = "auto",
    pin: bool = False,
) -> tuple[Any, Any]:
    """``(path, hdu)`` of a decoded local copy when ``hdu`` is compressed.

    The row arguments are those of the read (``row_slice`` / ``rows`` /
    ``start_row`` + ``num_rows``), or explicit 0-based half-open
    ``row_ranges``; ``columns`` is the projection (``None``: every column)
    and ``where=`` adds the columns its predicate names. Anything that is not
    a tile-compressed table comes back unchanged. ``pin=True`` keeps the
    copy until the process exits (it is never evicted).
    """
    info = ztable_info(path, hdu)
    if info is None:
        return path, hdu
    if isinstance(row_ranges, str):
        try:
            row_ranges = row_ranges_for(
                row_slice=row_slice, rows=rows, start_row=start_row, num_rows=num_rows
            )
        except (TypeError, ValueError):
            row_ranges = None  # the read reports its own argument error
    index, packed = info
    path = os.fspath(path)
    plain = uncompressed_cards(packed)
    geom = _geometry(packed, plain)
    names: Optional[list[str]] = list(columns) if columns else None
    if names is not None and where is not None:
        from .._io_engine.remote_partial import where_columns

        extra = where_columns(where)
        names = None if extra is None else [*names, *extra]
    cols = _column_indices(plain, names)
    tiles = _tile_set(geom, row_ranges)
    ident = _identity(path)
    if ident is None:
        # No trusted version: decode for this read only (dropped first).
        ident = (path, os.getpid(), time.monotonic_ns())
    key = (ident, index)
    with _lock:
        for entry in _entries.get(key, []):
            if entry.covers(cols, tiles) and os.path.exists(entry.path):
                _entries.move_to_end(key)
                entry.pinned = entry.pinned or pin
                entry.used_ns = time.monotonic_ns()
                return entry.path, index
        key_lock = _key_locks.setdefault(key, threading.Lock())
    with key_lock:
        with _lock:
            for entry in _entries.get(key, []):
                if entry.covers(cols, tiles) and os.path.exists(entry.path):
                    entry.pinned = entry.pinned or pin
                    entry.used_ns = time.monotonic_ns()
                    return entry.path, index
        fd, out = tempfile.mkstemp(suffix=".fits", dir=_private_dir())
        os.close(fd)
        try:
            _write_decoded(
                path,
                index,
                packed,
                out,
                columns=sorted(cols) if cols is not None else None,
                tiles=sorted(tiles) if tiles is not None else None,
            )
        except BaseException:
            try:
                os.unlink(out)
            except OSError:
                pass
            raise
        try:
            nbytes = int(getattr(os.stat(out), "st_blocks", 0)) * 512
        except OSError:
            nbytes = 0
        entry = _Entry(out, cols, tiles, os.getpid(), nbytes, pin)
        evicted: list[_Entry] = []
        with _lock:
            _entries.setdefault(key, []).append(entry)
            _entries.move_to_end(key)
            evicted = _evict_locked(entry)
        for old in evicted:
            try:
                os.unlink(old.path)
            except OSError:
                pass
        return out, index


def reject_mutation(header_map: Any, path: str, hdu: Any, op: str) -> None:
    """Refuse an in-place table edit of a tile-compressed table."""
    if is_ztable_header(header_map):
        raise ValueError(
            f"{op}: HDU {hdu!r} of {path} is a tile-compressed table (ZTABLE); "
            "in-place edits are not supported -- decompress it first "
            "(torchfits decompress) and compress the result again"
        )


# ---------------------------------------------------------------------------
# whole files: compress / decompress
# ---------------------------------------------------------------------------


def _walk(path: str) -> list[tuple[int, int, int, bytes]]:
    """``(header_start, data_start, end, header_bytes)`` of every HDU."""
    from .._fits_structure import iter_fits_hdus

    out = []
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        extents = list(iter_fits_hdus(f, size))
        for ext in extents:
            f.seek(ext.header_start)
            out.append(
                (
                    ext.header_start,
                    ext.data_start,
                    min(ext.end, size),
                    f.read(ext.data_start - ext.header_start),
                )
            )
    return out


def _copy_range(src: Any, dst: Any, start: int, end: int) -> None:
    src.seek(start)
    left = end - start
    while left > 0:
        chunk = src.read(min(left, 8 << 20))
        if not chunk:
            break
        dst.write(chunk)
        left -= len(chunk)
    pad = -dst.tell() % FITS_BLOCK
    if pad:
        dst.write(b"\0" * pad)


def compressible(cards: Sequence[str]) -> bool:
    """A binary table with rows and columns that is not already compressed."""
    if not cards or _string_value(cards[0]).upper() != "BINTABLE":
        return False
    if _logical_value(cards, "ZTABLE") or _logical_value(cards, "ZIMAGE"):
        return False
    return _int_value(cards, "NAXIS2", 0) > 0 and _int_value(cards, "TFIELDS", 0) > 0


def _column_names_tforms(cards: Sequence[str]) -> tuple[list[str], list[str]]:
    from ..fits_schema import _reader_column_name

    ncols = _int_value(cards, "TFIELDS", 0)
    ttype: dict[int, str] = {}
    tform: dict[int, str] = {}
    for card in cards:
        key = _key(card)
        if key.startswith("TTYPE") and key[5:].isdigit():
            ttype[int(key[5:])] = _string_value(card)
        elif key.startswith("TFORM") and key[5:].isdigit():
            tform[int(key[5:])] = _string_value(card)
    seen: set[str] = set()
    names = [_reader_column_name(ttype.get(i), i, seen) for i in range(1, ncols + 1)]
    return names, [tform.get(i, "") for i in range(1, ncols + 1)]


def compress_file(
    src: str,
    dst: str,
    *,
    hdus: Optional[Iterable[int]] = None,
    compress: Any = True,
    tile_rows: Optional[int] = None,
) -> list[int]:
    """Write ``src`` to the new file ``dst`` with binary tables compressed.

    ``hdus``: the HDU indices to compress (default: every binary table with
    rows); others are copied byte for byte. Returns the compressed indices.
    """
    if tile_rows is not None and (isinstance(tile_rows, bool) or int(tile_rows) < 1):
        raise ValueError("tile_rows must be a positive integer")
    wanted = None if hdus is None else {int(h) for h in hdus}
    done: list[int] = []
    restamp: list[int] = []
    layout = _walk(src)
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        for index, (hstart, dstart, end, raw) in enumerate(layout):
            cards = _cards(raw)
            if (
                index == 0
                or (wanted is not None and index not in wanted)
                or not compressible(cards)
            ):
                _copy_range(fin, fout, hstart, end)
                continue
            names, tforms = _column_names_tforms(cards)
            codecs = resolve_codecs(names, tforms, compress)
            naxis1 = _int_value(cards, "NAXIS1")
            nrows = _int_value(cards, "NAXIS2")
            rows = (
                default_tile_rows(naxis1, nrows)
                if tile_rows is None
                else min(int(tile_rows), nrows)
            )
            ntiles = (nrows - 1) // rows + 1
            # Placeholder values of the final widths: only PCOUNT and the
            # TFORMn maxima change once the heap is written.
            head = compressed_cards(
                cards,
                codecs=codecs,
                tile_rows=rows,
                ntiles=ntiles,
                heap_size=0,
                max_len=[0] * len(names),
            )
            hpos = fout.tell()
            fout.write(header_block(head))
            fout.flush()
            data_offset = fout.tell()
            result = _native().ztable_encode(src, index, dst, data_offset, codecs, rows)
            final = compressed_cards(
                cards,
                codecs=list(result["codecs"]),
                tile_rows=int(result["tile_rows"]),
                ntiles=int(result["ntiles"]),
                heap_size=int(result["heap_size"]),
                max_len=list(result["max_len"]),
            )
            block = header_block(final)
            if len(block) != data_offset - hpos:
                raise RuntimeError("compressed table header changed size")
            fout.seek(hpos)
            fout.write(block)
            end_data = (
                data_offset
                + int(result["ntiles"]) * len(names) * 16
                + int(result["heap_size"])
            )
            fout.seek(0, os.SEEK_END)
            if fout.tell() < end_data:
                fout.truncate(end_data)
            fout.seek(end_data)
            pad = -end_data % FITS_BLOCK
            fout.write(b"\0" * pad)
            done.append(index)
            if _find(cards, "CHECKSUM") >= 0 or _find(cards, "DATASUM") >= 0:
                restamp.append(index)
    if restamp:
        import torchfits

        for index in restamp:
            torchfits.write_checksums(dst, index)
    return done


def decompress_file(
    src: str, dst: str, *, hdus: Optional[Iterable[int]] = None
) -> list[int]:
    """Write ``src`` to the new file ``dst`` with compressed tables expanded.

    Byte for byte what ``funpack`` writes for those HDUs (the restored header
    and data); every other HDU is copied unchanged. Returns the indices.
    """
    wanted = None if hdus is None else {int(h) for h in hdus}
    done: list[int] = []
    layout = _walk(src)
    with open(dst, "wb"):
        pass
    for index, (hstart, _dstart, end, raw) in enumerate(layout):
        cards = _cards(raw)
        if index > 0 and is_ztable_cards(cards) and (wanted is None or index in wanted):
            _write_decoded(src, index, cards, dst, placeholders=False)
            done.append(index)
            continue
        with open(src, "rb") as fin, open(dst, "r+b") as fout:
            fout.seek(0, os.SEEK_END)
            _copy_range(fin, fout, hstart, end)
    return done


__all__ = [
    "CODECS",
    "clear_cache",
    "compress_file",
    "compressed_cards",
    "decompress_file",
    "default_codec",
    "header_block",
    "is_ztable_cards",
    "is_ztable_header",
    "localize",
    "resolve_codecs",
    "uncompressed_cards",
    "stored_table_header",
    "uncompressed_header_text",
    "ztable_info",
]
