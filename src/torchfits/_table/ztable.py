"""Tiled table compression (FITS 4.0 section 10.3; ``fpack -table``).

A *compressed table* (``ZTABLE = T``) is a binary table stored as row tiles
of ``ZTILELEN`` rows: each tile is one row of a ``BINTABLE`` whose columns
(``1QB``) hold that tile's bytes of the original column, transposed to
column-major order, optionally byte-shuffled, and compressed with ``ZCTYPn``
(``GZIP_1``, ``GZIP_2`` or ``RICE_1``). The original column formats live in
``ZFORMn`` and the original geometry in ``ZNAXIS1`` / ``ZNAXIS2`` /
``ZPCOUNT``. This is what ``fpack -table`` writes and ``funpack`` expands.

Reads
    The native library reads these tables as it reads others
    (:mod:`torchfits._table.rows`). It unpacks the columns and the tiles that
    somebody wants, straight into the result.

Writes
    :func:`compress_file` rewrites a FITS file with selected binary-table
    HDUs tile-compressed (``pack_table`` of the native library, on several
    threads); :func:`decompress_file` restores them. Both copy every other HDU
    byte for byte. Codec defaults are fpack's (``fits_compress_table``): ``RICE_1``
    for 32-bit integers, ``GZIP_2`` (byte-shuffled) for 16/64-bit integers
    and floats, ``GZIP_1`` for bytes, logicals, bits and strings -- except
    complex columns, which get ``GZIP_1``: CFITSIO labels them ``GZIP_2``
    without shuffling them and then cannot expand its own output.
"""

from __future__ import annotations

import os
import re
from typing import Any, Iterable, NamedTuple, Optional, Sequence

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
    from .. import _core_api as core
    from .._hdu.header import Header
    from .._io_engine._hdu_lookup import call_with_lookup
    from .._io_engine.hdu_api import localize_metadata

    path, hdu = localize_metadata(path, hdu)
    text = call_with_lookup(path, hdu, core.read_header_string, path, hdu)
    return Header._from_text(uncompressed_header_text(text))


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


class _Form(NamedTuple):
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
    # Any keyword that begins like this one says where the heap is, as for CFITSIO.
    theap = next((i for i, c in enumerate(out) if c.startswith("THEAP")), -1)
    if theap >= 0:
        if _int_value(out[theap:], _key(out[theap])) != naxis1 * naxis2:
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


def tile_spans(
    nrows: int, tile_rows: int, row_ranges: Sequence[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Half-open, sorted, merged row-tile ranges holding *row_ranges* of a
    table of *nrows* rows tiled every *tile_rows* rows."""
    from .._io_engine.range_cache import coalesce

    clipped = ((max(0, int(a)), min(nrows, int(b))) for a, b in row_ranges)
    return coalesce(
        (a // tile_rows, (b - 1) // tile_rows + 1) for a, b in clipped if b > a
    )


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


def append_part(out: Any, path: str, start: int, end: int) -> None:
    """Copy these bytes of the FITS file ``path`` to the end of the open file
    ``out``, and fill its last block."""
    from torchfits import _native

    out.flush()
    _native.assemble_file(out.name, [(path, start, end)], at_end=True)
    size = out.seek(0, os.SEEK_END)
    out.write(b"\0" * (-size % FITS_BLOCK))


def compressible(cards: Sequence[str]) -> bool:
    """A binary table with rows and columns that is not already compressed."""
    if not cards or _string_value(cards[0]).upper() != "BINTABLE":
        return False
    if _logical_value(cards, "ZTABLE") or _logical_value(cards, "ZIMAGE"):
        return False
    return _int_value(cards, "NAXIS2", 0) > 0 and _int_value(cards, "TFIELDS", 0) > 0


def _column_names_tforms(cards: Sequence[str]) -> tuple[list[str], list[str]]:
    from ..fits_schema import reader_column_names

    ncols = _int_value(cards, "TFIELDS", 0)
    ttype: dict[int, str] = {}
    tform: dict[int, str] = {}
    for card in cards:
        key = _key(card)
        if key.startswith("TTYPE") and key[5:].isdigit():
            ttype[int(key[5:])] = _string_value(card)
        elif key.startswith("TFORM") and key[5:].isdigit():
            tform[int(key[5:])] = _string_value(card)
    numbers = range(1, ncols + 1)
    names = reader_column_names({i: ttype.get(i) for i in numbers})
    return list(names.values()), [tform.get(i, "") for i in numbers]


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
    with open(dst, "wb") as out:
        for index, (start, _data, end, raw) in enumerate(_walk(src)):
            cards = _cards(raw)
            if (
                index == 0
                or (wanted is not None and index not in wanted)
                or not compressible(cards)
            ):
                append_part(out, src, start, end)
                continue
            append_compressed(out, src, index, cards, compress, tile_rows)
            done.append(index)
            if _find(cards, "CHECKSUM") >= 0 or _find(cards, "DATASUM") >= 0:
                restamp.append(index)
    if restamp:
        import torchfits

        for index in restamp:
            torchfits.write_checksums(dst, index)
    return done


def append_compressed(
    out: Any,
    src: str,
    index: int,
    cards: Sequence[str],
    compress: Any = True,
    tile_rows: Optional[int] = None,
) -> None:
    """Write the table in HDU ``index`` of ``src``, which has these ``cards``,
    compressed to the end of the open file ``out``."""
    from torchfits import _native

    names, tforms = _column_names_tforms(cards)
    codecs = resolve_codecs(names, tforms, compress)
    nrows = _int_value(cards, "NAXIS2")
    rows = (
        default_tile_rows(_int_value(cards, "NAXIS1"), nrows)
        if tile_rows is None
        else min(int(tile_rows), nrows)
    )
    # Placeholder values of the final widths: only PCOUNT and the TFORMn maxima
    # change once the heap is written.
    head = header_block(
        compressed_cards(
            cards,
            codecs=codecs,
            tile_rows=rows,
            ntiles=(nrows - 1) // rows + 1,
            heap_size=0,
            max_len=[0] * len(names),
        )
    )
    start = out.tell()
    out.write(head)
    out.flush()
    data_start = start + len(head)
    ntiles, rows, heap_size, max_len, codecs = _native.pack_table(
        src, index, out.name, data_start, codecs, rows
    )
    final = header_block(
        compressed_cards(
            cards,
            codecs=codecs,
            tile_rows=rows,
            ntiles=ntiles,
            heap_size=heap_size,
            max_len=max_len,
        )
    )
    if len(final) != len(head):
        raise RuntimeError("compressed table header changed size")
    out.seek(start)
    out.write(final)
    end = data_start + ntiles * len(names) * 16 + heap_size
    out.flush()
    out.truncate(end + -end % FITS_BLOCK)
    out.seek(0, os.SEEK_END)


def append_plain(src: str, index: int, out: Any) -> None:
    """Write the table in a compressed HDU as it was before at the end of the
    open file ``out``, header and data byte for byte as ``funpack`` does."""
    from torchfits import _native

    out.flush()
    out.seek(_native.unpack_table(src, index, out.name, out.seek(0, os.SEEK_END)))


def plain_copy(src: str, index: int, folder: str) -> str:
    """A file in ``folder`` with the uncompressed table at the same index, behind
    HDUs without data."""
    out = os.path.join(folder, f"{index}-{abs(hash(src))}.fits")
    with open(out, "wb") as f:
        f.write(_PRIMARY + _PLACEHOLDER * (index - 1))
        append_plain(src, index, f)
    return out


def decompress_file(
    src: str, dst: str, *, hdus: Optional[Iterable[int]] = None
) -> list[int]:
    """Write ``src`` to the new file ``dst`` with compressed tables expanded.

    Byte for byte what ``funpack`` writes for those HDUs (the restored header
    and data); every other HDU is copied unchanged. Returns the indices.
    """
    wanted = None if hdus is None else {int(h) for h in hdus}
    done: list[int] = []
    with open(dst, "wb") as out:
        for index, (start, _data, end, raw) in enumerate(_walk(src)):
            if (
                index > 0
                and is_ztable_cards(_cards(raw))
                and (wanted is None or index in wanted)
            ):
                append_plain(src, index, out)
                done.append(index)
            else:
                append_part(out, src, start, end)
    return done


__all__ = [
    "CODECS",
    "compress_file",
    "compressed_cards",
    "decompress_file",
    "default_codec",
    "header_block",
    "is_ztable_cards",
    "is_ztable_header",
    "resolve_codecs",
    "uncompressed_cards",
    "stored_table_header",
    "uncompressed_header_text",
]
