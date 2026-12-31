"""Byte-level HDU splicing for in-place FITS edits.

HDU edits copy every HDU they do not insert or replace byte-for-byte and write
only the new HDU. Bytes after the last HDU that do not start an extension (which
CFITSIO ignores) are carried over verbatim at the end of the file. Decoding an untouched HDU and writing it back changed its
structure: tile-compressed images came back decompressed, scaled storage was
re-derived. The helpers here locate HDUs by their raw 2880-byte header blocks,
assemble the output from byte ranges, and publish it atomically.
"""

from __future__ import annotations

import contextlib
from typing import IO, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

from .. import _posix
from .._compression import open_wrapped, sniff
from .._errors import FITSFileNotFoundError
from ._file_ops import (
    _atomic_replace_target,
    _invalidate_written_target,
)

FITS_BLOCK = 2880
_CARD = 80
_COPY_CHUNK = 1 << 20

# A piece of the assembled file: literal bytes, or ``(path, start, end)``;
# ``end=None`` copies to the end of the stream (trailing bytes included). Or
# rows of a table, ``(count, tables, cells)``, whose cells come from the same
# rows of other tables; see ``assemble_file`` of ``_native``.
Piece = Union[
    bytes,
    Tuple[str, int, Optional[int]],
    Tuple[int, List[Tuple[str, int, int]], List[Tuple[int, int, int]]],
]


def open_fits_bytes(path: str) -> IO[bytes]:
    """Binary stream of the FITS bytes at ``path`` (decompressed for gzip and
    bzip2 files)."""
    stream = open_wrapped(path, sniff(path))
    return _posix.open_file(path) if stream is None else stream


def _header_cards(raw: bytes) -> List[str]:
    """80-character cards of a raw header, up to (excluding) END."""
    text = raw.decode("latin-1")
    cards: List[str] = []
    for i in range(0, len(text), _CARD):
        card = text[i : i + _CARD]
        if card.startswith("END") and not card[3:].strip():
            break
        cards.append(card)
    return cards


def _int_card(cards: Sequence[str], key: str, default: int = 0) -> int:
    for card in cards:
        if card[:8].rstrip() == key and card[8:10] == "= ":
            value = card[10:].split("/", 1)[0].strip()
            try:
                return int(value)
            except ValueError:
                return default
    return default


def _logical_card(cards: Sequence[str], key: str) -> bool:
    for card in cards:
        if card[:8].rstrip() == key and card[8:10] == "= ":
            return card[10:].split("/", 1)[0].strip() == "T"
    return False


def scan_hdus(
    path: str, *, to_change: bool = False
) -> List[Tuple[int, int, int, bytes]]:
    """``(header_start, data_start, end, raw_header)`` of every HDU.

    Offsets are into the FITS byte stream (after any whole-file decompression);
    ``end`` is the record-aligned start of the next HDU. Like CFITSIO, the scan
    stops at bytes after an HDU that do not begin with an ``XTENSION`` card
    (trailing junk, zero or blank padding). Whoever is about *to_change* a file that is
    compressed as a whole gets an error if its end is missing.
    """
    from torchfits import _native

    try:
        return _native.read_places(path, to_change=to_change)
    except FileNotFoundError:
        # Also a RuntimeError, as every reader's (FITSFileNotFoundError).
        raise FITSFileNotFoundError(f"FITS file not found: {path}") from None


def hdu_byte_spans(path: str) -> List[Tuple[int, int, int]]:
    """``(header_start, data_start, end)`` of every HDU, from the raw bytes."""
    return [(start, data, end) for start, data, end, _raw in scan_hdus(path)]


def _copy_range(src: IO[bytes], dst: IO[bytes], start: int, end: Optional[int]) -> None:
    src.seek(start)
    if end is None:
        while chunk := src.read(_COPY_CHUNK):
            dst.write(chunk)
        return
    remaining = end - start
    while remaining > 0:
        chunk = src.read(min(_COPY_CHUNK, remaining))
        if not chunk:
            raise ValueError(f"FITS file ends before byte {end}")
        dst.write(chunk)
        remaining -= len(chunk)


@contextlib.contextmanager
def edited_copy(path: str) -> Iterator[str]:
    """A path for the new version of ``path``, which it replaces atomically
    when the block ends without an error.

    This is an in-place edit, so a file the caller may not write is refused
    with :class:`PermissionError` even though the rename itself would only
    need a writable directory.
    """
    with _atomic_replace_target(path) as temp_path:
        yield temp_path
    _invalidate_written_target(path)


def publish_spliced(
    path: str, pieces: Iterable[Piece], *, restamp: Iterable[int] = ()
) -> None:
    """Atomically replace ``path`` with the concatenation of ``pieces``.

    ``restamp`` lists the HDU indices (in the new file) whose CHECKSUM/DATASUM
    are recomputed before the file is published.
    """
    from torchfits import _native

    with edited_copy(path) as temp_path:
        _native.assemble_file(temp_path, pieces)
        restamp_hdus(temp_path, restamp)


def restamp_hdus(path: str, hdus: Iterable[int]) -> None:
    for index in hdus:
        from .checksum_api import write_checksums

        write_checksums(path, hdu=index)


def _fixed_card(key: str, value: str, comment: str = "") -> str:
    # Fixed format (FITS 4.0 §4.2): a string's opening quote sits in column
    # 11, other values end in column 30.
    if value.startswith("'"):
        card = f"{key:<8}= {value:<20}"
    else:
        card = f"{key:<8}= {value:>20}"
    if comment:
        card += f" / {comment}"
    return card[:_CARD].ljust(_CARD)


def with_integer_cards(raw_header: bytes, **values: int) -> bytes:
    """The header with other values on these cards, which it has already."""
    cards = _header_cards(raw_header)
    for index, card in enumerate(cards):
        key = card[:8].rstrip()
        if key in values and card[8:10] == "= ":
            comment = card[10:].partition("/")[2].strip()
            cards[index] = _fixed_card(key, str(values.pop(key)), comment)
    if values:
        raise ValueError(f"the header lacks {', '.join(values)}")
    return _pad_header(cards)


def _pad_header(cards: Sequence[str]) -> bytes:
    return with_end("".join(cards).encode("latin-1"))


def with_end(cards: bytes) -> bytes:
    """The header with these cards."""
    size = len(cards) + _CARD
    return cards + b"END".ljust(_CARD + -size % FITS_BLOCK)


def empty_primary() -> bytes:
    """The HDU in front of a table that would be the first one."""
    return _pad_header(
        [
            _fixed_card("SIMPLE", "T", "file does conform to FITS standard"),
            _fixed_card("BITPIX", "8", "number of bits per data pixel"),
            _fixed_card("NAXIS", "0", "number of data axes"),
            _fixed_card("EXTEND", "T", "FITS dataset may contain extensions"),
        ]
    )


def _mandatory_axes(cards: Sequence[str], what: str) -> int:
    """Number of leading mandatory cards (first, BITPIX, NAXIS, NAXISn)."""
    naxis = _int_card(cards, "NAXIS")
    expected = ["BITPIX", "NAXIS"] + [f"NAXIS{i}" for i in range(1, naxis + 1)]
    got = [card[:8].rstrip() for card in cards[1 : 1 + len(expected)]]
    if got != expected:
        raise ValueError(f"{what}: mandatory keywords are out of order")
    return 1 + len(expected)


def _sizing_counts(cards: Sequence[str]) -> tuple[int, int]:
    """``(PCOUNT, GCOUNT)`` that size the data unit, defaults 0 and 1.

    CFITSIO reads both in any HDU and the last copy wins, so a converted
    header must carry exactly these values to describe the same bytes.
    """
    last = list(reversed(cards))
    return _int_card(last, "PCOUNT", 0), _int_card(last, "GCOUNT", 1)


def primary_as_image_extension(raw_header: bytes) -> bytes:
    """Header of a primary HDU rewritten as an IMAGE extension header.

    SIMPLE becomes XTENSION = 'IMAGE', PCOUNT / GCOUNT follow the axes with
    the values that size the data (0 / 1 unless the primary sets others, one
    copy each), EXTEND is dropped; every other card is kept verbatim. The
    data unit is unchanged.
    """
    cards = _header_cards(raw_header)
    if _logical_card(cards, "GROUPS"):
        raise ValueError(
            "The primary HDU holds random groups, which cannot become an image "
            "extension; insert the new HDU at index >= 1."
        )
    head = _mandatory_axes(cards, "primary header")
    pcount, gcount = _sizing_counts(cards)
    out = [_fixed_card("XTENSION", "'IMAGE   '", "IMAGE extension")]
    out += cards[1:head]
    for key, value, default in (("PCOUNT", pcount, 0), ("GCOUNT", gcount, 1)):
        note = f"required keyword; must = {default}" if value == default else ""
        out.append(_fixed_card(key, str(value), note))
    out += [
        c for c in cards[head:] if c[:8].rstrip() not in {"PCOUNT", "GCOUNT", "EXTEND"}
    ]
    return _pad_header(out)


def image_extension_as_primary(raw_header: bytes) -> bytes:
    """Header of an IMAGE extension rewritten as a primary header.

    XTENSION becomes SIMPLE = T, EXTEND = T follows the axes, PCOUNT/GCOUNT
    are dropped unless they differ from 0 / 1 (then one copy each stays, as
    they still size the data); every other card is kept verbatim. The data
    unit is unchanged.
    """
    cards = _header_cards(raw_header)
    head = _mandatory_axes(cards, "image extension header")
    pcount, gcount = _sizing_counts(cards)
    out = [_fixed_card("SIMPLE", "T", "file does conform to FITS standard")]
    out += cards[1:head]
    out.append(_fixed_card("EXTEND", "T", "FITS dataset may contain extensions"))
    # A non-default count still sizes the data unit: keep one copy of it.
    if pcount != 0:
        out.append(_fixed_card("PCOUNT", str(pcount)))
    if gcount != 1:
        out.append(_fixed_card("GCOUNT", str(gcount)))
    out += [
        c for c in cards[head:] if c[:8].rstrip() not in {"PCOUNT", "GCOUNT", "EXTEND"}
    ]
    return _pad_header(out)


def xtension_of(raw_header: bytes) -> str:
    """XTENSION value of a raw header ('' for a primary header)."""
    for card in _header_cards(raw_header)[:1]:
        if card.startswith("XTENSION= "):
            return card[10:].split("/", 1)[0].strip().strip("'").strip().upper()
    return ""


def header_has_card(raw_header: bytes, *keys: str) -> bool:
    if not any(key.encode() in raw_header for key in keys):
        return False  # as most headers, without a look at every card
    wanted = set(keys)
    return any(card[:8].rstrip() in wanted for card in _header_cards(raw_header))
