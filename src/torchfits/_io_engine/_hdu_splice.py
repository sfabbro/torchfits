"""Byte-level HDU splicing for in-place FITS edits.

HDU edits copy every HDU they do not insert or replace byte-for-byte and write
only the new HDU. Bytes after the last HDU that do not start an extension (which
CFITSIO ignores) are carried over verbatim at the end of the file. Decoding an untouched HDU and writing it back changed its
structure: tile-compressed images came back decompressed, scaled storage was
re-derived. The helpers here locate HDUs by their raw 2880-byte header blocks,
assemble the output from byte ranges, and publish it atomically.
"""

from __future__ import annotations

import bz2
import gzip
import os
from typing import IO, Iterable, List, Optional, Sequence, Tuple, Union

from ._file_ops import (
    _atomic_replace_target,
    _invalidate_written_target,
)

FITS_BLOCK = 2880
_CARD = 80
_COPY_CHUNK = 1 << 20

# A piece of the assembled file: literal bytes, or ``(path, start, end)``;
# ``end=None`` copies to the end of the stream (trailing bytes included).
Piece = Union[bytes, Tuple[str, int, Optional[int]]]


def open_fits_bytes(path: str) -> IO[bytes]:
    """Binary stream of the FITS bytes at ``path`` (gunzipped for gzip files)."""
    with open(path, "rb") as fh:
        magic = fh.read(3)
    if magic[:2] == b"\x1f\x8b":
        return gzip.open(path, "rb")  # type: ignore[return-value]
    if magic == b"BZh":
        return bz2.open(path, "rb")
    return open(path, "rb")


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


def _data_nbytes(cards: Sequence[str]) -> int:
    """Data-unit size in bytes (FITS 4.0 sec. 4.4.1.1), padding excluded."""
    naxis = _int_card(cards, "NAXIS")
    if naxis <= 0:
        return 0
    # Random groups (NAXIS1 = 0, GROUPS = T) leave NAXIS1 out of the product.
    first = (
        2 if _logical_card(cards, "GROUPS") and _int_card(cards, "NAXIS1") == 0 else 1
    )
    count = 1
    for i in range(first, naxis + 1):
        count *= _int_card(cards, f"NAXIS{i}")
    bitpix = abs(_int_card(cards, "BITPIX", 8))
    gcount = _int_card(cards, "GCOUNT", 1)
    pcount = _int_card(cards, "PCOUNT", 0)
    return bitpix // 8 * gcount * (pcount + count)


def _read_header(fh: IO[bytes], pos: int) -> bytes:
    """Raw header blocks starting at ``pos`` (b'' at end of file)."""
    blocks: List[bytes] = []
    while True:
        block = fh.read(FITS_BLOCK)
        if not block and not blocks:
            return b""
        if len(block) < FITS_BLOCK:
            raise ValueError(f"truncated FITS header at byte {pos}")
        pos += FITS_BLOCK
        blocks.append(block)
        if any(
            block[i : i + 3] == b"END" and not block[i + 3 : i + _CARD].strip()
            for i in range(0, FITS_BLOCK, _CARD)
        ):
            return b"".join(blocks)


def scan_hdus(path: str) -> List[Tuple[int, int, int, bytes]]:
    """``(header_start, data_start, end, raw_header)`` of every HDU.

    Offsets are into the FITS byte stream (after any whole-file decompression);
    ``end`` is the record-aligned start of the next HDU. One forward pass.
    Like CFITSIO, the scan stops at bytes after an HDU that do not begin with
    an ``XTENSION`` card (trailing junk, zero or blank padding).
    """
    hdus: List[Tuple[int, int, int, bytes]] = []
    with open_fits_bytes(path) as fh:
        pos = 0
        while True:
            if fh.tell() != pos:
                fh.seek(pos)
            if hdus:
                if not fh.read(9).startswith(b"XTENSION="):
                    break
                fh.seek(pos)
            raw = _read_header(fh, pos)
            if not raw:
                break
            data_start = pos + len(raw)
            nbytes = _data_nbytes(_header_cards(raw))
            end = data_start + -(-nbytes // FITS_BLOCK) * FITS_BLOCK
            hdus.append((pos, data_start, end, raw))
            pos = end
    return hdus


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


def publish_spliced(
    path: str, pieces: Iterable[Piece], *, restamp: Iterable[int] = ()
) -> None:
    """Atomically replace ``path`` with the concatenation of ``pieces``.

    ``restamp`` lists the HDU indices (in the new file) whose CHECKSUM/DATASUM
    are recomputed before the file is published.

    This is an in-place edit, so a file the caller may not write is refused
    with :class:`PermissionError` even though the rename itself would only
    need a writable directory.
    """
    if not os.access(path, os.W_OK):
        raise PermissionError(f"Cannot edit read-only FITS file in place: {path}")
    with _atomic_replace_target(path) as temp_path:
        with open(temp_path, "wb") as dst:
            for piece in pieces:
                if isinstance(piece, bytes):
                    dst.write(piece)
                    continue
                src_path, start, end = piece
                with open_fits_bytes(src_path) as src:
                    _copy_range(src, dst, start, end)
        for idx in restamp:
            from .checksum_api import write_checksums

            write_checksums(temp_path, hdu=idx)
    _invalidate_written_target(path)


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


def _pad_header(cards: Sequence[str]) -> bytes:
    text = "".join(cards) + "END".ljust(_CARD)
    text += " " * (-len(text) % FITS_BLOCK)
    return text.encode("latin-1")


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
    wanted = set(keys)
    return any(card[:8].rstrip() in wanted for card in _header_cards(raw_header))
