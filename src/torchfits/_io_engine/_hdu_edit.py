"""Torch-free HDU edit helpers: locate an HDU by index or EXTNAME, and delete it.

``delete_hdu`` writes no HDU, only copies byte ranges, so it lives apart from
``_hdu_rewrite`` (whose writers import torch) and stays a metadata operation.
"""

from __future__ import annotations

from typing import Any, List, Tuple, Union

from .._errors import HDUNotFoundError
from ..hdu import Header
from ._file_ops import (
    _resolve_compression_algorithm,
    in_a_copy,
    one_move_at_a_time,
)
from ._hdu_splice import (
    Piece,
    header_has_card,
    image_extension_as_primary,
    publish_spliced,
    scan_hdus,
    xtension_of,
)
from .hdu_api import open_hdulist
from .paths import edit_path


_CHECKSUM_KEYS = ("CHECKSUM", "DATASUM")


def _file_header(path: str, index: int) -> Header:
    """The header of one HDU as ``torchfits.open`` shows it: a tile-compressed
    table has that of the table it stores."""
    from .. import _core_api as core
    from .._table.ztable import is_ztable_header, uncompressed_header_text

    header = core.read_header(path, index)
    if is_ztable_header(header):
        text = core.read_header_string(path, index)
        header = Header._from_text(uncompressed_header_text(text))
    return Header(header)


def _file_hdus(path: str) -> List[Tuple[int, int, int, bytes]]:
    try:
        return scan_hdus(path)
    except RuntimeError:
        open_hdulist(path).close()  # which says what is wrong, if it finds it
        raise


def _extname_matches(header: Any, name: str) -> bool:
    """Name lookup as read() does it (CFITSIO fits_movnam_hdu): EXTNAME or
    HDUNAME, trimmed and case-insensitive."""
    wanted = name.strip().upper()
    for keyword in ("EXTNAME", "HDUNAME"):
        value = header.get(keyword)
        if value is not None and str(value).strip().upper() == wanted:
            return True
    return False


def _resolve_target(path: str, count: int, hdu: Union[int, str]) -> int:
    if isinstance(hdu, bool) or not isinstance(hdu, (int, str)):
        raise TypeError("hdu must be an int index or EXTNAME string")
    if isinstance(hdu, int):
        if hdu < 0 or hdu >= count:
            raise HDUNotFoundError.for_request(path, hdu, count)
        return hdu
    for index in range(count):
        if _extname_matches(_file_header(path, index), hdu):
            return index
    raise HDUNotFoundError.for_request(path, hdu, count)


def _has_checksums(hdus: List[Tuple[int, int, int, bytes]]) -> bool:
    return any(header_has_card(raw, *_CHECKSUM_KEYS) for *_span, raw in hdus)


def _nonempty(pieces: List[Piece]) -> List[Piece]:
    """The pieces without the ranges of a file that are empty."""

    def is_empty(piece: Piece) -> bool:
        if isinstance(piece, bytes) or not isinstance(piece[0], str):
            return False
        _path, start, end = piece
        return end is not None and end <= start

    return [piece for piece in pieces if not is_empty(piece)]


@one_move_at_a_time
@in_a_copy
def delete_hdu(
    path: str,
    hdu: Union[int, str],
    compress: Union[bool, str] = False,
) -> None:
    """Delete an HDU by index or EXTNAME.

    Every remaining HDU is copied byte-for-byte. Deleting HDU 0 promotes an
    IMAGE extension at index 1 to the primary (header cards converted, data
    unchanged). ``compress=`` is kept for signature compatibility: no HDU is
    written, so a true value raises ``ValueError``.
    """
    if _resolve_compression_algorithm(compress) is not None:
        raise ValueError(
            "delete_hdu writes no HDU, so compress= has nothing to apply to: "
            "every remaining HDU keeps its storage. Call it without compress=."
        )
    path = edit_path(path)
    hdus = _file_hdus(path)
    target = _resolve_target(path, len(hdus), hdu)
    if len(hdus) == 1:
        # Refuse before touching anything, so the caller gets an actionable
        # message instead of a file that used to be readable and no longer is.
        raise ValueError(
            "Cannot delete the last HDU: a FITS file must contain at least "
            "one HDU. Write an empty primary instead if that is what you want."
        )
    end = None  # through EOF: keeps bytes after the last HDU

    if target == 0:
        _start, next_data, _end, next_raw = hdus[1]
        xtension = xtension_of(next_raw)
        if xtension != "IMAGE":
            kind = (
                "a tile-compressed image"
                if header_has_card(next_raw, "ZIMAGE")
                else f"a table (XTENSION = '{xtension}')"
            )
            raise ValueError(
                f"HDU 1 is {kind} and cannot become the primary HDU; every HDU "
                "would shift by one behind a new empty primary. Delete another "
                "HDU, or replace HDU 0 with an empty image instead."
            )
        restamp = [0] if header_has_card(next_raw, *_CHECKSUM_KEYS) else []
        publish_spliced(
            path,
            _nonempty([image_extension_as_primary(next_raw), (path, next_data, end)]),
            restamp=restamp,
        )
        return

    start, _data, stop, _raw = hdus[target]
    publish_spliced(path, _nonempty([(path, 0, start), (path, stop, end)]))
