"""In-place header edits that never shift a file's bytes.

CFITSIO edits a header in place: a card that fits in the blank padding of the
header's last 2880-byte block is written there, but one that does not makes it
insert a whole block and shift every later byte of the file inside the file
itself -- a crash or a full disk midway leaves a corrupt file. The helpers
here measure the padding first: an edit that fits runs in place (no other
byte of the file moves), and one that does not runs on a copy that is
published atomically, so the original is either untouched or replaced whole.
"""

from __future__ import annotations

import math
import os
import shutil
from typing import Any, Callable, Iterable, Mapping

from .._compression import MAGIC_BYTES, wrapper_of
from .._fits_structure import FITS_BLOCK, FITS_CARD, FitsStructureError, iter_fits_hdus

_COMMENTARY = frozenset({"HISTORY", "COMMENT", ""})


def header_free_cards(path: str, hdu: int) -> int | None:
    """Cards that fit before HDU *hdu*'s header needs another block.

    Counts the blank cards between the last non-blank card and ``END`` plus
    those after ``END`` up to the data unit (CFITSIO reuses both). ``None``
    when the file is not a plain local FITS file (compressed, missing, or not
    parseable), in which case callers keep CFITSIO's own behaviour.
    """
    try:
        with open(path, "rb") as handle:
            if wrapper_of(handle.read(MAGIC_BYTES)) is not None:
                return None
            handle.seek(0)
            size = os.fstat(handle.fileno()).st_size
            for extent in iter_fits_hdus(handle, size, check_data=False):
                if extent.index < hdu:
                    continue
                handle.seek(extent.header_start)
                raw = handle.read(extent.data_start - extent.header_start)
                return _free_cards(raw)
    except (OSError, FitsStructureError, ValueError):
        return None
    return None


def _free_cards(raw: bytes) -> int | None:
    ncards = len(raw) // FITS_CARD
    end = None
    last = -1
    for i in range(ncards):
        card = raw[i * FITS_CARD : (i + 1) * FITS_CARD]
        if card[:8] == b"END     ":
            end = i
            break
        if card.strip():
            last = i
    if end is None:
        return None
    # The END card moves down to just after the last keyword CFITSIO writes.
    return ncards - (last + 1) - 1


def _string_cards(key: str, value: str) -> int:
    """Upper bound of the cards a string value takes (CONTINUE chain)."""
    text_len = len(value) + value.count("'")  # quotes are doubled
    long_key = len(key) > 8 or " " in key
    room = max(80 - 9 - len(key) - 5, 1) if long_key else 68
    if text_len <= room:
        return 1
    # CONTINUE segments of at least 60 characters, one more card for a
    # comment continued on its own card, and LONGSTRN when it is absent.
    return 1 + math.ceil(text_len / 60) + 2


def cards_needed(header: Mapping[str, Any], updates: Iterable[tuple[str, Any]]) -> int:
    """Upper bound of the cards *updates* add to a header holding *header*."""
    need = 0
    for key, value in updates:
        if isinstance(value, tuple) and len(value) == 2:
            value = value[0]
        bare = key[9:].strip() if key.upper().startswith("HIERARCH ") else key
        if bare.upper() in _COMMENTARY:
            lines = value if isinstance(value, (list, tuple)) else [value]
            need += sum(1 + len(str(line)) // 72 for line in lines)
            continue
        new = _string_cards(key, value) if isinstance(value, str) else 1
        need += new - (1 if bare in header else 0)
    return max(need, 0)


def edit_header_safely(
    path: str, needs: Mapping[int, int], edit: Callable[[str], None]
) -> bool:
    """Run ``edit(target)`` so that a failure cannot leave *path* half-shifted.

    *needs* maps each HDU index the edit touches to an upper bound of the
    cards it adds. When every one fits in that HDU's header padding, ``edit``
    runs on *path* itself (only header bytes change; returns ``True``).
    Otherwise it runs on a copy published over *path* atomically (returns
    ``False``; the file is replaced, so its inode changes). Files whose
    padding cannot be measured (gzip/bzip2, CFITSIO extended syntax) are
    edited in place by CFITSIO as before.
    """
    from ._file_ops import (
        _atomic_replace_target,
        _invalidate_written_target,
        _require_writable_parent,
    )
    from .caches import invalidate_path_caches

    fits = all(
        (free := header_free_cards(path, hdu)) is None or need <= free
        for hdu, need in needs.items()
        if need > 0
    )
    if fits:
        edit(path)
        return True
    # An edit, not a new file: atomic_write_target would refuse a leading
    # '!', which an edit opens as part of the name.
    _require_writable_parent(path, None)
    with _atomic_replace_target(path, gzip_gz=False) as temp_path:
        shutil.copyfile(path, temp_path)
        try:
            edit(temp_path)
        finally:
            invalidate_path_caches(temp_path)
    _invalidate_written_target(path)
    return False


__all__ = ["FITS_BLOCK", "cards_needed", "edit_header_safely", "header_free_cards"]
