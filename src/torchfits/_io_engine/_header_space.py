"""In-place header edits that never shift a file's bytes.

A card that fits in the blank padding of a header's last 2880-byte block can be
written there, but one that does not takes another block, and every later byte of
the file moves. Inside the file itself, a crash or a full disk midway would leave a
corrupt file. The helpers
here measure the padding first: an edit that fits runs in place (no other
byte of the file moves), and one that does not runs on a copy that is
published atomically, so the original is either untouched or replaced whole.
"""

from __future__ import annotations

import math
import os
import shutil
from typing import Any, Callable, Iterable, Mapping, NamedTuple

from .._compression import MAGIC_BYTES, wrapper_of
from .._fits_structure import (
    FITS_BLOCK,
    FITS_CARD,
    FitsStructureError,
    HduExtent,
    iter_fits_hdus,
)

_COMMENTARY = frozenset({"HISTORY", "COMMENT", ""})


def header_free_cards(path: str, hdu: int) -> int | None:
    """Cards that fit before HDU *hdu*'s header needs another block.

    Counts the blank cards between the last non-blank card and ``END`` plus
    those after ``END`` up to the data unit (an edit uses both). ``None``
    when the file is not a plain local FITS file (compressed, missing, or not
    parseable), in which case the edit itself says what is wrong.
    """
    space = _measure(path, hdu)
    return None if space is None else space.free


class _Space(NamedTuple):
    """The free cards of an HDU, where it is, and how large the file is."""

    free: int
    extent: HduExtent
    size: int


def _measure(path: str, hdu: int) -> _Space | None:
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
                free = _free_cards(raw)
                return None if free is None else _Space(free, extent, size)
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
    # The END card moves down to just after the last keyword that is written.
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
    path: str,
    needs: Mapping[int, int],
    edit: Callable[[str], None],
    *,
    in_steps: tuple[Callable[[str], None], Callable[[str], None]] | None = None,
) -> bool:
    """Run ``edit(target)`` so that a failure cannot leave *path* half-shifted.

    *needs* maps each HDU index the edit touches to an upper bound of the
    cards it adds. When every one fits in that HDU's header padding, ``edit``
    runs on *path* itself (only header bytes change; returns ``True``).
    Otherwise it runs on a copy published over *path* atomically (returns
    ``False``; the file is replaced, so its inode changes). Files whose
    padding cannot be measured (gzip/bzip2, a section in the name) go to
    ``edit`` as they are.

    An edit of a copy moves every byte behind the header once more. *in_steps*
    is the same edit of a single HDU in two steps, which spares that: the first
    one changes the header of a file that ends with it, and the second one does
    the rest when everything behind it is there.
    """
    from bolide import _native

    from ._file_ops import (
        _atomic_replace_target,
        _invalidate_written_target,
        _require_writable_parent,
    )
    from .caches import invalidate_path_caches

    short = [
        space
        for hdu, need in needs.items()
        if need > 0 and (space := _measure(path, hdu)) and need > space.free
    ]
    if not short:
        edit(path)
        return True
    split = None
    if in_steps is not None:
        (space,) = short
        # The edit pads a file that ends within a block, and refuses missing data.
        if space.size % FITS_BLOCK == 0 and space.size >= space.extent.end:
            split = space.extent.data_start
    # An edit, not a new file: atomic_write_target would refuse a leading
    # '!', which an edit opens as part of the name.
    _require_writable_parent(path, None)
    with _atomic_replace_target(path, gzip_gz=False) as temp_path:
        try:
            if in_steps is None or split is None:
                shutil.copyfile(path, temp_path)
                edit(temp_path)
            else:
                first, second = in_steps
                _native.assemble_file(temp_path, [(path, 0, split)])
                first(temp_path)
                _native.assemble_file(temp_path, [(path, split, None)], at_end=True)
                second(temp_path)
        finally:
            invalidate_path_caches(temp_path)
    _invalidate_written_target(path)
    return False


__all__ = ["FITS_BLOCK", "cards_needed", "edit_header_safely", "header_free_cards"]
