"""HDUs of an opened file go into another one with the bytes that they have.

A reader does not show all that a file has: it takes numbers with their scale, pixels out
of their tiles, and the first one of two cards with the same keyword. Whoever reads an HDU
and writes it again loses the rest. So as long as nobody has given an HDU other data, its
data are copied, and of its header only the cards that somebody has changed are new ones.
"""

from __future__ import annotations

import contextlib
import os
import re
from collections.abc import Callable, Sequence
from functools import partial
from itertools import groupby
from typing import Any, NamedTuple

from torchfits import _native

from .._hdu.card import Card, written_key_name
from .._hdu.groups import GroupsHDU
from .._hdu.open_file import OpenFile
from ..hdu import Header, HDUList, TableHDURef, TensorHDU
from ._hdu_edit import _CHECKSUM_KEYS, _nonempty
from ._hdu_rewrite import _uncompressed_payload
from ._hdu_splice import (
    Piece,
    empty_primary,
    header_has_card,
    image_extension_as_primary,
    primary_as_image_extension,
    scan_hdus,
    with_end,
    xtension_of,
)
from ._write_helpers import (
    _COMPRESSION_CARD_KEYS,
    _COMPRESSION_CARD_PREFIXES,
    _check_keyword_name,
    _hdu_with_header,
    _is_indexed_header_key,
    _merged_write_header,
)
from .caches import invalidate_path_caches
from .one_version import Changed, Watch, until_same
from .paths import guard_fits_path

_CARD = 80

# What the data say, and nobody who changes a header. The file keeps its own cards.
_OF_THE_DATA = re.compile(
    r"SIMPLE|XTENSION|BITPIX|NAXIS|EXTEND|GROUPS|PCOUNT|GCOUNT|TFIELDS|THEAP|END"
    r"|(NAXIS|TTYPE|TFORM|TSCAL|TZERO|TBCOL)[0-9]{1,3}"
)
# The cards with which each header begins, in an order that FITS prescribes.
_FIRST = re.compile(rb"(SIMPLE|XTENSION|BITPIX|NAXIS\d*|PCOUNT|GCOUNT|TFIELDS) *=")
# Other values for these can change what a table has in its cells, or how they look.
_OF_CELLS = re.compile(r"(TNULL|TDIM)[0-9]{1,3}")
# They are about the pixels of an image, and not about its tiles.
_OF_PIXELS = frozenset({"BSCALE", "BZERO", "BLANK"})
_LONG_TEXTS = Card(
    "LONGSTRN", "OGIP 1.0", "The HEASARC Long String Convention may be used."
)


def write_hdus(
    path: str,
    hdus: Sequence[Any],
    header: Any = None,
    *,
    checksum: bool = False,
    unpack: bool = False,
) -> None:
    """Write these HDUs into a new file. The first one also gets the cards of *header*.
    With *unpack*, no image stays compressed."""
    guard_fits_path(path)
    invalidate_path_caches(path)
    files = [found[0] for hdu in hdus if (found := _place_in_file(hdu)) is not None]
    write = partial(_write_once, path, hdus, header, checksum, unpack)
    if files:
        until_same(files[0].path, write)
    else:
        write()
    invalidate_path_caches(path)


def with_copy(
    hdu: Any,
    work: Callable[[list[Piece] | None, bool, Callable[[], None]], None],
    *,
    is_first: bool,
) -> None:
    """``work(pieces, is_stale, check)`` with what a file gets for an HDU, or with None if
    that has to be written anew. ``check()`` has to follow before anybody sees the file,
    and it can lead to another try. The checksums can be *is_stale*."""

    def once() -> None:
        sources = _Sources()
        copy = sources.copy_of(hdu, getattr(hdu, "header", None), is_first=is_first)
        if copy is None:
            work(None, False, sources.check)
        else:
            work(_nonempty(copy.pieces()), copy.has_stale_sums, sources.check)

    place = _place_in_file(hdu)
    if place is None:
        once()
    else:
        until_same(place[0].path, once)


def _write_once(
    path: str, hdus: Sequence[Any], header: Any, checksum: bool, unpack: bool
) -> None:
    sources = _Sources(unpack)
    copies: list[_Copy | None] = []
    for number, hdu in enumerate(hdus):
        given = getattr(hdu, "header", None)
        if header and not number:
            given = _merged_write_header(given, header)
        copy = sources.copy_of(hdu, given, is_first=not number)
        if number and copy is None and isinstance(hdu, GroupsHDU):
            raise ValueError(
                f"HDU {number} has random groups, which only the first HDU of a file "
                "can have"
            )
        copies.append(copy)
    if not hdus:
        _uncompressed_payload([])  # which says that this makes no file
    if header and copies[0] is None:
        hdus = [_with_cards_of(hdus[0], header), *hdus[1:]]

    with contextlib.suppress(FileNotFoundError):
        os.unlink(path)  # there can be one if a source has changed meanwhile
    first, pairs, is_there = copies[0], list(zip(copies, hdus)), True
    if first is not None and xtension_of(first.header):
        _native.assemble_file(path, [empty_primary()])
    elif first is None and isinstance(hdus[0], GroupsHDU):
        _write_groups(path, hdus[0], checksum)
        del pairs[0]
    else:
        is_there = False
    for is_copied, run in groupby(pairs, key=lambda pair: pair[0] is not None):
        some = list(run)
        if is_copied:
            pieces = [part for copy, _ in some if copy for part in copy.pieces()]
            _native.assemble_file(path, _joined(_nonempty(pieces)), at_end=is_there)
        else:
            payload = _uncompressed_payload([hdu for _, hdu in some])
            _native.write_file(path, payload, at_end=is_there, checksum=checksum)
        is_there = True
    sources.check()

    more = None
    for number, copy in enumerate(copies):
        if copy is not None and (checksum or copy.has_stale_sums):
            if more is None:  # an empty primary HDU can have come in front
                more = _native.read_num_hdus(path) - len(hdus)
            # What the header says about the data is as right as before.
            _native.write_checksums(path, number + more, only_header=not checksum)


def _with_cards_of(hdu: Any, header: Any) -> Any:
    merged = _merged_write_header(getattr(hdu, "header", None), header)
    if isinstance(hdu, GroupsHDU):
        made = GroupsHDU(merged)
        made._data = hdu.data
        return made
    return _hdu_with_header(hdu, merged)


def _write_groups(path: str, hdu: GroupsHDU, checksum: bool) -> None:
    from .groups_write import write_random_groups

    alone: Any = [hdu]
    write_random_groups(path, HDUList(alone), None, checksum=checksum, compress=False)


def _place_in_file(hdu: Any) -> tuple[OpenFile, int] | None:
    """The file that has the data of an HDU, and the number that it had there at first.
    None if somebody has given it others."""
    if isinstance(hdu, (TensorHDU, GroupsHDU)):
        is_whole = hdu._data is None
    elif isinstance(hdu, TableHDURef):
        is_whole = hdu._columns is None and hdu._row_slice is None
    else:
        is_whole = False
    return hdu._place_in() if is_whole else None


class _Copy(NamedTuple):
    """An HDU for the new file."""

    header: bytes
    path: str
    # Where the file has the header, if that is the same, and the data.
    start: int | None
    data: int
    end: int
    # Whether the header has checksums of another one.
    has_stale_sums: bool

    def pieces(self) -> list[Piece]:
        if self.start is not None:
            return [(self.path, self.start, self.end)]
        return [self.header, (self.path, self.data, self.end)]


class _Sources:
    """Files from which HDUs are copied, each of them in one version."""

    def __init__(self, unpack: bool = False) -> None:
        self._unpack = unpack
        self._known: dict[str, tuple[Watch, list[tuple[int, int, int, bytes]]]] = {}
        self._changed: str | None = None

    def check(self) -> None:
        """Raise :class:`Changed` if the HDUs are not all of the same version."""
        for path, (watch, _) in self._known.items():
            if self._changed is None and watch.has_changed():
                self._changed = path
        if self._changed is not None:
            raise Changed(self._changed)

    def _find(self, file: OpenFile, number: int) -> Any:
        path = file.path
        if path not in self._known or self._known[path][0].has_changed():
            if path in self._known:
                self._changed = path
            self._known[path] = Watch(path), scan_hdus(path)
        return file.cards(number), self._known[path][1][file.place(number)]

    def copy_of(self, hdu: Any, given: Any, *, is_first: bool) -> _Copy | None:
        """The HDU with the header *given*, or None if it has to be written anew."""
        place = _place_in_file(hdu)
        if place is None:
            return None
        file, number = place
        find = partial(self._find, file, number)
        known, (start, data, end, raw) = file.read(number, find)
        extension = xtension_of(raw)
        is_packed = isinstance(hdu, TensorHDU) and extension not in ("", "IMAGE")
        if is_packed and (self._unpack or is_first):
            return None  # the first HDU of a file cannot be a table
        header = with_cards(raw, known, given)
        if header is None:
            return None
        if is_first and extension == "IMAGE":
            header = _or_none(image_extension_as_primary, header)
        elif not is_first and not extension:
            header = _or_none(primary_as_image_extension, header)
        if header is None:
            return None
        is_same = header is raw
        return _Copy(
            header,
            file.path,
            start if is_same else None,
            data,
            end,
            not is_same and header_has_card(header, "CHECKSUM"),
        )


def _or_none(convert: Callable[[bytes], bytes], header: bytes) -> bytes | None:
    try:
        return convert(header)
    except ValueError:  # the mandatory cards are not where they belong
        return None


def _joined(pieces: list[Piece]) -> list[Piece]:
    """The same with one piece for HDUs that are one behind the other in their file."""
    joined: list[Any] = []
    for piece in pieces:
        last = joined[-1] if joined else b""
        if type(piece) is tuple is type(last) and last[::2] == piece[:2]:
            joined[-1] = (*last[:2], piece[2])
        else:
            joined.append(piece)
    return joined


# ---- the header ----


def with_cards(raw: bytes, known: Sequence[Card], given: Any) -> bytes | None:
    """The header *raw* with what makes the cards *given* others than those *known*, which
    a reader shows for it. It is the same object if that is nothing, and None if the data
    would mean something else then."""
    if not isinstance(given, Header):
        given = Header(given)
    gone, new = _differences(known, given._cards)
    if not gone and not new:
        return raw
    is_packed = header_has_card(raw, "ZIMAGE", "ZTABLE")
    is_table = not is_packed and header_has_card(raw, "TFIELDS")

    def counts(card: Card, is_new: bool) -> bool:
        name = written_key_name(card.key)
        if name in _CHECKSUM_KEYS:
            return not is_new and all(name != card.key for _, card in new)
        if _OF_THE_DATA.fullmatch(name):
            return False
        return not ((is_new or is_packed) and _is_of_tiles(name))

    gone = [at for at in gone if counts(known[at], False)]
    new = [(at, card) for at, card in new if counts(card, True)]
    if not gone and not new:
        return raw
    names = {written_key_name(card.key) for _, card in new}
    for name in names.union(written_key_name(known[at].key) for at in gone):
        if is_packed and name in _OF_PIXELS or is_table and _OF_CELLS.fullmatch(name):
            return None
    for name in names:
        _check_keyword_name(name, is_typed=False)

    cards = [raw[at : at + _CARD] for at in range(0, len(raw), _CARD)]
    places = _native.places_of_cards(raw)
    if is_packed:
        shown = _shown_in(raw, known)
        # An image does not show that its tiles have a name, too.
        hidden = set(range(len(places))).difference(shown)
        cut = [at for at in hidden if _name_of(cards[places[at][0]]) in names]
    else:
        shown, cut = list(range(len(places))), []
        if len(places) != len(known):
            return None
    if any(shown[at] is None for at in gone):
        return None
    cut += [shown[at] for at in gone]

    first = 0
    while first < len(cards) and _FIRST.match(cards[first]):
        first += 1
    lines = _native.format_cards([card for _, card in new])
    behind: dict[int, list[bytes]] = {}
    for (at, _), line in zip(new, lines):
        while at >= 0 and shown[at] is None:
            at -= 1
        place = max(first, places[shown[at]][1] if at >= 0 else 0)
        behind.setdefault(place, []).append(line)
    is_cut = {card for at in cut for card in range(*places[at])}
    out: list[bytes] = []
    for number, card in enumerate(cards):
        out += behind.pop(number, ())
        if card[:8].rstrip(b"\0 ") == b"END":
            break
        if number not in is_cut:
            out.append(card)
    for left in behind.values():
        out += left
    if any(line[_CARD:].startswith(b"CONTINUE") for line in lines):
        if not header_has_card(raw, _LONG_TEXTS.key):
            out += _native.format_cards([_LONG_TEXTS])
    return with_end(b"".join(out))


def _name_of(card: bytes) -> str:
    return card[:8].decode("latin-1").rstrip()


def _is_of_tiles(name: str) -> bool:
    return name in _COMPRESSION_CARD_KEYS or _is_indexed_header_key(
        name, _COMPRESSION_CARD_PREFIXES
    )


def _exactly(card: Card) -> tuple[Any, ...]:
    # 1, 1.0 and True are equal, and so are 0.0 and -0.0.
    return card[0], type(card[1]), repr(card[1]), card[2]


def _differences(
    known: Sequence[Card], given: Sequence[Card]
) -> tuple[list[int], list[tuple[int, Card]]]:
    """Which of the cards *known* are not among those *given*, and the others of these,
    each with the number of the last one in front of it that is known, or -1."""
    if given is known:
        return [], []
    # Nearly all of them are the same objects.
    most = min(len(known), len(given))
    begin = end = 0
    while begin < most and known[begin] is given[begin]:
        begin += 1
    while end < most - begin and known[-1 - end] is given[-1 - end]:
        end += 1
    old = range(begin, len(known) - end)
    places = _places(known, old)
    last, kept, new = begin - 1, set(), []
    for card in given[begin : len(given) - end]:
        at = _next_place(places.get(_exactly(card), []), last)
        if at is None:
            new.append((last, card))
        else:
            kept.add(at)
            last = at
    return [at for at in old if at not in kept], new


def _places(cards: Sequence[Card], among: range) -> dict[Any, list[int]]:
    """Where each card is, the last place first."""
    places: dict[Any, list[int]] = {}
    for at in reversed(among):
        places.setdefault(_exactly(cards[at]), []).append(at)
    return places


def _next_place(places: list[int], last: int) -> int | None:
    while places:
        at = places.pop()
        if at > last:
            return at
    return None


def _shown_in(raw: bytes, known: Sequence[Card]) -> list[Any]:
    """Which card of a header a reader shows for each of those *known*, None if it is made
    of others."""
    cards = _native.parse_header(raw.decode("latin-1"), Card, {})
    places = _places(cards, range(len(cards)))
    shown: list[Any] = []
    last = -1
    for card in known:
        at = _next_place(places.get(_exactly(card), []), last)
        shown.append(at)
        last = last if at is None else at
    return shown
