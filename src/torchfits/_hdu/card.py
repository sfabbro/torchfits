"""FITS header card — a single (key, value, comment) record."""

from __future__ import annotations

import functools
from typing import Any, NamedTuple, Sequence


class Card(NamedTuple):
    key: str
    value: Any = None
    comment: str = ""

    @property
    def keyword(self) -> str:
        return self.key


# Text cards that carry no keyword value and are never continued.
_COMMENTARY_KEYS = frozenset({"COMMENT", "HISTORY", ""})


@functools.lru_cache(maxsize=4096)
def written_key_name(key: Any) -> str:
    """The keyword a card named *key* is written under.

    The native writers (``detail::sanitize_fits_key``) strip the blanks
    around a key, upper-case it and drop a leading ``HIERARCH`` token, so
    ``"bzero"``, ``"BZERO   "`` and ``"HIERARCH BZERO"`` all write the
    ``BZERO`` card. A check that picks cards by keyword compares this name.
    A key that is not printable ASCII names no keyword: the writers refuse
    it, so it comes back as given (``str.strip`` and ``str.upper`` read
    ``"bſcale"`` or ``"bzero\\xa0"`` as a scale card, which was then dropped
    unchecked). Cached: every write asks for each key of its header.
    """
    name = str(key)
    if not (name.isascii() and name.isprintable()):
        return name
    name = name.strip(" ").upper()
    if name.startswith("HIERARCH "):
        name = name[len("HIERARCH ") :].lstrip(" ")
    return name


def _common_prefix(names: Any) -> str:
    low, high = min(names), max(names)
    size = 0
    for a, b in zip(low, high):
        if a != b:
            break
        size += 1
    return str(low[:size])


def _plan_parts(names: frozenset[str]) -> tuple[str, ...]:
    """The text to look for in the keys, to find every key that writes one
    of the keywords *names*: their common prefix, or, for names that share
    less than five characters (``BSCALE`` and ``BZERO``), that of each group
    that shares five, so a common ``"B"`` does not read every key with a B.
    """
    prefix = _common_prefix(names)
    if len(prefix) >= 5 or len(names) == 1:
        return (prefix,)
    groups: dict[str, list[str]] = {}
    for name in names:
        groups.setdefault(name[:5], []).append(name)
    return tuple(_common_prefix(group) for group in groups.values())


_cached_plan_parts = functools.lru_cache(maxsize=128)(_plan_parts)


def _spelled(header: Any, names: frozenset[str]) -> list[tuple[Any, str]]:
    """``(key, keyword)`` for each key of *header*, in its order, that the
    writers write as one of the keywords *names*.

    A key that writes a keyword holds that keyword in its upper-cased
    spelling, so only the keys that hold the text ``_plan_parts`` gives are
    read: one pass over the keys, however many names (``TZERO1`` ...
    ``TZEROn``) are asked for. One ``str.count`` per name over every key cost
    each wide table write milliseconds. A keyword found once in the keys,
    and that as a key of its own, is that key alone, as in the usual header.
    """
    if not names or not header:
        return []
    try:
        text = "\n".join(header).upper()
    except TypeError:
        text = "\n".join(map(str, header)).upper()
    parts = _cached_plan_parts(names) if len(names) <= 16 else _plan_parts(names)
    found: dict[Any, tuple[int, str]] = {}
    rest = []
    for part in parts:
        at = text.find(part)
        if at < 0:
            continue
        if part in names and text.find(part, at + 1) < 0 and part in header:
            # No other key holds the keyword, nor a longer one it begins.
            found[part] = (at, part)
        else:
            rest.append(part)
    if rest:
        keys = list(header)
        if text.count("\n") != len(keys) - 1:
            # A key holds a line break, so the lines are not the keys.
            return [
                (key, name) for key in keys if (name := written_key_name(key)) in names
            ]
        for part in rest:
            pos = line = 0
            while True:
                hit = text.find(part, pos)
                if hit < 0:
                    break
                line += text.count("\n", pos, hit)
                key = keys[line]
                if key not in found:
                    name = written_key_name(key)
                    if name in names:
                        found[key] = (hit, name)
                end = text.find("\n", hit)
                if end < 0:
                    break
                pos, line = end + 1, line + 1
    return [
        (key, name)
        for key, (_, name) in sorted(found.items(), key=lambda item: item[1][0])
    ]


def written_keys(header: Any, names: frozenset[str]) -> list[Any]:
    """The keys of *header*, as spelled and in its order, that the writers
    write as one of the keywords *names* (:func:`written_key_name`).
    *header* is a Header or a dict."""
    return [key for key, _ in _spelled(header, names)]


def written_values(header: Any, names: frozenset[str]) -> dict[str, Any]:
    """The values the writers leave in the file for the keywords *names*.

    Keys compare as :func:`written_key_name`. The replay writes the first
    card of each key spelling, in card order, and updates its keyword in
    place, so of two spellings of one keyword (``"BSCALE  "`` or
    ``"bscale"`` then ``"BSCALE"``) the later one wins. *header* is a
    Header or a dict.
    """
    spellings: dict[str, list[Any]] = {}
    for key, name in _spelled(header, names):
        spellings.setdefault(name, []).append(key)
    out: dict[str, Any] = {}
    other: set[Any] = set()
    for name, keys in spellings.items():
        if keys == [name]:
            # The keyword's own spelling alone: its first card's value.
            out[name] = header[name]
        else:
            other.update(keys)
    if not other:
        return out
    cards = getattr(header, "cards", None)
    entries = cards if cards is not None else header.items()
    seen: set[str] = set()
    for entry in entries:
        key = entry[0]
        if key not in other:
            continue
        spelled = str(key)
        if spelled in seen:
            continue
        seen.add(spelled)
        out[written_key_name(key)] = entry[1]
    return out


def written_cards(cards: Sequence[Any]) -> list[Any]:
    """*cards* with each keyword once, as the writers leave it in the file.

    The replay writes the first card of each key spelling and the writer
    updates its keyword in place: a later spelling of a keyword
    (:func:`written_key_name`) gives the keyword's first card its value, and
    its comment unless that is empty, and keeps the first card's key and
    place. Commentary cards (COMMENT, HISTORY, CONTINUE, blank) are kept as
    they are. Cards are ``(key, value, comment)`` records and keep their type.
    """
    return [card for _name, card in named_written_cards(cards)]


def named_written_cards(cards: Sequence[Any]) -> list[tuple[str, Any]]:
    """:func:`written_cards`, each card with its :func:`written_key_name`."""
    out: list[tuple[str, Any]] = []
    first: dict[str, int] = {}
    # The later spellings of a keyword given in more than one (rare: a set
    # per keyword cost more than the merge on a header of thousands).
    later: dict[str, set[Any]] = {}
    for card in cards:
        key = card[0]
        name = written_key_name(key)
        if name in _COMMENTARY_KEYS or name == "CONTINUE":
            out.append((name, card))
            continue
        at = first.get(name)
        if at is None:
            first[name] = len(out)
            out.append((name, card))
            continue
        kept = out[at][1]
        if key == kept[0]:
            continue
        seen = later.setdefault(name, set())
        if key in seen:
            continue
        seen.add(key)
        out[at] = (name, type(kept)(kept[0], card[1], card[2] or kept[2]))
    return out
