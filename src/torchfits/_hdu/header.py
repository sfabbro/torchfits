"""FITS header as a dict-like mapping from keyword to value."""

from __future__ import annotations

from typing import Any

from ._repr import render_html_table
from .card import Card

# HISTORY / COMMENT carry no value: they legitimately repeat, and the mapping
# view tracks the most recent line (see .cards / get_comment / get_history for
# the lossless list).
_COMMENTARY_KEYS = frozenset({"HISTORY", "COMMENT"})


def _normalize_header_value(value: Any) -> Any:
    """Coerce numpy scalars / 0-d arrays to plain Python scalars.

    ponytail: handles np.generic via .item() so header writes never silently skip;
    ceiling is that exotic dtypes fall through to C++ which now raises.
    """
    if type(value) in (str, bool, int, float, bytes):
        return value
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray) and value.ndim == 0:
            return value.item()
    except ImportError:
        pass
    return value


def _commentary_lines(value: Any) -> list[Any]:
    """Expand a HISTORY/COMMENT payload into one text card per line.

    A list/tuple unfolds into consecutive cards (the FITS way to write a
    multi-line comment); anything else becomes a single line.  Lines are
    ``str()``-coerced because the card is text: an int used to reach the C++
    writer as an unchecked ``nb::cast<std::string>`` and fail with an opaque
    ``std::bad_cast``.  ``None`` is kept, since the writer substitutes the card
    comment for it (``Header["HISTORY"] = (None, "comment")``).
    """
    if isinstance(value, (list, tuple)):
        lines: list[Any] = []
        for item in value:
            lines.extend(_commentary_lines(item))
        return lines
    norm = _normalize_header_value(value)
    return [norm if norm is None else str(norm)]


class Header(dict[str, Any]):
    def __init__(self, cards: Any = None) -> None:
        super().__init__()
        self._version = 0
        self._cards: list[Card] = []
        if cards:
            if isinstance(cards, Header):
                for card in cards.cards:
                    self._append_card(card, update_mapping=True, bump=False)
            elif isinstance(cards, dict):
                for k, v in cards.items():
                    if (
                        not isinstance(v, (str, bytes))
                        and isinstance(v, tuple)
                        and len(v) == 2
                    ):
                        value, comment = v
                    else:
                        value = v
                        comment = ""
                    self._set_card(str(k), value, str(comment), bump=False)
            elif isinstance(cards, (list, tuple)):
                # One path for tuples and Card-likes alike: the mapping update
                # goes through _set_mapping_for_card, so a header built here and
                # one built with add_comment/add_history agree on what the
                # mapping exposes.
                # The loop inlines _append_card/_set_mapping_for_card (headers with
                # 100k HISTORY cards are built here).
                card_list = self._cards
                set_mapping = super().__setitem__
                plain = (str, bool, int, float)
                for card in cards:
                    if type(card) is tuple and len(card) == 3:
                        key, value, comment = card
                        parsed = Card(
                            key if type(key) is str else str(key),
                            value
                            if type(value) in plain
                            else _normalize_header_value(value),
                            ""
                            if comment is None
                            else comment
                            if type(comment) is str
                            else str(comment),
                        )
                    else:
                        parsed = self._coerce_card(card)
                    card_list.append(parsed)
                    # Commentary keys map to their latest line, value keys to
                    # their first occurrence (see _set_mapping_for_card).
                    if parsed.key in _COMMENTARY_KEYS or parsed.key not in self:
                        set_mapping(parsed.key, parsed.value)
            else:
                # Anything else (generator, bare string, scalar) used to fall
                # through every branch and silently build an empty header.
                raise TypeError(
                    f"cannot build a Header from {type(cards).__name__}; "
                    "expected a Header, dict, or card sequence"
                )

    # dict's own pickle/copy protocol rebuilds a subclass by replaying the
    # mapping into an instance whose __init__ never ran (no ``_cards``) and
    # copies ``__dict__`` by reference, so copies shared -- and appended to --
    # the original card list. Rebuild from the ordered cards instead.
    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (list(self._cards),))

    def __copy__(self) -> "Header":
        return type(self)(list(self._cards))

    def _clone(self) -> "Header":
        """A copy that shares the (immutable) cards instead of re-parsing them.

        For a header whose mapping was built from its cards and never changed
        since, such as the parsed-header cache's entries: about 1 us instead
        of 6 us for a 17-card header.
        """
        new = type(self).__new__(type(self))
        dict.update(new, self)
        new._version = 0
        new._cards = list(self._cards)
        return new

    def __deepcopy__(self, memo: dict[int, Any]) -> "Header":
        import copy as _copy

        return type(self)([_copy.deepcopy(card, memo) for card in self._cards])

    # dict.copy / | / |= build or fill a plain mapping and skip the card list
    # that write() serializes, so those values vanished on write.
    def copy(self) -> "Header":
        return self.__copy__()

    def __ior__(self, other: Any) -> "Header":  # type: ignore[override]
        self.update(other)
        return self

    def __or__(self, other: Any) -> "Header":  # type: ignore[override]
        if not isinstance(other, dict):
            return NotImplemented
        merged = self.copy()
        merged.update(other)
        return merged

    def __ror__(self, other: Any) -> "Header":  # type: ignore[override]
        if not isinstance(other, dict):
            return NotImplemented
        merged = type(self)(other)
        merged.update(self)
        return merged

    def __missing__(self, key: str) -> Any:
        # dict.__getitem__ calls this only for an absent key: the hit path
        # pays nothing. A KeyError subclass with a sentence and a close match.
        from .._errors import KeywordNotFoundError

        raise KeywordNotFoundError.for_keys([key], self.keys())

    def __setitem__(self, key: str, value: Any) -> None:
        if (
            not isinstance(value, (str, bytes))
            and isinstance(value, tuple)
            and len(value) == 2
        ):
            card_value, comment = value
        else:
            card_value = value
            comment = ""
        self._set_card(str(key), card_value, str(comment), bump=False)
        self._version += 1

    def __delitem__(self, key: str) -> None:
        # HISTORY/COMMENT (and any duplicated key) must clear all cards; a single
        # del left orphans in .cards after #225's remove_all fast path.
        self.remove(str(key), remove_all=True)

    def update(self, *args: Any, **kwargs: Any) -> None:
        if len(args) > 1:
            raise TypeError(
                f"update expected at most 1 positional argument, got {len(args)}"
            )
        # A Header argument is copied card-by-card. dict(*args) routes through
        # the *mapping* view, which holds one value per keyword: copying a
        # header through update() dropped every card comment and collapsed a
        # repeated HISTORY/COMMENT block to its last line, where Header(src)
        # keeps all of it.
        cardwise: list[Card] = []
        plain: dict[str, Any] = {}
        for arg in args:
            if isinstance(arg, Header):
                cardwise.extend(arg.cards)
            else:
                plain.update(arg)
        plain.update(kwargs)
        self._update_from_cards(cardwise)
        for key, value in plain.items():
            if (
                not isinstance(value, (str, bytes))
                and isinstance(value, tuple)
                and len(value) == 2
            ):
                card_value, comment = value
            else:
                card_value = value
                comment = ""
            self._set_card(str(key), card_value, str(comment), bump=False)
        if cardwise or plain:
            self._version += 1

    def _update_from_cards(self, cards: Any) -> None:
        """Apply an ordered card sequence through the card path.

        Commentary keywords append (so a multi-line HISTORY block survives);
        value keywords are applied once each, keeping the source's FIRST
        occurrence so the mapping agrees with ``dict(source)`` (see
        :meth:`_set_mapping_for_card`).
        """
        seen: set[str] = set()
        for card in cards:
            key = str(card.key)
            if key not in _COMMENTARY_KEYS:
                if key in seen:
                    continue
                seen.add(key)
            self._set_card(key, card.value, card.comment, bump=False)

    def clear(self) -> None:
        super().clear()
        self._cards.clear()
        self._version += 1

    def pop(self, *args: Any) -> Any:
        if not args:
            raise TypeError("pop expected at least 1 argument")
        key = str(args[0])
        if key not in self:
            if len(args) > 1:
                return args[1]
            raise KeyError(key)
        res = self[key]
        self.remove(key, remove_all=True)
        return res

    def popitem(self) -> tuple[str, Any]:
        key, value = super().popitem()
        key_s = str(key)
        # Mapping entry is gone; drop every card for that key (HISTORY/COMMENT
        # and any insert()-created duplicates).
        self._cards = [c for c in self._cards if c.key != key_s]
        self._version += 1
        return key_s, value

    def setdefault(self, key: str, default: Any = None) -> Any:
        key_s = str(key)
        if key_s in self:
            res = self[key_s]
        else:
            self._set_card(key_s, default, "", bump=False)
            res = default
        self._version += 1
        return res

    def add_history(self, value: Any) -> None:
        self._append_card(Card("HISTORY", str(value), ""), update_mapping=True)

    def add_comment(self, value: Any) -> None:
        self._append_card(Card("COMMENT", str(value), ""), update_mapping=True)

    def get_history(self) -> list[Any]:
        return [c[1] for c in self._cards if c[0] == "HISTORY"]

    def get_comment(self) -> list[Any]:
        return [c[1] for c in self._cards if c[0] == "COMMENT"]

    @property
    def cards(self) -> tuple[Card, ...]:
        return tuple(self._cards)

    def append(self, card: Card | tuple[str, Any] | tuple[str, Any, str]) -> None:
        parsed = self._coerce_card(card)
        if parsed.key in _COMMENTARY_KEYS:
            # Same expansion as Header["HISTORY"] = [...]: one card per line.
            self._set_card(parsed.key, parsed.value, parsed.comment, bump=True)
            return
        self._append_card(parsed, update_mapping=True)

    def insert(
        self, index: int, card: Card | tuple[str, Any] | tuple[str, Any, str]
    ) -> None:
        parsed = self._coerce_card(card)
        if parsed.key in _COMMENTARY_KEYS:
            at = int(index)
            # One slice insert keeps the lines in order at a negative index
            # too: inserting at ``at + offset`` one by one put the second
            # line of ``insert(-1, ...)`` at index 0.
            self._cards[at:at] = [
                Card(parsed.key, line, parsed.comment)
                for line in _commentary_lines(parsed.value)
            ]
            self._rebuild_mapping_for_key(parsed.key)
            self._version += 1
            return
        self._cards.insert(int(index), parsed)
        # Rebuild rather than set: inserting ahead of existing cards changes
        # which occurrence is first, and first is what the mapping reports.
        self._rebuild_mapping_for_key(parsed.key)
        self._version += 1

    def remove(
        self,
        key: str,
        *,
        ignore_missing: bool = False,
        remove_all: bool = False,
    ) -> None:
        key_s = str(key)
        matches = [idx for idx, card in enumerate(self._cards) if card.key == key_s]
        if not matches:
            if ignore_missing:
                return
            raise KeyError(key)
        # remove_all rebuilds once (O(N)); repeated del is O(N*K) for huge HISTORY.
        if remove_all:
            self._cards = [c for c in self._cards if c.key != key_s]
        else:
            del self._cards[matches[0]]
        self._rebuild_mapping_for_key(key_s)
        self._version += 1

    def card(self, key: str) -> Card:
        key_s = str(key)
        for card in self._cards:
            if card.key == key_s:
                return card
        raise KeyError(key)

    def comments(self, key: str) -> list[str]:
        key_s = str(key)
        return [card.comment for card in self._cards if card.key == key_s]

    @staticmethod
    def _coerce_card(card: Card | tuple[str, Any] | tuple[str, Any, str]) -> Card:
        if isinstance(card, Card):
            # Normalize Card values that may hold numpy scalars.
            norm = _normalize_header_value(card.value)
            if norm is not card.value:
                return Card(card.key, norm, card.comment)
            return card
        if not isinstance(card, (list, tuple)):
            raise TypeError("card must be a Card or tuple")
        if len(card) == 3:
            key, value, comment = card
        elif len(card) == 2:
            key, value = card
            comment = ""
        else:
            raise ValueError("card tuples must have 2 or 3 items")
        return Card(
            str(key),
            _normalize_header_value(value),
            "" if comment is None else str(comment),
        )

    def _append_card(
        self, card: Card, *, update_mapping: bool, bump: bool = True
    ) -> None:
        self._cards.append(card)
        if update_mapping:
            self._set_mapping_for_card(card)
        if bump:
            self._version += 1

    def _set_card(self, key: str, value: Any, comment: str, *, bump: bool) -> None:
        if key in _COMMENTARY_KEYS:
            for line in _commentary_lines(value):
                self._append_card(
                    Card(key, line, comment), update_mapping=True, bump=bump
                )
            return

        value = _normalize_header_value(value)
        card = Card(key, value, comment)

        if key in self:
            for idx, existing in enumerate(self._cards):
                if existing.key == key:
                    self._cards[idx] = card
                    break
        else:
            self._cards.append(card)

        super().__setitem__(key, value)
        if bump:
            self._version += 1

    def _set_mapping_for_card(self, card: Card) -> None:
        if card.key in _COMMENTARY_KEYS:
            dict.__setitem__(self, card.key, card.value)
            return
        # Value keywords resolve to the FIRST occurrence, matching CFITSIO
        # (fits_read_keyword) and astropy. A name-keyed map that kept the last
        # occurrence made read_header() and read_keys() disagree on the same
        # file, which is how a duplicated keyword silently changed meaning
        # depending on which API you asked.
        if card.key not in self:
            dict.__setitem__(self, card.key, card.value)

    def _rebuild_mapping_for_key(self, key: str) -> None:
        remaining = [card for card in self._cards if card.key == key]
        if remaining:
            pick = remaining[-1] if key in _COMMENTARY_KEYS else remaining[0]
            super().__setitem__(key, pick.value)
        elif key in self:
            super().__delitem__(key)

    # Cards shown by repr(); print(header) shows every card.
    _REPR_CARDS = 40

    def _card_lines(self, limit: int | None) -> list[str]:
        # Same one-line card layout as ``torchfits header``.
        from ..cli.cmds_header import _format_card_line

        cards = self._cards if limit is None else self._cards[:limit]
        return [_format_card_line(card) for card in cards]

    def __repr__(self) -> str:
        if not self._cards:
            return "Header()"
        lines = self._card_lines(self._REPR_CARDS)
        hidden = len(self._cards) - len(lines)
        if hidden > 0:
            lines.append(f"... {hidden} more cards (print(header) shows all)")
        return "\n".join(lines)

    def __str__(self) -> str:
        return "\n".join(self._card_lines(None)) if self._cards else "Header()"

    def _repr_html_(self) -> str:
        return render_html_table(
            "FITS Header",
            ["Keyword", "Value", "Comment"],
            (
                (card.key, card.value if card.value is not None else "", card.comment)
                for card in self._cards
            ),
            cell_extra=["", "", "opacity: 0.7;"],
            first_col_bold=True,
        )


def naxis2_row_count(header: Any, path: str | None = None) -> int:
    """Table row count from ``NAXIS2``: missing means 0 rows, malformed raises.

    A malformed value (``"abc"``, ``2.5``) is a corrupt header; coercing it to
    zero rows made ``len()`` of a real table silently report an empty one.
    """
    raw = header.get("NAXIS2")
    if raw is None:
        return 0
    value: int | None = None
    if isinstance(raw, int) and not isinstance(raw, bool):
        value = raw
    elif isinstance(raw, str):
        try:
            value = int(raw.strip())
        except ValueError:
            value = None
    if value is None:
        where = f" in {path!r}" if path else ""
        raise ValueError(f"cannot parse NAXIS2 row count {raw!r}{where}")
    return value


# Keywords the INHERIT convention never copies from the primary header: the
# mandatory primary-array keywords and the structural ones a primary can carry
# (random groups, EXTEND), the HDU's own integrity keywords, the primary
# array's scaling and commentary / blank cards. Everything else is inherited
# unless the extension defines the same keyword.
_NOT_INHERITED = frozenset(
    {
        "SIMPLE",
        "BITPIX",
        "NAXIS",
        "EXTEND",
        "GROUPS",
        "PCOUNT",
        "GCOUNT",
        "BLOCKED",
        "XTENSION",
        "INHERIT",
        "END",
        "CHECKSUM",
        "DATASUM",
        "BSCALE",
        "BZERO",
        "BLANK",
        "COMMENT",
        "HISTORY",
        "CONTINUE",
        "",
    }
)


def _inherited_key(key: str) -> bool:
    upper = key.upper()
    if upper in _NOT_INHERITED:
        return False
    for prefix in ("NAXIS", "PTYPE", "PSCAL", "PZERO"):
        if upper.startswith(prefix) and upper[len(prefix) :].isdigit():
            return False
    return True


def _header_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().upper() in {"T", "TRUE"}
    return False


def merge_inherited(primary: Any, extension: Header) -> Header:
    """Apply the FITS ``INHERIT`` convention to an extension header.

    When *extension* has ``INHERIT = T``, the result is its cards followed by
    every primary card it does not define itself, except the mandatory and
    structural primary keywords (``SIMPLE``, ``BITPIX``, ``NAXIS``/``NAXISn``,
    ``EXTEND``, random-groups ``GROUPS``/``PCOUNT``/``GCOUNT``/``PTYPEn``...),
    ``CHECKSUM``/``DATASUM``, the primary array's ``BSCALE``/``BZERO``/
    ``BLANK``, and ``COMMENT``/``HISTORY``/blank cards. As the convention asks,
    ``INHERIT`` is set to ``F`` in the merged header so a merged header is
    never merged twice. Without ``INHERIT = T`` a copy of *extension* is
    returned unchanged. https://fits.gsfc.nasa.gov/registry/inherit.html
    """
    merged = Header(extension)
    if not _header_flag(extension.get("INHERIT")):
        return merged
    own = {str(card.key).upper() for card in extension.cards}
    cards = primary.cards if isinstance(primary, Header) else Header(primary).cards
    for card in cards:
        key = str(card.key)
        if key.upper() in own or not _inherited_key(key):
            continue
        own.add(key.upper())
        merged.append(card)
    comment = next((c.comment for c in extension.cards if c.key == "INHERIT"), "")
    merged["INHERIT"] = (False, comment)
    return merged
