"""FITS header as a dict-like mapping from keyword to value."""

from __future__ import annotations

from collections.abc import Iterable
from operator import itemgetter
from types import NoneType
from typing import Any

from torchfits import _native

from ._repr import render_html_table
from .card import Card, written_key_name
from .._numpy import np

# HISTORY / COMMENT carry no value: they legitimately repeat, and the mapping
# view tracks the most recent line (see .cards / get_comment / get_history for
# the lossless list).
_COMMENTARY_KEYS = frozenset({"HISTORY", "COMMENT"})
# To set one of these adds a card.
_ADDED_KEYS = _COMMENTARY_KEYS | {""}
_NEVER_JOINED = _ADDED_KEYS | {"CONTINUE"}


def _normalize_header_value(value: Any) -> Any:
    """Coerce numpy scalars / 0-d arrays to plain Python scalars.

    ponytail: handles np.generic via .item() so header writes never silently skip;
    ceiling is that exotic dtypes fall through to the native writer, which raises.
    """
    if type(value) in (str, bool, int, float, bytes):
        return value
    try:
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray) and value.ndim == 0:
            return value.item()
    except ImportError:
        pass
    return value


def _commentary_lines(value: Any, key: str = "HISTORY/COMMENT") -> list[Any]:
    """Expand a HISTORY/COMMENT payload into one text card per line.

    A list/tuple or a numpy array unfolds into consecutive cards (the FITS
    way to write a multi-line comment); anything else becomes a single line.
    Lines are ``str()``-coerced because the card is text: an int used to
    reach the native writer and fail with an opaque error.  ``None`` is kept, since the writer
    substitutes the card comment for it (``Header["HISTORY"] = (None,
    "comment")``).  Bytes are refused, as for any other key: ``str()`` wrote
    their repr (``"b'...'"``) as the text.
    """
    if type(value) is str:
        return [value]
    if isinstance(value, (list, tuple)):
        lines: list[Any] = []
        for item in value:
            lines.extend(_commentary_lines(item, key))
        return lines
    norm = _normalize_header_value(value)
    if isinstance(norm, (bytes, bytearray, memoryview)):
        raise TypeError(
            f"{key} text must be a str, got {type(value).__name__}: decode it first"
        )
    if type(norm).__module__ == "numpy" and hasattr(norm, "tolist"):
        # An array of lines (0-d arrays are scalars by now): str() wrote
        # its repr, "['step 1' 'step 2']", as one line.
        return _commentary_lines(norm.tolist(), key)
    return [norm if norm is None else str(norm)]


def _cards_of_another(header: Any) -> list[tuple[str, Any, str]]:
    """The cards of a header of Astropy or fitsio, neither of which is imported here."""
    if hasattr(header, "cards"):  # astropy.io.fits.Header
        return [_card_of_astropy(card) for card in header.cards]
    if hasattr(header, "records"):  # fitsio.FITSHDR
        return [
            # A blank keyword has its text as the comment.
            (record["name"] or "", record["value"], record.get("comment") or "")
            if record["name"]
            else ("", record.get("comment") or "", "")
            for record in header.records()
        ]
    kind = type(header)
    where = "" if kind.__module__ == "builtins" else f"{kind.__module__}."
    raise TypeError(
        f"cannot build a Header from {where}{kind.__qualname__}; expected a Header, "
        "a dict, a list of cards, or a header of astropy or fitsio"
    )


def _card_of_astropy(card: Any) -> tuple[str, Any, str]:
    # The raw ones are those of the file, if the card has a field of its own
    # ("DP1.AXIS.1"), and the same as the others for all other cards.
    keyword = getattr(card, "rawkeyword", card.keyword)
    value = getattr(card, "rawvalue", card.value)
    if type(value).__name__ == "Undefined":
        value = None
    return keyword, value, card.comment


def _in_one_spelling(cards: Iterable[Any]) -> list[Card]:
    """*cards* with their keywords as the writers write them.

    A later spelling of a keyword (``"object"`` after ``"OBJECT"``) gives the first card
    its value, and its comment if it has one. That is what a dict does and what was in
    the file when the writers got both. Two cards of the same spelling stay two.
    """
    out: list[Card] = []
    first: dict[str, int] = {}
    seen: set[str] = set()
    for card in cards:
        key, value, comment = Header._raw_card(card)
        name = written_key_name(key)
        if name not in _NEVER_JOINED:
            at = first.setdefault(name, len(out))
            if at < len(out) and key not in seen:
                seen.add(key)
                out[at] = Card(name, value, comment or out[at].comment)
                continue
            seen.add(key)
        out.append(Card(name, value, comment))
    return out


# What no header has as a value.
_ABSENT: Any = object()

# Types of values that a card takes as they are.
_PLAIN = frozenset({str, bool, int, float})


def _value_and_comment(value: Any) -> tuple[Any, str | None]:
    """The value and comment a mapping entry gives its card, or None if it says nothing
    about a comment.

    A 2-tuple is ``(value, comment)``, under HISTORY/COMMENT too (only a
    list or a longer tuple is several lines). A ``None`` comment is no
    comment: ``str(None)`` wrote the text "None".
    """
    if isinstance(value, tuple) and len(value) == 2:
        card_value, comment = value
        return card_value, "" if comment is None else str(comment)
    return value, None


class Header(dict[str, Any]):
    """The cards of an HDU, in their order, and a dict of their values.

    Keywords have no case, and a long one is found with ``HIERARCH`` before it, too:
    ``header["exptime"]`` is ``header["EXPTIME"]``. ``Header(cards)`` takes another
    Header, a dict, a list of cards, or a header of Astropy or fitsio.
    """

    # The number of changes. This is the one of a header that nobody has changed.
    _version = 0
    # A header from a file shares its tuple with all others of that file, until it
    # is changed (see _own_cards).
    _cards: list[Card] | tuple[Card, ...]
    # See _oddly_written.
    _odd: dict[str, str] | None = None

    def __init__(self, cards: Any = None) -> None:
        super().__init__()
        self._cards = []
        if not isinstance(cards, (dict, list, tuple, NoneType)):
            cards = _cards_of_another(cards)
        if cards:
            if isinstance(cards, Header) and isinstance(cards._cards, tuple):
                # Nobody has changed that header.
                self._cards = cards._cards
                dict.update(self, cards)
            elif isinstance(cards, Header):
                self._take(list(cards._cards))
            elif isinstance(cards, dict) and all(
                type(k) is str
                and type(v) in _PLAIN
                and k not in _COMMENTARY_KEYS
                and written_key_name(k) == k
                for k, v in cards.items()
            ):
                # Each of them is one card, and needs no change.
                self._cards = [Card(k, v, "") for k, v in cards.items()]
                dict.update(self, cards)
            elif isinstance(cards, dict):
                for k, v in cards.items():
                    key = str(k)
                    value, comment = _value_and_comment(v)
                    self._set_card(key, value, comment, bump=False)
            else:
                # One path for tuples and Card-likes alike: the mapping update
                # goes through _set_mapping_for_card, so a header built here and
                # one built with add_comment/add_history agree on what the
                # mapping exposes.
                # The loop inlines _append_card/_set_mapping_for_card (headers with
                # 100k HISTORY cards are built here).
                card_list = self._own_cards()
                set_mapping = super().__setitem__
                is_there = super().__contains__
                if not all(
                    type(card) in (tuple, Card) and written_key_name(card[0]) == card[0]
                    for card in cards
                ):
                    cards = _in_one_spelling(cards)
                for card in cards:
                    if type(card) is tuple and len(card) == 3:
                        key, value, comment = card
                        parsed = Card(
                            key,
                            value
                            if type(value) in _PLAIN
                            else _normalize_header_value(value),
                            ""
                            if comment is None
                            else comment
                            if type(comment) is str
                            else str(comment),
                        )
                    else:
                        parsed = self._coerce_card(card)
                    if parsed.key in _COMMENTARY_KEYS and type(parsed.value) is not str:
                        # A list of lines or a number: one text card per
                        # line, as append() and the dict form write them (the
                        # writers refused such a card's value).
                        lines = _commentary_lines(parsed.value, parsed.key)
                        for line in lines:
                            card_list.append(Card(parsed.key, line, parsed.comment))
                        if lines:
                            set_mapping(parsed.key, lines[-1])
                        continue
                    card_list.append(parsed)
                    # Commentary keys map to their latest line, value keys to
                    # their first occurrence (see _set_mapping_for_card).
                    if parsed.key in _COMMENTARY_KEYS or not is_there(parsed.key):
                        set_mapping(parsed.key, parsed.value)

    # dict's own pickle/copy protocol rebuilds a subclass by replaying the
    # mapping into an instance whose __init__ never ran (no ``_cards``) and
    # copies ``__dict__`` by reference, so copies shared -- and appended to --
    # the original card list. Rebuild from the ordered cards instead.
    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (list(self._cards),))

    def __copy__(self) -> "Header":
        return type(self)(self)

    @classmethod
    def _from_text(cls, text: str) -> "Header":
        """The Header of header text, as read_header gives it for a file."""
        new = cls.__new__(cls)
        new._cards = tuple(_native.parse_header(text, Card, new))
        return new

    @classmethod
    def _from_cards(cls, cards: list[Card]) -> "Header":
        """``Header(cards)`` for *cards* taken from Headers, whose keys, values
        and comments are normalized already: the same cards and mapping,
        built without parsing each card again (100k HISTORY cards: about 8 ms
        instead of 35). *cards* becomes the header's card list.
        """
        new = cls.__new__(cls)
        new._take(cards)
        return new

    def _take(self, cards: list[Card]) -> None:
        """Make *cards*, as :meth:`_from_cards` has them, those of this empty
        header."""
        self._cards = cards
        pairs = itemgetter(0, 1)
        # As __init__ maps them, in the order of their first cards: a value
        # keyword to its first card's value, HISTORY and COMMENT to their
        # latest line.
        latest = dict(map(pairs, cards))
        if len(latest) != len(cards):
            text = [(key, latest[key]) for key in _COMMENTARY_KEYS if key in latest]
            latest.update(map(pairs, reversed(cards)))
            latest.update(text)
        dict.update(self, latest)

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

    def _name_of(self, key: Any) -> str:
        """How this header spells a keyword: as it is given if there is one of exactly
        these letters (a file can have one in small letters), and otherwise as a
        writer writes it."""
        name = str(key)
        if super().__contains__(name):
            return name
        name = written_key_name(name)
        if super().__contains__(name):
            return name
        odd = self._oddly_written().get(name)
        return odd if odd is not None and super().__contains__(odd) else name

    def _oddly_written(self) -> dict[str, str]:
        """The keywords that the file has in another way than a writer writes them, such
        as in small letters. No change of a header makes such a keyword."""
        if self._odd is None:
            names = "".join(self)
            self._odd = (
                {}
                if names == names.upper()
                else {
                    written_key_name(name): name
                    for name in reversed(self)
                    if name != written_key_name(name)
                }
            )
        return self._odd

    def __contains__(self, key: object) -> bool:
        return self.get(key, _ABSENT) is not _ABSENT

    def get(self, key: Any, default: Any = None) -> Any:
        value = dict.get(self, key, _ABSENT)
        if value is _ABSENT and isinstance(key, str):
            value = dict.get(self, self._name_of(key), _ABSENT)
        return default if value is _ABSENT else value

    def __missing__(self, key: str) -> Any:
        # dict.__getitem__ calls this only for an absent key: the hit path
        # pays nothing.
        if isinstance(key, str):
            name = self._name_of(key)
            if super().__contains__(name):
                return super().__getitem__(name)
        # A KeyError subclass with a sentence and a close match.
        from .._errors import KeywordNotFoundError

        raise KeywordNotFoundError.for_keys([key], self.keys())

    def __setitem__(self, key: str, value: Any) -> None:
        key_s = str(key)
        card_value, comment = _value_and_comment(value)
        self._set_card(key_s, card_value, comment, bump=False)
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
            elif not isinstance(arg, dict) and (
                hasattr(arg, "cards") or hasattr(arg, "records")
            ):
                cardwise.extend(Header(arg).cards)
            else:
                plain.update(arg)
        plain.update(kwargs)
        self._update_from_cards(cardwise)
        for key, value in plain.items():
            key_s = str(key)
            card_value, comment = _value_and_comment(value)
            self._set_card(key_s, card_value, comment, bump=False)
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
            key = written_key_name(card.key)
            if key not in _ADDED_KEYS:
                if key in seen:
                    continue
                seen.add(key)
            self._set_card(key, card.value, card.comment, bump=False)

    def clear(self) -> None:
        super().clear()
        self._cards = []
        self._version += 1

    def pop(self, *args: Any) -> Any:
        if not args:
            raise TypeError("pop expected at least 1 argument")
        key = self._name_of(args[0])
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
        key_s = self._name_of(key)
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
            self._own_cards()[at:at] = [
                Card(parsed.key, line, parsed.comment)
                for line in _commentary_lines(parsed.value, parsed.key)
            ]
            self._rebuild_mapping_for_key(parsed.key)
            self._version += 1
            return
        self._own_cards().insert(int(index), parsed)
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
        key_s = self._name_of(key)
        matches = [idx for idx, card in enumerate(self._cards) if card.key == key_s]
        if not matches:
            if ignore_missing:
                return
            raise KeyError(key)
        # remove_all rebuilds once (O(N)); repeated del is O(N*K) for huge HISTORY.
        if remove_all:
            self._cards = [c for c in self._cards if c.key != key_s]
        else:
            del self._own_cards()[matches[0]]
        self._rebuild_mapping_for_key(key_s)
        self._version += 1

    def card(self, key: str) -> Card:
        key_s = self._name_of(key)
        for card in self._cards:
            if card.key == key_s:
                return card
        raise KeyError(key)

    def comments(self, key: str) -> list[str]:
        key_s = self._name_of(key)
        return [card.comment for card in self._cards if card.key == key_s]

    @staticmethod
    def _coerce_card(card: Any) -> Card:
        """A Card of what somebody gives for one, with the name that the writers write."""
        raw = Header._raw_card(card)
        name = written_key_name(raw.key)
        return raw if raw.key == name else raw._replace(key=name)

    @staticmethod
    def _raw_card(card: Any) -> Card:
        """The same with the keyword as it was given."""
        if not isinstance(card, (list, tuple)):
            if not (hasattr(card, "keyword") and hasattr(card, "comment")):
                raise TypeError(
                    f"a card is a Card or a tuple (keyword, value, comment), not {card!r}"
                )
            card = _card_of_astropy(card)
        if len(card) not in (2, 3):
            raise ValueError("card tuples must have 2 or 3 items")
        # A numpy scalar value becomes a Python scalar, and a None or non-str
        # comment or key text (the native writers take each as text, so
        # Card("OBJECT", "M31", None) failed with an opaque error).
        key, value = card[0], _normalize_header_value(card[1])
        comment = card[2] if len(card) == 3 else ""
        if isinstance(card, Card) and value is card[1]:
            if type(key) is str and type(comment) is str:
                return card
        return Card(str(key), value, "" if comment is None else str(comment))

    def _own_cards(self) -> list[Card]:
        """The cards as a list that belongs to this header alone, to change it."""
        cards = self._cards
        if not isinstance(cards, list):
            cards = self._cards = list(cards)
        return cards

    def _append_card(
        self, card: Card, *, update_mapping: bool, bump: bool = True
    ) -> None:
        self._own_cards().append(card)
        if update_mapping:
            self._set_mapping_for_card(card)
        if bump:
            self._version += 1

    def _set_card(
        self, key: str, value: Any, comment: str | None, *, bump: bool
    ) -> None:
        """Set a keyword. Without a *comment*, a card that is there keeps its own."""
        key = self._name_of(key)
        if key in _ADDED_KEYS:
            for line in _commentary_lines(value, key):
                self._append_card(
                    Card(key, line, comment or ""), update_mapping=True, bump=bump
                )
            return

        value = _normalize_header_value(value)
        card = Card(key, value, comment or "")

        if key in self:
            for idx, existing in enumerate(self._cards):
                if existing.key == key:
                    if comment is None:
                        card = existing._replace(value=value)
                    self._own_cards()[idx] = card
                    break
        else:
            self._own_cards().append(card)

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
