"""Header text as keywords, values and comments."""

from __future__ import annotations

from typing import Any, Optional

from torchfits import _native

# The mapping shows the latest card of these keywords, and the first of any
# other, as a Header does.
_LATEST_WINS = ("COMMENT", "HISTORY")

# Each byte >= 0x80 read as a blank, as read_header_string blanks it.
_HIGH_BYTES_BLANKED = bytes(range(128)) + b" " * 128

# The text after a card's ``=`` as (value text, comment text).
_split_value_comment = _native.split_value
# Value text and its keyword as (typed value, whether it is a string that
# ended with the ``&`` of a long string, which the value then lacks).
_type_value = _native.type_value


def _parse_fits_number(text: str) -> float | int | None:
    """The number that header text stands for, or None if it is none.

    Its exponent can have a ``D``. ``inf``, ``nan`` and ``1_0`` are no numbers
    in FITS.
    """
    value = _type_value(text.strip(), "")[0]
    return value if type(value) in (int, float) else None


def fast_parse_header_cards(header_string: str) -> list[tuple[str, Any, str]]:
    """Header text as a list of ``(keyword, value, comment)``.

    A long string that goes on on CONTINUE cards is one entry. The comment is
    ``""`` for a card that has none.
    """
    return _native.parse_header(header_string, tuple, {})


def fast_parse_header(header_string: str) -> dict[str, Any]:
    """Header text as a dict: see :meth:`FastHeaderParser.parse_header_string`."""
    return FastHeaderParser.parse_header_string(header_string)


class FastHeaderParser:
    """Turns header text into a dictionary."""

    @classmethod
    def parse_header_string(cls, header_string: str) -> dict[str, Any]:
        """The mapping that read_header's Header has for the same text.

        The comment of the card that a keyword shows is there too, as
        ``KEY_COMMENT``.
        """
        header: dict[str, Any] = {}
        for key, value, comment in fast_parse_header_cards(header_string):
            if key in header and key not in _LATEST_WINS:
                continue
            header[key] = value
            if comment:
                header[f"{key}_COMMENT"] = comment
            elif key in _LATEST_WINS:
                header.pop(f"{key}_COMMENT", None)
        return header

    @classmethod
    def _parse_card(cls, card: str) -> tuple[Optional[str], Any, Optional[str]]:
        """``(keyword, value, comment)`` of one card, or three times None."""
        cards = fast_parse_header_cards(card.ljust(80))
        return cards[0] if cards else (None, None, None)


def header_text_from_bytes(raw: bytes) -> str:
    """The text read_header parses, from the raw bytes of a header.

    As read_header_string gives it: each card up to a NUL byte and blanks
    after it, each byte >= 0x80 a blank.
    """
    raw = raw.translate(_HIGH_BYTES_BLANKED)
    if b"\0" in raw:
        raw = b"".join(
            raw[i : i + 80].split(b"\0", 1)[0].ljust(80) for i in range(0, len(raw), 80)
        )
    return raw.decode("ascii")
