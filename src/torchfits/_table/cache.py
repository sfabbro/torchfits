"""Tables that stay open for a scan."""

from __future__ import annotations

from typing import Any


def _acquire_cpp_reader(path: str, hdu: int, cpp: Any) -> Any:
    """A new ``TableReader``, which nobody else uses. It closes with its last reference."""
    from .._io_engine.paths import guard_fits_path

    guard_fits_path(path)
    return cpp.TableReader(path, int(hdu))


def header_of(table: Any) -> tuple[Any, Any]:
    """The header of a table that is open, and the version of its file.

    Whoever asks for the header by the name of the file can get that of another
    one, because a program may replace the file at any time.
    """
    from .._hdu.header import Header
    from ..header_parser import fast_parse_header_cards

    text, version = table.header()
    return Header(fast_parse_header_cards(text)), version
