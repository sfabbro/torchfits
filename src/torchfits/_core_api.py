"""What is known about a FITS file, without reading its data and without PyTorch.

These functions take the name of a file as a user gives it, check it as every
name is checked that is read, and ask ``_native``, which keeps what it knows
about a file while the file on disk stays the same. An HDU number counts
from 0.

This module is private.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torchfits import _native

from torchfits._io_engine.paths import guard_fits_path

if TYPE_CHECKING:
    from torchfits._hdu.header import Header

__all__ = [
    "check_open_name",
    "find_hdu",
    "first_with_data",
    "read_colnames",
    "read_hdu_type",
    "read_header",
    "read_header_and_version",
    "read_header_dict",
    "read_header_string",
    "read_headers",
    "read_keys",
    "read_nrows",
    "read_num_hdus",
    "read_shape",
    "read_table_info",
]

# Raises ``ValueError`` unless a name is that of a file, alone or followed by
# an extension and the section of an image.
check_open_name = _native.check_open_name


def read_header(path: str, hdu: int | str, *, stored: bool = False) -> Header:
    """The Header of an HDU, by its number or its name.

    That of a compressed image or table is the one that it had before, unless the cards
    are to be the *stored* ones.
    """
    from torchfits._hdu.card import Card
    from torchfits._hdu.header import Header

    path = guard_fits_path(path)
    header: Header = _native.read_header(path, hdu, Header, Card, stored)
    return header


def read_headers(path: str) -> list[tuple[str, Header, str | None]]:
    """``(hdu type, Header, codec)`` of every HDU of a file.

    The codec is that of a compressed image or table, whose header is the one that it
    had before, or the stored one if that is damaged.
    """
    from torchfits._hdu.card import Card
    from torchfits._hdu.header import Header

    return _native.read_headers(guard_fits_path(path), Header, Card)


def read_header_dict(path: str, hdu: int) -> list[tuple[str, str, str]]:
    """All cards as text: ``(keyword, value, comment)``."""
    return _native.read_header_dict(guard_fits_path(path), hdu)


def read_header_string(path: str, hdu: int) -> str:
    """Header text, with 80 characters for each card."""
    return _native.read_header_string(guard_fits_path(path), hdu)


def read_header_and_version(path: str, hdu: int | str) -> tuple[str, Any]:
    """Header text of an HDU, by its number or its name.

    And the ``path_version`` of the file that it was read from, which is not
    always the one that has the name before or after the call.
    """
    return _native.read_header_and_version(guard_fits_path(path), hdu)


def find_hdu(path: str, name: str) -> int:
    """The number of the first HDU with this ``EXTNAME`` or ``HDUNAME``."""
    return _native.find_hdu(guard_fits_path(path), name)


def first_with_data(path: str) -> int | None:
    """The number of the HDU to read if nobody says which one."""
    return _native.first_with_data(guard_fits_path(path))


def read_num_hdus(path: str) -> int:
    """How many HDUs a file has. Raises for a file that was cut in a header."""
    return _native.read_num_hdus(guard_fits_path(path))


def read_hdu_type(path: str, hdu: int) -> str:
    """``IMAGE``, ``ASCII_TABLE``, ``BINARY_TABLE`` or ``RANDOM_GROUPS``."""
    return _native.read_hdu_type(guard_fits_path(path), hdu)


def read_nrows(path: str, hdu: int) -> int:
    """How many rows a table has."""
    return _native.read_nrows(guard_fits_path(path), hdu)


def read_colnames(path: str, hdu: int) -> list[str]:
    """The names of the columns of a table."""
    return _native.read_colnames(guard_fits_path(path), hdu)


def read_table_info(path: str, hdu: int) -> dict[str, Any]:
    """``nrows``, ``colnames`` and ``tforms`` of a table."""
    return _native.read_table_info(guard_fits_path(path), hdu)


def read_keys(
    path: str, hdu: int, keys: list[str], missing_ok: bool = False
) -> dict[str, Any]:
    """The values of some keywords, as :func:`read_header` gives them.

    With ``missing_ok``, those that the header lacks are left out.
    """
    return _native.read_keys(guard_fits_path(path), hdu, keys, missing_ok)


def read_shape(path: str, hdu: int) -> tuple[int, tuple[int, ...]]:
    """``(bitpix, shape)`` of an image, in the order of a tensor's shape."""
    return _native.read_shape(guard_fits_path(path), hdu)
