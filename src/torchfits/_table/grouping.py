"""Members of a FITS grouping table (the HEASARC ``GROUPING`` convention).

A grouping table is a binary table (``EXTNAME = 'GROUPING'`` by convention)
whose rows point at other HDUs, in the same file or in others, through the
columns ``MEMBER_XTENSION``, ``MEMBER_NAME``, ``MEMBER_VERSION``,
``MEMBER_POSITION``, ``MEMBER_LOCATION`` and ``MEMBER_URI_TYPE``. Every
column is optional; read-only.
"""

from __future__ import annotations

import os
import urllib.parse
from typing import Any, NamedTuple

from .._io_engine.paths import coerce_fits_path, file_url_local_path, has_url_scheme

_MEMBER_COLUMNS = (
    "MEMBER_XTENSION",
    "MEMBER_NAME",
    "MEMBER_VERSION",
    "MEMBER_POSITION",
    "MEMBER_LOCATION",
    "MEMBER_URI_TYPE",
)
_XTENSION_KIND = {
    "PRIMARY": "IMAGE",
    "IMAGE": "IMAGE",
    "BINTABLE": "BINARY_TABLE",
    "A3DTABLE": "BINARY_TABLE",
    "TABLE": "ASCII_TABLE",
}


class GroupMember(NamedTuple):
    """One member of a grouping table, resolved to ``(path, hdu)``.

    ``path`` is the member's file (the grouping table's own file when
    ``MEMBER_LOCATION`` is blank; a relative location is resolved against
    the grouping file's directory or URL) and ``hdu`` its 0-based index, or
    its ``EXTNAME`` when the member file cannot be opened to look it up
    (``None`` when the row names neither). The other fields are the row as
    stored (``None`` for a column the table lacks or a blank cell);
    ``position`` is the 1-based HDU number the convention uses.
    """

    path: str
    hdu: int | str | tuple[str, int] | None
    xtension: str | None
    name: str | None
    version: int | None
    position: int | None
    location: str | None
    uri_type: str | None


def _cell(table: Any, column: str, row: int) -> Any:
    if column not in table.column_names:
        return None
    value = table.column(column)[row].as_py()
    if isinstance(value, bytes):
        value = value.decode("ascii", "replace")
    if isinstance(value, str):
        value = value.strip() or None
    return value


def _member_path(base: str, location: str | None, uri_type: str | None) -> str:
    if not location:
        return base
    if uri_type and uri_type.strip().upper() not in ("URL", ""):
        raise ValueError(
            f"grouping member location {location!r} has MEMBER_URI_TYPE "
            f"{uri_type!r}; only 'URL' locations are resolved"
        )
    # file:///abs, file://localhost/abs and file:/abs name /abs; a file URL
    # for another host is not a local file and raises.
    location = file_url_local_path(location)
    if has_url_scheme(location) or os.path.isabs(location):
        return location
    if has_url_scheme(base):
        return urllib.parse.urljoin(base, location)
    path = os.path.normpath(os.path.join(os.path.dirname(base), location))
    if "%" in location and not os.path.exists(path):
        # A URL has no blanks, so that `my%20image.fits` is the file `my image.fits`.
        plain = urllib.parse.unquote(location)
        decoded = os.path.normpath(os.path.join(os.path.dirname(base), plain))
        if os.path.exists(decoded):
            return decoded
    return path


def _find_hdu(
    path: str, xtension: str | None, name: str, version: int | None
) -> int | None:
    """Index of the HDU named *name* (and *version*, *xtension*) in *path*."""
    import torchfits

    if has_url_scheme(path) or not os.path.isfile(path):
        # A remote member is not opened (that would download it whole); the
        # caller falls back to MEMBER_POSITION or the EXTNAME.
        return None
    try:
        with torchfits.open(path) as hdul:
            for index, hdu in enumerate(hdul):
                header = hdu.header
                extname = str(header.get("EXTNAME", header.get("HDUNAME", ""))).strip()
                if extname.upper() != name.upper():
                    continue
                if version is not None and int(header.get("EXTVER", 1)) != version:
                    continue
                if xtension is not None:
                    stored = str(header.get("XTENSION", "PRIMARY")).strip().upper()
                    if _XTENSION_KIND.get(stored, stored) != _XTENSION_KIND.get(
                        xtension.upper(), xtension.upper()
                    ):
                        continue
                return index
    except (OSError, RuntimeError, ValueError):
        return None
    return None


def group_members(
    path: Any, hdu: int | str | tuple[str, int] = "GROUPING"
) -> list[GroupMember]:
    """List the members of the grouping table at *hdu* of *path*.

    Each member is resolved to ``(path, hdu)`` so that
    ``torchfits.read(m.path, hdu=m.hdu)`` reads it. A member named by
    ``MEMBER_NAME`` (with ``MEMBER_VERSION`` and ``MEMBER_XTENSION`` when
    given) is looked up by ``EXTNAME`` / ``EXTVER`` in its file, which the
    convention prefers because HDU positions change when a file is edited;
    ``MEMBER_POSITION`` is used when there is no name, no HDU matches it,
    or the member file is remote or missing (a remote file is not opened).
    Nothing is read beyond the grouping table and the local member files'
    headers.
    """
    from .read import read

    path = coerce_fits_path(path)
    table = read(path, hdu=hdu)
    present = [c for c in _MEMBER_COLUMNS if c in table.column_names]
    if not present:
        raise ValueError(
            f"HDU {hdu!r} of {path} is not a grouping table: it has none of the "
            f"columns {', '.join(_MEMBER_COLUMNS)}"
        )
    members: list[GroupMember] = []
    lookups: dict[tuple[str, str | None, str, int | None], int | None] = {}
    for row in range(table.num_rows):
        xtension = _cell(table, "MEMBER_XTENSION", row)
        name = _cell(table, "MEMBER_NAME", row)
        version = _cell(table, "MEMBER_VERSION", row)
        position = _cell(table, "MEMBER_POSITION", row)
        location = _cell(table, "MEMBER_LOCATION", row)
        uri_type = _cell(table, "MEMBER_URI_TYPE", row)
        version = int(version) if version not in (None, 0) else None
        position = int(position) if position not in (None, 0) else None
        member_path = _member_path(path, location, uri_type)
        target: int | str | None = None
        if name is not None:
            key = (member_path, xtension, name, version)
            if key not in lookups:
                lookups[key] = _find_hdu(member_path, xtension, name, version)
            target = lookups[key]
        if target is None and position is not None:
            target = position - 1
        if target is None:
            target = name
        members.append(
            GroupMember(
                member_path,
                target,
                xtension,
                name,
                version,
                position,
                location,
                uri_type,
            )
        )
    return members
