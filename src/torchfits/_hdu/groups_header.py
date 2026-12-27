"""What the header of a random-groups primary HDU says (see :mod:`.groups`).

``torchfits.open`` and the command line ask this of every primary HDU, so it
imports nothing that takes long.
"""

from __future__ import annotations

from typing import Any, NamedTuple

_BITPIX_DTYPE = {8: "u1", 16: "i2", 32: "i4", 64: "i8", -32: "f4", -64: "f8"}


def _flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().upper() in {"T", "TRUE"}
    return False


def _int(header: Any, key: str, default: int | None = None) -> int:
    value = header.get(key, default)
    if value is None or isinstance(value, bool):
        raise ValueError(f"random groups header lacks an integer {key}")
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError(f"random groups header {key} is not an integer: {value!r}")


def is_random_groups_header(header: Any) -> bool:
    """``True`` for a primary header with ``GROUPS = T`` and ``NAXIS1 = 0``."""
    try:
        if "XTENSION" in header or not _flag(header.get("GROUPS")):
            return False
        return int(header.get("NAXIS", 0)) >= 1 and int(header.get("NAXIS1", -1)) == 0
    except (TypeError, ValueError):
        return False


class GroupsGeometry(NamedTuple):
    """What a random-groups header declares (``axes`` in row-major order)."""

    bitpix: int
    axes: tuple[int, ...]
    pcount: int
    gcount: int
    parnames: tuple[str, ...]

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of :attr:`RandomGroups.data`: ``(GCOUNT, NAXISn, ..., NAXIS2)``."""
        return (self.gcount, *self.axes)

    @property
    def group_elements(self) -> int:
        count = 1
        for n in self.axes:
            count *= n
        return self.pcount + count

    @property
    def nbytes(self) -> int:
        return abs(self.bitpix) // 8 * self.gcount * self.group_elements


def groups_geometry(header: Any) -> GroupsGeometry:
    """Parse BITPIX / NAXISn / PCOUNT / GCOUNT / PTYPEn of a groups header."""
    bitpix = _int(header, "BITPIX")
    if bitpix not in _BITPIX_DTYPE:
        raise ValueError(f"random groups header has an invalid BITPIX = {bitpix}")
    naxis = _int(header, "NAXIS")
    axes = tuple(_int(header, f"NAXIS{i}") for i in range(naxis, 1, -1))
    if any(n < 0 for n in axes):
        raise ValueError(f"random groups header has a negative axis: {axes}")
    pcount = _int(header, "PCOUNT", 0)
    gcount = _int(header, "GCOUNT", 1)
    if pcount < 0 or gcount < 0:
        raise ValueError(
            f"random groups header has PCOUNT = {pcount}, GCOUNT = {gcount}"
        )
    names = []
    for i in range(1, pcount + 1):
        name = header.get(f"PTYPE{i}")
        name = str(name).strip() if name not in (None, "") else ""
        names.append(name or f"PAR{i}")
    return GroupsGeometry(bitpix, axes, pcount, gcount, tuple(names))
