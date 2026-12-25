"""Tables that stay open for a scan."""

from __future__ import annotations

from typing import Any


def _acquire_cpp_reader(path: str, hdu: int, cpp: Any) -> Any:
    """A new ``TableReader``, which nobody else uses. It closes with its last reference."""
    from .._io_engine.paths import guard_fits_path

    guard_fits_path(path)
    return cpp.TableReader(path, int(hdu))


def open_table_and_header(path: str, hdu: int) -> tuple[Any, Any]:
    """A table that is open for reading, and the header of that very file.

    Each of them opens the file by its name, and another program may replace it
    in between.
    """
    import torchfits
    import torchfits._C as cpp

    from .._io_engine.caches import path_version

    while True:
        table = cpp.OpenTable(path, hdu)
        header = torchfits.read_header(path, hdu)
        if table.version in (None, path_version(path)):
            return table, header
