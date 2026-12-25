"""Native read strategies behind ``table.read``'s C++ path.

``_read_scan._read_cpp_table_chunk`` resolves the request (row selection,
``where=`` rows, header-derived decode metadata) and then asks these
strategies, in order, for the raw column chunk the C++ engine returns. Each
returns the chunk, or ``None`` when it cannot serve the request so the caller
tries the next one; an "Invalid table/VLA geometry" error always propagates.

* :func:`read_selected_rows` -- a ``rows=`` scatter selection. It has no
  fallback: the scan path would silently return the full table.
* :func:`read_row_window` -- a contiguous ``(start_row, num_rows)`` window.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from .._table.cache import _acquire_cpp_reader

# Same logger as the read body that used to inline these strategies.
logger = logging.getLogger("torchfits._table._read_scan")


def _reraise_invalid_geometry(exc: BaseException) -> None:
    message = str(exc)
    if "Invalid table geometry" in message or "Invalid VLA geometry" in message:
        try:
            raise exc
        finally:
            # This frame joins the traceback: a local still naming the
            # exception would form a cycle (exception -> traceback -> frame
            # -> exception), and every frame on it -- the caller's native
            # reader with its two descriptors included -- would stay alive
            # until the next gc pass instead of closing when the caller is
            # done with the error.
            del exc


def read_selected_rows(
    cpp: Any,
    path: str,
    hdu: int,
    columns: Optional[list[str]],
    rows_arr: Any,
    header: Any,
) -> Any:
    """``rows=`` scatter read of 0-based row indices; errors propagate."""
    from .engine import _read_selected_rows

    try:
        row_bytes = int(header.get("NAXIS1", 0)) if header is not None else 0
    except (TypeError, ValueError):
        row_bytes = 0
    reader = _acquire_cpp_reader(path, hdu, cpp)
    return _read_selected_rows(
        reader, columns if columns else [], rows_arr, row_bytes=row_bytes
    )


def read_row_window(
    cpp: Any,
    path: str,
    hdu: int,
    columns: Optional[list[str]],
    start_row: int,
    num_rows: int,
    *,
    mmap: bool,
) -> Any:
    """Contiguous row-window read (1-based ``start_row``, ``-1`` = to the end)."""
    chunk: Any = None
    try:
        chunk = cpp.read_fits_table_rows_raw(
            path, hdu, columns or [], start_row, num_rows, mmap
        )
    except (RuntimeError, OSError) as exc:
        _reraise_invalid_geometry(exc)
        logger.debug("table read failed: %s", exc)
    return chunk
