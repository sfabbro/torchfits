"""Streaming FITS table readers."""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, Iterator, Optional, cast

from .._errors import FITSFileNotFoundError
from ..hdu import Header


def _total_rows_from_header(header: Header) -> int:
    total_rows = header.get("NAXIS2", 0)
    try:
        if isinstance(total_rows, str):
            return int(float(total_rows))
        return int(total_rows)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid NAXIS2 value: {total_rows!r}") from exc


def stream_table(
    get_header_func: Callable[[str, int], Header],
    file_path: str,
    hdu: int = 1,
    columns: Optional[list[str]] = None,
    start_row: int = 1,
    num_rows: int = -1,
    chunk_rows: int = 65536,
    mmap: bool = False,
    total_rows: Optional[int] = None,
    header: Optional[Header] = None,
) -> Iterator[Dict[str, Any]]:
    """Yield FITS table data in row chunks.

    Callers that already hold the HDU's ``header`` (or just its ``NAXIS2`` as
    ``total_rows``) pass it to skip the redundant ``get_header_func`` read at
    stream start.
    """
    import torchfits._C as cpp
    from .paths import (
        coerce_fits_path,
        fetch_whole,
        guard_fits_path,
        local_read_path,
    )
    from .table_api import _squeeze_scalar_columns

    if chunk_rows <= 0:
        raise ValueError("batch_size must be > 0")
    file_path = fetch_whole(guard_fits_path(coerce_fits_path(file_path)))
    if not os.path.exists(local_read_path(file_path)):
        raise FITSFileNotFoundError(f"FITS file not found: {file_path}")

    col_list = columns if columns else []

    if total_rows is None:
        if header is None:
            header = get_header_func(file_path, hdu)
        total_rows = _total_rows_from_header(header)
    if total_rows == 0:
        return

    # One open table for all batches, because another program may replace the
    # file between two of them. The header may be older than that, so the table
    # says how many rows there are.
    table = cpp.OpenTable(file_path, hdu)
    last = table.num_rows
    if num_rows != -1:
        last = min(last, start_row + num_rows - 1)

    for row in range(start_row, last + 1, chunk_rows):
        size = min(chunk_rows, last - row + 1)
        chunk = cpp.read_fits_table_rows(table, hdu, col_list, row, size, mmap)
        yield cast(Dict[str, Any], _squeeze_scalar_columns(chunk))
