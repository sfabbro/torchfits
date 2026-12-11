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
    max_chunks: Optional[int] = None,
    total_rows: Optional[int] = None,
    header: Optional[Header] = None,
) -> Iterator[Dict[str, Any]]:
    """Yield FITS table data in row chunks.

    Callers that already hold the HDU's ``header`` (or just its ``NAXIS2`` as
    ``total_rows``) pass it to skip the redundant ``get_header_func`` read at
    stream start. The header is read at most once per stream, and only when
    something needs it: ``NAXIS2``, or the ``mmap`` route checks.
    """
    import torchfits._C as cpp
    from .paths import (
        cfitsio_base_path,
        file_url_local_path,
        guard_fits_path,
        is_cfitsio_network_url,
        is_file_url,
    )
    from .table_api import _squeeze_scalar_columns

    if chunk_rows <= 0:
        raise ValueError("batch_size must be > 0")
    guard_fits_path(file_path)
    if is_file_url(file_path):
        file_path = file_url_local_path(file_path)
    # Network URLs are opened by CFITSIO; local paths may use ``file.fits[HDU]``.
    if not is_cfitsio_network_url(file_path):
        check_path = cfitsio_base_path(file_path)
        if not os.path.exists(check_path):
            raise FITSFileNotFoundError(file_path)

    col_list = columns if columns else []

    if total_rows is None:
        if header is None:
            header = get_header_func(file_path, hdu)
        total_rows = _total_rows_from_header(header)
    if total_rows == 0:
        return

    if num_rows != -1:
        total_rows = min(total_rows, start_row + num_rows - 1)

    # ASCII tables (XTENSION=TABLE) have no binary row layout and cannot be
    # read through the mmap row path; route them through the CFITSIO reader.
    # The XTENSION probe must run even when the caller supplied total_rows —
    # otherwise ASCII tables would be routed into the binary mmap path — but
    # only the mmap route reads it, and the same header serves the scaled /
    # VLA checks below, so it is read once and only for mmap.
    probe_failed = False
    ascii_table = False
    if mmap and header is None:
        try:
            header = get_header_func(file_path, hdu)
        except (KeyError, TypeError, ValueError):
            # Schema/decode failure probing XTENSION: never guess — route to
            # the buffered reader below (decode errors only; IO errors and
            # other failures propagate).
            probe_failed = True
    if header is not None:
        ascii_table = str(header.get("XTENSION", "")).strip().upper() == "TABLE"

    # Scaled columns (TSCALn/TZEROn beyond the unsigned conventions) cannot be
    # decoded from raw mmap bytes; route to the buffered CFITSIO reader, which
    # applies scaling in-memory (same fallback as the non-streaming read).
    #
    # VLA (variable-length) columns have no fixed row layout for the raw mmap
    # reader, which rejects them outright ("VLA columns not supported for
    # mmap"), aborting the whole stream even though the handle reader below
    # serves them. They join the ASCII / scaled cases on the buffered side.
    scaled_columns = False
    vla_columns = False
    if mmap and not ascii_table and not probe_failed and header is not None:
        try:
            from ..fits_schema import _UNSIGNED_TZERO, iter_table_columns

            selected = set(col_list) if col_list else None
            for col in iter_table_columns(header, selected=selected):
                if col.tform_info.vla:
                    vla_columns = True
                    break
                tscal = col.tscal if col.tscal is not None else 1.0
                tzero = col.tzero if col.tzero is not None else 0.0
                # Only the TZERO of the column's own TFORM is an unsigned
                # convention: J with TZERO 32768, or I with TZERO -32768, is
                # an ordinary scaled column.
                offset = _UNSIGNED_TZERO.get(col.tform_info.code or "")
                is_unsigned = (
                    tscal == 1.0 and offset is not None and tzero == float(offset)
                )
                if (tscal != 1.0 or tzero != 0.0) and not is_unsigned:
                    scaled_columns = True
                    break
                # Identity TSCAL/TZERO cards next to a TNULL still make the
                # column scaled for the native reader (TNULL decodes to NaN),
                # and its raw mmap route rejects it.
                if (
                    col.tnull is not None
                    and not is_unsigned
                    and (
                        header.get(f"TSCAL{col.index}") is not None
                        or header.get(f"TZERO{col.index}") is not None
                    )
                ):
                    scaled_columns = True
                    break
        except (KeyError, TypeError, ValueError):
            # Schema/decode failure reading TSCAL/TZERO: raw mmap bytes cannot
            # be trusted to carry physical values, so force the buffered path.
            probe_failed = True

    row = start_row
    emitted = 0
    if (
        mmap
        and not ascii_table
        and not scaled_columns
        and not vla_columns
        and not probe_failed
    ):
        while row <= total_rows:
            remaining = total_rows - row + 1
            size = min(chunk_rows, remaining)
            yield cast(
                Dict[str, Any],
                _squeeze_scalar_columns(
                    cpp.read_fits_table_rows(file_path, hdu, col_list, row, size, mmap)
                ),
            )
            row += size
            emitted += 1
            if max_chunks is not None and emitted >= max_chunks:
                return
    elif mmap:
        from .range_cache import FILL_RACE_RETRIES, fill_race_on_cache_file

        file_handle = None
        reader = None
        races = 0
        try:
            while row <= total_rows:
                remaining = total_rows - row + 1
                size = min(chunk_rows, remaining)
                try:
                    if reader is None:
                        file_handle = cpp.open_fits_file(file_path, "r")
                        reader = cpp.TableReader(file_handle, hdu)
                    chunk = reader.read_rows(col_list, row, size)
                except RuntimeError as exc:
                    # A remote file's range-cache copy filled under the handle
                    # by another reader: same bytes, read them again.
                    if races == FILL_RACE_RETRIES or not fill_race_on_cache_file(
                        file_path, exc
                    ):
                        raise
                    races += 1
                    reader = None
                    if file_handle is not None:
                        file_handle.close()
                        file_handle = None
                    continue
                races = 0
                yield cast(Dict[str, Any], _squeeze_scalar_columns(chunk))
                row += size
                emitted += 1
                if max_chunks is not None and emitted >= max_chunks:
                    return
        finally:
            if file_handle is not None:
                file_handle.close()
    else:
        # The raw mmap route is closed here (ASCII table, scaled columns, or a
        # failed route probe) or the handle reader is unavailable: always read
        # buffered so scaling/decoding is applied.
        while row <= total_rows:
            remaining = total_rows - row + 1
            size = min(chunk_rows, remaining)
            yield cast(
                Dict[str, Any],
                _squeeze_scalar_columns(
                    cpp.read_fits_table_rows(file_path, hdu, col_list, row, size, False)
                ),
            )
            row += size
            emitted += 1
            if max_chunks is not None and emitted >= max_chunks:
                return
