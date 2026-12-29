"""Persistent table reader (open once, many column/row reads)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from .device import validate_device

if TYPE_CHECKING:
    from .._table.rows import OpenTable


class TableReaderHandle:
    """A table that stays open for repeated reads of its rows and columns.

    It saves the time that opening the file takes, which
    :func:`torchfits.table.read_torch` spends for each call.
    """

    def __init__(self, path: str, hdu: int | str | tuple[str, int] | None = 1):
        from .._table.rows import open_table
        from .paths import coerce_fits_path, guard_fits_path, with_whole
        from .which_hdu import which_hdu

        path, hdu = which_hdu(coerce_fits_path(path), hdu, usual=1)
        if not isinstance(path, str):
            raise ValueError("path must be a string")
        guard_fits_path(path)
        if hdu is not None and not isinstance(hdu, (int, str)):
            raise ValueError("hdu must be an integer or string")
        self._table: OpenTable = with_whole(path, lambda file: open_table(file, hdu))

    def __enter__(self) -> TableReaderHandle:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._table.native.close()

    @property
    def hdu(self) -> int:
        return self._table.hdu

    def _ensure_open(self) -> OpenTable:
        if self._table.native.closed:
            raise RuntimeError("TableReaderHandle is closed")
        return self._table

    def num_rows(self) -> int:
        return self._ensure_open().num_rows

    def read_torch(
        self,
        columns: str | Sequence[str] | None = None,
        start_row: int = 1,
        num_rows: int = -1,
        device: str = "cpu",
    ) -> dict[str, Any]:
        """Read rows for ``columns`` (all columns if ``None``) as tensors."""
        from .._table.read import _window_of
        from .._table.utils import column_list

        start, stop = _window_of(start_row, num_rows)
        device = validate_device(device)
        return self._ensure_open().tensors(
            column_list(columns), start, stop, device=device
        )


def open_table_reader(
    path: str, hdu: int | str | tuple[str, int] | None = 1
) -> TableReaderHandle:
    """Open a reusable table reader for repeated column/row access on one HDU."""
    return TableReaderHandle(path, hdu=hdu)
