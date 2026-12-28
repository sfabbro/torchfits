"""What tests ask of the native library directly, below the Python layer.

The functions have the names and the arguments of the C++ extension that
torchfits 1.x had, so that the tests of that time still say the same.
"""

from __future__ import annotations

from typing import Any

from bolide import _native

# Some tests are for what bolide does since 28 December 2026. pixi.lock can name an
# older one, which has no copies for changes that have to be atomic.
IS_OLD = "atomic" not in (_native.append_rows.__text_signature__ or "")

FitsFile = _native.FitsFile
Table = _native.Table
delete_key = _native.delete_key
find_hdu = _native.find_hdu
read_colnames = _native.read_colnames
read_header_dict = _native.read_header_dict
read_header_string = _native.read_header_string
read_keys = _native.read_keys
read_nrows = _native.read_nrows
read_num_hdus = _native.read_num_hdus
write_datasum = _native.write_datasum
write_hdu_checksums = _native.write_checksums
write_hdu_header_cards = _native.write_cards
verify_hdu_checksums = _native.verify_checksums
drop_fits_table_columns = _native.drop_columns
rename_fits_table_columns = _native.rename_columns


def read_full(path: str, hdu: int) -> Any:
    return FitsFile(path).read_image(hdu)


def _in_rows(columns: dict[str, Any]) -> dict[str, Any]:
    """Arrays of variable length as a list with one for each row."""

    def rows(column: Any) -> Any:
        if not isinstance(column, tuple):
            return column
        values, starts = column
        return [values[a:b] for a, b in zip(starts, starts[1:])]

    return {name: rows(column) for name, column in columns.items()}


def read_fits_table_rows(
    path: str,
    hdu: int,
    columns: list[str] = [],
    start_row: int = 1,
    num_rows: int = -1,
    mmap: bool = False,
) -> dict[str, Any]:
    start = start_row - 1
    stop = None if num_rows < 0 else start + num_rows
    return _in_rows(Table(path, hdu).read(columns or None, start, stop))


def read_fits_table(
    path: str, hdu: int, columns: list[str] = [], mmap: bool = False
) -> dict[str, Any]:
    return _in_rows(Table(path, hdu).read(columns or None))


def read_fits_table_filtered(
    path: str, hdu: int, columns: list[str], tests: list[tuple[str, str, Any]]
) -> dict[str, Any]:
    parts = [("cmp", *test) for test in tests]
    where = parts[0] if len(parts) == 1 else ("and", *parts)
    return _in_rows(Table(path, hdu).read(columns or None, where=where))


def write_fits_file(
    path: str, hdus: list[Any], overwrite: bool = False, checksum: bool = False
) -> None:
    _native.write_file(path, hdus, replace=overwrite, checksum=checksum)


def write_compressed_images(path: str, hdus: list[Any], algorithm: str) -> None:
    _native.write_file(path, hdus, algorithm=algorithm)


def write_fits_table(
    path: str,
    data: dict[str, Any],
    header: dict[str, Any] | None = None,
    overwrite: bool = False,
    schema: dict[str, Any] | None = None,
    table_type: str = "binary",
    logical_nulls: dict[str, Any] | None = None,
) -> None:
    _native.write_table(
        path,
        data,
        header,
        schema=schema,
        ascii=table_type == "ascii",
        logical_nulls=logical_nulls,
        replace=overwrite,
    )


def append_fits_table_rows(path: str, hdu: int, rows: dict[str, Any]) -> None:
    _native.append_rows(path, hdu, rows)


def insert_fits_table_rows(
    path: str, hdu: int, rows: dict[str, Any], start_row: int
) -> None:
    _native.insert_rows(path, hdu, start_row - 1, rows)


def update_fits_table_rows(
    path: str, hdu: int, rows: dict[str, Any], start_row: int, num_rows: int
) -> None:
    _native.update_rows(path, hdu, start_row - 1, rows)


def delete_fits_table_rows(path: str, hdu: int, start_row: int, num_rows: int) -> None:
    _native.delete_rows(path, hdu, start_row - 1, num_rows)
