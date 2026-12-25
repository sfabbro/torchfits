"""``table.scan_torch`` of columns whose numbers are not what is stored."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import torchfits
import torchfits.table
from torchfits.table import scan_torch


@pytest.fixture()
def table_path(tmp_path: Path) -> str:
    path = str(tmp_path / "t.fits")
    torchfits.table.write(
        path,
        {"A": np.arange(10, dtype=np.int32), "B": np.linspace(0, 1, 10)},
        overwrite=True,
    )
    return path


def _rows(chunks) -> list[int]:  # type: ignore[no-untyped-def]
    return torch.cat([c["A"] for c in chunks]).tolist()


def test_identity_scaled_tnull_column(tmp_path: Path) -> None:
    # TSCAL = 1 / TZERO = 0 next to a TNULL makes the values floats, and NaN stands
    # for the missing ones.
    path = str(tmp_path / "s.fits")
    torchfits.table.write(
        path,
        {"S": np.arange(5, dtype=np.int32)},
        schema={"S": {"format": "J", "bscale": 1.0, "bzero": 0.0, "tnull": 2}},
    )
    expected = [0.0, 1.0, None, 3.0, 4.0]
    assert (
        torchfits.table.read(path, backend="torch").column("S").to_pylist() == expected
    )
    batches = list(torchfits.table.scan(path, backend="torch", batch_size=2))
    assert [v for b in batches for v in b.column("S").to_pylist()] == expected
    rows = [r["S"] for r in torchfits.open(path)[1].iter_rows()]
    assert torch.isnan(torch.cat(rows)).tolist() == [False, False, True, False, False]


@pytest.mark.parametrize(
    ("tform_dtype", "tzero", "expected"),
    [
        # TZERO 32768 is the uint16 convention only on TFORM I; on J it is
        # an ordinary scale. -32768 is no unsigned convention at all.
        (np.int32, 32768, [32768.0, 32769.0, 32767.0, 32868.0]),
        (np.int16, -32768, [-32768.0, -32767.0, -32769.0, -32668.0]),
    ],
)
def test_offset_of_another_tform_streams_scaled(
    tmp_path: Path, tform_dtype, tzero, expected
) -> None:
    path = str(tmp_path / "z.fits")
    torchfits.table.write(
        path, {"C": np.array([0, 1, -1, 100], dtype=tform_dtype)}, overwrite=True
    )
    torchfits.update_header(path, {"TSCAL1": 1.0, "TZERO1": tzero}, hdu=1)
    torchfits.clear_all_caches()
    chunks = scan_torch(path, batch_size=3)
    assert torch.cat([c["C"] for c in chunks]).tolist() == expected


def test_uint16_convention(tmp_path: Path) -> None:
    path = str(tmp_path / "u.fits")
    values = np.array([0, 1, 32768, 65535], dtype=np.uint16)
    torchfits.table.write(path, {"C": values}, overwrite=True)
    chunks = list(scan_torch(path, batch_size=3))
    assert chunks[0]["C"].dtype == torch.uint16
    assert torch.cat([c["C"] for c in chunks]).tolist() == values.tolist()


def test_file_url_streams_the_local_file(table_path: str) -> None:
    url = "file://" + table_path
    chunks = scan_torch(url, batch_size=4)
    assert _rows(chunks) == list(range(10))
    scanned = torchfits.table.scan(url, hdu=1, backend="torch")
    assert [v for b in scanned for v in b["A"].tolist()] == list(range(10))
    assert len(torchfits.HDUList.fromfile(url)) == 2
    assert len(torchfits.open(url)) == 2
