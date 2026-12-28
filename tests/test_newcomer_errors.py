"""What somebody gets who takes the wrong HDU, file, filter or column for the first time."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits
from torchfits.cli.main import main
from torchfits.data import FitsCutoutDataset, FitsImageDataset, FitsTableDataset

IMAGE = torch.arange(100 * 80, dtype=torch.float32).reshape(80, 100)

CUTS = {
    "read_subset": lambda path, hdu: torchfits.read_subset(path, hdu, 0, 0, 8, 8),
    "read_cutouts": lambda path, hdu: torchfits.read_cutouts(path, hdu, [(0, 0)], 8),
    "open_subset_reader": torchfits.open_subset_reader,
    "FitsCutoutDataset": lambda path, hdu: FitsCutoutDataset([(path, hdu, 0, 0, 8)])[0],
    "FitsImageDataset": lambda path, hdu: FitsImageDataset([path], hdu=hdu)[0],
}


@pytest.fixture
def packed(tmp_path):
    path = str(tmp_path / "packed.fits.fz")
    torchfits.write(path, IMAGE, compress="GZIP_1")
    return path


@pytest.fixture
def catalog(tmp_path):
    path = str(tmp_path / "catalog.fits")
    names = ["PSF", "REX", "PSF", "DEV"]
    torchfits.table.write(path, {"ID": np.arange(4), "TYPE": names})
    return path


@pytest.mark.parametrize("call", CUTS.values(), ids=CUTS)
def test_the_empty_first_hdu_of_a_compressed_file(packed, call):
    with pytest.raises(torchfits.HDUTypeError, match="is empty.*pass hdu=1"):
        call(packed, 0)


@pytest.mark.parametrize("call", CUTS.values(), ids=CUTS)
def test_a_table_where_an_image_was_expected(catalog, call):
    with pytest.raises(torchfits.HDUTypeError, match="is a binary table, not an image"):
        call(catalog, 1)


def test_read_tensor_of_a_table(catalog):
    with pytest.raises(torchfits.HDUTypeError, match="is a binary table, not an image"):
        torchfits.read_tensor(catalog, 1)


def test_a_cutout_of_a_vector(tmp_path):
    path = str(tmp_path / "vector.fits")
    torchfits.write(path, torch.arange(7.0))
    with pytest.raises(torchfits.HDUTypeError, match="is an array with one axis"):
        torchfits.read_subset(path, 0, 0, 0, 2, 2)


def test_a_directory(tmp_path):
    with pytest.raises(torchfits.FITSFormatError, match="is a directory"):
        torchfits.read(str(tmp_path))


def test_damaged_pixels_name_the_file(packed):
    header = torchfits.read_header(packed, 1, decompress=False)
    with open(packed, "r+b") as file:
        file.seek(-2880, 2)
        assert header["PCOUNT"] > 2880
        file.write(b"\xa5" * 2000)
    with pytest.raises(RuntimeError, match=r"HDU 1 in .*packed\.fits\.fz: .*tile"):
        torchfits.read_cutouts(packed, 1, [(0, y) for y in range(70)], 8)


def test_cutout_command_takes_the_first_image(packed, tmp_path):
    out = str(tmp_path / "stamp.fits")
    assert main(["cutout", packed, out, "--box", "10,20,30,36"]) == 0
    assert torch.equal(torchfits.read(out), IMAGE[20:36, 10:30])


def test_cutout_command_without_an_image(catalog, tmp_path, capsys):
    out = str(tmp_path / "stamp.fits")
    assert main(["cutout", catalog, out, "--box", "0,0,2,2"]) == 3
    assert "is a binary table, not an image" in capsys.readouterr().err
    assert main(["cutout", str(tmp_path / "no.fits"), out, "--box", "0,0,2,2"]) == 3
    assert "FITS file not found" in capsys.readouterr().err


def test_where_takes_the_equals_sign_of_sql(catalog):
    table = torchfits.table
    for where in ("TYPE = 'PSF'", "TYPE='PSF'", "TYPE == 'PSF' AND ID <= 2"):
        assert table.read(catalog, where=where)["ID"].to_pylist() == [0, 2]
    assert table.read(catalog, where="TYPE = 'a=b'").num_rows == 0
    assert table.read_torch(catalog, where="ID = 3")["ID"].tolist() == [3]
    assert len(FitsTableDataset(catalog, where="NOT TYPE = 'PSF'")) == 2


def test_a_column_that_cannot_be_written_is_named(tmp_path):
    dates = np.array(["2026-01-01", "2026-01-02"], dtype="datetime64[ns]")
    for write in (torchfits.write, torchfits.table.write):
        with pytest.raises(ValueError, match="cannot write column 'WHEN'"):
            write(str(tmp_path / "x.fits"), {"ID": np.arange(2), "WHEN": dates})
