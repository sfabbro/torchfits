"""Errors that name the HDU, the file or the column that was the wrong one.

The first HDU of a ``.fits.fz`` file is empty: cutouts of it said that a
"SubsetReader requires at least 2D image HDU", and the image datasets returned
empty tensors.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits
from torchfits.data import FitsCutoutDataset, FitsImageDataset

CUTS = {
    "read_subset": lambda path, hdu: torchfits.read_subset(path, hdu, 0, 0, 8, 8),
    "open_subset_reader": torchfits.open_subset_reader,
    "FitsCutoutDataset": lambda path, hdu: FitsCutoutDataset([(path, hdu, 0, 0, 8)])[0],
    "FitsImageDataset": lambda path, hdu: FitsImageDataset([path], hdu=hdu)[0],
    "a batch": lambda path, hdu: FitsImageDataset([path], hdu=hdu).__getitems__([0]),
}


@pytest.fixture
def packed(tmp_path):
    path = str(tmp_path / "packed.fits.fz")
    torchfits.write(path, torch.arange(8000.0).reshape(80, 100), compress="GZIP_1")
    return path


@pytest.fixture
def catalog(tmp_path):
    path = str(tmp_path / "catalog.fits")
    torchfits.table.write(path, {"ID": np.arange(4)})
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


def test_a_column_that_cannot_be_written_is_named(tmp_path):
    dates = np.array(["2026-01-01", "2026-01-02"], dtype="datetime64[ns]")
    for write in (torchfits.write, torchfits.table.write):
        with pytest.raises(ValueError, match="cannot write column 'WHEN'"):
            write(str(tmp_path / "x.fits"), {"ID": np.arange(2), "WHEN": dates})
