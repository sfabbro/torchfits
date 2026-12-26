"""Changes that move many megabytes within a file, which several threads do."""

import numpy as np
import pytest
import torch

import torchfits

ROWS = 700_000  # of 20 bytes: enough for three threads


@pytest.fixture
def large(tmp_path):
    path = str(tmp_path / "large.fits")
    columns = {
        "N": np.arange(ROWS, dtype=np.int32),
        "X": np.random.default_rng(1).random(ROWS),
        "Y": np.random.default_rng(2).random((ROWS, 2)).astype(np.float32),
    }
    torchfits.table.write(path, columns, overwrite=True)
    image = torch.arange(3_000_000, dtype=torch.int32).reshape(1500, 2000)
    with torchfits.open(path) as file:
        hdus = list(file)
        new = torchfits.HDUList([*hdus, torchfits.TensorHDU(image)])
        copy = str(tmp_path / "both.fits")
        torchfits.write(copy, new, overwrite=True)
    return copy, columns, image


def check(path, columns, image):
    found = torchfits.table.read_torch(path, 1)
    for name, values in columns.items():
        np.testing.assert_array_equal(found[name].numpy(), values, err_msg=name)
    assert torch.equal(torchfits.read_tensor(path, 2), image)
    for hdu in (1, 2):
        assert torchfits.verify_checksums(path, hdu)["ok"]


@pytest.mark.parametrize("count", [1, 1000, 130_000])
def test_rows_and_what_is_behind_them(large, count):
    path, columns, image = large
    for hdu in (1, 2):
        torchfits.write_checksums(path, hdu)
    some = {name: values[7 : 7 + count] for name, values in columns.items()}
    torchfits.table.insert_rows(path, some, row=500, hdu=1)
    new = {
        name: np.concatenate([values[:500], some[name], values[500:]])
        for name, values in columns.items()
    }
    check(path, new, image)
    torchfits.table.delete_rows(path, slice(500, 500 + count), hdu=1)
    check(path, columns, image)


def test_a_longer_header(large):
    path, columns, image = large
    for hdu in (1, 2):
        torchfits.write_checksums(path, hdu)
    torchfits.update_header(path, {f"NEW{i}": i for i in range(100)}, hdu=1)
    check(path, columns, image)
    assert torchfits.read_keys(path, ["NEW99"], hdu=1)["NEW99"] == 99
