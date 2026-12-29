"""One rule in all functions for the HDU that a name, a number, or a path means."""

import importlib
import pathlib

import numpy as np
import pytest
import torch

import torchfits
from torchfits import table
from torchfits.data import FitsImageDataset, FitsTableDataset

fits = importlib.import_module("astropy.io.fits")


def rows(*values, name=None):
    column = fits.Column("a", "J", array=list(values))
    return fits.BinTableHDU.from_columns([column], name=name)


@pytest.fixture
def tables(tmp_path):
    path = str(tmp_path / "tables.fits")
    hdus = [rows(10 * i, name=f"T{i}") for i in (1, 2, 3)]
    fits.HDUList([fits.PrimaryHDU(), *hdus]).writeto(path)
    return path


@pytest.fixture
def image_and_table(tmp_path):
    """An image and a table with the same name."""
    path = str(tmp_path / "both.fits")
    image = fits.ImageHDU(np.ones((2, 2), "f4"), name="CAT")
    fits.HDUList([fits.PrimaryHDU(), image, rows(1, 2, name="CAT")]).writeto(path)
    return path


@pytest.fixture
def second(tmp_path):
    """An image with a name in the first HDU after an empty one."""
    path = str(tmp_path / "second.fits")
    image = fits.ImageHDU(np.arange(9, dtype="f4").reshape(3, 3), name="SCI")
    fits.HDUList([fits.PrimaryHDU(), image]).writeto(path)
    return path


def values(path):
    return [fits.getdata(path, i)["a"].tolist() for i in range(1, 4)]


def in_an_array(name):
    return np.array([name])[0]


@pytest.mark.parametrize("kind", [str, pathlib.Path, in_an_array])
def test_names_with_an_extension_of_any_type(tables, kind):
    """The rows of T3 went away with a name out of an array of NumPy."""
    name = kind(tables + "[T2]")
    assert table.read(name)["a"].to_pylist() == [20]
    assert table.read_torch(name)["a"].tolist() == [20]
    assert [batch["a"].to_pylist() for batch in table.scan(name)] == [[20]]
    assert torchfits.read(name)["a"].tolist() == [20]
    assert torchfits.read_nrows(name) == 1
    assert len(FitsTableDataset(name)) == 1
    table.append_rows(name, {"a": [21, 22]})
    table.insert_rows(name, {"a": [19]}, row=0)
    table.update_rows(name, {"a": [23]}, slice(3, 4))
    table.delete_rows(name, 0)
    table.append_rows(name, {"a": [24]}, atomic=True)
    torchfits.update_header(name, {"KEY": 1})
    assert values(tables) == [[10], [20, 21, 23, 24], [30]]
    assert fits.getheader(tables, "T2")["KEY"] == 1
    with pytest.raises(ValueError, match="T2"):
        torchfits.open(name)
    with pytest.raises(ValueError, match="hdu=3 is another one"):
        table.append_rows(name, {"a": [25]}, hdu=3)


def test_version_zero(tmp_path):
    path = str(tmp_path / "versions.fits")
    image = np.zeros((2, 2), "i2")
    cards = [{"EXTNAME": "SCI", "EXTVER": version} for version in (5, 0, 1)]
    hdus = [fits.ImageHDU(image + c["EXTVER"], fits.Header(c)) for c in cards]
    fits.HDUList([fits.PrimaryHDU(), *hdus]).writeto(path)
    for version in (5, 0, 1):
        assert torchfits.read(path, ("SCI", version))[0, 0] == version
        assert torchfits.read_header(path, ("SCI", version))["EXTVER"] == version
        with torchfits.open(path) as hdul:
            assert hdul["SCI", version].header["EXTVER"] == version
    assert torchfits.read(path, "SCI")[0, 0] == 5
    with pytest.raises(torchfits.HDUNotFoundError):
        torchfits.read(path, ("SCI", 2))


def test_a_table_with_the_name_of_an_image(image_and_table):
    path = image_and_table
    assert table.read(path, "CAT").num_rows == 2
    assert torchfits.read_nrows(path, "CAT") == torchfits.read_nrows(path, None) == 2
    assert table.read_torch(path, "CAT")["a"].tolist() == [1, 2]
    assert sum(batch.num_rows for batch in table.scan(path, "CAT")) == 2
    table.append_rows(path + "[CAT]", {"a": [3]})
    table.append_rows(path + "[CAT]", {"a": [4]}, hdu=2)
    table.append_rows(path, {"a": [5]}, hdu="CAT")
    assert fits.getdata(path, 2)["a"].tolist() == [1, 2, 3, 4, 5]
    # The image is the first of this name for everything else.
    assert torchfits.read(path, "CAT").shape == (2, 2)


def test_the_first_hdu_has_the_name_primary(second, tmp_path):
    path = str(tmp_path / "first.fits")
    fits.PrimaryHDU(np.full((2, 2), 7, "f4")).writeto(path)
    for name in ("PRIMARY", "primary", ("PRIMARY", 1)):
        assert torchfits.read(path, name)[0, 0] == 7
        with torchfits.open(path) as hdul:
            assert hdul[name].data[0:1, 0:1] == 7
            assert name in hdul
        with torchfits.open_image(path, name) as image:
            assert image.shape == (2, 2)
    with torchfits.open(path) as hdul:
        assert ("PRIMARY", 2) not in hdul
    # Another HDU can take the name.
    fits.append(path, np.zeros((3, 3), "f4"), fits.Header({"EXTNAME": "PRIMARY"}))
    with torchfits.open(path) as hdul:
        assert hdul["PRIMARY"].header["NAXIS1"] == 3
    assert torchfits.read(path, "PRIMARY").shape == (3, 3)


@pytest.mark.parametrize("hdu", [None, "auto", "AUTO", 1, "SCI", ("SCI", 1)])
def test_every_reader_of_images_takes_every_kind_of_hdu(second, hdu):
    part = [[0.0, 1.0], [3.0, 4.0]]
    assert torchfits.read(second, hdu).shape == (3, 3)
    assert torchfits.read_tensor(second, hdu).shape == (3, 3)
    assert torchfits.read_subset(second, hdu, 0, 0, 2, 2).tolist() == part
    with torchfits.open_subset_reader(second, hdu) as reader:
        assert reader(0, 0, 2, 2).tolist() == part
    cutouts = torchfits.read_cutouts(second, hdu, [(0, 0)], (2, 2))
    assert cutouts[0].tolist() == part
    assert FitsImageDataset([second], hdu=hdu)[0][0].shape == (1, 3, 3)
    with torchfits.open_image(second, hdu) as image:
        assert image.shape == (3, 3)
    assert torchfits.read_header(second, hdu)["EXTNAME"] == "SCI"


def test_paths_to_open_image(second):
    for name in (second + "[SCI]", second + "[1]", second):
        for kind in (str, pathlib.Path, in_an_array):
            with torchfits.open_image(kind(name)) as image:
                assert image.shape == (3, 3)


READERS = [
    torchfits.read,
    torchfits.read_header,
    torchfits.read_tensor,
    torchfits.open_image,
    lambda path, hdu: torchfits.read_subset(path, hdu, 0, 0, 2, 2),
    lambda path, hdu: torchfits.open_subset_reader(path, hdu)(0, 0, 2, 2),
]


@pytest.mark.parametrize("reader", READERS)
def test_an_hdu_that_is_not_there(second, reader):
    for hdu in (7, "NO", ("SCI", 3)):
        with pytest.raises(torchfits.HDUNotFoundError):
            reader(second, hdu)
        with pytest.raises(IndexError if hdu == 7 else KeyError):
            reader(second, hdu)


@pytest.mark.parametrize("reader", READERS)
def test_numbers_of_other_libraries(second, reader):
    for hdu in (np.int64(1), np.uint8(1), torch.tensor(1)):
        reader(second, hdu)
    for hdu in (np.bool_(True), 1.0, np.float64(1)):
        with pytest.raises((TypeError, ValueError), match="hdu"):
            reader(second, hdu)


def test_a_file_without_a_table(second):
    for hdu in (1, "SCI"):
        with pytest.raises(torchfits.HDUTypeError):
            table.read(second, hdu)
        with pytest.raises(torchfits.HDUTypeError):
            torchfits.read_nrows(second, hdu)
    with pytest.raises(torchfits.HDUTypeError):
        torchfits.read_nrows(second, None)
    with pytest.raises(ValueError, match="section|extension|\\[SCI\\]"):
        torchfits.image.info(second + "[SCI]")


@pytest.mark.parametrize("hdu", [None, "auto"])
def test_readers_find_the_hdu_by_themselves(image_and_table, hdu):
    with torchfits.open_table_reader(image_and_table, hdu) as reader:
        assert reader.hdu == 2
    assert torchfits.verify_checksums(image_and_table, hdu)["ok"]


def test_the_place_of_a_new_hdu_can_be_a_number_of_numpy(image_and_table):
    with fits.open(image_and_table) as hdus:
        before = len(hdus)
    torchfits.insert_hdu(image_and_table, torch.ones(2, 2), np.int64(1))
    with fits.open(image_and_table) as hdus:
        assert len(hdus) == before + 1
        assert hdus[1].data.tolist() == [[1.0, 1.0], [1.0, 1.0]]
