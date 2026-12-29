"""Files that end too early keep telling so, whatever happens to them."""

import gzip
import importlib
import os

import numpy as np
import pytest
import torch

import torchfits
from torchfits import table

fits = importlib.import_module("astropy.io.fits")

# Which says that nobody could check what is left of a cut .gz file.
pytestmark = pytest.mark.filterwarnings("ignore:.*the end of this packed file")

PIXELS = np.arange(1, 2001, dtype="i4")  # the last 640 bytes of its records are fill


@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "cut.fits")


def write_and_cut(path, cut):
    column = fits.Column("a", "J", array=np.arange(700))
    rows = fits.BinTableHDU.from_columns([column], name="T")
    fits.HDUList([fits.PrimaryHDU(), rows, fits.ImageHDU(PIXELS, name="END")]).writeto(
        path, overwrite=True
    )
    os.truncate(path, os.path.getsize(path) - cut)


MANY_CARDS = {f"KEY{i}": i for i in range(80)}
MANY_ROWS = {"a": np.arange(2000)}
IMAGE = torch.zeros(3, 3)
SHIFTS = {
    "header": lambda path, atomic: torchfits.update_header(
        path, MANY_CARDS, atomic=atomic
    ),
    "header of the table": lambda path, atomic: torchfits.update_header(
        path, MANY_CARDS, hdu=1, atomic=atomic
    ),
    "append": lambda path, atomic: table.append_rows(path, MANY_ROWS, atomic=atomic),
    "insert": lambda path, atomic: table.insert_rows(
        path, MANY_ROWS, row=3, atomic=atomic
    ),
    "delete": lambda path, atomic: table.delete_rows(
        path, slice(0, 690), atomic=atomic
    ),
    "column": lambda path, atomic: table.insert_column(path, "b", np.arange(700)),
    "delete an HDU": lambda path, atomic: torchfits.delete_hdu(path, 1),
    "replace an HDU": lambda path, atomic: torchfits.replace_hdu(path, 1, IMAGE),
    "header of the cut HDU": lambda path, atomic: torchfits.update_header(
        path, MANY_CARDS, hdu="END", atomic=atomic
    ),
}


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("change", SHIFTS)
def test_a_cut_file_is_not_filled_with_zeros(path, change, atomic):
    """What is behind a change moves by whole records, and the last one was not whole:
    the end of it became zeros, which passed for pixels."""
    for cut in (1000, 2879, 8640):
        write_and_cut(path, cut)
        size = os.path.getsize(path)
        try:
            SHIFTS[change](path, atomic)
        except torchfits.TruncatedFITSError:
            assert os.path.getsize(path) == size
        with pytest.raises(torchfits.TruncatedFITSError, match="cut.fits"):
            torchfits.read(path, "END")


@pytest.mark.parametrize("change", SHIFTS)
def test_a_file_without_its_last_fill_bytes_stays_readable(path, change):
    for cut in (1, 639, 640):
        write_and_cut(path, cut)
        SHIFTS[change](path, False)
        assert np.array_equal(torchfits.read(path, "END").numpy(), PIXELS)


def packed(path, hdus, keep):
    """A cut ``.gz`` file of these HDUs, of which so many bytes in a hundred are left."""
    fits.HDUList(hdus).writeto(path, overwrite=True)
    with open(path, "rb") as file:
        data = gzip.compress(file.read())
    with open(path + ".gz", "wb") as file:
        file.write(data[: len(data) * keep // 100])
    return path + ".gz"


def noise(name):
    pixels = np.random.default_rng(0).integers(0, 30000, (300, 300))
    return fits.ImageHDU(pixels.astype("i2"), name=name)


TABLE_READERS = {
    "table.read": lambda path: table.read(path),
    "read": lambda path: torchfits.read(path),
    "read_torch": lambda path: table.read_torch(path),
    "scan": lambda path: list(table.scan(path)),
    "open": lambda path: torchfits.open(path)[1].data["a"],
}


@pytest.mark.parametrize("reader", TABLE_READERS)
@pytest.mark.parametrize("is_packed", [True, False])
def test_a_table_that_ends_too_early(path, reader, is_packed):
    values = np.random.default_rng(0).integers(0, 2**31, 9999)
    rows = fits.BinTableHDU.from_columns([fits.Column("a", "J", array=values)])
    name = packed(path, [fits.PrimaryHDU(), rows], 50)
    if not is_packed:
        name = path
        os.truncate(path, os.path.getsize(path) // 2)
    with pytest.raises(torchfits.TruncatedFITSError) as caught:
        TABLE_READERS[reader](name)
    assert name in str(caught.value)


@pytest.mark.parametrize("is_packed", [True, False])
def test_an_image_that_ends_too_early(path, is_packed):
    name = packed(path, [fits.PrimaryHDU(), noise("A"), noise("B")], 85)
    if not is_packed:
        name = path
        os.truncate(path, os.path.getsize(path) * 85 // 100)
    assert np.array_equal(torchfits.read(name, 1).numpy(), noise("A").data)
    for read in (
        torchfits.read,
        torchfits.read_tensor,
        lambda path, hdu: torchfits.read_batch([path], hdu),
        lambda path, hdu: torchfits.read_batch([path, path], hdu),
        lambda path, hdu: torchfits.read_hdus(path, [1, hdu]),
        lambda path, hdu: torchfits.read_subset(path, hdu, 0, 0, 99, 99),
        lambda path, hdu: torchfits.open_image(path, hdu)[:],
    ):
        with pytest.raises(torchfits.TruncatedFITSError) as caught:
            read(name, 2)
        assert name in str(caught.value)


@pytest.mark.parametrize("keep", [40, 70])
def test_hdus_of_a_cut_gz_stay_as_they_are(path, keep):
    """The file was written anew, as a sound one with the HDUs before the cut."""
    name = packed(path, [fits.PrimaryHDU(), noise("A"), noise("B")], keep)
    with open(name, "rb") as file:
        before = file.read()
    for change in (
        lambda: torchfits.insert_hdu(name, IMAGE, 1),
        lambda: torchfits.insert_hdu(name, IMAGE),
        lambda: torchfits.replace_hdu(name, 1, IMAGE),
        lambda: torchfits.delete_hdu(name, 1),
    ):
        with pytest.raises(torchfits.TruncatedFITSError) as caught:
            change()
        assert name in str(caught.value)
    with open(name, "rb") as file:
        assert file.read() == before


@pytest.mark.parametrize("change", ["delete", "replace"])
def test_the_hdu_that_is_cut_can_go(path, change):
    """What is left is a whole file."""
    write_and_cut(path, 3000)
    if change == "delete":
        torchfits.delete_hdu(path, 2)
    else:
        torchfits.replace_hdu(path, 2, IMAGE)
    assert os.path.getsize(path) % 2880 == 0
    with fits.open(path) as hdus:
        assert len(hdus) == (2 if change == "delete" else 3)
        assert hdus[1].data["a"].tolist() == list(range(700))
        if change == "replace":
            assert hdus[2].data.tolist() == IMAGE.tolist()
