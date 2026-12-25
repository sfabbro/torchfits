"""FITS files that are compressed as a whole with bzip2 (``x.fits.bz2``)."""

from __future__ import annotations

import bz2
import shutil

import numpy as np
import pytest
import torch

import torchfits
from torchfits.hdu import HDUList, TableHDU, TensorHDU


@pytest.fixture(scope="module")
def bz2_mef(tmp_path_factory):
    """An image and a table in a plain file, and the same file through bzip2."""
    d = tmp_path_factory.mktemp("bz2")
    image = torch.from_numpy(np.arange(64, dtype=np.float32).reshape(8, 8))
    hdul = HDUList(
        [
            TensorHDU(image),
            TableHDU({"A": np.arange(100)}),
        ]
    )
    plain = str(d / "mef.fits")
    hdul.write(plain, overwrite=True)
    bz = str(d / "mef.fits.bz2")
    with open(bz, "wb") as fh:
        fh.write(bz2.compress(open(plain, "rb").read()))
    return plain, bz


def test_bz2_read_tensor_matches_plain(bz2_mef):
    plain, bz = bz2_mef
    torch.testing.assert_close(torchfits.read_tensor(bz), torchfits.read_tensor(plain))


def test_bz2_root_read_returns_columns(bz2_mef):
    _, bz = bz2_mef
    got = torchfits.read(bz, hdu=1)
    assert isinstance(got, dict)
    assert got["A"].tolist() == list(range(100))


def test_bz2_table_read_torch(bz2_mef):
    _, bz = bz2_mef
    cols = torchfits.table.read_torch(bz, hdu=1)
    assert cols["A"].tolist() == list(range(100))


def test_bz2_hdulist_and_header(bz2_mef):
    plain, bz = bz2_mef
    with torchfits.open(plain) as ref, torchfits.open(bz) as hdul:
        assert len(hdul) == len(ref)
    assert int(torchfits.read_header(bz, 0)["NAXIS"]) == 2


def test_bz2_subset_reader(bz2_mef):
    _, bz = bz2_mef
    with torchfits.open_subset_reader(bz, hdu=0) as reader:
        cut = reader.read_subset(0, 0, 4, 4)
    torch.testing.assert_close(cut, torchfits.read_tensor(bz)[:4, :4])


def test_bz2_scan_batches(bz2_mef):
    _, bz = bz2_mef
    import pyarrow as pa

    batches = list(torchfits.table.scan(bz))
    assert batches
    table = pa.Table.from_batches(batches)
    assert table["A"].to_pylist() == list(range(100))


def test_hdu_edits_keep_a_bz2_file_bzip2(bz2_mef, tmp_path):
    # An edit that rewrites the file read x.fits.bz2 through bzip2 but
    # published plain FITS under the .bz2 name; a gzip file stays gzip.
    plain, bz = bz2_mef
    path = tmp_path / "mef.fits.bz2"
    shutil.copyfile(bz, path)
    torchfits.table.insert_column(str(path), "B", np.arange(100, dtype=np.int16))
    assert path.read_bytes()[:3] == b"BZh"
    assert torchfits.read(str(path), hdu=1)["B"].tolist() == list(range(100))
    torchfits.delete_hdu(str(path), 1)
    assert path.read_bytes()[:3] == b"BZh"
    assert bz2.decompress(path.read_bytes())[:6] == b"SIMPLE"
    torch.testing.assert_close(
        torchfits.read_tensor(str(path)), torchfits.read_tensor(plain)
    )
    assert [p.name for p in tmp_path.iterdir()] == ["mef.fits.bz2"]


# ---------------------------------------------------------------------------
# Writing: refused, because the file would not be compressed
# ---------------------------------------------------------------------------


def test_write_rejects_bz2_output_name(tmp_path):
    with pytest.raises(ValueError, match="not supported"):
        torchfits.write(str(tmp_path / "x.fits.bz2"), torch.zeros(2, 2))


def test_table_write_rejects_bz2_output_name(tmp_path):
    with pytest.raises(ValueError, match="not supported"):
        torchfits.table.write(str(tmp_path / "y.fits.bz2"), {"A": [1, 2]})


@pytest.mark.parametrize(
    "open_writer",
    [
        lambda p: torchfits.write(p, torch.zeros(2, 2)),
        lambda p: torchfits.table.write(p, {"A": [1, 2]}),
        lambda p: torchfits.image.writer(p, (2, 2), torch.float32),
        lambda p: torchfits.table.writer(p),
    ],
)
def test_bz2_output_name_with_trailing_space_is_rejected(tmp_path, open_writer):
    # 'w.fits.bz2 ' published a plain FITS file under that name, while
    # 'w.fits.bz2' raises.
    path = str(tmp_path / "w.fits.bz2 ")
    with pytest.raises(ValueError, match="not supported"):
        open_writer(path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", ["c.fits.bz2", "c.fits.bz2 "])
@pytest.mark.parametrize(
    "open_writer",
    [
        lambda p: torchfits.table.write(p, {"A": [1, 2]}, compress=True),
        lambda p: torchfits.table.writer(p, compress="GZIP_2"),
    ],
)
def test_compressed_table_output_name_bz2_is_rejected(tmp_path, open_writer, name):
    # A tile-compressed table was published as plain FITS under a '.bz2'
    # name, which every other writer refuses.
    with pytest.raises(ValueError, match="not supported"):
        open_writer(str(tmp_path / name))
    assert list(tmp_path.iterdir()) == []
