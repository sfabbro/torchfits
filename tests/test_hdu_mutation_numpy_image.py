"""``insert_hdu`` and ``replace_hdu`` take a NumPy image, as ``write()`` and
``TensorHDU`` do: 1.4.0 refused it ("Unsupported HDU data type")."""

from __future__ import annotations

import numpy as np
import pytest

import torchfits

fits = pytest.importorskip("astropy.io.fits")


@pytest.mark.parametrize(
    "dtype", ["float32", ">f8", "int16", "uint16", "int8", "uint64"]
)
@pytest.mark.parametrize("op", ["insert", "replace"])
def test_a_numpy_image_is_written_as_write_writes_it(tmp_path, dtype, op):
    image = (np.arange(12) * 3).astype(dtype).reshape(3, 4)
    path = str(tmp_path / "m.fits")
    alone = str(tmp_path / "w.fits")
    torchfits.write(alone, image, overwrite=True)
    torchfits.write(path, np.zeros(2, np.float32), overwrite=True)
    if op == "insert":
        torchfits.insert_hdu(path, image, index=1)
    else:
        torchfits.insert_hdu(path, {"x": np.arange(3)})
        torchfits.replace_hdu(path, 1, image)
    with fits.open(path) as got, fits.open(alone) as want:
        assert len(got) == 2
        for key in ("BITPIX", "NAXIS1", "NAXIS2", "BZERO", "BSCALE"):
            assert got[1].header.get(key) == want[0].header.get(key), key
        assert got[1].data.tolist() == image.tolist()


def test_a_numpy_image_is_tile_compressed_on_request(tmp_path):
    image = np.arange(64, dtype=np.int16).reshape(8, 8)
    path = str(tmp_path / "c.fits")
    torchfits.write(path, np.zeros(2, np.float32), overwrite=True)
    torchfits.insert_hdu(path, image, index=1, compress=True)
    with fits.open(path) as hdul:
        assert isinstance(hdul[1], fits.CompImageHDU)
        assert hdul[1].data.tolist() == image.tolist()


def test_a_structured_array_is_a_table(tmp_path):
    path = str(tmp_path / "s.fits")
    torchfits.write(path, np.zeros(2, np.float32), overwrite=True)
    records = np.array([(1, 0.5), (2, 1.5)], dtype=[("a", "i4"), ("b", "f8")])
    torchfits.insert_hdu(path, records, index=1)
    with fits.open(path) as got:
        assert [column.format for column in got[1].columns] == ["J", "D"]
        assert [tuple(row) for row in got[1].data] == records.tolist()
