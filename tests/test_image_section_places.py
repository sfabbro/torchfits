"""Every pixel of a cutout is where it was in the whole image, and has its value."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits
from torchfits.cli.main import main

SKY = {
    "CTYPE1": "RA---TAN",
    "CTYPE2": "DEC--TAN",
    "CRVAL1": 150.0,
    "CRVAL2": 2.0,
    "CRPIX1": 20.5,
    "CRPIX2": 11.25,
}
SIZES = {"CDELT1": -0.01, "CDELT2": 0.012}
TURNED = {"PC1_1": 0.8, "PC1_2": -0.6, "PC2_1": 0.6, "PC2_2": 0.8}
SIP = {"A_ORDER": 2, "B_ORDER": 2, "A_2_0": 1e-4, "A_1_1": 2e-4, "B_0_2": 3e-4}
WORLDS = {
    "a turned matrix": SKY | SIZES | TURNED,
    "a matrix with sizes": SKY | {"CD1_1": -0.008, "CD1_2": 0.006, "CD2_2": 0.008},
    "SIP": SKY
    | SIZES
    | TURNED
    | SIP
    | {"CTYPE1": "RA---TAN-SIP", "CTYPE2": "DEC--TAN-SIP"},
    "no reference pixel": {"CTYPE1": "WAVE", "CUNIT1": "m", "CDELT1": 2.0},
    "no sizes": {"CTYPE1": "LINEAR", "CRPIX1": 3.0, "CTYPE2": "LINEAR"},
    "a second version": SKY
    | SIZES
    | {f"{key}B": value for key, value in (SKY | TURNED).items()}
    | {"CDELT1B": 0.5},
}


@pytest.mark.parametrize(
    "part",
    ["[3:20,5:25]", "[20:3:3,5:25:2]", "[-*,*]", "[5:9:2,9:3]", "--box=7,3,30,20"],
)
@pytest.mark.parametrize("name", WORLDS)
def test_places(tmp_path, name, part):
    fits = pytest.importorskip("astropy.io.fits")
    wcs = pytest.importorskip("astropy.wcs")
    path, out = str(tmp_path / "image.fits"), str(tmp_path / "out.fits")
    pixels = np.arange(1200, dtype=np.float32).reshape(30, 40)
    whole = fits.PrimaryHDU(pixels, fits.Header(WORLDS[name]))
    whole.writeto(path)
    command = [path + part, out] if part[0] == "[" else [path, out, part]
    assert main(["cutout", *command]) == 0
    values, header = fits.getdata(out), fits.getheader(out)
    rows, columns = np.mgrid[: values.shape[0], : values.shape[1]].reshape(2, -1)
    # The pixels tell where they come from.
    old_rows, old_columns = np.divmod(values[rows, columns], 40)
    for version in " B" if "CTYPE1B" in header else " ":
        before = wcs.WCS(whole.header, key=version)
        after = wcs.WCS(header, key=version)
        np.testing.assert_allclose(
            after.all_pix2world(columns, rows, 0),
            before.all_pix2world(old_columns, old_rows, 0),
            rtol=0,
            atol=1e-9,
        )


def test_values(tmp_path):
    """Infinite pixels became missing, and very small ones 0."""
    path, out = str(tmp_path / "image.fits"), str(tmp_path / "out.fits")
    special = [np.inf, -np.inf, 1e-40, -9.11912e-36, np.nan, 1.5]
    pixels = np.array([special] * 2, np.float32)
    torchfits.write_tensor(path, torch.from_numpy(pixels))
    for part in ([path + "[1:6,1:1]", out], [path, out, "--box", "0,0,6,1"]):
        assert main(["cutout", *part]) == 0
        found = np.asarray(torchfits.read_tensor(out))
        np.testing.assert_array_equal(found, pixels[:1])
    np.testing.assert_array_equal(torchfits.read_tensor(path + "[*,*]"), pixels)


@pytest.mark.parametrize("section", ["[0:3,1:2]", "[1:2,2:0]", "[0:0,1:1]"])
def test_there_is_no_pixel_0(tmp_path, capsys, section):
    """It meant the last one, so that `0:3` was most of the image upside down."""
    path, out = str(tmp_path / "image.fits"), tmp_path / "out.fits"
    torchfits.write_tensor(path, torch.ones(4, 5))
    assert main(["cutout", path + section, str(out)]) == 3
    assert "The first pixel of an image section is 1, not 0" in capsys.readouterr().err
    assert not out.exists()


def test_keywords_that_the_standard_does_not_allow(tmp_path):
    """Old files have names such as IPPS-B/P, and no section of them could be read."""
    path, out = str(tmp_path / "old.fits"), str(tmp_path / "out.fits")
    pixels = torch.arange(200, dtype=torch.int16).reshape(10, 20)
    torchfits.write(path, pixels, header={"AAAAAAAA": 1.5, "OBJECT": "M 31"})
    with open(path, "rb") as file:
        data = file.read().replace(b"AAAAAAAA", b"IPPS-B/P")
    with open(path, "wb") as file:
        file.write(data)
    part = path + "[2:4,3:5]"
    assert torch.equal(torchfits.read(part), pixels[2:5, 1:4])
    header = torchfits.read_header(part)
    assert (header["IPPS-B/P"], header["OBJECT"]) == (1.5, "M 31")
    assert main(["cutout", part, out]) == 0
    assert torch.equal(torchfits.read(out), pixels[2:5, 1:4])
    assert torchfits.read_header(out)["IPPS-B/P"] == 1.5
