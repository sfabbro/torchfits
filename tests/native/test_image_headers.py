"""`Image.header`, against the header that Astropy returns for the same image."""

import functools
import gzip
import warnings

import fitsio
import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

import torchfits
from test_codecs import write_table

open_image = functools.partial(torchfits.open_image, framework="numpy")
LONG = "a text that needs more than one card, " * 4 + "and it's here"
CARDS = [
    ("OBJECT", "M 31's core", "a quote"),
    ("CTYPE1", "RA---TAN"),
    ("CTYPE2", "DEC--TAN"),
    ("CRVAL1", 10.684708, "[deg]"),
    ("CRVAL2", 41.26875),
    ("CRPIX1", 16.5),
    ("CRPIX2", -3.0),
    ("CD1_1", -2.5e-05),
    ("CD2_2", 2.5e-05),
    ("LONG", LONG),
    ("HIERARCH ESO TEL NAME", "UT4"),
    ("TELESCOP", "a word that begins with a T"),
    ("ZEROPT", 25.5, "and one with a Z"),
    ("TUNIT", "K", "of no column, because it has no number"),
    ("TNULL0", 5),
]


def seen(header):
    """All that a header says, whatever the order of its cards is."""
    lists = [[str(value) for value in header.get(name, [])] for name in ("COMMENT", "HISTORY")]
    names = [name for name in header if name not in ("COMMENT", "HISTORY", "")]
    assert len(names) == len({*names})
    return lists, {name: (header[name], header.comments[name]) for name in names}


def with_cards(header):
    for name, value, *comment in CARDS:
        header[name] = (value, *comment)
    for text in "first", "second", "", "third":
        header.add_comment(text)
        header.add_history(f"{text} step")
    return header


@pytest.mark.parametrize("codec", [None, "RICE_1", "GZIP_1", "HCOMPRESS_1"])
@pytest.mark.parametrize("dtype", ["i2", "u2", "f4"])
def test_a_header_is_the_one_that_astropy_returns(codec, dtype, tmp_path):
    path, pixels = tmp_path / "image.fits", np.random.default_rng(1).normal(100, 9, (2, 40, 50)).astype(dtype)
    cube, flat = (with_cards(fits.Header()) for _ in range(2))
    new = functools.partial(fits.CompImageHDU, compression_type=codec) if codec else fits.ImageHDU
    hdus = [fits.PrimaryHDU(pixels, flat), new(pixels[0], cube, name="SCI"), new(pixels[1], cube)]
    fits.HDUList(hdus).writeto(path, checksum=True)
    if codec:  # CFITSIO writes other cards for the image that a table holds
        fitsio.write(path, pixels[1], header=dict(CARDS[i][:2] for i in range(9)), compress=codec)
    for number in range(4 if codec else 3):
        header, expected = open_image(path, hdu=number).header, fits.getheader(path, number)
        assert len(header) % 80 == 0 and header.endswith("END" + " " * 77) and header.isascii()
        (lists, found), (expected_lists, expected) = seen(fits.Header.fromstring(header)), seen(expected)
        assert lists == expected_lists
        for name in "BSCALE", "BZERO":  # Astropy forgets a BZERO of 0, and what the comments of both say
            assert found.pop(name, (0,))[0] == expected.pop(name, (0,))[0]
        assert found == expected
        assert header.startswith("SIMPLE  =" if number == 0 else "XTENSION= 'IMAGE   '")


def test_a_header_knows_the_place_on_the_sky(tmp_path):
    path = tmp_path / "image.fits"
    image = fits.CompImageHDU(np.zeros((40, 50), "i2"), with_cards(fits.Header()))
    image.writeto(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found, expected = WCS(open_image(path).header), WCS(fits.getheader(path, 1))
    assert found.pixel_shape == (50, 40) and found.wcs.compare(expected.wcs)
    assert found.pixel_to_world(3, 5).separation(expected.pixel_to_world(3, 5)).arcsec < 1e-9


@pytest.mark.filterwarnings("ignore:Setting default value")  # Astropy says that it takes the lowest one
def test_blank_has_its_name_again(tmp_path):
    path, pixels = tmp_path / "image.fits", np.arange(400, dtype="i4").reshape(20, 20)
    for blank in ("BLANK", 7), ("ZBLANK", 7):
        fitsio.write(path, pixels, header=dict([blank]), compress="RICE_1", clobber=True)
        header = fits.Header.fromstring(open_image(path).header)
        assert (header["BLANK"], "ZBLANK" in header) == (7, False)
    # If each tile has a number of its own, the header gets the one that Astropy takes.
    tiles = [np.frombuffer(gzip.compress(row.astype(">i4").tobytes()), "u1") for row in pixels]
    columns = {"COMPRESSED_DATA": ("PB()", tiles), "ZBLANK": ("J", np.arange(20))}
    cards = {"ZCMPTYPE": "GZIP_1", "ZBITPIX": 32, "ZNAXIS1": 20, "ZNAXIS2": 20}
    write_table(tmp_path / "column.fits", 1, columns, cards)
    header = fits.Header.fromstring(open_image(tmp_path / "column.fits").header)
    assert header["BLANK"] == fits.getheader(tmp_path / "column.fits", 1)["BLANK"] == -(1 << 31)
    # A primary HDU that was compressed becomes one again.
    with fits.open(path, "update", disable_image_compression=True) as file:
        file[1].header["ZSIMPLE"] = (True, "it was the first")
    header = open_image(path).header
    assert header.startswith("SIMPLE  =                    T / it was the first") and "PCOUNT" not in header


def test_the_header_is_the_one_in_the_file_now(tmp_path):
    path = tmp_path / "image.fits"
    fitsio.write(path, np.zeros((40, 50), "i2"), header={"OBJECT": "before"})
    image, packed = open_image(path), open_image(gzip.compress(path.read_bytes()))
    texts = [image.header]
    with fitsio.FITS(path, "rw") as file:
        file[0].write_key("OBJECT", "after")
    texts += [image.header, packed.header]
    assert [fits.Header.fromstring(text)["OBJECT"] for text in texts] == ["before", "after", "before"]
    image.close()
    with pytest.raises(ValueError, match="^the image is closed$"):
        image.header  # noqa: B018


def test_nothing_but_ascii_leaves_a_header(tmp_path):
    path = tmp_path / "image.fits"
    fitsio.write(path, np.zeros((4, 5), "i2"), header={"OBSERVER": "Jose Nunez"})
    path.write_bytes(path.read_bytes().replace(b"Jose Nunez", "José\0Nuñez".encode("latin1")))
    assert "OBSERVER= 'Jos??Nu?ez'" in open_image(path).header
