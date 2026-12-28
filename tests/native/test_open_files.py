"""What a file has: an open file, the functions that take its name, and Astropy say the same about each HDU."""

import gzip
import time

import numpy as np
import pytest
from astropy.io import fits

from torchfits import _native

TABLE = "read_table_info"


class Card(tuple):
    """A keyword, its value and its comment."""


class OtherCard(tuple):
    """The card of another library in the same process."""


class Header(dict):
    """The values of all keywords, with the cards as `_cards`."""


@pytest.fixture(params=["plain", "gzip"])
def path(request, tmp_path):
    """A file with an HDU of each kind."""
    first = fits.PrimaryHDU()
    first.header["LONG"] = ("it's " * 40 + "x", "goes on in more cards")
    first.header["HIERARCH A long name"] = 5
    first.header["YES"], first.header["REAL"], first.header["BOTH"] = True, -1.5e-7, 1 + 2j
    first.header["HISTORY"] = "one"
    first.header["HISTORY"] = "two"
    pixels = np.arange(24, dtype="i2").reshape(2, 3, 4)
    shifted = fits.ImageHDU(pixels.astype("u2"), name="Shifted")
    columns = [
        fits.Column("a", "J", array=np.arange(5)),
        fits.Column("B b", "3E", array=np.ones((5, 3))),
        fits.Column("c", "4A", array=["x"] * 5),
    ]
    hdus = [
        first,
        fits.ImageHDU(name="EMPTY"),
        shifted,
        fits.BinTableHDU.from_columns(columns, name="ROWS"),
        fits.TableHDU.from_columns([fits.Column("d", "I6", array=np.arange(3))], name="TEXT"),
        fits.CompImageHDU(pixels[0].astype("f4"), name="PACKED", compression_type="GZIP_1", quantize_level=0),
    ]
    path = tmp_path / "a.fits"
    fits.HDUList(hdus).writeto(path)
    if request.param == "gzip":
        path = tmp_path / "a.fits.gz"
        path.write_bytes(gzip.compress((tmp_path / "a.fits").read_bytes()))
    return str(path)


def test_an_open_file_says_what_astropy_says(path):
    file = _native.FitsFile(path)
    assert file.name == path and file.is_packed() == path.endswith(".gz")
    assert repr(file) == f'<FitsFile "{path}", open>'
    kinds = {fits.BinTableHDU: "BINARY_TABLE", fits.TableHDU: "ASCII_TABLE"}
    with fits.open(path) as expected:
        assert file.num_hdus() == _native.read_num_hdus(path) == len(expected)
        assert file.first_with_data() == _native.first_with_data(path) == 2
        for number, hdu in enumerate(expected):
            assert file.hdu_type(number) == _native.read_hdu_type(path, number) == kinds.get(type(hdu), "IMAGE")
            assert file.is_compressed_image(number) == isinstance(hdu, fits.CompImageHDU)
            if number:
                name = hdu.name
                assert file.find(name.lower()) == _native.find_hdu(path, name) == number
                assert _native.read_hdu_type(path, name) == file.hdu_type(number)
            if type(hdu) in kinds:
                about = {"nrows": hdu.header["NAXIS2"], "colnames": hdu.columns.names, "tforms": hdu.columns.formats}
                assert file.table_info(number) == _native.read_table_info(path, number) == about
                assert file.nrows(number) == _native.read_nrows(path, number) == about["nrows"]
                assert file.colnames(number) == _native.read_colnames(path, number) == about["colnames"]
                assert file.table(number).columns == about["colnames"]
                continue
            shape = () if hdu.data is None else hdu.shape
            bitpix = hdu.header["BITPIX"]
            assert file.shape(number) == list(shape)
            assert file.bitpix(number) == bitpix
            assert file.image_info(number) == (bitpix, len(shape), shape[::-1])
            assert _native.read_shape(path, number) == (bitpix, shape)
            zero = hdu.header.get("BZERO", 0.0)
            assert file.scale_info(number) == (zero != 0, True, 1.0, zero)
            if shape:
                assert np.array_equal(file.read_image(number), hdu.data)
    table = file.table(3)
    file.close()
    assert file.closed and repr(file) == f'<FitsFile "{path}", closed>'
    assert table.read()["a"].tolist() == [0, 1, 2, 3, 4]
    for ask in (file.num_hdus, file.is_packed, lambda: file.read_image(2), lambda: file.header_text(0)):
        with pytest.raises((RuntimeError, ValueError), match="closed"):
            ask()


def test_headers_say_what_astropy_says(path):
    with _native.FitsFile(path) as file, fits.open(path, disable_image_compression=True) as expected:
        headers = _native.read_headers(path, Header, Card)
        assert [codec for *_, codec in headers] == [None] * 5 + ["GZIP_1"]
        assert [kind for kind, *_ in headers] == [file.hdu_type(number) for number in range(len(expected))]
        for number, hdu in enumerate(expected):
            text = file.header_text(number)
            assert text == _native.read_header_string(path, number)
            assert (text, file.version()) == _native.read_header_and_version(path, number)
            assert len(text) % 80 == 0 and fits.Header.fromstring(text) == hdu.header
            made = _native.read_header(path, number, Header, Card, stored=True)
            shown = _native.read_header(path, number, Header, Card)
            assert type(shown) is Header and shown == headers[number][1] == file.header(number, Header, Card)
            assert (shown == made) == (number < 5)
            assert {type(card) for card in made._cards} == {Card}
            assert [card[0] for card in made._cards if card[0]] == list(hdu.header)
            wanted = {key: hdu.header[key] for key in hdu.header if key != "HISTORY"}
            assert {key: made[key] for key in wanted} == wanted
            if number == 5:
                assert shown["NAXIS1"] == 4 and wanted["ZNAXIS1"] == 4
                assert not any(key.startswith(("Z", "T")) for key in shown)
                wanted = shown
            assert file.keywords(number, list(wanted)) == _native.read_keys(path, number, list(wanted)) == wanted
            texts = file.header_values(number)
            assert texts == {key: value for key, value, _ in _native.read_header_dict(path, number)}
            assert texts["NAXIS"] == str(hdu.header["NAXIS"])
            # Whoever gets a header can change it, and nobody else sees that.
            shown["NAXIS"] = "changed"
            assert _native.read_header(path, number, Header, Card)["NAXIS"] == hdu.header["NAXIS"] == 2 or number < 5
        assert _native.read_header(path, 0, Header, Card)["HISTORY"] == "two"


def test_everybody_gets_cards_of_his_own_class(tmp_path):
    """The cards of a file are kept, and two libraries in one process want them as objects of their own."""
    path = str(tmp_path / "a.fits")
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.zeros((2, 3)))]).writeto(path)
    time.sleep(3.1)  # nothing is kept about a file that has just changed
    for kind in (Card, OtherCard, Card):
        assert {type(card) for card in _native.read_header(path, 0, Header, kind)._cards} == {kind}
        assert {type(card) for _, header, _ in _native.read_headers(path, Header, kind) for card in header._cards} == {
            kind
        }
        _, headers = _native.read_images_and_headers(path, [1, 1], Header, kind)
        assert {type(card) for header in headers for card in header._cards} == {kind}


def test_many_images_of_a_file(path):
    with fits.open(path) as file:
        expected = [file[2].data, file[5].data]
        for hdus in ([2, 5], ["Shifted", "PACKED"], ["PACKED", 2]):
            order = expected if hdus[0] != "PACKED" else expected[::-1]
            images, headers = _native.read_images_and_headers(path, hdus, Header, Card)
            for image, again, right in zip(images, _native.read_hdus(path, hdus), order, strict=True):
                assert np.array_equal(image, right) and np.array_equal(again, right)
            assert [header.get("EXTNAME") for header in headers] == [file[hdu].name for hdu in hdus]
        (raw,), _ = _native.read_images_and_headers(path, [2], Header, Card, raw=True)
        assert np.array_equal(raw, (expected[0].astype("i4") - 32768).astype("i2"))
    for wrong, why in ((3, "HDU 3"), ("NONE", "HDU 'NONE'"), (9, "HDU 9")):
        for work in (
            lambda hdus: _native.read_hdus(path, hdus),
            lambda hdus: _native.read_images_and_headers(path, hdus, Header, Card),
        ):
            with pytest.raises((RuntimeError, ValueError), match=why):
                work([2, wrong])


def test_questions_that_an_hdu_has_no_answer_to(path):
    file = _native.FitsFile(path)
    cases = [
        (lambda: file.shape(3), "Could not read image dimensions"),
        (lambda: file.bitpix(4), "Could not read image type"),
        (lambda: file.image_info(3), "Could not read image parameters"),
        (lambda: file.scale_info(3), "Could not read image parameters"),
        (lambda: file.nrows(2), r"read_nrows \(HDU must be a table\)"),
        (lambda: file.colnames(0), r"read_colnames \(HDU must be a table\)"),
        (lambda: file.table_info(1), r"read_nrows \(HDU must be a table\)"),
        (lambda: file.table(2), "table"),
        (lambda: file.find("NONE"), "NONE"),
        (lambda: file.hdu_type(6), "Could not move to HDU"),
        (lambda: file.keywords(0, ["YES", "NO"]), "read_keys: keyword not found: NO"),
        (lambda: file.keywords(0, ["Y*"]), "read_keys: keyword names cannot contain"),
        (lambda: _native.read_header(path, 0, Header, dict), "a card has to be a tuple"),
        (lambda: _native.read_header(path, 0, Card, Card), "a header has to be a dict"),
    ]
    for ask, why in cases:
        with pytest.raises((RuntimeError, ValueError), match=why):
            ask()
    assert _native.read_keys(path, 0, ["NO", "yes", " REAL ", "HIERARCH A long name", "A LONG NAME"], True) == {
        "yes": True,
        " REAL ": -1.5e-7,
        "HIERARCH A long name": 5,
        "A LONG NAME": 5,
    }


def test_images_that_are_none(tmp_path):
    """Random groups, and more axes than anybody can use."""
    path = str(tmp_path / "a.fits")

    def write(*cards):
        text = "".join(f"{key:8}= {value:>20}".ljust(80) for key, value in cards) + "END"
        (tmp_path / "a.fits").write_bytes(text.ljust(2880).encode())

    axes = [(f"NAXIS{n}", 1) for n in range(1, 11)]
    write(("SIMPLE", "T"), ("BITPIX", 8), ("NAXIS", 10), *axes)
    assert _native.read_hdu_type(path, 0) == "IMAGE"
    for ask in (
        _native.FitsFile(path).shape,
        _native.FitsFile(path).image_info,
        lambda hdu: _native.read_shape(path, hdu),
    ):
        with pytest.raises(RuntimeError, match="at most 9 axes; got NAXIS=10"):
            ask(0)
    write(("SIMPLE", "T"), ("BITPIX", 8), ("NAXIS", 2), ("NAXIS1", 0), ("NAXIS2", 5), ("GROUPS", "T"))
    assert _native.read_hdu_type(path, 0) == "RANDOM_GROUPS"
    for ask in (_native.FitsFile(path).image_info, lambda hdu: _native.read_shape(path, hdu)):
        with pytest.raises(RuntimeError, match="Random Groups"):
            ask(0)


def test_values_of_cards():
    """The text behind the `=` in two parts, and what the first one stands for."""
    cases = {
        "5": (5, ""),
        " -7.5E3 / speed": (-7500.0, "speed"),
        "T": (True, ""),
        "'it''s / no comment' / but this is": ("it's / no comment", "but this is"),
        "'more&' / x": ("more&", "x"),
        "(1.0, -2.0)": (1 - 2j, ""),
        "123456789012345678901234567890": (123456789012345678901234567890, ""),
        "": (None, ""),
    }
    for text, (value, comment) in cases.items():
        found, rest = _native.split_value(text)
        assert rest == comment, text
        made, goes_on = _native.type_value(found, "KEY")
        assert goes_on == ("&" in text)
        assert (type(made), made) == (type(value), value) or goes_on, text


def test_places_that_a_file_does_not_have(path):
    """The name of a file can say which HDU and which pixels somebody wants. The error for what is not there names it,
    as does the one for the corners of cutouts that are none."""
    table = "a section selects pixels of an image, and this HDU is a table"
    cases = {
        "[SHIFTED][1:2,1:2,1:1]": None,
        "[ROWS][1:2,1:2]": table,
        "[3][1:2,1:2]": table,
        "[9]": "extension number 9 doesn't exist or couldn't be opened",
        "[NONE]": "extension with EXTNAME = NONE,;  doesn't exist",
        "[SHIFTED,3]": "extension with EXTNAME = SHIFTED,; * and with EXTVERS = 3,;  doesn't exist",
        "[SHIFTED][1:5,1:2,1:1]": "image section exceeds dimensions of input image:; 1:5,1:2,1:1",
    }
    for place, why in cases.items():
        for ask in (lambda name: _native.read_shape(name, 0)[1], lambda name: tuple(_native.FitsFile(name).shape(0))):
            if why is None:
                assert ask(path + place) == (1, 2, 2)
                continue
            with pytest.raises((RuntimeError, ValueError), match=why):
                ask(path + place)

    corners = [
        (np.zeros((2, 3), "i8"), r"corners have the shape \[2, 3\], and not \(n, 2\)"),
        (np.zeros(4, "i8"), r"corners have the shape \[4\], and not \(n, 2\)"),
        (np.zeros((2, 2)), "these numbers are float64, and not int64"),
        ([(0, 1), (1, 2, 3)], "list is no tensor"),
        ([(1, 1), (0, 3)], "cutout 1 with 1 x 1 pixels at x = 0, y = 3 reaches outside of the image with 4 x 3 pixels"),
    ]
    for wrong, why in corners:
        with pytest.raises((RuntimeError, TypeError, ValueError), match=why):
            _native.read_cutouts(path, 5, wrong, 1, 1)
        with pytest.raises((RuntimeError, TypeError, ValueError), match=why):
            _native.ImageReader(path, 5).read_cutouts(wrong, 1, 1)
