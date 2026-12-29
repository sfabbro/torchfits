"""HDUs by their names, and what is in a file."""

import functools
import re
from pathlib import Path
from random import Random

import fitsio
import numpy as np
import pytest
from astropy.io import fits

import torchfits
from torchfits import _native
from torchfits._io_engine.which_hdu import as_hdu

open_image = functools.partial(torchfits.open_image, framework="numpy")
TABLE = np.zeros(3, dtype=[("a", "i4"), ("b", "f8")])


@pytest.fixture
def path(tmp_path):
    path = tmp_path / "image.fits"
    with fitsio.FITS(path, "rw") as file:
        file.write(np.full((10, 12), 1, "i2"), extname="SCI", extver=1)
        file.write(TABLE, extname="mask")
        file.write(np.full((10, 12), 3, "i4"), extname="Mask ", compress="GZIP_2")
        file.write(np.full((5, 10, 12), 4, "f4"), extname="SCI", extver=2)
        file.write(np.full((10, 12), 5, "i2"), header={"HDUNAME": "ERR", "BSCALE": 0.5}, compress="RICE_1")
        file.write(np.full(7, 32768 + 6, "u2"), extname="LINE", extver=3)
    return path


def test_an_hdu_has_a_name_and_a_version(path):
    for hdu, number in {
        "SCI": 0,
        "sci ": 0,
        ("Sci", np.int64(2)): 3,
        "MASK": 2,  # the table with this name is no image
        ("mask", 1): 2,  # which is the version of an HDU that does not say
        "err": 4,
        "LINE": 5,
        4: 4,
    }.items():
        for file in path, path.read_bytes(), path.open("rb"):
            image = open_image(file, hdu=hdu)
            assert image.hdu == number and image.read(raw=True).flat[0] == number + 1, hdu


def test_info_and_open_agree_about_names_and_versions(tmp_path):
    """Two quotes on a card are one in the name, and a version can have a decimal point."""
    cards = "BITPIX  = 8", "NAXIS   = 1", "NAXIS1  = 1", "PCOUNT  = 0", "GCOUNT  = 1"
    names = "O''Brien", "O", "it''s''", "''", "''''q''", "a'' / b"
    data, expected = b"", []
    for number, name in enumerate(names):
        first = "XTENSION= 'IMAGE   '" if number else "SIMPLE  = T"
        header = [first, *cards, f"EXTNAME = '{name}' / a name", f"EXTVER  = {number}.", "END"]
        data += "".join(card.ljust(80) for card in header).ljust(2880).encode() + bytes([number]).ljust(2880, b"\0")
        expected.append((name.replace("''", "'"), number))
    assert [(hdu.name, hdu.version) for hdu in torchfits.image.info(data)] == expected
    for number, (name, version) in enumerate(expected):
        assert open_image(data, hdu=name).read() == open_image(data, hdu=(name, version)).read() == number
    with pytest.raises(OSError, match='no image "it\'s"\\. The HDUs are 0 "O\'Brien" of version 0: .*, 3 "\'" of ver'):
        open_image(data, hdu="it's")


# What can be on the cards of a name and of a version, and what that means.
NAMES = {"'SCI'": "SCI", "'sci   ' / x": "sci", "SCI": "SCI", "' SCI'": " SCI", "'O''Brien'": "O'Brien", "O''B": "O''B"}
NAMES |= {"'ERR'": "ERR", "'ERR": "ERR", "''": "", "'  '": "", "": "", "'SCI*'": "SCI*", "'S&'": "S&"}
VERSIONS = {"1": 1, "2": 2, "2.": 2, "2.9": 2, "'2'": 2, "+2 / x": 2, "-3": -3, "1D1": 10, "T": 1, "F": 0, "junk": 1}
VERSIONS |= {"": 1, "''": 0, "'x'": 1, "(1,2)": 1, "99999999999999999999": 1}


def test_everybody_finds_the_same_hdu_by_its_name(tmp_path):
    """The first card counts if a keyword is there twice, as in old files of the CFHT. CFITSIO goes on behind the last
    card that it has read, so its answer for these is another one now and then."""
    path, random = tmp_path / "names.fits", Random(4)
    keywords = {"EXTNAME": NAMES, "extname": NAMES, "HDUNAME": NAMES, "EXTVER": VERSIONS, "extver": VERSIONS}
    image = "NAXIS   = 1", "NAXIS1  = 1", "PCOUNT  = 0", "GCOUNT  = 1"
    table = "NAXIS   = 2", "NAXIS1  = 1", "NAXIS2  = 1", "PCOUNT  = 0", "GCOUNT  = 1", "TFIELDS = 1", "TFORM1  = 'B'"
    for _ in range(150):
        data, hdus, is_twice = b"", [], False
        for number in range(4):
            is_table, says = number > 0 and random.random() < 0.3, {}
            cards = [f"XTENSION= '{'BINTABLE' if is_table else 'IMAGE'}'" if number else "SIMPLE  = T", "BITPIX  = 8"]
            cards += table if is_table else image
            for keyword in random.choices([*keywords], k=random.randint(0, 4)):
                value = random.choice([*keywords[keyword]])
                cards.append(random.choice([f"{keyword:8}= {value}", f"{keyword}= {value}"]))
                is_twice |= keyword.upper() in says
                says.setdefault(keyword.upper(), keywords[keyword][value])
            data += "".join(card.ljust(80) for card in [*cards, "END"]).ljust(2880).encode() + b"\1".ljust(2880, b"\0")
            names = [name for name in (says.get("EXTNAME"), says.get("HDUNAME")) if name]
            hdus.append((is_table, names, says.get("EXTVER", 1)))
        path.write_bytes(data)
        assert [(hdu.name, hdu.version) for hdu in torchfits.image.info(path)] == [
            (names[0] if names else None, version) for _, names, version in hdus
        ]
        with fitsio.FITS(path) as file:
            asked = [
                ("sci", None),
                ("SCI  ", 2),
                (" Sci", None),
                ("O'BRIEN", 1),
                ("o''b", None),
                ("ERR", 10),
                ("sci", 0),
            ]
            for wanted, version in asked:
                named = [wanted.rstrip().upper() in map(str.upper, names) for _, names, _ in hdus]
                found = [i for i, (_, _, own) in enumerate(hdus) if named[i] and version in (None, own)]
                hdu = as_hdu(wanted if version is None else (wanted, version))
                assert answer(open_image, path, hdu=hdu) == next((i for i in found if not hdus[i][0]), None)
                assert answer(_native.find_hdu, str(path), hdu) == next(iter(found), None)
                if not is_twice and version != 0:  # which is any version for CFITSIO
                    of_cfitsio = answer(file._FITS.movnam_hdu, -1, wanted, version or 0)
                    assert of_cfitsio == next((i + 1 for i in found), None)


def test_the_first_of_several_cards_counts(tmp_path):
    """That is so for whoever wants all values as well, and so everybody finds the same table by its name."""
    path = str(tmp_path / "twice.fits")
    cards = "SIMPLE  = T", "BITPIX  = 8", "NAXIS   = 0", "EXTNAME = 'ONE'", "EXTNAME = 'TWO'", "HISTORY a", "HISTORY b"
    Path(path).write_bytes("".join(card.ljust(80) for card in [*cards, "END"]).ljust(2880).encode())
    values = _native.FitsFile(path).header_values(0)
    assert (values["EXTNAME"], values["HISTORY"]) == ("ONE", "b")
    assert _native.read_keys(path, 0, ["EXTNAME", "HISTORY"]) == {"EXTNAME": "ONE", "HISTORY": "b"}
    assert (_native.find_hdu(path, "ONE"), answer(_native.find_hdu, path, "TWO")) == (0, None)


def answer(find, *args, **options):
    """The number of an HDU, or None if there is none with this name."""
    try:
        found = find(*args, **options)
    except (OSError, RuntimeError):
        return None
    return getattr(found, "hdu", found)


def test_a_name_without_an_image_is_an_error_that_lists_all(path):
    listed = (
        '. The HDUs are 0 "SCI" of version 1: an image of 10 x 12, 1 "mask": a table, 2 "Mask": an image of 10 x 12, '
        '3 "SCI" of version 2: an image of 5 x 10 x 12, 4 "ERR": an image of 10 x 12, '
        '5 "LINE" of version 3: an image of 7'
    )
    for hdu, text in {
        "DQ": f'there is no image "DQ"{listed}',
        ("SCI", 3): f'there is no image "SCI" of version 3{listed}',
        1: f"HDU 1 is not an image{listed}",
        6: f"the file ends after 6 HDUs, without HDU 6{listed}",
    }.items():
        with pytest.raises(OSError, match=re.escape(f"{path}: {text}") + "$"):
            open_image(path, hdu=hdu)
    with pytest.raises(ValueError, match="the name of an HDU cannot be empty"):
        open_image(path, hdu=" ")
    with pytest.raises(ValueError, match="give neither its number nor its header"):
        open_image(path, hdu="SCI", header=0)


def test_errors_list_only_the_first_of_many_hdus(tmp_path):
    header = b"".join(card.ljust(80) for card in (b"XTENSION= 'IMAGE   '", b"BITPIX  = 8", b"NAXIS   = 0", b"END"))
    first = header.replace(b"XTENSION= 'IMAGE   '", b"SIMPLE  = T         ")
    (tmp_path / "image.fits").write_bytes(first.ljust(2880) + header.ljust(2880) * 999)
    with pytest.raises(OSError, match="ends after 1000 HDUs, without an image. .* 19: no pixels, more$"):
        open_image(tmp_path / "image.fits")


def test_an_index_can_be_about_a_name(path, tmp_path):
    index = tmp_path / "index"
    open_image(path, hdu=4).save_index(index)
    for hdu in None, 4, "ERR", ("err", 1):
        assert open_image(path, hdu=hdu, index=index).hdu == 4
    for hdu, name in {"SCI": '"SCI"', ("ERR", 2): '"ERR" of version 2'}.items():
        with pytest.raises(OSError, match=f"the index is about HDU 4, which is not {name}$"):
            open_image(path, hdu=hdu, index=index)
    with pytest.raises(OSError, match="it is about HDU 4, and not HDU 2$"):
        open_image(path, hdu=2, index=index)


def test_a_name_counts_again_after_a_change(path, tmp_path):
    """Another program writes the file again, and the image with this name is elsewhere in the new one."""

    def content(pixels, more):
        path.unlink(missing_ok=True)
        with fitsio.FITS(path, "rw") as file:
            file.write(np.zeros((4, 5), "i2"), extname="REF")
            file.write(np.zeros((more, 5), "i2"), extname="OTHER")
            file.write(np.full((6, 7), pixels, "i2"), extname="SCI")
        return path.read_bytes()

    path = tmp_path / "changing.fits"
    old, new = content(1, 1), content(2, 9999)
    path.write_bytes(old)
    image = open_image(path, hdu="SCI")
    assert (image.read() == 1).all()
    path.write_bytes(new)
    assert (image.read() == 2).all()


def test_info_says_what_is_in_a_file(path):
    hdus = torchfits.image.info(path)
    assert [tuple(hdu) for hdu in hdus] == [
        (0, "SCI", 1, "image", (10, 12), "int16", None),
        (1, "mask", 1, "table", (3, 2), None, None),
        (2, "Mask", 1, "image", (10, 12), "int32", "GZIP_2"),
        (3, "SCI", 2, "image", (5, 10, 12), "float32", None),
        (4, "ERR", 1, "image", (10, 12), "float32", "RICE_1"),
        (5, "LINE", 3, "image", (7,), "uint16", None),
    ]
    assert hdus[4]._fields == ("number", "name", "version", "kind", "shape", "type", "compression")
    for hdu in hdus:
        if hdu.kind == "image":
            image = open_image(path, hdu=hdu.number)
            assert (hdu.shape, hdu.type, hdu.compression) == (image.shape, image.read().dtype.name, image.compression)
    assert [str(hdu).split() for hdu in hdus[1:4]] == [
        "1 mask table 3 rows, 2 columns".split(),
        "2 Mask image 10 x 12 int32 GZIP_2".split(),
        "3 SCI, 2 image 5 x 10 x 12 float32".split(),
    ]


def test_info_has_no_type_for_what_nobody_can_read(tmp_path):
    fitsio.write(tmp_path / "empty.fits", TABLE)
    assert tuple(torchfits.image.info(str(tmp_path / "empty.fits"))[0]) == (0, None, 1, "image", (), None, None)
    fitsio.write(tmp_path / "cut.fits", np.zeros((99, 99), "i2"), compress="RICE_1")
    content = (tmp_path / "cut.fits").read_bytes()
    (tmp_path / "cut.fits").write_bytes(content[: len(content) - 2880])
    assert tuple(torchfits.image.info(tmp_path / "cut.fits")[1]) == (1, None, 1, "image", (99, 99), None, "RICE_1")
    (tmp_path / "text.fits").write_text("no image")
    with pytest.raises(FileNotFoundError):
        torchfits.image.info(tmp_path / "nothing.fits")
    with pytest.raises(OSError, match="text.fits"):
        torchfits.image.info(tmp_path / "text.fits")
    with pytest.raises(
        TypeError, match="path should be the name of a file, a file that is open, or the bytes of one, and not 5"
    ):
        torchfits.image.info(5)


def test_info_shows_images_that_nobody_can_read(tmp_path):
    """The standard allows 999 axes, and no reader here has more than 9. The HDUs around such an image are fine."""
    many = fits.ImageHDU(np.ones((3, *[1] * 11, 2), "i2"), name="MANY")
    fits.HDUList([fits.PrimaryHDU(), many, fits.ImageHDU(np.ones((3, 4), "i2"))]).writeto(tmp_path / "axes.fits")
    assert [(hdu.shape, hdu.type) for hdu in torchfits.image.info(tmp_path / "axes.fits")] == [
        ((), None),
        ((3, *[1] * 11, 2), None),
        ((3, 4), "int16"),
    ]
    why = "NAXIS = 13, but an image can have 9 axes at most"
    with pytest.raises(OSError, match=why):
        open_image(tmp_path / "axes.fits", hdu="MANY")
    # It is not damaged.
    listed = f": an image that nobody can read ({why}), 2: an image of 3 x 4"
    with pytest.raises(OSError, match=re.escape(listed)):
        open_image(tmp_path / "axes.fits", hdu="SCI")


def test_info_counts_the_rows_that_a_compressed_table_stands_for(tmp_path):
    path = tmp_path / "table.fits"
    cards = {"ZTABLE": True, "ZTILELEN": 400, "ZNAXIS1": 12, "ZNAXIS2": 1000, "ZPCOUNT": 0, "EXTVER": "new"}
    cards |= {"ZFORM1": "1J", "ZCTYP1": "RICE_1", "ZFORM2": "1D", "ZCTYP2": "GZIP_2"}
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(TABLE, fits.Header(cards), name="CAT")]).writeto(path)
    assert tuple(torchfits.image.info(path)[1]) == (1, "CAT", 1, "table", (1000, 2), None, "GZIP_2, RICE_1")


def test_damage_makes_info_fail_with_the_name_of_the_file(tmp_path):
    fitsio.write(tmp_path / "image.fits", TABLE, extname="CAT")
    content = (tmp_path / "image.fits").read_bytes()
    for old, new in (
        (b"NAXIS   =", b"NIXAS   ="),
        (b"TFORM1  = 'J", b"TFORM1  = '?"),
        (b"NAXIS2  =     ", b"NAXIS2  =    -"),
    ):
        assert old in content[2880:]
        (tmp_path / "image.fits").write_bytes(content[:2880] + content[2880:].replace(old, new, 1))
        with pytest.raises(OSError, match="image.fits"):
            torchfits.image.info(tmp_path / "image.fits")


def test_info_shows_what_is_in_front_of_damage(path):
    """And it says what is wrong there. What follows is lost, because nobody knows where it begins."""
    content = path.read_bytes()
    header = content.index(b"XTENSION= 'BINTABLE'", content.index(b"XTENSION= 'BINTABLE'") + 1)
    lines = [str(hdu) for hdu in torchfits.image.info(content)[:2]]
    for old, new, why in (
        (b"PCOUNT  =", b"PCOUMT  =", "found keyword PCOUMT"),
        (b"ZCMPTYPE= 'GZIP_2", b"ZCMPTYPE= 'GZIP_7", "Unknown image compression type:; GZIP_7"),
        (b"TFIELDS =  ", b"TFIELDS = -", "found keyword TFIELDS with value -"),
    ):
        damaged = content[:header] + content[header:].replace(old, new, 1)
        path.write_bytes(damaged)
        with path.open("rb") as opened:
            for source, name in (path, f" of {path}"), (opened, f" of {path}"), (damaged, ""):
                with pytest.raises(OSError) as error:
                    torchfits.image.info(source)
                first, *others = str(error.value).splitlines()
                assert f"another HDU header at byte {header}{name} could not be parsed (" in first and why in first
                assert others == lines
