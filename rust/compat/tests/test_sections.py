"""Sections of images in names, which become files in memory."""

import random
import struct
from ctypes import c_int, c_ubyte
from math import prod

import numpy as np
import pytest
from both import READONLY, READWRITE, Both, Out, Text
from test_compressed import CODECS, HCOMPRESS, PLIO, RICE, ask, create, picture, write
from test_files import ascii_table, image, look, table
from test_names import contents, open_ours

COORDINATES = [
    ("CRPIX1", 2.5, "a pixel"),
    ("CRPIX2", "1.5E2"),
    ("CRPIX3", "'none'"),
    ("CRPIX4", -1),
    ("CDELT1", 0.1),
    ("CDELT2", -3),
    ("CD1_1", 0.123456789012345678),
    ("CD2_1", "1D-5"),
    ("CD1_2", 7),
    ("CD9_2", 1e300),
    ("CRPIX1A", 100),
    ("CD1_1A", 3),
    ("CDELT1A", ""),
    ("CRPIX2Z", 0),
    ("CDELT2Z", 5),
    ("CRPIX1", 9, "a second one"),
    # Where one is not there, this library adds it. See `test_places_in_the_world`.
    *((name, 1.5) for name in ("CRPIX3A", "CRPIX4A", "CRPIX2A", "CRPIX1Z", "CRPIX3Z", "CRPIX4Z")),
    *((name, 2) for name in ("CDELT1Z", "CDELT3Z", "CDELT4Z")),
]
OTHERS = [
    ("PCOUNT", 0),
    ("EXTEND", "F"),
    ("BSCALE", 2),
    ("BZERO", 5),
    ("BLANK", 7),
    "COMMENT   FITS (Flexible Image Transport System) format is defined in 'Astronomy",
    "COMMENT   and Astrophysics', volume 376, page 359; bibcode: 2001A&A...376..359H",
    "COMMENT   FITS (Flexible",
    "HISTORY a line",
    "",
    "NAXIS5X = 3",
    "NAXISX  = 3",
    "TTYPE1  = 'a'",
    "TTYPEX  = 'a'",
    "ZIMAGE  = T",
    "ZNAXIS1 = 1",
    "ZVAL1   = 1",
    "ZVALUE  = 1",
    "THEAP   = 5",
    "EXTNAME = 'COMPRESSED_IMAGE'",
    "EXTNAME = 'SCI     '",
    "CHECKSUM= 'abcd'",
    "HIERARCH a longer name = 5 / comment",
    "LONG    = 'a text that goes on&'",
    "CONTINUE  'here' / comment",
    "lower   = 5",
]


def numbers(kind, count):
    """Real numbers, among them zeros and missing ones. For others that are special, see `SPECIAL`."""
    special = [0.0, float("nan"), 1e-30]
    return struct.pack(f">{count}{kind}", *(special[i % len(special)] if i % 4 else i * 1.5 for i in range(count)))


FILE = (
    image(12, 9, cards=COORDINATES + OTHERS)
    + image(5, 4, 3, bitpix=-32, primary=False, cards=OTHERS[1:], data=numbers("f", 60))
    + table(cards=["EXTNAME = 'TABLE'"])
    + image(5, 3, 4, 2, bitpix=-64, primary=False, cards=COORDINATES, data=numbers("d", 120))
    + ascii_table()
    + image(30, bitpix=8, primary=False, cards=[("K", i) for i in range(40)] + [""] * 80)
    + image(7, 2, bitpix=32, primary=False, cards=["BLANK   = 5"])
    + image(7, 2, bitpix=64, primary=False)
    + image(primary=False)
    + image(1, 1, 1, 1, 1, primary=False)
    + image(4, 0, primary=False)
)
SECTIONS = """*,*|2:5,3:4|*|-*|-*,*|*,-*|5:2,4:3|1:5:2,1:3:2|5:1:2,3:1:2|2:5|:2,:2|:2|*:3,-*:2|1:1,1:1|
    2 : 5|2: 5|2:5 ,1:2| 2:5, 1:2 |2:5,|2:5,,1:1|2:5,1:2,1:3,1:2|1:3,1:2,-*,2:1|1:3,1:2,1:3:2,-*|
    *,*,*,*,*|1:99|99:1|1:5,1:99|1:5:0|1:5:-1|-1:5|1:-5|--1:5|1:|1:2:|1:2:3:4|1:2:*|1:*|5*|5|5,5|1-3:5|
    1:99999999999999999999|1:5:99|*5|-|-,5|*,1:2:2,2:1|1:9223372036854775807|*:+2,*|
    1.5:3|1.9:3.9|1:5.|1:+5|+2:5|1:5:1.5""".replace("\n    ", "").split("|")


class Copies(Both):
    def messages(self, i):
        """All but one that comes from closing the original after an error."""
        return [text for text in super().messages(i) if b"(ffuptf)" not in text]


def compare_all(both):
    """Compare the HDU, and then the whole file, which is in memory."""
    both.ffflnm(Text(1025))
    look(both)
    [count] = both.ffthdu(Out(c_int))
    for number in range(1, count + 2):
        both.ffmahd(number, Out(c_int))
        look(both, cards=False)
    size = both.members()["logfilesize"]
    both.ffmbyt(0, 0)
    both.ffgbyt(size, Out(c_ubyte, size))


@pytest.mark.parametrize("mode", [READONLY, READWRITE])
@pytest.mark.parametrize(
    "section", SECTIONS + ["1:" + "0" * 68 + "1", "1:" + "0" * 70 + "1"], ids=lambda section: section[:30]
)
def test_sections(tmp_path, section, mode):
    both = Copies(tmp_path, FILE)
    both.close()
    for extension in ["", "[1]", "[3]", "[5]", "[6]", "[7#]", "[1#]", "[SCI]", "[8]", "[9]", "[10]"]:
        both.start("ffopentest", f"{{}}{extension}[{section}]", mode)
        if both.status == 0:
            compare_all(both)
        both.close()


GROUPS = image(0, 3, cards=[("GROUPS", "T"), ("PCOUNT", 2), ("GCOUNT", 2)], data=bytes(20))
SMALL = image(6, 5, bitpix=-32, primary=False, data=numbers("f", 30))
FIRST = {
    "nothing": image(),
    "no pixels": image(0, 5),
    "none on the second axis": image(5, 0),
    "groups": GROUPS,
    "empty extensions": image() + image(primary=False) + image(0, primary=False) + SMALL,
    "an empty one before": image() + image(primary=False) + SMALL + image(9, 9, primary=False),
    "parameters": image(4, 3, cards=[("PCOUNT", 5)], data=bytes(range(100))),
    "a table": image() + table() + SMALL,
    "time intervals": image() + table(cards=["EXTNAME = 'STDGTI'"]) + SMALL,
    "small letters": image()
    + table(cards=["EXTNAME = 'my gti'"])
    + ascii_table(cards=["EXTNAME = 'ObsTable2'"])
    + SMALL,
    "only tables": image() + table(cards=["EXTNAME = 'GTI'"]),
}


@pytest.mark.parametrize("which", FIRST)
def test_the_first_image_with_pixels(tmp_path, which):
    """Without an HDU in the name, a section belongs to the first one that has something in it."""
    both = Copies(tmp_path, FIRST[which])
    both.close()
    for name in ["{}[2:3,1:2]", "{}[0][2:3,1:2]", "{}[1:2]", "{}[*,*]"]:
        if which == "a table" and "[0]" not in name:
            assert open_ours(name.replace("{}", str(both.paths[1])))[0] == 233
            continue
        both.start("ffopentest", name, READONLY)
        if both.status == 0:
            compare_all(both)
        both.close()


CUT = [
    image(12, 90, cards=COORDINATES),
    image(5, 4, 3, bitpix=-32, primary=False, data=numbers("f", 60)),
    table(300, heap=3000),
    image(50, 60, bitpix=32, primary=False),
    table(),
]


@pytest.mark.parametrize("seed", range(60))
def test_cut_files(tmp_path, seed):
    """What is missing is an error when it is a part of the section, and otherwise it does not matter."""
    chance = random.Random(seed)
    # Not within the first cards of a header, where CFITSIO takes numbers that it has read before.
    last = chance.randrange(len(CUT))
    size = sum(map(len, CUT[:last])) + chance.randrange(640, len(CUT[last]))
    both = Copies(tmp_path, b"".join(CUT)[: max(size, 2880)])
    both.compares_messages = False
    both.close()
    for extension in ["", "[1]", "[3]"]:
        ends = [chance.choices(range(1, limit), k=2) for limit in (6, 5, 4)]
        section = ",".join(f"{first}:{last}" for first, last in ends)
        both.start("ffopentest", f"{{}}{extension}[{section}]", READONLY)
        if both.status == 0:
            compare_all(both)
        both.close()


NAMES = ["CRPIX1", "CRPIX2", "CRPIX3", "CRPIX4", "CDELT1", "CDELT3", "CD1_1", "CD2_1", "CD1_2", "CD3_3"]


@pytest.mark.parametrize("bitpix", [8, 16, 32, 64, -32, -64])
def test_random_sections(tmp_path, bitpix):
    chance = random.Random(bitpix)
    for number in range(40):
        axes = [chance.randint(1, 9) for _ in range(chance.randint(1, 4))]
        axes[0] = chance.choice([axes[0], 1000])
        letters = ("", chance.choice("ABZ"))
        cards = [(f"{name}{letter}", chance.uniform(-9, 99)) for name in NAMES for letter in letters]
        data = numbers({-32: "f", -64: "d"}[bitpix], prod(axes)) if bitpix < 0 else None
        both = Copies(tmp_path / str(number), image(*axes, bitpix=bitpix, cards=cards, data=data) + table())
        both.close()
        ranges = [f"{chance.randint(1, axis)}:{chance.randint(1, axis)}:{chance.randint(1, 3)}" for axis in axes]
        both.start("ffopentest", f"{{}}[{','.join(ranges)}]", READONLY)
        assert both.status == 0
        compare_all(both)
        both.close()


@pytest.mark.parametrize("bitpix", [8, -64])
def test_long_rows(tmp_path, bitpix):
    """These are read in pieces."""
    length = 2_300_000 * 8 // abs(bitpix)
    both = Copies(tmp_path, image(length, 3, bitpix=bitpix, data=numbers("d", length * 3) if bitpix < 0 else None))
    both.close()
    for section in ["*,2:3", "-*", "2:280000:7,3:1", "280000:2:3,2:2", "1:280001:140000"]:
        both.start("ffopentest", f"{{}}[{section}]", READONLY)
        assert both.status == 0
        compare_all(both)
        both.close()


TILES = [((9, 41), (1, 41)), ((23, 50), (7, 16)), ((60,), (25,)), ((3, 17, 20), (1, 17, 20))]
"""Shapes of images, and those of their tiles."""


def compressed(folder, codec, kind):
    """A file of CFITSIO with a compressed image of every shape that the codec takes."""
    chance = np.random.default_rng(codec)
    both = Both(folder)
    both.create()
    for shape, tile in TILES[: 2 if codec == HCOMPRESS else None]:
        ask(both, codec, (shape if codec == HCOMPRESS else tile)[::-1])
        pixels = picture(kind, shape, codec, chance)
        if kind[0] == "f":
            pixels.flat[[3, 55]] = np.nan
            pixels.flat[7] = 0
        assert create(both, pixels) == 0
        for name in ("CRPIX1", "CRPIX2", "CRPIX3", "CRPIX2A", "CDELT1", "CD1_1"):
            both.ffpkyd(name.encode(), 2.5, 3, b"of the world")
        assert write(both, pixels) == 0
    both.ffclos()
    both.handles = [None, None]
    return both.paths[0].read_bytes()


@pytest.mark.parametrize("kind", ["u1", "i2", "u2", "i4", "f4", "f8"])
@pytest.mark.parametrize("codec", CODECS)
def test_compressed_images(tmp_path, codec, kind):
    if kind[0] == "f" and codec == PLIO:
        pytest.skip("PLIO_1 has no negative numbers")
    both = Copies(tmp_path, compressed(tmp_path / "source", codec, kind))
    both.close()
    sections = "*|2:9,3:7|-*,4:4|40:3,*|2:19:3,8:2|*:2,1:9:3,2:3|13:5:2,9:2:4,3:1:2|7:7,2:2".split("|")
    for number in range(1, 3 if codec == HCOMPRESS else 5):
        for section in sections:
            both.start("ffopentest", f"{{}}[{number}][{section}]", READONLY)
            if both.status == 0:
                compare_all(both)
            both.close()


def test_steps_back_in_a_compressed_image(tmp_path):
    """They begin with the first pixel that the section names, as in every other image, and as CRPIX1 says. CFITSIO
    begins with the last one from which such steps lead to the other end."""
    both = Both(tmp_path)
    both.create()
    pixels = picture("i2", (23, 50), RICE, np.random.default_rng(1))
    for codec in (RICE, 0):
        ask(both, codec)
        assert create(both, pixels) == 0
        both.ffpkyd(b"CRPIX1", 2.5, 3, b"of the world")
        assert write(both, pixels) == 0
    both.close()
    for section in ["13:4:2,*", "50:2:9,3:1:2"]:
        compressed, plain = (contents(f"{both.paths[1]}[{number}#][{section}]") for number in (1, 2))
        assert compressed == plain


@pytest.mark.parametrize("section", ["0:3,1:2", "3:0", "0:0", "1:3,0:0", "1:" + "0" * 69])
def test_there_is_no_pixel_0(tmp_path, section):
    """CFITSIO takes it for the last one, so that `0:3` is most of the image upside down."""
    path = tmp_path / "file.fits"
    path.write_bytes(image(5, 4))
    status, messages = open_ours(f"{path}[{section}]")
    assert status == 125
    assert b"The first pixel of an image section is 1, not 0" in messages


SPECIAL = [
    0.0,
    -0.0,
    float("inf"),
    -float("inf"),
    1e-40,
    -1e-310,
    1.5,
    -9.11912e-36,
    -9.1191291391491e-36,
    float("nan"),
]


@pytest.mark.parametrize("kind", ["f", "d"])
def test_pixels_stay_as_they_are(tmp_path, kind):
    """CFITSIO makes missing ones of infinite ones and of the last two numbers, and zeros of very small ones."""
    path = tmp_path / "file.fits"
    pixels = np.array(SPECIAL, f">{kind}")
    path.write_bytes(image(5, 2, bitpix=-8 * pixels.itemsize, data=pixels.tobytes()))
    for section, wanted in [("*,*", pixels), ("*,2:2", pixels[5:]), ("5:1:2,*", pixels.reshape(2, 5)[:, ::-2])]:
        found = np.frombuffer(contents(f"{path}[{section}]"), pixels.dtype, wanted.size, 2880)
        missing = np.isnan(wanted.ravel())
        assert found[~missing].tobytes() == wanted.ravel()[~missing].tobytes()
        assert np.isnan(found[missing]).all()


PLACE = dict(CRVAL1=150.0, CRVAL2=2.0)
SKY = dict(PLACE, CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRPIX1=20.5, CRPIX2=11.25)
SIZES = dict(CDELT1=-0.01, CDELT2=0.012)
TURNED = dict(PC1_1=0.8, PC1_2=-0.6, PC2_1=0.6, PC2_2=0.8)
MATRIX = dict(CD1_1=-0.008, CD1_2=0.006, CD2_1=0.006, CD2_2=0.008)
LINES = dict(CTYPE1="LINEAR", CTYPE2="LINEAR", CRVAL1=1.0, CRVAL2=2.0)
POLYNOMIALS = dict(A_ORDER=3, B_ORDER=2, A_2_0=1e-4, A_1_1=2e-4, A_0_3=3e-5, B_0_2=3e-4, B_1_1=1e-4, A_DMAX=3.0)
WAY_BACK = dict(AP_ORDER=2, BP_ORDER=2, AP_1_0=1e-3, AP_2_0=-1e-4, AP_0_2=2e-4, BP_0_1=-1e-3, BP_1_1=-1e-4)
WORLDS = {
    "steps": SKY | SIZES,
    "an angle": SKY | SIZES | dict(CROTA2=30.0),
    "a turned matrix": SKY | SIZES | TURNED,
    "a skewed matrix": SKY | SIZES | dict(PC1_2=0.25, PC2_1=-0.5),
    "a matrix without sizes": SKY | dict(PC1_1=0.01, PC1_2=0.002, PC2_2=0.02),
    "a matrix with sizes": SKY | MATRIX,
    "SIP": SKY | MATRIX | POLYNOMIALS | WAY_BACK | dict(CTYPE1="RA---TAN-SIP", CTYPE2="DEC--TAN-SIP"),
    "SIP with a PC matrix": SKY | SIZES | TURNED | POLYNOMIALS | dict(CTYPE1="RA---TAN-SIP", CTYPE2="DEC--TAN-SIP"),
    "TPV": SKY | MATRIX | dict(CTYPE1="RA---TPV", CTYPE2="DEC--TPV", PV1_1=1.0, PV1_4=0.01, PV2_1=1.0, PV2_4=0.02),
    "no reference pixel": {key: value for key, value in (SKY | SIZES).items() if "CRPIX" not in key},
    "one without a reference pixel": {key: value for key, value in (SKY | MATRIX).items() if key != "CRPIX2"},
    "no sizes": LINES | dict(CRPIX1=1.0, CRPIX2=5.0),
    "nothing but names": LINES,
    "only one size": LINES | dict(CDELT2=3.0),
    "only one axis": dict(CTYPE1="WAVE", CUNIT1="m", CDELT1=2.0),
    "a second one": SKY | SIZES | {f"{key}A": value for key, value in (LINES | dict(PC1_2=0.5, CDELT1=2.0)).items()},
}
STEPS = "3:20,5:25|20:3,5:25|3:20:3,5:25:2|-*,*|*:2,-*:3|30:3:4,25:5:5|5:9,9:3|*,1:30:7".split("|")


@pytest.mark.parametrize("is_compressed", [False, True])
@pytest.mark.parametrize("name", WORLDS)
def test_places_in_the_world(tmp_path, name, is_compressed):
    """Every pixel of a section is where it was in the whole image, for Astropy. CFITSIO forgets the matrix PCi_j, the
    polynomials of SIP, and what a keyword means that is not there."""
    from astropy.io import fits
    from astropy.wcs import WCS

    path = tmp_path / "file.fits"
    pixels = np.arange(1200, dtype="i2").reshape(30, 40)
    hdu = fits.CompImageHDU(pixels) if is_compressed else fits.ImageHDU(pixels)
    hdu.header.update(WORLDS[name])
    hdu.writeto(path)
    whole = fits.getheader(path, 1)
    for section in STEPS:
        opened = fits.HDUList.fromstring(contents(f"{path}[1][{section}]"))
        with opened as part:
            header, values = part[1].header, part[1].data
        rows, columns = np.mgrid[: values.shape[0], : values.shape[1]].reshape(2, -1)
        # The pixels tell where they come from.
        old_rows, old_columns = np.divmod(values[rows, columns].astype(int), 40)
        for letter in " A" if "CTYPE1A" in whole else " ":
            before, after = WCS(whole, key=letter), WCS(header, key=letter)
            wanted = before.all_pix2world(old_columns, old_rows, 0)
            np.testing.assert_allclose(after.all_pix2world(columns, rows, 0), wanted, rtol=0, atol=1e-9)
        if name == "SIP":
            # Astropy finds the way back without AP and BP.
            step = values[0, 1] - values[0, 0], (values[1, 0] - values[0, 0]) // 40
            for axis, letter in enumerate("AB"):
                old, new = way_back(whole, letter, 5.0, -7.0), way_back(header, letter, 5.0 / step[0], -7.0 / step[1])
                assert new * step[axis] == pytest.approx(old, rel=1e-13)


def way_back(header, letter, u, v):
    """What the polynomial `AP` or `BP` of SIP gives."""
    return sum(header.get(f"{letter}P_{p}_{q}", 0) * u**p * v**q for p in range(3) for q in range(3))


def test_an_image_without_places_gets_none(tmp_path):
    path = tmp_path / "file.fits"
    path.write_bytes(image(9, 9, cards=[("PCOUNT", 0), ("CTYPE", "'WAVE'"), ("CDELT", 3), ("CROTA2", 5)]))
    assert b"CRPIX" not in contents(f"{path}[9:2:2,3:5]")


def test_damaged_compressed_images(tmp_path):
    chance, path = random.Random(0), tmp_path / "file.fits"
    for codec in CODECS:
        source = compressed(tmp_path / str(codec), codec, "i4")
        for _ in range(100):
            damaged = bytearray(source)
            for _ in range(chance.choice([1, 1, 30])):
                damaged[chance.randrange(2880, len(source))] = chance.randrange(256)
            path.write_bytes(damaged[: chance.choice([len(source), chance.randrange(len(source))])])
            _, messages = open_ours(f"{path}[{chance.randint(1, 4)}][1:20:3,*]")
            assert not any(b"this is a bug" in message for message in messages)


def test_sizes_that_a_file_does_not_have(tmp_path):
    """What a damaged header claims takes neither memory nor time."""
    path = tmp_path / "file.fits"
    rows = str(10**15)
    huge = table(cards=[]).replace(b"NAXIS2  =                    5", f"NAXIS2  = {rows:>20}".encode())
    path.write_bytes(image(5, 5) + huge)
    assert open_ours(f"{path}[1:2,1:2]")[0] == 0
    for axes in [(10**15,), (10**15, 10**15), (2, 10**18), (2**62, 2**62, 5)]:
        path.write_bytes(image(*axes, data=bytes(5000)) + image(3, primary=False))
        section = ",".join(["1:2"] * (len(axes) - 1) + [f"{axes[-1] - 1}:{axes[-1]}"])
        assert open_ours(f"{path}[{section}]")[0] == 107
        assert open_ours(f"{path}[*]")[0] in (107, 108, 113)


@pytest.mark.parametrize("which", [0, 1, 2])
def test_names_that_the_standard_does_not_allow(tmp_path, which):
    """CFITSIO refuses each section of a file that has such a card anywhere. Here, cards come along as they are."""
    path = tmp_path / "file.fits"
    odd = "IPPS-B/P= 'of 1997'"
    parts = [image(9, 9, cards=[odd] * (which == n), primary=n == 0, data=bytes(range(162))) for n in range(3)]
    path.write_bytes(b"".join(parts))
    whole = contents(f"{path}[1][2:4,3:5]")
    assert whole.count(odd.ljust(80).encode()) == 1
    assert bytes(range(38, 44)) + bytes(range(56, 62)) in whole
    assert open_ours(f"{path}[1][2:4,3:5]")[0] == 0
