"""Quick ways to a window of an open image, and to an image with its header."""

import gzip
import random
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

import torchfits
from torchfits import _native

torch = pytest.importorskip("torch")

SHAPES = [(11,), (9, 7), (3, 9, 7), (2, 3, 5, 6)]
KINDS = [torch.int16, torch.uint16, torch.float32, torch.float64, torch.uint8]


class Header(dict):
    """What somebody makes of the text of a header."""


def make(text):
    header = Header(lines=len(text) // 80)
    header._cards = [text[at : at + 80] for at in range(0, len(text), 80)]
    return header


def wait():
    """Nobody keeps something of a file that has just changed, where the time of files goes on in steps."""
    time.sleep(0.02)


def write(path, pixels, compress=None, **cards):
    hdu = {"data": pixels, "header": cards}
    _native.write_file(str(path), [hdu], algorithm=compress, replace=True)
    wait()
    return str(path)


def opened(path, hdu=0):
    """A file whose image somebody has read. Where the time of files goes on in steps, a few of them look as if it had
    whole seconds only, and nobody keeps anything of those for a second."""
    file = _native.FitsFile(path)
    whole = file.read_image(hdu)
    if file.cut(hdu, 0) is None:
        time.sleep(1)
        whole = file.read_image(hdu)
    return file, whole


def a_range(draw, length):
    """An index that has a length, and the same as a slice from 0 to the length."""
    if draw.random() < 0.3:
        number = draw.randrange(length)
        return draw.choice([number, number - length]), slice(number, number + 1)
    ends = [draw.choice([None, draw.randint(-length - 3, length + 3)]) for _ in range(2)]
    return slice(*ends, draw.choice([None, 1])), slice(*ends)


@pytest.mark.parametrize(
    "shape, compress", [*((shape, None) for shape in SHAPES), *((shape, "GZIP_2") for shape in SHAPES[:3])]
)
def test_windows_are_parts_of_the_whole(tmp_path, shape, compress):
    draw = random.Random(len(shape))
    for kind in KINDS:
        pixels = torch.randint(0, 200, shape).to(kind)
        hdu = 0 if compress is None else 1
        file, whole = opened(write(tmp_path / f"{kind}.fits", pixels, compress), hdu)
        assert compress or torch.equal(whole, pixels)
        for _ in range(40):
            rows, columns = (a_range(draw, length) for length in (1, *shape)[-2:])
            if len(shape) == 1:
                key, wanted = columns[0], whole[columns[1]]
            elif draw.random() < 0.3:
                key, wanted = rows[0], whole[..., rows[1], :]
            else:
                key, wanted = (rows[0], columns[0]), whole[..., rows[1], columns[1]]
            window = file.cut(hdu, key)
            assert (window.dtype, window.shape) == (wanted.dtype, wanted.shape), key
            assert torch.equal(window, wanted), key


@pytest.mark.parametrize(
    "key",
    [
        slice(None, None, 2),
        slice(None, None, -1),
        slice(0.0, 2.0),
        (0, 0, 0),
        (0,),
        (),
        ...,
        None,
        True,
        1.0,
        "1",
        9,
        -10,
        (0, 7),
        (0, -8),
        2**70,
        [0, 1],
        (slice(0, 2), [0, 1]),
        torch.tensor(1),
    ],
)
def test_there_is_nothing_for_unusual_keys(tmp_path, key):
    file, _ = opened(write(tmp_path / "file.fits", torch.ones(9, 7)))
    assert file.cut(0, key) is None


def test_there_is_nothing_for_what_is_not_there(tmp_path):
    path = write(tmp_path / "file.fits", torch.ones(9, 7))
    file = _native.FitsFile(path)
    # Nobody has read it yet.
    assert file.cut(0, 0) is None
    file.read_window(0, 0, 0, 1, 1)
    assert file.cut(0, 0).tolist() == [[1.0] * 7]
    assert [file.cut(hdu, 0) for hdu in (1, -1, 2**40)] == [None] * 3
    file.close()
    assert file.cut(0, 0) is None


def test_there_is_nothing_after_a_change(tmp_path):
    path = tmp_path / "file.fits"
    file, _ = opened(write(path, torch.ones(9, 7)))
    other = open(write(tmp_path / "other.fits", torch.zeros(9, 7)), "rb").read()
    with path.open("r+b") as out:
        out.write(other)
    # The first one finds out that the file has changed, and the others know it.
    for _ in range(3):
        assert file.cut(0, 0) is None
        assert file.read_window(0, 0, 0, 7, 1).tolist() == [[0.0] * 7]
    wait()
    assert opened(str(path))[0].cut(0, 0).tolist() == [[0.0] * 7]


def test_windows_of_many_images(tmp_path):
    draw = random.Random(4)
    windows = []
    for i in range(30):
        shape = draw.choice(SHAPES[1:3])
        pixels = torch.randint(0, 200, shape).to(draw.choice(KINDS))
        path = write(tmp_path / f"{i}.fits", pixels, compress=draw.choice([None, "RICE_1"]))
        name = "IMAGE" if i % 7 == 0 else int(fits.getheader(path)["NAXIS"] == 0)
        windows.append((path, name, *(draw.randint(-2, 9) for _ in range(4))))
    for path in [window[0] for window in windows if window[1] == "IMAGE"]:
        with fits.open(path, "update", disable_image_compression=True) as file:
            file[-1].header["EXTNAME"] = "IMAGE"
    many = _native.read_windows(windows)
    for one, window in zip(many, windows, strict=True):
        alone = _native.read_window(*window)
        assert one.dtype == alone.dtype and torch.equal(one, alone)
    assert _native.read_windows([]) == []
    # One that is wrong, whatever the reason: no file, no HDU, and a single axis.
    row = write(tmp_path / "row.fits", torch.ones(5))
    for wrong in [(str(tmp_path / "none"), 0), (windows[0][0], 9), (row, 0)]:
        assert _native.read_windows([windows[0], (*wrong, 0, 0, 1, 1), *windows]) is None


def test_an_image_comes_with_its_header(tmp_path):
    pixels = torch.arange(6, dtype=torch.int16).reshape(2, 3)
    path = write(tmp_path / "file.fits", pixels, OBJECT="M31")
    seen = []

    def noted(text):
        seen.append(text)
        return make(text)

    for hdu in (0, None, "auto", " Auto "):
        image, header = _native.read_image_and_header(path, hdu, noted)
        assert torch.equal(image, pixels)
        assert type(header) is Header and header == {"lines": len(header._cards)}
        assert any(card.startswith("OBJECT  = 'M31") for card in header._cards)
        # Each caller can change what it gets.
        header["more"] = 1
        image += 1
    assert set(seen) == {_native.read_header_string(path, 0)}
    write(path, pixels + 1, OBJECT="M32")
    image, header = _native.read_image_and_header(path, 0, noted)
    assert torch.equal(image, pixels + 1) and "'M32" in seen[-1]


def test_a_header_is_made_once():
    # Nobody can know yet whether a new file has changed, so this takes an old one.
    path = str(Path(fits.__file__).parent / "tests" / "data" / "arange.fits")
    seen, others = [], []
    first, second = (lambda text, texts=texts: texts.append(text) or make(text) for texts in (seen, others))
    headers = [_native.read_image_and_header(path, 0, maker)[1] for maker in [first, first, second, second]]
    assert (len(seen), len(others)) == (1, 1) and seen == others
    assert all(header == headers[0] and header._cards == headers[0]._cards for header in headers)
    assert len({id(header) for header in headers}) == 4


def test_only_a_plain_image_comes_with_its_header(tmp_path):
    pixels = torch.zeros(4, 4, dtype=torch.int16)
    path = write(tmp_path / "file.fits", pixels)
    packed = write(tmp_path / "packed.fits", pixels, "RICE_1")
    for name, hdu in [(packed, 1), (path, 1), (path, -1), (path, 0.0), (path + "[0]", 0), (path + "x", 0)]:
        assert _native.read_image_and_header(name, hdu, make) is None
    assert _native.read_image_and_header(tmp_path / "file.fits", 0, make) is None
    with pytest.raises(ZeroDivisionError):
        _native.read_image_and_header(path, 0, lambda text: 1 / 0)
    for wrong, error in [(lambda text: 1, TypeError), (lambda text: {}, AttributeError), (1, TypeError)]:
        with pytest.raises(error):
            _native.read_image_and_header(path, 0, wrong)


@pytest.mark.skipif(sys.platform != "linux", reason="other systems do not say it here")
def test_an_open_image_takes_little_memory(tmp_path):
    """A training can have thousands of small files open."""

    def taken():
        """Kilobytes, without the maps of files."""
        lines = Path("/proc/self/status").read_text().splitlines()
        return next(int(line.split()[1]) for line in lines if line.startswith("RssAnon"))

    pixels = torch.arange(1200, dtype=torch.float32).reshape(30, 40)
    path = write(tmp_path / "small.fits", pixels)
    ways = [
        (lambda: _native.ImageReader(path, 0), lambda image: image.read_cutouts([(3, 5)], 8, 8)),
        (lambda: torchfits.open_image(path), lambda image: image.cutouts([(5, 3)], 8, 8)),
    ]
    for begin, use in ways:
        use(begin())
        before, images = taken(), [begin() for _ in range(400)]
        for _ in range(8):
            assert all(torch.equal(torch.as_tensor(use(image))[0], pixels[5:13, 3:11]) for image in images)
        assert taken() - before < 30 * len(images)


@pytest.mark.parametrize("name", ["image.fits", "image.fits.gz"])
def test_an_error_about_pixels_says_which_ones(tmp_path, name):
    """It is the same for one file as for many, and names it only once."""
    path, pixels = str(tmp_path / name), np.random.default_rng(1).integers(0, 9999, (64, 64)).astype("i2")
    images = [fits.CompImageHDU(pixels, compression_type="GZIP_1", tile_shape=(8, 64)) for _ in range(2)]
    fits.HDUList([fits.PrimaryHDU(), *images]).writeto(tmp_path / "whole.fits")
    file = bytearray((tmp_path / "whole.fits").read_bytes())
    last = file.rindex(b"\x1f\x8b\x08")  # the last tile of HDU 2
    file[last + 10 : last + 200] = b"\xff" * 190
    Path(path).write_bytes(gzip.compress(file) if name.endswith("gz") else file)
    text = f"Error reading image data of HDU 2 in {path}: compressed tile data is truncated or corrupt: tile 7: "
    for read in (
        lambda: _native.read_image(path, 2),
        lambda: _native.read_images([path], 2),
        lambda: _native.read_hdus(path, [1, 2]),
        lambda: _native.read_cutouts(path, 2, [(3, 50)], 9, 9),
        lambda: _native.FitsFile(path).read_image(2),
        lambda: _native.FitsFile(path).read_window(2, 0, 50, 20, 64),
        lambda: _native.ImageReader(path, 2).read(0, 50, 20, 64),
        lambda: _native.ImageReader(path, 2).read_cutouts([(3, 50)], 9, 9),
    ):
        with pytest.raises(RuntimeError) as error:
            read()
        assert str(error.value).startswith(text) and str(error.value).count(path) == 1
    # And the same if the last of its bytes are missing.
    Path(path).write_bytes(gzip.compress(file[:last]) if name.endswith("gz") else file[:last])
    for read in (
        lambda: _native.read_image(path, 2),
        lambda: _native.read_images([path], 2),
        lambda: _native.read_hdus(path, [1, 2]),
        lambda: _native.read_cutouts(path, 2, [(3, 3)], 9, 9),
        lambda: _native.FitsFile(path).read_image(2),
    ):
        with pytest.raises(RuntimeError, match=f"^Error reading image data of HDU 2 in {path}: it is truncated: "):
            read()


def test_a_box_that_an_image_does_not_have(tmp_path):
    """The errors say which image it is, and what it has."""
    path = str(tmp_path / "image.fits")
    fits.HDUList([fits.PrimaryHDU(np.zeros((40, 30))), fits.ImageHDU(np.zeros(9))]).writeto(path)
    with pytest.raises(ValueError, match=r"reaches outside of the image with 30 x 40 pixels\. With a number"):
        _native.read_cutouts(path, 0, [(25, 3)], 9, 9)
    with pytest.raises(RuntimeError, match=r"a cutout needs an image with two axes or more, and HDU 1 has none"):
        _native.read_cutouts(path, 1, [(3, 3)], 2, 2)
