"""`torchfits.open_image` against `torchfits.read`, for images of any type and with any number of axes. Both take other
ways through the code. With torchfits 1.4.1 in the place of the second one, it was CFITSIO that read them."""

import functools
import math
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest
from astropy.io import fits

import torchfits

torch = pytest.importorskip("torch")

open_image = functools.partial(torchfits.open_image, framework="numpy")

CODECS = "RICE_1", "GZIP_1", "GZIP_2", "BZIP2_1", "HCOMPRESS_1", "PLIO_1"
TYPES = "u1", "i1", "i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8"
SPECIAL = np.array([0.0, -0.0, 1e-45, -3e-39, 3e38, np.inf, -np.inf, np.nan])
# What a card can say. Not everything here is a number for CFITSIO, and plain images have other rules than compressed.
SCALES = "1.0", "1", "0.5", "-1.5", "2.5D-3", "T", "F", "'2.0'", "", "1E10", "0", "1.", "+3"
ZEROS = "0.0", "32768", "2147483648.0", "9223372036854775808", "-128", "-7.7", "T", "'3'", "", "1.5D2", "32768.000001"
BLANKS = "0", "300", "-1", "T", "2.0", "'7'", "", "-32768", "4294967296"


def equal(ours, theirs):
    theirs = np.asarray(theirs)
    return (ours.dtype, ours.shape) == (theirs.dtype, theirs.shape) and ours.tobytes() == theirs.tobytes()


def last_header(file):
    return max(file.rfind(b"XTENSION= "), 0)


def put_cards(path, *cards):
    """Put cards with any text into the last header. They replace the ones with the same names."""
    file = path.read_bytes()
    start = last_header(file)
    size = next(i for i in range(0, len(file), 80) if file[start + i :].startswith(b"END     "))
    old = [file[i : i + 80].decode() for i in range(start, start + size, 80)]
    names = {card[:8]: card for card in cards}
    new = [names.pop(card[:8], card) for card in old]
    header = "".join(card.ljust(80) for card in [*new, *names.values(), "END"])
    header = header.ljust(math.ceil(len(header) / 2880) * 2880)
    path.write_bytes(file[:start] + header.encode() + file[start + (size // 2880 + 1) * 2880 :])


def as_cfitsio_knows_it(path, codec):
    """The same file with cards that CFITSIO understands as torchfits does, as rust/docs/contract.md says."""
    cards = {"BSCALE  =": "COMMENT"}  # without a value, it is 0 for CFITSIO
    if codec is not None:  # CFITSIO replaces the pixels, but for the type it only counts whether this is an integer
        cards |= {
            f"BLANK   = {odd:>20}": f"BLANK   = {number:>20}" for odd, number in (("T", 1), ("2.0", 2), ("'7'", 7))
        }
    file, other = path.read_bytes(), path.with_suffix(".same")
    for card, same in cards.items():
        file = file.replace(card.ljust(80).encode(), same.ljust(80).encode())
    other.write_bytes(file)
    return str(other)


# ---- random files ----------------------------------------------------------------------------------------------------


def random_pixels(rng, codec, dtype, shape):
    dtype = np.dtype(dtype)
    if dtype.kind == "f":
        pixels = rng.normal(rng.normal(0, 100), 10 ** rng.uniform(-3, 4), shape)
        if codec is None and rng.random() < 0.3:
            pixels = rng.choice(SPECIAL, shape)
        elif codec != "PLIO_1":
            pixels[rng.random(shape) < rng.choice([0, 0.1])] = np.nan
        return pixels.astype(dtype)
    low, high = max(np.iinfo(dtype).min, -(1 << 62)), min(np.iinfo(dtype).max, 1 << 62)
    if codec == "PLIO_1":  # it knows no negative numbers
        low, high = 0, min(high, 32767)
    elif codec == "HCOMPRESS_1":  # it adds up many of them
        low, high = max(low, -4000), min(high, 4000)
    pixels = rng.integers(low, high, shape, np.int64, endpoint=True)
    if rng.random() < 0.5:
        pixels = np.where(rng.random(shape) < 0.1, pixels, pixels.flat[0])
    return pixels.astype(dtype)


def random_shape(rng, axes, least=1):
    sides = [int(rng.choice([1, 2, 3, 8, 17])) for _ in range(max(axes - 2, 0))]
    while math.prod(sides) > 60:
        sides[int(np.argmax(sides))] //= 2
    return (*sides, *(int(side) for side in rng.integers(least, rng.choice([least + 5, 70]), min(axes, 2))))


def write_random(rng, codec, path):
    """An image of any type, plain or compressed, with cards that change what its numbers mean."""
    axes = int(rng.integers(1, {None: 10, "RICE_1": 6, "GZIP_1": 6, "GZIP_2": 6}.get(codec, 4)))
    dtype = str(rng.choice(TYPES if codec is None else [name for name in TYPES if name[1] != "8" or name[0] == "f"]))
    shape = random_shape(rng, axes, 4 if codec == "HCOMPRESS_1" else 1)
    pixels = random_pixels(rng, codec, dtype, shape)
    if codec is None:
        images = [fits.PrimaryHDU(), fits.ImageHDU(pixels)][int(rng.integers(2)) :]
        images[0] = fits.PrimaryHDU(images[0].data)
        fits.HDUList(images).writeto(path)
    else:
        tile = [int(rng.choice([1, side, rng.integers(1, side + 1)])) for side in shape]
        if codec == "HCOMPRESS_1":
            tile = [1] * (axes - 2) + [int(rng.integers(4, side + 1)) for side in shape[-2:]]
        options, method = {"tile_shape": tile}, int(rng.integers(3))
        if pixels.dtype.kind == "f":
            options["quantize_level"] = float(rng.choice([4, 0.5] + [0] * codec.startswith("GZIP")))
            options["dither_seed"] = int(rng.integers(1, 10001))
            options["quantize_method"] = ("no_dither", "subtractive_dither_1", "subtractive_dither_2")[method]
        if axes <= 3:
            torchfits.write(str(path), torch.from_numpy(pixels), compress=codec, **options)
        else:  # only astropy writes them
            options["quantize_method"] = (-1, 1, 2)[method]
            fits.CompImageHDU(pixels, compression_type=codec, **options).writeto(path)
    # rust/docs/contract.md says where scaled floats and PLIO_1 differ from CFITSIO.
    is_other = codec and (pixels.dtype.kind == "f" or codec == "PLIO_1" and pixels.dtype.itemsize == 1)
    if rng.random() < 0.6 and not is_other:
        cards = [f"BSCALE  = {rng.choice(SCALES):>20}", f"BZERO   = {rng.choice(ZEROS):>20}"]
        if codec != "PLIO_1":
            blank = pixels.flat[-1] if pixels.dtype.kind == "i" and rng.random() < 0.6 else rng.choice(BLANKS)
            cards.append(f"BLANK   = {blank:>20}")
        put_cards(path, *rng.permutation(cards)[: rng.integers(1, 4)])


@pytest.mark.parametrize("codec", [None, *CODECS])
def test_random_files_equal_torchfits(codec, tmp_path):
    compared, seeds = 0, 30 if codec == "BZIP2_1" else 400  # CFITSIO takes long for small tiles
    for seed in range(seeds):
        rng, path = np.random.default_rng(seed), tmp_path / f"{seed}.fits"
        try:
            with warnings.catch_warnings(action="ignore"):
                write_random(rng, codec, path)
        except (RuntimeError, ValueError):  # shapes and numbers that this codec cannot store
            continue
        compared += 1
        file = path.read_bytes()
        start = last_header(file)
        hdu = int(start > 0)
        image, same = open_image(path, hdu), as_cfitsio_knows_it(path, codec)
        *outer, width = image.shape
        # It reads compressed images with more than three axes only in parts.
        if codec is None or len(outer) < 3:
            values = torchfits.read_tensor(same, hdu)
            assert equal(image.read(raw=True), torchfits.read_tensor(same, hdu, raw_scale=True)), seed
        else:
            values = torchfits.read_subset(same, hdu, 0, 0, width, outer[-1])
        assert equal(image.read(threads=int(rng.integers(1, 4))), values), seed

        small_reads = {"keep": False, "readers": 2, "gap": int(rng.choice([0, 100]))}
        with open(path, "rb") as opened:
            for source, options in ((path, small_reads), (opened, {"header": start}), (file, {"header": start})):
                image = open_image(source, hdu, **options)
                shape = [int(rng.integers(1, side + 1)) for side in image.shape]
                starts = np.stack([rng.integers(0, a - b + 1, 4) for a, b in zip(image.shape, shape)], axis=1)
                dtype = rng.choice([None, "float32", "float64"])
                whole = image.read(dtype=dtype)
                for start_of_box, box in zip(starts, image.read(starts, shape, dtype, threads=2)):
                    part = whole[tuple(slice(a, a + n) for a, n in zip(start_of_box, shape))]
                    assert np.array_equal(box, part, equal_nan=part.dtype.kind == "f"), (seed, start_of_box, shape)
    assert compared > seeds / 4


# ---- what torchfits 1.4.1 cannot read --------------------------------------------------------------------------------


@pytest.mark.parametrize("codec", ["GZIP_1", "GZIP_2", "NOCOMPRESS"])
@pytest.mark.parametrize("dtype", TYPES)
def test_six_axes_and_any_type(codec, dtype, tmp_path):
    """CFITSIO reads no compressed 64-bit integers, no NOCOMPRESS of astropy, and no sixth axis."""
    rng, path = np.random.default_rng(1), tmp_path / "image.fits"
    pixels = random_pixels(rng, codec, dtype, (3, 2, 4, 1, 9, 10))
    if pixels.dtype.kind == "f":
        pixels[pixels > 0] = rng.choice(SPECIAL, (pixels > 0).sum())
    image = fits.CompImageHDU(pixels, compression_type=codec, tile_shape=(2, 1, 3, 1, 5, 4), quantize_level=0)
    image.writeto(path)
    image = open_image(path)
    assert np.dtype(dtype) == image.dtype
    assert np.array_equal(image.read(), pixels, equal_nan=pixels.dtype.kind == "f")
    part = image.read((1, 1, 2, 0, 3, 2), (2, 1, 2, 1, 6, 5), threads=2)
    assert np.array_equal(part, pixels[1:3, 1:2, 2:4, :, 3:9, 2:7], equal_nan=pixels.dtype.kind == "f")


def test_values_right_behind_the_equals_sign(tmp_path):
    path = tmp_path / "image.fits"
    fits.PrimaryHDU(np.arange(20, dtype="i2").reshape(4, 5)).writeto(path)
    put_cards(path, "BSCALE  =2.5", "BZERO   =-7 / a comment", "BLANK   =3")
    values = open_image(path, 0).read()
    assert equal(values, torchfits.read_tensor(str(path), 0)) and values[0, 2] == -2 and np.isnan(values[0, 3])


def test_images_without_pixels(tmp_path):
    path = tmp_path / "image.fits"
    for shape in (0, 5), (5, 0), (2, 0, 3):
        fits.PrimaryHDU(np.zeros(shape, "i2")).writeto(path, overwrite=True)
        assert equal(open_image(path, 0).read(), torchfits.read_tensor(str(path), 0))
    # For torchfits, as for CFITSIO, an HDU without axes is an image as well.
    fits.PrimaryHDU().writeto(path, overwrite=True)
    assert torchfits.read_tensor(str(path), 0).shape == (0,)
    with pytest.raises(OSError, match="HDU 0 has no pixels"):
        open_image(path, 0)


def test_tiles_of_bzip2_with_several_blocks(tmp_path):
    """It packs 900,000 bytes at a time, and the memory for that is only there when a tile needs it."""
    path, rng = tmp_path / "image.fits", np.random.default_rng(2)
    for shape in (150, 300), (160, 625), (1000, 1100):
        pixels = rng.integers(-99, 99, shape).astype("i2")
        pixels[: len(pixels) // 3] = 7
        torchfits.write(str(path), torch.from_numpy(pixels), compress="BZIP2_1", tile_shape=shape, overwrite=True)
        assert equal(open_image(path, 1).read(), pixels)


# ---- errors ----------------------------------------------------------------------------------------------------------

REFUSED = (
    ("SIMPLE  =", "SIMPLE  =                    7"),
    ("BITPIX  =", "BITPIX  =                   17"),
    ("BITPIX  =", "BITPIX  =                 16.0"),
    ("NAXIS   =", "NAXIS   =                   10"),
    ("NAXIS   =", "NAXIS   =                    1E0"),
    ("NAXIS1  =", "NAXIS1  =                   -5"),
    ("NAXIS1  =", "NAXIS1  =                  5.0"),
    ("NAXIS1  =", "NAXIS1  =  9223372036854775807"),
    ("NAXIS1  =", "NAXIS2  =                    5"),
    ("NAXIS1  =", "NAXIS1  =                    T"),
    ("EXTEND  =", "PCOUNT  =                  1.5"),
)
REFUSED_TABLES = (
    ("BITPIX  =", "BITPIX  =                   16"),
    ("NAXIS   =", "NAXIS   =                    3"),
    ("NAXIS2  =", "NAXIS2  =                    9"),
    ("PCOUNT  =", "PCOUNT  =                   -1"),
    ("GCOUNT  =", "GCOUNT  =                    2"),
    ("TFIELDS =", "TFIELDS =                 1000"),
    ("ZNAXIS  =", "ZNAXIS  =                    7"),
    ("ZNAXIS1 =", "ZNAXIS1 =                   -1"),
    ("ZTILE1  =", "ZTILE1  =                    0"),
    ("ZTILE1  =", "ZTILE1  =                    2"),
    ("ZCMPTYPE=", "ZCMPTYPE= 'LZMA_1  '"),
    ("ZBITPIX =", "ZBITPIX =                    X"),
    ("ZQUANTIZ=", "ZQUANTIZ= 'NEW_DITHER'"),
    ("TFORM1  =", "TFORM1  = '1J      '"),
)


@pytest.mark.parametrize("hdu, name, card", [(0, *change) for change in REFUSED] + [(1, *c) for c in REFUSED_TABLES])
def test_headers_that_torchfits_refuses(hdu, name, card, tmp_path):
    path, pixels = tmp_path / "image.fits", np.arange(20, dtype="f4").reshape(4, 5)
    if hdu == 0:
        fits.PrimaryHDU(pixels.astype("i2")).writeto(path)
    else:
        torchfits.write(str(path), torch.from_numpy(pixels), compress="RICE_1", tile_shape=(1, 5))
    file = path.read_bytes()
    assert equal(open_image(path, hdu).read(), torchfits.read_tensor(str(path), hdu))
    at = file.index(name.encode(), last_header(file))
    path.write_bytes(file[:at] + card.ljust(80).encode() + file[at + 80 :])
    with pytest.raises((RuntimeError, ValueError, OSError)):
        torchfits.read_tensor(str(path), hdu)
    with pytest.raises(OSError):
        open_image(path, hdu).read()


@pytest.mark.parametrize("first_axis, is_image", [(5, True), (0, False)])
def test_random_groups_have_a_first_axis_of_zero(first_axis, is_image, tmp_path):
    """`GROUPS = T` alone changes nothing, as in CFITSIO: only the axis of length 0 says that groups follow."""
    path, pixels = tmp_path / "image.fits", np.arange(20, dtype="i2").reshape(4, 5)
    header = fits.PrimaryHDU(pixels).header
    header["NAXIS1"] = first_axis
    header["GROUPS"] = True
    path.write_bytes(header.tostring().encode() + pixels.astype(">i2").tobytes().ljust(2880, b"\0"))
    if is_image:
        assert equal(open_image(path).read(), torch.from_numpy(pixels))
    else:
        with pytest.raises(OSError, match="random groups"):
            open_image(path, 0)


OPEN = """
import resource, sys
import torchfits
resource.setrlimit(resource.RLIMIT_AS, (1 << 31, 1 << 31))
for path in sys.argv[1:]:
    try:
        torchfits.open_image(path)
    except OSError as error:
        print(error)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no such limit for the memory of a process")
def test_files_that_are_larger_than_the_memory(tmp_path):
    """Most of each is a hole, which takes no room on the disk. What they claim must not end the process."""
    import resource

    paths = [tmp_path / name for name in ("end.fits", "bytes.fits", "tiles.fits", "damaged.fits")]
    if 0 <= resource.getrlimit(resource.RLIMIT_FSIZE)[0] < 10**12:
        pytest.skip("this process may not make files of that size")
    paths[0].write_bytes(b"SIMPLE  =                    T".ljust(80) + b"BITPIX  =                   16".ljust(2800))
    os.truncate(paths[0], 10**11)
    for path, (width, rows) in zip(paths[1:], [(10**6, 10**5), (8, 7 * 10**7), (8, 15 * 10**6)], strict=True):
        torchfits.write(str(path), torch.zeros(4, 5, dtype=torch.int16), compress="RICE_1", tile_shape=(1, 5))
        put_cards(path, *(f"{name:8}= {number:>20}" for name, number in dict(NAXIS1=width, NAXIS2=rows).items()))
        put_cards(path, f"ZNAXIS2 = {rows:>20}", "PCOUNT  =                    0")
        size = path.stat().st_size
        os.truncate(path, 5760)
        os.truncate(path, size + width * rows)
    done = subprocess.run([sys.executable, "-c", OPEN, *paths], capture_output=True, text=True)
    errors = "has no END", "no room for 100000", "no memory for a table of 70000000 tiles", "tile 0: it has no data"
    lines = done.stdout.splitlines()
    assert len(lines) == len(errors), done.stderr
    assert all(error in line for error, line in zip(errors, lines, strict=True)), lines


def test_an_image_behind_random_groups(tmp_path):
    """They say with a first axis of 0 what they are. It does not count in their size, but their parameters do."""
    path, pixels = tmp_path / "image.fits", np.arange(12, dtype="i2").reshape(3, 4)
    groups = fits.GroupData(np.ones((5, 7, 300), "f4"), bitpix=-32, parnames=["A", "B"], pardata=[np.ones(5)] * 2)
    fits.HDUList([fits.GroupsHDU(groups), fits.ImageHDU(pixels)]).writeto(path)
    assert equal(pixels, torchfits.read_tensor(str(path), 1))
    for hdu in 1, None:
        assert equal(open_image(path, hdu).read(), pixels)
    with pytest.raises(OSError, match="random groups"):
        open_image(path, 0)


@pytest.mark.parametrize("how", ["{:8}={}", "{}= {}", "{} = {}", "{:10} = {}"])
@pytest.mark.parametrize("codec", [None, "RICE_1"])
def test_cards_with_the_equals_sign_elsewhere(codec, how, tmp_path):
    """The standard wants it in the ninth column, and then a space."""
    path, pixels = tmp_path / "image.fits", np.random.default_rng(1).normal(0, 50, (9, 40)).astype("f4")
    if codec is None:
        fits.PrimaryHDU(pixels.astype("i2")).writeto(path)
        put_cards(
            path, "BSCALE  =                  2.0", "BZERO   =                  5.0", "BLANK   =                    7"
        )
    else:
        torchfits.write(str(path), torch.from_numpy(pixels), compress=codec, dither_seed=5)
    file, hdu = path.read_bytes(), int(codec is not None)
    expected = open_image(path, hdu).read()
    # Only in the first card of the file, it has to be there.
    start, seen = last_header(file) + 80 * (codec is None and how != "{:8}={}"), 0
    for at in range(start, file.index(b"END     ", start), 80):
        if file[at + 8 : at + 10] == b"= ":
            card = how.format(file[at : at + 8].decode().strip(), file[at + 9 : at + 80].decode().strip())
            path.write_bytes(file[:at] + card.ljust(80).encode() + file[at + 80 :])
            assert equal(open_image(path, hdu).read(), expected), card
            if not card.startswith("BLANK="):  # which torchfits overlooks
                assert equal(expected, torchfits.read_tensor(str(path), hdu)), card
            seen += 1
    assert seen > 7


def test_a_comment_can_hold_any_byte(tmp_path):
    path = tmp_path / "image.fits"
    fits.PrimaryHDU(np.arange(20, dtype="i2").reshape(4, 5)).writeto(path)
    file = bytearray(path.read_bytes())
    file[79] = file[159] = 0xFF
    path.write_bytes(file)
    assert equal(open_image(path, 0).read(), torchfits.read_tensor(str(path), 0))


@pytest.mark.parametrize("seed", [0, -5, 10001, 2147483647, -2147483648])
def test_seeds_that_are_out_of_range(seed, tmp_path):
    path, pixels = tmp_path / "image.fits", np.random.default_rng(1).normal(size=(9, 40)).astype("f4")
    torchfits.write(str(path), torch.from_numpy(pixels), compress="RICE_1", tile_shape=(1, 40), dither_seed=3)
    before = open_image(path, 1).read()
    put_cards(path, f"ZDITHER0= {seed:>20}")
    after = open_image(path, 1).read()
    assert equal(after, torchfits.read_tensor(str(path), 1)) and not equal(after, before)


@pytest.mark.parametrize("compress", [False, "RICE_1"])
def test_a_file_that_is_cut_off_is_refused(compress, tmp_path):
    """Also when the wanted pixels are still there. Only the fill after the data may be missing."""
    path, hdu = tmp_path / "image.fits", int(bool(compress))
    torchfits.write(str(path), torch.arange(600, dtype=torch.int16).reshape(20, 30), compress=compress)
    with fits.open(path, disable_image_compression=True) as file:
        header, start = file[hdu].header, file[hdu].fileinfo()["datLoc"]
    end = start + abs(header["BITPIX"]) // 8 * header["NAXIS1"] * header["NAXIS2"] + header.get("PCOUNT", 0)
    os.truncate(path, end)
    assert equal(open_image(path, hdu).read((0, 0), (2, 30)), np.arange(60, dtype="i2").reshape(2, 30))
    os.truncate(path, end - 1)
    with pytest.raises(OSError, match="the file ends at byte"):
        open_image(path, hdu)


def test_mistakes_have_clear_errors(tmp_path):
    path, pixels = tmp_path / "image.fits", np.arange(60, dtype="i2").reshape(3, 4, 5)
    fits.PrimaryHDU(pixels).writeto(path)
    image = open_image(path)
    assert equal(image.read((1, 2, 3)), pixels[1:, 2:, 3:])
    assert equal(image.read([[0, 0, 0]] * 2, (1, 1, 5)), pixels[[0, 0], :1][:, None])
    for start, shape in ((0, 0, 1), (3, 4, 5)), ((-1, 0, 0), (1, 1, 1)), ((3, 0, 0), (1, 4, 5)):
        with pytest.raises(ValueError, match="out of the image|do not fit"):
            image.read(start, shape)
    for wrong in ({"start": (0, 0)}, {"start": (0, 0, 0.5)}, {"shape": (3, 4)}, {"start": [(0, 0, 0)] * 2}):
        with pytest.raises(ValueError):
            image.read(**wrong)
    for dtype in "i4", "u2", "c8", "f2":
        with pytest.raises(ValueError):
            image.read(dtype=dtype)
    with pytest.raises(ValueError):
        image.read(dtype="float32", raw=True)
    with pytest.raises(ValueError, match="out should be"):
        image.read(out=np.empty((3, 4, 5), "f4"))
    for start in 2880, path.stat().st_size, 1 << 40:
        with pytest.raises(OSError, match=f"there is no FITS header at byte {start}"):
            open_image(path, 0, header=start)
