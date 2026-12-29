"""The core against CFITSIO: survey images, random synthetic files, saved indexes, and kernels from other libraries."""

import ctypes as C
import functools
import io
import os
import pickle
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fitsio
import numpy as np
import pytest
from astropy.io import fits

import torchfits
from gate.batches import PADDING, same_bits
from torchfits._image import core

DATA = Path(os.environ.get("TORCHFITS_DATA", Path.home() / ".cache/torchfits/survey"))
SURVEYS = {
    "ps1": ("ps1/stk-r.fits", 1),
    "cfht": ("cfht/806045p.part.fits.fz", 3),
    "ls10": ("ls10/image-r.fits.fz", 1),
    "des": ("des/r.fits.fz", 1),
    "ztf": ("ztf/difference.fits.fz", 1),
}

open_image = functools.partial(torchfits.open_image, framework="numpy")


@pytest.fixture(autouse=True, params=[0, 256 << 20], ids=["tiles", "bands"])
def room_for_unpacked(request):
    """With room for them, rows that were wanted often take the place of their tiles."""
    core.library().bl_keep_unpacked(request.param)
    yield
    core.library().bl_keep_unpacked(256 << 20)


def cfitsio(path, hdu, rows=slice(None)):
    """Rows of an image as float32, with NaN for missing pixels."""
    with fitsio.FITS(path) as file:
        image, header = file[hdu], file[hdu].read_header()
        values = image[rows, :].astype(np.float32)
        blank = header.get("ZBLANK", header.get("BLANK"))
        if header["ZBITPIX"] > 0 and blank is not None:  # fitsio only looks for missing pixels in images of floats
            image.ignore_scaling = True
            values[image[rows, :] == blank] = np.nan
        return values


def random_corners(rng, image, n, height, width):
    return np.stack([rng.integers(0, size - side + 1, n) for size, side in zip(image.shape, (height, width))], axis=1)


def check_cutouts(rng, image, expected, n=20):
    """Cutouts of any shape: random ones, single pixels, full rows, full columns, everything."""
    height, width = image.shape
    sizes = [(1, 1), (1, width), (height, 1), (height, width), (min(height, 64), min(width, 64))]
    sizes.append((rng.integers(1, height + 1), rng.integers(1, width + 1)))
    for h, w in sizes:
        corners = random_corners(rng, image, n if h * w < 10**6 else 1, int(h), int(w))
        cutouts = image.cutouts(corners, int(h), int(w), threads=int(rng.integers(1, 4)), dtype="float32")
        for (y, x), cutout in zip(corners, cutouts):
            assert same_bits(cutout, expected[y : y + h, x : x + w]).all(), (y, x, h, w)


@pytest.mark.parametrize("name", SURVEYS)
def test_survey_images_equal_cfitsio(name, tmp_path):
    path, hdu = DATA / SURVEYS[name][0], SURVEYS[name][1]
    if not path.exists():
        pytest.skip(f"{path} is missing")
    image = open_image(path, hdu)
    height, width = image.shape
    image.save_index(tmp_path / "index")
    assert os.path.getsize(tmp_path / "index") < path.stat().st_size / 10
    on_disk = open_image(path, hdu, index=tmp_path / "index", keep=False, readers=4)
    rng = np.random.default_rng(1)
    for y in range(0, height, 1000):
        rows = min(1000, height - y)
        expected = cfitsio(path, hdu, slice(y, y + rows))
        assert same_bits(image.cutouts([[y, 0]], rows, width)[0], expected).all()
        size = min(rows, 64)
        corners = random_corners(rng, image, 100, size, 64)
        corners[:, 0] = y + corners[:, 0] % (rows - size + 1)
        corners[:4, 1] = 0, 0, width - 64, width - 64
        for source in image, on_disk:
            for (top, x), cutout in zip(corners, source.cutouts(corners, size, 64)):
                assert same_bits(cutout, expected[top - y : top - y + size, x : x + 64]).all()


# ---- synthetic files -------------------------------------------------------------------------------------------------


def integers(rng, shape, dtype):
    """Noise of any width, constants, the largest steps that there are, and rare spikes."""
    low, high = np.iinfo(dtype).min, np.iinfo(dtype).max
    match rng.integers(5):
        case 0:
            return rng.integers(low, high, shape, dtype, endpoint=True)
        case 1:
            return np.full(shape, rng.integers(low, high, dtype=dtype), dtype)
        case 2:
            return rng.choice(np.array([low, high, 0, 1], dtype), shape)
        case 3:
            return np.where(rng.random(shape) < 0.02, rng.integers(low, high, shape, dtype), dtype(5))
        case _:
            return rng.normal(50, 10 ** rng.uniform(0, 6), shape).clip(low, high).astype(dtype)


def arrays(parts):
    """Arrays of any lengths, as a column of a table."""
    return np.array([*parts, None], object)[:-1]


def write_by_hand(rng, path):
    """What the standard allows and no library writes: blocks of 16, a ZBLANK column, defaults left out.

    tests/native/test_codecs.py reads what CFITSIO and astropy write.
    """
    codecs = pytest.importorskip("astropy.io.fits.hdu.compressed._codecs")
    bytepix, block, is_float = int(rng.choice([1, 2, 4])), int(rng.choice([16, 32])), rng.random() < 0.5
    bitpix = int(rng.choice([-32, -64])) if is_float else 8 * bytepix
    height, width = (int(n) for n in rng.integers(1, 200, 2))
    tile = int(rng.integers(1, height + 9)), int(rng.integers(1, width + 9))
    data = integers(rng, (height, width), {1: np.uint8, 2: np.int16, 4: np.int32}[bytepix])
    # Until May 2011, CFITSIO stored floats as they are when it could not turn them into integers.
    plain = rng.choice([0, 0.3]) if is_float else 0
    streams, floats = [], []
    for y in range(0, height, tile[0]):
        for x in range(0, width, tile[1]):
            pixels = np.ascontiguousarray(data[y : y + tile[0], x : x + tile[1]])
            if rng.random() < plain:
                streams.append([])
                floats.append(rng.choice([np.nan, 0, 1.5, -1e-42, 1e30], pixels.size))
            else:
                codec = codecs.Rice1(blocksize=block, bytepix=bytepix, tilesize=pixels.size)
                streams.append(np.frombuffer(codec.encode(pixels), np.uint8))
                floats.append([])
    n = len(streams)
    columns = [fits.Column("COMPRESSED_DATA", rng.choice(["PB()", "QB()"]), array=arrays(streams))]
    if plain:
        form = {-32: "PE()", -64: "PD()"}[bitpix]
        columns.append(fits.Column("UNCOMPRESSED_DATA", form, array=arrays(floats)))
    cards = {
        "ZIMAGE": True,
        "ZCMPTYPE": rng.choice(["RICE_1", "RICE_ONE"]),
        "ZBITPIX": bitpix,
        "ZNAXIS": 2,
        "ZNAXIS1": width,
        "ZNAXIS2": height,
        "ZTILE1": tile[1],
        "ZTILE2": tile[0],
        "ZNAME1": "BLOCKSIZE",
        "ZVAL1": block,
    }
    if bytepix != 4 or rng.random() < 0.5:
        cards |= {"ZNAME2": "BYTEPIX", "ZVAL2": bytepix}
    if rng.random() < 0.4 and not plain:  # CFITSIO does not scale the floats
        cards |= {"BSCALE": float(rng.choice([2, 0.37])), "BZERO": float(rng.choice([0, -7.7]))}
    if is_float:
        columns.append(fits.Column("ZSCALE", "D", array=rng.choice([1, 0.1, -2.5, 1e10], n)))
        columns.append(fits.Column("ZZERO", "D", array=rng.choice([0, 3.7, -1e5], n)))
        cards["ZQUANTIZ"] = rng.choice(["NO_DITHER", "SUBTRACTIVE_DITHER_1", "SUBTRACTIVE_DITHER_2"])
        # The standard ends at 10000, and CFITSIO starts over there.
        cards["ZDITHER0"] = int(rng.integers(1, 30001))
    match rng.integers(3):
        case 0 if is_float:
            columns.append(fits.Column("ZBLANK", "J", array=rng.choice(data.ravel(), n).astype(np.int32)))
        case 1:
            cards["ZBLANK"] = int(rng.choice(data.ravel()))
    table = fits.BinTableHDU.from_columns([columns[i] for i in rng.permutation(len(columns))])
    table.header.update(cards)
    table.writeto(path)


def test_random_files_equal_cfitsio(tmp_path):
    for seed in range(100):
        rng, path = np.random.default_rng(seed), tmp_path / f"{seed}.fits"
        write_by_hand(rng, path)
        options = {"keep": bool(rng.integers(2)), "readers": int(rng.choice([1, 2])), "gap": int(rng.choice([0, 9999]))}
        image = open_image(path, cell_px=rng.choice([None, 32, 128, 1024]), **options)
        check_cutouts(rng, image, cfitsio(path, 1), n=3)
        image.save_index(tmp_path / "index")
        check_cutouts(rng, open_image(path, index=tmp_path / "index", **options), cfitsio(path, 1))


# ---- one small file --------------------------------------------------------------------------------------------------

CELL = np.dtype([("src", "u8"), ("len", "u4"), ("bit", "u4"), ("last", "u4")], align=True)  # bl_cell


def a_tile(image, number):
    """The pixels in a tile, its stream with the padding, and its states as uint32 [cells + 1, (bit, last)]."""
    lib, tile = core.library(), core.Tile()
    lib.bl_describe_tile(image._handle, number, C.byref(tile))
    if tile.cells == 0:
        raise ValueError(f"tile {number} is not compressed with RICE_1 and has no cells")
    stream = np.zeros(tile.bytes + PADDING, "u1")
    lib.bl_read_tile(image._handle, number, stream.ctypes.data)
    return tile.pixels, stream, np.ctypeslib.as_array(tile.states, (tile.cells + 1, 2)).copy()


@pytest.fixture
def path(tmp_path):
    """Dithered floats in tiles of one row, which is 5 cells of 64 pixels and a short one."""
    data = np.random.default_rng(3).normal(10, 2, (100, 350)).astype(np.float32)
    data[7] = 1  # this row cannot be turned into integers, so CFITSIO packs it with GZIP
    fitsio.write(tmp_path / "image.fits", data, compress="RICE_1", tile_dims=(1, 350), dither_seed=9)
    return tmp_path / "image.fits"


def test_keywords_can_replace_columns(tmp_path):
    """The standard allows ZSCALE and ZZERO as keywords. CFITSIO then takes the stored integers for floats."""
    data = np.random.default_rng(3).normal(10, 2, (50, 60)).astype(np.float32)
    columns, keywords = tmp_path / "columns.fits", tmp_path / "keywords.fits"
    fitsio.write(columns, data, compress="RICE_1", tile_dims=data.shape, qmethod="NO_DITHER")
    keywords.write_bytes(
        columns.read_bytes().replace(b"'ZSCALE  '", b"'OLD1    '").replace(b"'ZZERO   '", b"'OLD2    '")
    )
    with fits.open(columns, disable_image_compression=True) as old, fitsio.FITS(keywords, "rw") as new:
        for name in "ZSCALE", "ZZERO":
            new[1].write_key(name, old[1].data[name][0])
    images = [open_image(path) for path in (columns, keywords)]
    assert same_bits(*(image.cutouts([[0, 0]], *data.shape) for image in images)).all()


def test_a_saved_index_gives_the_same_pixels(path, tmp_path):
    image = open_image(path, cell_px=96)
    image.save_index(tmp_path / "index")
    again = open_image(path, index=tmp_path / "index")
    assert again.cell_px == 96
    assert same_bits(again.cutouts([[0, 0]], *image.shape), image.cutouts([[0, 0]], *image.shape)).all()


def test_an_index_leads_to_its_image(tmp_path):
    path, index = tmp_path / "images.fits", tmp_path / "index"
    images = np.random.default_rng(3).integers(0, 99, (3, 50, 60), np.int16)
    with fitsio.FITS(path, "rw") as file:
        for image in images:
            file.write(image, compress="RICE_1")
    open_image(path, hdu=2).save_index(index)
    image = open_image(path, index=index)
    assert image.hdu == 2 and (image.cutouts([[0, 0]], 50, 60) == images[1]).all()
    with pytest.raises(OSError, match="it is about HDU 2, and not HDU 1$"):
        open_image(path, hdu=1, index=index)


def test_an_index_stays_small(tmp_path):
    """Images that compress well get larger cells, and in the end no states at all."""
    rng, index = np.random.default_rng(3), tmp_path / "index"
    noise, mask = rng.normal(0, 9, (500, 1000)).astype(np.int16), (rng.random((500, 1000)) < 1e-4).astype(np.uint8)
    for name, data, tile, cells in (
        ("noise", noise, (1, 1000), {64}),
        ("mask", mask, (500, 1000), {1024, 2048, 4096}),
        ("small tiles", mask, (10, 10), {64}),
    ):
        path = tmp_path / f"{name}.fits"
        fitsio.write(path, data, compress="RICE_1", tile_dims=tile)
        open_image(path).save_index(index)
        assert os.path.getsize(index) <= path.stat().st_size / 10, name
        image = open_image(path, index=index)
        assert image.cell_px in cells, name
        assert (image.cutouts([[0, 0]], *data.shape) == data).all()
    assert os.path.getsize(index) == 64


def test_many_can_save_the_same_index(path, tmp_path):
    """Jobs on shared storage that all find no index will do this."""
    index, image = tmp_path / "index", open_image(path)
    for _ in range(20):
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(image.save_index, [index] * 8))
        open_image(path, index=index)
    assert sorted(tmp_path.iterdir()) == [path, index]


FORK = """
import os, sys, time, torchfits
path, index = sys.argv[1:]
image = torchfits.open_image(path, framework="numpy")
image.build_index()
for _ in range(40):
    start, children = time.monotonic() + 0.005, []
    for _ in range(3):
        children.append(os.fork())
        if children[-1] == 0:
            try:
                while time.monotonic() < start:
                    pass
                image.save_index(index)
                os._exit(0)
            finally:
                os._exit(1)
    assert [os.waitpid(child, 0)[1] for child in children] == [0, 0, 0]
    torchfits.open_image(path, framework="numpy", index=index)
"""


def test_processes_can_save_the_same_index(tmp_path):
    """The workers of a DataLoader are copies of one process, and even what is random there is the same in all."""
    path, index = tmp_path / "image.fits", tmp_path / "index"
    fitsio.write(path, np.random.default_rng(1).integers(0, 999, (1000, 1000), "i2"), compress="RICE_1")
    subprocess.run([sys.executable, "-P", "-c", FORK, path, index], check=True, timeout=60)
    assert sorted(tmp_path.iterdir()) == [path, index]


def test_an_index_replaces_nothing_but_an_index(path, tmp_path):
    """A slip like `save_index("image.fits")` would destroy the image."""
    image, index = open_image(path), tmp_path / "index"
    link, second, notes, empty = (tmp_path / name for name in ("link", "second", "notes.txt", "empty"))
    link.symlink_to(path)
    second.hardlink_to(path)
    notes.write_text("my catalogue")
    empty.touch()
    for other in path, link, second, notes, empty:
        before = other.read_bytes()
        with pytest.raises(OSError, match=f"{other.name}: this file is no index, and stays as it is"):
            image.save_index(other)
        assert other.read_bytes() == before
    image.save_index(index)
    good = index.read_bytes()
    old = good.replace(b"\x02", b"\x01", 1)[:-1]  # of another version, and damaged
    index.write_bytes(old)
    index.chmod(0o444)
    with pytest.raises(OSError, match="nobody may write this file"):
        image.save_index(index)
    assert index.read_bytes() == old
    index.chmod(0o640)
    image.save_index(index)
    assert index.read_bytes() == good and index.stat().st_mode & 0o777 == 0o640
    with pytest.raises(OSError, match="writing the index"):
        image.save_index(tmp_path)


def test_a_wrong_index_is_an_error(path, tmp_path):
    index, other = tmp_path / "index", tmp_path / "other.fits"
    open_image(path).save_index(index)
    fitsio.write(other, cfitsio(path, 1), compress="RICE_1", tile_dims=(1, 350), dither_seed=10)
    with pytest.raises(OSError, match="another image"):
        open_image(other, index=index)
    good = index.read_bytes()

    def read(tile):
        open_image(path, index=index).cutouts([[tile, 0]], 1, 350)

    for at in [*range(0, len(good), 97), len(good) - 1]:
        if (at - 64) // 8 == 7:
            continue  # the entry of a tile that has no states
        for bad in good[:at] + bytes([good[at] ^ 1]) + good[at + 1 :], good[:at]:
            index.write_bytes(bad)
            with pytest.raises(OSError):
                open_image(path, index=index).cutouts([[0, 0]], 100, 350)
    # Damage concerns only the tiles that it hits, and tiles cannot be exchanged.
    entry = [slice(64 + 8 * tile, 72 + 8 * tile) for tile in range(100)]
    bad = bytearray(good)
    bad[entry[20]], bad[entry[21]] = good[entry[21]], good[entry[20]]
    index.write_bytes(bad)
    read(19)
    read(23)
    for tile in 20, 21, 22:
        with pytest.raises(OSError, match=f"tile {tile}"):
            read(tile)


def test_the_index_file_is_what_its_description_says(path, tmp_path):
    """A reader that knows nothing but rust/docs/index-format.md."""

    def checksum(start, data):
        lanes, total = [start] * 4, len(data)
        data = data + bytes(-total % 32)

        def step(value, word):
            value = (value ^ word) * 0x9E3779B97F4A7C15 % 2**64
            return (value << 32 | value >> 32) % 2**64

        for i, (word,) in enumerate(struct.iter_unpack("<Q", data)):
            lanes[i % 4] = step(lanes[i % 4], word)
        return functools.reduce(step, lanes, total)

    def numbers(data):
        number = shift = 0
        for byte in data:
            number |= (byte & 127) << shift
            shift += 7
            if byte < 128:
                yield (number >> 1) ^ -(number & 1)
                number = shift = 0

    image = open_image(path)
    image.save_index(tmp_path / "index")
    data, file = (tmp_path / "index").read_bytes(), path.read_bytes()
    name, size, start, end, fingerprint, hdu, cell_px, check = struct.unpack("<8s7Q", data[:64])
    assert (name, size, hdu, cell_px, check) == (b"BLCELLS\2", len(file), 1, 64, checksum(0, data[:56]))
    assert file[start:].startswith(b"XTENSION") and fingerprint == checksum(0, file[start:end])
    first = 0
    for tile, (last, check) in enumerate(struct.iter_unpack("<2I", data[64 : 64 + 8 * 100])):
        packed = data[864 + first : 864 + last]
        first = last
        assert check == checksum(tile, packed) % 2**32
        if tile == 7:
            assert not packed
            continue
        pixel, *steps = numbers(packed)
        lengths = np.cumsum(steps[::2])
        states = np.stack([32 + np.cumsum([0, *lengths]), np.cumsum([pixel, *steps[1::2]])], axis=1)
        assert (states.astype(np.uint32) == a_tile(image, tile)[2]).all()


SLOW_READS = """
    #define _GNU_SOURCE
    #include <dlfcn.h>
    #include <errno.h>
    #include <fcntl.h>
    #include <stdarg.h>
    #include <stdlib.h>
    #include <sys/uio.h>
    #include <unistd.h>
    ssize_t pread64(int file, void *to, size_t n, off64_t at) {
        ssize_t (*read)(int, void *, size_t, off64_t) = dlsym(RTLD_NEXT, "pread64");
        /* With a single byte, torchfits waits for whoever writes to a new file. The page cache has it then. */
        if (getenv("SLOW") && n > 1) usleep(100000);
        return read(file, to, n, at);
    }
    /* The page cache has nothing of the file, whoever asks, and with whatever call, and there is no way past it. */
    int open64(const char *path, int flags, ...) {
        int (*open)(const char *, int, ...) = dlsym(RTLD_NEXT, "open64");
        va_list all;
        va_start(all, flags);
        int mode = va_arg(all, int);
        va_end(all);
        return flags & O_DIRECT ? (errno = EINVAL, -1) : open(path, flags, mode);
    }
    ssize_t preadv2(int file, const struct iovec *to, int n, off_t at, int flags) {
        ssize_t (*read)(int, const struct iovec *, int, off_t, int) = dlsym(RTLD_NEXT, "preadv2");
        if (getenv("SLOW") && flags & RWF_NOWAIT) return errno = EAGAIN, -1;
        return read(file, to, n, at, flags);
    }
    long syscall(long number, ...) {
        long (*call)(long, ...) = dlsym(RTLD_NEXT, "syscall"), a[6];
        const long cachestat = 451;
        if (getenv("SLOW") && number == cachestat) return errno = EOPNOTSUPP, -1;
        va_list all;
        va_start(all, number);
        for (int i = 0; i < 6; i++) a[i] = va_arg(all, long);
        va_end(all);
        return call(number, a[0], a[1], a[2], a[3], a[4], a[5]);
    }
"""
COUNT_ROUND_TRIPS = """
import functools, os, sys, time
import numpy as np
import torchfits

open_image = functools.partial(torchfits.open_image, framework="numpy")

def count(work):
    os.environ["SLOW"] = "1"
    start = time.perf_counter()
    result = work()
    trips.append(int((time.perf_counter() - start) / 0.1))
    del os.environ["SLOW"]
    return result

path, index = sys.argv[1:]
corners = np.random.default_rng(1).integers(0, (2900, 900), (64, 2))
expected = open_image(path).cutouts(corners, 64, 64)
for index in None, index:
    for threads in 1, 4:
        trips = []
        image = count(lambda: open_image(path, index=index, keep=False))
        count(lambda: image.cutouts(corners[:1], 64, 64, threads=threads))
        count(lambda: image.cutouts(corners, 64, 64, threads=threads))
        image = open_image(path, index=index, keep=False)
        assert (count(lambda: image.cutouts(corners, 64, 64, threads=threads)) == expected).all()
        print(*trips)
"""


@pytest.mark.skipif(shutil.which("cc") is None or sys.platform != "linux", reason="needs a C compiler and Linux")
def test_few_round_trips_on_slow_storage(quick_disk, tmp_path):
    """Every read takes 0.1 s: to open, for one cutout, for 64 of them, and for 64 when `open` found a fast file."""
    path, index, library = (str(tmp_path / name) for name in ("image.fits", "index", "slow.so"))
    data = np.random.default_rng(3).normal(0, 1000, (3000, 1000)).astype(np.int16)
    fitsio.write(path, data, compress="RICE_1", tile_dims=(1, 1000))
    open_image(path).save_index(index)
    subprocess.run(["cc", "-shared", "-fPIC", "-xc", "-o", library, "-"], input=SLOW_READS, text=True, check=True)
    command = [sys.executable, "-c", COUNT_ROUND_TRIPS, path, index]
    done = subprocess.run(command, env=os.environ | {"LD_PRELOAD": library}, capture_output=True, text=True, check=True)
    assert done.stdout.splitlines() == ["1 1 1 2"] * 2 + ["2 1 1 4"] * 2


def test_images_can_be_read_in_any_order_by_many_threads(path, tmp_path):
    expected = cfitsio(path, 1)
    open_image(path).save_index(tmp_path / "index")
    for index in None, tmp_path / "index":
        for _ in range(20):
            image = open_image(path, index=index, gap=0)

            def read(seed, image=image):
                check_cutouts(np.random.default_rng(seed), image, expected, n=2)

            with ThreadPoolExecutor(4) as pool:
                list(pool.map(read, range(8)))


WITH_THREADS = """
import resource, sys, torchfits, numpy as np
images = [
    lambda keep=keep, path=path: torchfits.open_image(path, framework="numpy", keep=keep)
    for path in sys.argv[1:] for keep in (True, False)
]
expected = [image().read() for image in images]
in_use = int(open("/proc/self/statm").read().split()[0]) * resource.getpagesize()
resource.setrlimit(resource.RLIMIT_AS, (in_use + (1 << 30), -1))
for threads in None, 1, 3, 100, np.int64(1000), 2**31 - 1, 2**31, 2**40:
    for open_image, whole in zip(images, expected):
        height, width = whole.shape
        assert (open_image().read(threads=threads) == whole).all()
        both = open_image().cutouts([[0, 0], [1, 3]], height - 1, width - 3, threads=threads)
        assert (both[1] == whole[1:, 3:]).all()
        image = open_image()
        image.build_index(threads=threads)
        assert (image.cutouts([[5, 6]], 7, 8, threads=threads) == whole[5:12, 6:14]).all()
for threads in 0, -1, 1.0, "2", 1 << 63:
    image = images[0]()
    for ask in image.read, image.build_index, lambda threads: image.cutouts([[0, 0]], 1, 1, threads=threads):
        try:
            ask(threads=threads)
        except ValueError as error:
            assert str(error) == f"threads should be a whole number from 1 on, and not {threads!r}"
        else:
            raise AssertionError(threads)
"""


@pytest.mark.skipif(sys.platform != "linux", reason="it finds out its memory from /proc")
def test_any_number_of_threads_can_be_asked_for(quick_disk, tmp_path):
    """There are never more than cores, and nobody makes room for more.

    Without the setting, `malloc` reserves 64 MiB of addresses or more for each thread, and there are computers with
    hundreds of cores.
    """
    pixels, paths = np.random.default_rng(1).integers(-99, 99, (1100, 1000), "i2"), []
    for tile in None, (1, 1000), pixels.shape:
        paths.append(tmp_path / f"{len(paths)}.fits")
        fitsio.write(paths[-1], pixels, compress=tile and "RICE_1", tile_dims=tile)
    few_arenas = os.environ | {"MALLOC_ARENA_MAX": "1"}
    subprocess.run([sys.executable, "-P", "-c", WITH_THREADS, *paths], env=few_arenas, check=True, timeout=60)


@pytest.mark.skipif(sys.platform != "linux", reason="it finds the mapped files in /proc")
@pytest.mark.parametrize("compress", [None, "RICE"])
def test_an_image_in_the_page_cache_is_mapped(compress, quick_disk, tmp_path):
    core.library().bl_keep_unpacked(0)
    rng, path = np.random.default_rng(3), tmp_path / "image.fits"
    pixels = rng.integers(0, 99, (300, 1000), "i2")
    fitsio.write(path, pixels, compress=compress)
    image, expected = open_image(path), pixels.astype("f4")
    for _ in range(100):  # on a busy machine, the page cache can look like a disk for a moment
        check_cutouts(rng, image, expected, n=3)
        if str(path) in Path("/proc/self/maps").read_text():
            break
    else:
        pytest.fail("it is never mapped")
    check_cutouts(rng, image, expected, n=3)
    os.truncate(path, os.path.getsize(path) - 2880)
    with pytest.raises(OSError, match="another program has written to the file"):
        image.cutouts([[0, 0]], 64, 64)


def test_no_more_pixels_stay_unpacked_than_somebody_allows(tmp_path):
    """Those that do are still there after somebody has destroyed the bytes from which they came."""
    pixels = np.arange(8, dtype="i4").repeat(1 << 16).reshape(8 << 8, 1 << 8)
    fitsio.write(tmp_path / "image.fits", pixels, compress="GZIP_1", tile_dims=(1 << 8, 1 << 8))
    file = (tmp_path / "image.fits").read_bytes()
    first = file.index(b"\x1f\x8b\x08")  # with which gzip begins

    def is_there(image, tile):
        try:
            return image.cutouts([(256 * tile, 5)], 4, 4)[0, 0, 0] == tile
        except OSError:
            return False

    for limit, count in ((1 << 30, 8), (600_000, 2), (0, 0)):  # a tile has 262,144 bytes
        torchfits.image.keep_unpacked(limit)
        content = bytearray(file)
        image = open_image(content)
        assert all(is_there(image, tile) for tile in [*range(8)] * 3)
        content[first:] = b"\xff" * (len(content) - first)
        assert [is_there(image, tile) for tile in range(8)] == [tile >= 8 - count for tile in range(8)]
        torchfits.image.keep_unpacked(0)
        assert not is_there(image, 7)
    for wrong in -1, 0.5, "1":
        with pytest.raises(ValueError, match="^bytes should be a whole number from 0 on, and not "):
            torchfits.image.keep_unpacked(wrong)


def test_no_byte_follows_the_last_pixel(tmp_path):
    """Neither in the file nor in its last page."""
    pixels = np.random.default_rng(4).integers(0, 256, (63, 2880), "u1")
    fits.PrimaryHDU(pixels).writeto(tmp_path / "image.fits")
    assert os.path.getsize(tmp_path / "image.fits") % 4096 == 0
    image = open_image(tmp_path / "image.fits")
    for _ in range(3):
        assert (image.cutouts([[0, 0]], 63, 2880)[0] == pixels).all()


def test_an_image_can_be_sent_to_another_process(path):
    image = open_image(path, cell_px=128, keep=False)
    copy = pickle.loads(pickle.dumps(image))
    assert (copy.hdu, copy.shape, copy.cell_px) == (image.hdu, image.shape, 128)
    check_cutouts(np.random.default_rng(1), copy, cfitsio(path, 1), n=2)


@pytest.fixture(params=[None, "RICE", "GZIP"])
def versions(request, tmp_path):
    """The pixels and the bytes of three files. If they are compressed, their tiles have other sizes and places."""
    rng, path, made = np.random.default_rng(5), tmp_path / "version.fits", []
    for spread in 3, 300, 30:
        pixels = rng.normal(0, spread, (200, 300)).astype("i2")
        fitsio.write(path, pixels, compress=request.param, clobber=True)
        made.append((pixels.astype("f4"), path.read_bytes()))
    return made


def test_an_image_stays_open_when_the_process_goes_to_another_folder(path, tmp_path, monkeypatch):
    """Its files are opened again in other processes, and the index after another program has written to the image."""
    (tmp_path / "other").mkdir()
    monkeypatch.chdir(path.parent)
    open_image(path.name).save_index("index")
    image, expected = open_image(Path(path.name), index="index"), cfitsio(path, 1)
    monkeypatch.chdir(tmp_path / "other")
    path.touch()
    for one in image, pickle.loads(pickle.dumps(image)):
        check_cutouts(np.random.default_rng(1), one, expected, n=2)


def test_an_open_image_follows_its_file(versions, tmp_path):
    rng, path, image = np.random.default_rng(6), tmp_path / "image.fits", None
    for expected, content in versions:
        path.write_bytes(content)
        image = image or open_image(path)
        for _ in range(3):
            check_cutouts(rng, image, expected, n=3)
        path.chmod(0o600)  # the system tells of this in the same way
        check_cutouts(rng, image, expected, n=3)
    # A new file that gets the name of the old one does not concern whoever has the old one open.
    (tmp_path / "new.fits").write_bytes(versions[0][1])
    (tmp_path / "new.fits").replace(path)
    check_cutouts(rng, image, expected, n=3)


def test_an_image_can_move_within_its_file(tmp_path):
    """Somebody gives an HDU before it more cards."""
    path, images = tmp_path / "images.fits", np.random.default_rng(5).integers(0, 99, (3, 50, 60), "i2")
    contents = []
    for cards in 0, 50:
        with fitsio.FITS(path, "rw", clobber=True) as file:
            for image in images:
                file.write(image, header=[{"name": f"KEY{i}", "value": i} for i in range(cards)])
        contents.append(path.read_bytes())
    path.write_bytes(contents[0])
    with fits.open(path) as file:
        header = file[2].fileinfo()["hdrLoc"]
    image = open_image(path, hdu=2, header=header)
    for content in contents[::-1]:
        path.write_bytes(content)
        assert (image.read() == images[2]).all()


def test_an_index_is_about_one_version_of_a_file(versions, tmp_path):
    rng, path, index = np.random.default_rng(6), tmp_path / "image.fits", tmp_path / "index"
    path.write_bytes(versions[0][1])
    image = open_image(path)
    for expected, content in versions[1:]:
        path.write_bytes(content)
        image.save_index(index)
        fast = open_image(path, index=index)
        check_cutouts(rng, fast, expected, n=3)
    path.write_bytes(versions[0][1])
    if len(versions[0][1]) != len(content):  # without compression, the index holds nothing that could be wrong
        with pytest.raises(OSError, match="belongs to another image"):
            fast.read()


@pytest.mark.parametrize(
    "other",
    [
        {"shape": (61, 50)},
        {"dtype": "i4"},
        {"tile_dims": (10, 60)},
        {"compress": None},
        {"header": {"BSCALE": 2.5}},
    ],
    ids=lambda other: next(iter(other)),
)
def test_an_image_of_another_kind_is_an_error(other, tmp_path):
    """Whoever has opened the image knows its shape, its type and its tiles."""
    path, usual = tmp_path / "image.fits", {"shape": (50, 61), "dtype": "i2", "tile_dims": (1, 61), "compress": "RICE"}
    contents = []
    for how in usual | other, usual:
        how, header = {name: value for name, value in how.items() if name != "header"}, how.get("header")
        pixels = np.arange(3050).reshape(how.pop("shape")).astype(how.pop("dtype"))
        if how["compress"] is None:
            how = {}
            fitsio.write(path, None, clobber=True)
        fitsio.write(path, pixels, header=header, clobber=bool(how), **how)
        contents.append(path.read_bytes())
    image, others = open_image(path), None
    for _ in range(2):
        path.write_bytes(contents[0])
        for read in image.read, lambda: image.cutouts([[2, 3]], 9, 9), image.build_index:
            with pytest.raises(OSError, match="put another image into the file"):
                read()
        others = others or open_image(path)
        assert others.read().size == 3050
        path.write_bytes(contents[1])
        assert (image.read() == pixels).all()


def test_who_knows_the_tiles_of_an_image_hears_of_changes(path):
    image, times = open_image(path), iter(range(1, 100))

    def touch():
        os.utime(path, (0, next(times)))

    touch()
    known = a_tile(image, 3)
    expected = image.read()
    touch()
    for ask in lambda: a_tile(image, 3), image.read, lambda: a_tile(image, 4):
        with pytest.raises(OSError, match="its tiles"):
            ask()
    again = open_image(path)
    assert same_bits(again.read(), expected).all()
    assert all(np.array_equal(old, new) for old, new in zip(known, a_tile(again, 3)))


def test_who_knows_the_tiles_of_a_new_image_hears_of_changes(path):
    """Even if the next change comes at once, and has the same time."""
    content = path.read_bytes()
    with open(path, "r+b", 0) as file:
        for _ in range(5):
            image = open_image(path)
            os.pwrite(file.fileno(), content, 0)
            a_tile(image, 3)
            os.pwrite(file.fileno(), content, 0)
            with pytest.raises(OSError, match="its tiles"):
                image.read()


def test_damage_in_a_tile_concerns_nobody_else(path, tmp_path):
    good = open_image(path)
    good.save_index(tmp_path / "index")
    stream, data = a_tile(good, 50)[1].tobytes()[:-PADDING], bytearray(path.read_bytes())
    at, size = data.find(stream), len(stream)
    data[at + 4 : at + size] = b"\xff" * (size - 4)
    (tmp_path / "bad.fits").write_bytes(data)
    for index in None, tmp_path / "index":
        image = open_image(tmp_path / "bad.fits", index=index)
        for _ in range(2):
            for rows in slice(0, 50), slice(51, 100):
                corner, height = [[rows.start, 0]], rows.stop - rows.start
                assert same_bits(image.cutouts(corner, height, 350), good.cutouts(corner, height, 350)).all()
            with pytest.raises(OSError, match="tile 50"):
                image.cutouts([[40, 0]], 20, 350)
    with pytest.raises(OSError, match="tile 50"):
        open_image(tmp_path / "bad.fits").build_index(threads=2)


@pytest.mark.parametrize("row", [b"\0" * 8, b"\x7f" * 8, b"\0\0\0\1" * 2], ids=["empty", "too far", "too short"])
def test_a_damaged_row_of_the_table_concerns_nobody_else(row, path, tmp_path):
    good, data = open_image(path), bytearray(path.read_bytes())
    with fits.open(path, disable_image_compression=True) as file:
        table, row_size = file[1].fileinfo()["datLoc"], file[1].header["NAXIS1"]
    data[table + 50 * row_size : table + 50 * row_size + 8] = row
    (tmp_path / "bad.fits").write_bytes(data)
    image = open_image(tmp_path / "bad.fits")
    for _ in range(2):
        for rows in slice(0, 50), slice(51, 100):
            corner, height = [[rows.start, 0]], rows.stop - rows.start
            assert same_bits(image.cutouts(corner, height, 350), good.cutouts(corner, height, 350)).all()
        for broken in lambda: image.cutouts([[50, 0]], 1, 9), lambda: a_tile(image, 50), image.build_index:
            with pytest.raises(OSError, match="tile 50: "):
                broken()
    data[table : table + 100 * row_size] = bytes(100 * row_size)
    (tmp_path / "bad.fits").write_bytes(data)
    with pytest.raises(OSError, match="tile 0: "):
        open_image(tmp_path / "bad.fits")


def test_errors_name_the_image(path, tmp_path):
    """Somebody who reads thousands of files has to know which one is damaged."""
    data, stream = bytearray(path.read_bytes()), a_tile(open_image(path), 50)[1].tobytes()[:-PADDING]
    at = data.find(stream) + 4
    data[at : at + len(stream) - 4] = b"\xff" * (len(stream) - 4)
    bad = tmp_path / "bad.fits"
    bad.write_bytes(data)
    with open(bad, "rb") as file:
        for source, name in (bad, f"{bad}, HDU 1: "), (file, "HDU 1: "), (bytes(data), "HDU 1: "):
            for ask in (
                open_image(source).read,
                open_image(source).build_index,
                functools.partial(open_image(source).explain, [[40, 0]], 20, 350),
                functools.partial(a_tile, open_image(source), 50),
            ):
                with pytest.raises(OSError, match=f"^{name}tile 50: the compressed data are damaged"):
                    ask()


def test_an_index_that_is_older_than_the_image_says_so(tmp_path):
    """RICE_1 stores noise as it is. So the tables of two such images are the same, and only the tiles differ."""
    path, index, rng = tmp_path / "image.fits", tmp_path / "index", np.random.default_rng(1)
    for _ in range(2):
        path.unlink(missing_ok=True)
        fitsio.write(path, rng.integers(-(1 << 15), 1 << 15, (4, 512), "i2"), compress="RICE_1", tile_dims=(1, 512))
        if not index.exists():
            open_image(path).save_index(index)
    text = (
        rf"{path}, HDU 1: the index {index}: tile \d, cell \d: it does not end where the index says\. It may be older"
    )
    with pytest.raises(OSError, match=text):
        open_image(path, index=index).cutouts([[0, 100]], 4, 100)


def test_explain_counts_what_is_needed(path):
    image = open_image(path, cell_px=64, gap=0)
    assert image.explain([[10, 64]], 20, 64) | {"bytes": 0} == {
        "bytes": 0,
        "requests": 20,
        "cells": 20,
        "decoded_per_wanted": 1,
    }
    # Half a cell further, every row needs two cells. A second cutout in the same cells is free.
    assert image.explain([[10, 32]], 20, 64)["cells"] == 40
    assert image.explain([[10, 32], [15, 40]], 15, 64) == image.explain([[10, 32]], 20, 64) | {
        "decoded_per_wanted": 4 / 3
    }
    # The last cell of a row has 30 pixels.
    assert image.explain([[10, 320]], 1, 30)["decoded_per_wanted"] == 1
    # The rows follow each other in the file. Only the first pixel of each is not needed, because the index has it.
    everything = open_image(path, gap=4).explain([[0, 0]], *image.shape)
    assert everything["requests"] == 1 and everything["decoded_per_wanted"] == 1


def test_out_is_filled_in_place(path):
    image, corners = open_image(path), np.array([[3, 4], [90, 200]])
    out = np.zeros((2, 5, 6), np.float32)
    assert image.cutouts(corners, 5, 6, out=out) is out
    assert same_bits(out, image.cutouts(corners, 5, 6)).all()
    unaligned = np.zeros(out.nbytes + 1, np.uint8)[1:].view(np.float32).reshape(out.shape)
    for wrong in out.astype(np.float64), out[:1], out[:, ::-1], np.broadcast_to(out[:1], out.shape), unaligned:
        with pytest.raises(ValueError, match="out should be|not aligned"):
            image.cutouts(corners, 5, 6, out=wrong)


def test_corners_can_be_any_integers(path):
    image, corners = open_image(path), np.array([[3, 4], [90, 200]])
    expected = image.cutouts(corners, 5, 6)
    unaligned = np.zeros(corners.nbytes + 1, np.uint8)[1:].view(np.int64).reshape(corners.shape)
    unaligned[:] = corners
    twice = np.repeat(corners, 2, axis=1)
    for same in corners.tolist(), corners.astype(">i4"), corners.astype(np.uint8), twice[:, ::2], unaligned:
        assert same_bits(image.cutouts(same, 5, 6), expected).all()


def row(pixels):
    """A FITS file with one axis, which can have the length 0."""
    cards = "SIMPLE  =                    T", "BITPIX  = 8", "NAXIS   = 1", f"NAXIS1  = {len(pixels)}", "END"
    return "".join(card.ljust(80) for card in cards).ljust(2880).encode() + pixels + bytes(-len(pixels) % 2880)


def test_mistakes_have_clear_errors(path, tmp_path):
    image = open_image(path)
    assert image.cutouts([], 5, 5).shape == (0, 5, 5)
    for corner in [-1, 0], [0, -1], [96, 0], [0, 346], [2**62, 0]:
        with pytest.raises(ValueError, match="reaches out of the image"):
            image.cutouts([corner], 5, 5)
    for size, text in (
        ((0, 5), "have none$"),
        ((5, 0), "have none$"),
        ((101, 5), "do not fit"),
        ((5, 351), "do not fit"),
    ):
        with pytest.raises(ValueError, match=text):
            image.cutouts([[0, 0]], *size)
    with pytest.raises(FileNotFoundError):
        open_image(tmp_path / "nothing.fits")
    # It has nothing but a header, as the first HDU often does.
    with pytest.raises(OSError, match=r"HDU 0 has no pixels\. The HDUs are 0: no pixels, 1: an image of 100 x 350"):
        open_image(path, hdu=0)
    with pytest.raises(OSError, match="2 HDUs"):
        open_image(path, hdu=2)
    (tmp_path / "other.fits").write_bytes(path.read_bytes().replace(b"RICE_1  ", b"LZMA_1  "))
    with pytest.raises(OSError, match="LZMA_1"):
        open_image(tmp_path / "other.fits")


def test_errors_say_what_is_needed_and_what_came(path, tmp_path):
    """Each of them says which argument is meant."""
    number, stack = "should be a whole number from 0 on, and not", r"\. np\.stack\(\(rows, columns\), axis=1\) makes "
    image, one = open_image(path), [(0, 0)]
    for argument, wrong, text in (
        ("hdu", -1, 'a name, or a name and a version as in \\("SCI", 2\\), and not -1$'),
        ("hdu", (1, 2), r"and not \(1, 2\)$"),
        ("hdu", ("SCI", 1.5), "^the version of an HDU should be a whole number"),
        ("hdu", "SCI\0", r"and not 'SCI\\x00'$"),
        ("cell_px", 50, "^cell_px = 50 is not a multiple of 32"),
        ("cell_px", 6.4, f"^cell_px {number} 6.4$"),
        ("readers", -1, f"^readers {number} -1$"),
        ("gap", "1", f"^gap {number} '1'$"),
        ("header", 1 << 64, f"^header {number} {1 << 64}$"),
        ("keep", "no", "^keep should be True or False, and not 'no'$"),
        ("index", 5, "^index should be the name of a file, and not 5$"),
        ("index", "a\0b", r"^index should be the name of a file without null characters, and not 'a\\x00b'$"),
        ("framework", 5, "^framework should be a module or its name, and not 5$"),
    ):
        with pytest.raises((TypeError, ValueError), match=text):
            open_image(path, **{argument: wrong})
    for wrong in 5, None, [1.5], io.StringIO("SIMPLE"), io.BufferedIOBase():
        with pytest.raises(TypeError, match="^path should be the name of a file, a file that is open, or the bytes of"):
            open_image(wrong)
    with tarfile.open(tmp_path / "images.tar", "w") as archive:
        archive.add(path, "image.fits")
    with tarfile.open(tmp_path / "images.tar") as archive:
        member = archive.extractfile("image.fits")
        for read in open_image, torchfits.image.info:
            with pytest.raises(TypeError, match=r"which has no descriptor\. Its `read\(\)` gives the bytes$"):
                read(member)
        assert open_image(member.read()).shape == image.shape
    with pytest.raises(ValueError, match="^path should be the name of a file without null characters, and not "):
        open_image(f"{path}\0.old")
    for corners, text in (
        ([1, 2], r"and not \[1, 2\]$"),
        ([[1.0, 2.0]], r"but corners\[0\] is \[1.0, 2.0\]$"),
        ([(1, 2), (3, 4), (5, 6, 7)], r"but corners\[2\] is \(5, 6, 7\)$"),
        ([[], []], r"but corners\[0\] is \[\]\."),
        ([(0, 1 << 70)], r"but corners\[0\] is \(0, "),
        (([1, 2, 3], [4, 5, 6]), rf"but corners\[0\] is \[1, 2, 3\]{stack}"),
        (np.zeros((2, 3), "i8"), rf"and not int64 of shape \(2, 3\){stack}"),
        (np.nonzero(np.eye(3)), "and not a tuple with an array for each axis, "),
        (np.zeros((3, 2)), r"and not float64 of shape \(3, 2\)$"),
        (np.zeros((3, 2), "?"), r"and not bool of shape \(3, 2\)$"),
        (None, "and not None$"),
    ):
        with pytest.raises(ValueError, match=rf"^corners should be integers of shape \(n, 2\), {text}"):
            image.cutouts(corners, 5, 5)
    for call, text in (
        (lambda: image.cutouts(one, 5.5, 5), f"^height {number} 5.5$"),
        (lambda: image.cutouts(one, 5, "5"), f"^width {number} '5'$"),
        (lambda: image.cutouts(one, 5, 5, dtype="i2"), "^dtype should be one of uint8, .* float64, and not i2$"),
        (
            lambda: image.cutouts(one, 5, 5, dtype="uint8"),
            "^this image can be read as float32 or float64, and not as uint8$",
        ),
        (
            lambda: image.read((0, 0, 0), (5, 5)),
            r"^start should be integers of shape \(2,\) or \(n, 2\), and not \(0, 0",
        ),
        (
            lambda: image.read(np.nonzero(np.eye(2)), (5, 5)),
            "^start should be .* and not a tuple with an array for each ",
        ),
        (lambda: image.read(one), "^boxes with many starts need a shape$"),
        (lambda: image.save_index(f"{path}\0.index"), "^path should be the name of a file without null characters, "),
        (lambda: image.read(None, 5), "^shape should have 2 whole numbers, one for each axis of the image, and not 5$"),
        (lambda: image.read(None, (5,)), r"^shape should have 2 whole numbers, .* and not \(5,\)$"),
        (lambda: image.read(None, (5, 0.5)), rf"^shape\[1\] {number} 0.5$"),
        (
            lambda: open_image(row(b""), hdu=0).cutouts(one, 5, 5),
            r"^cutouts need an image with two .* of shape \(0,\)$",
        ),
    ):
        with pytest.raises(ValueError, match=text):
            call()


@pytest.mark.parametrize("framework", ["numpy", "torch", None])
def test_a_side_that_is_much_too_long_is_no_question_of_memory(framework, path):
    image, one = torchfits.open_image(path, framework=framework), [(0, 0)]
    for side in 1 << 30, 1 << 50:
        for read, *arguments in (image.cutouts, one, 5, side), (image.read, None, (5, side)):
            with pytest.raises(ValueError, match=f"^boxes of 5 x {side} pixels do not fit into an image of 100 x 350"):
                read(*arguments)
        with pytest.raises((MemoryError, RuntimeError, ValueError), match="llocat|room|memory|overflow|too big"):
            image.cutouts(one * 9, side, side, fill=0)


def test_a_part_without_a_shape_begins_in_the_image(path):
    image = open_image(path)
    pixels = image.read()
    assert same_bits(image.read((99, 340)), pixels[99:, 340:]).all()
    assert same_bits(image.read((-1, 340), fill=0)[1:], pixels[:, 340:]).all()
    for start, more in ((-1, 0), {}), ((0, 350), {}), ((100, 0), {"fill": 0}):
        with pytest.raises(ValueError, match=re.escape(f"start should be a pixel of {image}, and not {start}") + "$"):
            image.read(start, **more)
    assert open_image(row(b""), hdu=0).read().shape == open_image(row(b""), hdu=0).read([0]).shape == (0,)


def test_an_image_can_be_closed(path, tmp_path):
    descriptors = Path("/proc/self/fd")

    def is_held():
        return any(os.path.realpath(file) == os.path.realpath(path) for file in descriptors.iterdir())

    corners, image = [(0, 0)], open_image(path)
    with image as same:
        assert same is image and (not descriptors.exists() or is_held())
        assert image.cutouts(corners, 5, 5).shape == (1, 5, 5)
    assert not (descriptors.exists() and is_held())
    for use in (
        lambda: image.cutouts(corners, 5, 5),
        lambda: image.cutouts(corners, 5, 5, fill=0),
        lambda: image.read(),
        lambda: image.explain(corners, 5, 5),
        lambda: image.build_index(),
        lambda: image.save_index(tmp_path / "index"),
        lambda: pickle.dumps(image),
        lambda: image.__enter__(),
    ):
        with pytest.raises(ValueError, match="^the image is closed$"):
            use()
    image.close()
    assert image.shape == (100, 350) and image.dtype == np.float32


def test_a_call_of_another_thread_ends_before_an_image_closes(path):
    """Nobody has to wait for the others before they call `close`."""
    expected = open_image(path).read()

    def read(image, has_begun):
        for _ in range(10_000):
            try:
                pixels = image.read()
            except ValueError as error:
                return str(error)
            assert (pixels == expected).all()
            has_begun.set()

    with ThreadPoolExecutor(3) as pool:
        for _ in range(50):
            image, begun = open_image(path, keep=False), [threading.Event() for _ in range(3)]
            answers = [pool.submit(read, image, has_begun) for has_begun in begun]
            assert all(has_begun.wait(60) for has_begun in begun)
            image.close()
            assert [answer.result() for answer in answers] == ["the image is closed"] * 3


def test_an_image_says_what_it_is(path):
    image, name = open_image(path), re.escape(repr(str(path)))
    assert re.fullmatch(f"<torchfits.image.Image {name}, HDU 1: 100 x 350 float32, RICE_1>", repr(image))
    assert (image.compression, open_image(row(b"abc")).compression) == ("RICE_1", None)
    image.close()
    assert repr(image).endswith("RICE_1, closed>")
    assert repr(open_image(path.read_bytes())).startswith("<torchfits.image.Image b'SIMPLE")
    with path.open("rb") as file:
        assert repr(open_image(file)).startswith(f"<torchfits.image.Image {file.name!r}, HDU 1: ")


def test_the_scalar_kernel_goes_from_state_to_state(path):
    """With these functions of the C interface, others can make problems for `rice_cells` from any image."""
    image, lib = open_image(path, cell_px=64), core.library()
    n_px, stream, states = a_tile(image, 3)
    problem = np.zeros(5, CELL)  # the sixth and last cell has only 30 pixels
    problem["src"], problem["len"] = stream.ctypes.data, len(stream) - PADDING
    problem["bit"], problem["last"] = states[:5].T
    pixels, found = np.empty((5, 64), "i4"), np.empty((5, 2), "u4")
    lib.bl_rice_cells_scalar(
        problem.ctypes.data, 5, image.bytepix, image.block, 64, pixels.ctypes.data, found.ctypes.data
    )
    assert n_px == 350 and len(states) == 7 and (found == states[1:6]).all()
    assert (pixels[:, -1].astype("u4") == states[1:6, 1]).all()
    for tile in 7, 100, -1:  # one that is packed with GZIP, and two that are not there
        with pytest.raises(ValueError):
            a_tile(image, tile)


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
def test_other_kernels(path, tmp_path):
    """A kernel of another library is used, and it is not trusted."""
    (tmp_path / "kernels.c").write_text("""
        #include "torchfits.h"
        int32_t good(const bl_cell *cells, int64_t n, int32_t bytepix, int32_t block, int32_t n_px, int32_t *out,
                     bl_state *to) {
            return (uintptr_t)out % 64 ? -1 : bl_rice_cells_scalar(cells, n, bytepix, block, n_px, out, to);
        }
        int32_t wrong(const bl_cell *cells, int64_t n, int32_t bytepix, int32_t block, int32_t n_px, int32_t *out,
                      bl_state *to) {
            bl_rice_cells_scalar(cells, n, bytepix, block, n_px, out, to);
            to[n - 1].last ^= 1;
            return 0;
        }
        int32_t idle(const bl_cell *cells, int64_t n, int32_t bytepix, int32_t block, int32_t n_px, int32_t *out,
                     bl_state *to) { return 0; }
        int32_t one(const int32_t *in, int64_t n, const bl_scaling *how, float *out) {
            for (int64_t i = 0; i < n; i++) out[i] = 1;
            return 0;
        }
        int32_t two(const bl_box *boxes, int64_t n, int32_t flags, uint8_t *is_damaged) {
            is_damaged[0] = 0;
            for (int32_t i = 0; i < boxes->height * boxes->width; i++) boxes->out[i] = 2;
            return 0;
        }
    """)
    library, include = tmp_path / "kernels.so", Path(__file__).parents[2] / "rust/tiles/include"
    command = ["cc", "-shared", "-fPIC", f"-I{include}", "-o", library, tmp_path / "kernels.c", core.library()._name]
    subprocess.run(command, check=True)
    image = open_image(path, cell_px=64)
    expected = image.cutouts([[3, 100]], 64, 64)
    image.use("rice_cells", library, "good")
    assert same_bits(image.cutouts([[3, 100]], 64, 64), expected).all()
    for symbol in "wrong", "idle":
        image.use("rice_cells", library, symbol)
        with pytest.raises(OSError, match="tile 5, cell 2"):
            image.cutouts([[5, 128]], 1, 64)
        fresh = open_image(path)  # there is no index yet that could disagree
        fresh.use("rice_cells", library, symbol)
        with pytest.raises(OSError, match=r"tile (8|71): the compressed data are damaged"):
            fresh.cutouts([[8, 128]], 64, 64)
    image.use("rice_cells", library, "good")
    image.use("to_float32", library, "one")
    for _ in range(3):
        assert (image.cutouts([[10, 100]], 64, 64) == 1).all()
        path.touch()  # whoever writes to the file does not change the kernels

    fitsio.write(tmp_path / "mask.fits", np.zeros((50, 60), "i2"), compress="HCOMPRESS", tile_dims=(50, 60))
    mask = open_image(tmp_path / "mask.fits")
    mask.use("hcompress_boxes", library, "two")
    assert (mask.cutouts([[10, 20]], 30, 40) == 2).all()
    with pytest.raises(ValueError, match="one of rice_cells, to_float32, hcompress_boxes"):
        mask.use("image_cutouts", library, "two")
