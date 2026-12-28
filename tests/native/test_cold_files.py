"""Files that the page cache does not have. That is how most files are read, but hardly ever those of a test, which has
just written them. From a disk, 1 MB or more go past the page cache then, into other memory and in another order."""

import ctypes as C
import mmap
import os
import sys
import time

import fitsio
import numpy as np
import pytest

import torchfits
from test_new_tables import Fixed, Ragged
from test_packed_tables import pack
from torchfits import _native

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="only Linux says what its page cache has")

SIZE = 9 << 20  # Ranges of at least 8 MB have a way of their own.
HEIGHT = 1000


def pages_in_memory(file):
    """How many pages of a file the page cache has."""
    with mmap.mmap(file.fileno(), 0, prot=mmap.PROT_READ) as pages:
        there, view = np.empty(-(-len(pages) // mmap.PAGESIZE), "u1"), np.frombuffer(pages, "u1")
        address, size = C.c_void_p(view.ctypes.data), C.c_size_t(len(pages))
        assert C.CDLL(None, use_errno=True).mincore(address, size, C.c_void_p(there.ctypes.data)) == 0
        del view
        return int((there & 1).sum())


def cool(path):
    """Take a file out of the page cache, or skip the test where nobody can."""
    _native.forget_file(path)  # Pages stay as long as somebody has them in a map.
    with open(path, "rb") as file:
        os.fsync(file.fileno())
        for _ in range(20):
            os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            if pages_in_memory(file) * 10 * mmap.PAGESIZE < os.path.getsize(path):
                return
            time.sleep(0.01)
    pytest.skip("this file system keeps files in the page cache")


def flat(found):
    """The arrays in whatever a function returns."""
    if isinstance(found, dict):
        found = list(found.values())
    if isinstance(found, (list, tuple)):
        return [array for part in found for array in flat(part)]
    return [np.asarray(found)]


def same(found, wanted):
    pairs = zip(flat(found), flat(wanted), strict=True)
    return all(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes() for a, b in pairs)


def check(path, reads):
    """Everybody gets the same from the disk as from the page cache, the first time and later."""
    for name, read in reads.items():
        wanted = read(str(path))
        assert flat(wanted)[0].size, f"{name} has read nothing"
        for turn in "the first time", "again", "after others had it":
            if turn != "again":
                cool(path)
            assert same(read(str(path)), wanted), f"{name}, {turn}"


def an_image(path, **options):
    return torchfits.open_image(path, framework="numpy", **options)


def reads_of_images(rng, shape, hdu):
    """All ways to read an image, and parts of it that are large enough."""
    height, width = shape
    x, y = width // 7, height // 9
    window, box = (x, y, width - x, height - 1), ((y, x), (height - 2 * y, width - x))
    few = np.stack([rng.integers(0, side - 100, 40) for side in (width, height)], axis=1)
    large = [(int(x), int(y)) for x, y in zip(rng.integers(0, width // 2, 6), rng.integers(0, height // 2, 6))]
    out = np.empty(shape, "f4")

    def read_blocks(path):
        reader = _native.ImageReader(path, hdu)
        return [reader.read(0, y, width, min(y + 170, height)) for y in range(0, height, 170)]

    def read_into(path):
        out[:] = 7
        an_image(path).read(out=out)
        return out.copy()

    return {
        "read_image": lambda path: _native.read_image(path, hdu),
        "read_image, raw": lambda path: _native.read_image(path, hdu, raw=True),
        "read_window": lambda path: _native.read_window(path, hdu, *window),
        "read_window, in blocks": read_blocks,
        "read_cutouts": lambda path: _native.read_cutouts(path, hdu, few, 100, 100),
        "read_cutouts, large": lambda path: _native.read_cutouts(path, hdu, large, width // 2, height // 2),
        "read_cutouts, one thread": lambda path: _native.read_cutouts(
            path, hdu, large, width // 2, height // 2, None, 1
        ),
        "read_stack": lambda path: _native.read_stack([path, path], hdu),
        "read_padded": lambda path: _native.read_padded([path, path], hdu)[0],
        "read_images": lambda path: _native.read_images([path], hdu),
        "torchfits.open_image": lambda path: an_image(path).read(),
        "torchfits.open_image, raw": lambda path: an_image(path).read(raw=True),
        "torchfits.open_image, float32": lambda path: an_image(path).read(dtype="float32"),
        "torchfits.open_image, float64, one thread": lambda path: an_image(path).read(dtype="float64", threads=1),
        "torchfits.open_image, a box": lambda path: an_image(path).read(*box),
        "torchfits.open_image, cutouts": lambda path: an_image(path).cutouts(few[:, ::-1], 100, 100),
        "torchfits.open_image, no memory": lambda path: an_image(path, keep=False).read(),
    }


@pytest.mark.parametrize("kind", ["u1", "i2", "u2", "i4", "i8", "f4", "f8"])
def test_images_without_compression(kind, tmp_path):
    rng, path, kind = np.random.default_rng(1), tmp_path / "image.fits", np.dtype(kind)
    pixels = rng.integers(0, 120, (HEIGHT, SIZE // HEIGHT // kind.itemsize)).astype(kind)
    fitsio.write(path, pixels)
    assert (np.asarray(_native.read_image(str(path), 0)) == pixels).all()
    check(path, reads_of_images(rng, pixels.shape, 0))


@pytest.mark.parametrize("codec", ["RICE_1", "GZIP_1", "GZIP_2", "HCOMPRESS_1", "PLIO_1"])
@pytest.mark.parametrize("kind", ["i2", "f4"])
def test_compressed_images(codec, kind, tmp_path):
    rng, path = np.random.default_rng(1), tmp_path / "image.fits"
    pixels = rng.integers(0, 4000, (HEIGHT, 1200)).astype(kind)
    options = {"dither_seed": 5, "qlevel": 1000} if kind == "f4" else {}
    fitsio.write(path, pixels, compress=codec, tile_dims=(16, 1200), **options)
    assert path.stat().st_size > 1 << 20
    check(path, reads_of_images(rng, pixels.shape, 1))


@pytest.mark.parametrize("is_packed", [False, True])
def test_tables(is_packed, tmp_path):
    rng, path, n = np.random.default_rng(1), tmp_path / "table.fits", 60_000
    starts = np.concatenate([[0], np.cumsum(rng.integers(0, 9, n))])
    columns = {
        "ID": np.arange(n, dtype="i4"),
        "RA": rng.random(n),
        "FLUX": rng.random((n, 5)).astype("f4"),
        "GOOD": rng.random(n) < 0.5,
        "NAME": Fixed(rng.integers(65, 91, (n, 8), "u1")),
        "COUNT": rng.integers(0, 60000, n).astype("u2"),
        "LIST": Ragged(rng.random(starts[-1]).astype("f4"), starts),
    }
    _native.write_table(str(path), columns)
    if is_packed:
        plain, path = path, tmp_path / "packed.fits"
        pack(plain, path, ["RICE_1", "GZIP_2", "GZIP_1", "GZIP_1", "GZIP_1", "RICE_1", "GZIP_2"], 9000)
    names = [name for name in columns if name != "LIST"]
    chosen, few = np.sort(rng.permutation(n)[: n // 2]), np.sort(rng.permutation(n)[:50])
    condition = ("and", ("cmp", "RA", "<", 0.9), ("cmp", "ID", ">", 100))
    ways = {
        "all": {},
        "one column": {"columns": ["RA"]},
        "arrays": {"columns": ["LIST"]},
        "a part": {"columns": names, "start": 5, "stop": n - 7},
        "half of the rows": {"rows": chosen},
        "few rows": {"rows": few},
        "a condition": {"where": condition},
    }

    def way(function, arguments):
        return lambda path: getattr(_native.Table(path, 1), function)(**arguments)

    reads = {name: way("read", arguments) for name, arguments in ways.items()}
    check(path, reads | {"the rows of a condition": way("find", {"where": condition})})
