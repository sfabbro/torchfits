"""What a process keeps, and how many threads it has, can have limits. No answer depends on them."""

import gzip

import numpy as np
import pytest

from test_tables import run_alone
from torchfits import _native


def test_limits(quick_disk, tmp_path):
    images = [np.arange(200 * 300, dtype="i4").reshape(200, 300) * (i + 1) for i in range(6)]
    for i, image in enumerate(images):
        path = tmp_path / f"{i}.fits"
        hdu = {"data": image, "_compression": {"tile_dims": [50, 50]}}
        _native.write_file(str(path), [hdu], algorithm="GZIP_1" if i % 2 else None)
        (tmp_path / f"{i}.fits.gz").write_bytes(gzip.compress(path.read_bytes(), 1))
    found = run_alone(
        """
import pathlib, time
import numpy as np
folder = pathlib.Path(sys.argv[1])

def read():
    \"\"\"All images and some parts of them, twice.\"\"\"
    for name in [*range(6)] * 2:
        right = np.arange(200 * 300, dtype="i4").reshape(200, 300) * (name + 1)
        for ending in ("fits", "fits.gz"):
            path = f"{folder}/{name}.{ending}"
            assert (np.asarray(_native.read_image(path, name % 2)) == right).all(), path
            part = np.asarray(_native.read_window(path, name % 2, 10, 20, 90, 70))
            assert (part == right[20:70, 10:90]).all(), path

# Nobody knows whether a file that is younger will change once more.
time.sleep(3.1)
read()
print(_native.open_files())
_native.forget_file(folder / "3.fits")
_native.forget_file(folder / "none")
print(_native.open_files())
for files, bytes, unpacked in [(2, None, 0), (0, None, 10**9), (5, 0, 1000), (2**40, 2**40, 0), (100, 10**8, 10**8)]:
    _native.keep_files(files, bytes)
    _native.keep_unpacked(unpacked)
    print(_native.open_files())
    read()
    print(_native.open_files())
_native.forget_all_files()
print(_native.open_files())

many = _native.threads()
print(_native.processors() >= many >= 1)
for limit in (1, 2, 1000, 0):
    _native.set_thread_limit(limit)
    print(_native.threads() == min(limit or many, many))
    read()
_native.set_threads(1000)
print(_native.threads() <= 64)
read()
""",
        tmp_path,
    )
    numbers = [int(line) for line in found if line.isdigit()]
    assert numbers[0] == 12, "all files stay open"
    assert numbers[1] == 11
    limits = [2, 0, 5, 2**40, 100]
    before, after = numbers[2:12:2], numbers[3:12:2]
    assert all(count <= limit for counts in (before, after) for count, limit in zip(counts, limits)), numbers
    assert after[-1] == 12 and numbers[-1] == 0
    assert [line for line in found if not line.isdigit()] == ["True"] * 6


def test_names_that_can_be_opened():
    for name in ("a.fits", "a.fits[2]", "a.fits[SCI,3]", "a.fits[1:5,*]", "a.fits[2][1:5,2:3]", "a b.fits", ""):
        _native.check_open_name(name)
    for name in ("a.fits[1][col A]", "a.fits(copy)[1]", "a.fits[bin X]", "a.fits[events][PI > 5]"):
        with pytest.raises(ValueError, match="a.fits"):
            _native.check_open_name(name)
