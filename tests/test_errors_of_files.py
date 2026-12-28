"""One kind of trouble with a file gives one exception, whichever function meets it.

All of them are a ``TorchFitsError``. A file without permission was a bare
``RuntimeError`` in most readers and all writers of rows, and a packed file that is cut
off was one everywhere.
"""

from __future__ import annotations

import gzip
import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest

import torchfits
from torchfits import FITSFormatError, TorchFitsError, TruncatedFITSError


def pixels_of(path):
    with torchfits.open(path) as hdus:
        return hdus[0].to_tensor()


def pixels_of_image(path):
    with torchfits.open_image(path) as image:
        return image.read()


READERS = {
    "read": torchfits.read,
    "open": pixels_of,
    "open_image": pixels_of_image,
    "read_subset": lambda path: torchfits.read_subset(path, 0, 0, 0, 300, 300),
}
ANY = READERS | {
    "read_header": torchfits.read_header,
    "read_num_hdus": torchfits.read_num_hdus,
}
TABLES = {
    "table.read": torchfits.table.read,
    "table.read_torch": torchfits.table.read_torch,
    "table.scan": lambda path: list(torchfits.table.scan(path)),
}


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "image.fits"
    torchfits.write(str(path), np.zeros((300, 300), np.float32))
    return path


@pytest.mark.parametrize("name", READERS)
@pytest.mark.parametrize("is_packed", [False, True])
def test_a_file_that_ends_too_early(image, name, is_packed):
    whole = image.read_bytes()
    if is_packed:
        # Random bytes, so that the packed file is long enough to lose its end.
        rng = np.random.default_rng(1)
        whole = whole[:2880] + rng.bytes(360_000) + b"\0" * 2880
        packed = gzip.compress(whole)
        path = image.with_suffix(".fits.gz")
        path.write_bytes(packed[: len(packed) // 2])
    else:
        path = image
        path.write_bytes(whole[:50_000])
    with pytest.raises(TruncatedFITSError) as error:
        READERS[name](str(path))
    assert isinstance(error.value, (OSError, RuntimeError))
    assert path.name in str(error.value)


def damage(path):
    """Overwrite bytes in the middle of the data of the last HDU."""
    header = torchfits.read_header(str(path), 1, decompress=False)
    data = bytearray(path.read_bytes())
    places = [data.index(name) for name in (b"ZIMAGE", b"ZTABLE") if name in data]
    start = data.index(b"END" + b" " * 77, places[0]) // 2880 * 2880 + 2880
    heap = start + header["NAXIS1"] * header["NAXIS2"]
    data[heap + 20 : heap + 300] = b"\xff" * 280
    path.write_bytes(data)


@pytest.mark.parametrize("name", READERS)
def test_an_image_with_damaged_tiles(tmp_path, name):
    path = tmp_path / "tiles.fits"
    pixels = np.random.default_rng(1).integers(0, 9999, (300, 300)).astype("i2")
    torchfits.write(str(path), pixels, compress="GZIP_1")
    damage(path)
    read = {
        "read": lambda: torchfits.read(str(path)),
        "open": lambda: torchfits.open(str(path))[1].to_tensor(),
        "open_image": lambda: torchfits.open_image(str(path)).read(),
        "read_subset": lambda: torchfits.read_subset(str(path), 1, 0, 0, 300, 300),
    }[name]
    with pytest.raises(FITSFormatError, match="damaged|corrupt") as error:
        read()
    assert path.name in str(error.value)


@pytest.mark.parametrize("name", TABLES)
def test_a_table_with_damaged_tiles(tmp_path, name):
    path = tmp_path / "table.fits"
    numbers = np.random.default_rng(1).integers(0, 1 << 40, 5000)
    torchfits.table.write(str(path), {"X": numbers}, compress=True)
    TABLES[name](str(path))
    damage(path)
    with pytest.raises(FITSFormatError, match="corrupt") as error:
        TABLES[name](str(path))
    assert isinstance(error.value, ValueError)
    assert path.name in str(error.value)


@pytest.mark.parametrize("name", ANY)
def test_a_file_that_is_none(tmp_path, name):
    text = tmp_path / "text.fits"
    text.write_text("<html>404</html>")
    with pytest.raises(FITSFormatError, match=r"text\.fits"):
        ANY[name](str(text))
    with pytest.raises(FileNotFoundError, match=r"nothing\.fits") as error:
        ANY[name](str(tmp_path / "nothing.fits"))
    assert isinstance(error.value, TorchFitsError)


@pytest.mark.parametrize("name", ANY | TABLES)
def test_an_empty_name(name):
    with pytest.raises(ValueError):
        (ANY | TABLES)[name]("")


def test_the_index_of_an_image_can_be_missing(image, tmp_path):
    with pytest.raises(FileNotFoundError, match=r"the index .*none\.idx"):
        torchfits.open_image(str(image), index=str(tmp_path / "none.idx"))


# ``root`` may do anything, so that somebody else has to try.
WITHOUT_PERMISSION = """
import os, shutil, sys, tempfile
import numpy as np
import torchfits
from torchfits import table

def values(path):
    with torchfits.open(path) as hdus:
        return hdus[0].to_tensor()

def write_rows(path):
    with table.writer(path) as writer:
        writer.write({"X": np.arange(3)})

calls = {
    "read": lambda: torchfits.read("secret.fits"),
    "open": lambda: values("secret.fits"),
    "open_image": lambda: torchfits.open_image("secret.fits"),
    "read_header": lambda: torchfits.read_header("secret.fits"),
    "read_subset": lambda: torchfits.read_subset("secret.fits", 0, 0, 0, 2, 2),
    "read_num_hdus": lambda: torchfits.read_num_hdus("secret.fits"),
    "table.read": lambda: table.read("secret.fits"),
    "table.read_torch": lambda: table.read_torch("secret.fits"),
    "table.scan": lambda: list(table.scan("secret.fits")),
    "update_header": lambda: torchfits.update_header("image.fits", {"A": 1}),
    "write_subset": lambda: torchfits.write_subset(
        "image.fits", np.ones((1, 1), np.float32), (0, 0)
    ),
    "write_checksums": lambda: torchfits.write_checksums("image.fits"),
    "insert_hdu": lambda: torchfits.insert_hdu("image.fits", np.ones(3)),
    "append_rows": lambda: table.append_rows("table.fits", {"X": [1]}),
    "update_rows": lambda: table.update_rows("table.fits", {"X": [1]}, slice(0, 1)),
    "delete_rows": lambda: table.delete_rows("table.fits", slice(0, 1)),
    "insert_column": lambda: table.insert_column("table.fits", "Y", np.arange(4)),
    "rename_columns": lambda: table.rename_columns("table.fits", {"X": "Y"}),
    "write": lambda: torchfits.write("folder/new.fits", np.ones(3)),
    "table.write": lambda: table.write("folder/new.fits", {"X": [1]}),
    "table.writer": lambda: write_rows("folder/new.fits"),
}
if os.geteuid() == 0:
    # What a first call imports can lie where only root may read, so each has one before.
    with tempfile.TemporaryDirectory() as other:
        os.chdir(shutil.copytree(sys.argv[1], other + "/copy"))
        for do in calls.values():
            try:
                do()
            except Exception:
                pass
        os.chdir("/")
    os.setuid(65534)
    tempfile.tempdir = None  # that of root need not be for everybody
os.chdir(sys.argv[1])
for name, do in calls.items():
    try:
        do()
    except Exception as error:
        text = str(error)
        about = "secret.fits", "image.fits", "table.fits", "folder"
        is_named = any(part in text for part in about)
        kinds = PermissionError, RuntimeError, torchfits.TorchFitsError
        is_right = all(isinstance(error, kind) for kind in kinds)
        print(name, type(error).__name__, is_right and is_named)
    else:
        print(name, "has worked")
"""


@pytest.mark.skipif(sys.platform == "win32", reason="has other permissions")
def test_a_file_without_permission():
    # Others may not enter the folders of pytest.
    with tempfile.TemporaryDirectory() as folder:
        os.chmod(folder, 0o755)
        image, table, secret, inner = (
            os.path.join(folder, name)
            for name in ("image.fits", "table.fits", "secret.fits", "folder")
        )
        torchfits.write(image, np.zeros((4, 4), np.float32))
        torchfits.table.write(table, {"X": np.arange(4)})
        torchfits.table.write(secret, {"X": np.arange(4)})
        os.mkdir(inner)
        os.chmod(secret, 0)
        for path in (image, table):
            os.chmod(path, 0o444)
        os.chmod(inner, 0o555)
        child = subprocess.run(
            [sys.executable, "-c", WITHOUT_PERMISSION, folder],
            capture_output=True,
            text=True,
            env=os.environ | {"PYTHONPATH": os.pathsep.join(filter(None, sys.path))},
        )
        os.chmod(inner, 0o755)
    assert child.returncode == 0, child.stderr
    lines = child.stdout.splitlines()
    assert len(lines) == 21
    assert [
        line for line in lines if not line.endswith("FITSPermissionError True")
    ] == []
