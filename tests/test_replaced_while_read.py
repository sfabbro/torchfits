"""Files that another program replaces while threads read them by name.

Every read has to return one of the files as a whole: never the header of one
with the rows of another, or the HDU of another name.
"""

import os
import subprocess
import sys
import threading
import time

import pytest
import torch

import torchfits
from torchfits import _native

N_VERSIONS = 4
SECONDS = 0.5

# Gives one name to different files, 100,000 times a second or more, so that the
# same file often has it again before a read ends.
REPLACE = """
import itertools, os, random, shutil, sys
name, *files = sys.argv[1:]
# macOS can answer "Invalid argument" to a program that opens a symbolic link at
# the moment when it is replaced. (A second name of the file itself changes its times.)
link = shutil.copyfile if sys.platform == "darwin" else os.symlink
names = itertools.chain(files[:1], itertools.cycle(random.choices(files, k=1000)))
for last, file in itertools.pairwise(names):
    if file != last:
        link(file, name + ".new")
        os.replace(name + ".new", name)
"""


def _stress(tmp_path, write, read):
    """Lets two threads read while a process replaces the file."""
    files = [str(tmp_path / f"{v}.fits") for v in range(N_VERSIONS)]
    for v, file in enumerate(files):
        write(file, v)
    path = str(tmp_path / "now.fits")
    os.symlink(files[0], path)
    failures = []
    stop = threading.Event()

    def loop():
        try:
            while not stop.is_set():
                read(path)
        except Exception as error:
            failures.append(error)
            stop.set()

    replacer = subprocess.Popen([sys.executable, "-I", "-c", REPLACE, path, *files])
    threads = [threading.Thread(target=loop) for _ in range(2)]
    try:
        while os.path.samefile(path, files[0]):
            time.sleep(0.001)
        for thread in threads:
            thread.start()
        stop.wait(timeout=SECONDS)
        assert replacer.poll() is None
    finally:
        stop.set()
        for thread in threads:
            thread.join()
        replacer.kill()
        replacer.wait()
    assert not failures, failures[0]
    # What is remembered about a version has to be about that version.
    for file in files:
        os.unlink(path)
        os.symlink(file, path)
        read(path)


# ---- tables ----------------------------------------------------------------


def _write_table(path, v):
    """A table of which every cell and the number of rows say which version it is."""
    n = 40 + 25 * v
    columns = {"pad": torch.zeros((n, 3), dtype=torch.int16)} if v % 2 else {}
    columns["a"] = torch.full((n,), v, dtype=torch.int32)
    columns["b"] = torch.full((n,), float(v), dtype=torch.float64)
    columns["cells"] = [
        torch.full((1 + i % 5,), v, dtype=torch.int32) for i in range(n)
    ]
    torchfits.table.write(path, columns, overwrite=True)


def _check_table(read):
    v = int(read["a"][0])
    n = 40 + 25 * v
    assert read["a"].tolist() == [v] * n
    assert read["b"].tolist() == [v] * n
    if "cells" in read:
        assert set(torch.cat(read["cells"]).tolist()) == {v}


def _check_batches(batches):
    read = {"a": [], "b": []}
    for batch in batches:
        for name, values in read.items():
            values.append(batch[name])
    _check_table({name: torch.cat(values) for name, values in read.items()})


@pytest.mark.parametrize(
    "options",
    [
        {"columns": ["a", "b"]},
        {"columns": ["a", "b"], "where": "a >= 0"},
        {"where": "a >= 0"},
        {},
    ],
    ids=str,
)
def test_a_read_of_a_table_returns_one_file(tmp_path, options):
    _stress(
        tmp_path,
        _write_table,
        lambda path: _check_table(torchfits.table.read_torch(path, hdu=1, **options)),
    )


@pytest.mark.parametrize("where", [None, "a >= 0", "a >= 0 OR b >= 0"])
def test_a_scan_returns_one_file(tmp_path, where):
    _stress(
        tmp_path,
        _write_table,
        lambda path: _check_batches(
            torchfits.table.scan_torch(
                path, hdu=1, columns=["a", "b"], batch_size=10, where=where
            )
        ),
    )


@pytest.mark.parametrize("where", [None, "a >= 0", "a >= 0 OR b >= 0"])
@pytest.mark.parametrize("scan", ["scan", "scan_torch"])
def test_a_scan_stays_with_its_file(tmp_path, scan, where):
    path = str(tmp_path / "table.fits")
    _write_table(path, 1)
    _write_table(path + ".new", 3)
    batches = getattr(torchfits.table, scan)(
        path, hdu=1, columns=["a"], batch_size=10, where=where
    )
    seen = [next(batches)]
    os.replace(path + ".new", path)
    seen += batches
    values = [int(value) for batch in seen for value in batch["a"]]
    assert values == [1] * 65


def test_a_scan_does_not_go_on_with_another_file(tmp_path):
    """Its own file was changed in place, and then lost its name."""
    path = str(tmp_path / "table.fits")
    _write_table(path, 1)
    _write_table(path + ".new", 3)
    batches = torchfits.table.scan_torch(path, hdu=1, columns=["a"], batch_size=10)
    assert next(batches)["a"].tolist() == [1] * 10
    with open(path, "ab") as file:
        file.write(bytes(2880))
    os.replace(path + ".new", path)
    with pytest.raises(torchfits.FileChangedError, match="since this scan"):
        next(batches)


# ---- images ----------------------------------------------------------------


def _write_images(path, v, compress):
    """The image SCI, whose pixels and shape say which version it is.

    Its HDU has another number in every version.
    """
    dtype = [torch.int16, torch.float32, torch.int32, torch.uint8][v]
    sci = torch.full((40 + 8 * v, 50 + 16 * v), v + 1, dtype=dtype)
    torchfits.write(path, torch.zeros(0), overwrite=True)
    for i in range(v):
        torchfits.insert_hdu(path, torch.zeros(3, 3), header={"EXTNAME": f"PAD{i}"})
    header = {"EXTNAME": "SCI", "VERSION": v}
    torchfits.insert_hdu(path, sci, index=v + 1, header=header, compress=compress)


def _check_image(image):
    v = int(image[0, 0]) - 1
    assert image.shape == (40 + 8 * v, 50 + 16 * v)
    assert (image == v + 1).all()


def _check_list(images):
    first, image, again, same = images
    _check_image(image)
    assert torch.equal(image, same) and torch.equal(first, again)
    assert (first.shape == image.shape) == (image[0, 0] == 1)


def _check_header(header):
    v = header["VERSION"]
    assert header["EXTNAME"] == "SCI"
    assert header.get("ZNAXIS2", header["NAXIS2"]) == 40 + 8 * v


def _check_pair(image, header):
    _check_image(image)
    _check_header(header)
    assert header["VERSION"] == int(image[0, 0]) - 1


def _check_filled(cutouts):
    v = int(cutouts[0, 0, 7]) - 1
    whole = torch.zeros(80, 120)
    whole[: 40 + 8 * v, 4 : 54 + 16 * v] = v + 1
    corners = [(0, 0), (100, 60), (50, 36)]
    assert cutouts.tolist() == [
        whole[y : y + 8, x : x + 8].tolist() for x, y in corners
    ]


IMAGE_READS = {
    "read": lambda path: _check_image(torchfits.read(path, hdu="SCI")),
    "read_tensor": lambda path: _check_image(torchfits.read_tensor(path, "SCI")),
    "list": lambda path: _check_list(torchfits.read(path, hdu=[1, "SCI", 1, "SCI"])),
    "read_hdus": lambda path: _check_list(
        torchfits.read_hdus(path, [1, "SCI", 1, "SCI"])
    ),
    "read_header": lambda path: _check_header(torchfits.read_header(path, "SCI")),
    "read with header": lambda path: _check_pair(
        *torchfits.read(path, hdu="SCI", return_header=True)
    ),
    "read_tensor with header": lambda path: _check_pair(
        *torchfits.read_tensor(path, "SCI", return_header=True)
    ),
    "read_hdus with headers": lambda path: [
        _check_pair(*pair)
        for pair in zip(*torchfits.read_hdus(path, ["SCI", "SCI"], return_header=True))
    ],
    "read_cutouts": lambda path: _check_filled(
        torchfits.read_cutouts(path, "SCI", [(-4, 0), (96, 60), (46, 36)], 8, fill=0)
    ),
}


@pytest.mark.parametrize("compress", [False, True], ids=["plain", "compressed"])
@pytest.mark.parametrize("read", IMAGE_READS.values(), ids=IMAGE_READS.keys())
def test_a_read_of_an_image_returns_one_file(tmp_path, read, compress):
    _stress(tmp_path, lambda path, v: _write_images(path, v, compress), read)


def test_a_list_with_a_table_returns_one_file(tmp_path, monkeypatch):
    """Such a list is read one HDU after the other. Here another program replaces
    the file after the first one."""
    from torchfits._io_engine import _read_pipeline

    path, new = str(tmp_path / "now.fits"), str(tmp_path / "new.fits")
    _write_table(path, 1)
    _write_table(new, 2)
    read_hdu = _read_pipeline._read_hdu

    def read_and_replace(*options):
        read = read_hdu(*options)
        if os.path.exists(new):
            os.replace(new, path)
        return read

    monkeypatch.setattr(_read_pipeline, "_read_hdu", read_and_replace)
    first, again = torchfits.read(path, hdu=[1, 1])
    _check_table(first)
    _check_table(again)
    assert int(first["a"][0]) == int(again["a"][0]) == 1
    assert int(torchfits.read(path, hdu=1)["a"][0]) == 2


def test_a_list_stays_with_one_file_when_a_link_changes(tmp_path, monkeypatch):
    """The link names the first file before and after the read, but not all the
    time."""
    from torchfits._io_engine import _read_pipeline

    files = [str(tmp_path / f"{v}.fits") for v in (1, 2)]
    for v, file in enumerate(files, 1):
        _write_table(file, v)
    path = tmp_path / "now.fits"
    path.symlink_to(files[0])
    read_hdu, read = _read_pipeline._read_hdu, []

    def read_and_change(*options):
        read.append(read_hdu(*options))
        path.unlink()
        path.symlink_to(files[len(read) % 2])
        return read[-1]

    monkeypatch.setattr(_read_pipeline, "_read_hdu", read_and_change)
    tables = torchfits.read(str(path), hdu=[1, 1])
    assert [int(table["a"][0]) for table in tables] == [1, 1]
    for table in tables:
        _check_table(table)


def test_an_open_file_counts_its_own_hdus(tmp_path):
    path = tmp_path / "table.fits"
    _write_table(str(path), 0)
    file = _native.FitsFile(str(path))
    # The new file goes on where the open one ends.
    one = path.read_bytes()
    longer = tmp_path / "longer.fits"
    longer.write_bytes(one + one[2880:])
    os.replace(longer, path)
    assert file.num_hdus() == 2
    file.close()
    assert _native.read_num_hdus(str(path)) == 3


def test_a_name_that_moved_within_the_last_second(tmp_path):
    path, new = str(tmp_path / "now.fits"), str(tmp_path / "new.fits")
    _write_images(path, 1, False)
    _write_images(new, 2, False)
    _check_image(torchfits.read_tensor(path, "SCI"))
    os.replace(new, path)
    image = torchfits.read_tensor(path, "SCI")
    _check_image(image)
    assert image[0, 0] == 3
