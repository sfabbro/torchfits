"""Every change of a file on a small disk, with every amount of room that is left.

A change is made whole, or there is an error, the file is as it was, and nothing else
lies beside it. A second process has the disk, in a name space of its own.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import torchfits
from _sums import without_sums
from torchfits import table as T

MOUNT = 'mount -t tmpfs -o size=8M tmpfs "$1" && shift && exec "$@"'
PAGE = 4096

IMAGE = torch.from_numpy(
    np.random.default_rng(1).integers(0, 30_000, (60, 70)).astype(np.int16)
)
ROWS = {"C": np.arange(900), "D": np.arange(900.0)}
CELLS = [np.arange(i % 30) for i in range(900)]


def _write_batches(path: str, **options: Any) -> None:
    cells = [np.arange(i % 5) for i in range(300)]
    with T.writer(path, **options) as new:
        for i in range(4):
            new.write({"T": np.arange(300) + i, "V": cells})


def _hdus() -> torchfits.HDUList:
    table = torchfits.TableHDU({"A": torch.arange(2000)})
    return torchfits.HDUList([torchfits.TensorHDU(IMAGE), table])


CHANGES: dict[str, Callable[[str], Any]] = {
    "append_rows": lambda p: T.append_rows(p, ROWS, hdu=1),
    "append_rows, copy": lambda p: T.append_rows(p, ROWS, hdu=1, atomic=True),
    "insert_rows": lambda p: T.insert_rows(p, ROWS, row=7, hdu=1),
    "update_rows": lambda p: T.update_rows(p, {"C": [1, 2]}, slice(3, 5), hdu=1),
    "delete_rows": lambda p: T.delete_rows(p, slice(3, 390), hdu=1),
    "insert_column": lambda p: T.insert_column(p, "N", np.arange(400.0), hdu=1),
    "replace_column": lambda p: T.replace_column(p, "C", np.arange(400) * 2, hdu=1),
    "drop_columns": lambda p: T.drop_columns(p, ["D"], hdu=1),
    "rename_columns": lambda p: T.rename_columns(p, {"D": "E"}, hdu=1),
    "card": lambda p: torchfits.update_header(p, {"A": 1}),
    "many cards": lambda p: torchfits.update_header(
        p, {f"K{i}": i for i in range(200)}, hdu=1
    ),
    "insert_hdu 0": lambda p: torchfits.insert_hdu(p, IMAGE, index=0),
    "insert_hdu 1": lambda p: torchfits.insert_hdu(p, IMAGE, index=1),
    "insert_hdu 3": lambda p: torchfits.insert_hdu(p, IMAGE, index=3),
    "compressed insert_hdu": lambda p: torchfits.insert_hdu(
        p, IMAGE, index=3, compress="RICE_1"
    ),
    "replace_hdu": lambda p: torchfits.replace_hdu(p, 1, {"A": torch.arange(2000)}),
    "delete_hdu": lambda p: torchfits.delete_hdu(p, 1),
    "write_subset": lambda p: torchfits.write_subset(p, torch.ones(9, 9), (3, 4)),
    "write_checksums": lambda p: torchfits.write_checksums(p),
    "image": lambda p: torchfits.write(p, IMAGE, overwrite=True),
    "compressed image": lambda p: torchfits.write(
        p, IMAGE, overwrite=True, compress="GZIP_2"
    ),
    "image in blocks": lambda p: torchfits.write(
        p, IMAGE, overwrite=True, compress="HCOMPRESS_1"
    ),
    "HDUs": lambda p: torchfits.write(p, _hdus(), overwrite=True),
    "table": lambda p: T.write(p, ROWS, overwrite=True),
    "compressed table": lambda p: T.write(p, ROWS, overwrite=True, compress=True),
    "texts": lambda p: T.write(
        p, {"S": [f"text {i}" for i in range(900)]}, overwrite=True
    ),
    "cells of any length": lambda p: T.write(p, {"V": CELLS}, overwrite=True),
    "writer": lambda p: _write_batches(p, overwrite=True),
    "writer that appends": lambda p: _write_batches(p, append=True),
    "csv in parts": lambda p: T.write_csv(p + ".csv", p, stream=True, hdu=1),
    "parquet in parts": lambda p: T.write_parquet(
        p + ".parquet", p, stream=True, hdu=1
    ),
    "csv": lambda p: T.write_csv(p + ".csv", ROWS),
    "parquet": lambda p: T.write_parquet(p + ".parquet", ROWS),
    "ipc": lambda p: T.write_ipc(p + ".arrow", ROWS),
    "votable": lambda p: T.write_votable(p + ".xml", ROWS),
    "image.gz": lambda p: torchfits.write(p + ".gz", IMAGE, overwrite=True),
    "table.gz": lambda p: T.write(p + ".gz", ROWS, overwrite=True),
}
#: Files that are written beside the first one, and are there before.
OTHERS = ("csv", "parquet", "ipc", "votable", "image.gz", "table.gz")


@contextlib.contextmanager
def _room(folder: Path, size: int) -> Iterator[None]:
    """Only so many bytes are free on the disk of *folder*."""
    disk = os.statvfs(folder)
    filler = folder / "filler"
    with open(filler, "wb") as file:
        os.posix_fallocate(file.fileno(), 0, disk.f_bavail * disk.f_bsize - size)
    try:
        yield
    finally:
        filler.unlink()


def _files(folder: Path) -> dict[str, bytes]:
    return {entry.name: entry.read_bytes() for entry in folder.iterdir()}


def _begin(folder: Path, files: dict[str, bytes]) -> None:
    for entry in folder.iterdir():
        entry.unlink()
    for name, data in files.items():
        (folder / name).write_bytes(data)


def _try_all_rooms(folder: Path, name: str) -> int:
    """How often there was too little room for this change."""
    path = str(folder / "a.fits")
    change = CHANGES[name]
    _begin(folder, {})
    torchfits.write(path, torch.arange(3000.0).reshape(50, 60))
    torchfits.insert_hdu(path, {"C": torch.arange(400), "D": torch.zeros(400)}, 1)
    torchfits.insert_hdu(path, IMAGE, 2)
    if name.startswith(OTHERS):
        change(path)
    before = _files(folder)
    change(path)
    after = _files(folder)
    failed = 0
    for pages in range(200):
        _begin(folder, before)
        try:
            with _room(folder, pages * PAGE):
                change(path)
        except (OSError, RuntimeError) as error:
            assert "No space left on device" in str(error), (name, pages, error)
            assert _files(folder) == before, (name, pages, error)
            failed += 1
        else:
            assert _files(folder).keys() == after.keys(), (name, pages)
            found = without_sums(_files(folder)["a.fits"])
            assert found == without_sums(after["a.fits"]), (name, pages)
            return failed
    raise AssertionError(f"{name} fails with any room")


def _is_there_a_disk() -> bool:
    if not sys.platform.startswith("linux") or shutil.which("unshare") is None:
        return False
    command = ["unshare", "-rm", "sh", "-c", MOUNT, "sh", "/mnt", "true"]
    return subprocess.run(command, capture_output=True, check=False).returncode == 0


def test_a_change_is_whole_or_there_is_an_error(tmp_path):
    if not _is_there_a_disk():
        pytest.skip("needs a disk of its own")
    program = [sys.executable, "-P", __file__, str(tmp_path), *CHANGES]
    command = ["unshare", "-rm", "sh", "-c", MOUNT, "sh", str(tmp_path), *program]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    done = subprocess.run(
        command, capture_output=True, text=True, timeout=300, env=environment
    )
    assert done.returncode == 0, done.stderr[-3000:]
    lacked = dict(line.rsplit(" ", 1) for line in done.stdout.splitlines())
    assert lacked.keys() == CHANGES.keys()
    assert all(int(lacked[name]) > 0 for name in ("image", "table", "append_rows"))


if __name__ == "__main__":
    for each in sys.argv[2:]:
        print(each, _try_all_rooms(Path(sys.argv[1]), each))
