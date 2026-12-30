"""A cache folder on a disk that has less room than it says, as with a quota on bytes or
on the number of files.

A second process has such a disk, in a name space of its own.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections import namedtuple
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

SIDE = 500  # so an image has 501,120 bytes
IMAGES = 16
ROWS = 300_000  # of 24 bytes
#: Room for 6 images, or for the files of some 7.
BYTES = "size=3500k"
FILES = "size=100M,nr_inodes=24"


def _stage(torchfits: Any, urls: list[str], _table: str) -> None:
    """More than there is room for says so. What fits comes, whatever was there."""
    try:
        torchfits.stage(urls)
    except torchfits.CacheFullError as error:
        assert "TORCHFITS_CACHE_DIR" in str(error)
    else:
        raise AssertionError("there is no room for all of them")
    assert len(torchfits.stage(urls[:3])) == 3
    paths = torchfits.stage(urls[3:4], pin=True)
    _read(torchfits, urls, "")
    assert Path(paths[0]).is_file()


def _read(torchfits: Any, urls: list[str], _table: str) -> None:
    for number, url in enumerate(urls):
        assert int(torchfits.read(url)[1, 1]) == number
        assert int(torchfits.read_subset(url, 0, 3, 3, 9, 9)[0, 0]) == number


def _in_turns(torchfits: Any, urls: list[str], table: str) -> None:
    """Whole files make room for parts of others, and the other way round."""
    from torchfits.data.remote import resolve_local_path

    for number, url in enumerate(urls):
        other = (number + 5) % len(urls)
        assert int(torchfits.read(resolve_local_path(url))[1, 1]) == number
        assert int(torchfits.read(urls[other])[1, 1]) == other
    _rows(torchfits, urls, table)


def _train(torchfits: Any, urls: list[str], _table: str) -> None:
    from torchfits.data import FitsImageDataset, make_loader

    data = FitsImageDataset(urls, return_label=False)
    for _epoch in range(2):
        loader = make_loader(data, batch_size=4, num_workers=2)
        found = [int(x) for batch in loader for x in batch.flatten(1)[:, 0]]
        assert sorted(found) == list(range(len(urls)))


def _rows(torchfits: Any, _urls: list[str], url: str) -> None:
    """A table that is twice as large as the disk."""
    from torchfits import table
    from torchfits.data import FitsTableDataset, FitsTableIterableDataset

    want = ROWS * (ROWS - 1) // 2
    for _again in range(2):
        parts = [part["N"] for part in table.scan_torch(url, 1, batch_size=10_000)]
        assert sum(int(part.sum()) for part in parts) == want
        assert sum(len(part) for part in parts) == ROWS
    assert int(table.read_torch(url, 1)["N"].sum()) == want
    assert table.read(url, 1, where="N < 5")["N"].to_pylist() == [0, 1, 2, 3, 4]
    data = FitsTableIterableDataset(url, 1, batch_size=10_000, as_batches=True)
    assert sum(int(part["N"].sum()) for part in data) == want
    assert int(FitsTableDataset(url, 1, columns=["N"])[ROWS - 1][0]["N"]) == ROWS - 1


USES: dict[str, Callable[[Any, list[str], str], None]] = {
    "stage": _stage,
    "read": _read,
    "in turns": _in_turns,
    "train": _train,
    "rows": _rows,
}


def _try(folder: Path, name: str) -> None:
    import torch

    import torchfits
    from _web import image, serve

    large = namedtuple("large", "total used free")(1 << 40, 0, 1 << 40)
    shutil.disk_usage = lambda _path: large  # type: ignore[assignment]
    os.environ["TORCHFITS_CACHE_DIR"] = str(folder / "cache")
    os.environ["TORCHFITS_LOCAL_CACHE"] = "off"
    with serve() as web:
        for number in range(IMAGES):
            web.files[f"{number}.fits"] = image(number, SIDE)
        path = folder.with_name("t.fits")
        numbers = torch.arange(ROWS, dtype=torch.int32)
        torchfits.table.write(str(path), {"N": numbers, "X": torch.zeros(ROWS, 5)})
        web.files["t.fits"] = path.read_bytes()
        urls = [web.url(f"{number}.fits") for number in range(IMAGES)]
        USES[name](torchfits, urls, web.url("t.fits"))


def _command(folder: Path, options: str, *program: str) -> list[str]:
    mount = f'mount -t tmpfs -o {options} tmpfs "$1" && shift && exec "$@"'
    return ["unshare", "-rm", "sh", "-c", mount, "sh", str(folder), *program]


@pytest.mark.parametrize("options", [BYTES, FILES], ids=["bytes", "files"])
@pytest.mark.parametrize("name", USES)
def test_a_cache_with_less_room_than_it_says(tmp_path, name, options):
    if not sys.platform.startswith("linux") or shutil.which("unshare") is None:
        pytest.skip("needs a disk of its own")
    folder = tmp_path / "disk"
    folder.mkdir()
    there = subprocess.run(_command(folder, options, "true"), check=False)
    if there.returncode:
        pytest.skip("needs a disk of its own")
    program = [sys.executable, "-P", __file__, str(folder), name]
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(sys.path),
        "TORCHFITS_ALLOW_PRIVATE_HOSTS": "1",
    }
    done = subprocess.run(
        _command(folder, options, *program),
        capture_output=True,
        text=True,
        timeout=100,
        env=environment,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-3000:]


if __name__ == "__main__":
    _try(Path(sys.argv[1]), sys.argv[2])
