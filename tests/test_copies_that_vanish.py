"""Reads of files on servers while somebody removes the local copies.

Another program does so when the cache is over its budget, and ``clear_cache`` does it in
this one. What a read has fetched before is gone then. A new local copy begins with
nothing, and what is not there yet reads as zeros.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

import torchfits
from _web import Web
from torchfits import cache, table
from torchfits._io_engine import range_cache
from torchfits.data import remote

SIDE = 1500
ROWS = 40_000


def _contents(folder: Path) -> tuple[bytes, bytes]:
    """A file with images, compressed ones and tables, and one that is all gzip."""
    path = folder / "all.fits"
    # Noise, so that no part of a file arrives with another one.
    noise = torch.randint(1, 30_000, (4, SIDE, SIDE), dtype=torch.int16)
    torchfits.write(str(path), noise[0])
    for i in range(1, 3):
        torchfits.insert_hdu(str(path), noise[i], i, header={"EXTNAME": f"IMAGE{i}"})
    numbers = torch.arange(1, ROWS + 1)
    rows = {
        "A": numbers,
        "B": numbers.to(torch.float64) / 4,
        "C": torch.randint(1, 1 << 40, (ROWS, 8)),
        "L": [numbers[i % 1000 : i % 1000 + i % 4] for i in range(ROWS)],
    }
    torchfits.insert_hdu(str(path), rows, 3, header={"EXTNAME": "CAT"})
    torchfits.write(str(folder / "z.fits"), noise[3], compress="RICE_1")
    torchfits.write(str(folder / "one.fits.gz"), noise[3][:200, :200])
    return path, folder / "z.fits", folder / "one.fits.gz"


@pytest.fixture(scope="module")
def files(tmp_path_factory) -> dict[str, bytes]:
    paths = _contents(tmp_path_factory.mktemp("files"))
    return {path.name: path.read_bytes() for path in paths}


@pytest.fixture
def web(web, files):
    web.files.update(files)
    return web


def _batches(batches: Any) -> dict[str, Any]:
    found = list(batches)
    joined = {}
    for name in found[0]:
        parts = [batch[name] for batch in found]
        if isinstance(parts[0], list):
            joined[name] = [cell for part in parts for cell in part]
        else:
            joined[name] = torch.cat(parts)
    return joined


def _reader(url: str) -> list[torch.Tensor]:
    with torchfits.open_subset_reader(url, 2) as reader:
        return [
            reader.read_subset(0, 0, 40, 40),
            reader.read_subset(900, 1400, 1000, 1500),
        ]


def _cut_out(url: str, folder: Path) -> torch.Tensor:
    from torchfits.cli.main import main

    out = folder / "cut.fits"
    made = main(["cutout", url, str(out), "-e", "1", "--box", "1000,1300,1100,1450"])
    assert not made
    return torchfits.read(str(out))


CORNERS = [(0, 0), (700, 10), (1200, 1400), (3, 800)]

READS: dict[str, Callable[[str, Path], Any]] = {
    "read": lambda url, _: torchfits.read(url),
    "read an image": lambda url, _: torchfits.read(url, 2),
    "read several": lambda url, _: torchfits.read(url, hdu=[0, 1, 2, "CAT"]),
    "read by name": lambda url, _: torchfits.read(url, "IMAGE2", return_header=True),
    "read_tensor": lambda url, _: torchfits.read_tensor(url, 1, return_header=True),
    "read_hdus": lambda url, _: torchfits.read_hdus(url, [0, "IMAGE1", 2]),
    "read rows": lambda url, _: torchfits.read(
        url, "CAT", start_row=30_000, num_rows=500
    ),
    "read_header": lambda url, _: torchfits.read_header(url, "CAT"),
    "first header with data": lambda url, _: torchfits.read_header(url),
    "read_nrows": lambda url, _: torchfits.read_nrows(url, "CAT"),
    "read_colnames": lambda url, _: torchfits.read_colnames(url, 3),
    "read_num_hdus": lambda url, _: torchfits.read_num_hdus(url),
    "read_subset": lambda url, _: torchfits.read_subset(url, 1, 9, 1000, 99, 1100),
    "read_cutouts": lambda url, _: torchfits.read_cutouts(url, 0, CORNERS, 64),
    "cutouts over the edge": lambda url, _: torchfits.read_cutouts(
        url, "IMAGE1", [(-9, -9), (1490, 1490), (5, 700)], 32, fill=0
    ),
    "open_subset_reader": lambda url, _: _reader(url),
    "table.read": lambda url, _: table.read(url, "CAT"),
    "table.read rows": lambda url, _: table.read(url, 3, rows=[5, 39_000, 17_000]),
    "table.read where": lambda url, _: table.read(url, 3, ["C"], where="A > 39000"),
    "table.read_torch": lambda url, _: table.read_torch(
        url, 3, columns=["B", "L"], row_slice=(100, 30_000), return_header=True
    ),
    "table.scan": lambda url, _: list(table.scan(url, 3, batch_size=9000)),
    "table.scan where": lambda url, _: list(
        table.scan(url, 3, where="B < 2000", batch_size=3000)
    ),
    "table.scan_torch": lambda url, _: _batches(
        table.scan_torch(url, "CAT", batch_size=7000)
    ),
    "table.schema": lambda url, _: table.schema(url, 3),
    "cutout": _cut_out,
}
WHOLE: dict[str, Callable[[str, Path], Any]] = {
    "open": lambda url, _: [hdu.header for hdu in torchfits.open(url)],
    "verify_checksums": lambda url, _: torchfits.verify_checksums(url),
    "open_table_reader": lambda url, _: torchfits.open_table_reader(url, 3).num_rows(),
}


def _is_same(one: Any, other: Any) -> bool:
    if isinstance(one, torch.Tensor):
        return torch.equal(one, other)
    if isinstance(one, dict):
        return list(one) == list(other) and all(_is_same(one[k], other[k]) for k in one)
    if isinstance(one, (list, tuple)):
        return len(one) == len(other) and all(map(_is_same, one, other))
    return bool(one == other)


def _remove(folder: Path) -> None:
    """What another program does that needs room."""
    for name in list(folder.rglob("*")):
        if name.is_file() and name.suffix not in (".lock", ".gz.lock"):
            name.unlink()


def _clear(folder: Path) -> None:
    cache.clear_cache(disk=True)


class Steps:
    """Removes the local copies after some of the requests of a read."""

    def __init__(self, monkeypatch, folder: Path, remove: Callable[[Path], None]):
        self.folder = folder
        self.remove = remove
        #: Which ones, counted from 1.
        self.when: Callable[[int], bool] = lambda step: False
        self.count = 0
        ensure = range_cache.RangeEntry.ensure
        fetch = remote.resolve_local_path

        def ensure_and_count(entry: Any, *args: Any, **kwargs: Any) -> int:
            made = ensure(entry, *args, **kwargs)
            self.one_more()
            return made

        def fetch_and_count(*args: Any, **kwargs: Any) -> str:
            made = fetch(*args, **kwargs)
            self.one_more()
            return made

        monkeypatch.setattr(range_cache.RangeEntry, "ensure", ensure_and_count)
        monkeypatch.setattr(remote, "resolve_local_path", fetch_and_count)

    def one_more(self) -> None:
        self.count += 1
        if self.when(self.count):
            self.remove(self.folder)


def _right(files: dict[str, bytes], name: str, tmp_path: Path, read: Any) -> Any:
    local = tmp_path / "local" / name
    local.parent.mkdir()
    local.write_bytes(files[name])
    return read(str(local), tmp_path)


@pytest.mark.parametrize("remove", [_remove, _clear])
@pytest.mark.parametrize("name", READS)
def test_a_copy_that_is_gone_after_any_step(
    web: Web, files, tmp_path, monkeypatch, name, remove
):
    """Cutouts had zeros then, or a read did not find the file or no FITS in it."""
    read = READS[name]
    right = _right(files, "all.fits", tmp_path, read)
    steps = Steps(monkeypatch, tmp_path / "cache", remove)
    url = web.url("all.fits")
    assert _is_same(read(url, tmp_path), right)
    most = steps.count
    assert most
    for gone in range(1, most + 2):
        remove(steps.folder)
        steps.count, steps.when = 0, lambda step, gone=gone: step == gone
        assert _is_same(read(url, tmp_path), right), f"gone after step {gone}"
        steps.when = lambda step: False


@pytest.mark.parametrize("name", ["read_subset", "read_cutouts", "open_subset_reader"])
def test_tiles_that_are_gone_after_any_step(
    web: Web, files, tmp_path, monkeypatch, name
):
    def read(path: str, folder: Path) -> Any:
        if name == "read_subset":
            return torchfits.read_subset(path, 1, 700, 1200, 900, 1300)
        if name == "read_cutouts":
            return torchfits.read_cutouts(path, 1, CORNERS, 64)
        with torchfits.open_subset_reader(path, 1) as reader:
            return [reader.read_subset(x, y, x + 9, y + 9) for x, y in CORNERS]

    right = _right(files, "z.fits", tmp_path, read)
    steps = Steps(monkeypatch, tmp_path / "cache", _remove)
    url = web.url("z.fits")
    assert _is_same(read(url, tmp_path), right)
    for gone in range(1, steps.count + 2):
        _remove(steps.folder)
        steps.count, steps.when = 0, lambda step, gone=gone: step == gone
        assert _is_same(read(url, tmp_path), right), f"gone after step {gone}"


@pytest.mark.parametrize("name", [*WHOLE, "read_subset", "read"])
def test_a_whole_copy_that_is_gone_once(web: Web, files, tmp_path, monkeypatch, name):
    """Before the function has opened it."""
    packed = name.startswith("read")
    file = "one.fits.gz" if packed else "all.fits"
    read = {
        **WHOLE,
        "read_subset": lambda path, _: torchfits.read_subset(path, 0, 10, 20, 30, 40),
        "read": lambda path, _: torchfits.read(path, return_header=True),
    }[name]
    right = _right(files, file, tmp_path, read)
    steps = Steps(monkeypatch, tmp_path / "cache", _remove)
    steps.when = lambda step: step == 1
    assert _is_same(read(web.url(file), tmp_path), right)
    assert steps.count > 1


@pytest.mark.parametrize("name", ["read_subset", "read_cutouts", "table.read", "read"])
def test_a_copy_that_is_gone_after_every_step(
    web: Web, files, tmp_path, monkeypatch, name
):
    """The read gives up the parts, and takes the whole file in the end."""
    read = READS[name]
    right = _right(files, "all.fits", tmp_path, read)
    ranges = tmp_path / "cache" / "ranges"
    steps = Steps(monkeypatch, ranges, _remove)
    steps.when = lambda step: True
    assert _is_same(read(web.url("all.fits"), tmp_path), right)


def test_an_error_about_the_file_comes_once(web: Web, tmp_path, monkeypatch):
    """Only a copy that is gone is a reason to fetch it again."""
    steps = Steps(monkeypatch, tmp_path / "cache", _remove)
    url = web.url("all.fits")
    with pytest.raises(torchfits.HDUNotFoundError):
        torchfits.read(url, "NOPE")
    first = steps.count
    steps.count = 0
    with pytest.raises(torchfits.HDUNotFoundError):
        torchfits.read(url, "NOPE")
    assert steps.count <= first
    asked = web.asked("none.fits")
    with pytest.raises(FileNotFoundError):
        torchfits.read(web.url("none.fits"))
    assert web.asked("none.fits") - asked <= 2


def test_reads_while_a_thread_cleans_the_cache(web: Web, files, tmp_path):
    """The threads of one program share what they have fetched, and lose it together."""
    names = ["read_subset", "read_cutouts", "read rows", "read_header", "table.scan"]
    local = tmp_path / "all.fits"
    local.write_bytes(files["all.fits"])
    right = {name: READS[name](str(local), tmp_path) for name in names}
    url = web.url("all.fits")
    is_over = threading.Event()
    wrong: list[Any] = []
    begin = time.monotonic()
    for name in names:
        READS[name](url, tmp_path)
    # A read gives up if its files go again and again before it has them all, which
    # they would do on a busy machine.
    pause = max(0.25, 2 * (time.monotonic() - begin))
    end = time.monotonic() + 8 * pause

    def clean() -> None:
        while not is_over.wait(pause):
            cache.clear_cache(disk=True)

    def work(name: str) -> None:
        try:
            while time.monotonic() < end:
                if not _is_same(READS[name](url, tmp_path), right[name]):
                    wrong.append(name)
        except Exception as exc:  # noqa: BLE001 - the test shows it
            wrong.append((name, exc))

    workers = [threading.Thread(target=work, args=(name,)) for name in names]
    cleaner = threading.Thread(target=clean)
    for thread in (cleaner, *workers):
        thread.start()
    for thread in workers:
        thread.join()
    is_over.set()
    cleaner.join()
    assert wrong == []


def test_nobody_evicts_a_file_that_is_being_filled(web: Web, tmp_path, monkeypatch):
    """The request can take longer than the time after which an entry counts as unused,
    and its answer would go into a file that nobody can open any more."""
    monkeypatch.setattr(range_cache, "EVICT_GRACE_S", 0.0)
    entries = tmp_path / "cache" / "ranges"
    url = web.url("all.fits")
    torchfits.read_header(url)
    (entry,) = entries.glob("*.fits")
    web.wait = lambda path: 0.8
    found: list[Any] = []
    reader = threading.Thread(target=lambda: found.append(torchfits.read(url, 1)))
    reader.start()
    time.sleep(0.4)
    other = range_cache.RangeCache(entries, budget=1)
    assert not list(other.make_room()) and entry.exists()
    reader.join()
    assert len(found) == 1 and entry.exists()
    web.wait = lambda path: 0.0
    assert list(other.make_room()) and not entry.exists()
