"""Tables on servers that are larger than the cache, and than what is free on the disk:
their rows come in parts, and each part goes before there are too many."""

from __future__ import annotations

import gc
import os
import shutil
import signal
import threading
from collections import namedtuple
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
import torch

import torchfits
from _web import Web
from torchfits import table
from torchfits._io_engine import one_version, range_cache, range_fetch, remote_partial

ROWS = 5000
KB = 1000


@pytest.fixture(scope="module")
def local(tmp_path_factory) -> Path:
    """A table with every kind of column, behind another HDU, as a file here."""
    path = tmp_path_factory.mktemp("local") / "t.fits"
    generator = torch.Generator().manual_seed(1)
    numbers = torch.arange(ROWS, dtype=torch.int32)
    # 1D, 4J and so on: 91 bytes for each row, and some 300 in the heap.
    columns = {
        "N": numbers,
        "X": torch.randn(ROWS, dtype=torch.float64, generator=generator),
        "CELL": torch.arange(6 * ROWS, dtype=torch.int16).view(ROWS, 2, 3),
        "NAME": [f"star {number % 977}" for number in range(ROWS)],
        "LIST": [numbers[: 1 + number % 151] for number in range(ROWS)],
        "GAPS": pa.array([None if n % 7 == 0 else n for n in range(ROWS)], pa.int32()),
    }
    table.write(str(path), columns, schema={"GAPS": {"tnull": -1}}, overwrite=True)
    torchfits.insert_hdu(str(path), torch.zeros(300, 300))
    return path


@pytest.fixture
def url(web: Web, local: Path, monkeypatch) -> str:
    """The same table on a server, for somebody who has room for 200 kB of it."""
    web.files["t.fits"] = local.read_bytes()
    monkeypatch.setattr(remote_partial, "SCAN_WINDOW_BYTES", 40 * KB)
    monkeypatch.setattr(range_cache.RangeCache, "room_for", lambda *_: 200 * KB)
    return web.url("t.fits")


def _on_disk() -> int:
    return sum(range_cache.default_range_cache()._usage()[0].values())


def _own_files() -> list[str]:
    """The data files here, but for that of the entry that all readers share."""
    root = range_cache.default_range_cache().root
    return sorted(name.name for name in root.glob("*.fits"))[1:]


def _same(got: Any, want: Any) -> None:
    assert type(got) is type(want)
    if isinstance(want, dict):
        assert list(got) == list(want)
        for name, column in want.items():
            _same(got[name], column)
    elif isinstance(want, list):
        assert len(got) == len(want)
        for one, other in zip(got, want):
            _same(one, other)
    else:
        assert got.dtype == want.dtype and torch.equal(got, want)


WANTED = [
    {},
    {"columns": ["X", "LIST"]},
    {"columns": ["N"], "where": "X > 2.5"},
    {"where": "NAME == 'star 5' OR GAPS IS NULL", "row_slice": (100, 4100)},
    {"columns": ["LIST", "NAME"], "where": "N < 0"},
    {"columns": ["CELL"], "shape_cells": True, "row_slice": slice(17, None)},
]


@pytest.mark.parametrize("wanted", WANTED, ids=str)
def test_every_reader_gives_the_same_rows(url, local, wanted):
    got, want = table.read(url, 2, **wanted), table.read(str(local), 2, **wanted)
    assert got.schema.equals(want.schema, check_metadata=True)
    assert got.equals(want)
    # Whoever takes the first piece of a column has all of it, as from a file here.
    assert all(column.num_chunks == 1 for column in got.columns)

    _same(table.read_torch(url, 2, **wanted), table.read_torch(str(local), 2, **wanted))

    for scan in (table.scan, table.scan_torch):
        parts = scan(url, 2, batch_size=130, **wanted)
        for part, other in zip(
            parts, scan(str(local), 2, batch_size=130, **wanted), strict=True
        ):
            if scan is table.scan:
                assert part.equals(other)
            else:
                _same(part, other)
    assert not _own_files()


def test_the_other_readers(url, local):
    here = str(local)
    data, header = table.read_torch(url, 2, columns=["N", "LIST"], return_header=True)
    want, its_header = table.read_torch(
        here, 2, columns=["N", "LIST"], return_header=True
    )
    _same(data, want)
    assert dict(header) == dict(its_header)
    _same(torchfits.read(url, hdu=2), torchfits.read(here, hdu=2))
    data, header = torchfits.read(url, hdu=2, start_row=7, return_header=True)
    want, its_header = torchfits.read(here, hdu=2, start_row=7, return_header=True)
    _same(data, want)
    assert dict(header) == dict(its_header)
    got = table.reader(url, 2, where="N > 4000").read_all()
    assert got.equals(table.reader(here, 2, where="N > 4000").read_all())
    # Rows that somebody picks come as before.
    picked = [4999, 3, 3]
    assert table.read(url, 2, rows=picked).equals(table.read(here, 2, rows=picked))


def test_the_disk_never_has_more_than_a_part(url, web):
    size = len(web.files["t.fits"])
    next(table.scan(url, 2, batch_size=50))
    shared = _on_disk()  # by all readers, with the headers
    known = set(one_version._growing)
    most = 0
    for batch in table.scan(url, 2, batch_size=50):
        most = max(most, _on_disk())
    assert size > 1000 * KB
    # What may stay, and one window behind that.
    assert 100 * KB < most - shared < 350 * KB
    assert _on_disk() == shared and not _own_files()
    # Nobody has to remember the files that have gone.
    new = one_version._growing - known
    assert not [path for path in new if not os.path.exists(path)]


@pytest.mark.parametrize("way", ["close", "forget", "error"])
def test_a_scan_that_ends_early_leaves_nothing(url, way):
    batches = table.scan_torch(url, 2, columns=["N"], batch_size=100)
    for _ in range(12):
        next(batches)
    assert len(_own_files()) == 1
    if way == "close":
        batches.close()
    elif way == "forget":
        del batches
        gc.collect()
    else:
        with pytest.raises(KeyError, match="mine"):
            batches.throw(KeyError("mine"))
    # The next rows were on their way.
    for thread in threading.enumerate():
        if thread.name == "torchfits-scan-prefetch":
            thread.join()
    assert not _own_files()


def test_a_new_version_on_the_server(url, web, local, tmp_path):
    """Whoever sees it says so to all: the next read once trusted the old copy, as this
    process had asked for its version just now."""
    batches = table.scan(url, 2, columns=["N"], batch_size=100)
    next(batches)
    other = tmp_path / "t.fits"
    shutil.copy(local, other)
    table.append_rows(str(other), {"N": torch.tensor([1], dtype=torch.int32)}, hdu=2)
    web.files["t.fits"] = other.read_bytes()
    with pytest.raises(range_fetch.RangeSourceChanged, match="remote file changed"):
        list(batches)
    assert table.read(url, 2).num_rows == ROWS + 1

    # A read that finds it out in the middle begins again.
    web.files["t.fits"] = local.read_bytes()
    assert table.read(url, 2, columns=["N"])["N"].to_pylist() == list(range(ROWS))
    assert len(table.read_torch(url, 2, columns=["N"])["N"]) == ROWS


@pytest.mark.parametrize("room", [200 * KB, None])
def test_a_child_goes_on_with_the_scan_of_its_parent(url, monkeypatch, room):
    """It waited forever for a lock that a thread of its parent had held, and it must
    not remove the files with which the parent goes on."""
    monkeypatch.setattr(range_cache.RangeCache, "room_for", lambda *_: room)
    monkeypatch.setattr(remote_partial, "MOST_WINDOW_BYTES", 40 * KB)
    held, release = threading.Event(), threading.Event()
    ensure = remote_partial.ensure_table_rows

    def ensure_slowly(local, index, *, defer=False, **wanted):
        with local.entry._lock:
            ensure(local, index, defer=defer, **wanted)
            if defer and threading.current_thread() is not threading.main_thread():
                held.set()
                release.wait(10)

    batches = table.scan_torch(url, 2, columns=["N"], batch_size=100)
    rows = [next(batches)["N"] for _ in range(12)]
    monkeypatch.setattr(remote_partial, "ensure_table_rows", ensure_slowly)
    while not held.is_set():
        rows.append(next(batches)["N"])
        held.wait(0.05)
    files, done = _own_files(), sum(map(len, rows))
    child = os.fork()
    if child == 0:
        code = 1
        try:
            signal.alarm(10)
            release.set()
            seen = torch.cat([batch["N"] for batch in batches])
            code = 0 if torch.equal(seen, torch.arange(done, ROWS)) else 2
        finally:
            os._exit(code)
    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
    assert _own_files() == files and len(files) == (room is not None)
    release.set()
    rows += [batch["N"] for batch in batches]
    assert torch.equal(torch.cat(rows), torch.arange(ROWS, dtype=torch.int32))
    assert not _own_files()


def test_many_scans_at_once(url):
    errors: list[BaseException] = []

    def scan(first: int) -> None:
        try:
            rows = [
                batch["N"]
                for batch in table.scan_torch(
                    url, 2, columns=["N", "X"], row_slice=(first, ROWS), batch_size=70
                )
            ]
            assert torch.equal(torch.cat(rows), torch.arange(first, ROWS))
        except BaseException as exc:  # noqa: BLE001 - the test has to see it
            errors.append(exc)

    threads = [threading.Thread(target=scan, args=(100 * n,)) for n in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    assert not _own_files()


def test_rows_that_are_here_need_no_server(web, local, monkeypatch):
    """Somebody has read them when there was room, or the disk has filled up since."""
    web.files["t.fits"] = local.read_bytes()
    url = web.url("t.fits")
    want = table.read(url, 2)
    monkeypatch.setattr(
        range_cache.RangeCache, "room_for", lambda _, size: None if size == 0 else 1
    )
    monkeypatch.setenv("TORCHFITS_OFFLINE", "1")
    asked = len(web.log)
    assert table.read(url, 2).equals(want)
    parts = list(table.scan(url, 2, batch_size=900))
    assert pa.Table.from_batches(parts).to_pydict() == want.to_pydict()
    assert len(web.log) == asked


Usage = namedtuple("Usage", "total used free")


@pytest.mark.parametrize(
    "size, free, room",
    [
        (1 << 28, 0, None),  # the budget
        ((1 << 28) + 1, 100 << 30, None),  # little of what is free
        (22 << 30, 100 << 30, 1 << 27),
        (22 << 30, 1 << 30, (1 << 30) // 20),
        (22 << 30, 0, 0),
    ],
)
def test_how_much_may_stay(tmp_path, monkeypatch, size, free, room):
    monkeypatch.setattr(shutil, "disk_usage", lambda path: Usage(0, 0, free))
    cache = range_cache.RangeCache(tmp_path, budget=1 << 28)
    assert cache.room_for(size) == room


def test_the_windows_grow(web, local, monkeypatch):
    """The first rows come soon, and a long scan does not ask for few at a time."""
    web.files["t.fits"] = local.read_bytes()
    monkeypatch.setattr(remote_partial, "SCAN_WINDOW_BYTES", 40 * KB)
    monkeypatch.setattr(remote_partial, "MOST_WINDOW_BYTES", 200 * KB)
    scan = remote_partial.remote_scan(
        web.url("t.fits"), 2, columns=["N"], row_slice=None, batch_size=100
    )
    assert scan is not None and scan.room is None
    sizes = [last - first for first, last in scan._windows()]
    assert sizes[1] == 2 * sizes[0] and max(sizes) <= 5 * sizes[0]
    assert sum(sizes) == ROWS and all(size % 100 == 0 for size in sizes)
    # Arrays of variable length count, too.
    lists = remote_partial.remote_scan(
        web.url("t.fits"), 2, columns=["LIST"], row_slice=None, batch_size=1
    )
    assert lists is not None and lists.window < scan.window / 2
