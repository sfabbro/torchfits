"""Tables on servers that are larger than the cache, and than what is free on the disk:
their rows come in parts, and each part goes before there are too many."""

from __future__ import annotations

import email.utils
import errno
import gc
import io
import itertools
import os
import shutil
import signal
import sys
import threading
import traceback
from collections import namedtuple
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
import torch

import torchfits
from _web import Web, image
from torchfits import _cache_store as store
from torchfits import _posix, table
from torchfits._fits_structure import iter_fits_hdus
from torchfits._table import rows
from torchfits.data import FitsTableDataset, FitsTableIterableDataset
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


@pytest.fixture(autouse=True)
def _small_holes(monkeypatch):
    """macOS fills the gaps between what was written to a file where they are small, and
    this table has only 2 MB. So count what was fetched."""
    if sys.platform == "darwin":
        monkeypatch.setattr(_posix, "counts_holes", lambda *_: True)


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


@pytest.mark.parametrize("kind", ["parquet", "csv", "arrow", "vot"])
@pytest.mark.parametrize("stream", [False, True])
def test_into_a_file_of_another_kind(url, local, tmp_path, monkeypatch, kind, stream):
    write = {
        "parquet": table.write_parquet,
        "csv": table.write_csv,
        "arrow": table.write_ipc,
        "vot": table.write_votable,
    }[kind]
    if kind == "vot":
        pytest.importorskip("astropy")
    columns = ["N", "X", "NAME"] + (["CELL", "LIST"] if kind != "csv" else [])
    most, make_room = [], remote_partial.RemoteScan._make_room

    def look(self, *args):
        made = make_room(self, *args)
        most.append(_on_disk())
        return made

    monkeypatch.setattr(remote_partial.RemoteScan, "_make_room", look)
    out = [str(tmp_path / f"{name}.{kind}") for name in ("got", "want")]
    for path, source in zip(out, (url, str(local))):
        write(path, source, hdu=2, columns=columns, where="X > 0.5", stream=stream)
    got, want = (Path(path).read_bytes() for path in out)
    if kind == "vot":
        got, want = got.replace(url.encode(), b""), want.replace(out[1].encode(), b"")
    assert got == want
    assert most and max(most) < 700 * KB and not _own_files()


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
        (1 << 28, 1 << 29, None),  # the budget
        ((1 << 28) + 1, 100 << 30, None),  # little of what is free
        (22 << 30, 100 << 30, 1 << 27),
        (22 << 30, 1 << 30, (1 << 30) // 20),
        (1 << 28, 1 << 28, (1 << 28) // 20),  # in the budget, but not on the disk
        (22 << 30, 0, 0),
        (0, 0, None),
    ],
)
def test_how_much_may_stay(tmp_path, monkeypatch, size, free, room):
    monkeypatch.setattr(shutil, "disk_usage", lambda path: Usage(0, 0, free))
    cache = range_cache.RangeCache(tmp_path)
    assert cache.room_for(size) == room
    if room:
        # Workers who read a part of it each share the room.
        assert cache.room_for(size // 8, readers=8) == room // 8
    for name in "TORCHFITS_RANGE_CACHE_BYTES", "TORCHFITS_CACHE_MAX_BYTES":
        # Who has set a budget has no use for what else is free.
        with monkeypatch.context() as patch:
            patch.setenv(name, str(1 << 28))
            limited = 1 << 27 if size == (1 << 28) + 1 else room
            assert cache.room_for(size) == limited


def test_what_others_have_left_counts_as_room(tmp_path, monkeypatch):
    """It goes when the disk is full."""
    monkeypatch.setattr(shutil, "disk_usage", lambda path: Usage(0, 0, 0))
    cache = range_cache.RangeCache(tmp_path)
    monkeypatch.setattr(cache, "_usage", lambda: ({"a": 1 << 22, "b": 1 << 22}, {}))
    assert cache.room_for(1 << 22) is None
    assert cache.room_for(1 << 23) == (1 << 23) // 20


def test_the_windows_grow(web, local, monkeypatch):
    """The first rows come soon, and a long scan does not ask for few at a time."""
    web.files["t.fits"] = local.read_bytes()
    monkeypatch.setattr(remote_partial, "SCAN_WINDOW_BYTES", 40 * KB)
    monkeypatch.setattr(remote_partial, "MOST_WINDOW_BYTES", 200 * KB)
    scan = remote_partial.remote_scan(
        web.url("t.fits"), 2, columns=["N"], row_slice=None, batch_size=100
    )
    assert scan is not None and scan.room is None
    windows, batches = [], remote_partial.RemoteScan._batches

    def look(self, run, follow, first, end, later):
        windows.append((first, end))
        return batches(self, run, follow, first, end, later)

    monkeypatch.setattr(remote_partial.RemoteScan, "_batches", look)
    got = table.scan(web.url("t.fits"), 2, columns=["N"], batch_size=100)
    assert sum(batch.num_rows for batch in got) == ROWS
    sizes = [last - first for first, last in windows]
    assert sizes[1] == 2 * sizes[0] and max(sizes) <= 5 * sizes[0]
    assert sum(sizes) == ROWS and all(size % 100 == 0 for size in sizes)
    # Arrays of variable length count, too.
    lists = remote_partial.remote_scan(
        web.url("t.fits"), 2, columns=["LIST"], row_slice=None, batch_size=1
    )
    assert lists is not None and lists.window < scan.window / 2


# --- a file that changes, and several servers with one name --------------------------


@pytest.mark.parametrize("room", [200 * KB, None])
@pytest.mark.parametrize("is_there", [True, False])
@pytest.mark.parametrize("scan", [table.scan, table.scan_torch])
def test_a_scan_of_the_version_before(
    url, web, local, tmp_path, monkeypatch, scan, room, is_there
):
    """Another reader sees the new version before the scan has its first rows. In parts,
    it took as many rows of the new one as the old one had. It begins again now."""
    monkeypatch.setattr(range_cache.RangeCache, "room_for", lambda *_: room)
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE_TTL", "0")
    batches = scan(url, 2, columns=["N"], batch_size=100)
    other = tmp_path / "t.fits"
    shutil.copy(local, other)
    table.append_rows(str(other), {"N": torch.tensor([1], dtype=torch.int32)}, hdu=2)
    web.files["t.fits"] = other.read_bytes()
    if is_there:
        assert table.read(url, 2, row_slice=(0, 10)).num_rows == 10
    else:
        # Whoever knows that the old one is gone, and nothing of the new one.
        remote_partial.open_entry(url).invalidate()
    numbers = [int(number) for batch in batches for number in list(batch["N"])]
    assert numbers == [*range(ROWS), 1] and not _own_files()


def test_servers_that_give_the_same_file_another_time(web, local):
    """Without an ETag, nobody can say that their parts belong together. One answer with
    all of it does."""
    web.files["t.fits"] = local.read_bytes()
    web.has_etag = False
    answers = itertools.count()

    def names(command: str, names: dict[str, str]) -> dict[str, str]:
        when = 1_700_000_000 + next(answers) % 2
        return {**names, "Last-Modified": email.utils.formatdate(when, usegmt=True)}

    web.names = names
    url = web.url("t.fits")
    got = table.read(url, 2, columns=["N"], row_slice=(3000, 3100))
    assert got["N"].to_pylist() == list(range(3000, 3100))
    assert len(torchfits.read(url, hdu=2, start_row=50, num_rows=7)["N"]) == 7


# --- what is fetched -----------------------------------------------------------------


def _fetched() -> int:
    return range_cache.range_cache_stats()["bytes_fetched"]


@pytest.mark.parametrize("hdu", [None, "auto"])
def test_the_first_table_of_a_file_on_a_server(web, local, hdu):
    """None brought the whole file, and "auto" was an error."""
    web.files["t.fits"] = local.read_bytes()
    url, here = web.url("t.fits"), str(local)
    before = _fetched()
    for read in (table.read, table.read_torch):
        got = read(url, hdu, columns=["N"], row_slice=(0, 10))
        assert got["N"].__array__().tolist() == list(range(10))
    batches = table.scan(url, hdu, columns=["N"], row_slice=(0, 10))
    assert sum(batch.num_rows for batch in batches) == 10
    assert table.schema(url, hdu) == table.schema(here, hdu)
    assert _fetched() - before < len(web.files["t.fits"]) / 4
    assert {status for _path, status in web.sent} == {206}
    web.files["image.fits"] = image(1.0)
    with pytest.raises(torchfits.HDUTypeError, match="table"):
        table.read(web.url("image.fits"), hdu)


@pytest.fixture
def no_gaps(monkeypatch):
    """What lies between two parts is so expensive that nobody wants it."""
    monkeypatch.setattr(remote_partial, "DEFAULT_GAP_BYTES", 0)
    monkeypatch.setattr(remote_partial, "ROW_GAP_BYTES", 0)
    options = range_cache.RangeEntry.ensure.__kwdefaults__
    monkeypatch.setitem(options, "gap", 0)


def test_many_rows_that_are_far_apart(web, local, no_gaps):
    """From 256 parts on, all that is between them came along. In a table of 22 GB that
    is all of it for a thousand rows."""
    web.files["t.fits"] = local.read_bytes()
    url = web.url("t.fits")
    rows = list(range(3, ROWS, 7))
    table.read(url, 2, columns=["N"], rows=[0])
    before = _fetched()
    got = table.read(url, 2, columns=["N", "X"], rows=rows)
    assert got.equals(table.read(str(local), 2, columns=["N", "X"], rows=rows))
    # The first of them have come with the headers.
    assert len(rows) * 6 < _fetched() - before < len(rows) * 12


def test_arrays_that_are_all_over_the_heap(web, local, tmp_path, monkeypatch):
    """As after the rows have been sorted. Each part of the rows needs arrays from
    everywhere, so what has come has to stay after a while."""
    data = bytearray(local.read_bytes())
    path = tmp_path / "t.fits"
    header = torchfits.read_header(str(local), 2)
    width = header["NAXIS1"]
    begin = _data_start(bytes(data), 2)
    rows = torch.frombuffer(data, dtype=torch.uint8, count=ROWS * width, offset=begin)
    order = torch.randperm(ROWS, generator=torch.Generator().manual_seed(5))
    rows.view(ROWS, width)[:] = rows.view(ROWS, width)[order].clone()
    path.write_bytes(data)
    web.files["t.fits"] = bytes(data)
    monkeypatch.setattr(remote_partial, "SCAN_WINDOW_BYTES", 40 * KB)
    monkeypatch.setattr(range_cache.RangeCache, "room_for", lambda *_: 100 * KB)
    before = _fetched()
    batches = list(table.scan(web.url("t.fits"), 2, batch_size=50))
    assert pa.Table.from_batches(batches).equals(table.read(str(path), 2))
    assert _fetched() - before < 4 * len(data)


def _data_start(data: bytes, hdu: int) -> int:
    extents = list(iter_fits_hdus(io.BytesIO(data), len(data)))
    return extents[hdu].data_start


def test_names_of_files_that_have_gone_are_forgotten(tmp_path, monkeypatch):
    monkeypatch.setattr(one_version, "_growing", set())
    monkeypatch.setattr(one_version, "_most_growing", 10)
    here = tmp_path / "here.fits"
    here.touch()
    one_version.is_growing(str(here))
    for number in range(5000):
        one_version.is_growing(str(tmp_path / f"{number}.fits"))
    assert len(one_version._growing) <= 1001 and str(here) in one_version._growing


@pytest.mark.parametrize("is_whole", [False, True])
def test_what_is_known_is_not_read_again(web, local, monkeypatch, is_whole):
    """Reads of what is here already took half as long again, as each of them read the
    sidecar of the file, and all the cards of the table."""
    web.files["t.fits"] = local.read_bytes()
    url = web.url("t.fits")
    if is_whole:
        (copy,) = torchfits.stage([url])
        os.utime(copy, (1e9, 1e9))
    want = table.read_torch(url, 2, columns=["N"], row_slice=(0, 5))
    read, asked = [], len(web.log)
    for module, name in ((remote_partial, "card_text"), (_posix, "open_file")):
        does = getattr(module, name)
        monkeypatch.setattr(
            module, name, lambda what, *more, does=does: read.append(what) or does(what)
        )
    _same(table.read_torch(url, 2, columns=["N"], row_slice=(0, 5)), want)
    assert torchfits.read_header(url, 2)["NAXIS2"] == ROWS
    assert len(read) <= (0 if is_whole else 4) and len(web.log) == asked, read


# --- datasets --------------------------------------------------------------------------


def _numbers(batches: Any) -> list[int]:
    return [int(n) for batch in batches for n in batch["N"]]


def _came_in_parts(web: Web) -> bool:
    """And no more than that, but for one answer that was left when it had said how large
    the file is."""
    statuses = [status for _, status in web.sent]
    copies = Path(os.environ["TORCHFITS_CACHE_DIR"], "remote").glob("*.fits")
    return 206 in statuses and statuses.count(200) <= 1 and not list(copies)


@pytest.fixture
def large(web, local, monkeypatch) -> str:
    """The table on a server, for somebody to whom that is a large one."""
    web.files["t.fits"] = local.read_bytes()
    monkeypatch.setattr(remote_partial, "SCAN_WINDOW_BYTES", 1000 * KB)
    return web.url("t.fits")


@pytest.mark.parametrize("hdu", [2, "Table", None])
def test_a_dataset_of_some_rows_fetches_only_these(large, web, local, hdu):
    """It fetched the whole file: 22 GB for a thousand rows of a catalog."""
    url, before = large, _fetched()
    options = {"columns": ["N", "X", "LIST"], "row_slice": (1000, 1300)}
    data = FitsTableIterableDataset(url, hdu, batch_size=70, **options)
    want = FitsTableIterableDataset(str(local), hdu, batch_size=70, **options)
    for _ in range(2):
        got = list(data)
        assert len(got) == 300
        for one, other in zip(got, want, strict=True):
            _same(one, other)
        asked = len(web.log)
    assert len(web.log) == asked  # the second time, all of it is here
    assert _fetched() - before < len(web.files["t.fits"]) / 3
    assert _came_in_parts(web)


@pytest.mark.parametrize("why", ["budget", "disk"])
@pytest.mark.parametrize("as_batches", [False, True])
def test_a_dataset_that_has_no_room_on_the_disk(
    url, web, local, tmp_path, monkeypatch, as_batches, why
):
    """That was a CacheFullError, or more than the budget allows."""
    if why == "budget":
        monkeypatch.setenv("TORCHFITS_CACHE_MAX_BYTES", "1000000")
    else:
        usage = shutil.disk_usage(tmp_path)._replace(free=1_000_000)
        monkeypatch.setattr(shutil, "disk_usage", lambda _path: usage)
    options = {"as_batches": as_batches, "where": "X > 0", "batch_size": 90}
    data = FitsTableIterableDataset(url, 2, **options)
    want = FitsTableIterableDataset(str(local), 2, **options)
    for one, other in zip(data, want, strict=True):
        _same(one, other)
    assert _came_in_parts(web) and not _own_files()


@pytest.mark.parametrize("where", [None, "N > 4000"])
def test_a_dataset_in_memory_fetches_only_its_rows(large, web, local, where):
    options = {"columns": ["N", "NAME", "LIST"], "row_slice": slice(3500, 4200)}
    data = FitsTableDataset(large, 2, where=where, **options)
    want = FitsTableDataset(str(local), 2, where=where, **options)
    assert len(data) == len(want) == (700 if where is None else 199)
    for number in range(0, len(want), 50):
        _same(data[number][0], want[number][0])
    assert _came_in_parts(web)


@pytest.mark.parametrize("make", [FitsTableDataset, FitsTableIterableDataset])
@pytest.mark.parametrize(
    "wrong",
    [
        {"columns": ["NONE"]},
        {"where": "NONE > 3"},
        {"where": "N >"},
        {"hdu": 0},
        {"hdu": 9},
        {"hdu": "NONE"},
        {"row_slice": (5, 9, 2)},
        {"row_slice": (-5, 9)},
        {"row_slice": (9000, 9001)},
        {"row_slice": (7, 3)},
    ],
    ids=str,
)
def test_the_same_errors_as_for_a_file_here(large, local, make, wrong):
    said = []
    for path in (large, str(local)):
        try:
            data = make(path, **{"hdu": 2, "row_slice": (0, 10), **wrong})
            said.append(
                [len(data[n][0]) for n in range(len(data))]
                if make is FitsTableDataset
                else len(list(data))
            )
        except Exception as error:
            said.append((type(error), str(error).replace(path, "").split("(")[0]))
    assert said[0] == said[1]


@pytest.mark.parametrize("make", [FitsTableDataset, FitsTableIterableDataset])
def test_a_small_file_comes_whole(web, local, make):
    """With one request."""
    web.files["t.fits"] = local.read_bytes()
    make(web.url("t.fits"), 2, row_slice=(0, 10))
    assert web.sent == [("t.fits", 206)]


@pytest.mark.parametrize("make", [FitsTableDataset, FitsTableIterableDataset])
def test_a_small_file_without_room_for_it(web, local, make, monkeypatch):
    web.files["t.fits"] = local.read_bytes()
    monkeypatch.setenv("TORCHFITS_CACHE_MAX_BYTES", "1M")
    make(web.url("t.fits"), 2, row_slice=(0, 10))
    assert _came_in_parts(web)


def test_a_dataset_that_has_room_fetches_the_file_once(large, web):
    data = FitsTableIterableDataset(large, 2, batch_size=500)
    assert _numbers([{"N": [row["N"]]} for row in data]) == list(range(ROWS))
    asked = len(web.log)
    assert len(list(data)) == ROWS and len(web.log) == asked
    assert not _came_in_parts(web)


@pytest.mark.parametrize("start", ["fork", "spawn"])
def test_workers_share_the_rows_that_come_in_parts(url, monkeypatch, start):
    monkeypatch.setenv("TORCHFITS_CACHE_MAX_BYTES", "1000000")
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE_BYTES", "400000")
    monkeypatch.setenv("TORCHFITS_ALLOW_PRIVATE_HOSTS", "1")  # in fresh workers
    data = FitsTableIterableDataset(
        url, 2, columns=["N", "X"], as_batches=True, batch_size=100, row_slice=(7, 4907)
    )
    assert data._in_parts
    loader = torch.utils.data.DataLoader(
        data, batch_size=None, num_workers=3, multiprocessing_context=start
    )
    for _ in range(2):
        assert sorted(_numbers(loader)) == list(range(7, 4907))
    assert not _own_files()


def test_a_shuffled_dataset_in_parts(url, local, monkeypatch):
    monkeypatch.setenv("TORCHFITS_CACHE_MAX_BYTES", "1000000")
    options = {"columns": ["N"], "shuffle_buffer_size": 500, "seed": 3}
    got = _numbers(
        [{"N": [row["N"]]} for row in FitsTableIterableDataset(url, 2, **options)]
    )
    want = FitsTableIterableDataset(str(local), 2, **options)
    assert got == [int(row["N"]) for row in want] and got != sorted(got)


def test_a_file_that_changes_during_an_epoch(url, web, local, tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHFITS_CACHE_MAX_BYTES", "1000000")
    data = FitsTableIterableDataset(url, 2, columns=["N"], batch_size=50)
    rows = iter(data)
    first = [int(next(rows)["N"]) for _ in range(20)]
    assert first == list(range(20))
    other = tmp_path / "other.fits"
    shutil.copy(local, other)
    table.delete_rows(str(other), slice(0, 10), hdu=2)
    web.files["t.fits"] = other.read_bytes()
    with pytest.raises(range_fetch.RangeSourceChanged):
        list(rows)
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE_TTL", "0")
    assert [int(row["N"]) for row in data] == list(range(10, ROWS))


@pytest.mark.parametrize("readers", [1, 4])
def test_parts_do_not_fill_a_small_disk(web, local, monkeypatch, readers):
    """The size of a table was compared with the budget alone, so one of 2 MB filled a
    disk with 1.2 MB, as it has less than 256 MiB."""
    web.files["t.fits"], url = local.read_bytes(), web.url("t.fits")
    size, most = 1200 * KB, 0

    def disk_usage(_path: Any) -> Usage:
        return Usage(size, 0, max(0, size - _on_disk()))

    monkeypatch.setattr(shutil, "disk_usage", disk_usage)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    options = {"as_batches": True, "batch_size": 20, "world_size": readers}
    datasets = [
        FitsTableIterableDataset(url, 2, rank=rank, **options)
        for rank in range(readers)
    ]
    numbers = []
    for batches in itertools.zip_longest(*datasets, fillvalue={"N": []}):
        numbers += _numbers(batches)
        most = max(most, _on_disk())
    assert sorted(numbers) == list(range(ROWS)) and most < size
    numbers = FitsTableDataset(url, 2, columns=["N"])._data["N"].tolist()
    assert numbers == list(range(ROWS)) and _on_disk() < size
    assert _came_in_parts(web)


def test_a_full_disk_while_the_next_rows_are_written(url, local, monkeypatch):
    """What had come ahead was written without a second try, or a name for the error."""
    write, left = _posix.pwrite_all, [1]

    def pwrite_all(fd: int, data: Any, at: int) -> None:
        staged = "_write_staged" in {frame.name for frame in traceback.extract_stack()}
        if staged and left and left.pop():
            raise OSError(errno.ENOSPC, "No space left on device")
        write(fd, data, at)

    monkeypatch.setattr(_posix, "pwrite_all", pwrite_all)
    got = table.scan(url, 2, columns=["N"], batch_size=100)
    assert [n for batch in got for n in batch["N"].to_pylist()] == list(range(ROWS))
    assert not left
    left = [1] * 1000
    range_cache.default_range_cache().entry(range_fetch.range_source_for(url))
    with pytest.raises(torchfits.CacheFullError, match="no room for the parts"):
        list(table.scan(url, 2, columns=["X"], batch_size=100))


@pytest.mark.parametrize("make", [FitsTableDataset, FitsTableIterableDataset])
def test_pinned_files_are_no_room(web, local, monkeypatch, make):
    """They counted as such, and nothing could be evicted for the table."""
    for name in "ab":
        web.files[f"{name}.fits"] = image(1, 700)
    web.files["t.fits"] = local.read_bytes()
    torchfits.stage([web.url("a.fits")], pin=True)
    torchfits.stage([web.url("b.fits")])
    monkeypatch.setattr(shutil, "disk_usage", lambda _path: Usage(0, 0, 400 * KB))
    has = len(web.files["b.fits"]) + 400 * KB
    assert store.has_room_for(has) and not store.has_room_for(has + 1)
    monkeypatch.setenv("TORCHFITS_OFFLINE", "1")  # nor what cannot come again
    assert not store.has_room_for(has)
    monkeypatch.delenv("TORCHFITS_OFFLINE")
    monkeypatch.setattr(shutil, "disk_usage", lambda _path: Usage(0, 0, 0))
    web.sent.clear()
    data = make(web.url("t.fits"), 2, columns=["N"], row_slice=(0, 20))
    assert len(list(data) if make is FitsTableIterableDataset else data) == 20
    assert len(list(store.tiers()[0].root.glob("*.fits"))) == 2


@pytest.mark.parametrize("is_dataset", [True, False])
def test_a_budget_holds_during_a_scan(web, local, monkeypatch, is_dataset):
    """The rows stayed on the disk, as they took less than a tenth of what is free."""
    web.files["t.fits"], url = local.read_bytes(), web.url("t.fits")
    monkeypatch.setattr(remote_partial, "SCAN_WINDOW_BYTES", 40 * KB)
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE_BYTES", str(400 * KB))
    if is_dataset:
        monkeypatch.setenv("TORCHFITS_CACHE_MAX_BYTES", str(400 * KB))
        data = FitsTableIterableDataset(url, 2, as_batches=True, batch_size=100)
    for _ in range(2):
        asked = len(web.log)
        numbers = []
        for batch in data if is_dataset else table.scan_torch(url, 2, batch_size=100):
            numbers += batch["N"].tolist()
            assert _on_disk() < 600 * KB
        assert numbers == list(range(ROWS)) and len(web.log) > asked + 5


@pytest.mark.parametrize("make", [FitsTableDataset, FitsTableIterableDataset])
def test_datasets_of_a_staged_file_read_one_version(large, web, tmp_path, make):
    """Few rows came from the server, and many from the staged file, which is older."""
    torchfits.stage([large])
    other = tmp_path / "other.fits"
    other.write_bytes(web.files["t.fits"])
    table.delete_rows(str(other), slice(0, 10), hdu=2)
    web.files["t.fits"] = other.read_bytes()
    asked = len(web.log)
    for last in 10, 4000:
        data = make(large, 2, columns=["N"], row_slice=(0, last))
        data = data._data if make is FitsTableDataset else next(iter(data))
        assert int(data["N"].flatten()[0]) == 0
    assert len(web.log) == asked


@pytest.mark.parametrize("make", [FitsTableDataset, FitsTableIterableDataset])
@pytest.mark.parametrize("numbers", [torch.tensor, np.array, np.int64])
def test_rows_from_numbers_that_can_change(url, monkeypatch, make, numbers):
    """The windows of a scan were made by adding to the first number in place, so all of
    them were behind the last row."""
    monkeypatch.setenv("TORCHFITS_CACHE_MAX_BYTES", "1000000")
    rows = numbers(1000), numbers(3000)
    data = make(url, 2, columns=["N"], row_slice=rows)
    assert len(list(data) if make is FitsTableIterableDataset else data) == 2000
    for scan in table.scan, table.scan_torch:
        got = scan(url, 2, columns=["N"], row_slice=rows, batch_size=100)
        assert sum(len(batch["N"]) for batch in got) == 2000
    assert rows == (1000, 3000)


def test_a_file_that_changes_between_two_epochs(url, web, local, tmp_path, monkeypatch):
    """The next epoch ended with an error before its first row."""
    monkeypatch.setenv("TORCHFITS_CACHE_MAX_BYTES", "1000000")
    data = FitsTableIterableDataset(url, 2, columns=["N"], as_batches=True)
    versions, other = [web.files["t.fits"]], tmp_path / "other.fits"
    for gone in range(1, 4):
        other.write_bytes(versions[-1])
        table.delete_rows(str(other), slice(0, 10), hdu=2)
        versions.append(other.read_bytes())
    for number, version in enumerate(versions):
        web.files["t.fits"] = version
        assert _numbers(data) == list(range(10 * number, ROWS))
        web.files["t.fits"] = versions[number - 1]
        batches = table.scan(url, 2, columns=["N"], batch_size=1000)
        web.files["t.fits"] = version
        got = [n for batch in batches for n in batch["N"].to_pylist()]
        assert got == list(range(10 * number, ROWS))


@pytest.mark.parametrize("lazy", [False, True, None])
def test_a_copy_that_goes_before_it_is_open(web, local, monkeypatch, lazy):
    """Another process had evicted it. It is fetched again."""
    web.files["t.fits"] = local.read_bytes()
    left = [1]

    def open_table(path: str, hdu: Any) -> Any:
        if left:
            left.pop()
            os.unlink(path)
        return rows.open_table(path, hdu)

    monkeypatch.setattr(torchfits.data, "open_table", open_table)
    opened = rows.Scan._begin

    def begin(scan: Any) -> None:
        if left:
            left.pop()
            os.unlink(scan._path)
        opened(scan)

    monkeypatch.setattr(rows.Scan, "_begin", begin)
    options = {"columns": ["N"], "return_label": False}
    if lazy is None:
        data = FitsTableIterableDataset(web.url("t.fits"), 2, columns=["N"])
        assert [int(row["N"]) for row in data] == list(range(ROWS))
        left.append(1)
        assert len(list(data)) == ROWS
    else:
        data = FitsTableDataset(web.url("t.fits"), 2, lazy=lazy, **options)
        assert [int(data[n]["N"]) for n in (0, 4999)] == [0, 4999]
    assert not left and len(web.sent) == (3 if lazy is None else 2)


def test_a_dataset_in_parts_does_not_show_a_signature(large):
    signed = f"{large}?X-Amz-Signature=secret"
    for make in FitsTableDataset, FitsTableIterableDataset:
        data = make(signed, 2, row_slice=(0, 10))
        assert "t.fits" in repr(data) and "secret" not in repr(data)


@pytest.mark.parametrize("is_chunked", [False, True])
@pytest.mark.parametrize("make", [FitsTableDataset, FitsTableIterableDataset])
def test_a_server_that_only_gives_whole_files(large, web, make, is_chunked):
    """It is asked once."""
    web.has_ranges, web.is_chunked = False, is_chunked
    make(large, 2, row_slice=(0, 10))
    assert web.sent == [("t.fits", 200)]


@pytest.mark.parametrize("make", [FitsTableDataset, torchfits.read, table.read])
def test_a_url_without_a_file_leaves_no_lock(web, make):
    with pytest.raises(FileNotFoundError):
        make(web.url("none.fits"))
    assert not list(range_cache.default_range_cache().root.iterdir())
