"""A cache folder that several computers and users share, with what killed programs have
left there, on a disk that is too small."""

from __future__ import annotations

import dataclasses
import errno
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

import torchfits
from _web import image, serve
from torchfits import _cache_store as store
from torchfits import _decoded, _posix
from torchfits._io_engine import _read_pipeline, range_cache
from torchfits._sources import base as source_base
from torchfits._sources import fs
from torchfits._sources.http import HttpSource
from torchfits.cache import CacheFullError
from torchfits.cli.main import main
from torchfits.data import (
    FitsImageDataset,
    FitsImageIterableDataset,
    FitsStagedCutoutIterableDataset,
    make_loader,
)
from torchfits.data import datasets
from torchfits.data.remote import resolve_local_path
import contextlib
import hashlib
import json

SIDE = 200  # so a file has 164,160 bytes


@pytest.fixture
def web(monkeypatch):
    monkeypatch.setenv("TORCHFITS_ALLOW_PRIVATE_HOSTS", "1")
    with serve() as web:
        for n in range(8):
            web.files[f"{n}.fits"] = image(n, SIDE)
        yield web


@pytest.fixture
def shared(tmp_path, monkeypatch):
    folder = tmp_path / "shared"
    monkeypatch.setenv("TORCHFITS_CACHE_DIR", str(tmp_path / "own"))
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(folder))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    return folder


def test_each_computer_writes_its_own_part(tmp_path, shared, monkeypatch):
    """Two of them wrote into one file if locks do not go from one to the other."""
    local = tmp_path / "local"
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", str(local))
    name = "0" * 32 + ".fits"
    for folder, has_host in ((shared, True), (tmp_path / "to", True), (local, False)):
        names = set()
        for host in ("node1", "node2"):
            monkeypatch.setattr(store, "_HOST_TOKEN", host)
            names.add(store.partial_path(folder / name).name)
        assert len(names) == (2 if has_host else 1)
        assert {store.entry_of_partial(part) for part in names} == {name}


def test_a_file_that_is_longer_than_it_was_sent(web, shared, monkeypatch):
    """Whatever stands behind the last HDU is no fault of a FITS file, so only the
    number of bytes shows that something else was written, too."""
    download, times = HttpSource.download, []

    def with_more(self, tmp, **options):
        result = download(self, tmp, **options)
        times.append(result)
        if len(times) == 1:
            with open(tmp, "ab") as file:
                file.write(b"\0" * 2880)
            result = dataclasses.replace(result, payload=None)
        return result

    monkeypatch.setattr(HttpSource, "download", with_more)
    monkeypatch.setattr(source_base, "sleep", lambda seconds: None)
    path = resolve_local_path(web.url("3.fits"))
    assert len(times) == 2
    assert Path(path).read_bytes() == web.files["3.fits"]


@pytest.fixture
def leave_a_part(monkeypatch):
    """Leaves what a program leaves that is killed during a transfer. Nobody can set the
    time of the last change of a file, so this says it for these files."""
    last_change, changes = store._last_change, {}
    monkeypatch.setattr(
        store, "_last_change", lambda path: changes.get(str(path)) or last_change(path)
    )

    def leave(*args, age: float, **options):
        part = _leave_a_part(*args, **options)
        changes[str(part)] = time.time() - age
        return part

    return leave


def _leave_a_part(url: str, folder: Path, host: str | None, size=300_000):
    entry = store.entry_path(url, folder)
    folder.mkdir(exist_ok=True)
    part = (
        folder / f"{entry.name}.{host}.partial" if host else store.partial_path(entry)
    )
    part.write_bytes(b"\1" * size)
    Path(f"{part}.meta").write_text("{}")
    return part


def test_parts_of_killed_jobs_do_not_take_the_budget(
    web, shared, monkeypatch, leave_a_part
):
    """They counted as used, and good files went away for them: every file was fetched
    again and again."""
    monkeypatch.setenv("TORCHFITS_CACHE_MAX_BYTES", str(5 * 170_000))
    urls = [web.url(f"{n}.fits") for n in range(4)]
    own = leave_a_part(web.url("7.fits"), shared, None, age=5)
    old = leave_a_part(web.url("7.fits"), shared, "another", age=3600)
    new = leave_a_part(web.url("6.fits"), shared, "another", age=5, size=100)
    locked = leave_a_part(web.url("5.fits"), shared, None, age=3600, size=100)
    with store.entry_lock(store.entry_path(web.url("5.fits"), shared)):
        for _ in range(3):
            assert [int(torchfits.read(resolve_local_path(u))[0, 0]) for u in urls] == [
                *range(4)
            ]
    assert [web.asked(f"{n}.fits") for n in range(4)] == [1] * 4
    assert not own.exists() and not old.exists()
    assert not Path(f"{own}.meta").exists() and not Path(f"{old}.meta").exists()
    # Somebody still writes these.
    assert new.exists() and locked.exists()


def entries_of(folder: Path, count: int, size: int = 1000) -> list[Path]:
    folder.mkdir(exist_ok=True)
    made = [store.entry_path(f"http://there/{n}.fits", folder) for n in range(count)]
    for n, path in enumerate(made):
        path.write_bytes(b"x" * size)
        store.write_sidecar(path, {"fetched": 1000.0 + n, "size": size})
        os.utime(store.sidecar_path(path), (1000 + n // 7,) * 2)
    return made


def test_the_order_in_which_entries_go(shared):
    """Seven entries each have the same time of the last use, and one has no sidecar."""
    made = entries_of(shared, 50)
    store.sidecar_path(made[20]).unlink()
    os.utime(made[20], (1, 1))
    (tier,) = store.tiers()
    found = [path for path, size in store._least_recently_used(tier) if size == 1000]
    assert found == [made[20], *made[:20], *made[21:]]
    listed = sorted(store.list_entries(tier), key=lambda info: info.age_key)
    assert found == [info.path for info in listed]


def test_many_entries_are_not_looked_at_for_each_new_one(web, shared, monkeypatch):
    """With 30,000 entries in a cache at its budget, each new file took a second."""
    entries_of(shared, 100, 10_000)
    monkeypatch.setenv("TORCHFITS_CACHE_MAX_BYTES", "1000000")
    monkeypatch.setattr(store, "MANY_ENTRIES", 50)
    usage, times = store.tier_usage, []

    def slowly(tier):
        times.append(usage(tier))
        time.sleep(0.03)
        return times[-1]

    monkeypatch.setattr(store, "tier_usage", slowly)
    small = image(1, 10)  # of 5760 bytes
    for n in range(60):
        web.files[f"small-{n}.fits"] = small
        resolve_local_path(web.url(f"small-{n}.fits"))
        assert usage(store.tiers()[0]) <= 1_000_000
    # It has to go down by a twentieth each time, and fills up again in nine steps.
    assert len(times) < 40
    assert min(times) < 960_000
    # What has gone leaves nothing, not even the file of its lock.
    names = {info.path.name for info in store.list_entries(store.tiers()[0])}
    locks = {path.name for path in shared.glob(".*.lock")}
    assert locks <= {f".{name}.lock" for name in names}


def test_a_copy_with_the_time_of_its_original_is_new(web, shared):
    """A copy from a file system has it before it is complete. For a file from last year,
    another computer removed it at that moment."""
    part = _leave_a_part(web.url("1.fits"), shared, "another")
    os.utime(part, (1, 1))
    store.evict(store.tiers()[0], free_bytes=1)
    assert part.exists()


def test_a_folder_in_which_a_file_grows_is_not_quiet(tmp_path):
    folder = tmp_path / "work" / "attempt"
    folder.mkdir(parents=True)
    file = folder / "file"
    file.touch()
    time.sleep(0.3)
    assert store.is_quiet(folder.parent, 0.2) and store.is_quiet(file, 0.2)
    with open(file, "ab", buffering=0) as out:
        out.write(b"more")
    assert not store.is_quiet(folder.parent, 0.2) and not store.is_quiet(file, 0.2)
    assert not store.is_quiet(tmp_path / "gone", 0.2)


def test_the_clock_of_this_computer_is_wrong(web, shared, monkeypatch):
    """A clock that is two minutes ahead of the others made each transfer of another
    computer look as if it had stopped."""
    part = _leave_a_part(web.url("1.fits"), shared, "another")
    clock = time.time
    monkeypatch.setattr(time, "time", lambda: clock() + 120)
    store._clocks.clear()
    store.evict(store.tiers()[0], free_bytes=1)
    assert part.exists()


class SmallDisk:
    """The transfers of files fail as on a disk of this size."""

    def __init__(self, monkeypatch, folder: Path, size: int) -> None:
        self.size, self.folder = size, folder
        self.times_full = 0
        write, copy = store._write_file, fs.copy_file

        def check(tmp):
            if Path(tmp).parent == self.folder and self.used() > self.size:
                self.times_full += 1
                with open(tmp, "r+b") as file:
                    file.truncate(5000)
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(tmp))

        def and_check(download):
            def there(source, tmp, **options):
                result = download(source, tmp, **options)
                check(tmp)
                return result

            return there

        def write_there(tmp, data):  # what has come into memory first
            write(tmp, data)
            check(tmp)

        for kind in (HttpSource, fs.FileSource):
            monkeypatch.setattr(kind, "download", and_check(kind.download))
        monkeypatch.setattr(fs, "copy_file", and_check(copy))
        monkeypatch.setattr(store, "_write_file", write_there)

    def used(self) -> int:
        found = 0
        for path in self.folder.iterdir():
            try:
                found += path.stat().st_size
            except FileNotFoundError:
                pass
        return found


@pytest.mark.parametrize("batch_size", [1, 2, 3])
@pytest.mark.parametrize("kind", [FitsImageDataset, FitsImageIterableDataset])
def test_more_files_than_the_disk_can_hold(web, shared, monkeypatch, kind, batch_size):
    """What the loader fetches ahead took the room that was made for the next file, which
    had no second try: the training ended at a random place."""
    disk = SmallDisk(monkeypatch, shared, 4 * 170_000)
    paths = [web.url(f"{n}.fits") for n in range(8)]
    loader = make_loader(kind(paths), batch_size=batch_size, shuffle=False)
    for _ in range(3):
        batches = (b[0] if isinstance(b, tuple) else b for b in loader)
        found = [int(x[0, 0, 0]) for batch in batches for x in batch]
        assert found == list(range(8))
    assert disk.times_full
    assert disk.used() <= disk.size


def test_a_disk_with_files_that_have_to_stay(web, shared, monkeypatch):
    SmallDisk(monkeypatch, shared, 2 * 170_000)
    for n in range(2):
        store.set_pinned(Path(resolve_local_path(web.url(f"{n}.fits"))), True)
    with pytest.raises(CacheFullError, match="nothing is left that can be evicted"):
        resolve_local_path(web.url("2.fits"))
    assert not list(shared.glob("*.partial"))
    assert all(
        Path(info.path).exists() for info in store.list_entries(store.tiers()[0])
    )


def test_a_disk_of_the_node_that_is_smaller_than_the_shared_one(
    web, shared, tmp_path, monkeypatch
):
    """That was an OSError at the first file without room, for a dataset and for stage()."""
    local = tmp_path / "local"
    local.mkdir()
    disk = SmallDisk(monkeypatch, local, 4 * 170_000)
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", str(local))
    paths = [web.url(f"{n}.fits") for n in range(8)]
    loader = make_loader(FitsImageIterableDataset(paths), batch_size=2)
    for _ in range(2):
        batches = (b[0] if isinstance(b, tuple) else b for b in loader)
        assert [int(x[0, 0, 0]) for b in batches for x in b] == list(range(8))
    assert disk.times_full and disk.used() <= disk.size
    assert [web.asked(f"{n}.fits") for n in range(8)] == [
        1
    ] * 8  # the others are shared
    for info in store.list_entries(store.tiers()[0]):
        store.set_pinned(info.path, True)
    there = {info.path.name for info in store.list_entries(store.tiers()[0])}
    left = [p for p in paths if store.entry_path(p, local).name not in there]
    while disk.used() + 170_000 <= disk.size:
        store.set_pinned(Path(resolve_local_path(left.pop())), True)
    with pytest.raises(
        CacheFullError, match="or set TORCHFITS_LOCAL_CACHE to a larger"
    ):
        resolve_local_path(left.pop())


@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
@pytest.mark.parametrize("times", [1, 100])
@pytest.mark.parametrize(
    "kind",
    [
        "one",
        "many",
        "stage",
        pytest.param(
            "workers",
            marks=pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork"),
        ),
    ],
)
def test_the_shared_copy_goes_before_it_has_been_copied(
    web, shared, tmp_path, monkeypatch, kind, times
):
    """As when another computer has a budget for fewer files than both of them read at the
    same time. After four times in a row, that was the end of a training."""
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", str(tmp_path / "local"))
    left = dict.fromkeys(range(4), times)
    true_copy = fs.copy_file

    def copy_file(source, target):
        n = int(torchfits.read(str(source), cache_capacity=0)[0, 0])
        left[n] -= 1
        # Like the eviction of another process, this leaves alone what is locked.
        if left[n] >= 0:
            store.remove_entry(Path(source))
        true_copy(source, target)

    monkeypatch.setattr(fs, "copy_file", copy_file)
    urls = [web.url(f"{n}.fits") for n in range(4)]
    if kind == "one":
        found = [int(torchfits.read(resolve_local_path(url))[0, 0]) for url in urls]
    elif kind == "stage":
        found = [int(torchfits.read(path)[0, 0]) for path in torchfits.stage(urls)]
    else:
        # Only a worker that is forked has the `copy_file` of this test.
        workers = {"num_workers": 1, "multiprocessing_context": "fork"}
        loader = make_loader(
            FitsImageIterableDataset(urls),
            batch_size=2,
            **(workers if kind == "workers" else {}),
        )
        batches = (b[0] if isinstance(b, tuple) else b for b in loader)
        found = [int(x[0, 0, 0]) for b in batches for x in b]
    assert found == [0, 1, 2, 3]
    if kind != "workers":
        assert all(n == (0 if times == 1 else 96) - (times == 1) for n in left.values())
        assert {web.asked(f"{n}.fits") for n in range(4)} == {min(times, 3) + 1}


@pytest.mark.parametrize("reads", [2, 3, 4])
def test_the_copy_goes_before_it_has_been_read(web, shared, monkeypatch, reads):
    """The same for an item of a dataset: others can evict it before it is open."""
    left = dict.fromkeys(range(4), reads)
    true_read = datasets._read_image

    def read_image(path, *args, **kwargs):
        n = int(torchfits.read(path, cache_capacity=0)[0, 0])  # each has its number
        left[n] -= 1
        if left[n] > 0:
            os.unlink(path)
        return true_read(path, *args, **kwargs)

    monkeypatch.setattr(datasets, "_read_image", read_image)
    urls = [web.url(f"{n}.fits") for n in range(4)]
    assert [int(x[0, 0, 0]) for x in FitsImageIterableDataset(urls)] == [0, 1, 2, 3]
    left.update(dict.fromkeys(range(4), reads))
    data = FitsImageDataset(urls)
    assert [int(data[n][0][0, 0, 0]) for n in range(4)] == [0, 1, 2, 3]


def test_a_shared_disk_without_room(web, shared, tmp_path, monkeypatch):
    """The disk of the node still has some."""
    shared.mkdir()
    SmallDisk(monkeypatch, shared, 1000)
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", str(tmp_path / "local"))
    paths = [web.url(f"{n}.fits") for n in range(3)]
    assert [int(torchfits.read(resolve_local_path(p))[0, 0]) for p in paths] == [
        0,
        1,
        2,
    ]
    assert not list(shared.glob("*.fits")) and not list(shared.glob("*.partial"))


@pytest.mark.parametrize("place", ["cache", "folder", "copies"])
def test_stage_does_not_evict_what_it_has_staged(
    web, shared, tmp_path, monkeypatch, place
):
    """It gave the paths of eight files, of which four were not there any more."""
    folder = shared if place == "cache" else tmp_path / "to"
    folder.mkdir()
    SmallDisk(monkeypatch, folder, 4 * 170_000 + 1000)
    urls = [web.url(f"{n}.fits") for n in range(8)]
    if place == "copies":
        monkeypatch.setattr(store, "fill_small_file", lambda *_, **__: None)
        urls = [str(tmp_path / f"{n}.fits") for n in range(8)]
        for n, url in enumerate(urls):
            Path(url).write_bytes(web.files[f"{n}.fits"])
    to = {} if place == "cache" else {"to": folder}
    web.files["other.fits"] = image(9, SIDE)
    (other,) = torchfits.stage(web.url("other.fits"), **to)
    with pytest.raises(CacheFullError) as caught:
        torchfits.stage(urls, workers=2, **to)
    assert not os.path.exists(other)  # of an earlier call
    staged = list(caught.value.stage_result)
    assert 3 <= len(staged) <= 4 and all(map(os.path.exists, staged))
    assert len(caught.value.failures) == 8 - len(staged)
    # Once more whenever the transfer of the other worker may leave room, after a pause
    # that is twice as long each time. On a busy computer 1 of 16 took four.
    assert max(web.asked(f"{n}.fits") for n in range(8)) <= 8


def test_a_decoded_copy_on_a_full_disk(web, shared, monkeypatch):
    """Making room must not take away what the copy is made of."""
    made = _decoded.write_fits_layout
    url = web.url("0.fits")
    others = [Path(resolve_local_path(web.url(f"{n}.fits"))) for n in (1, 2, 3)]
    left = [2]

    def on_a_full_disk(source, target):
        if left[0]:
            left[0] -= 1
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(target))
        return made(source, target)

    monkeypatch.setattr(_decoded, "write_fits_layout", on_a_full_disk)
    source = Path(resolve_local_path(url))
    os.utime(store.sidecar_path(source), (1, 1))  # it would be the first one to go
    found, _ = FitsImageDataset([url], cache_layout="fits")[0]
    assert found.unique().tolist() == [0]
    assert source.exists() and not all(other.exists() for other in others)
    assert web.asked("0.fits") == 1


KILLED = """
import sys, torch
from torchfits.data import FitsStagedCutoutIterableDataset
url, folder = sys.argv[1:]
data = FitsStagedCutoutIterableDataset([url], 5, 4, staging_dir=folder)
items = iter(data)
next(items)
print("has begun", flush=True)
sys.stdin.read()
"""


@pytest.mark.skipif(sys.platform == "win32", reason="has no flock")
def test_the_mosaics_of_a_killed_job_go_away(web, shared, tmp_path, monkeypatch):
    folder = tmp_path / "staging"
    old = folder / "it-other-1"  # nobody can tell whose it is
    old.mkdir(parents=True)
    command = [sys.executable, "-c", KILLED, web.url("1.fits"), str(folder)]
    pipes = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE}
    jobs = [subprocess.Popen(command, **pipes) for _ in range(2)]
    try:
        for job in jobs:
            assert job.stdout.readline() == b"has begun\n"
        assert len(list(folder.iterdir())) == 3

        def go_through() -> int:
            data = FitsStagedCutoutIterableDataset(
                [web.url("2.fits")], 3, 4, staging_dir=folder
            )
            assert [int(cut[0, 0, 0]) for cut in data] == [2, 2, 2]
            return len(list(folder.iterdir()))

        jobs[0].kill()
        jobs[0].wait()
        assert go_through() == 3  # which is too new
        monkeypatch.setattr(store, "_SILENCE", -1.0)
        assert go_through() == 2
        assert jobs[1].poll() is None
    finally:
        for job in jobs:
            job.communicate(b"")
    assert old.exists() and jobs[1].returncode == 0
    assert list(folder.iterdir()) == [old]


def test_parts_of_files_have_a_folder_for_each_user(web, shared, monkeypatch):
    """Those of another user may not even be read: PermissionError for ever."""
    folder = range_cache.range_cache_root()
    assert folder.name == "ranges"
    folder.mkdir(parents=True)
    assert range_cache.range_cache_root() == folder
    # A folder that this user can use is one for a second.
    assert range_cache._usable is not None and range_cache._usable[1] == folder
    monkeypatch.setattr(range_cache, "_usable", None)
    monkeypatch.setattr(_posix, "owned_by_other_user", lambda st: True)
    user = str(os.getuid())
    assert range_cache.range_cache_root() == folder / user
    access, refused = os.access, [folder]
    monkeypatch.setattr(
        os,
        "access",
        lambda path, mode: Path(path) not in refused and access(path, mode),
    )
    mine = folder.with_name(f"ranges-{user}")
    assert range_cache.range_cache_root() == mine
    refused.append(folder.parent)
    assert range_cache.range_cache_root() == folder  # so the error names this one
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", str(shared.with_name("local")))
    assert range_cache.range_cache_root() == shared.with_name("local") / "ranges"
    refused.remove(folder.parent)
    monkeypatch.setenv("TORCHFITS_HTTP_PARTIAL", "1")
    url = web.url("5.fits")
    assert torchfits.read_subset(url, 0, 3, 3, 5, 5).tolist() == [[5, 5], [5, 5]]
    assert list(mine.iterdir()) and not list(folder.iterdir())
    refused += [folder.parent, mine]
    torchfits.read_subset(url, 0, 3, 3, 5, 5)
    mine = range_cache.range_cache_root()
    assert mine == shared.with_name("local") / "ranges" and list(mine.iterdir())
    # In a new process, nothing else says that this folder is in use.
    monkeypatch.delitem(sys.modules, range_cache.__name__)
    torchfits.cache.clear_all_caches()
    assert not list(mine.iterdir())


def _as_another_user(folder: Path, base: str) -> None:
    """What somebody can do with a shared folder that they cannot write, or whose lock
    files they cannot write."""
    shared, local = folder / "shared", folder / "local"
    urls = [f"{base}/{n}.fits" for n in range(8)]

    def number(url: str) -> int:
        return int(torchfits.read(resolve_local_path(url))[0, 0])

    def lets_write(mode_of_files: int, mode_of_folder: int) -> None:
        shared.chmod(0o777)
        for path in shared.iterdir():
            path.chmod(mode_of_files)
        shared.chmod(mode_of_folder)

    os.environ["TORCHFITS_LOCAL_CACHE"] = "off"
    first = [Path(resolve_local_path(url)) for url in urls[:4]]
    assert {path.parent for path in first} == {shared}
    before = sorted(path.name for path in shared.iterdir())
    lets_write(0o444, 0o555)
    # Without a folder of their own: what is there can be read, and nothing else.
    assert [number(url) for url in urls[:4]] == [0, 1, 2, 3]
    with pytest.raises(PermissionError):
        resolve_local_path(urls[4])
    # With one, the rest goes there. The locks made even the first ones an error.
    os.environ["TORCHFITS_LOCAL_CACHE"] = str(local)
    assert [number(url) for url in urls[:6]] == [0, 1, 2, 3, 4, 5]
    assert len(list(torchfits.stage(urls[6:]))) == 2
    assert [number(url) for url in urls] == list(range(8))
    assert sorted(path.name for path in shared.iterdir()) == before
    # Nor can they look into it. That was a PermissionError for everything.
    lets_write(0o444, 0)
    os.environ["TORCHFITS_LOCAL_CACHE"] = str(folder / "second")
    os.environ["TORCHFITS_RANGE_CACHE"] = str(shared / "ranges")
    assert [number(url) for url in urls[:2]] == [0, 1]
    assert len(list(torchfits.stage(urls[2:4]))) == 2
    assert torchfits.read_subset(urls[4], 0, 3, 3, 5, 5).tolist() == [[4, 4], [4, 4]]
    assert range_cache.range_cache_root() == folder / "second" / "ranges"
    # Everybody may write into the folder, but not into the locks of the others. When an
    # entry is gone, nobody else could fetch it again.
    os.environ["TORCHFITS_LOCAL_CACHE"] = "off"
    lets_write(0o444, 0o777)
    first[0].unlink()
    part = store.partial_path(first[0])
    part.touch(0o444)
    assert number(urls[0]) == 0
    assert first[0].exists() and not part.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="has other permissions")
def test_a_folder_of_another_user(web, tmp_path):
    command = [sys.executable, "-P", __file__, str(tmp_path), web.base]
    if os.geteuid() == 0:
        rights = "--bounding-set=-dac_override,-dac_read_search"
        command = ["setpriv", rights, *command]
        if shutil.which("setpriv") is None:
            pytest.skip("needs setpriv to give up rights")
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(sys.path),
        "TORCHFITS_CACHE_DIR": str(tmp_path / "own"),
        "TORCHFITS_REMOTE_CACHE": str(tmp_path / "shared"),
    }
    done = subprocess.run(
        command, capture_output=True, text=True, timeout=120, env=environment
    )
    assert done.returncode == 0, done.stderr[-3000:]


@pytest.mark.parametrize("mask, mode", [(0, 0o666), (0o022, 0o644), (0o002, 0o664)])
def test_the_umask_says_who_can_use_a_lock(web, shared, mask, mode):
    before = os.umask(mask)
    try:
        path = Path(resolve_local_path(web.url("1.fits")))
    finally:
        os.umask(before)
    assert store.lock_path(path).stat().st_mode & 0o777 == mode


if __name__ == "__main__":
    os.umask(0o022)
    _as_another_user(Path(sys.argv[1]), sys.argv[2])


# --- offline, pinned files, and locks -------------------------------------------------


@pytest.fixture
def two_tiers(tmp_path, shared, monkeypatch):
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", str(tmp_path / "local"))
    return store.tiers()


def test_a_file_that_is_back_when_the_error_is_explained(web, shared, monkeypatch):
    """It was gone when it should be opened, and another process had fetched it again a
    moment later. That was a RuntimeError, after which nobody tried again."""
    explain, reads = _read_pipeline.raise_lookup_failure, []
    find = datasets._local_read_path

    def goes(path, **options):
        found = find(path, **options)
        reads.append(found)
        if len(reads) == 1:
            os.rename(found, found + ".away")
        return found

    def comes_back(path, *args, **options):
        if os.path.exists(f"{path}.away"):
            os.rename(f"{path}.away", path)
        return explain(path, *args, **options)

    monkeypatch.setattr(datasets, "_local_read_path", goes)
    monkeypatch.setattr(_read_pipeline, "raise_lookup_failure", comes_back)
    image, _label = FitsImageDataset([web.url("3.fits")])[0]
    assert float(image[0, 0, 0]) == 3.0 and len(reads) == 2


def test_offline_a_full_disk_makes_room_too(web, two_tiers, monkeypatch):
    """It was an OSError without the name of a file, and nothing was evicted."""
    local, there = two_tiers
    urls = [web.url(f"{n}.fits") for n in range(4)]
    torchfits.stage(urls)
    for url in urls[2:]:
        store.remove_entry(store.entry_path(url, local.root))
    monkeypatch.setenv("TORCHFITS_OFFLINE", "1")
    true_copy, tries = fs.copy_file, []

    def copy_file(source, target):
        tries.append(source)
        if len(list(Path(local.root).glob("*.fits"))) == 2:
            raise OSError(errno.ENOSPC, "No space left on device")
        true_copy(source, target)

    monkeypatch.setattr(fs, "copy_file", copy_file)
    paths = torchfits.stage(urls[2:3])
    assert float(torchfits.read(paths[0])[0, 0]) == 2.0 and len(tries) == 2


def test_offline_nobody_removes_the_only_copy(web, two_tiers, monkeypatch):
    local, there = two_tiers
    urls = [web.url(f"{n}.fits") for n in range(4)]
    torchfits.stage(urls)
    store.remove_entry(store.entry_path(urls[0], there.root))
    for url in urls[1:]:
        store.remove_entry(store.entry_path(url, local.root))
    monkeypatch.setenv("TORCHFITS_OFFLINE", "1")
    monkeypatch.setenv("TORCHFITS_CACHE_MAX_BYTES", str(3 * 170_000))
    dataset = FitsImageDataset(urls)
    seen = [int(dataset[n][0][0, 0, 0]) for n in (0, 1, 2, 3, 0, 1)]
    assert seen == [0, 1, 2, 3, 0, 1]
    assert len(list(Path(local.root).glob("*.fits"))) <= 3


def test_prune_keeps_what_somebody_pins_meanwhile(web, shared, monkeypatch, capsys):
    urls = [web.url(f"{n}.fits") for n in range(3)]
    paths = [Path(path) for path in torchfits.stage(urls)]
    remove, seen = store.remove_entry, []

    def remove_entry(path, **options):
        if not seen:
            store.set_pinned(paths[2], True)
        seen.append(path)
        return remove(path, **options)

    monkeypatch.setattr(store, "remove_entry", remove_entry)
    assert main(["cache", "prune", "--all"]) == 0
    assert [path.exists() for path in paths] == [False, False, True]
    assert "pinned by now" in capsys.readouterr().out


def test_pins_over_the_budget_do_not_cost_a_look_each_time(
    web, shared, monkeypatch, tmp_path
):
    urls = [web.url(f"{n}.fits") for n in range(8)]
    torchfits.stage(urls[:3], pin=True)
    monkeypatch.setenv("TORCHFITS_CACHE_MAX_BYTES", "300000")
    looks, usage = [], store.tier_usage

    def tier_usage(tier):
        looks.append(tier)
        time.sleep(0.05)  # as with very many files
        return usage(tier)

    monkeypatch.setattr(store, "tier_usage", tier_usage)
    monkeypatch.setattr(store, "_known_tiers", {})
    for url in urls[3:]:
        resolve_local_path(url)
    assert 0 < len(looks) <= 3
    # What came within the next seconds stayed for good, for nobody looked any more.
    assert len(list(shared.glob("*.fits"))) == 4


def test_a_damaged_entry_that_another_process_has_replaced(web, shared, monkeypatch):
    """Between the look at it and its removal, another one had fetched and pinned it."""
    url = web.url("1.fits")
    path = Path(resolve_local_path(url))
    good, is_complete = path.read_bytes(), store.entry_is_complete_for
    looks = []

    def entry_is_complete_for(source, entry):
        found = is_complete(source, entry)
        looks.append(found)
        if len(looks) == 1:
            path.write_bytes(good)
            store.set_pinned(path, True)
        return found

    monkeypatch.setattr(store, "entry_is_complete_for", entry_is_complete_for)
    os.truncate(path, 5760)
    asked = len(web.log)
    assert resolve_local_path(url) == str(path)
    assert looks == [False, True] and len(web.log) == asked
    assert path.read_bytes() == good and store.is_pinned(path)


@pytest.mark.parametrize("pin", [False, True])
def test_a_url_that_does_not_exist_leaves_nothing(web, shared, pin):
    with pytest.raises(FileNotFoundError):
        torchfits.stage([web.url("none.fits")], pin=pin)
    assert os.listdir(shared) == []


def test_a_note_that_nobody_may_read(web, shared, monkeypatch):
    """It could say that the file is pinned."""
    path = Path(resolve_local_path(web.url("1.fits")))
    assert not store.is_pinned(path)
    open_file = _posix.open_file

    def refuse(name, *args):
        if str(name).endswith(".json"):
            raise PermissionError(errno.EACCES, "Permission denied", str(name))
        return open_file(name, *args)

    monkeypatch.setattr(_posix, "open_file", refuse)
    assert store.is_pinned(path)
    assert not store.remove_entry(path, unless_pinned=True) and path.exists()


def test_a_lock_that_others_always_remove(shared, monkeypatch, caplog):
    """The whole folder counted as one without locks from then on."""
    shared.mkdir()
    entry = shared / ("0" * 32 + ".fits")
    is_removed = source_base.is_removed

    def is_removed_by_others(fd, path):
        return path == store.lock_path(entry) or is_removed(fd, path)

    with monkeypatch.context() as patch:
        patch.setattr(source_base, "is_removed", is_removed_by_others)
        for _ in range(4):
            with store.entry_lock(entry):
                pass
    assert "again and again" in caplog.text
    assert not store._lockless(entry)
    assert os.listdir(shared) == [store.lock_path(entry).name]


def test_a_damaged_entry_comes_back_pinned(web, shared):
    """Its pin went away with it, so that the budget could evict the new one."""
    url = web.url("1.fits")
    (path,) = map(Path, torchfits.stage([url], pin=True))
    size = path.stat().st_size
    os.truncate(path, 5760)
    assert resolve_local_path(url) == str(path)
    assert path.stat().st_size == size and store.is_pinned(path)
    os.truncate(path, 5760)
    assert torchfits.stage([url]) == [str(path)]
    assert path.stat().st_size == size and store.is_pinned(path)


@pytest.fixture
def give_away(monkeypatch):
    """Makes a file one of another user, which this one may only read."""
    theirs = []
    real_open, real_access = _posix.open, os.access

    def may_not_write(path):
        return any(
            os.path.exists(path) and os.path.samestat(os.stat(path), os.fstat(f))
            for f in theirs
        )

    def open_file(path, flags, *mode):
        if flags & (os.O_RDWR | os.O_WRONLY) and may_not_write(path):
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        return real_open(path, flags, *mode)

    monkeypatch.setattr(_posix, "open", open_file)
    monkeypatch.setattr(
        os,
        "access",
        lambda path, mode: not may_not_write(path) and real_access(path, mode),
    )
    with contextlib.ExitStack() as opened:  # so that no other file gets its number
        yield lambda path: theirs.append(
            opened.enter_context(open(path, "rb")).fileno()
        )


needs_flock = pytest.mark.skipif(sys.platform == "win32", reason="has no flock")


@needs_flock
def test_a_lock_that_this_user_may_only_read(web, shared, give_away, monkeypatch):
    """Whoever came second could not fetch the file again once it was gone."""
    path = Path(resolve_local_path(web.url("3.fits")))
    path.unlink()
    give_away(store.lock_path(path))
    assert int(torchfits.read(resolve_local_path(web.url("3.fits")))[0, 0]) == 3
    # It still is a lock.
    held = store._try_entry_lock(path)
    monkeypatch.setenv("TORCHFITS_LOCK_TIMEOUT", "0.01")
    with pytest.raises(TimeoutError, match="has been held by another"):
        store.acquire_entry_lock(path)
    store._release(held)


NAME = "0" * 32 + ".fits"


@needs_flock
def test_a_lock_that_only_its_user_can_take(shared, give_away, monkeypatch):
    """NFS wants a file that is open for writing."""
    import fcntl

    shared.mkdir()
    store.lock_path(shared / NAME).touch()
    give_away(store.lock_path(shared / NAME))

    def on_nfs(fd, how):
        raise OSError(errno.EBADF, os.strerror(errno.EBADF))

    monkeypatch.setattr(fcntl, "flock", on_nfs)
    with pytest.raises(PermissionError, match="lock"):
        store.acquire_entry_lock(shared / NAME)


@needs_flock
def test_the_first_copy_to_a_node_needs_no_lock(web, shared, tmp_path, monkeypatch):
    """The file is complete in the shared folder, and another user has its lock file."""
    resolve_local_path(web.url("3.fits"))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", str(tmp_path / "local"))
    monkeypatch.setenv("TORCHFITS_LOCK_TIMEOUT", "0.01")
    held = store._try_entry_lock(store.entry_path(web.url("3.fits"), shared))
    path = Path(resolve_local_path(web.url("3.fits")))
    store._release(held)
    assert path.parent == tmp_path / "local"
    assert path.read_bytes() == web.files["3.fits"]
    assert web.asked("3.fits") == 1


@needs_flock
def test_a_part_of_another_user(web, shared, give_away):
    """The job of the other one was killed, and nobody else could fetch the file."""
    shared.mkdir()
    part = store.partial_path(store.entry_path(web.url("3.fits"), shared))
    part.write_bytes(web.files["3.fits"][:5000])
    etag = hashlib.sha256(web.files["3.fits"]).hexdigest()[:16]
    Path(f"{part}.meta").write_text(json.dumps({"etag": f'"{etag}"'}))
    give_away(part)
    path = Path(resolve_local_path(web.url("3.fits")))
    assert path.read_bytes() == web.files["3.fits"]


def test_prune_keeps_what_is_pinned_meanwhile(web, shared, monkeypatch, capsys):
    path = Path(resolve_local_path(web.url("3.fits")))
    match = store.match_entries

    def then_pin(entries, patterns):
        found = match(entries, patterns)
        store.set_pinned(path, True)
        return found

    monkeypatch.setattr(store, "match_entries", then_pin)
    assert main(["cache", "prune", "--all"]) == 0
    assert path.exists() and "or pinned by now" in capsys.readouterr().out
