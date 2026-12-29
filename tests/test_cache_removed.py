"""Somebody removes the files of the cache while an entry is filled: ``rm -r`` by hand,
or a job that cleans up. The entry is made again, and no two processes write one entry."""

from __future__ import annotations

import errno
import os
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import pytest

import torchfits
from _web import Web, image, serve
from torchfits import _cache_store as store
from torchfits import _decoded as decoded
from torchfits import _posix
from torchfits._io_engine import range_cache
from torchfits.data import FitsImageDataset, remote

fcntl = pytest.importorskip("fcntl")
T = TypeVar("T")


@pytest.fixture(autouse=True)
def cache(monkeypatch, tmp_path) -> Path:
    folder = tmp_path / "cache"
    monkeypatch.setenv("TORCHFITS_CACHE_DIR", str(folder))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    monkeypatch.setenv("TORCHFITS_ALLOW_PRIVATE_HOSTS", "1")
    for name in ("TORCHFITS_RANGE_CACHE", "TORCHFITS_REMOTE_CACHE"):
        monkeypatch.delenv(name, raising=False)
    return folder


@pytest.fixture
def web():
    with serve() as server:
        yield server


def _stage(url: str) -> list:
    return torchfits.read(torchfits.stage(url).paths[0]).unique().tolist()


def _resolve(url: str) -> list:
    return torchfits.read(remote.resolve_local_path(url)).unique().tolist()


def _dataset(url: str) -> list:
    images = FitsImageDataset([url], hdu=0, return_label=False)
    return images[0].unique().tolist()


READS = {"stage": _stage, "resolve_local_path": _resolve, "dataset": _dataset}


def _remove_during(web: Web, cache: Path, times: int) -> list[str]:
    """Remove the cache during the next *times* transfers of data; what was asked."""
    asked: list[str] = []

    def cut(path: str) -> None:
        asked.append(path)
        if len(asked) <= times:
            shutil.rmtree(cache, ignore_errors=True)

    web.cut = cut
    return asked


@pytest.mark.parametrize("read", READS)
def test_the_folder_goes_during_a_transfer(web: Web, cache: Path, read: str):
    web.files["a.fits"] = image(5)
    asked = _remove_during(web, cache, 1)
    assert READS[read](web.url("a.fits")) == [5]
    assert len(asked) >= 2


@pytest.mark.parametrize("when", [1, 2, 4])
@pytest.mark.parametrize("read", ["stage", "prefetch", "dataset"])
def test_the_folder_goes_during_one_of_many_transfers(
    web: Web, cache: Path, read: str, when: int
):
    """Files that are too large to be kept in memory until they are promoted."""
    assert 750 * 750 * 4 > remote.SMALL_OBJECT_BYTES
    names = [f"{number}.fits" for number in range(4)]
    web.files.update({name: image(int(name[0]), side=750) for name in names})
    asked: list[str] = []
    is_gone = threading.Event()

    def cut(path: str) -> None:
        asked.append(path)
        if len(asked) == when:
            shutil.rmtree(cache, ignore_errors=True)
            is_gone.set()

    web.cut = cut
    urls = [web.url(name) for name in names]
    if read == "stage":
        # An entry that was there before the folder went is gone with it.
        assert len(torchfits.stage(urls).paths) == 4
        return
    if read == "dataset":
        images = FitsImageDataset(urls, hdu=0, return_label=False)
        found = [images[number].unique().tolist() for number in range(4)]
    else:
        remote.prefetch_urls(urls)
        # On a slow disk the files go one after the other, also those that are new.
        assert is_gone.wait(60)
        found = [_resolve(url) for url in urls]
    assert found == [[0], [1], [2], [3]]


def _wait_for(found: Callable[[], T]) -> T:
    end = time.monotonic() + 20
    while not (it := found()):
        assert time.monotonic() < end
        time.sleep(0.001)
    return it


@pytest.mark.parametrize("breaks_off", [False, True])
def test_what_another_process_has_begun_is_not_looked_at(
    web: Web, cache: Path, monkeypatch, breaks_off: bool
):
    """After the folder has gone, the new partial file of an entry can be of anybody."""
    web.files["a.fits"] = image(5, side=900)
    begun = []

    def halfway(path: str) -> None:
        if begun:
            return
        entry = _wait_for(lambda: list(cache.rglob("*.partial")))[0]
        shutil.rmtree(cache)
        entry.parent.mkdir(parents=True)
        # Of another process that has just begun: all of the length, and no data yet.
        entry.write_bytes(bytes(len(web.files["a.fits"])))
        begun.append(os.stat(entry))
        if breaks_off:
            raise ConnectionError

    web.halfway = halfway
    looked = []
    validate = store._validate_payload

    def look(source, tmp, result):
        looked.append(os.path.samestat(os.stat(tmp), begun[0]))
        return validate(source, tmp, result)

    monkeypatch.setattr(store, "_validate_payload", look)
    assert _stage(web.url("a.fits")) == [5]
    assert len(web.sent) == 2
    assert len(looked) == 1
    assert not list(cache.rglob("*.partial"))


def test_the_folder_goes_again_and_again(web: Web, cache: Path):
    """There is an end, with an error that says it."""
    web.files["a.fits"] = image(5)
    asked = _remove_during(web, cache, 1000)
    with pytest.raises(FileNotFoundError):
        torchfits.stage(web.url("a.fits"))
    assert len(asked) == store.MOST_NEW_ENTRIES
    web.cut = lambda path: None
    assert _stage(web.url("a.fits")) == [5]


def test_the_folder_goes_while_an_image_is_decoded(tmp_path, cache, monkeypatch):
    path = tmp_path / "a.fits"
    path.write_bytes(image(5))
    origin = decoded.origin_of(str(path))
    write, made = decoded.write_fits_layout, []

    def write_and_lose(*args, **kwargs):
        made.append(write(*args, **kwargs))
        if len(made) == 1:
            shutil.rmtree(cache)
        return made[-1]

    monkeypatch.setattr(decoded, "write_fits_layout", write_and_lose)
    entry, is_new = decoded.ensure_derived(origin, "fits")
    assert is_new and entry.is_file() and len(made) == 2


def test_a_missing_origin_is_not_a_removed_entry(tmp_path):
    asked = []

    def fill():
        asked.append(1)
        open(tmp_path / "other.fits")

    with pytest.raises(FileNotFoundError):
        store.begin_again_if_removed(tmp_path / "a.fits", fill)
    assert len(asked) == 1


def test_a_lock_whose_file_goes_while_somebody_waits(cache: Path):
    """The one who waited takes the lock of the new file, as the next process does."""
    entry = cache / "a.fits"
    cache.mkdir()
    path = store.lock_path(entry)
    path.parent.mkdir(exist_ok=True)
    other = os.open(path, os.O_CREAT | os.O_RDWR)
    fcntl.flock(other, fcntl.LOCK_EX)
    held = []
    waits = threading.Thread(
        target=lambda: held.append(store.acquire_entry_lock(entry))
    )
    waits.start()
    waits.join(0.2)
    assert not held
    path.unlink()
    os.close(other)
    waits.join(10)
    assert os.path.samestat(os.fstat(store._held[str(entry)]), os.stat(path))
    store.check_lock(entry)
    path.unlink()
    with pytest.raises(store.EntryRemoved):
        store.check_lock(entry)
    held[0].release()
    assert str(entry) not in store._held


def test_a_file_system_that_does_not_count_names(cache: Path, monkeypatch):
    """Some give 0 for every file; a lock there is no reason to begin again for ever."""
    entry = cache / "a.fits"
    fstat = os.fstat

    def without_names(fd: int) -> os.stat_result:
        found = list(fstat(fd))
        found[3] = 0
        return os.stat_result(found)

    monkeypatch.setattr(os, "fstat", without_names)
    held = store.acquire_entry_lock(entry)
    store.check_lock(entry)
    store.lock_path(entry).unlink()
    with pytest.raises(store.EntryRemoved):
        store.check_lock(entry)
    held.release()


def test_a_lock_file_that_nfs_removes(cache: Path, monkeypatch):
    """It gives an open file another name on this computer, and on the others the file
    is not known any more."""
    entry = cache / "a.fits"
    held = store.acquire_entry_lock(entry)
    path = store.lock_path(entry)
    path.rename(cache / ".nfs0001")
    for _ in range(2):
        with pytest.raises(store.EntryRemoved):
            store.check_lock(entry)
        path.touch()  # by another process
    held.release()

    held = store.acquire_entry_lock(entry)

    def is_stale(fd: int) -> os.stat_result:
        raise OSError(errno.ESTALE, "Stale file handle")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fstat", is_stale)
        with pytest.raises(store.EntryRemoved):
            store.check_lock(entry)
    held.release()


def test_a_file_system_that_does_not_know_its_files_again(cache: Path, monkeypatch):
    """Locks are of no use there, and nobody waits for ever."""
    entry = cache / "a.fits"
    monkeypatch.setattr(store, "_lockless_dirs", set())
    with monkeypatch.context() as patch:
        patch.setattr(os.path, "samestat", lambda one, other: False)
        store.acquire_entry_lock(entry).release()
    assert store._lockless(entry)


PLACES = ["_create_data_file", "_write_index", "_touch"]


@pytest.mark.parametrize("times", [1, 3])
@pytest.mark.parametrize("place", PLACES)
def test_the_folder_goes_during_a_partial_read(web, cache, monkeypatch, place, times):
    """At the moments when the files of the parts are made."""
    web.files["a.fits"] = image(5, side=300)
    work, asked = getattr(range_cache.RangeEntry, place), []

    def work_and_lose(*args, **kwargs):
        made = work(*args, **kwargs)
        asked.append(place)
        if len(asked) <= times:
            shutil.rmtree(cache)
        return made

    monkeypatch.setattr(range_cache.RangeEntry, place, work_and_lose)
    url = web.url("a.fits")
    assert torchfits.read_subset(url, 0, 0, 0, 5, 5).unique().tolist() == [5]
    assert torchfits.read_header(url)["NAXIS1"] == 300
    assert len(asked) > 1


def test_the_folder_of_a_partial_read_goes_again_and_again(web, cache, monkeypatch):
    """Then the whole file is fetched."""
    web.files["a.fits"] = image(5, side=300)
    work = range_cache.RangeEntry._create_data_file

    def work_and_lose(*args, **kwargs):
        made = work(*args, **kwargs)
        shutil.rmtree(cache)
        return made

    monkeypatch.setattr(range_cache.RangeEntry, "_create_data_file", work_and_lose)
    url = web.url("a.fits")
    assert torchfits.read_subset(url, 0, 0, 0, 5, 5).unique().tolist() == [5]


def test_make_a_folder_that_somebody_removes(tmp_path, monkeypatch):
    folder = tmp_path / "a" / "b"
    mkdir, asked = os.mkdir, []

    def mkdir_and_lose(path, *args, **kwargs):
        """``b`` is there, and goes before anybody can look at it."""
        asked.append(path)
        if len(asked) == 1:
            raise FileExistsError(17, "File exists", str(path))
        if len(asked) == 2:
            raise FileNotFoundError(2, "No such file or directory", str(path))
        return mkdir(path, *args, **kwargs)

    monkeypatch.setattr(os, "mkdir", mkdir_and_lose)
    _posix.make_folder(folder)
    assert folder.is_dir()
    _posix.make_folder(folder)
    (tmp_path / "file").write_bytes(b"")
    with pytest.raises(FileExistsError):
        _posix.make_folder(tmp_path / "file")


def test_an_open_list_whose_file_goes(tmp_path):
    path = tmp_path / "a.fits"
    path.write_bytes(image(5))
    torchfits.insert_hdu(str(path), {"A": [1, 2]}, 1)
    with torchfits.open(str(path)) as file:
        path.unlink()
        with pytest.raises(FileNotFoundError, match="is gone since it was opened"):
            file[0].to_tensor()
