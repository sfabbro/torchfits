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
from torchfits._io_engine import range_cache
from torchfits._sources import base as source_base
from torchfits._sources.http import HttpSource
from torchfits.cache import CacheFullError
from torchfits.data import (
    FitsImageDataset,
    FitsImageIterableDataset,
    FitsStagedCutoutIterableDataset,
    make_loader,
)
from torchfits.data.remote import resolve_local_path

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


def leave_a_part(url: str, folder: Path, host: str | None, age: float, size=300_000):
    """What a program leaves that is killed during a transfer."""
    entry = store.entry_path(url, folder)
    folder.mkdir(exist_ok=True)
    part = (
        folder / f"{entry.name}.{host}.partial" if host else store.partial_path(entry)
    )
    part.write_bytes(b"\1" * size)
    meta = Path(f"{part}.meta")
    meta.write_text("{}")
    for path in (part, meta):
        os.utime(path, (time.time() - age,) * 2)
    return part


def test_parts_of_killed_jobs_do_not_take_the_budget(web, shared, monkeypatch):
    """They counted as used, and good files went away for them: every file was fetched
    again and again."""
    monkeypatch.setenv("TORCHFITS_CACHE_MAX_BYTES", str(5 * 170_000))
    urls = [web.url(f"{n}.fits") for n in range(4)]
    own = leave_a_part(web.url("7.fits"), shared, None, 5)
    old = leave_a_part(web.url("7.fits"), shared, "another", 3600)
    new = leave_a_part(web.url("6.fits"), shared, "another", 5, size=100)
    locked = leave_a_part(web.url("5.fits"), shared, None, 3600, size=100)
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


class SmallDisk:
    """The transfers of files fail as on a disk of this size."""

    def __init__(self, monkeypatch, folder: Path, size: int) -> None:
        self.size, self.folder = size, folder
        self.times_full = 0
        download, write = HttpSource.download, store._write_file

        def check(tmp):
            if self.used() > self.size:
                self.times_full += 1
                with open(tmp, "r+b") as file:
                    file.truncate(5000)
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(tmp))

        def download_there(source, tmp, **options):
            result = download(source, tmp, **options)
            check(tmp)
            return result

        def write_there(tmp, data):  # what has come into memory first
            write(tmp, data)
            check(tmp)

        monkeypatch.setattr(HttpSource, "download", download_there)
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


def _as_another_user(folder: Path, base: str) -> None:
    """What somebody can do with a shared folder that they cannot write, or whose lock
    files they cannot write."""
    shared, local = folder / "shared", folder / "local"
    urls = [f"{base}/{n}.fits" for n in range(8)]

    def number(url: str) -> int:
        return int(torchfits.read(resolve_local_path(url))[0, 0])

    def lets_write(mode_of_files: int, mode_of_folder: int) -> None:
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
