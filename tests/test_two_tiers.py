"""Copies from the cache that all nodes share to the one of this node, while other nodes
replace or remove what is there: all of a file is from one version, and has its name."""

from __future__ import annotations

import gzip
import os
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

import torchfits
from _web import Web, image, serve
from torchfits import _cache_store as store
from torchfits._io_engine import remote_partial
from torchfits._sources import fs, open_source

pytest.importorskip("fcntl")
SHARED, LOCAL = "shared/remote", "local"


@pytest.fixture(autouse=True)
def folder(monkeypatch, tmp_path) -> Path:
    monkeypatch.setenv("TORCHFITS_CACHE_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", str(tmp_path / LOCAL))
    monkeypatch.setenv("TORCHFITS_ALLOW_PRIVATE_HOSTS", "1")
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE_TTL", "0")
    for name in ("TORCHFITS_RANGE_CACHE", "TORCHFITS_REMOTE_CACHE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(remote_partial, "_compared", {})
    monkeypatch.setattr(remote_partial, "_outdated", {})
    return tmp_path


@pytest.fixture
def web():
    with serve() as server:
        yield server


def _value(path: str | Path) -> list:
    return torchfits.read(path).unique().tolist()


def _stage(url: str, **options: bool) -> list:
    return _value(torchfits.stage(url, **options).paths[0])


def _before_the_end_of_copies(monkeypatch, what: Callable[[int, Path], None]) -> list:
    """Call ``what(number, path of the new file)`` after the data of each copy."""
    copy, copies = fs.copy_file, []

    def copy_file(src: Path, dst: Path) -> None:
        copy(src, dst)
        copies.append(dst)
        what(len(copies), Path(dst))

    monkeypatch.setattr(fs, "copy_file", copy_file)
    return copies


@pytest.mark.parametrize("side", [40, 80], ids=["same size", "larger"])
@pytest.mark.parametrize("times", [1, 3])
def test_another_node_replaces_the_shared_file(
    web: Web, folder: Path, monkeypatch, side: int, times: int
):
    web.files["a.fits"] = image(0)
    url = web.url("a.fits")
    torchfits.stage(url)
    shutil.rmtree(folder / LOCAL)

    def other_node(number: int, path: Path) -> None:
        entry = folder / SHARED / path.name.removesuffix(".partial")
        if number <= times:
            web.files["a.fits"] = image(number, side=side)
            store.ensure(open_source(url), cache_dir=folder / SHARED, refresh=True)
        else:
            # The last attempt has the lock, so that there is an end.
            assert (str(entry) in store._held) == (number == store.MOST_NEW_ENTRIES)

    copies = _before_the_end_of_copies(monkeypatch, other_node)
    assert _stage(url) == [times]
    assert len(copies) == times + 1
    web.log.clear()
    assert _value(url) == [times]
    assert web.log == [("a.fits", 200, 0)]  # the question for its version
    assert _stage(url, refresh=True) == [times]
    assert len(copies) == times + 1


def test_the_new_file_is_there_before_its_name(web: Web, folder: Path, monkeypatch):
    """A node writes what is known about a file after the file itself."""
    web.files["a.fits"] = image(1)
    url = web.url("a.fits")
    torchfits.stage(url)
    shutil.rmtree(folder / LOCAL)
    write, others = store.write_sidecar, []

    def write_sidecar(entry: Path, meta: dict, **options: bool) -> None:
        if not others and entry.parent.name == "remote":
            others.append(_stage(url))  # by this node, just now
        write(entry, meta, **options)

    web.files["a.fits"] = image(2)
    monkeypatch.setattr(store, "write_sidecar", write_sidecar)
    monkeypatch.setattr(store, "entry_lock", _of_another_node(store.entry_lock))
    store.ensure(open_source(url), cache_dir=folder / SHARED, refresh=True)
    assert others == [[2]]
    assert _stage(url, refresh=True) == [2]
    assert _value(url) == [2]


def _of_another_node(entry_lock: Callable) -> Callable:
    """Without the lock of the shared cache, which this thread has as the other node."""
    from contextlib import nullcontext

    return lambda entry, *rest: (
        nullcontext() if entry.parent.name == "remote" else entry_lock(entry, *rest)
    )


@pytest.mark.parametrize("which", [LOCAL, SHARED])
def test_somebody_removes_a_folder_during_a_copy(
    web: Web, folder: Path, monkeypatch, which: str
):
    """Then another process can begin the same copy, with all of the length at once."""
    web.files["a.fits"] = image(7)
    url = web.url("a.fits")
    torchfits.stage(url)
    shutil.rmtree(folder / LOCAL)
    seen = []

    def clean(number: int, path: Path) -> None:
        if number == 1:
            shutil.rmtree(folder / which)
            if which == LOCAL:
                path.parent.mkdir()
                path.write_bytes(bytes(len(web.files["a.fits"])))
                seen.append(os.stat(path).st_ino)
        elif seen:
            seen.append(os.stat(path).st_ino)

    copies = _before_the_end_of_copies(monkeypatch, clean)
    assert _stage(url) == [7]
    assert len(copies) == 2
    assert not list(folder.rglob("*.partial"))
    if seen:  # nobody has removed the file of the other process
        assert seen[0] == seen[1]


def test_somebody_removes_a_folder_before_a_copy(web: Web, folder: Path, monkeypatch):
    """While the file comes from the server. A copy would then empty the file that another
    process has begun."""
    web.files["a.fits"] = image(7)
    copies = _before_the_end_of_copies(monkeypatch, lambda number, path: None)
    web.halfway = lambda path: shutil.rmtree(folder / LOCAL)
    assert _stage(web.url("a.fits")) == [7]
    assert len(copies) == 1
    assert len(web.sent) == 1


def test_the_shared_file_changes_during_each_copy(web: Web, folder: Path, monkeypatch):
    """By somebody who does not care about locks."""
    web.files["a.fits"] = image(1)
    url = web.url("a.fits")
    entry = Path(torchfits.stage(url).paths[0])
    shutil.rmtree(folder / LOCAL)
    shared = folder / SHARED / entry.name
    copies = _before_the_end_of_copies(
        monkeypatch, lambda number, path: os.utime(shared, (number, number))
    )
    with pytest.raises(OSError, match="changed during each copy"):
        torchfits.stage(url)
    assert len(copies) == store.MOST_NEW_ENTRIES
    assert not list(folder.rglob("*.partial"))


def test_new_nodes_do_not_fetch_a_file_that_is_there(web: Web, folder: Path):
    """The server names versions only when it is asked for them, and all nodes know the
    name that one of them has got."""
    web.has_names_in_get = False
    web.files["a.fits.gz"] = gzip.compress(image(1))
    url = web.url("a.fits.gz")
    for _ in range(4):
        shutil.rmtree(folder / LOCAL, ignore_errors=True)
        assert _value(url) == [1]
        assert _value(url) == [1]
    assert web.sent.count(("a.fits.gz", 200)) == 2
