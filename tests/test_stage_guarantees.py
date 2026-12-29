"""stage() guarantees the per-entry protocol gives every file.

One fetch per node however many processes stage the same files, metadata
(and pins) published with each entry that needs it, a progress callback on the calling
thread that stops the call when it raises, and crash-safe partials.
"""

from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import torch

import torchfits
from torchfits import _cache_store as store
from torchfits._sources import fs


@pytest.fixture
def sources(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(tmp_path / "shared"))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    out = []
    for i in range(40):
        path = tmp_path / "src" / f"s{i}.fits"
        path.parent.mkdir(exist_ok=True)
        torchfits.write(str(path), torch.full((8, 8), float(i)))
        out.append(str(path))
    return out


def test_processes_staging_the_same_files_fetch_each_once(tmp_path, sources):
    dest = tmp_path / "node"
    code = (
        "import json, sys, torchfits\n"
        "srcs = json.loads(sys.argv[1])\n"
        "r = torchfits.stage(srcs, to=sys.argv[2], workers=1)\n"
        "print(len(r.fetched))\n"
    )
    env = dict(os.environ, LOCAL_WORLD_SIZE="4")
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", code, json.dumps(sources), str(dest)],
            env=dict(env, LOCAL_RANK=str(rank)),
            stdout=subprocess.PIPE,
            text=True,
        )
        for rank in range(4)
    ]
    fetched = [int(p.communicate(timeout=120)[0].strip()) for p in procs]
    assert all(p.returncode == 0 for p in procs)
    assert sum(fetched) == len(sources)
    # Small filesystem copies carry their source's size and mtime, no sidecar.
    by_entry = {store.entry_name(fs.FileSource(s).cache_key): s for s in sources}
    entries = [p for p in dest.iterdir() if store.is_entry_name(p.name)]
    assert sorted(p.name for p in entries) == sorted(by_entry)
    for path in entries:
        assert path.read_bytes() == Path(by_entry[path.name]).read_bytes()
        assert store.file_entry_is_current(by_entry[path.name], path)
        assert not store.sidecar_path(path).exists()


def test_progress_runs_on_the_calling_thread_and_a_raise_stops_it(
    tmp_path, sources, monkeypatch
):
    # Large files go to the parallel copy pool: their events still come here.
    monkeypatch.setattr("torchfits.staging.LOCAL_PARALLEL_BYTES", 1)
    threads, seen = set(), []

    def record(event):
        threads.add(threading.current_thread().name)
        seen.append(event)

    torchfits.stage(sources[:6], to=tmp_path / "a", progress=record)
    assert threads == {threading.current_thread().name} and len(seen) == 6

    seen.clear()

    def stop(event):
        seen.append(event)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        torchfits.stage(sources, to=tmp_path / "b", progress=stop, workers=2)
    time.sleep(0.2)
    assert len(seen) == 1  # no callback after the raise, from any thread
    copied = [p for p in (tmp_path / "b").iterdir() if store.is_entry_name(p.name)]
    assert len(copied) < len(sources)  # nothing new started


def test_a_killed_parallel_copy_is_never_resumed(tmp_path, monkeypatch):
    """A SIGKILL skips every except clause: the full-size partial of a
    parallel copy has holes, so it must carry no resume record."""
    monkeypatch.setattr(fs, "PARALLEL_MIN_BYTES", 1)
    monkeypatch.setattr(fs, "SMALL_BYTES", 1)
    monkeypatch.setattr(fs, "CHUNK_BYTES", 4096)
    src = tmp_path / "big.fits"
    torchfits.write(str(src), torch.arange(64 * 1024, dtype=torch.float32))
    tmp = tmp_path / "entry.partial"
    real = fs._copy_parallel
    checked = []

    def copy(*args, **kwargs):
        checked.append(Path(str(tmp) + ".meta").exists())
        return real(*args, **kwargs)

    monkeypatch.setattr(fs, "_copy_parallel", copy)
    fs.FileSource(str(src)).download(tmp)
    assert checked == [False]
    assert tmp.read_bytes() == src.read_bytes()


def test_sidecar_writes_are_whole_or_absent(tmp_path, monkeypatch):
    entry = tmp_path / ("0" * 32 + ".fits")
    entry.write_bytes(b"x")
    real_write = os.write
    monkeypatch.setattr(
        store.os, "write", lambda fd, data: real_write(fd, bytes(data)[:7])
    )
    store.write_sidecar(entry, {"size": 1, "uri": "file:///" + "y" * 200})
    assert store.read_sidecar(entry)["size"] == 1  # short writes were completed

    def full(fd, data):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(store.os, "write", full)
    store.sidecar_path(entry).unlink()
    store.write_sidecar(entry, {"size": 1}, fresh=True)  # no exception
    assert not store.sidecar_path(entry).exists()
    store.write_sidecar(entry, {"size": 1})
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


def test_prune_removes_stale_sidecar_temp_files(tmp_path, sources, monkeypatch):
    from torchfits.cli.main import main

    # A test cannot set the time of the last change of a file.
    monkeypatch.setattr(store, "_last_change", lambda path: os.lstat(path).st_mtime)
    root = Path(os.environ["TORCHFITS_REMOTE_CACHE"])
    torchfits.stage(sources[:2])
    leftover = root / (f".{'0' * 32}.fits.json.0123456789abcdef.tmp")
    leftover.write_text("{")
    old = time.time() - 2 * 86400
    os.utime(leftover, (old, old))
    assert main(["cache", "prune"]) == 0
    assert not leftover.exists()


def test_cache_stage_progress_names_a_failed_source(tmp_path, sources, capsys):
    from torchfits.cli.main import main

    missing = str(tmp_path / "missing.fits")
    code = main(["cache", "stage", "--progress", sources[0], missing])
    err = capsys.readouterr().err
    assert code != 0
    assert any(
        " failed " in line and "missing.fits" in line for line in err.splitlines()
    )
