"""``torchfits.stage`` and ``make_loader(stage=...)``."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from unittest import mock

import pytest
import torch

import torchfits
from torchfits import _cache_store as store
from torchfits.data import FitsImageDataset, make_loader
from torchfits.data import remote
from torchfits.staging import StageProgress, _rotate_for_rank


def _write_images(root: Path, n: int) -> list[Path]:
    root.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n):
        p = root / f"img{i}.fits"
        torchfits.write(str(p), torch.full((8, 8), float(i)), overwrite=True)
        paths.append(p)
    return paths


class _Resp:
    def __init__(self, body: bytes):
        self.status = 200
        self.headers = {"Content-Length": str(len(body)), "ETag": '"e"'}
        self._body = body

    def read(self, n: int = -1) -> bytes:
        out, self._body = self._body[:n], self._body[n:]
        return out

    def getcode(self) -> int:
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _serve(blobs: dict[str, bytes], hits: list[str]):
    def fake(url, *, headers=None, timeout=None):
        hits.append(url)
        return _Resp(blobs[url.rsplit("/", 1)[1].split("?", 1)[0]])

    return mock.patch("torchfits._sources.http.http_open", side_effect=fake)


@pytest.fixture
def caches(tmp_path, monkeypatch) -> Path:
    shared = tmp_path / "shared"
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(shared))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    return shared


def test_stage_filesystem_paths_into_a_directory(tmp_path, caches):
    sources = _write_images(tmp_path / "project", 3)
    events: list[StageProgress] = []
    out = tmp_path / "nvme"
    result = torchfits.stage(
        [str(p) for p in sources] + [str(sources[0])],  # duplicate staged once
        to=out,
        workers=2,
        manifest=True,
        progress=events.append,
    )
    assert list(result.mapping) == [str(p) for p in sources]
    assert list(result) == [result.mapping[str(p)] for p in sources]
    for src in sources:
        local = Path(result.mapping[str(src)])
        assert local.parent == out and local.read_bytes() == src.read_bytes()
    assert sorted(e.done for e in events) == [1, 2, 3]
    assert all(e.fetched and e.total == 3 for e in events)
    # One base type everywhere: a StageProgress is a torchfits.Progress.
    assert issubclass(StageProgress, torchfits.Progress)
    assert all(type(e) is StageProgress and e.unit == "sources" for e in events)
    assert {e.path for e in events} == set(result.mapping.values())
    assert all(e.error is None and e.source for e in events)
    assert result.bytes_fetched == sum(p.stat().st_size for p in sources)
    doc = json.loads(Path(result.manifest).read_text())
    assert doc["format"] == "torchfits-stage-manifest"
    assert [e["source"] for e in doc["entries"]] == [str(p) for p in sources]
    # A second call hits the staged copies.
    again = torchfits.stage([str(p) for p in sources], to=out)
    assert again.fetched == [] and again.paths == result.paths


def test_stage_revalidates_filesystem_sources(tmp_path, caches):
    (src,) = _write_images(tmp_path / "project", 1)
    out = tmp_path / "nvme"
    first = torchfits.stage(str(src), to=out)
    torchfits.write(str(src), torch.zeros(4, 4), overwrite=True)
    second = torchfits.stage(str(src), to=out)
    assert second.fetched == [str(src)]
    assert Path(second.mapping[str(src)]).read_bytes() == src.read_bytes()
    assert first.paths == second.paths


def test_a_small_filesystem_copy_carries_its_source_mtime_and_no_sidecar(
    tmp_path, caches
):
    """#297: the copy's size and mtime are its version stamp; no lock file
    or sidecar per file, which cost more than the copy itself."""
    (src,) = _write_images(tmp_path / "project", 1)
    os.utime(src, ns=(1, 1_234_567_891_234_567_891))
    out = tmp_path / "nvme"
    result = torchfits.stage(str(src), to=out, manifest=True)
    entry = Path(result.paths[0])
    assert entry.stat().st_mtime_ns == src.stat().st_mtime_ns
    assert not store.sidecar_path(entry).exists()
    assert not store.lock_path(entry).exists()
    # A warm call hits, and its manifest still names the source's version.
    again = torchfits.stage(str(src), to=out, manifest=True)
    assert again.fetched == []
    (record,) = json.loads(Path(again.manifest).read_text())["entries"]
    assert (
        record["version"]
        == json.loads(Path(result.manifest).read_text())["entries"][0]["version"]
    )
    assert record["version"] is not None


def test_a_manifest_lists_the_copy_of_a_vanished_filesystem_source(tmp_path, caches):
    """A vanished source keeps serving its copy, but the manifest stat'ed it
    for the version a small copy no longer keeps in a sidecar: stage()
    raised FileNotFoundError for the copy it had just found."""
    (src,) = _write_images(tmp_path / "project", 1)
    out = tmp_path / "nvme"
    first = torchfits.stage(str(src), to=out, manifest=True)
    src.unlink()
    again = torchfits.stage(str(src), to=out, manifest=True)
    assert again.paths == first.paths
    assert again.fetched == []
    (record,) = json.loads(Path(again.manifest).read_text())["entries"]
    assert record["path"] == first.paths[0]
    assert record["version"] is None


def test_a_stale_filesystem_copy_is_replaced_with_its_sidecar(tmp_path, caches):
    """A changed source whose entry has a sidecar (a pin, an older copy) is
    replaced under the entry lock: the sidecar never outlives its copy. Only the pin
    does, until somebody takes it away."""
    (src,) = _write_images(tmp_path / "project", 1)
    out = tmp_path / "nvme"
    first = torchfits.stage(str(src), to=out, pin=True)
    entry = Path(first.paths[0])
    before = store.read_sidecar(entry)
    assert before["pinned"] is True
    torchfits.write(str(src), torch.ones(64, 64), overwrite=True)
    second = torchfits.stage(str(src), to=out)
    assert second.fetched == [str(src)]
    assert entry.read_bytes() == src.read_bytes()
    after = store.read_sidecar(entry)
    assert after["pinned"] is True and after["size"] == entry.stat().st_size
    assert after["size"] != before["size"] and after["fetched"] > before["fetched"]


def test_a_file_put_in_the_sources_place_is_copied_again(tmp_path, caches):
    """cp -p, rsync -t and tar x put a different file in the source's place
    with the size and mtime it had: stage() kept serving the old copy, as
    size and mtime were its only version."""
    (src,) = _write_images(tmp_path / "project", 1)
    out = tmp_path / "nvme"
    first = torchfits.stage(str(src), to=out)
    time.sleep(0.05)  # inode times tick with the kernel's coarse clock
    other = tmp_path / "other.fits"
    torchfits.write(str(other), torch.full((8, 8), 7.0), overwrite=True)
    assert other.stat().st_size == src.stat().st_size
    os.utime(other, ns=(src.stat().st_atime_ns, src.stat().st_mtime_ns))
    os.replace(other, src)
    again = torchfits.stage(str(src), to=out)
    assert again.fetched == [str(src)]
    assert again.paths == first.paths
    assert float(torchfits.read(again.paths[0]).sum()) == 7.0 * 64
    # Unchanged since that copy: a hit again.
    assert torchfits.stage(str(src), to=out).fetched == []


@pytest.mark.parametrize("unit", [1_000, 1_000_000_000])
def test_a_copy_on_a_coarser_clock_is_still_current(tmp_path, unit):
    """Filesystems that keep microseconds or whole seconds truncate the
    stamped mtime (and every other time): the copy still matches its
    source."""
    src = tmp_path / "src.fits"
    src.write_bytes(b"x" * 2880)
    os.utime(src, ns=(1, 1_234_567_891_234_567_891))
    time.sleep(0.05)  # inode times tick with the kernel's coarse clock
    entry = tmp_path / "entry.fits"
    entry.write_bytes(b"x" * 2880)
    mtime = src.stat().st_mtime_ns
    coarse_atime = 1_700_000_000 * 1_000_000_000
    os.utime(entry, ns=(coarse_atime, mtime - mtime % unit))
    assert store.file_entry_is_current(str(src), entry)
    os.utime(entry, ns=(coarse_atime, mtime - mtime % unit - unit))
    assert not store.file_entry_is_current(str(src), entry)


def test_a_source_changed_in_its_copys_clock_tick_reads_as_changed():
    """Inode times tick with the kernel's coarse clock (a few milliseconds):
    a source rewritten in the tick its copy was stamped in has the copy's
    change time, and its size and mtime when it is rewritten within that
    tick too. stage() took it as unchanged and served the old copy (seen on
    a CANFAR node)."""
    from types import SimpleNamespace

    tick = 1_765_000_000_000_000_000
    times = dict(st_size=5760, st_atime_ns=tick, st_mtime_ns=tick)
    src = SimpleNamespace(**times, st_ctime_ns=tick)
    assert not store._source_unchanged(SimpleNamespace(**times, st_ctime_ns=tick), src)
    later = SimpleNamespace(**times, st_ctime_ns=tick + 4_000_000)
    assert store._source_unchanged(later, src)


def test_a_copy_is_stamped_past_its_sources_clock_tick(tmp_path):
    """A copy stamped in the tick its source last changed in is stamped again
    once the clock has moved on: its change time is then later than the
    source's, so a hit right after the copy stays a hit."""
    from torchfits._sources.fs import stamp_mtime

    copy = tmp_path / "copy.fits"
    copy.write_bytes(b"x" * 2880)
    fd = os.open(copy, os.O_RDWR)
    then = 1_700_000_000_123_456_000  # CephFS keeps no nanoseconds, nor 1970
    try:
        os.utime(fd, ns=(then, then))
        same_tick = os.fstat(fd).st_ctime_ns  # the source's change time
        stamp_mtime(fd, copy, then, same_tick)
        assert os.fstat(fd).st_ctime_ns > same_tick
        assert os.fstat(fd).st_mtime_ns == then
    finally:
        os.close(fd)


def test_a_whole_second_stamp_on_a_fine_clock_is_not_a_later_rewrite(tmp_path, caches):
    """A source at a whole second is staged; it becomes ones 0.5 s later
    (same size). stage() was a hit (cached sum 0, source sum 64): on a
    filesystem that keeps nanoseconds the truncated match does not apply."""
    src = tmp_path / "project" / "img.fits"
    src.parent.mkdir()
    torchfits.write(str(src), torch.zeros(8, 8), overwrite=True)
    second = 1_700_000_000 * 1_000_000_000
    os.utime(src, ns=(second, second))
    out = tmp_path / "nvme"
    first = torchfits.stage(str(src), to=out)
    entry = Path(first.paths[0])
    if entry.stat().st_atime_ns % 1_000_000_000 == 0:
        pytest.skip("the cache filesystem keeps whole seconds only")
    assert entry.stat().st_mtime_ns == second
    torchfits.write(str(src), torch.ones(8, 8), overwrite=True)
    os.utime(src, ns=(second, second + 500_000_000))
    again = torchfits.stage(str(src), to=out)
    assert again.fetched == [str(src)]
    assert float(torchfits.read(again.paths[0]).sum()) == 64.0


def test_filesystem_sources_skip_the_shared_tier(tmp_path, monkeypatch):
    """A /arc or $PROJECT file staged to node-local storage is copied once,
    straight there: never also into the shared cache."""
    shared, local = tmp_path / "shared", tmp_path / "local"
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(shared))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", str(local))
    sources = _write_images(tmp_path / "project", 2)
    big = tmp_path / "project" / "big.fits"
    torchfits.write(str(big), torch.zeros(1200, 1000), overwrite=True)
    monkeypatch.setattr("torchfits.staging.LOCAL_PARALLEL_BYTES", 1024 * 1024)
    result = torchfits.stage([str(p) for p in sources] + [str(big)])
    assert all(Path(p).parent == local for p in result.paths)
    assert not shared.exists() or not [
        p for p in shared.iterdir() if store.is_entry_name(p.name)
    ]


def test_stage_urls_into_the_cache_then_datasets_hit_it(tmp_path, caches):
    sources = _write_images(tmp_path / "srv", 2)
    blobs = {p.name: p.read_bytes() for p in sources}
    signed = "?X-Amz-Signature=topsecret&X-Amz-Credential=AKIAFAKE"
    urls = [f"https://example.test/{p.name}{signed}" for p in sources]
    hits: list[str] = []
    with _serve(blobs, hits):
        result = torchfits.stage(urls, pin=True, manifest=tmp_path / "m.json")
    assert len(hits) == 2
    manifest = (tmp_path / "m.json").read_text()
    assert "topsecret" not in manifest and "AKIAFAKE" not in manifest
    for url in urls:
        entry = Path(result.mapping[url])
        assert entry.parent == caches
        assert store.read_sidecar(entry)["pinned"] is True
    with mock.patch("torchfits._sources.http.http_open") as fetch:
        # Re-signed URLs hit the same entries.
        resigned = [u.replace("topsecret", "other") for u in urls]
        assert [remote.resolve_local_path(u) for u in resigned] == result.paths
    assert fetch.call_count == 0


def test_stage_reports_every_failure_after_finishing_the_rest(tmp_path, caches):
    (good,) = _write_images(tmp_path / "p", 1)
    missing = tmp_path / "p" / "missing.fits"
    out = tmp_path / "out"
    with pytest.raises(FileNotFoundError) as info:
        torchfits.stage([str(missing), str(good)], to=out, workers=1)
    assert str(missing) in info.value.failures  # type: ignore[attr-defined]
    staged = info.value.stage_result  # type: ignore[attr-defined]
    assert Path(staged.mapping[str(good)]).read_bytes() == good.read_bytes()


def test_stage_cleanup_removes_only_what_it_fetched(tmp_path, caches):
    sources = _write_images(tmp_path / "p", 2)
    out = tmp_path / "out"
    kept = torchfits.stage(str(sources[0]), to=out)
    with torchfits.stage([str(p) for p in sources], to=out, cleanup=True) as staged:
        assert staged.fetched == [str(sources[1])]
        assert all(Path(p).exists() for p in staged.paths)
    assert Path(kept.paths[0]).exists()
    assert not Path(staged.mapping[str(sources[1])]).exists()


@pytest.mark.parametrize("decode", [True, "zarr", "raw-ish"])
def test_stage_decode_rejects_unknown_layouts(decode):
    with pytest.raises(ValueError, match="decode|layout"):
        torchfits.stage("x.fits", decode=decode)


def test_ranks_start_at_different_offsets(monkeypatch):
    items = [f"f{i}" for i in range(8)]
    assert _rotate_for_rank(items) == items
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    assert _rotate_for_rank(items)[0] == "f2"
    assert sorted(_rotate_for_rank(items)) == sorted(items)


def test_make_loader_stages_remote_working_set_before_first_epoch(tmp_path, caches):
    sources = _write_images(tmp_path / "srv", 3)
    blobs = {p.name: p.read_bytes() for p in sources}
    urls = [f"https://example.test/{p.name}" for p in sources]
    ds = FitsImageDataset(urls)
    hits: list[str] = []
    with _serve(blobs, hits):
        loader = make_loader(ds, batch_size=3, shuffle=False, stage=True)
    assert sorted(hits) == sorted(urls)
    assert all(Path(f).parent == caches for f in ds.files)
    with mock.patch("torchfits._sources.http.http_open") as fetch:
        (batch,) = list(loader)
    assert fetch.call_count == 0
    flux = batch[0] if isinstance(batch, (list, tuple)) else batch
    flux = getattr(flux, "flux", flux)
    assert torch.equal(flux.reshape(3, -1)[:, 0], torch.tensor([0.0, 1.0, 2.0]))


def test_make_loader_stage_directory_copies_filesystem_files(tmp_path, caches):
    sources = _write_images(tmp_path / "project", 2)
    ds = FitsImageDataset([str(p) for p in sources])
    out = tmp_path / "nvme"
    make_loader(ds, batch_size=2, shuffle=False, stage=out)
    assert all(Path(f).parent == out for f in ds.files)
    assert all(store.read_sidecar(Path(f))["pinned"] for f in ds.files)


def test_make_loader_stage_directory_cutouts_read_the_staged_file(tmp_path, caches):
    from torchfits.data import FitsCutoutDataset

    src = tmp_path / "project" / "img.fits"
    src.parent.mkdir()
    torchfits.write(str(src), torch.arange(16.0).reshape(4, 4), overwrite=True)
    ds = FitsCutoutDataset([(str(src), 0, 0, 0, 2, 2)])
    make_loader(ds, batch_size=1, shuffle=False, stage=tmp_path / "nvme")
    src.unlink()  # the read must come from the staged copy
    assert ds[0][0].tolist() == [[0.0, 1.0], [4.0, 5.0]]


def test_make_loader_stage_needs_a_file_list():
    class NoFiles(torch.utils.data.Dataset):
        def __len__(self):
            return 1

        def __getitem__(self, i):
            return torch.zeros(1)

    with pytest.raises(TypeError, match="files"):
        make_loader(NoFiles(), stage=True)


def test_cli_cache_stage(tmp_path, caches, capsys):
    from torchfits.cli.main import main

    sources = _write_images(tmp_path / "p", 2)
    listing = tmp_path / "list.txt"
    listing.write_text("\n".join(str(p) for p in sources) + "\n")
    out = tmp_path / "out"
    manifest = tmp_path / "m.json"
    rc = main(
        [
            "cache",
            "stage",
            f"@{listing}",
            "--to",
            str(out),
            "-j",
            "2",
            "--manifest",
            str(manifest),
        ]
    )
    assert rc == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert [line.split("\t")[0] for line in lines] == [str(p) for p in sources]
    assert all(Path(line.split("\t")[1]).parent == out for line in lines)
    assert len(json.loads(manifest.read_text())["entries"]) == 2


def test_cli_cache_stage_progress_is_opt_in(tmp_path, caches, capsys):
    """Like every other multi-file command, ``cache stage`` is silent on
    stderr unless ``--progress`` is given (it printed progress by default)."""
    from torchfits.cli.main import main

    sources = [str(p) for p in _write_images(tmp_path / "p", 2)]
    assert main(["cache", "stage", *sources, "--to", str(tmp_path / "a")]) == 0
    assert capsys.readouterr().err == ""
    argv = ["cache", "stage", *sources, "--to", str(tmp_path / "b"), "--progress"]
    assert main(argv) == 0
    err = capsys.readouterr().err.splitlines()
    assert [line.split()[0] for line in err] == ["[1/2]", "[2/2]"]


def test_stage_a_directory_stages_every_file_under_it(tmp_path, caches):
    project = tmp_path / "project"
    sources = _write_images(project, 2) + _write_images(project / "sub", 1)
    staged = torchfits.stage(str(project), to=tmp_path / "nvme")
    assert sorted(staged.mapping) == sorted(str(p) for p in sources)
    assert isinstance(staged, list) and len(staged) == 3
    for src in sources:
        assert Path(staged.mapping[str(src)]).read_bytes() == src.read_bytes()


@pytest.mark.parametrize("scheme", ["file://", "file://localhost", "FILE://"])
def test_stage_a_file_url_directory_stages_the_files_in_it(tmp_path, caches, scheme):
    # file://localhost/<dir> raised FileNotFoundError for a path ending in
    # localhost/<dir>, and FILE://<dir> raised IsADirectoryError.
    project = tmp_path / "dir"
    (source,) = _write_images(project, 1)
    staged = torchfits.stage(scheme + str(project), to=tmp_path / "nvme")
    assert list(staged.mapping) == [str(source)]
    assert Path(staged.mapping[str(source)]).read_bytes() == source.read_bytes()


def test_a_percent_encoded_file_url_names_the_decoded_file(tmp_path, caches):
    # Path.as_uri() spells a space %20: torchfits.read looked up a%20b.fits
    # (FITSFileNotFoundError), and stage() stat'ed my%20dir, missed it, and
    # handed the directory to FileSource, which opened "my dir" as a file.
    project = tmp_path / "my dir"
    (source,) = _write_images(project, 1)
    spaced = source.rename(project / "a b.fits")
    url = spaced.as_uri()
    assert url.endswith("my%20dir/a%20b.fits")
    assert torchfits.read(url).flatten()[0] == 0.0
    with torchfits.open(url) as hdul:
        assert hdul[0].data.shape == (8, 8)
    staged = torchfits.stage(project.as_uri(), to=tmp_path / "nvme")
    assert list(staged.mapping) == [str(spaced)]
    assert Path(staged.mapping[str(spaced)]).read_bytes() == spaced.read_bytes()


def test_stage_reuses_keep_alive_connections_for_many_small_files(
    tmp_path, caches, monkeypatch
):
    """Small files from one server share pooled HTTP/1.1 connections (one
    round trip each, no TCP/TLS handshake per file) and land intact."""
    import _range_http_server as range_server
    from torchfits import http_util

    www = tmp_path / "www"
    sources = _write_images(www, 12)
    proc, port, log = range_server.start(www, tmp_path)
    monkeypatch.setattr(http_util, "_resolve_public_addrs", lambda url: ("127.0.0.1",))
    http_util.close_connection_pools()
    try:
        urls = [f"http://127.0.0.1:{port}/{p.name}" for p in sources]
        result = torchfits.stage(urls, to=tmp_path / "out", workers=1)
        hits = range_server.wait_log(log, len(urls))
    finally:
        http_util.close_connection_pools()
        proc.kill()
        proc.wait()
    for url, src in zip(urls, sources):
        assert Path(result.mapping[url]).read_bytes() == src.read_bytes()
    assert len(hits) == len(urls)
    # Pooled keep-alive: far fewer connections than files (a loaded server
    # may drop an idle connection, so not necessarily exactly one).
    assert len({h[3] for h in hits}) <= 3
    # Small bodies leave no resume bookkeeping behind.
    assert not list((tmp_path / "out").glob("*.meta"))


def test_stage_batches_small_objects_and_continues_large_ones(
    tmp_path, caches, monkeypatch
):
    """Small objects are fetched into memory by the pool and promoted by the
    calling thread; a large one continues the response that told its size.
    Either way each URL is requested once and lands byte-identical."""
    import _range_http_server as range_server
    from torchfits import http_util, staging

    www = tmp_path / "www"
    small = _write_images(www, 6)
    big = www / "big.fits"
    torchfits.write(str(big), torch.ones(64, 64), overwrite=True)
    monkeypatch.setattr(staging, "SMALL_OBJECT_BYTES", 8000)
    assert small[0].stat().st_size <= 8000 < big.stat().st_size
    proc, port, log = range_server.start(www, tmp_path)
    monkeypatch.setattr(http_util, "_resolve_public_addrs", lambda url: ("127.0.0.1",))
    http_util.close_connection_pools()
    try:
        sources = [*small, big]
        urls = [f"http://127.0.0.1:{port}/{p.name}" for p in sources]
        events: list[StageProgress] = []
        result = torchfits.stage(
            urls, to=tmp_path / "out", workers=4, progress=events.append
        )
        hits = range_server.wait_log(log, len(urls))
    finally:
        http_util.close_connection_pools()
        proc.kill()
        proc.wait()
    assert sorted(h[0] for h in hits) == sorted(f"/{p.name}" for p in sources)
    for url, src in zip(urls, sources):
        assert Path(result.mapping[url]).read_bytes() == src.read_bytes()
    assert sorted(result.fetched) == sorted(urls)
    assert result.bytes_fetched == sum(p.stat().st_size for p in sources)
    assert sorted(e.done for e in events) == list(range(1, len(urls) + 1))
    leftovers = [p.name for p in (tmp_path / "out").iterdir()]
    assert not [n for n in leftovers if ".partial" in n or n.endswith(".meta")]


def test_stage_batch_never_caches_a_corrupt_small_body(tmp_path, caches):
    """A small body promoted by the batch is checked like any download: a
    DATASUM mismatch is a typed error and leaves no entry behind."""
    from torchfits._sources import IntegrityError

    path = tmp_path / "sum.fits"
    torchfits.write(str(path), torch.arange(500, dtype=torch.float32), overwrite=True)
    torchfits.write_checksums(str(path))
    corrupt = bytearray(path.read_bytes())
    corrupt[2880 + 100] ^= 0xFF
    sources = _write_images(tmp_path / "srv", 3)
    blobs = {p.name: p.read_bytes() for p in sources}
    blobs["bad.fits"] = bytes(corrupt)
    urls = [f"https://example.test/{n}" for n in blobs]
    out = tmp_path / "out"
    hits: list[str] = []
    with _serve(blobs, hits):
        with pytest.raises(IntegrityError, match="DATASUM mismatch") as info:
            torchfits.stage(urls, to=out, workers=4)
    staged = info.value.stage_result  # type: ignore[attr-defined]
    assert sorted(staged.mapping) == sorted(u for u in urls if "bad" not in u)
    assert not list(out.glob("*.partial*"))
    bad = store.entry_path("https://example.test/bad.fits", out)
    assert not bad.exists()


def test_prefetch_window_grows_for_small_objects(tmp_path, monkeypatch):
    """Small (latency-bound) prefetches widen the dataset look-ahead; a large
    object shrinks it back."""
    monkeypatch.setattr(remote, "_small_streak", 0)
    assert remote.prefetch_window() == remote.PREFETCH_AHEAD
    sources = _write_images(tmp_path / "srv", 5)
    blobs = {p.name: p.read_bytes() for p in sources}
    hits: list[str] = []
    with _serve(blobs, hits):
        for p in sources:
            remote._prefetch_one(
                p.name,
                f"https://example.test/{p.name}",
                tmp_path / "c" / p.name,
            )
    assert remote.prefetch_window() == remote.PREFETCH_AHEAD_SMALL
    monkeypatch.setattr(remote, "SMALL_OBJECT_BYTES", 10)
    with _serve(blobs, hits):
        remote._prefetch_one(
            "x", f"https://example.test/{sources[0].name}", tmp_path / "c" / "x.fits"
        )
    assert remote.prefetch_window() == remote.PREFETCH_AHEAD


def test_stage_copies_large_filesystem_files_side_by_side(
    tmp_path, caches, monkeypatch
):
    """Large shared-filesystem files are copied concurrently (in-kernel
    copies release the interpreter), small ones on the calling thread."""
    import threading

    from torchfits import _cache_store
    from torchfits import staging
    from torchfits._sources import fs as fs_source

    sources = []
    for i in range(6):
        p = tmp_path / "project" / f"big{i}.fits"
        p.parent.mkdir(parents=True, exist_ok=True)
        torchfits.write(str(p), torch.full((32, 32), float(i)), overwrite=True)
        sources.append(p)
    (small,) = _write_images(tmp_path / "small", 1)
    assert small.stat().st_size < sources[0].stat().st_size
    monkeypatch.setattr(staging, "LOCAL_PARALLEL_BYTES", sources[0].stat().st_size)
    seen: dict[str, str] = {}
    real = fs_source.FileSource.download

    def spy(self, tmp, **kwargs):
        seen[self.path] = threading.current_thread().name
        return real(self, tmp, **kwargs)

    real_small = _cache_store.fill_small_file

    def spy_small(source, dest, **kwargs):
        copied = real_small(source, dest, **kwargs)
        if copied:
            seen[source.path] = threading.current_thread().name
        return copied

    monkeypatch.setattr(fs_source.FileSource, "download", spy)
    monkeypatch.setattr(_cache_store, "fill_small_file", spy_small)
    out = tmp_path / "nvme"
    paths = [str(p) for p in sources] + [str(small)]
    result = torchfits.stage(paths, to=out, workers=4)
    for p in paths:
        assert Path(result.mapping[p]).read_bytes() == Path(p).read_bytes()
    assert all(seen[str(p)].startswith("torchfits-stage-copy") for p in sources)
    assert seen[str(small)] == threading.main_thread().name


def test_warm_resolve_of_a_verified_entry_reads_nothing(tmp_path, caches):
    """A warm resolve_local_path of an entry this process already proved
    complete costs one stat; a file changed since is checked again."""
    (src,) = _write_images(tmp_path / "srv", 1)
    url = f"https://example.test/{src.name}"
    hits: list[str] = []
    with _serve({src.name: src.read_bytes()}, hits):
        local = remote.resolve_local_path(url)
    with mock.patch.object(
        store, "entry_is_complete_for", side_effect=AssertionError("re-read")
    ):
        assert remote.resolve_local_path(url) == local
    st = Path(local).stat()
    import os

    os.utime(local, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    with mock.patch.object(
        store, "entry_is_complete_for", return_value=True
    ) as checked:
        assert remote.resolve_local_path(url) == local
    assert checked.call_count == 1


def test_quiet_cached_path_trusts_an_unchanged_directory(tmp_path, caches, monkeypatch):
    """A dataset item's warm resolve (remote._quiet_cached_path) trusts an
    entry this process proved complete with neither a read nor a stat of it
    while its directory is unchanged: entries are only renamed into place,
    never rewritten. An entry replaced since, one never verified and a local
    path are left to resolve_local_path."""
    import os

    (src,) = _write_images(tmp_path / "srv", 1)
    url = f"https://example.test/{src.name}"
    hits: list[str] = []
    assert remote._quiet_cached_path(url) is None
    assert remote._quiet_cached_path(str(src)) is None
    with _serve({src.name: src.read_bytes()}, hits):
        local = remote.resolve_local_path(url)
    monkeypatch.setattr(store, "_DIR_RECHECK_S", 0.0)  # see every directory change
    assert remote._quiet_cached_path(url) == local  # learns the directory signature
    # An in-place mtime change (what touch() does to an entry with no
    # sidecar) leaves the directory alone: still trusted, without a stat.
    st = Path(local).stat()
    os.utime(local, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    with mock.patch.object(store, "is_verified", side_effect=AssertionError("stat")):
        assert remote._quiet_cached_path(url) == local
    # Replaced the way the store writes an entry: renamed over it.
    tmp = Path(local).with_name(".replacement.tmp")
    tmp.write_bytes(Path(local).read_bytes())
    os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns + 2 * 10**9))
    os.replace(tmp, local)
    parent = Path(local).parent.stat()  # coarse timestamps: make the change visible
    os.utime(Path(local).parent, ns=(parent.st_atime_ns, parent.st_mtime_ns + 10**9))
    assert remote._quiet_cached_path(url) is None


def test_warm_stage_of_verified_entries_reads_nothing(tmp_path, caches):
    """A warm ``stage(urls)`` returns entries this process proved complete
    with one stat each (no sidecar or magic read, no transfer); a pin, a
    changed file or a vanished one goes down the regular path."""
    import os

    from torchfits import staging

    sources = _write_images(tmp_path / "srv", 2)
    blobs = {p.name: p.read_bytes() for p in sources}
    urls = [f"https://example.test/{p.name}" for p in sources]
    hits: list[str] = []
    with _serve(blobs, hits):
        first = torchfits.stage(urls)
    assert len(hits) == 2
    with (
        mock.patch.object(store, "ensure", side_effect=AssertionError("ensure")),
        mock.patch.object(store, "read_sidecar", side_effect=AssertionError("read")),
        mock.patch.object(
            store, "looks_like_fits_payload", side_effect=AssertionError("magic")
        ),
    ):
        warm = torchfits.stage(urls)
    assert warm.paths == first.paths and warm.fetched == []

    fast: list[object] = []
    real = staging._verified_hits

    def spy(items, root):
        fast.append(real(items, root))
        return fast[-1]

    with mock.patch.object(staging, "_verified_hits", side_effect=spy):
        torchfits.stage(urls, pin=True)
        assert fast == []  # a pin writes sidecars: never the fast path
        assert store.read_sidecar(Path(first.paths[0]))["pinned"] is True

        changed = Path(first.paths[0])
        st = changed.stat()
        os.utime(changed, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
        assert torchfits.stage(urls).paths == first.paths
        assert fast[-1] is None  # one changed entry: the whole call re-checks

        os.unlink(first.paths[1])
        with _serve(blobs, hits):
            again = torchfits.stage(urls)
        assert fast[-1] is None
    assert again.fetched == [urls[1]] and Path(again.paths[1]).is_file()


def test_a_bad_url_among_warm_hits_fails_after_the_rest(tmp_path, caches):
    """The warm fast path must not raise for an item it cannot open: the
    regular path stages the rest and reports that item in ``failures``."""
    sources = _write_images(tmp_path / "srv", 1)
    blobs = {p.name: p.read_bytes() for p in sources}
    url = f"https://example.test/{sources[0].name}"
    bad = "s3://onlybucket"
    hits: list[str] = []
    with _serve(blobs, hits):
        torchfits.stage([url])
        with pytest.raises(ValueError) as info:
            torchfits.stage([url, bad])
    assert bad in info.value.failures  # type: ignore[attr-defined]
    staged = info.value.stage_result  # type: ignore[attr-defined]
    assert Path(staged.mapping[url]).read_bytes() == sources[0].read_bytes()
