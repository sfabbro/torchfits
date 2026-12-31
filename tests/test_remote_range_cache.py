"""Byte-range cache for partial remote reads.

Covers the interval arithmetic, the sparse on-disk entry (fetch only what is
missing, coalescing, concurrency, keep-alive), version invalidation and the
byte budget, against an out-of-process loopback server with Range support.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

import _range_http_server as range_server
from torchfits import _posix, http_util
from torchfits._io_engine import range_cache, range_fetch
from torchfits._io_engine.range_cache import RangeCache, coalesce, subtract
from torchfits._io_engine.range_fetch import HttpRangeSource, RangeSourceChanged
from torchfits.http_util import HttpRangeNotSatisfied


def test_coalesce_merges_overlaps_and_small_gaps() -> None:
    assert coalesce([(10, 20), (0, 5), (5, 8), (19, 30)]) == [(0, 8), (10, 30)]
    assert coalesce([(0, 5), (7, 9)], gap=2) == [(0, 9)]
    assert coalesce([(0, 5), (8, 9)], gap=2) == [(0, 5), (8, 9)]
    assert coalesce([(3, 3), (5, 4)]) == []


def test_subtract_leaves_only_uncached_parts() -> None:
    have = [(10, 20), (30, 40)]
    assert subtract([(0, 50)], have) == [(0, 10), (20, 30), (40, 50)]
    assert subtract([(12, 18)], have) == []
    assert subtract([(15, 35)], have) == [(20, 30)]
    assert subtract([(0, 5), (45, 50)], have) == [(0, 5), (45, 50)]


@pytest.fixture
def server(tmp_path, monkeypatch):
    root = tmp_path / "www"
    root.mkdir()
    proc, port, log = range_server.start(root, tmp_path)
    monkeypatch.setattr(http_util, "_resolve_public_addrs", lambda url: ("127.0.0.1",))
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE", str(tmp_path / "rcache"))
    range_fetch.close_connection_pools()
    try:
        yield root, f"http://127.0.0.1:{port}", log
    finally:
        range_fetch.close_connection_pools()
        proc.kill()
        proc.wait()


def _blob(n: int, seed: int = 0) -> bytes:
    return bytes((i * 7 + seed) % 251 for i in range(n))


def _entry(cache: RangeCache, url: str) -> range_cache.RangeEntry:
    entry = cache.entry(HttpRangeSource(url))
    entry.open()
    return entry


def test_entry_fetches_only_missing_bytes_into_a_sparse_file(server, tmp_path):
    root, base, log = server
    blob = _blob(3_000_000)
    (root / "a.bin").write_bytes(blob)
    cache = RangeCache(tmp_path / "c1", budget=1 << 30)
    entry = _entry(cache, f"{base}/a.bin")
    assert entry.size == len(blob)
    # A sparse file of the full size, holding nothing yet.
    assert entry.data_path is not None
    assert entry.data_path.stat().st_size == len(blob)

    # Opening fetched the leading bytes (where the headers are).
    assert entry.ranges == [(0, range_cache.OPEN_HEAD_BYTES)]
    fetched = entry.ensure([(100, 200), (1_000_000, 1_000_050)], gap=0)
    assert fetched == 50
    assert entry.read(100, 100) == blob[100:200]
    assert entry.read(1_000_000, 50) == blob[1_000_000:1_000_050]
    before = len(range_server.settled_log(log))
    # Already cached: no request at all.
    assert entry.ensure([(120, 180)], gap=0) == 0
    assert len(range_server.settled_log(log)) == before
    # Overlapping request: only the uncached tail is fetched.
    before = len(range_server.wait_log(log, before))
    assert entry.ensure([(1_000_020, 1_000_090)], gap=0) == 40
    hits = range_server.wait_log(log, before + 1)[before:]
    assert [h[4] for h in hits] == ["bytes=1000050-1000089"]


def test_small_gaps_are_coalesced_into_one_request(server, tmp_path):
    root, base, log = server
    (root / "b.bin").write_bytes(_blob(100_000))
    cache = RangeCache(tmp_path / "c2", budget=1 << 30)
    entry = _entry(cache, f"{base}/b.bin")
    before = len(range_server.settled_log(log))
    entry.ensure([(70000 + 100 * i, 70050 + 100 * i) for i in range(50)], gap=1024)
    hits = range_server.wait_log(log, before + 1)[before:]
    assert [h[4] for h in hits] == ["bytes=70000-74949"]


def test_large_spans_fetch_concurrently_on_keep_alive_connections(
    server, tmp_path, monkeypatch
):
    root, base, log = server
    blob = _blob(6 * 1024 * 1024 + 123)
    (root / "c.bin").write_bytes(blob)
    monkeypatch.setattr(range_cache, "CHUNK_BYTES", 256 * 1024)
    cache = RangeCache(tmp_path / "c3", budget=1 << 30)
    entry = _entry(cache, f"{base}/c.bin")
    before = len(range_server.settled_log(log))
    head = range_cache.OPEN_HEAD_BYTES
    workers = range_cache.range_fetch_workers()
    assert entry.ensure([(0, len(blob))]) == len(blob) - head
    # One round: as many even pieces as there are workers, none waiting.
    piece = range_cache.piece_bytes(len(blob) - head, workers)
    assert piece > 256 * 1024
    want = -(-(len(blob) - head) // piece)
    assert want == workers
    hits = range_server.wait_log(log, before + want)[before:]
    assert len(hits) == want
    assert all(status == 206 for _p, status, *_ in hits)
    ports = {h[3] for h in hits}
    assert len(ports) <= workers
    assert entry.read(0, len(blob)) == blob

    # Past workers * MAX_PIECE_BYTES the pieces stop growing.
    monkeypatch.setattr(range_cache, "MAX_PIECE_BYTES", 512 * 1024)
    (root / "c2.bin").write_bytes(blob)
    entry = _entry(cache, f"{base}/c2.bin")
    before = len(range_server.settled_log(log))
    assert entry.ensure([(0, len(blob))]) == len(blob) - head
    want = -(-(len(blob) - head) // (512 * 1024))
    assert want > workers
    assert len(range_server.wait_log(log, before + want)[before:]) == want
    assert entry.read(0, len(blob)) == blob


def test_open_stream_serves_the_first_piece_and_ranges_the_rest(
    server, tmp_path, monkeypatch
):
    root, base, log = server
    blob = _blob(4 * 1024 * 1024 + 77)
    (root / "s.bin").write_bytes(blob)
    monkeypatch.setattr(range_cache, "CHUNK_BYTES", 256 * 1024)
    monkeypatch.setattr(range_cache, "MAX_PIECE_BYTES", 1024 * 1024)
    cache = RangeCache(tmp_path / "cs", budget=1 << 30)
    entry = cache.entry(HttpRangeSource(f"{base}/s.bin"))
    before = len(range_server.settled_log(log))
    entry.open(stream=True)
    head = range_cache.OPEN_HEAD_BYTES
    assert entry.ensure([(0, len(blob))]) == len(blob) - head
    piece = range_cache.piece_bytes(len(blob) - head, range_cache.range_fetch_workers())
    # The open-ended GET of open() serves the first piece (its log line lands
    # before the others, after them or never); one ranged GET per further piece.
    want = -(-(len(blob) - head - piece) // piece)
    hits = range_server.wait_log(log, before + want, but="bytes=0-")[before:]
    ranged = sorted(int(h[4].split("=")[1].split("-")[0]) for h in hits)
    assert ranged == [head + piece * (k + 1) for k in range(want)]
    assert entry.read(0, len(blob)) == blob


def test_changed_remote_is_detected_and_never_mixed(server, tmp_path):
    root, base, _log = server
    (root / "d.bin").write_bytes(_blob(200_000, seed=1))
    cache = RangeCache(tmp_path / "c4", budget=1 << 30)
    entry = _entry(cache, f"{base}/d.bin")
    entry.ensure([(0, 1000)])
    assert entry.read(0, 1000) == _blob(200_000, seed=1)[:1000]
    old_data = entry.data_path
    new = _blob(200_000, seed=2)
    (root / "d.bin").write_bytes(new)
    # If-Range on the next fetch answers 200: the entry is dropped.
    with pytest.raises(RangeSourceChanged):
        entry.ensure([(100_000, 101_000)])
    assert old_data is not None and not old_data.exists()
    entry.open()
    entry.ensure([(0, 1000)])
    assert entry.read(0, 1000) == new[:1000]


def test_ttl_revalidates_a_cached_entry(server, tmp_path, monkeypatch):
    root, base, log = server
    (root / "e.bin").write_bytes(_blob(20_000, seed=3))
    cache = RangeCache(tmp_path / "c5", budget=1 << 30)
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE_TTL", "3600")
    entry = _entry(cache, f"{base}/e.bin")
    entry.ensure([(0, 100)])
    before = len(range_server.settled_log(log))
    # Fresh: a reopen in a new cache object (another process) asks nothing.
    again = _entry(RangeCache(tmp_path / "c5", budget=1 << 30), f"{base}/e.bin")
    assert len(range_server.settled_log(log)) == before
    assert again.read(0, 100) == _blob(20_000, seed=3)[:100]
    # TTL 0: every open revalidates, and a change empties the entry.
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE_TTL", "0")
    (root / "e.bin").write_bytes(_blob(30_000, seed=4))
    third = _entry(RangeCache(tmp_path / "c5", budget=1 << 30), f"{base}/e.bin")
    assert third.size == 30_000
    assert third.ranges == []
    assert third.read(0, 100) == _blob(30_000, seed=4)[:100]


def test_server_without_range_support_is_reported(server, tmp_path):
    root, base, _log = server
    (root / "f.bin").write_bytes(_blob(10_000))
    cache = RangeCache(tmp_path / "c6", budget=1 << 30)
    with pytest.raises(HttpRangeNotSatisfied):
        _entry(cache, f"{base}/norange/f.bin")


def test_budget_evicts_least_recently_used_entries(server, tmp_path, monkeypatch):
    root, base, _log = server
    for name in ("g1", "g2", "g3"):
        (root / name).write_bytes(_blob(400_000))
    monkeypatch.setattr(range_cache, "EVICT_GRACE_S", 0.0)
    cache = RangeCache(tmp_path / "c7", budget=700_000)
    first = _entry(cache, f"{base}/g1")
    first.ensure([(0, 400_000)])
    old = time.time() - 100
    os.utime(first.index_path, (old, old))
    second = _entry(cache, f"{base}/g2")
    second.ensure([(0, 400_000)])
    # g1 (least recently used) went; the entry in use stays.
    assert first.data_path is None or not Path(first.data_path).exists()
    assert second.data_path is not None and second.data_path.exists()
    assert not first.index_path.exists()


def test_the_whole_cache_is_not_looked_at_for_each_fetch(server, tmp_path, monkeypatch):
    # That took 5 ms for each fetch with a thousand files in the cache.
    root, base, _log = server
    (root / "many").write_bytes(_blob(400_000))
    monkeypatch.setattr(range_cache, "EVICT_GRACE_S", 0.0)
    cache = RangeCache(tmp_path / "many", budget=1_600_000)
    looks = []
    usage = cache._usage
    monkeypatch.setattr(cache, "_usage", lambda: looks.append(1) or usage())
    entry = _entry(cache, f"{base}/many")
    for start in range(200_000, 230_000, 10_000):  # the first ones came with the entry
        entry.ensure([(start, start + 1000)], gap=0)
    assert len(looks) == 1
    # A sixteenth of the budget is new now.
    entry.ensure([(100_000, 200_000)])
    assert len(looks) == 2
    # Another process has filled the cache, which this one sees later.
    old = time.time() - 100
    data = {}
    for name, digest in (("other", 32 * "a"), ("older", 32 * "b")):
        data[name] = cache.root / f"{digest}-{12 * '0'}.fits"
        data[name].write_bytes(_blob(1_000_000))
        (cache.root / f"{digest}.json").write_text("{}")
        os.utime(cache.root / f"{digest}.json", (old, old - (name == "older")))
    entry.ensure([(300_000, 301_000)])
    assert len(looks) == 2 and data["older"].exists()
    monkeypatch.setattr(range_cache, "LOOK_AGAIN_S", 0.0)
    entry.ensure([(350_000, 351_000)])
    assert len(looks) == 3 and not data["older"].exists()
    assert data["other"].exists()
    assert entry.data_path is not None and entry.data_path.exists()


def test_new_bytes_bump_the_data_file_mtime(server, tmp_path):
    root, base, _log = server
    (root / "h.bin").write_bytes(_blob(10_000))
    cache = RangeCache(tmp_path / "c8", budget=1 << 30)
    seen: list[str] = []
    cache.on_new_bytes = seen.append
    (root / "h2.bin").write_bytes(_blob(100_000))
    entry = _entry(cache, f"{base}/h2.bin")
    assert entry.data_path is not None
    first = entry.data_path.stat().st_mtime_ns
    entry.ensure([(80_000, 80_010)])
    assert entry.data_path.stat().st_mtime_ns > first
    assert seen[-1] == str(entry.data_path)


def test_index_does_not_store_the_url(server, tmp_path):
    root, base, _log = server
    (root / "s.bin").write_bytes(_blob(1000))
    cache = RangeCache(tmp_path / "c9", budget=1 << 30)
    entry = _entry(cache, f"{base}/s.bin?signature=SECRET")
    text = entry.index_path.read_text()
    assert "SECRET" not in text and "s.bin" not in text
    assert "SECRET" not in str(entry.data_path)


def test_entry_survives_its_cache_directory_being_wiped(server, tmp_path):
    import shutil

    root, base, _log = server
    blob = _blob(300_000, seed=9)
    (root / "w.bin").write_bytes(blob)
    cache = RangeCache(tmp_path / "c10", budget=1 << 30)
    entry = _entry(cache, f"{base}/w.bin")
    entry.ensure([(100_000, 100_100)])
    shutil.rmtree(tmp_path / "c10")
    entry.open()
    entry.ensure([(200_000, 200_100)])
    assert entry.read(200_000, 100) == blob[200_000:200_100]
    assert entry.data_path is not None and entry.data_path.exists()


def _on_disk(entry: range_cache.RangeEntry, offset: int, n: int) -> bytes:
    assert entry.data_path is not None
    with open(entry.data_path, "rb") as fh:
        fh.seek(offset)
        return fh.read(n)


def test_a_read_ensure_writes_bytes_a_deferred_ensure_staged(server, tmp_path):
    # A background prefetch (defer=True) keeps its bytes in memory; a read's
    # own ensure of the same range must leave them in the data file, which
    # native readers open by name -- not report them present and leave a
    # hole that reads back as zeros.
    root, base, log = server
    blob = _blob(400_000, seed=4)
    (root / "st.bin").write_bytes(blob)
    cache = RangeCache(tmp_path / "c11", budget=1 << 30)
    entry = _entry(cache, f"{base}/st.bin")
    entry.ensure([(200_000, 210_000)], gap=0, defer=True)
    assert _on_disk(entry, 200_000, 10_000) == bytes(10_000)
    since = len(range_server.settled_log(log))
    assert entry.ensure([(200_000, 205_000)], gap=0) == 0  # no refetch
    assert len(range_server.settled_log(log)) == since
    assert _on_disk(entry, 200_000, 10_000) == blob[200_000:210_000]
    assert entry.missing([(200_000, 210_000)]) == []
    assert (200_000, 210_000) in entry.ranges

    # A staged range the read does not want stays staged (no write, no
    # mtime change under the native readers of other ranges).
    entry.ensure([(300_000, 301_000)], gap=0, defer=True)
    mtime = entry.data_path.stat().st_mtime_ns
    entry.ensure([(200_000, 201_000)], gap=0)
    assert entry.data_path.stat().st_mtime_ns == mtime
    assert _on_disk(entry, 300_000, 1000) == bytes(1000)
    # RangeEntry.read goes through the same ensure.
    assert entry.read(300_000, 1000) == blob[300_000:301_000]
    assert _on_disk(entry, 300_000, 1000) == blob[300_000:301_000]


def test_staged_bytes_of_an_old_version_are_never_committed(
    server, tmp_path, monkeypatch
):
    root, base, _log = server
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE_TTL", "0")
    old = _blob(200_000, seed=5)
    (root / "sv.bin").write_bytes(old)
    cache = RangeCache(tmp_path / "c12", budget=1 << 30)
    entry = _entry(cache, f"{base}/sv.bin")
    entry.ensure([(100_000, 101_000)], gap=0, defer=True)
    new = _blob(200_000, seed=6)
    (root / "sv.bin").write_bytes(new)
    os.utime(root / "sv.bin", (time.time() + 5, time.time() + 5))
    # Another reader of the URL learns the new version (fresh entry object,
    # same cache directory): this entry adopts it on its next open.
    other = RangeCache(tmp_path / "c12", budget=1 << 30)
    _entry(other, f"{base}/sv.bin")
    entry.open()
    entry.commit_staged()
    assert (100_000, 101_000) not in entry.ranges
    assert entry.read(100_000, 1000) == new[100_000:101_000]


def _bytes_at(path: Path, offset: int, n: int) -> bytes:
    with open(path, "rb") as fh:
        fh.seek(offset)
        return fh.read(n)


def test_entry_evicted_and_recreated_elsewhere_never_serves_holes(server, tmp_path):
    """Another process evicts the entry and re-creates it for the same
    version: the warm entry must not answer from its in-memory ranges for
    the new, empty file (review H1)."""
    root, base, _log = server
    blob = _blob(3_000_000, seed=1)
    (root / "e.bin").write_bytes(blob)
    url = f"{base}/e.bin"
    a = RangeCache(tmp_path / "shared", budget=1 << 30)  # "process A"
    b = RangeCache(tmp_path / "shared", budget=1 << 30)  # "process B"
    ea = _entry(a, url)
    ea.ensure([(1_000_000, 1_100_000)], gap=0)
    b._evict(ea.digest)
    eb = _entry(b, url)
    eb.ensure([(2_000_000, 2_000_100)], gap=0)
    assert eb.data_path != ea.data_path  # a re-created file is a new name
    ea.open()  # within the TTL: the warm path
    ea.ensure([(1_000_000, 1_100_000)], gap=0)
    assert ea.data_path is not None
    assert _bytes_at(ea.data_path, 1_000_000, 100_000) == blob[1_000_000:1_100_000]
    assert ea.read(2_000_000, 100) == blob[2_000_000:2_000_100]


def test_eviction_during_a_fetch_never_poisons_the_shared_index(
    server, tmp_path, monkeypatch
):
    """Bytes written through a descriptor of an evicted file must not be
    recorded in the index of the file re-created under it (review H2)."""
    root, base, _log = server
    blob = _blob(3_000_000, seed=3)
    (root / "p.bin").write_bytes(blob)
    url = f"{base}/p.bin"
    a = RangeCache(tmp_path / "shared", budget=1 << 30)
    b = RangeCache(tmp_path / "shared", budget=1 << 30)
    ea = _entry(a, url)
    real = ea._record
    raced = []

    def racing_record(done):
        if not raced:  # while A fetched, B evicted and re-created the entry
            raced.append(True)
            b._evict(ea.digest)
            _entry(b, url)
        real(done)

    monkeypatch.setattr(ea, "_record", racing_record)
    ea.ensure([(1_000_000, 1_000_100)], gap=0)
    assert ea.read(1_000_000, 100) == blob[1_000_000:1_000_100]
    # A fresh process trusts the index: what it claims must be on disk.
    c = RangeCache(tmp_path / "shared", budget=1 << 30)
    ec = _entry(c, url)
    for start, end in ec.ranges:
        assert ec.data_path is not None
        assert _bytes_at(ec.data_path, start, end - start) == blob[start:end]
    ec.ensure([(1_000_000, 1_000_100)], gap=0)
    assert ec.data_path is not None
    assert _bytes_at(ec.data_path, 1_000_000, 100) == blob[1_000_000:1_000_100]


def test_a_planted_index_cannot_steer_writes_outside_the_cache(server, tmp_path):
    """The index of a shared cache directory names the data file; one that
    names anything but this entry's own file is ignored (review M2)."""
    import hashlib
    import json

    root, base, _log = server
    (root / "t.bin").write_bytes(b"X" * 200_000)
    url = f"{base}/t.bin"
    shared = tmp_path / "shared"
    shared.mkdir()
    victim = tmp_path / "victim.txt"
    victim.write_text("precious")
    key = hashlib.sha256(url.encode()).hexdigest()
    for planted in ("../victim.txt", f"{key[:32]}-000000000000.fits/../../victim.txt"):
        (shared / f"{key[:32]}.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "key_sha256": key,
                    "size": 1,
                    "etag": None,
                    "last_modified": None,
                    "data": planted,
                    "ranges": [[0, 1]],
                    "validated": time.time(),
                }
            )
        )
        cache = RangeCache(shared, budget=1 << 30)
        entry = _entry(cache, url)
        entry.ensure([(100_000, 100_010)], gap=0)
        assert victim.read_text() == "precious"
        assert entry.data_path is not None and entry.data_path.parent == shared
        assert entry.read(100_000, 10) == b"X" * 10


def test_cache_writes_never_follow_a_planted_symlink(tmp_path):
    from torchfits import _cache_store as store

    victim = tmp_path / "victim.txt"
    victim.write_text("precious")
    entry = tmp_path / "cache" / ("0" * 32 + ".fits")
    entry.parent.mkdir()
    entry.write_bytes(b"x")
    store.sidecar_path(entry).symlink_to(victim)
    store.write_sidecar(entry, {"uri": "x"}, fresh=True)
    assert victim.read_text() == "precious"
    assert store.read_sidecar(entry) == {"uri": "x"}


@pytest.mark.skipif(
    not hasattr(os, "getuid") or os.getuid() != 0, reason="needs chown (root)"
)
def test_a_cache_directory_writable_by_others_is_warned_about(tmp_path):
    from torchfits._sources import base

    shared = tmp_path / "shared-cache"
    shared.mkdir()
    os.chown(shared, 65534, 65534)
    shared.chmod(0o777)
    with pytest.warns(RuntimeWarning, match="writable by other users"):
        base.check_cache_dir(shared)


class _MemorySource:
    """A RangeSource over bytes in memory with chosen validators."""

    def __init__(self, data: bytes, etag=None, last_modified=None) -> None:
        self.data = data
        self.etag = etag
        self.last_modified = last_modified

    @property
    def key(self) -> str:
        return "mem://object.bin"

    def stat(self):
        return range_fetch.SourceStat(len(self.data), self.etag, self.last_modified)

    def read_range(self, start, end, *, expect=None):
        st = self.stat()
        if expect is not None and not expect.same_version(st):
            raise RangeSourceChanged("changed")
        return self.data[start:end], st


def test_a_short_range_body_is_never_recorded_as_the_range(tmp_path, monkeypatch):
    """read_range(100, 132) answering only payload[100:108] made read(100, 32)
    return defghijk plus 24 zero bytes, and the next read did not fetch."""
    payload = bytes(range(256)) * 4

    class Short(_MemorySource):
        calls = 0
        short = True

        def read_range(self, start, end, *, expect=None):
            data, st = super().read_range(start, end, expect=expect)
            if start:
                Short.calls += 1
                if Short.short:
                    data = data[:8]
            return data, st

    monkeypatch.setenv("TORCHFITS_FETCH_RETRIES", "0")
    monkeypatch.setattr(range_cache, "OPEN_HEAD_BYTES", 16)
    entry = RangeCache(tmp_path / "short", budget=1 << 30).entry(
        Short(payload, etag='"v1"')
    )
    entry.open()
    with pytest.raises(OSError, match="short range body"):
        entry.read(100, 32)
    assert Short.calls == 1
    assert (100, 132) not in entry.ranges
    Short.short = False
    assert entry.read(100, 32) == payload[100:132]
    assert Short.calls == 2


def test_an_object_without_validators_is_not_read_partially(tmp_path):
    """Same size is no proof of the same content (review M3)."""
    cache = RangeCache(tmp_path / "nv", budget=1 << 30)
    entry = cache.entry(_MemorySource(_blob(200_000)))
    with pytest.raises(range_cache.PartialUnsupported, match="ETag"):
        entry.open()
    weak = cache.entry(_MemorySource(_blob(200_000), etag='W/"x"'))
    with pytest.raises(range_cache.PartialUnsupported):
        weak.open()


def test_last_modified_alone_never_pins_cached_ranges(tmp_path):
    """Same size and the same Last-Modified, with no ETag, counted as the
    same object: a 100800-byte body switched from a 300x300 primary (OLD at
    95040) to a 10x10 primary (NEW at 5760) kept the old prefix and took
    the new tail. Only a strong ETag pins cached ranges."""
    lm = "Tue, 15 Nov 1994 12:45:26 GMT"
    old = range_fetch.SourceStat(100800, None, lm)
    assert not old.same_version(range_fetch.SourceStat(100800, None, lm))
    v1 = range_fetch.SourceStat(100800, '"v1"', lm)
    assert v1.same_version(range_fetch.SourceStat(100800, '"v1"', lm))
    assert not v1.same_version(range_fetch.SourceStat(100800, '"v2"', lm))
    # A CDN that drops the ETag on a ranged answer pinned to it.
    assert v1.same_version(range_fetch.SourceStat(100800, None, lm))
    for etag in (None, 'W/"w"'):
        source = _MemorySource(_blob(100_800), etag=etag, last_modified=lm)
        entry = RangeCache(tmp_path / f"lm-{etag is None}", budget=1 << 30).entry(
            source
        )
        with pytest.raises(range_cache.PartialUnsupported, match="ETag"):
            entry.open()


def test_offline_mode_refuses_pooled_range_requests(server, tmp_path, monkeypatch):
    """TORCHFITS_OFFLINE: keep-alive ranged GETs go out no more than any
    other request; cached ranges are still served (review M4)."""
    from torchfits.cache import OfflineError

    root, base, log = server
    blob = _blob(2_100_000, seed=5)
    (root / "o.bin").write_bytes(blob)
    cache = RangeCache(tmp_path / "off", budget=1 << 30)
    entry = _entry(cache, f"{base}/o.bin")
    entry.ensure([(100_000, 100_100)], gap=0)
    monkeypatch.setenv("TORCHFITS_OFFLINE", "1")
    before = len(range_server.settled_log(log))
    with pytest.raises(OfflineError):
        entry.ensure([(2_000_000, 2_000_100)], gap=0)
    monkeypatch.setattr(range_cache, "range_cache_ttl", lambda: 0.0)
    again = _entry(RangeCache(tmp_path / "off", budget=1 << 30), f"{base}/o.bin")
    assert again.read(100_000, 100) == blob[100_000:100_100]
    assert len(range_server.settled_log(log)) == before


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_forked_child_never_inherits_a_held_range_cache_lock(tmp_path):
    """Locks a parent thread held at fork time are fresh in the child
    (review LOW)."""
    import signal

    from torchfits._io_engine import remote_partial

    held = [
        range_cache._stats_lock,
        range_cache._executor_lock,
        range_cache._default_lock,
        remote_partial._index_lock,
    ]
    for lock in held:
        lock.acquire()
    try:
        pid = os.fork()
        if pid == 0:  # pragma: no cover - child
            signal.alarm(10)
            try:
                range_cache.range_cache_stats()
                range_cache._pool()
                range_cache.default_range_cache()
                with remote_partial._index_lock:
                    pass
            except BaseException:
                os._exit(2)
            os._exit(0)
    finally:
        for lock in held:
            lock.release()
    _pid, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, status


def test_ranged_reads_reach_get_cache_stats_per_source(server, tmp_path):
    """Partial remote reads show up in get_cache_stats() -- request
    and byte counters, and the source's throughput row."""
    from torchfits import _cache_store
    from torchfits.cache import get_cache_stats

    root, base, _log = server
    (root / "r.bin").write_bytes(_blob(2_000_000))
    range_cache.range_cache_stats(reset=True)
    _cache_store.reset_stats()
    entry = _entry(RangeCache(tmp_path / "rs", budget=1 << 30), f"{base}/r.bin")
    entry.ensure([(1_000_000, 1_000_500)], gap=0)
    stats = get_cache_stats()
    assert stats["range_requests"] >= 2
    assert stats["range_bytes_fetched"] == range_cache.OPEN_HEAD_BYTES + 500
    row = stats["remote_sources"][base]
    assert row["bytes"] == stats["range_bytes_fetched"] and row["transfers"] >= 2
    assert row["mean_ttfb_seconds"] is None


def test_open_stream_serves_a_span_up_to_the_largest_piece_whole(
    server, tmp_path, monkeypatch
):
    root, base, log = server
    blob = _blob(4 * 1024 * 1024 + 77)
    (root / "w.bin").write_bytes(blob)
    monkeypatch.setattr(range_cache, "CHUNK_BYTES", 256 * 1024)
    monkeypatch.setattr(range_cache, "MAX_PIECE_BYTES", 8 * 1024 * 1024)
    cache = RangeCache(tmp_path / "cw", budget=1 << 30)
    entry = cache.entry(HttpRangeSource(f"{base}/w.bin"))
    before = len(range_server.settled_log(log))
    entry.open(stream=True)
    head = range_cache.OPEN_HEAD_BYTES
    assert entry.ensure([(0, len(blob))]) == len(blob) - head
    # Nothing but the open-ended GET of open(): no ranged request.
    hits = range_server.settled_log(log)[before:]
    assert all(h[4] == "bytes=0-" for h in hits)
    assert entry.read(0, len(blob)) == blob


def test_a_new_entry_is_never_validated_by_the_machine_uptime(tmp_path, monkeypatch):
    """With TTL 86400 on a machine up for less than a day, a new entry's
    unset validation clock (0) read as "validated uptime seconds ago": an
    index validated 200000 s ago returned AAAAAAAAAAAAAAAA after the object
    changed to etag v2 and bytes B."""
    import json

    root = tmp_path / "ttl"
    source = _MemorySource(b"A" * 100_000, etag='"v1"')
    entry = RangeCache(root, budget=1 << 30).entry(source)
    entry.open()
    entry.ensure([(0, 16)], gap=0)
    raw = json.loads(entry.index_path.read_text())
    raw["validated"] = time.time() - 200_000
    entry.index_path.write_text(json.dumps(raw))
    source.data, source.etag = b"B" * 100_000, '"v2"'
    monkeypatch.setattr(range_cache, "range_cache_ttl", lambda: 86400.0)
    monkeypatch.setattr(range_cache.time, "monotonic", lambda: 1000.0)
    again = RangeCache(root, budget=1 << 30).entry(source)
    again.open()
    assert again.read(0, 16) == b"B" * 16


MOUNTS = """\
22 1 253:0 / / rw,relatime shared:1 - ext4 /dev/vda rw
40 22 0:51 /volumes/_nogroup /arc rw,relatime shared:2 master:3 - ceph 10.0.0.1:6789 rw
41 22 0:52 / /far rw,nosuid - fuse.ceph-fuse ceph-fuse rw,user_id=0
42 22 0:53 / /scratch rw,relatime - xfs /dev/ceph rw
"""


@pytest.mark.skipif(not hasattr(os, "makedev"), reason="devices have no numbers")
def test_cephfs_is_told_apart(tmp_path):
    mounts = tmp_path / "mountinfo"
    mounts.write_text(MOUNTS)
    found = [
        _posix.counts_holes(os.makedev(major, minor), str(mounts))
        for major, minor in [(253, 0), (0, 51), (0, 52), (0, 53), (0, 5), (7, 1)]
    ]
    assert found == [False, True, True, False, False, False]
    assert not _posix.counts_holes(os.makedev(0, 51), str(tmp_path / "none"))
    assert _posix.counts_holes(tmp_path.stat().st_dev) in (True, False)
    # macOS has negative numbers, which os.major() refuses.
    assert not _posix.counts_holes(-50331648, str(mounts))


def test_a_file_system_that_counts_the_holes(server, tmp_path, monkeypatch):
    """CephFS says of a sparse file that all of it takes room. The whole file was fetched
    for each partial read, and the cache looked full."""
    root, base, _log = server
    blob = _blob(6 << 20)
    for name in ("big", "other"):
        (root / name).write_bytes(blob)
    monkeypatch.setattr(range_cache, "EVICT_GRACE_S", 0.0)
    monkeypatch.setattr(range_cache, "LOOK_AGAIN_S", 0.0)
    monkeypatch.setattr(range_cache, "_room", lambda st: st.st_size)

    monkeypatch.setattr(_posix, "counts_holes", lambda device: False)
    with pytest.raises(range_cache.PartialUnsupported, match="sparse files"):
        _entry(RangeCache(tmp_path / "dense", budget=1 << 30), f"{base}/big")

    monkeypatch.setattr(_posix, "counts_holes", lambda device: True)
    cache = RangeCache(tmp_path / "far", budget=8 << 20)
    entries = [_entry(cache, f"{base}/{name}") for name in ("big", "other")]
    for entry in entries:
        entry.ensure([(5_000_000, 5_000_100)], gap=0)
        assert entry.read(5_000_000, 100) == blob[5_000_000:5_000_100]
    digests = {entry.digest for entry in entries}
    assert cache._usage()[0] == dict.fromkeys(
        digests, range_cache.OPEN_HEAD_BYTES + 100
    )
    assert all(entry.data_path and entry.data_path.exists() for entry in entries)

    # An index that nobody can read says nothing: the file counts as a whole.
    entries[0].index_path.write_text('{"data": ')
    assert cache._usage()[0][entries[0].digest] == len(blob)
    entries[1].ensure([(2 << 20, 5 << 20)])
    assert not entries[0].data_path or not entries[0].data_path.exists()
    assert entries[1].data_path and entries[1].data_path.exists()
