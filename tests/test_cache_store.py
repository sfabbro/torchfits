"""Tiered, budgeted remote cache (``torchfits._cache_store``).

Budget and LRU eviction, pinning, the node-local tier over the shared one,
offline mode, retries with backoff, a full cache disk, DATASUM integrity,
``set_cache_policy`` and the ``torchfits cache`` CLI. Transfers are mocked at
the HTTP layer; real servers and processes are in ``test_remote_faults.py``.
"""

from __future__ import annotations

import errno
import json
import multiprocessing as mp
import os
import threading
import time
import urllib.error
from pathlib import Path
from unittest import mock

import pytest

import torchfits
from torchfits import _cache_store as store
from torchfits._sources import FileSource, open_source
from torchfits._sources import base as source_base
from torchfits.cache import (
    CacheFullError,
    IntegrityError,
    OfflineError,
    set_cache_policy,
)
from torchfits.data import remote


def _fits_bytes(n_bytes: int, fill: int = 7) -> bytes:
    cards = [
        "SIMPLE  =                    T",
        "BITPIX  =                    8",
        "NAXIS   =                    1",
        f"NAXIS1  = {n_bytes:20d}",
        "END",
    ]
    header = "".join(c.ljust(80) for c in cards).ljust(2880).encode("ascii")
    data = bytes((i * fill) % 251 for i in range(n_bytes))
    return header + data + b"\0" * (-n_bytes % 2880)


class _Resp:
    def __init__(self, body: bytes, status: int = 200, headers=None):
        self.status = status
        self.headers = {"Content-Length": str(len(body)), "ETag": '"v1"'}
        self.headers.update(headers or {})
        self._body = body

    def read(self, n: int = -1) -> bytes:
        out, self._body = self._body[: max(n, 0) or None], self._body[max(n, 0) :]
        if n < 0:
            self._body = b""
        return out

    def getcode(self) -> int:
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _serve(bodies: dict[str, bytes], hits: list[str] | None = None):
    def fake_http_open(url, *, headers=None, timeout=None):
        if hits is not None:
            hits.append(url)
        name = url.rsplit("/", 1)[1].split("?", 1)[0]
        return _Resp(bodies[name])

    return mock.patch("torchfits._sources.http.http_open", side_effect=fake_http_open)


@pytest.fixture
def shared(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "shared"
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(root))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    return root


@pytest.fixture
def no_sleep(monkeypatch) -> list[float]:
    delays: list[float] = []
    monkeypatch.setattr(source_base, "sleep", delays.append)
    return delays


# ---------------------------------------------------------------- budget/LRU


def test_budget_evicts_least_recently_used(shared, monkeypatch):
    bodies = {f"f{i}.fits": _fits_bytes(20_000, fill=i + 1) for i in range(4)}
    size = len(bodies["f0.fits"])
    monkeypatch.setenv("TORCHFITS_CACHE_MAX_BYTES", str(3 * size))
    urls = [f"https://example.test/f{i}.fits" for i in range(4)]
    with _serve(bodies):
        paths = [Path(remote.resolve_local_path(u)) for u in urls[:3]]
        # Use f0 again so f1 is the least recently used.
        now = time.time()
        for age, path in ((300, paths[1]), (200, paths[2]), (100, paths[0])):
            os.utime(store.sidecar_path(path), (now - age, now - age))
        remote.resolve_local_path(urls[3])
    assert paths[0].exists() and paths[2].exists()
    assert not paths[1].exists()
    assert not store.sidecar_path(paths[1]).exists()
    assert store.tier_usage(store.tiers()[0]) <= 3 * size


def test_pinned_entries_are_never_evicted(shared, monkeypatch):
    bodies = {f"f{i}.fits": _fits_bytes(20_000, fill=i + 1) for i in range(3)}
    size = len(bodies["f0.fits"])
    urls = [f"https://example.test/f{i}.fits" for i in range(3)]
    with _serve(bodies):
        first = Path(remote.resolve_local_path(urls[0]))
        store.set_pinned(first, True)
        old = time.time() - 1000
        os.utime(store.sidecar_path(first), (old, old))
        monkeypatch.setenv("TORCHFITS_CACHE_MAX_BYTES", str(size + 10))
        remote.resolve_local_path(urls[1])
        remote.resolve_local_path(urls[2])
    assert first.exists()
    assert store.read_sidecar(first)["pinned"] is True


def test_sidecar_records_source_and_version_without_secrets(shared):
    body = _fits_bytes(1000)
    url = (
        "https://example.test/a.fits?X-Amz-Credential=AKIAFAKE&"
        "X-Amz-Signature=s3cr3tsig&X-Amz-Date=1"
    )
    with _serve({"a.fits": body}):
        local = Path(remote.resolve_local_path(url))
    meta = store.read_sidecar(local)
    assert meta["uri"] == "https://example.test/a.fits"
    assert meta["version"] == {"size": len(body), "tag": '"v1"'}
    assert "s3cr3tsig" not in local.name and "AKIAFAKE" not in json.dumps(meta)


def test_parse_size_units():
    assert store.parse_size("1048576") == 1 << 20
    assert store.parse_size("500G") == 500 * 1024**3
    assert store.parse_size("1.5k") == 1536
    assert store.parse_size("") is None
    with pytest.raises(ValueError):
        store.parse_size("lots")


# ---------------------------------------------------------------- tiers


def test_local_tier_detection(tmp_path, monkeypatch):
    monkeypatch.delenv("TORCHFITS_LOCAL_CACHE", raising=False)
    monkeypatch.delenv("TMPDIR", raising=False)
    assert store.local_tier_root()[0] is None
    slurm = tmp_path / "slurm"
    slurm.mkdir()
    monkeypatch.setenv("SLURM_TMPDIR", str(slurm))
    assert store.local_tier_root() == (slurm / "torchfits-cache", "SLURM_TMPDIR")
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    assert store.local_tier_root()[0] is None
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", str(tmp_path / "nvme"))
    assert store.local_tier_root()[0] == tmp_path / "nvme"
    monkeypatch.delenv("TORCHFITS_LOCAL_CACHE")
    monkeypatch.delenv("SLURM_TMPDIR")
    job_tmp = tmp_path / "pbs.123"
    job_tmp.mkdir()
    monkeypatch.setenv("TMPDIR", str(job_tmp))
    assert store.local_tier_root()[0] is None  # no scheduler sentinel
    monkeypatch.setenv("PBS_JOBID", "123.server")
    assert store.local_tier_root()[0] == job_tmp / "torchfits-cache"
    monkeypatch.delenv("PBS_JOBID")
    arc, scratch = tmp_path / "arc", tmp_path / "scratch"
    arc.mkdir()
    scratch.mkdir()
    monkeypatch.setattr(store, "_CANFAR_ARC", arc)
    monkeypatch.setattr(store, "_CANFAR_SCRATCH", scratch)
    assert store.local_tier_root() == (scratch / "torchfits-cache", "CANFAR /scratch")


def test_local_tier_fetches_once_into_shared_then_copies(tmp_path, monkeypatch):
    shared_root, local_root = tmp_path / "shared", tmp_path / "local"
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(shared_root))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", str(local_root))
    body = _fits_bytes(5000)
    url = "https://example.test/a.fits"
    hits: list[str] = []
    with _serve({"a.fits": body}, hits):
        local = Path(remote.resolve_local_path(url))
        assert local.parent == local_root
        shared_copy = store.entry_path(url, shared_root)
        assert shared_copy.read_bytes() == body == local.read_bytes()
        assert store.read_sidecar(local)["uri"] == url
        # A new node (empty local tier) copies from the shared tier.
        local.unlink()
        again = Path(remote.resolve_local_path(url))
    assert again.read_bytes() == body
    assert hits == [url]


def test_small_object_prefetch_fills_the_shared_tier_too(tmp_path, monkeypatch):
    """The batched small-object prefetch must not bypass the shared tier
    (one fetch per cluster, then node-local copies; review LOW)."""
    shared_root, local_root = tmp_path / "shared", tmp_path / "local"
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(shared_root))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", str(local_root))
    body = _fits_bytes(5000)
    url = "https://example.test/small.fits"
    with _serve({"small.fits": body}):
        remote._prefetch_one(
            remote._cache_key(url), url, remote.cache_path_for_url(url)
        )
    local = remote.cache_path_for_url(url)
    assert local.parent == local_root and local.read_bytes() == body
    assert store.entry_path(url, shared_root).read_bytes() == body


def test_offline_serves_shared_tier_into_empty_local_tier(tmp_path, monkeypatch):
    shared_root, local_root = tmp_path / "shared", tmp_path / "local"
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(shared_root))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", str(local_root))
    body = _fits_bytes(5000)
    url = "https://example.test/a.fits"
    with _serve({"a.fits": body}):
        Path(remote.resolve_local_path(url)).unlink()
    monkeypatch.setenv("TORCHFITS_OFFLINE", "1")
    with mock.patch("torchfits._sources.http.http_open") as fetch:
        assert Path(remote.resolve_local_path(url)).read_bytes() == body
    assert fetch.call_count == 0


# ---------------------------------------------------------------- offline


def test_offline_serves_hits_and_refuses_misses(shared, monkeypatch):
    body = _fits_bytes(1000)
    with _serve({"a.fits": body}):
        cached = remote.resolve_local_path("https://example.test/a.fits")
    monkeypatch.setenv("TORCHFITS_OFFLINE", "1")
    with mock.patch("torchfits._sources.http.http_open") as fetch:
        assert remote.resolve_local_path("https://example.test/a.fits") == cached
        with pytest.raises(OfflineError, match="TORCHFITS_OFFLINE"):
            remote.resolve_local_path("https://example.test/b.fits")
        remote.prefetch_urls(["https://example.test/c.fits"])
    assert fetch.call_count == 0
    assert not store.entry_path("https://example.test/b.fits", shared).exists()


def test_offline_blocks_every_network_path(shared, monkeypatch):
    import torchfits
    import torchfits.http_util as hu

    def no_dns(*args, **kwargs):
        raise AssertionError("no host is looked up when offline")

    monkeypatch.setattr(hu.socket, "getaddrinfo", no_dns)
    monkeypatch.setenv("TORCHFITS_OFFLINE", "1")
    for call in (
        hu.http_open,
        torchfits.open,
        torchfits.read,
        torchfits.read_header,
        torchfits.table.read,
        torchfits.verify_checksums,
        lambda url: torchfits.read_subset(url, 0, 0, 0, 1, 1),
        lambda url: torchfits.read(url + "[1:2]"),
    ):
        with pytest.raises(OfflineError):
            call("https://example.test/a.fits")


def test_offline_opens_a_cached_copy(shared, monkeypatch):
    import torchfits

    url = "https://example.test/a.fits"
    with _serve({"a.fits": _fits_bytes(1000)}):
        remote.resolve_local_path(url)
    monkeypatch.setenv("TORCHFITS_OFFLINE", "1")
    with torchfits.open(url) as hdul:
        assert len(hdul) == 1


@pytest.mark.parametrize(
    "fetch", [remote.resolve_local_path, lambda u: torchfits.stage(u)[0]]
)
def test_a_cut_copy_of_the_shared_tier_is_not_used_offline(
    tmp_path, monkeypatch, fetch
):
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(tmp_path / "shared"))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", str(tmp_path / "local"))
    url = "https://example.test/a.fits"
    with _serve({"a.fits": _fits_bytes(1000)}):
        Path(remote.resolve_local_path(url)).unlink()
    monkeypatch.setenv("TORCHFITS_OFFLINE", "1")
    shared_copy = store.entry_path(url, tmp_path / "shared")
    whole = shared_copy.read_bytes()
    shared_copy.write_bytes(whole[:-2880])
    with pytest.raises(OfflineError):
        fetch(url)
    shared_copy.write_bytes(whole)
    assert Path(fetch(url)).read_bytes() == whole


def test_cleanup_keeps_pinned_entries(shared):
    url = "https://example.test/a.fits"
    with _serve({"a.fits": _fits_bytes(1000)}):
        entry = Path(remote.resolve_local_path(url))
    store.set_pinned(entry, True)
    assert not remote.cleanup_downloaded_file(entry) and entry.exists()
    store.set_pinned(entry, False)
    assert remote.cleanup_downloaded_file(entry) and not entry.exists()


def test_offline_cleanup_removes_only_what_the_shared_tier_holds(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(tmp_path / "shared"))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", str(tmp_path / "local"))
    url = "https://example.test/a.fits"
    with _serve({"a.fits": _fits_bytes(1000)}):
        local = Path(remote.resolve_local_path(url))
    shared_copy = store.entry_path(url, tmp_path / "shared")
    monkeypatch.setenv("TORCHFITS_OFFLINE", "1")
    assert not remote.cleanup_downloaded_file(shared_copy) and shared_copy.exists()
    assert remote.cleanup_downloaded_file(local) and not local.exists()
    local = Path(remote.resolve_local_path(url))  # copied from the shared tier again
    shared_copy.unlink()
    assert not remote.cleanup_downloaded_file(local) and local.exists()


# ---------------------------------------------------------------- retries


def test_transient_errors_are_retried_with_backoff(shared, no_sleep):
    body = _fits_bytes(3000)
    url = "https://example.test/flaky.fits"
    calls = []

    def flaky(u, *, headers=None, timeout=None):
        calls.append(u)
        if len(calls) == 1:
            raise urllib.error.HTTPError(u, 503, "Unavailable", {}, None)
        if len(calls) == 2:
            raise ConnectionResetError(errno.ECONNRESET, "reset by peer")
        return _Resp(body)

    with mock.patch("torchfits._sources.http.http_open", side_effect=flaky):
        local = remote.resolve_local_path(url)
    assert Path(local).read_bytes() == body
    assert len(calls) == 3 and len(no_sleep) == 2


def test_retry_after_is_honoured(shared, no_sleep):
    body = _fits_bytes(3000)
    calls = []

    def throttled(u, *, headers=None, timeout=None):
        calls.append(u)
        if len(calls) == 1:
            raise urllib.error.HTTPError(
                u, 429, "Too Many Requests", {"Retry-After": "7"}, None
            )
        return _Resp(body)

    with mock.patch("torchfits._sources.http.http_open", side_effect=throttled):
        remote.resolve_local_path("https://example.test/t.fits")
    assert no_sleep == [7.0]


def test_permanent_errors_are_not_retried(shared, no_sleep):
    def gone(u, *, headers=None, timeout=None):
        raise urllib.error.HTTPError(u, 404, "Not Found", {}, None)

    with mock.patch("torchfits._sources.http.http_open", side_effect=gone) as fetch:
        with pytest.raises(FileNotFoundError, match="HTTP 404"):
            remote.resolve_local_path("https://example.test/missing.fits")
    assert fetch.call_count == 1 and no_sleep == []


def test_failed_prefetch_of_a_missing_object_sends_one_request(shared, no_sleep):
    # The small-object prefetch fell back to the regular transfer on any
    # error, so a 404 was requested twice (resolve_local_path asks once).
    url = "https://example.test/missing.fits"
    dest = remote.cache_path_for_url(url)

    def gone(u, *, headers=None, timeout=None):
        raise urllib.error.HTTPError(u, 404, "Not Found", {}, None)

    with mock.patch("torchfits._sources.http.http_open", side_effect=gone) as fetch:
        with pytest.raises(FileNotFoundError, match="HTTP 404"):
            remote._prefetch_one(remote._cache_key(url), url, dest)
    assert fetch.call_count == 1 and no_sleep == []
    assert not dest.exists()


def test_transient_small_prefetch_failure_still_takes_the_retrying_path(
    shared, no_sleep
):
    body = _fits_bytes(3000)
    url = "https://example.test/flaky-small.fits"
    calls = []

    def flaky(u, *, headers=None, timeout=None):
        calls.append(u)
        if len(calls) == 1:
            raise urllib.error.HTTPError(u, 503, "Unavailable", {}, None)
        return _Resp(body)

    dest = remote.cache_path_for_url(url)
    with mock.patch("torchfits._sources.http.http_open", side_effect=flaky):
        remote._prefetch_one(remote._cache_key(url), url, dest)
    assert dest.read_bytes() == body and len(calls) == 2


def test_retries_give_up_with_the_last_error(shared, no_sleep, monkeypatch):
    monkeypatch.setenv("TORCHFITS_FETCH_RETRIES", "2")

    def down(u, *, headers=None, timeout=None):
        raise urllib.error.HTTPError(u, 502, "Bad Gateway", {}, None)

    with mock.patch("torchfits._sources.http.http_open", side_effect=down) as fetch:
        with pytest.raises(OSError, match="HTTP 502"):
            remote.resolve_local_path("https://example.test/down.fits")
    assert fetch.call_count == 3
    assert list(shared.glob("*.fits")) == []


def test_dropped_connection_resumes_from_the_partial(shared, no_sleep):
    body = _fits_bytes(50_000)
    calls: list[dict] = []

    class Dropping(_Resp):
        def read(self, n=-1):
            if not self._body:
                return b""
            if len(self._body) <= len(body) - 20_000:
                # Connection drops after 20 kB: the body ends early.
                self._body = b""
                return b""
            return super().read(min(n, 10_000))

    def fake(u, *, headers=None, timeout=None):
        calls.append(dict(headers or {}))
        if len(calls) == 1:
            return Dropping(body)
        start = int(headers["Range"].split("=")[1].rstrip("-"))
        return _Resp(
            body[start:],
            status=206,
            headers={
                "Content-Range": f"bytes {start}-{len(body) - 1}/{len(body)}",
            },
        )

    with mock.patch("torchfits._sources.http.http_open", side_effect=fake):
        local = remote.resolve_local_path("https://example.test/big.fits")
    assert Path(local).read_bytes() == body
    assert calls[1]["Range"] == "bytes=20000-" and calls[1]["If-Range"] == '"v1"'


# ---------------------------------------------------------------- disk full


def test_disk_full_evicts_lru_and_retries(shared, no_sleep):
    bodies = {f"f{i}.fits": _fits_bytes(10_000, fill=i + 1) for i in range(2)}
    with _serve(bodies):
        old = Path(remote.resolve_local_path("https://example.test/f0.fits"))
    attempts = []
    from torchfits._sources import http as http_source

    real = http_source.HttpSource.download

    def full_once(self, tmp, **kw):
        attempts.append(tmp)
        if len(attempts) == 1:
            tmp.write_bytes(b"x" * 100)
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(self, tmp, **kw)

    with (
        _serve(bodies),
        mock.patch.object(http_source.HttpSource, "download", full_once),
    ):
        new = Path(remote.resolve_local_path("https://example.test/f1.fits"))
    assert new.read_bytes() == bodies["f1.fits"]
    assert not old.exists()  # evicted to make room
    assert list(shared.glob("*.partial*")) == []


def test_persistent_disk_full_raises_typed_error_without_partials(shared, no_sleep):
    from torchfits._sources import http as http_source

    def always_full(self, tmp, **kw):
        tmp.write_bytes(b"x" * 100)
        raise OSError(errno.ENOSPC, "No space left on device")

    with mock.patch.object(http_source.HttpSource, "download", always_full):
        with pytest.raises(CacheFullError, match="cache disk full") as info:
            remote.resolve_local_path("https://example.test/f.fits")
    assert info.value.errno == errno.ENOSPC
    assert [p for p in shared.iterdir() if not p.name.startswith(".")] == []


# ---------------------------------------------------------------- DATASUM


@pytest.fixture
def checksummed(tmp_path) -> bytes:
    import torch

    import torchfits

    path = tmp_path / "sum.fits"
    torchfits.write(str(path), torch.arange(5000, dtype=torch.float32), overwrite=True)
    torchfits.write_checksums(str(path))
    return path.read_bytes()


def test_datasum_matches_cfitsio(checksummed, tmp_path):
    path = tmp_path / "copy.fits"
    path.write_bytes(checksummed)
    assert store.check_datasums(path) == "ok"


def test_datasum_mismatch_is_never_cached(shared, checksummed):
    corrupt = bytearray(checksummed)
    corrupt[2880 + 100] ^= 0xFF
    with _serve({"bad.fits": bytes(corrupt)}):
        with pytest.raises(IntegrityError, match="DATASUM mismatch"):
            remote.resolve_local_path("https://example.test/bad.fits")
    assert list(shared.glob("*.fits")) == []
    assert list(shared.glob("*.partial*")) == []


def test_datasum_check_can_be_disabled(shared, checksummed, monkeypatch):
    set_cache_policy(verify=False)
    corrupt = bytearray(checksummed)
    corrupt[2880 + 100] ^= 0xFF
    with _serve({"bad.fits": bytes(corrupt)}):
        local = remote.resolve_local_path("https://example.test/bad.fits")
    assert Path(local).read_bytes() == bytes(corrupt)
    set_cache_policy(verify=None)


def test_good_datasum_is_recorded(shared, checksummed):
    with _serve({"good.fits": checksummed}):
        local = Path(remote.resolve_local_path("https://example.test/good.fits"))
    assert store.read_sidecar(local)["datasum"] == "ok"


# ---------------------------------------------------------------- configure


def test_set_cache_policy_sets_and_restores_environment(monkeypatch, tmp_path):
    for name in (
        "TORCHFITS_CACHE_MAX_BYTES",
        "TORCHFITS_LOCAL_CACHE",
        "TORCHFITS_OFFLINE",
    ):
        monkeypatch.delenv(name, raising=False)
    set_cache_policy(max_bytes="2G", local_dir=tmp_path, offline=True)
    assert os.environ["TORCHFITS_CACHE_MAX_BYTES"] == str(2 * 1024**3)
    assert os.environ["TORCHFITS_LOCAL_CACHE"] == str(tmp_path)
    assert os.environ["TORCHFITS_OFFLINE"] == "1"
    set_cache_policy(local_dir=False)
    assert os.environ["TORCHFITS_LOCAL_CACHE"] == "off"
    set_cache_policy(max_bytes=None, local_dir=None, offline=None)
    for name in (
        "TORCHFITS_CACHE_MAX_BYTES",
        "TORCHFITS_LOCAL_CACHE",
        "TORCHFITS_OFFLINE",
    ):
        assert name not in os.environ
    with pytest.raises(ValueError):
        set_cache_policy(max_bytes="huge")


# ---------------------------------------------------------------- CLI


def _cli(*argv: str) -> int:
    from torchfits.cli.main import main

    return main(list(argv))


def _populate(shared: Path, n: int = 3) -> list[Path]:
    bodies = {f"f{i}.fits": _fits_bytes(10_000, fill=i + 1) for i in range(n)}
    with _serve(bodies):
        return [
            Path(remote.resolve_local_path(f"https://example.test/f{i}.fits"))
            for i in range(n)
        ]


def test_cli_ls_du_pin_unpin(shared, capsys):
    paths = _populate(shared)
    assert _cli("cache", "ls") == 0
    out = capsys.readouterr().out
    assert all(f"https://example.test/f{i}.fits" in out for i in range(3))
    assert _cli("cache", "pin", "*f1.fits") == 0
    assert store.read_sidecar(paths[1])["pinned"] is True
    capsys.readouterr()
    assert _cli("cache", "ls", "--json") == 0
    rows = json.loads(capsys.readouterr().out)
    assert {r["uri"]: r["pinned"] for r in rows}["https://example.test/f1.fits"]
    assert _cli("cache", "du", "--json") == 0
    du = json.loads(capsys.readouterr().out)
    assert du["tiers"][0]["entries"] == 3
    assert du["tiers"][0]["pinned_bytes"] == paths[1].stat().st_size
    assert _cli("cache", "unpin", "https://example.test/f1.fits") == 0
    assert store.read_sidecar(paths[1])["pinned"] is False
    assert _cli("cache", "pin", "nothing-matches*") == 2


def test_cli_prune_by_pattern_age_and_budget(shared, capsys):
    paths = _populate(shared)
    store.set_pinned(paths[0], True)
    assert _cli("cache", "prune", "--all", "--dry-run") == 0
    assert all(p.exists() for p in paths)
    old = time.time() - 3 * 86400
    os.utime(store.sidecar_path(paths[2]), (old, old))
    assert _cli("cache", "prune", "--older-than", "2d") == 0
    assert not paths[2].exists() and paths[1].exists()
    assert _cli("cache", "prune", "--max-bytes", "1") == 0
    assert paths[0].exists() and not paths[1].exists()  # pinned survives
    store.set_pinned(paths[0], False)
    assert _cli("cache", "prune", "*f0*") == 0
    assert not paths[0].exists()


def test_cli_prune_bad_size_is_a_usage_error(shared, capsys):
    _populate(shared, 1)
    assert _cli("cache", "prune", "--max-bytes", "nope", "-n") == 2
    err = capsys.readouterr().err
    assert "--max-bytes: cannot parse 'nope'" in err
    assert "Traceback" not in err


@pytest.fixture
def by_mtime(monkeypatch):
    """A test cannot set the time of the last change of a file."""

    def last_change(path):
        return os.lstat(path).st_mtime if os.path.lexists(path) else None

    monkeypatch.setattr(store, "_last_change", last_change)


def test_cli_prune_cleans_stale_partials_and_orphan_sidecars(shared, by_mtime):
    paths = _populate(shared, 1)
    partial = paths[0].with_name(paths[0].name + ".partial")
    partial.write_bytes(b"x")
    old = time.time() - 2 * 86400
    os.utime(partial, (old, old))
    orphan = shared / ".0123456789abcdef0123456789abcdef.fits.json"
    orphan.write_text("{}")
    assert _cli("cache", "prune") == 0
    assert not partial.exists() and not orphan.exists() and paths[0].exists()


def test_cli_prune_leaves_the_files_of_others(tmp_path, capsys, by_mtime):
    """The folder can be one of the user (``stage --to``)."""
    import torch

    folder = tmp_path / "mine"
    folder.mkdir()
    source = tmp_path / "f.fits"
    torchfits.write(source, torch.arange(12.0).view(3, 4))
    assert _cli("cache", "stage", str(source), "--to", str(folder)) == 0
    entries = {item.name for item in folder.iterdir()}
    mine = [
        ".settings.json",
        ".vscode.json.1.tmp",
        ".x.lock",
        "notes.partial",
        "a.partial.fits",
        "a.partial.meta",
        "0123.partial",
        "0123456789abcdef0123456789abcdeg.partial",
        ".0123456789abcdef0123456789abcde.json",
        ".0123456789abcdef0123456789abcdef",
    ]
    digest = "0123456789abcdef0123456789abcde"
    left = [
        f"{digest}0.fits.partial",
        f"{digest}0.fits.partial.meta",
        f"{digest}1.fits.host-1.partial",
        f"{digest}2.decoded.fits.partial",
        f".{digest}3.fits.json",
        f".{digest}4.fits.json.77.tmp",
        f".{digest}5.fits.lock",
        f".{digest}0.fits.lock",
    ]
    days = time.time() - 2 * 86400
    for name in mine + left:
        (folder / name).write_text("{}")
        os.utime(folder / name, (days, days))
    work = folder / f".{digest}8.fits.partial.work"
    work.mkdir()
    (work / "part").touch()
    os.utime(work, (days, days))
    fresh = [f"{digest}6.fits.partial", f".{digest}7.fits.lock"]
    for name in fresh:
        (folder / name).touch()

    capsys.readouterr()
    assert _cli("cache", "prune", "--dir", str(folder), "--dry-run") == 0
    assert capsys.readouterr().out.count("would remove") >= 6
    assert work.exists()
    assert entries | {*mine, *left, *fresh} <= {i.name for i in folder.iterdir()}
    assert _cli("cache", "prune", "--dir", str(folder)) == 0
    assert {i.name for i in folder.iterdir()} == entries | {*mine, *fresh}


def test_cli_prune_leaves_what_another_process_is_making(shared):
    """Whoever fills an entry has its lock, and can write the sidecar first."""
    entry = shared / "0123456789abcdef0123456789abcdef.fits"
    shared.mkdir(parents=True, exist_ok=True)
    sidecar = store.sidecar_path(entry)
    with store.entry_lock(entry):
        sidecar.write_text("{}")
        assert _cli("cache", "prune") == 0
        assert sidecar.exists() and store.lock_path(entry).exists()
    assert _cli("cache", "prune") == 0
    assert not sidecar.exists() and not store.lock_path(entry).exists()


def test_cli_verify_reports_and_removes_bad_entries(shared, capsys):
    paths = _populate(shared, 2)
    paths[1].write_bytes(paths[1].read_bytes()[:4000])  # truncated in place
    assert _cli("cache", "verify") == 4
    out = capsys.readouterr().out
    assert "OK    https://example.test/f0.fits" in out
    assert "FAIL  https://example.test/f1.fits" in out
    assert _cli("cache", "verify", "--remove") == 4
    assert not paths[1].exists() and paths[0].exists()
    assert _cli("cache", "verify") == 0


def test_cli_verify_checks_gzip_datasum_and_rejects_non_fits(
    shared, checksummed, capsys
):
    import gzip

    corrupt = bytearray(checksummed)
    corrupt[2880 + 100] ^= 0xFF
    shared.mkdir(parents=True)
    plain = shared / ("0123456789abcdef0123456789abcdef.fits")
    plain.write_bytes(bytes(corrupt))
    assert _cli("cache", "verify") == 4
    assert "DATASUM mismatch" in capsys.readouterr().out
    plain.unlink()
    # The gzip of the same bad file fails the same way.
    packed = shared / "0123456789abcdef0123456789abcdef.gz"
    packed.write_bytes(gzip.compress(bytes(corrupt)))
    assert _cli("cache", "verify") == 4
    assert "DATASUM mismatch" in capsys.readouterr().out
    packed.write_bytes(gzip.compress(checksummed))
    assert _cli("cache", "verify") == 0
    packed.unlink()
    # Text in a .fits entry is not FITS.
    plain.write_bytes(b"not fits content!!!!!!!")
    assert _cli("cache", "verify") == 4
    assert "FAIL" in capsys.readouterr().out


def test_cli_verify_checks_zip_datasum(shared, checksummed, capsys):
    # A pkzip entry skipped the DATASUM check (only gzip/bzip2 were opened),
    # so a corrupt zipped body verified OK.
    import io
    import zipfile

    def zipped(body: bytes) -> bytes:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("sum.fits", body)
        return buffer.getvalue()

    corrupt = bytearray(checksummed)
    corrupt[2880 + 100] ^= 0xFF
    shared.mkdir(parents=True)
    packed = shared / "0123456789abcdef0123456789abcdef.zip"
    packed.write_bytes(zipped(bytes(corrupt)))
    assert _cli("cache", "verify") == 4
    assert "DATASUM mismatch" in capsys.readouterr().out
    packed.write_bytes(zipped(checksummed))
    assert _cli("cache", "verify") == 0


def test_cli_verify_judges_an_entry_by_its_source(shared, tmp_path, capsys):
    # Entries were judged by their own name: a staged README (entry
    # <digest>.fits) and a staged gzip or zip of text failed, so --remove
    # deleted good copies, while the zeroed copy of a .fits.fz or .fits.gz
    # file (cut short by a power loss) passed.
    import gzip
    import io
    import zipfile

    import torchfits

    data = tmp_path / "data"
    data.mkdir()
    (data / "README").write_text("notes\n")
    (data / "notes.txt.gz").write_bytes(gzip.compress(b"text\n" * 100))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("cat.csv", "a,b\n1,2\n")
    (data / "cat.csv.zip").write_bytes(buffer.getvalue())
    (data / "x.fits.fz").write_bytes(_fits_bytes(100))
    (data / "y.fits.gz").write_bytes(gzip.compress(_fits_bytes(100)))
    staged = torchfits.stage(str(data))
    entries = {
        name: Path(staged.mapping[str(data / name)]) for name in os.listdir(data)
    }
    assert _cli("cache", "verify") == 0
    for name in ("x.fits.fz", "y.fits.gz"):
        entries[name].write_bytes(b"\0" * entries[name].stat().st_size)
    capsys.readouterr()
    assert _cli("cache", "verify", "--remove") == 4
    failed = [line for line in capsys.readouterr().out.splitlines() if "FAIL" in line]
    assert len(failed) == 2
    assert all(
        line.endswith("not a FITS file (no 'SIMPLE  =' header)") for line in failed
    )
    assert sorted(name for name, entry in entries.items() if not entry.exists()) == [
        "x.fits.fz",
        "y.fits.gz",
    ]
    assert _cli("cache", "verify") == 0


def test_filesystem_source_entry_layout(tmp_path):
    src = tmp_path / "a.fits"
    src.write_bytes(_fits_bytes(100))
    path, fetched = store.ensure(FileSource(str(src)), cache_dir=tmp_path / "c")
    assert fetched
    assert path.name == store.entry_name("file://" + str(src))
    assert open_source(str(src)).cache_key == "file://" + str(src)


# ---------------------------------------------------------------- guard opt-in


def test_private_hosts_need_the_explicit_opt_in(monkeypatch):
    import torchfits.http_util as hu

    monkeypatch.delenv("TORCHFITS_ALLOW_PRIVATE_HOSTS", raising=False)
    with pytest.raises(hu.HttpBlockedError):
        hu._resolve_public_addrs("http://127.0.0.1:9/x.fits")
    monkeypatch.setenv("TORCHFITS_ALLOW_PRIVATE_HOSTS", "1")
    monkeypatch.setattr(hu, "_private_hosts_warned", False)
    with pytest.warns(RuntimeWarning, match="TORCHFITS_ALLOW_PRIVATE_HOSTS"):
        assert hu._resolve_public_addrs("http://127.0.0.1:9/x.fits") == ("127.0.0.1",)
    with pytest.raises(hu.HttpBlockedError):
        hu._resolve_public_addrs("http://0.0.0.0:9/x.fits")  # still blocked
    monkeypatch.setenv("TORCHFITS_ALLOW_PRIVATE_HOSTS", "0")
    with pytest.raises(hu.HttpBlockedError):
        hu._resolve_public_addrs("http://127.0.0.1:9/x.fits")


def test_remote_counters_reach_get_cache_stats(shared):
    from torchfits.cache import get_cache_stats

    store.reset_stats()
    with _serve({"a.fits": _fits_bytes(1000)}):
        remote.resolve_local_path("https://example.test/a.fits")
        remote.resolve_local_path("https://example.test/a.fits")
    stats = get_cache_stats()
    assert stats["remote_fetches"] == 1 and stats["remote_hits"] == 1
    assert stats["remote_bytes_fetched"] == len(_fits_bytes(1000))


def test_cache_stats_report_misses_ttfb_and_per_source_throughput(shared, caplog):
    """Why is an epoch slow? Misses, time to first byte and the
    throughput of each source are in get_cache_stats() and the debug log."""
    import logging

    from torchfits.cache import clear_cache, get_cache_stats

    store.reset_stats()
    bodies = {"a.fits": _fits_bytes(5000), "b.fits": _fits_bytes(9000, fill=3)}
    with _serve(bodies), caplog.at_level(logging.DEBUG, logger="torchfits.cache"):
        remote.resolve_local_path("https://example.test/a.fits?X-Amz-Signature=s3cr3t")
        remote.resolve_local_path("https://user:pw@example.test/b.fits")
        remote.resolve_local_path("https://example.test/a.fits")
    stats = get_cache_stats()
    assert stats["remote_misses"] == 2 and stats["remote_hits"] == 1
    assert stats["remote_fetches"] == 2
    assert 0 < stats["remote_ttfb_seconds"] <= stats["remote_fetch_seconds"]
    total = len(bodies["a.fits"]) + len(bodies["b.fits"])
    assert stats["remote_bytes_fetched"] == total
    # One row per scheme://host, never a path, a credential or a signature.
    row = stats["remote_sources"]["https://example.test"]
    assert set(stats["remote_sources"]) == {"https://example.test"}
    assert row["transfers"] == 2 and row["bytes"] == total
    assert row["bytes_per_second"] > 0 and row["mean_ttfb_seconds"] > 0
    fetched = [r.getMessage() for r in caplog.records if "MB/s" in r.getMessage()]
    assert len(fetched) == 2 and all("first byte" in m for m in fetched)
    assert not any("s3cr3t" in m or "pw@" in m for m in caplog.messages)
    clear_cache()
    cleared = get_cache_stats()
    assert cleared["remote_sources"] == {} and cleared["remote_misses"] == 0


def test_a_hit_does_not_touch_the_per_source_table(shared):
    from torchfits.cache import get_cache_stats

    with _serve({"a.fits": _fits_bytes(1000)}):
        remote.resolve_local_path("https://example.test/a.fits")
        store.reset_stats()
        for _ in range(3):
            remote.resolve_local_path("https://example.test/a.fits")
    stats = get_cache_stats()
    assert stats["remote_hits"] == 3 and stats["remote_misses"] == 0
    assert stats["remote_sources"] == {}


def test_source_labels_keep_only_scheme_and_host():
    assert store.source_label("s3://bucket/key/x.fits") == "s3://bucket"
    assert (
        store.source_label("https://h.example:8443/p?q=1") == "https://h.example:8443"
    )
    assert store.source_label("file:///arc/projects/x.fits") == "file"
    assert store.source_label("/scratch/x.fits") == "file"


def _lock_in_forked_child(entry: str, out) -> None:
    with store.entry_lock(Path(entry)):
        out.put("locked")


def test_forked_child_does_not_inherit_a_held_entry_lock(shared):
    entry = shared / ("0" * 32 + ".fits")
    shared.mkdir(parents=True, exist_ok=True)
    held, release = threading.Event(), threading.Event()

    def holder() -> None:
        with store.entry_lock(entry):
            held.set()
            release.wait(10)

    thread = threading.Thread(target=holder)
    thread.start()
    held.wait(5)
    ctx = mp.get_context("fork")
    out = ctx.Queue()
    child = ctx.Process(target=_lock_in_forked_child, args=(str(entry), out))
    child.start()
    time.sleep(0.3)
    release.set()  # the parent's writer finishes; the child must get the lock
    thread.join(5)
    child.join(30)
    if child.exitcode is None:
        child.kill()
    assert child.exitcode == 0 and out.get(timeout=5) == "locked"


def test_touch_takes_an_entry_path_or_its_str(tmp_path, monkeypatch):
    """touch() marks an entry used by its sidecar's mtime, else by its own
    access time (a bare entry's mtime is its version stamp), given a Path or
    (the warm resolve path) a str."""
    monkeypatch.setattr(store, "_touched", {})
    bare = tmp_path / "bare.fits"
    bare.write_bytes(b"x")
    with_side = tmp_path / "side.fits"
    with_side.write_bytes(b"x")
    side = store.sidecar_path(with_side)
    side.write_text("{}")
    for p in (bare, side, with_side):
        os.utime(p, ns=(0, 0))
    store.touch(str(bare))
    store.touch(with_side)
    assert bare.stat().st_atime_ns > 0
    assert bare.stat().st_mtime_ns == 0  # the version stamp is kept
    assert side.stat().st_mtime_ns > 0
    assert with_side.stat().st_mtime_ns == 0  # the sidecar carries the mark
    os.utime(bare, ns=(0, 0))
    store.touch(str(bare))  # within the interval: no second utime
    assert bare.stat().st_atime_ns == 0


def test_fresh_sidecar_ignores_a_record_of_an_older_copy(tmp_path):
    """A thread's record of the sidecar it wrote counts only while the entry
    is that file: another thread may have fetched the entry again since, and
    a manifest must then record the sidecar on disk."""
    entry = tmp_path / "entry.fits"
    entry.write_bytes(b"a" * 10)
    store._fresh.entry = (str(entry), store._mark_verified(entry), {"size": 10})
    assert store.fresh_sidecar(entry) == {"size": 10}
    assert store.fresh_sidecar(entry) is None  # consumed
    store._fresh.entry = (str(entry), store._mark_verified(entry), {"size": 10})
    entry.unlink()
    entry.write_bytes(b"b" * 20)  # fetched again, elsewhere
    assert store.fresh_sidecar(entry) is None


def test_cli_prune_leaves_the_new_lock_of_another_process(
    shared, monkeypatch, by_mtime
):
    """An old lock without an entry went, and with it the one that another process had
    made and taken in the same moment. Then a third one got it as well."""
    shared.mkdir(parents=True, exist_ok=True)
    entry = shared / "0123456789abcdef0123456789abcdef.fits"
    lock = store.lock_path(entry)
    lock.touch()
    old = time.time() - 2 * 86400
    os.utime(lock, (old, old))
    held, unlink = [], Path.unlink

    def then_another_one(path, missing_ok=False):
        unlink(path, missing_ok=missing_ok)
        if path == lock and not held:
            held.append(store._try_entry_lock(entry))

    monkeypatch.setattr(Path, "unlink", then_another_one)
    assert _cli("cache", "prune") == 0
    assert held and held[0] is not None and lock.exists()
    assert store._try_entry_lock(entry) is None
    store._release(held[0])


def test_cli_prune_dry_run_makes_no_file(shared, by_mtime):
    shared.mkdir(parents=True, exist_ok=True)
    partial = shared / "0123456789abcdef0123456789abcdef.fits.partial"
    partial.write_bytes(b"x")
    old = time.time() - 2 * 86400
    os.utime(partial, (old, old))
    before = {item.name for item in shared.iterdir()}
    assert _cli("cache", "prune", "--dry-run") == 0
    assert {item.name for item in shared.iterdir()} == before
    assert _cli("cache", "prune") == 0
    assert (
        not partial.exists() and not store.lock_path(partial.with_suffix("")).exists()
    )


def test_cli_prune_of_many_old_locks_takes_no_quadratic_time(shared, by_mtime):
    """Each one was compared with the names of all others: 8,000 took 6 seconds."""

    def seconds(count: int) -> float:
        for n in range(count):
            lock = shared / f".{n:032x}.fits.lock"
            lock.touch()
            os.utime(lock, (0, 0))
        # What other programs do on the machine does not count.
        begin = time.process_time()
        assert _cli("cache", "prune") == 0
        assert not any(shared.iterdir())
        return time.process_time() - begin

    shared.mkdir(parents=True, exist_ok=True)
    assert min(seconds(4000) for _ in range(2)) < 8 * min(seconds(1000) for _ in "ab")
