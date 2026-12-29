"""Fault injection against real servers and processes.

A fault-injecting HTTP server (``_fault_http_server.py``, out of process) and,
when available, a local MinIO (``minio`` on PATH, ``$MINIO_BINARY``, or
``pixi exec -s minio-server``) drive truncated bodies, dropped connections,
throttling, 5xx/429, bad credentials, a full cache disk, concurrent writer
processes and ``kill -9`` at every step of a transfer. The invariant: never a
corrupt or partial cache entry -- a typed error or a successful retry.
"""

from __future__ import annotations

import datetime
import hashlib
import hmac
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import textwrap
import threading
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import pytest

import _fault_http_server as fault
import torchfits
from torchfits import _cache_store as store
from torchfits._sources import base as source_base
from torchfits.cache import CacheFullError
from torchfits.data import remote

pytestmark = [
    pytest.mark.skipif(
        sys.platform == "win32" or remote._fcntl is None, reason="POSIX processes"
    ),
    pytest.mark.filterwarnings("ignore:TORCHFITS_ALLOW_PRIVATE_HOSTS:RuntimeWarning"),
]

# Child processes take the torchfits that this one has: src/, or an installed wheel.
SRC = str(Path(torchfits.__file__).resolve().parents[1])


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    root = tmp_path_factory.mktemp("fault-server")
    proc, port, log = fault.start(root)
    yield f"http://127.0.0.1:{port}", log
    proc.kill()
    proc.wait()


@pytest.fixture
def cache(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "cache"
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(root))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    # The documented test-only opt-in, not a patched guard.
    monkeypatch.setenv("TORCHFITS_ALLOW_PRIVATE_HOSTS", "1")
    monkeypatch.setattr(source_base, "sleep", lambda s: None)
    return root


def _hits(log: Path, path: str) -> list[dict]:
    return [h for h in fault.hits(log) if h["path"] == path]


def _assert_clean(root: Path) -> None:
    """Every entry in *root* is complete; no partial transfer is left."""
    assert [p.name for p in root.glob("*.partial*")] == []
    for entry in root.iterdir():
        if store.is_entry_name(entry.name):
            store.verify_fits_payload(entry, framed=True)


def _client(code: str, cache_root: Path, extra_env: dict | None = None):
    script = textwrap.dedent(
        """
        import sys
        sys.path.insert(0, {src!r})
        from torchfits import _cache_store as store
        from torchfits.data import remote
        """
    ).format(src=SRC) + textwrap.dedent(code)
    env = {
        **os.environ,
        "TORCHFITS_REMOTE_CACHE": str(cache_root),
        "TORCHFITS_LOCAL_CACHE": "off",
        "PYTHONNOUSERSITE": "1",
        **(extra_env or {}),
    }
    return subprocess.Popen(
        [sys.executable, "-c", script],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


# ------------------------------------------------------------------ HTTP


def test_dropped_connection_is_resumed_with_if_range(server, cache):
    base, log = server
    url = f"{base}/drop.fits?k=1&size=60000&drop=25000&times=1"
    local = Path(remote.resolve_local_path(url))
    assert local.read_bytes() == fault.fits_bytes(60000)
    hits = _hits(log, "/drop.fits")
    assert len(hits) == 2
    assert hits[1]["range"] == "bytes=25000-" and hits[1]["if_range"] == fault.ETAG
    _assert_clean(cache)


def test_5xx_and_429_with_retry_after_are_retried(server, cache):
    base, log = server
    for code in (503, 429):
        url = f"{base}/s{code}.fits?k=2&status={code}&times=2&retry_after=0"
        assert Path(remote.resolve_local_path(url)).read_bytes() == (
            fault.fits_bytes(20000)
        )
        assert len(_hits(log, f"/s{code}.fits")) == 3
    _assert_clean(cache)


def test_persistent_throttling_gives_a_typed_error_and_no_entry(server, cache):
    base, log = server
    url = f"{base}/always429.fits?k=3&status=429&times=-1"
    with pytest.raises(source_base.TransientFetchError, match="HTTP 429"):
        remote.resolve_local_path(url)
    assert len(_hits(log, "/always429.fits")) == 1 + source_base.fetch_retries()
    assert not remote.cache_path_for_url(url).exists()
    _assert_clean(cache)


def test_truncated_connection_close_body_is_never_cached(server, cache):
    base, _log = server
    url = f"{base}/cut.fits?k=4&size=60000&nolen=1&drop=30000&times=-1"
    with pytest.raises(OSError, match="incomplete FITS download"):
        remote.resolve_local_path(url)
    assert not remote.cache_path_for_url(url).exists()
    _assert_clean(cache)


def test_concurrent_processes_fetch_once_per_node(server, cache):
    base, log = server
    url = f"{base}/shared.fits?k=5&size=200000&rate=2000000"
    procs = [
        _client(f"print(remote.resolve_local_path({url!r}))", cache) for _ in range(4)
    ]
    outs = [p.communicate(timeout=60) for p in procs]
    assert all(p.returncode == 0 for p in procs), [o[1][-500:] for o in outs]
    paths = {o[0].decode().strip() for o in outs}
    assert len(paths) == 1
    assert Path(paths.pop()).read_bytes() == fault.fits_bytes(200000)
    assert len(_hits(log, "/shared.fits")) == 1
    _assert_clean(cache)


def test_concurrent_threads_under_a_budget_leave_only_whole_entries(
    server, cache, monkeypatch
):
    base, _log = server
    one = len(fault.fits_bytes(30000))
    monkeypatch.setenv("TORCHFITS_CACHE_MAX_BYTES", str(4 * one))
    urls = [f"{base}/b{i}.fits?k=6&size=30000" for i in range(12)]
    errors: list[BaseException] = []

    def worker(chunk: list[str]) -> None:
        try:
            for u in chunk:
                Path(remote.resolve_local_path(u)).stat()
        except FileNotFoundError:
            pass  # evicted by a peer between resolve and stat: allowed
        except BaseException as exc:  # noqa: BLE001 - recorded
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(urls[i::4],)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert errors == []
    assert store.tier_usage(store.tiers()[0]) <= 4 * one + one  # one in flight
    _assert_clean(cache)


def test_kill_9_mid_transfer_leaves_a_resumable_partial(server, cache):
    base, log = server
    # Bodies are read in 1 MiB slices: the partial grows once per slice.
    url = f"{base}/slow.fits?k=7&size=3000000&rate=2000000"
    proc = _client(f"remote.resolve_local_path({url!r})", cache)
    dest = remote.cache_path_for_url(url)
    partial = store.partial_path(dest)
    deadline = time.monotonic() + 30
    while not (partial.exists() and partial.stat().st_size >= 1 << 20):
        assert time.monotonic() < deadline and proc.poll() is None
        time.sleep(0.02)
    os.kill(proc.pid, signal.SIGKILL)
    proc.wait()
    assert not dest.exists()
    local = Path(remote.resolve_local_path(url))
    assert local.read_bytes() == fault.fits_bytes(3000000)
    resumed = [h for h in fault.hits(log) if h["path"] == "/slow.fits"][-1]
    assert resumed["range"] is not None and resumed["if_range"] == fault.ETAG
    _assert_clean(cache)


@pytest.mark.parametrize("stage", ["promote", "promote-large", "sidecar"])
def test_kill_9_around_promotion_never_leaves_a_corrupt_entry(server, cache, stage):
    base, log = server
    # "promote-large" is past RESUME_MIN_BYTES: its validators are on disk.
    size = 1_200_000 if stage == "promote-large" else 50000
    url = f"{base}/promote-{stage}.fits?k=8&size={size}"
    if stage.startswith("promote"):
        hook = """
        import os, signal
        real = os.replace
        def replace(source, target):
            if not str(target).endswith(".json"):
                os.kill(os.getpid(), signal.SIGKILL)
            return real(source, target)
        os.replace = replace
        """
    else:
        hook = """
        import os, signal
        store.write_sidecar = lambda *a, **k: os.kill(os.getpid(), signal.SIGKILL)
        """
    proc = _client(
        textwrap.dedent(hook) + f"\nremote.resolve_local_path({url!r})\n", cache
    )
    proc.communicate(timeout=60)
    assert proc.returncode == -signal.SIGKILL
    dest = remote.cache_path_for_url(url)
    if stage.startswith("promote"):
        assert not dest.exists()
        assert store.partial_path(dest).stat().st_size == len(fault.fits_bytes(size))
    else:
        assert dest.exists() and not store.sidecar_path(dest).exists()
    before = len(_hits(log, f"/promote-{stage}.fits"))
    local = Path(remote.resolve_local_path(url))
    assert local.read_bytes() == fault.fits_bytes(size)
    after = _hits(log, f"/promote-{stage}.fits")
    if stage == "sidecar":
        assert len(after) == before  # the promoted entry is whole: served
    elif stage == "promote-large":
        # The complete partial's resume offset is past the end (416), so the
        # transfer restarts cleanly.
        assert after[-2]["range"] == f"bytes={len(fault.fits_bytes(size))}-"
        assert after[-1]["range"] is None
    else:
        # A small body records no resume validators before it fails, so the
        # killed process's partial cannot be trusted: it is discarded and the
        # transfer restarts cleanly (one plain GET).
        assert len(after) == before + 1
        assert after[-1]["range"] is None
    _assert_clean(cache)


def test_cache_disk_full_raises_cache_full_and_leaves_nothing(server, cache):
    base, _log = server
    url = f"{base}/big.fits?k=9&size=400000"
    code = """
    import atexit, resource, signal
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    limits = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (100_000, limits[1]))
    # Lift the limit again before exit: a coverage build dumps its .gcda
    # files then, and a file cut short at the limit corrupts them.
    atexit.register(resource.setrlimit, resource.RLIMIT_FSIZE, limits)
    from torchfits.cache import CacheFullError
    try:
        remote.resolve_local_path({url!r})
    except CacheFullError as exc:
        print("CacheFullError", exc.errno)
    """.format(url=url)
    proc = _client(code, cache)
    out, err = proc.communicate(timeout=60)
    assert proc.returncode == 0, err.decode()[-800:]
    assert out.decode().startswith("CacheFullError"), out
    assert not remote.cache_path_for_url(url).exists()
    _assert_clean(cache)
    assert issubclass(CacheFullError, OSError)


# ------------------------------------------------------------------ MinIO

MINIO_USER = "torchfitsadmin"
MINIO_PASSWORD = "torchfits-secret-pw"


def _minio_binary() -> str | None:
    exe = os.environ.get("MINIO_BINARY") or shutil.which("minio")
    if exe:
        return exe
    pixi = shutil.which("pixi") or str(Path.home() / ".pixi" / "bin" / "pixi")
    if not Path(pixi).exists():
        return None
    try:
        out = subprocess.run(
            [pixi, "exec", "-s", "minio-server", "which", "minio"],
            capture_output=True,
            timeout=300,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    path = out.stdout.decode().strip().splitlines()[-1:] or [""]
    return path[0] if path[0] and Path(path[0]).exists() else None


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _sigv4_put_bucket(endpoint: str, bucket: str) -> None:
    """Create a bucket with a hand-signed request (no AWS SDK needed)."""
    host = urlsplit(endpoint).netloc
    now = datetime.datetime.now(datetime.timezone.utc)
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    day = now.strftime("%Y%m%d")
    region = "us-east-1"
    empty = hashlib.sha256(b"").hexdigest()
    signed = "host;x-amz-content-sha256;x-amz-date"
    canonical = (
        f"PUT\n/{bucket}\n\nhost:{host}\nx-amz-content-sha256:{empty}\n"
        f"x-amz-date:{amz_date}\n\n{signed}\n{empty}"
    )
    scope = f"{day}/{region}/s3/aws4_request"
    to_sign = (
        f"AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n"
        f"{hashlib.sha256(canonical.encode()).hexdigest()}"
    )
    key = ("AWS4" + MINIO_PASSWORD).encode()
    for part in (day, region, "s3", "aws4_request"):
        key = hmac.new(key, part.encode(), hashlib.sha256).digest()
    signature = hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()
    request = urllib.request.Request(
        f"{endpoint}/{bucket}",
        method="PUT",
        headers={
            "x-amz-date": amz_date,
            "x-amz-content-sha256": empty,
            "Authorization": (
                f"AWS4-HMAC-SHA256 Credential={MINIO_USER}/{scope}, "
                f"SignedHeaders={signed}, Signature={signature}"
            ),
        },
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    opener.open(request, timeout=10).close()


@pytest.fixture(scope="module")
def minio(tmp_path_factory):
    pytest.importorskip("obstore")
    exe = _minio_binary()
    if exe is None:
        pytest.skip("minio server not available")
    data = tmp_path_factory.mktemp("minio-data")
    port = _free_port()
    proc = subprocess.Popen(
        [
            exe,
            "server",
            "--quiet",
            "--address",
            f"127.0.0.1:{port}",
            "--console-address",
            f"127.0.0.1:{_free_port()}",
            str(data),
        ],
        env={
            **os.environ,
            "MINIO_ROOT_USER": MINIO_USER,
            "MINIO_ROOT_PASSWORD": MINIO_PASSWORD,
        },
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    endpoint = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 60
    while True:
        try:
            _sigv4_put_bucket(endpoint, "torchfits")
            break
        except OSError:
            if proc.poll() is not None or time.monotonic() > deadline:
                proc.kill()
                pytest.skip("minio server did not start")
            time.sleep(0.2)
    yield endpoint
    proc.kill()
    proc.wait()


@pytest.fixture
def s3(minio, cache, monkeypatch):
    for name, value in {
        "AWS_ENDPOINT_URL": minio,
        "AWS_ACCESS_KEY_ID": MINIO_USER,
        "AWS_SECRET_ACCESS_KEY": MINIO_PASSWORD,
        "AWS_REGION": "us-east-1",
        "AWS_ALLOW_HTTP": "true",
    }.items():
        monkeypatch.setenv(name, value)
    for name in ("AWS_SESSION_TOKEN", "AWS_PROFILE", "AWS_SKIP_SIGNATURE"):
        monkeypatch.delenv(name, raising=False)
    import obstore

    from torchfits._sources.objstore import _store_for

    def put(key: str, body: bytes) -> str:
        obstore.put(_store_for("s3", "torchfits"), key, body)
        return f"s3://torchfits/{key}"

    return put


def test_s3_objects_reach_datasets_and_stage(s3, cache, monkeypatch):
    import torchfits
    from torchfits._sources import objstore

    monkeypatch.setattr(objstore, "PARALLEL_MIN_BYTES", 64 * 1024)
    monkeypatch.setattr(objstore, "PART_BYTES", 40 * 1024)
    big = fault.fits_bytes(300_000)
    url = s3("deep/big.fits", big)
    local = Path(remote.resolve_local_path(url))
    assert local.read_bytes() == big
    meta = store.read_sidecar(local)
    # The entry says which server it is from.
    server = os.environ["AWS_ENDPOINT_URL"]
    assert meta["uri"] == f"s3+{server}/torchfits/deep/big.fits"
    assert meta["version"]["size"] == len(big)
    small = {f"tiles/t{i}.fits": fault.fits_bytes(3000 + i) for i in range(12)}
    urls = [s3(k, v) for k, v in small.items()]
    staged = torchfits.stage(urls, workers=6)
    for (key, body), u in zip(small.items(), urls):
        assert Path(staged.mapping[u]).read_bytes() == body
    _assert_clean(cache)


def test_open_of_an_object_store_url_reads_the_cached_copy(s3, cache):
    # torchfits.open("s3://...") raised "FITS file not found": CFITSIO has no
    # object-store driver. The HDUList now opens the whole-file cache entry.
    import torchfits

    body = fault.fits_bytes(5000)
    url = s3("open/x.fits", body)
    with torchfits.open(url) as hdul:
        assert len(hdul) == 1
        assert hdul[0].header["NAXIS1"] == 5000
        pixels = hdul[0].to_tensor().numpy()
    assert pixels.tobytes() == body[2880 : 2880 + 5000]
    local = Path(remote.resolve_local_path(url))
    assert local.read_bytes() == body
    _assert_clean(cache)


def test_s3_partial_download_resumes_against_the_same_etag(s3, cache):
    import json as _json

    from torchfits._sources import ObjectStoreSource

    body = fault.fits_bytes(100_000)
    url = s3("resume.fits", body)
    source = ObjectStoreSource(url)
    version = source.stat()
    dest = remote.cache_path_for_url(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = store.partial_path(dest)
    tmp.write_bytes(body[:30_000])
    Path(str(tmp) + ".meta").write_text(_json.dumps({"etag": version.tag}))
    seen: list[int] = []
    source.download(tmp, progress=seen.append)
    assert tmp.read_bytes() == body and seen[0] == 30_000


def test_s3_object_replaced_mid_fetch_restarts_on_the_new_version(
    s3, cache, monkeypatch
):
    from torchfits._sources import objstore

    monkeypatch.setattr(objstore, "PARALLEL_MIN_BYTES", 64 * 1024)
    monkeypatch.setattr(objstore, "PART_BYTES", 32 * 1024)
    monkeypatch.setattr(objstore, "STREAMS", 2)
    old, new = fault.fits_bytes(200_000), fault.fits_bytes(210_000)
    url = s3("moving.fits", old)
    import obstore

    calls = {"n": 0}
    real_get = obstore.get

    def get(store_, key, options=None):
        calls["n"] += 1
        if calls["n"] == 2:
            obstore.put(store_, key, new)  # replaced between parts
        return real_get(store_, key, options=options)

    monkeypatch.setattr(obstore, "get", get)
    local = Path(remote.resolve_local_path(url))
    assert local.read_bytes() == new
    assert calls["n"] > 2  # the stale parts were refused and refetched
    _assert_clean(cache)


def test_s3_bad_or_expired_credentials_are_a_typed_error(s3, cache, monkeypatch):
    url = s3("private.fits", fault.fits_bytes(1000))
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "expired-or-wrong-secret-0000")
    with pytest.raises(PermissionError) as info:
        remote.resolve_local_path(url)
    text = str(info.value) + "".join(getattr(info.value, "__notes__", []))
    assert "expired-or-wrong-secret-0000" not in text
    assert MINIO_PASSWORD not in text
    assert not remote.cache_path_for_url(url).exists()
    _assert_clean(cache)


def test_s3_missing_object_is_file_not_found(s3, cache):
    with pytest.raises(FileNotFoundError, match="s3://torchfits/nope.fits"):
        remote.resolve_local_path("s3://torchfits/nope.fits")
    _assert_clean(cache)


def test_manifest_of_a_mixed_stage_carries_no_secrets(s3, server, cache, tmp_path):
    import torchfits

    base, _log = server
    secret_url = (
        f"{base}/signed.fits?k=10&X-Amz-Signature=supersecretsig&"
        "X-Amz-Credential=AKIAFAKEKEY"
    )
    urls = [s3("m/a.fits", fault.fits_bytes(1000)), secret_url]
    manifest = tmp_path / "manifest.json"
    torchfits.stage(urls, manifest=manifest)
    text = manifest.read_text()
    assert "supersecretsig" not in text and "AKIAFAKEKEY" not in text
    assert MINIO_PASSWORD not in text
    doc = json.loads(text)
    assert {e["source"] for e in doc["entries"]} >= {"s3://torchfits/m/a.fits"}
    for path in cache.rglob("*"):
        assert "supersecretsig" not in path.name
        if path.is_file() and path.name.endswith(".json"):
            assert "supersecretsig" not in path.read_text()


def test_filesystems_without_flock_degrade_to_lock_free_fetches(
    server, cache, tmp_path, monkeypatch
):
    """Lustre ``noflock`` / NFSv3 without lockd answer flock with ENOLCK or
    ENOSYS: fetches and range reads must still work (review M6)."""
    import errno
    import fcntl

    from torchfits._io_engine.range_cache import RangeCache
    from torchfits._io_engine.range_fetch import HttpRangeSource

    real = fcntl.flock

    def no_flock(fd, op):
        if op & fcntl.LOCK_UN:
            return real(fd, op)
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(fcntl, "flock", no_flock)
    monkeypatch.setattr(store, "_lockless_dirs", set())
    base, _log = server
    url = f"{base}/noflock.fits?k=40&size=50000"
    local = Path(remote.resolve_local_path(url))
    assert local.read_bytes() == fault.fits_bytes(50000)
    assert str(local.parent) in store._lockless_dirs
    assert ".partial" in store.partial_path(local).name
    assert store.partial_path(local) != store.partial_path(local.with_name("x"))
    _assert_clean(cache)
    entry = RangeCache(tmp_path / "rc", budget=1 << 30).entry(
        HttpRangeSource(f"{base}/noflock2.fits?k=41&size=50000")
    )
    entry.open(stream=True)  # this server answers open-ended ranges only
    assert entry.read(0, 9) == b"SIMPLE  ="
    entry.close_stream()


def test_a_lock_held_too_long_is_a_clear_error(cache, monkeypatch):
    """A holder that never lets go surfaces as TimeoutError naming the lock
    file instead of a silent hang (review LOW)."""
    entry = cache / ("1" * 32 + ".fits")
    cache.mkdir(parents=True, exist_ok=True)
    holder = _client(
        f"""
        import time
        from pathlib import Path
        held = store.acquire_entry_lock(Path({str(entry)!r}))
        print("held", flush=True)
        time.sleep(30)
        """,
        cache,
    )
    try:
        assert holder.stdout.readline().strip() == b"held"
        monkeypatch.setenv("TORCHFITS_LOCK_TIMEOUT", "0.3")
        t0 = time.monotonic()
        with pytest.raises(TimeoutError, match="TORCHFITS_LOCK_TIMEOUT") as info:
            store.acquire_entry_lock(entry)
        assert str(store.lock_path(entry)) in str(info.value)
        assert time.monotonic() - t0 < 5
    finally:
        holder.kill()
        holder.wait()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_forked_child_does_not_keep_its_parents_cache_lock(cache):
    """A DataLoader worker forked while a prefetch held an entry lock must
    not hold that lock after the parent is gone (review LOW)."""
    entry = cache / ("2" * 32 + ".fits")
    cache.mkdir(parents=True, exist_ok=True)
    parent = _client(
        f"""
        import os, sys, time
        from pathlib import Path
        held = store.acquire_entry_lock(Path({str(entry)!r}))
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:  # the "worker": outlives the parent
            os.close(r)
            os.write(w, b"x")
            time.sleep(30)
            os._exit(0)
        os.close(w)
        os.read(r, 1)
        print(pid, flush=True)
        time.sleep(30)
        """,
        cache,
    )
    child = int(parent.stdout.readline())
    try:
        parent.kill()  # kill -9 while "fetching"
        parent.wait()
        fd = store._try_entry_lock(entry)
        assert fd is not None, "the forked child still holds the parent's lock"
        store._release(fd)
    finally:
        try:
            os.kill(child, signal.SIGKILL)
        except ProcessLookupError:
            pass


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="looks into /proc")
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_a_forked_child_does_not_share_a_lock_that_its_parent_waits_for(cache):
    """The parent gets the lock later, and frees it. The child had the same open file,
    and waited for itself when it wanted the lock."""
    import fcntl

    entry = cache / ("3" * 32 + ".fits")
    cache.mkdir(parents=True, exist_ok=True)
    path = store.lock_path(entry)
    other = os.open(path, os.O_CREAT | os.O_RDWR)
    fcntl.flock(other, fcntl.LOCK_EX)
    waits = threading.Thread(target=lambda: store.acquire_entry_lock(entry).release())
    waits.start()
    end = time.monotonic() + 10
    while not source_base._lock_files and time.monotonic() < end:
        time.sleep(0.001)
    child = os.fork()
    if child == 0:
        links = [f"/proc/self/fd/{fd}" for fd in os.listdir("/proc/self/fd")]
        links = [os.readlink(link) for link in links if os.path.lexists(link)]
        # The one of this test is still there, and no other.
        os._exit(sum(link == str(path) for link in links))
    _child, status = os.waitpid(child, 0)
    os.close(other)
    waits.join(10)
    assert os.waitstatus_to_exitcode(status) == 1
    assert not waits.is_alive() and not source_base._lock_files


# ------------------------------------------------------- object-store reads


def test_every_read_api_accepts_object_store_urls(s3, cache, tmp_path, monkeypatch):
    """read / read_subset / read_header / table reads / scans of s3:// URLs go
    through the partial-read engine, bit-identical to local."""
    import numpy as np

    import torchfits
    from torchfits._io_engine import range_cache

    monkeypatch.setenv("TORCHFITS_RANGE_CACHE", str(tmp_path / "ranges"))
    rng = np.random.default_rng(3)
    image = rng.standard_normal((600, 800)).astype(np.float32)
    plain = tmp_path / "plain.fits"
    torchfits.write(str(plain), image, overwrite=True)
    rice = tmp_path / "rice.fits"
    torchfits.write(str(rice), image, compress="RICE", overwrite=True)
    table = {
        "A": np.arange(50_000, dtype=np.int32),
        "B": rng.standard_normal(50_000),
        "C": rng.standard_normal((50_000, 4)).astype(np.float32),
    }
    tab = tmp_path / "tab.fits"
    torchfits.write(str(tab), table, overwrite=True)
    urls = {p.name: s3(f"reads/{p.name}", p.read_bytes()) for p in (plain, rice, tab)}

    range_cache.range_cache_stats(reset=True)
    got = torchfits.read(urls["plain.fits"])
    np.testing.assert_array_equal(np.asarray(got), image)
    assert torchfits.read_header(urls["plain.fits"])["NAXIS1"] == 800
    for local in (plain, rice):  # RICE of floats is quantized: compare locally
        hdu = 0 if local is plain else 1
        cut = torchfits.read_subset(urls[local.name], hdu, 100, 50, 228, 178)
        want = torchfits.read_subset(str(local), hdu, 100, 50, 228, 178)
        np.testing.assert_array_equal(np.asarray(cut), np.asarray(want))
    before = range_cache.range_cache_stats()["bytes_fetched"]
    torchfits.read_subset(urls["rice.fits"], 1, 600, 500, 664, 564)
    assert (
        range_cache.range_cache_stats()["bytes_fetched"] - before
        < rice.stat().st_size / 4
    )
    cols = torchfits.table.read(urls["tab.fits"], hdu=1, columns=["A", "C"])
    np.testing.assert_array_equal(cols["A"].to_numpy(), table["A"])
    rows = torchfits.read(
        urls["tab.fits"], hdu=1, mode="table", start_row=101, num_rows=10
    )
    np.testing.assert_array_equal(np.asarray(rows["B"]), table["B"][100:110])
    total = sum(
        len(batch["A"])
        for batch in torchfits.table.scan(urls["tab.fits"], hdu=1, columns=["A"])
    )
    assert total == 50_000
    # Nothing went through the whole-file cache.
    assert not any(store.is_entry_name(p.name) for p in cache.glob("*"))


def test_object_store_read_errors_are_typed(s3, cache, tmp_path, monkeypatch):
    import torchfits

    monkeypatch.setenv("TORCHFITS_RANGE_CACHE", str(tmp_path / "ranges"))
    with pytest.raises(FileNotFoundError, match="s3://torchfits/none.fits"):
        torchfits.read("s3://torchfits/none.fits")
    url = s3("auth.fits", fault.fits_bytes(1000))
    # Smaller than the validating probe: the range is clamped to the object.
    assert torchfits.read(url).shape == (1000,)
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE", str(tmp_path / "ranges-2"))
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "expired-or-wrong-secret-0000")
    with pytest.raises(PermissionError) as info:
        torchfits.read_header(url)
    assert "expired-or-wrong-secret-0000" not in str(info.value)


def test_an_object_replaced_between_reads_is_read_as_the_new_version(
    s3, cache, tmp_path, monkeypatch
):
    import numpy as np

    import torchfits
    from torchfits._io_engine import range_cache

    monkeypatch.setenv("TORCHFITS_RANGE_CACHE", str(tmp_path / "ranges"))
    monkeypatch.setattr(range_cache, "range_cache_ttl", lambda: 0.0)
    a = np.zeros((300, 300), dtype=np.int16)
    b = np.ones((300, 300), dtype=np.int16)
    pa, pb = tmp_path / "a.fits", tmp_path / "b.fits"
    torchfits.write(str(pa), a, overwrite=True)
    torchfits.write(str(pb), b, overwrite=True)
    url = s3("moving-read.fits", pa.read_bytes())
    np.testing.assert_array_equal(
        np.asarray(torchfits.read_subset(url, 0, 0, 0, 5, 5)), a[:5, :5]
    )
    s3("moving-read.fits", pb.read_bytes())
    np.testing.assert_array_equal(
        np.asarray(torchfits.read_subset(url, 0, 0, 0, 5, 5)), b[:5, :5]
    )


def test_vospace_urls_are_read_through_the_remote_cache(cache, tmp_path, monkeypatch):
    """VOSpace has no ranged transport worth using here (each vos range is a
    transfer negotiation): read APIs fetch the file once into the cache."""
    import sys
    import types

    import numpy as np

    import torchfits

    image = np.arange(120 * 90, dtype=np.int32).reshape(120, 90)
    src = tmp_path / "v.fits"
    torchfits.write(str(src), image, overwrite=True)
    copies: list[str] = []

    class Client:
        def copy(self, uri, dest):
            copies.append(uri)
            Path(dest).write_bytes(src.read_bytes())

    fake = types.ModuleType("vos")
    fake.Client = Client  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vos", fake)
    url = "vos:alice/data/v.fits"
    np.testing.assert_array_equal(np.asarray(torchfits.read(url)), image)
    assert torchfits.read_header(url)["NAXIS1"] == 90
    cut = torchfits.read_subset(url, 0, 10, 20, 30, 40)
    np.testing.assert_array_equal(np.asarray(cut), image[20:40, 10:30])
    assert len(copies) == 1


def test_warm_epochs_trust_verified_entries_and_survive_their_removal(
    server, cache, monkeypatch
):
    """Warm epochs: neither the look-ahead prefetch nor the resolve stats a
    verified entry (only its directory, once a second); an entry removed
    between the resolve and the read is fetched again by the dataset
    (item 4)."""
    import numpy as np

    from torchfits.data import FitsImageDataset

    base, log = server
    urls = [f"{base}/warm{i}.fits?k=60&size={3000 + i}" for i in range(4)]
    ds = FitsImageDataset(urls, hdu=0, return_label=False)
    first = [ds[i] for i in range(4)]
    hits = len(fault.hits(log))
    entry = Path(remote.cache_path_for_url(urls[2]))

    stats: list[str] = []
    real_stat = os.stat

    def counting_stat(path, *args, **kwargs):
        stats.append(os.fspath(path))
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(store, "_DIR_RECHECK_S", 3600.0)
    [ds[i] for i in range(4)]  # the prefetch learns the directory signature
    monkeypatch.setattr(os, "stat", counting_stat)
    again = [ds[i] for i in range(4)]
    monkeypatch.setattr(os, "stat", real_stat)
    assert not any(p.endswith(entry.name) for p in stats), stats
    for a, b in zip(first, again):
        assert torch_equal(a, b)
    assert len(fault.hits(log)) == hits  # nothing fetched

    from torchfits.data import datasets as _datasets

    real_resolve = _datasets._quiet_cached_path
    evicted: list[str] = []

    def resolve_then_evict(path, cache_dir=None):
        local = real_resolve(path, cache_dir)
        if local is not None and not evicted and path == urls[2]:
            evicted.append(local)
            Path(local).unlink()  # another process evicts it right here
        return local

    monkeypatch.setattr(_datasets, "_quiet_cached_path", resolve_then_evict)
    got = ds[2]
    assert evicted
    assert torch_equal(got, first[2])
    assert len(fault.hits(log)) == hits + 1
    assert np.asarray(got).shape[-1] == 3002


def test_a_verified_entry_cut_in_place_is_fetched_again(server, cache, monkeypatch):
    """A cached copy cut short in place keeps its directory's signature, so
    warm epochs still trust it. The dataset's read raises TruncatedFITSError
    on it, and the dataset drops the copy and fetches it again, as it does
    for a copy that vanished. Before the fix, every later read of the item
    raised TruncatedFITSError (GitHub #298)."""
    from torchfits.data import FitsImageDataset

    base, log = server
    urls = [f"{base}/cut{i}.fits?k=61&size={3000 + i}" for i in range(3)]
    ds = FitsImageDataset(urls, hdu=0, return_label=False)
    first = [ds[i] for i in range(3)]
    monkeypatch.setattr(store, "_DIR_RECHECK_S", 3600.0)
    [ds[i] for i in range(3)]  # warm: the directory signature is learned
    hits = len(fault.hits(log))
    entry = Path(remote.cache_path_for_url(urls[1]))
    assert entry.stat().st_size == 3 * 2880
    with entry.open("r+b") as handle:
        handle.truncate(2880 + 1000)  # inside the data, in place
    assert store.quietly_verified(entry)  # its directory did not change

    assert torch_equal(ds[1], first[1])
    assert len(fault.hits(log)) == hits + 1
    assert entry.stat().st_size == 3 * 2880
    assert torch_equal(ds[1], first[1])
    assert len(fault.hits(log)) == hits + 1  # trusted again, not fetched


def torch_equal(a, b) -> bool:
    import torch

    return bool(torch.equal(a, b))
