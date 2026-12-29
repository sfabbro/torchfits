"""The byte-source interface behind the remote cache (``torchfits._sources``).

Filesystem copies (sequential, parallel, resumed, changed underneath), URI
dispatch, secret-free cache keys, and the lazy ``obstore`` import. HTTP is
covered by ``test_remote_resume.py``; object stores against a real MinIO by
``test_remote_faults.py``.
"""

from __future__ import annotations

import builtins
import json
import os
from pathlib import Path

import pytest

from torchfits import _cache_store
from torchfits._sources import (
    FileSource,
    HttpSource,
    ObjectStoreSource,
    VosSource,
    canonical_cache_key,
    open_source,
    redact_uri,
)
from torchfits._sources import fs as fs_source
from torchfits._sources.base import (
    TransientFetchError,
    is_transient,
    parse_retry_after,
    scrub_secrets,
)


def _fits_bytes(n_bytes: int) -> bytes:
    cards = [
        "SIMPLE  =                    T",
        "BITPIX  =                    8",
        "NAXIS   =                    1",
        f"NAXIS1  = {n_bytes:20d}",
        "END",
    ]
    header = "".join(c.ljust(80) for c in cards).ljust(2880).encode("ascii")
    data = bytes((i * 7) % 251 for i in range(n_bytes))
    return header + data + b"\0" * (-n_bytes % 2880)


@pytest.mark.parametrize(
    ("uri", "kind"),
    [
        ("https://h.example/a.fits", HttpSource),
        ("http://h.example/a.fits", HttpSource),
        ("vos:alice/a.fits", VosSource),
        ("vault:alice/a.fits", VosSource),
        ("s3://bucket/key/a.fits", ObjectStoreSource),
        ("s3a://bucket/a.fits", ObjectStoreSource),
        ("gs://bucket/a.fits", ObjectStoreSource),
        ("az://container/a.fits", ObjectStoreSource),
        ("/arc/projects/x/a.fits", FileSource),
        ("file:///arc/projects/x/a.fits", FileSource),
    ],
)
def test_open_source_dispatch(uri, kind):
    assert isinstance(open_source(uri), kind)


@pytest.mark.parametrize(
    ("uri", "kind"),
    [
        (" https://example.com/a.fits", HttpSource),
        ("\thttp://example.com/a.fits\n", HttpSource),
        (" s3://bucket/a.fits", ObjectStoreSource),
        (" vos:alice/a.fits", VosSource),
    ],
)
def test_open_source_strips_whitespace_around_a_url(uri, kind):
    """``" https://example.com/a.fits"`` raised UnsupportedURLSchemeError for
    scheme 'https': the whitespace is not part of the URL."""
    source = open_source(uri)
    assert isinstance(source, kind)
    assert source.uri == uri.strip()


def test_s3a_and_s3_share_one_cache_key():
    assert open_source("s3a://b/k.fits").cache_key == "s3://b/k.fits"
    assert open_source("s3://b/k.fits").cache_key == "s3://b/k.fits"


def test_object_store_version_id_selects_the_version(tmp_path, monkeypatch):
    """``s3://bucket/data.fits?versionId=7`` downloaded the latest object
    (b'LATE'): get was called on data.fits with ``{'range': (0, 33554432)}``
    and no version id, under the cache key of the unversioned URL."""
    import sys
    import types

    calls: list[tuple[str, dict]] = []

    class Result:
        def __init__(self, options):
            body = b"SEVN" if options.get("version") == "7" else b"LATE"
            self.meta = {"size": 4, "e_tag": "etag-" + body.decode()}
            self.body = b"" if options.get("head") else body

        def bytes(self):
            return self.body

        def stream(self, min_chunk_size=1):
            yield self.body

    def get(store, key, options=None):
        calls.append((key, dict(options or {})))
        return Result(options or {})

    def latest_only(*args, **kwargs):
        raise AssertionError("head/get_range cannot select a version")

    fake = types.ModuleType("obstore")
    fake.get = get  # type: ignore[attr-defined]
    fake.head = latest_only  # type: ignore[attr-defined]
    fake.get_range = latest_only  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "obstore", fake)
    monkeypatch.setattr(ObjectStoreSource, "_store", lambda self: object())
    source = ObjectStoreSource("s3://bucket/data.fits?versionId=7")
    assert source.key == "data.fits"
    assert source.cache_key == "s3://bucket/data.fits?versionId=7"
    assert source.cache_key != ObjectStoreSource("s3://bucket/data.fits").cache_key
    tmp = tmp_path / "ver.partial"
    source.download(tmp)
    assert tmp.read_bytes() == b"SEVN"
    assert calls[-1] == ("data.fits", {"range": (0, 33554432), "version": "7"})
    assert source.stat().tag == "etag-SEVN"
    assert calls[-1][1] == {"head": True, "version": "7"}
    assert source.read_range(1, 2) == b"SEVN"  # the fake ignores the range
    assert calls[-1][1] == {"range": (1, 3), "version": "7"}


def test_plain_urls_keep_their_cache_key():
    """Existing cache entries keep their names: no secret, no change."""
    for url in (
        "https://archive.example/data/a.fits",
        "https://archive.example/cgi?file=a.fits&ext=1",
    ):
        assert canonical_cache_key(url) == url


def test_presigned_url_key_and_display_drop_the_signature():
    signed = (
        "https://bucket.s3.amazonaws.com/a.fits?X-Amz-Algorithm=AWS4-HMAC-SHA256"
        "&X-Amz-Credential=AKIAFAKE%2F20261129%2Fus-east-1%2Fs3%2Faws4_request"
        "&X-Amz-Date=20261129T000000Z&X-Amz-Expires=3600&X-Amz-SignedHeaders=host"
        "&X-Amz-Signature=deadbeefcafef00d&versionId=7"
    )
    resigned = signed.replace("deadbeefcafef00d", "0123456789abcdef")
    assert canonical_cache_key(signed) == canonical_cache_key(resigned)
    assert "deadbeef" not in canonical_cache_key(signed)
    assert "versionId=7" in canonical_cache_key(signed)  # content-selecting
    shown = redact_uri(signed)
    assert "deadbeef" not in shown and "AKIAFAKE" not in shown
    assert "X-Amz-Signature=***" in shown
    assert redact_uri("https://user:pw@h.example/a.fits") == (
        "https://***@h.example/a.fits"
    )
    assert canonical_cache_key("https://user:pw@h.example/a.fits") == (
        "https://h.example/a.fits"
    )
    sas = "https://acct.blob.core.windows.net/c/a.fits?sv=2024&sp=r&sig=SECRETSIG"
    assert "SECRETSIG" not in redact_uri(sas)
    assert canonical_cache_key(sas) == "https://acct.blob.core.windows.net/c/a.fits"


def test_content_selecting_query_parameters_stay_in_the_cache_key(monkeypatch):
    """``/download?token=<id>`` services name different objects by token:
    only URL-signing parameters are dropped from keys (review, LOW)."""
    a = "https://svc.example/download?token=obj-1"
    b = "https://svc.example/download?token=obj-2"
    assert canonical_cache_key(a) != canonical_cache_key(b)
    assert canonical_cache_key(a) == a
    assert "obj-1" not in redact_uri(a)  # still masked wherever it is shown
    monkeypatch.setenv("TORCHFITS_CACHE_KEY_IGNORE_PARAMS", "Token, other")
    assert canonical_cache_key(a) == canonical_cache_key(b)
    assert canonical_cache_key(a) == "https://svc.example/download"


def test_dropping_a_signature_keeps_the_query_as_spelled(tmp_path, monkeypatch):
    """``file=a%20b`` and ``file=a+b`` are two spellings a server may tell
    apart: dropping the signature re-encoded both to ``file=a+b``, and
    ensure() of the second URL returned AAAAAAAA from the first body with
    fetched False."""
    import http.server
    import threading

    from torchfits import http_util

    header = _fits_bytes(8)[:2880]
    bodies = {
        True: header + b"A" * 8 + b"\0" * 2872,
        False: header + b"B" * 8 + b"\0" * 2872,
    }
    hits: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - http.server API
            hits.append(self.path)
            body = bodies["a%20b" in self.path]
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("ETag", '"v"')
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    monkeypatch.setattr(http_util, "_is_blocked_ip", lambda ip: False)
    base = f"http://127.0.0.1:{server.server_port}/a.fits"
    u1 = f"{base}?file=a%20b&X-Amz-Signature=sig1&X-Amz-Credential=AKIA"
    u2 = f"{base}?file=a+b&X-Amz-Signature=sig2&X-Amz-Credential=AKIA"
    assert canonical_cache_key(u1) == f"{base}?file=a%20b"
    assert canonical_cache_key(u2) == f"{base}?file=a+b"
    try:
        p1, f1 = _cache_store.ensure(HttpSource(u1), cache_dir=tmp_path)
        p2, f2 = _cache_store.ensure(HttpSource(u2), cache_dir=tmp_path)
    finally:
        server.shutdown()
        server.server_close()
    assert (f1, f2) == (True, True)
    assert len(hits) == 2
    assert p1.read_bytes()[2880:2888] == b"AAAAAAAA"
    assert p2.read_bytes()[2880:2888] == b"BBBBBBBB"
    # A re-signed URL is still the same object.
    resigned = u1.replace("sig1", "sig9")
    assert canonical_cache_key(resigned) == canonical_cache_key(u1)


def test_scrub_secrets_removes_env_credentials(monkeypatch):
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake-secret-value-123")
    monkeypatch.setenv("TORCHFITS_HTTP_TOKEN", "tok-abcdef")
    text = scrub_secrets(
        "failed with key fake-secret-value-123 and Bearer tok-abcdef at "
        "https://h.example/a.fits?token=tok-abcdef"
    )
    assert "fake-secret" not in text and "tok-abcdef" not in text


def test_transient_classification():
    import urllib.error

    assert is_transient(TransientFetchError("x"))
    assert is_transient(ConnectionResetError())
    assert is_transient(TimeoutError())
    assert is_transient(urllib.error.HTTPError("u", 503, "busy", None, None))
    assert is_transient(urllib.error.HTTPError("u", 429, "slow", None, None))
    assert not is_transient(urllib.error.HTTPError("u", 404, "nf", None, None))
    assert not is_transient(OSError("incomplete FITS download"))
    assert parse_retry_after("7") == 7.0
    assert parse_retry_after("garbage") is None
    assert parse_retry_after("Thu, 01 Jan 1970 00:00:00 GMT") == 0.0


def test_object_store_errors_match_status_codes_as_numbers():
    """ "read failed at offset 4012" mapped to SourceAuthError (it contains
    401) and "short body, got 1500 bytes" to TransientFetchError (500)."""
    from torchfits._sources.base import SourceAuthError
    from torchfits._sources.objstore import _map_error

    def kind(text):
        return type(_map_error(RuntimeError(text), "s3://b/k"))

    assert kind("read failed at offset 4012") is OSError
    assert kind("short body, got 1500 bytes") is OSError
    assert kind("HTTP status 401 Unauthorized") is SourceAuthError
    assert kind("Client error with status 403: nope") is SourceAuthError
    assert kind("Server error with status 503") is TransientFetchError
    assert kind("status: 429") is TransientFetchError


def test_file_source_stat_and_read_range(tmp_path):
    payload = _fits_bytes(5000)
    src_path = tmp_path / "src.fits"
    src_path.write_bytes(payload)
    src = FileSource(str(src_path))
    st = os.stat(src_path)
    version = src.stat()
    assert version.size == len(payload)
    assert version.tag == f"{st.st_dev}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}"
    assert src.read_range(2880, 10) == payload[2880:2890]
    assert src.read_range(len(payload) - 3, 10) == payload[-3:]
    assert FileSource("file://" + str(src_path)).path == str(src_path)


def test_file_source_decodes_a_file_url(tmp_path, monkeypatch):
    """``Path.as_uri()`` keeps ``%20``: the path was looked up with it
    (FileNotFoundError while the file exists); ``file://localhost/abs`` and
    ``file:/abs`` resolved under the working directory, as did a URL naming
    another host."""
    monkeypatch.chdir(tmp_path)
    spaced = tmp_path / "my file.fits"
    spaced.write_bytes(b"SIMPLE  =")
    assert spaced.as_uri().endswith("my%20file.fits")
    source = FileSource(spaced.as_uri())
    assert source.path == str(spaced)
    assert source.read_range(0, 8) == b"SIMPLE  "
    plain = tmp_path / "plain.fits"
    plain.write_bytes(b"HELLOFIT")
    for uri in ("file://localhost" + str(plain), "file:" + str(plain)):
        assert FileSource(uri).path == str(plain), uri
        assert FileSource(uri).read_range(0, 8) == b"HELLOFIT"
    with pytest.raises(ValueError, match="not-a-host"):
        FileSource("file://not-a-host" + str(plain))


@pytest.mark.parametrize("parallel", [False, True])
def test_file_source_copies_exactly(tmp_path, monkeypatch, parallel):
    payload = _fits_bytes(300_000)
    src_path = tmp_path / "src.fits"
    src_path.write_bytes(payload)
    if parallel:
        monkeypatch.setattr(fs_source, "PARALLEL_MIN_BYTES", 1)
        monkeypatch.setattr(fs_source, "CHUNK_BYTES", 4096 * 7)
    seen: list[int] = []
    tmp = tmp_path / "out.partial"
    result = FileSource(str(src_path)).download(tmp, progress=seen.append)
    assert tmp.read_bytes() == payload
    assert sum(seen) == len(payload)
    assert result.framed and result.version is not None


def test_file_source_copy_falls_back_without_copy_file_range(tmp_path, monkeypatch):
    payload = _fits_bytes(100_000)
    src_path = tmp_path / "src.fits"
    src_path.write_bytes(payload)

    def refuse(*args, **kwargs):
        raise OSError(18, "Invalid cross-device link")  # EXDEV

    monkeypatch.setattr(os, "copy_file_range", refuse, raising=False)
    tmp = tmp_path / "out.partial"
    FileSource(str(src_path)).download(tmp)
    assert tmp.read_bytes() == payload


def test_file_source_resumes_a_matching_partial(tmp_path, monkeypatch):
    monkeypatch.setattr(fs_source, "CHUNK_BYTES", 2880)
    monkeypatch.setattr(fs_source, "SMALL_BYTES", 0)  # the streaming copy
    payload = _fits_bytes(50_000)
    src_path = tmp_path / "src.fits"
    src_path.write_bytes(payload)
    src = FileSource(str(src_path))
    tmp = tmp_path / "out.partial"
    tmp.write_bytes(payload[: 2880 * 3 + 100])
    Path(str(tmp) + ".meta").write_text(json.dumps(src.stat().to_json()))
    seen: list[int] = []
    src.download(tmp, progress=seen.append)
    assert tmp.read_bytes() == payload
    # Resumed at the last whole chunk (the torn tail was rewritten).
    assert seen[0] == 2880 * 3


def _plant_meta_symlink(tmp_path, name):
    victim = tmp_path / f"{name}-victim.txt"
    victim.write_text(f"{name}-ORIGINAL")
    tmp = tmp_path / f"{name}.partial"
    Path(str(tmp) + ".meta").symlink_to(victim)
    return tmp, victim


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symlinks")
def test_resume_records_never_write_through_a_symlink(tmp_path, monkeypatch):
    """A symlink planted at ``<tmp>.meta`` had its target replaced by the
    resume record (FS-ORIGINAL, the HTTP victim and OBJ-ORIGINAL were lost)."""
    import http.server
    import sys
    import threading
    import types

    from torchfits import http_util
    from torchfits._sources import objstore

    # Filesystem: a streamed copy large enough to record resume state.
    monkeypatch.setattr(fs_source, "CHUNK_BYTES", 2880)
    monkeypatch.setattr(fs_source, "SMALL_BYTES", 0)
    src_path = tmp_path / "src.fits"
    src_path.write_bytes(_fits_bytes(50_000))
    tmp, victim = _plant_meta_symlink(tmp_path, "FS")
    FileSource(str(src_path)).download(tmp)
    assert victim.read_text() == "FS-ORIGINAL"
    assert tmp.read_bytes() == src_path.read_bytes()

    # HTTP: a body of RESUME_MIN_BYTES or more with an ETag.
    body = b"B" * (1024 * 1024 + 10)

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - http.server API
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("ETag", '"bigetag"')
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    monkeypatch.setattr(http_util, "_is_blocked_ip", lambda ip: False)
    tmp, victim = _plant_meta_symlink(tmp_path, "HTTP")
    try:
        HttpSource(f"http://127.0.0.1:{server.server_port}/big").download(tmp)
    finally:
        server.shutdown()
        server.server_close()
    assert victim.read_text() == "HTTP-ORIGINAL"
    assert tmp.read_bytes() == body

    # Object store: an object larger than one request.
    monkeypatch.setattr(objstore, "PARALLEL_MIN_BYTES", 4)
    monkeypatch.setattr(objstore, "PART_BYTES", 4)
    blob = b"0123456789"

    class Result:
        def __init__(self, lo, hi):
            self.meta = {"size": len(blob), "e_tag": "eee"}
            self.chunk = blob[lo:hi]

        def stream(self, min_chunk_size=1):
            yield self.chunk

    fake = types.ModuleType("obstore")
    fake.get = lambda store, key, options=None: Result(*options["range"])  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "obstore", fake)
    monkeypatch.setattr(ObjectStoreSource, "_store", lambda self: object())
    tmp, victim = _plant_meta_symlink(tmp_path, "OBJ")
    ObjectStoreSource("s3://bucket/big.fits").download(tmp)
    assert victim.read_text() == "OBJ-ORIGINAL"
    assert tmp.read_bytes() == blob


def test_file_source_copies_into_a_new_file_never_one_cut_to_zero(
    tmp_path, monkeypatch
):
    """On ext4 a file truncated to length 0 is written back to disk at
    close(), so a fresh copy (or a restart over a stale partial) must create
    the partial, not truncate it: that made each staged file wait on the disk."""
    monkeypatch.setattr(fs_source, "SMALL_BYTES", 0)  # the streaming copy
    payload = _fits_bytes(50_000)
    src_path = tmp_path / "src.fits"
    src_path.write_bytes(payload)
    cuts: list[int] = []
    real = os.ftruncate

    def ftruncate(fd, length):
        cuts.append(length)
        real(fd, length)

    monkeypatch.setattr(fs_source.os, "ftruncate", ftruncate)
    tmp = tmp_path / "out.partial"
    FileSource(str(src_path)).download(tmp)
    tmp.write_bytes(b"stale, with no resume record")
    FileSource(str(src_path)).download(tmp)
    assert tmp.read_bytes() == payload
    assert 0 not in cuts


def test_file_changed_during_copy_is_not_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(fs_source, "SMALL_BYTES", 0)  # the streaming copy
    payload = _fits_bytes(10_000)
    src_path = tmp_path / "src.fits"
    src_path.write_bytes(payload)
    real_copy = fs_source._copy_span

    def copy_then_touch(*args, **kwargs):
        real_copy(*args, **kwargs)
        st = os.stat(src_path)
        os.utime(src_path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))

    monkeypatch.setattr(fs_source, "_copy_span", copy_then_touch)
    tmp = tmp_path / "out.partial"
    with pytest.raises(TransientFetchError, match="changed while being copied"):
        FileSource(str(src_path)).download(tmp)
    assert not tmp.exists()


def test_small_file_is_copied_through_memory(tmp_path, monkeypatch):
    """A small file is read and written once and handed back in memory; a
    file rewritten during the copy is still never kept."""
    payload = _fits_bytes(10_000)
    src_path = tmp_path / "src.fits"
    src_path.write_bytes(payload)
    tmp = tmp_path / "out.partial"
    result = FileSource(str(src_path)).download(tmp)
    assert tmp.read_bytes() == payload and result.payload == payload
    assert result.resume_state is False
    real = fs_source._version_of
    calls = []

    def changing(st):
        calls.append(st)
        version = real(st)
        if len(calls) > 1:
            return fs_source.SourceVersion(version.size, "rewritten")
        return version

    monkeypatch.setattr(fs_source, "_version_of", changing)
    tmp.unlink()
    with pytest.raises(TransientFetchError, match="changed while being copied"):
        FileSource(str(src_path)).download(tmp)
    assert not tmp.exists()


def test_filesystem_entry_is_revalidated_by_version(tmp_path):
    """A shared-filesystem source rewritten in place is fetched again."""
    src_path = tmp_path / "shared" / "a.fits"
    src_path.parent.mkdir()
    src_path.write_bytes(_fits_bytes(3000))
    cache = tmp_path / "cache"
    first, fetched = _cache_store.ensure(FileSource(str(src_path)), cache_dir=cache)
    assert fetched and first.read_bytes() == src_path.read_bytes()
    again, fetched = _cache_store.ensure(FileSource(str(src_path)), cache_dir=cache)
    assert again == first and not fetched
    src_path.write_bytes(_fits_bytes(6000))
    third, fetched = _cache_store.ensure(FileSource(str(src_path)), cache_dir=cache)
    assert fetched and third.read_bytes() == src_path.read_bytes()


def test_object_store_without_obstore_names_the_extra(monkeypatch):
    real_import = builtins.__import__

    def no_obstore(name, *args, **kwargs):
        if name == "obstore" or name.startswith("obstore."):
            raise ImportError("No module named 'obstore'")
        return real_import(name, *args, **kwargs)

    import importlib

    monkeypatch.setattr(builtins, "__import__", no_obstore)
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, *a: no_obstore(name) if "obstore" in name else None,
    )
    with pytest.raises(ImportError, match=r"torchfits\[cloud\]"):
        ObjectStoreSource("s3://bucket/a.fits").stat()


def test_object_store_url_userinfo_is_not_the_bucket(monkeypatch):
    """``s3://AKIAKEY:wJalrXUtnFEMI@mybucket/data.fits`` used the whole
    ``AKIAKEY:wJalrXUtnFEMI@mybucket`` as its bucket, in the cache key and in
    the OSError stat() raised."""
    import sys
    import types

    from torchfits._sources import objstore

    def head(store, key):
        raise RuntimeError("boom")

    fake = types.ModuleType("obstore")
    fake.head = head  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "obstore", fake)
    buckets: list[str] = []
    monkeypatch.setattr(
        objstore, "_store_for", lambda scheme, bucket: buckets.append(bucket)
    )
    source = ObjectStoreSource("s3://AKIAKEY:wJalrXUtnFEMI@mybucket/data.fits")
    assert (source.bucket, source.key) == ("mybucket", "data.fits")
    assert source.cache_key == source.display == "s3://mybucket/data.fits"
    with pytest.raises(OSError) as info:
        source.stat()
    assert "wJalrXUtnFEMI" not in str(info.value)
    assert buckets == ["mybucket"]
    with pytest.raises(ValueError) as bad:
        ObjectStoreSource("s3://AKIAKEY:wJalrXUtnFEMI@/")
    assert "wJalrXUtnFEMI" not in str(bad.value)


def test_object_store_range_error_inside_the_object_raises(monkeypatch):
    """read_range(50, 10) returned b'' when the ranged get raised "Requested
    range 50-60 is not valid" on an object of 100 bytes: only a start at or
    past the end reads as empty."""
    import sys
    import types

    size = {"n": 100}

    def get(store, key, options=None):
        start, end = options["range"]
        raise RuntimeError(f"Requested range {start}-{end} is not valid")

    fake = types.ModuleType("obstore")
    fake.get = get  # type: ignore[attr-defined]
    fake.head = lambda store, key: {"size": size["n"], "e_tag": "e"}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "obstore", fake)
    monkeypatch.setattr(ObjectStoreSource, "_store", lambda self: object())
    source = ObjectStoreSource("s3://bucket/data.fits")
    with pytest.raises(OSError, match="Requested range 50-60"):
        source.read_range(50, 10)
    size["n"] = 50
    assert source.read_range(50, 10) == b""


def test_object_store_url_needs_bucket_and_key():
    with pytest.raises(ValueError, match="bucket"):
        ObjectStoreSource("s3://bucket-only")
