"""Proofs for src-sources-01 defects."""

# The built extension is loaded before torchfits is imported.
# ruff: noqa: E402
import importlib.util
import os
import sys
import tempfile
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def load(name: str, filename: str):
    path = f"/tmp/torchfits-build/src/torchfits/cpp_src/{filename}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


load("torchfits._core", "_core.cpython-312-x86_64-linux-gnu.so")
load("torchfits._C", "_C.cpython-312-x86_64-linux-gnu.so")

from torchfits import _cache_store as store
from torchfits._sources import (
    FileSource,
    HttpSource,
    ObjectStoreSource,
    VosSource,
    open_source,
)
from torchfits._sources import fs as fs_mod
from torchfits._sources import objstore
from torchfits._sources import vos as vos_mod
from torchfits._sources.base import (
    SourceAuthError,
    TransientFetchError,
    canonical_cache_key,
)

root = Path(tempfile.mkdtemp(prefix="src-sources-01-"))
os.chdir(root)
os.environ["TORCHFITS_ALLOW_PRIVATE_HOSTS"] = "1"
os.environ["HOME"] = str(root / "home")
(root / "home").mkdir()


def fits(marker: bytes) -> bytes:
    n = 8
    cards = [
        "SIMPLE  =                    T",
        "BITPIX  =                    8",
        "NAXIS   =                    1",
        f"NAXIS1  = {n:20d}",
        "END",
    ]
    header = "".join(card.ljust(80) for card in cards).ljust(2880).encode("ascii")
    data = marker + b"\0" * (n - len(marker))
    return header + data + b"\0" * ((-n) % 2880)


# --- file URLs ---
spaced = root / "my file.fits"
spaced.write_bytes(b"SIMPLE  =")
uri = spaced.as_uri()
encoded = FileSource(uri)
print("PERCENT_URI", uri)
print("PERCENT_PATH", encoded.path)
print("PERCENT_PATH_EXISTS", os.path.exists(encoded.path))
print("PERCENT_FILE_EXISTS", spaced.exists())
try:
    encoded.read_range(0, 8)
    print("PERCENT_READ", "ok")
except OSError as exc:
    print("PERCENT_READ", type(exc).__name__, exc.errno)

plain = root / "plain.fits"
plain.write_bytes(b"HELLOFIT")
local_uri = "file://localhost" + str(plain)
local = FileSource(local_uri)
print("LOCAL_URI", local_uri)
print("LOCAL_PATH", local.path)
print("LOCAL_EXISTS", os.path.exists(local.path))
print(
    "LOCAL_IS_PLAIN",
    os.path.samefile(local.path, plain) if os.path.exists(local.path) else False,
)

foreign_uri = "file://not-a-host" + str(plain)
foreign = FileSource(foreign_uri)
print("FOREIGN_URI", foreign_uri)
print("FOREIGN_PATH", foreign.path)
print("FOREIGN_EXISTS", os.path.exists(foreign.path))

one_uri = "file:" + str(plain)
one = FileSource(one_uri)
print("ONESLASH_URI", one_uri)
print("ONESLASH_PATH", one.path)
print("ONESLASH_EXISTS", os.path.exists(one.path))

# --- leading whitespace on an https URL ---
try:
    open_source(" https://example.com/a.fits")
    print("LEADSPACE", "opened")
except Exception as exc:
    print("LEADSPACE", type(exc).__name__, str(exc))

# --- filesystem resume-meta symlink ---
big = root / "bigsrc.fits"
with open(big, "wb") as handle:
    handle.truncate(fs_mod.CHUNK_BYTES + 100)
with open(big, "r+b") as handle:
    handle.write(b"SIMPLE  =")
fs_victim = root / "fs-victim.txt"
fs_victim.write_text("FS-ORIGINAL")
fs_tmp = root / "fs.partial"
Path(str(fs_tmp) + ".meta").symlink_to(fs_victim)
FileSource(str(big)).download(fs_tmp)
print("FS_META", fs_victim.read_text()[:80])
print("FS_META_REPLACED", fs_victim.read_text() != "FS-ORIGINAL")

# --- HTTP ---
sent = []
A = fits(b"AAAAAAAA")
B = fits(b"BBBBBBBB")
FITS = fits(b"CCCCCCCC")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def do_HEAD(self):
        if self.path.startswith("/uni"):
            self.send_response(200)
            self.send_header("Content-Length", "\u00b2")
            self.end_headers()
            return
        self.send_response(404)
        self.end_headers()

    def do_GET(self):
        sent.append((self.command, self.path.split("?", 1)[0], self.path))
        if self.path.startswith("/uni"):
            self.connection.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Length: \xb2\r\nConnection: close\r\n\r\n"
            )
            return
        if self.path.startswith("/accepted"):
            body = FITS
            self.send_response(202)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("ETag", '"fits"')
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.startswith("/big"):
            body = b"B" * (1024 * 1024 + 10)
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("ETag", '"bigetag"')
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.startswith("/a.fits"):
            raw = self.path
            body = A if "a%20b" in raw else B
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("ETag", '"v"')
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()


httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
port = httpd.server_address[1]
threading.Thread(target=httpd.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{port}"

try:
    HttpSource(f"{base}/uni").fetch_small(1000)
    print("UNI_GET", "returned")
except Exception as exc:
    print("UNI_GET", type(exc).__name__, exc)
try:
    HttpSource(f"{base}/uni").stat()
    print("UNI_HEAD", "returned")
except Exception as exc:
    print("UNI_HEAD", type(exc).__name__, exc)

accepted = f"{base}/accepted"
acc_tmp = root / "accepted.partial"
acc = HttpSource(accepted).download(acc_tmp)
print(
    "HTTP202_BYTES",
    acc_tmp.read_bytes()[:9],
    "len",
    acc_tmp.stat().st_size,
    "framed",
    acc.framed,
)
cached, fetched = store.ensure(HttpSource(accepted), cache_dir=root / "cache")
print("HTTP202_CACHED", fetched, cached.read_bytes()[:9], cached.stat().st_size)

http_victim = root / "http-victim.txt"
http_victim.write_text("HTTP-ORIGINAL")
http_tmp = root / "http.partial"
Path(str(http_tmp) + ".meta").symlink_to(http_victim)
HttpSource(f"{base}/big").download(http_tmp)
print("HTTP_META", http_victim.read_text())

u1 = f"{base}/a.fits?file=a%20b&X-Amz-Signature=sig1&X-Amz-Credential=AKIA"
u2 = f"{base}/a.fits?file=a+b&X-Amz-Signature=sig2&X-Amz-Credential=AKIA"
print("KEY_SAME", canonical_cache_key(u1) == canonical_cache_key(u2))
print("KEY", canonical_cache_key(u1).split("/a.fits", 1)[-1])
p1, f1 = store.ensure(HttpSource(u1), cache_dir=root / "cache")
hits_before = len(sent)
p2, f2 = store.ensure(HttpSource(u2), cache_dir=root / "cache")
print("COLLIDE_P1", p1.read_bytes()[2880:2888], "fetched", f1)
print("COLLIDE_P2", p2.read_bytes()[2880:2888], "fetched", f2, "same", p1 == p2)
print("COLLIDE_NEW_REQUESTS", len(sent) - hits_before)
httpd.shutdown()

# --- object store ---
print(
    "MAP4012",
    type(
        objstore._map_error(RuntimeError("read failed at offset 4012"), "s3://b/k")
    ).__name__,
)
print(
    "MAP1500",
    type(
        objstore._map_error(RuntimeError("short body, got 1500 bytes"), "s3://b/k")
    ).__name__,
)
print(
    "MAP4012_IS_AUTH",
    isinstance(
        objstore._map_error(RuntimeError("read failed at offset 4012"), "s3://b/k"),
        SourceAuthError,
    ),
)
print(
    "MAP1500_IS_TRANSIENT",
    isinstance(
        objstore._map_error(RuntimeError("short body, got 1500 bytes"), "s3://b/k"),
        TransientFetchError,
    ),
)


class Meta(dict):
    pass


calls = []
fake = types.ModuleType("obstore")


def get_range(store_, key, start=0, length=0):
    raise RuntimeError(f"Requested range {start}-{start + length} is not valid")


def get_latest(store_, key, options=None):
    calls.append((key, options))

    class Result:
        meta = Meta(size=4, e_tag="latest")

        def bytes(self):
            return b"LATE"

        def stream(self, min_chunk_size=1):
            yield b"LATE"

    return Result()


fake.get_range = get_range
fake.get = get_latest
fake.head = lambda store_, key: (_ for _ in ()).throw(RuntimeError("boom"))
sys.modules["obstore"] = fake
ObjectStoreSource._store = lambda self: object()  # type: ignore[method-assign]

cred = ObjectStoreSource("s3://AKIAKEY:wJalrXUtnFEMI@mybucket/data.fits")
print("CRED_BUCKET", cred.bucket)
print("CRED_KEY", cred.key)
print("CRED_CACHE", cred.cache_key)
print("CRED_DISPLAY", cred.display)
try:
    cred.stat()
    print("CRED_STAT", "returned")
except OSError as exc:
    print("CRED_STAT", type(exc).__name__, exc)
    print("CRED_LEAKS", "wJalrXUtnFEMI" in str(exc))

ver = ObjectStoreSource("s3://bucket/data.fits?versionId=7")
ver_tmp = root / "ver.partial"
ver.download(ver_tmp)
print("VERSION_BYTES", ver_tmp.read_bytes())
print("VERSION_CALLS", calls)
print("VERSION_CACHE", ver.cache_key)

ranged = ObjectStoreSource("s3://bucket/data.fits")
print("RANGE_READ", ranged.read_range(50, 10))

obj_victim = root / "obj-victim.txt"
obj_victim.write_text("OBJ-ORIGINAL")
obj_tmp = root / "obj.partial"
Path(str(obj_tmp) + ".meta").symlink_to(obj_victim)
big_size = 33 * 1024 * 1024


def get_big(store_, key, options=None):
    class Result:
        meta = Meta(size=big_size, e_tag="eee")

        def stream(self, min_chunk_size=1):
            yield b"x"

    return Result()


fake.get = get_big
try:
    ObjectStoreSource("s3://bucket/big.fits").download(obj_tmp)
    print("OBJ_DL", "returned")
except TransientFetchError as exc:
    print("OBJ_DL", type(exc).__name__, str(exc)[:80])
print("OBJ_META", obj_victim.read_text())

# --- vos ---
cert = root / "cert.pem"
cert.write_text("old-cert")
os.environ["VOSPACE_CERTFILE"] = str(cert)
made = []


class CertClient:
    def __init__(self):
        self.cert = Path(os.environ["VOSPACE_CERTFILE"]).read_text()
        made.append(self)


vos_mod_fake = types.ModuleType("vos")
vos_mod_fake.Client = CertClient
sys.modules["vos"] = vos_mod_fake
vos_mod._idle.clear()
vos_mod._idle_key = None
with vos_mod._client() as first:
    first_id, first_cert = id(first), first.cert
cert.write_text("new-cert")
os.utime(cert, None)
with vos_mod._client() as second:
    second_id, second_cert = id(second), second.cert
print("VOS_SAME_CLIENT", first_id == second_id)
print("VOS_CERT", first_cert, second_cert, "made", len(made))


class RangeHandle:
    def read(self, n):
        return b"AA"

    def close(self):
        return None


class RangeClient:
    def open(self, uri, view=None, byte_range=None):
        print("VOS_REQUESTED", byte_range)
        return RangeHandle()


vos_mod_fake.Client = RangeClient
vos_mod._idle.clear()
vos_mod._idle_key = None
print("VOS_RANGE", VosSource("vos:alice/a.fits").read_range(100, 10))


class Node:
    props = {"length": "-1", "MD5": "abc"}


class StatClient:
    def get_node(self, uri, force=False):
        return Node()


vos_mod_fake.Client = StatClient
vos_mod._idle.clear()
vos_mod._idle_key = None
print("VOS_STAT", VosSource("vos:alice/a.fits").stat())
print("VOS_STAT_SIZE", VosSource("vos:alice/a.fits").stat().size)
print("proof done")
