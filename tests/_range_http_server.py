"""Loopback HTTP/1.1 server with byte-range support, run as a separate process.

Serves the files of one directory with single-range ``Range`` requests,
strong ``ETag`` / ``Last-Modified`` validators, ``If-Range`` and keep-alive,
optionally throttled (a per-request latency and a bandwidth cap), so partial
remote reads can be tested -- and measured -- against a realistic server.
It runs out of process because CFITSIO's network drivers (the full-download
path) hold the GIL while they read.

Every request appends one line to the log: ``GET <path> <status> <bytes>
<client port> <Range header or ->``, so tests can count requests, bytes and
connections.

Paths starting with ``/norange/`` ignore ``Range`` (always 200, whole file);
``/redirect/<path>`` answers 302 to ``/<path>``.

Fault injection, counted per request path *with* its query string,
so each test picks its own counter with an extra ``k=`` parameter:

* ``status=C&times=K[&retry_after=S]`` -- answer HTTP C to the first K
  requests (``times=-1``: always);
* ``drop=B&times=K`` -- send the headers, then close after B body bytes;
* ``stall=S&times=K`` -- send the headers, then sleep S seconds.

Run: ``python _range_http_server.py ROOT PORT_FILE LOG [LATENCY_S] [BYTES_PER_S]``.
"""

from __future__ import annotations

import email.utils
import hashlib
import http.server
import os
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path

import _no_names  # noqa: F401


_link_lock = threading.Lock()
_link_free = 0.0


_fault_lock = threading.Lock()
_fault_counts: dict[str, int] = {}


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    root = "."
    log_path = os.devnull
    latency = 0.0
    rate = 0.0

    def _log(self, status: int, nbytes: int) -> None:
        with open(type(self).log_path, "a", encoding="utf-8") as log:
            log.write(
                f"{self.command} {self.path} {status} {nbytes} "
                f"{self.client_address[1]} {self.headers.get('Range') or '-'}\n"
            )

    def _write(self, body: bytes) -> None:
        if self.rate <= 0:
            self.wfile.write(body)
            return
        # One link shared by every connection: each chunk reserves its
        # transmission slot on a global clock, so concurrency does not
        # multiply the bandwidth.
        chunk = 64 * 1024
        for pos in range(0, len(body), chunk):
            piece = body[pos : pos + chunk]
            with _link_lock:
                global _link_free
                start = max(time.monotonic(), _link_free)
                _link_free = start + len(piece) / self.rate
                done = _link_free
            self.wfile.write(piece)
            delay = done - time.monotonic()
            if delay > 0:
                time.sleep(delay)

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        if self.latency > 0:
            time.sleep(self.latency)
        query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(self.path).query))
        with _fault_lock:
            n = _fault_counts.get(self.path, 0) + 1
            _fault_counts[self.path] = n
        times = int(query.get("times", "1"))
        failing = times < 0 or n <= times
        if "status" in query and failing:
            code = int(query["status"])
            self.send_response(code)
            if "retry_after" in query:
                self.send_header("Retry-After", query["retry_after"])
            self.send_header("Content-Length", "0")
            self.end_headers()
            self._log(code, 0)
            return
        if self.path.startswith("/redirect/"):
            self.send_response(302)
            self.send_header("Location", self.path[len("/redirect") :])
            self.send_header("Content-Length", "0")
            self.end_headers()
            self._log(302, 0)
            return
        path = urllib.parse.unquote(self.path.split("?", 1)[0])
        honor_range = True
        if path.startswith("/norange/"):
            honor_range = False
            path = path[len("/norange") :]
        full = Path(type(self).root) / path.lstrip("/")
        if not full.is_file():
            body = b"not found"
            self.send_response(404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self._log(404, len(body))
            return
        st = full.stat()
        # Small files: a content hash (a same-size rewrite within one mtime
        # tick must still change the ETag); large ones: size, mtime, inode.
        if st.st_size <= 4 << 20:
            tag = full.read_bytes()
        else:
            tag = f"{st.st_size}-{st.st_mtime_ns}-{st.st_ino}".encode()
        etag = '"' + hashlib.sha256(tag).hexdigest()[:16] + '"'
        last_modified = email.utils.formatdate(st.st_mtime, usegmt=True)
        size = st.st_size

        def data_slice(start: int, stop: int) -> bytes:
            with open(full, "rb") as fh:
                fh.seek(start)
                return fh.read(stop - start)

        rng = self.headers.get("Range") if honor_range else None
        if_range = self.headers.get("If-Range")
        if rng and if_range and if_range not in (etag, last_modified):
            rng = None  # changed: answer with the whole new body
        if rng and rng.startswith("bytes=") and "," not in rng:
            first, _, last = rng[6:].partition("-")
            try:
                start = int(first)
                end = int(last) if last else size - 1
            except ValueError:
                start, end = 0, -1
            if start >= size or end < start:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                self._log(416, 0)
                return
            end = min(end, size - 1)
            body = data_slice(start, end + 1)
            status = 206
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            body = data_slice(0, size)
            status = 200
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("ETag", etag)
        self.send_header("Last-Modified", last_modified)
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        if "stall" in query and failing:
            time.sleep(float(query["stall"]))
        if "drop" in query and failing:
            body = body[: int(query["drop"])]
            self.close_connection = True
        self._write(body)
        self._log(status, len(body))

    def log_message(self, *args: object) -> None:
        pass


def start(
    root: Path,
    tmp_path: Path,
    *,
    latency: float = 0.0,
    rate: float = 0.0,
) -> tuple[subprocess.Popen[bytes], int, Path]:
    """Start the server out of process; return ``(proc, port, log_path)``."""
    port_file = tmp_path / "range-port.txt"
    log_path = tmp_path / "range-hits.log"
    log_path.write_text("")
    err_path = tmp_path / "range-server-stderr.txt"
    with open(err_path, "wb") as err:
        proc = subprocess.Popen(
            [
                sys.executable,
                __file__,
                str(root),
                str(port_file),
                str(log_path),
                str(latency),
                str(rate),
            ],
            env={**os.environ, "PYTHONNOUSERSITE": "1"},
            stderr=err,
        )
    deadline = time.monotonic() + 60
    while not (port_file.exists() and port_file.read_text().strip()):
        if proc.poll() is not None or time.monotonic() > deadline:
            proc.kill()
            detail = err_path.read_text(errors="replace").strip()
            raise RuntimeError(f"range server failed to start: {detail or proc.poll()}")
        time.sleep(0.05)
    return proc, int(port_file.read_text()), log_path


def read_log(log_path: Path) -> list[tuple[str, int, int, int, str]]:
    """``(path, status, bytes, client_port, range)`` per logged request."""
    out = []
    # The last line may be only half there yet.
    whole_lines = log_path.read_text().rpartition("\n")[0]
    for line in whole_lines.splitlines():
        _method, path, status, nbytes, port, rng = line.split(" ", 5)
        out.append((path, int(status), int(nbytes), int(port), rng))
    return out


def wait_log(
    log_path: Path, count: int, *, but: str = "", timeout: float = 10.0
) -> list[tuple[str, int, int, int, str]]:
    """The log, without requests for the range *but*, once it holds *count* requests.

    The server writes a request's line after sending the response, so a
    client can see its answer before the line lands: tests that count or
    inspect requests wait for them here instead of reading at once. A
    request that the client drops may get no line at all.
    """
    deadline = time.monotonic() + timeout
    while True:
        hits = [hit for hit in read_log(log_path) if hit[4] != but]
        if len(hits) >= count or time.monotonic() > deadline:
            return hits
        time.sleep(0.01)


def settled_log(
    log_path: Path, *, quiet: float = 0.05
) -> list[tuple[str, int, int, int, str]]:
    """The log once no line arrived for *quiet* seconds (see :func:`wait_log`):
    a baseline before asserting that something sends no request."""
    hits = read_log(log_path)
    while True:
        time.sleep(quiet)
        again = read_log(log_path)
        if len(again) == len(hits):
            return again
        hits = again


def main() -> None:
    root, port_file, log_path = sys.argv[1:4]
    _Handler.root = root
    _Handler.log_path = log_path
    if len(sys.argv) > 4:
        _Handler.latency = float(sys.argv[4])
    if len(sys.argv) > 5:
        _Handler.rate = float(sys.argv[5])
    # The default listen backlog is 5; macOS resets connections past it, and
    # parallel range reads open more than that at once.
    http.server.ThreadingHTTPServer.request_queue_size = 256
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    tmp = port_file + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(str(server.server_address[1]))
    os.replace(tmp, port_file)
    server.serve_forever()


if __name__ == "__main__":
    main()
