"""Fault-injecting HTTP server for the remote-cache tests, run out of process.

Every path serves a deterministic FITS file; the query string picks the size
and the fault. Faults count requests per path (the ``k`` parameter separates
tests), so "fail the first N requests, then serve" is expressible:

* ``size=N`` -- data bytes of the FITS image (default 20000)
* ``drop=B&times=K`` -- send full headers, then close after B body bytes,
  for the first K requests
* ``status=C&times=K[&retry_after=S]`` -- answer HTTP C for the first K
  requests (``times=-1``: always)
* ``rate=R`` -- trickle the body at about R bytes/second
* ``nolen=1`` -- no Content-Length (connection-close framing)

``Range: bytes=a-`` is honoured (206 + Content-Range, or 416 when ``a`` is at
or past the end), with ``If-Range`` against the fixed ETag. Each request is
logged as one JSON line to the log file.
"""

from __future__ import annotations

import http.server
import json
import os
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path

import _no_names  # noqa: F401

ETAG = '"fault-v1"'


def fits_bytes(n: int) -> bytes:
    cards = [
        "SIMPLE  =                    T",
        "BITPIX  =                    8",
        "NAXIS   =                    1",
        f"NAXIS1  = {n:20d}",
        "END",
    ]
    header = "".join(c.ljust(80) for c in cards).ljust(2880).encode("ascii")
    data = bytes((i * 31 + 7) % 256 for i in range(n))
    return header + data + b"\0" * (-n % 2880)


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    log_path: str = os.devnull
    counts: dict[str, int] = {}
    lock = threading.Lock()

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        parsed = urllib.parse.urlsplit(self.path)
        query = dict(urllib.parse.parse_qsl(parsed.query))
        with self.lock:
            n = self.counts.get(self.path, 0) + 1
            self.counts[self.path] = n
        with open(self.log_path, "a", encoding="utf-8") as log:
            log.write(
                json.dumps(
                    {
                        "path": parsed.path,
                        "query": parsed.query,
                        "n": n,
                        "range": self.headers.get("Range"),
                        "if_range": self.headers.get("If-Range"),
                    }
                )
                + "\n"
            )
        times = int(query.get("times", "1"))
        failing = times < 0 or n <= times
        if "status" in query and failing:
            code = int(query["status"])
            self.send_response(code)
            if "retry_after" in query:
                self.send_header("Retry-After", query["retry_after"])
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = fits_bytes(int(query.get("size", "20000")))
        start = 0
        status = 200
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes=") and rng.endswith("-"):
            if_range = self.headers.get("If-Range")
            if if_range is None or if_range == ETAG:
                start = int(rng[6:-1])
                if start >= len(body):
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{len(body)}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status = 206
        payload = body[start:]
        self.send_response(status)
        self.send_header("ETag", ETAG)
        if status == 206:
            self.send_header(
                "Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}"
            )
        if query.get("nolen") != "1":
            self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        limit = len(payload)
        if "drop" in query and failing:
            limit = min(limit, int(query["drop"]))
        rate = float(query.get("rate", "0"))
        chunk = 4096
        sent = 0
        try:
            while sent < limit:
                piece = payload[sent : min(limit, sent + chunk)]
                self.wfile.write(piece)
                self.wfile.flush()
                sent += len(piece)
                if rate > 0:
                    time.sleep(len(piece) / rate)
        except (BrokenPipeError, ConnectionResetError):
            return
        if limit < len(payload):
            self.close_connection = True

    do_HEAD = do_GET

    def log_message(self, *args: object) -> None:
        pass


def start(tmp_path: Path) -> tuple[subprocess.Popen[bytes], int, Path]:
    """Start the server out of process; return ``(proc, port, log_path)``."""
    port_file = tmp_path / "fault-port.txt"
    log_path = tmp_path / "fault-hits.jsonl"
    log_path.write_text("")
    proc = subprocess.Popen(
        [sys.executable, __file__, str(port_file), str(log_path)],
        env={**os.environ, "PYTHONNOUSERSITE": "1"},
    )
    deadline = time.monotonic() + 60
    while not (port_file.exists() and port_file.read_text().strip()):
        if proc.poll() is not None or time.monotonic() > deadline:
            proc.kill()
            raise RuntimeError("fault server failed to start")
        time.sleep(0.02)
    return proc, int(port_file.read_text()), log_path


def hits(log_path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in log_path.read_text().splitlines() if line]


def main() -> None:
    port_file, log_path = sys.argv[1], sys.argv[2]
    _Handler.log_path = log_path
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
