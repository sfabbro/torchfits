"""A web server in a thread, for tests that change what it does while they run.

``web.files`` has the bytes for each path, and a request for any other path gets a 404.
"""

from __future__ import annotations

import contextlib
import email.utils
import hashlib
import http.server
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import torch

import torchfits


def image(value: float, side: int = 40) -> bytes:
    """A FITS file with a square image of this value."""
    with tempfile.TemporaryDirectory() as folder:
        torchfits.write(f"{folder}/a.fits", torch.full((side, side), float(value)))
        return Path(folder, "a.fits").read_bytes()


class Web:
    """What the server has, and how it answers."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        #: Path, status and first byte of each answer.
        self.log: list[tuple[str, int, int]] = []
        #: Path and status of each answer with data, so not of those to HEAD.
        self.sent: list[tuple[str, int]] = []
        #: What the ETag of an answer is, from the bytes of the file and from its hash.
        self.tag: Callable[[bytes, str], str] = lambda data, tag: tag
        #: Whether an answer says which version of the file it is from.
        self.has_etag = True
        #: Whether it says so with the file, and not only when it is asked for the version.
        self.has_names_in_get = True
        #: Whether it says when the file has changed, as many servers do.
        self.has_times = False
        #: The answer to HEAD, if it is another one than to GET.
        self.status_of_head: int | None = None
        #: What becomes of these names in the answer to HEAD or GET.
        self.names: Callable[[str, dict[str, str]], dict[str, str]] = (
            lambda command, names: names
        )
        #: Is called when half of an answer has gone.
        self.halfway: Callable[[str], None] | None = None
        self._changes: dict[tuple[str, str], int] = {}
        self.has_ranges = True
        #: Whether it knows If-Range, which asks for the rest of the same version only.
        self.has_conditions = True
        #: Seconds until the server closes a connection that nobody uses.
        self.idle = 30.0
        #: Seconds before an answer, by its path.
        self.wait: Callable[[str], float] = lambda path: 0.0
        #: How many bytes of an answer arrive before the connection breaks.
        self.cut: Callable[[str], int | None] = lambda path: None
        #: Whether the length of a file is only known at its end.
        self.is_chunked = False
        #: An answer other than the file, such as 410.
        self.status: Callable[[str], int | None] = lambda path: None
        #: The largest number of answers that this server has worked on at one time.
        self.most_at_once = 0
        self._running = 0
        self._lock = threading.Lock()
        self.port = 0
        self.base = ""

    def url(self, path: str) -> str:
        return f"{self.base}/{path}"

    def asked(self, path: str) -> int:
        """The number of answers for this path."""
        return sum(path == other for other, _status, _first in self.log)

    def time_of(self, path: str, etag: str) -> str:
        """When this version of the file has come, as in ``Last-Modified``."""
        with self._lock:
            number = self._changes.setdefault((path, etag), len(self._changes))
        return email.utils.formatdate(1_700_000_000 + 10 * number, usegmt=True)

    @contextlib.contextmanager
    def _one_more(self) -> Iterator[None]:
        with self._lock:
            self._running += 1
            self.most_at_once = max(self.most_at_once, self._running)
        try:
            yield
        finally:
            with self._lock:
                self._running -= 1


def _handler(web: Web) -> type[http.server.BaseHTTPRequestHandler]:
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self) -> None:
            self.timeout = web.idle
            super().setup()

        def do_HEAD(self) -> None:  # noqa: N802 - the name that http.server wants
            with web._one_more():
                self._answer(with_body=False)

        def do_GET(self) -> None:  # noqa: N802
            with web._one_more():
                self._answer(with_body=True)

        def _answer(self, *, with_body: bool) -> None:
            path = unquote(urlsplit(self.path).path.lstrip("/"))
            time.sleep(web.wait(path))
            data, other = web.files.get(path), web.status(path)
            if self.command == "HEAD" and web.status_of_head is not None:
                other = web.status_of_head
            if data is None or other is not None:
                other = 404 if other is None else other
                web.log.append((path, other, 0))
                self.send_error(other)
                return
            version = '"' + hashlib.sha256(data).hexdigest()[:16] + '"'
            etag = web.tag(data, version)
            if self.headers.get("If-Match", etag) != etag:
                web.log.append((path, 412, 0))
                self.send_error(412)
                return
            size, first, last = len(data), 0, len(data)
            asked = self.headers.get("Range", "") if web.has_ranges else ""
            condition = self.headers.get("If-Range") if web.has_conditions else None
            status = 200
            is_named = web.has_names_in_get or self.command == "HEAD"
            has_time = web.has_times and is_named
            time_of_change = web.time_of(path, version) if has_time else None
            known = (None, etag, time_of_change)
            if asked.startswith("bytes=") and condition in known:
                begin, _, end = asked[6:].partition("-")
                first = int(begin)
                last = min(int(end) + 1, size) if end else size
                status = 206 if first < last else 416
            web.log.append((path, status, first))
            self.send_response(status)
            names = {"ETag": etag} if web.has_etag and is_named else {}
            if time_of_change is not None:
                names["Last-Modified"] = time_of_change
            for name, value in web.names(self.command, names).items():
                self.send_header(name, value)
            if web.has_ranges:
                self.send_header("Accept-Ranges", "bytes")
            if status == 416:
                self.send_header("Content-Range", f"bytes */{size}")
                last = first
            elif status == 206:
                self.send_header("Content-Range", f"bytes {first}-{last - 1}/{size}")
            body, cut = data[first:last], web.cut(path)
            if with_body:
                web.sent.append((path, status))
            if web.is_chunked:
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                if with_body:
                    self.wfile.write(b"%x\r\n" % len(body))
                    self.wfile.write(body if cut is None else body[:cut])
                    self.wfile.write(b"\r\n0\r\n\r\n" if cut is None else b"")
                self.close_connection = cut is not None
                return
            self.send_header("Content-Length", str(last - first))
            self.end_headers()
            if with_body and web.halfway is not None:
                self.wfile.write(body[: len(body) // 2])
                web.halfway(path)
                self.wfile.write(body[len(body) // 2 :])
            elif with_body:
                # A client can close the connection when the headers are enough for it.
                with contextlib.suppress(ConnectionError):
                    self.wfile.write(body if cut is None else body[:cut])
            if cut is not None and cut < len(body):
                self.close_connection = True

        def log_message(self, *args: Any) -> None:
            pass

    return Handler


@contextlib.contextmanager
def serve() -> Iterator[Web]:
    """A server until the end of the block."""
    web = Web()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _handler(web))
    server.daemon_threads = True
    web.port = int(server.server_address[1])
    web.base = f"http://127.0.0.1:{web.port}"
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    try:
        yield web
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
