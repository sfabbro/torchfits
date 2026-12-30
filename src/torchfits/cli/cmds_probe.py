"""``torchfits probe`` — quick file/URL metadata probe."""

from __future__ import annotations

import argparse
import bz2
import contextlib
import importlib
import importlib.util
import math
import multiprocessing
import time
import zlib
from collections.abc import Callable
from multiprocessing.connection import Connection
from typing import Any, cast

from ..header_parser import header_text_from_bytes
from ..vos_uri import is_vos_path, normalize_vos_uri
from .cmds_info import run as info_run
from .common import (
    EXIT_OK,
    IoError,
    UsageError,
    add_emit_format_args,
    add_hdu_arg,
    emit_records,
    is_remote_path,
    resolve_emit_format,
    resolve_paths,
)


def __getattr__(name: str) -> Any:
    # Re-exports for code that imports these private names from this module,
    # resolved on first use: importing the HTTP stack (http.client, ssl,
    # urllib.request) costs every CLI start ~25 ms.
    if name == "_is_internal_url":
        from ..http_util import is_internal_url

        return is_internal_url
    if name == "_ValidatingRedirectHandler":
        from ..http_util import ValidatingRedirectHandler

        return ValidatingRedirectHandler
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


#: What the first request asks for. Headers of more than two blocks are the rule in
#: archives, and most have less than ten.
_FIRST_HEADER_BYTES = 2880 * 10
_DEFAULT_TIMEOUT = 30.0
_MAX_HEADER_BYTES = 16 * 1024 * 1024


def add_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "probe",
        help="probe local files (like info) or remote HTTP(S)/vos header peek",
    )
    parser.add_argument("paths", nargs="*", help="FITS paths or URLs")
    parser.add_argument(
        "--stdin", action="store_true", help="read paths from stdin (one per line)"
    )
    add_hdu_arg(
        parser,
        help="comma-separated HDU indices (local files only)",
    )
    parser.add_argument(
        "--header-bytes",
        type=int,
        default=None,
        dest="header_bytes",
        help=(
            "read no more than this of a remote header (default and maximum: "
            f"{_MAX_HEADER_BYTES}); missing END is an error"
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help=f"remote operation deadline seconds (default: {_DEFAULT_TIMEOUT}; remote only)",
    )
    add_emit_format_args(parser)
    parser.set_defaults(func=run)


_VOS_MISSING = (
    "vos: probe requires the optional 'vos' package "
    "(pip/pixi install vos); HTTP(S) probe needs no extra dep"
)


def _read_header(read: Callable[[int], bytes], most: int) -> bytes:
    """What ``read(size)`` gives until the header has its end, or *most* bytes have come,
    or nothing more does. A file that is all gzip or bzip2 is unpacked."""
    chunk, came = b"", 0
    packed: _Packed | None = None
    while _end_of_header(chunk) is None and max(came, len(chunk)) < most:
        more = read(min(4 * came or _FIRST_HEADER_BYTES, most - came))
        if not more:
            break
        if not came and _unpacker(more) is not None:
            packed = _Packed()
        came += len(more)
        chunk += more if packed is None else packed.unpack(more, most - len(chunk))
        if chunk[:6] != b"SIMPLE"[: len(chunk)]:
            raise OSError(f"this is not a FITS file, for it begins with {chunk[:16]!r}")
        if packed is not None and packed.is_over:
            break
    return chunk


def _unpacker(begin: bytes) -> Any:
    if begin.startswith(b"\x1f\x8b"):
        return zlib.decompressobj(wbits=31)
    if begin.startswith(b"BZh"):
        return bz2.BZ2Decompressor()
    return None


class _Packed:
    """A gzip or bzip2 file that arrives piece by piece. What bgzip and pbzip2 have packed
    is one member behind the other, and a member can end anywhere in a piece."""

    def __init__(self) -> None:
        self.is_over = False
        self._member: Any = None
        self._rest = b""

    def unpack(self, more: bytes, most: int) -> bytes:
        self._rest += more
        done = b""
        while self._rest and len(done) < most:
            if self._member is None:
                if len(self._rest) < 3:
                    break  # too little to know what it is
                self._member = _unpacker(self._rest)
                if self._member is None:
                    self.is_over = True  # zeros, or something else
                    break
            done += self._member.decompress(self._rest, most - len(done))
            self._rest = self._member.unused_data
            if self._member.eof:
                self._member = None
        return done


def _probe_vos_now(path: str, *, header_bytes: int) -> dict[str, Any]:
    """Header probe via optional ``vos`` client (CANFAR VOSpace)."""
    # importlib: optional dep; avoids mypy import-not-found vs import-untyped flip-flop
    try:
        vos = importlib.import_module("vos")
    except ImportError as exc:
        raise UsageError(_VOS_MISSING) from exc
    uri = normalize_vos_uri(path)
    handle = None
    try:
        client = vos.Client()
        handle = client.open(uri, mode="rb")
        chunk = _read_header(handle.read, header_bytes)
    except Exception as exc:
        error = IoError(f"{path}: {exc}")
        if handle is not None:
            try:
                handle.close()
            except Exception as close_exc:
                error.add_note(f"closing the VOSpace handle also failed: {close_exc}")
        raise error from exc
    # The vos client can report a failed transfer only when the handle is
    # closed: a close error means the bytes read may not be trustworthy.
    try:
        handle.close()
    except Exception as exc:
        raise IoError(f"{path}: closing the VOSpace handle failed: {exc}") from exc
    if not chunk or len(chunk) < 2880:
        raise IoError(f"{path}: could not read FITS header from VOSpace")
    cards = _cards_map(_complete_header_text(chunk, path))
    return _remote_record(path, cards, source="vos")


def _deadline_worker(
    sender: Connection,
    operation: Callable[..., dict[str, Any]],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> None:
    try:
        sender.send(("ok", operation(*args, **kwargs)))
    except UsageError as exc:
        sender.send(("usage", str(exc)))
    except BaseException as exc:
        sender.send(("io", str(exc)))
    finally:
        sender.close()


def _call_with_deadline(
    operation: Callable[..., dict[str, Any]],
    *args: Any,
    deadline_seconds: float,
    **kwargs: Any,
) -> dict[str, Any]:
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(
        target=_deadline_worker,
        args=(sender, operation, args, kwargs),
        daemon=True,
    )
    deadline = time.monotonic() + deadline_seconds
    process.start()
    sender.close()
    try:
        remaining = max(0.0, deadline - time.monotonic())
        if not receiver.poll(remaining):
            raise IoError(f"remote probe timed out after {deadline_seconds:g} seconds")
        try:
            status, payload = receiver.recv()
        except EOFError as exc:
            raise IoError("remote probe worker exited without a result") from exc
        if status == "usage":
            raise UsageError(payload)
        if status == "io":
            raise IoError(payload)
        return cast(dict[str, Any], payload)
    finally:
        receiver.close()
        process.join(max(0.0, deadline - time.monotonic()))
        if process.is_alive():
            process.terminate()
            process.join(0.1)
        if process.is_alive() and hasattr(process, "kill"):
            process.kill()
            process.join(0.1)
        if not process.is_alive():
            process.close()


def _probe_vos(path: str, *, header_bytes: int, timeout: float) -> dict[str, Any]:
    # Refused here, before a worker is spawned: the worker imports vos in its
    # own fresh interpreter, so a caller that cannot import it got a worker
    # that might (and a usage error only after the spawn).
    try:
        missing = importlib.util.find_spec("vos") is None
    except (ImportError, ValueError):
        missing = False  # an odd module object: the worker decides
    if missing:
        raise UsageError(_VOS_MISSING)
    return _call_with_deadline(
        _probe_vos_now,
        path,
        header_bytes=header_bytes,
        deadline_seconds=timeout,
    )


def _is_http_path(path: str) -> bool:
    lowered = path.lower()
    return lowered.startswith("http://") or lowered.startswith("https://")


def _cards_map(header_text: str) -> dict[str, Any]:
    """read_header's mapping: a repeated keyword gives its first value."""
    from .._hdu.header import Header

    return dict(Header._from_text(header_text))


def _end_of_header(chunk: bytes) -> int | None:
    """Where the card ``END`` begins."""
    offset = chunk.find(b"END     ")
    while offset > 0 and offset % 80:
        offset = chunk.find(b"END     ", offset + 1)
    return offset if 0 <= offset <= len(chunk) - 80 else None


def _complete_header_text(chunk: bytes, path: str) -> str:
    if len(chunk) < 2880:
        raise IoError(f"{path}: response too short for one FITS header block")
    offset = _end_of_header(chunk)
    if offset is not None:
        return header_text_from_bytes(chunk[: offset + 80])
    raise IoError(
        f"{path}: FITS header truncated before END within {len(chunk)} fetched bytes"
    )


def _remote_record(path: str, cards: dict[str, Any], *, source: str) -> dict[str, Any]:
    record: dict[str, Any] = {
        "file": path,
        "hdu": 0,
        "simple": cards.get("SIMPLE"),
        "bitpix": cards.get("BITPIX"),
        "naxis": cards.get("NAXIS"),
        "source": source,
    }
    try:
        naxis = int(cards.get("NAXIS", 0) or 0)
    except (TypeError, ValueError):
        naxis = 0
    record["type"] = "IMAGE" if naxis > 0 else "EMPTY"
    if naxis >= 1:
        record["naxis1"] = cards.get("NAXIS1")
    if naxis >= 2:
        record["naxis2"] = cards.get("NAXIS2")
    return record


class _OtherVersion(OSError):
    """The file on the server is another one than in the answer before."""


class _HttpBody:
    """The bytes of a file on a server from the first one on, in one request for each part.
    A server that sends the whole file, whatever it is asked for, gets one request."""

    def __init__(self, url: str, timeout: float, *, in_parts: bool = True) -> None:
        self._url, self._timeout, self._in_parts = url, timeout, in_parts
        self._version: Any = None
        self._at, self._is_over = 0, False
        self._whole: Any = None

    def read(self, size: int) -> bytes:
        from urllib.error import HTTPError

        from ..http_util import http_open

        if self._is_over:
            return b""
        if self._whole is None:
            part = {"Range": f"bytes={self._at}-{self._at + size - 1}"}
            if not self._in_parts:
                part = {}
            try:
                response = http_open(self._url, headers=part, timeout=self._timeout)
            except HTTPError as exc:
                if exc.code != 416:
                    raise
                self._is_over = True  # the last part has ended with the file
                return b""
            if self._at and getattr(response, "status", 206) != 206:
                response.close()
                raise OSError("the server gave a part of the file, and then all of it")
            self._whole = response
            version = self._version_of(response)
            if self._at and version != self._version:
                self.close()
                raise _OtherVersion(f"{self._url}: the file has changed on its server")
            self._version = version
        more: bytes = self._whole.read(size)
        if len(more) < size and getattr(self._whole, "length", None):
            raise OSError("the connection broke off")
        if getattr(self._whole, "status", 206) == 206:
            self.close()
        self._at += len(more)
        self._is_over = len(more) < size
        return more

    @staticmethod
    def _version_of(response: Any) -> tuple[str | None, ...]:
        """What the answer says about the version of the file, and its size."""
        headers = getattr(response, "headers", None) or {}
        size = (headers.get("Content-Range") or "").rpartition("/")[2]
        return size, headers.get("ETag"), headers.get("Last-Modified")

    def close(self) -> None:
        whole, self._whole = self._whole, None
        if whole is not None:
            whole.close()


def _probe_http_now(url: str, *, header_bytes: int, timeout: float) -> dict[str, Any]:
    from ..http_util import HttpBlockedError

    def read(in_parts: bool) -> bytes:
        body = _HttpBody(url, timeout, in_parts=in_parts)
        with contextlib.closing(body):
            return _read_header(body.read, header_bytes)

    try:
        try:
            chunk = read(True)
        except _OtherVersion:
            chunk = read(False)  # one answer is of one version
    except HttpBlockedError as exc:
        raise IoError(str(exc)) from exc
    except Exception as exc:
        raise IoError(f"{url}: {exc}") from exc
    cards = _cards_map(_complete_header_text(chunk, url))
    return _remote_record(url, cards, source="http")


def _probe_http(url: str, *, header_bytes: int, timeout: float) -> dict[str, Any]:
    return _call_with_deadline(
        _probe_http_now,
        url,
        header_bytes=header_bytes,
        timeout=timeout,
        deadline_seconds=timeout,
    )


def run(args: argparse.Namespace) -> int:
    paths = resolve_paths(args.paths, use_stdin=args.stdin)
    remote_paths = [path for path in paths if is_remote_path(path)]
    local_paths = [path for path in paths if not is_remote_path(path)]
    if remote_paths and local_paths:
        raise UsageError("mixing local paths and remote URLs is not supported")

    if local_paths:
        if args.header_bytes is not None:
            raise UsageError("--header-bytes applies only to remote probe")
        if args.timeout is not None:
            raise UsageError("--timeout applies only to remote probe")
    if remote_paths and args.hdu is not None:
        raise UsageError("--hdu applies only to local probe")

    header_bytes = (
        _MAX_HEADER_BYTES if args.header_bytes is None else int(args.header_bytes)
    )
    if header_bytes < 2880 or header_bytes > _MAX_HEADER_BYTES:
        raise UsageError(f"--header-bytes must be between 2880 and {_MAX_HEADER_BYTES}")
    timeout = _DEFAULT_TIMEOUT if args.timeout is None else float(args.timeout)
    if not math.isfinite(timeout) or timeout <= 0:
        raise UsageError("--timeout must be a positive finite number of seconds")

    remote_records: list[dict[str, Any]] = []
    for path in remote_paths:
        if is_vos_path(path):
            remote_records.append(
                _probe_vos(path, header_bytes=header_bytes, timeout=timeout)
            )
            continue
        if _is_http_path(path):
            remote_records.append(
                _probe_http(path, header_bytes=header_bytes, timeout=timeout)
            )
            continue
        raise IoError(f"remote paths are not supported: {path}")

    if remote_paths:
        emit_records(remote_records, format=resolve_emit_format(args))
        return EXIT_OK

    args.paths = local_paths
    return info_run(args)
