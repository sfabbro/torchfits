"""``torchfits probe`` — quick file/URL metadata probe."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import math
import multiprocessing
import time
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


_DEFAULT_HEADER_BYTES = 2880 * 2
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
            f"remote header fetch limit (default: {_DEFAULT_HEADER_BYTES}; "
            f"maximum: {_MAX_HEADER_BYTES}); missing END is an error"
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
        chunk = handle.read(header_bytes)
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


def _complete_header_text(chunk: bytes, path: str) -> str:
    if len(chunk) < 2880:
        raise IoError(f"{path}: response too short for one FITS header block")
    for offset in range(0, len(chunk) - 79, 80):
        if chunk[offset : offset + 8] == b"END     ":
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
    record["type"] = "IMAGE" if naxis > 0 else "UNKNOWN"
    if naxis >= 1:
        record["naxis1"] = cards.get("NAXIS1")
    if naxis >= 2:
        record["naxis2"] = cards.get("NAXIS2")
    return record


def _probe_http_now(url: str, *, header_bytes: int, timeout: float) -> dict[str, Any]:
    from ..http_util import HttpBlockedError, http_open

    try:
        with http_open(
            url,
            headers={"Range": f"bytes=0-{header_bytes - 1}"},
            timeout=timeout,
        ) as response:
            chunk = response.read(header_bytes)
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
        _DEFAULT_HEADER_BYTES if args.header_bytes is None else int(args.header_bytes)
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
