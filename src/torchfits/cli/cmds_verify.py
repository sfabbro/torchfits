"""``torchfits verify`` — checksum and structure verification.

Self-contained by design: it reads DATASUM/CHECKSUM through the native reader
and never shells out to ``fitsverify``. Cross-checking the verdict against that
tool belongs in torchfits-harness, not in the library.

Before the checksums, the file is walked header by header
(``torchfits._fits_verify``; gzip and bzip2 files are decompressed, an
http(s) URL is downloaded once to a temporary file) so a file shorter than its
headers declare is an I/O error (exit 3) rather than "OK (no checksum
keywords)": a checksum cannot vouch for bytes that are missing, and a file
without checksum keywords would otherwise pass unchecked. ``--strict`` adds
the fitsverify-style standard checks of :func:`check_standard`.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import tempfile
import urllib.parse
from typing import Any, Iterator

import torchfits
from torchfits._fits_structure import FitsStructureError
from torchfits._fits_verify import ERROR, Issue, check_standard, walk_structure
from torchfits._io_engine.paths import cfitsio_base_path

from .common import (
    EXIT_OK,
    EXIT_VERIFY_FAIL,
    CliError,
    IoError,
    add_emit_format_args,
    add_file_jobs_arg,
    add_hdu_arg,
    emit_records,
    header_extname,
    resolve_emit_format,
    resolve_file_jobs,
    is_remote_path,
    native_progress,
    resolve_paths,
    run_file_jobs,
    selected_hdu_indices,
)


def add_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "verify",
        help="verify FITS checksum keywords",
        description=(
            "Verify DATASUM/CHECKSUM keywords. "
            "-J/--file-jobs fans out across files (Python thread pool)."
        ),
    )
    parser.add_argument("paths", nargs="*", help="FITS file paths")
    parser.add_argument(
        "--stdin", action="store_true", help="read paths from stdin (one per line)"
    )
    add_hdu_arg(parser)
    parser.add_argument(
        "--strict",
        action="store_true",
        help=(
            "also check FITS standard conformance like fitsverify (mandatory "
            "keywords and order, value formats and types, table columns, fill "
            "bytes); an error fails with exit 4"
        ),
    )
    add_emit_format_args(parser)
    add_file_jobs_arg(parser)
    parser.set_defaults(func=run)


@contextlib.contextmanager
def _local_copy(path: str) -> Iterator[str]:
    """A local path holding the bytes of ``path``.

    An http(s) URL is downloaded once (through the SSRF-guarded opener) into
    a temporary directory removed afterwards, so the checksums and the
    structure walk read the same bytes. Everything else passes through
    unchanged.
    """
    lowered = path.lower()
    if not lowered.startswith(("http://", "https://")):
        yield path
        return
    from torchfits.http_util import HttpBlockedError, http_open

    name = os.path.basename(urllib.parse.urlsplit(path).path) or "remote.fits"
    with tempfile.TemporaryDirectory(prefix="torchfits-verify-") as tmp:
        local = os.path.join(tmp, name)
        try:
            with http_open(path) as response, open(local, "wb") as dest:
                shutil.copyfileobj(response, dest, 1 << 20)
        except HttpBlockedError as exc:
            raise IoError(str(exc)) from exc
        except OSError as exc:
            raise IoError(f"{path}: download failed: {exc}") from exc
        yield local


def _check_structure(path: str, local: str, strict: bool) -> list[Issue]:
    """Raise :class:`IoError` when the file is truncated; with ``strict``,
    return the fitsverify-style findings."""
    if is_remote_path(local):
        return []
    try:
        if strict:
            return check_standard(cfitsio_base_path(local)) or []
        walk_structure(cfitsio_base_path(local))
    except FitsStructureError as exc:
        raise IoError(f"{path}: truncated or unreadable FITS file: {exc}") from exc
    except OSError:
        # Missing/unreadable files are reported by torchfits.open, with the
        # same message every other command gives.
        pass
    return []


def _standard_errors(local: str, strict: bool) -> str:
    """With ``--strict``, the standard violations that explain why a file
    does not open (e.g. mandatory keywords out of order), as message lines."""
    if not strict or is_remote_path(local):
        return ""
    try:
        found = check_standard(cfitsio_base_path(local)) or []
    except (FitsStructureError, OSError):
        return ""
    lines = [
        f"\n  error: HDU {issue.hdu}: {issue.message}"
        for issue in found
        if issue.severity == ERROR
    ]
    return "".join(lines)


def _verify_one(
    path: str, hdu: str | None, strict: bool = False
) -> tuple[list[dict[str, Any]], bool]:
    with _local_copy(path) as local:
        return _verify_local(path, local, hdu, strict)


def _verify_local(
    path: str, local: str, hdu: str | None, strict: bool
) -> tuple[list[dict[str, Any]], bool]:
    try:
        with torchfits.open(local) as hdul:
            indices = selected_hdu_indices(len(hdul), hdu, path=path)
            # Reuse the headers already read by torchfits.open instead of
            # re-opening the file via read_header for every HDU (1 + 2N opens
            # per call down to 1 + N).
            headers = {index: hdul[index].header for index in indices}
    except CliError:
        raise
    except Exception as exc:
        detail = str(exc).replace(local, path)
        raise IoError(f"{path}: {detail}{_standard_errors(local, strict)}") from exc
    issues = _check_structure(path, local, strict)
    records: list[dict[str, Any]] = []
    all_ok = True
    for index in indices:
        try:
            with native_progress(f"{path}:{index}", "bytes"):
                result = torchfits.verify_checksums(local, hdu=index)
        except CliError:
            raise
        except Exception as exc:
            detail = str(exc).replace(local, path)
            raise IoError(f"{path}:{index} {detail}") from exc
        header = headers[index]
        ok = bool(result.get("ok"))
        status_str = str(result.get("status", "fail"))
        record: dict[str, Any] = {
            "file": path,
            "hdu": index,
            "name": header_extname(header, index),
            "ok": ok,
            "status": status_str,
            "datastatus": result.get("datastatus"),
            "hdustatus": result.get("hdustatus"),
        }
        if strict:
            found = [
                {"severity": issue.severity, "message": issue.message}
                for issue in issues
                if issue.hdu == index
            ]
            record["issues"] = found
            record["ok"] = ok = ok and not any(
                item["severity"] == ERROR for item in found
            )
        all_ok = all_ok and ok
        records.append(record)
    return records, all_ok


def run(args: argparse.Namespace) -> int:
    paths = resolve_paths(args.paths, use_stdin=args.stdin)
    file_jobs = resolve_file_jobs(int(args.file_jobs), len(paths))
    chunks = run_file_jobs(
        paths,
        lambda path: _verify_one(path, args.hdu, bool(args.strict)),
        file_jobs,
    )
    records: list[dict[str, Any]] = []
    all_ok = True
    for chunk_records, chunk_ok in chunks:
        records.extend(chunk_records)
        all_ok = all_ok and chunk_ok

    fmt = resolve_emit_format(args)
    if fmt == "text":
        for record in records:
            status = record["status"]
            issues = record.get("issues", [])
            if status == "fail":
                label = "FAIL"
            elif any(item["severity"] == ERROR for item in issues):
                label = "INVALID"
            elif status == "no_checksums":
                label = "OK (no checksum keywords)"
            else:
                label = "OK"
            print(
                f"{record['file']}:{record['hdu']} {record['name']} {label} "
                f"data={record['datastatus']} hdu={record['hdustatus']}"
            )
            for item in issues:
                print(f"  {item['severity']}: {item['message']}")
    else:
        emit_records(records, format=fmt)
    return EXIT_OK if all_ok else EXIT_VERIFY_FAIL
