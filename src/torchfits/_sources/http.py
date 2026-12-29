"""HTTP(S) source: torchfits' own SSRF-guarded stack (internal).

Every request goes through :func:`torchfits.http_util.http_open`, which
resolves and pins each hop to public addresses. Downloads resume with
``Range`` + ``If-Range`` from the validators recorded in ``<tmp>.meta`` and
check their framing (Content-Length / Content-Range) before the cache layer
validates the payload. Public and presigned object-store HTTPS URLs use this
source too: no extra dependency, and the signature never reaches a log or a
cache path (see :func:`torchfits._sources.base.canonical_cache_key`).
"""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import os
import urllib.error
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from torchfits import _posix
from torchfits._errors import FITSFormatError, TorchFitsError
from torchfits.http_util import (
    _parse_http_content_range,
    build_http_opener,
    http_read_range,
    http_request,
    http_timeout,
)
from torchfits.http_util import http_open_keepalive as http_open

from .base import (
    CancelCheck,
    FetchResult,
    O_CLOEXEC,
    O_NOFOLLOW,
    Progress,
    Source,
    SourceVersion,
    TransientFetchError,
    durable,
    is_settled,
    parse_retry_after,
    transport_error,
    write_resume_state,
)

_CHUNK = 1024 * 1024
#: Bodies at least this long (or of unknown length) record their resume
#: validators in ``<tmp>.meta`` before the first byte, so even a killed
#: process can resume; a shorter one records them only when it fails.
RESUME_MIN_BYTES = 1024 * 1024
# Bodies up to this size are handed to the cache in memory for validation.
_PAYLOAD_MAX = 1024 * 1024


def _read_resume_validators(meta_path: Path) -> dict[str, Any]:
    try:
        data = json.loads(meta_path.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _content_length(raw: str | None) -> int | None:
    """A ``Content-Length`` of ASCII digits, else ``None`` (absent).

    ``str.isdigit`` and ``int`` also take other scripts' digits ("²", "٣"),
    signs, underscores and spaces, none of which frame an HTTP body.
    """
    if raw and raw.isascii() and raw.isdigit():
        return int(raw)
    return None


class _OtherVersion(Exception):
    """The rest of a file belongs to another version of it than the partial does."""


def _is_other_version(stored: dict[str, Any], headers: Any, size: int | None) -> bool:
    """Whether the validators of a partial and the ones of its rest contradict each other.

    ``If-Range`` asks the server for this comparison, but not every one knows it.
    """
    there = {
        "etag": headers.get("ETag"),
        "last_modified": headers.get("Last-Modified"),
        "size": size,
    }
    for name, value in there.items():
        if value is not None and stored.get(name) not in (None, value):
            return True
    return False


def _version_from_headers(headers: Any, size: int | None) -> SourceVersion:
    etag = headers.get("ETag") if headers is not None else None
    last_modified = headers.get("Last-Modified") if headers is not None else None
    return SourceVersion(size, etag or last_modified or None, last_modified or None)


@contextlib.contextmanager
def _errors_name(shown: str, *, http_statuses: bool = True) -> Iterator[None]:
    """Let the errors of a request name its URL, as :func:`_http_error` and
    :func:`~torchfits._sources.base.transport_error` do."""
    try:
        yield
    except TorchFitsError:
        raise
    except urllib.error.HTTPError as exc:
        if not http_statuses:
            raise
        raise _http_error(shown, exc) from None
    except (http.client.HTTPException, OSError) as exc:
        raise transport_error(shown, exc) from exc


class HttpSource(Source):
    """``http://`` / ``https://`` URL."""

    require_fits_magic = True
    # A response fetch_small opened for a body too large to keep in memory.
    _primed: Any = None

    def fetch_small(self, limit: int) -> FetchResult | None:
        with _errors_name(self.display):
            response = http_open(self.uri, timeout=http_timeout())
        status = getattr(response, "status", None) or response.getcode()
        expected = _content_length(response.headers.get("Content-Length"))
        if status != 200 or expected is None or expected > limit:
            # Large, unframed or unusual: the regular download continues
            # this response under the entry lock.
            self.release()
            self._primed = response
            return None
        with response, _errors_name(self.display):
            body = response.read(expected) if expected else b""
        if len(body) != expected:
            raise TransientFetchError(
                f"{self.display}: short download ({len(body)} bytes, "
                f"expected {expected})"
            )
        if not body:
            raise FITSFormatError(f"{self.display}: empty download")
        return FetchResult(
            framed=True,
            version=_version_from_headers(response.headers, expected),
            payload=body,
            resume_state=False,
        )

    def go_on_with(self, response: Any) -> None:
        """Take the unread *response* of a request for this file as the first answer."""
        self.release()
        self._primed = response

    def release(self) -> None:
        primed, self._primed = self._primed, None
        if primed is not None:
            try:
                primed.close()
            except Exception:
                pass

    def stat(self) -> SourceVersion:
        with _errors_name(self.display):
            try:
                request = http_request(self.uri, method="HEAD")
                with build_http_opener().open(request, timeout=http_timeout()) as resp:
                    size = _content_length(resp.headers.get("Content-Length"))
                    return _version_from_headers(resp.headers, size)
            except urllib.error.HTTPError as exc:
                if exc.code not in (403, 405, 501):
                    raise
            # HEAD refused, as with 403 for a URL that is signed for GET only: a
            # one-byte Range GET carries the same validators.
            with http_open(self.uri, headers={"Range": "bytes=0-0"}) as resp:
                parsed = _parse_http_content_range(resp.headers.get("Content-Range"))
                size = parsed[2] if parsed is not None else None
                return _version_from_headers(resp.headers, size)

    def read_range(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        with _errors_name(self.display):
            return http_read_range(self.uri, offset, offset + length - 1)

    def download(
        self,
        tmp: Path,
        *,
        check: CancelCheck | None = None,
        progress: Progress | None = None,
    ) -> FetchResult:
        url = self.uri
        shown = self.display
        meta_path = Path(str(tmp) + ".meta")
        try:
            existing = os.stat(tmp).st_size
            leftover = True
        except FileNotFoundError:
            existing, leftover = 0, False
        validators = _read_resume_validators(meta_path) if existing > 0 else {}
        headers: dict[str, str] = {}
        if existing > 0:
            if not (validators.get("etag") or validators.get("last_modified")):
                # A leftover partial without a validator cannot be checked
                # against the current remote content: restart cleanly rather
                # than risk gluing old bytes onto new ones.
                tmp.unlink(missing_ok=True)
                existing = 0
            else:
                headers["Range"] = f"bytes={existing}-"
                headers["If-Range"] = (
                    validators.get("etag") or validators["last_modified"]
                )
        primed, self._primed = self._primed, None
        if primed is not None and headers:
            # A partial to resume: the primed whole-body response is unused.
            primed.close()
            primed = None
        response = primed
        try:
            if response is None:
                with _errors_name(shown, http_statuses=False):
                    response = http_open(
                        url, headers=headers or None, timeout=http_timeout()
                    )
            with response:
                return self._consume(
                    response, tmp, meta_path, existing, check, progress, shown, leftover
                )
        except _OtherVersion:
            tmp.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
            return self.download(tmp, check=check, progress=progress)
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and "Range" in headers:
                # Resume offset at/behind EOF (interrupted after the last byte,
                # or the remote changed size): the partial is dead. Drop it and
                # fetch cleanly instead of retrying the same doomed Range.
                tmp.unlink(missing_ok=True)
                meta_path.unlink(missing_ok=True)
                return self.download(tmp, check=check, progress=progress)
            raise _http_error(shown, exc) from None

    def _consume(
        self,
        response: Any,
        tmp: Path,
        meta_path: Path,
        existing: int,
        check: CancelCheck | None,
        progress: Progress | None,
        shown: str,
        leftover: bool = True,
    ) -> FetchResult:
        status = getattr(response, "status", None) or response.getcode()
        if status not in (200, 206):
            # 202 Accepted, 204 No Content, ...: whatever body comes with
            # them is not the object's bytes, never a cache payload.
            err = OSError(f"{shown}: HTTP {status} is not the requested object")
            err.http_status = status  # type: ignore[attr-defined]
            raise err
        content_range = _parse_http_content_range(response.headers.get("Content-Range"))
        # Server ignored Range → restart from scratch.
        append = (
            status == 206
            and existing > 0
            and content_range is not None
            and content_range[0] == existing
        )
        if status == 206 and content_range is None:
            raise OSError(f"{shown}: invalid or missing Content-Range")
        if status == 206 and existing > 0 and not append:
            raise OSError(
                f"{shown}: resumed response starts at "
                f"{None if content_range is None else content_range[0]}, "
                f"expected {existing}"
            )
        stored = _read_resume_validators(meta_path) if append else {}
        if append and content_range is not None:
            if _is_other_version(stored, response.headers, content_range[2]):
                raise _OtherVersion
        if not append:
            existing = 0
        mode = "ab" if append else "wb"
        # A malformed/duplicated length has the same trust level as an
        # absent one (connection-close framing, checked by the cache layer).
        expected = _content_length(response.headers.get("Content-Length"))
        wrote = 0
        etag = response.headers.get("ETag")
        last_modified = response.headers.get("Last-Modified")
        validators = json.dumps(
            {"etag": etag, "last_modified": last_modified, "size": expected}
        )
        # A file that has just changed can change again within the same second.
        is_pinned = bool(etag) or is_settled(response.headers)
        resumable = append
        if not append:
            # Capture validators so a later interrupted attempt can resume
            # safely (If-Range makes the server reject stale partials). A
            # small body records them only if it fails (below): writing and
            # removing a file per small object is a large share of its cost,
            # and a killed process merely refetches it.
            if is_pinned and (expected is None or expected >= RESUME_MIN_BYTES):
                write_resume_state(meta_path, validators)
                resumable = True
            elif leftover:
                # Only a leftover partial can have left resume state behind.
                meta_path.unlink(missing_ok=True)
        else:
            etag = etag or stored.get("etag")
            last_modified = last_modified or stored.get("last_modified")

        def keep_for_resume() -> bool:
            if not resumable and is_pinned and wrote > 0:
                try:
                    write_resume_state(meta_path, validators)
                except OSError:
                    return False
                return True
            return resumable

        # A small body is also kept in memory for validation (FetchResult.
        # payload), so the cache does not read the file back.
        kept: list[bytes] | None = [] if not append else None
        try:
            flags = os.O_WRONLY | os.O_CREAT | O_NOFOLLOW | O_CLOEXEC
            flags |= os.O_APPEND if append else os.O_TRUNC
            # Each piece goes to the file at once: the file system can suggest a buffer of
            # 4 MiB (CephFS), and a process that is killed would lose what is in it.
            fd = _posix.open(tmp, flags, 0o644)
            with os.fdopen(fd, mode, buffering=io.DEFAULT_BUFFER_SIZE) as handle:
                while True:
                    if check is not None:
                        check()
                    with _errors_name(shown):
                        chunk = response.read(_CHUNK)
                    if not chunk:
                        break
                    handle.write(chunk)
                    wrote += len(chunk)
                    if kept is not None:
                        if wrote <= _PAYLOAD_MAX:
                            kept.append(chunk)
                        else:
                            kept = None
                    if progress is not None:
                        progress(len(chunk))
                handle.flush()
                if durable():
                    os.fsync(handle.fileno())
        except BaseException:
            resumable = keep_for_resume()
            raise
        transfer_encoding = (response.headers.get("Transfer-Encoding") or "").lower()
        # Connection-close framing (no usable Content-Length, not chunked): a
        # clean EOF is indistinguishable from a connection dropped mid-body,
        # so the cache layer checks completeness from the payload itself.
        framed = expected is not None or "chunked" in transfer_encoding
        if expected is not None and wrote != expected:
            resumable = keep_for_resume()
            if not resumable:
                # Nothing to resume against: never keep the fragment.
                tmp.unlink(missing_ok=True)
            # A body cut short of its Content-Length is a dropped connection:
            # retryable, and resumable from the kept partial when validated.
            raise TransientFetchError(
                f"{shown}: short download ({wrote} bytes, expected {expected})"
            )
        if not append and wrote == 0:
            # A zero-byte body cannot be distinguished from a connection
            # dropped before the first chunk; never promote it to the
            # permanent cache (a cached empty file would be trusted forever).
            tmp.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
            raise FITSFormatError(f"{shown}: empty download")
        size: int | None = None
        if status == 206 and content_range is not None:
            range_start, range_end, total = content_range
            range_size = range_end - range_start + 1
            final_size = existing + wrote
            if (
                wrote != range_size
                or total is None
                or range_end + 1 != total
                or final_size != total
            ):
                raise OSError(
                    f"{shown}: incomplete Range download "
                    f"({final_size} bytes, total={total})"
                )
            size = total
        elif expected is not None:
            size = expected
        return FetchResult(
            framed=framed,
            version=SourceVersion(
                size, etag or last_modified or None, last_modified or None
            ),
            payload=None if kept is None else b"".join(kept),
            resume_state=resumable or leftover,
        )


def _http_error(shown: str, exc: urllib.error.HTTPError) -> OSError:
    """Re-raise an HTTP status without the request URL's secrets.

    ``HTTPError`` stringifies with the full (possibly presigned) URL; the
    replacement keeps the status and ``Retry-After`` but names the redacted
    URL. 5xx/429/408 come back as :class:`TransientFetchError`.
    """
    from .base import _TRANSIENT_HTTP

    message = f"{shown}: HTTP {exc.code} {exc.reason}"
    retry_after = (
        parse_retry_after(exc.headers.get("Retry-After"))
        if exc.headers is not None
        else None
    )
    if exc.code in _TRANSIENT_HTTP:
        err: OSError = TransientFetchError(message, retry_after=retry_after)
    elif exc.code in (401, 403):
        from .base import SourceAuthError

        err = SourceAuthError(message)
    elif exc.code in (404, 410):
        err = FileNotFoundError(message)
    else:
        err = OSError(message)
    err.http_status = exc.code  # type: ignore[attr-defined]
    return err
