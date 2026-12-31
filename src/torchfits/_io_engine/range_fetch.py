"""Byte-range transport for partial remote reads.

This module is the *seam* between partial remote reads and whatever moves the
bytes. The range cache (:mod:`._io_engine.range_cache`) only needs an object
with the :class:`RangeSource` shape:

* ``key`` -- a stable string naming the remote object (the cache key);
* ``stat()`` -- the current :class:`SourceStat` (size + validators);
* ``read_range(start, end, expect=...)`` -- the bytes ``[start, end)`` and the
  :class:`SourceStat` the server reported with them. With ``expect`` given the
  source must raise :class:`RangeSourceChanged` instead of returning bytes of
  another version of the object.

:class:`HttpRangeSource` implements it on torchfits' own HTTP stack: the SSRF
guard resolves and pins every host (``http_util``), redirects are followed
(and re-validated) once through the urllib opener, and the ranged GETs then
reuse HTTP/1.1 keep-alive connections from a small per-host pool. Any other
transport (an object-store client, a staged-file source) only has to provide
the same three members.
"""

from __future__ import annotations

from torchfits._errors import TorchFitsError
import errno
import http.client
import importlib
import logging
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from torchfits.http_util import (
    ascii_url,
    HttpBlockedError,
    HttpRangeNotSatisfied,
    ValidatingRedirectHandler,
    _PooledResponse,
    _parse_http_content_range,
    _pool_for,
    _refuse_when_offline,
    _uses_proxy,
    auth_headers,
    build_http_opener,
    http_request,
    http_timeout,
)
from torchfits.http_util import close_connection_pools as close_connection_pools
from torchfits._sources.objstore import time_of_change
from torchfits._sources.base import (
    transport_error,
    _TRANSIENT_HTTP,
    SourceAuthError,
    TransientFetchError,
    content_length,
    is_settled,
    tag_of_file,
    parse_retry_after,
    redact_uri,
)

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SourceStat:
    """Size and version validators of one remote object."""

    size: int
    etag: str | None = None
    last_modified: str | None = None
    #: Whether the server gave *last_modified* so long after that time that a later
    #: change has to have another one (:func:`is_settled`).
    has_old_time: bool = field(default=False, compare=False)

    @property
    def strong_etag(self) -> str | None:
        """The ETag when it is a strong validator (usable in ``If-Range``)."""
        if self.etag and not self.etag.startswith("W/"):
            return self.etag
        return None

    @property
    def pin(self) -> str | None:
        """What proves that two answers are about the same bytes, and what ``If-Range``
        asks for: a strong ETag, or the time of a file that is older than a minute
        (RFC 9110, 8.8.2.2)."""
        return self.strong_etag or (self.last_modified if self.has_old_time else None)

    @property
    def _name(self) -> str | None:
        """The ETag as every machine behind the address gives it."""
        return tag_of_file(self.etag, self.size, self.last_modified)

    @property
    def version(self) -> str:
        """One string that changes whenever the object does (cache identity)."""
        return f"{self.size}|{self._name or ''}|{self.last_modified or ''}"

    def same_version(self, other: SourceStat) -> bool:
        """True unless *other* proves a different version of the object.

        Sizes must match. A validator present on both sides must match; an
        ETag missing on one side (a CDN that drops ``ETag`` on ranged
        answers to an ``If-Range``/``If-Match`` request pinned to it) is not
        proof of a change. Without an ETag on either side, only an old time
        proves the same body: a rewrite can keep the size and, within the same
        second, the ``Last-Modified``.
        """
        if self.size != other.size:
            return False
        if not self.etag and not other.etag and self.pin is None:
            return False
        if self.etag and other.etag and self._name != other._name:
            return False
        if (
            self.last_modified
            and other.last_modified
            and self.last_modified != other.last_modified
        ):
            return False
        return True


class RangeSourceChanged(OSError, TorchFitsError):
    """The remote object changed while (or since) it was being read."""


class _OtherName(Exception):
    """Another machine behind the same address did not know the ETag that this one gives
    the same file."""


# The hosts that are several machines with an ETag of their own for each file. Requests
# to them ask for the time of the last change instead.
_hosts_with_names: set[str] = set()


class WholeAnswer(HttpRangeNotSatisfied):
    """A server that does not know ``Range`` has answered the first request with the whole
    file. Its body is still to be read from :attr:`response`: a service that makes the
    file for each request would need as long for another one."""

    def __init__(self, shown: str, response: Any) -> None:
        super().__init__(f"{shown}: server ignored the Range request (HTTP 200)")
        self.response = response


class RangeSource(Protocol):
    """What the range cache needs from a transport (see module docstring)."""

    @property
    def key(self) -> str: ...

    def stat(self) -> SourceStat: ...

    def read_range(
        self, start: int, end: int, *, expect: SourceStat | None = None
    ) -> tuple[bytes, SourceStat]: ...


def _status_error(shown: str, status: int, headers: Any = None) -> OSError:
    """The typed error of an HTTP error status (as for whole-file fetches):
    408/429/5xx are :class:`TransientFetchError` (with ``Retry-After``),
    401/403 :class:`SourceAuthError`, 404/410 :class:`FileNotFoundError`."""
    message = f"{shown}: HTTP {status}"
    err: OSError
    if status in _TRANSIENT_HTTP:
        retry_after = None
        if headers is not None:
            retry_after = parse_retry_after(headers.get("Retry-After"))
        err = TransientFetchError(message, retry_after=retry_after)
    elif status in (401, 403):
        err = SourceAuthError(message)
    elif status in (404, 410):
        err = FileNotFoundError(errno.ENOENT, message)
        err.args = (message,)
    else:
        err = OSError(message)
    err.http_status = status  # type: ignore[attr-defined]
    return err


_TYPED = (
    HttpBlockedError,
    HttpRangeNotSatisfied,
    TransientFetchError,
    FileNotFoundError,
    PermissionError,
)


def _stat_from_headers(headers: Any, total: int | None) -> SourceStat | None:
    if total is None:
        return None
    return SourceStat(
        size=int(total),
        etag=headers.get("ETag") or None,
        last_modified=headers.get("Last-Modified") or None,
        has_old_time=is_settled(headers),
    )


class HttpRangeSource:
    """:class:`RangeSource` over HTTP(S) with pinned keep-alive connections.

    The first request goes through :func:`http_util.http_open`, which follows
    and re-validates redirects; later ranged GETs go straight to the final
    URL over a pooled connection (or through urllib again when a proxy is
    configured for the scheme, or when a pooled request is redirected).
    Ranged GETs go out on a pooled connection from the first one; only a
    redirect (or a proxy) takes the urllib path.
    Credentials from ``TORCHFITS_HTTP_AUTHORIZATION`` / ``_TOKEN`` are sent to
    the final URL only when the redirect policy would have kept them.
    """

    def __init__(self, url: str) -> None:
        self._url = url
        # Error messages and logs name the URL without signatures/tokens.
        self._shown = redact_uri(url)
        self._request_url = ascii_url(url)
        self._final_url: str | None = None
        self._send_auth = True
        self._lock = threading.Lock()

    @property
    def key(self) -> str:
        return self._url

    @property
    def url(self) -> str:
        return self._url

    @property
    def display(self) -> str:
        """The URL with credentials and signatures redacted."""
        return self._shown

    def stat(self) -> SourceStat:
        _data, st = self.read_range(0, 1)
        return st

    # -- request helpers --------------------------------------------------

    def _range_headers(
        self, start: int, end: int, expect: SourceStat | None
    ) -> dict[str, str]:
        headers = {"Range": f"bytes={start}-{end - 1}"}
        if expect is not None:
            if_range = expect.pin or expect.last_modified
            if expect.has_old_time and self._host() in _hosts_with_names:
                if_range = expect.last_modified
            if if_range:
                headers["If-Range"] = if_range
        return headers

    def _check(
        self,
        status: int,
        headers: Any,
        data: bytes,
        start: int,
        end: int,
        expect: SourceStat | None,
        if_range: str | None,
    ) -> tuple[bytes, SourceStat]:
        if status == 200:
            if if_range is not None:
                # If-Range answered with the whole object: it changed, unless only the
                # name of this version is another one here.
                size = content_length(headers.get("Content-Length"))
                there = _stat_from_headers(headers, size)
                if (
                    expect is not None
                    and expect.has_old_time
                    and if_range != expect.last_modified
                    and there is not None
                    and there.etag != expect.etag
                    and there.last_modified == expect.last_modified
                    and expect.same_version(there)
                ):
                    raise _OtherName
                raise RangeSourceChanged(
                    f"{self._shown}: remote file changed (If-Range answered 200)"
                )
            raise HttpRangeNotSatisfied(
                f"{self._shown}: server ignored the Range request (HTTP 200)"
            )
        if status >= 400:
            raise _status_error(self._shown, status, headers)
        if status != 206:
            raise HttpRangeNotSatisfied(
                f"{self._shown}: Range not satisfied (HTTP {status}, start={start})"
            )
        parsed = _parse_http_content_range(headers.get("Content-Range"))
        if parsed is None or parsed[0] != start:
            raise HttpRangeNotSatisfied(
                f"{self._shown}: invalid Content-Range "
                f"{headers.get('Content-Range')!r} for start={start}"
            )
        _rs, range_end, total = parsed
        st = _stat_from_headers(headers, total)
        if st is None:
            raise HttpRangeNotSatisfied(
                f"{self._shown}: Content-Range without a total size"
            )
        if expect is not None and not expect.same_version(st):
            raise RangeSourceChanged(
                f"{self._shown}: remote file changed (now {st.version!r}, "
                f"cached {expect.version!r})"
            )
        want = min(end, st.size) - start
        if len(data) != want or range_end + 1 != start + want:
            # A connection dropped mid-body: worth another request.
            raise TransientFetchError(
                f"{self._shown}: short Range body ({len(data)} bytes, "
                f"expected {want} at offset {start})"
            )
        return data, st

    def _read_via_urllib(
        self, start: int, end: int, expect: SourceStat | None
    ) -> tuple[bytes, SourceStat]:
        url = self._final_url or self._request_url
        headers = self._range_headers(start, end, expect)
        try:
            request = http_request(url, headers=headers)
            if not self._send_auth:
                # http_request adds the auth env headers: the final URL is on
                # an origin the redirect policy would not send them to.
                for name in auth_headers():
                    request.remove_header(name.capitalize())
            opener = build_http_opener()
            answer = opener.open(request, timeout=http_timeout())
            if answer.getcode() == 200 and not start and "If-Range" not in headers:
                raise WholeAnswer(self._shown, answer)
            with answer as response:
                status = getattr(response, "status", None) or response.getcode()
                if status == 206 or status == 200 and "If-Range" in headers:
                    data = bytes(response.read(end - start)) if status == 206 else b""
                else:
                    data = b""
                final = response.geturl() if hasattr(response, "geturl") else url
                result = self._check(
                    status,
                    response.headers,
                    data,
                    start,
                    end,
                    expect,
                    headers.get("If-Range"),
                )
        except (*_TYPED, RangeSourceChanged, _OtherName):
            raise
        except urllib.error.HTTPError as exc:
            if exc.code == 416:
                raise HttpRangeNotSatisfied(
                    f"{self._shown}: Range not satisfied (HTTP 416, start={start})"
                ) from exc
            raise _status_error(self._shown, exc.code, exc.headers) from exc
        except Exception as exc:
            raise transport_error(self._shown, exc) from exc
        with self._lock:
            if self._final_url is None:
                self._final_url = final or self._request_url
                if self._final_url != self._request_url:
                    # Same credential policy as the redirect handler.
                    self._send_auth = ValidatingRedirectHandler()._keep_credentials(
                        self._request_url, self._final_url
                    )
        return result

    def _read_pooled(
        self, start: int, end: int, expect: SourceStat | None
    ) -> tuple[bytes, SourceStat] | None:
        """One ranged GET on a keep-alive connection; ``None`` = use urllib."""
        url = self._final_url or self._request_url
        pool = _pool_for(url)
        parts = urllib.parse.urlsplit(url)
        target = parts.path or "/"
        if parts.query:
            target += "?" + parts.query
        headers = self._range_headers(start, end, expect)
        if self._send_auth:
            headers.update(auth_headers())
        headers.setdefault("User-Agent", "torchfits")
        try:
            conn, response = pool.ask(target, headers, http_timeout())
        except (http.client.HTTPException, OSError) as exc:
            raise transport_error(self._shown, exc) from exc
        try:
            status = response.status
            if status in (301, 302, 303, 307, 308):
                response.read()
                conn.close()
                return None
            if status == 416:
                response.read()
                if response.will_close:
                    conn.close()
                else:
                    pool.put(conn)
                raise HttpRangeNotSatisfied(
                    f"{self._shown}: Range not satisfied (HTTP 416, start={start})"
                )
            if status == 206:
                data = response.read()
            elif status == 200 and not start and "If-Range" not in headers:
                raise WholeAnswer(
                    self._shown, _PooledResponse(url, conn, response, pool)
                )
            else:
                # Never download a whole object by accident: drop the
                # connection instead of draining a 200 body.
                data = b""
                conn.close()
                return self._check(
                    status,
                    response.headers,
                    data,
                    start,
                    end,
                    expect,
                    headers.get("If-Range"),
                )
        except (*_TYPED, RangeSourceChanged, _OtherName):
            raise
        except (http.client.HTTPException, OSError) as exc:
            conn.close()
            raise transport_error(self._shown, exc) from exc
        if response.will_close:
            conn.close()
        else:
            pool.put(conn)
        return self._check(
            status,
            response.headers,
            data,
            start,
            end,
            expect,
            headers.get("If-Range"),
        )

    def open_stream(self, start: int = 0) -> tuple[Any, SourceStat]:
        """An open-ended ranged GET (``bytes=start-``), unread; and the stat.

        The caller reads as much of the body as it wants (``.read(n)``) and
        closes it. Used for a read that will consume the object from the
        start, so that its first round trip also carries the data.
        """
        _refuse_when_offline(self._url)
        url = self._final_url or self._request_url
        headers = {"Range": f"bytes={start}-"}
        try:
            request = http_request(url, headers=headers)
            if not self._send_auth:
                for name in auth_headers():
                    request.remove_header(name.capitalize())
            response = build_http_opener().open(request, timeout=http_timeout())
        except _TYPED:
            raise
        except urllib.error.HTTPError as exc:
            if exc.code == 416:
                raise HttpRangeNotSatisfied(
                    f"{self._shown}: Range not satisfied (HTTP 416, start={start})"
                ) from exc
            raise _status_error(self._shown, exc.code, exc.headers) from exc
        except Exception as exc:
            raise transport_error(self._shown, exc) from exc
        status = getattr(response, "status", None) or response.getcode()
        if status == 200 and not start:
            raise WholeAnswer(self._shown, response)
        parsed = _parse_http_content_range(response.headers.get("Content-Range"))
        st = _stat_from_headers(response.headers, None if parsed is None else parsed[2])
        if status != 206 or parsed is None or parsed[0] != start or st is None:
            response.close()
            if status >= 400:
                raise _status_error(self._shown, status, response.headers)
            raise HttpRangeNotSatisfied(
                f"{self._shown}: Range not satisfied (HTTP {status}, start={start})"
            )
        final = response.geturl() if hasattr(response, "geturl") else url
        with self._lock:
            if self._final_url is None:
                self._final_url = final or self._request_url
                if self._final_url != self._request_url:
                    self._send_auth = ValidatingRedirectHandler()._keep_credentials(
                        self._request_url, self._final_url
                    )
        return response, st

    def read_range(
        self, start: int, end: int, *, expect: SourceStat | None = None
    ) -> tuple[bytes, SourceStat]:
        """Bytes ``[start, end)`` (clamped to the object size) and its stat."""
        if start < 0 or end <= start:
            raise ValueError(f"invalid byte range [{start}, {end})")
        # Pooled keep-alive requests bypass http_open: check here.
        _refuse_when_offline(self._url)
        try:
            return self._read_once(start, end, expect)
        except _OtherName:
            _hosts_with_names.add(self._host())
            return self._read_once(start, end, expect)

    def _host(self) -> str:
        return urllib.parse.urlsplit(self._final_url or self._request_url).netloc

    def _read_once(
        self, start: int, end: int, expect: SourceStat | None
    ) -> tuple[bytes, SourceStat]:
        target = self._final_url or self._request_url
        if _uses_proxy(target):
            return self._read_via_urllib(start, end, expect)
        # Pooled keep-alive first, the very first request too (no urllib
        # opener to build, and its connection serves the next ranges); a
        # redirect answers None and urllib follows (and re-checks) it.
        result = self._read_pooled(start, end, expect)
        if result is None:
            return self._read_via_urllib(start, end, expect)
        if self._final_url is None:
            with self._lock:
                if self._final_url is None:
                    self._final_url = self._request_url
        return result


# ---------------------------------------------------------------------------
# object stores (s3://, gs://, az://) through the optional obstore package
# ---------------------------------------------------------------------------


def _object_stat(meta: Any) -> SourceStat:
    size = meta.get("size") if hasattr(meta, "get") else None
    if size is None:
        raise HttpRangeNotSatisfied("object store did not report the object size")
    etag = meta.get("e_tag") or None
    return SourceStat(
        size=int(size),
        etag=str(etag) if etag else None,
        last_modified=time_of_change(meta),
    )


class _ObjectStream:
    """``read(n)`` / ``close()`` over an obstore streamed GET body."""

    def __init__(self, result: Any, shown: str) -> None:
        self._chunks = iter(result.stream(min_chunk_size=1 << 20))
        self._buf = bytearray()
        self._shown = shown

    def read(self, n: int) -> bytes:
        while len(self._buf) < n and self._chunks is not None:
            try:
                chunk = next(self._chunks)
            except StopIteration:
                self._chunks = None
                break
            except Exception as exc:
                from torchfits._sources.objstore import _map_error

                self._chunks = None
                raise _map_error(exc, self._shown) from None
            self._buf += memoryview(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def close(self) -> None:
        self._chunks = None
        self._buf = bytearray()


class ObjectStoreRangeSource:
    """:class:`RangeSource` over an object store.

    Ranged GETs pinned to the cached version with ``If-Match`` on the
    object's ETag (a changed object answers 412: :class:`RangeSourceChanged`),
    through the same obstore client, credentials chain and error mapping as
    whole-object fetches (:class:`torchfits._sources.ObjectStoreSource`).
    """

    def __init__(self, url: str) -> None:
        from torchfits._sources.objstore import ObjectStoreSource

        self._source = ObjectStoreSource(url)

    @property
    def key(self) -> str:
        return self._source.cache_key

    @property
    def display(self) -> str:
        return self._source.display

    def _call(self, fn: Any) -> Any:
        """``fn(obstore)``, with obstore errors mapped (412: changed)."""
        from torchfits._sources.objstore import _map_error, obstore_module

        _refuse_when_offline(self.display)
        obs = obstore_module()
        try:
            return fn(obs)
        except Exception as exc:
            PreconditionError: Any
            try:
                PreconditionError = importlib.import_module(
                    "obstore.exceptions"
                ).PreconditionError
            except ImportError:  # pragma: no cover
                PreconditionError = ()
            if isinstance(exc, PreconditionError):
                raise RangeSourceChanged(
                    f"{self.display}: object changed (ETag no longer matches)"
                ) from None
            raise _map_error(exc, self.display) from None

    def _get(self, etag: str | None, rng: Any) -> Any:
        options = self._source._options(etag, rng)
        return self._call(
            lambda obs: obs.get(
                self._source._store(), self._source.key, options=options
            )
        )

    def stat(self) -> SourceStat:
        return _object_stat(self._call(self._source._head_meta))

    def read_range(
        self, start: int, end: int, *, expect: SourceStat | None = None
    ) -> tuple[bytes, SourceStat]:
        if start < 0 or end <= start:
            raise ValueError(f"invalid byte range [{start}, {end})")
        if expect is not None:
            end = min(end, expect.size)
            if start >= end:
                raise HttpRangeNotSatisfied(
                    f"{self.display}: range starts at {start}, past the end"
                )
        result = self._get(expect.etag if expect is not None else None, (start, end))
        st = _object_stat(result.meta)
        if expect is not None and not expect.same_version(st):
            raise RangeSourceChanged(
                f"{self.display}: object changed (now {st.version!r}, "
                f"cached {expect.version!r})"
            )
        try:
            data = bytes(result.bytes())
        except Exception as exc:
            from torchfits._sources.objstore import _map_error

            raise _map_error(exc, self.display) from None
        want = min(end, st.size) - start
        if len(data) != want:
            raise TransientFetchError(
                f"{self.display}: short range ({len(data)} bytes, expected "
                f"{want} at offset {start})"
            )
        return data, st

    def open_stream(self, start: int = 0) -> tuple[Any, SourceStat]:
        """An open-ended GET from *start*, unread (see HttpRangeSource)."""
        result = self._get(None, {"offset": start})
        return _ObjectStream(result, self.display), _object_stat(result.meta)


def is_range_url(path: Any) -> bool:
    """True for a URL partial reads can serve: ``http(s)://`` or an object
    store (``s3://``, ``gs://``, ``az://``, ...)."""
    if not isinstance(path, str):
        return False
    if path[:8].lower().startswith(("http://", "https://")):
        return True
    from torchfits._sources.objstore import is_object_store_url

    return is_object_store_url(path)


def range_source_for(url: str) -> RangeSource:
    """The :class:`RangeSource` of *url* (HTTP(S) or object store)."""
    if url[:8].lower().startswith(("http://", "https://")):
        return HttpRangeSource(url)
    return ObjectStoreRangeSource(url)
