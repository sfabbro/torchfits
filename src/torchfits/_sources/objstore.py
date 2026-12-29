"""Object-store source through the optional ``obstore`` package (internal).

``s3://`` (and ``s3a://``), ``gs://`` and ``az://`` / ``abfs[s]://`` URLs go
through `obstore <https://developmentseed.org/obstore/>`_ (Python bindings to
the Rust ``object_store`` crate), installed with ``pip install
torchfits[cloud]``. Credentials and endpoints come from obstore's standard
chains: environment variables (``AWS_ACCESS_KEY_ID``, ``AWS_ENDPOINT_URL``,
``GOOGLE_APPLICATION_CREDENTIALS``, ``AZURE_STORAGE_ACCOUNT_NAME``, ...),
instance metadata / workload identity, and web-identity tokens. torchfits never
logs them and scrubs their values from error messages.

Objects of :data:`PARALLEL_MIN_BYTES` or more are fetched as concurrent Range
GETs pinned to the object's ETag (``If-Match``), written in place with
``pwrite``; smaller ones stream, resuming a partial with an offset GET pinned
to the same ETag.

obstore works with threads of its own, which a forked child does not have: there, a
copy of it is loaded that starts anew (:func:`_load_anew`).
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.machinery
import importlib.util
import json
import os
import re
import sys
import tempfile
import threading
import urllib.parse
from datetime import timedelta
from pathlib import Path
from typing import Any

from torchfits import _posix
from torchfits._io_engine.paths import cfitsio_open_name
from torchfits._threads import DaemonPool
from torchfits.http_util import HttpRangeNotSatisfied

from .base import (
    _URL_IN_TEXT,
    AZURE_SCHEMES,
    O_CLOEXEC,
    O_NOFOLLOW,
    SECRET_ENV_VARS,
    CancelCheck,
    FetchResult,
    Progress,
    Source,
    SourceAuthError,
    SourceVersion,
    TransientFetchError,
    _signature_params,
    durable,
    write_resume_state,
    env_snapshot,
    redact_uri,
    scrub_secrets,
)

OBJECT_STORE_SCHEMES: tuple[str, ...] = ("s3", "s3a", "gs", *AZURE_SCHEMES)

#: Objects at least this large are fetched as concurrent ranged parts.
PARALLEL_MIN_BYTES = 32 * 1024 * 1024
#: Size of one ranged part.
PART_BYTES = 16 * 1024 * 1024
#: Concurrent ranged GETs for one object.
STREAMS = 8
_STREAM_CHUNK = 8 * 1024 * 1024
# A whole-object stream must finish within one request timeout.
_REQUEST_TIMEOUT = timedelta(seconds=600)

#: Ranged parts in flight per process, across objects (bounds memory:
#: each holds up to PART_BYTES).
_PARTS_AT_ONCE = 32
_part_slots = threading.BoundedSemaphore(_PARTS_AT_ONCE)

_stores: dict[tuple[str, str, str], Any] = {}
_stores_lock = threading.Lock()
_loading = threading.Lock()
_is_of_parent = False  # obstore is loaded, but its threads are those of the parent


def _start_child() -> None:
    # A forked worker must not wait for what threads of its parent have.
    global _part_slots, _stores_lock, _loading, _is_of_parent
    _part_slots = threading.BoundedSemaphore(_PARTS_AT_ONCE)
    _stores_lock = threading.Lock()
    _loading = threading.Lock()
    _stores.clear()
    _is_of_parent = "obstore" in sys.modules


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_start_child)


def is_object_store_url(path: str) -> bool:
    if not isinstance(path, str):
        return False
    scheme, sep, rest = cfitsio_open_name(path).partition("://")
    return bool(sep) and bool(rest) and scheme.lower() in OBJECT_STORE_SCHEMES


def _library_of(package: Any) -> str | None:
    """The file with the compiled code of obstore."""
    for folder in getattr(package, "__path__", ()):
        for suffix in importlib.machinery.EXTENSION_SUFFIXES:
            path = os.path.join(folder, "_obstore" + suffix)
            if os.path.isfile(path):
                return path
    return None


def _load_anew() -> None:
    """Load obstore once more in a forked child of a process that has loaded it.

    Its requests run on threads that it starts once in a process. In a child, they seem
    to be there and are not, so that the first request would never end. The compiled code
    keeps that in its memory, and the system loads a file only once. So the child loads a
    copy of the file, which takes some 6 ms.
    """
    parents = {
        name: sys.modules[name]
        for name in list(sys.modules)
        if name.partition(".")[0] == "obstore"
    }
    library = _library_of(parents["obstore"])
    if library is None:
        return
    full_name = "obstore._obstore"
    descriptor, path = -1, ""
    try:
        if hasattr(os, "memfd_create"):  # no folder has to allow programs in it
            descriptor = os.memfd_create("obstore", os.MFD_CLOEXEC)
            path = f"/proc/self/fd/{descriptor}"
        else:
            descriptor, path = tempfile.mkstemp(suffix=os.path.basename(library))
        with _posix.open_file(library) as file:
            _posix.pwrite_all(descriptor, file.read(), 0)
        for name in parents:
            del sys.modules[name]
        loader = importlib.machinery.ExtensionFileLoader(full_name, path)
        spec = importlib.util.spec_from_file_location(full_name, path, loader=loader)
        assert spec is not None
        module = importlib.util.module_from_spec(spec)
        loader.exec_module(module)
        sys.modules[full_name] = module
        importlib.import_module("obstore")
    except (OSError, ImportError) as exc:
        sys.modules.update(parents)
        raise RuntimeError(
            "obstore cannot be used in a process that was forked from one that has "
            "used it. Start the workers with multiprocessing_context='forkserver' "
            f"or 'spawn' ({exc})"
        ) from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if path and not path.startswith("/proc/"):
            os.unlink(path)


def obstore_module() -> Any:
    global _is_of_parent
    if _is_of_parent:
        with _loading:
            if _is_of_parent:
                _load_anew()
                _is_of_parent = False
    try:
        return importlib.import_module("obstore")
    except ImportError as exc:
        raise ImportError(
            "s3://, gs:// and az:// URLs need the optional 'obstore' package: "
            "pip install 'torchfits[cloud]' (or pixi add obstore)"
        ) from exc


# What says on which server a bucket is. If there are several, the first one counts.
_ENDPOINT_ENV = {
    "s3": ("AWS_ENDPOINT_URL_S3", "AWS_ENDPOINT_URL", "AWS_ENDPOINT"),
    "gs": ("GOOGLE_BASE_URL",),
    "az": ("AZURE_STORAGE_ENDPOINT", "AZURE_ENDPOINT"),
}
_SERVER_ENV = (
    *_ENDPOINT_ENV["s3"],
    *_ENDPOINT_ENV["gs"],
    *_ENDPOINT_ENV["az"],
    "AZURE_STORAGE_ACCOUNT_NAME",
    "AZURE_STORAGE_USE_EMULATOR",
)


def _provider(scheme: str) -> str:
    return "az" if scheme in AZURE_SCHEMES else scheme[:2]


def _endpoint(scheme: str) -> str | None:
    """The address of the server that the environment names, or None for the usual one."""
    for name in _ENDPOINT_ENV[_provider(scheme)]:
        value = os.environ.get(name, "").strip().rstrip("/")
        if value:
            return value
    return None


def server_env(url: str) -> tuple[Any, ...] | None:
    """The variables that say on which server the object *url* is, or None if *url* is
    not in an object store."""
    return env_snapshot(_SERVER_ENV) if is_object_store_url(url) else None


# The environment a store's configuration and credentials come from.
_STORE_ENV = (
    *SECRET_ENV_VARS,
    *_SERVER_ENV,
    "AWS_REGION",
    "AWS_DEFAULT_REGION",
    "AWS_ALLOW_HTTP",
    "AWS_SKIP_SIGNATURE",
    "AWS_PROFILE",
    "AWS_ROLE_ARN",
    "AWS_WEB_IDENTITY_TOKEN_FILE",
    "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
    "AWS_CONTAINER_CREDENTIALS_FULL_URI",
    "AWS_VIRTUAL_HOSTED_STYLE_REQUEST",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "GOOGLE_SERVICE_ACCOUNT",
    "GOOGLE_SERVICE_ACCOUNT_PATH",
    "GOOGLE_ALLOW_HTTP",
    "AZURE_CLIENT_ID",
    "AZURE_TENANT_ID",
    "AZURE_FEDERATED_TOKEN_FILE",
    "AZURE_ALLOW_HTTP",
)


def _credential_fingerprint() -> str:
    """Digest of the environment a store was built from.

    A store caches its static credentials; rebuilding it when they change
    (rotated or refreshed keys) keeps a long-lived process from failing
    with the old ones. Only a digest is kept, never the values; reading a
    fixed list of variables keeps this cheap enough to run per object.
    """
    h = hashlib.sha256()
    for name, value in zip(_STORE_ENV, env_snapshot(_STORE_ENV)):
        if value is not None:
            h.update(name.encode())
            h.update(b"\0")
            h.update(value if isinstance(value, bytes) else value.encode())
            h.update(b"\0")
    return h.hexdigest()


def _split_url(uri: str) -> tuple[str, str, str, str | None]:
    """The scheme, the bucket, the key, and the version that *uri* asks for (S3
    ``versionId``, Azure ``versionid``), or None for the latest one.

    The key is taken as it is, like in the commands of AWS and Google: ``%20``, ``#`` and
    ``?`` are characters of it.
    """
    scheme, _, rest = cfitsio_open_name(uri).partition("://")
    scheme = scheme.lower()
    bucket, _, key = rest.partition("/")
    user, _, host = bucket.rpartition("@")
    # "user:secret@bucket": the bucket is after the userinfo, which names no part of the
    # object (credentials come from the store's chain) and must not reach a store name, a
    # cache key or a message. In "abfss://container@account.dfs.core.windows.net", the
    # container is before it.
    if scheme not in AZURE_SCHEMES or ":" in user:
        bucket = host
    version = None
    head, mark, query = key.rpartition("?")
    if mark:
        found = urllib.parse.parse_qsl(query, keep_blank_values=True)
        given = {name.lower(): value for name, value in found}
        version = given.get("versionid") or None
        if version is not None or _signature_params(set(given)):
            key = head
    if not bucket or not key:
        raise ValueError(f"{redact_uri(uri)}: expected {scheme}://<bucket>/<key>")
    return scheme, bucket, key, version


_ALLOW_HTTP_ENV = {
    "s3": "AWS_ALLOW_HTTP",
    "s3a": "AWS_ALLOW_HTTP",
    "gs": "GOOGLE_ALLOW_HTTP",
    "az": "AZURE_ALLOW_HTTP",
    "azure": "AZURE_ALLOW_HTTP",
    "abfs": "AZURE_ALLOW_HTTP",
    "abfss": "AZURE_ALLOW_HTTP",
}


def _client_options(scheme: str) -> dict[str, Any]:
    """HTTP client options; explicit options replace obstore's environment
    reading, so the plain-HTTP opt-in (local MinIO/Azurite endpoints) is
    carried over from it."""
    options: dict[str, Any] = {"timeout": _REQUEST_TIMEOUT}
    flag = os.environ.get(_ALLOW_HTTP_ENV.get(scheme, ""), "").strip().lower()
    if flag in ("1", "true", "yes", "on"):
        options["allow_http"] = True
    return options


def _store_for(scheme: str, bucket: str) -> Any:
    fingerprint = _credential_fingerprint()
    cache_key = (scheme, bucket, fingerprint)
    with _stores_lock:
        store = _stores.get(cache_key)
        if store is not None:
            return store
    obstore_module()
    from_url: Any = importlib.import_module("obstore.store").from_url
    endpoint = _endpoint(scheme) if _provider(scheme) == "s3" else None
    try:
        store = from_url(
            f"{scheme}://{bucket}",
            **({"endpoint": endpoint} if endpoint else {}),
            client_options=_client_options(scheme),
            # torchfits retries whole transfers itself (resuming); obstore's
            # own per-request retries stay short so a failure surfaces fast.
            retry_config={"max_retries": 2, "retry_timeout": timedelta(seconds=30)},
        )
    except Exception as exc:
        raise OSError(
            f"{scheme}://{bucket}: cannot configure object store: "
            f"{scrub_secrets(str(exc))}"
        ) from None
    with _stores_lock:
        # Drop stores built from an older environment for this bucket.
        for old in [k for k in _stores if k[:2] == (scheme, bucket)]:
            del _stores[old]
        _stores[cache_key] = store
    return store


_AUTH_STATUSES = ("401", "403")
_TRANSIENT_STATUSES = ("429", "500", "502", "503", "504")


# "status code: 404", "HTTP status client error (404 Not Found)" and "code": 404.
_STATUS = re.compile(
    r"(?i)\b(?:status|http|code)\b[^0-9<\n]{0,40}([1-5][0-9]{2})(?![0-9])"
)


def _has_status(text: str, codes: tuple[str, ...]) -> bool:
    """*text* names one of the HTTP status *codes* where it speaks of the status. The
    same digits can be in the time that a request took ("in 403.2ms"), and in the ids
    that servers give to it."""
    return not set(codes).isdisjoint(_STATUS.findall(text))


def _without_names(text: str) -> str:
    """*text* without the names in it: an object can be called ``timeout-403.fits``."""
    text = _URL_IN_TEXT.sub("", text)
    text = re.sub(r"(?s)<(Key|Resource|BucketName)>.*?</\1>", "", text)
    return re.sub(r"Object at location .*? not found", "Object not found", text)


def _is_past_the_end(exc: BaseException) -> bool:
    """Whether the server has none of the bytes that were asked for (HTTP 416)."""
    text = _without_names(str(exc))
    return _has_status(text, ("416",)) or "InvalidRange" in text


def _map_error(exc: BaseException, shown: str) -> OSError:
    """Typed, secret-free error for an obstore failure."""
    obx: Any
    try:
        # Imported by name, like obstore itself above: the type check must
        # not depend on whether the optional package is installed.
        obx = importlib.import_module("obstore.exceptions")
    except ImportError:  # pragma: no cover - obstore is present if we got here
        obx = None
    # obstore appends a multi-line "Debug source:" dump; the first paragraph
    # names the operation, status and server message.
    detail = str(exc).split("\n\nDebug source:", 1)[0].strip()
    message = f"{shown}: {scrub_secrets(detail)}"
    if len(message) > 1000:
        message = message[:1000] + " ..."
    if isinstance(exc, FileNotFoundError):
        return FileNotFoundError(message)
    if isinstance(exc, PermissionError):
        return SourceAuthError(message)
    if obx is not None:
        if isinstance(exc, obx.NotFoundError):
            return FileNotFoundError(message)
        if isinstance(exc, (obx.PermissionDeniedError, obx.UnauthenticatedError)):
            return SourceAuthError(message)
        if isinstance(exc, obx.PreconditionError):
            # The object changed between parts (ETag no longer matches).
            return TransientFetchError(message + " (object changed during fetch)")
    if _is_past_the_end(exc):
        return HttpRangeNotSatisfied(message)
    text = _without_names(detail).lower()
    if any(
        marker in text
        for marker in (
            "invalidaccesskeyid",
            "signaturedoesnotmatch",
            "expiredtoken",
            "token has expired",
            "accessdenied",
            "access denied",
            "forbidden",
        )
    ) or _has_status(text, _AUTH_STATUSES):
        return SourceAuthError(message)
    if any(
        marker in text
        for marker in (
            "timed out",
            "timeout",
            "connection",
            "reset",
            "broken pipe",
            "slowdown",
            "slow down",
            "throttl",
            "too many requests",
            "server error",
            "incomplete",
            "unexpected eof",
            "error decoding response body",
            "request or response body error",
        )
    ) or _has_status(text, _TRANSIENT_STATUSES):
        return TransientFetchError(message)
    return OSError(message)


def time_of_change(meta: Any) -> str | None:
    """When an object was changed last, if the server says so. If not, obstore gives the
    first second of 1970."""
    changed = meta.get("last_modified")
    if changed is None or hasattr(changed, "timestamp") and not changed.timestamp():
        return None
    return str(changed)


def _version_from_meta(meta: Any) -> SourceVersion:
    size = meta.get("size") if hasattr(meta, "get") else None
    tag = None
    if hasattr(meta, "get"):
        tag = meta.get("e_tag") or meta.get("version")
        tag = tag or time_of_change(meta)
    return SourceVersion(int(size) if size is not None else None, tag)


def _etag_of(meta: Any) -> str | None:
    """What ``If-Match`` can ask for, unlike the other tags of a version."""
    return (meta.get("e_tag") or None) if hasattr(meta, "get") else None


class ObjectStoreSource(Source):
    """``s3://bucket/key``, ``gs://bucket/key`` or ``az://container/key``."""

    def __init__(self, uri: str) -> None:
        super().__init__(uri)
        self.scheme, self.bucket, self.key, self.version = _split_url(uri)

    @property
    def cache_key(self) -> str:
        """The name of the object, and of the server if the environment names one: on
        another server, or for another account, the same name is another object."""
        endpoint, bucket = _endpoint(self.scheme), self.bucket
        if _provider(self.scheme) == "az" and "@" not in bucket:
            account = os.environ.get("AZURE_STORAGE_ACCOUNT_NAME", "").strip()
            bucket = f"{bucket}@{account}" if account else bucket
            if os.environ.get("AZURE_STORAGE_USE_EMULATOR", "").strip():
                endpoint = endpoint or "http://emulator"
        if endpoint is None:
            return self._named(f"://{bucket}")
        scheme, mark, address = endpoint.rpartition("://")
        address = address.rpartition("@")[2]
        return self._named(f"+{scheme}{mark}{address}/{bucket}")

    @property
    def display(self) -> str:
        return self._named(f"://{self.bucket}")

    def _named(self, bucket: str) -> str:
        scheme = "s3" if self.scheme == "s3a" else self.scheme
        name = f"{scheme}{bucket}/{self.key}"
        if self.version is not None:
            name += "?versionId=" + urllib.parse.quote(self.version, safe="")
        return name

    # The first ranged response fetch_small opened for a large object.
    _primed: Any = None

    def _store(self) -> Any:
        return _store_for(self.scheme, self.bucket)

    def fetch_small(self, limit: int) -> FetchResult | None:
        obs = obstore_module()
        try:
            first = obs.get(
                self._store(),
                self.key,
                options=self._options(None, (0, PARALLEL_MIN_BYTES)),
            )
        except Exception as exc:
            if _is_past_the_end(exc):  # it has no bytes at all
                return FetchResult(
                    framed=True,
                    version=self.stat(),
                    payload=b"",
                    resume_state=False,
                )
            raise _map_error(exc, self.display) from None
        version = _version_from_meta(first.meta)
        if version.size is None or version.size > limit:
            # download() streams this response and adds the other parts.
            self._primed = first
            return None
        try:
            body = bytes(first.bytes())
        except Exception as exc:
            raise _map_error(exc, self.display) from None
        if len(body) != version.size:
            raise TransientFetchError(
                f"{self.display}: short download ({len(body)} bytes, "
                f"expected {version.size})"
            )
        return FetchResult(
            framed=True, version=version, payload=body, resume_state=False
        )

    def release(self) -> None:
        self._primed = None

    def stat(self) -> SourceVersion:
        obs = obstore_module()
        try:
            return _version_from_meta(self._head_meta(obs))
        except Exception as exc:
            raise _map_error(exc, self.display) from None

    def _head_meta(self, obs: Any) -> Any:
        """The object's metadata (of the version the URL selects)."""
        if self.version is None:
            return obs.head(self._store(), self.key)
        options = {"head": True, "version": self.version}
        return obs.get(self._store(), self.key, options=options).meta

    def read_range(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        obs = obstore_module()
        options = self._options(None, (offset, offset + length))
        try:
            return bytes(obs.get(self._store(), self.key, options=options).bytes())
        except Exception as exc:
            if "range" in str(exc).lower() and self._at_end(offset):
                return b""  # start at/after EOF
            raise _map_error(exc, self.display) from None

    def _at_end(self, offset: int) -> bool:
        """*offset* is at or past the end of the object (a range error
        there means "nothing left", anywhere else a failed read)."""
        try:
            size = self.stat().size
        except OSError:
            return False
        return size is not None and offset >= size

    def download(
        self,
        tmp: Path,
        *,
        check: CancelCheck | None = None,
        progress: Progress | None = None,
    ) -> FetchResult:
        """One GET for objects up to :data:`PARALLEL_MIN_BYTES`; larger ones
        add ETag-pinned :data:`PART_BYTES` parts, requested as soon as the
        first response names the size, while the first body streams."""
        obs = obstore_module()
        store = self._store()
        meta_path = Path(str(tmp) + ".meta")
        start, pinned = 0, None
        if tmp.is_file():
            try:
                stored = json.loads(meta_path.read_text())
            except (OSError, ValueError):
                stored = {}
            if isinstance(stored, dict) and isinstance(stored.get("etag"), str):
                start, pinned = tmp.stat().st_size, stored["etag"]
        if start == 0:
            pinned = None
        primed, self._primed = self._primed, None
        try:
            if primed is not None and start == 0:
                first = primed
            else:
                first = obs.get(
                    store,
                    self.key,
                    options=self._options(pinned, (start, start + PARALLEL_MIN_BYTES)),
                )
        except Exception as exc:
            if start == 0 and _is_past_the_end(exc):  # it has no bytes at all
                tmp.write_bytes(b"")
                return FetchResult(framed=True, version=self.stat())
            if start == 0:
                raise _map_error(exc, self.display) from None
            # The object changed (412) or the partial is already whole
            # (range past the end): restart from the first byte.
            start, pinned = 0, None
            try:
                first = obs.get(
                    store,
                    self.key,
                    options=self._options(None, (0, PARALLEL_MIN_BYTES)),
                )
            except Exception as exc2:
                raise _map_error(exc2, self.display) from None
        version = _version_from_meta(first.meta)
        size = version.size or 0
        etag = _etag_of(first.meta)
        if size > PARALLEL_MIN_BYTES:
            # Resume state only where a retry would otherwise refetch parts;
            # a one-request object simply restarts.
            write_resume_state(meta_path, json.dumps({"etag": etag}))
        if start == 0:
            # A new file, never one cut to length 0: ext4 writes a file
            # truncated to 0 back to disk at close() (auto_da_alloc).
            tmp.unlink(missing_ok=True)
        fd = _posix.open(tmp, os.O_WRONLY | os.O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0o644)
        try:
            if start:
                os.ftruncate(fd, start)
            if progress is not None and start:
                progress(start)
            first_end = min(size, start + PARALLEL_MIN_BYTES)
            parts = [
                (off, min(off + PART_BYTES, size))
                for off in range(first_end, size, PART_BYTES)
            ]
            self._fetch_parts(
                obs, store, fd, first, start, parts, etag, check, progress
            )
            if durable():
                os.fsync(fd)
        finally:
            os.close(fd)
        got = tmp.stat().st_size
        if got != size:
            raise TransientFetchError(
                f"{self.display}: short download ({got} bytes, expected {size})"
            )
        return FetchResult(framed=True, version=version)

    def _options(self, etag: str | None, rng: Any) -> dict[str, Any]:
        options: dict[str, Any] = {"range": rng}
        if etag:
            options["if_match"] = etag
        if self.version is not None:
            options["version"] = self.version
        return options

    def _write(
        self,
        fd: int,
        result: Any,
        offset: int,
        check: CancelCheck | None,
        progress: Progress | None,
    ) -> int:
        """Stream *result*'s body to *fd* at *offset*; return the end offset."""
        try:
            for chunk in result.stream(min_chunk_size=_STREAM_CHUNK):
                if check is not None:
                    check()
                size = memoryview(chunk).nbytes
                _posix.pwrite_all(fd, chunk, offset)
                offset += size
                if progress is not None:
                    progress(size)
        except OSError:
            raise
        except Exception as exc:
            raise _map_error(exc, self.display) from None
        return offset

    def _fetch_parts(
        self,
        obs: Any,
        store: Any,
        fd: int,
        first: Any,
        start: int,
        parts: list[tuple[int, int]],
        etag: str | None,
        check: CancelCheck | None,
        progress: Progress | None,
    ) -> None:
        if not parts:
            self._write(fd, first, start, check, progress)
            return
        # Parts land in place, so the file is a contiguous prefix only up to
        # the first missing part: on failure it is cut back there so a later
        # attempt resumes from a valid prefix.
        done = [False] * (len(parts) + 1)
        bounds = [(start, parts[0][0]), *parts]

        def fetch(index: int) -> None:
            if check is not None:
                check()
            lo, hi = bounds[index]
            with _part_slots:
                try:
                    result = obs.get(
                        store, self.key, options=self._options(etag, (lo, hi))
                    )
                except Exception as exc:
                    raise _map_error(exc, self.display) from None
                end = self._write(fd, result, lo, check, progress)
            if end != hi:
                raise TransientFetchError(
                    f"{self.display}: short part at {lo} ({end - lo} of {hi - lo} bytes)"
                )
            done[index] = True

        def first_body() -> None:
            end = self._write(fd, first, start, check, progress)
            if end != bounds[0][1]:
                raise TransientFetchError(
                    f"{self.display}: short first part ({end - start} bytes)"
                )
            done[0] = True

        os.ftruncate(fd, parts[-1][1])
        pool = DaemonPool(max(1, STREAMS), "torchfits-get")
        try:
            futures = [pool.submit(fetch, i) for i in range(1, len(bounds))]
            first_body()
            for future in futures:
                future.result()
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            keep = start
            for (lo, hi), ok in zip(bounds, done):
                if not ok:
                    break
                keep = hi
            os.ftruncate(fd, keep)
            raise
        finally:
            pool.shutdown(wait=True)
