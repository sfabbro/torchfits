"""VOSpace source through the optional ``vos`` client (internal).

``vos.Client.copy`` checks the transfer against the node's MD5 itself, so a
download here is one copy. The client writes through a file of its own,
``<name>-<md5>.part``, and resumes one it finds: each attempt copies into a
directory of its own, which the next attempt takes over once its writer is
gone (:func:`_claim`).

Clients are pooled per process (:func:`_client`): a transfer borrows an idle
one and returns it, so its TLS connections to the service and the data nodes
are reused by later files, threads and calls.

The ``vos`` client and cadcutils set no overall deadline, and they retry a
503 for minutes with their own sleeps: a dead service held a job for 45
minutes (#290). Every client call here runs under :func:`_bounded`, which
abandons it after ``TORCHFITS_HTTP_TIMEOUT`` seconds without progress and
raises :class:`TransientFetchError`, so the cache's retries (with backoff)
apply. The client's failures are typed as the other sources' are
(:func:`_map_error`): what a retry may cure raises
:class:`TransientFetchError`, a missing node :class:`FileNotFoundError` and a
refused credential :class:`SourceAuthError`, naming the URI and the host that
failed. A client whose call failed is never pooled again, so the next
attempt looks the service up afresh.
"""

from __future__ import annotations

import errno
import importlib
import os
import shutil
import sys
import threading
import time
import traceback
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import urlsplit

from torchfits.vos_uri import normalize_vos_uri

from .base import (
    HOST_TOKEN,
    CancelCheck,
    FetchResult,
    Progress,
    Source,
    SourceAuthError,
    SourceVersion,
    TransientFetchError,
    env_snapshot,
    http_status,
    is_transient,
    is_transient_status,
    parse_retry_after,
    scrub_secrets,
    work_root,
)

_T = TypeVar("_T")


def _vos_module() -> Any:
    try:
        return importlib.import_module("vos")
    except ImportError as exc:
        raise ImportError(
            "vos/vault paths require the optional 'vos' package (pip/pixi install vos)"
        ) from exc


#: What a ``vos.Client()`` authenticates and connects with: the process, the
#: environment it reads, and the proxy certificate's stamp (``cadc-get-cert``
#: renews it in place); with the client class, these key the idle pool.
_ENV = ("HOME", "VOSPACE_CERTFILE", "VOSPACE_WEBSERVICE", "LOCAL_VOSPACE_WEBSERVICE")
#: Idle clients kept per process (one per concurrent transfer is reused).
_MAX_IDLE = 64

_idle: list[Any] = []
_idle_key: tuple[Any, ...] | None = None
_idle_lock = threading.Lock()


def _reset_pool_in_child() -> None:
    # A forked child (a DataLoader worker) inherits the lock in whatever
    # state another thread of the parent held it: a held one would block
    # the child's first transfer forever. The parent's clients are never
    # reused there (the pool is keyed by pid); start empty.
    global _idle_key, _idle_lock
    _idle_lock = threading.Lock()
    _idle.clear()
    _idle_key = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_pool_in_child)


def _client_key(client_class: Any) -> tuple[Any, ...]:
    env = env_snapshot(_ENV)
    # The certificate the client reads: VOSPACE_CERTFILE, else the proxy
    # cadc-get-cert writes under HOME.
    path = os.environ.get("VOSPACE_CERTFILE") or os.path.join(
        os.environ.get("HOME") or "", ".ssl", "cadcproxy.pem"
    )
    try:
        st = os.stat(path)
        cert: tuple[int, int, int] | None = (st.st_ino, st.st_size, st.st_mtime_ns)
    except OSError:
        cert = None
    return (os.getpid(), env, cert, client_class)


@contextmanager
def _client() -> Iterator[Any]:
    """An idle ``vos.Client`` of this process, or a new one, returned to the
    idle pool afterwards.

    A new client per file set up TLS sessions to the service and a data node
    again for every file: 128 small files took 9.2 s at 8 concurrent
    transfers from outside CANFAR, against 3.7 s for the ``vos`` client's own
    copy loop (#299). A client serves one transfer at a time: shared by 32
    threads, its connection pool (10 per host) discarded connections with a
    warning each.
    """
    global _idle_key
    client_class = _vos_module().Client
    key = _client_key(client_class)
    client = None
    with _idle_lock:
        if _idle_key != key:
            _idle.clear()
            _idle_key = key
        elif _idle:
            client = _idle.pop()
    if client is None:
        client = client_class()
    yield client
    # Not on an error: a client whose transfer failed is dropped.
    with _idle_lock:
        if _idle_key == key and len(_idle) < _MAX_IDLE:
            _idle.append(client)


#: Seconds between checks of a bounded call: its end, its progress and the
#: caller's cancel hook.
_POLL_S = 0.25


def _bounded(
    call: Callable[[], _T],
    *,
    what: str,
    progress: Callable[[], int] | None = None,
    check: CancelCheck | None = None,
) -> _T:
    """``call()`` on a daemon thread, abandoned with
    :class:`TransientFetchError` once it makes no progress for
    ``TORCHFITS_HTTP_TIMEOUT`` seconds.

    *progress* counts what the call has done so far (the bytes a copy wrote);
    without it, the whole call must end within the timeout. *check*, the
    caller's cancel hook, is polled too, so a cancelled transfer stops
    waiting at once. An abandoned call runs on until cadcutils gives up, on
    its own thread: the caller must not reuse its client or its file.
    """
    from torchfits.http_util import http_timeout

    timeout = http_timeout()
    outcome: list[tuple[bool, Any]] = []
    done = threading.Event()

    def run() -> None:
        try:
            outcome.append((True, call()))
        except BaseException as exc:  # handed to the waiting caller
            outcome.append((False, exc))
        finally:
            done.set()

    threading.Thread(target=run, name="torchfits-vos", daemon=True).start()
    seen = progress() if progress is not None else 0
    since = time.monotonic()
    while not done.wait(min(_POLL_S, timeout)):
        if check is not None:
            check()
        now = time.monotonic()
        if progress is not None:
            current = progress()
            if current != seen:
                seen, since = current, now
                continue
        if now - since >= timeout:
            raise TransientFetchError(
                f"{what}: the vos client made no progress for {timeout:g}s "
                "(TORCHFITS_HTTP_TIMEOUT); abandoned"
            )
    ok, value = outcome[0]
    if not ok:
        raise value
    return value  # type: ignore[no-any-return]


def _status_of(exc: BaseException) -> int | None:
    """The HTTP status an error of requests, cadcutils or urllib carries.

    cadcutils keeps the requests error as ``orig_exception``, or as the
    message itself when its ``RetrySession`` runs out of retries.
    """
    for item in (exc, getattr(exc, "orig_exception", None), getattr(exc, "_msg", None)):
        code = getattr(getattr(item, "response", None), "status_code", None)
        if isinstance(code, int):
            return code
    return http_status(exc)


def _response_of(exc: BaseException) -> Any:
    for item in (exc, getattr(exc, "orig_exception", None), getattr(exc, "_msg", None)):
        response = getattr(item, "response", None)
        if response is not None and hasattr(response, "headers"):
            return response
    return None


def _host_of(exc: BaseException) -> str | None:
    """The host a failed request went to, from the error or what it wraps."""
    seen: set[int] = set()
    stack: list[Any] = [exc]
    while stack:
        item = stack.pop()
        if item is None or id(item) in seen:
            continue
        seen.add(id(item))
        for holder in (getattr(item, "response", None), getattr(item, "request", None)):
            url = getattr(holder, "url", None)
            if isinstance(url, str) and url:
                host = urlsplit(url).hostname
                if host:
                    return host
        host = getattr(getattr(item, "pool", None), "host", None)  # urllib3
        if isinstance(host, str) and host:
            return host
        stack.extend(
            (getattr(item, "orig_exception", None), getattr(item, "_msg", None))
        )
        if isinstance(item, BaseException):
            stack.extend(arg for arg in item.args if isinstance(arg, BaseException))
            stack.extend((item.__cause__, item.__context__))
    return None


def _unprintable_cadcutils_error(exc: BaseException) -> bool:
    """The ``TypeError`` that ``str()`` raises inside the vos client or
    cadcutils on a cadcutils ``HttpException`` whose message is a requests
    error: ``RetrySession.send`` builds one when its own retries run out, and
    its ``__str__`` returns that error instead of a string."""
    if not isinstance(exc, TypeError) or "__str__ returned non-string" not in str(exc):
        return False
    tb = exc.__traceback__
    while tb is not None and tb.tb_next is not None:
        tb = tb.tb_next
    if tb is None:
        return False
    filename = tb.tb_frame.f_code.co_filename.replace("\\", "/")
    return "/vos/" in filename or "/cadcutils/" in filename


def _loaded(name: str) -> Any:
    """Module *name* if the vos client has loaded it, else ``None`` (never
    imports: a type that was never loaded cannot have been raised)."""
    return sys.modules.get(name)


def _status(exc: BaseException) -> int | None:
    response = getattr(exc, "response", None)
    code = getattr(response, "status_code", None)
    return code if isinstance(code, int) else None


def _wrapped(exc: BaseException) -> list[BaseException]:
    """What *exc* reports: cadcutils keeps the cause in ``orig_exception``,
    or passes it as the message (``HttpException(error)`` after its own
    retries); Python chains ``__cause__`` and ``__context__``."""
    out = []
    for inner in (
        getattr(exc, "orig_exception", None),
        getattr(exc, "_msg", None),
        exc.__cause__,
        exc.__context__,
    ):
        if isinstance(inner, BaseException) and inner is not exc:
            out.append(inner)
    return out


def _kind(exc: BaseException, depth: int = 0) -> str | None:
    """``"missing"``, ``"auth"``, ``"transient"`` or ``None`` (permanent, or
    not a transport failure) for an exception of the vos client."""
    cadc = _loaded("cadcutils.exceptions")
    requests_exc = _loaded("requests.exceptions")
    urllib3_exc = _loaded("urllib3.exceptions")
    if cadc is not None:
        if isinstance(exc, cadc.NotFoundException):
            return "missing"
        if isinstance(exc, (cadc.UnauthorizedException, cadc.ForbiddenException)):
            return "auth"
        if isinstance(exc, (cadc.TransferException, cadc.InternalServerException)):
            # TransferException: "client should ... re-try" (a read timeout
            # or a reset connection); InternalServerException: HTTP 500.
            return "transient"
    status = _status(exc)
    if status is not None:
        if status == 404:
            return "missing"
        if status in (401, 403):
            return "auth"
        return "transient" if is_transient_status(status) else None
    if requests_exc is not None and isinstance(
        exc,
        (
            requests_exc.ConnectionError,
            requests_exc.Timeout,
            requests_exc.ChunkedEncodingError,
        ),
    ):
        if isinstance(exc, requests_exc.SSLError):
            return None
        return "transient"
    if urllib3_exc is not None and isinstance(
        exc,
        (
            urllib3_exc.TimeoutError,
            urllib3_exc.ProtocolError,
            urllib3_exc.NewConnectionError,
        ),
    ):
        return "transient"
    if is_transient(exc):
        return "transient"
    if depth < 4:
        for inner in _wrapped(exc):
            found = _kind(inner, depth + 1)
            if found is not None:
                return found
    return None


def _raised_in_vos(exc: BaseException) -> bool:
    """True when the innermost frame of *exc* is in the vos client package."""
    frames = traceback.extract_tb(exc.__traceback__)
    origin = getattr(_loaded("vos"), "__file__", None)
    if not frames or not isinstance(origin, str):
        return False
    package = os.path.dirname(os.path.abspath(origin))
    return bool(os.path.dirname(os.path.abspath(frames[-1].filename)) == package)


def _describe(exc: BaseException) -> str:
    status = _status_of(exc)
    try:
        text = str(exc)
    except Exception:  # a cadcutils HttpException with a non-string message
        text = ""
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    detail = type(exc).__name__ + (f" (HTTP {status})" if status is not None else "")
    if first:
        detail += f": {first[:200]}"
    return scrub_secrets(detail)


def _map_error(exc: Exception, shown: str, *, copying: bool = False) -> Exception:
    """The typed error for a failure of the vos client, or *exc* itself.

    Missing nodes raise :class:`FileNotFoundError` and refused credentials
    :class:`~torchfits._sources.base.SourceAuthError`, as for HTTP sources;
    dropped connections, timeouts, throttling and server errors raise
    :class:`~torchfits._sources.base.TransientFetchError`, which the fetch
    and range-read loops retry, with the server's ``Retry-After``. So does
    the ``TypeError`` that printing cadcutils' own give-up error raises
    (:func:`_unprintable_cadcutils_error`), judged by that error. A ``copy``
    that tried every transfer URL (``OSError(EFAULT)``) is transient too, and
    so is a ``TypeError`` from inside the client during a copy: the client
    hit it in the node lookup it makes after a failed transfer (``int(None)``
    for a node without a length), and it ended a training job on CANFAR.
    Anything else (a malformed URI, a bad certificate, a full disk) is raised
    unchanged. The message names *shown*, the host that failed and the HTTP
    status.
    """
    if isinstance(exc, (TransientFetchError, SourceAuthError)):
        return exc
    cause: BaseException = exc
    unprintable = _unprintable_cadcutils_error(exc)
    if unprintable and exc.__context__ is not None:
        cause = exc.__context__  # the cadcutils error str() failed on
    kind = _kind(cause)
    if kind is None and unprintable:
        kind = "transient"  # cadcutils' retries ran out on its own
    if kind is None and copying:
        if isinstance(exc, OSError) and exc.errno == errno.EFAULT:
            kind = "transient"
        elif isinstance(exc, TypeError) and _raised_in_vos(exc):
            kind = "transient"
    if kind is None:
        return exc
    host = _host_of(cause)
    where = f" (host {host})" if host else ""
    message = f"{shown}{where}: {_describe(cause)}"
    if kind == "missing":
        return FileNotFoundError(message)
    if kind == "auth":
        return SourceAuthError(message)
    retry_after = None
    response = _response_of(cause)
    if response is not None:
        try:
            retry_after = parse_retry_after(response.headers.get("Retry-After"))
        except Exception:  # a header the parser refuses: no server delay
            retry_after = None
    return TransientFetchError(message, retry_after=retry_after)


@contextmanager
def _typed_errors(display: str, *, copying: bool = False) -> Iterator[None]:
    """Raise a failure of the vos client as :func:`_map_error` types it."""
    try:
        yield
    except Exception as exc:
        mapped = _map_error(exc, display, copying=copying)
        if mapped is exc:
            raise
        raise mapped from exc


# --------------------------------------------------------------------------
# Attempt directories.
#
# The client writes ``<name>-<md5>.part`` beside the file it was asked for,
# renames it at the end, and resumes it when a later copy finds it there. A
# copy that _bounded abandoned may write on, and rename, for minutes: no
# later copy may ever share its files. So every attempt writes in a
# directory of its own under the partial's work root, named for its host and
# process (:func:`_host_id`). An attempt that ended is parked for the next one
# to resume, and so is one whose process exited; one still running is left
# alone and removes its directory when it ends.

_PARKED = "parked."


def _host_id() -> str:
    """This host, and on Linux its process-id namespace: containers that
    share a host name and a cache directory do not share process ids."""
    host = HOST_TOKEN or "host"
    try:
        namespace = os.readlink("/proc/self/ns/pid")  # "pid:[4026531836]"
    except (OSError, AttributeError):
        return host
    digits = "".join(c for c in namespace if c.isdigit())
    return f"{host}-{digits}" if digits else host


_HOST_ID = _host_id()


def _attempt_name() -> str:
    return f"{_HOST_ID}.{os.getpid()}.{uuid.uuid4().hex[:12]}"


def _writer_gone(name: str) -> bool:
    """Whether no copy can write in the attempt directory *name* any more:
    it was parked, or the process of this host that made it has exited."""
    if name.startswith(_PARKED):
        return True
    host, _, rest = name.partition(".")
    pid_text = rest.partition(".")[0]
    if host != _HOST_ID or not pid_text.isdigit():
        return False  # another host's: its process cannot be checked
    pid = int(pid_text)
    if pid == os.getpid() or os.name == "nt":
        # Here: an abandoned copy that has not ended. On Windows,
        # os.kill(pid, 0) would terminate the process.
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except OSError:  # alive, another user's
        return False
    return False


def _claim(root: Path) -> Path:
    """A new attempt directory under *root*, holding the files of an earlier
    attempt whose writer is gone, if any, for the client to resume."""
    mine = root / _attempt_name()
    try:
        with os.scandir(root) as scan:
            gone = sorted(
                entry.name
                for entry in scan
                if entry.is_dir(follow_symlinks=False) and _writer_gone(entry.name)
            )
    except OSError:
        gone = []
    for name in gone:
        if not mine.exists():
            try:
                os.rename(root / name, mine)
                continue
            except OSError:
                pass
        shutil.rmtree(root / name, ignore_errors=True)
    for _ in range(3):
        try:
            mine.mkdir(parents=True, exist_ok=True)
            break
        except FileNotFoundError:
            continue  # a late copy removed the empty root meanwhile
    else:
        mine.mkdir(parents=True, exist_ok=True)
    return mine


def _files_bytes(directory: Path) -> int:
    """Bytes in the files of *directory*; -1 once it is gone."""
    total = 0
    try:
        with os.scandir(directory) as scan:
            for entry in scan:
                try:
                    if entry.is_file(follow_symlinks=False):
                        total += entry.stat(follow_symlinks=False).st_size
                except OSError:
                    pass
    except OSError:
        return -1
    return total


def _discard(attempt: Path) -> None:
    shutil.rmtree(attempt, ignore_errors=True)
    try:
        attempt.parent.rmdir()  # the work root, once no attempt is left
    except OSError:
        pass


def _park(attempt: Path) -> None:
    """Keep what an attempt that ended wrote, for the next to resume."""
    if _files_bytes(attempt) > 0:
        try:
            os.rename(attempt, attempt.with_name(_PARKED + uuid.uuid4().hex[:12]))
            return
        except OSError:
            pass
    _discard(attempt)


class VosSource(Source):
    """``vos:`` / ``vos://`` / ``vault:`` URI."""

    def __init__(self, uri: str) -> None:
        super().__init__(uri)
        self.full_uri = normalize_vos_uri(uri)

    @property
    def cache_key(self) -> str:
        # Short and long forms share one cache entry.
        return self.full_uri

    def stat(self) -> SourceVersion:
        with _typed_errors(self.display), _client() as client:
            node = _bounded(
                lambda: client.get_node(self.full_uri, force=True), what=self.display
            )
        props = getattr(node, "props", {}) or {}
        length = props.get("length")
        try:
            size = int(length) if length is not None else None
        except (TypeError, ValueError):
            size = None
        if size is not None and size < 0:
            size = None  # "-1": the service does not know it; not a size
        tag = props.get("MD5") or props.get("date")
        return SourceVersion(size, str(tag) if tag else None)

    def read_range(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""

        def fetch(client: Any) -> bytes:
            handle = client.open(
                self.full_uri,
                view="data",
                byte_range=f"bytes={offset}-{offset + length - 1}",
            )
            try:
                data = bytes(handle.read(length))
                # The client asks a second server for all of the file.
                status = getattr(getattr(handle, "resp", None), "status_code", None)
                if status == 200 and offset > 0:
                    raise TransientFetchError(
                        f"{self.display}: the server sent the whole file, and not "
                        f"{length} bytes from {offset}"
                    )
                return data
            finally:
                handle.close()

        with _typed_errors(self.display), _client() as client:
            data = _bounded(lambda: fetch(client), what=self.display)
        if len(data) < length:
            # Shorter only at the end of the object; anywhere else the body
            # was cut short.
            size = self.stat().size
            if size is None or offset + len(data) < min(size, offset + length):
                raise TransientFetchError(
                    f"{self.display}: short range body ({len(data)} of "
                    f"{length} bytes at offset {offset}, object size {size})"
                )
        return data

    def download(
        self,
        tmp: Path,
        *,
        check: CancelCheck | None = None,
        progress: Progress | None = None,
    ) -> FetchResult:
        if tmp.exists():
            tmp.unlink()
        attempt = _claim(work_root(tmp))
        part = attempt / tmp.name
        lock = threading.Lock()
        state = {"ended": False, "abandoned": False}

        def copy(client: Any) -> None:
            try:
                client.copy(self.full_uri, str(part))
            finally:
                with lock:
                    state["ended"] = True
                    late = state["abandoned"]
                if late:
                    _discard(attempt)

        try:
            with _typed_errors(self.display, copying=True), _client() as client:
                _bounded(
                    lambda: copy(client),
                    what=self.display,
                    progress=lambda: _files_bytes(attempt),
                    check=check,
                )
            if not part.is_file() or part.stat().st_size == 0:
                raise OSError(f"{self.display}: vos copy produced empty file")
            os.replace(part, tmp)
        except BaseException:
            with lock:
                # A copy still running removes its directory when it ends.
                state["abandoned"] = running = not state["ended"]
            if not running:
                _park(attempt)
            raise
        _discard(attempt)
        size = tmp.stat().st_size
        if progress is not None:
            progress(size)
        return FetchResult(framed=True, version=SourceVersion(size, None))
