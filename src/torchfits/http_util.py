"""Shared HTTP(S) helpers: SSRF-safe redirects, auth env, timeouts.

Used by ``torchfits probe`` and remote Dataset/cache downloads.

Python-side fetches validate and pin: the guard resolves the host once and the
connection dials those exact addresses (original Host/SNI preserved), so a DNS
answer cannot change between validation and dial (DNS rebinding). Redirects are
re-validated and re-pinned per hop.
"""

from __future__ import annotations

from torchfits._errors import TorchFitsError
from torchfits._posix import hold_over_fork
import errno
import http.client
import ipaddress
import math
import os
import queue
import re
import select
import socket
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
import warnings
from typing import Any, Callable, Mapping


class HttpBlockedError(OSError, TorchFitsError):
    """Raised when a URL or redirect targets a blocked (internal) host."""


class HttpRangeNotSatisfied(OSError, TorchFitsError):
    """Raised when the server does not return a usable byte Range body."""


def _parse_http_content_range(value: str | None) -> tuple[int, int, int | None] | None:
    """Parse ``Content-Range: bytes start-end/total`` or return ``None``."""
    if not value:
        return None
    unit, separator, remainder = value.strip().partition(" ")
    span, slash, total_text = remainder.partition("/")
    start_text, dash, end_text = span.partition("-")
    if unit.lower() != "bytes" or not separator or not slash or not dash:
        return None
    try:
        start = int(start_text)
        end = int(end_text)
        total = None if total_text == "*" else int(total_text)
    except ValueError:
        return None
    if start < 0 or end < start or (total is not None and total <= end):
        return None
    return start, end, total


def _shown(url: object) -> str:
    """*url* with credentials and signatures redacted, for messages."""
    from torchfits._sources.base import redact_uri  # lazy: it imports us

    return redact_uri(str(url))


def _scrub(exc: BaseException) -> str:
    from torchfits._sources.base import scrub_secrets

    return scrub_secrets(str(exc))


def _warn_unusable_timeout(raw: str, default: float, problem: str) -> None:
    """Name the variable, the bad value and the fallback, in one line.

    A warning that says only "invalid timeout" leaves the reader no better off
    than the silence it replaces: the failure surfaces much later, inside
    urllib/socket, as an errno 36 or a ValueError about a timeout value.
    """
    warnings.warn(
        f"TORCHFITS_HTTP_TIMEOUT={raw!r} {problem}; using the default of "
        f"{default:g}s instead. Set it to a positive number of seconds "
        f"(e.g. TORCHFITS_HTTP_TIMEOUT=30), or unset it to accept {default:g}s.",
        UserWarning,
        stacklevel=3,
    )


def http_timeout(default: float = 120.0) -> float:
    """HTTP(S) timeout in seconds, from ``TORCHFITS_HTTP_TIMEOUT``.

    Unset or blank means *default*. A value that is not a **positive, finite
    number** also means *default* -- and says so, once, instead of failing
    later somewhere unrelated.

    The unusable cases are not hypothetical. Measured against a real socket,
    each of these reached the transport and produced a raw low-level error with
    no hint that this variable was involved:

    ==========================  =======================================
    ``TORCHFITS_HTTP_TIMEOUT``  what the caller actually saw
    ==========================  =======================================
    ``0``                       ``BlockingIOError: [Errno 36]`` -- the
                                socket goes non-blocking and never connects
    ``-5``                      ``ValueError: Timeout value out of range``
    ``nan``                     ``ValueError: Invalid value NaN``
    ``inf``                     ``OverflowError: timestamp out of range``
    ``30s``                     nothing -- a silent 120s
    ==========================  =======================================
    """
    raw = os.environ.get("TORCHFITS_HTTP_TIMEOUT", "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        _warn_unusable_timeout(raw, default, "is not a number")
        return default
    if not math.isfinite(value) or value <= 0.0:
        _warn_unusable_timeout(raw, default, "is not a positive, finite number")
        return default
    return value


def auth_headers() -> dict[str, str]:
    """Authorization headers from env (first non-empty wins)."""
    full = os.environ.get("TORCHFITS_HTTP_AUTHORIZATION", "").strip()
    if full:
        return {"Authorization": full}
    token = os.environ.get("TORCHFITS_HTTP_TOKEN", "").strip()
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


_NUMERIC_HOST = re.compile(r"[0-9.]+")


# IANA special-purpose ranges, listed explicitly because ``is_global`` /
# ``is_private`` changed between Python releases (e.g. 192.0.0.0/24 counts as
# global on 3.11). Blocked on every interpreter version.
_SPECIAL_PURPOSE_NETS = tuple(
    ipaddress.ip_network(net)
    for net in (
        "0.0.0.0/8",
        "100.64.0.0/10",
        "192.0.0.0/24",
        "192.0.2.0/24",
        "198.18.0.0/15",
        "198.51.100.0/24",
        "203.0.113.0/24",
        "240.0.0.0/4",
        "64:ff9b:1::/48",
        "100::/64",
        "2001::/23",
        "2001:db8::/32",
        "fc00::/7",
    )
)


def _is_blocked_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """True for any address that is not public unicast (e.g. CGNAT 100.64/10)."""
    if any(
        ip_obj in net for net in _SPECIAL_PURPOSE_NETS if net.version == ip_obj.version
    ):
        return True
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_reserved
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    )


_private_hosts_warned = False


def _private_host_allowed(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> bool:
    """``TORCHFITS_ALLOW_PRIVATE_HOSTS=1``: a test/benchmark-only opt-in.

    Lets loopback, private and link-local addresses through the guard (local
    fixture servers, a MinIO on 127.0.0.1); multicast and unspecified
    addresses stay blocked. Read on every call, never on by default, and
    announced with a warning the first time it lets an address through.
    """
    flag = os.environ.get("TORCHFITS_ALLOW_PRIVATE_HOSTS", "").strip().lower()
    if flag not in ("1", "true", "yes", "on"):
        return False
    if ip_obj.is_multicast or ip_obj.is_unspecified:
        return False
    global _private_hosts_warned
    if not _private_hosts_warned:
        _private_hosts_warned = True
        warnings.warn(
            "TORCHFITS_ALLOW_PRIVATE_HOSTS is set: the SSRF guard lets "
            "loopback and private addresses through. Use it only for tests "
            "and benchmarks against local servers.",
            RuntimeWarning,
            stacklevel=3,
        )
        import logging

        logging.getLogger("torchfits.http").warning(
            "TORCHFITS_ALLOW_PRIVATE_HOSTS is set: private hosts are allowed"
        )
    return True


def _numeric_ipv4_ambiguity(hostname: str) -> str | None:
    """Reason to refuse a numeric-looking host that is not canonical IPv4.

    ``0177.0.0.1``, ``127.1``, ``2130706433`` or ``0x7f.0.0.1`` mean different
    hosts to ``getaddrinfo`` (which may read ``0177`` as decimal 177),
    ``inet_aton`` (octal, i.e. 127.0.0.1) and a proxy.
    Only canonical dotted-decimal IPv4 is accepted for numeric hosts, so the
    guard and every client agree on the address.
    """
    bare = hostname.rstrip(".")
    try:
        socket.inet_aton(bare)
        numeric = True
    except (OSError, ValueError):
        numeric = bool(_NUMERIC_HOST.fullmatch(bare))
    if not numeric:
        return None
    try:
        ipaddress.IPv4Address(hostname)
    except ValueError:
        return f"non-canonical numeric host {hostname!r} is not allowed"
    return None


def _resolve_public_addrs(url: str) -> tuple[str, ...]:
    """Resolve *url*'s host once and validate every answer as public.

    Single resolution point for guard and connection pin: validation and dial
    share one ``getaddrinfo`` result, so a DNS answer cannot change between
    the two (DNS rebinding). Multi-record answers fail closed — any
    non-public entry (private/loopback/link-local/reserved/multicast/
    unspecified/shared, i.e. not globally routable) blocks. Numeric hosts
    must be canonical dotted-decimal IPv4; resolution failure raises
    :class:`HttpBlockedError` saying the host could not be resolved.
    """
    blocked = HttpBlockedError(
        f"{_shown(url)}: access to internal or private networks is blocked for security reasons"
    )
    try:
        parts = urllib.parse.urlparse(url)
        hostname = parts.hostname
    except ValueError:  # malformed netloc / port / IPv6 literal
        raise blocked from None
    # Also for a redirect: urllib would follow it to its own FTP client, which
    # does not dial the addresses checked here.
    if parts.scheme not in ("http", "https"):
        raise HttpBlockedError(f"{_shown(url)}: not an http(s) URL")
    if not hostname:
        raise blocked
    ambiguity = _numeric_ipv4_ambiguity(hostname)
    if ambiguity is not None:
        raise HttpBlockedError(
            f"{_shown(url)}: {ambiguity}; blocked for security reasons"
        )
    try:
        infos = socket.getaddrinfo(hostname, None)
    except (OSError, ValueError) as exc:  # gaierror; IDNA UnicodeError
        if isinstance(exc, socket.gaierror) and exc.errno == socket.EAI_AGAIN:
            # The name server did not answer. That passes, for example when many
            # processes of a cluster ask it at once.
            from torchfits._sources.base import TransientFetchError

            raise TransientFetchError(
                f"{_shown(url)}: the name server did not answer for {hostname!r}"
            ) from exc
        raise HttpBlockedError(
            f"{_shown(url)}: could not resolve host {hostname!r}"
        ) from exc
    addrs: list[str] = []
    for info in infos:
        ip = str(info[4][0]).split("%", 1)[0]
        try:
            ip_obj = ipaddress.ip_address(ip)
        except ValueError:
            raise blocked from None
        if _is_blocked_ip(ip_obj) and not _private_host_allowed(ip_obj):
            raise blocked
        if ip not in addrs:
            addrs.append(ip)
    return tuple(addrs)


def is_internal_url(url: str) -> bool:
    """True if *url*'s host resolves to any non-public address (or cannot resolve).

    Thin bool facade over :func:`_resolve_public_addrs`; resolving with
    :func:`socket.getaddrinfo` and rejecting when *any* returned address is
    private/loopback/link-local/reserved/multicast/unspecified closes the
    DNS-rebinding and multi-record SSRF gaps left by a single
    ``gethostbyname`` lookup. Resolution failure is treated as internal (block).
    """
    try:
        _resolve_public_addrs(url)
    except Exception:
        # Fail closed: any failure to prove the host public blocks it.
        return True
    return False


def _pin_addrs_for(request: urllib.request.Request) -> tuple[str, ...] | None:
    """Guard-time addresses for *request* (as pinned by the guard hop).

    ``None`` when urllib routes the request through a proxy (``http_proxy`` /
    ``https_proxy``): the socket must then reach the proxy itself, which
    resolves the already-guarded target host on its side.
    """
    if request.has_proxy() or getattr(request, "_tunnel_host", None):
        return None
    pinned = getattr(request, "_torchfits_pin", None)
    if pinned:
        return tuple(pinned)
    return _resolve_public_addrs(request.full_url)


def _connect_pinned(conn: Any) -> None:
    """Create ``conn``'s socket against its pinned addresses only.

    ``conn.host`` (used for the Host header and TLS SNI) keeps the original
    hostname; only the dial target is the guard-time resolution.
    """
    addrs = getattr(conn, "_pinned_addrs", None) or (conn.host,)
    last: OSError | None = None
    for addr in addrs:
        try:
            conn.sock = conn._create_connection(
                (addr, conn.port), conn.timeout, conn.source_address
            )
            break
        except OSError as exc:
            last = exc
    else:
        # A retry can cure some of these, which the number of the error says.
        message = f"failed to connect to {conn.host}: "
        if isinstance(last, TimeoutError) and last.errno is None:
            raise TimeoutError(message + str(last)) from last
        if last is None or last.errno is None:
            raise OSError(message + str(last)) from last
        kind = socket.gaierror if isinstance(last, socket.gaierror) else OSError
        raise kind(last.errno, message + str(last.strerror)) from last
    sys.audit("http.client.connect", conn, conn.host, conn.port)
    try:
        conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        # Socket tuning is optional. If the socket has failed, the actual
        # request will report a transport error that can be retried.
        pass
    if conn._tunnel_host:
        conn._tunnel()


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """``HTTPConnection`` that dials the guard-time resolved addresses only."""

    def __init__(
        self,
        host: str,
        pinned_addrs: tuple[str, ...] | None = None,
        **kwargs: Any,
    ) -> None:
        self._pinned_addrs = pinned_addrs
        super().__init__(host, **kwargs)

    def connect(self) -> None:
        _connect_pinned(self)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """``HTTPSConnection`` pinned like :class:`_PinnedHTTPConnection`.

    TLS wraps with ``server_hostname`` set to the original host, so SNI and
    certificate validation still see the URL's hostname.
    """

    def __init__(
        self,
        host: str,
        pinned_addrs: tuple[str, ...] | None = None,
        **kwargs: Any,
    ) -> None:
        self._pinned_addrs = pinned_addrs
        super().__init__(host, **kwargs)

    def connect(self) -> None:
        _connect_pinned(self)
        tunnel_host = getattr(self, "_tunnel_host", None)
        server_hostname = tunnel_host if tunnel_host else self.host
        self.sock = getattr(self, "_context").wrap_socket(
            self.sock, server_hostname=server_hostname
        )


def _conn_factory(
    base: Any, pinned_addrs: tuple[str, ...] | None
) -> Callable[..., http.client.HTTPConnection]:
    def factory(host: str, **kwargs: Any) -> Any:
        return base(host, pinned_addrs, **kwargs)

    return factory


class _PinnedHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req: Any) -> Any:
        return self.do_open(
            _conn_factory(_PinnedHTTPConnection, _pin_addrs_for(req)), req
        )


class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req: Any) -> Any:
        return self.do_open(
            _conn_factory(_PinnedHTTPSConnection, _pin_addrs_for(req)),
            req,
            context=getattr(self, "_context", None),
        )


class ValidatingRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validate every redirect hop so redirects cannot reach internal hosts.

    Credential-bearing headers (``Authorization``, ``Cookie``) are stripped
    whenever the redirect leaves the original origin, so an attacker-controlled
    public target cannot collect tokens issued for the data provider.
    """

    _CREDENTIAL_HEADERS = ("Authorization", "Cookie")

    @staticmethod
    def _origin(url: str) -> tuple[str, int, str] | None:
        parts = urllib.parse.urlsplit(url)
        if not parts.hostname:
            return None
        try:
            port = parts.port
        except ValueError:
            return None
        if port is None:
            port = 443 if parts.scheme == "https" else 80
        return parts.hostname.lower(), port, parts.scheme

    def _keep_credentials(self, original_url: str, newurl: str) -> bool:
        old = self._origin(original_url)
        new = self._origin(newurl)
        if old is None or new is None:
            return False
        if old[0] != new[0]:
            # Different host: never forward credentials.
            return False
        if old[2] == new[2]:
            # Same scheme: keep credentials only on the same port.
            return old[1] == new[1]
        # Scheme change: only a plain default-port TLS upgrade keeps
        # credentials; other ports can be bound by unrelated processes.
        return old[2] == "http" and new[2] == "https" and old[1] == 80 and new[1] == 443

    def redirect_request(  # type: ignore[no-untyped-def]
        self, req, fp, code, msg, headers, newurl
    ):
        try:
            pinned = _resolve_public_addrs(newurl)
        except HttpBlockedError as exc:
            if isinstance(exc.__cause__, OSError):  # DNS failure, not a block
                raise HttpBlockedError(f"redirect target {exc}") from exc.__cause__
            raise HttpBlockedError(
                f"{_shown(newurl)}: redirect to internal or private networks is blocked "
                "for security reasons"
            ) from None
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            if not self._keep_credentials(req.full_url, newurl):
                for header in self._CREDENTIAL_HEADERS:
                    if header in new_req.headers:
                        del new_req.headers[header]
                    new_req.remove_header(header)
            # Pin this hop to the addresses just validated (per-hop re-guard).
            setattr(new_req, "_torchfits_pin", pinned)
        return new_req


_ssl_contexts: dict[tuple[str, str], Any] = {}
# OpenSSL has locks of its own while it reads the certificates, and a child that is
# forked meanwhile could never do so.
_ssl_lock = hold_over_fork(threading.Lock())


def _default_ssl_context() -> Any:
    """One verified TLS context per CA configuration, shared by every opener.

    ``HTTPSHandler()`` without a context builds a fresh default context per
    opener, which re-reads the system CA store (~4 ms with the GIL held): a
    quarter of the time of fetching a small file. Contexts are safe to share
    between connections and threads.
    """
    import ssl

    key = (os.environ.get("SSL_CERT_FILE", ""), os.environ.get("SSL_CERT_DIR", ""))
    with _ssl_lock:
        ctx = _ssl_contexts.get(key)
        if ctx is None:
            ctx = _ssl_contexts[key] = ssl.create_default_context()
        return ctx


def build_http_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(
        ValidatingRedirectHandler(),
        _PinnedHTTPHandler(),
        _PinnedHTTPSHandler(context=_default_ssl_context()),
    )


def guard_http_url(url: str) -> None:
    """Refuse an ``http(s)://`` URL before anything is planned or fetched:
    with credentials in it, or on a private or loopback host
    (:class:`HttpBlockedError`). Each request validates and pins its own
    addresses again (:func:`http_request`)."""
    url = url.strip(" ")
    if "@" in urllib.parse.urlsplit(url).netloc:
        raise HttpBlockedError(
            f"{_shown(url)}: credentials in a URL are not supported; set "
            "TORCHFITS_HTTP_AUTHORIZATION or TORCHFITS_HTTP_TOKEN"
        )
    if _offline():  # a copy in the cache needs no host
        return
    from torchfits._sources.base import is_no_answer

    try:
        _resolve_public_addrs(url)
    except OSError as exc:
        # Nobody knows this host, or there is no network. A copy in the cache does not
        # need it, and a request that does says so.
        if not is_no_answer(exc):
            raise


def _offline() -> bool:
    flag = os.environ.get("TORCHFITS_OFFLINE", "").strip().lower()
    return flag not in ("", "0", "off", "no", "false", "none", "disable", "disabled")


def _refuse_when_offline(url: str) -> None:
    """``TORCHFITS_OFFLINE=1``: no network request leaves torchfits."""
    if not _offline():
        return
    # Lazy: torchfits._sources imports this module.
    from torchfits._sources.base import OfflineError, redact_uri

    raise OfflineError(
        errno.ENETUNREACH,
        f"{redact_uri(url)}: network access is disabled (TORCHFITS_OFFLINE is set)",
    )


def ascii_url(url: str) -> str:
    """*url* with everything percent-encoded that a request cannot have.

    That is what is not ASCII, and blanks. ``http.client`` refuses both, and browsers
    and CFITSIO ask for the same bytes as this does.
    """
    if url.isascii() and url.isprintable() and " " not in url:
        return url
    parts = urllib.parse.urlsplit(url)
    safe = "/%:@&=+$,;~!*'()?#[]"
    return urllib.parse.urlunsplit(
        (
            parts.scheme,
            parts.netloc,
            urllib.parse.quote(parts.path, safe=safe),
            urllib.parse.quote(parts.query, safe=safe),
            urllib.parse.quote(parts.fragment, safe=safe),
        )
    )


def http_request(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    method: str | None = None,
) -> urllib.request.Request:
    _refuse_when_offline(url)
    url = ascii_url(url)
    addrs = _resolve_public_addrs(url)
    merged = dict(auth_headers())
    if headers:
        merged.update(headers)
    request = urllib.request.Request(url, headers=merged, method=method)
    # Pin the connection to the addresses validated above (DNS rebinding).
    setattr(request, "_torchfits_pin", addrs)
    return request


def http_open(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float | None = None,
) -> Any:
    """Open *url* with SSRF-safe pinned redirects and optional auth.

    Every hop (initial request and each redirect) is re-validated and the
    connection dials only the guard-time resolved addresses, with the URL's
    Host/SNI preserved. Caller closes.
    """
    request = http_request(url, headers=headers)
    opener = build_http_opener()
    return opener.open(request, timeout=http_timeout() if timeout is None else timeout)


# --------------------------------------------------------------------------
# HTTP/1.1 keep-alive connections, pinned to the SSRF guard's addresses.

# Idle keep-alive connections kept per origin (one per concurrent transfer of
# the default stage/prefetch pools).
_POOL_IDLE_MAX = 64


def _origin(url: str) -> tuple[str, str, int]:
    parts = urllib.parse.urlsplit(url)
    scheme = parts.scheme.lower()
    port = parts.port or (443 if scheme == "https" else 80)
    return scheme, (parts.hostname or "").lower(), port


_PROXY_ENV = tuple(
    name
    for base in ("http", "https", "all", "no")
    for name in (f"{base}_proxy", f"{base.upper()}_PROXY")
) + ("REQUEST_METHOD",)
_proxy_memo: dict[tuple[Any, ...], bool] = {}


def _env_values(names: tuple[str, ...]) -> tuple[Any, ...]:
    # Lazy: torchfits._sources imports this module.
    from torchfits._sources.base import env_snapshot

    return env_snapshot(names)


def _uses_proxy(url: str) -> bool:
    """True when urllib would route *url* through an HTTP proxy.

    On Linux urllib reads proxies from the environment only; scanning every
    variable costs more than a small transfer, so the answer is memoized per
    origin and proxy-variable snapshot.
    """
    parts = urllib.parse.urlsplit(url)
    key: tuple[Any, ...] | None = None
    if sys.platform.startswith("linux"):
        key = (
            parts.scheme.lower(),
            parts.hostname,
            _env_values(_PROXY_ENV),
        )
        hit = _proxy_memo.get(key)
        if hit is not None:
            return hit
    proxies = urllib.request.getproxies()
    if parts.scheme.lower() not in proxies:
        uses = False
    else:
        uses = not urllib.request.proxy_bypass(parts.hostname or "")
    if key is not None:
        if len(_proxy_memo) > 1024:
            _proxy_memo.clear()
        _proxy_memo[key] = uses
    return uses


class _ConnectionPool:
    """Idle HTTP/1.1 keep-alive connections for one origin.

    Connections dial only the addresses the SSRF guard pinned for the origin.
    The pool is per process: a forked worker starts with an empty one rather
    than sharing its parent's sockets.
    """

    def __init__(self, scheme: str, host: str, port: int, addrs: tuple[str, ...]):
        self.scheme = scheme
        self.host = host
        self.port = port
        self.addrs = addrs
        self._idle: queue.LifoQueue[http.client.HTTPConnection] = queue.LifoQueue()

    def ask(
        self, target: str, headers: Mapping[str, str], timeout: float
    ) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        """The connection and the response of a GET.

        A server closes connections that nobody has used for some seconds, five for
        Apache. Mostly that can be seen before one is used again. If a request fails on
        a connection that was idle, a new one takes over, and the other idle ones go
        too: they are likely to be as old.
        """
        idle = self._idle_one(timeout)
        if idle is not None:
            try:
                return idle, _ask(idle, target, headers)
            except (http.client.HTTPException, OSError):
                idle.close()
                self.close()
        conn = self._new_one(timeout)
        try:
            return conn, _ask(conn, target, headers)
        except (http.client.HTTPException, OSError):
            conn.close()
            raise

    def _idle_one(self, timeout: float) -> http.client.HTTPConnection | None:
        while True:
            try:
                idle = self._idle.get_nowait()
            except queue.Empty:
                return None
            if idle.sock is not None and _is_readable(idle.sock):
                idle.close()
                continue
            idle.timeout = timeout
            if idle.sock is not None:
                idle.sock.settimeout(timeout)
            return idle

    def _new_one(self, timeout: float) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return _PinnedHTTPSConnection(
                self.host,
                self.addrs,
                port=self.port,
                timeout=timeout,
                context=_default_ssl_context(),
            )
        return _PinnedHTTPConnection(
            self.host, self.addrs, port=self.port, timeout=timeout
        )

    def put(self, conn: http.client.HTTPConnection) -> None:
        if self._idle.qsize() >= _POOL_IDLE_MAX:
            conn.close()
            return
        self._idle.put(conn)

    def close(self) -> None:
        while True:
            try:
                self._idle.get_nowait().close()
            except queue.Empty:
                return


def _is_readable(sock: socket.socket) -> bool:
    """Whether something has arrived. On an idle connection, this is its end."""
    try:
        if hasattr(select, "poll"):  # takes any number of open files
            poll = select.poll()
            poll.register(sock, select.POLLIN)
            return bool(poll.poll(0))
        return bool(select.select([sock], [], [], 0)[0])
    except (OSError, ValueError):
        return True


def _ask(
    conn: http.client.HTTPConnection, target: str, headers: Mapping[str, str]
) -> http.client.HTTPResponse:
    conn.request("GET", target, headers=headers)
    _quickack(conn)
    return conn.getresponse()


_pools_lock = threading.Lock()
_pools: dict[tuple[Any, ...], _ConnectionPool] = {}


def _reset_pools_in_child() -> None:
    # A forked worker must not wait for a lock that a thread of its parent has. The
    # parent's connections are not for it either: each pool belongs to one process.
    global _pools_lock
    _pools_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_pools_in_child)


def _pool_for(url: str) -> _ConnectionPool:
    scheme, host, port = _origin(url)
    # The private-host opt-in is part of the key: turning it off must not
    # leave a pool of connections the guard would now refuse.
    allow = os.environ.get("TORCHFITS_ALLOW_PRIVATE_HOSTS", "").strip().lower()
    key = (os.getpid(), scheme, host, port, allow)
    with _pools_lock:
        pool = _pools.get(key)
    if pool is not None:
        return pool
    # Resolve (and SSRF-validate) once per origin and process -- outside the
    # lock, so a slow DNS answer for one host never stalls the others.
    addrs = _resolve_public_addrs(url)
    with _pools_lock:
        pool = _pools.get(key)
        if pool is None:
            pool = _ConnectionPool(scheme, host, port, addrs)
            _pools[key] = pool
        return pool


def close_connection_pools() -> None:
    """Close every idle keep-alive connection (tests, fork hygiene)."""
    with _pools_lock:
        pools = list(_pools.values())
        _pools.clear()
    for pool in pools:
        pool.close()


_TCP_QUICKACK = getattr(socket, "TCP_QUICKACK", None)


def _quickack(conn: http.client.HTTPConnection) -> None:
    """Ask Linux to ACK the response at once on a reused connection.

    A keep-alive connection leaves TCP's quick-ACK start-up mode, and a
    server that writes the status line and the body separately (Nagle on
    its side) then waits for the client's delayed ACK -- 40 ms per request,
    more than a WAN round trip. The flag is not sticky, so it is set before
    every response.
    """
    sock = conn.sock
    if _TCP_QUICKACK is None or sock is None:
        return
    try:
        sock.setsockopt(socket.IPPROTO_TCP, _TCP_QUICKACK, 1)
    except OSError:
        pass


_REDIRECTS = frozenset({301, 302, 303, 307, 308})


class _PooledResponse:
    """A response on a pooled connection, shaped like urllib's.

    Closing it returns the connection to its pool when the body was read to
    its framed end; anything else (an exception, an unread body, a
    connection-close response) drops the connection.
    """

    def __init__(
        self,
        url: str,
        conn: http.client.HTTPConnection,
        response: http.client.HTTPResponse,
        pool: _ConnectionPool,
    ) -> None:
        self.url = url
        self.status = response.status
        self.reason = response.reason
        self.headers = response.headers
        self._conn: http.client.HTTPConnection | None = conn
        self._response = response
        self._pool = pool

    def getcode(self) -> int:
        return self.status

    def geturl(self) -> str:
        return self.url

    def read(self, amt: int | None = None) -> bytes:
        return self._response.read(amt)

    def close(self, *, reuse: bool = True) -> None:
        conn, self._conn = self._conn, None
        if conn is None:
            return
        response = self._response
        if reuse and response.isclosed() and not response.will_close:
            self._pool.put(conn)
            return
        response.close()
        conn.close()

    def __enter__(self) -> "_PooledResponse":
        return self

    def __exit__(self, exc_type: Any, *_exc: Any) -> None:
        self.close(reuse=exc_type is None)


def _port_parses(parts: urllib.parse.SplitResult) -> bool:
    """Whether the URL's port is a number in 0-65535 (or absent)."""
    try:
        _ = parts.port
    except ValueError:
        return False
    return True


def http_open_keepalive(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float | None = None,
) -> Any:
    """:func:`http_open` for a GET, over a pinned keep-alive connection.

    Many small files from one server cost one round trip each instead of a
    new TCP (and TLS) connection each. The same guard applies: the origin is
    resolved and validated once per process and every connection dials only
    those addresses. A redirect, a proxy, URL credentials, a non-ASCII URL or
    a port outside 0-65535 take the urllib path (:func:`http_open`), which re-validates every hop.
    Error statuses raise :class:`urllib.error.HTTPError` like urllib does.
    """
    url = ascii_url(url)
    parts = urllib.parse.urlsplit(url)
    if (
        parts.scheme.lower() not in ("http", "https")
        or "@" in parts.netloc
        or not url.isascii()
        or not _port_parses(parts)
        or _uses_proxy(url)
    ):
        return http_open(url, headers=headers, timeout=timeout)
    _refuse_when_offline(url)
    wait = http_timeout() if timeout is None else timeout
    pool = _pool_for(url)
    target = parts.path or "/"
    if parts.query:
        target += "?" + parts.query
    merged = dict(auth_headers())
    if headers:
        merged.update(headers)
    merged.setdefault("User-Agent", "torchfits")
    conn, response = pool.ask(target, merged, wait)
    status = response.status
    if status in _REDIRECTS:
        response.close()
        conn.close()
        return http_open(url, headers=headers, timeout=timeout)
    if status >= 400:
        error_headers = response.headers
        response.close()
        conn.close()
        raise urllib.error.HTTPError(url, status, response.reason, error_headers, None)
    return _PooledResponse(url, conn, response, pool)


def http_read_range(
    url: str,
    start: int,
    end_inclusive: int,
    *,
    timeout: float | None = None,
) -> bytes:
    """GET ``Range: bytes=start-end`` and return those bytes.

    Requires HTTP 206, or HTTP 200 when ``start == 0`` (server ignored Range
    but the leading bytes still match). Mid-file 200 responses and HTTP 416
    (start beyond EOF) raise :class:`HttpRangeNotSatisfied` so callers can
    fall back to a full fetch.
    """
    if end_inclusive < start:
        raise ValueError("end_inclusive must be >= start")
    want = end_inclusive - start + 1
    headers = {"Range": f"bytes={start}-{end_inclusive}"}
    try:
        with http_open(url, headers=headers, timeout=timeout) as response:
            status = getattr(response, "status", None) or response.getcode()
            data = bytes(response.read(want))
            if status == 206:
                content_range = response.headers.get("Content-Range")
                parsed = _parse_http_content_range(content_range)
                if (
                    parsed is None
                    or parsed[0] != start
                    or len(data) > parsed[1] - parsed[0] + 1
                ):
                    raise HttpRangeNotSatisfied(
                        f"{_shown(url)}: invalid Content-Range {content_range!r} "
                        f"for requested start={start}"
                    )
                # The body must hold the span Content-Range announces (up to
                # the bytes asked for); fewer bytes is a cut-off transfer.
                if len(data) < min(want, parsed[1] - parsed[0] + 1):
                    raise HttpRangeNotSatisfied(
                        f"{_shown(url)}: short range body ({len(data)} bytes for "
                        f"Content-Range {content_range!r})"
                    )
                return data
            if status == 200 and start == 0:
                return data
            raise HttpRangeNotSatisfied(
                f"{_shown(url)}: Range not satisfied (HTTP {status}, start={start})"
            )
    except HttpBlockedError:
        raise
    except HttpRangeNotSatisfied:
        raise
    except urllib.error.HTTPError as exc:
        if exc.code == 416:
            raise HttpRangeNotSatisfied(
                f"{_shown(url)}: Range not satisfied (HTTP 416, start={start})"
            ) from exc
        raise OSError(f"{_shown(url)}: HTTP {exc.code}") from exc
    except Exception as exc:
        # Translation boundary: remote reads report every failure as OSError.
        raise OSError(f"{_shown(url)}: {_scrub(exc)}") from exc
