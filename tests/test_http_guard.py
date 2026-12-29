"""HTTP fetch guard: DNS-rebinding pinning, redirect re-guard, guarded migration.

Loopback fixture servers stand in for remote hosts: DNS resolution and socket
dials are mocked so the guard sees public addresses while the dial spy records
what would have been contacted (relaying only the fixture hop to the real local
server). The safety bar under test: a private address is never dialed.
"""

from __future__ import annotations

import http.server
import ipaddress
import io
import socket
import threading
import urllib.request
from pathlib import Path

import pytest
import torch

import torchfits
import torchfits.cli.cmds_copy as cmds_copy
from torchfits import http_util

GLOBAL_A = "93.184.216.34"  # public unicast; never actually dialed
GLOBAL_B = "8.8.8.8"  # public unicast; never actually dialed


class _RedirectHandler(http.server.BaseHTTPRequestHandler):
    target = "http://10.0.0.5/evil.fits"

    def do_GET(self):
        self.send_response(302)
        self.send_header("Location", type(self).target)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *args):  # keep pytest output clean
        pass


@pytest.fixture()
def redirect_server():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RedirectHandler)
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    try:
        yield f"127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        thread.join()


def _mock_dns_and_dial(monkeypatch, names, dialed, relay=None):
    """Script DNS answers and record (optionally relay) socket dials.

    ``names`` maps hostname -> list of IPs returned in order (last repeats).
    ``relay`` maps a scripted IP -> real ``host:port`` to actually connect.
    """
    real_gai = socket.getaddrinfo
    real_connect = socket.create_connection
    state = {}

    def fake_gai(host, port, *args, **kwargs):
        ips = names.get(host)
        if ips is None:
            return real_gai(host, port, *args, **kwargs)
        idx = state.get(host, 0)
        state[host] = idx + 1
        ip = ips[min(idx, len(ips) - 1)]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, int(port or 0)))]

    def fake_create_connection(address, *args, **kwargs):
        host, port = address
        try:
            ip = str(ipaddress.ip_address(host))
        except ValueError:
            ip = fake_gai(host, port)[0][4][0]
        dialed.append(ip)
        target = (relay or {}).get(ip)
        if target is None:
            raise ConnectionRefusedError(f"dial spy: no route to {ip}")
        real_host, real_port = target.rsplit(":", 1)
        return real_connect((real_host, int(real_port)))

    monkeypatch.setattr(socket, "getaddrinfo", fake_gai)
    monkeypatch.setattr(socket, "create_connection", fake_create_connection)


def test_http_open_blocks_private_before_dial(monkeypatch):
    dialed = []
    _mock_dns_and_dial(monkeypatch, {}, dialed)
    with pytest.raises(http_util.HttpBlockedError, match="private"):
        http_util.http_open("http://10.0.0.5/x.fits")
    assert dialed == []


def test_connection_pins_guard_time_resolution(monkeypatch):
    """The dial target is the guard-time DNS answer; a rebound answer is never
    reached (DNS-rebinding defense)."""
    dialed = []
    _mock_dns_and_dial(
        monkeypatch, {"rebind.example.invalid": [GLOBAL_B, "127.0.0.1"]}, dialed
    )
    with pytest.raises(OSError):
        http_util.http_open("http://rebind.example.invalid:8080/x.fits")
    assert dialed == [GLOBAL_B]
    assert "127.0.0.1" not in dialed


def test_redirect_to_private_is_refused_end_to_end(monkeypatch, redirect_server):
    _RedirectHandler.target = "http://10.0.0.5/evil.fits"
    dialed = []
    _mock_dns_and_dial(
        monkeypatch,
        {"fixture.example.invalid": [GLOBAL_A]},
        dialed,
        relay={GLOBAL_A: redirect_server},
    )
    host, port = redirect_server.rsplit(":", 1)
    with pytest.raises(http_util.HttpBlockedError, match="redirect to internal"):
        http_util.http_open(f"http://fixture.example.invalid:{port}/start.fits")
    assert dialed == [GLOBAL_A]  # only the fixture hop was contacted


def test_redirect_hop_pinned_against_dns_rebinding(monkeypatch, redirect_server):
    """A redirect hop whose DNS rebounds must dial its re-guard-time address,
    never the private answer (redirect-to-private refused at the dial)."""
    _RedirectHandler.target = "http://rebind.example.invalid:8080/evil.fits"
    dialed = []
    _mock_dns_and_dial(
        monkeypatch,
        {
            "fixture.example.invalid": [GLOBAL_A],
            "rebind.example.invalid": [GLOBAL_B, "127.0.0.1"],
        },
        dialed,
        relay={GLOBAL_A: redirect_server},
    )
    host, port = redirect_server.rsplit(":", 1)
    with pytest.raises(OSError):
        http_util.http_open(f"http://fixture.example.invalid:{port}/start.fits")
    assert dialed == [GLOBAL_A, GLOBAL_B]
    assert "127.0.0.1" not in dialed


def test_copy_remote_uses_guarded_helper_not_urlretrieve(monkeypatch, tmp_path):
    def trap(*args, **kwargs):
        raise AssertionError("bare urllib.request.urlretrieve must not be used")

    monkeypatch.setattr(urllib.request, "urlretrieve", trap)

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()
            return False

    opened = []

    def fake_open(url, **kwargs):
        opened.append(url)
        return _Resp(b"fits-bytes")

    monkeypatch.setattr(http_util, "http_open", fake_open)
    out = tmp_path / "out.fits"
    cmds_copy._copy_remote("http://example.invalid/x.fits", str(out))
    assert opened == ["http://example.invalid/x.fits"]
    assert out.read_bytes() == b"fits-bytes"


def test_no_bare_urlretrieve_call_sites_in_src():
    src_root = Path(torchfits.__file__).parent
    offenders = [
        str(py)
        for py in sorted(src_root.rglob("*.py"))
        if "urlretrieve" in py.read_text()
    ]
    assert offenders == []


@pytest.mark.parametrize(
    "host", ["0177.0.0.1", "127.1", "2130706433", "0x7f.0.0.1", "08.1.1.1", "1.2.3"]
)
def test_non_canonical_numeric_hosts_are_refused(monkeypatch, host):
    """getaddrinfo may read ``0177.0.0.1`` as public 177.0.0.1 while
    ``inet_addr`` and a proxy read it as 127.0.0.1: only canonical dotted
    decimal is accepted for numeric hosts."""

    def no_dns(*args, **kwargs):
        raise AssertionError("numeric host must be refused before DNS")

    monkeypatch.setattr(socket, "getaddrinfo", no_dns)
    with pytest.raises(http_util.HttpBlockedError, match="non-canonical numeric"):
        http_util.guard_http_url(f"http://{host}:8080/x.fits")
    with pytest.raises(http_util.HttpBlockedError, match="non-canonical numeric"):
        torchfits.read(f"http://{host}:8080/x.fits")
    assert http_util.is_internal_url(f"http://{host}/x.fits")


@pytest.mark.parametrize("ip", ["100.64.0.1", "100.127.255.254", "192.0.0.8"])
def test_non_global_addresses_are_blocked(ip):
    with pytest.raises(http_util.HttpBlockedError, match="internal or private"):
        http_util.guard_http_url(f"http://{ip}/x.fits")


def test_canonical_public_ipv4_still_allowed():
    assert http_util._resolve_public_addrs("http://8.8.8.8/x.fits") == ("8.8.8.8",)


def test_a_name_server_that_does_not_answer_may_answer_later(monkeypatch):
    def fail(*args, **kwargs):
        raise socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")

    monkeypatch.setattr(socket, "getaddrinfo", fail)
    monkeypatch.setattr("torchfits._sources.base.sleep", lambda seconds: None)
    url = "http://survey.example.org/x.fits"
    http_util.guard_http_url(url)  # the cache may have the file
    for read in (torchfits.read, torchfits.read_header, torchfits.open):
        with pytest.raises(torchfits.TransientFetchError, match="fits: the name serv"):
            read(url)


def test_dns_failure_says_could_not_resolve(monkeypatch):
    def fail(*args, **kwargs):
        raise socket.gaierror(8, "nodename nor servname provided")

    monkeypatch.setattr(socket, "getaddrinfo", fail)
    url = "http://nosuch.example.invalid/x.fits"
    http_util.guard_http_url(url)  # the cache may have the file
    for read in (torchfits.read, torchfits.read_header, torchfits.open):
        with pytest.raises(
            http_util.HttpBlockedError, match="could not resolve host"
        ) as ei:
            read(url)
        assert "private" not in str(ei.value)


@pytest.mark.parametrize(
    "scheme",
    [
        "httpmem",
        "httpfile",
        "httpcompress",
        "httpsmem",
        "ftp",
        "ftps",
        "ftpmem",
        "root",
        "gsiftp",
        "shmem",
        "mem",
        "stdin",
        "compress",
        "rawfile",
    ],
)
def test_schemes_of_cfitsio_drivers_are_refused(monkeypatch, scheme):
    """Only torchfits' own sources open a URL: a name that picks one of
    CFITSIO's drivers is an unknown scheme, in any function."""
    dialed = []
    _mock_dns_and_dial(monkeypatch, {}, dialed)
    url = f"{scheme}://{GLOBAL_A}/x.fits"
    for call in (
        torchfits.read,
        torchfits.read_header,
        torchfits.open,
        torchfits.table.read,
        lambda u: torchfits.read_subset(u, 0, 0, 0, 1, 1),
        lambda u: torchfits.write(u, torch.ones(2)),
        lambda u: torchfits.table.append_rows(u, {"A": [1]}),
    ):
        with pytest.raises(ValueError, match=f"unsupported URL scheme '{scheme}'"):
            call(url)
    assert dialed == []


def test_a_redirect_to_ftp_is_refused(monkeypatch, redirect_server):
    # urllib would follow it with its own FTP client, which looks the host up
    # again instead of dialing the address the guard checked.
    _RedirectHandler.target = "ftp://ftp.example.invalid/evil.fits"
    dialed = []
    _mock_dns_and_dial(
        monkeypatch,
        {
            "fixture.example.invalid": [GLOBAL_A],
            "ftp.example.invalid": [GLOBAL_B],
        },
        dialed,
        relay={GLOBAL_A: redirect_server},
    )
    port = redirect_server.rsplit(":", 1)[1]
    with pytest.raises(http_util.HttpBlockedError):
        http_util.http_open(f"http://fixture.example.invalid:{port}/start.fits")
    assert dialed == [GLOBAL_A]


class _ProxyHandler(http.server.BaseHTTPRequestHandler):
    seen: list[str] = []

    def do_GET(self):
        type(self).seen.append(self.requestline)
        body = b"via-proxy"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def test_http_open_goes_through_configured_proxy(monkeypatch):
    """With ``http_proxy`` set the socket must reach the proxy, not the
    target's pinned address at the proxy's port."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ProxyHandler)
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    _ProxyHandler.seen = []
    for name in ("no_proxy", "NO_PROXY", "HTTP_PROXY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("http_proxy", f"http://127.0.0.1:{server.server_address[1]}")
    resolved = []

    def fake_resolve(url):
        resolved.append(url)
        return (GLOBAL_A,)

    monkeypatch.setattr(http_util, "_resolve_public_addrs", fake_resolve)
    try:
        with http_util.http_open("http://files.example/data.fits", timeout=5) as r:
            body = r.read()
    finally:
        server.shutdown()
        thread.join()
    assert body == b"via-proxy"
    assert _ProxyHandler.seen == ["GET http://files.example/data.fits HTTP/1.1"]
    assert resolved == ["http://files.example/data.fits"]  # target still guarded


def test_proxy_does_not_bypass_guard(monkeypatch):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    with pytest.raises(http_util.HttpBlockedError, match="internal or private"):
        http_util.http_open("http://10.0.0.5/x.fits")


@pytest.mark.parametrize("ip", ["192.0.0.8", "100.64.0.1", "198.18.0.1", "2001:db8::1"])
def test_special_purpose_ranges_blocked_whatever_ipaddress_says(ip, monkeypatch):
    """Older Pythons (e.g. 3.11) classify 192.0.0.0/24 as global; the guard
    must not depend on the interpreter's ipaddress tables."""
    import ipaddress

    from torchfits import http_util

    for cls in (ipaddress.IPv4Address, ipaddress.IPv6Address):
        monkeypatch.setattr(cls, "is_global", property(lambda self: True))
        for name in ("is_private", "is_reserved", "is_loopback", "is_link_local"):
            monkeypatch.setattr(cls, name, property(lambda self: False))
    assert http_util._is_blocked_ip(ipaddress.ip_address(ip))
