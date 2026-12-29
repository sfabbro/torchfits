"""VOSpace transfers borrow pooled ``vos.Client`` objects (#299).

A new client per file set up TLS sessions to the service and a data node
for every file; one client shared by every thread overflowed its connection
pool. A transfer borrows an idle client and returns it.
"""

from __future__ import annotations

import os
import sys
import threading
import types

import pytest

from torchfits._sources import vos as vos_source


class _Client:
    made: list["_Client"] = []

    def __init__(self) -> None:
        _Client.made.append(self)
        self.busy = False

    def copy(self, uri, dest):
        assert not self.busy, "a client served two transfers at once"
        self.busy = True
        try:
            with open(dest, "wb") as handle:
                handle.write(b"SIMPLE  =" + b" " * 2871)
            _Client.gate.wait(timeout=10)
        finally:
            self.busy = False


@pytest.fixture
def fake_vos(monkeypatch, tmp_path):
    module = types.ModuleType("vos")
    module.Client = _Client  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vos", module)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("VOSPACE_CERTFILE", raising=False)
    monkeypatch.setattr(vos_source, "_idle", [])
    monkeypatch.setattr(vos_source, "_idle_key", None)
    _Client.made = []
    _Client.gate = threading.Barrier(1)
    return module


def _fetch(tmp_path, name):
    source = vos_source.VosSource(f"vos:alice/{name}.fits")
    source.download(tmp_path / f"{name}.partial")


def test_sequential_transfers_reuse_one_client(fake_vos, tmp_path):
    for i in range(5):
        _fetch(tmp_path, f"f{i}")
    assert len(_Client.made) == 1


def test_concurrent_transfers_each_borrow_their_own(fake_vos, tmp_path):
    _Client.gate = threading.Barrier(4)
    threads = [
        threading.Thread(target=_fetch, args=(tmp_path, f"f{i}")) for i in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert len(_Client.made) == 4
    # Returned, and reused by the next round.
    _Client.gate = threading.Barrier(1)
    for i in range(4):
        _fetch(tmp_path, f"g{i}")
    assert len(_Client.made) == 4


def test_a_renewed_certificate_gets_new_clients(fake_vos, tmp_path):
    cert = tmp_path / "home" / ".ssl" / "cadcproxy.pem"
    cert.parent.mkdir(parents=True)
    cert.write_text("old")
    _fetch(tmp_path, "a")
    _fetch(tmp_path, "b")
    assert len(_Client.made) == 1
    cert.write_text("renewed proxy")
    _fetch(tmp_path, "c")
    assert len(_Client.made) == 2


def test_a_changed_vospace_certfile_gets_new_clients(fake_vos, tmp_path, monkeypatch):
    """After VOSPACE_CERTFILE's certificate changed from old-cert to
    new-cert, _client() returned the same client, still on old-cert."""
    cert = tmp_path / "cert.pem"
    cert.write_text("old-cert")
    monkeypatch.setenv("VOSPACE_CERTFILE", str(cert))
    _fetch(tmp_path, "a")
    _fetch(tmp_path, "b")
    assert len(_Client.made) == 1
    cert.write_text("new-cert, renewed")
    _fetch(tmp_path, "c")
    assert len(_Client.made) == 2
    other = tmp_path / "other.pem"
    other.write_text("another-cert")
    monkeypatch.setenv("VOSPACE_CERTFILE", str(other))
    _fetch(tmp_path, "d")
    assert len(_Client.made) == 3


def test_a_short_range_body_raises(fake_vos, monkeypatch):
    """read_range(100, 10) returned b'AA' for ``bytes=100-109`` of a
    1000-byte node: a short body before the end of the object must raise."""
    from torchfits._sources.base import TransientFetchError

    requested: list[str] = []
    size = {"length": "1000"}

    class Handle:
        def read(self, n):
            return b"AA"

        def close(self):
            pass

    class Node:
        props = size

    class RangeClient:
        def open(self, uri, view=None, byte_range=None):
            requested.append(byte_range)
            return Handle()

        def get_node(self, uri, force=False):
            return Node()

    monkeypatch.setattr(fake_vos, "Client", RangeClient)
    source = vos_source.VosSource("vos:alice/a.fits")
    with pytest.raises(TransientFetchError, match="short range body"):
        source.read_range(100, 10)
    assert requested == ["bytes=100-109"]
    size["length"] = "102"  # the object ends after those two bytes
    assert source.read_range(100, 10) == b"AA"


@pytest.mark.parametrize("status", [200, 206])
def test_a_whole_file_is_no_answer_to_a_range(fake_vos, monkeypatch, status):
    """The client asks the next server of its list without the range."""
    from types import SimpleNamespace

    from torchfits._sources.base import TransientFetchError

    class RangeClient:
        def open(self, uri, view=None, byte_range=None):
            return SimpleNamespace(
                resp=SimpleNamespace(status_code=status),
                read=lambda n: b"x" * n,
                close=lambda: None,
            )

    monkeypatch.setattr(fake_vos, "Client", RangeClient)
    source = vos_source.VosSource("vos:alice/a.fits")
    assert source.read_range(0, 10) == b"x" * 10
    if status == 206:
        assert source.read_range(100, 10) == b"x" * 10
    else:
        with pytest.raises(TransientFetchError, match="whole file"):
            source.read_range(100, 10)


def test_a_negative_node_length_is_no_size(fake_vos, monkeypatch):
    """stat() of a node whose length is '-1' returned
    SourceVersion(size=-1, tag='abc')."""

    class Node:
        props = {"length": "-1", "MD5": "abc"}

    class StatClient:
        def get_node(self, uri, force=False):
            return Node()

    monkeypatch.setattr(fake_vos, "Client", StatClient)
    version = vos_source.VosSource("vos:alice/a.fits").stat()
    assert (version.size, version.tag) == (None, "abc")


def test_a_client_whose_transfer_failed_is_dropped(fake_vos, tmp_path, monkeypatch):
    def broken(self, uri, dest):
        raise OSError("connection reset")

    monkeypatch.setattr(_Client, "copy", broken)
    with pytest.raises(OSError):
        _fetch(tmp_path, "a")
    assert vos_source._idle == []


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_forked_child_never_reuses_the_parents_clients(fake_vos, tmp_path):
    _fetch(tmp_path, "a")
    (parent_client,) = _Client.made
    read, write = os.pipe()
    pid = os.fork()
    if pid == 0:  # pragma: no cover - the child
        _fetch(tmp_path, "b")
        os.write(write, b"1" if _Client.made[-1] is not parent_client else b"0")
        os._exit(0)
    os.waitpid(pid, 0)
    assert os.read(read, 1) == b"1"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_child_forked_while_the_pool_is_locked_can_take_a_client(fake_vos):
    """A fork that lands while another thread holds the pool's lock (a
    DataLoader worker started mid-transfer) inherited it held: the child's
    first transfer blocked forever."""
    with vos_source._idle_lock:
        pid = os.fork()
        if pid == 0:  # pragma: no cover - the child
            os._exit(0 if vos_source._idle_lock.acquire(timeout=2) else 1)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
