"""VOSpace source through the optional ``vos`` client (internal).

``vos.Client.copy`` checks the transfer against the node's MD5 itself, so a
download here is one copy into the temporary file (no byte-level resume: the
client restarts a broken transfer).

Clients are pooled per process (:func:`_client`): a transfer borrows an idle
one and returns it, so its TLS connections to the service and the data nodes
are reused by later files, threads and calls.
"""

from __future__ import annotations

import importlib
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from torchfits.vos_uri import normalize_vos_uri

from .base import (
    CancelCheck,
    FetchResult,
    Progress,
    Source,
    SourceVersion,
    TransientFetchError,
    env_snapshot,
)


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
        with _client() as client:
            node = client.get_node(self.full_uri, force=True)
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
        with _client() as client:
            handle = client.open(
                self.full_uri,
                view="data",
                byte_range=f"bytes={offset}-{offset + length - 1}",
            )
            try:
                data = bytes(handle.read(length))
            finally:
                handle.close()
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
        with _client() as client:
            client.copy(self.full_uri, str(tmp))
        if not tmp.is_file() or tmp.stat().st_size == 0:
            raise OSError(f"{self.display}: vos copy produced empty file")
        size = tmp.stat().st_size
        if progress is not None:
            progress(size)
        return FetchResult(framed=True, version=SourceVersion(size, None))
