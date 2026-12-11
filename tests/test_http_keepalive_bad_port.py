"""A malformed port fails http_open_keepalive the way it fails http_open."""

from __future__ import annotations

import pytest

from torchfits import http_util


@pytest.mark.parametrize(
    "url", ["http://127.0.0.1:99999/x.fits", "http://127.0.0.1:abc/x.fits"]
)
def test_bad_port_raises_what_http_open_raises(monkeypatch, url):
    monkeypatch.delenv("TORCHFITS_ALLOW_PRIVATE_HOSTS", raising=False)
    monkeypatch.delenv("TORCHFITS_OFFLINE", raising=False)
    with pytest.raises(OSError) as plain:
        http_util.http_open(url)
    with pytest.raises(OSError) as pooled:
        http_util.http_open_keepalive(url)
    assert type(pooled.value) is type(plain.value) is http_util.HttpBlockedError
