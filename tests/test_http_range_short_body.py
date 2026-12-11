"""A 206 body shorter than its Content-Range is not the requested range."""

from __future__ import annotations

import io

import pytest

from torchfits import http_util


class _Response(io.BytesIO):
    status = 206

    def __init__(self, body: bytes, content_range: str) -> None:
        super().__init__(body)
        self.headers = {"Content-Range": content_range}


def _serve(monkeypatch, body: bytes, content_range: str) -> None:
    monkeypatch.setattr(
        http_util,
        "http_open",
        lambda url, headers=None, timeout=None: _Response(body, content_range),
    )


def test_short_206_body_raises(monkeypatch):
    _serve(monkeypatch, b"0123456789", "bytes 0-99/1000")
    with pytest.raises(http_util.HttpRangeNotSatisfied, match="short range body"):
        http_util.http_read_range("https://example.org/x.fits", 0, 99)


def test_full_206_body_and_a_range_cut_at_eof_are_returned(monkeypatch):
    _serve(monkeypatch, bytes(100), "bytes 0-99/1000")
    assert len(http_util.http_read_range("https://example.org/x.fits", 0, 99)) == 100
    # The file ends at byte 49: the server answers the shorter span.
    _serve(monkeypatch, bytes(50), "bytes 0-49/50")
    assert len(http_util.http_read_range("https://example.org/x.fits", 0, 99)) == 50
