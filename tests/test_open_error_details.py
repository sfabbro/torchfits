"""Open failures carry the reason the native library gives."""

from __future__ import annotations

import os

import pytest
import torch

import torchfits

# The start of a gzip stream, then bytes that are none.
_BROKEN_GZIP = b"\x1f\x8b\x08\x00" + b"\0" * 6 + b"\xff" * 400


def test_a_local_path_with_a_url_like_prefix_is_a_file(tmp_path, monkeypatch):
    # Only a leading "scheme://" is a URL. The scheme was everything before
    # the first "://", so the local file "ftps_x/http://a.fits" (that is,
    # ftps_x/http:/a.fits) was refused as an ftps:// URL.
    monkeypatch.chdir(tmp_path)
    os.makedirs("ftps_x/http:")
    torchfits.write("ftps_x/http:/a.fits", torch.ones(2))
    assert torchfits.read("ftps_x/http://a.fits").tolist() == [1.0, 1.0]


def test_open_failure_includes_the_native_reason(tmp_path):
    path = str(tmp_path / "bad.fits.gz")
    with open(path, "wb") as handle:
        handle.write(_BROKEN_GZIP)
    with pytest.raises((OSError, RuntimeError)) as excinfo:
        torchfits.read_header(path)
    message = str(excinfo.value)
    assert f"Could not open FITS file: {path} (" in message
    assert "uncompress" in message


def test_open_does_not_repeat_its_prefix(tmp_path):
    path = str(tmp_path / "bad.fits.gz")
    with open(path, "wb") as handle:
        handle.write(_BROKEN_GZIP)
    with pytest.raises(RuntimeError) as excinfo:
        torchfits.open(path)
    assert str(excinfo.value).count("Failed to open FITS file") == 1


@pytest.mark.parametrize("pad", [0, 2])
def test_a_long_utf8_name_is_whole_in_the_error(tmp_path, monkeypatch, pad):
    # The reasons that the native library gives are cut at 80 bytes, which can
    # be inside of a character.
    monkeypatch.chdir(tmp_path)
    name = "a" * pad + "é" * 60 + ".fits.gz"
    with open(name, "wb") as handle:
        handle.write(_BROKEN_GZIP)
    with pytest.raises((OSError, RuntimeError)) as excinfo:
        torchfits.read_header(name)
    assert str(excinfo.value).startswith(f"Could not open FITS file: {name} (")
