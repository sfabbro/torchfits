"""Reads of a file on a server of which the cache has all, from ``stage()`` or a dataset.

They use this copy, unless the server says that it has another version now.
"""

from __future__ import annotations

import gzip
import logging
import socket
from pathlib import Path
from typing import Any

import pytest

import torchfits
from _web import Web, image, serve
from test_copies_that_vanish import READS, WHOLE, _is_same, files  # noqa: F401
from torchfits._io_engine import remote_partial
from torchfits._sources import SourceAuthError
from torchfits._sources.base import TransientFetchError

ALL = {**READS, **WHOLE}


@pytest.fixture(autouse=True)
def a_new_process(monkeypatch, tmp_path):
    monkeypatch.setenv("TORCHFITS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    monkeypatch.setenv("TORCHFITS_ALLOW_PRIVATE_HOSTS", "1")
    for name in ("TORCHFITS_RANGE_CACHE", "TORCHFITS_REMOTE_CACHE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("torchfits._sources.base.sleep", lambda seconds: None)
    monkeypatch.setattr(remote_partial, "_compared", {})
    monkeypatch.setattr(remote_partial, "_outdated", {})


def _nobody_knows_the_host(monkeypatch) -> None:
    def ask(*_args: Any, **_kwargs: Any) -> Any:
        raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")

    monkeypatch.setattr(socket, "getaddrinfo", ask)


@pytest.mark.parametrize("why", ["stopped", "busy", "no network"])
@pytest.mark.parametrize("name", ALL)
def test_a_server_that_does_not_answer(
    files,  # noqa: F811
    tmp_path: Path,
    monkeypatch,
    caplog,
    name: str,
    why: str,
):
    read = ALL[name]
    here = tmp_path / "all.fits"
    here.write_bytes(files["all.fits"])
    right = read(str(here), tmp_path)
    with serve() as web:
        web.files["all.fits"] = files["all.fits"]
        there = web.url("all.fits")
        torchfits.stage(there)
        if why == "busy":
            web.status = lambda path: 503
        if why != "stopped":
            if why == "no network":
                _nobody_knows_the_host(monkeypatch)
            with caplog.at_level(logging.WARNING, "torchfits"):
                assert _is_same(read(there, tmp_path), right)
    if why == "stopped":
        with caplog.at_level(logging.WARNING, "torchfits"):
            assert _is_same(read(there, tmp_path), right)
    said = [record.getMessage() for record in caplog.records]
    said = [text for text in said if "does not answer; reading the local copy" in text]
    assert len(said) == (name not in WHOLE), said


@pytest.mark.parametrize("name", ALL)
def test_a_server_without_names_for_its_versions(
    web: Web,
    files,  # noqa: F811
    tmp_path: Path,
    name: str,
):
    web.has_etag = False
    web.files["all.fits"] = files["all.fits"]
    here = tmp_path / "all.fits"
    here.write_bytes(files["all.fits"])
    there = web.url("all.fits")
    torchfits.stage(there)
    web.log.clear()
    for _again in range(2):
        assert _is_same(ALL[name](there, tmp_path), ALL[name](str(here), tmp_path))
    # One question at most, with an answer that has no byte of the file.
    assert web.log == [("all.fits", 200, 0)] * (name not in WHOLE)


@pytest.mark.parametrize("has_etag", [False, True])
def test_another_version(web: Web, monkeypatch, has_etag: bool):
    """Without its name, only one with another size is known to be another one."""
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE_TTL", "0")
    web.has_etag = has_etag
    web.files["a.fits"] = image(1)
    there = web.url("a.fits")
    torchfits.stage(there)
    assert torchfits.read(there).unique().tolist() == [1]
    web.files["a.fits"] = image(2)
    assert torchfits.read(there).unique().tolist() == [2 if has_etag else 1]
    web.files["a.fits"] = image(3, side=80)
    assert torchfits.read(there).unique().tolist() == [3]
    assert torchfits.read_header(there)["NAXIS1"] == 80


@pytest.mark.parametrize("name", ["a.fits.gz", "a.fits"])
@pytest.mark.parametrize("has_etag", [False, True])
def test_another_version_of_what_is_only_read_whole(
    web: Web, monkeypatch, has_etag: bool, name: str
):
    """A gzip file, and any one on a server that does not give parts."""
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE_TTL", "0")
    web.has_etag, web.has_ranges = has_etag, name.endswith("gz")
    there = web.url(name)
    for value in (1, 2, 3):
        data = image(value, side=40 * value)
        web.files[name] = gzip.compress(data) if name.endswith("gz") else data
        assert torchfits.read(there).unique().tolist() == [value]
        web.log.clear()
        assert torchfits.read_header(there)["NAXIS1"] == 40 * value
        assert torchfits.open(there)[0].header["NAXIS1"] == 40 * value
        assert web.log == [(name, 200, 0)]  # only the question for the version


def test_a_server_that_begins_to_name_its_versions(web: Web, monkeypatch):
    """Nobody knows whether the copy from before is the one that has a name now."""
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE_TTL", "0")
    web.has_etag = False
    web.files["a.fits"] = image(1)
    there = web.url("a.fits")
    torchfits.stage(there)
    web.files["a.fits"], web.has_etag = image(2), True
    assert torchfits.read(there).unique().tolist() == [2]


def test_a_server_that_names_its_versions_only_when_asked(web: Web, monkeypatch):
    """The answer to HEAD has an ETag, and the one with the file has none."""
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE_TTL", "0")
    web.has_names_in_get = False
    packed = [gzip.compress(image(value)) for value in (1, 2)]
    web.files["a.fits.gz"] = packed[0]
    there = web.url("a.fits.gz")
    for _ in range(5):
        assert torchfits.read(there).unique().tolist() == [1]
    # The first copy has no name, so it is fetched once more, and not each time.
    assert web.sent.count(("a.fits.gz", 200)) == 2
    web.files["a.fits.gz"] = packed[1]
    assert torchfits.read(there).unique().tolist() == [2]


def test_a_copy_of_an_unknown_version(web: Web):
    """What has been put into the cache by hand, for example."""
    web.files["a.fits"] = image(1)
    there = web.url("a.fits")
    copy = torchfits.stage(there).paths[0]
    for beside in Path(copy).parent.glob(Path(copy).name + ".*"):
        if beside.suffix != ".lock":
            beside.unlink()
    web.files["a.fits"] = image(2)
    assert torchfits.read(there).unique().tolist() == [2]


@pytest.mark.parametrize(
    "status, kind", [(404, FileNotFoundError), (403, SourceAuthError)]
)
def test_a_server_that_refuses(web: Web, status: int, kind: type[Exception]):
    web.files["a.fits"] = image(1)
    there = web.url("a.fits")
    torchfits.stage(there)
    web.status = lambda path: status
    with pytest.raises(kind):
        torchfits.read(there)


def test_nothing_is_there(web: Web, monkeypatch):
    web.files["a.fits"] = image(1)
    web.status = lambda path: 503
    with pytest.raises(TransientFetchError):
        torchfits.read(web.url("a.fits"))
