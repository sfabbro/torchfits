"""Reads of a file on a server of which the cache has all, from ``stage()`` or a dataset.

They use this copy, unless the server says that it has another version now.
"""

from __future__ import annotations

import gzip
import logging
import socket
from concurrent.futures import ThreadPoolExecutor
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


def _without(name: str, *commands: str):
    """A server that leaves out this name in its answers to these commands."""
    return lambda command, names: {
        key: value
        for key, value in names.items()
        if key != name or command not in commands
    }


def _weak_in(command_of_weak: str):
    def names(command: str, names: dict[str, str]) -> dict[str, str]:
        mark = "W/" if command == command_of_weak else ""
        return {**names, "ETag": mark + names["ETag"]}

    return names


#: How a server names a version, and how often it sends a file before it is known by a
#: name: once more, if the answer with the file has nothing in common with the one before.
WAYS = {
    "the same": (lambda command, names: names, 1),
    "ETag only in HEAD": (_without("ETag", "GET"), 1),
    "ETag only in GET": (_without("ETag", "HEAD"), 1),
    "time only in HEAD": (_without("Last-Modified", "GET"), 1),
    "weak in HEAD": (_weak_in("HEAD"), 1),
    "weak in GET": (_weak_in("GET"), 1),
    "nothing in GET": (lambda command, names: names if command == "HEAD" else {}, 2),
    "different names": (
        lambda command, names: {
            key: names[key] for key in ["Last-Modified" if command == "GET" else "ETag"]
        },
        2,
    ),
}


@pytest.mark.parametrize("way", WAYS)
def test_a_server_that_names_one_version_in_two_ways(web: Web, monkeypatch, way: str):
    """A file that has not changed is not fetched each time, and a changed one is."""
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE_TTL", "0")
    web.has_times = True
    web.names, most = WAYS[way]
    there = web.url("a.fits.gz")
    for value in (1, 2, 3):
        web.files["a.fits.gz"] = gzip.compress(image(value))
        web.sent.clear()
        for _ in range(4):
            assert torchfits.read(there).unique().tolist() == [value]
        torchfits.stage(there, refresh=True)
        whole = web.sent.count(("a.fits.gz", 200))
        assert whole == (most if value == 1 else 1)


@pytest.mark.parametrize("status", [403, 405, 501])
def test_a_server_that_refuses_the_question(web: Web, monkeypatch, status: int):
    """A URL can be signed for GET only, and some servers do not know HEAD."""
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE_TTL", "0")
    web.status_of_head = status
    there = web.url("a.fits.gz")
    for value in (1, 2):
        web.files["a.fits.gz"] = gzip.compress(image(value))
        for _ in range(3):
            assert torchfits.read(there).unique().tolist() == [value]
        torchfits.stage(there, refresh=True)
        assert web.sent.count(("a.fits.gz", 200)) == value


def test_a_second_change_within_a_second(web: Web, monkeypatch):
    """The time in the answer with the file is the same then, and the ETag, which only
    the answer to HEAD has, is another one."""
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE_TTL", "0")
    web.has_times, web.names = True, _without("ETag", "GET")
    there = web.url("a.fits.gz")
    for value, second in ((1, "first"), (2, "next"), (3, "next")):
        web.files["a.fits.gz"] = gzip.compress(image(value), 0)  # of one size
        monkeypatch.setattr(web, "time_of", lambda path, etag, second=second: second)
        for _ in range(3):
            assert torchfits.read(there).unique().tolist() == [value]
    assert web.sent.count(("a.fits.gz", 200)) == 3


def test_an_outdated_copy_is_compared_as_often_as_a_current_one(web: Web, monkeypatch):
    """Reads of parts leave the copy as it is, and ask for the version now and then."""
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE_TTL", "0")
    web.files["a.fits"] = image(1)
    there = web.url("a.fits")
    torchfits.stage(there)
    web.files["a.fits"] = image(2)
    assert torchfits.read(there).unique().tolist() == [2]
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE_TTL", "60")
    web.log.clear()
    for _ in range(5):
        assert torchfits.read(there).unique().tolist() == [2]
    assert web.log == []
    # What needs the whole file replaces the copy, and then every read has it.
    torchfits.stage(there, refresh=True)
    web.log.clear()
    assert torchfits.read(there).unique().tolist() == [2]
    assert len(web.log) == 1
    web.log.clear()
    assert torchfits.read(there).unique().tolist() == [2]
    assert web.log == []


@pytest.mark.parametrize("has_names_in_get", [False, True])
def test_many_threads_replace_an_outdated_copy_once(
    web: Web, monkeypatch, has_names_in_get: bool
):
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE_TTL", "0")
    web.has_names_in_get = has_names_in_get
    web.files["a.fits.gz"] = gzip.compress(image(1))
    there = web.url("a.fits.gz")
    torchfits.stage(there)
    web.files["a.fits.gz"] = gzip.compress(image(2))
    web.wait = lambda path: 0.02
    web.sent.clear()
    with ThreadPoolExecutor(12) as pool:
        values = pool.map(lambda _: torchfits.read(there).unique().tolist(), range(12))
        assert list(values) == [[2]] * 12
    assert web.sent.count(("a.fits.gz", 200)) == 1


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


@pytest.mark.parametrize("name", ALL)
def test_a_server_that_makes_the_file_is_asked_once(
    web: Web,
    files,  # noqa: F811
    tmp_path: Path,
    name: str,
):
    """A service for cutouts knows no Range. Its first answer, which took it seconds, was
    thrown away, and the file was asked for once more."""
    here = tmp_path / "all.fits"
    here.write_bytes(files["all.fits"])
    web.has_ranges = web.has_etag = False
    web.files["all.fits"] = files["all.fits"]
    there = web.url("all.fits")
    right = ALL[name](str(here), tmp_path)
    for _ in range(2):
        assert _is_same(ALL[name](there, tmp_path), right)
        assert web.log == [("all.fits", 200, 0)]


def test_the_answer_with_the_whole_file_breaks(web: Web):
    web.has_ranges = False
    web.files["a.fits"] = image(1, 1000)
    cuts = iter([2_000_000, 100])
    web.cut = lambda path: next(cuts, None)
    assert torchfits.read(web.url("a.fits")).unique().tolist() == [1]
    assert [status for _, status, _ in web.log] == [200] * 3


def test_an_answer_that_nobody_needs_is_closed(web: Web):
    """A thread keeps one such answer at most."""
    web.has_ranges = False
    for name in ("a.fits", "b.fits"):
        web.files[name] = image(1, 1000)
        assert remote_partial.localize_subset(web.url(name), 0, 0, 0, 5, 5) is None
    last = remote_partial._answers.last
    assert last is not None and last[0] == web.url("b.fits")
    assert remote_partial._answers.take(web.url("a.fits")) is None
    assert last[1]._conn is None and remote_partial._answers.last is None
