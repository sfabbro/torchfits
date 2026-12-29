"""Errors of servers: each names the URL, and has the type of the same mistake with a
local file."""

from __future__ import annotations

import gzip
import socket
from collections.abc import Callable
from typing import Any

import pytest
import torch

import torchfits
from _web import image
from torchfits import FITSFormatError, SourceAuthError, TransientFetchError, table
from torchfits.data import (
    Band,
    FitsCubeDataset,
    FitsImageDataset,
    FitsImageIterableDataset,
    FitsMultiBandDataset,
    FitsSpectrumDataset,
)

CALLS: dict[str, Callable[[str], Any]] = {
    "read": torchfits.read,
    "read_subset": lambda url: torchfits.read_subset(url, 0, 0, 0, 5, 5),
    "read_header": torchfits.read_header,
    "read many": lambda url: torchfits.read([url, url]),
    "table.read": table.read,
    "open": lambda url: torchfits.open(url)[0].data,
    "stage": torchfits.stage,
    "refresh": lambda url: torchfits.stage(url, refresh=True),
    "item": lambda url: FitsImageDataset(url, return_label=False)[0],
    "items": lambda url: list(FitsImageIterableDataset([url, url])),
}


@pytest.fixture
def impatient(monkeypatch):
    monkeypatch.setenv("TORCHFITS_FETCH_RETRIES", "1")
    monkeypatch.setattr("torchfits._sources.base.sleep", lambda seconds: None)


@pytest.mark.filterwarnings("ignore:prefetch failed")
@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("has_ranges", [True, False])
@pytest.mark.parametrize(
    "fault, expected",
    [
        ("cut", TransientFetchError),
        ("cut in a chunk", TransientFetchError),
        ("too slow", TransientFetchError),
        ("not there", TransientFetchError),
        (503, TransientFetchError),
        (403, SourceAuthError),
        (404, FileNotFoundError),
        (410, FileNotFoundError),
        (400, OSError),
    ],
)
def test_an_error_of_a_server_names_the_url(
    web, monkeypatch, impatient, call, has_ranges, fault, expected
):
    web.files["a.fits"] = image(1, side=300)
    web.has_ranges = has_ranges
    url = web.url("a.fits?token=secret")
    if fault == "too slow":
        monkeypatch.setenv("TORCHFITS_HTTP_TIMEOUT", "0.2")
        web.wait = lambda path: 0.6
    elif fault == "not there":
        with socket.create_server(("127.0.0.1", 0)) as free:
            url = f"http://127.0.0.1:{free.getsockname()[1]}/a.fits?token=secret"
    elif isinstance(fault, int):
        web.status = lambda path: fault
    else:
        web.is_chunked = fault == "cut in a chunk"
        web.cut = lambda path: 2000
    with pytest.raises(OSError) as caught:
        CALLS[call](url)
    error = caught.value
    assert isinstance(error, expected), repr(error)
    if expected is OSError:
        assert not isinstance(error, (TransientFetchError, FileNotFoundError))
    assert url.partition("?")[0] in str(error)
    assert "secret" not in str(error)


@pytest.mark.parametrize("name", ["ä.fits", "a b.fits", "a%20c.fits", "a+[1].fits"])
@pytest.mark.parametrize("call", [call for call in CALLS if call != "table.read"])
def test_names_with_blanks_and_other_letters(web, name, call):
    web.files[name.replace("%20", " ")] = image(4)
    if "[" in name and call in ("read", "read_header"):
        name = name.replace("[", "%5B").replace("]", "%5D")
    CALLS[call](web.url(name))


def test_an_address_that_nobody_can_ask_is_an_error_at_once(web, impatient):
    with pytest.raises(OSError, match="a.fits") as caught:
        torchfits.stage("http://no host/a.fits")
    assert not isinstance(caught.value, TransientFetchError)


@pytest.mark.filterwarnings("ignore:prefetch failed")
@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("comes_back", [True, False])
def test_a_name_server_that_does_not_answer_is_asked_again(
    web, tmp_path, monkeypatch, impatient, call, comes_back
):
    web.files["a.fits"] = image(1)
    if call == "table.read":
        table.write(str(tmp_path / "t.fits"), {"A": [1, 2]})
        web.files["a.fits"] = (tmp_path / "t.fits").read_bytes()
    ask = socket.getaddrinfo
    asked = []

    def answer(host, *args, **kwargs):
        asked.append(host)
        if not comes_back or len(asked) == 1:
            raise socket.gaierror(socket.EAI_AGAIN, "Temporary failure")
        return ask(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", answer)
    if comes_back:
        CALLS[call](web.url("a.fits"))
        return
    with pytest.raises(TransientFetchError, match="a.fits: .*Temporary"):
        CALLS[call](web.url("a.fits"))


@pytest.fixture
def files(web, tmp_path):
    """The same HDUs as a file here, on a server, and there without an easy way to its
    parts: no ranges, or packed as a whole."""
    path = tmp_path / "a.fits"
    torchfits.write(str(path), torch.ones(8, 9), header={"EXTNAME": "SCI"})
    torchfits.insert_hdu(str(path), torch.ones(5), 1, header={"EXTNAME": "LINE"})
    torchfits.insert_hdu(str(path), {"A": torch.arange(5)}, 2)
    empty = tmp_path / "e.fits"
    table.write(str(empty), {"A": torch.arange(5)})
    packed = tmp_path / "a.fits.gz"
    packed.write_bytes(gzip.compress(path.read_bytes(), mtime=0))
    for found in tmp_path.glob("*.fits*"):
        web.files[found.name] = found.read_bytes()
    return tmp_path


MISTAKES: dict[str, tuple[str, Callable[[str], Any]]] = {
    "no such HDU": ("a.fits", lambda name: torchfits.read(name, hdu=9)),
    "no such name": ("a.fits", lambda name: torchfits.read(name, hdu="NOPE")),
    "no such pair": ("a.fits", lambda name: torchfits.read(name, hdu=("SCI", 2))),
    "one of several": ("a.fits", lambda name: torchfits.read_hdus(name, [0, "NOPE"])),
    "no such column": (
        "a.fits",
        lambda name: torchfits.read(name, hdu=2, columns=["B"]),
    ),
    "a table is no image": ("a.fits", lambda name: torchfits.read_tensor(name, 2)),
    "no cutout of a table": (
        "a.fits",
        lambda name: torchfits.read_subset(name, 2, 0, 0, 3, 3),
    ),
    "no cutout of a line": (
        "a.fits",
        lambda name: torchfits.read_subset(name, 1, 0, 0, 3, 3),
    ),
    "no cutout of an empty HDU": (
        "e.fits",
        lambda name: torchfits.read_subset(name, 0, 0, 0, 3, 3),
    ),
    "cutouts of a table": (
        "a.fits",
        lambda name: torchfits.read_cutouts(name, 2, [(0, 0)], 2),
    ),
    "a reader for a table": (
        "a.fits",
        lambda name: torchfits.open_subset_reader(name, 2),
    ),
    "header of no HDU": ("a.fits", lambda name: torchfits.read_header(name, 9)),
    "no such keyword": (
        "a.fits",
        lambda name: torchfits.read_keys(name, ["NAXISX"], hdu=0),
    ),
    "shape of a table": ("a.fits", lambda name: torchfits.read_shape(name, 2)),
    "rows of an image": ("a.fits", lambda name: torchfits.read_nrows(name, 0)),
    "names of an image": ("a.fits", lambda name: torchfits.read_colnames(name, 0)),
    "an image is no table": ("a.fits", lambda name: table.read(name, 0)),
    "no such column of a table": (
        "a.fits",
        lambda name: table.read(name, 2, columns=["B"]),
    ),
    "a condition on no column": (
        "a.fits",
        lambda name: table.read(name, 2, where="B > 1"),
    ),
    "a condition with a fault": (
        "a.fits",
        lambda name: table.read(name, 2, where="A >"),
    ),
    "a scan of no column": (
        "a.fits",
        lambda name: list(table.scan(name, 2, columns=["B"])),
    ),
}


@pytest.mark.parametrize("form", ["ranges", "no ranges", "packed"])
@pytest.mark.parametrize("mistake", MISTAKES)
def test_a_mistake_has_the_error_of_a_local_file(web, files, mistake, form):
    name, call = MISTAKES[mistake]
    web.has_ranges = form != "no ranges"
    if form == "packed" and name == "a.fits":
        name += ".gz"
    with pytest.raises(Exception) as here:
        call(str(files / name))
    with pytest.raises(Exception) as there:
        call(web.url(name))
    assert type(there.value) is type(here.value)
    assert str(there.value).replace(web.base, str(files)) == str(here.value)
    path = getattr(here.value, "path", None)
    if path is not None:
        assert there.value.path == web.url(name)


@pytest.mark.parametrize(
    "make",
    [
        lambda name, hdu: FitsImageDataset(name, hdu=hdu, return_label=False)[0],
        lambda name, hdu: FitsImageDataset([name] * 2, hdu=hdu).__getitems__([0, 1]),
        lambda name, hdu: list(FitsImageIterableDataset(name, hdu=hdu)),
        lambda name, hdu: FitsMultiBandDataset([name], [Band("r", sci=hdu)])[0],
        lambda name, hdu: FitsSpectrumDataset(name, hdu=hdu)[0],
        lambda name, hdu: FitsCubeDataset(name, hdu=hdu, slice_index=0)[0],
    ],
    ids=["item", "batch", "stream", "bands", "spectrum", "cube"],
)
@pytest.mark.parametrize(
    "name, hdu", [("a.fits", 9), ("a.fits", "NOPE"), ("a.fits", 2)]
)
def test_a_dataset_names_the_file_of_the_server(web, files, make, name, hdu):
    with pytest.raises(Exception) as here:
        make(str(files / name), hdu)
    with pytest.raises(Exception) as there:
        make(web.url(name), hdu)
    assert type(there.value) is type(here.value)
    assert str(there.value).replace(web.base, str(files)) == str(here.value)


@pytest.mark.parametrize("form", ["ranges", "no ranges"])
@pytest.mark.parametrize("name", ["bad.fits", "cut.fits", "cut.fits.gz", "empty.fits"])
@pytest.mark.parametrize(
    "call",
    [
        torchfits.read,
        lambda name: torchfits.read_subset(name, 0, 0, 0, 3, 3),
        lambda name: FitsImageDataset(name, return_label=False)[0],
        lambda name: list(FitsImageIterableDataset(name)),
    ],
    ids=["read", "read_subset", "item", "stream"],
)
def test_a_damaged_file_has_the_error_of_a_local_one(web, tmp_path, call, name, form):
    data = image(1, side=200)
    content = {
        "bad.fits": b"<html>" * 1000,
        "cut.fits": data[:-14400],
        "cut.fits.gz": gzip.compress(data)[:-40],
        "empty.fits": b"",
    }[name]
    (tmp_path / name).write_bytes(content)
    web.files[name] = content
    web.has_ranges = form == "ranges"
    with pytest.raises(FITSFormatError) as here:
        call(str(tmp_path / name))
    with pytest.raises(FITSFormatError) as there:
        call(web.url(name))
    assert type(there.value) is type(here.value)
    assert web.url(name) in str(there.value)
    assert str(tmp_path / "cache") not in str(there.value)
