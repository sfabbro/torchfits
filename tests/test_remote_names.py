"""Names of files on servers: with an HDU or a section behind them, and files that are
in the cache already."""

from __future__ import annotations

import email.utils
import time

import pytest
import torch

import torchfits
from _web import image
from torchfits import OfflineError, table
from torchfits._io_engine import range_cache, remote_partial
from torchfits.data import (
    Band,
    FitsCubeDataset,
    FitsImageDataset,
    FitsImageIterableDataset,
    FitsMultiBandDataset,
    FitsSpectrumDataset,
    FitsSpectrumIterableDataset,
    FitsStagedCutoutIterableDataset,
    FitsTableDataset,
    FitsTableIterableDataset,
    discover_bands,
    make_loader,
)


@pytest.fixture
def both(web, tmp_path):
    """The name of a file here, and that of the same one on a server."""
    path = tmp_path / "a.fits"
    torchfits.write(str(path), torch.arange(48.0).reshape(6, 8))
    cube = torch.arange(3 * 6 * 8, dtype=torch.int32).reshape(3, 6, 8)
    torchfits.insert_hdu(str(path), cube, 1, header={"EXTNAME": "CUBE"})
    torchfits.insert_hdu(str(path), torch.full((6, 8), 5.0), 2, header={"EXTNAME": "S"})
    columns = {"A": torch.arange(40), "FLUX": torch.arange(80.0).reshape(40, 2)}
    torchfits.insert_hdu(str(path), columns, 3, header={"EXTNAME": "CAT"})
    web.files["a.fits"] = path.read_bytes()
    return str(path), web.url("a.fits")


def _first(items: object) -> object:
    return next(iter(items))  # type: ignore[call-overload]


DATASETS = {
    "image": lambda name: FitsImageDataset(name + "[S]", return_label=False)[0],
    "images": lambda name: FitsImageDataset(
        [name + "[S]", name + "[0]"], return_label=False
    ).__getitems__([1, 0]),
    "section": lambda name: FitsImageDataset(name + "[0][2:5,1:3]", return_label=False)[
        0
    ],
    "stream": lambda name: list(FitsImageIterableDataset([name + "[S]", name])),
    "plane": lambda name: FitsCubeDataset(
        name + "[CUBE]", slice_index=2, return_label=False
    )[0],
    "bands": lambda name: FitsMultiBandDataset([name + "[S]"], [Band("s", sci=0)])[0],
    "spectrum": lambda name: FitsSpectrumDataset(name + "[CAT]", column="FLUX", row=3)[
        0
    ],
    "spectra": lambda name: list(
        FitsSpectrumIterableDataset(name + "[CAT]", column="FLUX", row=3)
    ),
    "table": lambda name: FitsTableDataset(name + "[CAT]")[7],
    "lazy table": lambda name: FitsTableDataset(name + "[CAT]", lazy=True)[7],
    "table stream": lambda name: _first(FitsTableIterableDataset(name + "[CAT]")),
    "cutouts": lambda name: list(
        FitsStagedCutoutIterableDataset(name + "[S]", cutouts_per_file=2, cutout_size=3)
    ),
    "a decoded file": lambda name: FitsImageDataset(
        name + "[S]", return_label=False, cache_layout="fits"
    )[0],
    "decoded arrays": lambda name: FitsImageDataset(
        name + "[S]", return_label=False, cache_layout="blocks"
    )[0],
    "a loader that stages": lambda name: list(
        make_loader(
            FitsImageDataset([name + "[S]", name], return_label=False),
            batch_size=2,
            shuffle=False,
            stage=True,
        )
    ),
    "a decoding loader": lambda name: list(
        make_loader(
            FitsImageDataset(
                [name + "[S]", name], return_label=False, cache_layout="blocks"
            ),
            batch_size=1,
            shuffle=False,
            stage=True,
        )
    ),
}


def _equal(one: object, other: object) -> bool:
    if isinstance(one, torch.Tensor):
        return isinstance(other, torch.Tensor) and torch.equal(one, other)
    if isinstance(one, dict):
        return list(one) == list(other) and all(_equal(one[k], other[k]) for k in one)
    if isinstance(one, (list, tuple)):
        return len(one) == len(other) and all(map(_equal, one, other))
    return one == other


@pytest.mark.parametrize("kind", DATASETS)
def test_a_dataset_takes_names_with_an_hdu(both, kind):
    here, there = map(DATASETS[kind], both)
    assert here is not None and _equal(here, there)
    # Once more, now that the file is in the cache.
    assert _equal(here, DATASETS[kind](both[1]))


def test_stage_takes_names_with_an_hdu(web, both, tmp_path):
    for name in both:
        names = [name + "[S]", name, name + "[1][2:3,*,*]"]
        staged = torchfits.stage(names, to=tmp_path / "here")
        assert list(staged.mapping) == names
        whole = staged.mapping[name]
        assert list(staged) == [whole + "[S]", whole, whole + "[1][2:3,*,*]"]
        assert torchfits.read(staged[0]).unique().tolist() == [5.0]
        assert torchfits.read(staged[2]).shape == (3, 6, 2)
        assert len(staged.fetched) == 1
        assert list(torchfits.stage(names, to=tmp_path / "here")) == list(staged)
        with pytest.raises(FileNotFoundError):
            torchfits.stage(name.replace("a.fits", "no.fits") + "[1]")
    assert web.asked("a.fits") == 1


def test_a_file_whose_name_ends_with_a_bracket(both, tmp_path):
    odd = tmp_path / "odd[1]"
    odd.write_bytes((tmp_path / "a.fits").read_bytes())
    assert open(torchfits.stage(str(odd))[0], "rb").read(6) == b"SIMPLE"


def test_bands_of_a_name_with_an_hdu(both):
    errors = []
    for name in both:
        with pytest.raises(ValueError) as caught:
            discover_bands(name + "[S]")
        errors.append(str(caught.value).count("[S] names an HDU"))
    assert errors == [1, 1]


READS = {
    "read": lambda url: torchfits.read(url, 1),
    "read_header": lambda url: dict(torchfits.read_header(url, 1)),
    "read_subset": lambda url: torchfits.read_subset(url, 0, 1, 1, 4, 5),
    "a reader": lambda url: torchfits.open_subset_reader(url, 0).read_subset(
        1, 1, 4, 5
    ),
    "read_cutouts": lambda url: torchfits.read_cutouts(url, 0, [(0, 0), (2, 3)], 3),
    "read_num_hdus": torchfits.read_num_hdus,
    "table.read": lambda url: table.read(url, 3).to_pydict(),
    "table.read of rows": lambda url: table.read(url, "CAT", rows=[3, 5]).to_pydict(),
    "table.scan": lambda url: [b.to_pydict() for b in table.scan(url, 3, batch_size=9)],
    "table.scan_torch": lambda url: list(table.scan_torch(url, 3, batch_size=9)),
    "open": lambda url: torchfits.open(url)[0].data[:],
}


@pytest.mark.parametrize("call", READS)
def test_a_staged_file_is_read_without_a_network(web, both, monkeypatch, call):
    here, there = both
    torchfits.stage(there)
    monkeypatch.setenv("TORCHFITS_OFFLINE", "1")
    web.log.clear()
    assert _equal(READS[call](here), READS[call](there))
    assert not web.log
    with pytest.raises(OfflineError):
        READS[call](there.replace("a.fits", "b.fits"))


def test_a_staged_file_is_not_fetched_again(web, both, monkeypatch):
    here, there = both
    torchfits.stage(there)
    web.log.clear()
    for call in READS.values():
        assert _equal(call(here), call(there))
    # One question whether the server has the same version, and no byte of the file.
    assert web.log == [("a.fits", 200, 0)]
    assert not range_cache.default_range_cache()._usage()[0]

    # A new version is noticed as soon as for a file whose parts are in the cache.
    web.files["a.fits"] = web.files["a.fits"].replace(b"CUBE", b"CUBO")
    assert torchfits.read_header(there, 1)["EXTNAME"] == "CUBE"
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE_TTL", "0")
    assert torchfits.read_header(there, 1)["EXTNAME"] == "CUBO"
    torchfits.stage(there, refresh=True)
    assert torchfits.read_header(there, 1)["EXTNAME"] == "CUBO"


def test_a_read_goes_on_if_nobody_can_say_the_version(web, both, monkeypatch):
    there = both[1]
    torchfits.stage(there)
    monkeypatch.setattr(remote_partial, "_compared", {})
    monkeypatch.setattr("torchfits._sources.base.sleep", lambda seconds: None)
    web.status = lambda path: 503 if web.asked(path) < 2 else None
    assert torchfits.read_num_hdus(there) == 4


def test_a_busy_server_is_asked_again_for_the_version(web, both, monkeypatch):
    """One 503 made ``stage(refresh=True)`` give up."""
    from torchfits import TransientFetchError
    from torchfits._sources import base

    there, waits = both[1], []
    torchfits.stage(there)
    monkeypatch.setattr("torchfits._sources.base.sleep", waits.append)
    before = web.asked("a.fits")
    tries = base.fetch_retries()
    web.status = lambda path: 503 if web.asked(path) - before < tries else None
    torchfits.stage(there, refresh=True)
    assert len(waits) == tries
    web.files["a.fits"] = web.files["a.fits"].replace(b"CUBE", b"CUBO")
    torchfits.stage(there, refresh=True)
    assert torchfits.read_header(there, 1)["EXTNAME"] == "CUBO"
    # Not for ever, and not after an answer that stays the same.
    waits.clear()
    web.status = lambda path: 503
    with pytest.raises(TransientFetchError):
        torchfits.stage(there, refresh=True)
    assert len(waits) == tries
    waits.clear()
    web.status = lambda path: 404
    with pytest.raises(OSError):
        torchfits.stage(there, refresh=True)
    assert not waits


def _at(web, monkeypatch, seconds):
    """Files whose only version is their time, so many seconds ago."""
    web.has_etag, web.has_times = False, True
    when = email.utils.formatdate(time.time() - seconds, usegmt=True)
    monkeypatch.setattr(web, "time_of", lambda path, etag: when)


def test_the_time_of_an_old_file_is_enough_to_read_parts(web, monkeypatch):
    """As at IRSA, whose server gives no ETag: a header brought all 67 MB of an image."""
    side = 1000
    data = image(1, side)
    web.files["a.fits"] = data
    _at(web, monkeypatch, 90)
    url = web.url("a.fits")
    range_cache.range_cache_stats(reset=True)
    assert torchfits.read_header(url, 0)["NAXIS1"] == side
    assert (torchfits.read_subset(url, 0, 500, 900, 510, 920) == 1).all()
    assert {status for _, status in web.sent} == {206}
    assert range_cache.range_cache_stats()["bytes_fetched"] < len(data) / 4
    # It stays so in another process, and a new version has another time.
    monkeypatch.setattr(range_cache, "_default", None)
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE_TTL", "0")
    asked = len(web.log)
    assert (torchfits.read_subset(url, 0, 500, 900, 510, 920) == 1).all()
    assert len(web.log) == asked + 1
    web.files["a.fits"] = image(2, side)
    _at(web, monkeypatch, 70)
    assert (torchfits.read_subset(url, 0, 500, 900, 510, 920) == 2).all()
    assert {status for _, status in web.sent} == {206}


@pytest.mark.parametrize("has_conditions", [False, True])
def test_a_file_that_changes_between_two_parts(web, monkeypatch, has_conditions):
    """Also on a server that does not know If-Range."""
    web.has_conditions = has_conditions
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE_TTL", "3600")
    web.files["a.fits"] = image(1, 1000)
    _at(web, monkeypatch, 5000)
    url = web.url("a.fits")
    assert (torchfits.read_subset(url, 0, 0, 500, 10, 510) == 1).all()
    web.files["a.fits"] = image(2, 1000)
    _at(web, monkeypatch, 90)
    assert (torchfits.read_subset(url, 0, 0, 900, 10, 910) == 2).all()
    assert (torchfits.read_subset(url, 0, 0, 500, 10, 510) == 2).all()


def test_the_time_of_a_new_file_is_not_enough_to_read_parts(web, monkeypatch):
    """It can change again within the same second, and with the same size."""
    web.files["a.fits"] = image(1, 1000)
    _at(web, monkeypatch, 20)
    url = web.url("a.fits")
    assert (torchfits.read_subset(url, 0, 0, 500, 10, 510) == 1).all()
    assert web.sent[-1] == ("a.fits", 200)


@pytest.mark.parametrize(("seconds", "statuses"), [(20, {200}), (90, {200, 206})])
def test_a_transfer_goes_on_only_if_its_version_is_sure(
    web, monkeypatch, seconds, statuses
):
    data = [image(value, 1000) for value in (1, 2)]
    web.files["a.fits"] = data[0]
    _at(web, monkeypatch, seconds)
    cuts = iter([2_000_000])

    def cut(path):
        at = next(cuts, None)
        if at is not None and seconds < 60:
            web.files["a.fits"] = data[1]  # for the next answer
        return at

    web.cut = cut
    [path] = torchfits.stage(web.url("a.fits"))
    assert torchfits.read(path).unique().tolist() == [2 if seconds < 60 else 1]
    assert {status for _, status in web.sent} == statuses


@pytest.mark.parametrize("compress", [None, "RICE_1"])
def test_many_cutouts_of_one_call_come_at_the_same_time(
    web, tmp_path, monkeypatch, compress
):
    """One after the other, each took the time of one request or two."""
    path = tmp_path / "a.fits"
    pixels = torch.randint(0, 30_000, (1500, 1000), dtype=torch.int16)
    torchfits.write(str(path), pixels, compress=compress)
    web.files["a.fits"] = path.read_bytes()
    url, hdu = web.url("a.fits"), int(compress is not None)
    corners = torch.stack([torch.arange(12) * 80, torch.arange(12) * 120], 1)
    right = torchfits.read_cutouts(str(path), hdu, corners, 8)
    web.wait = lambda path: 0.1
    assert torch.equal(torchfits.read_cutouts(url, hdu, corners, 8), right)
    assert web.most_at_once >= 6
    assert {status for _, status in web.sent} == {206}


def test_more_parts_than_one_round_has(web, tmp_path):
    """The bytes between them do not come, however many there are."""
    path = tmp_path / "a.fits"
    pixels = torch.arange(900 * 40_000, dtype=torch.int32).reshape(900, 40_000)
    torchfits.write(str(path), pixels)
    web.files["a.fits"] = path.read_bytes()
    corners = torch.stack([torch.arange(300) * 130, torch.arange(300) * 3], 1)
    range_cache.range_cache_stats(reset=True)
    found = torchfits.read_cutouts(web.url("a.fits"), 0, corners, 1)
    assert torch.equal(found.flatten(), torch.arange(300, dtype=torch.int32) * 120_130)
    assert len(web.log) > 256
    assert range_cache.range_cache_stats()["bytes_fetched"] < 1_000_000
