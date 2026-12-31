"""Datasets of files on servers: which files a loader fetches, and when."""

from __future__ import annotations

import os
import random
import tempfile
from collections import Counter
from pathlib import Path

import pytest
import torch
from torch.utils.data import DistributedSampler, Subset

import torchfits
from _web import Web, image
from torchfits import table
from torchfits.data import (
    Band,
    FitsCubeDataset,
    FitsCubeIterableDataset,
    FitsImageDataset,
    FitsImageIterableDataset,
    FitsMultiBandDataset,
    FitsSpectrumDataset,
    FitsSpectrumIterableDataset,
    FitsTableDataset,
    FitsTableIterableDataset,
    make_loader,
    remote,
)
from torchfits.data import datasets, multiband
from torchfits.data._order import Order


def _ahead(items: list[int], count: int, most: int) -> list[list[int]]:
    order = Order()
    return [list(order.after(item, count, most)) for item in items]


def test_what_comes_after_neighbours():
    assert _ahead([0, 1, 2, 3], 100, 6) == [[], [2, 3, 4, 5], [6, 7, 8], [9]]
    assert _ahead([0, 1, 2, 3], 6, 50) == [[], [2, 3, 4, 5], [], []]
    assert _ahead([97, 98, 99], 100, 6) == [[], [99], []]
    # The last items first, and one item twice.
    assert _ahead([6, 5, 4, 3], 100, 6) == [[], [], [], [2, 1, 0]]
    assert _ahead([7, 8, 8, 9], 100, 3) == [[], [9, 10, 11], [], [12]]
    assert _ahead([-3, -2], 10, 8) == [[], [9]]


def test_what_comes_after_the_items_of_one_shard():
    items = [3, 7, 11, 15, 19]
    assert _ahead(items, 100, 4) == [[], [], [], [19, 23, 27, 31], [35]]
    assert _ahead(items, 21, 9) == [[], [], [], [19], []]


def test_nothing_is_known_after_items_in_any_order():
    items = random.Random(1).sample(range(10_000), 500)
    assert not any(_ahead(items, 10_000, 64))
    # After a jump, an order that was known is not known any more.
    assert _ahead([0, 1, 50, 9, 10], 100, 2) == [[], [2, 3], [], [], [11, 12]]


@pytest.fixture
def urls(web):
    web.files = {f"{number}.fits": image(number) for number in range(60)}
    return [web.url(f"{number}.fits") for number in range(60)]


def _files_of(web: Web) -> set[int]:
    return {int(path.removesuffix(".fits")) for path, _status, _first in web.log}


def _wait_for_transfers() -> None:
    for thread in list(remote._prefetch_threads.values()):
        thread.join(20)


def _values(batches: object) -> list[int]:
    """The number in each item of these batches, which can be lists of items, too."""
    found = []
    for batch in batches:  # type: ignore[attr-defined]
        for item in batch["flux"] if isinstance(batch, dict) else batch:
            flux = item["flux"] if isinstance(item, dict) else item
            found.append(int(flux.reshape(-1)[0]))
    return found


def test_one_item_costs_one_file(web, urls):
    dataset = FitsImageDataset(urls, return_label=False)
    for number in (5, 30, 12):
        assert int(dataset[number][0, 0, 0]) == number
    _wait_for_transfers()
    assert _files_of(web) == {5, 30, 12}


NEEDS_FORK = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")


@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
@pytest.mark.parametrize(
    "start", [None, pytest.param("fork", marks=NEEDS_FORK), "spawn"]
)
def test_a_loader_fetches_what_its_sampler_picks(web, urls, start, monkeypatch):
    monkeypatch.setenv("TORCHFITS_ALLOW_PRIVATE_HOSTS", "1")  # in fresh workers
    workers = {"num_workers": 2 if start else 0, "multiprocessing_context": start}
    torch.manual_seed(1)
    dataset = FitsImageDataset(urls, return_label=False)
    chosen = random.Random(2).sample(range(60), 13)
    loader = make_loader(Subset(dataset, chosen), batch_size=4, **workers)
    assert sorted(_values(loader)) == sorted(chosen)
    _wait_for_transfers()
    assert _files_of(web) == set(chosen)

    web.log.clear()
    shard = DistributedSampler(dataset, num_replicas=4, rank=1, shuffle=False)
    loader = make_loader(dataset, batch_size=5, shuffle=False, sampler=shard, **workers)
    assert _values(loader) == list(range(1, 60, 4))
    _wait_for_transfers()
    assert _files_of(web) == set(range(1, 60, 4)) - set(chosen)


def test_the_files_of_a_batch_come_at_the_same_time(web, urls):
    web.wait = lambda path: 0.05
    chosen = [7, 41, 3, 22, 58, 16, 30, 49]
    dataset = FitsImageDataset(urls, return_label=False)
    batch = dataset.__getitems__(chosen)
    assert [int(item[0, 0, 0]) for item in batch] == chosen
    assert web.most_at_once >= 6
    assert _files_of(web) == set(chosen)


KINDS = {
    "images": lambda urls: FitsImageDataset(urls, return_label=False),
    "cubes": lambda urls: FitsCubeDataset(urls, slice_index=1, return_label=False),
    "bands": lambda urls: FitsMultiBandDataset(
        [{"r": url, "unused": url.replace(".fits", ".other")} for url in urls],
        [Band("r", sci=0, file="r")],
        transform=lambda item: item["flux"],
        return_label=False,
    ),
    "spectra": lambda urls: FitsSpectrumDataset(urls),
    "blocks": lambda urls: FitsImageDataset(
        urls, return_label=False, cache_layout="blocks"
    ),
    "streamed images": lambda urls: FitsImageIterableDataset(urls),
    "streamed cubes": lambda urls: FitsCubeIterableDataset(urls, slice_index=1),
    "streamed spectra": lambda urls: FitsSpectrumIterableDataset(urls),
}


def _files_for(kind: str) -> dict[str, bytes]:
    """Sixty files with their numbers as values."""
    shape = {"cubes": (3, 9, 9), "spectra": (99,)}.get(kind.split()[-1], (9, 9))
    files = {}
    with tempfile.TemporaryDirectory() as folder:
        for number in range(60):
            torchfits.write(f"{folder}/a.fits", torch.full(shape, float(number)))
            files[f"{number}.fits"] = Path(folder, "a.fits").read_bytes()
            Path(folder, "a.fits").unlink()
    return files


@pytest.mark.parametrize("kind", [kind for kind in KINDS if "streamed" not in kind])
def test_the_files_of_every_kind_of_batch(web, kind):
    web.files = _files_for(kind)
    web.wait = lambda path: 0.05
    chosen = [7, 41, 3, 22, 58, 16]
    dataset = KINDS[kind]([web.url(f"{number}.fits") for number in range(60)])
    batch = dataset.__getitems__(chosen)
    assert _values([batch]) == chosen
    assert web.most_at_once >= 5
    assert _files_of(web) == set(chosen)
    # Everything is here now, whatever form it is kept in.
    web.log.clear()
    batch = dataset.__getitems__(chosen)
    assert _values([batch]) == chosen
    assert not web.log


@pytest.mark.parametrize("together", [True, False])
@pytest.mark.parametrize("kind", KINDS)
def test_a_cache_that_is_too_small_for_a_batch(web, monkeypatch, kind, together):
    """Another program can clean the cache at any time, too."""
    web.files = _files_for(kind)
    size = len(web.files["0.fits"])
    monkeypatch.setenv("TORCHFITS_CACHE_MAX_BYTES", str(5 * size))
    dataset = KINDS[kind]([web.url(f"{number}.fits") for number in range(60)])
    if "streamed" in kind:
        loader = make_loader(dataset, batch_size=12 if together else 1)
    else:
        loader = make_loader(dataset, batch_size=12 if together else 1, shuffle=False)
    for _epoch in range(2):
        assert sorted(_values(loader)) == list(range(60))


def test_a_loader_in_order_fetches_the_next_files_ahead(web, urls):
    dataset = FitsImageDataset(urls, return_label=False)
    batches = iter(make_loader(dataset, batch_size=8, shuffle=False))
    assert _values([next(batches)]) == list(range(8))
    _wait_for_transfers()
    assert {8, 9, 10, 11, 12} <= _files_of(web)
    assert _values(batches) == list(range(8, 60))
    assert all(web.asked(f"{number}.fits") == 1 for number in range(60))


@pytest.mark.parametrize("together", [True, False])
@pytest.mark.parametrize("damage", ["gone", "cut short"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_file_that_vanishes_before_it_is_read(
    web, monkeypatch, kind, together, damage
):
    """As when another program, whose budget is used up, cleans the same cache."""
    web.files = _files_for(kind)
    find, seen = datasets._local_read_path, Counter()
    # Most kinds read a batch at once and then, if that fails, one file after the other.
    times = 1 if kind in ("bands", "blocks") else 2

    def find_and_damage(url: str, **options: object) -> str:
        path = find(url, **options)
        number = int(url.split("/")[-1].removesuffix(".fits"))
        if seen[url] < times and number % 7 == 3:
            seen[url] += 1
            if damage == "gone":
                Path(path).unlink(missing_ok=True)
            else:
                os.truncate(path, 2880)
        return path

    monkeypatch.setattr(datasets, "_local_read_path", find_and_damage)
    monkeypatch.setattr(multiband, "_local_read_path", find_and_damage)
    dataset = KINDS[kind]([web.url(f"{number}.fits") for number in range(30)])
    options = {} if "streamed" in kind else {"shuffle": False}
    loader = make_loader(dataset, batch_size=6 if together else 1, **options)
    assert _values(loader) == list(range(30))
    # What a file is decoded from can be here without a search for it. A transfer in the
    # background can also bring a file back before somebody misses it.
    damaged = {web.url(f"{number}.fits") for number in range(3, 30, 7)}
    assert kind == "blocks" or set(seen) == damaged


@pytest.mark.parametrize(
    "make",
    [
        lambda url: FitsTableDataset(url, lazy=True, return_label=False),
        lambda url: FitsTableIterableDataset(url, batch_size=50),
    ],
    ids=["rows", "stream"],
)
def test_a_table_that_vanishes_between_two_epochs(web, tmp_path, make):
    table.write(str(tmp_path / "t.fits"), {"A": torch.arange(200)})
    web.files["t.fits"] = (tmp_path / "t.fits").read_bytes()
    dataset = make(web.url("t.fits"))
    options = {"shuffle": False} if isinstance(dataset, FitsTableDataset) else {}
    for _epoch in range(3):
        batches = list(make_loader(dataset, batch_size=20, **options))
        assert torch.cat([batch["A"] for batch in batches]).tolist() == [*range(200)]
        for path in (tmp_path / "cache" / "remote").iterdir():
            path.unlink()
