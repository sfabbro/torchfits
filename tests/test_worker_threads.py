"""DataLoader workers share the CPUs: torchfits' native threads per worker.

PyTorch runs each DataLoader worker with one intra-op thread. torchfits caps
the native pool in a worker at its share of the CPUs the process may use, on
the first read the worker makes through torchfits' datasets or any public read
function, and leaves an explicit ``TORCHFITS_NUM_THREADS`` and the main
process alone.
"""

from __future__ import annotations

import multiprocessing as mp

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

import torchfits
from torchfits import _native
from torchfits.data import FitsImageDataset, FitsImageIterableDataset

POOL_THREADS = _native.threads()


@pytest.fixture()
def files(tmp_path):
    paths = []
    for i in range(4):
        p = tmp_path / f"f{i}.fits"
        torchfits.write(str(p), torch.full((8, 8), float(i)))
        paths.append(str(p))
    return paths


def _limit_of_this_process(_batch):
    return _native.threads()


def _worker_limits(ds, workers):
    loader = DataLoader(
        ds,
        batch_size=1,
        num_workers=workers,
        collate_fn=_limit_of_this_process,
        multiprocessing_context=mp.get_context("fork"),
    )
    return set(loader)


@pytest.mark.parametrize("dataset", [FitsImageDataset, FitsImageIterableDataset])
def test_a_worker_decodes_on_its_share_of_the_cpus(files, monkeypatch, dataset):
    monkeypatch.delenv("TORCHFITS_NUM_THREADS", raising=False)
    before = _native.threads()
    kwargs = {"return_label": False} if dataset is FitsImageDataset else {}
    ds = dataset(files, hdu=0, **kwargs)
    assert _worker_limits(ds, 2) == {max(1, _native.processors() // 2)}
    # The main process keeps its own setting.
    assert _native.threads() == before
    list(DataLoader(ds, batch_size=1, num_workers=0))
    assert _native.threads() == before


def test_an_explicit_thread_count_is_left_alone(files, monkeypatch):
    monkeypatch.setenv("TORCHFITS_NUM_THREADS", "3")
    ds = FitsImageDataset(files, hdu=0, return_label=False)
    assert _worker_limits(ds, 2) == {_native.threads()}


class _PlainDataset(torch.utils.data.Dataset):
    """A user's dataset: a torchfits read in ``__getitem__``, no torchfits
    dataset class around it."""

    def __init__(self, paths, read):
        self.paths = paths
        self.read = read

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.read(self.paths[i])


def _table_file(tmp_path):
    path = tmp_path / "t.fits"
    torchfits.table.write(str(path), {"A": np.arange(16, dtype=np.int64)})
    return [str(path)] * 4


@pytest.mark.parametrize(
    ("kind", "read"),
    [
        ("image", torchfits.read),
        ("image", torchfits.read_tensor),
        ("image", lambda p: torchfits.read_hdus(p, [0])[0]),
        ("image", lambda p: torchfits.read_subset(p, 0, 0, 0, 4, 4)),
        ("image", lambda p: torchfits.open_subset_reader(p, 0)(0, 0, 4, 4)),
        ("image", lambda p: torchfits.open(p)[0].data),
        ("table", lambda p: torchfits.table.read(p, hdu=1)),
        ("table", lambda p: torchfits.table.read_torch(p, hdu=1)),
    ],
    ids=[
        "read",
        "read_tensor",
        "read_hdus",
        "read_subset",
        "open_subset_reader",
        "open",
        "table.read",
        "table.read_torch",
    ],
)
def test_a_plain_dataset_reads_on_its_share_of_the_cpus(
    files, tmp_path, monkeypatch, kind, read
):
    """Eight workers in an 8-CPU session, each calling ``torchfits.read()``
    from such a dataset, ran eight 8-thread pools and read RICE frames at
    0.58x of fitsio's rate."""
    monkeypatch.delenv("TORCHFITS_NUM_THREADS", raising=False)
    before = _native.threads()
    ds = _PlainDataset(_table_file(tmp_path) if kind == "table" else files, read)
    assert _worker_limits(ds, 2) == {max(1, _native.processors() // 2)}
    assert _native.threads() == before


@pytest.fixture()
def restore_cap(monkeypatch):
    """set_num_threads changes this process: put the cap and flag back."""
    from torchfits import _worker_threads

    before = _native.threads()
    monkeypatch.setattr(_worker_threads, "_EXPLICIT", False)
    try:
        yield
    finally:
        _native.set_thread_limit(before)


def test_set_num_threads_caps_this_process(restore_cap):
    torchfits.set_num_threads(1)
    assert torchfits.get_num_threads() == 1
    torchfits.set_num_threads(10_000)
    # The cap never raises the pool above its size.
    assert torchfits.get_num_threads() == POOL_THREADS


@pytest.mark.parametrize("bad", [0, -2, 1.5, True, "2", None])
def test_set_num_threads_rejects_anything_but_a_positive_int(restore_cap, bad):
    before = _native.threads()
    with pytest.raises(ValueError, match="integer >= 1"):
        torchfits.set_num_threads(bad)
    assert _native.threads() == before


def test_get_num_threads_without_a_cap_is_the_pool_size(restore_cap):
    _native.set_thread_limit(0)
    assert torchfits.get_num_threads() == POOL_THREADS


def test_set_num_threads_wins_over_the_worker_share(files, monkeypatch, restore_cap):
    """A loader that chose its threads (here in the parent, inherited by the
    forked workers) keeps them: the automatic share stays out of its way.
    TORCHFITS_NUM_THREADS cannot do this once the parent has read, since it
    is read once per process."""
    monkeypatch.delenv("TORCHFITS_NUM_THREADS", raising=False)
    torchfits.set_num_threads(3)
    ds = _PlainDataset(files, torchfits.read)
    assert _worker_limits(ds, 2) == {min(3, POOL_THREADS)}
