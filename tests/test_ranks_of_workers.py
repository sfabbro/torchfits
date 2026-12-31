"""Each process of a distributed run gets its own part of an iterable dataset, whoever
has started it, and whichever way its workers start."""

import json
import multiprocessing
import os
import pickle
import sys
from functools import partial

import pytest
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

import torchfits
from torchfits.data import (
    FitsCubeIterableDataset,
    FitsImageIterableDataset,
    FitsSpectrumIterableDataset,
    FitsStagedCutoutIterableDataset,
    FitsTableIterableDataset,
    FitsTensorIterableDataset,
    ShapeBucketBatchSampler,
    make_loader,
)

VARIABLES = {name for pair in torchfits.data.datasets._RANK_VARIABLES for name in pair}
VARIABLES |= {"SLURM_NTASKS", "SLURM_NPROCS"}


@pytest.fixture(autouse=True)
def alone(monkeypatch):
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def files(tmp_path):
    names = [str(tmp_path / f"{n}.fits") for n in range(12)]
    for n, name in enumerate(names):
        torchfits.write(name, torch.full((2, 2), float(n)))
    return names


def started(workers):
    """So many workers for a loader. How they start makes no difference to most of these
    tests, and with `spawn`, as on macOS, they took forty minutes."""
    how = "fork" if workers and hasattr(os, "fork") else None
    return {"num_workers": workers, "multiprocessing_context": how}


def numbers(loader):
    return [int(x) for batch in loader for x in batch.reshape(len(batch), -1)[:, 0]]


def in_a_group(rank, files, folder):
    """A rank of PyTorch's own `mp.spawn`, with nothing in the environment."""
    if sys.platform == "darwin":  # Gloo looks for the address of this computer's name
        os.environ["GLOO_SOCKET_IFNAME"] = "lo0"
    dist.init_process_group(
        "gloo", init_method=f"file://{folder}/meet", rank=rank, world_size=2
    )
    # A task of Slurm that starts one process for each GPU.
    os.environ.update(SLURM_PROCID="0", SLURM_NTASKS="1", SLURM_STEP_NUM_TASKS="1")
    images = FitsImageIterableDataset(files)
    rows = FitsTableIterableDataset(f"{folder}/table.fits", as_batches=True)
    found = {"none": numbers(DataLoader(images, batch_size=2))}
    for how in multiprocessing.get_all_start_methods():
        found[how] = numbers(
            DataLoader(images, 2, num_workers=2, multiprocessing_context=how)
        )
        loader = DataLoader(rows, None, num_workers=2, multiprocessing_context=how)
        found[f"{how}, rows"] = [int(n) for chunk in loader for n in chunk["A"]]
    # Not for a worker, so whoever reads it later belongs to another group, or to none.
    later = pickle.loads(pickle.dumps(images))
    dist.destroy_process_group()
    found["another time"] = numbers(DataLoader(later, 2))
    with open(f"{folder}/{rank}.json", "w") as file:
        json.dump(found, file)


def test_workers_know_the_process_group(files, tmp_path):
    """Those of `spawn` and `forkserver` did not, so each rank read all samples."""
    torchfits.table.write(str(tmp_path / "table.fits"), {"A": torch.arange(32)})
    torch.multiprocessing.spawn(in_a_group, (files, str(tmp_path)), nprocs=2)
    found = [json.loads((tmp_path / f"{rank}.json").read_text()) for rank in (0, 1)]
    assert found[0].keys() == found[1].keys()
    for rank, of_rank in enumerate(found):
        assert of_rank.pop("another time") == list(range(12))
        for how, seen in of_rank.items():
            if "rows" in how:
                want = list(range(16 * rank, 16 * rank + 16))
            else:
                want = list(range(rank, 12, 2))
            assert sorted(seen) == want, how


@pytest.fixture(
    params=[
        FitsTensorIterableDataset,
        FitsImageIterableDataset,
        FitsCubeIterableDataset,
        FitsSpectrumIterableDataset,
        FitsStagedCutoutIterableDataset,
    ]
)
def kind(request, tmp_path):
    """A kind of dataset, and eleven files for it, with the number of the file in each
    pixel. Three ranks with two workers each cannot divide them evenly."""
    shape = {"FitsCubeIterableDataset": (2, 6, 6), "FitsSpectrumIterableDataset": (9,)}
    paths = [str(tmp_path / f"of-{n}.fits") for n in range(11)]
    for n, path in enumerate(paths):
        numbers = torch.full(shape.get(request.param.__name__, (6, 6)), float(n))
        torchfits.write(path, numbers)
    if request.param is FitsStagedCutoutIterableDataset:
        return partial(request.param, paths, 2, 4, staging_dir=tmp_path / "staged")
    return partial(request.param, paths)


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("shuffled", [False, True])
def test_the_parts_of_all_ranks_are_the_whole(kind, workers, shuffled):
    options = {"seed": 3}
    if shuffled:
        options |= {"shuffle_buffer_size": 4}
        name = "shuffle_files" if "staging_dir" in kind.keywords else "shuffle"
        options |= {name: True}
    each = 2 if "staging_dir" in kind.keywords else 1
    found = []
    for rank in range(3):
        data = kind(rank=rank, world_size=3, **options)
        for item in DataLoader(data, batch_size=None, **started(workers)):
            while not isinstance(item, torch.Tensor):
                item = item["flux"] if isinstance(item, dict) else item[0]
            assert len(item.unique()) == 1
            found.append(int(item.flatten()[0]))
    assert sorted(found) == sorted([*range(11)] * each)


@pytest.mark.parametrize(
    "variables, part",
    [
        ({}, (0, 1)),
        ({"RANK": "1", "WORLD_SIZE": "4"}, (1, 4)),
        ({"OMPI_COMM_WORLD_RANK": "2", "OMPI_COMM_WORLD_SIZE": "4"}, (2, 4)),
        ({"PMI_RANK": "3", "PMI_SIZE": "4"}, (3, 4)),
        # With srun.
        (
            {"SLURM_PROCID": "2", "SLURM_NTASKS": "3", "SLURM_STEP_NUM_TASKS": "3"},
            (2, 3),
        ),
        # The script of a job for four tasks. It read a quarter of the samples.
        ({"SLURM_PROCID": "0", "SLURM_NTASKS": "4"}, (0, 1)),
        # mpirun in a job on two computers, where Slurm knows one process on each.
        (
            {
                "OMPI_COMM_WORLD_RANK": "5",
                "OMPI_COMM_WORLD_SIZE": "8",
                "SLURM_PROCID": "1",
                "SLURM_STEP_NUM_TASKS": "2",
            },
            (5, 8),
        ),
        ({"LOCAL_RANK": "1", "WORLD_SIZE": "2"}, (1, 2)),
        ({"RANK": "", "WORLD_SIZE": "2"}, (0, 1)),
    ],
)
def test_who_says_the_rank(files, monkeypatch, variables, part):
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    rank, world_size = part
    images = FitsImageIterableDataset(files)
    assert numbers(DataLoader(images, 2)) == list(range(rank, 12, world_size))
    images = FitsImageIterableDataset(files, rank=1, world_size=3)
    assert numbers(DataLoader(images, 2)) == list(range(1, 12, 3))


def test_a_rank_without_its_world(files):
    with pytest.raises(ValueError, match="0 <= rank < world_size"):
        list(FitsImageIterableDataset(files, rank=1))


def datasets_of(files, **options):
    images = FitsImageIterableDataset(files, shuffle=True, **options)
    buffered = FitsImageIterableDataset(files, shuffle_buffer_size=5, **options)
    windows = FitsStagedCutoutIterableDataset(
        [files[0]] * 6, cutouts_per_file=2, cutout_size=2, **options
    )
    return {"images": images, "buffered": buffered, "windows": windows}


@pytest.fixture
def mosaic(tmp_path):
    path = str(tmp_path / "mosaic.fits")
    torchfits.write(path, torch.arange(250000, dtype=torch.int32).view(500, 500))
    return path


@pytest.mark.parametrize("name", ["images", "buffered", "windows"])
@pytest.mark.parametrize("workers", [0, 2])
def test_a_seed_repeats_a_run(files, mosaic, name, workers):
    """Another run has another `torch.initial_seed()`, unless somebody sets it."""

    def run(seed, state, **options):
        torch.manual_seed(state)
        paths = [mosaic] if name == "windows" else files
        loader = make_loader(
            datasets_of(paths, seed=seed, **options)[name], 2, **started(workers)
        )
        return [numbers(loader) for _ in range(3)]

    first = run(5, 1)
    assert run(5, 2) == first
    assert len(set(map(tuple, first))) == 3
    assert run(6, 1) != first
    # Without a seed, the one of PyTorch counts.
    assert run(None, 1) == run(None, 1) != run(None, 2)
    parts = [run(5, 1, rank=rank, world_size=2) for rank in (0, 1)]
    if name == "windows":
        together = sum(parts[0] + parts[1], [])
        assert len(set(together)) > len(together) - 5
    else:
        assert all(sorted(a + b) == list(range(12)) for a, b in zip(*parts))


@pytest.mark.parametrize("name", ["images", "buffered", "windows"])
@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("seed", [None, 3])
def test_a_job_goes_on_at_an_epoch(files, mosaic, name, workers, seed):
    paths = [mosaic] if name == "windows" else files

    def run(epochs, **options):
        data = datasets_of(paths, seed=seed)[name]
        loader = make_loader(data, 2, **(started(workers) | options))
        found = []
        for epoch in epochs:
            data.set_epoch(epoch)
            found.append(numbers(loader))
        return found

    whole = run(range(5))
    assert len(set(map(tuple, whole))) == 5
    assert run(range(3, 5)) == whole[3:]
    if workers:
        assert run(range(2, 5), persistent_workers=True) == whole[2:]
        assert run(range(2, 4), multiprocessing_context="spawn") == whole[2:4]


@pytest.mark.parametrize("seed", [None, 3])
def test_the_rows_of_a_table_repeat(tmp_path, seed):
    path = str(tmp_path / "table.fits")
    torchfits.table.write(path, {"A": torch.arange(500)})

    def run(epochs, state, workers):
        torch.manual_seed(state)
        data = FitsTableIterableDataset(path, shuffle_buffer_size=50, seed=seed)
        found = []
        for epoch in epochs:
            data.set_epoch(epoch)
            loader = make_loader(data, 25, **started(workers))
            found.append([int(n) for batch in loader for n in batch["A"]])
        return found

    for workers in (0, 2):
        whole = run(range(3), 1, workers)
        assert [sorted(epoch) for epoch in whole] == [list(range(500))] * 3
        assert run([2], 2, workers) == whole[2:]
        assert whole[0] != whole[1] != whole[2]


@pytest.mark.parametrize("drop_last", [False, True])
@pytest.mark.parametrize("world_size", [1, 2, 3, 7])
def test_batches_of_one_shape_for_each_rank(drop_last, world_size):
    keys = [n % 3 for n in range(50)]
    options = {"drop_last": drop_last, "seed": 4}
    whole = ShapeBucketBatchSampler(keys, 4, **options)
    ranks = [
        ShapeBucketBatchSampler(keys, 4, rank=rank, world_size=world_size, **options)
        for rank in range(world_size)
    ]
    for _ in range(2):
        batches = list(whole)
        assert len(batches) == len(whole)
        parts = [list(rank) for rank in ranks]
        assert {len(part) for part in parts} == {len(rank) for rank in ranks}
        assert len({len(part) for part in parts}) == 1
        together = [batch for step in zip(*parts) for batch in step]
        if drop_last:
            assert together == batches[: len(together)]
            assert len(batches) - len(together) < world_size
        else:
            assert together[: len(batches)] == batches
            assert together[len(batches) :] == batches[: len(together) - len(batches)]
    for wrong in (-1, world_size):
        with pytest.raises(ValueError, match="0 <= rank < world_size"):
            ShapeBucketBatchSampler(keys, 4, rank=wrong, world_size=world_size)


def test_more_ranks_than_batches():
    parts = [
        list(ShapeBucketBatchSampler([0] * 4, 2, rank=rank, world_size=5))
        for rank in range(5)
    ]
    assert [len(part) for part in parts] == [1] * 5
    assert {tuple(batch) for (batch,) in parts} == {tuple(b) for (b,) in parts[:2]}
    nothing = ShapeBucketBatchSampler([0], 2, drop_last=True, rank=1, world_size=2)
    assert list(nothing) == [] and len(nothing) == 0


FRESH = [how for how in multiprocessing.get_all_start_methods() if how != "fork"]


@pytest.fixture
def in_group(monkeypatch):
    """Rank 1 of 2. A worker of `spawn` or `forkserver` knows nothing of that, just as it
    has no process group."""
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    # A task of Slurm that starts one process for each GPU.
    for name in ("SLURM_NTASKS", "SLURM_STEP_NUM_TASKS"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("SLURM_PROCID", "0")


@pytest.mark.parametrize("how", FRESH)
def test_a_fresh_worker_knows_the_process_group(files, in_group, how):
    """It did not, so each rank read all samples."""
    images = FitsImageIterableDataset(files)
    assert numbers(DataLoader(images, 2)) == list(range(1, 12, 2))
    loader = DataLoader(images, 2, num_workers=2, multiprocessing_context=how)
    assert sorted(numbers(loader)) == list(range(1, 12, 2))


def test_a_fresh_worker_reads_the_rows_of_its_rank(tmp_path, in_group):
    path = str(tmp_path / "table.fits")
    torchfits.table.write(path, {"A": torch.arange(32)})
    rows = FitsTableIterableDataset(path, as_batches=True)
    loader = DataLoader(rows, None, num_workers=1, multiprocessing_context="spawn")
    assert [int(n) for chunk in loader for n in chunk["A"]] == list(range(16, 32))


def test_a_copy_for_later_has_no_rank(files, in_group, monkeypatch):
    """Whoever reads it later belongs to another group, or to none."""
    later = pickle.loads(pickle.dumps(FitsImageIterableDataset(files)))
    monkeypatch.undo()
    assert numbers(DataLoader(later, 2)) == list(range(12))
