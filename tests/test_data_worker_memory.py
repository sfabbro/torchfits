"""Batches of ``DataLoader`` workers in memory that comes back to them.

A batch that nobody sees before it leaves its worker goes to the main process in
memory of our own, which the worker fills again as soon as the main process has
dropped the batch (``torchfits.data._packed``). The numbers must be those that come
without workers, and must stay as they are for as long as somebody has them.
"""

from __future__ import annotations

import functools
import os
import random
import signal
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset

import torchfits
from torchfits import HDUList, TensorHDU
from torchfits.data import (
    FitsImageDataset,
    FitsImageIterableDataset,
    FitsTableDataset,
    FitsTensorDataset,
    FitsTensorIterableDataset,
    fits_collate_fn,
    make_loader,
)

COUNT = 48
linux = pytest.mark.skipif(sys.platform != "linux", reason="only Linux has it")


@pytest.fixture(scope="module")
def files(tmp_path_factory: pytest.TempPathFactory) -> list[str]:
    """Images whose batches are large, a mask, and images of different sizes."""
    folder = tmp_path_factory.mktemp("files")
    draw = torch.Generator().manual_seed(2)
    paths = []
    for i in range(COUNT):
        hdus = [
            TensorHDU(torch.randn(130, 170, generator=draw)),
            TensorHDU(torch.randint(0, 2, (130, 170), generator=draw).to(torch.uint8)),
            TensorHDU(torch.randn(5, 6, generator=draw)),
            TensorHDU(torch.randn(100 + i, 180 - i, generator=draw)),
        ]
        paths.append(str(folder / f"{i}.fits"))
        torchfits.write(paths[-1], HDUList(hdus))
    return paths


def _same(a: Any, b: Any) -> None:
    assert type(a) is type(b)
    if isinstance(a, torch.Tensor):
        assert (a.dtype, a.shape) == (b.dtype, b.shape)
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert list(a) == list(b)
        for key in a:
            _same(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            _same(x, y)
    else:
        assert a == b


def _copy(a: Any) -> Any:
    if isinstance(a, torch.Tensor):
        return a.clone()
    if isinstance(a, dict):
        return {key: _copy(value) for key, value in a.items()}
    return type(a)(_copy(value) for value in a)


def _tensors(a: Any) -> list[torch.Tensor]:
    if isinstance(a, torch.Tensor):
        return [a]
    values = a.values() if isinstance(a, dict) else a
    return [tensor for value in values for tensor in _tensors(value)]


def _blocks() -> list[range]:
    """Where the memory of workers is in this process."""
    with open("/proc/self/maps") as maps:
        places = [line.split()[0].split("-") for line in maps if "memfd:bolide" in line]
    return [range(int(first, 16), int(end, 16)) for first, end in places]


def _is_there(batch: Any) -> bool:
    blocks = _blocks()
    return all(
        any(tensor.data_ptr() in block for block in blocks)
        for tensor in _tensors(batch)
        if tensor.numel()
    )


def _twice(x: torch.Tensor) -> torch.Tensor:
    return x * 2


def _cases(files: list[str]) -> dict[str, tuple[Any, Any]]:
    """Datasets, and what collates their items."""
    alone = {"return_label": False}
    pads = functools.partial(fits_collate_fn, pad=True, pad_value=-1.0)
    labels = list(range(COUNT))
    return {
        "images": (FitsImageDataset(files, hdu=0, **alone), fits_collate_fn),
        "labels": (FitsImageDataset(files, hdu=0, labels=labels), fits_collate_fn),
        "small": (FitsImageDataset(files, hdu=2, labels=labels), fits_collate_fn),
        "planes": (FitsTensorDataset(files, hdu=[0, 0], **alone), fits_collate_fn),
        "mask": (
            FitsTensorDataset(files, hdu=0, ivar_hdu=0, mask_hdu=1, **alone),
            fits_collate_fn,
        ),
        "transform": (
            FitsImageDataset(files, hdu=0, transform=_twice, labels=labels),
            fits_collate_fn,
        ),
        "padded": (FitsImageDataset(files, hdu=3, **alone), pads),
        "padded with a transform": (
            FitsImageDataset(files, hdu=3, transform=_twice, labels=labels),
            pads,
        ),
    }


@linux
@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("size", [2, 5])
def test_batches_are_those_that_come_without_workers(
    files: list[str], workers: int, size: int
) -> None:
    draw = random.Random(workers)
    for name, (dataset, collates) in _cases(files).items():
        options: dict[str, Any] = {"batch_size": size, "collate_fn": collates}
        want = [_copy(batch) for batch in DataLoader(dataset, **options)]
        loader = DataLoader(
            dataset, num_workers=workers, persistent_workers=True, **options
        )
        came_back = 0
        for epoch in range(3):
            kept: list[tuple[int, Any]] = []
            for i, batch in enumerate(loader):
                came_back += _is_there(batch)
                kept.append((i, batch))
                while len(kept) > 6 or (kept and draw.random() < 0.5):
                    number, other = kept.pop(draw.randrange(len(kept)))
                    _same(other, want[number])
                    # It is ours, so whoever changes it changes nothing else.
                    for tensor in _tensors(other):
                        tensor.fill_(1)
            assert i == len(want) - 1
            for number, other in kept:
                _same(other, want[number])
        # Only the first ones of each worker go as PyTorch sends them.
        assert came_back > 2 * len(want), name


@linux
@pytest.mark.parametrize("context", ["spawn", "forkserver"])
def test_workers_that_are_no_copies_of_the_main_process(
    files: list[str], context: str
) -> None:
    dataset = FitsImageDataset(files, hdu=0, return_label=False)
    options: dict[str, Any] = {"batch_size": 3, "collate_fn": fits_collate_fn}
    want = list(DataLoader(dataset, **options))
    loader = DataLoader(
        dataset, num_workers=2, multiprocessing_context=context, **options
    )
    got = list(loader)
    _same(got, want)
    assert any(_is_there(batch) for batch in got)


@linux
def test_streams(files: list[str]) -> None:
    options: dict[str, Any] = {"batch_size": 4, "collate_fn": fits_collate_fn}
    for stream in (
        FitsImageIterableDataset(files, hdu=0),
        FitsTensorIterableDataset(files, hdu=0, ivar_hdu=0, mask_hdu=1),
    ):
        want = list(DataLoader(stream, num_workers=0, **options))
        got = list(DataLoader(stream, num_workers=1, **options))
        _same(got, want)
        assert sum(map(_is_there, got)) >= len(got) - 4
    # Each worker has another order, and all files come once.
    stream = FitsImageIterableDataset(files, hdu=0, shuffle_buffer_size=9)
    got = list(DataLoader(stream, num_workers=2, **options))
    assert any(map(_is_there, got))
    images = FitsImageDataset(files, hdu=0, return_label=False)
    want = sorted((image.tolist() for image in images), key=repr)
    assert (
        sorted((image.tolist() for batch in got for image in batch), key=repr) == want
    )


@linux
@pytest.mark.parametrize("persistent", [False, True])
def test_batches_of_make_loader(files: list[str], persistent: bool) -> None:
    """Small tensors are packed into one, and the prefetcher unpacks them."""
    for name, (dataset, collates) in _cases(files).items():
        if collates is not fits_collate_fn:
            continue
        options: dict[str, Any] = {"batch_size": 4, "shuffle": False, "device": "cpu"}
        want = list(make_loader(dataset, num_workers=0, **options))
        loader = make_loader(
            dataset, num_workers=2, persistent_workers=persistent, **options
        )
        for _ in range(2):
            got = list(loader)
            _same(got, want)
        assert any(map(_is_there, got)), name


@linux
def test_rows_of_tables(tmp_path: Path) -> None:
    path = str(tmp_path / "table.fits")
    draw = torch.Generator().manual_seed(4)
    columns = {
        "X": torch.randn(5000, generator=draw),
        "N": torch.arange(5000, dtype=torch.int32),
        "V": torch.randn(5000, 9, dtype=torch.float64, generator=draw),
    }
    torchfits.table.write(path, columns)
    dataset = FitsTableDataset(path)
    options: dict[str, Any] = {"batch_size": 700, "collate_fn": fits_collate_fn}
    want = list(DataLoader(dataset, **options))
    loader = DataLoader(dataset, num_workers=1, persistent_workers=True, **options)
    for epoch in range(4):
        got = list(loader)
        _same(got, want)
        assert epoch == 0 or all(map(_is_there, got))


class _Dicts(Dataset[dict[str, Any]]):
    """Somebody else's dataset."""

    def __len__(self) -> int:
        return 60

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index == 55:
            raise KeyError("this one is not there")
        return {
            "flux": torch.full((200, 100), float(index)),
            "ivar": torch.tensor(index),
        }


@linux
def test_items_of_any_dataset_and_errors() -> None:
    loader = DataLoader(
        _Dicts(), batch_size=4, num_workers=1, collate_fn=fits_collate_fn
    )
    batches = iter(loader)
    got = [next(batches) for _ in range(13)]
    for i, batch in enumerate(got):
        ids = torch.arange(4 * i, 4 * i + 4)
        assert torch.equal(batch["ivar"], ids)
        assert torch.equal(batch["flux"], ids[:, None, None].expand(-1, 200, 100))
    assert sum(_is_there(batch["flux"]) for batch in got) >= 9
    with pytest.raises(KeyError, match="this one is not there"):
        next(batches)


def _own_collate(items: list[Any]) -> dict[str, Any]:
    batch = fits_collate_fn(items)
    assert isinstance(batch, torch.Tensor)  # what it has always been
    return {"flux": batch, "above 0": int((batch > 0).sum())}


@linux
def test_whoever_calls_the_collate_gets_a_batch(files: list[str]) -> None:
    dataset = FitsImageDataset(files, hdu=0, return_label=False)
    options: dict[str, Any] = {"batch_size": 6, "collate_fn": _own_collate}
    want = list(DataLoader(dataset, **options))
    got = list(DataLoader(dataset, num_workers=2, **options))
    assert [b["above 0"] for b in got] == [b["above 0"] for b in want]
    for one, other in zip(got, want, strict=True):
        assert torch.equal(one["flux"], other["flux"])
        assert one["flux"].is_shared()


@linux
def test_without_an_answer_batches_go_as_pytorch_sends_them(
    files: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not every system lets a process open the memory of another one."""
    from torchfits import _native

    dataset = FitsImageDataset(files, hdu=0, labels=list(range(COUNT)))
    options: dict[str, Any] = {"batch_size": 3, "collate_fn": fits_collate_fn}
    want = list(DataLoader(dataset, **options))
    batches = iter(DataLoader(dataset, num_workers=2, **options))
    # The workers are there already, so this is only for the main process.
    # What arrives is a question, and the batch with what makes something of it.
    monkeypatch.setattr(_native, "arrive", lambda question, parcel: parcel[0])
    got, others = [], _blocks()
    for batch in batches:
        assert set(_blocks()) <= set(others)
        got.append(batch)
    _same(got, want)


@linux
def test_a_child_process_keeps_its_batch(files: list[str]) -> None:
    dataset = FitsImageDataset(files * 4, hdu=0, return_label=False)
    options: dict[str, Any] = {"batch_size": 4, "collate_fn": fits_collate_fn}
    want = next(iter(DataLoader(dataset, **options))).tolist()
    loader = DataLoader(dataset, num_workers=1, persistent_workers=True, **options)
    for _ in range(2):
        batches = iter(loader)
        batch = next(batches)
        reader, writer = os.pipe()
        child = os.fork()
        if child == 0:
            os.close(writer)
            os.read(reader, 1)
            os._exit(0 if batch.tolist() == want else 1)
        os.close(reader)
        del batch
        for _ in batches:
            pass
        os.close(writer)
        assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0


class _Endless(IterableDataset[torch.Tensor]):
    def __iter__(self) -> Iterator[torch.Tensor]:
        number = 0
        while True:
            yield torch.full((300, 300), float(number))
            number += 1


@linux
def test_batches_stay_when_their_worker_dies() -> None:
    others = _blocks()
    batches: Any = iter(
        DataLoader(_Endless(), batch_size=2, num_workers=1, collate_fn=fits_collate_fn)
    )
    kept = [next(batches) for _ in range(20)]
    assert sum(map(_is_there, kept)) >= 16
    (worker,) = batches._workers
    # PyTorch raises the error in whatever the main process does at that moment.
    handler = signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    try:
        os.kill(worker.pid, signal.SIGKILL)
        worker.join()
        for i, batch in enumerate(kept):
            assert (batch[0] == 2 * i).all() and (batch[1] == 2 * i + 1).all()
        with pytest.raises(RuntimeError, match="exited unexpectedly"):
            while True:
                next(batches)
        del batches, batch, kept
    finally:
        signal.signal(signal.SIGCHLD, handler)
    end = time.monotonic() + 5
    while len(_blocks()) > len(others) and time.monotonic() < end:
        time.sleep(0.05)
    assert len(_blocks()) <= len(others)


@linux
def test_nothing_grows(files: list[str]) -> None:
    dataset = FitsImageDataset(files, hdu=0, labels=list(range(COUNT)))
    loader = DataLoader(
        dataset,
        batch_size=4,
        num_workers=2,
        persistent_workers=True,
        collate_fn=fits_collate_fn,
    )
    others = _blocks()
    batches = iter(loader)
    list(batches)

    def files_of_workers() -> list[int]:
        pids = [worker.pid for worker in batches._workers]
        return [len(os.listdir(f"/proc/{pid}/fd")) for pid in pids]

    for _ in range(10):
        list(loader)
    before = files_of_workers(), len(os.listdir("/proc/self/fd"))
    for _ in range(40):
        list(loader)
    after = files_of_workers(), len(os.listdir("/proc/self/fd"))
    assert all(b <= a + 8 for a, b in zip(before[0], after[0], strict=True))
    assert after[1] <= before[1] + 2 and len(_blocks()) <= len(others)
