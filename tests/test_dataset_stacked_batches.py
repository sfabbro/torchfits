"""Batches of an image dataset that are read at once, straight into their place.

``FitsTensorDataset.__getitems__`` reads the flux of all items into one tensor,
whose rows the items are, and collating finds that nothing is left to copy.
Items and batches must be those that come out one by one, and whatever cannot
be read that way must still work, or fail, as it does one by one.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

import torchfits
from torchfits import HDUList, TensorHDU
from torchfits.data import FitsImageDataset, collate, datasets, make_loader

COUNT = 7
SHAPE = (12, 9)


def _double(x: torch.Tensor) -> torch.Tensor:
    return x * 2


def _add_one_in_place(x: torch.Tensor) -> torch.Tensor:
    return x.add_(1)


def _cut(x: torch.Tensor) -> torch.Tensor:
    return x[..., 2:6, 1:5]


def _turn(x: torch.Tensor) -> torch.Tensor:
    return x.flip(-1)


def _pixels(i: int, dtype: torch.dtype, shape: tuple[int, ...] = SHAPE) -> torch.Tensor:
    pixels = torch.arange(torch.Size(shape).numel()).reshape(shape) + 10 * i
    return pixels.to(dtype)


def _files(folder: Path, dtype: torch.dtype = torch.int16, **options: Any) -> list[str]:
    paths = [str(folder / f"{i}.fits") for i in range(COUNT)]
    for i, path in enumerate(paths):
        torchfits.write(path, _pixels(i, dtype), **options)
    return paths


def _with_hdus(folder: Path) -> list[str]:
    paths = [str(folder / f"{i}.fits") for i in range(COUNT)]
    for i, path in enumerate(paths):
        bands = [
            TensorHDU(_pixels(i + 100 * b, torch.float32), header={"EXTNAME": f"B{b}"})
            for b in range(3)
        ]
        HDUList(bands).write(path)
    return paths


def _same(a: Any, b: Any) -> None:
    if isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for one, other in zip(a, b):
            _same(one, other)
        return
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a, b) and not a.requires_grad


class _Spy:
    """``bolide._native``, which counts how often a batch was read at once."""

    def __init__(self) -> None:
        self.stacks: list[bool] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.native, name)

    native = datasets._native

    def read_stack(self, *asked: Any) -> torch.Tensor | None:
        stack: torch.Tensor | None = self.native.read_stack(*asked)
        self.stacks.append(stack is not None)
        return stack


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> _Spy:
    spy = _Spy()
    monkeypatch.setattr(datasets, "_native", spy)
    return spy


def _check(ds: Any, spy: _Spy, *, at_once: bool = True) -> None:
    """Items and batches are those that come out one by one."""
    order = [3, 0, 6, 0, -1]
    _same(ds.__getitems__(order), [ds[i] for i in order])
    assert spy.stacks[-1] is at_once
    one_by_one = [ds[i] for i in range(COUNT)]
    for size, start in zip((3, 3), (0, 3)):
        _same(
            list(make_loader(ds, batch_size=size, shuffle=False, num_workers=0))[
                start // size
            ],
            collate.fits_collate_fn(one_by_one[start : start + size]),
        )


@pytest.mark.parametrize(
    ("dtype", "options"),
    [
        (torch.uint8, {}),
        (torch.int8, {}),
        (torch.int16, {}),
        (torch.uint16, {}),
        (torch.int32, {}),
        (torch.int64, {}),
        (torch.float32, {}),
        (torch.float64, {}),
        (torch.int16, {"compress": "RICE_1"}),
        (torch.int16, {"compress": "GZIP_2"}),
        (torch.float32, {"compress": "RICE_1"}),
        (torch.int16, {"header": {"BSCALE": 0.5, "BZERO": 3.0}}),
    ],
)
def test_batches_of_every_type(
    tmp_path: Path, spy: _Spy, dtype: torch.dtype, options: dict[str, Any]
) -> None:
    hdu = 1 if "compress" in options else 0
    paths = _files(tmp_path, dtype, **options)
    _check(FitsImageDataset(paths, hdu=hdu, return_label=False), spy)
    _check(FitsImageDataset(paths, hdu=hdu, labels=list(range(COUNT))), spy)


@pytest.mark.parametrize("transform", [_double, _add_one_in_place, _cut, _turn])
@pytest.mark.parametrize("add_channel_dim", [True, False])
def test_transforms_change_only_their_item(
    tmp_path: Path, spy: _Spy, transform: Any, add_channel_dim: bool
) -> None:
    paths = _files(tmp_path)
    ds = FitsImageDataset(
        paths,
        hdu=0,
        transform=transform,
        add_channel_dim=add_channel_dim,
        return_label=False,
    )
    _check(ds, spy)


@pytest.mark.parametrize("hdus", [[0, 1, 2], ["B2", "B0"], [1, "B2"]])
def test_several_hdus_of_each_file(tmp_path: Path, spy: _Spy, hdus: list[Any]) -> None:
    paths = _with_hdus(tmp_path)
    _check(FitsImageDataset(paths, hdu=hdus, return_label=False), spy)
    first = FitsImageDataset(paths, hdu=hdus, return_label=False)[0]
    assert first.shape == (len(hdus), *SHAPE)


def test_images_of_other_shapes_or_types_come_one_by_one(
    tmp_path: Path, spy: _Spy
) -> None:
    paths = _files(tmp_path)
    ds = FitsImageDataset(paths, hdu=0, return_label=False)
    torchfits.write(paths[0], _pixels(0, torch.float32), overwrite=True)
    items = ds.__getitems__([0, 1])
    assert spy.stacks == [False]
    _same(items, [ds[0], ds[1]])
    torchfits.write(paths[0], _pixels(0, torch.int16, (5, 4)), overwrite=True)
    items = ds.__getitems__([1, 0, 2])
    assert spy.stacks == [False, False]
    _same(items, [ds[1], ds[0], ds[2]])
    # A single item has nothing to share its memory with.
    _same(ds.__getitems__([4]), [ds[4]])
    assert spy.stacks == [False, False]


def test_errors_are_those_of_a_single_item(tmp_path: Path) -> None:
    paths = _files(tmp_path, compress="GZIP_2")
    ds = FitsImageDataset(paths, hdu=1, return_label=False)
    whole = Path(paths[2]).read_bytes()
    Path(paths[1]).unlink()
    Path(paths[2]).write_bytes(whole[: len(whole) - 2880])
    Path(paths[3]).write_bytes(b"not a FITS file" * 400)
    for i in (1, 2, 3):
        with pytest.raises((OSError, RuntimeError)) as alone:
            ds[i]
        with pytest.raises(type(alone.value)) as together:
            ds.__getitems__([0, i, 4])
        assert str(together.value) == str(alone.value)
    _same(ds.__getitems__([0, 4]), [ds[0], ds[4]])


def test_an_hdu_without_pixels_is_an_error_in_every_batch(tmp_path: Path) -> None:
    paths = _files(tmp_path, compress="RICE_1")
    ds = FitsImageDataset(paths, hdu=0, return_label=False)
    with pytest.raises((OSError, RuntimeError, ValueError)) as alone:
        ds[0]
    for read in (
        lambda: ds.__getitems__([0, 1]),
        lambda: next(iter(make_loader(ds, batch_size=2, num_workers=0))),
    ):
        with pytest.raises(type(alone.value)):
            read()


def test_a_file_that_changes_is_read_again(tmp_path: Path, spy: _Spy) -> None:
    paths = _files(tmp_path)
    ds = FitsImageDataset(paths, hdu=0, return_label=False)
    before = ds.__getitems__([0, 1])
    kept = [item.clone() for item in before]
    torchfits.write(paths[1], _pixels(50, torch.int16), overwrite=True)
    after = ds.__getitems__([0, 1])
    _same(before, kept)
    assert torch.equal(after[1].squeeze(), _pixels(50, torch.int16))
    assert spy.stacks == [True, True]


def test_a_batch_is_the_memory_that_was_read_into(tmp_path: Path) -> None:
    ds = FitsImageDataset(_files(tmp_path), hdu=0, return_label=False)
    items = ds.__getitems__([0, 1, 2])
    batch = collate.fits_collate_fn(items)
    assert batch.data_ptr() == items[0].data_ptr()
    assert torch.equal(batch, torch.stack([ds[i] for i in range(3)]))
    # Whatever is not all of it, in order, is copied.
    for some in (items[:2], items[::-1], [items[0], items[0], items[1]]):
        batch = collate.fits_collate_fn(some)
        assert torch.equal(batch, torch.stack([item.clone() for item in some]))
        assert batch.data_ptr() not in [item.data_ptr() for item in items]


def test_batches_go_straight_into_pinned_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first batch finds out that the loader pins, the next ones are read
    into such memory at once."""
    pinned: list[int] = []

    def fake_pinned(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        tensor = torch.empty(shape, dtype=dtype)
        pinned.append(tensor.data_ptr())
        return tensor

    monkeypatch.setattr(collate, "_pinned_empty", fake_pinned)
    monkeypatch.setattr(
        torch.Tensor, "is_pinned", lambda self, *_: self.data_ptr() in pinned
    )
    ds = FitsImageDataset(_files(tmp_path), hdu=0, return_label=False)
    kept = []

    def batch(order: list[int]) -> torch.Tensor:
        token = collate._PIN_STACK.set(True)
        try:
            kept.append(collate.fits_collate_fn(ds.__getitems__(order)))
        finally:
            collate._PIN_STACK.reset(token)
        return kept[-1]

    try:
        for number, order in enumerate(([0, 1], [2, 3], [4, 5]), start=1):
            got = batch(order)
            assert got.data_ptr() == pinned[-1] and len(pinned) == number
            assert torch.equal(got, torch.stack([ds[i].clone() for i in order]))
    finally:
        collate._PINNED_LAST.set(False)


@pytest.mark.parametrize("labels", [None, list(range(COUNT))])
def test_batches_from_workers(tmp_path: Path, labels: list[int] | None) -> None:
    ds = FitsImageDataset(
        _files(tmp_path), hdu=0, labels=labels, return_label=labels is not None
    )
    here = list(make_loader(ds, batch_size=3, shuffle=False, num_workers=0))
    there = list(make_loader(ds, batch_size=3, shuffle=False, num_workers=2))
    _same(there, here)
    assert len(here) == 3
