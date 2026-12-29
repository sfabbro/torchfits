"""Batches that a dataset makes at once instead of item by item.

A dataset that sees that a ``DataLoader`` collates its items with
``fits_collate_fn`` reads them straight into the batch (``torchfits.data._made``).
Items and batches must be those that come out one by one, whoever asks, and
whatever cannot be read that way must still work, or fail, as it does one by one.
"""

from __future__ import annotations

import functools
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils.data import ChainDataset, DataLoader, Dataset, IterableDataset, Subset

import torchfits
from torchfits import HDUList, TensorHDU
from torchfits import data as tf_data
from torchfits.data import (
    FitsCubeDataset,
    FitsCubeIterableDataset,
    FitsImageDataset,
    FitsImageIterableDataset,
    FitsSpectrumDataset,
    FitsSpectrumIterableDataset,
    FitsTableDataset,
    FitsTableIterableDataset,
    FitsTensorDataset,
    FitsTensorIterableDataset,
    collate,
    datasets,
    fits_collate_fn,
    make_loader,
)
from torchfits.data._made import MadeBatch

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
    """Three bands, and an ivar and a data quality image for each."""
    paths = [str(folder / f"{i}.fits") for i in range(COUNT)]
    for i, path in enumerate(paths):
        kinds = [
            (f"B{b}{end}", _pixels(i + 100 * b, dtype))
            for end, dtype in (
                ("", torch.float32),
                ("_IVAR", torch.float32),
                ("_DQ", torch.int16),
            )
            for b in range(3)
        ]
        hdus = [
            TensorHDU(pixels, header={"EXTNAME": name, "NUMBER": i})
            for name, pixels in kinds
        ]
        HDUList(hdus).write(path)
    return paths


def _same(a: Any, b: Any) -> None:
    assert type(a) is type(b)
    if isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for one, other in zip(a, b):
            _same(one, other)
        return
    if isinstance(a, dict):
        assert list(a) == list(b)
        for key in a:
            _same(a[key], b[key])
        return
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a, b) and not a.requires_grad


class _Collate:
    """Collates as ``fits_collate_fn``, and sees what comes in."""

    def __init__(self) -> None:
        self.seen: list[bool] = []

    def __call__(self, batch: Any, **options: Any) -> Any:
        # The rows of a table that is in memory are gathered here at the latest.
        is_made = type(batch) is not list or type(batch[0]) is MadeBatch
        self.seen.append(is_made)
        return fits_collate_fn(batch, **options)


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Whether each batch of a ``DataLoader`` was made at once. That loader has
    to be made by ``_batches`` below, because it takes this function for ours."""
    ours = _Collate()
    monkeypatch.setattr(collate, "fits_collate_fn", ours)
    return ours.seen


def _batches(ds: Any, size: int = 3, **options: Any) -> list[Any]:
    options.setdefault("collate_fn", collate.fits_collate_fn)
    return list(DataLoader(ds, batch_size=size, **options))


def _one_by_one(items: list[Any], size: int = 3) -> list[Any]:
    parts = [items[i : i + size] for i in range(0, len(items), size)]
    return [fits_collate_fn(part) for part in parts]


def _check(ds: Any, seen: list[bool], *, at_once: bool = True) -> None:
    """Items and batches are those that come out one by one."""
    order = [3, 0, 6, 0, -1]
    items = ds.__getitems__(order)
    _same(items, [ds[i] for i in order])
    for item in items:
        for tensor in item if isinstance(item, tuple) else (item,):
            if torch.is_tensor(tensor) and ds.transform is None and at_once:
                assert tensor.untyped_storage().nbytes() == tensor.nbytes
    seen.clear()
    _same(_batches(ds), _one_by_one([ds[i] for i in range(COUNT)]))
    assert seen == [at_once] * 3


TYPES: list[tuple[torch.dtype, dict[str, Any]]] = [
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
]


@pytest.mark.parametrize(("dtype", "options"), TYPES)
def test_batches_of_every_type(
    tmp_path: Path, seen: list[bool], dtype: torch.dtype, options: dict[str, Any]
) -> None:
    hdu = 1 if "compress" in options else 0
    paths = _files(tmp_path, dtype, **options)
    _check(FitsImageDataset(paths, hdu=hdu, return_label=False), seen)
    _check(FitsImageDataset(paths, hdu=hdu, labels=list(range(COUNT))), seen)
    _check(FitsTensorDataset(paths, hdu=hdu), seen)


@pytest.mark.parametrize("transform", [_double, _add_one_in_place, _cut, _turn])
@pytest.mark.parametrize("add_channel_dim", [True, False])
def test_transforms_change_only_their_item(
    tmp_path: Path, seen: list[bool], transform: Any, add_channel_dim: bool
) -> None:
    ds = FitsImageDataset(
        _files(tmp_path),
        hdu=0,
        transform=transform,
        add_channel_dim=add_channel_dim,
        return_label=False,
    )
    _check(ds, seen, at_once=False)


@pytest.mark.parametrize("hdus", [[0, 1, 2], ["B2", "B0"], [1, "B2"]])
def test_several_hdus_of_each_file(
    tmp_path: Path, seen: list[bool], hdus: list[Any]
) -> None:
    paths = _with_hdus(tmp_path)
    _check(FitsImageDataset(paths, hdu=hdus, return_label=False), seen)
    first = FitsImageDataset(paths, hdu=hdus, return_label=False)[0]
    assert first.shape == (len(hdus), *SHAPE)


@pytest.mark.parametrize("add_channel_dim", [True, False])
@pytest.mark.parametrize(
    "options",
    [
        {"hdu": 0, "ivar_hdu": 3},
        {"hdu": "B1", "mask_hdu": "B1_DQ"},
        {"hdu": 0, "ivar_hdu": 3, "mask_hdu": 6, "mask_is_dq": True, "bad_bits": [1]},
        {"hdu": [0, 1], "ivar_hdu": [3, 4], "mask_hdu": [6, 7], "mask_is_dq": True},
        {"hdu": 0, "mask_hdu": 6, "label_key": "NUMBER"},
        {"hdu": 0, "ivar_hdu": 3, "transform": lambda p: {"flux": p["flux"] + 1}},
    ],
)
def test_images_with_ivar_and_mask(
    tmp_path: Path, seen: list[bool], options: dict[str, Any], add_channel_dim: bool
) -> None:
    paths = _with_hdus(tmp_path)
    ds = FitsTensorDataset(paths, add_channel_dim=add_channel_dim, **options)
    _check(ds, seen, at_once="transform" not in options)
    options.pop("label_key", None)
    stream = FitsTensorIterableDataset(
        paths, add_channel_dim=add_channel_dim, **options
    )
    _same(_batches(stream), _one_by_one(list(stream)))


def test_a_companion_of_another_shape_is_the_same_error(tmp_path: Path) -> None:
    paths = [str(tmp_path / f"{i}.fits") for i in range(3)]
    for path in paths:
        hdus = [_pixels(0, torch.float32), _pixels(0, torch.float32, (1, SHAPE[1]))]
        HDUList([TensorHDU(pixels) for pixels in hdus]).write(path)
    ds = FitsTensorDataset(paths, hdu=0, mask_hdu=1)
    stream = FitsTensorIterableDataset(paths, hdu=0, mask_hdu=1)
    with pytest.raises(ValueError, match="pixel-aligned") as alone:
        ds[0]
    for ask in (lambda: ds.__getitems__([0, 1]), lambda: _batches(stream)):
        with pytest.raises(ValueError, match="pixel-aligned") as together:
            ask()
        assert str(together.value) == str(alone.value)


def test_images_of_other_shapes_or_types_come_one_by_one(
    tmp_path: Path, seen: list[bool]
) -> None:
    paths = _files(tmp_path)
    ds = FitsImageDataset(paths, hdu=0, return_label=False)
    stream = FitsImageIterableDataset(paths, hdu=0)
    torchfits.write(paths[4], _pixels(4, torch.float32), overwrite=True)
    for some in (ds, stream):
        seen.clear()
        batches = _batches(some)
        assert seen == [True, False, True]
        _same(batches, _one_by_one([ds[i] for i in range(COUNT)]))
    torchfits.write(paths[4], _pixels(4, torch.int16, (5, 4)), overwrite=True)
    items = ds.__getitems__([1, 4, 2])
    _same(items, [ds[1], ds[4], ds[2]])
    for some in (ds, stream):
        with pytest.raises(ValueError, match="different shapes"):
            _batches(some)
    # Batches of one image have nothing that has to be the same.
    seen.clear()
    _same(_batches(ds, 1), [item.unsqueeze(0) for item in stream])
    assert seen == [True] * COUNT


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
        some = [paths[0], paths[i], paths[4]]
        for ask in (
            lambda: ds.__getitems__([0, i, 4]),
            lambda: _batches(Subset(ds, [0, i, 4])),
            lambda: _batches(FitsImageIterableDataset(some, hdu=1)),
        ):
            with pytest.raises(type(alone.value)) as together:
                ask()
            assert str(together.value) == str(alone.value)
    _same(ds.__getitems__([0, 4]), [ds[0], ds[4]])


def test_an_hdu_without_pixels_is_an_error_in_every_batch(tmp_path: Path) -> None:
    paths = _files(tmp_path, compress="RICE_1")
    ds = FitsImageDataset(paths, hdu=0, return_label=False)
    with pytest.raises((OSError, RuntimeError, ValueError)) as alone:
        ds[0]
    for read in (
        lambda: ds.__getitems__([0, 1]),
        lambda: _batches(ds),
        lambda: _batches(ds, 1),
        lambda: _batches(FitsImageIterableDataset(paths, hdu=0)),
    ):
        with pytest.raises(type(alone.value)):
            read()


def test_a_file_that_changes_is_read_again(tmp_path: Path) -> None:
    paths = _files(tmp_path)
    ds = FitsImageDataset(paths, hdu=0, return_label=False)
    before, batch = ds.__getitems__([0, 1]), _batches(ds)[0]
    kept = [item.clone() for item in before], batch.clone()
    torchfits.write(paths[1], _pixels(50, torch.int16), overwrite=True)
    after = ds.__getitems__([0, 1])
    _same((before, batch), kept)
    assert torch.equal(after[1].squeeze(), _pixels(50, torch.int16))
    assert torch.equal(_batches(ds)[0][1].squeeze(), _pixels(50, torch.int16))


class _Rows(Dataset[Any]):
    """Somebody's own dataset, whose items are the rows of one tensor."""

    def __init__(self, rows: torch.Tensor) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> torch.Tensor:
        return self.rows[i]


class _Keeps(Dataset[Any]):
    """Somebody's own dataset around another one, which keeps its items."""

    def __init__(self, inner: Any) -> None:
        self.inner, self.kept = inner, []

    def __len__(self) -> int:
        return len(self.inner)

    def __getitems__(self, indices: list[int]) -> list[Any]:
        items = self.inner.__getitems__(indices)
        self.kept += items
        return items


class _KeepsStream(IterableDataset[Any]):
    def __init__(self, inner: Any) -> None:
        self.inner, self.kept = inner, []

    def __iter__(self) -> Iterator[Any]:
        for item in self.inner:
            self.kept.append(item)
            yield item


class _Maps(IterableDataset[Any]):
    """There is no frame of Python between the two."""

    def __init__(self, function: Any, inner: Any) -> None:
        self.function, self.inner = function, inner

    def __iter__(self) -> Iterator[Any]:
        return map(self.function, self.inner)


def test_work_in_place_on_a_batch_changes_nothing_else(tmp_path: Path) -> None:
    rows = torch.arange(24.0).reshape(4, 6)
    for batch in DataLoader(_Rows(rows), batch_size=4, collate_fn=fits_collate_fn):
        batch.zero_()
    assert torch.equal(rows, torch.arange(24.0).reshape(4, 6))

    paths = _files(tmp_path)
    want = [_pixels(i, torch.int16).unsqueeze(0) for i in range(COUNT)]
    keeps = _Keeps(FitsImageDataset(paths, hdu=0, return_label=False))
    stream = _KeepsStream(FitsImageIterableDataset(paths, hdu=0))
    for some in (keeps, stream):
        for batch in DataLoader(some, batch_size=4, collate_fn=fits_collate_fn):
            batch.zero_()
        _same(some.kept, want)

    def twice(samples: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        noisy = fits_collate_fn(samples).add_(1)
        return noisy, fits_collate_fn(samples)

    for noisy, clean in DataLoader(keeps.inner, batch_size=4, collate_fn=twice):
        assert torch.equal(noisy, clean + 1)


def test_only_our_own_collate_function_gets_whole_batches(tmp_path: Path) -> None:
    paths = _files(tmp_path)
    ds = FitsImageDataset(paths, hdu=0, return_label=False)
    stream = FitsImageIterableDataset(paths, hdu=0)
    items = [ds[i] for i in range(COUNT)]
    want = _one_by_one(items)

    def looks(samples: list[Any]) -> torch.Tensor:
        assert all(type(sample) is torch.Tensor for sample in samples)
        return fits_collate_fn(samples)

    for collate_fn in (None, torch.stack, looks, functools.partial(looks)):
        for some in (ds, stream, Subset(ds, range(COUNT)), ChainDataset([stream])):
            _same(_batches(some, collate_fn=collate_fn), want)
    padded = functools.partial(fits_collate_fn, pad=True)
    for some in (ds, stream):
        for batch, whole in zip(_batches(some, collate_fn=padded), want):
            assert torch.equal(batch["flux"], whole) and batch["mask"].all()
        _same(_batches(some, None, collate_fn=None), items)
    _same(list(stream), items)
    _same(_batches(_Maps(_double, stream)), _one_by_one([x * 2 for x in items]))
    _same(list(make_loader(ds, batch_size=3, shuffle=False)), want)
    _same(list(make_loader(stream, batch_size=3)), want)


def test_pytorch_asks_as_expected(tmp_path: Path, seen: list[bool]) -> None:
    """If this fails, PyTorch has changed its ``DataLoader``. Everything still
    works, but slower: see ``torchfits.data._made``."""
    paths = _files(tmp_path)
    ds = FitsImageDataset(paths, hdu=0, return_label=False)
    stream = FitsImageIterableDataset(paths, hdu=0)
    ours = collate.fits_collate_fn
    for some in (ds, stream, Subset(ds, range(COUNT))):
        for collate_fn in (
            ours,
            functools.partial(ours, pin_memory=False),
            tf_data.PackingCollate(functools.partial(ours)),
        ):
            seen.clear()
            _batches(some, collate_fn=collate_fn)
            assert seen == [True] * 3


def test_a_changed_dataset_is_asked_for_every_item(tmp_path: Path) -> None:
    class Brighter(FitsImageDataset):
        def __getitem__(self, i: int) -> Any:
            return super().__getitem__(i) + 100

    class Finished(FitsImageDataset):
        def _finish(self, payload: Any) -> Any:
            return payload + 100

    class FinishedStream(FitsImageIterableDataset):
        def _finish(self, payload: Any) -> Any:
            return payload + 100

    paths = _files(tmp_path)
    want = [_pixels(i + 10, torch.int16).unsqueeze(0) for i in range(COUNT)]
    for ds in (
        Brighter(paths, hdu=0, return_label=False),
        Finished(paths, hdu=0, return_label=False),
        FinishedStream(paths, hdu=0),
    ):
        _same(_batches(ds), _one_by_one(want))


def test_batches_go_straight_into_pinned_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seen: list[bool]
) -> None:
    paths = _with_hdus(tmp_path)
    options: dict[str, Any] = {"hdu": 0, "ivar_hdu": 3, "mask_hdu": 6}
    ds = FitsTensorDataset(paths, return_label=False, **options)
    want = _one_by_one([ds[i] for i in range(COUNT)])
    pinned: list[torch.Tensor] = []

    def fake_pinned(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        pinned.append(torch.empty(shape, dtype=dtype))
        return pinned[-1]

    def is_pinned(tensor: torch.Tensor, *_: Any) -> bool:
        return tensor.data_ptr() in [one.data_ptr() for one in pinned]

    monkeypatch.setattr(collate, "_pinned_empty", fake_pinned)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.Tensor, "is_pinned", is_pinned)
    pins = functools.partial(collate.fits_collate_fn, pin_memory=True)
    for some in (ds, FitsTensorIterableDataset(paths, **options)):
        pinned.clear()
        got = _batches(some, collate_fn=pins)
        _same(got, want)
        # Three tensors for each of three batches, and none of them twice.
        assert len(pinned) == 9 and all(seen)
        assert all(is_pinned(t) for batch in got for t in batch.values())


@pytest.mark.parametrize("labels", [None, list(range(COUNT))])
@pytest.mark.parametrize("transform", [None, _double])
def test_batches_from_workers(
    tmp_path: Path, labels: list[int] | None, transform: Any
) -> None:
    paths = _with_hdus(tmp_path)
    options: dict[str, Any] = {"hdu": 0, "labels": labels, "transform": transform}
    ds = FitsImageDataset(paths, return_label=labels is not None, **options)
    want = _one_by_one([ds[i] for i in range(COUNT)])
    _same(_batches(ds, num_workers=2), want)
    stream = FitsImageIterableDataset(paths, **options)
    _same(_batches(stream, num_workers=1), want)
    # Two workers share the files, and each of them has batches of its own.
    parts = (
        _one_by_one([ds[i] for i in range(4)]),
        _one_by_one([ds[i] for i in range(4, COUNT)]),
    )
    first, second = parts
    _same(_batches(stream, num_workers=2), [first[0], second[0], first[1]])


def _is_shared(batch: torch.Tensor) -> bool:
    """Whether other processes can have this memory too. PyTorch only knows that of its
    own, and once the first batches have arrived, the next ones are in memory of ours."""
    if batch.is_shared() or not sys.platform.startswith("linux"):
        return batch.is_shared()
    for line in Path("/proc/self/maps").read_text().splitlines():
        addresses, flags, *_ = line.split()
        first, end = (int(address, 16) for address in addresses.split("-"))
        if first <= batch.data_ptr() < end:
            return flags.endswith("s")
    return False


def test_large_batches_leave_a_worker_in_shared_memory(tmp_path: Path) -> None:
    paths = [str(tmp_path / f"{i}.fits") for i in range(4)]
    for i, path in enumerate(paths):
        torchfits.write(path, _pixels(i, torch.float32, (300, 400)))
    ds = FitsImageDataset(paths, hdu=0, return_label=False)
    want = _one_by_one([ds[i] for i in range(4)], 2)
    for some in (ds, FitsImageIterableDataset(paths, hdu=0)):
        got = _batches(some, 2, num_workers=1)
        _same(got, want)
        assert all(map(_is_shared, got))


@pytest.mark.parametrize("size", [1, 2, 3, 7, 10])
@pytest.mark.parametrize("drop_last", [False, True])
def test_streams_of_images(
    tmp_path: Path, seen: list[bool], size: int, drop_last: bool
) -> None:
    paths = _files(tmp_path)
    labels = [10 * i for i in range(COUNT)]
    for options in (
        {},
        {"labels": labels},
        {"shuffle": True, "seed": 3},
        {"transform": _add_one_in_place, "labels": labels},
        {"rank": 1, "world_size": 2, "labels": labels},
        {"shuffle_buffer_size": 3, "seed": 5},
    ):
        ds = FitsImageIterableDataset(paths, hdu=0, **options)
        again = FitsImageIterableDataset(paths, hdu=0, **options)
        # Two epochs, whose orders are not the same.
        for _ in range(2):
            want = _one_by_one(list(again), size)
            if (
                drop_last
                and len(list(want[-1] if labels is None else want))
                and (len(want[-1][0] if "labels" in options else want[-1]) < size)
            ):
                want.pop()
            seen.clear()
            _same(_batches(ds, size, drop_last=drop_last), want)
            assert seen == ["transform" not in options] * len(want)


@pytest.mark.parametrize("transform", [None, _double])
@pytest.mark.parametrize("size", [2, 3, 5, 6, 100])
def test_a_shuffle_buffer_holds_only_the_numbers_of_the_files(
    tmp_path: Path, seen: list[bool], size: int, transform: Any
) -> None:
    paths = _files(tmp_path)
    options = {"labels": list(range(COUNT)), "transform": transform}
    ds = FitsImageIterableDataset(paths, shuffle_buffer_size=size, seed=5, **options)
    seeds = datasets._Passes(5)
    for _ in range(3):
        items = list(FitsImageIterableDataset(paths, **options))
        order = datasets._buffered_shuffle(iter(items), size, seeds.next_seed())
        seen.clear()
        _same(_batches(ds), _one_by_one(list(order)))
        assert seen == [transform is None] * 3

    class Reversed(FitsImageIterableDataset):
        def _generate(self) -> Iterator[Any]:
            yield from reversed(list(super()._generate()))

    changed = Reversed(paths, shuffle_buffer_size=size, seed=5, **options)
    order = datasets._buffered_shuffle(
        reversed(items), size, datasets._Passes(5).next_seed()
    )
    _same(list(changed), list(order))


CUBE = (6, 4, 5)


def _cubes(folder: Path, **options: Any) -> list[str]:
    """Two cubes, an ivar and a data quality value for each pixel of the first
    one, and an image of either kind for all of its planes."""
    paths = [str(folder / f"{i}.fits") for i in range(COUNT)]
    for i, path in enumerate(paths):
        parts = [
            _pixels(i, torch.float32, CUBE),
            _pixels(i + 100, torch.float32, CUBE),
            _pixels(i + 200, torch.float32, CUBE),
            _pixels(i, torch.int16, CUBE),
            _pixels(i + 300, torch.float32, CUBE[1:]),
            _pixels(i, torch.int16, CUBE[1:]),
        ]
        torchfits.write(path, parts, **options)
    return paths


class _WholeCubes(FitsCubeDataset):
    """Reads whole cubes one by one, because it has a method of its own."""

    def _load(self, path: str, **options: Any) -> Any:
        return super()._load(path, **options)


class _WholeCubeStream(FitsCubeIterableDataset):
    def _items(self, stream: Iterator[Any]) -> Iterator[Any]:
        return super()._items(stream)


@pytest.mark.parametrize(
    "planes",
    [
        {},
        {"slice_index": 0},
        {"slice_index": 5},
        {"spectral_slice": (1, 4)},
        {"spectral_slice": (4, 99)},
        {"spectral_slice": (50, 60)},
    ],
)
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"hdu": [0, 1]},
        {"ivar_hdu": 2},
        {"ivar_hdu": 4},
        {"mask_hdu": 3, "mask_is_dq": True, "bad_bits": [1]},
        {"ivar_hdu": 2, "mask_hdu": 5},
        {"hdu": [0, 1], "ivar_hdu": [1, 2], "labels": list(range(COUNT))},
        {"ivar_hdu": 2, "add_channel_dim": True},
        {"hdu": 4, "ivar_hdu": 4},
    ],
)
def test_planes_of_cubes(
    tmp_path: Path,
    seen: list[bool],
    monkeypatch: pytest.MonkeyPatch,
    options: dict[str, Any],
    planes: dict[str, Any],
) -> None:
    paths = _cubes(tmp_path)
    if options.get("hdu") == 4 and planes.get("slice_index", 0) >= CUBE[1]:
        planes = {"slice_index": CUBE[1] - 1}
    of_items = options if "labels" in options else {**options, "return_label": False}
    ds = FitsCubeDataset(paths, **of_items, **planes)
    whole = _WholeCubes(paths, **of_items, **planes)
    want = [whole[i] for i in range(COUNT)]
    _same([ds[i] for i in range(COUNT)], want)
    depth = CUBE[1] if options.get("hdu") == 4 else CUBE[0]
    is_there = planes.get("spectral_slice", (0,))[0] < depth
    _check(ds, seen, at_once=is_there)

    stream = FitsCubeIterableDataset(paths, **options, **planes)
    _same(list(stream), want)
    seen.clear()
    _same(_batches(stream), _one_by_one(want))
    assert seen == [is_there] * 3
    options = {**options, **planes, "shuffle_buffer_size": 3, "seed": 7}
    shuffled = FitsCubeIterableDataset(paths, **options, transform=_first_double)
    expected = _WholeCubeStream(paths, **options, transform=_first_double)
    _same(_batches(shuffled), _one_by_one(list(expected)))

    # The file system does not see the other planes.
    calls: list[Any] = []
    read_stack = datasets._native.read_stack

    def spy(*args: Any, rows: Any = None, **options: Any) -> Any:
        calls.append(rows)
        return read_stack(*args, rows=rows, **options)

    monkeypatch.setattr(datasets._native, "read_stack", spy)
    ds[2], _batches(ds), list(stream)
    if planes and is_there:
        index = planes.get("slice_index", 0)
        assert set(calls) - {None} == {planes.get("spectral_slice", (index, index + 1))}
        assert (None in calls) == (
            options.get("hdu", 0) == 0
            and (options.get("ivar_hdu") == 4 or options.get("mask_hdu") == 5)
        )


def _first_double(payload: Any) -> Any:
    if isinstance(payload, dict):
        return {**payload, "flux": payload["flux"] * 2}
    return payload * 2


@pytest.mark.parametrize("compress", ["RICE_1", "GZIP_2", "HCOMPRESS_1"])
def test_planes_of_compressed_cubes(
    tmp_path: Path, seen: list[bool], compress: str
) -> None:
    cubes = [_pixels(i, torch.int16, (5, 40, 30)) for i in range(COUNT)]
    paths = [str(tmp_path / f"{i}.fits") for i in range(COUNT)]
    for path, cube in zip(paths, cubes):
        torchfits.write(path, cube, compress=compress)
    ds = FitsCubeDataset(paths, hdu=1, slice_index=3, return_label=False)
    _check(ds, seen)
    _same([ds[i] for i in range(COUNT)], [cube[3] for cube in cubes])


@pytest.mark.parametrize("cls", [FitsCubeDataset, FitsCubeIterableDataset])
def test_mistakes_with_planes_are_those_of_whole_cubes(
    tmp_path: Path, cls: Any
) -> None:
    paths = _cubes(tmp_path)
    with pytest.raises(IndexError):
        _batches(cls(paths, slice_index=6))
    with pytest.raises(ValueError, match="pixel-aligned"):
        torchfits.write(paths[0], [torch.rand(CUBE), torch.rand(3, 5)], overwrite=True)
        _batches(cls(paths, ivar_hdu=1, slice_index=0))
    Path(paths[1]).unlink()
    with pytest.raises(FileNotFoundError):
        _batches(cls(paths, slice_index=0))


def _spectra(folder: Path) -> list[str]:
    """Two arms with flux, ivar, mask and wavelengths, once as one spectrum and
    once as eight rows, for which the wavelengths are the same."""
    paths = [str(folder / f"{i}.fits") for i in range(COUNT)]
    for i, path in enumerate(paths):
        parts = []
        for shape in ((11,), (8, 11)):
            for arm in range(2):
                parts += [
                    _pixels(i + 100 * arm, torch.float32, shape),
                    _pixels(i + 200 * arm, torch.float32, shape),
                    _pixels(i + arm, torch.int16, shape),
                    _pixels(300 * arm, torch.float64, (11,)),
                ]
        parts += [_pixels(i, torch.float32, (8, 2, 3))]
        torchfits.write(path, parts)
    return paths


class _WholeSpectra(FitsSpectrumDataset):
    """Reads whole images one by one, because it has a method of its own."""

    def _read_image_arms(self, path: str) -> Any:
        return super()._read_image_arms(path)


SPECTRA: list[dict[str, Any]] = [
    {"hdu": 0},
    {"hdu": 0, "ivar_hdu": 1, "mask_hdu": 2, "wavelength_hdu": 3},
    {"hdu": 0, "mask_hdu": 2, "mask_is_dq": True, "bad_bits": [0]},
    {"hdu": [0, 4], "ivar_hdu": [1, 5], "wavelength_hdu": 3},
    {"hdu": [0, 4], "ivar_hdu": [1, 5], "mask_hdu": 2, "wavelength_hdu": [3, 7]},
    {"hdu": 8, "ivar_hdu": 9, "wavelength_hdu": 11},
    {"hdu": 8, "ivar_hdu": 9, "mask_hdu": 10, "wavelength_hdu": 11, "row": 3},
    {"hdu": 8, "row": -1},
    {"hdu": [8, 12], "ivar_hdu": [9, 13], "wavelength_hdu": [11, 15], "row": 0},
    {"hdu": 16},
    {"hdu": 16, "row": 2},
]


@pytest.mark.parametrize("layout", ["dict", "stack", "concat"])
@pytest.mark.parametrize("options", SPECTRA)
def test_spectra(
    tmp_path: Path, seen: list[bool], options: dict[str, Any], layout: str
) -> None:
    paths = _spectra(tmp_path)
    for more in ({}, {"labels": list(range(COUNT))}, {"transform": _first_double}):
        if "transform" in more and layout == "dict" and type(options["hdu"]) is list:
            continue  # a dict of arms has no flux
        given = {**options, **more, "layout": layout}
        whole = _WholeSpectra(paths, **given)
        want = [whole[i] for i in range(COUNT)]
        ds = FitsSpectrumDataset(paths, **given)
        _same([ds[i] for i in range(COUNT)], want)
        _same(ds.__getitems__([5, 0]), [want[5], want[0]])
        stream = FitsSpectrumIterableDataset(paths, **given)
        _same(list(stream), want)
        for source in (ds, stream):
            seen.clear()
            _same(_batches(source), _one_by_one(want))
            assert seen == ["transform" not in more] * 3
        shuffled = FitsSpectrumIterableDataset(paths, **given, shuffle_buffer_size=3)
        order = datasets._buffered_shuffle(
            iter(want), 3, datasets._Passes(None).next_seed()
        )
        _same(_batches(shuffled), _one_by_one(list(order)))


@pytest.mark.parametrize("cls", [FitsSpectrumDataset, FitsSpectrumIterableDataset])
def test_mistakes_with_rows_of_spectra(tmp_path: Path, cls: Any) -> None:
    paths = _spectra(tmp_path)
    with pytest.raises(IndexError):
        _batches(cls(paths, hdu=8, row=8))
    with pytest.raises(ValueError, match="needs a multi-row"):
        _batches(cls(paths, hdu=0, row=0))
    with pytest.raises(ValueError, match="requires equal nwave"):
        _batches(cls(paths, hdu=[0, 16], layout="stack"))


SIZES = [(12, 9), (7, 9), (12, 5), (1, 1), (13, 2), (12, 9), (3, 11)]


def _of_sizes(folder: Path, dtype: torch.dtype = torch.float32) -> list[str]:
    """Three bands, an ivar and a data quality image, and a spectrum. Each file
    has a size of its own."""
    paths = [str(folder / f"{i}.fits") for i in range(COUNT)]
    for i, (path, size) in enumerate(zip(paths, SIZES)):
        parts = [_pixels(i + 100 * b, dtype, size) for b in range(4)]
        parts += [_pixels(i, torch.int16, size), _pixels(i, dtype, (size[1],))]
        torchfits.write(path, parts)
    return paths


@pytest.mark.parametrize("fill", [0.0, -1.5, float("nan")])
@pytest.mark.parametrize("dtype", [torch.float32, torch.int16])
@pytest.mark.parametrize(
    "options",
    [
        {"hdu": 0},
        {"hdu": 0, "add_channel_dim": True, "labels": list(range(COUNT))},
        {"hdu": [0, 1, 2]},
        {"hdu": 0, "ivar_hdu": 3},
        {"hdu": 0, "ivar_hdu": 3, "mask_hdu": 4},
        {"hdu": 0, "mask_hdu": 4, "mask_is_dq": True, "add_channel_dim": True},
        {"hdu": 5},
    ],
)
def test_padded_batches(
    tmp_path: Path,
    seen: list[bool],
    options: dict[str, Any],
    dtype: torch.dtype,
    fill: float,
) -> None:
    if dtype is torch.int16 and fill != 0:
        return  # that is an error, or rounded, one by one as well
    paths = _of_sizes(tmp_path, dtype)
    collates = functools.partial(collate.fits_collate_fn, pad=True, pad_value=fill)
    of_items = options if "labels" in options else {**options, "return_label": False}
    ds = FitsTensorDataset(paths, **of_items)
    items = [ds[i] for i in range(COUNT)]
    for source in (ds, FitsTensorIterableDataset(paths, **options)):
        for size in (1, 3, COUNT):
            want = [
                fits_collate_fn(items[i : i + size], pad=True, pad_value=fill)
                for i in range(0, COUNT, size)
            ]
            seen.clear()
            got = _batches(source, size, collate_fn=collates)
            _same_with_nan(got, want)
            assert seen == [True] * len(want)


def _same_with_nan(a: Any, b: Any) -> None:
    def filled(made: Any) -> Any:
        if isinstance(made, (tuple, list)):
            return type(made)(filled(one) for one in made)
        if isinstance(made, dict):
            return {key: filled(one) for key, one in made.items()}
        return made.nan_to_num(-12345.0) if made.is_floating_point() else made

    _same(filled(a), filled(b))


@pytest.mark.parametrize("fill", [0.0, -0.0, 1.0, float("nan"), float("-inf"), True])
@pytest.mark.parametrize(
    "dtype",
    [torch.bool, torch.uint8, torch.int16, torch.int64, torch.float16, torch.float32]
    + [torch.float64],
)
def test_tensors_are_padded_as_pytorch_does_it(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, fill: float
) -> None:
    if not (dtype.is_floating_point or fill in (0, 1)):
        return  # that is an error, or undefined, for PyTorch as well
    draw = torch.Generator().manual_seed(4)
    whole = torch.randint(0, 2, (COUNT, 3, 50, 60), generator=draw).to(dtype)
    ways = {
        "smaller": [one[:, : 50 - i, 2 * i :] for i, one in enumerate(whole)],
        "copies": [one[:, i:, : 60 - i].clone() for i, one in enumerate(whole)],
        "turned": [one[: 1 + i % 3].permute(2, 0, 1) for i, one in enumerate(whole)],
        "rows": [one[0, 0, i:] for i, one in enumerate(whole)],
        "empty": [one[:, : i % 2] for i, one in enumerate(whole)],
        "one size": list(whole),
    }
    for tensors in ways.values():
        made, sizes = collate._pad_stack(tensors, fill, "flux")
        batch = fits_collate_fn(tensors, pad=True, pad_value=fill)
        with monkeypatch.context() as patch:
            patch.setattr(collate._native, "pad_tensors", lambda *_: None)
            want, of_pytorch = collate._pad_stack(tensors, fill, "flux")
        assert sizes == of_pytorch and made.dtype == want.dtype
        assert torch.equal(
            made.reshape(-1).view(torch.uint8), want.reshape(-1).view(torch.uint8)
        )
        mask = torch.zeros(want.shape, dtype=torch.bool)
        for marks, tensor in zip(mask, tensors, strict=True):
            marks[tuple(slice(side) for side in tensor.shape)] = True
        _same_with_nan(batch["flux"], want)
        assert torch.equal(batch["mask"], mask)


@pytest.mark.parametrize("layout", ["dict", "stack", "concat"])
def test_padded_spectra(tmp_path: Path, seen: list[bool], layout: str) -> None:
    paths = _of_sizes(tmp_path)
    pads = functools.partial(collate.fits_collate_fn, pad=True, pad_value=2.0)
    for options in (
        {"hdu": 5, "wavelength_hdu": 5},
        {"hdu": 0, "ivar_hdu": 3, "mask_hdu": 4, "wavelength_hdu": 5},
        {"hdu": [0, 1], "mask_hdu": 4, "mask_is_dq": True},
    ):
        ds = FitsSpectrumDataset(paths, layout=layout, **options)
        items = [ds[i] for i in range(COUNT)]
        want = [
            fits_collate_fn(items[i : i + 3], pad=True, pad_value=2.0)
            for i in range(0, COUNT, 3)
        ]
        seen.clear()
        _same(_batches(ds, collate_fn=pads), want)
        assert seen == [layout != "concat" or options["hdu"] != [0, 1]] * 3
        stream = FitsSpectrumIterableDataset(paths, layout=layout, **options)
        _same(_batches(stream, collate_fn=pads), want)


def test_what_cannot_be_padded_at_once(tmp_path: Path, seen: list[bool]) -> None:
    pads = functools.partial(collate.fits_collate_fn, pad=True)
    paths = _of_sizes(tmp_path)
    # Types that are not the same, which become one that holds all numbers.
    torchfits.write(paths[1], torch.ones(2, 3, dtype=torch.int16), overwrite=True)
    ds = FitsTensorDataset(paths, return_label=False)
    items = [ds[i] for i in range(3)]
    seen.clear()
    _same(_batches(Subset(ds, range(3)), collate_fn=pads)[0], pads(items))
    assert seen[0] is False
    # Another number of axes, and pixels that are not aligned.
    torchfits.write(paths[1], torch.ones(3), overwrite=True)
    with pytest.raises(ValueError, match="different ranks"):
        _batches(ds, collate_fn=pads)
    for size, other in (((4, 6), (6, 4)), ((6, 4), (4, 6))):
        i = int(size == (6, 4))
        torchfits.write(paths[i], [torch.ones(size), torch.ones(other)], overwrite=True)
    ds = FitsTensorDataset(paths[:2], ivar_hdu=1)
    with pytest.raises(ValueError, match="pixel-aligned"):
        _batches(ds, collate_fn=pads)


def test_a_table_with_padding_is_asked_for_its_rows(tmp_path: Path) -> None:
    path = str(tmp_path / "table.fits")
    torchfits.table.write(path, {"FLUX": torch.rand(9, 4), "ID": torch.arange(9)})
    pads = functools.partial(fits_collate_fn, pad=True)
    ds = FitsTableDataset(path)
    want = [pads([ds[i] for i in range(k, k + 3)]) for k in (0, 3, 6)]
    _same(_batches(ds, collate_fn=pads), want)
    assert "FLUX_mask" in want[0][0]


def test_the_shuffled_order_is_that_of_pytorch() -> None:
    ds = _Rows(torch.arange(100))
    for replay in (False, True):
        ours, theirs = torch.Generator(), torch.Generator()
        ours.manual_seed(5), theirs.manual_seed(5)
        loader = make_loader(ds, batch_size=7, shuffle=True, generator=ours)
        expected = DataLoader(ds, batch_size=7, shuffle=True, generator=theirs)
        assert isinstance(loader.sampler, torch.utils.data.RandomSampler)
        for _ in range(3):
            if replay:  # an epoch that ends early
                _same(next(iter(loader)), next(iter(expected)))
            _same(list(loader), list(expected))
            assert torch.equal(ours.get_state(), theirs.get_state())
    torch.manual_seed(1)
    mine = list(make_loader(ds, batch_size=7))
    torch.manual_seed(1)
    _same(mine, list(DataLoader(ds, batch_size=7, shuffle=True)))


ROWS = 50
SELECTIONS: list[dict[str, Any]] = [
    {},
    {"columns": ["FLUX", "ID"]},
    {"columns": ["SPEC"]},
    {"row_slice": slice(5, 44)},
    {"where": "COUNTS > 40010 && COUNTS < 40040"},
    {"where": "FLUX > 3", "row_slice": (3, 31), "columns": ["NAME", "GOOD"]},
    {"where": "FLUX < 0"},
]


@pytest.fixture(scope="module", params=[False, "RICE_1"])
def table(
    tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest
) -> str:
    """A plain table, and a compressed one with a few rows in each tile."""
    path = str(tmp_path_factory.mktemp("table") / "table.fits")
    n = torch.arange(ROWS)
    columns = {
        "ID": n * 7 - 100,
        "FLUX": n * 0.5,
        "COUNTS": (n + 40000).to(torch.uint16),
        "GOOD": n % 3 == 0,
        "NAME": [f"star {i}" for i in range(ROWS)],
        "SPEC": torch.arange(ROWS * 4, dtype=torch.float32).reshape(ROWS, 4),
    }
    options = {"compress": request.param, "tile_rows": 9} if request.param else {}
    torchfits.table.write(path, columns, **options)
    return path


def _brighter(row: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {**row, "BRIGHT": row["FLUX"] + 1}


def _in_place(row: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    for column in row.values():
        column.zero_()
    return row


def _rows(path: str, **options: Any) -> list[Any]:
    """The rows of a table one by one, as PyTorch takes them."""
    ds = FitsTableDataset(path, return_label=False, **options)
    return [{k: v[i].clone() for k, v in ds._data.items()} for i in range(len(ds))]


@pytest.mark.parametrize("options", SELECTIONS)
@pytest.mark.parametrize("lazy", [False, True])
def test_rows_of_a_table(
    table: str, seen: list[bool], options: dict[str, Any], lazy: bool
) -> None:
    rows = _rows(table, **options)
    if lazy:
        options = {**options, "lazy": True, "block_rows": 8, "cache_blocks": 2}
    ds = FitsTableDataset(table, return_label=False, **options)
    assert len(ds) == len(rows)
    order = [3, 0, -1, 3, 20] if rows else []
    items = ds.__getitems__(order)
    _same(list(items), [rows[i] for i in order])
    _same([ds[i] for i in order], [rows[i] for i in order])
    for item in items:
        for column in item.values():
            assert column.untyped_storage().nbytes() == column.nbytes
    want = _one_by_one(rows, 6)
    _same(_batches(ds, 6), want)
    assert seen == [True] * len(want)

    labels = [i * i for i in range(len(rows))]
    labelled = FitsTableDataset(table, labels=labels, **options)
    pairs = list(zip(rows, torch.tensor(labels, dtype=torch.long)))
    _same(list(labelled.__getitems__(order)), [pairs[i] for i in order])
    _same(_batches(labelled, 6), _one_by_one(pairs, 6))
    _same(_batches(labelled, 6, num_workers=1), _one_by_one(pairs, 6))

    for i in (len(rows), -len(rows) - 1):
        with pytest.raises(IndexError) as alone:
            ds[i]
        with pytest.raises(IndexError) as together:
            ds.__getitems__([0, i] if rows else [i])
        assert str(together.value) == str(alone.value)


@pytest.mark.parametrize("lazy", [False, True])
def test_a_transform_of_rows_changes_only_its_item(
    table: str, seen: list[bool], lazy: bool
) -> None:
    rows = _rows(table)
    for transform in (_brighter, _in_place):
        ds = FitsTableDataset(
            table, transform=transform, return_label=False, lazy=lazy, block_rows=8
        )
        want = [transform({k: v.clone() for k, v in row.items()}) for row in rows]
        for _ in range(2):  # the second epoch gets what the first one got
            _same(_batches(ds), _one_by_one(want))
        _same(ds.__getitems__([4, 4, -2]), [want[4], want[4], want[-2]])
        stream = FitsTableIterableDataset(table, batch_size=7, transform=transform)
        _same(_batches(stream), _one_by_one(want))
    assert not any(seen)


@pytest.mark.parametrize("lazy", [False, True])
def test_rows_that_are_collated_twice(table: str, lazy: bool) -> None:
    rows = _rows(table)
    ds = FitsTableDataset(table, return_label=False, lazy=lazy)

    def twice(samples: Any) -> Any:
        first = fits_collate_fn(samples)
        for column in first.values():
            column.zero_()
        return fits_collate_fn(samples)

    _same(_batches(ds, collate_fn=twice), _one_by_one(rows))
    _same(_batches(ds), _one_by_one(rows))


@pytest.mark.parametrize("lazy", [False, True])
def test_rows_of_somebodys_own_dataset(table: str, lazy: bool) -> None:
    class Numbered(FitsTableDataset):
        def __getitem__(self, i: int) -> Any:
            return {**super().__getitem__(i), "ROW": torch.tensor(i)}

    ds = Numbered(table, return_label=False, lazy=lazy)
    want = [{**row, "ROW": torch.tensor(i)} for i, row in enumerate(_rows(table))]
    _same(_batches(ds), _one_by_one(want))


@pytest.mark.parametrize("options", SELECTIONS)
@pytest.mark.parametrize("chunk", [1, 4, 7, 64])
@pytest.mark.parametrize("size", [1, 5, 60])
def test_streams_of_rows(
    table: str, seen: list[bool], options: dict[str, Any], chunk: int, size: int
) -> None:
    rows = _rows(table, **options)
    ds = FitsTableIterableDataset(table, batch_size=chunk, **options)
    _same(list(ds), rows)
    want = _one_by_one(rows, size)
    _same(_batches(ds, size), want)
    assert all(seen)
    full = [batch for batch in want if len(next(iter(batch.values()))) == size]
    _same(_batches(ds, size, drop_last=True), full)
    _same(_batches(ds, size, collate_fn=None), want)


@pytest.mark.parametrize("chunk", [3, 7, 64])
@pytest.mark.parametrize("size", [2, 3, 16, 49, 50, 1000])
@pytest.mark.parametrize("transform", [None, _brighter])
def test_the_shuffled_order_of_rows(
    table: str, seen: list[bool], chunk: int, size: int, transform: Any
) -> None:
    """It is the one of a buffer that holds the rows themselves."""
    rows = _rows(table)
    if transform is not None:
        rows = [transform(row) for row in rows]
    options: dict[str, Any] = {"shuffle_buffer_size": size, "seed": 11}
    ds, again = (
        FitsTableIterableDataset(
            table, batch_size=chunk, transform=transform, **options
        )
        for _ in range(2)
    )
    seeds = datasets._Passes(11)
    orders = []
    for _ in range(3):
        order = list(datasets._buffered_shuffle(iter(rows), size, seeds.next_seed()))
        _same(list(again), order)
        _same(_batches(ds, 8), _one_by_one(order, 8))
        orders.append([int(row["ID"]) for row in order])
        assert sorted(orders[-1]) == [int(row["ID"]) for row in rows]
    assert orders[0] != orders[1] != orders[2]
    assert seen == [transform is None] * 21


def test_workers_share_a_stream_of_rows(table: str) -> None:
    ids = [int(row["ID"]) for row in _rows(table)]
    for size in (None, 10):
        ds = FitsTableIterableDataset(table, batch_size=7, shuffle_buffer_size=size)
        found = torch.cat([b["ID"] for b in _batches(ds, 4, num_workers=2)]).tolist()
        assert sorted(found) == ids and (size is not None or found != ids)


def test_only_our_own_collate_function_gets_rows_at_once(table: str) -> None:
    rows = _rows(table)

    def looks(samples: list[Any]) -> Any:
        assert all(type(sample) is dict for sample in samples)
        return fits_collate_fn(samples)

    lazy = FitsTableDataset(table, return_label=False, lazy=True)
    stream = FitsTableIterableDataset(table, batch_size=7)
    for ds in (lazy, stream, _Maps(dict, stream), ChainDataset([stream])):
        _same(_batches(ds, collate_fn=looks), _one_by_one(rows))
        _same(_batches(ds), _one_by_one(rows))
        _same(_batches(ds, None, collate_fn=None), rows)
    # Whoever takes a few rows by hand and then gives the rest to a loader.
    taken = iter(stream)
    _same([next(taken), next(taken)], rows[:2])


def test_columns_that_are_no_plain_tensors(tmp_path: Path, seen: list[bool]) -> None:
    path = str(tmp_path / "table.fits")
    spectra = [torch.arange(i % 4, dtype=torch.float32) for i in range(ROWS)]
    torchfits.table.write(path, {"ID": torch.arange(ROWS), "V": spectra})
    want = [{"ID": torch.tensor(i), "V": spectra[i]} for i in range(ROWS)]
    padded = functools.partial(fits_collate_fn, pad=True)
    for lazy in (False, True):
        ds = FitsTableDataset(path, return_label=False, lazy=lazy)
        _same(ds.__getitems__([3, 0, -1]), [want[3], want[0], want[-1]])
        _same(
            _batches(ds, collate_fn=padded),
            [padded(want[i : i + 3]) for i in range(0, ROWS, 3)],
        )
        with pytest.raises(ValueError):
            _batches(ds)
        fixed = FitsTableDataset(path, columns=["ID"], return_label=False, lazy=lazy)
        assert torch.cat([b["ID"] for b in _batches(fixed)]).tolist() == list(range(50))
    for size in (None, 10):
        stream = FitsTableIterableDataset(path, batch_size=7, shuffle_buffer_size=size)
        rows = sorted(stream, key=lambda row: int(row["ID"]))
        _same(rows, want)
    assert seen.count(True) == 2 * 17


def test_decoded_tables_give_the_same_batches(
    table: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TORCHFITS_CACHE_DIR", str(tmp_path / "cache"))
    for options in SELECTIONS:
        want = _one_by_one(_rows(table, **options), 6)
        for layout in ("blocks", "fits"):
            for lazy in (False, True):
                ds = FitsTableDataset(
                    table, return_label=False, cache_layout=layout, lazy=lazy, **options
                )
                _same(_batches(ds, 6), want)
            stream = FitsTableIterableDataset(
                table, batch_size=8, cache_layout=layout, **options
            )
            _same(_batches(stream, 6), want)


def test_a_table_without_columns(tmp_path: Path) -> None:
    path = tmp_path / "empty.fits"
    torchfits.table.write(str(path), {"ID": torch.arange(5)})
    raw = path.read_bytes()
    for card, value, none in (("NAXIS1", 8, 0), ("TFIELDS", 1, 0)):
        old, new = (f"{card:8}= {number:20}".encode() for number in (value, none))
        assert raw.count(old) == 1
        raw = raw.replace(old, new)
    path.write_bytes(raw)
    for ds in (
        FitsTableDataset(str(path), return_label=False),
        FitsTableDataset(str(path), return_label=False, lazy=True),
        FitsTableIterableDataset(str(path), batch_size=2),
    ):
        assert _batches(ds, 2) == [{}, {}, {}]
        assert _batches(ds, None, collate_fn=None) == [{}] * 5
