"""``FitsCutoutDataset``: windows without pixels, and batches of windows."""

from __future__ import annotations

import pytest
import torch

import torchfits
from torchfits.data import FitsCutoutDataset, make_loader


def test_float_window_that_truncates_to_no_pixel_is_refused(tmp_path):
    # The read truncates (0, 0)-(0.9, 0.9) to (0, 0)-(0, 0): ds[0] had
    # shape (1, 0, 0) instead of the construction refusing the window.
    with pytest.raises(ValueError, match="selects no pixels"):
        FitsCutoutDataset([(str(tmp_path / "x.fits"), 0, 0, 0, 0.9, 0.9)])


@pytest.mark.parametrize("compress", [None, "RICE_1"])
def test_a_batch_has_the_items_that_single_reads_have(tmp_path, compress):
    # The windows of one size in one image are read in one call.
    paths = [str(tmp_path / f"{name}.fits") for name in "ab"]
    for i, path in enumerate(paths):
        pixels = torch.arange(50 * 70, dtype=torch.int16).reshape(50, 70) + 1000 * i
        torchfits.write(path, pixels, compress=compress)
    hdu = 1 if compress else 0
    a, b = paths
    windows = [
        (a, hdu, 0, 0, 16, 16),
        (b, hdu, 5, 9, 21, 25),
        (a, hdu, 54, 34, 70, 50),
        (a, hdu, 3, 4, 11, 20),
        (a, hdu, 54.9, 3.2, 70.1, 19.9),
        (b, hdu, 60, 40, 76, 56),  # over the edge: a smaller item
        (b, hdu, 7, 7, 23, 23),
    ]
    order = [6, 0, 5, 3, 2, 1, 4, 0, -1]
    plain = FitsCutoutDataset(windows)
    seen = []
    changed = FitsCutoutDataset(
        windows, transform=lambda cutout: seen.append(cutout.shape) or cutout + 1
    )
    for dataset, more in ((plain, 0), (changed, 1)):
        batch = dataset.__getitems__(order)
        assert len(batch) == len(order)
        for index, item in zip(order, batch):
            path, _, *box = windows[index]
            want = torchfits.read_subset(path, hdu, *box).unsqueeze(0) + more
            assert item.dtype == want.dtype and torch.equal(item, want)
            assert torch.equal(dataset[index], want)
    assert len(seen) == 2 * len(order)
    with pytest.raises(IndexError):
        plain.__getitems__([0, 7])


@pytest.mark.parametrize("fill", [None, -1])
def test_a_batch_with_one_window_of_each_file(tmp_path, monkeypatch, fill):
    paths = [str(tmp_path / f"{i}.fits") for i in range(6)]
    for i, path in enumerate(paths):
        pixels = torch.arange(50 * 70, dtype=torch.int16).reshape(50, 70) + 1000 * i
        torchfits.write(path, pixels, compress="RICE_1" if i % 2 else None)
    windows = [(path, i % 2, 8 * i, 4 * i, 16 + 2 * i) for i, path in enumerate(paths)]
    # These two reach over an edge, and with a fill, one has a corner outside.
    windows += [(paths[0], 0, 60, 45, 17), (paths[3], 1, 69, 0, 3)]
    if fill is not None:
        windows.append((paths[2], 0, -4, -5, 8))
    dataset = FitsCutoutDataset(windows, fill=fill)
    order = [3, 0, *range(4, len(windows)), 2, 1]
    want = [dataset[i] for i in order]

    alone = []
    read_one = FitsCutoutDataset.__getitem__
    monkeypatch.setattr(
        FitsCutoutDataset,
        "__getitem__",
        lambda self, i: alone.append(i) or read_one(self, i),
    )
    batch = dataset.__getitems__(order)
    for item, one in zip(batch, want, strict=True):
        assert item.dtype == one.dtype and torch.equal(item, one)
    # All are read at the same time, apart from those that need the fill.
    assert alone == ([] if fill is None else [6, 7, 8])

    windows.append((str(tmp_path / "missing.fits"), 0, 0, 0, 4))
    dataset = FitsCutoutDataset(windows, fill=fill)
    with pytest.raises(FileNotFoundError, match="missing.fits"):
        dataset.__getitems__([0, len(windows) - 1, 2])


def test_a_fill_that_an_image_cannot_hold_fails_in_every_batch(tmp_path):
    # Not only in those with a window that reaches over an edge.
    paths = [str(tmp_path / f"{i}.fits") for i in range(3)]
    for path, dtype in zip(paths, (torch.float32, torch.float64, torch.int16)):
        torchfits.write(path, torch.ones(20, 20, dtype=dtype))
    dataset = FitsCutoutDataset(
        [(path, 0, 2, 2, 5) for path in paths], fill=float("nan")
    )
    assert [item.shape for item in dataset.__getitems__([1, 0])] == [(1, 5, 5)] * 2
    for read in (lambda: dataset[2], lambda: dataset.__getitems__([0, 1, 2])):
        with pytest.raises(ValueError, match="fill=nan does not fit .* torch.int16"):
            read()


def test_a_batch_uses_an_item_that_a_subclass_defines(tmp_path):
    path = str(tmp_path / "x.fits")
    torchfits.write(path, torch.zeros(20, 20))

    class Numbered(FitsCutoutDataset):
        def __getitem__(self, idx):
            return idx, super().__getitem__(idx)

    batch = Numbered([(path, 0, i, 0, i + 4, 4) for i in range(5)]).__getitems__([3, 1])
    assert [number for number, _ in batch] == [3, 1]


@pytest.mark.parametrize("compress", [None, "RICE_1"])
def test_fill_keeps_the_size_of_windows_over_every_edge(tmp_path, compress):
    path = str(tmp_path / "a.fits")
    pixels = torch.arange(1, 50 * 70 + 1, dtype=torch.int16).reshape(50, 70)
    torchfits.write(path, pixels, compress=compress)
    hdu = 1 if compress else 0
    corners = [(20, 9), (-5, 3), (60, 40), (-3, 45), (200, 0), (7, -16)]
    dataset = FitsCutoutDataset([(path, hdu, x, y, 16) for x, y in corners], fill=-1)

    padded = torch.full((50 + 400, 70 + 400), -1, dtype=torch.int16)
    padded[200:250, 200:270] = pixels
    want = [padded[None, 200 + y : 216 + y, 200 + x : 216 + x] for x, y in corners]
    assert all(torch.equal(dataset[i], want[i]) for i in range(6))
    batch = next(iter(make_loader(dataset, batch_size=6, shuffle=False)))
    assert torch.equal(batch, torch.stack(want))


def test_without_fill_a_negative_corner_is_refused(tmp_path):
    with pytest.raises(ValueError, match="pass fill="):
        FitsCutoutDataset([(str(tmp_path / "a.fits"), 0, -1, 0, 16)])
