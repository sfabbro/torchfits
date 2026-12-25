"""``FitsCutoutDataset``: windows without pixels, and batches of windows."""

from __future__ import annotations

import pytest
import torch

import torchfits
from torchfits.data import FitsCutoutDataset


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


def test_a_batch_uses_an_item_that_a_subclass_defines(tmp_path):
    path = str(tmp_path / "x.fits")
    torchfits.write(path, torch.zeros(20, 20))

    class Numbered(FitsCutoutDataset):
        def __getitem__(self, idx):
            return idx, super().__getitem__(idx)

    batch = Numbered([(path, 0, i, 0, i + 4, 4) for i in range(5)]).__getitems__([3, 1])
    assert [number for number, _ in batch] == [3, 1]
