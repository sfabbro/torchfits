"""What ``FitsTableDataset`` gives a subclass and a transform.

A loader gathers the rows of a batch at once. That went past the ``__getitem__``
of a subclass. A cell with several numbers was a view of the table, so a transform
that changed its row in place changed the table, more with every epoch.
"""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader

import torchfits
from torchfits.data import FitsTableDataset, fits_collate_fn


@pytest.fixture
def path(tmp_path):
    path = tmp_path / "t.fits"
    torchfits.table.write(path, {"A": torch.arange(4.0), "V": torch.zeros(4, 2)})
    return path


@pytest.mark.parametrize("collate", [None, fits_collate_fn])
def test_a_loader_reads_through_getitem(path, collate):
    class Shifted(FitsTableDataset):
        def __getitem__(self, idx):
            return super().__getitem__(idx)["A"] + 100

    dataset = Shifted(path, return_label=False)
    (batch,) = DataLoader(dataset, batch_size=4, collate_fn=collate)
    assert batch.tolist() == [100, 101, 102, 103]


@pytest.mark.parametrize("lazy", [False, True])
def test_a_transform_may_change_its_row(path, lazy):
    def shift(row):
        row["V"] += 1
        row["A"] += 1
        return row

    dataset = FitsTableDataset(path, transform=shift, return_label=False, lazy=lazy)
    for _ in range(3):
        (batch,) = DataLoader(dataset, batch_size=4)
        assert batch["V"].eq(1).all() and batch["A"].tolist() == [1, 2, 3, 4]
