"""No two workers or ranks draw the same random numbers."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from torch.utils.data import DataLoader

import torchfits
from torchfits.data import (
    FitsImageIterableDataset,
    FitsStagedCutoutIterableDataset,
    FitsTableIterableDataset,
)


@pytest.fixture(scope="module")
def mosaic(tmp_path_factory) -> str:
    """Each pixel holds its own number."""
    path = str(tmp_path_factory.mktemp("mosaic") / "mosaic.fits")
    torchfits.write(path, torch.arange(2000 * 2000, dtype=torch.int32).view(2000, 2000))
    return path


def corners(
    path: str, workers: int, epochs: int, *, seed: int = 0, **more: Any
) -> list[list[int]]:
    torch.manual_seed(seed)
    data = FitsStagedCutoutIterableDataset(
        [path] * 8, cutouts_per_file=5, cutout_size=8, **more
    )
    again = {"persistent_workers": True} if workers and seed % 2 else {}
    loader = DataLoader(data, batch_size=None, num_workers=workers, **again)
    return [[int(cut[0, 0, 0]) for cut in loader] for _ in range(epochs)]


@pytest.mark.parametrize("workers", [0, 2, 4])
@pytest.mark.parametrize("seed", [0, 1])
def test_every_cutout_is_another_one(mosaic: str, workers: int, seed: int) -> None:
    """Of 2 workers, both often drew the same windows, and of 4 workers two did so in
    every epoch."""
    found = corners(mosaic, workers, 4, seed=seed)
    assert [len(epoch) for epoch in found] == [40] * 4
    together = [corner for epoch in found for corner in epoch]
    assert len(set(together)) == len(together)
    assert corners(mosaic, workers, 4, seed=seed) == found


@pytest.mark.parametrize("workers", [0, 2])
def test_every_rank_draws_its_own(mosaic: str, workers: int) -> None:
    """They all begin with the same ``torch.manual_seed``."""
    together = [
        corner
        for rank in range(3)
        for epoch in corners(mosaic, workers, 2, rank=rank, world_size=3)
        for corner in epoch
    ]
    assert len(together) == 2 * 8 * 5
    assert len(set(together)) == len(together)


def test_every_rank_and_epoch_has_another_order(tmp_path) -> None:
    path = str(tmp_path / "t.fits")
    torchfits.table.write(path, {"A": torch.arange(4000)})
    files = []
    for n in range(64):
        files.append(str(tmp_path / f"{n}.fits"))
        torchfits.write(files[-1], torch.full((1, 1), n))

    def orders(rank: int) -> list[tuple[int, ...]]:
        torch.manual_seed(11)
        place: dict[str, Any] = {"rank": rank, "world_size": 2}
        rows = FitsTableIterableDataset(path, shuffle_buffer_size=1000, **place)
        images = FitsImageIterableDataset(files, shuffle=True, **place)
        found = []
        for _ in range(2):
            values = torch.cat([batch["A"].reshape(-1) for batch in rows])
            # By where they are in the part of this rank.
            found.append(tuple(values.argsort().tolist()))
            shown = [int(item[0] if type(item) is tuple else item) for item in images]
            found.append(tuple(torch.tensor(shown).argsort().tolist()))
        return found

    first, other = orders(0), orders(1)
    assert first == orders(0)
    assert len(set(first + other)) == 8
