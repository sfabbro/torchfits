"""The names of files that the datasets take: strings, paths, patterns and extensions.

A ``pathlib.Path`` failed with ``'PosixPath' object has no attribute 'lower'`` at the first
item, and a pattern that no file matches made a dataset with one item, whose error came in
a worker after the model was built.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
import torchfits
from torchfits import data, table


@pytest.fixture
def folder(tmp_path):
    for number in range(3):
        hdus = [
            torchfits.TensorHDU(torch.full((8, 8), 10.0 * number)),
            torchfits.TensorHDU(
                torch.full((8, 8), 10.0 * number + 1), header={"EXTNAME": "SCI"}
            ),
        ]
        torchfits.HDUList(hdus).write(tmp_path / f"im{number}.fits")
        torchfits.write(tmp_path / f"cube{number}.fits", torch.ones(2, 8, 8) * number)
        torchfits.write(tmp_path / f"line{number}.fits", torch.ones(8) * number)
    table.write(tmp_path / "rows.fits", {"A": [5, 6]})
    return tmp_path


def _bands(names, **options):
    return data.FitsMultiBandDataset(names, [data.Band("g", 0)], **options)


def _staged(names, **options):
    return data.FitsStagedCutoutIterableDataset(
        names, cutouts_per_file=1, cutout_size=4, **options
    )


IMAGES = {
    "FitsTensorDataset": (data.FitsTensorDataset, "im"),
    "FitsImageDataset": (data.FitsImageDataset, "im"),
    "FitsCubeDataset": (data.FitsCubeDataset, "cube"),
    "FitsTensorIterableDataset": (data.FitsTensorIterableDataset, "im"),
    "FitsImageIterableDataset": (data.FitsImageIterableDataset, "im"),
    "FitsCubeIterableDataset": (data.FitsCubeIterableDataset, "cube"),
    "FitsSpectrumDataset": (data.FitsSpectrumDataset, "line"),
    "FitsSpectrumIterableDataset": (data.FitsSpectrumIterableDataset, "line"),
    "FitsStagedCutoutIterableDataset": (_staged, "im"),
    "FitsMultiBandDataset": (_bands, "im"),
}


def _tensors(item):
    if isinstance(item, torch.Tensor):
        return [item]
    items = item.values() if isinstance(item, dict) else item
    if not isinstance(items, (list, tuple, type({}.values()))):
        return []
    return [tensor for one in items for tensor in _tensors(one)]


def _numbers(dataset):
    """The first pixel of each item."""
    is_stream = isinstance(dataset, torch.utils.data.IterableDataset)
    items = dataset if is_stream else (dataset[i] for i in range(len(dataset)))
    return [float(_tensors(item)[0].flatten()[0]) for item in items]


@pytest.mark.parametrize("name", IMAGES)
def test_paths_and_patterns(folder, name):
    make, kind = IMAGES[name]
    step = 10.0 if kind == "im" else 1.0
    files = [folder / f"{kind}{number}.fits" for number in range(3)]
    wanted = [0.0, step, 2 * step]
    assert _numbers(make([str(file) for file in files])) == wanted
    assert _numbers(make(files)) == wanted
    assert _numbers(make(files[1])) == [step]
    for pattern in (folder / f"{kind}*.fits", str(folder / f"{kind}?.fits")):
        assert _numbers(make(pattern)) == wanted


@pytest.mark.parametrize("name", IMAGES)
def test_a_pattern_without_a_file_is_an_error_at_once(folder, name):
    make = IMAGES[name][0]
    for pattern in ("no-such-folder/*.fits", folder / "*.fit"):
        with pytest.raises(FileNotFoundError, match=r"no file matches .*\*\.fit"):
            make(pattern)
    with pytest.raises(ValueError, match="empty"):
        make([])


def test_an_extension_behind_a_name_or_a_pattern(folder):
    for names in (folder / "im*.fits[SCI]", str(folder / "im?.fits[1]")):
        assert _numbers(data.FitsImageDataset(names)) == [1.0, 11.0, 21.0]
    with pytest.raises(FileNotFoundError, match=r"no file matches .*\*\.fit$"):
        data.FitsImageDataset(folder / "*.fit[1]")
    one = data.FitsImageDataset(f"{folder / 'im2.fits'}[1]")
    assert _numbers(one) == [21.0]
    # A section is one of the image.
    part = data.FitsImageDataset(f"{folder / 'im2.fits'}[1:3,1:2]")[0]
    assert _tensors(part)[0].shape[-2:] == (2, 3)


def test_a_name_can_look_like_a_pattern(folder):
    odd = folder / "im[0-1].fits"
    # Two files match this, as long as no file has the name itself.
    assert _numbers(data.FitsImageDataset(odd)) == [0.0, 10.0]
    torchfits.write(odd, torch.full((2, 2), 99.0))
    assert _numbers(data.FitsImageDataset(odd)) == [99.0]
    assert _numbers(data.FitsImageDataset(str(odd))) == [99.0]


def test_a_file_that_comes_later(folder):
    """A plain name says nothing about when the file has to be there."""
    dataset = data.FitsImageDataset(folder / "later.fits")
    with pytest.raises(FileNotFoundError):
        dataset[0]
    torchfits.write(folder / "later.fits", torch.full((2, 2), 3.0))
    assert _numbers(dataset) == [3.0]


def test_tables_and_cutouts_take_paths(folder, monkeypatch):
    rows = folder / "rows.fits"
    for lazy in (False, True):
        assert int(data.FitsTableDataset(rows, lazy=lazy)[1][0]["A"]) == 6
    stream = data.FitsTableIterableDataset(rows)
    assert [int(row["A"]) for row in stream] == [5, 6]
    image = folder / "im1.fits"
    cutouts = [(image, 0, 0, 0, 2), (image, ("SCI", 1), 0, 0, 2, 2)]
    dataset = data.FitsCutoutDataset(cutouts)
    assert _numbers(dataset) == [10.0, 11.0]
    assert dataset.files == [str(image)]
    assert [float(item.flatten()[0]) for item in dataset.__getitems__([1, 0])] == [
        11.0,
        10.0,
    ]
    sample = {"a": folder / "im0.fits", "b": folder / "im2.fits"}
    bands = [data.Band("g", 0, file="a"), data.Band("r", 0, file="b")]
    flux = _tensors(data.FitsMultiBandDataset([sample], bands)[0])[0]
    assert flux[:, 0, 0].tolist() == [0.0, 20.0]
    monkeypatch.setenv("HOME", str(folder))
    if os.name != "nt":
        assert _numbers(data.FitsImageDataset(Path("~/im*.fits"))) == [0.0, 10.0, 20.0]
        assert _numbers(data.FitsCutoutDataset([("~/im1.fits", 0, 0, 0, 2)])) == [10.0]
        assert int(data.FitsTableDataset("~/rows.fits")[0][0]["A"]) == 5
