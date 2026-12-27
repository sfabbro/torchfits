"""The cube datasets select the channel / window before ``transform``.

``FitsCubeDataset`` and ``FitsCubeIterableDataset`` ran ``transform`` on
the whole cube and selected ``slice_index`` / ``spectral_slice`` from its
output, so a transform written for the item the dataset returns (one
channel, or the window) got the full cube: a per-channel normalisation
used every channel's statistics, and a shape-dependent one failed. A
companion with no spectral axis (an ivar or mask image every plane shares)
is returned whole. The streamed dataset selects before its shuffle buffer,
which holds the selected channels, not the cubes they came from. Without a
stream of somebody's own, it holds nothing but the numbers of the files.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits
from torchfits.data import FitsCubeDataset, FitsCubeIterableDataset

CUBE = torch.arange(6 * 4 * 5, dtype=torch.float32).reshape(6, 4, 5)


@pytest.fixture()
def cube(tmp_path):
    path = str(tmp_path / "cube.fits")
    torchfits.write(path, CUBE)
    return path


@pytest.fixture()
def cube_with_ivar(tmp_path):
    path = str(tmp_path / "cube_ivar.fits")
    torchfits.write(path, [CUBE, CUBE + 1000])
    return path


class Recorder:
    def __init__(self):
        self.seen = []

    def __call__(self, payload):
        self.seen.append(payload)
        if isinstance(payload, dict):
            return {k: v * 2 for k, v in payload.items()}
        return payload * 2


def _items(cls, path, **kwargs):
    if cls is FitsCubeIterableDataset:
        return list(cls(path, **kwargs))
    if "labels" not in kwargs:
        kwargs["return_label"] = False  # map-style items pair a label by default
    dataset = cls(path, **kwargs)
    return [dataset[i] for i in range(len(dataset))]


SELECTIONS = [
    ({"slice_index": 2}, CUBE[2]),
    ({"spectral_slice": (1, 4)}, CUBE[1:4]),
]


@pytest.mark.parametrize("cls", [FitsCubeDataset, FitsCubeIterableDataset])
@pytest.mark.parametrize("selection, expected", SELECTIONS, ids=["index", "window"])
def test_transform_sees_the_selected_channels(cube, cls, selection, expected):
    record = Recorder()
    (item,) = _items(cls, cube, transform=record, **selection)
    (seen,) = record.seen
    assert torch.equal(seen, expected)
    assert torch.equal(item, expected * 2)


@pytest.mark.parametrize("cls", [FitsCubeDataset, FitsCubeIterableDataset])
@pytest.mark.parametrize("selection, expected", SELECTIONS, ids=["index", "window"])
def test_transform_sees_the_selected_channels_of_every_companion(
    cube_with_ivar, cls, selection, expected
):
    record = Recorder()
    (item,) = _items(cls, cube_with_ivar, ivar_hdu=1, transform=record, **selection)
    (seen,) = record.seen
    assert torch.equal(seen["flux"], expected)
    assert torch.equal(seen["ivar"], expected + 1000)
    assert torch.equal(item["ivar"], (expected + 1000) * 2)


# A companion image every plane shares: the flux's shape without its
# spectral axis. The selection cut it like the cube, so slice_index=2
# returned the weights of image row 2 and a window those of rows 1 to 3.
IMAGE = (torch.arange(4 * 5, dtype=torch.float32).reshape(4, 5) % 3).to(torch.uint8)


@pytest.mark.parametrize("kind", ["ivar", "mask"])
@pytest.mark.parametrize("cls", [FitsCubeDataset, FitsCubeIterableDataset])
@pytest.mark.parametrize("selection, expected", SELECTIONS, ids=["index", "window"])
def test_a_companion_without_a_spectral_axis_is_not_cut(
    tmp_path, kind, cls, selection, expected
):
    path = str(tmp_path / "cube_image.fits")
    torchfits.write(path, [CUBE, IMAGE])
    (item,) = _items(cls, path, **{f"{kind}_hdu": 1}, **selection)
    assert torch.equal(item["flux"], expected)
    want = IMAGE.to(torch.bool) if kind == "mask" else IMAGE
    assert torch.equal(item[kind], want)


@pytest.mark.parametrize("cls", [FitsCubeDataset, FitsCubeIterableDataset])
def test_labels_still_follow_the_selected_item(cube, cls):
    (item,) = _items(cls, cube, slice_index=0, labels=[np.int64(7)])
    data, label = item
    assert torch.equal(data, CUBE[0]) and int(label) == 7


class _ReadsItsOwnCube(FitsCubeDataset):
    def _load(self, path, **kwargs):
        return torchfits.read(path, hdu=0)


class _PostProcessesTheCube(FitsCubeDataset):
    def _load(self, path, **kwargs):
        cube = super()._load(path, **kwargs)
        return cube - cube.mean(dim=0, keepdim=True)


class _GeneratesItsOwnCubes(FitsCubeIterableDataset):
    def _generate(self):
        for path in self.files:
            yield torchfits.read(path, hdu=0)


@pytest.mark.parametrize("selection, expected", SELECTIONS, ids=["index", "window"])
@pytest.mark.parametrize("cls", [_ReadsItsOwnCube, _GeneratesItsOwnCubes])
def test_a_subclass_reading_its_own_cube_still_gets_the_selection(
    cube, cls, selection, expected
):
    record = Recorder()
    if cls is _GeneratesItsOwnCubes:
        items = list(cls(cube, transform=record, **selection))
    else:
        items = [cls(cube, transform=record, return_label=False, **selection)[0]]
    assert torch.equal(items[0], expected * 2)
    assert torch.equal(record.seen[0], expected)


def test_a_subclass_post_processing_the_cube_sees_the_whole_cube(cube):
    dataset = _PostProcessesTheCube(cube, slice_index=2, return_label=False)
    expected = (CUBE - CUBE.mean(dim=0, keepdim=True))[2]
    assert torch.allclose(dataset[0], expected)


class _HasItsOwnStream(FitsCubeIterableDataset):
    def _generate(self):
        yield from super()._generate()


@pytest.mark.parametrize("cls", [FitsCubeIterableDataset, _HasItsOwnStream])
@pytest.mark.parametrize("transform", [None, Recorder()], ids=["none", "transform"])
def test_the_shuffle_buffer_holds_only_the_selected_channel(
    tmp_path, monkeypatch, transform, cls
):
    # The selection ran after the shuffle buffer, which then held whole
    # cubes; and a selected channel is a view that kept its cube alive there.
    import torchfits.data.datasets as datasets

    paths = []
    for i in range(4):
        paths.append(str(tmp_path / f"c{i}.fits"))
        torchfits.write(paths[-1], CUBE + i)
    held = []
    real = datasets._buffered_shuffle

    def spy(iterator, buffer_size=1000, seed=0):
        def tap():
            for item in iterator:
                held.append(item)
                yield item

        return real(tap(), buffer_size=buffer_size, seed=seed)

    monkeypatch.setattr(datasets, "_buffered_shuffle", spy)
    dataset = cls(paths, slice_index=2, shuffle_buffer_size=4, transform=transform)
    items = list(dataset)
    channel = CUBE[2].numel() * CUBE.element_size()
    if cls is FitsCubeIterableDataset:
        assert held == [0, 1, 2, 3]
    else:
        assert [t.untyped_storage().nbytes() for t in held] == [channel] * 4
    scale = 1 if transform is None else 2
    assert sorted(float(t[0, 0]) for t in items) == [
        (float(CUBE[2, 0, 0]) + i) * scale for i in range(4)
    ]
