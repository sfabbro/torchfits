"""Every device that PyTorch knows is one for torchfits. ``meta``, which needs no
hardware, stands for those that are not there."""

import pytest
import torch

import torchfits
from torchfits import data
from torchfits._io_engine import device as _device


@pytest.fixture(scope="module")
def image(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("device") / "image.fits")
    torchfits.write(path, torch.arange(600.0).reshape(20, 30))
    return path


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("device") / "table.fits")
    torchfits.table.write(path, {"A": torch.arange(9), "B": torch.rand(9, 3)})
    return path


READS = {
    "read": lambda image, _, device: torchfits.read(image, device=device),
    "tensor": lambda image, _, device: torchfits.read_tensor(image, device=device),
    "files": lambda image, _, device: torchfits.read([image] * 2, device=device)[1],
    "HDUs": lambda image, _, device: torchfits.read(image, [0, 0], device=device)[1],
    "cutout": lambda image, _, device: torchfits.open_subset_reader(
        image, 0, device
    ).read_subset(1, 1, 5, 5),
    "cutouts": lambda image, _, device: torchfits.read_cutouts(
        image, 0, [(1, 1), (3, 4)], 5, device=device
    ),
    "open": lambda image, _, device: torchfits.open(image)[0].to_tensor(device),
    "table": lambda _, table, device: torchfits.read(table, device=device)["A"],
    "read_torch": lambda _, table, device: torchfits.table.read_torch(
        table, device=device
    )["B"],
    "images": lambda image, _, device: data.FitsImageDataset([image], device=device)[0][
        0
    ],
    "rows": lambda _, table, device: data.FitsTableDataset(
        table, columns=["B"], device=device
    )[1][0]["B"],
}


def test_what_does_not_wait_for_a_copy(monkeypatch):
    """PyTorch 2.12 does not hold the memory that MPS copies from, which got other numbers
    before they were there. And nothing says when a copy to the CPU has arrived."""
    asked = []

    def to(self, *_args, non_blocking=False, **_more):
        asked.append(non_blocking)
        return self

    monkeypatch.setattr(torch.Tensor, "to", to)
    for device, may_go_on in (("mps", False), ("mps:0", False), ("xpu", True)):
        numbers = torch.ones(3)
        _device.to_device(numbers, device, non_blocking=True)
        _device.batch_to_device([numbers], device)
        _device.batch_to_device([numbers, numbers], device)
        _device.move_table_columns({"A": numbers}, device, non_blocking=True)
        data.prefetch.batch_to({"A": [numbers, (numbers,)]}, device)
        assert len(asked) == 6 and set(asked) == {may_go_on}, device
        asked.clear()
    _device.to_device(torch.ones(3, device="meta"), "cpu", non_blocking=True)
    assert asked == [False]


THERE = [
    name
    for name in ("cuda", "mps", "xpu")
    if getattr(getattr(torch, name, None), "is_available", lambda: False)()
]


@pytest.mark.parametrize("name", READS)
def test_reads(image, table, name):
    expected = READS[name](image, table, "cpu")
    for device in ("cpu:0", torch.device("cpu")):
        found = READS[name](image, table, device)
        assert found.device.type == "cpu" and torch.equal(found, expected)
    for device in ("meta", torch.device("meta"), *THERE, *map(torch.device, THERE)):
        found = READS[name](image, table, device)
        assert found.device.type == torch.device(device).type
        assert (found.shape, found.dtype) == (expected.shape, expected.dtype)
        if found.device.type != "meta":
            assert torch.equal(found.cpu(), expected)


@pytest.mark.parametrize("name", READS)
@pytest.mark.parametrize("device", ["gpu", "", "cuda:-1", "cuda:x"])
def test_no_device(image, table, name, device):
    with pytest.raises((ValueError, RuntimeError), match="(?i)device|expected one of"):
        READS[name](image, table, device)
