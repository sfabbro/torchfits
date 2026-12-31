"""The same numbers arrive on a GPU as on the CPU, whatever call brings them there.

Without a GPU, the CPU takes its place, so that these tests always run. With one, they
also look for a copy that is still on its way while the memory that it comes from
already gets the next image.
"""

from __future__ import annotations

import contextlib
import os
import threading

import pytest
import torch

import torchfits
from torchfits import table
from torchfits.data import (
    DevicePrefetcher,
    FitsImageDataset,
    FitsImageIterableDataset,
    make_loader,
)

if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

KINDS = [torch.uint8, torch.int16, torch.int32, torch.float32, torch.float64]


def _numbers(kind, shape, seed=0):
    random = torch.Generator().manual_seed(seed)
    if kind.is_floating_point:
        return torch.randn(shape, dtype=kind, generator=random)
    most = min(torch.iinfo(kind).max, 30_000)
    return torch.randint(0, most, shape, generator=random).to(kind)


def _check(found, expected):
    assert found.device.type == DEVICE
    assert found.dtype == expected.dtype
    assert torch.equal(found.cpu(), expected)


@pytest.fixture(params=KINDS, ids=lambda kind: str(kind).removeprefix("torch."))
def kind(request):
    if DEVICE == "mps" and request.param == torch.float64:
        pytest.skip("MPS has no numbers of 64 bits")
    return request.param


@pytest.mark.parametrize("compress", [False, True], ids=["plain", "compressed"])
def test_every_way_to_read_an_image(tmp_path, kind, compress):
    path = str(tmp_path / "image.fits")
    torchfits.write(path, _numbers(kind, (300, 200)), compress=compress)
    hdu = 1 if compress else 0
    expected = torchfits.read_tensor(path, hdu=hdu)
    _check(torchfits.read(path, hdu=hdu, device=DEVICE), expected)
    _check(torchfits.read_tensor(path, hdu=hdu, device=DEVICE), expected)
    _check(torchfits.read_hdus(path, [hdu], device=DEVICE)[0], expected)
    for one in torchfits.read_batch([path] * 3, hdu=hdu, device=DEVICE):
        _check(one, expected)
    with torchfits.open(path) as hdus:
        _check(hdus[hdu].to_tensor(DEVICE), expected)
    with torchfits.open_subset_reader(path, hdu, device=DEVICE) as reader:
        _check(reader(20, 30, 84, 94), expected[30:94, 20:84])
    corners = [(0, 0), (20, 30), (136, 236)]
    boxes = torch.stack([expected[y : y + 64, x : x + 64] for x, y in corners])
    _check(torchfits.read_cutouts(path, hdu, corners, 64, device=DEVICE), boxes)


def test_scaled_integers(tmp_path):
    path = str(tmp_path / "scaled.fits")
    header = {"BSCALE": 0.25, "BZERO": 100.0}
    torchfits.write(path, _numbers(torch.int16, (128, 128)), header=header)
    expected = torchfits.read_tensor(path)
    for on_device in (True, False):
        found = torchfits.read(path, device=DEVICE, scale_on_device=on_device)
        assert found.device.type == DEVICE
        torch.testing.assert_close(found.cpu(), expected)


@pytest.mark.parametrize("rows", [5_000, 300_000])
def test_every_way_to_read_a_table(tmp_path, rows):
    """A large one goes to a GPU while other rows are read."""
    path = str(tmp_path / "table.fits")
    columns = {
        "ID": _numbers(torch.int32, (rows,)),
        "FLUX": _numbers(torch.float32, (rows,), 1),
        "COLOURS": _numbers(torch.float32, (rows, 4), 2),
        "GOOD": _numbers(torch.uint8, (rows,), 3) > 100,
    }
    torchfits.write(path, columns)
    expected = table.read_torch(path)
    assert set(expected) == set(columns)
    found = table.read_torch(path, device=DEVICE)
    for name in columns:
        _check(found[name], expected[name])
    size = rows // 7 - 14
    for pinned in {False, DEVICE == "cuda"}:
        parts = list(
            table.scan_torch(path, batch_size=size, device=DEVICE, pin_memory=pinned)
        )
        for name in columns:
            _check(torch.cat([part[name] for part in parts]), expected[name])


@pytest.fixture
def many(tmp_path):
    """Images of 1 MB, so that each gets the memory that the one before it had."""
    images = [_numbers(torch.float32, (512, 512), seed) for seed in range(24)]
    paths = [str(tmp_path / f"{i:02}.fits") for i in range(len(images))]
    for path, image in zip(paths, images):
        torchfits.write(path, image)
    return paths, images


@pytest.mark.parametrize("way", ["by torchfits", "by PyTorch", "from pinned memory"])
def test_no_image_gets_the_memory_of_a_copy_that_is_on_its_way(many, way):
    paths, images = many
    if way == "from pinned memory" and DEVICE != "cuda":
        pytest.skip("only CUDA has pinned memory")
    if way == "by PyTorch" and DEVICE == "mps":
        pytest.skip("PyTorch 2.12 does not hold the memory that MPS copies from")
    found = []
    for path in paths * 3:
        if way == "by torchfits":
            found.append(torchfits.read_tensor(path, device=DEVICE))
            continue
        image = torchfits.read_tensor(path)
        if way == "from pinned memory":
            image = image.pin_memory()
        found.append(image.to(DEVICE, non_blocking=True))
        del image
    for one, expected in zip(found, images * 3):
        _check(one, expected)


def test_a_result_in_memory_that_the_gpu_can_read(many):
    paths, images = many
    out = torch.empty((1, 512, 512), pin_memory=DEVICE == "cuda")
    for path, expected in zip(paths, images):
        with open(path, "rb") as file:
            os.fsync(file.fileno())
            if hasattr(os, "posix_fadvise"):  # the disk has to bring it
                os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        found = torchfits.read_cutouts(path, 0, [(0, 0)], 512, out=out)
        assert found.data_ptr() == out.data_ptr()
        _check(out.to(DEVICE), expected[None])


def test_a_loader_and_its_prefetcher(many):
    paths, images = many
    data = FitsImageDataset(paths)
    loaders = [
        make_loader(data, batch_size=5, shuffle=False, device=DEVICE),
        make_loader(data, batch_size=5, shuffle=False, device=DEVICE, num_workers=2),
        DevicePrefetcher(
            make_loader(data, batch_size=5, shuffle=False, num_workers=0),
            DEVICE,
            depth=3,
        ),
    ]
    for loader in loaders:
        batches = [b[0] if isinstance(b, (tuple, list)) else b for b in loader]
        _check(torch.cat(batches).squeeze(1), torch.stack(images))


@contextlib.contextmanager
def _a_busy_gpu():
    """Another thread keeps the GPU at work, so that copies have to wait for their turn."""
    done = threading.Event()
    # A worker of the loader that is forked while a thread draws random numbers waits for
    # ever: it gets their lock as it is, and PyTorch wants it to set the seed.
    random_numbers = torch.randn(1024, 1024, device=DEVICE)

    def work():
        numbers = random_numbers
        other = torch.cuda.Stream() if DEVICE == "cuda" else None
        with torch.cuda.stream(other):
            while not done.is_set():
                for _ in range(20):
                    numbers = torch.nn.functional.normalize(numbers @ numbers)
                numbers.sum().item()

    thread = threading.Thread(target=work)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()


@pytest.mark.parametrize("start", ["fork", "spawn"])
@pytest.mark.parametrize("kind", [FitsImageDataset, FitsImageIterableDataset])
def test_workers_while_the_gpu_is_busy(many, kind, start):
    paths, images = many
    order = {"shuffle": False} if kind is FitsImageDataset else {}
    loader = make_loader(
        kind(paths),
        batch_size=5,
        num_workers=2,
        multiprocessing_context=start,
        device=DEVICE,
        **order,
    )
    expected = {image[0, 0].item(): image for image in images}
    with _a_busy_gpu():
        batches = [b[0] if isinstance(b, (tuple, list)) else b for b in loader]
    found = torch.cat(batches).squeeze(1)
    assert len(found) == len(images)
    assert {image[0, 0].item() for image in found} == set(expected)
    for image in found:
        _check(image, expected[image[0, 0].item()])
