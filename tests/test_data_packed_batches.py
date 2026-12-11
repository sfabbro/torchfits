"""Batches that leave DataLoader workers through shared memory.

``make_loader(..., device=..., num_workers > 0)`` packs each batch's small
tensors into one shared-memory buffer in the worker, and its DevicePrefetcher
rebuilds the batch from views of it; ``fits_collate_fn`` stacks a large
tensor straight into shared memory. The batch a training loop sees must be
the batch the collate built.
"""

from __future__ import annotations

import collections
import pickle

import pytest
import torch
from multiprocessing.reduction import ForkingPickler

import torch.multiprocessing  # noqa: F401  registers the tensor reductions

import torchfits
from torchfits.data import (
    DevicePrefetcher,
    FitsImageDataset,
    FitsTableDataset,
    FitsTableIterableDataset,
    make_loader,
)
from torchfits.data import collate
from torchfits.data._packed import PackedBatch, PackingCollate, pack_batch
from torchfits.hdu import HDUList, TableHDU, TensorHDU

Pair = collections.namedtuple("Pair", "x y")


def _same(a, b):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor)
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert type(a) is type(b) and list(a) == list(b)
        for k in a:
            _same(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b)
        for x, y in zip(a, b):
            _same(x, y)
    else:
        assert a == b


def _mixed_batch():
    g = torch.Generator().manual_seed(3)
    return {
        "f32": torch.randn(1024, generator=g),
        "i64": torch.randint(-5, 5, (1024,), generator=g),
        "mask": torch.rand(1024, generator=g) > 0.5,
        "half": torch.randn(7, 3, generator=g).half(),
        "cplx": torch.randn(5, dtype=torch.complex64, generator=g),
        "scalar": torch.tensor(2.5, dtype=torch.float64),
        "big": torch.randn(512, 1024, generator=g),  # 2 MiB: not packed
        "strided": torch.arange(40.0).reshape(5, 8).t(),  # not packed
        "empty": torch.empty(0, 3),
        "pair": Pair(torch.ones(3, dtype=torch.int16), [torch.zeros(2), "name"]),
        "label": "survey",
    }


def test_a_batch_comes_back_as_it_was_built():
    batch = _mixed_batch()
    packed = pack_batch(batch)
    assert type(packed) is PackedBatch
    out = packed.unpack()
    _same(batch, out)
    # The small tensors are views of one buffer; the others are untouched.
    small = ["f32", "i64", "mask", "half", "cplx", "scalar"]
    storages = {out[k].untyped_storage().data_ptr() for k in small}
    assert storages == {packed.buffer.untyped_storage().data_ptr()}
    assert out["big"] is batch["big"] and out["strided"] is batch["strided"]


def test_a_packed_batch_survives_the_worker_pickler():
    batch = _mixed_batch()
    data = ForkingPickler.dumps(pack_batch(batch))
    _same(batch, pickle.loads(bytes(data)).unpack())


@pytest.mark.skipif(not hasattr(torch, "uint4"), reason="torch without uint4")
def test_a_uint4_tensor_packs_by_its_bytes():
    # uint4 has no copy kernel: pack_batch raised "copy_kernel not
    # implemented for UInt4" on a batch the pickler round-trips.
    u = torch.tensor([1, 2, 3, 15], dtype=torch.uint8).view(torch.uint4)
    batch = {"u": u, "v": torch.arange(4, dtype=torch.int32)}
    out = pack_batch(batch).unpack()
    assert out["u"].dtype == torch.uint4
    assert out["u"].view(torch.uint8).tolist() == [1, 2, 3, 15]
    assert out["v"].tolist() == [0, 1, 2, 3]


def test_batches_with_fewer_than_two_small_tensors_stay_as_they_are():
    one = (torch.randn(512, 1024), torch.arange(8))
    assert pack_batch(one) is one
    assert pack_batch({"x": torch.randn(4)}) is not None
    assert type(pack_batch({"x": torch.randn(4)})) is dict


def test_the_collate_packs_only_in_a_worker():
    collate = PackingCollate(lambda rows: {"a": torch.ones(3), "b": torch.zeros(3)})
    out = collate([0])
    assert type(out) is dict  # this process is not a DataLoader worker


def test_a_device_copy_of_the_buffer_unpacks():
    batch = _mixed_batch()
    packed = pack_batch(batch)
    copy = packed.buffer.clone()
    out = packed.unpack(copy)
    _same(batch, out)
    assert out["f32"].untyped_storage().data_ptr() == copy.untyped_storage().data_ptr()


def _catalog(tmp_path, n=5000):
    g = torch.Generator().manual_seed(5)
    cols = {
        "MAG": torch.randn(n, generator=g) + 20,
        "ERR": torch.rand(n, generator=g),
        "ID": torch.arange(n, dtype=torch.int64),
        "FLAG": torch.rand(n, generator=g) > 0.3,
    }
    path = str(tmp_path / "cat.fits")
    HDUList([TensorHDU(torch.empty(0)), TableHDU(cols)]).write(path, overwrite=True)
    return path


def _batches(loader):
    return [b for b in loader]


def test_worker_batches_equal_in_process_batches(tmp_path):
    path = _catalog(tmp_path)
    ds = FitsTableDataset(path, where="MAG < 20.5", return_label=False)
    kw = dict(batch_size=256, seed=4, device="cpu", drop_last=False)
    want = _batches(make_loader(ds, num_workers=0, **kw))
    got = _batches(make_loader(ds, num_workers=2, **kw))
    assert len(got) == len(want)
    for a, b in zip(want, got):
        _same(a, b)
        # Packed in the worker: every column is a view of one buffer.
        assert len({v.untyped_storage().data_ptr() for v in b.values()}) == 1


def test_iterable_chunks_from_workers_equal_in_process_chunks(tmp_path):
    path = _catalog(tmp_path)
    ds = FitsTableIterableDataset(
        path, where="ERR < 0.8", batch_size=300, as_batches=True
    )
    want = _batches(make_loader(ds, batch_size=None, num_workers=0, device="cpu"))
    got = _batches(make_loader(ds, batch_size=None, num_workers=2, device="cpu"))
    assert any(isinstance(b, dict) and len(b) == 4 for b in got)

    def rows(chunks):
        # Each worker scans its own row range: compare rows, not chunks.
        cols = {k: torch.cat([c[k] for c in chunks]) for k in chunks[0]}
        order = torch.argsort(cols["ID"])
        return {k: v[order] for k, v in cols.items()}

    _same(rows(want), rows(got))


def test_a_loader_without_device_is_left_alone(tmp_path):
    ds = FitsTableDataset(_catalog(tmp_path), return_label=False)
    loader = make_loader(ds, batch_size=64, num_workers=2)
    assert not isinstance(loader.collate_fn, PackingCollate)
    batch = next(iter(loader))
    assert len({v.untyped_storage().data_ptr() for v in batch.values()}) == 4


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_packed_batches_reach_mps(tmp_path):
    ds = FitsTableDataset(_catalog(tmp_path), return_label=False)
    kw = dict(batch_size=128, seed=2, drop_last=True)
    host = _batches(make_loader(ds, num_workers=0, **kw))
    dev = _batches(make_loader(ds, num_workers=2, device="mps", **kw))
    for a, b in zip(host, dev):
        assert all(v.device.type == "mps" for v in b.values())
        _same(a, {k: v.cpu() for k, v in b.items()})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_packed_batches_reach_cuda_as_views_of_one_copy(tmp_path):
    ds = FitsTableDataset(_catalog(tmp_path), return_label=False)
    kw = dict(batch_size=128, seed=2, drop_last=True)
    host = _batches(make_loader(ds, num_workers=0, **kw))
    dev = _batches(make_loader(ds, num_workers=2, device="cuda", **kw))
    for a, b in zip(host, dev):
        assert len({v.untyped_storage().data_ptr() for v in b.values()}) == 1
        _same(a, {k: v.cpu() for k, v in b.items()})


def test_the_prefetcher_unpacks_a_packed_batch_from_any_loader():
    batch = _mixed_batch()
    out = list(DevicePrefetcher([pack_batch(batch)], "cpu"))
    _same(batch, out[0])


class _Worker:
    """What get_worker_info() returns in a DataLoader worker."""

    id = 0
    num_workers = 1


def test_large_worker_stacks_are_built_in_shared_memory(monkeypatch):
    g = torch.Generator().manual_seed(8)
    cutouts = [torch.randn(3, 128, 128, generator=g) for _ in range(8)]  # 1.5 MiB
    small = [torch.randn(4, generator=g) for _ in range(8)]
    ragged = [torch.randn(3, 100 + i, 128, generator=g) for i in range(8)]
    assert not collate._stack(cutouts).is_shared()

    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: _Worker())
    out = collate._stack(cutouts)
    assert out.is_shared() and torch.equal(out, torch.stack(cutouts))
    assert not collate._stack(small).is_shared()  # packed later instead

    padded, sizes = collate._pad_stack(ragged, -1.0, "flux")
    assert padded.is_shared() and padded.shape == (8, 3, 107, 128)
    assert sizes == [tuple(v.shape) for v in ragged]
    for i, v in enumerate(ragged):
        n = v.shape[1]
        assert torch.equal(padded[i, :, :n], v)
        assert bool((padded[i, :, n:] == -1.0).all())


def test_large_image_batches_from_workers_equal_in_process_batches(tmp_path):
    paths = []
    for i in range(48):
        path = str(tmp_path / f"cut{i}.fits")
        image = torch.arange(64 * 96, dtype=torch.float32).reshape(64, 96) + i
        torchfits.write(path, image, overwrite=True)
        paths.append(path)
    ds = FitsImageDataset(paths)
    kw = dict(batch_size=16, seed=6, drop_last=False)  # 384 KiB batches
    want = _batches(make_loader(ds, num_workers=0, **kw))
    got = _batches(make_loader(ds, num_workers=2, **kw))
    assert len(got) == len(want) == 3
    for a, b in zip(want, got):
        _same(a, b)
