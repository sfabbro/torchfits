"""Payload/padded collation, shape buckets, seeding and device prefetch."""

from __future__ import annotations

import functools

import pytest
import torch

import torchfits
from torchfits.data import (
    DevicePrefetcher,
    FitsImageDataset,
    FitsSpectrumDataset,
    ShapeBucketBatchSampler,
    fits_collate_fn,
    make_loader,
)
from torchfits.data.prefetch import batch_to
from torchfits.transforms import DataState, Payload


# ---------------------------------------------------------------------------
# collation
# ---------------------------------------------------------------------------


def test_payload_objects_collate_to_a_payload():
    samples = [
        Payload(
            flux=torch.full((2, 3), float(i)),
            ivar=torch.ones(2, 3),
            state=DataState.PHYSICAL,
            meta={"zp": torch.tensor(25.0 + i), "band": "g"},
        )
        for i in range(4)
    ]
    out = fits_collate_fn(samples)
    assert isinstance(out, Payload)
    assert out.flux.shape == (4, 2, 3) and out.ivar.shape == (4, 2, 3)
    assert out.mask is None
    assert out.state is DataState.PHYSICAL
    assert out.meta["zp"].tolist() == [25.0, 26.0, 27.0, 28.0]
    assert out.meta["band"] == ["g"] * 4


def test_payload_dict_state_is_kept_and_must_agree():
    base = {"flux": torch.zeros(5), "state": DataState.PHYSICAL}
    out = fits_collate_fn([dict(base), dict(base)])
    assert out["state"] is DataState.PHYSICAL and out["flux"].shape == (2, 5)
    other = {"flux": torch.zeros(5), "state": DataState.STORED}
    with pytest.raises(ValueError, match="disagree"):
        fits_collate_fn([dict(base), other])


def test_partial_masks_are_completed_as_valid():
    a = {"flux": torch.zeros(3), "mask": torch.tensor([True, False, True])}
    b = {"flux": torch.zeros(3)}
    out = fits_collate_fn([a, b])
    assert out["mask"].tolist() == [[True, False, True], [True, True, True]]


def test_ragged_without_pad_names_the_fix():
    with pytest.raises(ValueError, match="pad=True"):
        fits_collate_fn([torch.zeros(3), torch.zeros(4)])


def test_pad_allocates_the_promoted_dtype():
    # The pad was allocated in the first sample's int32: 3000000001 wrapped
    # to -1294967295 and the mask called it valid.
    out = fits_collate_fn(
        [
            torch.tensor([1, 2], dtype=torch.int32),
            torch.tensor([3000000001], dtype=torch.int64),
        ],
        pad=True,
    )
    assert out["flux"].dtype == torch.int64
    assert out["flux"].tolist() == [[1, 2], [3000000001, 0]]
    assert out["mask"].tolist() == [[True, True], [True, False]]


def test_a_bare_tensor_after_a_labeled_pair_is_not_split_into_a_label():
    # Row 1 of the unlabeled image became its label: [[1, 0, 0], [4, 5, 6]].
    with pytest.raises(ValueError, match="pairs and samples without a label"):
        fits_collate_fn(
            [
                (torch.tensor([10.0, 20.0, 30.0]), torch.tensor([1.0, 0.0, 0.0])),
                torch.tensor([[7.0, 8.0, 9.0], [4.0, 5.0, 6.0]]),
            ]
        )


def test_pad_tensor_samples_become_masked_payloads():
    out = fits_collate_fn([torch.ones(2, 3), torch.ones(4, 2)], pad=True, pad_value=-1)
    assert out["flux"].shape == (2, 4, 3)
    assert out["flux"][0, 2:].eq(-1).all() and out["flux"][1, :, 2:].eq(-1).all()
    assert out["mask"].sum().item() == 6 + 8
    assert out["mask"][0, :2, :3].all() and not out["mask"][0, 2:].any()
    # Same structure when nothing needed padding.
    same = fits_collate_fn([torch.ones(3), torch.ones(3)], pad=True)
    assert set(same) == {"flux", "mask"} and same["mask"].all()


def test_pad_payload_dicts_combine_masks_and_zero_ivar():
    a = {
        "flux": torch.arange(3.0),
        "ivar": torch.full((3,), 2.0),
        "mask": torch.tensor([True, False, True]),
        "wavelength": torch.arange(3.0),
    }
    b = {
        "flux": torch.arange(5.0),
        "ivar": torch.full((5,), 2.0),
        "mask": torch.ones(5, dtype=torch.bool),
        "wavelength": torch.arange(5.0),
    }
    out, labels = fits_collate_fn(
        [(a, torch.tensor(0)), (b, torch.tensor(1))], pad=True
    )
    assert labels.tolist() == [0, 1]
    assert out["mask"].tolist() == [
        [True, False, True, False, False],
        [True, True, True, True, True],
    ]
    assert out["ivar"][0].tolist() == [2.0, 2.0, 2.0, 0.0, 0.0]
    assert out["wavelength"].shape == (2, 5)


def test_pad_nested_arms_and_payload_objects():
    arms = [
        {"B": {"flux": torch.zeros(4)}, "R": {"flux": torch.zeros(6)}},
        {"B": {"flux": torch.zeros(5)}, "R": {"flux": torch.zeros(6)}},
    ]
    out = fits_collate_fn(arms, pad=True)
    assert out["B"]["flux"].shape == (2, 5) and out["B"]["mask"][0].sum() == 4
    assert out["R"]["mask"].all()
    payloads = [Payload(flux=torch.zeros(2)), Payload(flux=torch.zeros(3))]
    batch = fits_collate_fn(payloads, pad=True)
    assert isinstance(batch, Payload) and batch.mask.tolist() == [
        [True, True, False],
        [True, True, True],
    ]


def test_pad_table_rows_masks_vector_columns_only():
    rows = [
        {"x": torch.tensor(1.0), "vla": torch.arange(2)},
        {"x": torch.tensor(2.0), "vla": torch.arange(4)},
    ]
    out = fits_collate_fn(rows, pad=True)
    assert out["x"].shape == (2,) and "x_mask" not in out
    assert out["vla"].tolist() == [[0, 1, 0, 0], [0, 1, 2, 3]]
    assert out["vla_mask"].sum().item() == 6


def test_pad_refuses_rank_mismatch():
    with pytest.raises(ValueError, match="different ranks"):
        fits_collate_fn([torch.zeros(3), torch.zeros(3, 1)], pad=True)


# ---------------------------------------------------------------------------
# loader: padding, buckets, seeding
# ---------------------------------------------------------------------------


def _spectra(tmp_path, lengths):
    paths = []
    for i, n in enumerate(lengths):
        p = str(tmp_path / f"spec{i}.fits")
        torchfits.write(p, torch.arange(float(n)) + i, overwrite=True)
        paths.append(p)
    return paths


def test_make_loader_pads_variable_length_spectra(tmp_path):
    paths = _spectra(tmp_path, [5, 7, 6, 5])
    ds = FitsSpectrumDataset(paths)
    batches = list(make_loader(ds, batch_size=4, shuffle=False, pad=True))
    assert len(batches) == 1
    flux, mask = batches[0]["flux"], batches[0]["mask"]
    assert flux.shape == (4, 7)
    assert mask.sum(dim=1).tolist() == [5, 7, 6, 5]


def test_make_loader_buckets_by_shape(tmp_path):
    lengths = [5, 7, 5, 7, 7, 5, 6]
    paths = _spectra(tmp_path, lengths)
    ds = FitsSpectrumDataset(paths)
    keys = [torchfits.read_shape(p)[1] for p in paths]
    loader = make_loader(ds, batch_size=2, bucket_by=keys, seed=3)
    seen = []
    for batch in loader:
        # Never ragged, so plain stacking works and no mask is added.
        assert set(batch) == {"flux"}
        seen.append(batch["flux"].shape[1])
    assert sorted(seen) == [5, 5, 6, 7, 7]
    assert len(loader) == 5
    # Seeded: a fresh loader replays the same batch order.
    again = [
        b["flux"].shape[1]
        for b in make_loader(ds, batch_size=2, bucket_by=keys, seed=3)
    ]
    assert again == seen


def test_bucket_sampler_epochs_differ_and_replay():
    keys = [i % 3 for i in range(30)]
    s = ShapeBucketBatchSampler(keys, 4, seed=7)
    e0, e1 = list(s), list(s)
    assert e0 != e1
    assert sorted(i for b in e0 for i in b) == list(range(30))
    for batch in e0:
        assert len({keys[i] for i in batch}) == 1
    r = ShapeBucketBatchSampler(keys, 4, seed=7)
    assert list(r) == e0 and list(r) == e1
    r.set_epoch(0)
    assert list(r) == e0
    assert len(ShapeBucketBatchSampler(keys, 4, drop_last=True)) == 6
    with pytest.raises(ValueError):
        ShapeBucketBatchSampler(keys, 0)


def _images(tmp_path, n=10):
    paths = []
    for i in range(n):
        p = str(tmp_path / f"img{i}.fits")
        torchfits.write(p, torch.full((4, 4), float(i)), overwrite=True)
        paths.append(p)
    return paths


def _order(loader):
    return [int(x[:, 0, 0, 0].tolist()[j]) for x, _ in loader for j in range(len(x))]


@pytest.mark.parametrize("num_workers", [0, 2])
def test_make_loader_seed_replays_shuffle(tmp_path, num_workers):
    ds = FitsImageDataset(_images(tmp_path))
    a = _order(make_loader(ds, batch_size=3, seed=11, num_workers=num_workers))
    b = _order(make_loader(ds, batch_size=3, seed=11, num_workers=num_workers))
    c = _order(make_loader(ds, batch_size=3, seed=12, num_workers=num_workers))
    assert a == b and sorted(a) == list(range(10))
    assert a != c


def test_a_sampler_takes_the_place_of_the_shuffle(tmp_path):
    paths = [str(tmp_path / f"{i}.fits") for i in range(6)]
    for i, path in enumerate(paths):
        torchfits.write(path, torch.full((2, 2), float(i)))
    images = FitsImageDataset(paths, return_label=False)

    def order(**options):
        batches = make_loader(images, batch_size=2, **options)
        return [batch[:, 0, 0, 0].tolist() for batch in batches]

    assert order(sampler=[5, 0, 1, 4]) == [[5, 0], [1, 4]]
    assert order(batch_sampler=[[3], [1, 2]]) == [[3], [1, 2]]
    assert sorted(sum(order(sampler=None), [])) == [0, 1, 2, 3, 4, 5]


def test_make_loader_argument_errors(tmp_path):
    ds = FitsImageDataset(_images(tmp_path, 2))
    with pytest.raises(ValueError, match="device="):
        make_loader(ds, device_transform=lambda x: x)
    with pytest.raises(ValueError, match="batch_size"):
        make_loader(ds, batch_size=None, pad=True)
    with pytest.raises(ValueError, match="keys"):
        make_loader(ds, bucket_by=[1, 2, 3])


# ---------------------------------------------------------------------------
# device prefetch
# ---------------------------------------------------------------------------


def test_cpu_prefetcher_applies_device_transform_to_payload_only(tmp_path):
    ds = FitsImageDataset(_images(tmp_path, 6))
    seen = []

    def transform(x):
        seen.append(type(x))
        return x * 2

    loader = make_loader(
        ds, batch_size=4, shuffle=False, device="cpu", device_transform=transform
    )
    assert isinstance(loader, DevicePrefetcher)
    assert len(loader) == 2 and loader.batch_size == 4
    batches = list(loader)
    assert seen == [torch.Tensor, torch.Tensor]
    images, labels = batches[0]
    assert images[1, 0, 0, 0].item() == 2.0 and labels.tolist() == [0, 0, 0, 0]


def test_prefetcher_transform_sees_the_payload_of_a_default_collated_batch(tmp_path):
    from torch.utils.data import DataLoader

    ds = FitsImageDataset(_images(tmp_path, 4))
    batches = list(
        DevicePrefetcher(DataLoader(ds, batch_size=4), "cpu", transform=lambda x: x * 2)
    )
    assert len(batches) == 1 and isinstance(batches[0], list)
    images, labels = batches[0]
    assert images.shape[0] == 4 and images[1, 0, 0, 0].item() == 2.0
    assert labels.tolist() == [0, 0, 0, 0]


def test_prefetcher_iterates_all_batches_at_any_depth():
    data = [torch.full((2,), float(i)) for i in range(5)]
    for depth in (1, 3, 8):
        out = list(DevicePrefetcher(data, "cpu", depth=depth))
        assert [int(b[0]) for b in out] == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        DevicePrefetcher(data, "cpu", depth=0)


def test_batch_to_keeps_containers_and_payloads():
    payload = Payload(flux=torch.zeros(2), mask=torch.ones(2, dtype=torch.bool))
    batch = ({"a": torch.zeros(1), "b": [torch.ones(1)]}, payload, "tag")
    out = batch_to(batch, "cpu")
    assert isinstance(out, tuple) and out[2] == "tag"
    assert isinstance(out[1], Payload) and out[1].mask.dtype == torch.bool
    assert isinstance(out[0]["b"], list)


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the no-CUDA path")
def test_cuda_prefetcher_without_cuda_fails_clearly():
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        list(DevicePrefetcher([torch.zeros(1)], "cuda"))
    # Auto pin_memory stays off without CUDA, so no DataLoader warning.
    loader = make_loader([torch.zeros(1)], batch_size=1, device="cpu")
    assert loader.loader.pin_memory is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_prefetcher_overlaps_and_matches(tmp_path):  # pragma: no cover - GPU lane
    ds = FitsImageDataset(_images(tmp_path, 8))
    loader = make_loader(
        ds,
        batch_size=4,
        shuffle=False,
        device="cuda",
        device_transform=functools.partial(torch.mul, other=2),
    )
    assert loader.loader.pin_memory is True
    out = list(loader)
    assert out[0][0].is_cuda and out[0][0][1, 0, 0, 0].item() == 2.0


# ---------------------------------------------------------------------------
# batched table fetch
# ---------------------------------------------------------------------------


def _catalog(tmp_path, n=40):
    path = str(tmp_path / "cat.fits")
    torchfits.table.write(
        path,
        {
            "A": torch.arange(n, dtype=torch.float32).numpy(),
            "B": torch.arange(n, dtype=torch.int16).numpy(),
            "V": torch.arange(3 * n, dtype=torch.float64).reshape(n, 3).numpy(),
        },
        overwrite=True,
    )
    return path


@pytest.mark.parametrize("return_label", [True, False])
def test_table_batched_fetch_matches_per_row_collation(tmp_path, return_label):
    from torchfits.data import FitsTableDataset

    path = _catalog(tmp_path)
    labels = list(range(100, 137)) if return_label else None
    ds = FitsTableDataset(
        path, where="A >= 3", labels=labels, return_label=return_label
    )
    indices = [5, 0, -1, 17]
    fast = fits_collate_fn(ds.__getitems__(indices))
    slow = fits_collate_fn([ds[i] for i in indices])
    if return_label:
        (fast_cols, fast_y), (slow_cols, slow_y) = fast, slow
        assert torch.equal(fast_y, slow_y) and fast_y.dtype == torch.long
    else:
        fast_cols, slow_cols = fast, slow
    assert fast_cols.keys() == slow_cols.keys()
    for key in fast_cols:
        assert fast_cols[key].dtype == slow_cols[key].dtype
        assert torch.equal(fast_cols[key], slow_cols[key])


def test_table_batched_fetch_is_a_list_for_other_collates(tmp_path):
    import pickle

    from torch.utils.data import default_collate

    from torchfits.data import FitsTableDataset

    ds = FitsTableDataset(_catalog(tmp_path), return_label=False)
    batch = ds.__getitems__([1, 2, 3])
    assert len(batch) == 3 and batch[0]["A"].item() == 1.0
    assert [row["B"].item() for row in batch] == [1, 2, 3]
    assert torch.equal(
        default_collate(ds.__getitems__([1, 2]))["A"], torch.tensor([1.0, 2.0])
    )
    assert pickle.loads(pickle.dumps(ds.__getitems__([4])))[0]["A"].item() == 4.0
    with pytest.raises(IndexError):
        ds.__getitems__([0, 40])


def test_table_batched_fetch_through_make_loader(tmp_path):
    from torchfits.data import FitsTableDataset

    path = _catalog(tmp_path)
    ds = FitsTableDataset(path)
    got = list(make_loader(ds, batch_size=16, seed=0))
    cols = torch.cat([c["A"] for c, _ in got])
    assert sorted(cols.tolist()) == [float(i) for i in range(40)]
    assert got[0][0]["V"].shape == (16, 3)
    # Transforms and lazy mode keep the per-row path.
    lazy = FitsTableDataset(path, lazy=True, block_rows=8)
    assert isinstance(lazy.__getitems__([1, 2]), list)
    tds = FitsTableDataset(path, transform=lambda r: {"A": r["A"] * 2})
    rows = tds.__getitems__([3])
    assert rows[0][0]["A"].item() == 6.0


def test_local_dataset_skips_remote_checks_per_item(tmp_path, monkeypatch):
    from torchfits.data import datasets

    ds = FitsImageDataset(_images(tmp_path, 3))
    ds[0]
    calls = []
    monkeypatch.setattr(datasets, "is_remote_url", lambda p: calls.append(p) or False)
    for i in range(3):
        ds[i]
    assert calls == ds.files  # only each item's own path, not the whole list
    # Replacing the file list is noticed.
    calls.clear()
    ds.files = list(ds.files) + ["https://example.invalid/x.fits"]
    assert datasets._item_read_path(ds, 0) == ds.files[0]
    assert len(calls) > 1  # re-checked against the new list


def test_item_edited_to_a_remote_url_in_place_is_fetched(tmp_path, monkeypatch):
    """An entry changed in place after the first read (same list object,
    same length) is still resolved as remote, not handed to CFITSIO raw."""
    from torchfits.data import datasets

    ds = FitsImageDataset(_images(tmp_path, 3))
    ds[0]
    resolved = []

    def fake_resolve(
        path, *, prefetch_ahead=None, cache_dir=None, scope=None, quiet=False
    ):
        resolved.append(path)
        return ds.files[0]

    monkeypatch.setattr(datasets, "_local_read_path", fake_resolve)
    ds.files[1] = "vos:project/x.fits"
    ds[1]
    assert resolved == ["vos:project/x.fits"]
    ds.files[2] = "https://example.invalid/y.fits"
    assert datasets._item_read_path(ds, 2) == ds.files[0]
    assert resolved[-1] == "https://example.invalid/y.fits"


def test_table_batched_fetch_behaves_like_a_list(tmp_path):
    """The lazily gathered batch is a full list for custom collate_fns:
    copy(), reversed(), +, in, ==, index, repr and C consumers all see the
    rows (a list subclass with empty own storage showed them nothing)."""
    import copy
    import json

    from torch.utils.data import DataLoader

    from torchfits.data import FitsTableDataset

    ds = FitsTableDataset(_catalog(tmp_path), return_label=False)
    loader = DataLoader(
        ds,
        batch_size=4,
        collate_fn=lambda b: (len(b), len(b.copy()), len(list(reversed(b)))),
    )
    assert next(iter(loader)) == (4, 4, 4)

    def fresh():  # each check on a batch nothing has iterated yet
        return ds.__getitems__([0, 1, 2, 3])

    rows = list(fresh())
    first = rows[0]
    assert len(fresh().copy()) == 4
    assert len(list(reversed(fresh()))) == 4
    assert len(fresh() + []) == 4 and len([] + fresh()) == 4
    assert len(copy.copy(fresh())) == 4 and len(tuple(fresh())) == 4
    assert "'A'" in repr(fresh())
    assert json.dumps([float(r["A"]) for r in fresh()]) == "[0.0, 1.0, 2.0, 3.0]"
    assert [float(a) for a in torch.stack([r["A"] for r in fresh()])] == [0, 1, 2, 3]
    # Equality, membership and index on rows the batch itself built.
    b = fresh()
    assert b[0] is b[0] and b == list(b) and list(b) == b
    assert b[0] in b and b.index(b[0]) == 0
    assert first["A"].item() == 0.0
    assert not (fresh() == [])  # was equal to [] before materialising

    # A collate that reorders the rows before fits_collate_fn gets the
    # rows as changed, not the batch as fetched.
    batch = ds.__getitems__([0, 1, 2])
    batch.sort(key=lambda r: -float(r["A"]))
    assert torch.equal(fits_collate_fn(batch)["A"], torch.tensor([2.0, 1.0, 0.0]))
    batch = ds.__getitems__([0, 1, 2])
    batch.append(ds[5])
    assert torch.equal(fits_collate_fn(batch)["A"], torch.tensor([0.0, 1.0, 2.0, 5.0]))
