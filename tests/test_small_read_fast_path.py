"""Repeated small reads replay a resolved plan instead of full dispatch."""

from __future__ import annotations

import os

import pytest
import torch

import torchfits
import torchfits._C as native
from torchfits._io_engine import _read_pipeline, caches
from torchfits.vos_uri import is_vos_path


@pytest.fixture(autouse=True)
def _fresh_caches():
    torchfits.clear_file_cache()
    yield
    torchfits.clear_file_cache()


def _write(path, data):
    torchfits.write(str(path), data, overwrite=True)


def _forbid_dispatch(monkeypatch):
    def boom(**_kwargs):
        raise AssertionError("full read dispatcher ran on a planned read")

    monkeypatch.setattr(_read_pipeline, "read_unified", boom)


def test_repeated_plain_read_skips_full_dispatch(tmp_path, monkeypatch):
    path = str(tmp_path / "tiny.fits")
    data = torch.arange(100, dtype=torch.float32).reshape(10, 10)
    _write(path, data)

    assert torch.equal(torchfits.read(path), data)  # resolves and records
    assert (path, 0) in caches.small_read_plans

    _forbid_dispatch(monkeypatch)
    again = torchfits.read(path)
    assert torch.equal(again, data)
    # A distinct tensor each call, never a shared cached buffer.
    again[0, 0] = -1.0
    assert torchfits.read(path)[0, 0] == 0.0


def test_dataset_style_read_is_planned(tmp_path, monkeypatch):
    path = str(tmp_path / "img.fits")
    data = torch.randn(16, 16)
    _write(path, data)
    torchfits.read(path, hdu=0, mode="image", device="cpu", mmap=True)
    _forbid_dispatch(monkeypatch)
    out = torchfits.read(path, hdu=0, mode="image", device="cpu", mmap=True)
    assert torch.equal(out, data)


def _accelerator() -> str | None:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return None


@pytest.mark.skipif(_accelerator() is None, reason="needs CUDA or MPS")
def test_device_read_replays_the_host_plan(tmp_path, monkeypatch):
    """A device read takes the planned host read and one transfer: the full
    dispatcher (tens of us a call on a GPU host) runs once per file."""
    device = _accelerator()
    path = str(tmp_path / "dev.fits")
    data = torch.arange(64, dtype=torch.int16).reshape(8, 8)
    _write(path, data)
    first = torchfits.read(path, device=device)
    assert first.device.type == device
    _forbid_dispatch(monkeypatch)
    again = torchfits.read(path, device=device)
    assert again.device.type == device
    assert torch.equal(again.cpu(), data)
    assert torch.equal(torchfits.read(path), data)  # the same plan serves CPU


def test_invalid_device_still_raises_with_a_plan(tmp_path):
    path = str(tmp_path / "img.fits")
    _write(path, torch.zeros(4, 4))
    torchfits.read(path)
    with pytest.raises(ValueError, match="device must be"):
        torchfits.read(path, device="gpu")
    with pytest.raises(ValueError, match="device must be"):
        torchfits.read(path, device="cuda:x")
    assert torch.equal(torchfits.read(path), torch.zeros(4, 4))


def test_plan_retired_by_torchfits_rewrite(tmp_path):
    path = str(tmp_path / "img.fits")
    _write(path, torch.zeros(4, 4))
    torchfits.read(path)
    torchfits.read(path)
    _write(path, torch.ones(6, 3, dtype=torch.float64))
    out = torchfits.read(path)
    assert out.shape == (6, 3) and out.dtype == torch.float64
    assert torch.equal(out, torch.ones(6, 3, dtype=torch.float64))


def test_plan_retired_when_generation_changes(tmp_path, monkeypatch):
    path = str(tmp_path / "img.fits")
    _write(path, torch.zeros(4, 4))
    torchfits.read(path)
    generation, index = caches.small_read_plans[(path, 0)]
    assert index == 0

    calls = []
    real = _read_pipeline.read_unified

    def counting(**kwargs):
        calls.append(kwargs["path"])
        return real(**kwargs)

    monkeypatch.setattr(_read_pipeline, "read_unified", counting)
    native.clear_shared_read_meta_cache()  # rotates the native generation
    assert native.shared_meta_generation(path) != generation
    assert torch.equal(torchfits.read(path), torch.zeros(4, 4))
    assert calls == [path]


def test_plan_falls_back_to_typed_errors(tmp_path):
    path = str(tmp_path / "img.fits")
    _write(path, torch.zeros(4, 4))
    torchfits.read(path)
    os.unlink(path)
    for _ in range(2):  # the failed replay is remembered, not retried
        with pytest.raises(FileNotFoundError):
            torchfits.read(path)
    plan = caches.small_read_plans.get((path, 0))
    assert plan is None or plan[1] is None


def _mef(path, n=3):
    from torchfits.hdu import HDUList, TensorHDU

    hdus = [TensorHDU(torch.empty(0))]
    for i in range(n):
        hdus.append(TensorHDU(torch.full((5,), float(i + 1)), {"EXTNAME": f"E{i + 1}"}))
    HDUList(hdus).write(str(path), overwrite=True)


def test_extname_read_is_planned_by_index(tmp_path, monkeypatch):
    path = str(tmp_path / "mef.fits")
    _mef(path)
    assert torchfits.read(path, hdu="E2")[0] == 2.0
    assert caches.small_read_plans[(path, "E2")][1] == 2
    _forbid_dispatch(monkeypatch)
    assert torch.equal(torchfits.read(path, hdu="E2"), torch.full((5,), 2.0))


def test_extname_plan_follows_a_rewrite_that_moves_the_name(tmp_path):
    from torchfits.hdu import HDUList, TensorHDU

    path = str(tmp_path / "mef.fits")
    _mef(path)
    torchfits.read(path, hdu="E3")
    torchfits.read(path, hdu="E3")
    HDUList(
        [
            TensorHDU(torch.empty(0)),
            TensorHDU(torch.full((2,), 9.0), {"EXTNAME": "E3"}),
        ]
    ).write(path, overwrite=True)
    assert torch.equal(torchfits.read(path, hdu="E3"), torch.full((2,), 9.0))


@pytest.mark.parametrize("hdus", [[1, 2, 3], ["E1", "E3"], (3, "E1")])
def test_multi_hdu_read_is_planned(tmp_path, monkeypatch, hdus):
    path = str(tmp_path / "mef.fits")
    _mef(path)
    first = torchfits.read(path, hdu=hdus, mode="image", mmap=True)
    assert caches.small_read_plans[(path, tuple(hdus))][1] is not None
    _forbid_dispatch(monkeypatch)
    again = torchfits.read(path, hdu=hdus, mode="image", mmap=True)
    assert isinstance(again, list) and len(again) == len(hdus)
    for a, b in zip(first, again):
        assert torch.equal(a, b)


def test_multi_hdu_read_with_a_table_is_not_planned(tmp_path):
    from torchfits.hdu import HDUList, TableHDU, TensorHDU

    path = str(tmp_path / "mixed.fits")
    HDUList(
        [
            TensorHDU(torch.zeros(3)),
            TableHDU({"A": torch.arange(3)}),
        ]
    ).write(path, overwrite=True)
    for _ in range(2):
        out = torchfits.read(path, hdu=[0, 1], mmap=True)
        assert torch.equal(out[0], torch.zeros(3))
        assert torch.equal(out[1]["A"], torch.arange(3))
    plan = caches.small_read_plans.get((path, (0, 1)))
    assert plan is None or plan[1] is None


def test_spectrum_dataset_reads_companions_in_one_call(tmp_path, monkeypatch):
    from torchfits.data import FitsSpectrumDataset
    from torchfits.hdu import HDUList, TensorHDU

    path = str(tmp_path / "spec.fits")
    HDUList(
        [
            TensorHDU(torch.empty(0)),
            TensorHDU(torch.arange(6.0), {"EXTNAME": "FLUX"}),
            TensorHDU(torch.full((6,), 4.0), {"EXTNAME": "IVAR"}),
            TensorHDU(
                torch.tensor([1, 1, 0, 1, 1, 1], dtype=torch.uint8), {"EXTNAME": "MASK"}
            ),
        ]
    ).write(path, overwrite=True)
    ds = FitsSpectrumDataset([path], hdu="FLUX", ivar_hdu="IVAR", mask_hdu="MASK")
    expected = ds[0]
    _forbid_dispatch(monkeypatch)
    item = ds[0]
    assert set(item) == {"flux", "ivar", "mask"}
    assert torch.equal(item["flux"], torch.arange(6.0))
    assert item["mask"].dtype == torch.bool and item["mask"].tolist() == [
        True,
        True,
        False,
        True,
        True,
        True,
    ]
    for key in expected:
        assert torch.equal(expected[key], item[key])


def test_table_hdu_is_never_planned(tmp_path):
    path = str(tmp_path / "cat.fits")
    torchfits.write(path, {"A": torch.arange(5)}, overwrite=True)
    for _ in range(2):
        out = torchfits.read(path, hdu=1)
        assert torch.equal(out["A"], torch.arange(5))
    assert not any(
        key[0] == path and plan[1] is not None
        for key, plan in caches.small_read_plans.items()
    )


def test_non_default_options_take_full_dispatch(tmp_path, monkeypatch):
    path = str(tmp_path / "img.fits")
    _write(path, torch.zeros(4, 4))
    torchfits.read(path)
    torchfits.read(path, fp16=True)
    assert torchfits.read(path, fp16=True).dtype == torch.float16
    out, header = torchfits.read(path, return_header=True)
    assert out.shape == (4, 4) and header["NAXIS"] == 2
    assert all(key == (path, 0) for key in caches.small_read_plans)


def test_clear_file_cache_drops_plans(tmp_path):
    path = str(tmp_path / "img.fits")
    _write(path, torch.zeros(2, 2))
    torchfits.read(path)
    assert caches.small_read_plans
    torchfits.clear_file_cache()
    assert not caches.small_read_plans


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("vos:user/x.fits", True),
        ("VOS://cadc.nrc.ca~vault/x.fits", True),
        ("vault:x.fits", True),
        ("vos:", False),
        ("vault:", False),
        (" vos:user/x.fits", False),
        ("vos:user/x.fits ", False),
        ("vos:user/a b.fits", False),
        ("vos:user/a\tb.fits", False),
        ("/data/vos/x.fits", False),
        ("x.fits", False),
        ("", False),
    ],
)
def test_is_vos_path_contract(path, expected):
    assert is_vos_path(path) is expected


def test_options_without_effect_on_the_pixels_share_a_plan(tmp_path, monkeypatch):
    path = str(tmp_path / "i16.fits")
    data = torch.arange(64 * 64, dtype=torch.int16).reshape(64, 64)
    _write(path, data)
    assert torch.equal(torchfits.read(path, use_cache=False), data)
    _forbid_dispatch(monkeypatch)
    assert torch.equal(torchfits.read(path, use_cache=False), data)
    assert torch.equal(torchfits.read(path, mmap=False), data)
    assert torch.equal(torchfits.read(path), data)


def test_vos_uri_read_is_not_replayed_from_a_same_named_local_file(
    tmp_path, monkeypatch
):
    # read("vault:img.fits") returned the localized image (sum 144) once,
    # then the local file named "vault:img.fits" (sum 16): the plan recorded
    # for the URI replayed a native read of that local name.
    from torchfits._io_engine import remote_partial

    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "vault:img.fits", torch.ones(4, 4))
    localized = str(tmp_path / "remote.fits")
    _write(localized, torch.full((4, 4), 9.0))
    monkeypatch.setattr(
        remote_partial, "localize_read", lambda path, hdu, **_kw: (localized, hdu)
    )
    sums = [float(torchfits.read("vault:img.fits").sum()) for _ in range(3)]
    assert sums == [144.0, 144.0, 144.0]


def test_a_scheme_inside_a_local_path_is_planned(tmp_path, monkeypatch):
    # Only a leading scheme is a URL: "d/http://img.fits" reads the local
    # file d/http:/img.fits, which any "://" kept off the fast path.
    monkeypatch.chdir(tmp_path)
    os.makedirs("d/http:")
    data = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    _write("d/http:/img.fits", data)
    path = "d/http://img.fits"
    assert torch.equal(torchfits.read(path), data)
    _forbid_dispatch(monkeypatch)
    assert torch.equal(torchfits.read(path), data)
