"""A plain image is read without the full dispatcher, from the first read on."""

from __future__ import annotations

import os

import pytest
import torch

import torchfits
from torchfits._io_engine import _read_pipeline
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
        raise AssertionError("full read dispatcher ran for a plain image")

    monkeypatch.setattr(_read_pipeline, "read_unified", boom)


def test_plain_read_skips_full_dispatch(tmp_path, monkeypatch):
    path = str(tmp_path / "tiny.fits")
    data = torch.arange(100, dtype=torch.float32).reshape(10, 10)
    _write(path, data)

    _forbid_dispatch(monkeypatch)
    first = torchfits.read(path)
    assert torch.equal(first, data)
    # A distinct tensor each call, never a shared cached buffer.
    first[0, 0] = -1.0
    assert torchfits.read(path)[0, 0] == 0.0


def test_plain_read_with_its_header_skips_full_dispatch(tmp_path, monkeypatch):
    path = str(tmp_path / "tiny.fits")
    data = torch.arange(100, dtype=torch.int16).reshape(10, 10)
    header = torchfits.Header(
        [
            ("OBJECT", "M31", "a galaxy"),
            ("LONG", "a long text " * 12, "and what it is"),
            ("HIERARCH ESO DET X", 3, "a long name"),
            ("COMMENT", "one", ""),
            ("COMMENT", "two", ""),
            ("HISTORY", "made", ""),
            ("NOTHING", None, ""),
        ]
    )
    torchfits.write(path, data, header=header)
    wanted = torchfits.read(path, return_header=True, raw_scale=True)[1]

    _forbid_dispatch(monkeypatch)
    for hdu in (0, None, "auto"):
        first, got = torchfits.read(path, hdu, return_header=True)
        assert torch.equal(first, data)
        assert type(got) is torchfits.Header
        assert dict(got) == dict(wanted) and got.cards == wanted.cards
        assert got.comments("OBJECT") == ["a galaxy"] and got["COMMENT"] == "two"
        # Whoever changes what it gets does not change what the next one gets.
        first += 1
        got["OBJECT"] = "M32"
        got.append(("COMMENT", "three"))
        del got["LONG"]


def test_dataset_style_read_skips_full_dispatch(tmp_path, monkeypatch):
    path = str(tmp_path / "img.fits")
    data = torch.randn(16, 16)
    _write(path, data)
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
def test_device_read_is_a_host_read_and_a_transfer(tmp_path, monkeypatch):
    """The full dispatcher takes tens of us a call on a GPU host."""
    device = _accelerator()
    path = str(tmp_path / "dev.fits")
    data = torch.arange(64, dtype=torch.int16).reshape(8, 8)
    _write(path, data)
    _forbid_dispatch(monkeypatch)
    image = torchfits.read(path, device=device)
    assert image.device.type == device
    assert torch.equal(image.cpu(), data)


def test_only_the_transfer_is_added_for_a_device(tmp_path, monkeypatch):
    """The same without a GPU: somebody else makes the transfer. To one of CUDA,
    Native code brings the numbers by itself."""
    path = str(tmp_path / "dev.fits")
    data = torch.arange(64, dtype=torch.int16).reshape(8, 8)
    _write(path, data)
    _forbid_dispatch(monkeypatch)
    assert torch.equal(torchfits.read(path, device=torch.device("cpu")), data)
    moved = []

    def transfer(tensor, device):
        moved.append(device)
        return tensor + 1

    monkeypatch.setattr(torchfits.io, "_to_device", transfer)
    assert torch.equal(torchfits.read(path, device="mps:0"), data + 1)
    boxes = torchfits.read_cutouts(path, 0, [(2, 3)], 4, device=torch.device("mps"))
    assert torch.equal(boxes[0], data[3:7, 2:6] + 1)
    assert moved == ["mps:0", "mps"]


def test_invalid_device_raises_for_a_plain_image(tmp_path):
    path = str(tmp_path / "img.fits")
    _write(path, torch.zeros(4, 4))
    torchfits.read(path)
    with pytest.raises(ValueError, match="device must be"):
        torchfits.read(path, device="gpu")
    with pytest.raises(ValueError, match="device must be"):
        torchfits.read(path, device="cuda:x")
    with pytest.raises(ValueError, match="device must be"):
        torchfits.read_cutouts(path, 0, [(0, 0)], 2, device="gpu")
    assert torch.equal(torchfits.read(path), torch.zeros(4, 4))


def test_plain_read_follows_a_rewrite(tmp_path):
    path = str(tmp_path / "img.fits")
    _write(path, torch.zeros(4, 4))
    torchfits.read(path)
    torchfits.read(path)
    _write(path, torch.ones(6, 3, dtype=torch.float64))
    out = torchfits.read(path)
    assert out.shape == (6, 3) and out.dtype == torch.float64
    assert torch.equal(out, torch.ones(6, 3, dtype=torch.float64))


def test_plain_read_raises_typed_errors(tmp_path):
    path = str(tmp_path / "img.fits")
    _write(path, torch.zeros(4, 4))
    torchfits.read(path)
    os.unlink(path)
    for _ in range(2):
        with pytest.raises(FileNotFoundError):
            torchfits.read(path)


def _mef(path, n=3):
    from torchfits.hdu import HDUList, TensorHDU

    hdus = [TensorHDU(torch.empty(0))]
    for i in range(n):
        hdus.append(TensorHDU(torch.full((5,), float(i + 1)), {"EXTNAME": f"E{i + 1}"}))
    HDUList(hdus).write(str(path), overwrite=True)


def test_extname_read_skips_full_dispatch(tmp_path, monkeypatch):
    path = str(tmp_path / "mef.fits")
    _mef(path)
    _forbid_dispatch(monkeypatch)
    assert torch.equal(torchfits.read(path, hdu="E2"), torch.full((5,), 2.0))


def test_extname_read_follows_a_rewrite_that_moves_the_name(tmp_path):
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
def test_multi_hdu_read_takes_one_native_call(tmp_path, monkeypatch, hdus):
    path = str(tmp_path / "mef.fits")
    _mef(path)
    each = [torchfits.read(path, hdu=hdu) for hdu in hdus]
    calls = []
    read_hdus = _read_pipeline._native.read_hdus

    def spy(path, hdus):
        calls.append(hdus)
        return read_hdus(path, hdus)

    monkeypatch.setattr(_read_pipeline._native, "read_hdus", spy)
    out = torchfits.read(path, hdu=hdus, mode="image", mmap=True)
    assert calls == [list(hdus)]
    assert isinstance(out, list) and len(out) == len(hdus)
    for a, b in zip(each, out):
        assert torch.equal(a, b)


def test_multi_hdu_read_with_a_table(tmp_path):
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
    calls = []
    read = torchfits.read

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return read(*args, **kwargs)

    monkeypatch.setattr(torchfits, "read", spy)
    item = ds[0]
    assert len(calls) <= 1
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


def test_table_hdu_reads_as_a_table_each_time(tmp_path):
    path = str(tmp_path / "cat.fits")
    torchfits.write(path, {"A": torch.arange(5)}, overwrite=True)
    for _ in range(2):
        out = torchfits.read(path, hdu=1)
        assert torch.equal(out["A"], torch.arange(5))


def test_other_options_after_a_plain_read(tmp_path):
    path = str(tmp_path / "img.fits")
    _write(path, torch.zeros(4, 4))
    torchfits.read(path)
    assert torchfits.read(path, fp16=True).dtype == torch.float16
    out, header = torchfits.read(path, return_header=True)
    assert out.shape == (4, 4) and header["NAXIS"] == 2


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


def test_options_without_effect_on_the_pixels(tmp_path):
    path = str(tmp_path / "i16.fits")
    data = torch.arange(64 * 64, dtype=torch.int16).reshape(64, 64)
    _write(path, data)
    assert torch.equal(torchfits.read(path, use_cache=False), data)
    assert torch.equal(torchfits.read(path, mmap=False), data)
    assert torch.equal(torchfits.read(path), data)


def test_vos_uri_read_never_takes_a_same_named_local_file(tmp_path, monkeypatch):
    # read("vault:img.fits") returned the localized image (sum 144) once,
    # then the local file named "vault:img.fits" (sum 16), from the native
    # reader.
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


def test_a_scheme_inside_a_local_path_is_a_local_path(tmp_path, monkeypatch):
    # Only a leading scheme is a URL: "d/http://img.fits" reads the local
    # file d/http:/img.fits, which any "://" kept off the fast path.
    monkeypatch.chdir(tmp_path)
    os.makedirs("d/http:")
    data = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    _write("d/http:/img.fits", data)
    path = "d/http://img.fits"
    _forbid_dispatch(monkeypatch)
    assert torch.equal(torchfits.read(path), data)
