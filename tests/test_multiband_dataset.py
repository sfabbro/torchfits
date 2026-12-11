"""Multi-band / multi-HDU samples: FitsMultiBandDataset.

SCI/IVAR/MASK/DQ planes assembled per sample from one MEF (bands registered by
EXTNAME/EXTVER) or from several files per sample, with shape validation and
errors that name the file, the HDU, the band and the plane.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from torchfits._errors import HDUNotFoundError
from torchfits.data import (
    Band,
    Ext,
    FitsImageDataset,
    FitsMultiBandDataset,
    make_loader,
)
from torchfits.hdu import HDUList, TensorHDU
from torchfits.transforms import RandomDihedral

H, W = 6, 8


def _hst_like(path: Path, seed: int, *, chip2_shape: tuple[int, int] = (H, W)) -> Path:
    """Two chips of SCI/ERR/DQ distinguished only by EXTVER."""
    g = torch.Generator().manual_seed(seed)
    hdus = [TensorHDU(torch.empty(0))]
    for ver, shape in ((1, (H, W)), (2, chip2_shape)):
        sci = torch.rand(shape, generator=g) * 100 + ver
        err = torch.rand(shape, generator=g) + 0.5
        err[0, 0] = 0.0  # no information
        dq = torch.zeros(shape, dtype=torch.int16)
        dq[1, 1], dq[2, 2] = 4, 16
        hdus += [
            TensorHDU(sci, {"EXTNAME": "SCI", "EXTVER": ver}),
            TensorHDU(err, {"EXTNAME": "ERR", "EXTVER": ver}),
            TensorHDU(dq, {"EXTNAME": "DQ", "EXTVER": ver}),
        ]
    HDUList(hdus).write(str(path), overwrite=True)
    return path


def _chips() -> list[Band]:
    return [
        Band(
            f"chip{v}", sci=("SCI", v), sigma=("ERR", v), dq=Ext("DQ", v), bad_bits=[2]
        )
        for v in (1, 2)
    ]


def test_mef_bands_by_extname_and_extver(tmp_path: Path) -> None:
    import torchfits

    path = str(_hst_like(tmp_path / "hst.fits", 0))
    ds = FitsMultiBandDataset([path], _chips(), keep_dq=True)
    assert ds.band_names == ["chip1", "chip2"]
    item = ds[0]
    assert set(item) == {"flux", "ivar", "mask", "dq"}
    for c, (sci, err, dq) in enumerate(((1, 2, 3), (4, 5, 6))):
        assert torch.equal(item["flux"][c], torchfits.read(path, hdu=sci).float())
        e = torchfits.read(path, hdu=err).float()
        expect = torch.where(e > 0, 1 / (e * e), torch.zeros_like(e))
        torch.testing.assert_close(item["ivar"][c], expect)
        assert item["ivar"][c, 0, 0] == 0
        assert torch.equal(item["dq"][c], torchfits.read(path, hdu=dq))
    # bad_bits=[2] (value 4) is fatal, bit 4 (value 16) is not.
    assert not item["mask"][:, 1, 1].any() and item["mask"][:, 2, 2].all()
    assert item["mask"].sum() == 2 * (H * W - 1)


def test_extver_directory_follows_a_rewritten_file(tmp_path: Path) -> None:
    """SCI EXTVER 2 moved from HDU 2 (pixel 9) onto HDU 1 and EXTVER 1 onto
    HDU 2 (pixel 8): the same dataset's sci=("SCI", 2) returned 8 from the
    directory it scanned before the rewrite; a new dataset returned 9."""
    path = tmp_path / "swap.fits"

    def write(order: tuple[int, int]) -> None:
        hdus = [TensorHDU(torch.empty(0))]
        for ver in order:
            pixels = torch.full((2, 2), 7.0 + ver)
            hdus.append(TensorHDU(pixels, {"EXTNAME": "SCI", "EXTVER": ver}))
        HDUList(hdus).write(str(path), overwrite=True)

    write((1, 2))
    ds = FitsMultiBandDataset([str(path)], [Band("a", sci=("SCI", 2))])
    assert float(ds[0]["flux"][0, 0, 0]) == 9.0
    write((2, 1))
    assert float(ds[0]["flux"][0, 0, 0]) == 9.0
    new = FitsMultiBandDataset([str(path)], [Band("a", sci=("SCI", 2))])
    assert float(new[0]["flux"][0, 0, 0]) == 9.0


def test_multi_file_samples(tmp_path: Path) -> None:
    import torchfits

    samples = []
    for i in range(3):
        files = {}
        for band in "gr":
            img = tmp_path / f"img-{band}-{i}.fits"
            ivar = tmp_path / f"ivar-{band}-{i}.fits"
            torchfits.write(
                str(img), torch.full((H, W), float(i * 10 + ord(band))), overwrite=True
            )
            torchfits.write(str(ivar), torch.full((H, W), 2.0), overwrite=True)
            files[f"image-{band}"] = str(img)
            files[f"invvar-{band}"] = str(ivar)
        samples.append(files)
    bands = [
        Band(b, sci=0, file=f"image-{b}", ivar=Ext(0, file=f"invvar-{b}")) for b in "gr"
    ]
    ds = FitsMultiBandDataset(samples, bands, labels=[0, 1, 2])
    payload, label = ds[2]
    assert label == 2 and "mask" not in payload
    assert payload["flux"][:, 0, 0].tolist() == [20.0 + ord("g"), 20.0 + ord("r")]
    assert torch.equal(payload["ivar"], torch.full((2, H, W), 2.0))
    loader = make_loader(ds, batch_size=3, num_workers=0, shuffle=False)
    flux, labels = next(iter(loader))
    assert flux["flux"].shape == (3, 2, H, W) and labels.tolist() == [0, 1, 2]


def test_shape_mismatch_names_file_hdu_band_and_plane(tmp_path: Path) -> None:
    path = str(_hst_like(tmp_path / "bad.fits", 1, chip2_shape=(H, W + 1)))
    ds = FitsMultiBandDataset([path], _chips())
    with pytest.raises(ValueError) as info:
        ds[0]
    msg = str(info.value)
    assert path in msg and "['SCI', 2]" in msg and "chip2" in msg and "sci" in msg
    assert "pixel-aligned" in msg


def test_missing_extver_and_extname_name_the_file_and_band(tmp_path: Path) -> None:
    path = str(_hst_like(tmp_path / "hst.fits", 2))
    ds = FitsMultiBandDataset([path], [Band("chip3", sci=("SCI", 3))])
    with pytest.raises(HDUNotFoundError) as info:
        ds[0]
    msg = str(info.value)
    assert path in msg and "chip3" in msg and "('SCI', 2)" in msg
    ds = FitsMultiBandDataset([path], [Band("x", sci="SCI", sigma="NOPE")])
    with pytest.raises(HDUNotFoundError) as info:
        ds[0]
    assert "NOPE" in str(info.value) and "'x' sigma" in str(info.value)
    assert path in str(info.value)


def test_band_planes_after_sci_are_keyword_only() -> None:
    """``Band(name, sci, *, ivar=..., ...)``: a third positional is refused,
    so ``Band("g", 1, 2)`` cannot silently mean ``ivar=2``."""
    assert Band("g", 1).sci == 1
    with pytest.raises(TypeError):
        Band("g", 1, 2)  # type: ignore[misc]


def test_spec_errors_are_raised_at_construction(tmp_path: Path) -> None:
    path = str(_hst_like(tmp_path / "hst.fits", 3))
    with pytest.raises(ValueError, match="one of ivar=, variance= or sigma="):
        FitsMultiBandDataset([path], [Band("a", sci=1, ivar=2, sigma=2)])
    with pytest.raises(ValueError, match=r"give an uncertainty plane but \['b'\]"):
        FitsMultiBandDataset([path], [Band("a", sci=1, ivar=2), Band("b", sci=4)])
    with pytest.raises(ValueError, match="unique"):
        FitsMultiBandDataset([path], [Band("a", sci=1), Band("a", sci=4)])
    with pytest.raises(ValueError, match=r"sample 1 has no file for the keys \['r'\]"):
        FitsMultiBandDataset(
            [{"g": path, "r": path}, {"g": path}],
            [Band("g", sci=1, file="g"), Band("r", sci=4, file="r")],
        )
    with pytest.raises(ValueError, match="single file"):
        FitsMultiBandDataset([path], [Band("g", sci=1, file="g")])
    with pytest.raises(TypeError, match="EXTVER"):
        Band("g", sci=("SCI", 1.5)).planes()
    with pytest.raises(ValueError, match="needs an EXTNAME"):
        Ext(1, ver=2)
    with pytest.raises(ValueError, match="return_label=True needs labels"):
        FitsMultiBandDataset([path], _chips(), return_label=True)


def test_variance_plane_and_plain_mask(tmp_path: Path) -> None:
    var = torch.full((H, W), 4.0)
    var[0, :] = 0.0
    var[1, 0] = float("nan")
    mask = torch.ones((H, W), dtype=torch.uint8)
    mask[5, 5] = 0
    path = tmp_path / "rubin.fits"
    HDUList(
        [
            TensorHDU(torch.empty(0)),
            TensorHDU(torch.ones((H, W), dtype=torch.int16), {"EXTNAME": "IMAGE"}),
            TensorHDU(mask, {"EXTNAME": "MASK"}),
            TensorHDU(var, {"EXTNAME": "VARIANCE"}),
        ]
    ).write(str(path), overwrite=True)
    item = FitsMultiBandDataset(
        str(path), [Band("i", sci="IMAGE", variance="VARIANCE", mask="MASK")]
    )[0]
    assert item["flux"].dtype == torch.float32  # int16 promoted
    assert item["ivar"][0, 0].eq(0).all() and item["ivar"][0, 1, 0] == 0
    assert item["ivar"][0, 2, 2] == 0.25
    assert item["mask"].sum() == H * W - 1 and not item["mask"][0, 5, 5]


def test_dq_travels_with_augmentation(tmp_path: Path) -> None:
    path = str(_hst_like(tmp_path / "hst.fits", 4))
    square = [
        Band("chip1", sci=("SCI", 1), dq=("DQ", 1)),
    ]
    ds = FitsMultiBandDataset([path], square, keep_dq=True)
    item = ds[0]
    crop = {k: v[..., :H, :H] for k, v in item.items()}
    out = RandomDihedral(generator=0)(crop)
    flipped_dq_bad = out["dq"] != 0
    assert torch.equal(~out["mask"], flipped_dq_bad)


def test_existing_dataset_shape_errors_name_the_file(tmp_path: Path) -> None:
    path = tmp_path / "mef.fits"
    HDUList(
        [
            TensorHDU(torch.zeros(4, 4)),
            TensorHDU(torch.zeros(4, 5), {"EXTNAME": "B"}),
        ]
    ).write(str(path), overwrite=True)
    with pytest.raises(
        ValueError, match=r"identical shapes.*mef\.fits \(0: \(4, 4\), 'B': \(4, 5\)\)"
    ):
        FitsImageDataset(str(path), hdu=[0, "B"], return_label=False)[0]
    with pytest.raises(
        ValueError, match=r"ivar companion \['B'\] of .*mef\.fits has shape"
    ):
        FitsImageDataset(str(path), hdu=0, ivar_hdu="B", return_label=False)[0]


def test_a_mask_must_have_the_image_shape(tmp_path: Path) -> None:
    # A (4,) mask on a (3, 4) image was accepted and broadcast over the rows.
    path = tmp_path / "mask.fits"
    HDUList(
        [
            TensorHDU(torch.zeros(3, 4)),
            TensorHDU(torch.tensor([1, 0, 0, 1], dtype=torch.int16)),
        ]
    ).write(str(path), overwrite=True)
    with pytest.raises(ValueError, match=r"mask companion \[1\] .* shape \(4,\)"):
        FitsImageDataset(str(path), hdu=0, mask_hdu=1, return_label=False)[0]


@pytest.mark.parametrize("layout", ["blocks", "fits"])
def test_cache_layout_items_match_plain_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """``cache_layout=`` reads each file through a decoded cache entry (MEF
    and multi-file samples alike) and gives the same items as plain reads."""
    import torchfits
    from torchfits import _decoded

    cache = tmp_path / "cache"
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(cache))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    mef = str(_hst_like(tmp_path / "hst.fits", 3))
    plain = FitsMultiBandDataset([mef], _chips(), keep_dq=True)
    decoded = FitsMultiBandDataset([mef], _chips(), keep_dq=True, cache_layout=layout)
    for _ in range(2):  # cold (derives the entry), then warm
        a, b = plain[0], decoded[0]
        assert set(a) == set(b)
        for key in a:
            assert a[key].dtype == b[key].dtype and torch.equal(a[key], b[key]), key
    origin = _decoded.origin_of(mef)
    assert _decoded.derived_path(origin, layout).exists()

    files = {}
    for band in "gr":
        img = tmp_path / f"img-{band}.fits"
        torchfits.write(str(img), torch.rand(H, W), compress="RICE_1", overwrite=True)
        files[f"image-{band}"] = str(img)
    bands = [Band(b, sci=1, file=f"image-{b}") for b in "gr"]
    plain = FitsMultiBandDataset([files], bands)
    decoded = FitsMultiBandDataset([files], bands, cache_layout=layout)
    assert torch.equal(plain[0]["flux"], decoded[0]["flux"])
    for path in files.values():
        assert _decoded.derived_path(_decoded.origin_of(path), layout).exists()


def test_cache_layout_rejects_an_unknown_layout(tmp_path: Path) -> None:
    path = str(_hst_like(tmp_path / "hst.fits", 4))
    with pytest.raises(ValueError, match="cache layout"):
        FitsMultiBandDataset([path], _chips(), cache_layout="zarr")


@pytest.mark.parametrize("layout", ["blocks", "fits"])
def test_extver_bands_resolve_from_the_decoded_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """With a decoded entry, EXTNAME/EXTVER bands are looked up in the entry,
    not in the source: a pruned raw download is not fetched again, and an
    offline run is served by the entry alone."""
    import torchfits
    from torchfits import _decoded

    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    mef = str(_hst_like(tmp_path / "hst.fits", 5))
    want = FitsMultiBandDataset([mef], _chips(), keep_dq=True)[0]
    FitsMultiBandDataset([mef], _chips(), keep_dq=True, cache_layout=layout)[0]

    real = torchfits.read_header

    def no_source_headers(path, *args, **kwargs):
        assert str(path) != mef, "the source's headers were scanned"
        return real(path, *args, **kwargs)

    monkeypatch.setattr(torchfits, "read_header", no_source_headers)
    got = FitsMultiBandDataset([mef], _chips(), keep_dq=True, cache_layout=layout)[0]
    for key in want:
        assert torch.equal(want[key], got[key]), key
    if layout == "blocks":
        entry = _decoded.derived_path(_decoded.origin_of(mef), layout)
        assert _decoded.blocks_directory(entry) == {
            ("SCI", 1): 1,
            ("ERR", 1): 2,
            ("DQ", 1): 3,
            ("SCI", 2): 4,
            ("ERR", 2): 5,
            ("DQ", 2): 6,
        }


def test_blocks_entry_without_extver_falls_back_to_the_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An entry whose index predates EXTNAME/EXTVER has no directory: the
    bands are looked up in the source as before."""
    from torchfits import _decoded

    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    mef = str(_hst_like(tmp_path / "hst.fits", 6))
    want = FitsMultiBandDataset([mef], _chips())[0]
    FitsMultiBandDataset([mef], _chips(), cache_layout="blocks")[0]
    monkeypatch.setattr(_decoded, "blocks_directory", lambda path: None)
    got = FitsMultiBandDataset([mef], _chips(), cache_layout="blocks")[0]
    assert torch.equal(want["flux"], got["flux"])


def test_int32_band_beside_a_float32_band_is_not_truncated(tmp_path: Path) -> None:
    # A float32 band must not force an int32 band through float32: 16777217
    # became 16777216.0. Any integer wider than 2 bytes promotes to float64.
    ints = torch.tensor([[16777217, 16777219], [3001, -16777217]], dtype=torch.int32)
    path = tmp_path / "mixed.fits"
    HDUList(
        [
            TensorHDU(torch.empty(0)),
            TensorHDU(ints, {"EXTNAME": "I"}),
            TensorHDU(torch.ones((2, 2), dtype=torch.float32), {"EXTNAME": "F"}),
        ]
    ).write(str(path), overwrite=True)
    item = FitsMultiBandDataset(str(path), [Band("i", sci="I"), Band("f", sci="F")])[0]
    assert item["flux"].dtype == torch.float64
    assert item["flux"][0].tolist() == [[16777217.0, 16777219.0], [3001.0, -16777217.0]]


def test_string_sample_among_mapping_samples_reads_its_path(tmp_path: Path) -> None:
    # files is empty when one sample is a mapping; a string sample used to
    # index it and raise IndexError.
    import torchfits

    path = str(tmp_path / "one.fits")
    torchfits.write(path, torch.full((2, 2), 4.0), overwrite=True)
    ds = FitsMultiBandDataset([path, {"only": path}], [Band("a", sci=0)])
    assert ds[0]["flux"][0, 0, 0] == 4.0
    assert ds[1]["flux"][0, 0, 0] == 4.0


def test_from_bands_keeps_extver_apart(tmp_path: Path) -> None:
    # Both SCI bands read EXTVER 1: channels [1, 1] instead of [1, 2].
    path = tmp_path / "extver.fits"
    HDUList(
        [
            TensorHDU(torch.empty(0)),
            TensorHDU(torch.full((2, 2), 1.0), {"EXTNAME": "SCI", "EXTVER": 1}),
            TensorHDU(torch.full((2, 2), 2.0), {"EXTNAME": "SCI", "EXTVER": 2}),
        ]
    ).write(str(path), overwrite=True)
    flux, _label = FitsImageDataset.from_bands(str(path))[0]
    assert flux[:, 0, 0].tolist() == [1.0, 2.0]


@pytest.mark.parametrize("header", [{}, {"FILTER": "g"}])
def test_from_bands_reads_an_hdu_without_extname_by_index(
    tmp_path: Path, header: dict
) -> None:
    # The band was stored as HDU 'HDU0' (or 'g') and __getitem__ raised
    # HDUNotFoundError.
    path = tmp_path / "unnamed.fits"
    image = torch.arange(12.0).reshape(3, 4)
    if header:
        HDUList([TensorHDU(torch.empty(0)), TensorHDU(image, header)]).write(
            str(path), overwrite=True
        )
    else:
        HDUList([TensorHDU(image)]).write(str(path), overwrite=True)
    flux, _label = FitsImageDataset.from_bands(str(path))[0]
    assert torch.equal(flux, image.unsqueeze(0))
