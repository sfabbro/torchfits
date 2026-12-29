"""Decoded cache layouts ``fits`` and ``blocks`` (``torchfits._decoded``).

Parity with source reads (every image dtype, scaling, BLANK, NaN, unsigned,
cubes, tile-compressed and plain), invalidation when the source changes,
budget accounting, corrupt and truncated entries, one derivation across
processes, DataLoader workers, ``stage(decode=...)``, datasets and the
``torchfits cache`` CLI.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
import torch

import torchfits
from torchfits import _cache_store as store
from torchfits import _decoded
from torchfits._sources.base import IntegrityError
from torchfits.data import FitsCubeDataset, FitsImageDataset, make_loader
from torchfits.data import FitsImageIterableDataset

from test_staging import _serve as _serve_http


@pytest.fixture
def shared(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "shared"
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(root))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    monkeypatch.delenv("TORCHFITS_CACHE_MAX_BYTES", raising=False)
    monkeypatch.delenv("TORCHFITS_CACHE_VERIFY", raising=False)
    monkeypatch.delenv("TORCHFITS_OFFLINE", raising=False)
    return root


_RNG = np.random.default_rng(7)


def _case(name: str, path: Path) -> int:
    """Write test file *name* to *path*; return the HDU holding the image."""
    rng = _RNG
    if name == "rice_scaled_int16":
        data = rng.integers(-1000, 1000, (40, 52)).astype(np.int16)
        hdr = {"BSCALE": 0.5, "BZERO": 10.0, "EXTNAME": "SCI"}
        torchfits.write(str(path), data, header=hdr, compress="RICE_1")
        return 1
    if name == "rice_uint16":
        data = rng.integers(0, 65535, (40, 52)).astype(np.uint16)
        torchfits.write(str(path), data, compress="RICE_1")
        return 1
    if name == "rice_float32_nan":
        data = rng.normal(size=(40, 52)).astype(np.float32)
        data[3, 4] = np.nan
        torchfits.write(str(path), data, compress="RICE_1")
        return 1
    if name == "rice_int32_blank":
        data = rng.integers(-5, 5, (20, 24)).astype(np.int32)
        torchfits.write(str(path), data, header={"BLANK": -5}, compress="RICE_1")
        return 1
    if name == "gzip_uint8_cube":
        data = rng.integers(0, 255, (3, 16, 20)).astype(np.uint8)
        torchfits.write(str(path), data, compress="GZIP_1")
        return 1
    if name == "gzip_float64":
        data = rng.normal(size=(17, 23))
        data[0, 0] = np.nan
        torchfits.write(str(path), data, compress="GZIP_2")
        return 1
    if name == "plain_int8":
        data = rng.integers(-128, 127, (9, 11)).astype(np.int8)
        torchfits.write(str(path), data)
        return 0
    if name == "plain_int64":
        data = rng.integers(-(2**40), 2**40, (9, 11)).astype(np.int64)
        torchfits.write(str(path), data)
        return 0
    if name == "plain_int32_blank":
        data = rng.integers(-5, 5, (10, 12)).astype(np.int32)
        torchfits.write(str(path), data, header={"BLANK": -5})
        return 0
    raise AssertionError(name)


CASES = [
    "rice_scaled_int16",
    "rice_uint16",
    "rice_float32_nan",
    "rice_int32_blank",
    "gzip_uint8_cube",
    "gzip_float64",
    "plain_int8",
    "plain_int64",
    "plain_int32_blank",
]


def _bits(t: torch.Tensor) -> torch.Tensor:
    if t.is_floating_point():
        return t.view(
            {2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()]
        )
    return t


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.dtype == b.dtype
        and tuple(a.shape) == tuple(b.shape)
        and torch.equal(_bits(a), _bits(b))
    )


def _derive(path: Path, layout: str, **kw) -> Path:
    entry, _ = _decoded.ensure_derived(_decoded.origin_of(str(path)), layout, **kw)
    return entry


# ------------------------------------------------------------------ parity


@pytest.mark.parametrize("case", CASES)
def test_layouts_match_source_reads_bit_exact(shared, tmp_path, case):
    src = tmp_path / f"{case}.fits"
    _case(case, src)
    n_hdus = len(torchfits.open(str(src)))
    fits_entry = _derive(src, "fits")
    blocks_entry = _derive(src, "blocks")
    stored_entry = _derive(src, "blocks", values="stored")
    assert fits_entry.name.endswith(".decoded.fits")
    assert blocks_entry.name.endswith(".phys.tfblocks")
    assert stored_entry.name.endswith(".stored.tfblocks")
    assert len(torchfits.open(str(fits_entry))) == n_hdus
    for hdu in range(n_hdus):
        phys = torchfits.read(str(src), hdu=hdu)
        raw = torchfits.read(str(src), hdu=hdu, raw_scale=True)
        assert _same(torchfits.read(str(fits_entry), hdu=hdu), phys)
        assert _same(torchfits.read(str(fits_entry), hdu=hdu, raw_scale=True), raw)
        assert _same(_decoded.read_blocks(blocks_entry, hdu), phys)
        assert _same(_decoded.read_blocks(stored_entry, hdu), raw)


def test_fits_layout_is_standard_uncompressed_fits(shared, tmp_path):
    src = tmp_path / "s.fits"
    _case("rice_scaled_int16", src)
    entry = _derive(src, "fits")
    header = torchfits.read_header(str(entry), 1)
    assert header["BITPIX"] == 16 and header["BSCALE"] == 0.5
    assert header["EXTNAME"] == "SCI"
    assert not any(
        k.startswith(("ZIMAGE", "ZCMPTYPE", "ZTILE", "TFORM")) for k in header
    )
    raw = entry.read_bytes()
    # The second header starts on a record boundary with a fixed-format card.
    assert raw[2880:2900] == b"XTENSION= 'IMAGE   '"
    assert store.check_datasums(entry) == "ok"
    # Big-endian stored values: the data unit is the int16 array, not floats.
    stored = torchfits.read(str(src), hdu=1, raw_scale=True).numpy()
    start = 2880 * 2
    assert raw[start : start + stored.nbytes] == stored.astype(">i2").tobytes()


@pytest.mark.parametrize("name", ["COMPRESSED_IMAGE/SCI", "COMPRESSED_IMAGE'"])
def test_decoded_fits_preserves_a_real_extension_name(shared, tmp_path, name):
    src = tmp_path / "named.fits"
    pixels = torch.arange(256, dtype=torch.int16).reshape(16, 16)
    torchfits.write(src, pixels, header={"EXTNAME": name}, compress="RICE_1")
    entry = _derive(src, "fits")
    assert torchfits.read_header(entry, 1)["EXTNAME"] == name
    assert torch.equal(torchfits.read(entry, hdu=name), pixels)


def test_table_hdus_are_copied_or_skipped_and_gzip_bodies_unwrapped(shared, tmp_path):
    import gzip

    src = tmp_path / "mixed.fits"
    torchfits.write(str(src), torch.arange(12, dtype=torch.int16).reshape(3, 4))
    torchfits.insert_hdu(str(src), {"A": torch.arange(5, dtype=torch.int32)}, index=1)
    torchfits.insert_hdu(str(src), torch.rand(30, 20), index=2, compress="RICE_1")
    spans = __import__(
        "torchfits._io_engine._hdu_splice", fromlist=["scan_hdus"]
    ).scan_hdus(str(src))
    entry = _derive(src, "fits")
    # HDUs 0 and 1 (image, table) are copied byte for byte.
    assert entry.read_bytes()[: spans[2][0]] == src.read_bytes()[: spans[2][0]]
    assert _same(torchfits.read(str(entry), hdu=2), torchfits.read(str(src), hdu=2))
    table = torchfits.read(str(entry), hdu=1)
    assert torch.equal(table["A"], torch.arange(5, dtype=torch.int32))
    blocks = _derive(src, "blocks")
    assert _decoded.read_blocks(blocks, 1) is None  # tables are not stored
    assert _same(_decoded.read_blocks(blocks, 2), torchfits.read(str(src), hdu=2))
    # A dataset asking for the table HDU's neighbour still reads from blocks;
    # one for an unstored HDU falls back to the source.
    plain = tmp_path / "plain.fits"
    torchfits.write(str(plain), torch.arange(6.0).reshape(2, 3))
    gz = tmp_path / "plain.fits.gz"
    gz.write_bytes(gzip.compress(plain.read_bytes()))
    assert _derive(gz, "fits").read_bytes() == plain.read_bytes()


def test_stage_decode_fits_unwraps_a_bzip2_body(shared, tmp_path):
    # The fits layout took plain and gzip sources only: stage(decode="fits")
    # of x.fits.bz2 raised "needs a plain or gzip FITS file", although
    # read(), decode="blocks" and the HDU scan all open bzip2.
    import bz2

    from torchfits._io_engine._hdu_splice import scan_hdus

    plain = tmp_path / "plain.fits"
    torchfits.write(str(plain), torch.arange(12, dtype=torch.int16).reshape(3, 4))
    torchfits.insert_hdu(str(plain), torch.rand(30, 20), index=1, compress="RICE_1")
    src = tmp_path / "plain.fits.bz2"
    src.write_bytes(bz2.compress(plain.read_bytes()))
    staged = torchfits.stage(str(src), to=tmp_path / "out", decode="fits")
    entry = Path(staged.decoded[str(src)])
    start = scan_hdus(str(plain))[1][0]
    assert entry.read_bytes()[:start] == plain.read_bytes()[:start]
    assert "ZIMAGE" not in torchfits.read_header(str(entry), 1)
    assert _same(torchfits.read(str(entry), hdu=1), torchfits.read(str(plain), hdu=1))


def test_blocks_layout_geometry_and_index(shared, tmp_path):
    src = tmp_path / "big.fits"
    data = torch.arange(300 * 1000, dtype=torch.float32).reshape(300, 1000)
    torchfits.write(str(src), data, compress="GZIP_1", header={"EXTNAME": "IMG"})
    entry = _derive(src, "blocks")
    index = _decoded.open_blocks(entry)
    doc = index.doc
    assert doc["format"] == "torchfits-blocks" and doc["byteorder"] in ("little", "big")
    assert doc["values"] == "physical" and doc["checksum"] == "crc32"
    hdu = doc["hdus"][1]
    assert hdu["names"] == ["IMG"] and hdu["dtype"] == "float32"
    assert hdu["shape"] == [300, 1000] and hdu["offset"] % 4096 == 0
    assert entry.stat().st_size % 4096 == 0
    # ~4 MiB row bands: 1048 rows of 4000 bytes fit, so one block here.
    assert sum(b[1] for b in hdu["blocks"]) == hdu["nbytes"] == data.numel() * 4
    assert _same(_decoded.read_blocks(entry, "img"), data)
    small = tmp_path / "small.blocks"
    _decoded.write_blocks_layout(src, small, block_target=40_000)
    blocks = _decoded.open_blocks(small).doc["hdus"][1]["blocks"]
    assert len(blocks) == 30 and all(b[1] == 40_000 for b in blocks)


def test_blocks_reads_are_zero_copy_and_private(shared, tmp_path):
    src = tmp_path / "a.fits"
    _case("rice_float32_nan", src)
    entry = _derive(src, "blocks")
    a = _decoded.read_blocks(entry, 1)
    a.fill_(1.0)  # copy-on-write: neither the file nor a later read changes
    b = _decoded.read_blocks(entry, 1)
    assert _same(b, torchfits.read(str(src), hdu=1))
    out = torch.empty_like(b)
    assert _decoded.read_blocks_into(entry, 1, out)
    assert _same(out, b)


# ------------------------------------------------------- versions / budget


def test_changed_source_invalidates_derived_entries(shared, tmp_path):
    src = tmp_path / "a.fits"
    torchfits.write(str(src), torch.zeros(8, 8), compress="RICE_1")
    datasets = {
        layout: FitsImageDataset(
            [str(src)], hdu=1, cache_layout=layout, return_label=False
        )
        for layout in ("fits", "blocks")
    }
    for layout, ds in datasets.items():
        assert torch.equal(ds[0], torch.zeros(1, 8, 8))  # warm: memoised
        assert torch.equal(ds[0], torch.zeros(1, 8, 8))
    time.sleep(0.01)
    torchfits.write(
        str(src), torch.full((8, 8), 2.0), compress="RICE_1", overwrite=True
    )
    for layout, ds in datasets.items():
        assert torch.equal(ds[0], torch.full((1, 8, 8), 2.0))
    time.sleep(0.01)
    torchfits.write(str(src), torch.ones(8, 8), compress="RICE_1", overwrite=True)
    for layout in ("fits", "blocks"):
        entry, derived = _decoded.ensure_derived(_decoded.origin_of(str(src)), layout)
        assert derived
        if layout == "fits":
            assert torch.equal(torchfits.read(str(entry), hdu=1), torch.ones(8, 8))
        else:
            assert torch.equal(_decoded.read_blocks(entry, 1), torch.ones(8, 8))
    again = _decoded.ensure_derived(_decoded.origin_of(str(src)), "blocks")
    assert again[1] is False


def test_refetched_raw_entry_invalidates_and_raw_is_optional(shared, monkeypatch):
    from torchfits.data import remote

    blob_path = shared.parent / "blob.fits"
    torchfits.write(str(blob_path), torch.full((4, 4), 3.0), compress="RICE_1")
    blobs = {"x.fits": blob_path.read_bytes()}
    url = "https://example.test/x.fits"
    hits: list[str] = []
    with _serve_http(blobs, hits):
        raw = Path(remote.resolve_local_path(url))
        entry = _decoded.resolve(url, "blocks")
    assert torch.equal(_decoded.read_blocks(entry, 1), torch.full((4, 4), 3.0))
    # The raw download can go: the decoded entry is served on its own,
    # even offline.
    store.remove_entry(raw)
    monkeypatch.setenv("TORCHFITS_OFFLINE", "1")
    assert _decoded.resolve(url, "blocks") == entry
    monkeypatch.delenv("TORCHFITS_OFFLINE")
    # A re-fetched raw entry (new version) makes the decoded one stale.
    torchfits.write(
        str(blob_path), torch.full((4, 4), 5.0), compress="RICE_1", overwrite=True
    )
    blobs["x.fits"] = blob_path.read_bytes()
    with _serve_http(blobs, hits):
        torchfits.stage(url, refresh=True)
        again = _decoded.resolve(url, "blocks")
    assert torch.equal(_decoded.read_blocks(again, 1), torch.full((4, 4), 5.0))


def test_derived_entries_count_in_the_budget(shared, tmp_path, monkeypatch):
    srcs = []
    for i in range(4):
        p = tmp_path / f"s{i}.fits"
        torchfits.write(str(p), torch.full((64, 64), float(i)), compress="RICE_1")
        srcs.append(p)
    first = _derive(srcs[0], "blocks")
    size = first.stat().st_size
    tier = store.tiers()[0]
    assert store.tier_usage(tier) == size
    assert {e.path for e in store.list_entries(tier)} == {first}
    monkeypatch.setenv("TORCHFITS_CACHE_MAX_BYTES", str(2 * size + 100))
    entries = [first] + [_derive(p, "blocks") for p in srcs[1:]]
    # Least recently used first: only the two newest remain.
    assert [e.exists() for e in entries] == [False, False, True, True]
    assert store.tier_usage(tier) <= 2 * size + 100
    pinned = _derive(srcs[0], "blocks", pin=True)
    _derive(srcs[1], "blocks")
    assert pinned.exists()


def test_the_older_of_two_entries_goes_first_within_one_step_of_the_clock(
    shared, tmp_path
):
    """The time of a file moves in steps of some milliseconds, or even seconds."""
    entries = []
    for i in range(6):
        p = tmp_path / f"s{i}.fits"
        torchfits.write(str(p), torch.full((64, 64), float(i)), compress="RICE_1")
        entries.append(_derive(p, "blocks"))
    for entry in entries:
        os.utime(store.sidecar_path(entry), (1e9, 1e9))
    tier = store.tiers()[0]
    size = entries[0].stat().st_size
    assert store.evict(tier, target_bytes=2 * size + 100) == entries[:4]


# ------------------------------------------------------ integrity / errors


def test_corrupt_block_is_detected_dropped_and_rederived(shared, tmp_path):
    src = tmp_path / "a.fits"
    _case("rice_scaled_int16", src)
    entry = _derive(src, "blocks")
    offset = _decoded.open_blocks(entry).doc["hdus"][1]["offset"]
    with open(entry, "r+b") as fh:
        fh.seek(offset + 10)
        fh.write(b"\xff\xff\xff\xff")
    with pytest.raises(IntegrityError, match="checksum"):
        _decoded.read_blocks(entry, 1)
    # A dataset drops the entry, reads the source, and derives it again next.
    ds = FitsImageDataset([str(src)], hdu=1, cache_layout="blocks", return_label=False)
    expect = torchfits.read(str(src), hdu=1).unsqueeze(0)
    assert _same(ds[0], expect)
    assert not entry.exists()
    assert _same(ds[0], expect) and entry.exists()


@pytest.mark.parametrize("damage", ["in place", "short"])
@pytest.mark.parametrize("layout", ["fits", "blocks"])
def test_a_damaged_entry_comes_back_pinned(shared, tmp_path, layout, damage):
    """Its pin went away with it, so that the budget could evict the new one."""
    src = tmp_path / "a.fits"
    hdu = _case("rice_scaled_int16", src)
    entry = _derive(src, layout, pin=True)
    size = entry.stat().st_size
    ds = FitsImageDataset([str(src)], hdu=hdu, cache_layout=layout, return_label=False)
    expect = torchfits.read(str(src), hdu=hdu).unsqueeze(0)
    assert _same(ds[0], expect)
    if damage == "short":
        os.truncate(entry, size - 2880)
    else:
        with open(entry, "r+b") as handle:
            handle.seek(4096 if layout == "blocks" else 0)
            handle.write(b"\xff" * 2880)
    # The one in place has to be looked at again.
    store.write_sidecar(entry, {**store.read_sidecar(entry), "verified": None})
    for _ in range(2):
        assert _same(ds[0], expect)
    assert entry.stat().st_size == size and store.is_pinned(entry)


def test_a_copy_of_a_new_version_stays_pinned(shared, tmp_path):
    src = tmp_path / "a.fits"
    _case("rice_scaled_int16", src)
    entry = _derive(src, "blocks", pin=True)
    src.unlink()
    hdu = _case("rice_uint16", src)
    assert _derive(src, "blocks") == entry and store.is_pinned(entry)
    assert _same(_decoded.read_blocks(entry, hdu), torchfits.read(str(src), hdu=hdu))


@pytest.mark.parametrize("layout", ["fits", "blocks"])
def test_an_evicted_entry_is_not_a_damaged_one(shared, tmp_path, caplog, layout):
    """It was called corrupt. One that another process had made meanwhile was removed."""
    src = tmp_path / "a.fits"
    hdu = _case("rice_scaled_int16", src)
    entry = _derive(src, layout)
    ds = FitsImageDataset([str(src)], hdu=hdu, cache_layout=layout, return_label=False)
    expect = torchfits.read(str(src), hdu=hdu).unsqueeze(0)
    assert _same(ds[0], expect)
    away = tmp_path / "away"
    os.rename(entry, away)
    _decoded.drop_corrupt(entry, FileNotFoundError(2, "No such file", str(entry)))
    if layout == "blocks":
        shutil.copy(away, entry)
        assert _same(_decoded.read_blocks(entry, hdu), expect[0])
        os.replace(away, entry)
        _decoded.drop_corrupt(entry, ValueError("a block of the one before"))
        assert entry.exists()
    assert "corrupt" not in caplog.text
    assert _same(ds[0], expect)


def test_verification_runs_once_and_is_recorded(shared, tmp_path, monkeypatch):
    src = tmp_path / "a.fits"
    _case("rice_uint16", src)
    entry = _derive(src, "blocks")
    calls = []
    real = _decoded.verify_blocks
    monkeypatch.setattr(
        _decoded, "verify_blocks", lambda *a, **k: (calls.append(1), real(*a, **k))
    )
    _decoded._verified_memo.clear()
    _decoded.read_blocks(entry, 1)
    _decoded.read_blocks(entry, 1)
    assert len(calls) == 1
    assert store.read_sidecar(entry)["verified"]
    _decoded._verified_memo.clear()  # a new process trusts the recorded mark
    _decoded.read_blocks(entry, 1)
    assert len(calls) == 1
    monkeypatch.setenv("TORCHFITS_CACHE_VERIFY", "0")
    store.write_sidecar(entry, {**store.read_sidecar(entry), "verified": None})
    _decoded._verified_memo.clear()
    _decoded.read_blocks(entry, 1)
    assert len(calls) == 1


def test_truncated_or_foreign_entries_are_rederived(shared, tmp_path):
    src = tmp_path / "a.fits"
    _case("rice_float32_nan", src)
    entry = _derive(src, "blocks")
    entry.write_bytes(entry.read_bytes()[:5000])
    _decoded._index_memo.clear()
    _decoded._valid_memo.clear()
    with pytest.raises(ValueError, match="bytes"):
        _decoded.open_blocks(entry)
    again, derived = _decoded.ensure_derived(_decoded.origin_of(str(src)), "blocks")
    assert derived and _same(
        _decoded.read_blocks(again, 1), torchfits.read(str(src), hdu=1)
    )
    fits_entry = _derive(src, "fits")
    fits_entry.write_bytes(fits_entry.read_bytes()[:3000])
    _decoded._valid_memo.clear()
    assert _decoded.ensure_derived(_decoded.origin_of(str(src)), "fits")[1]


def test_underivable_source_falls_back_to_plain_reads(
    shared, tmp_path, caplog, monkeypatch
):
    # A source the layout cannot be derived from (a Unix-compress .Z file,
    # which CFITSIO reads by name) is still read.
    def underivable(src, dest):
        raise ValueError(f"{src}: cannot be decoded")

    src = tmp_path / "a.fits"
    torchfits.write(str(src), torch.arange(6.0).reshape(2, 3))
    monkeypatch.setattr(_decoded, "write_fits_layout", underivable)
    ds = FitsImageDataset([str(src)], cache_layout="fits", return_label=False)
    assert torch.equal(ds[0], torchfits.read(str(src)).unsqueeze(0))
    assert "cannot derive" in caplog.text


# ----------------------------------------------------- processes / workers


def _derive_in_child(src: str, root: str, barrier, out) -> None:
    os.environ["TORCHFITS_REMOTE_CACHE"] = root
    os.environ["TORCHFITS_LOCAL_CACHE"] = "off"
    barrier.wait()
    _path, derived = _decoded.ensure_derived(_decoded.origin_of(src), "blocks")
    out.put(derived)


def test_two_processes_derive_one_entry_once(shared, tmp_path):
    src = tmp_path / "big.fits"
    torchfits.write(str(src), torch.rand(512, 512), compress="RICE_1")
    ctx = mp.get_context("spawn")
    barrier, out = ctx.Barrier(2), ctx.Queue()
    procs = [
        ctx.Process(target=_derive_in_child, args=(str(src), str(shared), barrier, out))
        for _ in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(120)
    assert all(p.exitcode == 0 for p in procs)
    assert sorted([out.get(timeout=5), out.get(timeout=5)]) == [False, True]
    assert not list(shared.glob("*.partial"))


@pytest.mark.parametrize("layout", ["fits", "blocks"])
def test_dataloader_workers_read_decoded_entries(shared, tmp_path, layout):
    files = []
    for i in range(6):
        p = tmp_path / f"img{i}.fits"
        _case("rice_scaled_int16", p)
        files.append(str(p))
    ref = FitsImageDataset(files, hdu=1, return_label=False)
    ds = FitsImageDataset(files, hdu=1, cache_layout=layout, return_label=False)
    expect = torch.stack([ref[i] for i in range(6)])
    ctx = mp.get_context("fork")
    for batch_size in (None, 3):
        loader = make_loader(
            ds,
            batch_size=batch_size,
            num_workers=2,
            shuffle=False,
            multiprocessing_context=ctx,
        )
        got = list(loader)
        got = torch.stack(got) if batch_size is None else torch.cat(got)
        assert _same(got, expect)
    names = {p.name for p in shared.iterdir() if not p.name.startswith(".")}
    suffix = ".decoded.fits" if layout == "fits" else ".phys.tfblocks"
    assert len(names) == 6 and all(n.endswith(suffix) for n in names)


# ------------------------------------------------------- datasets / stage


def test_datasets_with_cache_layout_match_plain_reads(shared, tmp_path):
    cubes, images = [], []
    for i in range(3):
        c = tmp_path / f"c{i}.fits"
        _case("gzip_uint8_cube", c)
        cubes.append(str(c))
        m = tmp_path / f"m{i}.fits"
        _case("rice_float32_nan", m)
        images.append(str(m))
    for layout in ("fits", "blocks"):
        plain = FitsCubeDataset(cubes, hdu=1, spectral_slice=(1, 3), return_label=False)
        dec = FitsCubeDataset(
            cubes,
            hdu=1,
            spectral_slice=(1, 3),
            cache_layout=layout,
            return_label=False,
        )
        assert all(_same(plain[i], dec[i]) for i in range(3))
        it_plain = list(FitsImageIterableDataset(images, hdu=1))
        it_dec = list(FitsImageIterableDataset(images, hdu=1, cache_layout=layout))
        assert all(_same(a, b) for a, b in zip(it_plain, it_dec))
    with pytest.raises(ValueError, match="cache layout"):
        FitsImageDataset(images, cache_layout="zarr")


def test_stage_decode_derives_beside_staged_files(shared, tmp_path):
    srcs = []
    for i in range(3):
        p = tmp_path / "project" / f"s{i}.fits"
        p.parent.mkdir(exist_ok=True)
        _case("rice_scaled_int16", p)
        srcs.append(str(p))
    out = tmp_path / "nvme"
    with torchfits.stage(
        srcs, to=out, decode="blocks", pin=True, manifest=True, cleanup=True
    ) as staged:
        assert set(staged.decoded) == set(srcs)
        for src in srcs:
            entry = Path(staged.decoded[src])
            assert entry.parent == out and entry.name.endswith(".tfblocks")
            assert store.read_sidecar(entry)["pinned"] is True
            assert _same(_decoded.read_blocks(entry, 1), torchfits.read(src, hdu=1))
        doc = json.loads((out / "torchfits-manifest.json").read_text())
        assert all(e["layout"] == "blocks" and e["decoded"] for e in doc["entries"])
        # A dataset over the original paths with the staging dir as cache_dir
        # reads those entries (no new derivation).
        before = store.stats()["decoded_derivations"]
        ds = FitsImageDataset(
            [staged.mapping[s] for s in srcs],
            hdu=1,
            cache_layout="blocks",
            cache_dir=out,
            return_label=False,
        )
        assert _same(ds[0][0], torchfits.read(srcs[0], hdu=1))
        # ... and so does one over the original paths, read in place.
        ds = FitsImageDataset(
            srcs, hdu=1, cache_layout="blocks", cache_dir=out, return_label=False
        )
        assert _same(ds[2][0], torchfits.read(srcs[2], hdu=1))
        assert store.stats()["decoded_derivations"] == before
    assert not any(Path(staged.decoded[s]).exists() for s in srcs)


def test_make_loader_stage_derives_before_the_first_epoch(shared, tmp_path):
    files = []
    for i in range(3):
        p = tmp_path / f"s{i}.fits"
        _case("rice_uint16", p)
        files.append(str(p))
    ds = FitsImageDataset(files, hdu=1, cache_layout="fits", return_label=False)
    make_loader(ds, batch_size=3, stage=True)
    entries = [e for e in shared.iterdir() if e.name.endswith(".decoded.fits")]
    assert len(entries) == 3
    assert all(store.read_sidecar(e)["pinned"] for e in entries)


# ------------------------------------------------------------------- CLI


def _cli(*argv: str) -> int:
    from torchfits.cli.main import main

    return main(list(argv))


def test_cli_derive_ls_verify_prune(shared, tmp_path, capsys):
    srcs = []
    for i in range(2):
        p = tmp_path / f"s{i}.fits"
        _case("rice_float32_nan", p)
        srcs.append(str(p))
    assert _cli("cache", "stage", *srcs) == 0
    capsys.readouterr()
    assert _cli("cache", "derive", "blocks") == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 2 and all(line.endswith(".phys.tfblocks") for line in lines)
    assert _cli("cache", "ls", "--json") == 0
    rows = json.loads(capsys.readouterr().out)
    assert sorted(r["layout"] for r in rows) == ["blocks", "blocks", "raw", "raw"]
    assert _cli("cache", "ls", "--layout", "blocks") == 0
    assert capsys.readouterr().out.count("blocks") == 2
    blocks = sorted(shared.glob("*.tfblocks"))
    offset = _decoded.open_blocks(blocks[0]).doc["hdus"][1]["offset"]
    with open(blocks[0], "r+b") as fh:
        fh.seek(offset)
        fh.write(b"\x00\x01\x02\x03")
    assert _cli("cache", "verify", "--layout", "blocks") == 4
    assert "checksum" in capsys.readouterr().out
    assert _cli("cache", "du", "--json") == 0
    du = json.loads(capsys.readouterr().out)
    assert du["tiers"][0]["decoded_bytes"] == sum(b.stat().st_size for b in blocks)
    assert _cli("cache", "prune", "--layout", "blocks") == 0
    assert not list(shared.glob("*.tfblocks")) and len(list(shared.glob("*.fits"))) == 2
    assert _cli("cache", "stage", "--decode", "fits", srcs[0]) == 0
    assert capsys.readouterr().out.strip().endswith(".decoded.fits")


# ------------------------------------------------- pinned host -> device


def test_collate_stacks_into_pinned_memory_when_asked(monkeypatch):
    from torchfits.data import collate, fits_collate_fn

    made = []

    def fake_pinned(shape, dtype):
        made.append((shape, dtype))
        return torch.empty(shape, dtype=dtype)

    monkeypatch.setattr(collate, "_pinned_empty", fake_pinned)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    samples = [(torch.full((2, 3), float(i)), torch.tensor(i)) for i in range(4)]
    flux, labels = fits_collate_fn(samples, pin_memory=True)
    assert made == [((4, 2, 3), torch.float32), ((4,), torch.int64)]
    assert torch.equal(flux[3], torch.full((2, 3), 3.0))
    made.clear()
    fits_collate_fn(samples)  # default: plain stack
    assert made == []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    fits_collate_fn(samples, pin_memory=True)  # no CUDA: nothing to pin for
    assert made == []


def test_make_loader_pins_batches_in_the_collate_without_workers(shared, tmp_path):
    p = tmp_path / "a.fits"
    _case("rice_uint16", p)
    ds = FitsImageDataset([str(p)], hdu=1, cache_layout="blocks")
    pinned = make_loader(ds, batch_size=2, pin_memory=True, num_workers=0)
    assert pinned.collate_fn.keywords.get("pin_memory") is True
    workers = make_loader(ds, batch_size=2, pin_memory=True, num_workers=1)
    assert "pin_memory" not in getattr(workers.collate_fn, "keywords", {})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_blocks_to_cuda_through_the_prefetcher(shared, tmp_path):  # pragma: no cover
    files = []
    for i in range(4):
        p = tmp_path / f"a{i}.fits"
        _case("rice_float32_nan", p)
        files.append(str(p))
    ref = torch.stack([torchfits.read(f, hdu=1).unsqueeze(0) for f in files])
    ds = FitsImageDataset(files, hdu=1, cache_layout="blocks", return_label=False)
    batches = list(make_loader(ds, batch_size=4, shuffle=False, device="cuda"))
    assert batches[0].is_cuda and _same(batches[0].cpu(), ref)
    one = _decoded.read_blocks(_derive(Path(files[0]), "blocks"), 1, pin_memory=True)
    assert one.is_pinned() and _same(one, ref[0, 0])
    direct = FitsImageDataset(
        files, hdu=1, cache_layout="blocks", device="cuda", return_label=False
    )
    assert direct[0].is_cuda and _same(direct[0].cpu(), ref[0])


def _rewrite_index(entry: Path, mutate) -> None:
    """Edit a blocks entry's JSON index in place, re-sealing its checksum."""
    import zlib

    head = _decoded._HEAD
    with open(entry, "r+b") as fh:
        fields = list(head.unpack(fh.read(head.size)))
        magic, version, index_len, total, crc, spare, index_offset = fields
        fh.seek(index_offset)
        doc = json.loads(fh.read(index_len))
        mutate(doc["hdus"][0])
        raw = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
        assert index_offset + len(raw) <= total
        fh.seek(index_offset)
        fh.write(raw + b"\0" * max(0, index_len - len(raw)))
        fh.seek(0)
        fh.write(
            head.pack(
                magic, version, len(raw), total, zlib.crc32(raw), spare, index_offset
            )
        )
    _decoded._index_memo.clear()


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda e: e.update(shape=[10**6, 10**6]), id="huge-shape"),
        pytest.param(lambda e: e.update(shape=[-4, 1]), id="negative-dim"),
        pytest.param(lambda e: e.update(shape=[2] * 100), id="too-many-dims"),
        pytest.param(lambda e: e.update(nbytes=e["nbytes"] * 2), id="nbytes-mismatch"),
        pytest.param(lambda e: e.update(offset=10**12), id="offset-past-end"),
        pytest.param(lambda e: e.update(offset=0), id="offset-in-header"),
        pytest.param(lambda e: e.update(dtype="Tensor"), id="bad-dtype"),
    ],
)
@pytest.mark.parametrize("pin_memory", [False, True])
def test_inconsistent_blocks_index_is_refused_before_allocating(
    shared, tmp_path, monkeypatch, mutate, pin_memory
):
    """The index is untrusted data: shape, nbytes, offset and dtype are
    cross-checked against each other and the file size before an array is
    allocated (pin_memory) or mapped from it."""
    src = tmp_path / "a.fits"
    torchfits.write(str(src), torch.ones(16, 16))
    entry = _derive(src, "blocks")
    _rewrite_index(entry, mutate)
    allocated = []
    real_empty = torch.empty
    monkeypatch.setattr(
        torch, "empty", lambda *a, **k: allocated.append(a) or real_empty(*a, **k)
    )
    with pytest.raises(IntegrityError, match="blocks entry for HDU 0"):
        _decoded.read_blocks(entry, 0, pin_memory=pin_memory, verify=False)
    assert allocated == []
    with pytest.raises(IntegrityError, match="blocks entry for HDU 0"):
        _decoded.read_blocks_into(entry, 0, torch.empty(16, 16))


@pytest.mark.parametrize("layout", ["fits", "blocks"])
def test_a_missing_hdu_is_the_requests_error_not_a_damaged_entry(
    tmp_path, monkeypatch, layout
):
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    from torchfits import _decoded
    from torchfits._errors import HDUNotFoundError
    from torchfits.data import FitsTensorDataset

    path = str(tmp_path / "i.fits")
    torchfits.write(path, [torch.zeros(4, 4), torch.ones(4, 4)])
    FitsTensorDataset([path], hdu=1, cache_layout=layout, return_label=False)[0]
    entry = _decoded.derived_path(_decoded.origin_of(path), layout)
    assert entry.exists()
    with pytest.raises(HDUNotFoundError):
        FitsTensorDataset([path], hdu="NOPE", cache_layout=layout, return_label=False)[
            0
        ]
    assert entry.exists()  # not dropped


@pytest.mark.parametrize("layout", ["raw", "fits", "blocks"])
def test_a_relative_path_is_in_the_current_folder(tmp_path, monkeypatch, layout):
    """What this process has noted about a name belongs to one folder."""
    for value, folder in enumerate(("a", "b")):
        (tmp_path / folder).mkdir()
        torchfits.write(
            str(tmp_path / folder / "x.fits"), torch.full((4, 4), float(value))
        )
    images = FitsImageDataset(["x.fits"], return_label=False, cache_layout=layout)
    for _again in range(3):
        for value, folder in enumerate(("a", "b")):
            monkeypatch.chdir(tmp_path / folder)
            assert images[0].unique().tolist() == [value]
