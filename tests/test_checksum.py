from __future__ import annotations

import torch

import torchfits


def test_file_checksum_roundtrip_and_corruption(tmp_path):
    path = tmp_path / "chk.fits"
    data = torch.arange(12, dtype=torch.float32).reshape(3, 4)

    torchfits.write(str(path), data, header={"FOO": 1}, overwrite=True)

    # No keywords yet — ok=True (not corrupt, just nothing to verify).
    out = torchfits.verify_checksums(str(path), hdu=0)
    assert out["datastatus"] == 0
    assert out["hdustatus"] == 0
    assert out["ok"] is True
    assert out["status"] == "no_checksums"
    # Deep-review unit 10, TS-007: the no-checksums case also has to report
    # `present=False`. Three other tests assert `present is True`, so
    # flipping this one branch to True was completely silent.
    assert out["present"] is False

    torchfits.write_checksums(str(path), hdu=0)
    out = torchfits.verify_checksums(str(path), hdu=0)
    assert out["ok"] is True

    # Corrupt an unrelated header keyword: DATASUM should remain valid, CHECKSUM should fail.
    with open(path, "r+b") as f:
        raw = f.read()
        needle = b"FOO     ="
        idx = raw.find(needle)
        assert idx != -1
        card = bytearray(raw[idx : idx + 80])
        one = card.find(b"1")
        assert one != -1
        card[one : one + 1] = b"2"
        f.seek(idx)
        f.write(card)

    out = torchfits.verify_checksums(str(path), hdu=0)
    assert out["datastatus"] == 1
    assert out["hdustatus"] == -1
    assert out["ok"] is False


def test_checksums_that_need_another_header_block(tmp_path, monkeypatch):
    """Two more cards can be too many for the header. Then the data move, but only once."""
    from torchfits import _native

    path = tmp_path / "full.fits"
    data = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    torchfits.write(str(path), data, header={"FOO": 1}, overwrite=True)
    torchfits.insert_hdu(str(path), data + 1, index=1)
    for hdu in (0, 1):
        free = torchfits._io_engine._header_space.header_free_cards(str(path), hdu)
        torchfits.update_header(
            str(path), {f"KEY{i}": i for i in range(free - 1)}, hdu=hdu
        )
    before = path.read_bytes()
    moved = []
    assemble = _native.assemble_file

    def watch(target, pieces, **more):
        moved.append(pieces)
        return assemble(target, pieces, **more)

    monkeypatch.setattr(_native, "assemble_file", watch)
    for hdu in (0, 1):
        moved.clear()
        torchfits.write_checksums(str(path), hdu=hdu)
        # The bytes up to the end of the header, and those behind it.
        ((_, first, split),), ((_, start, end),) = moved
        assert (first, end) == (0, None) and split == start > 0
    after = path.read_bytes()
    assert len(after) == len(before) + 2 * 2880
    for hdu in (0, 1):
        assert torchfits.verify_checksums(str(path), hdu=hdu)["status"] == "ok"
        assert torch.equal(torchfits.read(str(path), hdu=hdu), data + hdu)
        assert torchfits.read_header(str(path), hdu=hdu)["KEY7"] == 7
    assert [entry.name for entry in tmp_path.iterdir()] == ["full.fits"]


def test_write_checksum_kwarg_covers_every_path(tmp_path):
    """write(..., checksum=True) stamps DATASUM/CHECKSUM on all HDUs."""
    import torchfits as tf
    from torchfits.hdu import HDUList, TensorHDU

    # Single image.
    p = tmp_path / "img.fits"
    tf.write(str(p), torch.ones(4, 4), overwrite=True, checksum=True)
    assert tf.verify_checksums(str(p), hdu=0)["status"] == "ok"

    # Dict table (extension HDU).
    t = tmp_path / "tab.fits"
    tf.write(str(t), {"x": torch.arange(5)}, overwrite=True, checksum=True)
    assert tf.verify_checksums(str(t), hdu=1)["status"] == "ok"

    # HDUList.
    m = tmp_path / "multi.fits"
    hdul = HDUList([TensorHDU(torch.zeros(3, 3)), TensorHDU(torch.ones(2, 2))])
    tf.write(str(m), hdul, overwrite=True, checksum=True)
    for hdu in range(tf.read_num_hdus(str(m))):
        assert tf.verify_checksums(str(m), hdu=hdu)["status"] == "ok"

    # Overwrite-in-place path (temp + os.replace).
    tf.write(str(m), hdul, overwrite=True, checksum=True)
    assert tf.verify_checksums(str(m), hdu=0)["status"] == "ok"

    # Compressed image and compressed table.
    c = tmp_path / "comp.fits"
    tf.write(
        str(c),
        torch.arange(64, dtype=torch.float32).reshape(8, 8),
        overwrite=True,
        compress="RICE_1",
        checksum=True,
    )
    assert tf.verify_checksums(str(c), hdu=0)["status"] == "ok"
    ct = tmp_path / "comp_table.fits"
    tf.write(
        str(ct),
        {"x": torch.arange(5)},
        overwrite=True,
        compress="RICE_1",
        checksum=True,
    )
    assert tf.verify_checksums(str(ct), hdu=1)["status"] == "ok"

    # Default stays unchanged: no keywords written.
    d = tmp_path / "plain.fits"
    tf.write(str(d), torch.ones(2, 2), overwrite=True)
    assert tf.verify_checksums(str(d), hdu=0)["status"] == "no_checksums"


def test_verify_datasum_only_reports_ok_not_fail(tmp_path):
    """A correct DATASUM with no CHECKSUM is not corruption (ffvcks: 1/0)."""
    path = tmp_path / "ds_only.fits"
    torchfits.write(str(path), torch.zeros(2, 2), overwrite=True, checksum=True)
    with open(path, "r+b") as f:
        raw = f.read()
        idx = raw.find(b"CHECKSUM")
        assert idx != -1
        f.seek(idx)
        f.write(b" " * 80)
    out = torchfits.verify_checksums(str(path), hdu=0)
    assert out["datastatus"] == 1
    assert out["hdustatus"] == 0
    assert out["status"] == "ok"
    assert out["ok"] is True
    assert out["present"] is True


def test_checksum_api_accepts_numpy_integer_hdu(tmp_path):
    import numpy as np

    path = tmp_path / "np_hdu.fits"
    torchfits.write(str(path), torch.zeros(2, 2), overwrite=True)
    torchfits.write_checksums(str(path), hdu=np.int64(0))
    assert torchfits.verify_checksums(str(path), hdu=np.int64(0))["status"] == "ok"


def test_write_checksums_invalidates_cached_header(tmp_path):
    # On a filesystem with coarse mtimes the stamped file keeps its size and
    # mtime, so the header cached before write_checksums used to be served.
    import os

    path = str(tmp_path / "ckc.fits")
    torchfits.write(path, torch.ones(3, 3))
    st = os.stat(path)
    assert "CHECKSUM" not in torchfits.read_header(path, 0)
    torchfits.write_checksums(path, 0)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert os.stat(path).st_size == st.st_size
    assert "CHECKSUM" in torchfits.read_header(path, 0)


def test_verify_refuses_a_data_unit_past_the_end_of_file(tmp_path):
    # A header declaring far more data than the file holds made ffvcks walk
    # every missing block (tens of seconds of CPU for a 2**31-row lie) before
    # a bare "Failed to verify FITS checksums".
    import time

    import numpy as np
    import pytest

    path = tmp_path / "lie.fits"
    torchfits.table.write(
        str(path), {"A": np.arange(10, dtype=np.int64)}, checksum=True
    )
    raw = bytearray(path.read_bytes())
    card = raw.find(b"NAXIS2  =")
    assert card > 0
    raw[card : card + 80] = f"{'NAXIS2':<8}= {2**31:>20}".ljust(80).encode()
    path.write_bytes(bytes(raw))
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="truncated"):
        torchfits.verify_checksums(str(path), 1)
    assert time.monotonic() - start < 5
    assert torchfits.verify_checksums(str(path), 0)["ok"]
