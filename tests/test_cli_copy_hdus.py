"""``torchfits copy -e``: extract HDUs into a new file (CLI parity).

The imcopy / ftcopy task "write extension N as its own file". Data units are
copied byte for byte; only an HDU that changes role (image extension ->
primary, primary -> image extension) gets a rewritten header, with its
checksums restamped. A CFITSIO ``[...]`` filter on a copy input used to be
stripped silently (the whole file was copied); it is now a usage error.
"""

from __future__ import annotations

import bz2
import gzip

import numpy as np
import pytest
import torch

import torchfits
from torchfits._io_engine._hdu_splice import scan_hdus
from torchfits.cli.main import main


@pytest.fixture
def mef(tmp_path):
    path = tmp_path / "mef.fits"
    torchfits.write(
        str(path),
        torch.arange(12, dtype=torch.int16).reshape(3, 4),
        header={"OBSERVER": "me"},
        checksum=True,
    )
    torchfits.insert_hdu(
        str(path),
        torch.linspace(0, 1, 20).reshape(4, 5),
        index=1,
        header={"EXTNAME": "SCI", "GAIN": 2.5},
    )
    torchfits.write_checksums(str(path), hdu=1)
    with torchfits.table.writer(str(path), append=True, extname="CAT") as writer:
        writer.write({"ID": np.arange(7, dtype=np.int32)})
    return path


def _data_bytes(path, index):
    _start, data_start, end, _raw = scan_hdus(str(path))[index]
    with open(path, "rb") as fh:
        fh.seek(data_start)
        return fh.read(end - data_start)


def _checksums_ok(path):
    with torchfits.open(str(path)) as hdul:
        count = len(hdul)
    return all(torchfits.verify_checksums(str(path), hdu=i)["ok"] for i in range(count))


def test_image_extension_becomes_primary(mef, tmp_path):
    out = tmp_path / "sci.fits"
    assert main(["copy", str(mef), str(out), "-e", "1"]) == 0
    header = torchfits.read_header(str(out), 0)
    assert header["SIMPLE"] is True and header["EXTNAME"] == "SCI"
    assert header["GAIN"] == 2.5 and "XTENSION" not in header
    assert _data_bytes(out, 0) == _data_bytes(mef, 1)
    assert torch.equal(torchfits.read(str(out)), torchfits.read(str(mef), hdu=1))
    assert torchfits.verify_checksums(str(out), hdu=0)["status"] == "ok"


def test_table_gets_empty_primary_and_reorder(mef, tmp_path):
    out = tmp_path / "cat.fits"
    assert main(["copy", str(mef), str(out), "-e", "2,0"]) == 0
    hdus = scan_hdus(str(out))
    assert len(hdus) == 3
    assert torchfits.read_header(str(out), 0)["NAXIS"] == 0
    assert hdus[1][3] == scan_hdus(str(mef))[2][3]  # table header verbatim
    assert _data_bytes(out, 1) == _data_bytes(mef, 2)
    moved = torchfits.read_header(str(out), 2)
    assert moved["XTENSION"] == "IMAGE" and moved["OBSERVER"] == "me"
    assert _data_bytes(out, 2) == _data_bytes(mef, 0)
    assert _checksums_ok(out)


def test_primary_selection_is_byte_identical(mef, tmp_path):
    out = tmp_path / "p.fits"
    assert main(["copy", str(mef), str(out), "-e", "0,2"]) == 0
    src = mef.read_bytes()
    spans = scan_hdus(str(mef))
    want = src[: spans[0][2]] + src[spans[2][0] : spans[2][2]]
    assert out.read_bytes() == want


def test_gzip_input_and_output(mef, tmp_path):
    gz = tmp_path / "mef.fits.gz"
    gz.write_bytes(gzip.compress(mef.read_bytes()))
    out = tmp_path / "sci.fits.gz"
    assert main(["copy", str(gz), str(out), "-e", "1"]) == 0
    assert out.read_bytes()[:2] == b"\x1f\x8b"
    assert torch.equal(torchfits.read(str(out)), torchfits.read(str(mef), hdu=1))


def test_bzip2_table_hdu_copy_and_compression(mef, tmp_path):
    source = tmp_path / "mef.fits.bz2"
    source.write_bytes(bz2.compress(mef.read_bytes()))
    out = tmp_path / "table.fits"
    assert main(["copy", str(source), str(out), "-e", "2"]) == 0
    assert _data_bytes(out, 1) == _data_bytes(mef, 2)
    packed = tmp_path / "mef.fits.fz"
    assert main(["compress", "--algorithm", "GZIP_1", str(source), str(packed)]) == 0
    assert _data_bytes(packed, 3) == _data_bytes(mef, 2)


def test_batch_with_out_dir(mef, tmp_path):
    other = tmp_path / "other.fits"
    other.write_bytes(mef.read_bytes())
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    code = main(["copy", str(mef), str(other), "--out-dir", str(out_dir), "-e", "2"])
    assert code == 0
    for name in ("mef.fits", "other.fits"):
        assert torchfits.table.read(str(out_dir / name), hdu=1).num_rows == 7


@pytest.mark.parametrize("hdu", ["3", "1,1", "x"])
def test_bad_selection_is_usage_error(mef, tmp_path, hdu):
    out = tmp_path / "o.fits"
    assert main(["copy", str(mef), str(out), "-e", hdu]) == 2
    assert not out.exists()


def test_cfitsio_filter_is_refused_not_ignored(mef, tmp_path, capsys):
    out = tmp_path / "o.fits"
    assert main(["copy", f"{mef}[1]", str(out)]) == 2
    assert "-e" in capsys.readouterr().err
    assert not out.exists()
