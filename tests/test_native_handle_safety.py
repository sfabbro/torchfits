"""Handle-level calls must keep the HDU cursor honest and never touch a freed fitsfile.

- get_num_hdus walks CFITSIO to the last HDU; a later read on the same handle
  returned that HDU instead of the one asked for.
- A table read through a handle left the image cursor on the table HDU.
- A closed handle handed nullptr to CFITSIO (SIGSEGV), and a TableReader built
  on a handle kept a dangling pointer after the handle was closed.

The crash cases run in a subprocess so a regression fails instead of killing
the test session.
"""

import subprocess
import sys
import textwrap

import numpy as np
import pytest
import torch

import torchfits
import torchfits._C as C
from torchfits._table.write import write as write_table


@pytest.fixture
def image_file(tmp_path):
    path = tmp_path / "two.fits"
    torchfits.write(
        str(path),
        [torch.zeros(8, 8, dtype=torch.float32), torch.ones(32, 32, dtype=torch.int16)],
        overwrite=True,
    )
    return str(path)


def test_num_hdus_does_not_move_the_read_cursor(image_file):
    f = C.open_fits_file(image_file, "r")
    assert tuple(f.read_tensor(0).shape) == (8, 8)
    assert C.get_num_hdus(f) == 2
    assert f.get_num_hdus() == 2
    assert tuple(f.read_tensor(0).shape) == (8, 8)
    assert tuple(C.read_full(f, 0).shape) == (8, 8)
    f.close()


def test_table_read_through_handle_keeps_image_cursor(tmp_path):
    path = tmp_path / "img_tab.fits"

    class _TableHDU:  # shape understood by the native write_hdus
        _raw_data = {"A": torch.arange(3, dtype=torch.int32)}
        header = {}

    image = {"data": torch.arange(16, dtype=torch.int32).reshape(4, 4)}
    C.write_fits_file(str(path), [image, _TableHDU()], True)
    f = C.open_fits_file(str(path), "r")
    assert torch.equal(
        f.read_tensor(0), torch.arange(16, dtype=torch.int32).reshape(4, 4)
    )
    assert C.read_fits_table_from_handle(f, 1)["A"].tolist() == [0, 1, 2]
    assert torch.equal(
        f.read_tensor(0), torch.arange(16, dtype=torch.int32).reshape(4, 4)
    )
    f.close()


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_closed_handle_raises_instead_of_crashing(image_file):
    res = _run(
        f"""
        import torchfits._C as C
        f = C.open_fits_file({image_file!r}, "r")
        f.close()
        for call in (lambda: C.get_num_hdus(f), lambda: C.read_fits_table_from_handle(f, 1)):
            try:
                call()
            except RuntimeError as exc:
                assert "closed" in str(exc), exc
            else:
                raise SystemExit("closed handle did not raise")
        print("ok")
        """
    )
    assert res.returncode == 0, (res.returncode, res.stderr)
    assert res.stdout.strip() == "ok"


def test_table_reader_outlives_closed_handle(tmp_path):
    path = tmp_path / "tab.fits"
    write_table(str(path), {"A": np.arange(5, dtype=np.int32)}, overwrite=True)
    res = _run(
        f"""
        import gc
        import torchfits._C as C
        f = C.open_fits_file({str(path)!r}, "r")
        tr = C.TableReader(f, 1)
        f.close()
        del f
        gc.collect()
        print(tr.read_rows(["A"])["A"].tolist())
        """
    )
    assert res.returncode == 0, (res.returncode, res.stderr)
    assert res.stdout.strip() == "[0, 1, 2, 3, 4]"


def test_table_read_through_write_handle_sees_unflushed_rows(tmp_path):
    """A table written through a handle must read back before the handle is closed.

    The reader validated the HDU extent and read rows from the file on disk,
    which CFITSIO had not flushed yet ("exceeds physical file size 0").
    """
    path = str(tmp_path / "hw.fits")

    class _TableHDU:
        _raw_data = {"A": torch.arange(5, dtype=torch.int32)}
        header = {}
        _schema = None

    f = C.open_fits_file(path, "w")
    f.write_hdus([{"data": torch.zeros(1, dtype=torch.uint8)}, _TableHDU()], True)
    assert C.read_fits_table_from_handle(f, 1)["A"].tolist() == [0, 1, 2, 3, 4]
    assert C.read_fits_table_rows_from_handle(f, 1, ["A"], 2, 2)["A"].tolist() == [1, 2]
    f.close()


def test_close_flushes_write_handle_with_live_table_reader(tmp_path):
    """close() deferred fits_close_file while a TableReader borrowed the handle,
    and flushed nothing: another process saw the file truncated."""
    path = str(tmp_path / "borrow.fits")

    class _TableHDU:
        _raw_data = {"A": torch.arange(5000, dtype=torch.int64)}
        header = {}
        _schema = None

    f = C.open_fits_file(path, "w")
    f.write_hdus([{"data": torch.arange(10, dtype=torch.int32)}, _TableHDU()], True)
    reader = C.TableReader(f, 1)
    f.write_hdus([_TableHDU()], False)
    f.close()
    res = _run(
        f"""
        import torchfits
        print(torchfits.read({path!r}, hdu=2)["A"][-1].item())
        """
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "4999"
    assert reader.read_rows(["A"])["A"][-1].item() == 4999
    del reader


def test_subset_reader_on_a_truncated_file_raises_instead_of_sigbus(tmp_path):
    """A SubsetReader on an 8x8 uint8 image died with SIGBUS (exit 135) on
    read(0, 0, 2, 2) after the file was truncated to 0 bytes: its mapping
    was sized when the reader opened."""
    code = textwrap.dedent(
        """
        import os, sys, torch, torchfits._C as C
        p = sys.argv[1]
        pixels = torch.arange(64, dtype=torch.uint8).reshape(8, 8)
        C.write_fits_file(p, [{"data": pixels}], True)
        reader = C.SubsetReader(p, 0)
        assert torch.equal(reader.read(0, 0, 2, 2), pixels[:2, :2])
        os.truncate(p, 0)
        try:
            reader.read(0, 0, 2, 2)
        except RuntimeError as exc:
            print("raised", exc)
        else:
            print("returned")
        """
    )
    res = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "img.fits")],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert res.returncode == 0, (res.returncode, res.stderr)
    assert res.stdout.startswith("raised") and "truncated" in res.stdout
