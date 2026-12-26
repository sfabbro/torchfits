"""A write that fails part-way leaves the original file byte-identical.

Every whole-file writer and HDU edit writes to a hidden sibling temp file and
publishes it only on success. Here no file may get longer than a few blocks,
as if the disk were full, so that a write fails after some bytes already
reached the temp file. The target is unchanged then, and no temp file is left
behind.
"""

import contextlib
import os
import tempfile

import numpy as np
import pytest
import torch

import torchfits
from torchfits import table

resource = pytest.importorskip("resource")


@contextlib.contextmanager
def _files_up_to(size):
    """No write of this process gets past the first ``size`` bytes of a file
    (EFBIG; Python ignores the signal that comes with it)."""
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (size, hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))


# Enough for a header and a few pixels, and for a file with one small HDU.
HEADER, SMALL = 3000, 9000


@pytest.fixture
def original(tmp_path):
    path = tmp_path / "orig.fits"
    torchfits.write(
        str(path),
        torchfits.HDUList(
            [
                torchfits.TensorHDU(torch.arange(12.0).reshape(3, 4)),
                torchfits.TableHDU({"A": torch.arange(5)}),
                torchfits.TensorHDU(torch.ones(2, 2)),
            ]
        ),
    )
    return path


def _assert_untouched(path, before):
    assert path.read_bytes() == before
    assert sorted(os.listdir(path.parent)) == [path.name], "temp file left behind"
    torchfits.clear_file_cache()
    assert torch.equal(
        torchfits.read(str(path), hdu=0), torch.arange(12.0).reshape(3, 4)
    )


@pytest.mark.parametrize("compress", [False, "GZIP_1"])
@pytest.mark.parametrize(
    "data",
    [
        torch.rand(100, 100),
        torchfits.HDUList([torchfits.TensorHDU(torch.rand(100, 100))]),
        {"B": torch.arange(30_000)},
    ],
    ids=["image", "hdulist", "table"],
)
def test_write_overwrite_failure_keeps_original(original, data, compress):
    before = original.read_bytes()
    with _files_up_to(HEADER), pytest.raises(RuntimeError, match="File too large"):
        torchfits.write(str(original), data, overwrite=True, compress=compress)
    _assert_untouched(original, before)


@pytest.mark.parametrize("compress", [False, True])
def test_table_write_overwrite_failure_keeps_original(original, compress):
    before = original.read_bytes()
    with (
        _files_up_to(HEADER),
        pytest.raises((RuntimeError, OSError), match="File too large"),
    ):
        table.write(
            str(original), {"B": np.arange(30_000)}, overwrite=True, compress=compress
        )
    _assert_untouched(original, before)


def test_write_new_file_failure_creates_nothing(tmp_path):
    with _files_up_to(HEADER), pytest.raises(RuntimeError, match="File too large"):
        torchfits.write(str(tmp_path / "new.fits"), torch.zeros(100, 100))
    assert os.listdir(tmp_path) == []


EDITS = {
    "insert": lambda p: torchfits.insert_hdu(p, torch.zeros(20, 20), index=1),
    "insert_primary": lambda p: torchfits.insert_hdu(p, torch.zeros(20, 20), index=0),
    "replace": lambda p: torchfits.replace_hdu(p, 2, torch.zeros(300)),
    "replace_table": lambda p: torchfits.replace_hdu(p, 1, {"A": torch.arange(200)}),
    "delete": lambda p: torchfits.delete_hdu(p, 1),
    "delete_primary": lambda p: torchfits.delete_hdu(p, 0),
}


@pytest.mark.parametrize(
    ("edit", "room"),
    [
        *((edit, HEADER) for edit in sorted(EDITS)),
        # The new HDU is written, and the file that gets it is not.
        *((edit, SMALL) for edit in sorted(EDITS) if edit != "delete_primary"),
    ],
)
def test_hdu_edit_failure_keeps_original(
    tmp_path_factory, monkeypatch, original, edit, room
):
    scratch = tmp_path_factory.mktemp("scratch")
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    if edit == "delete_primary":
        # Deleting HDU 0 needs an IMAGE extension at index 1.
        torchfits.delete_hdu(str(original), 1)
    before = original.read_bytes()
    with _files_up_to(room), pytest.raises(RuntimeError, match="File too large"):
        EDITS[edit](str(original))
    assert original.read_bytes() == before
    assert os.listdir(original.parent) == [original.name], "temp file left behind"
    assert os.listdir(scratch) == []
