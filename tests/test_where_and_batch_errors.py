"""WHERE on large tables must not full-read; batch path errors must propagate."""

from __future__ import annotations

import os
import re
from unittest import mock

import pytest
import torch

import torchfits
from torchfits import io
from torchfits._table import _read_where as where_mod


def test_torch_where_filter_skips_large_tables(tmp_path):
    """Large NAXIS2 must not materialize all rows via torch WHERE."""
    path = str(tmp_path / "large.fits")
    header = {
        "NAXIS2": where_mod._TORCH_WHERE_MAX_ROWS + 1,
        "TFIELDS": 1,
        "TTYPE1": "MAG",
        "TFORM1": "E",
    }

    with (
        mock.patch.object(
            where_mod,
            "_compile_where_to_simple_predicates",
            return_value=[("MAG", "<", 50.0)],
        ),
        mock.patch("torchfits._C", create=True) as cpp,
    ):
        cpp.read_fits_table.side_effect = AssertionError(
            "must not full-read large table"
        )
        result = where_mod._try_torch_tensor_where_filter(
            pa=mock.Mock(),
            path=path,
            hdu=1,
            columns=["MAG"],
            where="MAG < 50.0",
            row_slice=None,
            rows=None,
            mmap=True,
            decode_bytes=False,
            encoding="ascii",
            strip=True,
            header=header,
        )
    assert result is None
    cpp.read_fits_table.assert_not_called()


def test_torch_where_filter_still_runs_for_small_tables(tmp_path):
    """Small tables keep the torch mask path."""
    path = str(tmp_path / "small.fits")
    header = {
        "NAXIS2": 4,
        "TFIELDS": 1,
        "TTYPE1": "MAG",
        "TFORM1": "E",
    }
    mag = torch.tensor([10.0, 20.0, 60.0, 70.0], dtype=torch.float32)

    with (
        mock.patch.object(
            where_mod,
            "_compile_where_to_simple_predicates",
            return_value=[("MAG", "<", 50.0)],
        ),
        mock.patch("torchfits._C", create=True) as cpp,
    ):
        cpp.read_fits_table.return_value = {"MAG": mag}
        import pyarrow as pa

        result = where_mod._try_torch_tensor_where_filter(
            pa=pa,
            path=path,
            hdu=1,
            columns=["MAG"],
            where="MAG < 50.0",
            row_slice=None,
            rows=None,
            mmap=False,
            decode_bytes=False,
            encoding="ascii",
            strip=True,
            header=header,
        )
    assert result is not None
    assert result.num_rows == 2
    assert result.column("MAG").to_pylist() == pytest.approx([10.0, 20.0])
    cpp.read_fits_table.assert_called_once_with(path, 1, ["MAG"], False)


@pytest.fixture
def unreadable_together(monkeypatch):
    """The native read of many files fails with this error."""
    from bolide import _native

    def fail_with(error):
        def read_images(*_args):
            raise error

        monkeypatch.setattr(_native, "read_images", read_images)

    return fail_with


def test_list_read_falls_back_to_single_reads(tmp_path, unreadable_together):
    """A failed native batch read degrades to per-file reads, so the eventual
    error (if any) names the file that failed rather than the whole batch."""
    paths = [str(tmp_path / name) for name in ("a.fits", "b.fits")]
    for i, path in enumerate(paths):
        torchfits.write(path, torch.full((2, 2), float(i)))
    unreadable_together(RuntimeError("batch boom"))
    assert [image[0, 0].item() for image in torchfits.read(paths)] == [0.0, 1.0]
    os.unlink(paths[1])
    with pytest.raises(FileNotFoundError, match="b.fits"):
        torchfits.read(paths)


def test_read_batch_raises_naming_corrupt_path(tmp_path):
    """One corrupt file in a batch of three must raise RuntimeError naming it.

    Batch contract (1.2): read_batch never returns a silently shortened /
    misaligned list — a bad path raises RuntimeError naming that path
    (``strict=True`` re-raises the original typed failure). Callers wanting to
    skip bad files catch per call and drive single reads themselves.
    """
    paths = []
    for name, value in (("a.fits", 1.0), ("b.fits", 2.0), ("c.fits", 3.0)):
        p = tmp_path / name
        torchfits.write(str(p), torch.full((4, 4), value), overwrite=True)
        paths.append(str(p))
    bad = tmp_path / "b.fits"
    bad.write_bytes(b"not a fits file" * 200)
    paths[1] = str(bad)

    with pytest.raises(RuntimeError, match=re.escape(str(bad))):
        io.read_batch(paths)

    # strict=True keeps the original error unrewritten (no read_batch wrapper).
    with pytest.raises(RuntimeError) as strict_err:
        io.read_batch(paths, strict=True)
    assert str(bad) in str(strict_err.value)
    assert "read_batch: failed to read" not in str(strict_err.value)


def test_list_read_does_not_swallow_keyboardinterrupt(tmp_path, unreadable_together):
    """Unexpected exceptions must propagate."""
    path = str(tmp_path / "a.fits")
    torchfits.write(path, torch.zeros(2, 2))
    unreadable_together(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        torchfits.read([path])


def test_read_batch_propagates_fatal_errors_unwrapped():
    """Fatal programmatic errors must propagate unwrapped, even with strict=False."""
    from torchfits._io_engine import batch as batch_mod

    read_func = mock.Mock(side_effect=TypeError("this is a type error"))
    log = mock.Mock()

    with pytest.raises(TypeError, match="this is a type error"):
        batch_mod.read_batch(
            read_func, io._READ_EXC_TYPES, log, ["a.fits"], strict=False
        )


def test_read_batch_strict_reports_the_path_that_failed(tmp_path):
    """strict=True raised FITSFileNotFoundError for a *later* missing file.

    After the native batch read failed, strict=True translated that error
    against every path in turn, so with [good, corrupt, missing] the missing
    file's lookup error replaced the corrupt file's real failure. The first
    failing path now raises exactly what a single read() of it raises.
    """
    good = str(tmp_path / "good.fits")
    torchfits.write(good, torch.ones(4, 4), overwrite=True)
    bad = tmp_path / "bad.fits"
    bad.write_bytes(b"not a fits file" * 200)
    missing = str(tmp_path / "missing.fits")

    with pytest.raises(RuntimeError) as single:
        torchfits.read(str(bad))
    with pytest.raises(RuntimeError) as batch:
        io.read_batch([good, str(bad), missing], strict=True)
    assert not isinstance(batch.value, FileNotFoundError)
    assert type(batch.value) is type(single.value)
    assert str(batch.value) == str(single.value)

    with pytest.raises(FileNotFoundError, match="missing.fits"):
        io.read_batch([good, missing, str(bad)], strict=True)


def test_read_batch_strict_reads_table_hdus_like_non_strict(tmp_path):
    """strict=True raised on table HDUs that strict=False reads."""
    import numpy as np

    tab = str(tmp_path / "tab.fits")
    torchfits.table.write(tab, {"a": np.arange(3, dtype=np.int32)})
    loose = io.read_batch([tab, tab], hdu=1)
    strict = io.read_batch([tab, tab], hdu=1, strict=True)
    assert len(strict) == len(loose) == 2
    for a, b in zip(loose, strict):
        assert type(a) is type(b)
        assert a["a"].tolist() == b["a"].tolist() == [0, 1, 2]
