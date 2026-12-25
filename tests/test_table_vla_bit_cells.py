"""Bool cells for a variable-length bit column are refused up front.

``table.write`` / ``table.writer`` with ``format='1PX'`` (or ``'1QX'``) and
bool cells reached CFITSIO, which failed with "not a logical (L) column".
Without the format they are written as ``PL`` and read back.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits

CELLS = [np.array([True, False, True]), np.array([False])]


@pytest.mark.parametrize("fmt", ["1PX", "1QX(3)"])
@pytest.mark.parametrize(
    "cells",
    [CELLS, [torch.tensor([True, False]), torch.tensor([True])], [[True], [False]]],
    ids=["numpy", "torch", "lists"],
)
def test_table_write_refuses_bool_cells_for_a_bit_vla(tmp_path, fmt, cells):
    path = tmp_path / "t.fits"
    with pytest.raises(
        ValueError, match=r"column 'x' has format .*: bool cells cannot be"
    ):
        torchfits.table.write(str(path), {"x": cells}, schema={"x": {"format": fmt}})
    assert not path.exists()


def test_table_writer_refuses_bool_cells_for_a_bit_vla(tmp_path):
    path = tmp_path / "t.fits"
    with pytest.raises(ValueError, match="bool cells cannot be"):
        with torchfits.table.writer(str(path), schema={"x": {"format": "1PX"}}) as w:
            w.write({"x": CELLS})


def test_bool_cells_without_a_format_read_back(tmp_path):
    path = str(tmp_path / "t.fits")
    torchfits.table.write(path, {"x": CELLS})
    assert torchfits.read_header(path, hdu=1)["TFORM1"].startswith("1PL")
    assert torchfits.table.read(path).to_pydict() == {
        "x": [[True, False, True], [False]]
    }
