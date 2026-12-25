"""The memory of a table for Arrow lives as long as Arrow needs it."""

import gc

import numpy as np

import torchfits


def test_arrow_table_keeps_the_native_column_storage_alive(tmp_path):
    """Arrow takes the columns over without a copy, and frees them itself."""
    values = np.arange(4096, dtype=np.float64)
    path = tmp_path / "zero_copy_lifetime.fits"
    torchfits.table.write(str(path), {"X": values}, overwrite=True)

    arrow_table = torchfits.table.read(str(path))
    gc.collect()
    # Reuse freed heap memory: a dangling Arrow buffer would now read garbage.
    junk = np.full(8 * 1024 * 1024, 7.0)
    try:
        assert arrow_table.column("X").to_pylist() == values.tolist()
    finally:
        del junk
