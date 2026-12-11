"""A schema TFORM repeat must match the payload's elements per row.

write_table_hdu applied a schema repeat check only to bit ('X') columns. A
1-d int32 [1, 2, 3, 4, 5, 6] written as '3J' made a table of six rows of
three, read back as shape (6, 3) with the last four rows zero.
"""

import numpy as np
import pytest

import torchfits
import torchfits._C as cpp


@pytest.mark.parametrize(
    ("values", "fmt"),
    [
        (np.arange(1, 7, dtype=np.int32), "3J"),
        (np.arange(1, 7, dtype=np.int32).reshape(3, 2), "3J"),
        (np.arange(1, 7, dtype=np.int32).reshape(2, 3), "1J"),
        (np.arange(1, 7, dtype=np.float64).reshape(2, 3), "D"),
    ],
)
def test_schema_repeat_mismatch_raises(tmp_path, values, fmt):
    path = str(tmp_path / "r.fits")
    with pytest.raises(ValueError, match="elements per row"):
        cpp.write_fits_table(path, {"a": values}, {}, True, {"a": {"format": fmt}})
    with pytest.raises(ValueError, match="elements per row"):
        torchfits.table.write(path, {"a": values}, schema={"a": {"format": fmt}})


@pytest.mark.parametrize(
    ("values", "fmt"),
    [
        (np.arange(1, 7, dtype=np.int32).reshape(2, 3), "3J"),
        (np.arange(1, 7, dtype=np.int32), "1J"),
        (np.arange(1, 7, dtype=np.int32), "J"),
    ],
)
def test_matching_schema_repeat_roundtrips(tmp_path, values, fmt):
    path = str(tmp_path / "ok.fits")
    torchfits.table.write(path, {"a": values}, schema={"a": {"format": fmt}})
    assert torchfits.read(path, hdu=1)["a"].tolist() == values.tolist()
