"""A null inside an Arrow cell is refused like a null cell.

append_rows refused an int32 column with a null, but a fixed-size int32
cell [1, None] went through float64 NaN and was stored as -2147483648 with
no TNULL, so it read back as the number [1, -2147483648].
"""

import numpy as np
import pyarrow as pa
import pytest

import torchfits.table as table


@pytest.mark.parametrize(
    "column",
    [
        pa.array([[1, None]], type=pa.list_(pa.int32(), 2)),
        pa.array([[1, None]], type=pa.list_(pa.int32())),
        pa.array([None, [1, 2]], type=pa.list_(pa.int32(), 2)),
    ],
)
def test_append_rows_refuses_null_cell_elements(tmp_path, column):
    path = str(tmp_path / "t.fits")
    table.write(path, {"V": np.arange(6, dtype=np.int32).reshape(3, 2)})
    with pytest.raises(ValueError, match="contains nulls"):
        table.append_rows(path, pa.table({"V": column}))
    assert table.read(path)["V"].to_pylist() == [[0, 1], [2, 3], [4, 5]]


def test_append_rows_of_complete_cells_still_works(tmp_path):
    path = str(tmp_path / "t.fits")
    table.write(path, {"V": np.arange(6, dtype=np.int32).reshape(3, 2)})
    table.append_rows(path, {"V": np.array([[7, 8]], dtype=np.int32)})
    assert table.read(path)["V"].to_pylist()[-1] == [7, 8]
