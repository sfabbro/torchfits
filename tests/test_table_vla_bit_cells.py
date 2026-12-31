"""Columns whose cells have different numbers of bits (``PX`` and ``QX``).

The events of Hitomi's hard X-ray imager have one. torchfits read such a column, but
every function that writes refused its cells.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits
from torchfits import table

ROWS = [[True, False, True], [], [i % 3 == 0 for i in range(20)], [False]]
SCHEMA = {"x": {"format": "1PX"}}


def write(path, cells=ROWS, form="1PX"):
    table.write(
        path, {"n": np.arange(len(cells)), "x": cells}, schema={"x": {"format": form}}
    )
    return path


def contents(path):
    return [cell.tolist() for cell in table.read_torch(path)["x"]]


@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "bits.fits")


@pytest.mark.parametrize("form", ["1PX", "1QX", "1QX(3)"])
@pytest.mark.parametrize(
    "made",
    [
        lambda row: np.array(row, bool),
        lambda row: np.array(row, "u1"),
        lambda row: torch.tensor(row, dtype=torch.bool),
        lambda row: torch.tensor(row, dtype=torch.uint8),
        list,
    ],
    ids=["numpy", "numpy-uint8", "torch", "torch-uint8", "lists"],
)
def test_write(path, form, made):
    write(path, [made(row) for row in ROWS], form)
    assert torchfits.read_header(path, 1)["TFORM2"] == f"{form[:3]}(20)"
    assert contents(path) == ROWS
    assert torchfits.read_header(path, 1)["PCOUNT"] == 1 + 0 + 3 + 1


def test_other_libraries_read_them(path):
    fitsio = pytest.importorskip("fitsio")
    got = fitsio.read(write(path), ext=1)["x"]
    for row, want in zip(got, ROWS):
        assert row[: len(want)].tolist() == [int(bit) for bit in want]


def test_write_in_batches(path):
    with table.writer(path, schema=SCHEMA) as writer:
        writer.write({"x": [np.array(row, bool) for row in ROWS[:2]]})
        writer.write({"x": [torch.tensor(row) for row in ROWS[2:]]})
    assert contents(path) == ROWS


def test_arrow(path):
    pa = pytest.importorskip("pyarrow")
    table.write(path, pa.table({"x": pa.array([*ROWS, None])}), schema=SCHEMA)
    assert contents(path) == [*ROWS, []]
    assert table.read(path)["x"].to_pylist() == [*ROWS, []]


def test_rows(path):
    write(path)
    table.append_rows(path, table.read_torch(path))
    assert contents(path) == ROWS * 2
    longer = [True] * 77
    table.update_rows(path, {"x": [longer, [False, True]]}, row_slice=(1, 3))
    table.insert_rows(path, {"n": [9], "x": [[True]]}, row=0)
    table.delete_rows(path, (1, 2))
    assert contents(path) == [[True], longer, [False, True], ROWS[3], *ROWS]
    assert torchfits.read_header(path, 1)["TFORM2"] == "1PX(77)"
    table.append_rows(path, {"n": [1]})
    assert contents(path)[-1] == []


def test_columns(path):
    write(path)
    table.insert_column(path, "y", ROWS[::-1], format="1PX")
    table.replace_column(path, "x", [[True]] * 4)
    assert contents(path) == [[True]] * 4
    assert table.read(path)["y"].to_pylist() == ROWS[::-1]


@pytest.mark.parametrize("cells", [[np.array([1, 0])], [[0.5]], ["yes"]])
def test_other_values_are_refused(path, cells):
    with pytest.raises((TypeError, ValueError), match="'x'.*1PX"):
        table.write(path, {"x": cells}, schema=SCHEMA)
    write(path)
    with pytest.raises((TypeError, ValueError), match="'x'"):
        table.append_rows(path, {"n": [1], "x": cells})
    assert contents(path) == ROWS


def test_a_bit_has_no_null(path):
    with pytest.raises(ValueError, match="null inside"):
        table.write(path, {"x": [[True, None]]}, schema=SCHEMA)
    write(path)
    with pytest.raises(ValueError, match="null inside"):
        table.append_rows(path, {"n": [1], "x": [[True, None]]})


def test_bool_cells_without_a_format_are_logical(path):
    table.write(path, {"x": ROWS})
    assert torchfits.read_header(path, hdu=1)["TFORM1"] == "1PL(20)"
    assert contents(path) == ROWS
