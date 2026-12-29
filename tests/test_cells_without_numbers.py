"""Columns of variable length with empty, missing, and partly missing cells, and the
type that such a column gets when no number says it."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

import torchfits
from torchfits import table

pa = pytest.importorskip("pyarrow")

BIG = 2**60 + 1  # float64 does not hold it


@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "table.fits")


def rows(path, name="v"):
    return table.read(path)[name].to_pylist()


def said(cells):
    """Cells with None for NaN."""
    return [[None if math.isnan(one) else one for one in cell] for cell in cells]


ELEMENTS = [
    (pa.int8(), [[-1], [127, -128]]),
    (pa.uint8(), [[255], [0, 1]]),
    (pa.int16(), [[-1], [2**15 - 1]]),
    (pa.uint16(), [[2**16 - 1], [0, 1]]),
    (pa.int32(), [[-(2**31)], [5]]),
    (pa.uint32(), [[2**32 - 1], [0, 1]]),
    (pa.int64(), [[BIG], [-BIG, 3]]),
    (pa.uint64(), [[2**64 - 1, 3], [0]]),
    (pa.float32(), [[0.5], [1.5, -2.0]]),
    (pa.float64(), [[0.1], [1e300]]),
    (pa.bool_(), [[True], [False, True]]),
]
EMPTY = [[None], [None, None], [[]], [None, []], [[], None]]


def as_frame(column):
    polars = pytest.importorskip("polars")
    return polars.from_arrow(pa.table({"v": column}))


def as_table(column):
    return pa.table({"v": column})


@pytest.mark.parametrize("form", [as_table, as_frame])
@pytest.mark.parametrize("empty", EMPTY, ids=str)
@pytest.mark.parametrize("element, more", ELEMENTS, ids=str)
def test_the_type_of_a_column_without_numbers(path, form, element, more, empty):
    """The type says what a column is that has no number yet. Rows that follow in a
    batch, or appended, keep every digit."""
    none = form(pa.array(empty, pa.list_(element)))
    some = form(pa.array(more, pa.list_(element)))
    nothing = [[] for _ in empty]
    table.write(path, none, overwrite=True)
    assert table.read(path)["v"].type == pa.list_(element)
    assert rows(path) == nothing
    table.append_rows(path, some)
    assert rows(path) == nothing + more
    with table.writer(path, overwrite=True) as out:
        out.write(none)
        out.write(some)
        out.write(none)
    assert table.read(path)["v"].type == pa.list_(element)
    assert rows(path) == nothing + more + nothing
    table.write(path, {"w": np.arange(len(empty))}, overwrite=True)
    table.insert_column(path, "v", none["v"])
    assert table.read(path)["v"].type == pa.list_(element)
    table.append_rows(path, {"w": [0, 0], "v": some["v"]})
    assert rows(path) == nothing + more


@pytest.mark.parametrize("empty", EMPTY, ids=str)
@pytest.mark.parametrize(
    "code, cells",
    [
        ("K", [np.array([BIG]), np.array([3, -BIG])]),
        ("K", [[BIG], [3, -BIG]]),
        ("J", [[7], [2**31 - 1, 0]]),
        ("B", [[7], [255, 0]]),
        ("E", [np.array([0.5]), np.array([1.5, 2])]),
        ("L", [[True], [False, True]]),
        ("L", [np.array([True]), np.array([False, True])]),
    ],
)
def test_a_first_batch_without_numbers(path, empty, code, cells):
    """An empty list is no list of floating point numbers."""
    with table.writer(path, schema={"v": {"format": f"1P{code}"}}) as out:
        out.write({"v": empty})
        out.write({"v": cells})
    wanted = [np.asarray(cell).tolist() for cell in cells]
    assert rows(path) == [[] for _ in empty] + wanted
    assert torchfits.read_header(path, hdu=1)["TFORM1"].startswith(f"1P{code}")


def test_lists_in_later_batches(path):
    """The numbers of a list have the type of the column, if it holds them."""
    first = pa.table({"v": pa.array([[1], [2, 3]], pa.list_(pa.int32()))})
    with table.writer(path) as out:
        out.write(first)
        out.write({"v": [[5], [6, 7], None, []]})
    assert rows(path) == [[1], [2, 3], [5], [6, 7], [], []]
    assert table.read(path)["v"].type == pa.list_(pa.int32())
    for cells in (
        [[2**40], [1, 2]],
        [[0.5], [1, 2]],
        [np.array([5]), np.array([6, 7])],  # which have a type
    ):
        with (
            pytest.raises(TypeError, match="without loss"),
            table.writer(path, overwrite=True) as out,
        ):
            out.write(first)
            out.write({"v": cells})


def test_a_later_batch_with_large_integers(path):
    """NumPy calls it safe to make floating point numbers of them."""
    for first, held, not_held in (
        ([[]], [np.array([2**60, 3])], [np.array([BIG, 3])]),
        ([[]], [[2**60, 3]], [[BIG, 3]]),
        (np.array([0.5]), np.array([2**60, 3]), np.array([BIG, 3])),
        (np.array([0.5]), [2**60, 3], [BIG, 3]),
        (np.zeros((1, 2)), np.array([[2**63, 3]], "u8"), np.array([[BIG, 3]], "u8")),
        (np.array([0.5j]), np.array([-(2**60)]), np.array([-BIG])),
    ):
        with table.writer(path, overwrite=True) as out:
            out.write({"v": first})
            out.write({"v": held})
        got = torchfits.read(path, hdu=1)["v"]
        got = torch.cat(got) if isinstance(got, list) else got.reshape(-1)
        assert got.abs().max().item() == np.abs(np.asarray(held)).max()
        with (
            pytest.raises(TypeError, match="without loss"),
            table.writer(path, overwrite=True) as out,
        ):
            out.write({"v": first})
            out.write({"v": not_held})


def test_large_unsigned_numbers_beside_small_ones(path):
    """NumPy makes floating point numbers of ``[2**64 - 1, 3]``."""
    cells = [[2**64 - 1, 3], [3]]
    base = {"v": [np.array([1], "u8"), np.array([2, 3], "u8")]}
    old = [[1], [2, 3]]
    for change, wanted in (
        (lambda: table.append_rows(path, {"v": cells}), old + cells),
        (lambda: table.insert_rows(path, {"v": cells}, row=1), [[1], *cells, [2, 3]]),
        (lambda: table.update_rows(path, {"v": cells}, slice(0, 2)), cells),
        (lambda: table.replace_column(path, "v", cells), cells),
    ):
        table.write(path, base, overwrite=True)
        change()
        assert rows(path) == wanted
    with pytest.raises(ValueError, match="integers run from -1 to"):
        table.append_rows(path, {"v": [[2**64 - 1, -1], [0]]})
    assert rows(path) == cells


GAPS = [None, [None, -0.5, 0.25], [3.0], [None], []]


@pytest.mark.parametrize("element", [pa.float32(), pa.float64()], ids=str)
@pytest.mark.parametrize("cut", [0, 1])
def test_missing_numbers_keep_the_type(path, element, cut):
    column = pa.array([[1.0]] * cut + GAPS, pa.list_(element)).slice(cut)
    wanted = [cell or [] for cell in GAPS]
    for given in (column, column.cast(pa.large_list(element)), as_frame(column)["v"]):
        table.write(path, {"v": given}, overwrite=True)
        assert table.read(path)["v"].type == pa.list_(element)
        table.append_rows(path, {"v": given})
        assert said(rows(path)) == wanted * 2
        with table.writer(path, overwrite=True) as out:
            out.write({"v": given})
            out.write({"v": given})
        assert table.read(path)["v"].type == pa.list_(element)
        assert said(rows(path)) == wanted * 2
        table.insert_column(path, "n", pa.concat_arrays([column, column]))
        table.replace_column(path, "v", pa.concat_arrays([column, column]))
        assert said(rows(path)) == said(rows(path, "n")) == wanted * 2


def test_missing_numbers_in_data_frames(path):
    pandas = pytest.importorskip("pandas")
    frame = pandas.DataFrame({"v": pandas.Series(GAPS, dtype=object)})
    with table.writer(path) as out:
        out.write(frame)
        out.write(frame)
    assert said(rows(path)) == [cell or [] for cell in GAPS] * 2


def test_changes_take_a_missing_list(path):
    """As ``table.write`` does, which makes an empty cell of it."""
    given = pa.array([None, [7]], pa.list_(pa.int32()))
    table.write(path, {"v": [np.array([1]), np.array([2, 3])]}, overwrite=True)
    table.insert_column(path, "n", given)
    table.replace_column(path, "v", given)
    assert rows(path) == rows(path, "n") == [[], [7]]


def test_booleans_of_tensors_beside_a_missing_cell(path):
    cells = [torch.tensor([True]), None, np.array([False, True])]
    schema = {"v": {"format": "1PL"}}
    table.write(path, {"v": cells}, schema=schema, overwrite=True)
    assert rows(path) == [[True], [], [False, True]]
    with table.writer(path, schema=schema, overwrite=True) as out:
        out.write({"v": cells})
        out.write({"v": cells})
    assert rows(path) == [[True], [], [False, True]] * 2
