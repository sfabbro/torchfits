"""Rows that come as an Arrow table, whose cells are lists of any depth."""

import random

import numpy as np
import pytest

import torchfits
from torchfits import table

pa = pytest.importorskip("pyarrow")


@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "rows.fits")


def cells_of(path, name="v"):
    return table.read(path, shape_cells=True)[name].to_pylist()


def nested(values, shape, typ, *, offset=0):
    """An Arrow column with cells of this shape, of a flat list."""
    column = pa.array(values, typ)
    for size in reversed(shape):
        column = pa.FixedSizeListArray.from_arrays(column, size)
    return column.slice(offset)


KINDS = {
    "uint8": (pa.uint8(), [0, 1, 255]),
    "int8": (pa.int8(), [0, -1, 127]),
    "int32": (pa.int32(), [0, -5, 2**31 - 1]),
    "uint16": (pa.uint16(), [0, 7, 65535]),
    "int64": (pa.int64(), [0, 2**62 + 1, -3]),
    "float32": (pa.float32(), [0.5, -1.25, 1e30]),
    "float64": (pa.float64(), [0.1, -1e-300, 3.0]),
    "bool": (pa.bool_(), [True, False, True]),
    "string": (pa.string(), ["ab", "", "xyz"]),
    "large_string": (pa.large_string(), ["ab", "q", "xyz"]),
}


@pytest.mark.parametrize("shape", [(3,), (2, 3), (2, 1, 3)], ids=str)
@pytest.mark.parametrize("kind", KINDS)
def test_every_change_takes_what_a_read_returns(path, kind, shape):
    typ, some = KINDS[kind]
    size = int(np.prod(shape))
    values = [random.Random(4).choice(some) for _ in range(size * 4)]
    whole = nested(values, shape, typ)
    table.write(path, pa.table({"v": whole}), overwrite=True)
    rows = cells_of(path)
    if "string" in kind:
        assert rows == whole.to_pylist()

    read = table.read(path, shape_cells=True)
    table.append_rows(path, read)
    assert cells_of(path) == rows * 2
    # A slice begins somewhere in the memory of the whole table.
    table.append_rows(path, read.slice(1, 2))
    table.append_rows(path, read.slice(4))
    assert cells_of(path) == rows * 2 + rows[1:3]
    for batch in read.to_batches(max_chunksize=3):
        table.insert_rows(path, batch, row=0)
    assert cells_of(path) == rows[3:] + rows[:3] + rows * 2 + rows[1:3]
    table.update_rows(path, read.slice(2, 1), slice(0, 1))
    assert cells_of(path)[0] == rows[2]


@pytest.mark.parametrize("shape", [(3,), (2, 3)], ids=str)
@pytest.mark.parametrize("kind", ["int32", "uint16", "float32", "bool", "string"])
def test_nulls_in_slices(path, kind, shape):
    typ, some = KINDS[kind]
    size = int(np.prod(shape))
    whole = nested(some[:1] * size, shape, typ)
    schema = {"v": {"tnull": 5}} if "int" in kind else None
    table.write(path, pa.table({"v": whole}), schema=schema, overwrite=True)

    chance = random.Random(kind)
    values = [None if chance.random() < 0.3 else some[1] for _ in range(size * 6)]
    rows = nested(values, shape, typ, offset=2)
    table.append_rows(path, pa.table({"v": rows}))

    def plain(cell):
        if isinstance(cell, list):
            return [plain(part) for part in cell]
        return "" if cell is None and "string" in kind else cell

    found = cells_of(path)[1:]
    if kind == "float32":
        found = [np.where(np.isnan(cell), None, cell).tolist() for cell in found]
    if kind == "bool":  # a null of logical values is a zero byte, and reads as False
        with open(path, "rb") as file:
            stored = file.read()[5760 + size : 5760 + 5 * size]
        letter = {0: None, ord("T"): True, ord("F"): False}
        found = np.array([letter[byte] for byte in stored]).reshape(4, *shape).tolist()
    assert found == plain(rows.to_pylist())


def test_a_null_cell_of_texts_and_lists_of_any_length(path):
    table.write(path, {"v": np.array([["ab", "c"]])})
    fixed = pa.array([None, ["d", None]], pa.list_(pa.string(), 2))
    table.append_rows(path, pa.table({"v": fixed}))
    table.append_rows(path, pa.table({"v": pa.array([["e", "f"], [None, "g"]])}))
    assert cells_of(path) == [["ab", "c"], ["", ""], ["d", ""], ["e", "f"], ["", "g"]]


def test_texts_with_another_number_of_axes(path):
    """The pieces of Python's spelling of a list went into the cells."""
    table.write(path, {"v": np.array([["ab", "c"], ["d", "ef"]])})
    rows = pa.table({"v": nested(["w", "x", "y", "z"], (2, 2), pa.string())})
    for change in (
        lambda: table.append_rows(path, rows),
        lambda: table.insert_rows(path, rows, row=0),
        lambda: table.update_rows(path, rows, slice(0, 1)),
    ):
        with pytest.raises(ValueError, match="has 2 texts in each row.* rows have 4"):
            change()
    assert cells_of(path) == [["ab", "c"], ["d", "ef"]]


def test_a_tensor_type_of_arrow(path):
    table.write(path, {"v": np.zeros((1, 2, 3), "f4")})
    cells = np.arange(12, dtype="f4").reshape(2, 2, 3)
    column = pa.FixedShapeTensorArray.from_numpy_ndarray(cells)
    table.append_rows(path, pa.table({"v": column}))
    table.append_rows(path, pa.table({"v": column.slice(1)}))
    assert cells_of(path)[1:] == [*cells.tolist(), cells[1].tolist()]


@pytest.mark.parametrize("missing", ["b", None])
@pytest.mark.parametrize("writer", [table.write, torchfits.write, "batches"])
def test_a_null_among_texts_keeps_the_shape_of_the_cells(path, writer, missing):
    texts = ["a", missing, "c", "d", "e", "f", "g", "h"]
    rows = pa.table({"v": nested(texts, (2, 2), pa.string())})
    if writer == "batches":
        with table.writer(path) as out:
            out.write(rows)
    else:
        writer(path, rows)
    header = torchfits.read_header(path, 1)
    assert (header["TFORM1"], header["TDIM1"]) == ("4A", "(1,2,2)")
    first = [["a", missing or ""], ["c", "d"]]
    assert cells_of(path) == [first, [["e", "f"], ["g", "h"]]]


def test_rows_without_a_single_text(path):
    """In a small batch, all names can be missing."""
    table.write(path, {"v": np.array([["ab", "c"]])})
    masked = np.ma.array([["x", "y"]], mask=[[True, False]], dtype=object)
    forms = {
        "lists": [[None, None]],
        "objects": np.empty((1, 2), object),
        "masked": np.ma.array([["x", "y"]], mask=True),
        "None": [None],
        "Arrow": pa.array([None], pa.list_(pa.string(), 2)),
    }
    for form, rows in forms.items():
        table.append_rows(path, {"v": rows})
        assert cells_of(path)[-1] == ["", ""], form
    table.append_rows(path, {"v": masked})
    assert cells_of(path)[-1] == ["", "y"]

    with table.writer(path, overwrite=True) as out:
        out.write({"v": [[None, None], ["a", "b"]]})
        out.write({"v": [[None, None]]})
        out.write({"v": masked})
    assert cells_of(path) == [["", ""], ["a", "b"], ["", ""], ["", "y"]]
    table.write(path, {"v": masked}, overwrite=True)
    assert cells_of(path) == [["", "y"]]
