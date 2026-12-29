"""A stream's later batches of variable-length cells are judged cell by cell
against the dtype the first batch laid the column out with."""

import numpy as np
import pytest

import torchfits.table as table


def _stream(path, *batches, **kwargs):
    with table.writer(path, **kwargs) as w:
        for batch in batches:
            w.write({"V": batch})


def _cells(path):
    return [c.tolist() for c in table.read_torch(path)["V"]]


def test_stream_takes_later_batches_of_empty_cells(tmp_path):
    # np.array([]) and [] are float64 to numpy: a float32 column refused
    # them with a TypeError, though an empty cell has nothing to lose.
    path = str(tmp_path / "s.fits")
    first = [np.array([1.0], np.float32)]
    _stream(path, first, [[]], [np.array([]), None])
    assert _cells(path) == [[1.0], [], [], []]


@pytest.mark.parametrize(
    "first, later",
    [
        (np.array([1], np.int16), np.array([2.5])),
        (np.array([1.0], np.float32), np.array([1.0000001])),
        (np.array([1], np.int8), np.array([300], np.int16)),
    ],
    ids=["float64 into int16", "float64 into float32", "int16 into int8"],
)
def test_stream_judges_every_cell_of_a_batch(tmp_path, first, later):
    # Only the batch's first non-empty cell was judged: 2.5 after an int16
    # cell was stored as 2 in the int16 column.
    path = tmp_path / "s.fits"
    with pytest.raises(TypeError, match="'V'.*cannot be stored"):
        _stream(str(path), [first], [first, later])
    assert not path.exists()


@pytest.mark.parametrize(
    "later, expected",
    [
        (np.array([-1, 5], np.int8), [-1.0, 5.0]),
        (np.array([65535, 1], np.uint16), [65535.0, 1.0]),
    ],
    ids=["int8", "uint16"],
)
def test_stream_after_none_cells_stores_values(tmp_path, later, expected):
    # A first batch of None cells laid out as 1PE did not record a dtype, so
    # later cells went unchecked: int8 -1 and 5 were stored as their
    # signed-byte codes and read 127 and 133, uint16 65535 read 32767.
    path = str(tmp_path / "s.fits")
    _stream(path, [None, None], [later], schema={"V": {"format": "PE"}})
    assert _cells(path) == [[], [], expected]


def test_stream_after_none_cells_refuses_complex_cells(tmp_path):
    # Which lost their imaginary part in the 1PE column.
    path = tmp_path / "s.fits"
    later = np.array([1 + 2j], np.complex64)
    with pytest.raises(TypeError, match="'V' holds complex values"):
        _stream(str(path), [None], [later], schema={"V": {"format": "PE"}})
    assert not path.exists()


@pytest.mark.parametrize("first", [None, [], np.array([1.5]), np.array([1.5], "f4")])
def test_a_format_of_single_precision_rounds(tmp_path, first):
    # That is what the format says, for every batch and for table.write alike.
    path = str(tmp_path / "s.fits")
    later = np.array([1.0000001, 2**40 + 1])
    schema = {"V": {"format": "PE"}}
    _stream(path, [first], [later], schema=schema)
    start = [] if first is None else list(first)
    assert _cells(path) == [start, later.astype("f4").tolist()]
    table.write(path, {"V": [first, later]}, schema=schema, overwrite=True)
    assert _cells(path) == [start, later.astype("f4").tolist()]
    with pytest.raises(TypeError, match="'V' holds complex values"):
        _stream(path, [first], [later * 1j], schema=schema, overwrite=True)


def test_stream_after_none_cells_follows_the_schema_format(tmp_path):
    path = str(tmp_path / "s.fits")
    schema = {"V": {"format": "1PI", "bzero": 32768}}  # uint16 cells
    _stream(path, [None], [np.array([65535, 0], np.uint16)], schema=schema)
    assert _cells(path) == [[], [65535, 0]]
    with pytest.raises(TypeError, match="'V'.*uint16"):
        _stream(path, [None], [np.array([-1], np.int8)], schema=schema, overwrite=True)
