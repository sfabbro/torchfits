"""A null element inside a variable-length cell, on every writer.

A null element -- ``None`` (or ``pandas.NA``, NaN) in a list cell, a masked
element of a masked-array cell or of a masked 2-D array's row under a
variable-length format, an Arrow null inside a list cell -- is written as an
Arrow list column's always was: NaN in a floating-point cell, the complex
null (NaN in both parts) in a complex one, and an integer cell with one is
a float64 cell. An integer variable-length format has no NaN, and a logical
cell no null element: both refuse it. torchfits 1.4.0 refused list cells
with ``None`` (``std::bad_cast``, "Dictionary table writes currently
require CFITSIO-native column types"), raised "iteration over a 0-d array"
for masked cells, and wrote a masked element's hidden value in
``insert_column``, ``append_rows`` and under a variable-length format.
"""

import math

import numpy as np
import pytest

import torchfits
from torchfits import table

pa = pytest.importorskip("pyarrow")

WRITERS = ["table.write", "table.writer", "torchfits.write", "HDUList", "insert_column"]
# The writers that take a format.
FORMAT_WRITERS = ["table.write", "table.writer", "insert_column"]


def _write(kind, path, value, schema=None):
    data = {"v": value}
    if kind == "table.write":
        table.write(str(path), data, schema=schema, overwrite=True)
    elif kind == "table.writer":
        with table.writer(str(path), schema=schema, overwrite=True) as writer:
            writer.write(data)
    elif kind == "torchfits.write":
        assert schema is None  # torchfits.write takes no schema
        torchfits.write(str(path), data, overwrite=True)
    elif kind == "HDUList":
        hdul = torchfits.HDUList([torchfits.TensorHDU(), torchfits.TableHDU(data)])
        hdul.write(str(path), overwrite=True)
    else:
        table.write(str(path), {"k": np.int16([1, 2])}, overwrite=True)
        fmt = None if schema is None else schema["v"]["format"]
        table.insert_column(str(path), "v", value, format=fmt)


def _cells(path):
    out = []
    for cell in table.read(str(path)).column("v").to_pylist():
        out.append(
            ["nan" if isinstance(x, float) and math.isnan(x) else x for x in cell]
        )
    return out


def _tform(path):
    header = torchfits.read_header(str(path), 1)
    names = table.read(str(path)).column_names
    return str(header[f"TFORM{names.index('v') + 1}"]).split("(")[0]


NUMBER_CELLS = {
    "list with None": lambda: [[1, None, 3], [4]],
    "masked cells": lambda: [np.ma.array([1, 2, 3], mask=[0, 1, 0]), np.ma.array([4])],
    "arrow list": lambda: pa.array([[1, None, 3], [4]], pa.list_(pa.int32())),
}


@pytest.mark.parametrize("form", list(NUMBER_CELLS))
@pytest.mark.parametrize("kind", WRITERS)
def test_an_integer_cell_with_a_null_is_a_float_cell(tmp_path, kind, form):
    path = tmp_path / "t.fits"
    _write(kind, path, NUMBER_CELLS[form]())
    assert _tform(path) == "1PD"
    assert _cells(path) == [[1.0, "nan", 3.0], [4.0]]


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(lambda: [[1.5, None], [2.0]], id="list with None"),
        pytest.param(
            lambda: [np.ma.array([1.5, 2.5], mask=[0, 1]), np.array([2.0])],
            id="masked cells",
        ),
        pytest.param(
            lambda: np.ma.array([[1.5, 2.5], [2.0, 3.0]], mask=[[0, 1], [0, 0]]),
            id="masked 2-D",
        ),
    ],
)
@pytest.mark.parametrize("kind", FORMAT_WRITERS)
def test_a_null_element_under_a_float_format_is_nan(tmp_path, kind, value):
    path = tmp_path / "t.fits"
    _write(kind, path, value(), schema={"v": {"format": "1PD"}})
    assert _tform(path) == "1PD"
    got = _cells(path)
    assert got[0] == [1.5, "nan"]


def test_a_null_element_is_appended_as_nan(tmp_path):
    path = tmp_path / "t.fits"
    table.write(
        str(path),
        {"v": [np.array([9.0])]},
        schema={"v": {"format": "1PD"}},
        overwrite=True,
    )
    table.append_rows(
        str(path), {"v": [np.ma.array([1.5, 2.5], mask=[0, 1]), [None, 3.5]]}
    )
    assert _cells(path) == [[9.0], [1.5, "nan"], ["nan", 3.5]]


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(lambda: [[1j, None], [2 + 0j]], id="list with None"),
        pytest.param(
            lambda: [np.ma.array([1j, 2j], mask=[0, 1]), np.array([2 + 0j])],
            id="masked cells",
        ),
    ],
)
def test_a_null_element_of_a_complex_cell_is_the_complex_null(tmp_path, value):
    fits = pytest.importorskip("astropy.io.fits")
    path = tmp_path / "t.fits"
    table.write(str(path), {"v": value()}, overwrite=True)
    with fits.open(str(path)) as hdul:
        cell = hdul[1].data["v"][0]
    assert cell[0] == 1j
    assert math.isnan(cell[1].real) and math.isnan(cell[1].imag)


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(lambda: [[1, None], [4]], id="list with None"),
        pytest.param(
            lambda: [np.ma.array([1, 2], mask=[0, 1]), np.array([4])], id="masked cells"
        ),
        pytest.param(
            lambda: np.ma.array([[1, 2], [3, 4]], mask=[[0, 1], [0, 0]]),
            id="masked 2-D",
        ),
    ],
)
@pytest.mark.parametrize("kind", ["table.write", "append_rows"])
def test_a_null_element_under_an_integer_format_is_refused(tmp_path, kind, value):
    path = tmp_path / "t.fits"
    if kind == "append_rows":
        table.write(
            str(path),
            {"v": [np.int32([9])]},
            schema={"v": {"format": "1PJ"}},
            overwrite=True,
        )
        with pytest.raises(ValueError, match="a missing number"):
            table.append_rows(str(path), {"v": value()})
        assert _cells(path) == [[9]]
    else:
        with pytest.raises(ValueError, match="a missing number"):
            table.write(
                str(path),
                {"v": value()},
                schema={"v": {"format": "1PJ"}},
                overwrite=True,
            )
        assert not path.exists()


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(lambda: [[True, None], [False]], id="list with None"),
        pytest.param(
            lambda: [np.ma.array([True, False], mask=[0, 1]), np.array([True])],
            id="masked cells",
        ),
        pytest.param(
            lambda: pa.array([[True, None], [False, True]], pa.list_(pa.bool_())),
            id="arrow list",
        ),
    ],
)
@pytest.mark.parametrize("kind", WRITERS)
def test_a_null_element_of_a_variable_length_logical_cell_is_refused(
    tmp_path, kind, value
):
    with pytest.raises(ValueError, match="null inside a variable-length boolean cell"):
        _write(kind, tmp_path / "t.fits", value())


@pytest.mark.parametrize("kind", ["table.write", "append_rows"])
def test_a_null_element_under_a_logical_variable_length_format_is_refused(
    tmp_path, kind
):
    path = tmp_path / "t.fits"
    value = [np.ma.array([True, False], mask=[0, 1]), np.array([True, True])]
    match = "null inside a variable-length boolean cell"
    if kind == "append_rows":
        table.write(
            str(path),
            {"v": [np.array([True])]},
            schema={"v": {"format": "1PL"}},
            overwrite=True,
        )
        with pytest.raises(ValueError, match=match):
            table.append_rows(str(path), {"v": value})
        assert _cells(path) == [[True]]
    else:
        with pytest.raises(ValueError, match=match):
            table.write(
                str(path), {"v": value}, schema={"v": {"format": "1PL"}}, overwrite=True
            )


def test_masked_logical_cells_of_one_shape_are_logical_nulls(tmp_path):
    path = tmp_path / "t.fits"
    value = [np.ma.array([True, True], mask=[0, 1]), np.ma.array([False, True])]
    table.write(str(path), {"v": value}, overwrite=True)
    assert _tform(path) == "2L"
    raw = path.read_bytes()
    header_end = raw.index(b"END" + b" " * 77, 2880) // 2880 * 2880 + 2880
    assert raw[header_end : header_end + 4] == b"T\x00FT"  # the null is byte 0


@pytest.mark.parametrize("kind", WRITERS)
def test_logical_cells_of_one_shape_beside_a_null_cell_are_logical_nulls(
    tmp_path, kind
):
    """A whole null cell nulls every element of a fixed logical cell; it does
    not make the cells ragged. The nulls are the byte 0, which readers give
    as False."""
    path = tmp_path / "t.fits"
    _write(kind, path, [[True, None], None])
    assert _tform(path) == "2L"
    assert table.read(str(path)).column("v").to_pylist() == [
        [True, False],
        [False, False],
    ]
    raw = path.read_bytes()
    start = raw.index(b"END" + b" " * 77, 2880) // 2880 * 2880 + 2880
    width = int(torchfits.read_header(str(path), 1)["NAXIS1"])
    v_bytes = b"".join(
        raw[start + r * width + width - 2 : start + (r + 1) * width] for r in range(2)
    )
    assert v_bytes == b"T\x00\x00\x00"  # v is the last column


def test_an_integer_cell_with_a_null_past_float64_is_refused(tmp_path):
    with pytest.raises(ValueError, match="float64 does not hold"):
        table.write(str(tmp_path / "t.fits"), {"v": [[2**60 + 1, None], [1]]})


def test_a_cell_of_nulls_only_is_nan(tmp_path):
    path = tmp_path / "t.fits"
    table.write(str(path), {"v": [[None], [1, 2]]}, overwrite=True)
    assert _tform(path) == "1PD"
    assert _cells(path) == [["nan"], [1.0, 2.0]]


def test_a_masked_cell_with_nothing_masked_is_its_data(tmp_path):
    path = tmp_path / "t.fits"
    value = [np.ma.array([1, 2**62]), np.ma.array([3])]
    table.write(str(path), {"v": value}, overwrite=True)
    assert _tform(path) == "1PK"
    assert _cells(path) == [[1, 2**62], [3]]
