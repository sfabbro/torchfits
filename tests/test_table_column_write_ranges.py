"""``insert_column`` and ``replace_column`` check what they write into an
integer column as the row mutations check theirs.

Their payload went to CFITSIO unchecked: a value the column cannot hold
failed with CFITSIO's "datatype conversion overflow" (RuntimeError), a
float64 past int64 wrapped (``replace_column`` of ``[-1, 2**63]`` on a
``K`` column stored ``-2**63``), and a fraction was dropped without the
warning ``update_rows`` gives. 1.4.0 had all three. The payload is now
checked as the row mutations check theirs (``_check_numeric_coercion``): a
value the column cannot hold raises ``ValueError`` naming the column, and a
fraction a plain column drops warns. Infinities were already refused so.
"""

from __future__ import annotations

import numpy as np
import pytest

import torchfits.table as table
from native_calls import IS_OLD

fits = pytest.importorskip("astropy.io.fits")

CASES = [
    ("K", np.int64, [-1, 2**63]),
    ("K", np.int64, np.array([1e30, 1.0])),
    ("J", np.int32, np.array([2**40, 1], dtype=np.int64)),
    ("J", np.int32, np.array([3e9, 1.0])),
    ("I", np.int16, [70000, 1]),
    ("B", np.uint8, [-1, 300]),
]
IDS = ["K-list-2**63", "K-1e30", "J-int64", "J-3e9", "I-70000", "B-300"]


def _snapshot(path):
    with open(path, "rb") as handle:
        return handle.read()


@pytest.mark.parametrize("op", ["replace", "replace-format", "insert-format"])
@pytest.mark.parametrize(("code", "dtype", "values"), CASES, ids=IDS)
def test_a_value_the_column_cannot_hold_is_refused(tmp_path, op, code, dtype, values):
    path = str(tmp_path / "t.fits")
    table.write(path, {"a": np.array([1, 2], dtype=dtype)}, overwrite=True)
    before = _snapshot(path)
    name = "b" if op == "insert-format" else "a"
    with pytest.raises(ValueError, match=rf"Column '{name}' has integer FITS format"):
        if op == "replace":
            table.replace_column(path, "a", values)
        elif op == "replace-format":
            table.replace_column(path, "a", values, format=code)
        else:
            table.insert_column(path, "b", values, format=code)
    assert _snapshot(path) == before


def test_an_infinity_is_refused(tmp_path):
    path = str(tmp_path / "t.fits")
    table.write(path, {"a": np.array([1, 2], dtype=np.int32)}, overwrite=True)
    with pytest.raises(
        ValueError,
        match=r"Column 'a' has integer FITS format .*infinite values cannot be stored",
    ):
        table.replace_column(path, "a", np.array([np.inf, 1.0]))


def test_a_dropped_fraction_warns(tmp_path):
    path = str(tmp_path / "t.fits")
    table.write(path, {"a": np.array([1, 2], dtype=np.int64)}, overwrite=True)
    with pytest.warns(RuntimeWarning, match=r"truncated toward zero"):
        table.replace_column(path, "a", [1.5, 2.5])
    assert table.read(path).to_pydict()["a"] == [1, 2]


def test_an_ascii_field_holds_what_its_width_does(tmp_path):
    path = str(tmp_path / "t.fits")
    table.write(path, {"z": np.arange(2)}, table_type="ascii", overwrite=True)
    with pytest.raises(ValueError, match=r"Column 'b' has integer FITS format 'I3'"):
        table.insert_column(path, "b", [1000, 1], format="I3")
    table.insert_column(path, "b", [999, -99], format="I3")
    assert table.read(path).to_pydict()["b"] == [999, -99]


def test_stored_codes_are_judged_as_stored(tmp_path):
    # With tzero= the values are the stored integers, as in table.write.
    path = str(tmp_path / "t.fits")
    table.write(path, {"z": np.arange(2)}, overwrite=True)
    with pytest.raises(ValueError, match=r"Column 'c' has integer FITS format 'I'"):
        table.insert_column(path, "c", [40000, 1], format="I", tzero=32768)


@pytest.mark.parametrize("op", ["replace", "insert"])
def test_an_unsigned_column_takes_its_whole_range(tmp_path, op):
    path = str(tmp_path / "t.fits")
    table.write(path, {"a": np.array([1, 2], dtype=np.uint16)}, overwrite=True)
    values = np.array([65535, 0], dtype=np.uint16)
    if op == "replace":
        table.replace_column(path, "a", values)
        name = "a"
    else:
        table.insert_column(path, "b", values, format="I")
        name = "b"
    assert table.read(path).to_pydict()[name] == [65535, 0]
    with fits.open(path) as hdul:
        assert hdul[1].data[name].tolist() == [65535, 0]


@pytest.mark.skipif(IS_OLD, reason="this bolide writes infinity")
def test_a_number_that_would_be_infinite_is_an_error(tmp_path):
    path = str(tmp_path / "t.fits")
    table.write(path, {"a": np.array([1.0, 2.0], np.float32), "t": ["ab", "cd"]})
    with open(path, "rb") as file:
        before = file.read()
    wrong = {"a": np.array([3.0, 1e300]), "t": ["x", "y"]}
    for change in (
        lambda: table.append_rows(path, wrong),
        lambda: table.insert_rows(path, wrong, row=1),
        lambda: table.update_rows(path, wrong, slice(0, 2)),
        lambda: table.insert_column(path, "b", wrong["a"], format="E"),
        lambda: table.write(path, wrong, schema={"a": {"format": "E"}}, overwrite=True),
    ):
        with pytest.raises(RuntimeError, match="1e300 of row 1 does not go into"):
            change()
    with pytest.raises(ValueError, match="column 't', row 1: a text must contain"):
        table.append_rows(path, {"a": np.zeros(2), "t": ["x", "y\n"]})
    with open(path, "rb") as file:
        assert file.read() == before
    table.append_rows(path, {"a": np.array([np.inf, np.nan]), "t": ["x", "y"]})
    assert np.isinf(table.read_torch(path)["a"][2])
