"""``TableHDU.append_rows``: values that a column cannot hold are errors."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import torch

import torchfits
from torchfits import HDUList, TableHDU, TensorHDU

HELD = {
    "bool": [False, True],
    "uint8": [0, 255],
    "int8": [-128, 127],
    "int16": [-(2**15), 2**15 - 1],
    "uint16": [0, 2**16 - 1],
    "int32": [-(2**31), 2**31 - 1],
    "uint32": [0, 2**32 - 1],
    "int64": [-(2**63), 2**63 - 1],
    "uint64": [0, 2**64 - 1],
}


def appended(old: str, new, *, numpy: bool = False):
    column = (
        np.ones(2, dtype=old) if numpy else torch.ones(2, dtype=getattr(torch, old))
    )
    out = TableHDU({"A": column}).append_rows({"A": new})["A"]
    assert type(out) is type(column)
    assert (out.dtype, out[:2].tolist()) == (column.dtype, column.tolist())
    return out[2:].tolist()


@pytest.mark.parametrize("numpy", [False, True])
@pytest.mark.parametrize("old", list(HELD))
def test_integers_that_fit_and_that_do_not(old: str, numpy: bool) -> None:
    low, high = HELD[old]
    for new, values in HELD.items():
        for value in values:
            given = [
                np.array([value], dtype=new),
                torch.tensor([value], dtype=getattr(torch, new)),
                [value],
            ]
            for one in given:
                if low <= value <= high:
                    assert appended(old, one, numpy=numpy) == [value]
                    assert appended(old, one[:0], numpy=numpy) == []
                else:
                    with pytest.raises(ValueError, match="'A' holds .* do not fit"):
                        appended(old, one, numpy=numpy)


@pytest.mark.parametrize("numpy", [False, True])
@pytest.mark.parametrize("old", list(HELD))
@pytest.mark.parametrize("new", ["float16", "float32", "float64"])
def test_floating_point_numbers_in_integers(old: str, new: str, numpy: bool) -> None:
    low, high = HELD[old]
    for value in (
        0.0,
        1.0,
        2.0**15,
        2.0**31,
        2.0**32,
        2.0**63,
        2.0**64,
        -128.0,
        -(2.0**63),
    ):
        with np.errstate(over="ignore"):
            one = np.array([value]).astype(new)
        if np.isfinite(one[0]) and low <= int(one[0]) <= high:
            assert appended(old, one, numpy=numpy) == [int(value)]
        else:
            with pytest.raises(ValueError, match="do not fit"):
                appended(old, one, numpy=numpy)
    for value in (0.5, 1.9, np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="do not fit"):
            appended(old, np.array([1.0, value], dtype=new), numpy=numpy)


@pytest.mark.parametrize("numpy", [False, True])
def test_numbers_that_are_rounded_and_that_are_too_large(numpy: bool) -> None:
    assert appended("float32", [0.1], numpy=numpy) == [np.float32(0.1)]
    assert appended("float32", [np.inf, -np.inf], numpy=numpy) == [np.inf, -np.inf]
    assert np.isnan(appended("float32", [np.nan], numpy=numpy)).all()
    assert appended("float64", [2**60], numpy=numpy) == [2.0**60]
    assert appended("complex64", [1.5, 2 + 1j], numpy=numpy) == [1.5, 2 + 1j]
    with pytest.raises(ValueError, match=r"float32: 1 of the new .* 1e\+300"):
        appended("float32", [1.0, 1e300], numpy=numpy)
    with pytest.raises(ValueError, match="do not fit"):
        appended("complex64", [1e300 + 1j], numpy=numpy)
    for old in ("float64", "int32"):
        with pytest.raises(ValueError, match="do not fit"):
            appended(old, [1 + 2j], numpy=numpy)
    for wrong in ([None], ["a"], [1, None]):
        for old in ("int32", "float32"):
            with pytest.raises(TypeError, match="Column 'A' holds"):
                appended(old, wrong, numpy=numpy)


def test_large_integers_next_to_small_ones() -> None:
    """NumPy makes float64 of such a list."""
    for numpy in (False, True):
        exact = [2**63 + 5, 1]
        assert appended("uint64", exact, numpy=numpy) == exact
        with pytest.raises(ValueError, match="1 of the .* such as 9223372036854775813"):
            appended("int64", exact, numpy=numpy)


def test_bfloat16_and_matrices() -> None:
    out = TableHDU({"A": torch.ones((2, 3), dtype=torch.int16)}).append_rows(
        {"A": torch.tensor([[1, 2, 3]], dtype=torch.bfloat16)}
    )
    assert out["A"].tolist() == [[1, 1, 1], [1, 1, 1], [1, 2, 3]]
    with pytest.raises(ValueError, match="2 of the new values .* such as 40000"):
        out.append_rows({"A": [[1, 40000, 50000]]})


def test_texts_go_into_a_text_column(tmp_path) -> None:
    path = str(tmp_path / "t.fits")
    torchfits.table.write(path, {"N": [1, 2], "S": ["ab", "xyz"]})
    with torchfits.open(path) as hdul:
        table = hdul[1].materialize()
    more = table.append_rows({"N": [3, 4], "S": ["q", b"r s"]})
    assert more.get_string_column("S") == ["ab", "xyz", "q", "r s"]
    with pytest.warns(RuntimeWarning, match="Column 'S' has width 3"):
        cut = more.append_rows({"N": [5], "S": ["12345"]})
    assert cut.get_string_column("S")[-1] == "123"
    with pytest.raises(ValueError, match="ASCII"):
        table.append_rows({"N": [5], "S": ["é"]})
    assert table.append_rows({"N": [], "S": []}).num_rows == 2
    out = str(tmp_path / "o.fits")
    HDUList([TensorHDU(), more]).write(out)
    assert torchfits.table.read(out).to_pydict() == {
        "N": [1, 2, 3, 4],
        "S": ["ab", "xyz", "q", "r s"],
    }


def test_texts_of_numpy_are_not_cut() -> None:
    for kind in "SU":
        table = TableHDU({"S": np.array(["ab"], dtype=f"{kind}2")})
        out = table.append_rows({"S": np.array(["longer"], dtype=f"{kind}6")})["S"]
        assert out.astype("U").tolist() == ["ab", "longer"]


def test_without_numpy() -> None:
    program = """
import sys
sys.modules["numpy"] = None
import torch
from torchfits import TableHDU
table = TableHDU({"A": torch.tensor([1, 2], dtype=torch.int16)})
assert table.append_rows({"A": [3, -4]})["A"].tolist() == [1, 2, 3, -4]
assert table.append_rows({"A": torch.tensor([3.0])})["A"].tolist() == [1, 2, 3]
unsigned = TableHDU({"A": torch.tensor([1], dtype=torch.uint64)})
assert unsigned.append_rows({"A": [7]})["A"].tolist() == [1, 7]
for old, wrong in [
    (table, [3, 40000]), (table, [1.5]), (table, torch.tensor([1.0, float("nan")])),
    (unsigned, [-1]), (table, torch.tensor([1j])),
    (TableHDU({"A": torch.ones(1)}), torch.tensor([1e300], dtype=torch.float64)),
]:
    try:
        old.append_rows({"A": wrong})
    except ValueError as exc:
        assert "do not fit" in str(exc)
    else:
        raise AssertionError(wrong)
texts = TableHDU({"S": torch.tensor([[97, 98]], dtype=torch.uint8)})
assert texts.append_rows({"S": ["c"]}).get_string_column("S") == ["ab", "c"]
"""
    done = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr[-2000:]


def test_more_bfloat16() -> None:
    half = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    for new in (half, [3.0, 4.0], torch.tensor([3, 4]), np.array([3.0, 4.0])):
        out = TableHDU({"A": half}).append_rows({"A": new})["A"]
        assert out.dtype == torch.bfloat16 and out[:2].tolist() == [1, 2]
        assert out[2:].tolist() == [float(value) for value in new]


@pytest.mark.parametrize("numpy", [False, True])
def test_a_masked_value_is_missing(numpy: bool) -> None:
    """The number under the mask, such as -999, became a row."""
    for old in ("int32", "float32"):
        with pytest.raises(TypeError, match="Column 'A' .* missing"):
            appended(old, np.ma.array([5, -999], mask=[False, True]), numpy=numpy)
        new = np.ma.array([5, 6], mask=[False, False])
        assert appended(old, new, numpy=numpy) == [5, 6]
