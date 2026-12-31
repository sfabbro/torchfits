"""Integers beyond 2**53 keep their values in pandas beside nulls."""

import pytest

import torchfits

np = pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")

LARGE = 2**53 + 1


@pytest.mark.parametrize("kind", ["int64", "uint64"])
def test_large_integers_with_nulls_for_pandas(tmp_path, kind):
    """pandas makes float64 of them, which has no 2**53 + 1."""
    pd = pytest.importorskip("pandas")
    values = pa.array([LARGE, None, 5], getattr(pa, kind)())
    small = pa.array([2**53, None, 5], getattr(pa, kind)())
    table = pa.table({"ID": values, "N": small, "ALL": pa.array([LARGE] * 3)})
    frame = torchfits.table.to_pandas(table)
    assert str(frame["ID"].dtype) == {"int64": "Int64", "uint64": "UInt64"}[kind]
    assert frame["ID"][0] == LARGE
    assert frame["ID"][1] is pd.NA
    assert frame["N"].dtype == "float64"  # nothing is lost there
    assert frame["ALL"].dtype == "int64"
    # Who asks for something else gets it.
    freed = torchfits.table.to_pandas(pa.table({"ID": values}), self_destruct=True)
    assert freed["ID"][0] == LARGE
    objects = torchfits.table.to_pandas(table, integer_object_nulls=True)
    assert objects["ID"].tolist() == [LARGE, None, 5]
    # From a file, whose nulls are the TNULLn, and with an index of its own.
    path = str(tmp_path / "ids.fits")
    data = {"ID": np.array([LARGE, -1, 5]), "K": np.arange(3)}
    torchfits.table.write(path, data, schema={"ID": {"tnull": -1}})
    frame = torchfits.table.to_pandas(path)
    assert frame["ID"].tolist() == [LARGE, pd.NA, 5]
    (part,) = torchfits.table.to_pandas(path, stream=True)
    assert part["ID"][0] == LARGE
