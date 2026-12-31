"""Categories of pandas that are large integers, next to missing cells: float64, which
``to_numpy`` makes of them, has not every integer beyond 2**53."""

from __future__ import annotations

import numpy as np
import pytest

from torchfits import table as T

pd = pytest.importorskip("pandas")
fits = pytest.importorskip("astropy.io.fits")

LARGE = 2**53 + 1


def categories(*values) -> "pd.Series":
    """A column of pandas with categories; None is a missing cell."""
    given = sorted({value for value in values if value is not None})
    codes = [-1 if value is None else given.index(value) for value in values]
    return pd.Series(pd.Categorical.from_codes(codes, categories=given))


def of(path: str, name: str = "ID") -> list:
    return T.read(path)[name].to_pylist()


def test_categories_are_written_as_they_are(tmp_path) -> None:
    path = str(tmp_path / "t.fits")
    values = [LARGE, None, 3]
    column = categories(*values)
    for write in (
        lambda: T.write(path, {"ID": column}, overwrite=True),
        lambda: T.write(path, pd.DataFrame({"ID": column}), overwrite=True),
    ):
        write()
        assert of(path) == values
        assert fits.getheader(path, 1)["TFORM1"] in ("K", "1K")
        assert int(fits.getdata(path)["ID"][0]) == LARGE
    for batch in ({"ID": column}, pd.DataFrame({"ID": column})):
        with T.writer(path, overwrite=True) as writer:
            writer.write(batch)
            writer.write({"ID": np.array([LARGE + 2])})
        assert of(path) == [*values, LARGE + 2]
    # Small ones and other kinds are as before.
    T.write(path, {"ID": categories("b", None, "a")}, overwrite=True)
    assert of(path) == ["b", "", "a"]
    T.write(path, {"ID": categories(1.5, None)}, overwrite=True)
    assert of(path)[0] == 1.5 and np.isnan(fits.getdata(path)["ID"][1])
    T.write(path, {"ID": categories(LARGE, 3)}, overwrite=True)
    assert of(path) == [LARGE, 3]


def test_categories_change_a_file(tmp_path) -> None:
    path = str(tmp_path / "t.fits")

    def new() -> None:
        schema = {"ID": {"tnull": -99}}
        T.write(
            path, {"ID": np.arange(3), "N": np.arange(3)}, schema=schema, overwrite=True
        )

    column = categories(LARGE, None, 3)
    new()
    T.append_rows(path, {"ID": column, "N": np.arange(3)})
    assert of(path) == [0, 1, 2, LARGE, None, 3]
    new()
    T.update_rows(path, {"ID": column}, row_slice=slice(0, 3))
    assert of(path) == [LARGE, None, 3]
    new()
    T.replace_column(path, "ID", column)
    assert of(path) == [LARGE, None, 3]
    new()
    T.insert_column(path, "NEW", column)
    assert of(path, "NEW") == [LARGE, None, 3]
