"""``where=`` with numbers that it computes, and with columns beside columns.

``test_native_where`` compares the rows of many such conditions with a reference. Here is
what a condition means, what is refused, and that every reader takes it.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits
from torchfits import table
from torchfits.data import FitsTableDataset, FitsTableIterableDataset
from torchfits.where import evaluate_where, parse_where_expression

N = 1000


@pytest.fixture(scope="module")
def columns() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(3)
    return {
        "ID": np.arange(N, dtype=np.int64),
        "FLAGS": rng.integers(0, 64, N).astype(np.int32),
        "FLUX": rng.uniform(-5, 50, N).astype(np.float32),
        "ERR": rng.uniform(0.5, 5, N),
        "RA": rng.uniform(149, 151, N),
        "DEC": rng.uniform(1, 3, N),
        "GOOD": rng.random(N) < 0.7,
        "class": rng.integers(0, 3, N).astype(np.uint8),
    }


@pytest.fixture(scope="module", params=["binary", "compressed", "ascii"])
def catalog(request, columns, tmp_path_factory) -> str:
    path = str(tmp_path_factory.mktemp("formulas") / "catalog.fits")
    options = {
        "binary": {},
        "compressed": {"compress": True},
        "ascii": {"table_type": "ascii"},
    }
    data = dict(columns)
    if request.param == "ascii":  # it has no truth values
        data["GOOD"] = columns["GOOD"].astype(np.int16)
    table.write(path, data, **options[request.param])
    return path


CASES = {
    "FLAGS & 4 == 0": lambda c: c["FLAGS"] & 4 == 0,
    "FLUX / ERR > 5": lambda c: c["FLUX"] / c["ERR"] > 5,
    "FLUX > ERR AND class = 1": lambda c: (c["FLUX"] > c["ERR"]) & (c["class"] == 1),
    "(RA - 150)**2 + (DEC - 2)**2 < 0.25": lambda c: (
        (c["RA"] - 150) ** 2 + (c["DEC"] - 2) ** 2 < 0.25
    ),
    "ID % 10 IN (class, 9)": lambda c: (
        (c["ID"] % 10 == c["class"]) | (c["ID"] % 10 == 9)
    ),
    "sqrt(FLUX) BETWEEN 2 AND 1 + ERR": lambda c: (
        (np.sqrt(np.maximum(c["FLUX"], 0)) >= 2)
        & (np.sqrt(np.maximum(c["FLUX"], 0)) <= 1 + c["ERR"])
    ),
}


@pytest.mark.parametrize("where", CASES)
def test_every_reader_has_the_same_rows(catalog, columns, where) -> None:
    rows = np.flatnonzero(CASES[where](columns))
    assert 0 < len(rows) < N

    def check(found) -> None:
        assert np.asarray(found).tolist() == rows.tolist()

    options = {"columns": ["ID"], "where": where}
    check(table.read(catalog, **options)["ID"])
    check(table.read_torch(catalog, **options)["ID"])
    check(table.reader(catalog, **options).read_all()["ID"])
    parts = list(table.scan(catalog, batch_size=77, **options))
    check(np.concatenate([part["ID"] for part in parts]))
    parts = list(table.scan_torch(catalog, batch_size=77, **options))
    check(torch.cat([part["ID"] for part in parts]))
    for lazy in (False, True):
        dataset = FitsTableDataset(catalog, return_label=False, lazy=lazy, **options)
        check([int(row["ID"]) for row in dataset])
    stream = FitsTableIterableDataset(catalog, batch_size=64, **options)
    check([int(row["ID"]) for row in stream])


@pytest.mark.parametrize("where", [*CASES, "GOOD AND NOT FLAGS & 1 == 1"])
def test_columns_in_memory(columns, where) -> None:
    mask = evaluate_where(parse_where_expression(where), columns)
    expected = CASES.get(where, lambda c: c["GOOD"] & (c["FLAGS"] & 1 == 0))
    assert mask.dtype == bool
    assert np.array_equal(mask, expected(columns))


def test_a_condition_in_an_hdu(catalog, columns) -> None:
    with torchfits.open(catalog) as hdus:
        found = hdus[1].filter("ID * 2 < 7")
    assert found["ID"].tolist() == [0, 1, 2, 3]


@pytest.fixture(scope="module")
def small(tmp_path_factory) -> str:
    path = str(tmp_path_factory.mktemp("small") / "small.fits")
    top = 2**64 - 1
    table.write(
        path,
        {
            "I": np.arange(8, dtype=np.int16),
            "J": np.array([3, -3, 0, -99, 7, -7, 6, 2], dtype=np.int32),
            "U": np.array([0, 1, 2**63, top, top - 1, 5, 6, 7], dtype=np.uint64),
            "X": np.array([0.5, -0.5, np.nan, 2.5, -2.5, 0, 9, 1e300]),
            "L": np.array([True, False] * 4),
            "S": np.array(["a", "I", "J", "d", "e", "f", "g", "h"]),
            "in": np.arange(8, dtype=np.uint8),
        },
        schema={"J": {"tnull": -99}},
    )
    return path


@pytest.mark.parametrize(
    ("where", "rows"),
    [
        # A bit mask binds closer than a comparison, and behind one, & and | join.
        ("I & 1 = 1", [1, 3, 5, 7]),
        ("(I & 1) = 1 & I > 3", [5, 7]),
        ("I = 1 | I = 2", [1, 2]),
        ("(I | 1) = 1", [0, 1]),
        ("(I < 2) | (I > 6)", [0, 1, 7]),
        # Integers are exact, also with more than 64 bits.
        ("U & 1 = 1 AND U > I", [3]),
        ("U = 18446744073709551614", [4]),
        ("U + 1 > 18446744073709551615", [3]),
        ("U - 18446744073709551615 = 0", [3]),
        # A division makes a real number, and by 0 it makes none.
        ("I / 2 = 1.5", [3]),
        ("I / (I - I) IS NULL", list(range(8))),
        ("NOT 6 / I < 3", [1, 2]),
        ("6 / I IS NULL OR 6 / I < 1", [0, 7]),
        # The rest has the sign of the first number.
        ("J % 2 = -1", [1, 5]),
        ("J % 0 IS NULL", list(range(8))),
        # A missing value makes a missing result.
        ("J + 1 != 4", [1, 2, 4, 5, 6, 7]),
        ("NOT J + 1 = 4", [1, 2, 4, 5, 6, 7]),
        ("J * 0 IS NULL", [3]),
        ("X * 0 IS NOT NULL", [0, 1, 3, 4, 5, 6, 7]),
        ("NOT (X + 1 > 0 OR I > 5)", [4]),
        ("max(J, I) IS NULL OR min(X, 1) IS NULL", [2, 3]),
        ("sqrt(X) IS NULL", [1, 2, 4]),
        ("log(X) IS NULL", [1, 2, 4, 5]),
        ("X ** -1 IS NULL", [2, 5]),
        # Halves go up.
        ("round(X) = 3", [3]),
        ("round(X) = -2", [4]),
        ("round(X) = 0 AND X < 0", [1]),
        ("floor(X) = -1 OR ceil(X) = 1", [0, 1]),
        ("abs(J) = 3 AND -J > 0", [1]),
        # Any case, and the short names of the arcs.
        ("ABS(J) > 6 And Atan2(I, 1) > 1", [4, 5]),
        ("asin(X) > 0.5", [0]),
        # Words beside a column with numbers are columns, and others are texts.
        ("I = J", [6]),
        ("S = I", [1]),
        ("S = 'J'", [2]),
        ("J < I", [1, 2, 5, 7]),
        ("I BETWEEN J AND 4", [1, 2]),
        ("I IN (J, 7)", [6, 7]),
        ("I NOT IN (J, 7)", [0, 1, 2, 4, 5]),
        ("3 > I", [0, 1, 2]),
        # Truth values
        ("L", [0, 2, 4, 6]),
        ("NOT L", [1, 3, 5, 7]),
        ("!L && I > 3", [5, 7]),
        ("L + 1 = 2 AND I < 3", [0, 2]),
        # A name that is a word of Python
        ("in + 1 = 2", [1]),
    ],
)
def test_what_a_condition_means(small, where, rows) -> None:
    assert table.read(small, columns=["I"], where=where)["I"].to_pylist() == rows


@pytest.mark.parametrize(
    ("where", "message"),
    [
        ("I + 1", "needs a comparison"),
        ("I & 4", "needs a comparison"),
        ("I", "column 'I', which has no truth values"),
        ("I ^ 2 = 4", r"a power is A \*\* 2"),
        ("I @ 2 = 1", "computes with"),
        ("I // 2 = 1", "trailing tokens"),
        ("nothing(I) = 1", r"no function nothing\(\), only abs"),
        ("sqrt(I, 2) = 1", r"sqrt\(\) takes 1 numbers"),
        ("S + 1 = 2", "column 'S', which has text"),
        ("I + 'a' = 2", "not with 'a'"),
        ("I + NULL = 2", "use IS NULL"),
        ("X & 1 = 1", "bits of integers"),
        ("I & L = 1", "use AND"),
        ("I & 1 = 1.5 & I", "comparison"),
        ("1 + 1 = 2", "column"),
        ("I = 1 = 1", "complex comparison"),
        ("U * U * U > 1", "more than 128 bits"),
        ("(I + 1 = 2", "Unbalanced"),
        ("I + = 2", "where="),
        ("I = 1 # J", "where="),
    ],
)
def test_what_is_refused(small, where, message) -> None:
    with pytest.raises(ValueError, match=message):
        table.read(small, where=where)


def test_unknown_columns_have_their_error(small) -> None:
    with pytest.raises(KeyError, match="NONE_SUCH"):
        table.read(small, where="I + NONE_SUCH > 1")


def test_angle_on_the_sky(tmp_path) -> None:
    path = str(tmp_path / "sky.fits")
    ra = np.array([359.9, 0.1, 180.0, 0.0, 0.0])
    dec = np.array([0.0, 0.0, 0.0, 89.9, 0.05])
    table.write(path, {"ID": np.arange(5), "RA": ra, "DEC": dec})

    def near(where: str) -> list[int]:
        return table.read(path, where=where)["ID"].to_pylist()

    assert near("angsep(RA, DEC, 0, 0) < 0.11") == [0, 1, 4]
    assert near("angsep(RA, DEC, 0, 0) > 179.999999") == [2]
    # The other side of the pole is 0.2 degrees away.
    assert near("angsep(RA, DEC, 180, 89.9) < 0.21") == [3]


def test_the_command_line(small, tmp_path) -> None:
    from torchfits.cli.main import main

    out = str(tmp_path / "out.fits")
    assert main(["convert", small, out, "--where", "I & 1 = 1 AND J < I"]) == 0
    assert table.read(out)["I"].to_pylist() == [1, 5, 7]


def test_very_long_formulas(small) -> None:
    """The parts do not come one inside the other on the stack of Rust."""
    many = " + ".join(["I"] * 500)
    found = table.read(small, columns=["I"], where=f"{many} = 1000")
    assert found["I"].to_pylist() == [2]
    with pytest.raises(ValueError, match="nested"):
        table.read(small, where="(" * 500 + "I" + ")" * 500 + " = 1")
