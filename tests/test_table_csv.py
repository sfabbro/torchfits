"""``table.write_csv`` writes what ``pyarrow.csv`` writes, byte for byte."""

from __future__ import annotations

import io

import numpy as np
import pytest

import torchfits

pa = pytest.importorskip("pyarrow")
pacsv = pytest.importorskip("pyarrow.csv")


def _table(rows=20_000):
    rng = np.random.default_rng(5)
    reals = rng.normal(size=rows) * 10.0 ** rng.integers(-20, 20, rows)
    reals[:6] = [0.0, -0.0, np.nan, np.inf, -np.inf, 1e10]
    words = ["", 'a "quote"', "a, comma", "two\nlines", "é", None]
    return pa.table(
        {
            "REAL": reals,
            "F4": reals.astype("f4"),
            "I8": rng.integers(-(2**63), 2**63, rows),
            "U1": pa.array(rng.integers(0, 256, rows, "u1"), mask=reals < 0),
            "FLAG": pa.array(reals > 1, mask=reals < -1),
            'A "NAME"': [words[i % 6] for i in range(rows)],
        }
    )


def _expected(table, delimiter=","):
    out = io.BytesIO()
    pacsv.write_csv(table, out, pacsv.WriteOptions(delimiter=delimiter))
    return out.getvalue()


@pytest.mark.parametrize("delimiter", [",", "\t", ";"])
@pytest.mark.parametrize("stream", [False, True])
def test_the_text_is_that_of_pyarrow(tmp_path, delimiter, stream):
    table, path = _table(), tmp_path / "out.csv"
    torchfits.table.write_csv(str(path), table, delimiter=delimiter, stream=stream)
    assert path.read_bytes() == _expected(table, delimiter)
    parts = table.slice(3, 9_000)
    torchfits.table.write_csv(str(path), parts.to_reader(1_000), delimiter=delimiter)
    assert path.read_bytes() == _expected(parts, delimiter)


def test_batches_and_file_objects(tmp_path):
    table, path = _table(100), tmp_path / "out.csv"
    torchfits.table.write_csv(str(path), iter(table.to_batches(30)), stream=True)
    assert path.read_bytes() == _expected(table)
    out = io.BytesIO()
    torchfits.table.write_csv(out, table)
    assert out.getvalue() == _expected(table)


def test_types_that_only_pyarrow_knows(tmp_path):
    table = pa.table({"DAY": pa.array([1, None], pa.date32()), "N": [1, 2]})
    path = tmp_path / "out.csv"
    torchfits.table.write_csv(str(path), table)
    assert path.read_bytes() == _expected(table) == b'"DAY","N"\n1970-01-02,1\n,2\n'


def test_a_table_without_rows_has_its_names(tmp_path):
    path = tmp_path / "out.csv"
    torchfits.table.write_csv(str(path), _table().slice(0, 0))
    assert path.read_bytes() == _expected(_table().slice(0, 0))


def test_batches_with_other_columns_are_an_error(tmp_path):
    batches = [pa.record_batch({"A": [1]}), pa.record_batch({"B": ["x"]})]
    path = tmp_path / "out.csv"
    with pytest.raises(ValueError, match="same columns"):
        torchfits.table.write_csv(str(path), iter(batches), stream=True)
    assert not path.exists()


@pytest.mark.parametrize("delimiter", ["", "::", '"', "\n", "é"])
def test_what_cannot_separate_values(tmp_path, delimiter):
    with pytest.raises((ValueError, TypeError)):
        torchfits.table.write_csv(
            str(tmp_path / "out.csv"), _table(3), delimiter=delimiter
        )
