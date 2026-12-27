"""``write_parquet`` / ``write_csv`` / ``write_ipc`` accept a column dict."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits

pq = pytest.importorskip("pyarrow.parquet")


@pytest.mark.parametrize("writer", ["write_parquet", "write_csv", "write_ipc"])
def test_interop_writers_accept_column_dict(tmp_path, writer):
    dest = tmp_path / "out.bin"
    data = {
        "a": torch.tensor([1, 2, 3], dtype=torch.int32),
        "b": np.array([1.5, 2.5, 3.5]),
        "c": ["x", "y", "z"],
    }
    getattr(torchfits.table, writer)(str(dest), data)
    if writer == "write_parquet":
        got = pq.read_table(dest)
    elif writer == "write_ipc":
        import pyarrow.ipc as ipc

        got = ipc.open_file(str(dest)).read_all()
    else:
        import pyarrow.csv as pacsv

        got = pacsv.read_csv(str(dest))
    assert got.column("a").to_pylist() == [1, 2, 3]
    assert got.column("b").to_pylist() == [1.5, 2.5, 3.5]
    assert got.column("c").to_pylist() == ["x", "y", "z"]


def test_interop_writer_dict_rejects_read_kwargs(tmp_path):
    with pytest.raises(TypeError, match="require a file path"):
        torchfits.table.write_parquet(str(tmp_path / "x.parquet"), {"a": [1]}, hdu=1)


NUMBERS = {
    "float32": torch.arange(6.0),
    "uint16": torch.arange(6).to(torch.uint16),
    "truth": torch.arange(6) % 2 == 0,
    "vector": torch.arange(12.0).reshape(6, 2),
    "one": torch.arange(6).reshape(6, 1),
    "bytes": torch.tensor([list(b"ab ")] * 6, dtype=torch.uint8),
}
# These need a look at each column: they have gaps, a history, or no type in Arrow.
OTHERS = {
    "gaps": torch.arange(12.0)[::2],
    "history": torch.arange(6.0, requires_grad=True),
    "bfloat16": torch.arange(6).to(torch.bfloat16),
    "lists": [torch.arange(n) for n in range(6)],
    "words": ["a", "b", "", None, "c", "d"],
    "array": np.arange(6),
}


def _cells(made):
    """The values in each column of any table, as lists."""
    if hasattr(made, "to_pydict"):  # Arrow
        return made.to_pydict()
    names = made.colnames if hasattr(made, "colnames") else list(made.columns)
    return {
        name: [
            cell.tolist() if hasattr(cell, "tolist") else cell
            for cell in (made[name].to_list() if to_list else made[name])
        ]
        for name in names
        for to_list in [hasattr(made[name], "to_list")]
    }


@pytest.mark.parametrize("to", ["arrow", "pandas", "polars", "astropy"])
def test_columns_are_the_same_all_at_once_and_one_by_one(to):
    pytest.importorskip(to if to != "arrow" else "pyarrow")
    convert = getattr(torchfits, f"to_{to}")
    alone = {}
    for name, column in {**NUMBERS, **OTHERS}.items():
        alone.update(_cells(convert({name: column})))
    assert _cells(convert(NUMBERS)) == {name: alone[name] for name in NUMBERS}
    both = {**OTHERS, **NUMBERS}
    assert list(_cells(convert(both))) == list(both)
    assert repr(_cells(convert(both))) == repr({name: alone[name] for name in both})
    texts = _cells(convert(NUMBERS, decode_bytes=True))
    assert texts == {**{name: alone[name] for name in NUMBERS}, "bytes": ["ab"] * 6}


@pytest.mark.parametrize("to", ["arrow", "pandas", "polars", "astropy"])
@pytest.mark.parametrize("decode_bytes", [False, True])
def test_tables_without_rows(to, decode_bytes):
    """A null pointer for the numbers ended the process."""
    pytest.importorskip(to if to != "arrow" else "pyarrow")
    convert = getattr(torchfits, f"to_{to}")
    some = {name: column[:0] for name, column in {**NUMBERS, **OTHERS}.items()}
    for names in (list(NUMBERS), list(some), ["history"]):
        made = convert({n: some[n] for n in names}, decode_bytes=decode_bytes)
        assert len(made) == 0
        assert list(_cells(made)) == names


def test_a_table_for_astropy_has_numbers_of_its_own():
    pytest.importorskip("astropy")
    data = {"tensor": torch.arange(6.0), "array": np.arange(6.0)}
    for names in (["tensor"], ["array"], ["tensor", "array"]):
        made = torchfits.to_astropy({name: data[name] for name in names})
        for name in names:
            made[name][:] = -1
            assert data[name].tolist() == list(range(6))


@pytest.mark.parametrize("to", ["arrow", "polars"])
def test_wrong_options_are_errors_also_if_no_column_needs_them(to):
    pytest.importorskip(to if to != "arrow" else "pyarrow")
    convert = getattr(torchfits, f"to_{to}")
    for wrong, error in (
        ({"vla_policy": "object"}, ValueError),
        ({"encoding": "nothing"}, LookupError),
        ({"decode_errors": "nothing"}, ValueError),
        ({"time_columns": True}, TypeError),
    ):
        with pytest.raises(error):
            convert(NUMBERS, **wrong)
