"""TableHDU (in memory) and TableHDURef (file-backed) row/column operations.

Covers the in-memory editors (add_column, append_rows, head, iter_rows, VLA
lengths), the lazy reference's file mutators (*_file), and the VLA / complex
coercion they route through.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits
from torchfits import TableHDU, table

pytest.importorskip("pyarrow")

VLA_LENGTHS = [1, 0, 3, 2, 4]


@pytest.fixture
def path(tmp_path):
    p = str(tmp_path / "r.fits")
    table.write(
        p,
        {
            "ID": np.arange(5, dtype=np.int32),
            "X": np.arange(5, dtype=np.float32) * 2,
            "V": [torch.arange(n, dtype=torch.int32) for n in VLA_LENGTHS],
            "Z": np.arange(5).astype(np.complex64) * (1 + 1j),
        },
        overwrite=True,
    )
    return p


def _ref(path):
    with torchfits.open(path) as hdul:
        return hdul[1]


def _ids(path):
    return table.read(path, columns=["ID"]).column("ID").to_pylist()


# -- in-memory TableHDU ---------------------------------------------------------


def test_table_hdu_head_iter_rows_and_vla_lengths(path):
    t = _ref(path).materialize()
    assert isinstance(t, TableHDU)
    assert t.vla_lengths == {"V": VLA_LENGTHS}
    assert t.get_vla_lengths("V") == VLA_LENGTHS
    with pytest.raises(KeyError, match="not a VLA"):
        t.get_vla_lengths("ID")

    assert t.head(2)["ID"].tolist() == [0, 1]
    assert t.head(2).head(9).num_rows == 2
    with pytest.raises(ValueError, match="n >= 0"):
        t.head(-1)

    batches = list(t.iter_rows(batch_size=3))
    assert [b["ID"].tolist() for b in batches] == [[0, 1, 2], [3, 4]]
    assert [len(v) for v in batches[1]["V"]] == [2, 4]
    with pytest.raises(ValueError, match="batch_size"):
        list(t.iter_rows(batch_size=0))


def test_table_hdu_add_column_and_append_rows(path):
    t = _ref(path).materialize()
    added = t.add_column("Y", torch.ones(5))
    assert added.columns[-1] == "Y" and "Y" not in t.columns
    with pytest.raises(KeyError, match="already exists"):
        t.add_column("ID", torch.zeros(5))
    assert t.add_column("ID", torch.zeros(5), overwrite=True)["ID"].sum() == 0
    with pytest.raises(ValueError, match="has 2 rows, expected 5"):
        t.add_column("W", torch.ones(2))

    rows = {
        "ID": torch.tensor([9], dtype=torch.int32),
        "X": torch.tensor([1.0]),
        "V": [torch.tensor([7, 7], dtype=torch.int32)],
        "Z": torch.tensor([2 - 1j], dtype=torch.complex64),
    }
    grown = t.append_rows(rows)
    assert grown.num_rows == 6
    assert grown["ID"].tolist() == [0, 1, 2, 3, 4, 9]
    assert grown.get_vla_lengths("V") == VLA_LENGTHS + [2]
    with pytest.raises(ValueError, match="exactly matching columns"):
        t.append_rows({"ID": torch.tensor([1], dtype=torch.int32)})
    with pytest.raises(ValueError, match="non-empty"):
        t.append_rows({})


# -- file-backed TableHDURef ----------------------------------------------------


def test_ref_reads_rows_and_arrow(path):
    ref = _ref(path)
    assert ref.num_rows == len(ref) == 5
    assert ref.head(2).num_rows == 2
    assert ref.vla_lengths == {"V": VLA_LENGTHS}
    batches = list(ref.select(["ID"]).iter_rows(batch_size=2))
    assert [b["ID"].tolist() for b in batches] == [[0, 1], [2, 3], [4]]
    arrow = ref.select(["ID", "V"]).head(3).to_arrow()
    assert arrow.column_names == ["ID", "V"]
    assert arrow.column("V").to_pylist() == [[0], [], [0, 1, 2]]
    with pytest.raises(TypeError, match="columns"):
        ref.to_arrow(columns=["ID"])


def test_ref_row_mutators(path):
    ref = _ref(path)
    ref = ref.insert_rows_file(
        {
            "ID": np.array([10, 11], dtype=np.int32),
            "X": np.array([1.5, 2.5], dtype=np.float32),
            "V": [[5], [6, 6, 6]],
            "Z": np.array([1j, -1j], dtype=np.complex64),
        },
        row=1,
    )
    assert ref.num_rows == 7
    assert _ids(path) == [0, 10, 11, 1, 2, 3, 4]
    assert ref.vla_lengths["V"] == [1, 1, 3, 0, 3, 2, 4]

    ref = ref.delete_rows_file(slice(1, 3))
    assert _ids(path) == [0, 1, 2, 3, 4]
    assert ref.num_rows == 5

    ref = ref.update_rows_file(
        {
            "X": np.array([-1.0, -2.0], dtype=np.float32),
            "V": [[8, 8], []],
            "Z": np.array([3 + 4j, 0], dtype=np.complex64),
        },
        (0, 2),
    )
    got = table.read(path, columns=["X", "V"]).to_pydict()
    assert got["X"][:3] == [-1.0, -2.0, 4.0]
    assert got["V"][:3] == [[8, 8], [], [0, 1, 2]]
    # Arrow has no complex type; the torch reader returns the column as-is.
    z = torchfits.read(path, hdu=1, mode="table")["Z"]
    assert z.dtype == torch.complex64
    assert z.reshape(-1)[:3].tolist() == [3 + 4j, 0j, 2 + 2j]


def test_ref_column_mutators(path):
    ref = _ref(path).rename_columns_file({"X": "XX"})
    assert ref.columns == ["ID", "XX", "V", "Z"]
    ref = ref.drop_columns_file(["Z", "V"])
    assert ref.columns == ["ID", "XX"]
    assert table.read(path).column_names == ["ID", "XX"]


def test_ref_append_rejects_complex_for_real_column(path):
    with pytest.raises(TypeError, match="'ID' holds complex values, which its FITS"):
        _ref(path).append_rows_file(
            {
                "ID": np.array([1j]),
                "X": np.array([1.0], dtype=np.float32),
                "V": [[1]],
                "Z": np.array([1j], dtype=np.complex64),
            }
        )


def test_ref_append_takes_real_tensor_for_complex_column(path):
    # A real tensor is taken as a real NumPy array is: a zero imaginary part
    # (it raised "must be complex"). A boolean one is no number.
    with pytest.raises(TypeError, match="'Z' holds booleans, which its FITS"):
        _ref(path).append_rows_file(
            {
                "ID": np.array([1], dtype=np.int32),
                "X": np.array([1.0], dtype=np.float32),
                "V": [[1]],
                "Z": torch.tensor([True]),
            }
        )
    _ref(path).append_rows_file(
        {
            "ID": np.array([1], dtype=np.int32),
            "X": np.array([1.0], dtype=np.float32),
            "V": [[1]],
            "Z": torch.tensor([1.5]),
        }
    )
    assert complex(table.read_torch(path)["Z"][-1]) == 1.5 + 0j


def test_in_memory_table_slices_numpy_and_tuple_columns():
    """iter_rows yielded numpy and tuple columns whole in every batch.

    The constructor accepts them (and counts their rows), but iter_rows only
    sliced tensors and lists, and head()/filter() could not slice a tuple
    column (head raised "equal row counts"). All three now treat every
    row-aligned column alike.
    """
    t = TableHDU(
        {"a": torch.arange(5), "b": np.arange(5) * 10, "c": tuple(range(100, 105))}
    )
    batches = list(t.iter_rows(batch_size=2))
    assert [b["a"].tolist() for b in batches] == [[0, 1], [2, 3], [4]]
    assert [b["b"].tolist() for b in batches] == [[0, 10], [20, 30], [40]]
    assert [b["c"] for b in batches] == [(100, 101), (102, 103), (104,)]

    assert t.head(2).num_rows == 2
    assert t.head(2)._raw_data["c"] == (100, 101)
    assert t.filter("c > 102")._raw_data["c"] == (103, 104)
    assert t.filter("a > 2")._raw_data["b"].tolist() == [30, 40]


@pytest.mark.parametrize("size", [1, 3, 8, 200, 1000])
@pytest.mark.parametrize("rows", [0, 1, 8, 192, 193, 200])
def test_in_memory_table_batches_are_slices(rows, size):
    """Tensors are cut into up to 64 batches at a time."""
    columns = {
        "number": torch.arange(rows),
        "vector": torch.arange(rows * 3.0).reshape(rows, 3),
        "one": torch.arange(rows).reshape(rows, 1),
        "history": torch.arange(float(rows), requires_grad=True),
        "list": list(range(rows)),
    }
    wanted = {**columns, "one": columns["one"].reshape(rows)}
    batches = list(TableHDU(columns).iter_rows(size))
    assert len(batches) == -(-rows // size)
    for i, batch in enumerate(batches):
        assert list(batch) == list(columns)
        part = slice(i * size, (i + 1) * size)
        assert batch["list"] == wanted["list"][part]
        for name in ("number", "vector", "one", "history"):
            assert torch.equal(batch[name], wanted[name][part])
            assert batch[name].data_ptr() == wanted[name][part].data_ptr()
        assert batch["history"].requires_grad and not batch["vector"].requires_grad
        # A batch can go into a loss, and its shape can change.
        batch["vector"].requires_grad_()
        batch["number"].unsqueeze_(0)
    assert columns["number"].shape == (rows,) and not columns["vector"].requires_grad


def _filter_vs_read(tmp_path, data, schema, where):
    p = str(tmp_path / "f.fits")
    table.write(p, data, schema=schema, overwrite=True)
    want = table.read_torch(p, hdu=1, where=where)
    got = TableHDU.from_fits(p, 1).filter(where)
    return {k: v.tolist() for k, v in got._raw_data.items()}, {
        k: v.tolist() for k, v in want.items()
    }


def test_filter_compares_what_table_read_compares(tmp_path):
    # A 2B byte column holding 255 was decoded as ASCII: UnicodeDecodeError.
    got, want = _filter_vs_read(
        tmp_path,
        {
            "ID": np.arange(5, dtype=np.int32),
            "B": np.array([[255, 0], [1, 2], [3, 4], [5, 6], [7, 8]], np.uint8),
        },
        {"B": {"format": "2B"}},
        "ID > 1",
    )
    assert got["ID"] == want["ID"] == [2, 3, 4]
    assert got["B"] == want["B"]

    # TNULL 32767 under TZERO 32768 is the physical 65535: [65535], not [].
    got, want = _filter_vs_read(
        tmp_path,
        {"U": np.array([1, 65535, 3], dtype=np.uint16)},
        {"U": {"tnull": 65535}},
        "U > 10",
    )
    assert got["U"] == want["U"] == []

    # TNULL -999 is null, not a negative value: [-999, -3], not [-3].
    got, want = _filter_vs_read(
        tmp_path,
        {"X": np.array([1, -999, 5, -3], dtype=np.int32)},
        {"X": {"tnull": -999}},
        "X < 0",
    )
    assert got["X"] == want["X"] == [-3]

    # A complex column the predicate does not name raised
    # ArrowNotImplementedError (numpy type 14).
    got, want = _filter_vs_read(
        tmp_path,
        {"ID": np.arange(4, dtype=np.int32), "Z": np.arange(4).astype(np.complex64)},
        None,
        "ID > 1",
    )
    assert got["ID"] == want["ID"] == [2, 3]
    assert got["Z"] == want["Z"]


def test_head_and_filter_then_drop_every_column_keep_the_row_count(path):
    hdu = TableHDU.from_fits(path, 1).select(["ID"])
    columns = ["ID"]
    head = hdu.head(2)
    assert head["ID"].tolist() == [0, 1]
    # The copied header kept NAXIS2 = 5, which a columnless table reads.
    assert head.drop_columns(columns).num_rows == 2
    kept = hdu.filter("ID > 3")
    assert kept["ID"].tolist() == [4]
    assert kept.drop_columns(columns).num_rows == 1


def test_select_and_drop_schema_list_the_columns_kept(tmp_path):
    p = str(tmp_path / "s.fits")
    table.write(p, {"ID": np.arange(3, dtype=np.int32), "NAME": ["a", "b", "c"]})
    hdu = TableHDU.from_fits(p, 1)

    def names(t):
        return [c["name"] for c in t.schema["columns"]]

    # The schema came from the source header: [ID, NAME] with .columns [ID].
    picked = hdu.select(["ID"])
    assert picked.columns == names(picked) == ["ID"]
    assert picked.string_columns == []
    dropped = hdu.drop_columns(["NAME"])
    assert names(dropped) == ["ID"] and dropped.string_columns == []
    with torchfits.open(p) as hdul:
        materialized = hdul[1].select(["ID"]).materialize()
        assert materialized.columns == names(materialized) == ["ID"]
    assert names(hdu) == ["ID", "NAME"] and hdu.string_columns == ["NAME"]


def test_materialize_copies_the_ref_header(path):
    with torchfits.open(path) as hdul:
        ref = hdul[1]
        table_hdu = ref.materialize()
        table_hdu.header["NAXIS2"] = 0
        # The shared header made the ref report 0 rows.
        assert ref.num_rows == 5
        assert ref.header["NAXIS2"] == 5
