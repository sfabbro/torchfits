"""``where=`` on table datasets selects rows without changing their representation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from torchfits import Header, HDUList, TableHDU, TensorHDU
from torchfits.data import FitsTableDataset, FitsTableIterableDataset
from torchfits.transforms import TNullToNan


@pytest.fixture()
def catalog(tmp_path: Path) -> str:
    n = 9
    cols = {
        "ID": np.arange(n, dtype=np.int64),
        "NAME": np.array(["a", "bb", "ccc", "d", "ee", "f", "gg", "h", "iii"]),
        "U16": np.array([0, 1, 40000, 65535, 2, 3, 4, 5, 6], dtype=np.uint16),
        "S": np.array([1, 2, -99, 4, 5, -99, 7, 8, 9], dtype=np.int16),
        "FLAG": np.array([True, False] * 4 + [True]),
        "VEC": np.arange(2 * n, dtype=np.float32).reshape(n, 2),
    }
    path = tmp_path / "cat.fits"
    HDUList(
        [TensorHDU(torch.empty(0)), TableHDU(cols, header=Header({"TNULL4": -99}))]
    ).write(str(path), overwrite=True)
    return str(path)


def _assert_rows_equal(got: dict, want: dict) -> None:
    assert got.keys() == want.keys()
    for key in want:
        assert isinstance(got[key], torch.Tensor), key
        assert got[key].dtype == want[key].dtype, key
        assert torch.equal(got[key], want[key]), key


WHERE = "ID >= 2 AND ID != 4 OR NAME == 'a'"
SELECTED = [0, 2, 3, 5, 6, 7, 8]


def test_map_dataset_where_matches_unfiltered_rows(catalog: str) -> None:
    full = FitsTableDataset(catalog)
    filtered = FitsTableDataset(catalog, where=WHERE)
    assert len(filtered) == len(SELECTED)
    for i, src in enumerate(SELECTED):
        _assert_rows_equal(filtered[i][0], full[src][0])
    # Nulls stay stored sentinels; TNullToNan is the documented conversion.
    assert filtered[1][0]["S"].item() == -99
    assert torch.isnan(TNullToNan({"S": -99})(filtered[1][0])["S"])


def test_map_dataset_where_without_matches(catalog: str) -> None:
    assert len(FitsTableDataset(catalog, where="ID > 100")) == 0


@pytest.mark.parametrize("batch_size", [2, 64])
def test_iterable_where_matches_unfiltered_rows(catalog: str, batch_size: int) -> None:
    full = list(FitsTableIterableDataset(catalog, batch_size=batch_size))
    filtered = list(
        FitsTableIterableDataset(catalog, where=WHERE, batch_size=batch_size)
    )
    assert len(filtered) == len(SELECTED)
    for row, src in zip(filtered, SELECTED):
        _assert_rows_equal(row, full[src])


@pytest.mark.parametrize("world_size", [2, 3])
def test_iterable_where_sharded_windows(catalog: str, world_size: int) -> None:
    full = list(FitsTableIterableDataset(catalog, batch_size=2))
    rows = []
    for rank in range(world_size):
        rows += list(
            FitsTableIterableDataset(
                catalog, where=WHERE, batch_size=2, rank=rank, world_size=world_size
            )
        )
    assert [int(r["ID"]) for r in rows] == SELECTED
    for row, src in zip(rows, SELECTED):
        _assert_rows_equal(row, full[src])


def test_iterable_where_as_batches_matches_unfiltered(catalog: str) -> None:
    (full,) = list(FitsTableIterableDataset(catalog, as_batches=True))
    batches = list(
        FitsTableIterableDataset(catalog, where=WHERE, as_batches=True, batch_size=4)
    )
    keep = torch.tensor(SELECTED)
    assert batches
    assert set(batches[0]) == set(full)
    for key in full:
        got = torch.cat([b[key] for b in batches])
        assert got.dtype == full[key].dtype, key
        assert torch.equal(got, full[key][keep]), key


@pytest.mark.parametrize("where", ["ID >= 2 AND S > 0", WHERE])
@pytest.mark.parametrize("as_batches", [False, True])
def test_iterable_where_reads_each_chunk_once(
    catalog: str, table_reads: list, where: str, as_batches: bool
) -> None:
    """One read per chunk: the predicate columns are not read again."""
    want = list(FitsTableIterableDataset(catalog, where=where, as_batches=as_batches))
    table_reads.clear()
    got = list(
        FitsTableIterableDataset(
            catalog, where=where, batch_size=2, as_batches=as_batches
        )
    )
    # 9 rows in windows of 2
    windows = [(0, 2), (2, 4), (4, 6), (6, 8), (8, 9)]
    assert [read[1:] for read in table_reads] == windows
    if as_batches:
        got = [{k: torch.cat([b[k] for b in got]) for k in got[0]}]
    assert len(got) == len(want)
    for row, src in zip(got, want):
        _assert_rows_equal(row, src)


@pytest.mark.parametrize(
    "where,selected",
    [
        # S carries TNULL -99: a null never satisfies `S != 5`.
        ("ID >= 2 AND S != 5", [3, 6, 7, 8]),
        (WHERE, SELECTED),
    ],
)
@pytest.mark.parametrize("columns", [None, ["NAME", "VEC"]])
def test_map_dataset_where_reads_once(
    catalog: str,
    table_reads: list,
    where: str,
    selected: list[int],
    columns: list[str] | None,
) -> None:
    """One read: the predicate columns are not read a second time."""
    full = FitsTableDataset(catalog, columns=columns)
    table_reads.clear()
    filtered = FitsTableDataset(catalog, where=where, columns=columns)
    assert len(table_reads) == 1, table_reads
    assert len(filtered) == len(selected)
    for i, src in enumerate(selected):
        _assert_rows_equal(filtered[i][0], full[src][0])


def test_map_dataset_where_unknown_column(catalog: str) -> None:
    with pytest.raises(KeyError, match="NOPE"):
        FitsTableDataset(catalog, where="NOPE > 1", columns=["ID"])
