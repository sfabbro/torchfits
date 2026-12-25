"""Map-style ``FitsTableDataset`` and ``FitsTableIterableDataset`` agree.

Covers zero-column tables (TFIELDS = 0 with NAXIS2 rows) and the native
read fallback in ``_eager_table_columns``.
"""

from __future__ import annotations

import pytest

from torchfits.data import FitsTableDataset, FitsTableIterableDataset


def _card(text: str) -> bytes:
    return text.ljust(80).encode("ascii")


def _header(cards: list[str]) -> bytes:
    payload = b"".join(_card(c) for c in [*cards, "END"])
    return payload.ljust(-(-len(payload) // 2880) * 2880, b" ")


@pytest.fixture
def zero_column_table(tmp_path):
    """A BINTABLE with TFIELDS = 0 and six (zero-byte) rows."""
    path = tmp_path / "zero_col.fits"
    primary = _header(
        [
            "SIMPLE  =                    T",
            "BITPIX  =                    8",
            "NAXIS   =                    0",
            "EXTEND  =                    T",
        ]
    )
    table = _header(
        [
            "XTENSION= 'BINTABLE'",
            "BITPIX  =                    8",
            "NAXIS   =                    2",
            "NAXIS1  =                    0",
            "NAXIS2  =                    6",
            "PCOUNT  =                    0",
            "GCOUNT  =                    1",
            "TFIELDS =                    0",
        ]
    )
    path.write_bytes(primary + table)
    return str(path)


def test_zero_column_table_rows_match_map_style(zero_column_table):
    mapped = FitsTableDataset(zero_column_table, hdu=1, return_label=False)
    assert len(mapped) == 6
    rows = list(FitsTableIterableDataset(zero_column_table, hdu=1))
    assert rows == [mapped[i] for i in range(len(mapped))] == [{}] * 6


@pytest.mark.parametrize(("batch_size", "n_batches"), [(4, 2), (6, 1), (1, 6)])
def test_zero_column_table_batches(zero_column_table, batch_size, n_batches):
    batches = list(
        FitsTableIterableDataset(
            zero_column_table, hdu=1, batch_size=batch_size, as_batches=True
        )
    )
    assert batches == [{}] * n_batches


def test_zero_column_table_shards_cover_every_row(zero_column_table):
    per_rank = [
        list(
            FitsTableIterableDataset(
                zero_column_table, hdu=1, batch_size=2, rank=r, world_size=4
            )
        )
        for r in range(4)
    ]
    assert [len(rows) for rows in per_rank] == [2, 2, 1, 1]


@pytest.fixture
def vla_and_string_table(tmp_path):
    import numpy as np

    import torchfits.table

    path = tmp_path / "vla.fits"
    torchfits.table.write(
        str(path),
        {
            "V": [
                np.array([1], np.int32),
                np.array([2, 3], np.int32),
                np.array([4], np.int32),
            ],
            "S": np.array(["ab", "cd", "ef"]),
            "X": np.arange(3, dtype=np.int32),
        },
        schema={"V": {"format": "1PJ"}},
        overwrite=True,
    )
    return str(path)


def test_vla_rows_have_the_same_types_in_both_datasets(vla_and_string_table, caplog):
    import torch

    with caplog.at_level("WARNING", logger="torchfits.data"):
        mapped = FitsTableDataset(vla_and_string_table, return_label=False)
    # The mmap reader refuses VLA; the handle reader serves it natively, so
    # no pyarrow fallback (which would turn "S" into str).
    assert not [r for r in caplog.records if "pyarrow" in r.getMessage()]
    streamed = list(FitsTableIterableDataset(vla_and_string_table))
    assert len(mapped) == len(streamed) == 3
    for i, row in enumerate(streamed):
        ref = mapped[i]
        assert ref.keys() == row.keys()
        for key in row:
            assert isinstance(ref[key], torch.Tensor), key
            assert ref[key].dtype == row[key].dtype
            assert torch.equal(ref[key], row[key])
    assert mapped[1]["V"].tolist() == [2, 3]
    assert mapped[0]["S"].dtype == torch.uint8


@pytest.mark.parametrize(
    "error", [MemoryError("oom"), TypeError("binding bug"), KeyError("bug")]
)
def test_unexpected_native_errors_are_not_swallowed(
    vla_and_string_table, monkeypatch, error
):
    from torchfits._table.rows import OpenTable

    def boom(*args, **kwargs):
        raise error

    monkeypatch.setattr(OpenTable, "tensors", boom)
    with pytest.raises(type(error)):
        FitsTableDataset(vla_and_string_table, return_label=False)


def test_column_format_lookup_only_tolerates_native_errors(
    vla_and_string_table, monkeypatch, caplog
):
    import torchfits

    ds = FitsTableIterableDataset(vla_and_string_table, as_batches=True)
    assert ds._non_numeric_columns() == {"S"}

    def bug(*args, **kwargs):
        raise TypeError("binding bug")

    monkeypatch.setattr(torchfits, "read_table_info", bug)
    with pytest.raises(TypeError):
        ds._non_numeric_columns()

    def unreadable(*args, **kwargs):
        raise OSError("unreadable header")

    monkeypatch.setattr(torchfits, "read_table_info", unreadable)
    with caplog.at_level("WARNING", logger="torchfits.data"):
        assert ds._non_numeric_columns() == set()
    assert any("column formats" in r.getMessage() for r in caplog.records)


@pytest.fixture
def numbered_table(tmp_path):
    import numpy as np

    import torchfits

    path = tmp_path / "rows.fits"
    ids = np.arange(100, dtype=np.int32)
    torchfits.table.write(
        str(path),
        {"ID": ids, "MAG": (ids % 7).astype(np.float32)},
        overwrite=True,
    )
    return str(path)


def _ids(items):
    return [int(row["ID"]) for row in items]


@pytest.mark.parametrize("row_slice", [(10, 30), slice(10, 30), slice(95, None)])
@pytest.mark.parametrize("where", [None, "MAG < 3"])
def test_row_slice_selects_the_same_rows_everywhere(numbered_table, row_slice, where):
    """``row_slice=`` names one row window on the root reader, table.read and
    both table datasets (eager, lazy and streaming); ``where=`` selects within
    the window."""
    import torchfits

    start = row_slice[0] if isinstance(row_slice, tuple) else row_slice.start
    stop = row_slice[1] if isinstance(row_slice, tuple) else row_slice.stop
    expected = [
        i
        for i in range(start, 100 if stop is None else stop)
        if where is None or i % 7 < 3
    ]
    arrow = torchfits.table.read(
        numbered_table, hdu=1, row_slice=row_slice, where=where
    )
    assert arrow.column("ID").to_pylist() == expected
    if where is None:
        cols = torchfits.read(numbered_table, hdu=1, row_slice=row_slice)
        assert cols["ID"].tolist() == expected
    for lazy in (False, True):
        ds = FitsTableDataset(
            numbered_table,
            hdu=1,
            where=where,
            row_slice=row_slice,
            lazy=lazy,
            block_rows=8,
            return_label=False,
        )
        assert len(ds) == len(expected)
        assert _ids(ds[i] for i in range(len(ds))) == expected
    stream = FitsTableIterableDataset(
        numbered_table, hdu=1, where=where, row_slice=row_slice, batch_size=7
    )
    assert _ids(stream) == expected
    # Ranks shard the window: together they see each row exactly once.
    shards = [
        _ids(
            FitsTableIterableDataset(
                numbered_table,
                hdu=1,
                where=where,
                row_slice=row_slice,
                rank=r,
                world_size=3,
            )
        )
        for r in range(3)
    ]
    assert sum(shards, []) == expected


def test_row_slice_labels_count_the_window(numbered_table):
    ds = FitsTableDataset(numbered_table, hdu=1, row_slice=(0, 4), labels=[1, 2, 3, 4])
    assert [int(ds[i][1]) for i in range(4)] == [1, 2, 3, 4]
    with pytest.raises(ValueError, match="labels length"):
        FitsTableDataset(numbered_table, hdu=1, row_slice=(0, 4), labels=[1, 2])


def test_root_read_takes_one_row_window_form(numbered_table):
    import torchfits

    a = torchfits.read(numbered_table, hdu=1, row_slice=(5, 8))
    b = torchfits.read(numbered_table, hdu=1, start_row=6, num_rows=3)
    assert a["ID"].tolist() == b["ID"].tolist() == [5, 6, 7]
    with pytest.raises(ValueError, match="not both"):
        torchfits.read(numbered_table, hdu=1, row_slice=(5, 8), start_row=6)
