"""Columns of Arrow on their way to FITS files, Astropy and Polars.

A table that is a part of another one has columns that begin in the middle of their
memory, and most tables have a single chunk, which nobody has to copy.
"""

from __future__ import annotations

import pytest
import torch

import torchfits
import torchfits.table

pa = pytest.importorskip("pyarrow")


def _all_kinds(rows: int) -> pa.Table:
    """Columns of every kind that goes from Arrow to a FITS file."""
    numbers = list(range(rows))
    flat = pa.array([float(i) for i in range(rows * 6)])
    pairs = pa.FixedSizeListArray.from_arrays(flat, 3)
    return pa.table(
        {
            "NUMBER": pa.array(numbers, pa.int32()),
            "MISSING": pa.array([None if i % 3 == 0 else i for i in numbers]),
            "FLAG": pa.array([i % 2 == 0 for i in numbers]),
            "MAYBE": pa.array([None if i % 4 == 0 else i % 2 == 0 for i in numbers]),
            "NAME": pa.array([f"star {i}" for i in numbers]),
            "VECTOR": pa.FixedSizeListArray.from_arrays(flat, 6),
            "HOLES": pa.array(
                [None if i % 5 == 0 else [i, None, i + 1] for i in numbers],
                pa.list_(pa.float32(), 3),
            ),
            "MATRIX": pa.FixedSizeListArray.from_arrays(pairs, 2),
            "LISTS": pa.array(
                [list(range(i % 4)) for i in numbers], pa.list_(pa.int16())
            ),
        }
    )


def test_a_part_of_an_arrow_table_is_written_like_a_copy_of_it(tmp_path):
    # Its columns begin in the middle of their memory.
    part = _all_kinds(50).slice(7, 20)
    copy = pa.concat_tables([part.slice(0, 11), part.slice(11)])
    assert part["VECTOR"].num_chunks == 1 and part["VECTOR"].chunk(0).offset == 7
    paths = [str(tmp_path / name) for name in ("part.fits", "copy.fits")]
    for path, table in zip(paths, (part, copy)):
        torchfits.table.write(path, table)
    first, second = (open(path, "rb").read() for path in paths)
    assert first == second
    found = torchfits.table.read(paths[0])
    assert found.to_pydict()["VECTOR"] == part.to_pydict()["VECTOR"]
    assert found.to_pydict()["LISTS"] == part.to_pydict()["LISTS"]


def test_a_part_of_an_arrow_table_goes_to_astropy():
    pytest.importorskip("astropy")
    names = ["NUMBER", "MISSING", "FLAG", "MAYBE", "NAME", "VECTOR", "HOLES", "MATRIX"]
    part = _all_kinds(50).select(names).slice(7, 20)
    copy = pa.concat_tables([part.slice(0, 11), part.slice(11)])
    found, expected = map(torchfits.table.to_astropy, (part, copy))
    for name in names:
        assert found[name].dtype == expected[name].dtype
        assert found[name].tolist() == expected[name].tolist()
        assert type(found[name]) is type(expected[name])
    assert found["HOLES"].mask.any() and not hasattr(found["VECTOR"], "mask")


def test_one_chunk_is_not_copied():
    from torchfits._numpy import in_one_piece

    one = pa.chunked_array([pa.array([1.0, 2.0])])
    both = pa.chunked_array([[1.0], [2.0]])
    assert in_one_piece(one).buffers()[1].address == one.chunk(0).buffers()[1].address
    assert in_one_piece(both).to_pylist() == [1.0, 2.0]
    assert in_one_piece(both.chunk(0)) is not None
    assert len(in_one_piece(pa.chunked_array([], pa.int8()))) == 0


@pytest.mark.parametrize("columns", [None, ["C", "A"]])
@pytest.mark.parametrize("hdu", [1, "STARS"])
def test_read_polars_has_the_notes_of_the_arrow_schema(tmp_path, columns, hdu):
    pytest.importorskip("polars")
    path = str(tmp_path / "notes.fits")
    data = {
        "A": torch.arange(4, dtype=torch.int32),
        "B": torch.rand(4, 6),
        "C": torch.arange(4, dtype=torch.int16),
    }
    schema = {"A": {"tnull": 3, "unit": "mag"}, "C": {"tscal": 0.5, "tzero": 1.0}}
    header = {"EXTNAME": "STARS", "TDIM2": "(2,3)"}
    torchfits.table.write(path, data, schema=schema, header=header)
    frame = torchfits.table.read_polars(path, hdu=hdu, columns=columns)
    table = torchfits.table.read(
        path, hdu=hdu, columns=columns, include_fits_metadata=True
    )
    notes = {
        field.name: {k.decode(): v.decode() for k, v in field.metadata.items()}
        for field in table.schema
    }
    assert list(frame.field_meta.items()) == list(notes.items())
    assert frame.table_meta == {"fits_hdu": "1"}
    assert frame.to_dict(as_series=False) == table.to_pydict()
    if columns is None:
        assert notes["A"]["fits_tunit"] == "mag" and notes["B"]["fits_tdim"] == "(2,3)"
