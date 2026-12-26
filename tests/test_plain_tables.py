"""A dict of plain tensors or arrays goes to a table without any preparation.

These tests write it with and without it: the file and the error are the same.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pytest
import torch

import torchfits
from torchfits import table
from torchfits._io_engine import _write_helpers, write_api

TYPES = [
    torch.bool,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float32,
    torch.float64,
]
SHAPES = [(5,), (5, 1), (5, 3), (1, 7), (1,)]
GRID = np.arange(24.0).reshape(4, 6)
READ_ONLY = np.arange(5)
READ_ONLY.flags.writeable = False


def _tables() -> list[dict[Any, Any]]:
    out: list[dict[Any, Any]] = []
    for dtype in TYPES:
        for shape in SHAPES:
            values = torch.arange(int(np.prod(shape))).reshape(shape)
            out += [{"A": (values % 2).to(dtype)}, {"A": values.to(dtype).numpy()}]
    three = torch.arange(3)
    out += [
        {"A": three, "B": torch.arange(4)},  # not as long
        {"A": three, "a": three},
        {"": three},
        {"é": three},
        {"a b": three, "END": three},
        {"T" * 70: three},
        {"A": torch.arange(12).reshape(3, 4).T},
        {"A": torch.arange(12)[::3]},
        {"A": three.expand(5, 3)},
        {"A": torch.tensor([1 + 2j, 3 - 4j]).conj().imag},
        {"A": torch.tensor([1.0, float("nan")], requires_grad=True)},
        {"A": GRID[:, ::2], "B": GRID.T[:4]},
        {"A": READ_ONLY},
        {"A": READ_ONLY[::-1]},
    ]
    return out


def _others() -> list[dict[Any, Any]]:
    """These need the long way."""
    return [
        {},
        {"data": torch.arange(3)},
        {1: torch.arange(3)},
        {"A": torch.zeros(3, dtype=torch.uint16)},
        {"A": torch.arange(3, dtype=torch.int8)},
        {"A": torch.zeros(0)},
        {"A": torch.zeros(2, 3, 4)},
        {"A": [1, 2]},
        {"A": np.arange(3, dtype=">i4" if np.little_endian else "<i4")},
        {"A": np.ma.masked_array([1, 2], mask=[False, True])},
        {"A": np.array(["a", "b"])},
        {"A": np.array([1.5, None], dtype=object)},
        {"A": np.zeros(2, "f2")},
    ]


def test_which_tables_are_plain():
    assert all(map(_write_helpers.plain_layout, _tables()))
    assert not any(map(_write_helpers.plain_layout, _others()))


@pytest.mark.parametrize("write", [table.write, torchfits.write])
@pytest.mark.parametrize("checksum", [False, True])
def test_a_plain_table_is_written_as_any_other(tmp_path, monkeypatch, write, checksum):
    path = str(tmp_path / "t.fits")

    def outcome(data: dict[Any, Any]) -> Any:
        try:
            write(path, data, overwrite=True, checksum=checksum)
        except (ValueError, TypeError, RuntimeError) as error:
            return type(error), str(error)
        with open(path, "rb") as file:
            # The time of the checksum is in a comment, and so in the checksum.
            time = rb"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d|CHECKSUM= '.{16}'"
            return re.sub(time, b"", file.read())

    short = [outcome(data) for data in _tables()]
    for module in (_write_helpers, write_api):
        monkeypatch.setattr(module, "plain_layout", lambda data: None)
    for data, result in zip(_tables(), short, strict=True):
        assert outcome(data) == result, data


LISTS: list[tuple[list[Any], str | None]] = [
    ([1, -2, 3], "int64"),
    ([2**63 - 1, -(2**63)], "int64"),
    ([1.5, float("inf"), -0.0], "float64"),
    ([True, False], "bool"),
    # Another way has to find out what these are.
    ([], None),
    ([2**63], None),
    ([1, 2.5], None),
    ([1.5, 2], None),
    ([True, 2], None),
    ([1, None], None),
    ([1, "a"], None),
    (["a", "b"], None),
    ([[1, 2], [3, 4]], None),
    ([np.float64(1.5)], None),
    ([torch.tensor(1)], None),
]


@pytest.mark.parametrize("values, dtype", LISTS)
def test_numbers_of_a_list(values, dtype):
    from torchfits._numpy import list_array

    array = list_array(values)
    assert (None if array is None else array.dtype.name) == dtype
    if dtype is not None:
        assert array.tobytes() == np.asarray(values).tobytes()
        array[0] = 0  # it belongs to the caller
    assert list_array(tuple(values)) is None


@pytest.mark.parametrize("write", [table.write, torchfits.write])
def test_a_list_is_written_as_the_array_that_it_makes(tmp_path, write):
    names = ["one", "two", "three"]
    lists = {"A": [1, 2, 3], "B": [0.5, 1.5, 2.5], "C": [True, False, True]}
    arrays = {name: np.asarray(values) for name, values in lists.items()}
    for extra in ({}, {"S": names}):
        write(tmp_path / "a.fits", {**lists, **extra})
        write(tmp_path / "b.fits", {**arrays, **extra})
        assert (tmp_path / "a.fits").read_bytes() == (tmp_path / "b.fits").read_bytes()
        (tmp_path / "a.fits").unlink()
        (tmp_path / "b.fits").unlink()


def test_batches_of_a_stream_are_the_rows_of_one_table(tmp_path):
    rows = {"A": torch.arange(50), "B": torch.randn(50), "C": torch.randn(50, 3)}
    table.write(tmp_path / "all.fits", rows)
    whole = (tmp_path / "all.fits").read_bytes()
    kinds = {
        "tensors": lambda value: value,
        "arrays": lambda value: value.numpy(),
        "every other row of a copy": lambda value: value.repeat_interleave(2, 0)[::2],
        "lists of integers": lambda value: (
            value if value.is_floating_point() else value.tolist()
        ),
    }
    for name, kind in kinds.items():
        with table.writer(tmp_path / "t.fits", overwrite=True) as stream:
            stream.write({key: value[:10] for key, value in rows.items()})
            stream.write({key: kind(value[10:20]) for key, value in rows.items()})
            stream.write({key: value[20:] for key, value in rows.items()})
        assert (tmp_path / "t.fits").read_bytes() == whole, name


@pytest.mark.parametrize(
    "batch, error, text",
    [
        ({"B": torch.zeros(2), "A": torch.arange(2)}, ValueError, "do not match"),
        ({"A": torch.arange(2)}, ValueError, "do not match"),
        ({"A": torch.arange(2), "B": torch.zeros(3)}, ValueError, "lengths"),
        ({"A": torch.arange(2), "B": torch.zeros(2, 2)}, ValueError, "cell shape"),
        ({"A": torch.zeros(2), "B": torch.zeros(2)}, TypeError, "without loss"),
    ],
)
def test_a_stream_refuses_a_batch_of_other_columns(tmp_path, batch, error, text):
    path = tmp_path / "t.fits"
    with pytest.raises(error, match=text), table.writer(path) as stream:
        stream.write({"A": torch.arange(2), "B": torch.zeros(2)})
        stream.write(batch)
    assert not path.exists()


def test_a_stream_with_a_schema_or_a_header_looks_at_every_batch(tmp_path):
    batch = {"A": torch.arange(4)}
    options: list[dict[str, Any]] = [
        {"schema": {"A": {"bzero": 5}}},
        {"schema": {"A": {"format": "1J"}}},
        {"header": {"TUNIT1": "s"}},
        {"quantize": None, "table_type": "ascii"},
    ]
    for option in options:
        table.write(tmp_path / "all.fits", batch, overwrite=True, **option)
        with table.writer(tmp_path / "t.fits", overwrite=True, **option) as stream:
            stream.write({"A": batch["A"][:1]})
            stream.write({"A": batch["A"][1:]})
        read = [table.read(tmp_path / name) for name in ("all.fits", "t.fits")]
        assert read[0].equals(read[1]), option
