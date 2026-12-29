"""Batches of ``table.writer`` with 64-bit integers after a first batch that has none.

An empty list is an array of float64 to NumPy, and NumPy calls it safe to make float64 of
64-bit integers, which rounds many of those past 2**53.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import torchfits
from torchfits import table

BIG = 2**60 + 1  # float64 does not hold it


@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "table.fits")


@pytest.mark.parametrize("empty", [[[]], [None, []], [[], None], [None]], ids=str)
@pytest.mark.parametrize(
    "code, cells",
    [
        ("K", [np.array([BIG]), np.array([3, -BIG])]),
        ("K", [torch.tensor([BIG]), torch.tensor([3, -BIG])]),
        ("K", [[BIG], [3, -BIG]]),
        ("L", [np.array([True]), np.array([False, True])]),
    ],
)
def test_a_first_batch_without_numbers(path, empty, code, cells):
    """The format says what the column holds."""
    with table.writer(path, schema={"v": {"format": f"1P{code}"}}) as out:
        out.write({"v": empty})
        out.write({"v": cells})
    wanted = [np.asarray(cell).tolist() for cell in cells]
    assert table.read(path)["v"].to_pylist() == [[] for _ in empty] + wanted
    assert torchfits.read_header(path, hdu=1)["TFORM1"].startswith(f"1P{code}")


@pytest.mark.parametrize(
    "first, held, not_held",
    [
        ([[]], [np.array([2**60, 3])], [np.array([BIG, 3])]),
        ([np.array([0.5])], [torch.tensor([2**60, 3])], [torch.tensor([BIG, 3])]),
        (np.array([0.5]), np.array([2**60, 3]), np.array([BIG, 3])),
        (np.array([0.5]), [-(2**63), 3], [2**63 - 1, 3]),
        (np.zeros((1, 2)), np.array([[2**63, 3]], "u8"), np.array([[BIG, 3]], "u8")),
        (np.array([0.5]), np.array([2**63, 3], "u8"), np.array([2**64 - 1, 3], "u8")),
        (np.array([0.5j]), np.array([-(2**60)]), np.array([-BIG])),
    ],
)
def test_integers_after_floating_point_numbers(path, first, held, not_held):
    with table.writer(path) as out:
        out.write({"v": first})
        out.write({"v": held})
    got = torchfits.read(path, hdu=1)["v"]
    got = torch.cat(got) if isinstance(got, list) else got.reshape(-1)
    wanted = [int(one) for cell in held for one in np.ravel(cell)]
    assert [int(complex(x).real) for x in got[-len(wanted) :].tolist()] == wanted
    before = open(path, "rb").read()
    with (
        pytest.raises(TypeError, match="without loss"),
        table.writer(path, overwrite=True) as out,
    ):
        out.write({"v": first})
        out.write({"v": not_held})
    assert open(path, "rb").read() == before


def test_a_floating_point_format_takes_them_rounded(path):
    """As ``table.write`` does with it."""
    schema = {"v": {"format": "D"}}
    with table.writer(path, schema=schema) as out:
        out.write({"v": np.array([0.5])})
        out.write({"v": np.array([BIG])})
    assert table.read(path)["v"].to_pylist() == [0.5, 2.0**60]
    # The integers of an integer format are not rounded on their way.
    with (
        pytest.raises(TypeError, match="without loss"),
        table.writer(path, schema={"v": {"format": "K"}}, overwrite=True) as out,
    ):
        out.write({"v": np.array([1.0])})
        out.write({"v": np.array([BIG])})
