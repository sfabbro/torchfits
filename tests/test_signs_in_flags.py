"""PyTorch can keep the sign of a tensor in a flag, as in ``x.conj().imag``.

Whoever looks at the memory does not see it: a file would get the numbers with the
other sign.
"""

from __future__ import annotations

import pytest
import torch

import torchfits
from torchfits import table


def _numbers(rows: int = 4, columns: int = 0) -> torch.Tensor:
    shape = (rows, columns) if columns else (rows,)
    count = rows * max(columns, 1)
    parts = torch.arange(1.0, count + 1).reshape(shape)
    numbers = torch.complex(parts, parts).conj().imag
    assert numbers.is_neg() and not numbers.is_contiguous()
    return numbers


FORMS = [
    lambda value: value,
    lambda value: torch._neg_view(-value.contiguous().resolve_neg()),
    lambda value: value.double(),
]


@pytest.mark.parametrize("form", FORMS)
def test_columns(tmp_path, form):
    path = tmp_path / "t.fits"
    one, vectors = form(_numbers()), form(_numbers(4, 3))
    columns = {"A": one, "V": vectors}
    for write in (table.write, torchfits.write):
        for extra in ({}, {"S": ["a", "b", "c", "d"]}, {"L": [1, 2, 3, 4]}):
            write(path, {**columns, **extra}, overwrite=True)
            read = table.read_torch(path)
            assert read["A"].equal(one) and read["V"].equal(vectors)
    table.write(path, columns, overwrite=True, schema={"A": {"unit": "s"}})
    assert table.read_torch(path)["A"].equal(one)


@pytest.mark.parametrize("form", FORMS)
def test_rows_of_different_lengths(tmp_path, form):
    path = tmp_path / "t.fits"
    numbers = form(_numbers(6))
    rows = [numbers[:3], numbers[3:4], numbers[4:]]
    table.write(path, {"R": rows})
    table.append_rows(path, {"R": rows})
    read = table.read_torch(path)["R"]
    assert all(a.equal(b) for a, b in zip(read, rows * 2, strict=True))


@pytest.mark.parametrize("form", FORMS)
def test_changes_of_a_table(tmp_path, form):
    path = tmp_path / "t.fits"
    numbers = form(_numbers())
    other = torch.zeros(4, dtype=numbers.dtype)
    with table.writer(path) as stream:
        stream.write({"A": numbers})
        stream.write({"A": numbers})
    assert table.read_torch(path)["A"].equal(torch.cat([numbers] * 2))
    table.write(path, {"A": other}, overwrite=True)
    table.append_rows(path, {"A": numbers})
    table.insert_rows(path, {"A": numbers}, row=0)
    table.update_rows(path, {"A": numbers}, row_slice=slice(4, 8))
    assert table.read_torch(path)["A"].equal(torch.cat([numbers] * 3))
    table.replace_column(path, "A", torch.cat([numbers] * 3))
    table.insert_column(path, "B", torch.cat([numbers] * 3))
    read = table.read_torch(path)
    assert read["A"].equal(read["B"]) and read["A"][:4].equal(numbers)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("compress", [False, "RICE_1", "GZIP_1"])
def test_images(tmp_path, form, compress):
    path = tmp_path / "i.fits"
    numbers = form(_numbers(32, 32))
    options = {"quantize_level": 0} if compress == "GZIP_1" else {}
    if compress == "RICE_1":
        numbers = form(_numbers(32, 32).round())
    torchfits.write(path, numbers, compress=compress, **options)
    read = torchfits.read_tensor(path, hdu=1 if compress else 0)
    assert torch.allclose(read, numbers.to(read.dtype), atol=1.0)
    assert read.max() < 0


def test_a_box_of_an_image_and_a_stream(tmp_path):
    path = tmp_path / "i.fits"
    numbers = _numbers(4, 4)
    torchfits.write(path, torch.zeros(8, 8))
    torchfits.write_subset(path, numbers, (2, 2))
    assert torchfits.read_tensor(path)[2:6, 2:6].equal(numbers)


def test_cutouts_into_a_tensor_with_a_flag(tmp_path):
    path = tmp_path / "i.fits"
    pixels = torch.arange(64.0).reshape(8, 8)
    torchfits.write(path, pixels)
    out = torch._neg_view(torch.zeros(1, 4, 4))
    assert torchfits.read_cutouts(path, 0, [(0, 0)], 4, out=out) is out
    assert out[0].equal(pixels[:4, :4])


def test_complex_columns(tmp_path):
    path = tmp_path / "t.fits"
    numbers = torch.tensor([1 + 2j, 3 - 4j]).conj()
    assert numbers.is_conj()
    table.write(path, {"C": numbers})
    assert table.read_torch(path)["C"].equal(numbers.resolve_conj())
    table.append_rows(path, {"C": numbers})
    assert table.read_torch(path)["C"][2:].equal(numbers.resolve_conj())
