"""Columns of text whose cells have as many characters as they need (``PA``, ``QA``).

The readers for Arrow gave them as lists of numbers, though the writers take strings
for them. Now they are strings, like those of a column of fixed width.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from torchfits import table

pytest.importorskip("pyarrow")

WORDS = ["abc", "", "de  ", "x" * 300, " f"]
SHOWN = [word.rstrip(" ") for word in WORDS]


@pytest.fixture(params=["PA", "QA", "compressed"])
def path(tmp_path, request):
    path = str(tmp_path / "words.fits")
    is_compressed = request.param == "compressed"
    form = "PA" if is_compressed else request.param
    schema = {"S": {"format": form}}
    data = {"S": WORDS, "N": np.arange(5)}
    table.write(path, data, schema=schema, compress=is_compressed)
    return path


def of_bytes(tmp_path, cells):
    """A table with these bytes, whatever they mean."""
    fits = pytest.importorskip("astropy.io.fits")
    path = str(tmp_path / "bytes.fits")
    cells = np.array([np.frombuffer(cell, np.uint8) for cell in cells], dtype=object)
    column = fits.Column("S", "PB()", array=cells)
    fits.BinTableHDU.from_columns([column]).writeto(path)
    form = fits.getheader(path, 1)["TFORM1"]
    fits.setval(path, "TFORM1", value=form.replace("PB", "PA"), ext=1)
    return path


def test_every_reader(path):
    assert table.read(path)["S"].to_pylist() == SHOWN
    assert table.read(path, strip=False)["S"].to_pylist() == WORDS
    assert table.read(path, rows=[3, 0])["S"].to_pylist() == [SHOWN[3], SHOWN[0]]
    assert table.read(path, where="N > 2")["S"].to_pylist() == SHOWN[3:]
    batches = table.scan(path, batch_size=2)
    assert [word for batch in batches for word in batch["S"].to_pylist()] == SHOWN
    raw = table.read(path, decode_bytes=False)["S"].to_pylist()
    assert raw == [word.encode() for word in WORDS]


def test_a_tensor_has_the_bytes(path):
    cells = table.read_torch(path, columns=["S"])["S"]
    assert all(cell.dtype == torch.uint8 for cell in cells)
    assert [bytes(cell.tolist()).decode() for cell in cells] == WORDS


def test_other_libraries(path, tmp_path):
    pytest.importorskip("pandas")
    assert table.read(path).to_pandas()["S"].tolist() == SHOWN
    pytest.importorskip("astropy")
    assert list(table.read_astropy(path)["S"]) == SHOWN
    csv = tmp_path / "words.csv"
    table.write_csv(str(csv), path)
    assert csv.read_text().splitlines()[1].startswith('"abc",')


@pytest.mark.parametrize("metadata", [False, True])
def test_into_another_file(path, tmp_path, metadata):
    again = str(tmp_path / "again.fits")
    table.write(again, table.read(path, include_fits_metadata=metadata))
    assert table.read(again)["S"].to_pylist() == SHOWN


@pytest.mark.parametrize("path", ["PA", "QA"], indirect=True)
def test_changes_of_rows(path):
    table.append_rows(path, table.read(path, rows=[0, 2], strip=False))
    table.append_rows(path, {"S": ["new", None], "N": [7, 8]})
    table.append_rows(path, table.read_torch(path, num_rows=1))
    want = [*SHOWN, "abc", "de", "new", "", "abc"]
    assert table.read(path)["S"].to_pylist() == want
    table.update_rows(path, {"S": ["longer than before"]}, slice(0, 1))
    table.insert_rows(path, {"S": [b"bytes"], "N": [9]}, row=1)
    want = ["longer than before", "bytes", *want[1:]]
    assert table.read(path)["S"].to_pylist() == want
    with pytest.raises(ValueError, match="ASCII"):
        table.append_rows(path, {"S": ["é"], "N": [1]})
    assert table.read(path)["S"].to_pylist() == want


def test_letters_that_are_not_ascii(tmp_path):
    path = of_bytes(tmp_path, ["é".encode("latin-1"), b"abc", b"\xff\xe0 "])
    for read in (table.read, lambda *args, **more: next(iter(table.scan(*args)))):
        with pytest.raises(UnicodeDecodeError, match="S"):
            read(path)["S"]
    latin = table.read(path, encoding="latin-1")["S"].to_pylist()
    assert latin == ["é", "abc", "ÿà"]
    other = table.read(path, encoding="cp1252")["S"].to_pylist()
    assert other == latin
    known = table.read(path, decode_errors="replace")["S"].to_pylist()
    assert known == ["\ufffd", "abc", "\ufffd\ufffd"]


def test_utf_8(tmp_path):
    path = of_bytes(tmp_path, ["Größe".encode(), b"abc", "—".encode()])
    found = table.read(path, encoding="utf-8")["S"].to_pylist()
    assert found == ["Größe", "abc", "—"]


def test_a_zero_byte_ends_the_text(tmp_path):
    path = of_bytes(tmp_path, [b"ab\0cd", b"\0", b"ef"])
    assert table.read(path)["S"].to_pylist() == ["ab", "", "ef"]


def test_no_rows(path):
    found = table.read(path, row_slice=(0, 0))["S"]
    assert found.to_pylist() == []
    assert str(found.type) in ("string", "large_string")
    assert table.schema(path).field("S").type == found.type
