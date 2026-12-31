"""Row and column edits of a table with a variable-length text column (``PA``).

Every one that added or changed rows raised ``TypeError: Column 's' VLA code
'A' is not supported``, also when the rows did not name that column.
"""

import pytest

import torchfits


@pytest.fixture(params=["PA", "QA"])
def path(request, tmp_path):
    path = str(tmp_path / "t.fits")
    torchfits.table.write(
        path,
        {"i": [1, 2], "s": ["abc", "de"]},
        schema={"s": {"format": request.param}},
    )
    return path


def _texts(path):
    table = torchfits.table.read(path).to_pydict()
    return table["i"], table["s"]


def test_rows_without_the_column_get_empty_texts(path):
    torchfits.table.append_rows(path, {"i": [3]})
    torchfits.table.insert_rows(path, {"i": [0]}, row=0)
    assert _texts(path) == ([0, 1, 2, 3], ["", "abc", "de", ""])


def test_rows_with_texts(path):
    torchfits.table.append_rows(path, {"i": [3, 4], "s": ["fghij", None]})
    torchfits.table.insert_rows(path, {"i": [0], "s": [b"k"]}, row=0)
    torchfits.table.update_rows(path, {"s": ["lm"]}, row_slice=slice(1, 2))
    assert _texts(path) == ([0, 1, 2, 3, 4], ["k", "lm", "de", "fghij", ""])


def test_rows_as_they_are_read(path):
    rows = torchfits.table.read(path)
    torchfits.table.append_rows(path, rows)
    assert _texts(path) == ([1, 2, 1, 2], ["abc", "de", "abc", "de"])


def test_replaced_column(path):
    torchfits.table.replace_column(path, "s", ["n", "opqr"])
    assert _texts(path) == ([1, 2], ["n", "opqr"])


def test_a_text_that_is_not_ascii_is_refused(path):
    with pytest.raises(ValueError, match="ASCII text only"):
        torchfits.table.append_rows(path, {"i": [3], "s": ["\u00e9"]})
    assert _texts(path) == ([1, 2], ["abc", "de"])
