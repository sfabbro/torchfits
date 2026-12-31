"""A warning about a value names the line of the program that passed it.

Python shows that line, and by default it shows a warning once for each line.
"""

import warnings

import numpy as np
import pytest
import torch

import torchfits

HALF = np.array([1.5])
LONG = ["abcdef"]


@pytest.fixture
def table(tmp_path):
    path = str(tmp_path / "table.fits")
    torchfits.table.write(path, {"n": np.arange(1, dtype=np.int32), "s": ["ab"]})
    return path


@pytest.fixture
def image(tmp_path):
    path = str(tmp_path / "image.fits")
    torchfits.write(path, [torch.zeros(4, 4), torch.zeros(4, 4)])
    return path


def _check(change):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        change()
    assert [warning.filename for warning in caught] == [__file__]


@pytest.mark.parametrize("value", [{"n": HALF}, {"s": LONG}], ids=["float", "clipped"])
def test_changed_rows(table, value):
    row = {"n": np.array([1]), "s": ["ab"]} | value
    _check(lambda: torchfits.table.append_rows(table, row))
    _check(lambda: torchfits.table.insert_rows(table, row, row=1))
    _check(lambda: torchfits.table.update_rows(table, value, row_slice=slice(0, 1)))


@pytest.mark.parametrize(
    "name, value, form", [("n", HALF, "J"), ("s", LONG, "3A")], ids=["float", "clipped"]
)
def test_written_columns(table, name, value, form):
    _check(lambda: torchfits.table.replace_column(table, name, value, format=form))
    _check(lambda: torchfits.table.insert_column(table, "new", value, format=form))
    schema = {name: {"format": form}}
    _check(
        lambda: torchfits.table.write(
            table, {name: value}, schema=schema, overwrite=True
        )
    )


def test_images_with_a_blank(image):
    data, header = torch.zeros(3, 3), {"BLANK": 5}
    _check(lambda: torchfits.insert_hdu(image, data, 1, header=header))
    _check(lambda: torchfits.replace_hdu(image, 1, data, header=header))
    _check(lambda: torchfits.write(image, data, header=header, overwrite=True))
