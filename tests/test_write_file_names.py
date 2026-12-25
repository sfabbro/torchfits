"""A path with parentheses can be written.

CFITSIO's create reads ``name(template)`` as a file to create from a
template, wherever the ``(`` is: every write into ``data (1)/`` failed, and
writing ``image (1).fits`` (a browser's name for a second download) failed
after creating ``.image `` (its temp file's name cut at the ``(``). A write
path that ends in a ``(...)`` section is refused before CFITSIO sees it, so
every ``(`` a create gets is part of the name: it is created literally, as
a ``[`` in a directory name already was. Reads and edits of such a path
worked.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

import torchfits

NAMES = ["image (1).fits", "a(b).fits", "run (2) final.fits", "data (1)/image.fits"]


def _write(path, kind, **kwargs):
    if kind == "image":
        torchfits.write(path, torch.arange(4.0).reshape(2, 2), **kwargs)
    elif kind == "table":
        torchfits.table.write(path, {"a": np.arange(3)}, **kwargs)
    else:
        torchfits.write(path, torch.arange(16.0).reshape(4, 4), compress=True, **kwargs)


@pytest.mark.parametrize("kind", ["image", "table", "compressed"])
@pytest.mark.parametrize("name", NAMES)
def test_a_path_with_parentheses_is_written_and_nothing_else(tmp_path, name, kind):
    path = tmp_path / name
    path.parent.mkdir(exist_ok=True)
    _write(str(path), kind)
    _write(str(path), kind, overwrite=True)
    assert os.listdir(path.parent) == [path.name]
    if kind == "image":
        assert torchfits.read(str(path)).tolist() == [[0.0, 1.0], [2.0, 3.0]]
    elif kind == "table":
        assert torchfits.table.read(str(path)).column("a").to_pylist() == [0, 1, 2]
    else:
        assert torchfits.read(str(path), hdu=1).shape == (4, 4)


@pytest.mark.parametrize("name", ["cat (3).fits", "data (1)/cat.fits"])
def test_a_table_writer_and_an_edit_take_such_a_path(tmp_path, name):
    path = tmp_path / name
    path.parent.mkdir(exist_ok=True)
    with torchfits.table.writer(str(path)) as out:
        out.write({"a": np.arange(3)})
    torchfits.update_header(str(path), {"OBJECT": "M31"}, hdu=1)
    assert torchfits.read_header(str(path), hdu=1)["OBJECT"] == "M31"
    assert os.listdir(path.parent) == [path.name]


def test_a_trailing_template_section_is_still_refused(tmp_path):
    with pytest.raises(ValueError, match="which writes do not support"):
        torchfits.write(str(tmp_path / "c.fits(t.fits)"), torch.ones(2))
