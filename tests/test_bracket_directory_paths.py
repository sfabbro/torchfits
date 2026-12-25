"""A '[' in a directory name is part of the path, not a CFITSIO filter.

CFITSIO's extended-filename parser reads the first '[' anywhere as the start of
a filter, so every write (and read-write open) under ``/data/[br]/`` failed.
Plain local paths that contain '[' without a trailing filter section are now
opened and created literally.
"""

from __future__ import annotations

import errno
import os

import numpy as np
import pytest
import torch

import torchfits


@pytest.fixture()
def bracket_dir(tmp_path):
    d = tmp_path / "[br]" / "x[1]y"
    d.mkdir(parents=True)
    return d


def test_image_write_read_roundtrip(bracket_dir):
    path = str(bracket_dir / "img.fits")
    data = torch.arange(12.0).reshape(3, 4)
    torchfits.write(path, data)
    assert os.listdir(bracket_dir) == ["img.fits"]
    assert torch.equal(torchfits.read(path), data)
    assert torchfits.read_header(path)["NAXIS1"] == 4
    with torchfits.open(path) as hdul:
        assert len(hdul) == 1
    torchfits.write(path, data * 2, overwrite=True)
    assert torch.equal(torchfits.read(path), data * 2)


def test_compressed_and_mef_edits(bracket_dir):
    path = str(bracket_dir / "mef.fits")
    torchfits.write(path, torch.ones(16, 16), compress="RICE")
    torchfits.insert_hdu(path, torch.zeros(2), 2, header={"EXTNAME": "NEW"})
    torchfits.write_checksums(path, hdu="NEW")
    assert torchfits.verify_checksums(path, hdu="NEW")["status"] == "ok"
    assert torch.equal(torchfits.read(path, hdu="NEW"), torch.zeros(2))


def test_table_write_append_read(bracket_dir):
    path = str(bracket_dir / "tab.fits")
    torchfits.table.write(path, {"A": [1, 2]})
    torchfits.table.append_rows(path, {"A": [3]})
    assert torchfits.table.read(path).column("A").to_pylist() == [1, 2, 3]


def test_relative_path_under_bracket_directory(bracket_dir, monkeypatch):
    monkeypatch.chdir(bracket_dir.parent.parent)
    rel = os.path.join("[br]", "x[1]y", "rel.fits")
    torchfits.write(rel, torch.ones(3))
    assert torch.equal(torchfits.read(rel), torch.ones(3))


def test_filter_on_file_in_plain_directory_still_works(tmp_path):
    path = str(tmp_path / "f.fits")
    torchfits.write(path, torch.arange(10.0))
    assert torchfits.read_header(path + "[0]")["NAXIS1"] == 10


@pytest.mark.parametrize("suffix", ["[compress]", "[compress R 100,100]", "(tpl.fits)"])
def test_write_rejects_extended_syntax_suffix(tmp_path, suffix):
    """``c.fits[compress]`` used to create a file literally named so."""
    path = str(tmp_path / "c.fits") + suffix
    with pytest.raises(ValueError, match="compress="):
        torchfits.write(path, torch.ones(4, 4))
    with pytest.raises(ValueError, match="compress="):
        torchfits.table.write(path, {"A": [1, 2]})
    assert os.listdir(tmp_path) == []


def test_write_in_bracket_and_paren_directory_still_works(tmp_path):
    d = tmp_path / "[run]" / "(v2)"
    d.mkdir(parents=True)
    path = str(d / "ok.fits")
    torchfits.write(path, torch.ones(2), compress=False)
    assert os.listdir(d) == ["ok.fits"]


def test_colon_slash_slash_inside_a_local_path_is_not_a_url(tmp_path):
    # A directory named "http:" makes ".../http://x.fits" a local path the
    # kernel resolves; it was handed to CFITSIO as a URL and failed with
    # "Name of urltype is too long".
    root = tmp_path / "http:"
    root.mkdir()
    data = torch.tensor([[0, 1], [2, 3]], dtype=torch.int16)
    torchfits.write(str(root / "x.fits"), data)
    aliased = str(tmp_path) + "/http://x.fits"
    assert os.path.realpath(aliased) == str(root / "x.fits")
    assert torchfits.read(aliased).tolist() == [[0, 1], [2, 3]]
    assert torchfits.read_header(aliased)["NAXIS1"] == 2
    torchfits.update_header(aliased, {"PROBE": 1})
    assert torchfits.read_header(str(root / "x.fits"))["PROBE"] == 1


def _planted(path, payload=b"ORIGINAL"):
    with open(path, "wb") as fh:
        fh.write(payload)
    return path


def test_clobber_of_a_literal_name_deletes_nothing_when_the_create_fails(tmp_path):
    # create_fits_file unlinked a literal '[' path before CFITSIO's create:
    # a name longer than 1024 bytes was deleted and the call returned 105.
    import torchfits._C as cpp

    deep = tmp_path / "[br]"
    while len(str(deep)) < 1100:
        deep = deep / ("d" * 200)
    try:
        deep.mkdir(parents=True)
    except OSError as exc:
        # macOS caps a path at PATH_MAX = 1024 bytes, so no such file can exist.
        if exc.errno != errno.ENAMETOOLONG:
            raise
        pytest.skip("the OS refuses paths longer than 1024 bytes")
    long_path = _planted(str(deep / "exists.fits"))
    with pytest.raises(RuntimeError):
        cpp.FITSFile("!" + long_path, 1)
    assert open(long_path, "rb").read() == b"ORIGINAL"
    assert os.listdir(deep) == ["exists.fits"]


@pytest.mark.parametrize("prefix", ["!", "! ", " !  "])
def test_clobber_prefix_of_a_literal_name_is_the_shared_prefix(bracket_dir, prefix):
    # create_fits_file refused "! name"; it now strips the prefix
    # clobber_prefix_length() defines, like every other native caller.
    import torchfits._C as cpp

    path = _planted(str(bracket_dir / "f.fits"))
    f = cpp.FITSFile(prefix + path, 1)
    f.write_image(np.ones((2, 2), np.float32))
    f.close()
    assert torchfits.read(path).tolist() == [[1.0, 1.0], [1.0, 1.0]]
    assert os.listdir(bracket_dir) == ["f.fits"]


def test_clobber_of_a_literal_name_replaces_the_file(bracket_dir):
    import torchfits._C as cpp

    path = _planted(str(bracket_dir / "f.fits"))
    cpp.write_fits_file("!" + path, [{"data": torch.ones(2, 2)}], True, False)
    assert torchfits.read(path).tolist() == [[1.0, 1.0], [1.0, 1.0]]
    assert os.listdir(bracket_dir) == ["f.fits"]


def test_a_slash_inside_a_filter_is_not_a_path_separator(tmp_path, monkeypatch):
    # The '/' of "[X/2 > 3]" was taken for the last path separator, so the
    # name had no filter section and the read raised FITSFileNotFoundError.
    monkeypatch.chdir(tmp_path)
    torchfits.table.write("t.fits", {"X": np.arange(10, dtype=np.int32)})
    for name in (
        "t.fits[1][X/2 > 3]",
        str(tmp_path / "t.fits[1][X/2 > 3]"),
        # A '/' before the sections still divides the path.
        "sub/../t.fits[1][X/2 > 3]",
    ):
        with pytest.raises(ValueError, match="where="):
            torchfits.table.read_torch(name)


@pytest.mark.parametrize(
    ("name", "base"),
    [
        ("t.fits[1][X/2 > 3]", "t.fits"),
        ("d/t.fits[1][X/2 > 3] ", "d/t.fits"),
        ("t.fits[a/b][c]", "t.fits"),
        ("t.fits[1][X[2]/2 > 3]", "t.fits"),
        # A '/' outside the trailing sections still divides the path.
        ("a/../b.fits[1]", "a/../b.fits"),
        ("x.fits[1]/../../etc/passwd", "x.fits[1]/../../etc/passwd"),
        ("/tmp/[da/ta]/f.fits[1]", "/tmp/[da/ta]/f.fits"),
        ("dir/[x/y]", "dir/[x/y]"),
        ("[x/y]", "[x/y]"),
    ],
)
def test_the_file_a_filtered_name_reads(name, base):
    from torchfits._io_engine.paths import cfitsio_base_path, has_cfitsio_filter

    assert cfitsio_base_path(name) == base
    assert has_cfitsio_filter(name) == (base != name)


def test_same_path_refusal_sees_the_file_under_a_slash_filter(tmp_path):
    # The CLI refuses to rewrite its input in place; a '/' in the filter
    # hid the input file from that check.
    from torchfits.cli.common import UsageError, reject_same_path

    src = str(tmp_path / "in.fits")
    torchfits.table.write(src, {"X": np.arange(4, dtype=np.int32)})
    with pytest.raises(UsageError, match="same-path"):
        reject_same_path(src + "[1][X/2 > 0]", src)
