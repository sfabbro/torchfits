"""overwrite=False must never clobber or delete a file that appears mid-write.

write() checked for an existing file once, then let CFITSIO create the target;
a failed write removed whatever was at the path (another writer's file), and
the compressed branch always clobbered ('!').
"""

import os

import numpy as np
import pytest
import torch

import torchfits
import torchfits._C as cpp
import torchfits.table as table
from torchfits.transforms.rgb import write_rgb_image

OTHER = b"OTHER PROCESS DATA"


def _racing(monkeypatch, target, fail=False):
    """Another process creates ``target`` after write()'s existence check,
    just before the native writer runs (which then fails if ``fail``)."""
    for attr in (
        "write_fits_file",
        "write_fits_file_compressed_images",
        "write_fits_table",
    ):
        original = getattr(cpp, attr)

        def racing(path, *args, _original=original, **kwargs):
            with open(target, "wb") as fh:
                fh.write(OTHER)
            if fail:
                raise RuntimeError("native writer failed")
            return _original(path, *args, **kwargs)

        monkeypatch.setattr(cpp, attr, racing)


@pytest.mark.parametrize(
    "data, kwargs",
    [
        (torch.zeros(4, 4), {}),
        (torch.zeros(4, 4), {"compress": True}),
        ({"a": torch.arange(3)}, {}),
    ],
)
def test_write_does_not_clobber_file_created_mid_write(
    tmp_path, monkeypatch, data, kwargs
):
    path = str(tmp_path / "race.fits")
    _racing(monkeypatch, path)
    with pytest.raises(FileExistsError):
        torchfits.write(path, data, overwrite=False, **kwargs)
    assert open(path, "rb").read() == OTHER
    assert [p.name for p in tmp_path.iterdir()] == ["race.fits"]


def test_failed_write_does_not_delete_file_created_mid_write(tmp_path, monkeypatch):
    path = str(tmp_path / "race.fits")
    _racing(monkeypatch, path, fail=True)
    with pytest.raises(RuntimeError):
        torchfits.write(path, torch.zeros(2, 2), overwrite=False)
    assert open(path, "rb").read() == OTHER


def test_table_write_does_not_clobber_file_created_mid_write(tmp_path, monkeypatch):
    path = str(tmp_path / "race.fits")
    _racing(monkeypatch, path)
    with pytest.raises(FileExistsError):
        table.write(path, {"a": torch.arange(3)}, schema={"a": {"format": "K"}})
    assert open(path, "rb").read() == OTHER


def test_new_file_written_and_failed_write_leaves_nothing(tmp_path):
    path = str(tmp_path / "new.fits")
    torchfits.write(path, torch.ones(2, 2))
    assert torchfits.read(path).tolist() == [[1.0, 1.0], [1.0, 1.0]]
    bad = str(tmp_path / "bad.fits")
    with pytest.raises(ValueError, match="a table column holds"):
        torchfits.write(bad, {"bad": object()})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["new.fits"]


@pytest.mark.parametrize("prefix", ["!", " !"])
def test_clobber_prefix_is_rejected(tmp_path, monkeypatch, prefix):
    # CFITSIO's '!' prefix deletes the target, bypassing overwrite=False.
    monkeypatch.chdir(tmp_path)
    torchfits.write("x.fits", torch.ones(2, 2))
    with pytest.raises(ValueError, match="clobber"):
        torchfits.write(prefix + "x.fits", torch.zeros(2, 2), overwrite=False)
    with pytest.raises(ValueError, match="clobber"):
        table.write(prefix + "x.fits", {"a": torch.arange(3)})
    assert torchfits.read("x.fits").tolist() == [[1.0, 1.0], [1.0, 1.0]]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x.fits"]


def _compressing_writer(path):
    with table.writer(path, compress="RICE_1") as w:
        w.write({"a": np.arange(3, dtype=np.int32)})


@pytest.mark.parametrize(
    "write",
    [
        lambda p: table.write_parquet(p, {"a": [1, 2]}),
        lambda p: table.write_csv(p, {"a": [1, 2]}),
        lambda p: table.write_ipc(p, {"a": [1, 2]}),
        lambda p: table.write_votable(p, {"a": [1, 2]}),
        lambda p: write_rgb_image(p, torch.zeros(2, 2, 3)),
        _compressing_writer,
    ],
)
def test_every_output_writer_refuses_the_clobber_prefix(tmp_path, monkeypatch, write):
    # Only guard_write_path's callers and the CLI's staged outputs refused a
    # leading '!': the exports, the PNG writer and a compressing table writer
    # published a file named "!out". atomic_write_target, which they all
    # publish through, refuses it.
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="starts with '!'"):
        write("!out")
    assert os.listdir(tmp_path) == []


@pytest.mark.parametrize(
    "name, error, match",
    [
        ("!x.fits", ValueError, "starts with '!'"),
        (" ! x.fits", ValueError, "starts with '!'"),
        ("c.fits[compress]", ValueError, "which writes do not support"),
        ("c.fits(template.fits)", ValueError, "which writes do not support"),
        ("http://127.0.0.1/c.fits", OSError, "internal or private"),
        ("http://169.254.169.254/c.fits", OSError, "internal or private"),
        ("zz://host/c.fits", ValueError, "unsupported URL scheme"),
    ],
)
def test_a_compressing_table_writer_guards_its_path_at_construction(
    tmp_path, monkeypatch, name, error, match
):
    # table.writer(compress=...) skipped guard_write_path: it wrote the whole
    # stream to a temp file and published "c.fits[compress]", "c.fits(...)"
    # and a loopback or metadata-service URL as local files (a '!' was
    # refused only at close()), where table.write(compress=...) and every
    # other writer refuse these before writing anything.
    monkeypatch.chdir(tmp_path)
    for host in ("127.0.0.1", "169.254.169.254"):
        os.makedirs(os.path.join("http:", host))
    before = sorted(os.walk(tmp_path))
    with pytest.raises(error, match=match):
        table.writer(name, compress="RICE_1")
    assert sorted(os.walk(tmp_path)) == before


def test_a_compressing_table_writer_refuses_a_directory_at_construction(tmp_path):
    # With overwrite=True a directory was refused only by close(), after the
    # whole stream had been written to a temp file.
    target = tmp_path / "out.fits"
    target.mkdir()
    with pytest.raises(IsADirectoryError):
        table.writer(str(target), compress="RICE_1", overwrite=True)
    assert [p.name for p in tmp_path.iterdir()] == ["out.fits"]


def test_a_header_edit_through_a_copy_keeps_a_literal_bang_name(tmp_path, monkeypatch):
    # An edit opens "!x.fits" as a file of that name. When the new cards do
    # not fit the header padding the edit is published through a copy, which
    # must not take a writer's refusal of a leading '!'.
    import shutil

    from torchfits._io_engine._header_space import header_free_cards

    monkeypatch.chdir(tmp_path)
    cards: dict = {}
    while True:
        torchfits.write("full.fits", torch.ones(2), header=cards, overwrite=True)
        if header_free_cards("full.fits", 0) < 2:  # no room for the checksums
            break
        cards[f"K{len(cards):03d}"] = 1
    shutil.copyfile("full.fits", "!x.fits")
    torchfits.write_checksums("!x.fits")
    assert "CHECKSUM" in torchfits.read_header("!x.fits")
    assert sorted(os.listdir(tmp_path)) == ["!x.fits", "full.fits"]


def _hdus(n):
    return [{"data": torch.ones(2, 2)}, {"data": torch.zeros(3)}][:n]


@pytest.mark.parametrize(
    "call",
    [
        lambda p: cpp.write_fits_file(p, _hdus(1), False, False),
        lambda p: cpp.write_fits_file_compressed_images(p, _hdus(1), False, "RICE_1"),
        lambda p: cpp.write_fits_table(p, {"A": torch.arange(3)}, {}, False),
    ],
)
def test_bang_prefix_without_overwrite_keeps_the_file(tmp_path, call):
    # A leading '!' reached CFITSIO, which replaced the file: MARK=old became
    # MARK=new (or vanished) although overwrite was False.
    path = str(tmp_path / "f.fits")
    torchfits.write(path, torch.ones(2), header={"MARK": "old"})
    with pytest.raises(ValueError, match="starts with '!'"):
        call("!" + path)
    assert torchfits.read_header(path)["MARK"] == "old"


@pytest.mark.parametrize("prefix", ["!", " ", " ! "])
def test_clobber_prefix_invalidates_the_written_file(tmp_path, prefix):
    # The shared metadata of f.fits was keyed under "!f.fits" / " f.fits",
    # so a write through that spelling left read_num_hdus at the old count
    # (2 after the file had 1, 1 after it had 2).
    path = str(tmp_path / "f.fits")
    cpp.write_fits_file(path, _hdus(2), False, False)
    assert cpp.read_num_hdus(path) == 2
    cpp.write_fits_file(prefix + path, _hdus(1), True, False)
    assert cpp.read_num_hdus(path) == 1
    cpp.write_fits_file(prefix + path, _hdus(2), True, False)
    assert cpp.read_num_hdus(path) == 2
