"""Every spelling of a path shares one native metadata cache entry.

The shared per-path metadata cache (``SharedReadMeta``) was keyed by the raw
string the caller passed, while writers invalidate by whichever spelling *they*
were given. Reading ``./x.fits`` and then appending through ``/abs/x.fits``
left the ``./x.fits`` entry alive, so ``read_nrows('./x.fits')`` kept reporting
the old row count until the one-second validation window ran out. Entries are
now keyed by the canonical (realpath) base file plus any extended-syntax
suffix, and an invalidation drops every entry that reads the same file.

The validation window is left at its default (1 s) on purpose: these tests
must pass without the stat re-check, so they cover the invalidation path only.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

import torchfits


def _write_table(path: str, nrows: int) -> None:
    torchfits.write(path, {"a": np.arange(nrows, dtype=np.int32)}, overwrite=True)


def _append_one(path: str) -> None:
    torchfits.table.append_rows(path, {"a": np.array([99], dtype=np.int32)})


@pytest.fixture()
def in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_relative_reader_sees_append_through_absolute_path(in_tmp) -> None:
    _write_table("x.fits", 3)
    assert torchfits.read_nrows("./x.fits") == 3
    _append_one(os.path.abspath("x.fits"))
    assert torchfits.read_nrows("./x.fits") == 4
    assert torchfits.read_nrows(os.path.abspath("x.fits")) == 4


def test_absolute_reader_sees_append_through_relative_path(in_tmp) -> None:
    _write_table("x.fits", 3)
    absolute = os.path.abspath("x.fits")
    assert torchfits.read_nrows(absolute) == 3
    _append_one("./x.fits")
    assert torchfits.read_nrows(absolute) == 4
    assert torchfits.read_nrows("x.fits") == 4


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symlinks")
def test_symlink_alias_shares_invalidation(in_tmp) -> None:
    _write_table("real.fits", 3)
    try:
        os.symlink("real.fits", "link.fits")
    except OSError:
        pytest.skip("symlinks not permitted here")
    assert torchfits.read_nrows("link.fits") == 3
    assert torchfits.read_nrows("real.fits") == 3

    _append_one("real.fits")
    assert torchfits.read_nrows("link.fits") == 4

    _append_one("link.fits")
    assert torchfits.read_nrows("real.fits") == 5
    assert torchfits.read_nrows("link.fits") == 5


def test_extended_syntax_entry_invalidated_by_base_path(in_tmp) -> None:
    _write_table("x.fits", 3)
    extended = "x.fits[1]"
    # Extended syntax positions on HDU 1, so the HDU argument is relative (0).
    assert torchfits.read_nrows(extended, 0) == 3
    assert torchfits.read_nrows(os.path.abspath(extended), 0) == 3

    _append_one(os.path.abspath("x.fits"))
    assert torchfits.read_nrows(extended, 0) == 4
    assert torchfits.read_nrows("./" + extended, 0) == 4


def test_relative_name_follows_chdir(tmp_path, monkeypatch) -> None:
    # The name -> file resolution is remembered, but a relative name is
    # remembered together with the directory it was resolved in: after a chdir
    # the same spelling must reach the other directory's file at once.
    for name, nrows in (("a", 3), ("b", 5)):
        (tmp_path / name).mkdir()
        _write_table(str(tmp_path / name / "x.fits"), nrows)
    monkeypatch.chdir(tmp_path / "a")
    assert torchfits.read_nrows("x.fits") == 3
    monkeypatch.chdir(tmp_path / "b")
    assert torchfits.read_nrows("x.fits") == 5
    monkeypatch.chdir(tmp_path / "a")
    assert torchfits.read_nrows("./x.fits") == 3


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symlinks")
def test_a_link_to_another_file_is_seen_at_once(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    torchfits.write("a.fits", {"a": np.arange(3, dtype=np.int32)})
    torchfits.write("b.fits", {"a": np.arange(5, dtype=np.int32)})
    try:
        os.symlink("a.fits", "link.fits")
    except OSError:
        pytest.skip("symlinks not permitted here")
    assert torchfits.read_nrows("link.fits") == 3

    # Nobody tells torchfits about it.
    os.symlink("b.fits", "link.tmp")
    os.replace("link.tmp", "link.fits")
    assert torchfits.read_nrows("link.fits") == 5
    assert torchfits.read_nrows("a.fits") == 3

    torchfits.table.append_rows("b.fits", {"a": np.array([9], dtype=np.int32)})
    assert torchfits.read_nrows("link.fits") == 6
    assert torchfits.read_nrows("a.fits") == 3
