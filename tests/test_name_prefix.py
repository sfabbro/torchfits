"""Names are classified by the prefix CFITSIO itself reads (cfileio.c).

``ffinit`` (create) and ``ffopen`` (open) skip leading spaces -- ``' '`` only,
a tab is part of the name -- and a create then reads at most one ``!`` and the
spaces after it. torchfits skipped any whitespace and every ``!``, so a tab or
a second ``!`` before ``scheme://`` made a local name a URL, and the native
writers replaced a file other than the one CFITSIO names.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

import torchfits


def _plant(tmp_path, name, n):
    """A FITS file of ``n`` ones at the literal relative path ``name``
    (gzipped when ``name`` ends in ``.gz``)."""
    src = tmp_path / ("src.fits.gz" if name.endswith(".gz") else "src.fits")
    torchfits.write(str(src), torch.ones(n), overwrite=True)
    parent = os.path.dirname(name)
    if parent:
        os.makedirs(parent, exist_ok=True)
    shutil.copyfile(src, name)


@pytest.mark.parametrize(
    "name",
    ["\thttp://127.0.0.1/x.fits", "!!http://127.0.0.1/x.fits", "! !zz://host/a.fits"],
)
def test_a_name_without_a_leading_scheme_reads_the_local_file(
    tmp_path, monkeypatch, name
):
    # CFITSIO opens these literally (no scheme starts the name after its
    # prefix): they were refused as loopback http:// or unknown zz:// URLs.
    monkeypatch.chdir(tmp_path)
    _plant(tmp_path, name, 3)
    assert torchfits.read(name).tolist() == [1.0, 1.0, 1.0]


@pytest.mark.parametrize("name", ["\t!x.fits", "\thttp://127.0.0.1/x.fits"])
def test_header_edit_of_a_name_cfitsio_opens_literally(tmp_path, monkeypatch, name):
    # A tab before '!' or a scheme is part of the name: update_header refused
    # these as a clobber prefix and as a non-local URL.
    monkeypatch.chdir(tmp_path)
    _plant(tmp_path, name, 2)
    torchfits.update_header(name, {"PROBE": 7})
    assert torchfits.read_header(name)["PROBE"] == 7


def test_an_edit_of_a_bang_file_reaches_its_readers(tmp_path, monkeypatch):
    # "!x.fits.gz" opens a file of that name (only a create reads the '!'),
    # but its native metadata was keyed and validated as x.fits.gz, so after
    # an edit of "!x.fits.gz" read_num_hdus kept the old count for good. (A
    # gzip file has no descriptor whose version would have caught it.)
    monkeypatch.chdir(tmp_path)
    _plant(tmp_path, "x.fits.gz", 2)
    _plant(tmp_path, "!x.fits.gz", 3)
    assert torchfits.read_num_hdus("!x.fits.gz") == 1
    torchfits.insert_hdu("!x.fits.gz", torch.zeros(4), 1)
    assert torchfits.read_num_hdus("!x.fits.gz") == 2
    assert torchfits.read_num_hdus("x.fits.gz") == 1


def test_a_write_reaches_readers_of_a_space_prefixed_spelling(tmp_path, monkeypatch):
    # " f.fits" opens f.fits, but its native metadata was registered under a
    # key no invalidation of f.fits matched, so read_num_hdus(" f.fits") kept
    # the old count until the one-second validation window ran out.
    monkeypatch.chdir(tmp_path)
    _plant(tmp_path, "f.fits", 2)
    assert torchfits.read_num_hdus(" f.fits") == 1
    torchfits.insert_hdu("f.fits", torch.zeros(4), 1)
    assert torchfits.read_num_hdus(" f.fits") == 2


_REVALIDATE_SCRIPT = """
import os, shutil, sys, torch, torchfits
os.chdir(sys.argv[1])
torchfits.write("x.fits.gz", torch.ones(2))
torchfits.write("one.fits.gz", torch.ones(3))
shutil.copyfile("one.fits.gz", "!x.fits.gz")
torchfits.write("two.fits.gz", torch.ones(5))
torchfits.insert_hdu("two.fits.gz", torch.zeros(7), 1)
assert torchfits.read_num_hdus("!x.fits.gz") == 1
os.replace("two.fits.gz", "!x.fits.gz")
print(torchfits.read_num_hdus("!x.fits.gz"))
"""


def test_a_bang_name_is_revalidated_against_the_file_it_reads(tmp_path):
    # Replaced behind torchfits' back, "!x.fits.gz" is re-validated by a stat
    # -- of x.fits.gz, so it kept its old HDU count for good.
    env = dict(os.environ, TORCHFITS_SHARED_META_VALIDATE_INTERVAL_MS="0")
    proc = subprocess.run(
        [sys.executable, "-c", _REVALIDATE_SCRIPT, str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "2"


_INVALIDATE_BANG_SCRIPT = """
import os, shutil, sys, torch, torchfits
from torchfits._io_engine import caches as cpp
os.chdir(sys.argv[1])
torchfits.write("one.fits.gz", torch.ones(3))
shutil.copyfile("one.fits.gz", "!")
torchfits.write("two.fits.gz", torch.ones(5))
torchfits.insert_hdu("two.fits.gz", torch.zeros(7), 1)
assert torchfits.read_num_hdus("!") == 1
os.replace("two.fits.gz", "!")
cpp.invalidate_path_caches("!")
print(torchfits.read_num_hdus("!"))
"""


def test_an_invalidation_of_a_file_named_bang_drops_its_metadata(tmp_path):
    # "!" opens the file "!" and creates nothing: the invalidation gave up on
    # the empty name a create would read and kept the opened file's entry.
    env = dict(os.environ, TORCHFITS_SHARED_META_VALIDATE_INTERVAL_MS="3600000")
    proc = subprocess.run(
        [sys.executable, "-c", _INVALIDATE_BANG_SCRIPT, str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "2"


def test_a_header_read_through_a_space_prefixed_name_sees_a_rewrite(
    tmp_path, monkeypatch
):
    # " f.fits" reads f.fits, but the header cache stat'ed the literal
    # " f.fits": an entry for a name that can never be stat'ed is kept, so the
    # old header was served for good after f.fits was rewritten.
    monkeypatch.chdir(tmp_path)
    torchfits.write("f.fits", torch.ones(2), header={"OBJECT": "old"})
    assert torchfits.read_header(" f.fits")["OBJECT"] == "old"
    torchfits.write("f.fits", torch.ones(2), header={"OBJECT": "new"}, overwrite=True)
    assert torchfits.read_header(" f.fits")["OBJECT"] == "new"


def test_a_scheme_inside_a_local_path_has_a_cache_identity(tmp_path, monkeypatch):
    # Only a leading scheme is a URL; any "://" left "d/http://x.fits" (the
    # file d/http:/x.fits) without a stat identity, so its reads were never
    # served from the cache.
    from torchfits._io_engine import caches

    monkeypatch.chdir(tmp_path)
    os.makedirs("d/http:")
    torchfits.write("d/http:/x.fits", torch.ones(2))
    version = caches.path_version("d/http:/x.fits")
    assert version is not None
    assert caches.path_version("d/http://x.fits") == version


def test_raw_table_reads_use_the_file_cfitsio_opens(tmp_path, monkeypatch):
    # " t.fits" opens t.fits, but the table reader's own descriptor (pread,
    # mmap, the mmap row update) opened the literal " t.fits": with both on
    # disk, every read returned the other file's rows under t.fits's header,
    # an open() handle could report the file as replaced, and
    # update_rows(mmap=True) wrote into " t.fits".
    import numpy as np

    from torchfits import table

    monkeypatch.chdir(tmp_path)
    table.write("t.fits", {"a": np.arange(4, dtype=np.int32)})
    table.write("other.fits", {"a": np.arange(4, dtype=np.int32) + 100})
    os.rename("other.fits", " t.fits")
    assert table.read(" t.fits").column("a").to_pylist() == [0, 1, 2, 3]
    assert table.read(" t.fits", mmap=True).column("a").to_pylist() == [0, 1, 2, 3]
    assert torchfits.read(" t.fits", hdu=1)["a"].tolist() == [0, 1, 2, 3]
    with torchfits.open(" t.fits") as hdul:
        assert hdul[1].to_arrow().column("a").to_pylist() == [0, 1, 2, 3]
    rows = {"a": np.array([7, 8], dtype=np.int32)}
    table.update_rows(" t.fits", rows, (0, 2), mmap=True)
    assert table.read("t.fits").column("a").to_pylist() == [7, 8, 2, 3]
    assert table.read("./ t.fits").column("a").to_pylist() == [100, 101, 102, 103]


def test_a_tab_after_a_filter_section_is_part_of_the_name(tmp_path, monkeypatch):
    # CFITSIO ignores only spaces after a trailing "[...]" section and cannot
    # parse "a.fits[0]\t". torchfits ignored any whitespace there, so it sent
    # that name to CFITSIO's filter parser instead of opening it literally,
    # as it opens every name whose '[' does not end it.
    from torchfits._io_engine.paths import cfitsio_base_path, has_cfitsio_filter

    monkeypatch.chdir(tmp_path)
    _plant(tmp_path, "a.fits", 2)
    _plant(tmp_path, "a.fits[0]\t", 3)
    assert torchfits.read("a.fits[0]\t").shape == (3,)
    assert torchfits.read("a.fits[0] ").shape == (2,)
    assert cfitsio_base_path("a.fits[0]\t") == "a.fits[0]\t"
    assert not has_cfitsio_filter("a.fits[0]\t")
    assert cfitsio_base_path("a.fits[0] ") == "a.fits"
    assert has_cfitsio_filter("a.fits[0] ")


def test_reads_and_writes_of_a_spaced_name_use_the_file_cfitsio_names(
    tmp_path, monkeypatch
):
    # " x.fits" opens and creates x.fits. The Python-side existence checks
    # looked for " x.fits" (open() said "not found" for a file every read
    # opens) and the writers published at " x.fits": overwrite=False created
    # a second file next to the one it was told not to replace.
    from torchfits._io_engine.batch import get_batch_info

    monkeypatch.chdir(tmp_path)
    torchfits.write("x.fits", torch.ones(2))
    torchfits.table.write("t.fits", {"a": np.arange(3, dtype=np.int32)})
    with torchfits.open(" x.fits") as hdul:
        assert len(hdul) == 1
    assert get_batch_info([" x.fits"])["existing_files"] == 1
    chunks = list(torchfits.table.scan_torch(" t.fits"))
    assert [int(v) for c in chunks for v in c["a"]] == [0, 1, 2]
    writes = [
        lambda: torchfits.write(" x.fits", torch.zeros(3)),
        lambda: torchfits.table.write(" x.fits", {"a": np.arange(2)}),
        lambda: torchfits.table.writer(" x.fits").close(),
        lambda: torchfits.table.writer(" x.fits", compress=True).close(),
        lambda: torchfits.image.writer(" x.fits", (2,), torch.float32).close(),
    ]
    for write in writes:
        with pytest.raises(FileExistsError):
            write()
    assert sorted(os.listdir(tmp_path)) == ["t.fits", "x.fits"]
    torchfits.write(" y.fits", torch.zeros(3))
    assert sorted(os.listdir(tmp_path)) == ["t.fits", "x.fits", "y.fits"]


def _fits_pair(edited, other):
    """Two files of one layout (a 4-pixel image, then a 4-row table) with
    different values, so an edit shows which one it changed."""
    for name, offset in ((edited, 0), (other, 100)):
        if name is None:
            continue
        torchfits.write("src.fits", torch.ones(4) + offset, overwrite=True)
        rows = {"a": np.arange(4, dtype=np.int32) + offset}
        torchfits.insert_hdu("src.fits", rows, index=1)
        os.replace("src.fits", name)


def _append_table(path):
    with torchfits.table.writer(path, append=True) as writer:
        writer.write({"b": np.arange(2, dtype=np.int32)})


_EDITS = {
    "update_header": lambda p: torchfits.update_header(p, {"KEY1": 1}),
    "write_checksums": lambda p: torchfits.write_checksums(p, 1),
    "insert_hdu": lambda p: torchfits.insert_hdu(p, torch.ones(2), index=1),
    "replace_hdu": lambda p: torchfits.replace_hdu(p, 1, torch.ones(3)),
    "delete_hdu": lambda p: torchfits.delete_hdu(p, 1),
    "write_subset": lambda p: torchfits.write_subset(p, torch.zeros(2), (0,)),
    "write_subset_atomic": lambda p: torchfits.write_subset(
        p, torch.zeros(2), (0,), atomic=True
    ),
    "append_rows": lambda p: torchfits.table.append_rows(
        p, {"a": np.array([9], dtype=np.int32)}
    ),
    "update_rows_mmap": lambda p: torchfits.table.update_rows(
        p, {"a": np.array([7], dtype=np.int32)}, (0, 1), mmap=True
    ),
    "rename_columns": lambda p: torchfits.table.rename_columns(p, {"a": "b"}),
    "table_writer_append": _append_table,
}


def _check_edit(tmp_path, edit, name, edited, other):
    before = {n: (tmp_path / n).read_bytes() for n in (edited, other) if n}
    edit(name)
    assert (tmp_path / edited).read_bytes() != before[edited]
    if other is not None:
        assert (tmp_path / other).read_bytes() == before[other]
    assert sorted(os.listdir(tmp_path)) == sorted(n for n in (edited, other) if n)


@pytest.mark.parametrize("with_literal", [True, False])
@pytest.mark.parametrize("edit", list(_EDITS.values()), ids=list(_EDITS))
def test_an_edit_of_a_spaced_name_changes_the_file_cfitsio_opens(
    tmp_path, monkeypatch, edit, with_literal
):
    # " x.fits" opens x.fits. The edits read x.fits through CFITSIO but
    # checked, copied or replaced " x.fits" in Python: with both on disk
    # they spliced one file's bytes under the other's headers, and with only
    # x.fits they said "not found".
    monkeypatch.chdir(tmp_path)
    other = " x.fits" if with_literal else None
    _fits_pair("x.fits", other)
    _check_edit(tmp_path, edit, " x.fits", "x.fits", other)


@pytest.mark.parametrize("edit", list(_EDITS.values()), ids=list(_EDITS))
def test_an_edit_opens_a_bang_name_as_a_file_of_that_name(tmp_path, monkeypatch, edit):
    # CFITSIO reads a leading '!' only when it creates a file: "!x.fits"
    # opened for an edit is a file of that name. update_header, write_subset
    # and a table append refused it while the other edits took it literally.
    monkeypatch.chdir(tmp_path)
    _fits_pair("!x.fits", "x.fits")
    _check_edit(tmp_path, edit, "!x.fits", "!x.fits", "x.fits")


@pytest.mark.parametrize("name", ["x.fits ", "x.fits+1", "file:x.fits"])
@pytest.mark.parametrize("edit", list(_EDITS.values()), ids=list(_EDITS))
def test_an_edit_changes_the_file_a_read_of_its_name_opens(
    tmp_path, monkeypatch, edit, name
):
    # A read opens these literally (fits_open_diskfile), as a create names
    # them. The native edits opened them through fits_open_file's extended
    # syntax instead -- trailing blanks dropped, "+1" as HDU 1, "file:" as
    # the file driver -- and so changed x.fits.
    monkeypatch.chdir(tmp_path)
    _fits_pair(name, "x.fits")
    assert torchfits.read(name).tolist() == [1.0] * 4
    _check_edit(tmp_path, edit, name, name, "x.fits")


def test_an_append_that_creates_its_file_still_refuses_a_bang(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="starts with '!'"):
        _append_table("!new.fits")
    assert os.listdir(tmp_path) == []


def test_an_object_store_url_may_follow_the_open_prefix():
    # is_object_store_url took " s3://b/k.fits" for a local name, unlike
    # has_url_scheme.
    from torchfits._sources.objstore import is_object_store_url

    assert is_object_store_url(" s3://bucket/k.fits")
    assert not is_object_store_url("\ts3://bucket/k.fits")


@pytest.mark.parametrize(
    "name", ["-", "-\t", "stdin", "stdin.fits", "stdout", "mem:x.fits", "-55d33m.fits"]
)
def test_names_of_cfitsio_drivers_are_files(tmp_path, monkeypatch, name):
    # CFITSIO reads "-[1]" and "stdin.fits[1]" from standard input (a call that
    # never returned at a terminal) and "mem:x.fits[1]" from its memory driver.
    monkeypatch.chdir(tmp_path)
    torchfits.write(name, torch.arange(12.0).reshape(3, 4))
    torchfits.insert_hdu(name, torch.arange(6.0).reshape(2, 3), 1)
    assert os.listdir(tmp_path) == [name]
    assert torchfits.read(name).shape == (3, 4)
    assert torchfits.read_tensor(name + "[1][1:2,2:2]").tolist() == [[3.0, 4.0]]
    torchfits.update_header(name, {"KEY2": 2})
    assert torchfits.read_header(name)["KEY2"] == 2


def test_a_remote_url_after_the_open_prefix_is_read_as_that_url(tmp_path, monkeypatch):
    # The read routes classified the name before CFITSIO's open prefix, so
    # " vos:a/v.fits" and " s3://b/k.fits" reached CFITSIO, which found no
    # local file or driver, and " http://..." was downloaded whole by
    # CFITSIO's driver instead of read in ranges; stage() and datasets read
    # these as the URLs.
    import types

    import _range_http_server as range_server

    from torchfits import http_util
    from torchfits._io_engine import range_fetch
    from torchfits._sources.base import OfflineError

    image = torch.arange(12, dtype=torch.int32).reshape(3, 4)
    www = tmp_path / "www"
    www.mkdir()
    torchfits.write(str(www / "v.fits"), image, overwrite=True)
    monkeypatch.setenv("TORCHFITS_REMOTE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TORCHFITS_LOCAL_CACHE", "off")
    monkeypatch.setenv("TORCHFITS_RANGE_CACHE", str(tmp_path / "ranges"))
    monkeypatch.delenv("TORCHFITS_HTTP_PARTIAL", raising=False)
    monkeypatch.chdir(tmp_path)

    class Client:
        def copy(self, uri, dest):
            shutil.copyfile(www / "v.fits", dest)

    fake_vos = types.ModuleType("vos")
    fake_vos.Client = Client  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vos", fake_vos)
    assert torch.equal(torchfits.read(" vos:alice/v.fits"), image)
    assert torchfits.read_header(" vos:alice/v.fits")["NAXIS1"] == 4
    cut = torchfits.read_subset(" vos:alice/v.fits", 0, 0, 0, 2, 2)
    assert torch.equal(cut, image[:2, :2])

    monkeypatch.setattr(http_util, "_resolve_public_addrs", lambda url: ("127.0.0.1",))
    proc, port, log = range_server.start(www, tmp_path)
    try:
        url = f" http://127.0.0.1:{port}/v.fits"
        assert torch.equal(torchfits.read(url), image)
        assert torchfits.read_header(url)["NAXIS2"] == 3
        hits = range_server.settled_log(log)
        assert hits and {status for _p, status, *_ in hits} == {206}
    finally:
        proc.kill()
        proc.wait()
        range_fetch.close_connection_pools()

    monkeypatch.setenv("TORCHFITS_OFFLINE", "1")
    for read in (torchfits.read, torchfits.read_header, torchfits.read_shape):
        with pytest.raises(OfflineError, match="s3://bucket/k.fits"):
            read(" s3://bucket/k.fits")


def _hdu_list(path):
    torchfits.HDUList([torchfits.TensorHDU(data=torch.zeros(2, 2))]).write(
        path, overwrite=True
    )


_TABLE = {"A": np.zeros(2, dtype=np.int32)}
_CREATES = {
    "write": lambda p: torchfits.write(p, torch.zeros(2, 2), overwrite=True),
    "compressed": lambda p: torchfits.write(
        p, torch.zeros(32, 32), compress=True, overwrite=True
    ),
    "table.write": lambda p: torchfits.table.write(p, _TABLE, overwrite=True),
    "table.writer": lambda p: torchfits.table.writer(p, overwrite=True).close(),
    "HDUList.write": _hdu_list,
}
_EDITS = {
    "insert_hdu": lambda p: torchfits.insert_hdu(p, torch.zeros(2, 2), index=1),
    "replace_hdu": lambda p: torchfits.replace_hdu(p, 1, torch.zeros(2, 2)),
    "delete_hdu": lambda p: torchfits.delete_hdu(p, 1),
    "update_header": lambda p: torchfits.update_header(p, {"A": 1}),
    "append_rows": lambda p: torchfits.table.append_rows(p, _TABLE, hdu=1),
    "rename_columns": lambda p: torchfits.table.rename_columns(p, {"A": "B"}, hdu=1),
}


@pytest.mark.parametrize("name", ["| gzip", " |id", "x.fits |", "!| id"])
@pytest.mark.parametrize("change", [*_CREATES, *_EDITS])
def test_no_file_gets_the_name_of_a_program(tmp_path, monkeypatch, change, name):
    # CFITSIO runs a program for such a name. No reader opens it, so neither a write
    # nor an edit may leave a file there, or change one that has the name.
    monkeypatch.chdir(tmp_path)
    if change in _CREATES:
        refused = "Security Error|starts with '!'"
        with pytest.raises((RuntimeError, ValueError), match=refused):
            _CREATES[change](name)
        assert os.listdir() == []
        return
    torchfits.table.write("x.fits", _TABLE)
    for planted in {name, name.lstrip(" ")}:
        shutil.copyfile("x.fits", planted)
    before = {file: (tmp_path / file).read_bytes() for file in os.listdir()}
    with pytest.raises((RuntimeError, OSError), match="Security Error"):
        _EDITS[change](name)
    assert {file: (tmp_path / file).read_bytes() for file in os.listdir()} == before
