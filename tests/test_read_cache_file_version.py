"""Cached read metadata and cached reads belong to the file version they came from.

Two defects let a read pair one file's metadata with another file's bytes:

* the native image readers trusted the shared per-path image metadata
  (BITPIX/NAXIS, compression, BSCALE/BZERO) for whatever file their handle
  opened, as long as the metadata generation had not rotated. A same-size
  in-place rewrite inside the 1 s validation window, or a replace a writer has
  published but not yet invalidated, returned the old shape and dtype filled
  with the new file's bytes. What is kept about a file (the EXTNAME index, an
  open image) is now used and published only for exactly the version that it
  describes;
* the Python data cache stored a result read through a stale EXTNAME index
  under the rewritten file's stat signature and served it for good. Cached
  reads are now keyed on the version of the file the read handle opened, and
  the EXTNAME is resolved on that same handle.

Each scenario runs in a subprocess with a long validation window, so "inside
the window" does not depend on how fast the machine is.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

_ENV = dict(os.environ, TORCHFITS_SHARED_META_VALIDATE_INTERVAL_MS="600000")


def _run(body: str, *args: str) -> str:
    script = _PRELUDE + textwrap.dedent(body)
    proc = subprocess.run(
        [sys.executable, "-c", script, *args],
        capture_output=True,
        text=True,
        timeout=120,
        env=_ENV,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout


_PRELUDE = """
import os, sys, time
import torch, torchfits

def blob(path, hdus):
    torchfits.write(path, hdus, overwrite=True)
    with open(path, "rb") as fh:
        return fh.read()

def rewrite_in_place(path, data):
    # Let the timestamp tick: the version is (dev, ino, size, mtime, ctime).
    time.sleep(0.05)
    with open(path, "r+b") as fh:
        fh.write(data)
"""


@pytest.mark.parametrize("use_cache", [False, None])
@pytest.mark.parametrize("mmap", [True, False])
def test_same_size_inplace_rewrite_inside_window_is_read_as_new_file(
    tmp_path, use_cache, mmap
) -> None:
    script = """
    p, scratch, use_cache, mmap = sys.argv[1], sys.argv[2], eval(sys.argv[3]), eval(sys.argv[4])
    old = blob(scratch, torch.full((10, 10), 1, dtype=torch.int16))
    new = blob(scratch, torch.full((5, 20), 2.5, dtype=torch.float32))
    assert len(old) == len(new)
    with open(p, "wb") as fh:
        fh.write(old)
    for _ in range(3):
        torchfits.read(p, use_cache=use_cache, mmap=mmap)
    rewrite_in_place(p, new)
    for _ in range(2):
        got = torchfits.read(p, use_cache=use_cache, mmap=mmap)
        assert got.dtype == torch.float32 and tuple(got.shape) == (5, 20), (
            got.dtype, tuple(got.shape), got.flatten()[:3].tolist())
        assert torch.equal(got, torch.full((5, 20), 2.5)), got.flatten()[:3].tolist()
    # The native entry point directly.
    got = torchfits._C.read_full(p, 0)
    assert got.dtype == torch.float32 and tuple(got.shape) == (5, 20), (
        got.dtype, tuple(got.shape))
    print("OK")
    """
    out = _run(
        script,
        str(tmp_path / "f.fits"),
        str(tmp_path / "scratch.fits"),
        repr(use_cache),
        repr(mmap),
    )
    assert "OK" in out


def test_header_rewritten_with_size_and_mtime_kept_is_read_again(
    tmp_path, next_timestamp_tick
) -> None:
    """read_header kept returning OBJECT 'AAA' after the card was rewritten
    in place to 'BBB' with the size, mtime and inode unchanged (only the
    ctime moved)."""
    import torch

    import torchfits

    path = tmp_path / "stale-header.fits"
    torchfits.write(path, torch.ones(2, 2), header={"OBJECT": "AAA"}, overwrite=True)
    assert torchfits.read_header(str(path), 0)["OBJECT"] == "AAA"
    st = path.stat()
    next_timestamp_tick(path)
    raw = bytearray(path.read_bytes())
    at = raw.find(b"OBJECT")
    raw[at : at + 80] = raw[at : at + 80].replace(b"AAA", b"BBB")
    with open(path, "r+b") as handle:
        handle.write(raw)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    now = path.stat()
    assert (now.st_size, now.st_mtime_ns, now.st_ino) == (
        st.st_size,
        st.st_mtime_ns,
        st.st_ino,
    )
    assert torchfits.read_header(str(path), 0)["OBJECT"] == "BBB"


@pytest.mark.parametrize(
    "spell",
    [
        lambda p: "file://localhost" + p,
        lambda p: "file:" + p,
        lambda p: "file://" + p.replace(" ", "%20"),
    ],
    ids=["localhost", "one-slash", "percent-encoded"],
)
def test_header_read_through_a_file_url_sees_a_replace(tmp_path, spell) -> None:
    """These file URLs open the file they name, but the header cache stat'ed
    "localhost/...", "file:/..." or the undecoded "%20" name: a name that
    can never be stat'ed keeps its entry, so the old header was served for
    good after the file was replaced."""
    import torch

    import torchfits

    path = tmp_path / "a b.fits"
    torchfits.write(path, torch.ones(2), header={"OBJECT": "old"})
    url = spell(str(path))
    assert torchfits.read_header(url, 0)["OBJECT"] == "old"
    scratch = tmp_path / "new.fits"
    torchfits.write(scratch, torch.ones(2), header={"OBJECT": "new"})
    os.replace(scratch, path)
    assert torchfits.read_header(url, 0)["OBJECT"] == "new"


def test_extname_swap_inside_window_is_not_cached_under_new_version(tmp_path) -> None:
    script = """
    p, scratch = sys.argv[1], sys.argv[2]
    def mef(names):
        return blob(scratch, [torch.zeros(1)] + [
            {"data": torch.full((4, 4), i + 1, dtype=torch.int16), "header": {"EXTNAME": n}}
            for i, n in enumerate(names)])
    b1, b2 = mef(["FLUX", "IVAR"]), mef(["IVAR", "FLUX"])
    assert len(b1) == len(b2)
    with open(p, "wb") as fh:
        fh.write(b1)
    rh = lambda: int(torchfits.read(p, hdu="FLUX", return_header=True)[0][0, 0])
    plain = lambda: int(torchfits.read(p, hdu="FLUX")[0, 0])
    lst = lambda: [int(t[0, 0]) for t in torchfits.read(p, hdu=["FLUX", "IVAR"], mmap=False)]
    for _ in range(3):
        assert rh() == 1 and plain() == 1 and lst() == [1, 2]
    rewrite_in_place(p, b2)
    # Inside the native validation window: every route reads the new file.
    assert rh() == 2, rh()
    assert plain() == 2, plain()
    assert lst() == [2, 1], lst()
    assert int(torchfits.read(p, hdu="FLUX", use_cache=False)[0, 0]) == 2
    # Once the native metadata has moved on (the window ended), the Python
    # data cache must not keep serving what the in-window read stored.
    torchfits._C.clear_shared_read_meta_cache()
    assert rh() == 2, rh()
    assert plain() == 2, plain()
    print("OK")
    """
    out = _run(script, str(tmp_path / "f.fits"), str(tmp_path / "scratch.fits"))
    assert "OK" in out


def test_hard_link_setkey_on_other_name_is_seen(tmp_path) -> None:
    script = """
    from torchfits.cli.main import main as cli
    a, b = sys.argv[1], sys.argv[2]
    torchfits.write(a, [torch.zeros(1)] + [
        {"data": torch.full((2, 2), v, dtype=torch.int16), "header": {"EXTNAME": n}}
        for v, n in ((1, "FLUX"), (2, "IVAR"))], overwrite=True)
    os.link(a, b)
    rh = lambda: int(torchfits.read(b, hdu="FLUX", return_header=True)[0][0, 0])
    plain = lambda: int(torchfits.read(b, hdu="FLUX")[0, 0])
    for _ in range(3):
        assert rh() == 1 and plain() == 1
    time.sleep(0.05)
    # Rename the EXTNAMEs in place through the *other* name: nothing
    # invalidates the metadata cached for b.
    assert cli(["setkey", a, "--hdu", "1", "-k", "EXTNAME", "--value", "OLD"]) == 0
    assert cli(["setkey", a, "--hdu", "2", "-k", "EXTNAME", "--value", "FLUX"]) == 0
    assert os.stat(a).st_ino == os.stat(b).st_ino
    assert rh() == 2, rh()
    assert plain() == 2, plain()
    torchfits._C.clear_shared_read_meta_cache()
    assert rh() == 2, rh()
    print("OK")
    """
    out = _run(script, str(tmp_path / "a.fits"), str(tmp_path / "b.fits"))
    assert "OK" in out


_RACE = """
import os, sys, threading, time
import torch, torchfits
import torchfits.io as tio

p = sys.argv[1]
A = {"X": torch.full((10, 10), 1, dtype=torch.int16),
     "Y": torch.full((3, 3), 11, dtype=torch.int16)}
B = {"X": torch.full((5, 20), 2.5, dtype=torch.float32),
     "Y": torch.full((4, 4), 22.5, dtype=torch.float64)}
ORDER = {"A": ("X", "Y"), "B": ("Y", "X")}  # B also swaps the EXTNAME order

def write(which):
    v = A if which == "A" else B
    torchfits.write(p, [torch.zeros(1)] + [
        {"data": v[n], "header": {"EXTNAME": n}} for n in ORDER[which]], overwrite=True)

BY_INDEX = {1: [A["X"], B["Y"]], 2: [A["Y"], B["X"]]}
BY_NAME = {"X": [A["X"], B["X"]], "Y": [A["Y"], B["Y"]]}

def ok(t, cands):
    return any(t.dtype == c.dtype and t.shape == c.shape and torch.equal(t, c)
               for c in cands)

KINDS = {
    "int nocache": (lambda: [torchfits.read(p, hdu=2, use_cache=False)], [2]),
    "int default": (lambda: [torchfits.read(p, hdu=1)], [1]),
    "int mmap": (lambda: [torchfits.read(p, hdu=1, mmap=True, use_cache=False)], [1]),
    "list mmap": (lambda: torchfits.read(p, hdu=[1, 2], mmap=True), [1, 2]),
    "list nommap": (lambda: torchfits.read(p, hdu=[1, 2], mmap=False), [1, 2]),
    "name default": (lambda: [torchfits.read(p, hdu="X")], ["X"]),
    "name nocache": (lambda: [torchfits.read(p, hdu="Y", use_cache=False)], ["Y"]),
    "names list": (lambda: torchfits.read(p, hdu=["X", "Y"], mmap=False), ["X", "Y"]),
    "name header": (lambda: [torchfits.read(p, hdu="X", return_header=True)[0]], ["X"]),
}

class NoPlans(dict):
    def __setitem__(self, key, value):
        pass

torn, reads, samples = 0, 0, []
plans = tio._small_read_plans
phases = [(k, True) for k in KINDS] + [(k, False) for k in
                                         ("int nocache", "name nocache", "names list")]
budget = float(sys.argv[2]) / len(phases)
write("A")
for kind, with_plans in phases:
    tio._small_read_plans = plans if with_plans else NoPlans()
    fn, keys = KINDS[kind]
    stop = threading.Event()

    def writer():
        i = 0
        while not stop.is_set():
            write("B" if i % 2 == 0 else "A")
            i += 1

    def reader():
        global torn, reads
        while not stop.is_set():
            try:
                got = fn()
            except Exception:
                continue  # a read that fails loudly is not a torn read
            reads += 1
            for t, key in zip(got, keys):
                cands = BY_INDEX[key] if isinstance(key, int) else BY_NAME[key]
                if not ok(t, cands):
                    torn += 1
                    if len(samples) < 5:
                        samples.append((kind, with_plans, key, str(t.dtype), tuple(t.shape)))

    threads = [threading.Thread(target=writer)] + [threading.Thread(target=reader)
                                                     for _ in range(2)]
    for t in threads:
        t.start()
    time.sleep(budget)
    stop.set()
    for t in threads:
        t.join()
tio._small_read_plans = plans
print("reads", reads, "torn", torn, samples)
assert reads > 0
sys.exit(1 if torn else 0)
"""


def test_writer_reader_race_has_no_torn_reads(tmp_path) -> None:
    proc = subprocess.run(
        [sys.executable, "-c", _RACE, str(tmp_path / "race.fits"), "3"],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
