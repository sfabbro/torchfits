"""P -> Q descriptor widening by the row mutators is crash-safe (review M5).

Widening rewrites every row and shifts the whole heap; done in place, a
failure half way lost the existing rows. ``append_rows`` / ``insert_rows`` /
``update_rows`` now widen a temp copy and publish it atomically, so the
original stays byte-identical until the publish. ``TORCHFITS_TEST_VLA_WIDEN_AT``
lowers the 2 GiB widening threshold so small tables take that path; the real
>2 GiB case is in test_scale_large.py.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import torchfits
import torchfits.table as T

HOOK = "TORCHFITS_TEST_VLA_WIDEN_AT"
NROWS = 400


def _table(path: Path) -> list[list[int]]:
    rows = [np.arange(i % 5 + 1, dtype=np.int32) + i for i in range(NROWS)]
    T.write(
        str(path),
        {"ID": np.arange(NROWS, dtype=np.int32), "V": rows},
        schema={"V": {"format": "1PJ"}},
        overwrite=True,
    )
    return [r.tolist() for r in rows]


def _tform(path: Path) -> str:
    return str(torchfits.read_header(str(path), hdu=1)["TFORM2"]).strip()


def _values(path: Path) -> list[list[int]]:
    return [r.tolist() for r in T.read_torch(str(path), hdu=1)["V"]]


def _leftovers(directory: Path) -> list[str]:
    return [p.name for p in directory.iterdir() if p.name.endswith(".tmp.fits")]


def test_appends_below_the_threshold_stay_in_place(tmp_path):
    path = tmp_path / "t.fits"
    expected = _table(path)
    inode = path.stat().st_ino
    T.append_rows(str(path), {"ID": np.array([NROWS]), "V": [np.array([7, 8])]})
    assert path.stat().st_ino == inode
    assert _tform(path).startswith("1PJ")
    assert _values(path) == expected + [[7, 8]]


@pytest.mark.parametrize("op", ["append", "insert", "update"])
def test_widening_mutators_publish_a_widened_copy(tmp_path, monkeypatch, op):
    path = tmp_path / f"{op}.fits"
    expected = _table(path)
    os.chmod(path, 0o640)
    inode = path.stat().st_ino
    monkeypatch.setenv(HOOK, "64")
    new = [np.array([-1, -2, -3], dtype=np.int32)]
    if op == "append":
        T.append_rows(str(path), {"ID": np.array([NROWS]), "V": new})
        expected = expected + [[-1, -2, -3]]
    elif op == "insert":
        T.insert_rows(str(path), {"ID": np.array([NROWS]), "V": new}, row=3)
        expected = expected[:3] + [[-1, -2, -3]] + expected[3:]
    else:
        T.update_rows(str(path), {"V": new}, row_slice=(10, 11))
        expected[10] = [-1, -2, -3]
    monkeypatch.delenv(HOOK)
    assert _tform(path).startswith("1QJ")
    assert path.stat().st_ino != inode  # published, not rewritten in place
    assert (path.stat().st_mode & 0o777) == 0o640
    assert _values(path) == expected
    assert _leftovers(tmp_path) == []


_FAIL_SCRIPT = """
import atexit, os, resource, signal, sys
import numpy as np
import torchfits.table as T

path, limit = sys.argv[1], int(sys.argv[2])
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
most = resource.getrlimit(resource.RLIMIT_FSIZE)[1]
resource.setrlimit(resource.RLIMIT_FSIZE, (limit, most))
# Lift the limit again before exit: a coverage build dumps its .gcda
# files then, and a file cut short at the limit corrupts them.
atexit.register(resource.setrlimit, resource.RLIMIT_FSIZE, (most, most))
try:
    T.append_rows(path, {"ID": np.array([0]), "V": [np.array([1, 2, 3])]})
except Exception as exc:
    print("raised", type(exc).__name__, exc)
    sys.exit(0)
print("no error")
sys.exit(3)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="RLIMIT_FSIZE")
def test_failure_mid_widening_leaves_the_original_byte_identical(tmp_path):
    path = tmp_path / "t.fits"
    _table(path)
    before = path.read_bytes()
    # The copy fits under the limit; growing it for the wider rows does not.
    env = dict(os.environ, **{HOOK: "64"})
    result = subprocess.run(
        [sys.executable, "-c", _FAIL_SCRIPT, str(path), str(len(before) + 100)],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert path.read_bytes() == before
    assert _leftovers(tmp_path) == []
    assert _tform(path).startswith("1PJ")
