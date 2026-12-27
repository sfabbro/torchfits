"""Reuse of large tensor storage (TORCHFITS_BLOCK_CACHE_BYTES)."""

from __future__ import annotations

import os
import signal
import sys
import time

import numpy as np
import pytest
import torch

import torchfits
import torchfits.table as T


def _image(tmp_path) -> tuple[str, torch.Tensor]:
    data = torch.arange(1024 * 1024, dtype=torch.float32).reshape(1024, 1024)
    path = str(tmp_path / "big.fits")
    torchfits.write(path, data, overwrite=True)
    return path, data


def test_reused_storage_never_aliases_a_live_tensor(tmp_path):
    path, data = _image(tmp_path)
    keep = [torchfits.read(path) for _ in range(3)]
    assert all(torch.equal(x, data) for x in keep)
    del keep  # their blocks go to the cache
    a = torchfits.read(path)
    b = torchfits.read(path)
    assert a.data_ptr() != b.data_ptr()
    b.fill_(-1.0)
    del b
    c = torchfits.read(path)  # may reuse b's block
    assert torch.equal(a, data) and torch.equal(c, data)


def test_a_kept_table_column_outlives_its_siblings(tmp_path):
    n = 100_000
    cols = {f"c{i}": torch.randn(n, dtype=torch.float64) for i in range(4)}
    path = str(tmp_path / "t.fits")
    T.write(path, cols, overwrite=True)
    first = T.read_torch(path, hdu=1)
    kept = first["c2"]
    del first
    for _ in range(3):
        again = T.read_torch(path, hdu=1)
        assert torch.equal(again["c0"], cols["c0"])
        del again
    assert torch.equal(kept, cols["c2"])


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_forked_child_allocates_after_the_parent_cached_blocks(tmp_path):
    path, data = _image(tmp_path)
    for _ in range(3):
        x = torchfits.read(path)
        del x
    held = torchfits.read(path)
    expected = data.numpy()
    pid = os.fork()
    if pid == 0:  # pragma: no cover - child
        # Compare with numpy: a torch op that starts an OpenMP team in a
        # child forked after the parent ran one hangs with GNU libgomp.
        try:
            torch.set_num_threads(1)
            ok = all(
                np.array_equal(torchfits.read(path).numpy(), expected) for _ in range(4)
            )
            ok = ok and np.array_equal(held.numpy(), expected)
            os._exit(0 if ok else 1)
        except BaseException:
            os._exit(2)
    deadline = time.monotonic() + 60
    while True:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            break
        if time.monotonic() > deadline:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            pytest.fail("the forked child hung")
        time.sleep(0.05)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
    assert torch.equal(held, data)


@pytest.mark.parametrize("value", ["0", "1048576"])
def test_a_small_or_zero_budget_still_reads(tmp_path, value):
    import subprocess

    path, _data = _image(tmp_path)
    code = (
        "import torch, torchfits, sys\n"
        f"p = {path!r}\n"
        "ref = torchfits.read(p).clone()\n"
        "for _ in range(5):\n"
        "    x = torchfits.read(p); assert torch.equal(x, ref); del x\n"
    )
    env = {**os.environ, "TORCHFITS_BLOCK_CACHE_BYTES": value}
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


@pytest.mark.skipif(not os.path.exists("/proc/self/status"), reason="needs /proc")
def test_unpacked_rows_stay_up_to_the_limit(tmp_path):
    import subprocess

    size = 2048
    path = str(tmp_path / "packed.fits")
    torchfits.write(path, torch.randn(size, size), compress=True)
    code = (
        "import re, torchfits\n"
        "def memory():\n"
        "    status = open('/proc/self/status').read()\n"
        "    return int(re.search(r'RssAnon:\\s+(\\d+)', status)[1]) << 10\n"
        # A file that is as new as this one stays open only for somebody who holds it.
        f"image = torchfits.open_subset_reader({path!r}, 1)\n"
        "def cut(x, y):\n"
        "    return image(x, y, x + 64, y + 64).sum()\n"
        f"corners = [(x, y) for y in range(0, {size}, 64) for x in range(0, {size}, 64)]\n"
        "torchfits.set_num_threads(1)\n"
        "first = [cut(*corner) for corner in corners[:100]]\n"
        "before = memory()\n"
        "for _ in range(3):\n"
        "    sums = [cut(*corner) for corner in corners]\n"
        "    assert sums[:100] == first\n"
        "print(memory() - before)\n"
    )
    more = []
    for value in ("", "0"):
        env = {**os.environ, "TORCHFITS_UNPACKED_CACHE_BYTES": value}
        run = subprocess.run(
            [sys.executable, "-c", code], env=env, check=True, capture_output=True
        )
        more.append(int(run.stdout))
    image = size * size * 4
    assert more[0] > image / 2 and more[1] < image / 4
