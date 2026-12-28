"""How many threads work, and where, if a program or OpenMP takes cores away while a process runs."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
torchfits = pytest.importorskip("torchfits")

pytestmark = pytest.mark.skipif(
    not hasattr(os, "sched_getaffinity") or len(os.sched_getaffinity(0)) < 3, reason="needs Linux and three cores"
)

START = """
import glob
import os
import time
cores = os.sched_getaffinity(0)
import torch
from torchfits import _native

x = torch.ones((64, 1 << 14))

def threads():
    "The cores of each of our threads, after some work for many of them."
    assert (_native.inverse_variances(x, True) == 1.0).all()
    # A new thread gives itself its name.
    time.sleep(0.1)
    tasks = [int(task) for task in os.listdir("/proc/self/task")]
    names = {task: open(f"/proc/self/task/{task}/comm").read().strip() for task in tasks}
    return [os.sched_getaffinity(task) for task, name in names.items() if name == "bolide"]
"""


def run(code, **environment):
    """What this program prints."""
    code = START + textwrap.dedent(code)
    # The package that this process has comes first, whatever other tests have put there.
    path = os.pathsep.join([str(Path(torchfits.__file__).parents[1]), *filter(None, sys.path)])
    names = ("OMP_PROC_BIND", "OMP_PLACES", "GOMP_CPU_AFFINITY", "KMP_AFFINITY")
    rest = {name: value for name, value in os.environ.items() if name not in names}
    done = subprocess.run(
        [sys.executable, "-c", code],
        env={**rest, "PYTHONPATH": path, **environment},
        capture_output=True,
        text=True,
        timeout=100,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.split()


def test_cores_that_go_and_come_back():
    counts = run("""
        os.sched_setaffinity(0, {min(cores)})
        print(len(threads()))
        os.sched_setaffinity(0, sorted(cores)[:2])
        print(len(threads()))
        os.sched_setaffinity(0, cores)
        print(len(threads()), _native.threads())
    """)
    # The number of threads is that of the first question, and this program has asked with one core.
    assert counts == ["0", "0", "0", "1"]
    counts = run("""
        print(_native.threads())
        os.sched_setaffinity(0, {min(cores)})
        print(len(threads()))
        os.sched_setaffinity(0, sorted(cores)[:2])
        print(len(threads()))
        os.sched_setaffinity(0, cores)
        print(len(threads()))
    """)
    most = int(counts[0])
    assert counts[1:] == ["0", "1", str(most - 1)]


def test_somebody_asks_for_more_threads_than_cores():
    assert run("""
        _native.set_threads(5)
        os.sched_setaffinity(0, {min(cores)})
        print(len(threads()))
    """) == ["4"]


@pytest.mark.parametrize("name, value", [("OMP_PROC_BIND", "close"), ("OMP_PLACES", "cores")])
def test_openmp_binds_only_its_own_threads(name, value):
    is_bound, *counts, has_all = run(
        """
        def numbers(path):
            ends = [part.split("-") for part in open(path).read().strip().split(",") if part]
            return {core for part in ends for core in range(int(part[0]), int(part[-1]) + 1)}

        print(len(os.sched_getaffinity(0)) < len(cores), _native.threads(), _native.processors())
        found = threads()
        # Threads that work together stay near one memory, if the machine has several.
        groups = [cores & numbers(path) for path in glob.glob("/sys/devices/system/node/node*/cpulist")]
        print(len(found), all(where in (cores, *groups) for where in found))
        """,
        **{name: value},
    )
    if is_bound == "False":
        pytest.skip("the OpenMP of this PyTorch does not bind the thread that loads it")
    most = int(run("print(_native.threads())")[0])
    assert counts == [str(most), str(most), str(most - 1)]
    assert has_all == "True"
