"""The machine profile and the limits: right numbers, no surprises for the disk, and nothing left behind."""

import errno
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from gate import limits, machine
from gate.batches import CellBatch, CutoutBatch, ScaleBatch
from torchfits._image import core

ROOT = Path(__file__).resolve().parents[1]
PROGRAM = ROOT / "gate/machine.py"
MB = 1 << 20


def run(*arguments, program=PROGRAM, **options):
    command = [sys.executable, str(program), *map(str, arguments)]
    return subprocess.run(command, capture_output=True, text=True, timeout=100, check=False, **options)


def profile_of(folder, *arguments, **options):
    """Runs the command with little data and little time."""
    out = folder / "profile.json"
    answer = run("--budget", 4, "--size", "64M", "--out", out, *arguments, **options)
    assert answer.returncode == 0, answer.stderr
    return json.loads(out.read_text()), answer.stdout


@pytest.fixture
def place(tmp_path):
    folder = tmp_path / "place"
    folder.mkdir()
    return folder


# ---- the command -----------------------------------------------------------------------------------------------------


def test_a_tiny_run_is_complete_and_leaves_nothing(tmp_path, place):
    start = time.monotonic()
    profile, shown = profile_of(tmp_path, "--storage", place)
    assert time.monotonic() - start < 20
    assert profile["status"] == "complete"
    assert profile["processor"]["cpus"]["usable"] >= 1
    assert "errors" not in profile and "errors" not in profile["storage"][0]
    rows = profile["storage"][0]["random_read"]
    assert {row["size"] for row in rows} >= {4096, 65536, 4 * MB}
    assert all(row["p50_us"] > 0 and row["bytes_per_s"] > 0 for row in rows)
    assert profile["storage"][0]["cold"]["why"]
    assert "random reads" in shown
    assert os.listdir(place) == []


@pytest.mark.parametrize("notes", [["no compiler"], ["machine.c is missing", "no compiler"]])
def test_without_a_compiler_python_measures_what_it_can(notes, tmp_path, place):
    program = shutil.copy(PROGRAM, tmp_path / "machine.py") if len(notes) == 2 else PROGRAM
    profile, _ = profile_of(tmp_path, "--storage", place, program=program, env={"PATH": ""})
    assert profile["helper"]["program"].startswith("none")
    assert profile["helper"]["notes"] == notes
    assert profile["memory"]["note"] == "measured with NumPy"
    assert len(profile["storage"][0]["random_read"]) > 10
    assert os.listdir(place) == []


def test_bad_places_do_not_stop_the_good_one(tmp_path, place):
    profile, _ = profile_of(tmp_path, "--storage", "/proc", "--storage", tmp_path / "missing", "--storage", place)
    read_only, missing, good = profile["storage"]
    assert profile["status"] == "complete"
    assert read_only["errors"] and missing["errors"]
    assert "errors" not in good and good["random_read"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root may write everywhere")
def test_a_folder_that_is_not_writable(tmp_path, place):
    place.chmod(0o500)
    profile, _ = profile_of(tmp_path, "--storage", place)
    assert "Permission denied" in profile["storage"][0]["errors"][0]


def test_existing_files_are_only_read(tmp_path, place):
    for name in ("a", "b"):
        (place / name).write_bytes(os.urandom(20 * MB))
        os.utime(place / name, (1e9, 1e9))

    def state():
        return {p.name: (p.stat().st_mtime, p.stat().st_atime, p.stat().st_ctime) for p in place.iterdir()}

    before = state()
    profile, _ = profile_of(tmp_path, "--existing", place)
    assert state() == before
    result = profile["storage"][0]
    assert "errors" not in result and "write" not in result
    assert result["random_read"]
    assert result["files_read"]["days_since_change"]["median"] > 1000


# ---- failures --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("fits", [0, 100 * MB])
def test_a_disk_that_fills_up(monkeypatch, place, fits):
    written, write = [0], os.pwrite

    def pwrite(fd, data, at):
        written[0] += len(data)
        if written[0] > fits:
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        return write(fd, data, at)

    monkeypatch.setattr(os, "pwrite", pwrite)
    found = {}
    try:
        for name, result in machine.storage_steps(machine.Helper.find(), str(place), False, 5, 200 * MB, False):
            found[name] = result
    except machine.Failed as e:
        assert not fits and "only 0 MB" in str(e)
    assert "No space left" in found["write"]["stopped_by"]
    assert bool(found.get("random_read")) == bool(fits)
    assert os.listdir(place) == []


def started(tmp_path, place):
    """A run in the middle of its work, in a process group of its own."""
    command = [
        sys.executable,
        PROGRAM,
        "--budget",
        "4",
        "--storage",
        place,
        "--size",
        "1G",
        "--out",
        tmp_path / "p.json",
    ]
    child = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    deadline = time.monotonic() + 60
    while not any(p.stat().st_size > 40 * MB for p in place.glob("*/data")):
        assert child.poll() is None and time.monotonic() < deadline
        time.sleep(0.01)
    return child


@pytest.mark.parametrize("again", ["cleanup", "run"])
def test_a_killed_run_is_cleaned_up_by_the_next(tmp_path, place, again):
    child = started(tmp_path, place)
    os.killpg(child.pid, signal.SIGKILL)
    child.wait()
    assert list(place.glob("torchfits-machine-*/data"))
    assert json.loads((tmp_path / "p.json").read_text())["memory"]["one_core"]  # what was measured is still there
    theirs = [place / "data", place / "torchfits-machine-notes", place / "torchfits-machine-0123abcd.txt"]
    for path in theirs:
        path.write_text("not ours")
    if again == "cleanup":
        assert run("--cleanup", place).returncode == 0
    else:
        profile, _ = profile_of(tmp_path, "--storage", place)
        assert len(profile["storage"][0]["leftovers_of_older_runs"]["removed"]) == 1
    assert sorted(place.iterdir()) == sorted(theirs)


def test_when_only_the_parent_is_killed_the_child_cleans_up(tmp_path, place):
    child = started(tmp_path, place)
    child.kill()
    child.wait()
    deadline = time.monotonic() + 30
    while os.listdir(place):
        assert time.monotonic() < deadline
        time.sleep(0.05)


def test_a_signal_ends_the_run_cleanly(tmp_path, place):
    child = started(tmp_path, place)
    child.terminate()
    assert child.wait(30) == 1
    assert json.loads((tmp_path / "p.json").read_text())["status"] == "stopped by SIGTERM"
    assert os.listdir(place) == []


def test_cleanup_spares_runs_that_live_and_files_of_others(place):
    with machine.test_folder(place) as folder:
        assert machine.remove_leftovers(place)["removed"] == []
        assert os.listdir(folder) == ["lock"]
    dead = place / "torchfits-machine-00000000"
    dead.mkdir()
    (dead / "lock").write_text(f"{machine.MAGIC}{platform.node()} 0\n")
    (dead / "data").write_text("test data")
    (dead / "thesis.tex").write_text("somebody put this here")
    assert "not empty" in machine.remove_leftovers(place)["left"][0]
    assert os.listdir(dead) == ["thesis.tex"]
    strange = place / "torchfits-machine-11111111"
    strange.mkdir()
    (strange / "lock").write_text("a lock of another program")
    (strange / "data").write_text("their data")
    machine.remove_leftovers(place)
    assert sorted(os.listdir(strange)) == ["data", "lock"]


@pytest.mark.parametrize(("kind", "hours", "goes"), [("ceph", 0, True), ("fuse.x", 0, False), ("fuse.x", 2, True)])
def test_a_run_on_another_machine_may_still_live(monkeypatch, place, kind, hours, goes):
    """Its lock is seen from here on CephFS, but not on every FUSE file system."""
    monkeypatch.setattr(machine, "file_system", lambda place: {"type": kind})
    folder = place / "torchfits-machine-00000000"
    folder.mkdir()
    (folder / "lock").write_text(f"{machine.MAGIC}another-machine {os.getpid()}\n")
    os.utime(folder / "lock", (time.time() - 3600 * hours,) * 2)
    machine.remove_leftovers(place)
    assert folder.exists() != goes


def test_a_helper_that_hangs_is_given_up():
    sleeper = machine.Helper(os.open(shutil.which("sleep"), os.O_RDONLY))
    with pytest.raises(machine.Failed, match="no answer"):
        sleeper.run("30", seconds=0.2)


# ---- the parts -------------------------------------------------------------------------------------------------------


def test_no_range_is_handed_out_twice():
    sizes = np.array([50 * MB, 3 * MB, 90 * MB + 5])
    fresh = machine.Fresh(sizes.tolist(), 120 * MB, np.random.default_rng(1))
    spans = np.concatenate([fresh.sequential, *(fresh.take(size, 10**6) for size in machine.SIZES)])
    assert spans["length"].sum() == 120 * MB
    assert len(fresh.take(4096, 1)) == 0
    spans = spans[np.lexsort([spans["offset"], spans["file"]])]
    ends = spans["offset"] + spans["length"]
    same_file = spans["file"][1:] == spans["file"][:-1]
    assert (spans["offset"][1:] >= ends[:-1])[same_file].all()
    assert (ends <= sizes[spans["file"]]).all()


@pytest.mark.parametrize("how", ["d", "r", "s", "m", "a"])
@pytest.mark.parametrize("by", ["helper", "python"])
def test_groups_of_reads_follow_each_other(place, how, by):
    path = place / "data"
    path.write_bytes(os.urandom(8 * MB))
    requests = np.zeros(32, machine.REQUEST)
    requests["length"], requests["offset"] = 65536, np.arange(32) * 131072
    helper = machine.Helper.find() if by == "helper" else machine.Helper()
    results = machine.Reader(helper, [str(path)]).read(requests, how, 4, 5, group=8)
    assert (results["got"] == 65536).all()
    groups = results.reshape(4, 8)
    assert (groups["start"].min(1)[1:] >= groups["end"].max(1)[:-1]).all()


@pytest.mark.parametrize(("in_flight", "n"), [(1, 40), (4, 400), (16, 33), (16, 40), (128, 128)])
def test_rates_do_not_depend_on_where_the_queue_ends(in_flight, n):
    requests, results = np.zeros(n, machine.REQUEST), np.zeros(n, machine.RESULT)
    requests["length"] = 4096
    results["start"] = 1 + np.arange(n) // in_flight * 1_000_000  # each request takes 1 ms
    results["end"] = results["start"] + 1_000_000
    if n > in_flight:
        results["end"][-1] += 50_000_000  # one straggler at the end
    assert machine.rates(requests, results, in_flight)["requests_per_s"] == pytest.approx(1000 * in_flight, rel=0.02)


def test_the_gap_is_what_a_request_costs():
    latency, bandwidth = 1e-3, 1e9  # with one request in flight, a request costs as much as reading 1 MB
    rows = [
        {"size": s, "in_flight": q, "requests_per_s": min(q / (latency + s / bandwidth), 20e3, bandwidth / s)}
        for s in machine.SIZES
        for q in machine.IN_FLIGHT
    ]
    advice = machine.advice(rows)
    assert advice["gap"]["1"] == pytest.approx(latency * bandwidth, rel=0.2)
    assert advice["gap"]["64"] < advice["gap"]["1"] / 5
    assert advice["in_flight"]["4096"] == 64 and advice["in_flight"][str(4 * MB)] == 4


def test_names_and_addresses_stay_out_of_the_profile(monkeypatch, place):
    options = "rw,name=somebody,secret=<hidden>,acl,mon_addr=10.0.0.1:6789/10.0.0.2:6789,rasize=8388608"
    monkeypatch.setattr(machine, "mounts", lambda: [("0:9", "/", "/", "rw,relatime", "ceph", options)])
    found = machine.file_system(place)
    assert found["options"] == ["rw", "relatime", "acl", "rasize=8388608"]
    assert found["options_not_shown"] == ["name", "secret", "mon_addr"]


def test_gpus_and_their_slices(monkeypatch, tmp_path):
    program = tmp_path / "nvidia-smi"
    program.write_text(
        "#!/bin/sh\ncase $1 in\n"
        '-L) echo "GPU 0: NVIDIA H100 80GB HBM3 (UUID: GPU-1)"; echo "  MIG 1g.10gb  Device  0: (UUID: MIG-2)";;\n'
        "*mig.mode*) echo old driver >&2; exit 2;;\n"
        '*) echo "NVIDIA H100 80GB HBM3, 81559 MiB, 550.54";;\nesac\n'
    )
    program.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    found = machine.gpus()
    assert found["found"] == [
        {"name": "NVIDIA H100 80GB HBM3", "memory.total": "81559 MiB", "driver_version": "550.54"}
    ]
    assert found["devices"] == ["GPU 0: NVIDIA H100 80GB HBM3", "MIG 1g.10gb  Device  0:"]


def test_a_profile_that_cannot_be_saved_is_printed(tmp_path):
    answer = run("--budget", 1, "--out", tmp_path / "missing/profile.json")
    assert "cannot save" in answer.stderr
    assert json.loads(answer.stdout.splitlines()[0])["status"] == "complete"


def test_limits_of_the_control_group(monkeypatch, tmp_path):
    top = tmp_path / "cgroup"
    (top / "pod/box").mkdir(parents=True)
    (top / "pod/cpu.max").write_text("250000 100000\n")
    (top / "pod/box/cpu.max").write_text("max 100000\n")
    (top / "pod/memory.max").write_text(str(1 << 30))
    text = machine.text
    monkeypatch.setattr(machine, "text", lambda p, d="": "0::/pod/box" if p == "/proc/self/cgroup" else text(p, d))
    monkeypatch.setattr(machine, "mounts", lambda: [("0:1", "/", str(top), "rw", "cgroup2", "rw")])
    assert machine.cpu_quota() == 2.5
    assert machine.memory_sizes()["allowed"] == 1 << 30


# ---- limits ----------------------------------------------------------------------------------------------------------

PROFILE = {
    "memory": {
        "one_core": {"L1": {"read": 450e9, "write": 250e9}, "memory": {"read": 15e9, "write": 25e9}},
        "all_cores": {"memory": {"read": 36e9, "write": 60e9}},
    }
}
STORAGE = {
    "random_read": [
        {"size": 4096, "in_flight": 1, "p50_us": 30, "bytes_per_s_of_each_turn": [120e6]},
        {"size": 4096, "in_flight": 64, "p50_us": 300, "bytes_per_s_of_each_turn": [800e6, 1000e6]},
        {"size": MB, "in_flight": 1, "p50_us": 300, "bytes_per_s_of_each_turn": [3000e6]},
    ]
}


def test_the_law_is_below_the_estimate():
    plan = limits.Plan(wanted=4096, decoded=12015, bytes=20701)
    law = limits.kernel(PROFILE, plan.wanted, plan.bytes)
    estimate = limits.cutouts(PROFILE, plan, decode=1153e6, convert=6500e6)
    assert law.kind == "law" and estimate.kind == "estimate"
    assert law.seconds < limits.kernel(PROFILE, plan.wanted, plan.bytes, proven=1153e6).seconds < estimate.seconds
    # decoding and converting add up, and the memory works meanwhile
    assert estimate.seconds == pytest.approx(12015 / 1153e6 + 4096 / 6500e6)


def test_many_small_reads_overlap_with_decoding_and_one_does_not():
    decode = 20000 / 1000e6 + 4096 / 6500e6
    one = limits.cutouts(PROFILE, limits.Plan(4096, 20000, 20000, 1, 4096), 1000e6, 6500e6, STORAGE)
    assert one.seconds == pytest.approx(34e-6 + decode, rel=0.15)
    many = limits.cutouts(PROFILE, limits.Plan(4096, 20000, 20000, 64, 64 * 4096), 1000e6, 6500e6, STORAGE)
    assert many.seconds == pytest.approx(64 * 4096 / 1000e6 + decode / 64, rel=0.01)


def test_a_read_longer_than_the_table_is_cut():
    first, last = limits.reads(STORAGE, 1, 30 * MB)
    assert first == pytest.approx(300e-6)
    assert last == pytest.approx(30 * MB / 3000e6, rel=0.2)


def test_the_limits_of_a_verdict_rest_on_the_best_kernels(monkeypatch):
    n, nothing = 1000, np.zeros(2, "i8")
    cells = CellBatch(4, 32, n, None, nothing, nothing, nothing, None, np.zeros((2, n), "i4"), nothing + 8000, None)
    numbers = ScaleBatch(np.zeros(n, "i4"), 1.0, 0.0, np.zeros(n, "f4"), 0, 0, None)
    cutouts = CutoutBatch("image", 1, np.zeros((10, 2), "i8"), 10, 10, None)

    class Image:
        def explain(self, corners, height, width):
            return {"bytes": 3000, "decoded_per_wanted": 3.0}

    def open(path, hdu):
        if path == "image":
            return Image()
        raise ValueError("it has another codec")

    monkeypatch.setattr(core, "open", open)
    profile = {**PROFILE, "processor": {"name": "here"}}
    limit = limits.of_problems(profile, {})
    assert limit("PS1 HDU 1", cells) == pytest.approx(4 * 2 * n / 250e9), "every pixel is stored once"
    assert limit("long pieces", numbers) == pytest.approx(max(8 * n / 450e9, 4 * n / 250e9))
    assert limit("PS1 HDU 1", cutouts) is None, "nobody has shown how fast a kernel can be"

    def best(kinds):
        return {"steps": {"speed": {"kinds": {kind: {"seconds": s} for kind, s in kinds.items()}}}}

    registry = {("rice_cells", "here"): best({"PS1 HDU 1": 1e-9})}
    registry |= {
        ("hcompress_boxes", "here"): best({"LS10-nexp HDU 1": 2e-9}),
        ("to_float32", "here"): best({"short": 0.4e-9, "long": 0.2e-9}),
        ("to_float32", "there"): best({"long": 0}),
    }
    limit = limits.of_problems(profile, registry)
    for kind in "PS1 HDU 1", "PS1 HDU 1, 10 cutouts":
        assert limit(kind, cutouts) == pytest.approx(3000 * 1e-9 + 1000 * 0.2e-9)
    assert limit("LS10-nexp HDU 1", cutouts) == pytest.approx(1000 * 2e-9 + 1000 * 0.2e-9), "wanted pixels count"
    assert limit("PS1-mask HDU 1", cutouts) is None, "no kernel decodes this codec"
    cutouts.path = "elsewhere"
    assert limit("PS1 HDU 1", cutouts) is None
