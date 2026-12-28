"""Measure the machine: processor, memory, GPUs, storage and network.

    python machine.py --storage PATH --storage PATH2 --existing FOLDER --archives --out profile.json
    python machine.py --cleanup PATH

This file also works alone, with Python 3.10 and NumPy. With machine.c next to it and a compiler, the numbers for memory
and for many reads at once are exact. Otherwise Python does what it can, and the profile says so.

The profile is saved after every step. Each place is measured by a process of its own, so that a file system that hangs
cannot stop the rest. Test files live in one new folder per place, which is removed at the end, also after a failure.
When the program is killed so hard that it cannot clean up, the next run on the same place does it, or --cleanup.
"""

import argparse
import contextlib
import ctypes
import errno
import fcntl
import hashlib
import http.client
import json
import mmap
import os
import platform
import queue
import re
import secrets
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

KB, MB, GB = 1 << 10, 1 << 20, 1 << 30
BLOCK = 4 * MB  # test data are handed out in blocks of this size, which is also the size of an object in CephFS
SIZES = [4 * KB, 16 * KB, 64 * KB, 256 * KB, MB, BLOCK]
IN_FLIGHT = [1, 4, 16, 64, 128]
ENOUGH = 5 * GB // 2  # with less test data, the largest reads with the most requests in flight are left out
HERE = Path(__file__).resolve().parent


class Failed(Exception):
    """A measurement that could not be made. The message goes into the profile."""


class Clock:
    """The time that is left for a part of the work."""

    def __init__(self, seconds):
        self.seconds, self.end = seconds, time.monotonic() + seconds

    def left(self):
        return max(self.end - time.monotonic(), 0.0)

    def share(self, part):
        """A clock for one step: a part of the whole time, but not more than what is left."""
        return Clock(min(self.seconds * part, self.left()))


def text(path, default=""):
    try:
        return Path(path).read_text().strip()
    except (OSError, UnicodeDecodeError):
        return default


def number(path):
    value = text(path)
    return int(value) if value.lstrip("-").isdigit() else None


def rounded(x):
    """Four digits are more than any of these measurements is worth."""
    x = float(f"{x:.4g}")
    return x if abs(x) < 1000 else int(x)


def spread(ns):
    """Percentiles in microseconds. Rare ones are only given when there are enough samples to know them."""
    us = np.sort(np.asarray(ns, np.float64)) / 1e3
    found = {"samples": len(us)}
    if len(us):
        ranks = [("p50_us", 50, 1), ("p90_us", 90, 10), ("p99_us", 99, 100), ("max_us", 100, 1)]
        found |= {name: rounded(np.percentile(us, rank)) for name, rank, least in ranks if len(us) >= least}
    return found


# ---- the helper program ----------------------------------------------------------------------------------------------


class Helper:
    """machine.c as a running program. `about` says where it came from, or why there is none."""

    def __init__(self, program=None, about=None):
        self.program, self.about = program, about or {}

    @classmethod
    def find(cls):
        source, notes = HERE / "machine.c", []
        try:
            fingerprint = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
        except OSError:
            fingerprint = None
            notes.append("machine.c is missing")
        compilers = dict.fromkeys(filter(None, (shutil.which(c) for c in ("cc", "gcc", "clang"))))
        for compiler in compilers if fingerprint else ():
            try:
                with tempfile.TemporaryDirectory(prefix="torchfits-build-") as folder:
                    program = f"{folder}/machine"
                    command = [compiler, "-std=gnu11", "-O3", "-pthread", f'-DSOURCE="{fingerprint}"', "-o", program]
                    subprocess.run([*command, str(source)], check=True, capture_output=True, timeout=60)
                    return cls.load(Path(program).read_bytes(), fingerprint, f"machine.c, built with {compiler}", notes)
            except (OSError, subprocess.SubprocessError, Failed) as e:
                notes.append(f"{compiler}: {e}")
        if not compilers:
            notes.append("no compiler")
        return cls(None, {"program": "none, so Python measured what it can", "notes": notes})

    @classmethod
    def load(cls, code, fingerprint, name, notes):
        """Run the program from memory, which works where every writable folder is mounted noexec."""
        for flags in (0x10, 0):  # MFD_EXEC, which new kernels may insist on and old ones do not know
            try:
                writable = os.memfd_create("torchfits-machine", flags)
                break
            except OSError as e:
                if not flags:
                    raise Failed(f"memfd_create: {e}") from None
        with open(writable, "wb") as f:
            f.write(code)
            f.flush()
            helper = cls(os.open(f"/proc/self/fd/{writable}", os.O_RDONLY))  # nothing runs while it is open for writing
        about = json.loads(helper.run("hello", seconds=10))
        if fingerprint and about["source"] != fingerprint:
            raise Failed("it was built from another version of machine.c")
        helper.about = {"program": name, "io_uring": about["io_uring"], "notes": notes}
        return helper

    def run(self, *arguments, seconds, given=b""):
        """What the program prints. Raises Failed when it fails, or gives no answer in time."""
        if self.program is None:
            raise Failed("needs machine.c and a compiler")
        command = [f"/proc/self/fd/{self.program}", *map(str, arguments)]
        pipes = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
        try:
            child = subprocess.Popen(command, pass_fds=[self.program], **pipes)
        except OSError as e:
            raise Failed(f"cannot start: {e}") from None
        try:
            out, err = child.communicate(given, timeout=seconds)
        except BaseException as e:
            child.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                child.wait(2)  # but not longer, because a process that waits for a dead server cannot be stopped
            if isinstance(e, subprocess.TimeoutExpired):
                raise Failed(f"no answer within {seconds:.0f} s") from None
            raise
        if child.returncode:
            raise Failed(err.decode(errors="replace").strip() or f"exit code {child.returncode}", child.returncode)
        return out

    def best(self, *arguments):
        """The best of all rounds: the smallest latency, or the highest bandwidth."""
        rounds = [float(x) for x in self.run(*arguments, seconds=60).split()]
        return min(rounds) if arguments[0] == "latency" else max(rounds)


# ---- processor and memory --------------------------------------------------------------------------------------------


def mounts():
    """(device number, root, mount point, options, type, options of the file system), the mounts on top last."""
    found = []
    for row in text("/proc/self/mountinfo").splitlines():
        left, _, right = row.partition(" - ")
        a, b = left.split(), right.split()
        point = re.sub(r"\\(\d{3})", lambda m: chr(int(m[1], 8)), a[4])
        found.append((a[2], a[3], point, a[5], b[0], b[2] if len(b) > 2 else ""))
    return found


def cgroup(controller, name):
    """One setting of this process's control group and of all groups above it, for both versions of cgroups."""
    found = []
    for row in text("/proc/self/cgroup").splitlines():
        _, controllers, own = row.split(":", 2)
        if controllers and controller not in controllers.split(","):
            continue
        for _, root, point, _, kind, options in mounts():
            if kind != ("cgroup" if controllers else "cgroup2") or (
                controllers and controller not in options.split(",")
            ):
                continue
            top = Path(point)
            folder = top / os.path.relpath(own, root) if own.startswith(root) else top
            while True:
                found.append(text(folder / name))
                if folder == top or top not in folder.parents:
                    break
                folder = folder.parent
    return [x for x in found if x]


def cpu_quota():
    """How many cores the control group allows, or None."""
    quotas = [int(a) / int(b) for a, b in (x.split() for x in cgroup("cpu", "cpu.max")) if a != "max"]
    for a, b in zip(cgroup("cpu", "cpu.cfs_quota_us"), cgroup("cpu", "cpu.cfs_period_us")):
        if int(a) > 0:
            quotas.append(int(a) / int(b))
    return min(quotas, default=None)


def memory_sizes():
    """Bytes of memory: of the machine, that the control group allows, and that can still be used."""
    info = {
        k: int(v.split()[0]) * KB for k, v in (r.split(":") for r in text("/proc/meminfo").splitlines()) if v.strip()
    }
    limits = [int(x) for x in cgroup("memory", "memory.max") + cgroup("memory", "memory.limit_in_bytes") if x != "max"]
    limit = min(limits, default=info["MemTotal"])
    usable = info.get("MemAvailable", info["MemFree"])
    if limit < info["MemTotal"]:
        used = [int(x) for x in cgroup("memory", "memory.current") + cgroup("memory", "memory.usage_in_bytes")][:1]
        cached = re.findall(
            r"^(?:total_)?inactive_file (\d+)", "\n".join(cgroup("memory", "memory.stat")[:1]), re.MULTILINE
        )
        usable = min(usable, limit - sum(used) + int(cached[-1] if cached else 0))
    return {"machine": info["MemTotal"], "allowed": min(limit, info["MemTotal"]), "usable_now": max(usable, 0)}


def cpu_list(ranges):
    """'0-3,8' as numbers."""
    pairs = [(r.split("-") * 2)[:2] for r in ranges.split(",") if r]
    return [cpu for a, b in pairs for cpu in range(int(a), int(b) + 1)]


def caches():
    found = []
    for folder in sorted(Path("/sys/devices/system/cpu/cpu0/cache").glob("index*")):
        if text(folder / "type") != "Instruction":
            size = text(folder / "size").rstrip("K")
            shared = len(cpu_list(text(folder / "shared_cpu_list")))
            found.append({"level": number(folder / "level"), "bytes": int(size or 0) * KB, "shared_by_cpus": shared})
    return found


def processor():
    row = dict(re.findall(r"^([^\t:]+)\s*: ?(.*)$", text("/proc/cpuinfo").split("\n\n")[0], re.MULTILINE))
    kind = ("model name", "cpu family", "model", "stepping", "CPU implementer", "CPU part")
    allowed = sorted(os.sched_getaffinity(0))
    quota = cpu_quota()
    siblings = {text(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list", str(c)) for c in allowed}
    return {
        "name": " ".join([platform.machine(), *(row[part] for part in kind if part in row)]),  # the ledger goes by it
        "architecture": platform.machine(),
        "model": row.get("model name") or row.get("CPU part"),
        "family_model_stepping": [row.get("cpu family"), row.get("model"), row.get("stepping")],
        "flags": (row.get("flags") or row.get("Features") or "").split(),
        "hypervisor": "hypervisor" in row.get("flags", "").split(),
        "kernel": platform.release(),
        "cpus": {
            "machine": os.cpu_count(),
            "allowed": len(allowed),
            "physical_cores_allowed": len(siblings),
            "quota": quota and round(quota, 2),
            "usable": max(1, int(min(len(allowed), quota or len(allowed)))),
        },
        "threads_allowed": min((int(x) for x in cgroup("pids", "pids.max") if x.isdigit()), default=None),
        "caches": caches(),
    }


def load():
    """How busy the machine is right now, with all its other users."""

    def times():
        row = [int(x) for x in text("/proc/stat").split("\n")[0].split()[1:9]]
        return np.array([sum(row), row[3], row[4], row[7]])  # all, idle, waiting for storage, stolen by other machines

    before = times()
    time.sleep(0.25)
    whole, idle, waiting, stolen = (times() - before).tolist()
    pressure = {}
    for kind in ("cpu", "io", "memory"):
        if found := re.search(r"some avg10=([\d.]+)", text(f"/proc/pressure/{kind}")):
            pressure[kind] = float(found[1])
    throttled = re.findall(r"nr_throttled (\d+)", "\n".join(cgroup("cpu", "cpu.stat")[:1]))
    return {
        "load_average": list(os.getloadavg()),
        "busy": round(1 - (idle + waiting) / max(whole, 1), 3),
        "waiting_for_storage": round(waiting / max(whole, 1), 3),
        "stolen": round(stolen / max(whole, 1), 3),
        "pressure_percent": pressure,
        "times_throttled": int(throttled[0]) if throttled else None,
    }


def huge_pages():
    folder = Path("/sys/kernel/mm/transparent_hugepage")
    chosen = {name: re.findall(r"\[(\w+)\]", text(folder / name)) for name in ("enabled", "defrag")}
    reserved = re.findall(r"HugePages_Total:\s*(\d+)", text("/proc/meminfo"))
    return {"transparent": {k: v[0] for k, v in chosen.items() if v}, "reserved": int(reserved[0]) if reserved else 0}


def numa_nodes():
    allowed, found = os.sched_getaffinity(0), []
    for folder in sorted(Path("/sys/devices/system/node").glob("node[0-9]*"), key=lambda p: int(p.name[4:])):
        size = re.search(r"MemTotal:\s*(\d+)", text(folder / "meminfo"))
        cpus = cpu_list(text(folder / "cpulist"))
        found.append(
            {
                "node": int(folder.name[4:]),
                "cpus": len(cpus),
                "cpus_allowed": [c for c in cpus if c in allowed],
                "bytes": int(size[1]) * KB if size else None,
                "distance": [int(x) for x in text(folder / "distance").split()],
            }
        )
    return found


def gpus():
    """What nvidia-smi knows, or why it knows nothing."""
    if not (program := shutil.which("nvidia-smi")):
        return {"found": [], "note": "no nvidia-smi"}
    result = {"found": []}

    def ask(question):
        try:
            run = subprocess.run([program, *question], capture_output=True, text=True, timeout=20, check=True)
            return [row for row in run.stdout.splitlines() if row.strip()]
        except (OSError, subprocess.SubprocessError) as e:
            result["note"] = f"nvidia-smi failed: {e}"
            return []

    basic = ["name", "memory.total", "driver_version"]
    more = ["memory.used", "mig.mode.current", "utilization.gpu"]
    more += [f"pcie.link.{what}.{when}" for what in ("gen", "width") for when in ("current", "max")]
    for fields in (basic + more, basic):  # an old driver does not know every field
        if rows := ask([f"--query-gpu={','.join(fields)}", "--format=csv,noheader"]):
            result["found"] = [dict(zip(fields, (x.strip() for x in row.split(",")))) for row in rows]
            break
    result["devices"] = [re.sub(r"\s*\(UUID.*", "", row).strip() for row in ask(["-L"])]  # MIG slices too
    return result


def memory_speed(helper, cores, room, seconds):
    """Bandwidth and latency of every cache and of the memory. Copy counts the bytes copied, not read plus written."""
    level = {c["level"]: c["bytes"] for c in caches()}
    l1, l2, l3 = level.get(1) or 32 * KB, level.get(2) or MB, level.get(3) or 0
    # The working set has to be larger than the last cache, but the memory is not all ours to fill.
    whole = 1 << int(np.log2(min(max(4 * l3, 256 * MB), GB, max(room // 4, 16 * MB))))
    # Half of each cache, because the other half is never quite free.
    places = {"L1": l1 // 2, "L2": l2 // 2, "L3": max(2 * l2, min(l3 // 4, 32 * MB)), "memory": whole}
    if not l3:
        del places["L3"]
    one, every, latency = {place: {} for place in places}, {"memory": {}}, {}
    result = {"working_set": whole, "larger_than_last_cache": whole > l3, "one_core": one, "all_cores": every}
    if helper.program is None:
        return result | numpy_speed(whole // 2, cores)
    result["latency_ns"] = latency

    def fastest(op, size, threads):
        """The best way to read, to write or to copy when the arrays fill `size` bytes together."""
        ways = [op] if op == "read" else [op, f"{op}_stream"]
        each = size // (2 if op == "copy" else 1) // threads
        return max(helper.best("bandwidth", way, each, threads, seconds / 200) for way in ways)

    def chase(size, huge, owner=-1, user=-1):
        return helper.best("latency", 1 << int(np.log2(size)), int(huge), seconds / 200, owner, user)

    jobs = [
        (one[place], op, fastest, (op, size, 1)) for place, size in places.items() for op in ("read", "write", "copy")
    ]
    jobs += [(every["memory"], op, fastest, (op, whole, cores)) for op in ("read", "write", "copy")]
    jobs += [(latency, place, chase, (size, False)) for place, size in places.items()]
    jobs += [(latency, "memory, huge pages", chase, (whole, True))]
    nodes = [(n["node"], n["cpus_allowed"][0]) for n in numa_nodes() if n["cpus_allowed"]]
    for node, cpu in nodes if len(nodes) > 1 else ():
        jobs.append((latency, f"memory of node {node} from node {nodes[0][0]}", chase, (whole, True, cpu, nodes[0][1])))
    clock = Clock(seconds)
    for done, (target, name, measured, arguments) in enumerate(jobs):
        if not clock.left():
            result["note"] = f"the time was up, {len(jobs) - done} of {len(jobs)} numbers are missing"
            break
        target[name] = rounded(measured(*arguments))
    return result


def numpy_speed(size, cores):
    """Rough numbers without the helper. NumPy copies and fills nearly as fast as the memory allows."""

    def rate(threads):
        def work(op):
            a, b = np.ones(size // threads, np.uint8), np.ones(size // threads, np.uint8)
            times = []
            for _ in range(5):
                start = time.perf_counter()
                np.copyto(b, a) if op == "copy" else b.fill(2)
                times.append(time.perf_counter() - start)
            return len(a) / min(times)

        with ThreadPoolExecutor(threads) as pool:
            return {op: rounded(sum(pool.map(work, [op] * threads))) for op in ("write", "copy")}

    return {"one_core": {"memory": rate(1)}, "all_cores": {"memory": rate(cores)}, "note": "measured with NumPy"}


def machine_steps(helper, seconds):
    yield "processor", (about := processor())
    yield "load_before", load()
    yield "gpus", gpus()
    sizes = memory_sizes()
    facts = {"bytes": sizes, "huge_pages": huge_pages(), "numa_nodes": numa_nodes()}
    yield "memory", facts
    yield "memory", facts | memory_speed(helper, about["cpus"]["usable"], sizes["usable_now"], seconds)


# ---- test files ------------------------------------------------------------------------------------------------------

PREFIX, LOCK, OURS = "torchfits-machine-", "lock", re.compile(r"lock|data|small-\d{4}")
MAGIC = "This folder holds test files of torchfits's machine.py, which removes it at the end.\n"


def owner_is_gone(lock, place):
    """Whether the run that made a folder has ended. It holds a lock for as long as it lives."""
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locked = True
    except BlockingIOError:
        return False
    except OSError:  # no locks on this file system
        locked = False
    host, _, pid = lock.read().strip().rpartition(" ")
    if host == socket.gethostname():
        return locked or not os.path.exists(f"/proc/{pid}")
    if locked and not file_system(place)["type"].startswith("fuse"):
        return True
    # Most FUSE file systems keep locks to one machine. An hour is longer than any run takes.
    return time.time() - os.fstat(lock.fileno()).st_mtime > 3600


def remove_leftovers(place):
    """Remove the test folders of dead runs. Only files with our names go, in folders with our name and our lock."""
    report = {"removed": [], "left": []}
    for name in os.listdir(place):
        if not re.fullmatch(re.escape(PREFIX) + "[0-9a-f]{8}", name):
            continue
        path = os.path.join(place, name)
        try:
            folder = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except OSError as e:
            report["left"].append(f"{path}: {e.strerror}")
            continue
        try:
            names = os.listdir(folder)
            if names:  # a run that died at once leaves an empty folder
                lock = os.open(LOCK, os.O_RDWR | os.O_NOFOLLOW, dir_fd=folder)
                with open(lock, "r+") as lock:
                    first = lock.readline()  # empty when the run died before it could write
                    if first not in (MAGIC, "") or not owner_is_gone(lock, place):
                        report["left"].append(f"{path}: another run may be using it")
                        continue
                    empty_folder(folder)
            os.rmdir(path)
            report["removed"].append(path)
        except OSError as e:
            report["left"].append(f"{path}: {e.strerror}")
        finally:
            os.close(folder)
    return report


def empty_folder(folder):
    names = [n for n in os.listdir(folder) if OURS.fullmatch(n)]
    for name in sorted(names, key=lambda n: n == LOCK):  # the lock goes last, so that a second try is possible
        with contextlib.suppress(FileNotFoundError):
            os.unlink(name, dir_fd=folder)


@contextlib.contextmanager
def test_folder(place):
    """A new folder that disappears at the end, together with the files that this program puts there."""
    path, folder = os.path.join(place, PREFIX + secrets.token_hex(4)), None
    try:
        os.mkdir(path, 0o700)
        folder = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        with open(os.path.join(path, LOCK), "x") as lock:
            lock.write(f"{MAGIC}{socket.gethostname()} {os.getpid()}\n")
            lock.flush()
            with contextlib.suppress(OSError):  # without locks, the host name and the process number have to do
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield path
    finally:
        if folder is not None:
            empty_folder(folder)
            os.close(folder)
        if os.path.isdir(path):
            os.rmdir(path)


def write_data(path, size, clock):
    """Write random bytes, the first half as one stream and the second half as four. Returns the usable size and how it
    went. Every piece is forced to storage at once, because a deadline cannot stop what still waits in memory.
    """
    rng = np.random.default_rng()
    noise = rng.integers(0, 1 << 63, BLOCK // 8, np.uint64)
    done, report = 0, {}
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        for streams, until in ((1, size // 2 // BLOCK * BLOCK), (4, size)):
            part, first, piece, spent, last = clock.share(0.5), done, 32 * MB, 0.0, 0.0
            while done < until and part.left() > last:
                offsets = range(done, min(done + piece, until), BLOCK)
                blocks = [noise ^ rng.integers(0, 1 << 63, dtype=np.uint64) for _ in offsets]  # never the same twice
                start = time.monotonic()
                with ThreadPoolExecutor(streams) as pool:
                    list(pool.map(lambda block, at: write_all(fd, block, at), blocks, offsets))
                os.fsync(fd)
                last = time.monotonic() - start
                spent, done, piece = spent + last, offsets[-1] + BLOCK, min(2 * piece, 256 * MB)
                report[f"streams_{streams}"] = {"bytes": done - first, "bytes_per_s": rounded((done - first) / spent)}
    except OSError as e:
        report["stopped_by"] = f"{e.strerror} after {done // MB} MB"
        with contextlib.suppress(OSError):
            os.ftruncate(fd, done)  # give back what did not fit, for the others who use this disk
    finally:
        with contextlib.suppress(OSError):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    if done < size and "stopped_by" not in report:
        report["stopped_by"] = f"the time was up after {done // MB} of {size // MB} MB"
    return done, report


def write_all(fd, block, at):
    view = memoryview(block).cast("B")
    while view:
        n = os.pwrite(fd, view, at)
        view, at = view[n:], at + n


# ---- reading ---------------------------------------------------------------------------------------------------------

REQUEST = np.dtype([("file", "i8"), ("offset", "i8"), ("length", "i8")])
RESULT = np.dtype([("start", "i8"), ("end", "i8"), ("got", "i8")])
SHARING_A_BLOCK = {256 * KB: 8, 64 * KB: 16, 16 * KB: 32, 4 * KB: 128}  # so many of each size fill one block


class Fresh:
    """Ranges of files that nobody has read since this run began. Each one is handed out once, because the second read
    would come from somebody's memory.
    """

    def __init__(self, sizes, limit, rng):
        blocks = [np.stack([np.full(n // BLOCK, f), np.arange(n // BLOCK) * BLOCK], 1) for f, n in enumerate(sizes)]
        longest = max(blocks, key=len, default=np.zeros((0, 2), int))
        total = min(sum(map(len, blocks)), limit // BLOCK)
        run = min(max(total // 9, 2), len(longest))
        self.sequential = self.requests(longest[:run], BLOCK)
        rest = np.concatenate([b[run:] if b is longest else b for b in blocks] or [longest])
        rest = rest[rng.permutation(len(rest))[: max(total - run, 0)]]
        small, large = len(rest) // 4, len(rest) * 55 // 100
        self.pool = {BLOCK: self.requests(rest[large:], BLOCK)}
        self.pool[MB] = self.pieces(rest[small:large], 0, MB, 4, rng)
        at = 0
        for size, n in SHARING_A_BLOCK.items():
            self.pool[size] = self.pieces(rest[:small], at, size, n, rng)
            at += size * n

    @staticmethod
    def requests(places, size):
        found = np.zeros(len(places), REQUEST)
        found["file"], found["offset"], found["length"] = places[:, 0], places[:, 1], size
        return found

    def pieces(self, blocks, at, size, n, rng):
        found = np.repeat(self.requests(blocks, size), n)
        found["offset"] += at + np.tile(np.arange(n) * size, len(blocks))
        return found[rng.permutation(len(found))]

    def take(self, size, n):
        given, self.pool[size] = self.pool[size][:n], self.pool[size][n:]
        return given


class Reader:
    """Reads ranges of some files, with the helper or without it, and keeps account of how cold the data were."""

    def __init__(self, helper, paths):
        self.helper, self.paths = helper, [os.fsencode(p) for p in paths]
        self.cold = "d"  # O_DIRECT, until the file system refuses it
        self.pages = np.zeros(2, np.int64)  # found in this machine's memory, and looked at
        self.in_memory = {}  # the same for the last read, as a note for results that are not cold
        self.asked = self.fetched = 0

    def read(self, requests, how, in_flight, seconds, group=0, warm=False):
        """Times of the requests that were made before the time was up. `how` is one of the letters in machine.c. With a
        group, the next so many requests only begin when all before them have ended.
        """
        how = self.cold if how == "d" else how
        files, sent = np.unique(requests["file"]), requests.copy()
        sent["file"] = np.searchsorted(files, requests["file"])
        paths = [self.paths[i] for i in files]  # only these need to be opened
        try:
            if self.helper.program is None:
                head, results = read_in_python(paths, sent, how, in_flight, seconds, group, warm)
            else:
                names = b"".join(len(p).to_bytes(8, sys.byteorder) + p for p in paths)
                given = np.array([len(paths), len(sent)], np.int64).tobytes() + sent.tobytes() + names
                arguments = ("read", how + "w" * warm, in_flight, group, seconds)
                out = self.helper.run(*arguments, seconds=3 * seconds + 10, given=given)
                head, results = np.frombuffer(out, np.int64, 3), np.frombuffer(out, RESULT, offset=24)
            refused = len(results) and (results["got"][results["start"] > 0] == -errno.EINVAL).all()
        except Failed as e:
            if how != "d" or e.args[1:] != (3,):
                raise
            refused = True
        if refused and how == "d":
            self.cold = "r"
            return self.read(requests, "d", in_flight, seconds, group, warm)
        made = results["start"] > 0
        wrong = made & (results["got"] != requests["length"])
        if wrong.any():
            got = int(results["got"][wrong][0])
            why = os.strerror(-got) if got < 0 else f"{got} bytes too few"
            raise Failed(f"{int(wrong.sum())} of {int(made.sum())} reads failed: {why}")
        self.in_memory = {}
        if not warm:
            self.pages += head[:2]
            if how != "d" and head[0] > 0.02 * head[1]:
                self.in_memory = {"percent_in_memory": round(100 * int(head[0]) / int(head[1]))}
            if head[2] >= 0:
                self.asked += int(requests["length"][made].sum())
                self.fetched += int(head[2])
        return results[made]


def read_in_python(paths, requests, how, in_flight, seconds, group, warm):
    """The same as `machine read`, with threads of Python. Right for slow storage, too slow for a fast disk."""
    flags = os.O_RDONLY | (os.O_DIRECT if how == "d" else 0)
    try:
        files = [os.open(p, flags) for p in paths]
    except OSError as e:
        raise Failed(str(e), 3 if e.errno == errno.EINVAL else 1) from None
    results, mine, longest = np.zeros(len(requests), RESULT), threading.local(), int(requests["length"].max())
    maps = [mmap.mmap(f, 0, prot=mmap.PROT_READ) for f in files] if how == "m" else []
    todo = requests.tolist()

    def fetch(file, offset, length):
        if not hasattr(mine, "buffer"):
            mine.buffer = memoryview(mmap.mmap(-1, longest))  # aligned, as O_DIRECT wants it
        if how == "m":
            mine.buffer[:length] = memoryview(maps[file])[offset : offset + length]
            return length
        try:
            return os.preadv(files[file], [mine.buffer[:length]], offset)
        except OSError as e:
            return -e.errno

    def one(i, begin=None):
        start = begin or time.monotonic_ns()
        if group or start < deadline:
            got = fetch(*todo[i])
            results[i] = (start, time.monotonic_ns(), got)

    for f, (file, offset, length) in ((files[r[0]], r) for r in todo):
        if warm:
            fetch(file, offset, length)
        else:
            os.posix_fadvise(f, offset, length, os.POSIX_FADV_DONTNEED)
    for f in files if how in "ra" else ():
        os.posix_fadvise(f, 0, 0, os.POSIX_FADV_RANDOM)
    deadline = time.monotonic_ns() + int(seconds * 1e9)
    with ThreadPoolExecutor(in_flight) as pool:
        for first in range(0, len(todo), group or len(todo)):
            members = range(first, min(first + (group or len(todo)), len(todo)))
            begin = time.monotonic_ns()
            if begin > deadline:
                break
            for i in members if how == "a" else ():
                os.posix_fadvise(files[todo[i][0]], todo[i][1], todo[i][2], os.POSIX_FADV_WILLNEED)
            list(pool.map(one, members, [begin if how == "a" else None] + [None] * (len(members) - 1)))
    for f in files:
        os.close(f)
    return np.array([0, 0, -1]), results


def rates(requests, results, in_flight):
    """Requests and bytes per second while the queue was full: from the moment when all threads were busy to the last
    start. A request that was only partly inside this time counts as that part. Counting whole requests would be wrong
    by up to one round, because they tend to end together. With few requests, all of the time counts.
    """
    starts, ends = results["start"].astype(np.float64), results["end"].astype(np.float64)
    begin, end = starts.min(), ends.max()
    if len(results) >= 2 * in_flight:
        begin, end = np.sort(starts)[in_flight - 1], starts.max()
    inside = np.clip(np.minimum(ends, end) - np.maximum(starts, begin), 0, None)
    per_second = float((inside / np.maximum(ends - starts, 1)).sum() / max(end - begin, 1) * 1e9)
    return {"requests_per_s": rounded(per_second), "bytes_per_s": rounded(per_second * float(requests["length"][0]))}


# ---- storage ---------------------------------------------------------------------------------------------------------


def file_system(place):
    """What the kernel says about the file system under a path. Names, keys and addresses are left out."""
    real, best = os.path.realpath(place), None
    for mount in mounts():
        if (real + "/").startswith(mount[2].rstrip("/") + "/") and (not best or len(mount[2]) >= len(best[2])):
            best = mount
    device, _, point, own, kind, whole = best or ("", "", "", "", "unknown", "")
    options, hidden = [], []
    for option in dict.fromkeys(f"{own},{whole}".split(",")):
        key, _, value = option.partition("=")
        private = re.search("name|user|pass|secret|key|fsid", key) or not re.fullmatch(r"\w{0,12}", value)
        (hidden if private else options).append(key if private else option)
    about = os.statvfs(place)
    found = {"type": kind, "mount_point": point, "options": options, "options_not_shown": hidden}
    found |= {"block_size": about.f_bsize, "bytes": about.f_blocks * about.f_frsize}
    found |= {"bytes_free": about.f_bavail * about.f_frsize}
    disk = Path("/sys/dev/block", device).resolve()
    disk = disk.parent if (disk / "partition").exists() else disk
    settings = {k: text(disk / "queue" / k) for k in ("rotational", "scheduler", "nr_requests", "logical_block_size")}
    settings["model"] = text(disk / "device/model")
    found["disk"] = {k: v for k, v in settings.items() if v}
    ahead = {p.parent.name: number(p) for p in Path("/sys/class/bdi").glob("*/read_ahead_kb")}
    found["read_ahead_kb"] = {k: v for k, v in ahead.items() if k == device or k.startswith(f"{kind}-")}
    found |= attributes(place, ("ceph.quota.max_bytes", "ceph.quota.max_files", "ceph.dir.rbytes", "ceph.dir.rfiles"))
    return found


def attributes(path, names):
    """Ceph answers these questions as extended attributes. Other file systems do not know them."""
    found = {}
    for name in names:
        with contextlib.suppress(OSError):
            found[name] = os.getxattr(path, name).decode(errors="replace")
    return found


def timed(call, *arguments):
    start = time.perf_counter_ns()
    with contextlib.suppress(FileNotFoundError, PermissionError):
        call(*arguments)
    return time.perf_counter_ns() - start


def open_and_close(path):
    os.close(os.open(path, os.O_RDONLY))


def lookups(place):
    """Ask for names that do not exist. No cache knows them, so each one is a round trip to whoever keeps the names,
    unless this machine has just listed the folder.
    """
    return spread([timed(os.stat, os.path.join(place, f"torchfits-{secrets.token_hex(8)}")) for _ in range(20)])


def names(paths, clock):
    """Time to stat and to open files, for the first time and again, one by one and 16 at once."""
    found, half = {}, (len(paths) + 1) // 2
    for turn in ("first", "again"):
        for call, name in ((os.stat, "stat"), (open_and_close, "open")):
            times = []
            for path in paths[:half]:
                if clock.left() == 0:
                    break
                times.append(timed(call, path))
            found[f"{name}_{turn}"] = spread(times)
    with ThreadPoolExecutor(16) as pool:
        start = time.perf_counter()
        times = list(pool.map(lambda p: timed(open_and_close, p) if clock.left() else 0, paths[half:]))
        spent = time.perf_counter() - start
    times = [t for t in times if t]
    if times:
        found["open_first_16_at_once"] = spread(times) | {"files_per_s": rounded(len(times) / spent)}
    return found


def small_files(folder, clock, n=200):
    """Make small files, and find them again. This machine made them, so it knows them already."""
    paths, times = [], []
    for i in range(n):
        if clock.left() < clock.seconds / 2:
            break
        paths.append(os.path.join(folder, f"small-{i:04d}"))
        start = time.perf_counter_ns()
        with open(paths[-1], "xb", buffering=0) as f:
            f.write(os.urandom(4 * KB))
        times.append(time.perf_counter_ns() - start)
    return {"files": "just made by this run", "create": spread(times)} | names(paths, clock)


def list_files(top, clock, enough=3000):
    """Regular files under a folder, and how long the folders took to list for the first time."""
    folders, files, times, entries = [top], [], [], 0
    while folders and len(files) < enough and clock.left():
        folder = folders.pop(secrets.randbelow(len(folders)))
        start = time.perf_counter_ns()
        try:
            with os.scandir(folder) as found:
                found = [e for e, _ in zip(found, range(20000))]
        except OSError:
            continue
        times.append(time.perf_counter_ns() - start)
        entries += len(found)
        folders += [e.path for e in found if e.is_dir(follow_symlinks=False)]
        files += [e.path for e in found if e.is_file(follow_symlinks=False)]
    report = spread(times) | {"folders": len(times), "entries": entries}
    if times:
        report["entries_per_s"] = rounded(entries / sum(times) * 1e9)
    return files, report


def quiet_files(paths, limit, clock):
    """The largest of those files that were neither changed nor read for the longest time: 64 at most, because each has
    to be opened for every measurement. Returns their paths, their sizes and a description.
    """
    found = []

    def look(path):
        with contextlib.suppress(OSError):
            about = os.stat(path)
            if clock.left() and about.st_size >= BLOCK and os.access(path, os.R_OK):
                found.append((max(about.st_atime, about.st_mtime), about.st_mtime, about.st_atime, about.st_size, path))

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(look, paths))
    if not found:
        raise Failed("no readable file of at least 4 MB was found")
    found.sort()
    older = found[: (len(found) + 1) // 2]
    if sum(row[3] for row in older) < limit:
        older = found
    _, changed, read, sizes, chosen = zip(*sorted(older, key=lambda row: -row[3])[:64])
    about = {"files": len(chosen), "bytes": sum(sizes)}
    for name, times in (("days_since_change", changed), ("days_since_last_read", read)):
        days = (time.time() - np.array(times)) / 86400
        about[name] = {"median": rounded(np.median(days)), "least": rounded(days.min())}
    return chosen, sizes, about


def sequential(reader, run, clock):
    """One stream through a file: as a plain program reads it, with the kernel reading ahead, and with O_DIRECT."""
    half, found = len(run) // 2, {}
    millions = np.repeat(run[:half], 4)
    millions["length"] = MB
    millions["offset"] += np.tile(np.arange(4) * MB, half)
    for name, how, requests in (("read_ahead", "s", millions), ("direct", "d", run[half:])):
        if len(requests):
            results = reader.read(requests, how, 1, clock.seconds / 2)
            read = {"bytes": int(requests["length"][: len(results)].sum())} | rates(requests, results, 1)
            found[name] = read | reader.in_memory
    return found


def cutouts(reader, fresh, clock):
    """What a 64 x 64 cutout from an image with long tiles asks for: 64 rows of 4 KB, 12 KB apart. Read through, ask for
    one after the other, ask with 64 threads, or announce all of them to the kernel and then collect them. O_DIRECT goes
    past this machine's memory, and the others read as most programs do.
    """
    ways = {
        "one_long_read": ("r", 1, 1),
        "one_long_read_direct": ("d", 1, 1),
        "in_turn": ("r", 1, 64),
        "at_once": ("r", 64, 64),
        "at_once_direct": ("d", 64, 64),
        "announced": ("a", 1, 64),
    }
    spans, notes = {name: [] for name in ways}, {}
    trials = min(len(fresh.pool[MB]) // (4 * len(ways)), 12)
    for _ in range(2):  # in turns, so that a busy moment does not hit only one of them
        for name, (how, in_flight, group) in ways.items():
            places = fresh.take(MB, trials)
            if not len(places):
                continue
            requests = np.repeat(places, group)
            requests["length"] = 64 * 12 * KB if group == 1 else 4 * KB
            requests["offset"] += np.tile(np.arange(group) * 12 * KB, len(places))
            results = reader.read(requests, how, in_flight, clock.seconds / (2 * len(ways)), group)
            results = results[: len(results) // group * group].reshape(-1, group)
            spans[name] += (results["end"].max(1) - results["start"].min(1)).tolist()
            notes[name] = notes.get(name, {}) | reader.in_memory
    return {name: spread(times) | notes[name] for name, times in spans.items() if times}


def ways_to_read(reader, ranges, clock):
    """mmap against pread, one request at a time: from storage, and again when this machine has the data in memory."""
    found = {}
    each = clock.seconds / (4 * len(ranges))
    for size, requests in ranges.items():
        row = found[str(size)] = {}
        for name, how, part in (("pread", "r", requests[::2]), ("mmap", "m", requests[1::2])):
            if not len(part):
                continue
            for state, warm in (("from_storage", False), ("from_memory", True)):
                with contextlib.suppress(Failed):  # some file systems have no mmap
                    results = reader.read(part, how, 1, each, warm=warm)
                    row[f"{name}_{state}"] = spread(results["end"] - results["start"]) | reader.in_memory
    return found


# How much of the test data goes to each number in flight. The larger ones need more, or the queue would never be full.
SHARE = {1: 0.03, 4: 0.06, 16: 0.13, 64: 0.26, 128: 0.52}


class Grid:
    """Random reads of every size with every number in flight. It goes through several times, because shared storage has
    better and worse moments. Large reads have fewer turns, because each turn needs data that nobody has read.
    """

    def __init__(self, reader, fresh, turns, room):
        self.reader, self.turns, self.room = reader, turns, room
        self.pool = {}
        for size, requests in fresh.pool.items():
            enough = int(len(requests) * SHARE[IN_FLIGHT[-1]]) // IN_FLIGHT[-1]
            self.pool[size] = np.array_split(requests, min(max(enough, 1), turns))
        self.times, self.speeds, self.left_out, self.best = {}, {}, {}, 0.0
        self.first = {}  # what was read first with 16 in flight, to read it once more later

    def todo(self, turn):
        return [(size, q) for size in SIZES if turn < len(self.pool[size]) for q in IN_FLIGHT]

    def go(self, turn, clock):
        todo = self.todo(turn)
        for k, (size, in_flight) in enumerate(todo):
            pool = self.pool[size][turn]
            before = int(sum(SHARE[q] for q in IN_FLIGHT if q < in_flight) * len(pool))
            requests = pool[before:][: max(int(SHARE[in_flight] * len(pool)), in_flight)]
            seconds, need = clock.left() / (len(todo) - k), size * in_flight / (self.best or np.inf)
            reason = None
            if len(requests) < in_flight:
                reason = "not enough test data, a larger --size would help"
            elif size * in_flight > self.room:
                reason = "not enough memory"
            elif need > max(4 * seconds, clock.left() / 4):
                reason = f"it would take {need:.1f} s, and {clock.left():.1f} s are left for the rest of this turn"
            else:
                try:
                    results = self.reader.read(requests, "d", in_flight, seconds)
                except Failed as e:
                    reason = str(e)
            if reason or not len(results):
                self.left_out[size, in_flight] = reason or "the time was up"
                continue
            speed = rates(requests, results, in_flight)
            self.best = max(self.best, speed["bytes_per_s"])
            self.times.setdefault((size, in_flight), []).append(results["end"] - results["start"])
            self.speeds.setdefault((size, in_flight), []).append(speed)
            if in_flight == 16 and size <= 64 * KB:
                self.first.setdefault(size, requests[: len(results)])

    def table(self):
        rows = []
        for (size, in_flight), times in sorted(self.times.items()):
            speeds = self.speeds[size, in_flight]
            middle = {k: rounded(np.median([s[k] for s in speeds])) for k in speeds[0]}
            row = {"size": size, "in_flight": in_flight} | spread(np.concatenate(times)) | middle
            rows.append(row | {"bytes_per_s_of_each_turn": [s["bytes_per_s"] for s in speeds]})
        return rows

    def missing(self):
        rows = [k for k in self.left_out if k not in self.times]
        return [{"size": s, "in_flight": q, "why": self.left_out[s, q]} for s, q in rows]

    def again(self, clock):
        """Read the same ranges a second time, still past this machine's memory. When that is quicker, the servers or
        the disk kept them, and the first read was colder than that.
        """
        found = {}
        for size, requests in self.first.items():
            results = self.reader.read(requests, "d", 16, clock.seconds / len(self.first))
            if len(results):
                second = float(np.median(results["end"] - results["start"])) / 1e3
                first = float(np.median(self.times[size, 16][0])) / 1e3
                found[str(size)] = {"first_p50_us": rounded(first), "again_p50_us": rounded(second)}
        return found


def how_cold(reader, kind, source, again):
    """How cold the data of the random reads were, and how we know."""
    if kind in ("tmpfs", "ramfs"):
        return {"in_this_machine": "in memory", "behind_it": "nothing", "why": [f"a {kind} has no storage below it"]}
    found, asked = reader.pages.tolist()
    if reader.cold == "d":
        here, why = "cold", ["O_DIRECT, which goes past this machine's memory"]
    else:
        here, why = "not known", ["dropped with posix_fadvise, because this file system refuses O_DIRECT"]
        if asked:
            here = "cold" if found < 0.02 * asked else "partly warm"
            why.append(f"{100 * found / asked:.1f}% of the pages were still in this machine's memory")
    if reader.fetched:  # file systems on a network often do not count
        why.append(f"the kernel counted {100 * reader.fetched / reader.asked:.0f}% of the bytes as read from storage")
    why.append(source)
    twice = [] if "error" in again else again.values()
    behind, later = "not known", [row["again_p50_us"] for row in twice]
    gain = float(np.median([row["first_p50_us"] / max(row["again_p50_us"], 0.1) for row in twice] or [0]))
    if gain >= 1.5 and min(later) < 10:  # no storage answers in 10 microseconds
        why.append(f"a second read took {min(later)} us, so this machine keeps the data in spite of O_DIRECT")
    elif gain >= 1.5:
        behind = "cold"
        why.append(
            f"a second read was {gain:.1f} times as fast, so the first did not come from a cache on the other side"
        )
    elif twice:
        why.append("a second read was not faster, so the other side keeps nothing in memory, or had it there all along")
    return {"in_this_machine": here, "behind_it": behind, "why": why, "read_again": again}


def advice(rows):
    """What the planner needs, from the table of random reads.

    in_flight: the smallest number of requests in flight that gives 90% of the best rate, by size.
    gap: the bytes between two wanted ranges below which reading through is faster than asking twice, by the number in
    flight. With so many in flight, a range of 4 KB costs 1 / rate. The gap is what one longer read could add before it
    costs as much as two.
    """
    rate = {(row["size"], row["in_flight"]): row["requests_per_s"] for row in rows}
    in_flight, gap = {}, {}
    for size in SIZES:
        known = {q: rate[size, q] for q in IN_FLIGHT if (size, q) in rate}
        if known:
            in_flight[str(size)] = min(q for q in known if known[q] >= 0.9 * max(known.values()))
    for q in IN_FLIGHT:
        known = [s for s in SIZES if (s, q) in rate]
        if len(known) < 2 or known[0] != SIZES[0]:
            continue
        cost = np.maximum.accumulate([1 / rate[s, q] for s in known])
        cost = cost * (1 + 1e-9 * np.arange(len(cost)))  # strictly rising, for the interpolation
        equal = np.exp(np.interp(np.log(2 * cost[0]), np.log(cost), np.log(known)))
        gap[str(q)] = max(int(equal) - 2 * SIZES[0], 0)
    return {"in_flight": in_flight, "gap": gap}


def attempt(step, *arguments):
    """The result of one step, or its error, so that the next step still gets its turn."""
    try:
        return step(*arguments)
    except Exception as e:
        return {"error": str(e) if isinstance(e, (OSError, Failed)) else repr(e)}


def storage_steps(helper, place, existing, seconds, size, thorough):
    """All measurements of one place, one after the other. Test files are written unless `existing` is set."""
    clock = Clock(seconds)
    yield "file_system", (about := file_system(place))
    yield "load", load()
    yield "lookup_of_a_missing_name", attempt(lookups, place)
    if existing:
        files, listing = list_files(place, clock.share(0.06))
        yield "list_folders", listing
        some = [files[i] for i in np.random.default_rng().permutation(len(files))]
        note = "existing ones. Listing their folders may have told this machine about them already"
        yield "names", {"files": note} | names(some[:200], clock.share(0.04))
        paths, sizes, source = quiet_files(some, size, clock.share(0.06))
        yield "files_read", source | attributes(paths[0], ("ceph.file.layout",))
        changed, read = (source[f"days_since_{what}"]["median"] for what in ("change", "last_read"))
        source = (
            f"{source['files']} existing files, last changed {changed} days ago (median) and last read {read} days ago"
        )
        source += ", if this file system notes that"
        yield from read_steps(helper, paths, sizes, size, about["type"], source, clock, thorough)
        return
    yield "leftovers_of_older_runs", attempt(remove_leftovers, place)
    with test_folder(place) as folder:
        room = about["bytes_free"] // 2
        path = os.path.join(folder, "data")
        written, report = write_data(path, min(size, room) // BLOCK * BLOCK, clock.share(0.25))
        yield "write", report | attributes(path, ("ceph.file.layout",))
        yield "names", attempt(small_files, folder, clock.share(0.04))
        if written < 8 * BLOCK:
            raise Failed(f"only {written // MB} MB of test data could be written, too little to read")
        source = "random bytes that this run wrote moments before"
        yield from read_steps(helper, [path], [written], size, about["type"], source, clock, thorough)


def read_steps(helper, paths, sizes, limit, kind, source, clock, thorough):
    rng = np.random.default_rng()
    fresh, reader = Fresh(sizes, limit, rng), Reader(helper, paths)
    yield "sequential_read", attempt(sequential, reader, fresh.sequential, clock.share(0.06))
    yield "cutout_of_64_rows", attempt(cutouts, reader, fresh, clock.share(0.08))
    ranges = {s: fresh.take(s, min(n, len(fresh.pool[s]) // 8)) for s, n in ((4 * KB, 128), (64 * KB, 128), (MB, 16))}
    turns, again = 5 if thorough else 3, {}
    grid = Grid(reader, fresh, turns, min(memory_sizes()["usable_now"] // 4, GB))
    work = sum(len(grid.todo(turn)) for turn in range(turns))
    for turn in range(turns):
        grid.go(turn, clock.share(0.4 * len(grid.todo(turn)) / work))
        if turn == 0:
            again = attempt(grid.again, clock.share(0.03))
            yield "mmap_and_pread", attempt(ways_to_read, reader, ranges, clock.share(0.06))
        yield "cold", how_cold(reader, kind, source, again)
        yield "random_read", grid.table()
        yield "random_read_left_out", grid.missing()
        yield "planner", advice(grid.table())


# ---- network ---------------------------------------------------------------------------------------------------------

ARCHIVES = {
    "CADC": "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/raven/files/cadc:CFHT/806045p.fits.fz",
    "STScI": "https://ps1images.stsci.edu/rings.v3.skycell/1360/059/rings.v3.skycell.1360.059.stk.r.unconv.fits",
    "NERSC": "https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr10/south/coadd/000/0001m002/"
    "legacysurvey-0001m002-image-r.fits.fz",
    "IRSA on AWS": "https://nasa-irsa-euclid-q1.s3.us-east-1.amazonaws.com/q1/MER/102018211/VIS/"
    "EUC_MER_BGSUB-MOSAIC-VIS_TILE102018211-ACBD03_20241018T142710.276838Z_00.00.fits",
}


class Connection:
    """One connection to a server over TLS, through the proxy if one is set."""

    def __init__(self, address, context):
        self.url, self.closed = urllib.parse.urlsplit(address), 0  # how often the server closed it
        proxy = urllib.request.getproxies().get("https")
        self.proxy = bool(proxy) and not urllib.request.proxy_bypass(self.url.hostname)
        if self.proxy:
            via = urllib.parse.urlsplit(proxy if "//" in proxy else f"//{proxy}")
            self.http = http.client.HTTPSConnection(via.hostname, via.port, timeout=10, context=context)
            self.http.set_tunnel(self.url.hostname, self.url.port or 443)
        else:
            self.http = http.client.HTTPSConnection(self.url.hostname, self.url.port, timeout=10, context=context)

    def get(self, first, length):
        """The answer to a request for a range, whose body has been read, except when it would be the whole file."""
        target = urllib.parse.urlunsplit(("", "", self.url.path, self.url.query, ""))
        headers = {"Range": f"bytes={first}-{first + length - 1}", "User-Agent": "torchfits-machine/1"}
        try:
            self.http.request("GET", target, headers=headers)
            answer = self.http.getresponse()
        except ConnectionError:  # some servers close a connection after a while. The next request opens a new one
            self.closed += 1
            self.http.close()
            self.http.request("GET", target, headers=headers)
            answer = self.http.getresponse()
        if answer.status in (301, 302, 303, 307, 308) or answer.status == 206:
            answer.body = answer.read(length + MB)
        return answer


def archive(address, clock):
    """Time to connect, for one small range, and for a few megabytes."""
    context, found = ssl.create_default_context(), {"redirects": 0}
    while True:
        line = Connection(address, context)
        start = time.perf_counter()
        line.http.connect()
        found["connect_ms"] = rounded((time.perf_counter() - start) * 1e3)
        answer = line.get(0, 100)
        if answer.status == 206:
            break
        target = urllib.parse.urljoin(address, answer.headers.get("Location") or "")
        if found["redirects"] == 5 or not answer.headers.get("Location") or not target.startswith("https://"):
            raise Failed(f"HTTP status {answer.status} for a range")
        line.http.close()
        address, found["redirects"] = target, found["redirects"] + 1
    found["through_a_proxy"] = line.proxy
    found["bytes"] = size = int(answer.headers["Content-Range"].rpartition("/")[2])
    found["identified_by"] = [k for k in ("ETag", "Last-Modified", "Digest") if k in answer.headers]
    trips = []
    for k in range(10):
        if clock.left() < clock.seconds / 2:
            break
        trips.append(timed(line.get, 5000 * (k + 1), 100))
    found["round_trip"] = spread(trips)

    def fetch(line, first, length):
        got = 0
        while got < length:
            answer = line.get(first + got, min(MB, length - got))
            if answer.status != 206:
                raise Failed(f"HTTP status {answer.status} for a range")
            got += len(answer.body)
        return got

    start = time.perf_counter()
    found["one_connection"] = {"bytes_per_s": rounded(fetch(line, 1 * MB, 4 * MB) / (time.perf_counter() - start))}
    if clock.left() > clock.seconds / 5:
        lines = [line] + [Connection(address, context) for _ in range(7)]
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda x: x.get(0, 100), lines))
            start = time.perf_counter()
            firsts = [min(8 + 2 * k, max(size // MB - 2, 0)) * MB for k in range(8)]
            got = sum(pool.map(fetch, lines, firsts, [2 * MB] * 8))
            found["eight_connections"] = {"bytes_per_s": rounded(got / (time.perf_counter() - start))}
        for other in lines[1:]:
            other.http.close()
    line.http.close()
    return found | {"closed_by_the_server": line.closed}


def network_steps(helper, seconds):
    clock = Clock(seconds)
    for name, address in ARCHIVES.items():
        try:
            yield name, archive(address, clock.share(1 / len(ARCHIVES)))
        except (OSError, http.client.HTTPException, Failed, KeyError, ValueError) as e:
            yield name, {"error": f"{type(e).__name__}: {e}"}


# ---- one process per part --------------------------------------------------------------------------------------------

PARTS = {"machine": machine_steps, "storage": storage_steps, "network": network_steps}


class Stopped(BaseException):
    """A signal asked this process to end."""


def stop_on_signals():
    def stop(number, frame):
        for s in signals:  # the cleanup that follows must not be interrupted
            signal.signal(s, signal.SIG_IGN)
        raise Stopped(signal.Signals(number).name)

    signals = [signal.SIGTERM, signal.SIGINT, signal.SIGHUP]
    for s in signals:
        signal.signal(s, stop)


def run_part(order):
    """Runs in a process of its own: carries out one part and prints every result as a line of JSON."""
    stop_on_signals()
    with contextlib.suppress(OSError, AttributeError):
        ctypes.CDLL(None).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG: when the parent is killed, clean up and end
    helper = Helper(order.pop("helper"))
    try:
        with contextlib.closing(PARTS[order.pop("part")](helper, **order)) as steps:
            for name, result in steps:
                print(json.dumps([name, result]), flush=True)
    except (OSError, Failed) as e:
        print(json.dumps(["error", str(e)]), flush=True)
    except Stopped as e:
        with contextlib.suppress(OSError):
            print(json.dumps(["error", f"stopped by {e}"]), flush=True)


def supervise(helper, order, seconds, receive):
    """Run one part, and stop it when it does not end in time. `receive` gets every result as soon as it is there."""
    fds = [] if helper.program is None else [helper.program]
    command = [sys.executable, os.path.abspath(__file__), "--part", json.dumps(order | {"helper": helper.program})]
    lines = queue.Queue()

    def listen(pipe):
        for line in pipe:
            lines.put(line)
        lines.put(None)

    with tempfile.TemporaryFile() as complaints:  # and not our stderr, which a process that hangs would keep open
        pipes = {"stdin": subprocess.DEVNULL, "stdout": subprocess.PIPE, "stderr": complaints}
        child = subprocess.Popen(command, pass_fds=fds, **pipes)
        threading.Thread(target=listen, args=[child.stdout], daemon=True).start()
        clock, asked_to_stop = Clock(seconds), False
        try:
            while True:
                try:
                    line = lines.get(timeout=clock.left())
                except queue.Empty:
                    if asked_to_stop:
                        receive("error", "it hangs, and was given up. --cleanup removes the test files later")
                        break
                    child.terminate()  # it still cleans up
                    clock, asked_to_stop = Clock(20), True
                    continue
                if line is None:
                    break
                with contextlib.suppress(ValueError):  # half a line of a process that was killed
                    receive(*json.loads(line))
        except BaseException:
            child.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                child.wait(20)
            raise
        finally:
            with contextlib.suppress(subprocess.TimeoutExpired):
                child.wait(1)
            child.kill()
        if child.returncode and not asked_to_stop:
            complaints.seek(0)
            last = complaints.read().decode(errors="replace").strip().rpartition("\n")[2]
            receive("error", f"the process ended with code {child.returncode}: {last}")


def measure(storage=None, existing=None, archives=False, thorough=False, size=None, seconds=None, save=None):
    """Measure this machine and return its profile.

    storage: paths where test files may be written. existing: folders whose files are only read. size: bytes of test
    data per place. seconds: for everything together. save: called with the profile after every step.
    """
    begin = time.monotonic()
    seconds = seconds or (840 if thorough else 110)
    size = size or (3 * ENOUGH if thorough else ENOUGH)
    clock, save = Clock(seconds), save or (lambda profile: None)
    helper = Helper.find()
    places = [(p, False) for p in storage or []] + [(p, True) for p in existing or []]
    profile = {
        "version": 1,
        "status": "running",
        "made": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "settings": {
            "thorough": thorough,
            "bytes_per_place": size,
            "seconds": seconds,
            "python": platform.python_version(),
        },
        "helper": helper.about,
        "processor": {},
        "memory": {},
        "gpus": {},
        "storage": [{"path": os.path.abspath(p), "existing_files": e} for p, e in places],
        "network": {},
    }

    def into(target, label):
        def receive(name, result):
            if name == "error":
                target.setdefault("errors", []).append(result)
            else:
                target[name] = result
            shown = result if name == "error" else "done"
            print(f"{time.monotonic() - begin:6.1f} s  {label}: {name}, {shown}", file=sys.stderr, flush=True)
            save(profile)

        return receive

    try:
        save(profile)
        mine = 0.2 * seconds
        supervise(helper, {"part": "machine", "seconds": mine}, mine + 30, into(profile, "machine"))
        shares = len(places) + archives / 2
        for (_, only_read), target in zip(places, profile["storage"]):
            mine = clock.left() / shares * 0.95
            order = {"part": "storage", "place": target["path"], "existing": only_read, "seconds": mine}
            order |= {"size": size, "thorough": thorough}
            start = time.monotonic()
            supervise(helper, order, mine + 15, into(target, target["path"]))
            target["seconds"] = rounded(time.monotonic() - start)
            shares -= 1
        if archives:
            mine = clock.left() * 0.95
            supervise(helper, {"part": "network", "seconds": mine}, mine + 15, into(profile["network"], "network"))
        profile["load_after"] = load()
        profile["status"] = "complete"
    except Stopped as e:
        profile["status"] = f"stopped by {e}"
    profile["took_seconds"] = rounded(time.monotonic() - begin)
    save(profile)
    return profile


# ---- the command -----------------------------------------------------------------------------------------------------


def overview(profile):
    """The profile in a few lines, for people."""
    lines = [f"profile of this machine, {profile['status']}, {profile['took_seconds']} s"]
    if chip := profile["processor"]:
        lines.append(f"{chip['model']}, {chip['cpus']['usable']} of {chip['cpus']['machine']} CPUs usable")
    for who in ("one_core", "all_cores"):
        for level, row in profile["memory"].get(who, {}).items():
            speeds = ", ".join(f"{op} {rate / 1e9:.1f}" for op, rate in row.items())
            lines.append(f"  {who.replace('_', ' ')}, {level}: {speeds or '-'} GB/s")
    if latency := profile["memory"].get("latency_ns"):
        lines.append("  latency: " + ", ".join(f"{level} {ns} ns" for level, ns in latency.items()))
    lines += [f"  GPU: {gpu['name']}, {gpu['memory.total']}" for gpu in profile["gpus"].get("found", [])]
    for place in profile["storage"]:
        lines += ["", *overview_of_a_place(place)]
    for name, row in profile["network"].items():
        if "one_connection" in row:
            one, eight = (
                row.get(f"{n}_connection{s}", {}).get("bytes_per_s", 0) / 1e6 for n, s in (("one", ""), ("eight", "s"))
            )
            trip = row["round_trip"].get("p50_us", 0) / 1e3
            lines.append(f"{name}: round trip {trip:.0f} ms, one connection {one:.1f} MB/s, eight {eight:.1f} MB/s")
        else:
            lines.append(f"{name}: {row}")
    return "\n".join(lines + [f"error: {e}" for e in profile.get("errors", [])])


def overview_of_a_place(place):
    def say(row, key, unit, scale):
        if key not in row:
            return str(row)
        return f"{row[key] / scale:.4g} {unit}" + ", partly from memory" * ("percent_in_memory" in row)

    kind = place.get("file_system", {}).get("type")
    lines = [f"{place['path']} ({kind}, {'existing' if place['existing_files'] else 'own'} files)"]
    for step in ("write", "sequential_read"):
        for way, row in place.get(step, {}).items():
            lines.append(f"  {step.replace('_', ' ')}, {way}: {say(row, 'bytes_per_s', 'MB/s', 1e6)}")
    rows = {(r["size"], r["in_flight"]): r for r in place.get("random_read", [])}
    if rows:
        lines.append("  random reads, median latency in us and MB/s, by requests in flight")
        lines.append("  " + "size".rjust(8) + "".join(str(q).rjust(18) for q in IN_FLIGHT))
    for size in SIZES if rows else ():
        cells = [rows.get((size, q)) for q in IN_FLIGHT]
        cells = [f"{r['p50_us']:.0f} us {r['bytes_per_s'] / 1e6:.0f}" if r else "-" for r in cells]
        lines.append("  " + f"{size // KB} KB".rjust(8) + "".join(c.rjust(18) for c in cells))
    for way, row in place.get("cutout_of_64_rows", {}).items():
        lines.append(f"  64 rows of 4 KB, {way}: {say(row, 'p50_us', 'ms', 1e3)}")
    if planner := place.get("planner"):
        lines.append(f"  requests in flight by size: {planner['in_flight']}")
        lines.append(f"  gap by requests in flight: {planner['gap']}")
    if cold := place.get("cold"):
        lines.append(f"  the data were {cold['in_this_machine']} in this machine, and {cold['behind_it']} behind it")
        lines += [f"    {why}" for why in cold["why"]]
    return lines + [f"  error: {e}" for e in place.get("errors", [])]


def save_as(path):
    """A function that replaces the file in one step, so that it is always whole."""

    def save(profile):
        draft = f"{path}.{os.getpid()}.part"
        try:
            with open(draft, "w") as f:
                json.dump(profile, f, indent=1)
            os.replace(draft, path)
            save.worked = True
        except OSError as e:
            save.worked = False
            print(f"cannot save {path}: {e}", file=sys.stderr, flush=True)
            with contextlib.suppress(OSError):
                os.unlink(draft)

    save.worked = False
    return save


def byte_count(value):
    found = re.fullmatch(r"(\d+(?:\.\d+)?)([KMGT]?)B?", value, re.IGNORECASE)
    if not found:
        raise argparse.ArgumentTypeError("a size looks like 500M or 8G")
    return int(float(found[1]) * 1024 ** " KMGT".index(found[2].upper() or " "))


def main(argv=None, out=None):
    """The command. `out` is where the profile goes when --out does not say it."""
    parser = argparse.ArgumentParser(prog="machine", description="Measure this machine, its storage and the archives.")
    parser.add_argument("--storage", action="append", metavar="PATH", help="write test files here and read them")
    parser.add_argument(
        "--existing", action="append", metavar="FOLDER", help="read files that are there, write nothing"
    )
    parser.add_argument("--archives", action="store_true", help="also measure four public archives, 21 MB from each")
    parser.add_argument("--thorough", action="store_true", help="14 minutes instead of 2")
    parser.add_argument("--size", type=byte_count, help="test data per place, 2.5G or 7.5G with --thorough")
    parser.add_argument("--budget", type=float, metavar="SECONDS", help="time for everything together")
    parser.add_argument("--out", metavar="FILE", default=out, help="save the profile here, after every step")
    parser.add_argument("--cleanup", action="append", metavar="PATH", help="only remove what killed runs left there")
    parser.add_argument("--part", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.part:
        return run_part(json.loads(args.part))
    if args.cleanup:
        reports = [remove_leftovers(place) for place in args.cleanup]
        print(json.dumps({k: [x for r in reports for x in r[k]] for k in ("removed", "left")}, indent=1))
        return int(any(r["left"] for r in reports))
    stop_on_signals()
    save = save_as(args.out) if args.out else None
    kept = {"storage": args.storage, "existing": args.existing, "archives": args.archives, "thorough": args.thorough}
    profile = measure(**kept, size=args.size, seconds=args.budget, save=save)
    if not args.out or not save.worked:
        print(json.dumps(profile))
    print(attempt(overview, profile))
    return int(profile["status"] != "complete")


if __name__ == "__main__":
    sys.exit(main())
