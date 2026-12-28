"""Runs programs that can reach nothing but their inputs, and that can work only while the clock runs.

bubblewrap gives a program an empty file system with the system's tools and libraries, which are read-only, and with
what the caller adds. There is no network, no environment and no view of other processes. harness.c then sets the
limits and gives up the user and dangerous system calls, before the program starts. When any of this does not work on a
machine, nothing is run there at all.
"""

import atexit
import contextlib
import fcntl
import functools
import json
import math
import mmap
import os
import random
import select
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

MB, GB = 1 << 20, 1 << 30
PAGE = mmap.PAGESIZE
HERE = Path(__file__).resolve().parent
INCLUDE = HERE.parents[1] / "rust/tiles/include"  # kernels.h
NOBODY = 65534  # the user in the sandbox, when it cannot be a user of its own
USERS = range(61184, 65520)  # numbers that systemd, too, gives to users who exist for a moment
PATH = "/usr/local/bin:/usr/bin:/bin:/rust/bin"
OUTPUT = "/tmp/output"  # where a program that is run once leaves its result
KILLED = "something has killed a program, as happens when the machine has no memory or no room on its disk left."
F_ADD_SEALS, F_SEAL_SEAL, F_SEAL_SHRINK, F_SEAL_GROW = 1033, 1, 2, 4  # from <linux/fcntl.h>

# Libraries start as many threads as there are cores, unless they are told not to.
ONE_THREAD = {f"{library}_NUM_THREADS": "1" for library in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "RAYON", "TORCHFITS")}


class Unavailable(RuntimeError):
    """This machine cannot run anything safely, so nothing can be judged."""


class Ended(Exception):
    """A program crashed, hung, or broke a rule. `signal` is what ended it, and `printed` the last that it printed."""

    def __init__(self, how, number=None, printed=""):
        super().__init__(how)
        self.signal, self.printed = number, printed


def output_of(*command):
    """What a program of this machine prints, or nothing when it fails or is not there."""
    if not shutil.which(command[0]):
        return ""
    done = subprocess.run(command, cwd="/", capture_output=True, text=True, check=False)
    return done.stdout.strip() if done.returncode == 0 else ""


# ---- the command that starts a program in the sandbox ----------------------------------------------------------------


@functools.cache
def _folder():
    folder = Path(tempfile.mkdtemp(prefix="torchfits-sandbox-"))
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    return folder


@functools.cache
def _harness():
    """harness.c as a program. It is part of the gate, so it is built outside the sandbox."""
    compiler = next(filter(None, map(shutil.which, ("cc", "gcc", "clang"))), None)
    if compiler is None:
        raise Unavailable("the gate needs a C compiler")
    program = _folder() / "harness"
    flags = ["-std=c17", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread", f"-I{INCLUDE}"]
    command = [compiler, *flags, "-o", program, HERE / "harness.c", "-ldl"]
    built = subprocess.run(command, capture_output=True, text=True, check=False)
    if built.returncode:
        raise Unavailable(f"harness.c does not compile here: {built.stderr}")
    program.chmod(0o755)
    return program


@functools.cache
def _rust():
    """The folder of the Rust toolchain, which often lies in a home folder that the sandbox does not show."""
    return output_of("rustc", "--print", "sysroot")


def _programs(command):
    """The folders of the programs that a command names, and their places in the sandbox, when they lie outside /usr.

    So a compiler only has to be on the PATH, wherever it comes from. Its folder has to hold everything that it needs.
    """
    words = " ".join(map(str, command)).split()
    found = {word: shutil.which(word) for word in words if "/" not in word}
    folders = {word: os.path.dirname(os.path.realpath(path)) for word, path in found.items() if path}
    return {f"/programs/{word}": folder for word, folder in folders.items() if not folder.startswith("/usr/")}


def _is_privileged():
    """Whether this process may make namespaces itself. Otherwise bubblewrap makes a user namespace first."""
    rights = next(line for line in Path("/proc/self/status").read_text().splitlines() if line.startswith("CapEff"))
    return os.geteuid() == 0 and bool(int(rights.split()[1], 16) >> 21 & 1)  # CAP_SYS_ADMIN


def _command(program, shown, *, memory, file_size, room=0, proc=False, children=False, shuffle=True, core=-1):
    """The full command. `shown` maps places in the sandbox to files and folders here, which it can only read.

    `room` is the space in /tmp in bytes, which is the only place that a program can write to.
    """
    if not shutil.which("bwrap"):
        raise Unavailable("the gate needs bubblewrap, the program `bwrap`")
    command = ["bwrap", "--unshare-ipc", "--unshare-pid", "--unshare-net", "--unshare-uts", "--unshare-cgroup-try"]
    command += ["--die-with-parent", "--new-session", "--cap-drop", "ALL"]
    if _is_privileged():
        user = random.choice(USERS)  # harness.c becomes this user. Limits count per user, so nobody else may have it
        command += ["--cap-add", "CAP_SETUID", "--cap-add", "CAP_SETGID"]
    else:
        user = 0  # it stays who it is, and looks like nobody from the inside
        command += ["--unshare-user", "--uid", str(NOBODY), "--gid", str(NOBODY)]
    command += ["--ro-bind", "/usr", "/usr"]
    for place in map(Path, ("/bin", "/lib", "/lib32", "/lib64", "/sbin")):
        if place.is_symlink():
            command += ["--symlink", os.readlink(place), place]
        elif place.exists():
            command += ["--ro-bind", place, place]
    if proc:
        command += ["--proc", "/proc"]
    if room:
        command += ["--perms", "1777", "--size", int(room), "--tmpfs", "/tmp"]
    devices = ("/dev/null", "/dev/urandom")  # not /dev/zero, which gives memory that no process seems to own
    system = {place: place for place in ("/etc/ld.so.cache", "/etc/alternatives", *devices) if os.path.exists(place)}
    for place, source in {**system, "/harness": _harness(), **shown}.items():
        for parent in list(Path(place).parents)[-2::-1]:
            command += ["--perms", "0755", "--dir", parent]
        command += ["--dev-bind" if place in devices else "--ro-bind", source, place]
    command += ["--remount-ro", "/"]
    limits = [user, core, memory, file_size, int(children), int(shuffle)]
    return [str(part) for part in (*command, "/harness", "enter", *limits, *program)]


def _start(command, **options):
    environment = {"PATH": PATH, "LANG": "C.UTF-8", "HOME": "/tmp", **ONE_THREAD, **options.pop("environment", {})}
    process = subprocess.Popen(command, env=environment, cwd="/", **options)
    with contextlib.suppress(OSError):  # when memory runs out, this is what should go first
        Path(f"/proc/{process.pid}/oom_score_adj").write_text("1000")
    return process


def plain(text, most=1500):
    """The end of what a program said, without anything that could act on a terminal."""
    lines = text[-most:].splitlines()
    return "\n".join("".join(c if c.isprintable() else " " for c in line).rstrip() for line in lines).strip()


def tail(file, most=1500):
    """The end of what a program printed into a file."""
    size = file.seek(0, os.SEEK_END)
    file.seek(max(0, size - most))
    return plain(file.read().decode(errors="replace"))


def name_of(number):
    """The name of a signal. An engine can report any number."""
    return signal.Signals(number).name if number in set(signal.Signals) else f"signal {number}"


# ---- programs that run once ------------------------------------------------------------------------------------------


def run(program, shown, result=None, *, seconds, room=512 * MB, file_size=256 * MB, folder="/", environment=()):
    """Run a program to its end, and copy the file that it leaves at OUTPUT to the path `result`.

    Returns the exit code, what the program printed, and the seconds it took. `result` is empty when there is no such
    file. The program can start others, as compilers do. Raises Ended when it takes too long, and Unavailable when this
    machine has no memory or no room on its disk left.
    """
    programs = _programs(program)
    if _rust():
        shown = {"/rust": _rust(), **shown}
    script = 'cd "$1"; shift; "$@" >&2'
    if result is not None:
        script += f"; if test -f {OUTPUT}; then cat {OUTPUT} || kill -KILL $$; fi"
    program = ["/bin/sh", "-ec", script, "sh", folder, *program]
    limits = {"memory": 8 * GB, "file_size": file_size, "room": room, "proc": True, "children": True}
    with open(result or os.devnull, "wb") as output, tempfile.TemporaryFile() as printed:
        start = time.perf_counter()
        options = {"stdin": subprocess.DEVNULL, "stdout": output, "stderr": printed}
        options["environment"] = {"PATH": ":".join([PATH, *programs]), **dict(environment)}
        process = _start(_command(program, {**programs, **shown}, **limits), **options)
        try:
            code = process.wait(seconds)
        except subprocess.TimeoutExpired:
            raise Ended(f"was not done after {seconds} s") from None
        finally:
            process.kill()
            process.wait()
        if code == 128 + signal.SIGKILL:
            raise Unavailable(f"{KILLED} {tail(printed)}")
        return code, tail(printed), time.perf_counter() - start


def check():
    """Raise Unavailable unless a program in the sandbox is as confined as this module says."""
    script = f"""
    hole() {{ echo "the sandbox has a hole here: $1"; exit 1; }}
    test $(id -u) -ge {USERS[0]} || hole "the user is $(id -u)"
    for file in /leak /dev/leak /usr/leak; do touch $file 2>&- && hole "$file can be written"; done
    for file in /etc/passwd {_folder()}; do test -e $file && hole "$file can be seen"; done
    test $(grep -c : /proc/net/dev) -le 1 || hole "there is a network"
    test $(ls -d /proc/[0-9]* | wc -l) -lt 9 || hole "other processes can be seen"
    """
    code, printed, _ = run(["/bin/sh", "-c", script + "exit 0"], {}, seconds=30)
    if code:
        switch = Path("/proc/sys/kernel/apparmor_restrict_unprivileged_userns")
        if "bwrap" in printed and switch.exists() and switch.read_text().strip() == "1":
            printed += f". Run the gate as root, or first `sudo sysctl kernel.{switch.name}=0`"
        raise Unavailable(f"bubblewrap does not work here: {printed or f'exit code {code}'}")


# ---- programs that answer questions ----------------------------------------------------------------------------------


class Program:
    """A program that answers questions, one line each, and that can work only while the clock runs.

    It is stopped as soon as it has answered, and goes on when the next question is asked. The clock runs from before
    the program can see the question until its answer is here. The CPU time that it takes at any other moment is added,
    even when it finds a way to wake itself. So whatever it does, it does on the clock. After `most` seconds on the
    clock it is ended.
    """

    def __init__(self, program, shown, *, descriptors=(), environment=(), seconds=60, most=math.inf, **limits):
        self._printed = tempfile.TemporaryFile()
        about, tell = os.pipe()
        command = _command(program, shown, **limits)
        command[1:1] = ["--info-fd", str(tell)]
        pipes = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "stderr": self._printed, "bufsize": 0}
        self._process = _start(command, pass_fds=[tell, *descriptors], environment=dict(environment), **pipes)
        os.close(tell)
        self._pid = self._handle = self._cpu = self._clerk = None
        self._left = most
        self.busy = 0.0  # CPU seconds that the last answer took
        self.pauses = []  # CPU seconds that it worked before each question, although it was stopped
        try:
            with open(about) as information:
                text = information.read()
            self.first = self._listen(seconds)  # what it says when it is ready
            # The program is the only child of the first process that bubblewrap starts.
            parent = json.loads(text)["child-pid"]
            self._pid = int(Path(f"/proc/{parent}/task/{parent}/children").read_text().split()[0])
            self._handle = os.pidfd_open(self._pid)
            self._freeze()
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        for process in filter(None, (self._clerk, self._process)):  # bubblewrap takes everything in the sandbox with it
            process.kill()
            process.wait()
            process.stdin.close()
            process.stdout.close()
        if self._handle is not None:
            os.close(self._handle)
            self._handle = None

    def employ(self, core, *arguments, descriptors):
        """Let a clerk pose the questions from now on, which is harness.c in its third role, outside the sandbox."""
        pipes = self._process.stdin.fileno(), self._process.stdout.fileno()
        command = [str(part) for part in (_harness(), "time", *arguments, *descriptors, *pipes)]
        options = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "bufsize": 0, "env": {}}
        self._clerk = subprocess.Popen(command, pass_fds=[*descriptors, *pipes], **options)
        os.sched_setaffinity(self._clerk.pid, {core})
        self._listen(60)  # until it is ready, or it would take time from the first question

    def ask(self, question, seconds):
        """The answer to a question, and the seconds it took."""
        if select.select([self._process.stdout], [], [], 0)[0]:
            self._listen(0)  # raises when the program has ended
            raise Ended("answered before it was asked")
        before, start = self._cpu, time.perf_counter()
        elapsed = self.cpu_time() - before
        self.pauses.append(elapsed)
        with contextlib.suppress(BrokenPipeError, ProcessLookupError):
            signal.pidfd_send_signal(self._handle, signal.SIGCONT)
            os.write((self._clerk or self._process).stdin.fileno(), question.encode() + b"\n")
        answer = self._listen(seconds)
        elapsed, then = elapsed + time.perf_counter() - start, self.cpu_time()
        self._freeze()
        elapsed += self._cpu - then
        self.busy, self._left = self._cpu - before, self._left - elapsed
        if self._left < 0:
            raise Ended("took too long for all its questions together")
        return answer, elapsed

    def _listen(self, seconds):
        """The next line from the program, or from its clerk."""
        output = (self._clerk or self._process).stdout.fileno()
        if not select.select([output], [], [], seconds)[0]:
            raise Ended(f"gave no answer within {seconds:g} s", printed=self.printed)
        line = os.read(output, 1 << 16)
        if line.endswith(b"\n") and line.count(b"\n") == 1:
            return line[:-1].decode(errors="replace")
        why = self._clerk.wait(10) if self._clerk else 1
        if why not in (1, 2):  # as in harness.c
            raise Unavailable("the clerk cannot work on this machine")
        if line or why == 2:
            raise Ended("gave more than one answer", printed=self.printed)
        try:
            code = self._process.wait(10)
        except subprocess.TimeoutExpired:
            raise Ended("closed its output", printed=self.printed) from None
        if code == 128 + signal.SIGKILL:
            raise Unavailable(KILLED)
        if code > 128:
            raise Ended(f"crashed with {name_of(code - 128)}", code - 128, self.printed)
        raise Ended(f"ended with exit code {code}", printed=self.printed)

    def _freeze(self):
        """Stop the program, and wait until every thread has left the processor."""
        with contextlib.suppress(ProcessLookupError):
            signal.pidfd_send_signal(self._handle, signal.SIGSTOP)
        late, before = time.monotonic() + 5, None
        while True:
            is_stopped, self._cpu = self._is_stopped(), self.cpu_time()
            # A thread counts as stopped a moment before it is, and the CPU clock runs until then.
            if is_stopped and self._cpu == before:
                return
            if time.monotonic() > late:
                raise Ended("could not be stopped")
            before = self._cpu if is_stopped else None
            os.sched_yield()

    def _is_stopped(self):
        process = Path(f"/proc/{self._pid}")
        try:
            state, *about = (process / "stat").read_text().rpartition(")")[2].split()
            states = {state}
            if about[16] != "1":  # the number of threads
                states = {(t / "stat").read_text().rpartition(")")[2].split()[0] for t in (process / "task").iterdir()}
        except (FileNotFoundError, ProcessLookupError):
            return not process.exists()  # it has ended, or one of its threads has
        return states <= set("TZX")

    def cpu_time(self):
        """CPU seconds of all threads of the program, those that have ended included. The program cannot change it."""
        try:
            return time.clock_gettime(~self._pid << 3 | 2)  # the clock of another process, <linux/posix-timers.h>
        except OSError:
            return self._cpu  # it has ended

    @property
    def memory(self):
        """Bytes that the program takes: all of them, and those that belong to no file."""
        lines = [line.split() for line in Path(f"/proc/{self._pid}/status").read_text().splitlines()]
        size = {name: 1024 * int(rest[0]) for name, *rest in lines if rest[1:] == ["kB"]}
        elsewhere = size["VmSwap:"] + size.get("HugetlbPages:", 0)
        return np.array([size["VmRSS:"], size["RssAnon:"]]) + elsewhere

    @property
    def printed(self):
        return tail(self._printed)


# ---- memory that the gate and a program share ------------------------------------------------------------------------


class Shared:
    """Memory that the gate shares with a program, cut into slots with a closed page before and after each of them.

    `bytes` is the gate's view of it, in which every page is open, and `slots` are slices of that. harness.c closes the
    pages for a kernel. `address` is where the kernel finds the first byte.
    """

    def __init__(self, sizes, address=0):
        self.address, self.slots, end = address, [], PAGE
        for size in sizes:
            room = max(1, -(-size // PAGE)) * PAGE
            self.slots.append(slice(end, end + room))
            end += room + PAGE
        self.closed = [address, *(address + slot.stop for slot in self.slots)]
        self.descriptor = os.memfd_create("torchfits", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
        os.ftruncate(self.descriptor, end)
        # Nobody can make it smaller, which would crash the gate when it looks at the answers.
        fcntl.fcntl(self.descriptor, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL)
        self.read_only = os.open(f"/proc/self/fd/{self.descriptor}", os.O_RDONLY)
        self.bytes = np.frombuffer(mmap.mmap(self.descriptor, end), np.uint8)

    def close(self):
        os.close(self.descriptor)
        os.close(self.read_only)
