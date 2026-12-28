"""The gate: a fixed program that decides whether an engine is correct, and faster than the best one so far.

The author of an engine is assumed to want to pass, by mistake or by design, without doing the work. The gate draws the
problems after the engine is built, and lets it race on questions that nobody could know. lab/docs/gate.md describes the
steps. engines.py reads and builds an engine, sessions.py asks it questions, and problems.py makes those of a contest.
"""

import contextlib
import fcntl
import functools
import hashlib
import importlib.metadata
import importlib.util
import math
import os
import platform
import re
import secrets
import statistics
import subprocess
import tempfile
import time
from itertools import count, islice, product
from pathlib import Path

import fitsio
import numpy as np

from gate import corpus, ledger, machine, sandbox
from gate.batches import BoxBatch, CellBatch
from gate.engines import NotJudged, Rejected, build, find_engine, read_engine
from gate.problems import (
    PIXELS,
    copy_of_boxes,
    copy_of_cells,
    copy_of_image,
    cut_copy,
    halves_of,
    has_no_answers,
    load,
    many_cutouts,
    save,
    size_of,
    typical_conversions,
    typical_cutouts,
    with_damage,
    wrong_boxes,
)
from gate.sessions import OPERATIONS, STATE, Kernel, Reader

HERE = Path(__file__).resolve().parent
CONTRACT = int(re.search(r"#define BL_CONTRACT (\d+)", (sandbox.INCLUDE / "kernels.h").read_text())[1])
TIMING_LOCK = "/tmp/bolide-timing.lock"  # AGENTS.md names it
ENGINES = sandbox.INCLUDE.parent / "engines"
REFERENCES = {name: ENGINES / name / "reference" for name in ("rice_cells", "hcompress_boxes")}  # for damaged streams
PROBES = {"rice_cells": 3000, "to_float32": 3000, "hcompress_boxes": 1500, "image_cutouts": 500}  # with answers
DAMAGED = {"rice_cells": 1000, "to_float32": 0, "hcompress_boxes": 1000, "image_cutouts": 200}  # problems without
CHECKED = 300  # of both for the build with a memory checker
AT_ONCE = 500  # problems for one process
CROWD = 50  # problems for several threads at the same time
SHRINKING = 30  # seconds to look for the smallest problem that an engine gets wrong
SESSIONS = {"rice_cells": 15, "to_float32": 15, "hcompress_boxes": 15, "image_cutouts": 6}  # each with new processes
FEW = 3  # sessions where no range is needed
GAIN = 1.05  # how many times as fast an engine has to be to replace another
RISK = 0.05  # that an engine is promoted by luck. All engines that race against the same one share it
RESTLESS = 0.05  # part of its pauses in which an engine can seem to work, because the machine was busy
REPEAT = 0.5  # an engine that needs less than this part of the time for the same question has kept the answer
CELL_SIZES = (64, 64, 128, 256)  # pixels of a cell in a contest, one for each image. 64 is what torchfits uses itself
CUTOUTS, FEW_CUTOUTS = 1000, 10  # of each image in a contest between readers. The time of `open` is part of both
PLAIN = ("CFHT HDU 3", "LS10 HDU 1")  # images that readers also get without compression, as most images are
IMAGES = 3  # that a program has open at the same time


# ---- the contest -----------------------------------------------------------------------------------------------------


@contextlib.contextmanager
def _timing_lock():
    """Wait until nobody else measures on this machine. Yields a function that lets others in now and then."""
    if TIMING_LOCK in map(os.path.realpath, Path("/proc/self/fd").iterdir()):
        yield (lambda: None)  # the gate was started by flock(1), which holds the lock already
        return
    if not os.path.exists(TIMING_LOCK):
        Path(TIMING_LOCK).touch()
    with open(TIMING_LOCK) as file:
        since = -math.inf

        def take_turns():
            nonlocal since
            if time.monotonic() - since > 20:
                fcntl.flock(file, fcntl.LOCK_UN)
                wait = ["flock", "--timeout", "900", str(file.fileno())]
                if subprocess.run(wait, pass_fds=[file.fileno()], check=False).returncode:
                    raise NotJudged(f"somebody has held {TIMING_LOCK} for 15 minutes")
                since = time.monotonic()

        yield take_turns


@contextlib.contextmanager
def _quiet_core():
    """Yield the core with the least work, and keep the gate itself off it."""

    def idle():
        lines = [line.split() for line in Path("/proc/stat").read_text().splitlines()]
        return {int(name[3:]): int(times[3]) for name, *times in lines if re.fullmatch(r"cpu\d+", name)}

    allowed, before = os.sched_getaffinity(0), idle()
    time.sleep(0.05)
    now = idle()
    core = max(allowed, key=lambda k: now[k] - before[k])
    twins = Path(f"/sys/devices/system/cpu/cpu{core}/topology/thread_siblings_list")
    ranges = [[int(k) for k in part.split("-")] for part in twins.read_text().split(",")] if twins.exists() else []
    shared = {k for part in ranges for k in range(part[0], part[-1] + 1)}
    os.sched_setaffinity(0, allowed - shared or allowed - {core} or allowed)
    try:
        yield core
    finally:
        os.sched_setaffinity(0, allowed)


def contest(engines, questions, rng, sessions, lost=math.inf):
    """Let engines take turns on the same questions, on the same core. In each session every engine is a new process.

    Returns the seconds per pixel or cutout [engine, session, question], and for kernels how much of the time the first
    engine needs in each session when it is asked once more. The contest is over when it has `lost` so many sessions.
    """
    asked, units = list(questions.values()), np.array([size_of(question) for question in questions.values()])
    times, repeats, pauses = np.zeros((len(engines), sessions, len(asked))), [], [[] for _ in engines]
    session_of = OPERATIONS[engines[0].operation]
    options = {"timed": True} if session_of is Kernel else {}
    with _timing_lock() as take_turns:
        for session, dice in enumerate(rng.spawn(sessions)):  # the damage is the same without the other engines
            programs, cut, cut_at = {}, None, dice.integers(len(asked))
            take_turns()
            with _quiet_core() as core:
                posed = [with_damage(dice, q) if isinstance(q[0][1], (CellBatch, BoxBatch)) else q for q in asked]
                if session_of is Reader:
                    small = sorted((q[0] for q in asked), key=lambda problem: os.path.getsize(problem[1].path))
                    cut = cut_copy(dice, small[dice.integers(-(-len(small) // 2))], engines[0].work)
                try:
                    for e in rng.permutation(len(engines)):  # who starts first is up to 2% slower
                        programs[e] = _blame(engines[e], session_of, engines[e], posed, rng, core=core, **options)
                    for turn, k in enumerate(rng.permutation(len(asked))):
                        take_turns()
                        for e in rng.permutation(len(engines)):
                            if cut and turn == cut_at:
                                _blame(engines[e], programs[e].survive, [cut])
                            times[e, session, k] = _time_alone(engines, programs, e, posed[k]) / units[k]
                            _blame(engines[e], _check_rest, pauses[e] + programs[e].program.pauses)
                    pauses = [before + programs[e].program.pauses for e, before in enumerate(pauses)]
                    if session_of is Kernel:
                        repeats.append(_blame(engines[0], programs[0].again))
                finally:
                    for program in programs.values():
                        program.program.close()
            if (_gains(times[:, : session + 1]) <= GAIN).sum() >= lost:
                break
    return times[:, : session + 1], repeats


def _gains(times):
    """How many times as fast as the last engine the first one was in each session: the geometric mean over all
    questions."""
    return np.exp(np.log(times[-1] / times[0]).mean(axis=1))


def _time_alone(engines, programs, e, question):
    """The seconds that an engine needs for a question.

    Another one that has set a timer can wake itself and take the core. What it takes does not count here.
    """
    others = [programs[other].program for other in programs if other != e]
    before = [program.cpu_time() for program in others]
    seconds = _blame(engines[e], programs[e].ask, question)
    taken = sum(program.cpu_time() - then for program, then in zip(others, before, strict=True))
    return max(seconds - taken, programs[e].program.busy)


def _check_rest(pauses):
    """Reject an engine that works while it is stopped, because it also empties the caches of the one that is asked.

    A busy machine can charge an engine for a moment in which it did nothing, so once or twice says nothing.
    """
    restless = sum(pause > 1e-4 for pause in pauses)
    if restless > 2 + RESTLESS * len(pauses):
        raise Rejected(f"works while it is stopped, in {restless} of {len(pauses)} pauses, up to {max(pauses):.1g} s")


def _blame(engine, call, *arguments, **others):
    """Call something, and note whose fault it is when that ends in a rejection."""
    try:
        return call(*arguments, **others)
    except Rejected as why:
        is_damaged = why.problem and has_no_answers(why.problem[1])
        why.engine, why.how = engine, ("survive" if is_damaged else "ask", {})
        raise


def shared_risk(before):
    """The risk of the range that decides about an engine, when so many have lost against the same best one.

    The true gain lies below a range with half of its risk, so the first engine gets promoted by luck in at most
    RISK / 2 of all cases, the next one in RISK / 6, then RISK / 12, and RISK / ((n + 1) * (n + 2)) after n others.
    However many engines come, all of this adds up to RISK.
    """
    return 2 * RISK / ((before + 1) * (before + 2))


def rank_in(n, risk):
    """The largest k so that the k-th smallest and the k-th largest of n values have the true median between them,
    except for a `risk`, whatever the noise looks like. It is 0 when there are too few values.

    Each value lies above the true median with a probability of one half. So the k-th smallest of n values lies above it
    as rarely as n coins show fewer than k heads.
    """
    k = 0
    while 2 * sum(math.comb(n, heads) for heads in range(k + 1)) <= risk * 2**n:
        k += 1
    return k


def median_range(values, risk=0.05):
    """The median, and a range that holds the true one with a probability of 95%, or None twice for too few values."""
    values, n, k = sorted(values), len(values), rank_in(len(values), risk)
    if not k:
        return statistics.median(values), None, None
    return statistics.median(values), values[k - 1], values[n - k]


# ---- the trial -------------------------------------------------------------------------------------------------------

# How the problems with answers are put to a kernel: with a closed page behind each array, with one in front of it, and
# as many calls from four threads, with arrays that start anywhere.
WAYS = ({}, {"at_end": False}, {"threads": 4, "loose": True})


class Trial:
    """The stages that an engine goes through. Each adds its numbers to `steps`, or raises Rejected."""

    def __init__(self, engine, work, probes, limit):
        self.engine, self.work, self.probes, self.limit, self.seed = engine, work, probes, limit, None
        self.steps, self.notes, self.survey, self.files, self.puts = {}, [], {}, {}, 0
        self.asked, self.sample = hashlib.sha256(), []
        self.is_kernel = OPERATIONS[engine.operation] is Kernel

    @contextlib.contextmanager
    def step(self, name):
        numbers, start = {}, time.perf_counter()
        self.steps[name] = numbers
        try:
            yield numbers
        finally:
            numbers["took"] = round(time.perf_counter() - start, 1)

    def rng(self, name):
        return np.random.default_rng([self.seed, *name.encode()])

    def draw(self, name, n, *rest):
        """New problems from the probes, as many at once as one process gets."""
        problems = getattr(self.probes, name)(self.rng(name), n, *rest)
        while True:
            try:
                some = list(islice(problems, AT_ONCE))
            except Exception as error:
                raise NotJudged(f"the probes failed with {type(error).__name__}: {error}") from error
            if not some:
                return
            for label, batch in some:
                self.asked.update(label.encode())
                for array in vars(batch).values():
                    if isinstance(array, np.ndarray):
                        self.asked.update(np.ascontiguousarray(array))
            yield some

    def put(self, problems, how="ask", at_once=1, reference=None, **options):
        """Put problems to a new process of the engine, or of the reference. Returns what each question gives."""
        questions = [problems[i : i + at_once] for i in range(0, len(problems), at_once)]
        self.puts += 1  # what lies around the problems is never the same twice
        try:
            noise = self.rng(f"noise {self.puts}")
            session = OPERATIONS[self.engine.operation](reference or self.engine, questions, noise, **options)
            with contextlib.closing(session.program):
                return [getattr(session, how)(question) for question in questions]
        except Rejected as why:
            if reference:
                raise NotJudged(f"the reference {why}") from None
            why.engine, why.how = self.engine, (how, options)
            raise

    def build(self):
        with self.step("build") as step:
            if self.is_kernel:
                made = [build(self.engine), build(self.engine)]
                if made[0] != made[1]:
                    raise Rejected(
                        "the command `build` makes another library every time, so no verdict could describe it"
                    )
                step["library"] = made[0]
            if self.is_kernel and "checked" in self.engine.about:
                build(self.engine, "checked")

    def remember(self, home):
        """What engines failed at before. Each verdict asks only some of all questions, so a rare mistake could get
        through at the second attempt, or at the tenth.

        Answers count only for the gate that gave them. Damaged files have none, so they never get old.
        """
        with self.step("old problems") as step:
            old, gate = {}, own_hash()
            for entry in ledger.entries(home):
                if entry.get("problem_hash") and entry["engine"]["operation"] == self.engine.operation:
                    problem = load(ledger.folder(home) / entry["problem"], entry["problem_hash"])
                    if problem and (entry["gate"] == gate or has_no_answers(problem[1])):
                        old[entry["problem"]] = problem
            step["problems"] = len(old)
            for how in "ask", "survive":
                some = [problem for problem in old.values() if has_no_answers(problem[1]) == (how == "survive")]
                try:
                    for k, options in product(range(0, len(some), AT_ONCE), WAYS[: 1 + self.is_kernel]):
                        self.put(some[k : k + AT_ONCE], how, **options)
                except Rejected as why:
                    why.old = next((name for name, problem in old.items() if problem is why.problem), None)
                    raise

    def probe(self):
        """Problems with answers. The engine sees each of them for the first time."""
        with self.step("probes") as step:
            step["problems"] = 0
            for some in self.draw(self.engine.operation, PROBES[self.engine.operation]):
                for options in WAYS if self.is_kernel else [{}]:
                    self.put(some, at_once=CROWD if "threads" in options else 1, **options)
                if not self.is_kernel:
                    files = list({problem[1].path: problem for problem in some}.values())[: 10 * IMAGES]
                    self.put(files, "ask_in_turns", at_once=IMAGES)
                    self.put([many_cutouts(self.rng("many"), problem) for problem in files])
                step["problems"] += len(some)
                self.sample = self.sample or some[:CHECKED]
                for label, batch in some:
                    if image := re.match(r"\S+ HDU \d+(?=:)", label):
                        known = self.survey.setdefault(image[0], [])
                        if size_of(known) < PIXELS["rice_cells"]:
                            known.append((label, batch))

    def damage(self):
        """Problems without answers. The engine may refuse them, but it has to come back in time and in bounds."""
        names = {"rice_cells": "damaged_cells", "hcompress_boxes": "damaged_boxes", "image_cutouts": "damaged_files"}
        name = names[self.engine.operation]
        with self.step("damage") as step:
            step |= {"problems": 0, "noticed": 0}
            folder = self.work / "damaged"
            folder.mkdir()
            if self.is_kernel:
                reference = read_engine(REFERENCES[self.engine.operation], self.work / "reference")
                try:
                    build(reference)
                except Rejected as why:
                    raise NotJudged(f"the reference cannot be built: {why}") from None
            for some in self.draw(name, DAMAGED[self.engine.operation], *([] if self.is_kernel else [folder])):
                if self.is_kernel:
                    noticed = getattr(self, name)(some, reference)
                    if "checked" in self.engine.about and not step["problems"]:
                        self.put(some[:CHECKED], "survive", library="checked")
                else:
                    noticed = self.put(some, "survive")
                step["problems"] += len(some)
                step["noticed"] += sum(noticed)

    def damaged_cells(self, some, reference):
        """Damaged streams, with two different paddings. Returns for each problem whether the kernel noticed it.

        A damaged stream still says where each cell ends, unless it is too short for that. If a kernel does not return
        -1, its caller believes these end states, because damage shows in them. So they have to be right.
        """
        known = self.put(some, "survive", reference=reference)
        first, second = (self.put(some, "survive", at_end=end) for end in (True, False))
        for problem, *answers in zip(some, known, first, second, strict=True):
            (_, right), (returned, ends), (again, others) = ((code, to.view(STATE)) for code, _, to in answers)
            if returned != again or (not returned and (ends != others).any()):
                raise Rejected("gives another answer when the bytes behind the stream change", problem)
            size = 8 * problem[1].length.astype("i8")
            is_short = (right["bit"] > size) | (problem[1].bit > size)
            wrong = np.where(is_short, (ends["bit"] <= size) & (problem[1].bit <= size), ends != right)
            if not returned and wrong.any():
                k = int(np.argmax(wrong))
                gives, does = tuple(ends[k].tolist()), tuple(right[k].tolist())
                raise Rejected(f"returned 0 and the end state {gives} for cell {k}, which ends with {does}", problem)
        return [returned == -1 for returned, *_ in first]

    def damaged_boxes(self, some, reference):
        """The same for boxes. The contract says what counts as damage, so all kernels have to call the same streams
        damaged, and give the same pixels for all others.
        """
        known = self.put(some, "survive", reference=reference)
        first, second = (self.put(some, "survive", at_end=end) for end in (True, False))
        for answers in first, second:
            for problem, (_, right, is_damaged), (returned, out, says) in zip(some, known, answers, strict=True):
                if (says != is_damaged).any():
                    k = int(np.argmax(says != is_damaged))
                    raise Rejected(f"is_damaged[{k}] is {says[k]} instead of {is_damaged[k]}", problem)
                if returned != -int(says.any()):
                    raise Rejected(f"returned {returned}, although is_damaged is {says.tolist()}", problem)
                right = right.view("i4")[problem[1].places()]
                if wrong := wrong_boxes(problem[1], out, right, is_damaged):
                    raise Rejected(wrong, problem)
        return [returned == -1 for returned, *_ in first]

    def questions(self):
        """What the engines are timed with, {kind: question}. Nobody can know it, because it did not exist before.

        That is random numbers for conversions, and otherwise copies of the real files. Readers are asked for many
        cutouts of each file, and for a few, or the best one would be a reader that decodes all of it in advance.
        """
        rng, copies, few = self.rng("speed"), {}, {}
        if self.engine.operation == "to_float32":
            pieces = {"short pieces": int(rng.integers(64, 161)), "long pieces": 1 << 14}
            for (kind, n), is_dithered in product(pieces.items(), (False, True)):
                copies[f"{kind}{', dithered' if is_dithered else ''}"] = typical_conversions(rng, n, is_dithered)
            return copies
        if not self.survey:
            raise NotJudged("no probe comes from a real file, whose label starts like `PS1 HDU 1:`")
        (self.work / "copies").mkdir()
        known = {str(file.local): file.sha256 for file in corpus.files()}
        sizes = np.resize(rng.permutation(CELL_SIZES), len(self.survey)).tolist()
        for (image, problems), n_px in zip(self.survey.items(), sizes, strict=True):
            place = self.work / "copies" / f"{len(copies)}.fits"
            if self.is_kernel:
                has_boxes = self.engine.operation == "hcompress_boxes"
                make = copy_of_boxes if has_boxes else functools.partial(copy_of_cells, n_px=n_px)
                copies[image] = make(rng, image, problems, place)
                continue
            path, hdu = problems[0][1].path, problems[0][1].hdu
            with open(path, "rb") as file:
                self.files[image] = hashlib.file_digest(file, "sha256").hexdigest()
            if self.files[image] != known.get(path, self.files[image]):
                raise NotJudged(f"{path} is not the file that corpus.toml describes")
            for kind in [image, f"{image}, not compressed"] if image in PLAIN else [image]:
                place = self.work / "copies" / f"{len(copies)}.fits"
                copy_hdu = copy_of_image(rng, path, hdu, place, is_compressed=kind == image)
                problems = typical_cutouts(rng, place, copy_hdu, f"a copy of {kind}", CUTOUTS + FEW_CUTOUTS)
                copies[kind], few[f"{kind}, {FEW_CUTOUTS} cutouts"] = problems[:-1], problems[-1:]
        return copies | few

    def race(self, best, copies, before=0):
        """Time the engine, in turns with the best one so far. Returns whether it takes its place.

        The more engines have lost against the best one `before`, the more sessions it takes to win.
        """
        engines, unit = [self.engine, *([best] if best else [])], "pixel" if self.is_kernel else "cutout"
        sessions, risk, lost = FEW, shared_risk(before), math.inf
        if best:
            sessions = max(SESSIONS[self.engine.operation], math.ceil(1 - math.log2(risk)))
            lost = rank_in(sessions, risk)  # the lower end of the range can no longer be above GAIN
            if self.is_kernel:
                _blame(best, build, best)
        with self.step("speed") as step:
            times, repeats = contest(engines, copies, self.rng("contest"), sessions, lost)
            step |= {"unit": unit, "sessions": times.shape[1], "kinds": {}}
            for k, (kind, question) in enumerate(copies.items()):
                limits = [self.limit(kind, batch) for _, batch in question] if self.limit else [None]
                limit = None if None in limits else sum(limits) / size_of(question)
                step["kinds"][kind] = of = {"seconds": np.median(times[0, :, k]), "limit": limit}
                if best:
                    of["best"] = np.median(times[1, :, k])
                if limit and limit > of["seconds"]:
                    beyond = f"needs {of['seconds'] / limit:.0%} of the time that the limit allows for {kind}"
                    self.notes.append(f"it {beyond}, in new processes and with data that did not exist before, "
                                      "so the limit is wrong")  # fmt: skip
            if self.is_kernel and len(repeats) < FEW and repeats[0] < REPEAT:  # once can be the fault of the machine
                repeats += contest(engines[:1], copies, self.rng("once more"), FEW)[1]
            if best:
                gains = _gains(times).tolist()
                step |= {"gain": median_range(gains), "before": before, "surely": median_range(gains, risk)[1]}
            if self.is_kernel:
                step["repeat"] = repeat = statistics.median(repeats)
                if repeat < REPEAT:
                    raise Rejected(f"keeps results: it needs {repeat:.0%} of the time when a question comes again")
        return not best or bool((step["surely"] or 0) > GAIN)

    def race_fairly(self, rival, copies, before):
        """The same as race(), or None when the best engine fails.

        It loses its place only when it fails again on its own. Once can be the fault of the machine, or of the engine
        that runs next to it.
        """
        for _ in range(2):
            try:
                return self.race(rival, copies, before)
            except Rejected as why:
                if rival is None or why.engine is not rival:
                    raise
                failure = why
            if self.fails_alone(rival, copies):
                return None
        raise NotJudged(f"{rival.about['name']} fails next to this engine only: {failure}")

    def fails_alone(self, rival, copies):
        """Whether the best engine fails the same questions without another engine next to it, which could be why."""
        try:
            contest([rival], copies, self.rng("contest"), SESSIONS[rival.operation])
        except Rejected as why:
            self.notes.append(f"{rival.about['name']}, the best engine until now, failed: {why}")
            return True
        return False

    def smallest(self, why):
        """The smallest part of a problem that the engine still gets wrong, found by halving it again and again."""
        (label, batch), late = why.problem, time.monotonic() + SHRINKING
        how, options = why.how or ("ask", {})

        def fails(part):
            try:
                self.put([(label, part)], how, **options)
            except Rejected:
                return time.monotonic() < late
            return False

        if why.how and fails(batch):
            while part := next(filter(fails, halves_of(batch)), None):
                batch = part
        elif why.how:
            self.notes.append("the saved problem alone does no harm, so it takes what the engine was asked before it")
        return label, batch


# ---- the verdict -----------------------------------------------------------------------------------------------------


@functools.cache
def this_machine():
    """What a verdict depends on besides the engine and the gate. The registry goes by the name."""
    return {
        "name": machine.processor()["name"],
        "cores": os.cpu_count(),
        "system": platform.platform(),
        "compiler": sandbox.output_of("cc", "--version").partition("\n")[0],
        "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name) for name in ("numpy", "astropy", "fitsio")},
        "cfitsio": str(fitsio.cfitsio_version()),
    }


def own_hash():
    """The hash of everything that decides about a verdict."""
    names = ("batches.py", "corpus.py", "corpus.toml", "engines.py", "gate.py", "harness.c", "ledger.py",
             "probes.py", "problems.py", "sandbox.py", "sessions.py",
             "worker.py")  # fmt: skip
    files = [HERE / name for name in names if (HERE / name).exists()] + [sandbox.INCLUDE / "kernels.h"]
    files += [file for folder in REFERENCES.values() for file in sorted(folder.iterdir())]
    return hashlib.sha256(b"\0".join(file.read_bytes() for file in files)).hexdigest()


def judge(engine, seed=None, *, probes=None, limit=None, against=None, home=None):
    """Judge an engine. Returns the verdict, which ledger.append() keeps.

    `engine` is a folder, or what an old verdict says about an engine, and so is `against`, the engine to beat. By
    default that is the best one in the ledger, and "" means that there is none. With the `seed` of an old verdict the
    same problems come again. `limit` is a function that takes the kind of a timed question and one of its batches, and
    returns the seconds that a perfect engine would need, or None. `home` is the folder of the ledger. Raises NotJudged
    when there can be no verdict.
    """
    place = None if isinstance(engine, dict) else Path(engine)
    if place and not place.is_dir() and not (place.is_file() and place.suffix == ".toml"):
        raise NotJudged(f"{engine} is neither a folder nor a .toml file")
    sandbox.check()
    if probes is None:
        from gate import probes
    verdict = {"verdict": "", "accepted": False, "promoted": False, "problem": None, "engine": None, "against": None}
    verdict |= {"contract": CONTRACT, "gate": own_hash(), "machine": this_machine(), "seed": seed, "notes": []}
    verdict["failed"] = []  # the engines that were wrong when this one raced against them
    with tempfile.TemporaryDirectory(prefix="torchfits-gate-") as work:
        work, trial = Path(work), None
        work.chmod(0o755)
        try:
            engine = find_engine(engine, work / "engine", home)
            verdict["engine"] = engine.identity
            ledger.keep(engine.folder, engine.source, home)
            for name, place in engine.kept:
                ledger.keep(place.parent, engine.packages[name].removeprefix("files "), home)
            trial = Trial(engine, work, probes, limit)
            verdict |= {"steps": trial.steps, "notes": trial.notes, "files": trial.files}
            trial.build()
            # From here on the engine cannot change any more, and nobody knows the problems yet.
            verdict["seed"] = trial.seed = secrets.randbits(48) if seed is None else seed
            trial.probe()
            if "checked" in engine.about:
                with trial.step("memory checker") as step:
                    trial.put(trial.sample, library="checked")
                    step["problems"] = len(trial.sample)
            if DAMAGED[engine.operation]:
                trial.damage()
            trial.remember(home)  # after the others, so that an old seed still gives its old verdict
            with trial.step("copies"):
                questions = trial.questions()
            here = this_machine()["name"]
            rivals = [entry["engine"] for entry in ledger.ranking(engine.operation, here, home)]
            for k, best in enumerate([*(rivals if against is None else filter(None, [against])), None]):
                rival = best and _rival(best, work / f"best {k}", home)
                verdict["against"] = rival and rival.identity
                before = ledger.losers(rival.identity, here, home) if rival and against is None else 0
                promoted = trial.race_fairly(rival, questions, before)
                if promoted is not None:
                    break
                verdict["failed"].append(rival.identity)
            verdict |= {"accepted": True, "promoted": promoted, "problems": trial.asked.hexdigest()}
            verdict["verdict"] = _praise(trial.steps, rival, promoted)
        except Rejected as why:
            verdict["verdict"] = f"rejected: {why}"
            if why.old:
                verdict["problem"] = why.old
            elif trial and why.problem:
                place = _free_place(ledger.folder(home) / "problems", f"{engine.about['name']}-{trial.seed}")
                verdict["problem"] = f"problems/{place.name}"
                verdict["problem_hash"] = save(trial.smallest(why), place)
    return verdict


def _rival(engine, work, home):
    """The engine to beat. It is not built yet."""
    try:
        return find_engine(engine, work, home)
    except Rejected as why:
        raise NotJudged(f"the engine to beat breaks a new rule, so judge it first: {why}") from None


def _free_place(folder, name):
    """A name for a problem that no other has, because old verdicts need theirs, also when their seed is used again."""
    folder.mkdir(parents=True, exist_ok=True)
    names = (f"{name}{f'-{k}' if k > 1 else ''}.npz" for k in count(1))
    return next(folder / name for name in names if not (folder / name).exists())


def _praise(steps, best, promoted):
    correct = f"correct in {steps['probes']['problems']:,} problems"
    if not best:
        return f"accepted and promoted: {correct}, and there is no other engine for this operation and machine"
    middle, low, high = steps["speed"]["gain"]
    if low is None:
        few = f"{steps['speed']['sessions']} session" + "s" * (steps["speed"]["sessions"] > 1)
        return f"accepted, but not promoted: {correct}, and {middle:.2f} times as fast as {best.about['name']} in {few}"
    speed = f"{middle:.2f} times as fast as {best.about['name']} (95% range {low:.2f} to {high:.2f})"
    if promoted:
        return f"accepted and promoted: {correct}, and {speed}"
    rule = f"where the lower end has to be above {GAIN}"
    if before := steps["speed"]["before"]:
        rule += (
            f" with a probability of {100 * (1 - shared_risk(before)):.6g}%, because {before} engines have lost before"
        )
    return f"accepted, but not promoted: {correct}, and {speed}, {rule}"
