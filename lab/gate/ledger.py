"""Every verdict of the gate, in a file that only grows.

ledger.jsonl has one JSON object per line. Each line holds the hash of the line before it, so whoever changes the past
has to change every line since, and the hash of the last line shows it. Next to it lie the sources of every engine that
was judged, by their hash, and the problems that engines failed at.
"""

import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

START = "0" * 64  # what the first line has in place of a hash


class Broken(Exception):
    """The ledger is not what the gate has written."""


class Outdated(Exception):
    """An engine cannot take the first place, because it has not raced against the engine that is there now."""


def folder(home=None):
    """Where the ledger lies: $TORCHFITS_LEDGER, or the folder `lab/ledger` of this repository."""
    return Path(home or os.environ.get("TORCHFITS_LEDGER") or Path(__file__).resolve().parents[1] / "ledger")


def _hash(entry):
    """The hash of a line, over everything in it but the hash itself."""
    content = {name: value for name, value in entry.items() if name != "hash"}
    return hashlib.sha256(json.dumps(content, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def append(verdict, home=None):
    """Add a verdict. Returns the line as it stands in the ledger.

    Raises Outdated when it promotes an engine that has not raced against the one that is first now, because another
    gate has promoted that one since, or found out that its rival is wrong.
    """
    place = folder(home)
    place.mkdir(parents=True, exist_ok=True)
    with _locked(place):
        found = entries(home)
        if verdict["promoted"]:
            first = _ranking([*found, {**verdict, "promoted": False}], *_where(verdict))[:1]
            if first and not (verdict["against"] and _identity(first[0]["engine"]) == _identity(verdict["against"])):
                raise Outdated(f"{first[0]['engine']['name']} has taken the first place in the meantime")
        last, now = found[-1:], time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        entry = {"n": last[0]["n"] + 1 if last else 1, "time": now, **json.loads(json.dumps(verdict))}
        entry["previous"] = last[0]["hash"] if last else START
        entry["hash"] = _hash(entry)
        # A gate that is killed here, or finds the disk full, must not leave half a line, which would stop all others.
        book, new = place / "ledger.jsonl", place / "ledger.jsonl.new"
        with open(new, "wb") as file:
            file.write((book.read_bytes() if book.exists() else b"") + json.dumps(entry).encode() + b"\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(new, book)
    return entry


@contextlib.contextmanager
def _locked(place):
    """Let one gate at a time write to a ledger."""
    descriptor = os.open(place, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def entries(home=None):
    """All lines, from the oldest to the newest. Raises Broken when one of them has been changed."""
    try:
        with open(folder(home) / "ledger.jsonl") as file:
            return _parsed(file)
    except FileNotFoundError:
        return []


def _parsed(lines):
    found, previous = [], START
    for n, line in enumerate(lines, 1):
        try:
            entry = json.loads(line)
            is_whole = line.endswith("\n") and entry["hash"] == _hash(entry)
        except (ValueError, KeyError, TypeError):
            raise Broken(f"line {n} is not a verdict") from None
        if not is_whole:
            raise Broken(f"line {n} has been changed: its hash does not fit")
        if entry["n"] != n or entry["previous"] != previous:
            raise Broken(f"a line is missing before line {n}, or was added")
        found.append(entry)
        previous = entry["hash"]
    return found


def check(expected=None, home=None):
    """The number of lines and the hash of the last one. Raises Broken when the chain does not hold.

    The chain cannot show that lines were cut off at its end. For that, note the last hash somewhere else and pass it
    here as `expected`: it has to be the hash of some line.
    """
    found = entries(home)
    if expected and expected not in [entry["hash"] for entry in found]:
        raise Broken(f"no line has the hash {expected}, so lines were removed or changed")
    return len(found), found[-1]["hash"] if found else START


# ---- engines by their hash -------------------------------------------------------------------------------------------


def keep(sources, name, home=None):
    """Keep a copy of the sources of an engine."""
    place = source(name, home)
    if place.exists():
        return
    place.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=place.parent) as part:
        shutil.copytree(sources, Path(part) / "copy")
        try:
            os.rename(Path(part) / "copy", place)
        except OSError:
            if not place.exists():  # or another gate has kept it in the meantime
                raise


def source(name, home=None):
    return folder(home) / "sources" / name


# ---- what follows from the verdicts ----------------------------------------------------------------------------------


def ranking(operation, machine, home=None):
    """The lines that promoted an engine for this operation on the machine of this name, the best engine first.

    Each of them was faster than the next. An engine is out as soon as a later verdict finds it wrong, its own or that
    of another engine that raced against it.
    """
    return _ranking(entries(home), operation, machine)


def _ranking(lines, operation, machine):
    promoted = []
    for entry in lines:
        if _where(entry) != (operation, machine):
            continue
        out = [_identity(engine) for engine in entry.get("failed", ())]
        if entry["promoted"] or not entry["accepted"]:
            out.append(_identity(entry["engine"]))
        promoted = [other for other in promoted if _identity(other["engine"]) not in out]
        if entry["promoted"]:
            promoted.append(entry)
    return promoted[::-1]


def _where(entry):
    """The operation and the machine of a verdict. Engines compete only when both are the same."""
    return (entry["engine"] or {}).get("operation"), entry["machine"]["name"]


def _identity(engine):
    """An engine is its sources, with those packages that the ledger keeps because they have no version."""
    return engine["source"], [v for v in engine.get("packages", {}).values() if v.startswith("files ")]


def best(operation, machine, home=None):
    """The line of the best engine for an operation on the machine of this name, or None."""
    return next(iter(ranking(operation, machine, home)), None)


def registry(home=None):
    """The best engine for each operation and machine: {(operation, machine): line}."""
    lines = entries(home)
    found = {where: _ranking(lines, *where) for where in map(_where, lines) if where[0]}
    return {where: ranked[0] for where, ranked in found.items() if ranked}


def losers(rival, machine, home=None):
    """How many engines have raced against this one on a machine and lost."""
    return sum(
        entry["accepted"]
        and not entry["promoted"]
        and entry["machine"]["name"] == machine
        and bool(entry["against"])
        and _identity(entry["against"]) == _identity(rival)
        for entry in entries(home)
    )


def scoreboard(home=None):
    """How far the best engines are from the limit, as a list of rows. The widest gap comes first."""
    rows = []
    for (operation, machine), entry in registry(home).items():
        speed = entry["steps"]["speed"]
        for kind, of in speed["kinds"].items():
            score = of["limit"] / of["seconds"] if of["limit"] else None
            row = {"score": score, "operation": operation, "kind": kind, "engine": entry["engine"]["name"]}
            rows.append({**row, "seconds": of["seconds"], "unit": speed["unit"], "machine": machine})
    return sorted(rows, key=lambda row: (row["score"] is None, row["score"]))


def replay(judge, machine, home=None):
    """Judge every engine of this machine again, with the seed and the opponent that it had.

    Yields the old line, the new verdict or None, and how they differ or None. No line is added to the ledger.
    """
    latest = {}
    for entry in entries(home):
        if entry["engine"] and entry["machine"]["name"] == machine:
            latest[str(_identity(entry["engine"]))] = entry
    for entry in latest.values():
        try:
            verdict = judge(entry["engine"], entry["seed"], against=entry["against"] or "", home=home)
        except Exception as why:  # the others can still be judged
            yield entry, None, f"there is no answer now: {why}"
        else:
            yield entry, verdict, _difference(entry, verdict)


def _difference(old, new):
    """What a verdict says that the old one does not, in words.

    The gain differs when the ranges have nothing in common. A contest that ended early has no range, only a median.
    """
    if new["accepted"] != old["accepted"]:
        return "it is accepted now" if new["accepted"] else "it is rejected now"
    before, now = (verdict["steps"].get("speed", {}).get("gain") for verdict in (old, new))
    if not before or not now or before[1] is now[1] is None:
        return None
    (_, *before), (_, *now) = ((gain if gain[1] else gain[:1] * 3) for gain in (before, now))
    if before[0] > now[1] or before[1] < now[0]:
        return "it is slower now" if before[0] > now[1] else "it is faster now"
    return None
