"""Does the ledger find every change in the past, and do the registry and the scoreboard follow from it?"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from gate import cli, ledger

# A program of its own finds the same module.
SAME = {"PYTHONPATH": os.pathsep.join(filter(None, sys.path))}


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHFITS_LEDGER", str(tmp_path / "ledger"))
    return tmp_path / "ledger"


def verdict(name, *, accepted=True, promoted=False, operation="rice_cells", machine="here", seconds=2e-9, limit=1e-9):
    """A verdict like those of the gate, after a race against the best engine. Its name stands for its sources here."""
    kinds, rival = {"PS1 HDU 1": {"seconds": seconds, "limit": limit}}, best(operation, machine)
    return {
        "verdict": "accepted" if accepted else "rejected: it is wrong",
        "accepted": accepted,
        "promoted": promoted,
        "engine": {"name": name, "operation": operation, "language": "c", "source": f"source of {name}"},
        "against": rival and {"name": rival, "source": f"source of {rival}"},
        "machine": {"name": machine},
        "seed": 7,
        "notes": [],
        "problem": None,
        "steps": {"speed": {"unit": "pixel", "kinds": kinds}} if accepted else {},
    }


def add(name, **about):
    return ledger.append(verdict(name, **about))


def best(operation="rice_cells", machine="here"):
    entry = ledger.best(operation, machine)
    return entry and entry["engine"]["name"]


# ---- the chain -------------------------------------------------------------------------------------------------------


def test_a_line_holds_the_hash_of_the_line_before():
    first, second = add("one"), add("two")
    assert (first["n"], first["previous"]) == (1, ledger.START)
    assert (second["n"], second["previous"]) == (2, first["hash"])
    assert ledger.check() == (2, second["hash"])
    assert ledger.check(first["hash"]) == (2, second["hash"])
    assert ledger.entries() == [first, second]


def test_every_change_in_the_past_is_found(home):
    entries = [add(name) for name in ("one", "two", "three")]
    file = home / "ledger.jsonl"
    lines = file.read_text().splitlines(keepends=True)

    def broken(changed, words, expected=None):
        file.write_text("".join(changed))
        with pytest.raises(ledger.Broken, match=words):
            ledger.check(expected)
        file.write_text("".join(lines))
        ledger.check()

    broken([lines[0], lines[1].replace("accepted", "rejected"), lines[2]], "line 2 has been changed")
    broken([lines[0], lines[2]], "missing before line 2")
    broken([lines[1], lines[0], lines[2]], "missing before line 1")
    broken([*lines[:2], lines[2].rstrip("\n")], "line 3 has been changed")
    broken([*lines, "half a li"], "line 4 is not a verdict")
    broken(["[]\n", *lines], "line 1 is not a verdict")

    # Whoever makes the hash of a changed line fit again breaks the next line.
    forged = {**entries[1], "accepted": False}
    forged["hash"] = ledger._hash(forged)
    broken([lines[0], json.dumps(forged) + "\n", lines[2]], "before line 3")

    # Lines that are cut off at the end leave a whole chain. Only a hash that was noted elsewhere shows it.
    file.write_text("".join(lines[:2]))
    assert ledger.check()[0] == 2
    with pytest.raises(ledger.Broken, match="removed or changed"):
        ledger.check(entries[2]["hash"])


def test_nothing_is_added_to_a_broken_ledger(home):
    add("one")
    (home / "ledger.jsonl").write_text("{}\n")
    with pytest.raises(ledger.Broken):
        add("two")
    assert (home / "ledger.jsonl").read_text() == "{}\n"


def test_a_gate_that_stops_in_the_middle_of_a_line_does_no_harm(home, monkeypatch):
    add("one")
    before = (home / "ledger.jsonl").read_text()

    def disk_is_full(_):
        raise OSError("No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(ledger.os, "fsync", disk_is_full)
        with pytest.raises(OSError, match="No space"):
            add("two")
    assert (home / "ledger.jsonl").read_text() == before

    # This one is killed when it has written 100 bytes more.
    code = f"""if True:
        import resource, signal
        from gate import ledger
        signal.signal(signal.SIGXFSZ, signal.SIG_DFL)
        resource.setrlimit(resource.RLIMIT_FSIZE, 2 * ({len(before) + 100},))
        ledger.append({{"promoted": False, "words": "many " * 999}})
    """
    limited = subprocess.run([sys.executable, "-c", code], env=os.environ | SAME, check=False)
    assert limited.returncode < 0
    assert (home / "ledger.jsonl").read_text() == before
    assert add("two")["n"] == 2


def test_gates_that_run_at_the_same_time_make_one_chain():
    code = "from gate import ledger\nfor _ in range(20): ledger.append({'promoted': False})"
    gates = [subprocess.Popen([sys.executable, "-c", code], env=os.environ | SAME) for _ in range(4)]
    assert [gate.wait() for gate in gates] == [0] * 4
    assert ledger.check()[0] == 80


def test_the_sources_of_an_engine_are_kept_once(tmp_path):
    folder = tmp_path / "engine"
    (folder / "src").mkdir(parents=True)
    (folder / "src" / "kernel.c").write_text("int x;")
    for _ in range(2):
        ledger.keep(folder, "abc")
    assert (ledger.source("abc") / "src" / "kernel.c").read_text() == "int x;"
    assert [place.name for place in ledger.source("abc").parent.iterdir()] == ["abc"]


# ---- what follows from it --------------------------------------------------------------------------------------------


def test_the_registry_holds_the_last_engine_that_was_promoted():
    assert best() is None
    add("one", promoted=True)
    add("two", promoted=True)
    add("three")
    assert best() == "two"
    assert best(machine="elsewhere") is None
    assert best("to_float32") is None

    add("one", accepted=False)
    assert best() == "two"
    add("two", accepted=False)  # a stricter gate has looked again
    assert best() is None
    add("one", promoted=True)
    assert best() == "one"


def test_an_engine_with_another_package_is_another_engine():
    """A new core that is wrong does not cost the old one its place, although the engine around both is the same."""

    def with_core(files, **about):
        found = verdict("one", **about)
        return {
            **found,
            "engine": {**found["engine"], "packages": {"numpy": "2.5.5, files 12", "core": f"files {files}"}},
        }

    ledger.append(with_core("ab", promoted=True))
    ledger.append(with_core("cd", accepted=False))
    assert best() == "one"
    ledger.append(with_core("ab", accepted=False))
    assert best() is None

    # Two gates have raced new cores against the same old one. The second has not raced against the first.
    old = ledger.append(with_core("ab", promoted=True))["engine"]
    ledger.append({**with_core("ef", promoted=True), "against": old})
    with pytest.raises(ledger.Outdated):
        ledger.append({**with_core("gh", promoted=True), "against": old})


def test_the_ledger_counts_who_has_lost_against_the_best_engine():
    def losers(name):
        return ledger.losers(verdict(name)["engine"], "here")

    late = verdict("late")  # its gate has started before there was a best engine
    add("one", promoted=True), add("two"), add("three"), add("other", operation="to_float32")
    add("wrong", accepted=False), add("elsewhere", machine="elsewhere"), ledger.append(late)
    assert losers("one") == 2
    add("four", promoted=True), add("five")
    assert (losers("one"), losers("four")) == (2, 1)


def test_an_engine_that_fails_next_to_another_one_loses_its_place():
    one, two = add("one", promoted=True), add("two", promoted=True)
    assert ledger.ranking("rice_cells", "here") == [two, one]
    ledger.append({**verdict("three"), "failed": [two["engine"]], "against": one["engine"]})
    assert best() == "one"
    ledger.append({**verdict("four", promoted=True), "failed": [one["engine"]], "against": None})
    assert [entry["engine"]["name"] for entry in ledger.ranking("rice_cells", "here")] == ["four"]


def test_nobody_takes_the_first_place_without_a_race_against_who_is_there(monkeypatch, capsys):
    """Two gates run at the same time, and the other one is done first."""
    late = verdict("two", promoted=True)
    add("one", promoted=True)
    with pytest.raises(ledger.Outdated, match="one has taken the first place"):
        ledger.append(late)
    assert best() == "one"

    # So the command judges the engine again.
    from gate import gate

    verdicts = [late, verdict("two")]
    monkeypatch.setattr(gate, "judge", lambda *_, **options: verdicts.pop(0))
    assert cli.main(["judge", "two"]) == 0
    assert not verdicts and ledger.entries()[-1]["against"]["name"] == "one"
    assert best() == "one"


def test_the_scoreboard_shows_the_widest_gap_first():
    add("near", promoted=True, seconds=1.25e-9)
    add("far", promoted=True, operation="to_float32", seconds=4e-9)
    add("old", promoted=True, machine="elsewhere", limit=None)
    rows = [(row["engine"], row["score"]) for row in ledger.scoreboard()]
    assert rows == [("far", 0.25), ("near", 0.8), ("old", None)]


def test_a_replay_repeats_the_last_verdict_of_each_engine(home):
    add("one", promoted=True)
    add("two")
    add("three")
    add("one", accepted=False)
    add("else", machine="elsewhere")
    asked = []

    def judge(engine, seed, *, against, home):
        asked.append((engine["name"], seed, against["name"]))
        if engine["name"] == "three":
            raise RuntimeError("its compiler is gone")
        return verdict(engine["name"])

    before = (home / "ledger.jsonl").read_text()
    found = [(old["n"], difference) for old, _, difference in ledger.replay(judge, "here")]
    assert found == [(4, "it is accepted now"), (2, None), (3, "there is no answer now: its compiler is gone")]
    assert asked == [("one", 7, "one"), ("two", 7, "one"), ("three", 7, "one")], "against the best one at that time"
    assert (home / "ledger.jsonl").read_text() == before


# ---- the command line ------------------------------------------------------------------------------------------------


def test_the_commands_answer_with_their_exit_codes(home, capsys):
    def run(*argv):
        return cli.main(list(argv)), capsys.readouterr().out

    assert run("ledger", "check") == (0, f"ok: 0 verdicts, and the last one has the hash {ledger.START}\n")
    one, two = add("one", promoted=True), add("two", accepted=False)
    code, printed = run("ledger", "check", one["hash"])
    assert code == 0 and two["hash"] in printed
    assert run("ledger", "check", "0123")[0] == 1

    code, printed = run("ledger", "show")
    assert code == 0 and [line.split()[2] for line in printed.splitlines()] == ["one", "two"]
    assert json.loads(run("ledger", "show", "2")[1]) == two
    assert run("ledger", "show", "3")[0] == 2

    code, printed = run("scoreboard")
    assert code == 0 and "0.50" in printed and "2 ns per pixel" in printed

    (home / "ledger.jsonl").write_text("{}\n")
    assert run("ledger", "check") == (1, "broken: line 1 is not a verdict\n")
    for command in ["ledger", "show"], ["scoreboard"]:
        assert run(*command)[0] == 2, "a broken ledger answers nothing"


def test_nobody_has_to_read_to_the_end(home):
    """As in `python -m gate scoreboard | head`."""
    add("one", promoted=True)
    reads, writes = os.pipe()
    os.close(reads)
    lab = Path(__file__).resolve().parents[1]
    ended = subprocess.run([sys.executable, "-m", "gate", "scoreboard"], cwd=lab, stdout=writes, stderr=subprocess.PIPE)
    os.close(writes)
    assert (ended.returncode, ended.stderr) == (0, b"")


def test_an_engine_cannot_write_lines_of_its_own(capsys):
    """What an engine says when it fails is a part of the verdict."""
    ledger.append({**verdict("one", accepted=False), "verdict": "rejected: `open` raised\n    2 2026 two accepted"})
    assert cli.main(["ledger", "show"]) == 0
    (line,) = capsys.readouterr().out.splitlines()
    assert line.endswith("one                      rejected: `open` raised /     2 2026 two accepted")


def test_a_replay_lists_every_verdict_that_differs(monkeypatch, capsys):
    from gate import gate

    def gain(*of_a_race, **about):
        found = verdict("two", **about)
        found["steps"]["speed"]["gain"] = of_a_race
        return found

    add("one", promoted=True)
    ledger.append(gain(1.4, 1.3, 1.5, promoted=True))
    now = {"one": verdict("one")}
    monkeypatch.setattr(gate, "judge", lambda engine, seed, **_: now[engine["name"]])
    monkeypatch.setattr(gate, "this_machine", lambda: {"name": "here"})

    for new, words in (
        (verdict("two", accepted=False), "it is rejected now"),
        (gain(1.0, 0.9, 1.1), "it is slower now"),  # so it was promoted by luck, or by whoever wrote the line
        (gain(2.0, 1.9, 2.1), "it is faster now"),
        (gain(1.0, None, None), "it is slower now"),
    ):
        now["two"] = new
        assert cli.main(["ledger", "replay"]) == 1
        printed = capsys.readouterr().out
        assert "one: the same" in printed and f"two: DIFFERS, {words}" in printed, printed
    now["two"] = gain(1.3, 1.2, 1.4)
    assert cli.main(["ledger", "replay"]) == 0


def test_other_modules_get_their_part_of_the_command_line(monkeypatch, home):
    monkeypatch.setattr("gate.corpus.main", lambda argv: argv)
    monkeypatch.setattr("gate.machine.main", lambda argv, out: (argv, out.parent))
    assert cli.main(["corpus", "fetch", "PS1"]) == ["fetch", "PS1"]
    assert cli.main(["machine", "--thorough"]) == (["--thorough"], home / "machines")
