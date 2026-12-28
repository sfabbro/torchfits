"""The command `python -m gate`. Exit codes: 0 for yes, 1 for no, 2 when there is no answer."""

import argparse
import functools
import json
import os
import re
import sys
import traceback

UNITS = {"pixel": (1e9, "ns per pixel"), "cutout": (1e6, "us per cutout")}


def _parser():
    parser = argparse.ArgumentParser(prog="python -m gate", description="The judge of the engines of torchfits.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    judge = commands.add_parser("judge", help="judge an engine", description="Judge an engine, and keep the verdict.")
    judge.add_argument("folder", help="the folder with its engine.toml")
    judge.add_argument("--json", action="store_true", help="print the whole verdict as JSON")
    judge.add_argument(
        "--seed", type=int, help="pose the problems of an old verdict again, and do not keep the new one"
    )
    judge.add_argument("--against", metavar="FOLDER", help="race against this engine, and do not keep the verdict")
    judge.set_defaults(run=_judge)

    ledger = commands.add_parser("ledger", help="look at old verdicts", description="Every verdict, in a chain.")
    actions = ledger.add_subparsers(dest="action", required=True, metavar="action")
    check = actions.add_parser("check", help="find changes in the past")
    check.add_argument("hash", nargs="?", help="the hash of a line that has to be there, as `check` printed it once")
    check.set_defaults(run=_check)
    show = actions.add_parser("show", help="print all verdicts in short, or one in full")
    show.add_argument("line", nargs="?", type=int, help="the number of the verdict")
    show.set_defaults(run=_show)
    replay = actions.add_parser("replay", help="judge all engines again after a change to the gate")
    replay.set_defaults(run=_replay)

    board = commands.add_parser("scoreboard", help="show how far the best engines are from the limit")
    board.set_defaults(run=_scoreboard)
    commands.add_parser("corpus", help="fetch and check the real files behind the probes", add_help=False)
    commands.add_parser("machine", help="measure this machine, for its limits", add_help=False)
    return parser


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["corpus"]:  # both have a command line of their own
        from gate import corpus

        return corpus.main(argv[1:])
    if argv[:1] == ["machine"]:
        from gate import machine

        _profile().parent.mkdir(parents=True, exist_ok=True)
        return machine.main(argv[1:], out=_profile())
    options = _parser().parse_args(argv)
    try:
        return options.run(options)
    except ModuleNotFoundError as why:
        print(f"no answer: {why}. lab/README.md says what the gate needs", file=sys.stderr)
        return 2
    except Exception as why:
        if not type(why).__module__.startswith("gate."):
            traceback.print_exc()
        print(f"no answer: {why}", file=sys.stderr)
        return 2


def _profile():
    """Where the profile of this machine lies."""
    from gate import ledger, machine

    return ledger.folder() / "machines" / f"{re.sub(r'[^A-Za-z0-9]+', '-', machine.processor()['name'])}.json"


def _limit():
    """The limits of this machine as a function for the gate, or None when nobody has measured it."""
    from gate import ledger, limits

    if not _profile().exists():
        print("without limits, because `python -m gate machine` has not run here", file=sys.stderr)
        return None
    return limits.of_problems(json.loads(_profile().read_text()), ledger.registry())


def _judge(options):
    from gate import gate, ledger  # they take a second to load, which the other commands do not need

    ask = functools.partial(gate.judge, options.folder, options.seed, limit=_limit(), against=options.against)
    verdict = ask()
    while options.seed is None and options.against is None:
        try:
            verdict = ledger.append(verdict)
            break
        except ledger.Outdated:
            verdict = ask()
    if options.json:
        print(json.dumps(verdict, indent=1))
    else:
        print(verdict["verdict"], *(f"- {note}" for note in verdict["notes"]), sep="\n")
        if verdict["problem"]:
            print(f"- the smallest problem that shows it: {ledger.folder() / verdict['problem']}")
    return int(not verdict["accepted"])


def _check(options):
    from gate import ledger

    try:
        lines, last = ledger.check(options.hash)
    except ledger.Broken as why:
        print(f"broken: {why}")
        return 1
    print(f"ok: {lines} verdicts, and the last one has the hash {last}")
    return 0


def _show(options):
    from gate import ledger

    entries = ledger.entries()
    if options.line is None:
        _print(
            f"{entry['n']:5} {entry['time']} {(entry['engine'] or {}).get('name', '?'):24} "
            + " / ".join(entry["verdict"].splitlines())  # an engine must not write lines of its own here
            for entry in entries
        )
        return 0
    if not 1 <= options.line <= len(entries):
        print(f"there are {len(entries)} verdicts", file=sys.stderr)
        return 2
    _print([json.dumps(entries[options.line - 1], indent=1)])
    return 0


def _replay(options):
    from gate import gate, ledger

    differ = 0
    for old, new, difference in ledger.replay(gate.judge, gate.this_machine()["name"]):
        differ += difference is not None
        says = f"DIFFERS, {difference}" if difference else "the same"
        print(f"{old['n']:5} {old['engine']['name']}: {says}", flush=True)
        if difference:
            print(f"      before: {old['verdict']}", *([f"      now:    {new['verdict']}"] if new else []), sep="\n")
    return int(differ > 0)


def _scoreboard(options):
    from gate import ledger

    lines = [f"{'score':>6} {'time':>22}  {'operation':15} {'engine':24} what"]
    for row in ledger.scoreboard():
        times, unit = UNITS[row["unit"]]
        score = "?" if row["score"] is None else f"{row['score']:.2f}"
        time = f"{row['seconds'] * times:8.3g} {unit:13}"
        lines.append(f"{score:>6} {time}  {row['operation']:15} {row['engine']:24} {row['kind']} on {row['machine']}")
    _print(lines)
    return 0


def _print(lines):
    """Print lines until nobody reads on, as in `python -m gate scoreboard | head`."""
    try:
        print(*lines, sep="\n", flush=True)
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())  # Python writes the rest when it ends
