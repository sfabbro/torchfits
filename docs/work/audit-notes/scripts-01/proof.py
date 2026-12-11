"""Replay the scripts-01 release-note and stable-cut failures."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts"))

import check_release_rc as gate  # noqa: E402
import release_notes as rn  # noqa: E402

CHANGELOG = (ROOT / "docs" / "changelog.md").read_text(encoding="utf-8")
LINES = CHANGELOG.splitlines()


def heading(version: str) -> tuple[int, str]:
    prefix = f"## [{version}]"
    for number, line in enumerate(LINES, start=1):
        if line.startswith(prefix):
            return number, line
    raise SystemExit(f"no heading for {version}")


def section_start(number: int) -> str:
    for line in LINES[number:]:
        if line.strip():
            return line
    return ""


def show_extract(version: str) -> None:
    number, line = heading(version)
    print(f"heading {number}: {line}")
    print(f"section starts: {section_start(number)!r}")
    try:
        label, body = rn.extract(CHANGELOG, version)
    except SystemExit as exc:
        print(f"extract({version!r}) -> SystemExit: {exc}")
        return
    first = body.splitlines()[0] if body else ""
    print(f"extract({version!r}) -> label {label!r} body starts {first!r}")


class _Result:
    def __init__(self, returncode: int = 0, stdout: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout


def show_release_rc() -> None:
    rc_text = 'version = "1.2.0rc1"\n# series 1.2.0 notes\n'
    stable_text = 'version = "1.2.0"\n# series 1.2.0 notes\n'
    before = rc_text.replace("1.2.0rc1", "<VERSION>")
    after = stable_text.replace("1.2.0", "<VERSION>")
    print("rc file:")
    print(rc_text, end="")
    print("stable file:")
    print(stable_text, end="")
    print("after rc replace of 1.2.0rc1:")
    print(before, end="")
    print("after stable replace of 1.2.0:")
    print(after, end="")

    def run(command, **kwargs):
        if command[1] == "diff":
            return _Result(stdout="pyproject.toml\n")
        if command[1] == "show":
            text = rc_text if command[2].startswith("v1.2.0rc1:") else stable_text
            return _Result(stdout=text)
        return _Result()

    gate.subprocess.run = run
    try:
        changed = gate.validate_source_tree("v1.2.0rc1")
    except ValueError as exc:
        print(f"validate_source_tree('v1.2.0rc1') -> ValueError: {exc}")
        return
    print(f"validate_source_tree('v1.2.0rc1') -> {changed}")


def main() -> None:
    for version in ("0.9.1", "0.9.0", "0.7.0", "0.6.0", "0.6.0b2", "0.5.0b4"):
        show_extract(version)
        print()
    show_release_rc()


if __name__ == "__main__":
    main()
