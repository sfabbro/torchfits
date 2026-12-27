#!/usr/bin/env python3
"""Fail unless a built wheel is what the package promises.

A tagged release is the worst moment to find a packaging mistake: a missing
``py.typed``, an absent licence, a version that is not that of
``pyproject.toml``, or a requirement that keeps a newer PyTorch out. CI runs
this script on every pull request, and the release workflow on the wheel that
it publishes. It needs nothing but the standard library.

Usage::

    python scripts/check_wheel_contents.py dist/torchfits-*.whl [--version 2.0.0] [--for-pypi]
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from email.message import Message
from email.parser import Parser
from pathlib import Path

from archive_safety import zip_safety_problems

ROOT = Path(__file__).resolve().parent.parent
SUPPORT_FILE = ROOT / "scripts" / "torch_support.json"

REQUIRED = ("torchfits/__init__.py", "torchfits/cli/main.py", "torchfits/py.typed")
# torchfits is written in Python alone. A native file is a leftover of a build
# from before bolide had a wheel of its own.
SUFFIXES = {".py", ".typed"}


def expected_torch_requirement() -> str:
    """``>=<floor>`` from scripts/torch_support.json (no upper bound)."""
    support = json.loads(SUPPORT_FILE.read_text(encoding="utf-8"))
    return f">={support['torch_min']}"


def committed_version() -> str:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version = "([^"]+)"$', text, re.MULTILINE)
    if match is None:
        raise SystemExit("pyproject.toml has no version field")
    return match.group(1)


def requirements(metadata: Message, name: str) -> list[tuple[str, str]]:
    """Every ``Requires-Dist`` on a distribution as ``(specifier, marker)``."""
    found = []
    for requirement in metadata.get_all("Requires-Dist", []):
        spec, _, marker = requirement.partition(";")
        match = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)(.*)$", spec.replace(" ", ""))
        if match and re.sub(r"[-_.]+", "-", match.group(1)).lower() == name:
            found.append((match.group(2), marker.strip()))
    return found


def _torch_problems(metadata: Message) -> list[str]:
    want = expected_torch_requirement()
    torch = requirements(metadata, "torch")
    problems = []
    unmarked = [spec for spec, marker in torch if not marker]
    if unmarked != [want]:
        problems.append(f"torch requirement is {unmarked}, not {want} alone")
    # A marked line may only raise the floor (macOS 3.15 needs a newer torch);
    # a pin or an upper bound there caps torch the same way.
    for spec, marker in torch:
        if marker and not all(part.startswith(">=") for part in spec.split(",")):
            problems.append(f"torch requirement {spec} ({marker}) pins or caps torch")
    return problems


def problems_of(wheel: Path, version: str, for_pypi: bool = False) -> list[str]:
    if not wheel.is_file():
        return ["no such file"]
    if wheel.name != f"torchfits-{version}-py3-none-any.whl":
        return [f"the name is not torchfits-{version}-py3-none-any.whl"]
    info = f"torchfits-{version}.dist-info"
    with zipfile.ZipFile(wheel) as archive:
        members = archive.infolist()
        unsafe = zip_safety_problems(members)
        if unsafe:
            return unsafe
        names = {member.filename for member in members}
        needed = {*REQUIRED, *(f"{info}/{x}" for x in ("METADATA", "WHEEL"))}
        needed.add(f"{info}/licenses/LICENSE")
        if not needed <= names:
            return [f"missing files: {sorted(needed - names)}"]
        metadata, tags = (
            Parser().parsestr(archive.read(f"{info}/{name}").decode("utf-8"))
            for name in ("METADATA", "WHEEL")
        )

    problems = []
    foreign = sorted(
        name
        for name in names
        if not name.startswith(f"{info}/")
        and (not name.startswith("torchfits/") or Path(name).suffix not in SUFFIXES)
    )
    if foreign:
        problems.append(f"files that do not belong here: {foreign[:5]}")
    for field, want in (
        ("Name", "torchfits"),
        ("Version", version),
        ("Requires-Python", ">=3.11"),
        ("License-Expression", "MIT"),
    ):
        if metadata.get(field) != want:
            problems.append(f"METADATA {field} is {metadata.get(field)!r}, not {want}")
    if tags.get_all("Tag") != ["py3-none-any"]:
        problems.append(f"WHEEL tags are {tags.get_all('Tag')}")
    bolide = requirements(metadata, "bolide")
    if len(bolide) != 1:
        problems.append("the wheel does not require bolide")
    elif for_pypi and bolide[0][0].startswith("@"):
        problems.append("bolide comes from a repository, which PyPI does not allow")
    return problems + _torch_problems(metadata)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--version", default=committed_version())
    parser.add_argument("--for-pypi", action="store_true")
    args = parser.parse_args()
    problems = problems_of(args.wheel, args.version, args.for_pypi)
    for problem in problems:
        print(f"[FAIL] {args.wheel.name}: {problem}")
    if not problems:
        print(f"[ OK ] {args.wheel.name}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
