#!/usr/bin/env python3
"""Write or verify the list of what a release publishes: SHA-256, size and name.

The job that publishes runs on another machine than the one that checked the
files, and verifies with this list that it got the same ones.

Usage::

    release_manifest.py write  MANIFEST FILE [FILE ...]
    release_manifest.py verify MANIFEST FILE [FILE ...]
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(manifest: Path, files: list[Path]) -> None:
    lines = [f"{_sha256(file)}  {file.stat().st_size}  {file.name}" for file in files]
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify(manifest: Path, files: list[Path]) -> list[str]:
    expected: dict[str, tuple[str, int]] = {}
    problems: list[str] = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (\d+)  ([^/\s]+)", line)
        if match is None or match.group(3) in expected:
            problems.append(f"invalid manifest line: {line}")
            continue
        expected[match.group(3)] = (match.group(1), int(match.group(2)))
    if sorted(expected) != sorted(file.name for file in files):
        problems.append("the names in the manifest are not those of the files")
        return problems
    for file in files:
        digest, size = expected[file.name]
        if file.stat().st_size != size:
            problems.append(f"{file.name}: size does not match the manifest")
        if _sha256(file) != digest:
            problems.append(f"{file.name}: SHA-256 does not match the manifest")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("write", "verify"))
    parser.add_argument("manifest", type=Path)
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    if args.action == "write":
        write(args.manifest, args.files)
        return 0
    problems = verify(args.manifest, args.files)
    for problem in problems:
        print(f"[FAIL] {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
