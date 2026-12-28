#!/usr/bin/env python3
"""Write LICENSE-CRATES: the licences of all Rust packages that are compiled into the wheel.

Run this after Cargo.lock has changed. `--check` only says whether the file is right. It needs cargo, which downloads
the packages that are missing.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

RUST = Path(__file__).resolve().parent
NOTICES = RUST.parent / "LICENSE-CRATES"
# Its packages come from there too. It has the authors and the licence of torchfits.
OURS = "git+https://github.com/astroai/bolide"

# The licences that the wheel can have, and the files in a package that hold their texts.
FILES = {
    "MIT": ("LICENSE-MIT", "LICENSE", "license-mit"),
    "Zlib": ("LICENSE",),
    "bzip2-1.0.6": ("LICENSE",),
}

ABOUT = """\
These packages of other people are compiled into the module `torchfits._native`. Rust's standard library is a part of
it too, under the same licence as libc below (MIT), from the same authors.
"""


def cargo(*args: str) -> str:
    command = ["cargo", *args, "--locked"]
    return subprocess.run(command, cwd=RUST, check=True, stdout=subprocess.PIPE, text=True).stdout


def linked_packages() -> list[dict]:
    """The packages of others that the module contains, on any platform."""
    tree = cargo(
        *("tree", "--package=torchfits-module", "--edges=normal,no-proc-macro", "--target=all"),
        *("--prefix=none", "--format={p}"),
    )
    linked = {tuple(line.split()[:2]) for line in tree.splitlines() if line}
    packages = json.loads(cargo("metadata", "--format-version=1"))["packages"]
    of_others = (p for p in packages if p["source"] is not None and not p["source"].startswith(OURS))
    return sorted((p for p in of_others if (p["name"], f"v{p['version']}") in linked), key=lambda p: p["name"])


def licence(package: dict) -> tuple[str, str]:
    """The name and the text of a licence that the wheel can have."""
    folder = Path(package["manifest_path"]).parent
    for name in (package["license"] or "").split(" OR "):
        for file in FILES.get(name, ()):
            if (folder / file).is_file():
                return name, (folder / file).read_text(encoding="utf-8").strip()
    raise SystemExit(
        f"{package['name']} {package['version']} has no licence that the wheel can have: {package['license']!r}"
    )


def notices() -> str:
    text = ABOUT
    for package in linked_packages():
        name, words = licence(package)
        text += f"\n{'=' * 78}\n{package['name']} {package['version']} ({name})\n{package['repository']}\n"
        text += f"{'-' * 78}\n\n{words}\n"
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="write nothing")
    args = parser.parse_args()
    text = notices()
    if not args.check:
        NOTICES.write_text(text, encoding="utf-8")
    elif not NOTICES.is_file() or NOTICES.read_text(encoding="utf-8") != text:
        print(f"{NOTICES} is out of date: run python rust/licences.py")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
