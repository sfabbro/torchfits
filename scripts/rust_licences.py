#!/usr/bin/env python3
"""Write extern/licenses/RAWLIGHT-LICENSES.txt: the licences of all Rust code in the wheels.

Run this after the commit in extern/VERSIONS.txt has changed. ``--check`` only
says whether the file is right. It needs cargo, and the crates that
extern/vendor.sh or a build has downloaded.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAWLIGHT = ROOT / "extern" / "rawlight"
NOTICES = ROOT / "extern" / "licenses" / "RAWLIGHT-LICENSES.txt"

# The licences that torchfits can ship, and the files that hold their texts.
FILES = {
    "MIT": ("LICENSE-MIT", "LICENSE"),
    "Zlib": ("LICENSE",),
    "bzip2-1.0.6": ("LICENSE",),
}

ABOUT = """\
The library librawlight_compat is written in Rust. These are the packages that
are compiled into it, and their licences. Rust's standard library is a part of
it too, under the same licence as libc below (MIT), from the same authors.
"""


def cargo(*args: str) -> str:
    command = ["cargo", *args, "--locked", "--offline"]
    done = subprocess.run(command, cwd=RAWLIGHT, check=True, stdout=subprocess.PIPE)
    return done.stdout.decode()


def linked_packages() -> list[dict]:
    """rawlight and everything that it needs at run time, on any platform."""
    tree = cargo(
        *("tree", "--package=rawlight-compat", "--edges=normal", "--target=all"),
        *("--prefix=none", "--format={p}"),
    )
    linked = {tuple(line.split()[:2]) for line in tree.splitlines()}
    packages = json.loads(cargo("metadata", "--format-version=1"))["packages"]
    return sorted(
        (p for p in packages if (p["name"], f"v{p['version']}") in linked),
        key=lambda p: p["name"],
    )


def licence(package: dict) -> tuple[str, str]:
    """The name and the text of a licence that torchfits can ship."""
    folder = Path(package["manifest_path"]).parent
    if package["source"] is None:
        folder = RAWLIGHT  # both packages of rawlight have the same one
    for name in (package["license"] or "").split(" OR "):
        for file in FILES.get(name, ()):
            if (folder / file).is_file():
                return name, (folder / file).read_text(encoding="utf-8").strip()
    raise SystemExit(
        f"{package['name']} {package['version']} has no licence that torchfits "
        f"can ship: {package['license']!r}, in {folder}"
    )


def notices() -> str:
    text = ABOUT
    for package in linked_packages():
        name, words = licence(package)
        text += f"\n{'=' * 78}\n{package['name']} {package['version']} ({name})\n"
        text += f"{package['repository'] or 'https://github.com/astroai/rawlight'}\n"
        text += f"{'-' * 78}\n\n{words}\n"
    # Much of rawlight follows the source of CFITSIO.
    words = (RAWLIGHT / "LICENSE-CFITSIO").read_text(encoding="utf-8").strip()
    text += f"\n{'=' * 78}\nCFITSIO\nhttps://heasarc.gsfc.nasa.gov/fitsio/\n{'-' * 78}\n\n{words}\n"
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="write nothing")
    args = parser.parse_args()
    text = notices()
    if not args.check:
        NOTICES.write_text(text, encoding="utf-8")
    elif not NOTICES.is_file() or NOTICES.read_text(encoding="utf-8") != text:
        print(f"{NOTICES} is out of date: run python scripts/rust_licences.py")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
