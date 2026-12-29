#!/usr/bin/env python
"""Smoke runner for all example scripts."""

from __future__ import annotations

import glob
import importlib.util
import os
import shutil
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Examples explicitly excluded from auto-discovery (e.g., they require
# external data not available in CI, or are run via a different path).
_EXCLUDE = {
    "cli/make_rgb_demo.py",  # auxiliary script, not a standalone example
    "test_examples.py",  # this file
}

# Optional examples: pass if they exit 0, print a known skip message, or time
# out. They still run — the point is that they must not red the gate for a reason
# outside this repository's control.
OPTIONAL = {
    # Fetches a catalog and one FITS cutout per row from a third-party HTTP
    # service (legacysurvey.org). Its availability depends on that service and on
    # the network, not on anything here, so a network problem must not fail CI.
    "example_ml_galaxyzoo_legacy.py",
    # Reads parts of files of Euclid and DESI from the servers of their archives.
    "example_archive_in_parts.py",
}

# Markers an optional example prints when it *declines to run*. Matched only at
# the start of a line, because a marker found anywhere in the output launders a
# real crash into a skip: a traceback naming `/tmp/skipping/data.fits`, or an
# unrelated "scipy not installed" warning printed before the failure, both
# contain these words and both are hard failures.
#
# Every genuine decline in this tree is "SKIP: ..." at the start of a line, and
# the two loose markers are only ever seen mid-line on paths that print and then
# *continue* (exit 0, so they never reach this check). Requiring line-start
# therefore keeps every real decline a skip and stops the laundering.
SKIP_MARKERS = (
    "skip:",
    "not installed",
    "skipping",
)


def _declined(output: str) -> bool:
    """True when a line *begins* with one of SKIP_MARKERS.

    Case-insensitive, and each line is stripped first so an indented
    ``print("  SKIP: ...")`` still counts -- the examples indent freely.
    """
    for line in output.splitlines():
        head = line.strip().lower()
        if any(head.startswith(marker) for marker in SKIP_MARKERS):
            return True
    return False


def _discover_examples() -> list[str]:
    """Discover all example scripts via glob, excluding test-runner and aux files."""
    # (subdir, pattern) pairs: whether a hit is a cli/ script is decided by the
    # subdirectory it was globbed from, never by the absolute pattern text --
    # a checkout under e.g. ~/clinical/ or ~/client/ used to reclassify every
    # top-level example as cli/<name>.py, and the whole gate then failed with
    # "file not found".
    globs = [
        ("", os.path.join(SCRIPT_DIR, "*.py")),
        ("cli", os.path.join(SCRIPT_DIR, "cli", "*.py")),
    ]
    discovered: list[str] = []
    for subdir, pattern in globs:
        for path in sorted(glob.glob(pattern)):
            base = os.path.basename(path)
            name = os.path.join(subdir, base) if subdir else base
            if base.startswith("_") or name in _EXCLUDE:
                continue
            discovered.append(name)
    return discovered


def _example_path(name: str) -> str:
    base_dir = "examples" if os.path.isdir("examples") else SCRIPT_DIR
    path = os.path.join(base_dir, name)
    if not os.path.exists(path):
        path = os.path.join(SCRIPT_DIR, name)
    return path


# Per-example timeout overrides (seconds); default is 180.
TIMEOUTS = {
    "example_table_recipes.py": 120,
    # Downloads up to GZ_N individual cutouts over HTTP on a cold cache.
    "example_ml_galaxyzoo_legacy.py": 300,
    # One ~200 MB LOGCUBE on a cold cache. At the 180 s default this example
    # timed out on ordinary links, and it is required -- so the gate went red
    # for the speed of an SDSS mirror. It skips outright under
    # TORCHFITS_EXAMPLE_FAST=1, which is how the pytest gate runs it.
    "example_manga_logcube.py": 600,
}


def _assertions_enabled() -> bool:
    """False when this process was started with ``-O`` / ``PYTHONOPTIMIZE``."""
    return __debug__


def _python_cmd() -> list[str]:
    """The Python that runs this, unless only the environment of pixi has torchfits."""
    if importlib.util.find_spec("torchfits") is None and shutil.which("pixi"):
        return ["pixi", "run", "python"]
    return [sys.executable]


def _run_example(name: str) -> tuple[bool, str]:
    path = _example_path(name)
    if not os.path.exists(path):
        return False, f"file not found: {path}"

    timeout = TIMEOUTS.get(name, 180)
    env = os.environ.copy()
    # PYTHONOPTIMIZE (or `python -O` on this runner) erases every `assert` in the
    # examples, and the identity-stress and cookbook examples are built almost
    # entirely out of them: they would print "All ... checks passed" having
    # checked nothing, and the gate would call that a PASS. Assertions are the
    # point here, so the children are started with them on.
    env.pop("PYTHONOPTIMIZE", None)
    if not _assertions_enabled():
        return False, "runner started with assertions disabled (-O)"
    if os.environ.get("GITHUB_ACTIONS"):
        env["TORCHFITS_EXAMPLE_FAST"] = "1"
    # The denoise example trains a U-Net + evaluates CCDs; the smoke path
    # (1 epoch, 1 CCD, bounded 1024x1024 eval + probe windows) runs in
    # well under a minute even on single-threaded torch.
    if name == "example_megacam_cr_denoise.py":
        env["TORCHFITS_EXAMPLE_FAST"] = "1"
    # Keep the Galaxy Zoo smoke path bounded: full DEFAULT_GZ_N=200 cutout
    # downloads routinely exceed the runner timeout on a cold cache.
    if name == "example_ml_galaxyzoo_legacy.py":
        env.setdefault("GZ_N", "8")
    try:
        result = subprocess.run(
            [*_python_cmd(), path],
            cwd=".",
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        # A timeout is an environment problem rather than a defect in the
        # example, which is what "optional" is meant to absorb. A required
        # example still fails here: one that cannot finish inside its budget is
        # a real signal about the repository.
        if name in OPTIONAL:
            return True, f"skipped (timed out after {timeout}s, optional)"
        return False, f"timeout after {timeout}s: {exc}"
    if result.returncode == 0:
        # An example whose sample data is missing prints "SKIP: ..." and exits
        # 0. Say so in the report, so that a skip does not read as a full run.
        for line in (result.stdout or "").splitlines():
            if line.strip().lower().startswith("skip:"):
                return True, f"skipped: {line.strip()[5:].strip()}"
        return True, ""

    output = (result.stderr or "") + (result.stdout or "")
    # Only OPTIONAL examples may decline to run.
    if name in OPTIONAL and _declined(output):
        return True, "skipped (optional)"
    return False, output[:1500]


def main() -> int:
    print(f"Running examples from: {os.getcwd()}")
    success = True

    if not _assertions_enabled():
        print(
            "refusing to run: this interpreter has assertions disabled (-O / "
            "PYTHONOPTIMIZE), and the identity-stress and cookbook examples are "
            "built out of `assert`. Re-run without -O.",
            file=sys.stderr,
        )
        return 1

    required = [n for n in _discover_examples() if n not in OPTIONAL]
    optional = [n for n in _discover_examples() if n in OPTIONAL]
    all_examples = required + optional

    print(
        f"Discovered {len(all_examples)} examples ({len(required)} required, {len(optional)} optional)\n"
    )

    for name in all_examples:
        print(f"\n{'=' * 60}\n{name}\n{'=' * 60}")
        ok, detail = _run_example(name)
        if ok:
            label = "PASS"
            if detail:
                label = f"PASS ({detail})"
            print(label)
        else:
            print("FAIL")
            print(detail)
            success = False

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
