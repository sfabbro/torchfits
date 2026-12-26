"""scripts/verify_wheel_matrix.sh, run against a stub `uv` (no network).

The stub logs every call and fakes a venv whose `python` and `torchfits`
succeed, so these tests check which interpreter, torch and wheel each cell
hands to uv, not the install itself.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "verify_wheel_matrix.sh"
WHEEL = "torchfits-2.0.0-py3-none-any.whl"

pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("xargs") is None,
    reason="verify_wheel_matrix.sh needs bash and xargs",
)

_STUB_UV = """#!/usr/bin/env bash
set -eu
printf '%s\\x1f' "$@" >> "$TF_UV_LOG"
printf '\\n' >> "$TF_UV_LOG"
if [[ "$1" == "venv" ]]; then
  venv="${@: -2:1}"
  mkdir -p "$venv/bin"
  for exe in python torchfits; do
    printf '#!/bin/sh\\nexit '"${TF_EXIT:-0}"'\\n' > "$venv/bin/$exe"
    chmod +x "$venv/bin/$exe"
  done
elif [[ "$1" == "build" ]]; then
  mkdir -p "$4"
  touch "$4/torchfits-2.0.0-py3-none-any.whl"
fi
"""


def _run(
    tmp_path: Path, *args: str, code: int = 0
) -> tuple[subprocess.CompletedProcess[str], list[list[str]]]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uv = bin_dir / "uv"
    uv.write_text(_STUB_UV, encoding="utf-8")
    uv.chmod(0o755)
    log = tmp_path / "uv.log"
    log.touch()
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "TF_UV_LOG": str(log),
        "TF_EXIT": str(code),
    }
    result = subprocess.run(
        ["bash", str(SCRIPT), "--jobs", "1", *args],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    lines = log.read_text(encoding="utf-8").splitlines()
    return result, [line.split("\x1f")[:-1] for line in lines if line]


def _installs(calls: list[list[str]]) -> list[tuple[str, str]]:
    """The wheel and the torch of every install."""
    found = []
    for call in calls:
        if call[:2] == ["pip", "install"]:
            wheel = next(arg for arg in call if arg.endswith(".whl"))
            found.append((wheel, next(a for a in call if a.startswith("torch=="))))
    return found


def test_every_python_is_tested_with_every_torch(tmp_path: Path) -> None:
    # The space in the path must not split it into two arguments.
    folder = tmp_path / "my wheels"
    folder.mkdir()
    (folder / WHEEL).touch()
    result, calls = _run(
        tmp_path, "--python", "3.11,3.13", "--torch", "2.12,2.15", str(folder)
    )

    assert result.returncode == 0, result.stdout + result.stderr
    pythons = [c[c.index("--python") + 1] for c in calls if c[0] == "venv"]
    assert pythons == ["3.11", "3.11", "3.13", "3.13"]
    wheel = str(folder / WHEEL)
    assert _installs(calls) == [(wheel, f"torch=={x}.*") for x in ("2.12", "2.15")] * 2


def test_without_a_wheel_it_builds_one(tmp_path: Path) -> None:
    result, calls = _run(tmp_path, "--python", "3.13", "--torch", "2.12")

    assert result.returncode == 0, result.stdout + result.stderr
    assert calls[0][0] == "build" and calls[0][-1] == str(ROOT)
    assert [Path(wheel).name for wheel, _ in _installs(calls)] == [WHEEL]


def test_a_failing_step_fails_the_run(tmp_path: Path) -> None:
    (tmp_path / WHEEL).touch()
    result, _ = _run(
        tmp_path, "--python", "3.13", "--torch", "2.12", str(tmp_path), code=1
    )

    assert result.returncode != 0
    assert "[FAIL] py3.13 torch 2.12" in result.stdout


def test_a_missing_wheel_is_an_error(tmp_path: Path) -> None:
    result, calls = _run(tmp_path, str(tmp_path / WHEEL))
    assert result.returncode == 2 and not calls
