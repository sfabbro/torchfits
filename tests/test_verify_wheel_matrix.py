"""scripts/verify_wheel_matrix.sh, run against a stub `uv` (no network).

The stub logs every call and fakes a venv whose `python` and `torchfits`
succeed, so these tests check which interpreter and which wheel path each
cell hands to uv, not the install itself.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "verify_wheel_matrix.sh"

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
    printf '#!/bin/sh\\nexit 0\\n' > "$venv/bin/$exe"
    chmod +x "$venv/bin/$exe"
  done
fi
"""

_CP311 = "torchfits-1.4.0-cp311-cp311-manylinux_2_28_x86_64.whl"
_ABI3 = "torchfits-1.4.0-cp312-abi3-manylinux_2_28_x86_64.whl"


def _run(
    tmp_path: Path, wheel_dir: Path, *flags: str
) -> tuple[subprocess.CompletedProcess[str], list[list[str]]]:
    wheel_dir.mkdir(parents=True)
    for name in (_CP311, _ABI3):
        (wheel_dir / name).write_bytes(b"")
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
    }
    result = subprocess.run(
        ["bash", str(SCRIPT), "--torch", "2.12", "--jobs", "1", *flags, str(wheel_dir)],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    calls = [
        line.split("\x1f")[:-1]
        for line in log.read_text(encoding="utf-8").splitlines()
        if line
    ]
    return result, calls


def _venv_pythons(calls: list[list[str]]) -> dict[str, str]:
    """Wheel name -> the `--python` its `uv venv` got."""
    pythons = {}
    for call in calls:
        if call[0] == "venv":
            venv = Path(call[-2]).name
            wheel = venv.removeprefix("venv-").rsplit("-torch", 1)[0]
            pythons[wheel] = call[call.index("--python") + 1]
    return pythons


def test_python_override_applies_only_to_abi3_wheels(tmp_path: Path) -> None:
    """`--python 3.13` sent the cp311 wheel to a 3.13 venv; exit 123."""
    result, calls = _run(tmp_path, tmp_path / "wheels", "--python", "3.13")

    assert result.returncode == 0, result.stdout + result.stderr
    assert _venv_pythons(calls) == {_CP311: "3.11", _ABI3: "3.13"}


def test_default_python_follows_the_wheel_tag(tmp_path: Path) -> None:
    result, calls = _run(tmp_path, tmp_path / "wheels")

    assert result.returncode == 0, result.stdout + result.stderr
    assert _venv_pythons(calls) == {_CP311: "3.11", _ABI3: "3.12"}


def test_wheel_path_with_a_space_is_one_cell(tmp_path: Path) -> None:
    """`my wheels/...` was split into the cells `my` and `2.12`; exit 123."""
    wheel_dir = tmp_path / "my wheels"
    result, calls = _run(tmp_path, wheel_dir)

    assert result.returncode == 0, result.stdout + result.stderr
    installed = sorted(
        arg
        for call in calls
        if call[:2] == ["pip", "install"]
        for arg in call
        if arg.endswith(".whl")
    )
    assert installed == [str(wheel_dir / _CP311), str(wheel_dir / _ABI3)]
