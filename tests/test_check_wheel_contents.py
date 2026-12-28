"""``scripts/check_wheel_contents.py``: the wheel is complete, for one platform, and does not cap torch."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_wheel_contents as checker  # noqa: E402
import release_lane  # noqa: E402
from archive_safety import (  # noqa: E402
    MAX_ARCHIVE_MEMBERS,
    MAX_COMPRESSION_RATIO,
    MAX_MEMBER_SIZE,
    zip_safety_problems,
)

COMMITTED_REQUIREMENT = checker.expected_torch_requirement
VERSION = "2.0.0rc1"
INFO = f"torchfits-{VERSION}.dist-info"
METADATA = f"""\
Metadata-Version: 2.4
Name: torchfits
Version: {VERSION}
License-Expression: MIT
Requires-Python: >=3.11
Requires-Dist: torch>=2.12
"""
PLATFORM = "manylinux_2_28_x86_64"


@pytest.fixture(autouse=True)
def _floor(monkeypatch: pytest.MonkeyPatch) -> None:
    # Decouple the fixtures from the committed floor.
    monkeypatch.setattr(checker, "expected_torch_requirement", lambda: ">=2.12")


def _problems(
    tmp_path: Path,
    change: dict[str, str | None] | None = None,
    metadata: str = METADATA,
    tag: str = f"cp311-abi3-{PLATFORM}",
    native: str = "_native.abi3.so",
) -> str:
    """What is wrong with a good wheel after these files are changed, or taken out (None)."""
    name = f"torchfits-{VERSION}-{tag}.whl"
    files: dict[str, str | None] = {
        "torchfits/__init__.py": "# torchfits\n",
        f"torchfits/{native}": "",
        "torchfits/_native.pyi": "",
        "torchfits/cli/main.py": "",
        "torchfits/py.typed": "",
        f"{INFO}/METADATA": metadata,
        f"{INFO}/WHEEL": f"Wheel-Version: 1.0\nTag: {tag}\n",
        f"{INFO}/licenses/LICENSE": "MIT\n",
        f"{INFO}/licenses/LICENSE-CFITSIO": "",
        f"{INFO}/licenses/LICENSE-CRATES": "",
        **(change or {}),
    }
    with zipfile.ZipFile(tmp_path / name, "w") as archive:
        for member, text in files.items():
            if text is not None:
                archive.writestr(member, text)
    return "\n".join(checker.problems_of(tmp_path / name, VERSION))


def test_a_complete_wheel_passes(tmp_path: Path) -> None:
    assert _problems(tmp_path) == ""


def test_a_wheel_for_windows_has_another_module(tmp_path: Path) -> None:
    tag = "cp311-abi3-win_amd64"
    assert _problems(tmp_path, tag=tag, native="_native.pyd") == ""
    assert "torchfits/_native.pyd" in _problems(tmp_path, tag=tag)


def test_the_expected_requirement_is_the_committed_floor() -> None:
    floor = release_lane.load_support()["torch_min"]
    assert COMMITTED_REQUIREMENT() == f">={floor}"


@pytest.mark.parametrize(
    "missing",
    [
        "torchfits/_native.abi3.so",
        "torchfits/_native.pyi",
        "torchfits/py.typed",
        "torchfits/cli/main.py",
        f"{INFO}/licenses/LICENSE",
        f"{INFO}/licenses/LICENSE-CFITSIO",
        f"{INFO}/licenses/LICENSE-CRATES",
        f"{INFO}/METADATA",
    ],
)
def test_a_missing_file_is_named(tmp_path: Path, missing: str) -> None:
    assert missing in _problems(tmp_path, {missing: None})


@pytest.mark.parametrize(
    "foreign",
    [
        "torchfits/_C.abi3.so",
        "torchfits/cpp_src/bindings.cpp",
        "torchfits/__pycache__/io.cpython-313.pyc",
        "tests/test_io.py",
    ],
)
def test_a_foreign_file_is_named(tmp_path: Path, foreign: str) -> None:
    assert foreign in _problems(tmp_path, {foreign: ""})


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (f"Version: {VERSION}", "Version: 1.0.0", "METADATA Version"),
        ("Name: torchfits", "Name: other", "METADATA Name"),
        (">=3.11", ">=3.12", "METADATA Requires-Python"),
        ("License-Expression: MIT\n", "", "METADATA License-Expression"),
    ],
)
def test_wrong_metadata_is_named(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    assert old in METADATA
    assert message in _problems(tmp_path, metadata=METADATA.replace(old, new))


def test_no_requirement_has_an_address(tmp_path: Path) -> None:
    metadata = METADATA + "Requires-Dist: other @ git+https://example.org/other\n"
    assert "PyPI takes no requirement" in _problems(tmp_path, metadata=metadata)


@pytest.mark.parametrize("torch", ["", "<2.15,>=2.12", ">=2.11", "==2.12.0"])
def test_another_torch_floor_or_a_cap_is_rejected(tmp_path: Path, torch: str) -> None:
    metadata = METADATA.replace("torch>=2.12", f"torch{torch}")
    assert "torch requirement" in _problems(tmp_path, metadata=metadata)


@pytest.mark.parametrize(
    "second", ["torch<2.16", 'torch<2.16; python_version >= "3.11"']
)
def test_a_second_line_cannot_cap_torch(tmp_path: Path, second: str) -> None:
    metadata = METADATA + f"Requires-Dist: {second}\n"
    assert "torch requirement" in _problems(tmp_path, metadata=metadata)


def test_a_marked_line_can_raise_the_floor(tmp_path: Path) -> None:
    """pyproject.toml raises the floor on macOS 3.15 with a marked `>=` line."""
    metadata = METADATA + (
        'Requires-Dist: torch>=2.15; sys_platform == "darwin" and python_version >= "3.15"\n'
        "Requires-Dist: torchvision<1\n"
    )
    assert _problems(tmp_path, metadata=metadata) == ""


def test_a_wheel_of_one_python_is_rejected(tmp_path: Path) -> None:
    for tag in (f"cp313-cp313-{PLATFORM}", "py3-none-any"):
        assert "the name is not" in _problems(tmp_path, tag=tag)
    other = {f"{INFO}/WHEEL": "Tag: cp311-abi3-linux_x86_64\n"}
    assert "WHEEL tags" in _problems(tmp_path, other)


def test_an_oversized_member_is_rejected_before_it_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Archive:
        def __enter__(self) -> Archive:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def infolist(self) -> list[zipfile.ZipInfo]:
            info = zipfile.ZipInfo("torchfits/payload")
            info.file_size = MAX_MEMBER_SIZE + 1
            info.compress_size = 1
            return [info]

        def read(self, *args: object) -> bytes:
            raise AssertionError("read must not be called")

    wheel = tmp_path / f"torchfits-{VERSION}-cp311-abi3-{PLATFORM}.whl"
    wheel.touch()
    monkeypatch.setattr(checker.zipfile, "ZipFile", lambda *args: Archive())
    assert "uncompressed size" in "\n".join(checker.problems_of(wheel, VERSION))


def test_zip_limits_reject_member_count_and_compression_ratio() -> None:
    infos = [zipfile.ZipInfo(str(index)) for index in range(MAX_ARCHIVE_MEMBERS + 1)]
    assert any("members" in problem for problem in zip_safety_problems(infos))
    compressed = zipfile.ZipInfo("payload")
    compressed.file_size = MAX_COMPRESSION_RATIO + 1
    compressed.compress_size = 1
    assert any(
        "compression ratio" in problem for problem in zip_safety_problems([compressed])
    )


@pytest.mark.parametrize(
    "name", ["/absolute", "../parent", "pkg/../escape", "pkg\\alias"]
)
def test_zip_safety_rejects_unsafe_member_paths(name: str) -> None:
    assert any(
        "unsafe archive member path" in problem
        for problem in zip_safety_problems([zipfile.ZipInfo(name)])
    )


def test_zip_safety_rejects_duplicates_and_non_regular_members() -> None:
    duplicate = [zipfile.ZipInfo("pkg/data"), zipfile.ZipInfo("pkg/data")]
    assert any(
        "duplicate archive member" in problem
        for problem in zip_safety_problems(duplicate)
    )
    link = zipfile.ZipInfo("pkg/link")
    link.create_system = 3
    link.external_attr = 0o120777 << 16  # a symbolic link
    assert any(
        "unsupported archive member type" in problem
        for problem in zip_safety_problems([link])
    )


def test_the_list_of_licences_is_that_of_the_lock_file():
    """The packages that are compiled into the wheel are named in LICENSE-CRATES."""
    if shutil.which("cargo") is None:
        pytest.skip("needs cargo")
    environment = os.environ | {"CARGO_NET_OFFLINE": "true"}
    program = ROOT / "rust" / "licences.py"
    done = subprocess.run(
        [sys.executable, program, "--check"], env=environment, capture_output=True
    )
    if b"CalledProcessError" in done.stderr:
        pytest.skip("not all packages are here")
    assert done.returncode == 0, done.stdout + done.stderr
