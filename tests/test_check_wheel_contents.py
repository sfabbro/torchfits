"""``scripts/check_wheel_contents.py``: the wheel is Python alone, complete, and does not cap torch."""

from __future__ import annotations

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
Requires-Dist: bolide<0.2,>=0.1.0
Requires-Dist: torch>=2.12
"""


@pytest.fixture(autouse=True)
def _floor(monkeypatch: pytest.MonkeyPatch) -> None:
    # Decouple the fixtures from the committed floor.
    monkeypatch.setattr(checker, "expected_torch_requirement", lambda: ">=2.12")


def _problems(
    tmp_path: Path,
    change: dict[str, str | None] | None = None,
    metadata: str = METADATA,
    name: str = f"torchfits-{VERSION}-py3-none-any.whl",
) -> str:
    """What is wrong with a good wheel after these files are changed, or taken out (None)."""
    files: dict[str, str | None] = {
        "torchfits/__init__.py": "# torchfits\n",
        "torchfits/cli/main.py": "",
        "torchfits/py.typed": "",
        f"{INFO}/METADATA": metadata,
        f"{INFO}/WHEEL": "Wheel-Version: 1.0\nTag: py3-none-any\n",
        f"{INFO}/licenses/LICENSE": "MIT\n",
        **(change or {}),
    }
    with zipfile.ZipFile(tmp_path / name, "w") as archive:
        for member, text in files.items():
            if text is not None:
                archive.writestr(member, text)
    return "\n".join(checker.problems_of(tmp_path / name, VERSION))


def test_a_complete_wheel_passes(tmp_path: Path) -> None:
    assert _problems(tmp_path) == ""


def test_the_expected_requirement_is_the_committed_floor() -> None:
    floor = release_lane.load_support()["torch_min"]
    assert COMMITTED_REQUIREMENT() == f">={floor}"


@pytest.mark.parametrize(
    "missing",
    [
        "torchfits/py.typed",
        "torchfits/cli/main.py",
        f"{INFO}/licenses/LICENSE",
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
        "bolide/__init__.py",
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
        ("Requires-Dist: bolide<0.2,>=0.1.0\n", "", "does not require bolide"),
    ],
)
def test_wrong_metadata_is_named(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    assert old in METADATA
    assert message in _problems(tmp_path, metadata=METADATA.replace(old, new))


def test_pypi_gets_no_wheel_that_asks_for_a_repository(tmp_path: Path) -> None:
    address = "bolide @ git+https://github.com/astroai/bolide@main"
    name = f"torchfits-{VERSION}-py3-none-any.whl"
    assert not _problems(tmp_path)
    assert not checker.problems_of(tmp_path / name, VERSION, for_pypi=True)
    metadata = METADATA.replace("bolide<0.2,>=0.1.0", address)
    assert not _problems(tmp_path, metadata=metadata)
    problems = checker.problems_of(tmp_path / name, VERSION, for_pypi=True)
    assert problems == ["bolide comes from a repository, which PyPI does not allow"]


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


def test_a_wheel_of_one_platform_is_rejected(tmp_path: Path) -> None:
    name = f"torchfits-{VERSION}-cp312-abi3-linux_x86_64.whl"
    assert "the name is not" in _problems(tmp_path, name=name)
    tag = {f"{INFO}/WHEEL": "Tag: cp312-abi3-linux_x86_64\n"}
    assert "WHEEL tags" in _problems(tmp_path, tag)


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

    wheel = tmp_path / f"torchfits-{VERSION}-py3-none-any.whl"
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
