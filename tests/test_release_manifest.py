"""``scripts/release_manifest.py``: what is published is what was checked."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import release_manifest  # noqa: E402


@pytest.fixture
def release(tmp_path: Path) -> tuple[Path, list[Path]]:
    files = [tmp_path / "torchfits-2.0.0.whl", tmp_path / "torchfits-2.0.0.tar.gz"]
    for file in files:
        file.write_bytes(file.name.encode())
    manifest = tmp_path / "RELEASE-MANIFEST.sha256"
    release_manifest.write(manifest, files)
    return manifest, files


def test_the_same_files_pass(release: tuple[Path, list[Path]]) -> None:
    assert release_manifest.verify(*release) == []


def test_a_changed_file_is_named(release: tuple[Path, list[Path]]) -> None:
    manifest, files = release
    files[1].write_bytes(b"replaced")
    problems = release_manifest.verify(manifest, files)
    assert [files[1].name in problem for problem in problems] == [True, True]


def test_a_file_too_many_or_too_few_is_an_error(
    release: tuple[Path, list[Path]],
) -> None:
    manifest, files = release
    extra = manifest.with_name("extra.whl")
    extra.touch()
    for others in (files[:1], [*files, extra], [*files, files[0]]):
        assert any("names" in x for x in release_manifest.verify(manifest, others))


@pytest.mark.parametrize("line", ["", "word", f"{'0' * 64}  3  ../escape.whl"])
def test_a_damaged_manifest_is_an_error(
    release: tuple[Path, list[Path]], line: str
) -> None:
    manifest, files = release
    manifest.write_text(manifest.read_text() + line + "\n")
    assert any("invalid" in x for x in release_manifest.verify(manifest, files))
