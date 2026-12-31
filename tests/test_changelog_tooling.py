"""Unit tests for scripts/update_changelog.py and scripts/release_notes.py."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import update_changelog as changelog  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_git_config(monkeypatch) -> None:
    """Keep temp repos independent of the user's git config (e.g. tag.gpgsign)."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def test_parse_subject_maps_conventional_types() -> None:
    assert changelog.parse_subject("feat(api): add rgb()") == (
        "Added",
        "- api: Add rgb()",
    )
    assert changelog.parse_subject("fix: buffer rotation only while prefetching") == (
        "Fixed",
        "- Buffer rotation only while prefetching",
    )
    assert changelog.parse_subject("perf(cpp): gate prefetch to 64MB") == (
        "Performance",
        "- cpp: Gate prefetch to 64MB",
    )
    assert changelog.parse_subject("docs: note lane pins") == (
        "Docs",
        "- Note lane pins",
    )


def test_parse_subject_skips_noise_and_unknown() -> None:
    assert changelog.parse_subject("chore(release): 1.1.0b1") is None
    assert changelog.parse_subject("ci: tweak workflow") is None
    assert changelog.parse_subject("refactor: split mega function") is None
    assert changelog.parse_subject(
        "refactor: split mega function", include_all=True
    ) == (
        "Changed",
        "- Split mega function",
    )
    assert changelog.parse_subject("not a conventional subject") is None


def test_merge_generated_groups_and_dedupes() -> None:
    text = (
        "# Changelog\n"
        "\n"
        "## Unreleased\n"
        "\n"
        "Intro prose.\n"
        "\n"
        "### Fixed\n"
        "\n"
        "- Buffer rotation only while prefetching.\n"
        "\n"
        "## [1.0.0] — 2026-08-09\n"
    )
    bullets = [
        ("Added", "- Checksum-stamped writes"),
        ("Fixed", "- Buffer rotation only while prefetching"),  # dedupe vs existing
        ("Performance", "- Prefetch gate raised to 64MB"),
        ("Fixed", "- New fix bullet"),
    ]
    merged = changelog.merge_generated(text, bullets)
    unreleased = merged.split("## Unreleased\n", 1)[1].split("\n## [1.0.0]", 1)[0]
    # Existing bullet kept exactly once; new fix appended under the same section.
    assert (
        len(re.findall("rotation only while prefetching", unreleased, flags=re.I)) == 1
    )
    assert unreleased.index("### Fixed") < unreleased.index("New fix bullet")
    # Missing sections are created in canonical order after existing content.
    assert "### Added" in unreleased and "### Performance" in unreleased
    assert unreleased.index("### Added") > unreleased.index("### Fixed")
    assert unreleased.index("### Performance") > unreleased.index("### Added")
    # The released section below is untouched.
    assert merged.endswith("## [1.0.0] — 2026-08-09\n")


def test_merge_generated_appends_before_the_blank_line_ending_a_section() -> None:
    # A bullet for a section followed by another one went after the blank
    # line that separates them, glued to the next heading.
    text = (
        "# Changelog\n"
        "\n"
        "## Unreleased\n"
        "\n"
        "### Performance\n"
        "- Old speed-up\n"
        "\n"
        "### Fixed\n"
        "- Old fix\n"
        "\n"
        "## [1.0.0] — 2026-08-09\n"
    )
    merged = changelog.merge_generated(text, [("Performance", "- New speed-up")])
    assert (
        "### Performance\n- Old speed-up\n- New speed-up\n\n### Fixed\n- Old fix\n"
        in merged
    )


def test_merge_generated_does_not_copy_a_stamped_release_back() -> None:
    """A bullet already under the stamped version stays there.

    ``--check`` diffs against the newest tag, which still points at the
    previous release until the new tag exists. Re-listing those notes under
    the empty Unreleased section would make the stamp fail its own check.
    """
    text = (
        "# Changelog\n"
        "\n"
        "## Unreleased\n"
        "\n"
        "## [1.2.0] — 2026-09-23\n"
        "\n"
        "### Fixed\n"
        "\n"
        "- table: Exclude NaN rows from where comparisons\n"
        "\n"
        "## [1.1.3] — 2026-09-09\n"
    )
    bullet = "- table: Exclude NaN rows from where comparisons"
    merged = changelog.merge_generated(text, [("Fixed", bullet)])
    unreleased = merged.split("## Unreleased\n", 1)[1].split("\n## [1.2.0]", 1)[0]
    assert bullet not in unreleased
    assert merged.count(bullet) == 1

    fresh = "- table: Keep a note that was not already released"
    with_new = changelog.merge_generated(text, [("Fixed", fresh)])
    unreleased_new = with_new.split("## Unreleased\n", 1)[1].split("\n## [1.2.0]", 1)[0]
    assert fresh in unreleased_new


def test_stamp_release_renames_and_reopens_unreleased() -> None:
    text = (
        "# Changelog\n"
        "\n"
        "## Unreleased\n"
        "\n"
        "### Fixed\n"
        "\n"
        "- Something.\n"
        "\n"
        "## [1.0.0] — 2026-08-09\n"
        "\n"
        "Old.\n"
        "\n"
        "[Unreleased]: https://github.com/astroai/torchfits/compare/v1.0.0...HEAD\n"
        "[1.0.0]: https://github.com/astroai/torchfits/compare/v1.0.0rc5...v1.0.0\n"
    )
    stamped = changelog.stamp_release(text, "1.1.0", "2026-08-23")
    headings = [line for line in stamped.splitlines() if line.startswith("## ")]
    assert headings[0] == "## Unreleased"
    assert headings[1] == "## [1.1.0] — 2026-08-23"
    assert (
        "[Unreleased]: https://github.com/astroai/torchfits/compare/v1.1.0...HEAD"
        in stamped
    )
    assert (
        "[1.1.0]: https://github.com/astroai/torchfits/compare/v1.0.0...v1.1.0"
        in stamped
    )
    assert stamped.count("[1.1.0]:") == 1


def test_stamp_release_is_idempotent_for_repeat_calls() -> None:
    text = (
        "## Unreleased\n"
        "\n"
        "### Fixed\n"
        "\n"
        "- Something.\n"
        "\n"
        "## [1.0.0] — 2026-08-09\n"
        "\n"
        "[Unreleased]: https://github.com/astroai/torchfits/compare/v1.0.0...HEAD\n"
        "[1.0.0]: https://github.com/astroai/torchfits/compare/v1.0.0...v1.0.0\n"
    )
    once = changelog.stamp_release(text, "1.1.0", "2026-08-23")
    twice = changelog.stamp_release(
        once.replace(
            "## Unreleased\n\n", "## Unreleased\n\n### Fixed\n\n- More.\n\n", 1
        ),
        "1.2.0",
        "2026-09-01",
    )
    assert twice.count("[1.1.0]:") == 1
    assert (
        "[1.2.0]: https://github.com/astroai/torchfits/compare/v1.1.0...v1.2.0" in twice
    )
    assert (
        "[Unreleased]: https://github.com/astroai/torchfits/compare/v1.2.0...HEAD"
        in twice
    )


def test_repo_changelog_tracks_unreleased_without_version() -> None:
    text = (ROOT / "docs" / "changelog.md").read_text(encoding="utf-8")
    first_version_heading = re.search(r"^## .*$", text, flags=re.M)
    assert first_version_heading is not None
    assert first_version_heading.group(0) == "## Unreleased", (
        "the top changelog section must be a versionless '## Unreleased'"
    )
    assert not re.search(r"^## \[[^\]]+\][^\n]*Unreleased", text, flags=re.M), (
        "no heading may pair a version number with 'Unreleased'"
    )


def test_issue_ids_extraction() -> None:
    assert changelog._issue_ids(
        "fix(cli): Integer-safe arith (B2), uint stats (B3), NaN-aware diff (H6)"
    ) == {"B2", "B3", "H6"}
    assert changelog._issue_ids("docs: rewrite install page") == set()
    # FITS/HCOMPRESS-style words must not match.
    assert changelog._issue_ids("HCOMPRESS tiles for FITS files") == set()


def test_merge_generated_suppresses_id_covered_subjects() -> None:
    """A generated bullet whose tracking IDs are already cited anywhere in
    Unreleased counts as merged, even when the curated wording differs."""
    text = (
        "# Changelog\n"
        "\n"
        "## Unreleased\n"
        "\n"
        "### Fixed\n"
        "\n"
        "- **CompImage null pixels decode as NaN (B1)** with astropy parity.\n"
        "- **arith no longer wraps integer images**; saturating cast (B2).\n"
        "\n"
        "## [1.0.0] — 2026-08-09\n"
    )
    bullets = [
        (
            "Fixed",
            "- cpp: Decode CompImage null pixels as NaN (B1); Random Groups rejection",
        ),
        ("Fixed", "- cli: Integer-safe arith (B2)"),
        ("Fixed", "- tables: brand new fix with no cited ID yet"),
    ]
    merged = changelog.merge_generated(text, [list(b) for b in bullets])
    unreleased = merged.split("## Unreleased\n", 1)[1].split("\n## [1.0.0]", 1)[0]
    assert "cpp: Decode CompImage" not in unreleased  # B1 covered
    assert "cli: Integer-safe arith" not in unreleased  # B2 covered
    assert "- tables: brand new fix with no cited ID yet" in unreleased


def test_issue_id_regex_ignores_plain_words() -> None:
    assert changelog._issue_ids("M16 bench harness") == {"M16"}


def test_release_tag_key_ranks_final_above_prerelease() -> None:
    # git --sort=version:refname gets this wrong (b1 sorts above final);
    # the generator must diff against the newest FINAL tag once it exists.
    tags = ["v1.1.0b1", "v1.1.0", "v1.0.0", "v1.0.0rc5", "v0.9.3"]
    ordered = sorted(tags, key=changelog._release_tag_key)
    assert ordered[-1] == "v1.1.0"
    assert ordered[-2] == "v1.1.0b1"
    assert changelog._release_tag_key("v2.0.0rc1") > changelog._release_tag_key(
        "v1.9.9"
    )


def test_latest_tag_prefers_final_over_prerelease(monkeypatch) -> None:
    monkeypatch.setattr(
        changelog, "_list_vtags", lambda: ["v1.1.0b1", "v1.1.0", "v1.0.0"]
    )
    assert changelog.latest_tag() == "v1.1.0"
    monkeypatch.setattr(changelog, "_list_vtags", lambda: ["v1.2.0b1"])
    assert changelog.latest_tag() == "v1.2.0b1"  # beta soak keeps working
    assert changelog.latest_tag(include_prereleases=False) is None


def test_release_notes_extracts_stamped_then_unreleased(tmp_path) -> None:
    import release_notes as rn  # noqa: PLC0415  (sys.path set by conftest-ish header)

    text = (
        "# Changelog\n"
        "\n"
        "## Unreleased\n"
        "\n"
        "Fresh work.\n"
        "\n"
        "### Fixed\n"
        "\n"
        "- Something (B1).\n"
        "\n"
        "## [1.1.0] — 2026-08-25\n"
        "\n"
        "Stamped highlights.\n"
        "\n"
        "## [1.0.0] — 2026-08-09\n"
    )
    label, body = rn.extract(text, "1.1.0")
    assert label == "[1.1.0]" and body == "Stamped highlights."

    label, body = rn.extract(text, "1.2.0rc1")  # unstamped -> prerelease fallback
    assert label == "Unreleased" and body.startswith("Fresh work.")

    # A final release must not silently ship the Unreleased text.
    with pytest.raises(SystemExit, match="final release 1.2.0"):
        rn.extract(text, "1.2.0")

    with pytest.raises(SystemExit):
        rn.extract("# Changelog\n", "9.9.9")


def test_release_notes_accepts_hyphen_and_en_dash_headings() -> None:
    """Pre-1.0 headings read `## [0.9.1] - 2026-07-14` (hyphen, not em dash).

    `extract(..., "0.9.1")` raised SystemExit and `extract(..., "0.5.0b4")`
    fell through to `## Unreleased` instead of its own `### Changed` section.
    """
    import release_notes as rn  # noqa: PLC0415

    text = (ROOT / "docs" / "changelog.md").read_text(encoding="utf-8")
    label, body = rn.extract(text, "0.9.1")
    assert label == "[0.9.1]" and body.startswith("### Fixed")
    label, body = rn.extract(text, "0.5.0b4")
    assert label == "[0.5.0b4]" and body.startswith("### Changed")

    en_dash = "## [2.0.0] \u2013 2026-01-01\n\nEn dash notes.\n"
    assert rn.extract(en_dash, "2.0.0") == ("[2.0.0]", "En dash notes.")


def test_changelog_only_commit_is_not_collected(tmp_path, monkeypatch) -> None:
    """Regenerating the changelog must not make the next check stale."""

    def git(*args: str) -> None:
        subprocess.run(
            ["git", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        )

    git("init", "-q")
    git("config", "user.email", "tests@example.com")
    git("config", "user.name", "Tests")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "changelog.md").write_text("# Changelog\n", encoding="utf-8")
    (tmp_path / "code.py").write_text("x = 1\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "feat: first")
    git("tag", "v1.0.0")

    (tmp_path / "code.py").write_text("x = 2\n", encoding="utf-8")
    git("commit", "-qam", "fix: real change")
    (tmp_path / "docs" / "changelog.md").write_text(
        "# Changelog\n\n### Fixed\n\n- Real change\n", encoding="utf-8"
    )
    git("commit", "-qam", "docs: regenerate the changelog")

    monkeypatch.setattr(changelog, "ROOT", tmp_path)
    assert changelog.collect_bullets("v1.0.0", include_all=False) == [
        ("Fixed", "- Real change")
    ]


def test_check_without_tags_fails_only_in_ci(tmp_path, monkeypatch, capsys) -> None:
    changelog_md = tmp_path / "changelog.md"
    changelog_md.write_text("# Changelog\n\n## Unreleased\n", encoding="utf-8")
    monkeypatch.setattr(changelog, "CHANGELOG", changelog_md)
    monkeypatch.setattr(changelog, "_list_vtags", lambda: [])
    monkeypatch.delenv("CI", raising=False)
    assert changelog.main(["--check"]) == 0
    monkeypatch.setenv("CI", "true")
    assert changelog.main(["--check"]) == 1
    assert "no git tags found" in capsys.readouterr().out


def test_parse_subject_breaking_and_revert() -> None:
    assert changelog.parse_subject("feat(io)!: drop the legacy reader") == (
        "Added",
        "- **Breaking:** io: Drop the legacy reader",
    )
    # Breaking changes are listed even for otherwise skipped types.
    assert changelog.parse_subject("build!: require CMake 4") == (
        "Changed",
        "- **Breaking:** Require CMake 4",
    )
    assert changelog.parse_subject('Revert "fix(io): reject empty HDU"') == (
        "Changed",
        "- Revert: io: Reject empty HDU",
    )
    assert changelog.parse_subject('Revert "ci: tweak workflow"') is None
    assert changelog.is_conventional("feat(io)!: x")
    assert changelog.is_conventional('Revert "anything"')
    assert changelog.is_conventional("CI: no tests at a push")
    assert changelog.parse_subject("CI: no tests at a push") is None
    assert not changelog.is_conventional("Fix the thing")
    assert not changelog.is_conventional("wip: unknown type")


def test_check_fails_on_nonconventional_subject(tmp_path, monkeypatch, capsys) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "tests@example.com")
    git("config", "user.name", "Tests")
    (tmp_path / "docs").mkdir()
    changelog_md = tmp_path / "docs" / "changelog.md"
    changelog_md.write_text(
        "# Changelog\n\n## Unreleased\n\n### Fixed\n\n- Real change\n",
        encoding="utf-8",
    )
    (tmp_path / "code.py").write_text("x = 1\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "feat: first")
    git("tag", "v1.0.0")
    (tmp_path / "code.py").write_text("x = 2\n", encoding="utf-8")
    git("commit", "-qam", "fix: real change")

    monkeypatch.setattr(changelog, "ROOT", tmp_path)
    monkeypatch.setattr(changelog, "CHANGELOG", changelog_md)
    assert changelog.main(["--check"]) == 0

    (tmp_path / "code.py").write_text("x = 3\n", encoding="utf-8")
    git("commit", "-qam", "Tweak the thing")
    assert changelog.main(["--check"]) == 1
    assert "Tweak the thing" in capsys.readouterr().out


def test_curated_release_preserves_neighbours_and_link_references() -> None:
    before = "# Changelog\n\n## Unreleased\n\n## [1.4.0rc2] — 2026-12-01\n\n"
    after = "## [1.3.3] — 2026-11-20\n\nOlder notes\n\n[1.4.0rc2]: https://example.com/rc2\n"
    old = before + "Old generated bullets\n\n" + after
    notes = "### Fixed\n\n- Preserve scaled image values.\n"
    updated = changelog.curate_release(old, "1.4.0rc2", notes)
    assert updated == before + notes + "\n" + after
    assert changelog.curate_release(updated, "1.4.0rc2", notes) == updated
    with pytest.raises(ValueError, match="no changelog section"):
        changelog.curate_release(old, "1.4.0", notes)
    with pytest.raises(ValueError, match="headings"):
        changelog.curate_release(old, "1.4.0rc2", "## Another release")
