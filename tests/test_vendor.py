"""extern/vendor.sh: extern/rawlight is the pinned commit, a link of the developer, or left as it was."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    any(shutil.which(tool) is None for tool in ("bash", "git", "tar", "cargo")),
    reason="extern/vendor.sh needs bash, git, tar and cargo",
)


def run(*command: object, cwd: Path) -> str:
    done = subprocess.run(
        [str(word) for word in command], cwd=cwd, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


class Project:
    """A torchfits with nothing but `extern`, and a repository with a small crate."""

    def __init__(self, root: Path) -> None:
        self.extern, self.repo = root / "torchfits" / "extern", root / "rawlight"
        self.target = self.extern / "rawlight"
        self.extern.mkdir(parents=True)
        shutil.copy(ROOT / "extern" / "vendor.sh", self.extern)
        (self.repo / "compat").mkdir(parents=True)
        for name, folder in (("rawlight", self.repo), ("compat", self.repo / "compat")):
            (folder / "src").mkdir()
            (folder / "src" / "lib.rs").touch()
            (folder / "Cargo.toml").write_text(f'[package]\nname = "{name}"\n')
        with open(self.repo / "Cargo.toml", "a") as file:
            file.write('[workspace]\nmembers = ["compat"]\n')
        run("cargo", "generate-lockfile", "--offline", cwd=self.repo)
        run("git", "init", "-q", cwd=self.repo)
        self.commit("first")

    def commit(self, text: str) -> None:
        (self.repo / "README.md").write_text(text)
        run("git", "add", "-A", cwd=self.repo)
        who = ("-c", "user.name=t", "-c", "user.email=t@example.org")
        run("git", *who, "commit", "-q", "-m", text, cwd=self.repo)

    def pin(self, tree: str | None = None) -> None:
        commit, right = run(
            "git", "rev-parse", "HEAD", "HEAD^{tree}", cwd=self.repo
        ).split()
        (self.extern / "VERSIONS.txt").write_text(
            f"# a comment\nrawlight_repo={self.repo}\nrawlight_commit={commit}\nrawlight_tree={tree or right}\n"
        )

    def vendor(self, *arguments: object) -> subprocess.CompletedProcess[str]:
        command = ["bash", self.extern / "vendor.sh", *arguments]
        return subprocess.run(command, capture_output=True, text=True)

    def content(self) -> str:
        return (self.target / "README.md").read_text()


@pytest.fixture
def project(tmp_path: Path) -> Project:
    project = Project(tmp_path)
    project.pin()
    return project


def test_the_pinned_commit_is_fetched_once(project: Project) -> None:
    done = project.vendor()
    assert done.returncode == 0, done.stderr
    assert project.content() == "first"
    assert not (project.target / ".git").exists()
    assert "vendored-sources" in (project.target / ".cargo/config.toml").read_text()

    project.commit("second")
    assert project.vendor().returncode == 0
    assert project.content() == "first"  # nobody moved the pin
    project.pin()
    assert project.vendor().returncode == 0
    assert project.content() == "second"

    shutil.rmtree(project.repo)
    done = project.vendor()
    assert (done.returncode, done.stdout) == (0, "")
    assert [path.name for path in project.extern.glob(".rawlight*")] == []


def test_another_tree_is_refused_and_replaces_nothing(project: Project) -> None:
    assert project.vendor().returncode == 0
    project.commit("second")
    project.pin(tree="0" * 40)
    done = project.vendor()
    assert done.returncode == 1
    assert "and not 0000" in done.stderr
    assert project.content() == "first"


def test_a_link_to_a_copy_of_the_developer_stays(project: Project) -> None:
    assert project.vendor().returncode == 0
    assert project.vendor("--from", project.repo).returncode == 0
    assert project.target.resolve() == project.repo.resolve()
    done = project.vendor()
    assert done.returncode == 0 and "is a link to" in done.stdout
    assert project.target.is_symlink()
    assert project.vendor("--from", project.extern).returncode == 1


def test_a_folder_from_elsewhere_is_not_replaced(project: Project) -> None:
    project.target.mkdir()
    for arguments in [(), ("--from", project.repo)]:
        done = project.vendor(*arguments)
        assert done.returncode == 1 and "Remove it first" in done.stderr
        assert project.target.is_dir() and not project.target.is_symlink()


def test_the_repository_names_a_commit_and_a_tree() -> None:
    text = (ROOT / "extern" / "VERSIONS.txt").read_text()
    for name in ("commit", "tree"):
        assert re.search(rf"^rawlight_{name}=[0-9a-f]{{40}}$", text, re.MULTILINE)
