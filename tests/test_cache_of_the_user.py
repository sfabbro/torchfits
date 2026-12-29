"""The tests never touch the cache of who runs them."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import torchfits
from torchfits.cache import cache_root, remote_cache_root, sample_cache_root

INSIDE = """
import subprocess, sys
import pytest, torchfits
from torchfits._cache_store import tiers
from torchfits._io_engine.range_cache import range_cache_root
from torchfits.cache import cache_root, remote_cache_root, sample_cache_root

def clear():
    folders = [cache_root(), remote_cache_root(), sample_cache_root(), range_cache_root()]
    for folder in folders + [tier.root for tier in tiers()]:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "file").touch()
    torchfits.cache.clear_all_caches()

clear()

@pytest.fixture(scope="session", autouse=True)
def first():
    clear()

def test_clear():
    clear()
    subprocess.run([sys.executable, "-c", CHILD], check=True)

CHILD = "import torchfits; torchfits.cache.clear_all_caches()"
"""


def test_a_run_of_the_tests_leaves_the_cache_alone(tmp_path):
    places = {
        "HOME": tmp_path / "home",
        "XDG_CACHE_HOME": tmp_path / "xdg",
        "TORCHFITS_CACHE_DIR": tmp_path / "cache",
        "TORCHFITS_REMOTE_CACHE": tmp_path / "remote",
        "TORCHFITS_SAMPLE_CACHE": tmp_path / "samples",
        "TORCHFITS_RANGE_CACHE": tmp_path / "ranges",
        "TORCHFITS_LOCAL_CACHE": tmp_path / "local",
    }
    entry = "0123456789abcdef" * 2 + ".fits"
    kept = [place / name for place in places.values() for name in (entry, "a/file")]
    for path in kept:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    before = sorted(tmp_path.rglob("*"))
    tests = tmp_path / "tests"
    tests.mkdir()
    conftest = Path(__file__).with_name("conftest.py")
    (tests / "conftest.py").write_text(
        f"import sys; sys.path[:0] = [{str(conftest.parent)!r}]\n"
        f"exec(compile(open({str(conftest)!r}).read(), {str(conftest)!r}, 'exec'))\n"
    )
    (tests / "test_inside.py").write_text(INSIDE)
    temporary = tmp_path / "tmp"
    temporary.mkdir()
    path = os.pathsep.join([str(Path(torchfits.__file__).parents[1]), *sys.path])
    environment = {name: str(place) for name, place in places.items()}
    environment = {**os.environ, **environment, "PYTHONPATH": path}
    command = [sys.executable, "-P", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    done = subprocess.run(
        [*command, f"--basetemp={temporary / 'base'}", str(tests)],
        env={**environment, "TMPDIR": str(temporary)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    ours = {tests, temporary}
    after = [
        path
        for path in sorted(tmp_path.rglob("*"))
        if not ours & {path, *path.parents} and "__pycache__" not in path.parts
    ]
    assert after == before
    assert not list(temporary.glob("cache-of-the-tests-*"))


@pytest.mark.parametrize("root", [cache_root, remote_cache_root, sample_cache_root])
def test_the_folders_of_this_run(root):
    assert "cache-of-the-tests-" in str(root())
