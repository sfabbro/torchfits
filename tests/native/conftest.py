"""What several files of tests need. They compare the native module with other readers, and a file of tests whose
reader is not installed is left out. The last lines of the output name these files."""

import importlib.util
import re
import sys
from pathlib import Path

import pytest

# The gate that judges kernels has code that some tests need too, and the list of real files.
sys.path.append(str(Path(__file__).resolve().parents[2] / "lab"))

LEFT_OUT = {}


def pytest_ignore_collect(collection_path):
    if not collection_path.match("test_*.py"):
        return None
    names = re.findall(r"^(?:from|import) (\w+)", collection_path.read_text(encoding="utf-8"), re.M)
    others = {name for name in names if name in ("astropy", "fitsio", "numpy")}
    helpers = ("against_astropy", "made_by_astropy", "test_changes")
    others |= {"astropy" for name in names if name in helpers}
    missing = sorted(name for name in others if importlib.util.find_spec(name) is None)
    if missing:
        LEFT_OUT[collection_path.name] = missing
        return True
    return None


def pytest_terminal_summary(terminalreporter):
    for name, missing in sorted(LEFT_OUT.items()):
        terminalreporter.write_line(f"left out: tests/native/{name}, which needs {' and '.join(missing)}")


@pytest.fixture
def quick_disk(tmp_path):
    """For tests that expect what only a disk of this machine can do: files that stay open or mapped, and reads that are
    quicker than somebody who writes all the time."""
    mounts = Path("/proc/self/mountinfo")
    if not mounts.exists():
        return tmp_path
    # A line for each: "36 35 98:0 /root /place options - ext4 device more"
    places = [line.split(" - ") for line in mounts.read_text(encoding="utf-8").splitlines()]
    kinds = {Path(first.split()[4]): last.split()[0] for first, last in places}
    kind = next(kinds[place] for place in [tmp_path.resolve(), *tmp_path.resolve().parents] if place in kinds)
    if kind not in ("ext4", "xfs", "btrfs", "tmpfs", "overlay", "zfs"):
        pytest.skip(f"{tmp_path} is on {kind}, and this needs a disk of this machine")
    return tmp_path


@pytest.fixture(scope="session")
def survey_images():
    """For tests that need the images of `python -m gate corpus fetch`. Without them, they are left out."""
    # Not everybody who runs some of the tests has all that this one needs.
    from gate import probes

    try:
        probes._survey_images()
    except FileNotFoundError as missing:
        pytest.skip(str(missing))
