"""Builds the library before the tests that compare it with CFITSIO."""

import subprocess
from pathlib import Path


def pytest_configure():
    root = Path(__file__).resolve().parents[2]
    subprocess.run(["cargo", "build", "--quiet", "--release", "-p", "torchfits-compat"], cwd=root, check=True)
