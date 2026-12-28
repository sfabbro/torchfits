"""What several files of tests need."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # `gate`, which nobody installs


@pytest.fixture(scope="session")
def survey_images():
    """For tests that need the images of `python -m gate corpus fetch`. Without them, they are left out."""
    from gate import probes

    try:
        probes._survey_images()
    except FileNotFoundError as missing:
        pytest.skip(str(missing))
