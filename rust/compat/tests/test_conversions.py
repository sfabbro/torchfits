"""Conversions of numbers and values, compared with CFITSIO on random input."""

import os
import random
import subprocess
from ctypes import c_char, c_int, c_longlong, c_short
from pathlib import Path

import pytest
import reference
from both import Both, Out

ROOT = Path(__file__).resolve().parents[2]


def test_functions_that_fitsio_h_does_not_have():
    """All types, scales and missing values, and the texts of ASCII tables and cards."""
    command = "cargo test --quiet --release -p torchfits-compat --test cfitsio".split()
    done = subprocess.run(
        command, cwd=ROOT, env=os.environ | {"CFITSIO_LIBRARY": str(reference.build())}, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize(("name", "number"), [("fffstri2", c_short), ("fffstrint", c_int), ("fffstri8", c_longlong)])
def test_texts_to_integers(name, number):
    both, chance = Both(), random.Random(2)
    for _ in range(2000):
        count, width = chance.randrange(1, 9), chance.randrange(1, 12)
        text = bytes(chance.choices(b"  -+.0123456789", (9, 9, 1, 1, 1) + (2,) * 10, k=count * width)) + b"\0"
        blank, checks = chance.choice([b"\1", b"", b"-", b"1"]), chance.randrange(2)
        missing = Out(c_int, start=c_int(0))
        arguments = Out(c_char, len(text), start=text), count, 1.0, 0.0, width, 1.0, checks, blank, 7, None
        both.call(name, *arguments, missing, Out(number, count), only_good=True)
