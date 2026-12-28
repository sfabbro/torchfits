"""CFITSIO and this library can live in one process, whichever comes first, and each gets its own calls."""

import subprocess
import sys

import pytest
import reference
from both import HERE, OURS

SOURCE = """
#include "fitsio.h"

/* Where the data of the first HDU start. The two libraries have this member at different places. */
long long NAME(const char *path) {
    fitsfile *file;
    int status = 0;
    fits_open_file(&file, path, READONLY, &status);
    long long start = file->Fptr->datastart;
    fits_close_file(file, &status);
    return status ? -status : start;
}
"""
# RTLD_GLOBAL is what a program does that links one of them: its names come first for all that is loaded later.
PROGRAM = """
import ctypes, sys
for name in sys.argv[2:]:
    start = getattr(ctypes.CDLL(f"./{name}.so", ctypes.RTLD_GLOBAL), name)
    start.restype = ctypes.c_longlong
    print(start(sys.argv[1].encode()))
"""


@pytest.mark.parametrize("order", [("theirs", "ours"), ("ours", "theirs")])
def test_each_library_gets_its_own_calls(tmp_path, order):
    cards = ["SIMPLE  =                    T", "BITPIX  =                    8", "NAXIS   =                    1"]
    cards += ["NAXIS1  =                   10", *(f"COMMENT {i}" for i in range(40)), "END"]
    header = "".join(card.ljust(80) for card in cards).ljust(5760)
    (tmp_path / "file.fits").write_bytes(header.encode() + bytes(2880))
    (tmp_path / "client.c").write_text(SOURCE)
    theirs = reference.build()
    for name, library, header in ("theirs", theirs, reference.TREE), ("ours", OURS, HERE.parent / "include"):
        command = ["gcc", "-shared", "-fPIC", f"-DNAME={name}", f"-I{header}", "client.c", library, "-o", f"{name}.so"]
        subprocess.run([*command, f"-Wl,-rpath,{library.parent}"], cwd=tmp_path, check=True)
    answer = subprocess.run([sys.executable, "-c", PROGRAM, "file.fits", *order], cwd=tmp_path, capture_output=True)
    assert answer.stdout.split() == [b"5760", b"5760"], answer
