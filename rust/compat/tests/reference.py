"""Builds CFITSIO as a shared library, for the tests that compare. Nothing else in this repository needs it.

    python rust/compat/tests/reference.py [TREE]

TREE is the source of CFITSIO 4.7.0 with the patches of torchfits 1.4.1, which `extern/vendor.sh` in torchfits makes. It
is looked up in $CFITSIO_TREE too.
"""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

TREE = Path(os.environ.get("CFITSIO_TREE", "~/astroai/torchfits/extern/cfitsio")).expanduser()
CACHE = Path(os.environ.get("TORCHFITS_REFERENCE", "~/.cache/torchfits/cfitsio")).expanduser()
FLAGS = (  # with -fsigned-char, CFITSIO writes the same messages on ARM as elsewhere
    "-O2 -fPIC -shared -w -ffp-contract=off -fsigned-char -D_REENTRANT -DHAVE_BZIP2=1 -DHAVE_FMEMOPEN -DHAVE_FTRUNCATE "
    "-DHAVE_UNISTD_H -DMINDIRECT=8640 -DNIOBUF=80"
).split()
# Programs, examples, and parts for other systems.
LEFT_OUT = """
    cookbook f77_wrap1 f77_wrap2 f77_wrap3 f77_wrap4 fitscopy fitsverify fpack fpackutil funpack imcopy iter_a iter_b
    iter_c smem speed testprog vmsieee windumpexts
""".split()


def build(tree=TREE):
    """The library, which is built only once for a tree."""
    tree = Path(tree)
    sources = sorted(path for path in tree.glob("*.c") if path.stem not in LEFT_OUT)
    if not sources:
        raise FileNotFoundError(f"there is no source of CFITSIO in {tree}. Set CFITSIO_TREE")
    content = hashlib.sha256(" ".join(FLAGS).encode())
    for path in sorted([*sources, *tree.glob("*.h")]):
        content.update(path.read_bytes())
    library = CACHE / content.hexdigest()[:16] / "libcfitsio.so"
    if not library.exists():
        library.parent.mkdir(parents=True, exist_ok=True)
        part = library.with_suffix(f".{os.getpid()}")
        command = ["gcc", *FLAGS, "-o", part, *(path.name for path in sources), "-lz", "-lbz2", "-lm", "-lpthread"]
        subprocess.run(command, cwd=tree, check=True)
        part.replace(library)
    return library


if __name__ == "__main__":
    print(build(*sys.argv[1:]))
