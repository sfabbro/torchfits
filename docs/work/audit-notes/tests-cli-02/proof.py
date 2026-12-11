"""setkey template commentary cards drop a space CFITSIO keeps.

The order test requires the stripped cards. CFITSIO's template parser does not.

LD_LIBRARY_PATH=/tmp/torchfits-build/src/torchfits/cpp_src \
PYTHONPATH=/agent/repos/torchfits/src \
/tmp/tf-venv/bin/python docs/work/audit-notes/tests-cli-02/proof.py
"""

# The built extension is loaded before torchfits is imported.
# ruff: noqa: E402
from __future__ import annotations

import ctypes
import importlib.util
import sys
import tempfile
from pathlib import Path


def _load(name: str, filename: str) -> None:
    path = f"/tmp/torchfits-build/src/torchfits/cpp_src/{filename}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


_load("torchfits._core", "_core.cpython-312-x86_64-linux-gnu.so")
_load("torchfits._C", "_C.cpython-312-x86_64-linux-gnu.so")

import torch

import torchfits
from torchfits.cli.main import main

LINES = (
    "COMMENT  first",
    "HISTORY  second",
    "COMMENT  third",
    "        OBJECT NGC1",
)
EXPECTED = (
    "COMMENT first",
    "HISTORY second",
    "COMMENT third",
    "        OBJECT NGC1",
)

lib = ctypes.CDLL("/tmp/torchfits-build/src/torchfits/cpp_src/libtorchfits_core.so")
lib.ffgthd.argtypes = [
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
]
lib.ffgthd.restype = ctypes.c_int


def cfitsio_card(line: str) -> str:
    card = ctypes.create_string_buffer(81)
    kind = ctypes.c_int()
    status = ctypes.c_int(0)
    rc = lib.ffgthd(line.encode("ascii"), card, ctypes.byref(kind), ctypes.byref(status))
    if rc > 0 or status.value > 0:
        raise RuntimeError(f"ffgthd {line!r} rc={rc} status={status.value}")
    return card.value.decode("ascii").rstrip("\0").rstrip()


def torchfits_cards(root: Path) -> list[str]:
    image = root / "img.fits"
    torchfits.write(
        str(image),
        torch.zeros(4, 4),
        header={"OBJECT": "M31", "OLDKEY": 1, "JUNK": "x"},
    )
    template = root / "order.txt"
    template.write_text("".join(f"{line}\n" for line in LINES))
    code = main(["setkey", str(image), "--template", str(template)])
    if code != 0:
        raise RuntimeError(f"setkey exited {code}")
    raw = image.read_bytes()[:2880].decode("ascii")
    cards = [raw[i : i + 80] for i in range(0, 2880, 80)]
    commentary = [
        card.rstrip()
        for card in cards
        if card[:8] in ("COMMENT ", "HISTORY ", " " * 8)
    ]
    return [card for card in commentary if card][-4:]


def main_proof() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        got = torchfits_cards(Path(tmp))
    print("template lines:")
    for line in LINES:
        print(f"  {line!r}")
    print("test requires:")
    for line in EXPECTED:
        print(f"  {line!r}")
    print("torchfits stored:")
    for line in got:
        print(f"  {line!r}")
    print("cfitsio ffgthd:")
    for line in LINES:
        print(f"  {cfitsio_card(line)!r}")
    print("test matches torchfits:", tuple(got) == EXPECTED)
    print(
        "test matches cfitsio:",
        tuple(cfitsio_card(line) for line in LINES) == EXPECTED,
    )


if __name__ == "__main__":
    main_proof()
