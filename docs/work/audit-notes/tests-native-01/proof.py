"""read_header_dict cards are 3-tuples; the stub test accepts a 2-tuple declaration."""

# The built extension is loaded before torchfits is imported.
# ruff: noqa: E402
import importlib.util
import sys
import tempfile
from pathlib import Path
from typing import Any, get_args


def load(name: str, filename: str):
    path = f"/tmp/torchfits-build/src/torchfits/cpp_src/{filename}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


load("torchfits._core", "_core.cpython-312-x86_64-linux-gnu.so")
load("torchfits._C", "_C.cpython-312-x86_64-linux-gnu.so")

import torch

import torchfits
import torchfits._C as C

root = Path(tempfile.mkdtemp())
image = root / "img.fits"
torchfits.write(
    image, torch.arange(12, dtype=torch.float32).reshape(3, 4), overwrite=True
)
cards = C.read_header_dict(str(image), 0)


# The predicate in tests/test_native_stub.py for declared list[tuple[str, Any]].
def test_predicate(v):
    return isinstance(v, list) and all(isinstance(x, tuple) for x in v)


# What list[tuple[str, Any]] requires: each item is a pair whose first element is str.
declared_holds = isinstance(cards, list) and all(
    isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str)
    for item in cards
)
accurate_holds = isinstance(cards, list) and all(
    isinstance(item, tuple)
    and len(item) == 3
    and all(isinstance(part, str) for part in item)
    for item in cards
)
declared = list[tuple[str, Any]]
pair = get_args(get_args(declared)[0])

stub = Path("/agent/repos/torchfits/tests/test_native_stub.py").read_text(
    encoding="utf-8"
)
predicates_start = stub.index("    predicates: dict[str, object] = {")
predicates_end = stub.index("\n    }\n", predicates_start)
predicate_block = stub[predicates_start:predicates_end]
has_accurate = '"list[tuple[str, str, str]]"' in predicate_block
has_pair = '"list[tuple[str, Any]]"' in predicate_block

print("ncards", len(cards))
print("first", cards[0])
print("lengths", sorted({len(card) for card in cards}))
print("all_str", all(all(isinstance(part, str) for part in card) for card in cards))
print("declared", "list[tuple[str, Any]]", "args", pair, "nargs", len(pair))
print("test_predicate", test_predicate(cards))
print("declared_type_holds", declared_holds)
print("three_string_tuple_holds", accurate_holds)
print("predicate_block_has_pair", has_pair)
print("predicate_block_has_three_string", has_accurate)
