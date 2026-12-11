"""Reproduce docs-04 performance and command claims."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path("/agent/repos/torchfits")
sys.path.insert(0, str(ROOT / "src"))

NEEDLES = (
    "0.2-0.3",
    "0.2–0.3",
    "0.26 GB",
    "89-162",
    "89–162",
    "in-memory list of tensors",
    "3.4 GiB",
    "7.2 GB",
    "0.3 GB",
    "9 MB",
)


def hits(needle: str) -> list[str]:
    found: list[str] = []
    for base in (ROOT / "src", ROOT / "scripts"):
        for path in base.rglob("*"):
            if not path.is_file() or path.suffix.lower() in {".png", ".fits", ".so"}:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if needle in text:
                found.append(str(path.relative_to(ROOT)))
    return found


def main() -> None:
    print("=== performance strings in src/ and scripts/ ===")
    for needle in NEEDLES:
        found = hits(needle)
        print(f"{needle!r} {len(found)}")
        for path in found:
            print(f"  {path}")

    scale = (ROOT / "tests/test_scale_large.py").read_text(encoding="utf-8")
    print("=== tests/test_scale_large.py ===")
    for needle in ("0.26", "0.2-0.3", "0.2–0.3", "0.3 GB", "psutil"):
        print(f"contains {needle!r}: {needle in scale}")
    print("module head:")
    for line in scale.splitlines()[:8]:
        print(f"  {line}")
    print("scan/rss lines in the 7.2 GB and 2^31 writer tests:")
    current = ""
    saw = False
    for index, line in enumerate(scale.splitlines(), start=1):
        if line.startswith("def test_"):
            if current:
                print(f"  {current}: matching lines {saw}")
            current = ""
            saw = False
            if line.startswith(
                "def test_table_rows_beyond_4gib_offsets"
            ) or line.startswith("def test_stream_writer_and_append_cross_2_31_rows"):
                current = line.split("(", 1)[0].removeprefix("def ")
        if current and (
            "scan" in line or "RSS" in line or "rss" in line or "600_000_000" in line
        ):
            saw = True
            print(f"  {index}: {line}")
    if current:
        print(f"  {current}: matching lines {saw}")

    from torchfits._io_engine.table_api import (
        _WHERE_WINDOW_BYTES,
        _WHERE_WINDOW_MAX_ROWS,
        _WHERE_WINDOW_MIN_ROWS,
        _where_window_rows,
    )

    header = {"NAXIS1": 1, "NAXIS2": 2_100_000_000}
    window = _where_window_rows(header, 1, -1)
    print("=== read_torch where window, 1-byte rows, 2.1e9 rows ===")
    print(
        "budget",
        _WHERE_WINDOW_BYTES,
        "min_rows",
        _WHERE_WINDOW_MIN_ROWS,
        "max_rows",
        _WHERE_WINDOW_MAX_ROWS,
    )
    print("window", window, "bytes", window[2] * 1)

    import torchfits
    import torchfits._table.interop as interop

    calls: list[tuple[str, str]] = []
    orig_read = interop.read
    orig_reader = interop.reader

    def spy_read(*args: object, **kwargs: object) -> object:
        calls.append(("read", str(args[0]) if args else ""))
        return orig_read(*args, **kwargs)

    def spy_reader(*args: object, **kwargs: object) -> object:
        calls.append(("reader", str(args[0]) if args else ""))
        return orig_reader(*args, **kwargs)

    interop.read = spy_read
    interop.reader = spy_reader

    print("=== write_parquet(parquet, fits) ===")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        fits = str(folder / "huge_catalog.fits")
        parquet = str(folder / "huge_catalog.parquet")
        torchfits.table.write(fits, {"MAG_G": [17.0, 19.0, 18.5]}, overwrite=True)
        calls.clear()
        torchfits.table.write_parquet(parquet, fits)
        print("magic", Path(parquet).read_bytes()[:4], "calls", calls)
        calls.clear()
        try:
            torchfits.table.write_parquet(str(folder / "from_parquet.fits"), parquet)
            print("swapped call returned")
        except Exception as exc:
            print("swapped", type(exc).__name__, str(exc).splitlines()[0])
        print("swapped calls", calls)


if __name__ == "__main__":
    main()
