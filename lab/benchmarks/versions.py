"""Compare two versions of torchfits: images, headers and tables, from memory and from disk, and all ways to write.

    python benchmarks/versions.py FOLDER [--old PYTHON --new PYTHON [GROUP ...]]

Each interpreter belongs to an environment that has one version. FOLDER keeps the files that the measurements need, and
the times of each version, `old.json` and `new.json`. Every group of measurements is a process of its own, and the
versions take turns. A run adds its times to those that are there already, so run it several times. At the end there is
a table with the best time of each version, and without interpreters there is only the table.

The images are those of the corpus that are here. What comes from a cold disk was dropped from the page cache before,
which only Linux can do.
Everything runs on one thread, unless it says something else, because a busy machine makes several threads wait for each
other.
"""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

LOCK = "/tmp/bolide-timing.lock"
SIDE, MANY = 64, 1000
CAN_DROP = hasattr(os, "posix_fadvise")
# Files of the corpus that differ in their codec, the type of their numbers, or their tiles.
SURVEYS = ["LS10", "DES", "CFHT", "PS1", "ZTF", "LCO", "LS10-maskbits", "HMI"]
CODECS = [None, "RICE_1", "GZIP_1", "GZIP_2", "HCOMPRESS_1", "BZIP2_1", "PLIO_1"]


class Clock:
    """Takes the times of one group, when nobody else on this machine takes times."""

    def __init__(self):
        self.times = {}

    def __call__(self, name, work, prepare=None, share=1, seconds=0.4):
        """Work for so many `seconds`, or once if that takes longer. Remember the best time of `work`, divided by
        `share`, which says how often it does the same.

        If there is a function `prepare`, `work` gets what it returns, and its own time does not count.
        """
        with open(LOCK, "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            best, end = float("inf"), time.perf_counter() + seconds
            while best == float("inf") or time.perf_counter() < end:
                request = [prepare()] if prepare else []
                start = time.perf_counter()
                work(*request)
                best = min(best, time.perf_counter() - start)
        self.times[name] = best / share


def use_threads(n):
    import torch

    import torchfits

    torch.set_num_threads(n)
    torchfits.set_num_threads(n)


def surveys():
    """The name, the path, the HDU and the shape of each image."""
    import torchfits

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from gate import corpus

    for file in corpus.files(SURVEYS):
        if file.is_here:
            path, hdu = str(file.local), file.hdus[0]
            header = torchfits.read_header(path, hdu)
            prefix = "ZNAXIS" if "ZNAXIS" in header else "NAXIS"
            yield file.name, path, hdu, (int(header[f"{prefix}2"]), int(header[f"{prefix}1"]))


def warm(path):
    Path(path).read_bytes()


def drop(path):
    with open(path, "rb") as file:
        os.fsync(file.fileno())
        os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return path


def plain(folder):
    """The same for images without compression."""
    for dtype in "int16", "float32":
        yield f"plain {dtype}", str(plain_image(folder, dtype)), 0, (4096, 4096)


def images(clock, folder):
    """Whole images."""
    import torchfits

    for name, path, hdu, _ in [*surveys(), *plain(folder)]:
        read = partial(torchfits.read_tensor, hdu=hdu)
        warm(path)
        clock(f"{name}: whole image, ms", partial(read, path))
        use_threads(4)
        clock(f"{name}: whole image on 4 threads, ms", partial(read, path))
        use_threads(1)
        if CAN_DROP:
            clock(f"{name}: whole image from a cold disk, ms", read, partial(drop, path))


def cutouts(clock, folder):
    """Cutouts of 64 x 64 at random places."""
    for name, path, hdu, shape in [*surveys(), *plain(folder)]:
        cutouts_of(clock, name, path, hdu, shape)


def cutouts_of(clock, name, path, hdu, shape):
    import numpy as np

    import torchfits

    rng = np.random.default_rng(1)

    def places(n):
        return np.stack([rng.integers(0, size - SIDE + 1, n) for size in reversed(shape)], 1).tolist()

    def places_on_disk(n):
        drop(path)
        return places(n)

    def read(reader, places):
        for x, y in places:
            reader.read_subset(x, y, x + SIDE, y + SIDE)

    def visit(places):
        with torchfits.open_subset_reader(path, hdu) as reader:
            read(reader, places)

    def in_one_call(places):
        torchfits.read_cutouts(path, hdu, places, SIDE)

    some = partial(places, MANY)
    at_once = in_one_call if hasattr(torchfits, "read_cutouts") else visit  # version 1.4.1 has only the loop
    warm(path)
    clock(f"{name}: open and read a cutout, µs", visit, partial(places, 1))
    clock(f"{name}: open and read {MANY} one by one, µs each", visit, some, MANY)
    clock(f"{name}: read {MANY} at once, µs each", at_once, some, MANY)
    with torchfits.open_subset_reader(path, hdu) as reader:
        end = time.perf_counter() + 1
        for _ in range(3):  # until version 2.0 knows all tiles
            if time.perf_counter() < end:
                read(reader, some())
        clock(f"{name}: a later cutout, µs", partial(read, reader), some, MANY)
    if CAN_DROP:
        clock(f"{name}: a cutout from a cold disk, ms", visit, partial(places_on_disk, 1))
        clock(f"{name}: 100 from a cold disk, ms", visit, partial(places_on_disk, 100))


def small(clock, folder):
    """Many files with 64 x 64 float32 numbers."""
    import torchfits
    from torchfits import data

    image = pixels("float32", SIDE)
    paths = [str(kept(folder / f"small-{i}.fits", partial(torchfits.write, data=image))) for i in range(256)]
    for path in paths:
        warm(path)
    n = len(paths)
    clock("small files: read_tensor, µs each", lambda: [torchfits.read_tensor(path) for path in paths], share=n)
    clock("small files: read, µs each", lambda: [torchfits.read(path) for path in paths], share=n)
    clock("small files: read_batch, µs each", lambda: torchfits.read_batch(paths), share=n)
    loader = data.make_loader(data.FitsImageDataset(paths * 16), batch_size=64, num_workers=2, shuffle=True)

    def running():
        batches = iter(loader)
        next(batches)  # the time to start the workers does not count
        return batches

    clock("small files: data loader with 2 workers, µs each", list, running, 16 * n - 64)


def headers(clock, folder):
    """Headers, and the ways to open a file and to change its HDUs."""
    import torchfits

    cards, image, last = {f"KEY{i}": i / 7 for i in range(200)}, pixels("float32", SIDE), 40
    files = [folder / f"headers-{i}.fits" for i in range(100)]
    ones = [str(kept(path, partial(torchfits.write, data=image, header=cards))) for path in files]
    many = str(kept(folder / "headers-many.fits", partial(torchfits.write, data=[pixels("int16", SIDE)] * (last + 1))))
    copy = str(folder / f"copy-{os.getpid()}.fits")

    def forget(paths, drop_too=False):
        torchfits.clear_all_caches()
        for path in paths:
            drop(path) if drop_too else warm(path)
        return paths

    def all_headers(paths):
        for path in paths:
            with torchfits.open(path) as file:
                for hdu in file:
                    len(hdu.header)

    def fresh(source):
        return shutil.copyfile(source, copy)

    def each(work, *arguments):
        return lambda paths: [work(path, *arguments) for path in paths]

    first, again = partial(forget, ones), lambda: ones
    clock("header: 200 cards of a new file, µs", each(torchfits.read_header), first, 100)
    clock("header: the same once more, µs", each(torchfits.read_header), again, 100)
    clock(
        "header: 3 of 200 cards of a new file, µs", each(torchfits.read_keys, ["KEY5", "KEY90", "NAXIS1"]), first, 100
    )
    clock("header: the last of 41 HDUs of a new file, µs", each(torchfits.read_header, last), partial(forget, [many]))
    clock("header: all of a new file with 1 HDU, µs", all_headers, first, 100)
    clock("header: all of a new file with 41 HDUs, µs", all_headers, partial(forget, [many]))
    clock("header: how many HDUs a new file has, µs", each(torchfits.read_num_hdus), partial(forget, [many]))
    clock("header: the shape of a new image, µs", each(torchfits.read_shape), first, 100)
    if CAN_DROP:
        cold, coldest = partial(forget, ones, True), partial(forget, [many], True)
        clock("header: 200 cards from a cold disk, µs", each(torchfits.read_header), cold, 100)
        clock("header: the last of 41 HDUs from a cold disk, µs", each(torchfits.read_header, last), coldest)
    change = torchfits.update_header
    clock("change file: one card, µs", each(change, {"KEY5": 1.5}), lambda: [fresh(ones[0])])
    clock("change file: 100 new cards, µs", each(change, {f"NEW{i}": i for i in range(100)}), lambda: [fresh(ones[0])])
    image = pixels("int16", SIDE)
    clock(
        "change file: insert an HDU into 41, ms",
        lambda path: torchfits.insert_hdu(path, image, 5),
        partial(fresh, many),
    )
    clock(
        "change file: replace 1 of 41 HDUs, ms",
        lambda path: torchfits.replace_hdu(path, 5, image),
        partial(fresh, many),
    )
    clock("change file: delete 1 of 41 HDUs, ms", lambda path: torchfits.delete_hdu(path, 5), partial(fresh, many))
    clock(
        "checksum: write that of 64 MB, ms", torchfits.write_checksums, partial(fresh, plain_image(folder, "float32"))
    )
    clock("checksum: verify that of 64 MB, ms", partial(torchfits.verify_checksums, copy))
    os.unlink(copy)


def pixels(dtype, side):
    """A sky with some structure and noise."""
    import numpy as np
    import torch

    y, x = np.mgrid[:side, :side]
    noise = np.random.default_rng(2).normal(0, 3, (side, side))
    sky = 1000 + 200 * np.sin(x / 50) * np.cos(y / 70) + noise
    return torch.from_numpy(sky.astype(dtype))


def plain_image(folder, dtype):
    import torchfits

    return kept(folder / f"plain-{dtype}.fits", lambda path: torchfits.write(path, pixels(dtype, 4096)))


def kept(path, write):
    """The path of a file, which is written if it is not there."""
    if not path.exists():
        part = path.with_name(f"part-{path.name}")
        write(str(part))
        part.rename(path)
    return path


def writes(clock, folder):
    """Images of 2048 x 2048 with every codec."""
    import torchfits

    path = folder / f"written-{os.getpid()}.fits"
    for dtype in "int16", "float32":
        image = pixels(dtype, 2048)
        for codec in CODECS[:-1] if dtype == "float32" else CODECS:  # PLIO_1 knows no floats
            write = partial(torchfits.write, str(path), image, overwrite=True, compress=codec or False)
            clock(f"write {dtype}, {codec or 'plain'}, ms", write)
    image = pixels("float32", SIDE)
    many = [partial(torchfits.write, str(path), image, overwrite=True)] * 100
    clock("write small files, µs each", lambda: [write() for write in many], share=100)
    path.unlink()


def columns(rows, n):
    """`n` columns of four types with random numbers."""
    import torch

    torch.manual_seed(3)
    kinds = [torch.float32, torch.float64, torch.int32, torch.int16]
    return {f"c{i}": (torch.rand(rows) * 30_000).to(kinds[i % 4]) for i in range(n)}


def strings(rows):
    import pyarrow

    return pyarrow.table({"name": [f"source {i:08d}" for i in range(rows)], "id": range(rows)})


def lists(rows):
    import numpy as np
    import pyarrow

    ends = np.concatenate([[0], np.random.default_rng(4).integers(0, 100, rows).cumsum()])
    values = pyarrow.array(np.arange(ends[-1], dtype="f4"))
    return pyarrow.table({"id": range(rows), "flux": pyarrow.ListArray.from_arrays(ends.astype("i4"), values)})


def tables(clock, folder):
    """Reads of tables: 1,000,000 rows of 50 columns, and special columns."""
    import numpy as np
    import torch

    from torchfits import data, table

    rows, rng = 1_000_000, np.random.default_rng(5)

    def written(name, content, **options):
        path = kept(folder / f"table-{name}.fits", lambda path: table.write(path, content(), **options))
        warm(path)
        return str(path)

    def places():
        return rng.integers(0, rows, 1000).tolist()

    wide, some = written("wide", lambda: columns(rows, 50)), ["c3", "c20", "c41"]
    clock("table: all 50 columns, ms", lambda: table.read_torch(wide))
    clock("table: 3 of 50 columns, ms", lambda: table.read_torch(wide, columns=some))
    clock("table: all 50 columns to Arrow, ms", lambda: table.read(wide))
    for share in "1 %", "50 %":
        where = f"c0 < {300 * int(share[:-2])}"
        clock(f"table: all columns where {share} of the rows match, ms", partial(table.read_torch, wide, where=where))
        clock(f"table: 3 columns where {share} match, ms", partial(table.read_torch, wide, columns=some, where=where))
    if CAN_DROP:
        clock("table: all 50 columns from a cold disk, ms", table.read_torch, partial(drop, wide))
        clock(
            "table: 3 of 50 columns from a cold disk, ms", partial(table.read_torch, columns=some), partial(drop, wide)
        )
    clock("table: 1,000 random rows at once, ms", lambda rows: table.read(wide, rows=rows), places)

    def one_by_one(rows):
        for i in rows:
            table.read_torch(wide, row_slice=(i, i + 1))

    clock("table: a random row, µs", one_by_one, places, 1000)
    lazy = data.FitsTableDataset(wide, lazy=True)
    clock("table: a random row from a dataset, µs", lambda rows: [lazy[i] for i in rows], places, 1000)
    path = written("strings", lambda: strings(rows))
    clock("table: strings of 1,000,000 rows, ms", partial(table.read, path))
    path = written("lists", lambda: lists(100_000))
    clock("table: variable arrays of 100,000 rows, ms", partial(table.read_torch, path))
    clock("table: variable arrays of 100,000 rows to Arrow, ms", partial(table.read, path))
    path = written("ascii", lambda: columns(200_000, 4), table_type="ascii")
    clock("table: ASCII table of 200,000 rows, ms", partial(table.read_torch, path))
    path = written("bits", lambda: {"flags": torch.rand(rows, 16) < 0.5}, schema={"flags": {"format": "16X"}})
    clock("table: bits of 1,000,000 rows, ms", partial(table.read_torch, path))


def changes(clock, folder):
    """Writes and changes of tables."""
    import torch

    from torchfits import table

    rows, path, copy = 1_000_000, folder / f"changed-{os.getpid()}.fits", folder / f"copy-{os.getpid()}.fits"
    ten, few = columns(rows, 10), columns(1000, 10)
    new = torch.arange(rows, dtype=torch.float64)
    write = partial(table.write, str(path), overwrite=True)
    clock("write table: 1,000,000 rows of 10 columns, ms", partial(write, ten))
    clock("write table: strings of 1,000,000 rows, ms", partial(write, strings(rows)))
    clock("write table: variable arrays of 100,000 rows, ms", partial(write, lists(100_000)))
    clock("write table: ASCII, 200,000 rows, ms", partial(write, columns(200_000, 4), table_type="ascii"))
    clock("write table: compressed, 1,000,000 rows, ms", partial(write, ten, compress=True))
    clock("table: compressed, 1,000,000 rows, ms", partial(table.read_torch, str(path)))

    def fresh():
        return str(shutil.copyfile(copy, path))

    def append(path):
        for _ in range(20):
            table.append_rows(path, few)

    table.write(str(copy), ten)
    clock("change table: append 1,000 rows, 20 times, ms each", append, fresh, 20)
    clock("change table: update 1,000 rows, ms", lambda path: table.update_rows(path, few, slice(5000, 6000)), fresh)
    clock("change table: update a column, ms", lambda path: table.replace_column(path, "c1", new), fresh)
    clock("change table: insert a column, ms", lambda path: table.insert_column(path, "new", new, index=3), fresh)
    clock("change table: insert 1,000 rows, ms", lambda path: table.insert_rows(path, few, row=10), fresh)
    clock("change table: delete 1,000 rows, ms", lambda path: table.delete_rows(path, slice(10, 1010)), fresh)
    path.unlink()
    copy.unlink()


GROUPS = {
    "images": images,
    "cutouts": cutouts,
    "headers": headers,
    "small": small,
    "writes": writes,
    "tables": tables,
    "changes": changes,
}


def measure(group, folder):
    clock = Clock()
    use_threads(1)
    GROUPS[group](clock, folder)
    print(json.dumps(clock.times))


def compare(folder, pythons, groups):
    folder.mkdir(parents=True, exist_ok=True)
    for group in groups:
        for label, python in pythons.items():
            command = [python, __file__, folder, "--measure", group]
            done = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True)
            add(folder / f"{label}.json", json.loads(done.stdout.splitlines()[-1]))
            print(group, label, "is done", file=sys.stderr)


def add(path, times):
    known = json.loads(path.read_text()) if path.exists() else {}
    for name, seconds in times.items():
        known.setdefault(name, []).append(seconds)
    path.write_text(json.dumps(known, indent=1))


def print_table(folder):
    old, new = (json.loads((folder / f"{label}.json").read_text()) for label in ("old", "new"))
    print("| | old | new | times as fast |\n| --- | --- | --- | --- |")
    for name in old:
        if name in new:
            a, b, scale = min(old[name]), min(new[name]), 1e6 if "µs" in name else 1e3
            print(f"| {name} | {a * scale:,.3g} | {b * scale:,.3g} | {a / b:.2f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("groups", nargs="*", metavar="GROUP", help=f"some of: {', '.join(GROUPS)}")
    parser.add_argument("--old", metavar="PYTHON")
    parser.add_argument("--new", metavar="PYTHON")
    parser.add_argument("--measure", choices=GROUPS, help=argparse.SUPPRESS)
    asked = parser.parse_args()
    if asked.measure:
        return measure(asked.measure, asked.folder)
    if asked.old and asked.new:
        compare(asked.folder, {"old": asked.old, "new": asked.new}, asked.groups or GROUPS)
    print_table(asked.folder)


if __name__ == "__main__":
    main()
