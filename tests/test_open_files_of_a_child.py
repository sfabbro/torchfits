"""A child process of a fork, and the files that its parent has open.

It has a copy of each reader and each writer. The readers must give both the right
bytes. An unfinished file is that of the parent alone.
"""

import os
import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")


def run(script, *args):
    code = textwrap.dedent(script)
    done = subprocess.run(
        [sys.executable, "-c", code, *map(str, args)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stdout + done.stderr[-4000:]
    return done.stdout


READS = """
    import os, random, sys
    import torch, torchfits

    folder, what = sys.argv[1:]
    path = os.path.join(folder, "a.fits")
    image = torch.arange(900 * 700, dtype=torch.int32).reshape(900, 700)
    if what == "rows":
        torchfits.table.write(path, {"a": image.flatten()})
        rows = torchfits.open_table_reader(path)
        read = lambda y, x: rows.read_torch(["a"], y * 700 + 1, 700)["a"][x : x + 9]
        right = lambda y, x: image[y, x : x + 9]
    else:
        packed = what.startswith("compressed")
        torchfits.write(path, image, **({"compress": "RICE_1"} if packed else {}))
        if what.endswith("list"):
            hdu = torchfits.open(path)[int(packed)]
            read = lambda y, x: hdu.data[y : y + 9, x : x + 9]
        else:
            cutout = torchfits.open_subset_reader(path, hdu=int(packed))
            read = lambda y, x: cutout(x, y, x + 9, y + 9)
        right = lambda y, x: image[y : y + 9, x : x + 9]

    def wrong(seed):
        numbers = random.Random(seed)
        places = [(numbers.randrange(891), numbers.randrange(691)) for _ in range(300)]
        return sum(not torch.equal(read(*at).int(), right(*at)) for at in places)

    assert wrong(0) == 0
    children = []
    for seed in range(1, 4):
        pid = os.fork()
        if pid == 0:
            code = 99
            try:
                code = min(wrong(seed), 98)
            finally:
                os._exit(code)
        children.append(pid)
    failed = wrong(4)
    codes = [os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) for pid in children]
    assert (failed, codes) == (0, [0, 0, 0]), (failed, codes)
"""


@pytest.mark.parametrize(
    "what",
    ["list", "compressed list", "cutouts", "compressed cutouts", "rows"],
)
def test_a_child_and_its_parent_read_the_same_file(tmp_path, what):
    """They had one position in the file: each got the bytes of the other's place."""
    run(READS, tmp_path, what)


WRITES = """
    import gc, os, sys
    import torch, torchfits
    from torchfits import image, table

    folder, kind = sys.argv[1:]
    pixels = torch.arange(90 * 50, dtype=torch.int32).reshape(90, 50)

    def begin(path):
        if kind in ("append", "overwrite"):
            torchfits.write(path, torch.zeros(4, 4))
            return table.writer(path, **{kind: True})
        if kind == "compressed table":
            return table.writer(path, compress=True)
        if kind == "table":
            return table.writer(path)
        tiles = {"compress": "RICE_1", "tile_shape": (10, 50)}
        return image.writer(path, (90, 50), "int32", **("comp" in kind and tiles or {}))

    def rows(i):
        part = pixels[10 * i : 10 * i + 10]
        return part if "image" in kind else {"a": part.flatten()}

    def refused(call, *args):
        try:
            call(*args)
        except RuntimeError as error:
            assert "belongs to the process that has opened it" in str(error), error
        else:
            raise AssertionError("the child went on with the file of its parent")

    def child(way, writers):
        if way == "drops it":
            writers.clear()
            gc.collect()
        elif way == "aborts it":
            writers[0].abort()
        elif way == "writes":
            refused(writers[0].write, rows(0))
        elif way == "closes it":
            refused(writers[0].close)
        elif way == "leaves with":
            try:
                with writers[0]:
                    raise KeyError
            except KeyError:
                pass

    for way in ("ends", "drops it", "aborts it", "writes", "closes it", "leaves with"):
        path = os.path.join(folder, way + ".fits")
        writers = [begin(path)]
        for i in range(3):
            writers[0].write(rows(i))
        pid = os.fork()
        if pid == 0:
            child(way, writers)
            sys.exit(0)  # with all that Python and C do at the end of a program
        assert os.waitpid(pid, 0)[1] == 0, way
        for i in range(3, 9):
            writers[0].write(rows(i))
        writers[0].close()
        if "image" in kind:
            found = torchfits.read(path, hdu=int("comp" in kind))
        else:
            found = table.read_torch(path, hdu=writers[0].hdu)["a"].reshape(90, 50)
        assert torch.equal(found, pixels), way
    left = [name for name in os.listdir(folder) if name.startswith(".")]
    assert not left, left
"""


@pytest.mark.parametrize(
    "kind",
    [
        *("table", "append", "overwrite", "compressed table"),
        *("image", "compressed image"),
    ],
)
def test_the_unfinished_file_is_that_of_the_parent(tmp_path, kind):
    """A child removed it, published it, or wrote into it."""
    run(WRITES, tmp_path, kind)


def test_an_hdu_that_a_thread_asks_for_its_pixels(tmp_path):
    """The lock of the HDU stayed locked in the child."""
    run(
        """
        import os, signal, sys, threading
        import torch, torchfits
        from torchfits._hdu import tensor_hdu

        path = os.path.join(sys.argv[1], "a.fits")
        torchfits.write(path, torch.ones(4, 4))
        hdu = torchfits.open(path)[0]
        inside, go_on = threading.Event(), threading.Event()

        class SlowView(tensor_hdu.DataView):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                if threading.current_thread() is not threading.main_thread():
                    inside.set()
                    go_on.wait()

        tensor_hdu.DataView = SlowView
        thread = threading.Thread(target=lambda: hdu.data)
        thread.start()
        inside.wait()
        pid = os.fork()
        if pid == 0:
            signal.alarm(20)
            os._exit(int(hdu.data[0:4, 0:4].sum()) != 16)
        go_on.set()
        assert os.waitpid(pid, 0)[1] == 0
        """,
        tmp_path,
    )


def test_the_staged_files_are_those_of_the_parent(tmp_path):
    """A child that ended removed them."""
    run(
        """
        import os, sys
        import torch, torchfits
        from torchfits.staging import StageResult

        path = os.path.join(sys.argv[1], "a.fits")
        torchfits.write(path, torch.ones(4, 4))
        what = dict(root=sys.argv[1], fetched=[path], bytes_fetched=0, seconds=0.0)
        staged = StageResult(
            {"a": path}, manifest=None, cleanup=True, created=[path], **what
        )
        with staged:
            pid = os.fork()
            if pid == 0:
                sys.exit(0)
            assert os.waitpid(pid, 0)[1] == 0
            assert torchfits.read(path).sum() == 16
        assert not os.path.exists(path)
        """,
        tmp_path,
    )
