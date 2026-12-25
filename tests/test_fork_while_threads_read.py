"""A process that forks while its threads read, as one with a data loader does.

The child has only the thread that forked. A lock that another thread held at
that moment stays locked there for ever, and the child used to wait for it.
"""

import os
import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")

SCRIPT = textwrap.dedent(
    """
    import os, signal, sys, threading, warnings
    import torch, torchfits

    warnings.simplefilter("ignore")  # Python warns about threads and forks
    folder, what = sys.argv[1:]
    images = [os.path.join(folder, f"image{i}.fits") for i in range(16)]
    tables = [os.path.join(folder, f"table{i}.fits") for i in range(16)]
    for image, table in zip(images, tables):
        torchfits.write(image, torch.zeros(4, 4))
        torchfits.insert_hdu(image, torch.ones(4, 4), header={"EXTNAME": "SCI"})
        torchfits.table.write(table, {"a": torch.arange(9)})

    READS = {
        "headers": lambda i: torchfits.read_header(images[i], 0),
        "tables": lambda i: torchfits.table.read_torch(tables[i], hdu=1),
        "where": lambda i: torchfits.table.read_torch(tables[i], hdu=1, where="a > 3"),
        "names": lambda i: torchfits.read(images[i], "SCI"),
        "writes": lambda i: torchfits.write(images[i] + ".new", torch.zeros(4, 4), overwrite=True),
    }
    for read in READS.values():
        read(0)  # so that no thread is in the middle of an import later
    stop = threading.Event()

    def loop(first):
        i = first
        while not stop.is_set():
            i = (i + 1) % 16
            READS[what](i)

    def child():
        signal.alarm(20)
        for name in READS:
            if name != "writes":
                READS[name](0)
        torchfits.write(os.path.join(folder, "child.fits"), torch.zeros(4, 4), overwrite=True)

    sys.setswitchinterval(1e-5)
    threads = [threading.Thread(target=loop, args=(5 * k,)) for k in range(3)]
    for thread in threads:
        thread.start()
    failed = 0
    for _ in range(40):
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                child()
                code = 0
            finally:
                os._exit(code)
        failed = os.waitpid(pid, 0)[1]
        if failed:
            break
    stop.set()
    for thread in threads:
        thread.join()
    sys.exit(f"a child ended with status {failed}" if failed else 0)
    """
)


@pytest.mark.parametrize("what", ["headers", "tables", "where", "names", "writes"])
def test_a_child_can_read_and_write(tmp_path, what):
    done = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(tmp_path), what],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
