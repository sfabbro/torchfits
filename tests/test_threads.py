"""Threads for transfers: they do their jobs, and the end of a program does not wait."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap
import threading
import time

import pytest

from _web import image, serve
from torchfits._threads import DaemonPool


def test_jobs_get_done_by_few_threads():
    pool = DaemonPool(3, "some")
    names = set()

    def work(number: int) -> int:
        names.add(threading.current_thread().name)
        time.sleep(0.002)
        if number == 7:
            raise ValueError("seven")
        return number * 2

    futures = [pool.submit(work, number) for number in range(30)]
    values = [future.result() for i, future in enumerate(futures) if i != 7]
    assert values == [number * 2 for number in range(30) if number != 7]
    with pytest.raises(ValueError, match="seven"):
        futures[7].result()
    assert names == {"some_0", "some_1", "some_2"}
    pool.shutdown()
    assert not [t for t in threading.enumerate() if t.name.startswith("some_")]


def test_one_thread_is_enough_for_jobs_one_after_the_other():
    pool = DaemonPool(8, "single")
    for number in range(20):
        assert pool.submit(int, number).result() == number
        time.sleep(0.001)
    assert len(pool._threads) < 4
    pool.shutdown()


def test_jobs_that_have_not_begun_can_be_cancelled():
    pool = DaemonPool(1, "stopped")
    begun, go = threading.Event(), threading.Event()

    def first() -> str:
        begun.set()
        go.wait(20)
        return "first"

    futures = [pool.submit(first), pool.submit(str), pool.submit(str)]
    begun.wait(20)
    pool.shutdown(wait=False, cancel_futures=True)
    go.set()
    assert futures[0].result() == "first"
    assert futures[1].cancelled() and futures[2].cancelled()


CODE = """
    import signal, sys, time
    import torchfits
    from torchfits.data import FitsImageDataset

    # Programs that a shell starts in the background ignore Ctrl-C.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    urls = [f"{sys.argv[1]}/{number}.fits" for number in range(9)]
"""
LOOKS_AT_TWO_ITEMS = """
    dataset = FitsImageDataset(urls, return_label=False)
    dataset[0], dataset[1]
    print("ready", flush=True)
"""
WAITS_FOR_ALL = """
    print("ready", flush=True)
    torchfits.stage(urls)
"""


@pytest.mark.skipif(os.name != "posix", reason="sends signals")
@pytest.mark.parametrize("code", [LOOKS_AT_TWO_ITEMS, WAITS_FOR_ALL])
def test_a_program_ends_while_transfers_run(tmp_path, code):
    """It once went on until all of them were complete."""
    with serve() as web:
        web.files = {f"{number}.fits": image(number) for number in range(9)}
        web.wait = lambda path: 0.0 if path in ("0.fits", "1.fits") else 25.0
        env = {
            **os.environ,
            "TORCHFITS_ALLOW_PRIVATE_HOSTS": "1",
            "TORCHFITS_CACHE_DIR": str(tmp_path / "cache"),
        }
        program = subprocess.Popen(
            [
                sys.executable,
                "-c",
                textwrap.dedent(CODE) + textwrap.dedent(code),
                web.base,
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            assert program.stdout.readline() == b"ready\n"
            begin = time.monotonic()
            if code == WAITS_FOR_ALL:
                time.sleep(1.5)
                program.send_signal(signal.SIGINT)
            errors = program.communicate(timeout=60)[1]
        finally:
            program.kill()
        assert time.monotonic() - begin < 15, errors
        assert (b"KeyboardInterrupt" in errors) == (code == WAITS_FOR_ALL)
