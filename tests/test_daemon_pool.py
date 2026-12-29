"""The threads that transfer files (``torchfits._threads``)."""

from __future__ import annotations

import gc
import threading
import weakref

import pytest

from torchfits._threads import DaemonPool


def test_no_job_waits_while_another_thread_may_start():
    """Two jobs that wait for each other, again and again. A thread once counted as one
    without a job for a moment after it had got one."""
    pool = DaemonPool(2, "test")
    try:
        for _turn in range(3000):
            both = threading.Barrier(2)
            jobs = [pool.submit(both.wait, 20) for _ in range(2)]
            assert {job.result(30) for job in jobs} == {0, 1}
        assert len(pool._threads) == 2
    finally:
        pool.shutdown()


def test_one_job_after_the_other_needs_one_thread():
    pool = DaemonPool(8, "test")
    try:
        assert [pool.submit(abs, -i).result(10) for i in range(500)] == list(range(500))
        assert len(pool._threads) == 1
    finally:
        pool.shutdown()


def test_errors_and_jobs_that_are_cancelled():
    pool = DaemonPool(1, "test")
    begun, go_on = threading.Event(), threading.Event()

    def wait():
        begun.set()
        go_on.wait(20)

    first = pool.submit(wait)
    assert begun.wait(10)
    fails, cancelled, last = (
        pool.submit(int, "x"),
        pool.submit(int, "2"),
        pool.submit(int, "3"),
    )
    assert cancelled.cancel()
    go_on.set()
    assert first.result(10) is None and last.result(10) == 3
    with pytest.raises(ValueError, match="invalid literal"):
        fails.result(10)
    assert pool._open == 0
    pool.shutdown(cancel_futures=True)


def test_a_thread_keeps_nothing_of_its_last_job():
    class Big:
        pass

    pool = DaemonPool(1, "test")
    big = Big()
    gone = weakref.ref(big)
    assert pool.submit(id, big).result(10)
    del big
    pool.submit(int).result(10)  # by now, the thread is done with the first one
    gc.collect()
    assert gone() is None
    pool.shutdown()
