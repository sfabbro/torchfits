"""Threads that nobody waits for at the end of a program.

Python joins the threads of a ``ThreadPoolExecutor`` before a program may end, also after
Ctrl-C. Transfers can take minutes, and whatever they have not completed yet is left in a
state from which the next program goes on.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import Future
from queue import Empty, SimpleQueue
from typing import Any, TypeVar

_T = TypeVar("_T")


class DaemonPool:
    """At most ``most`` threads for any number of jobs, as a ``ThreadPoolExecutor``."""

    def __init__(self, most: int, name: str) -> None:
        self._most = most
        self._name = name
        self._jobs: SimpleQueue[
            tuple[Future[Any], Callable[..., Any], tuple[Any, ...]] | None
        ] = SimpleQueue()
        #: How many jobs wait or run.
        self._open = 0
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []

    def submit(self, work: Callable[..., _T], *args: Any) -> Future[_T]:
        """Let a thread do ``work(*args)``."""
        future: Future[_T] = Future()
        self._jobs.put((future, work, args))
        with self._lock:
            self._open += 1
            if len(self._threads) < min(self._open, self._most):
                name = f"{self._name}_{len(self._threads)}"
                thread = threading.Thread(target=self._work, name=name, daemon=True)
                self._threads.append(thread)
                thread.start()
        return future

    def _work(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            future, work, args = job
            result, error = None, None
            is_wanted = future.set_running_or_notify_cancel()
            if is_wanted:
                try:
                    result = work(*args)
                except BaseException as exc:
                    error = exc
            # Before somebody hears of the result, who then has another job for this thread.
            with self._lock:
                self._open -= 1
            if error is not None:
                future.set_exception(error)
            elif is_wanted:
                future.set_result(result)
            # Nobody keeps what the job has used while this thread waits.
            del job, future, work, args, result, error

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        """End the threads after the jobs so far, or after those that run now."""
        while cancel_futures:
            try:
                job = self._jobs.get_nowait()
            except Empty:
                break
            if job is not None:
                job[0].cancel()
        with self._lock:
            threads, self._threads = self._threads, []
        for _ in threads:
            self._jobs.put(None)
        if wait:
            for thread in threads:
                thread.join()
