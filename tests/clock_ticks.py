"""The clock from which a file system takes the times of its files."""

from __future__ import annotations

import os
import time
from pathlib import Path


def wait_for_tick(path: str | os.PathLike[str]) -> None:
    """Wait until the filesystem clock has moved past ``path``'s ctime.

    Some kernels stamp file times once per clock tick (CANFAR's does), so an
    in-place rewrite in the same tick as the last write keeps the very same
    size, mtime and ctime, and no file signature can see it. A test that
    rewrites a file in place to check the change is noticed waits a tick first,
    as any real rewrite (rsync -t, cp -p, an editor) does.
    """
    target = Path(path)
    ref = os.stat(target).st_ctime_ns
    probe = target.with_name(target.name + ".tick")
    deadline = time.monotonic() + 5.0
    try:
        while time.monotonic() < deadline:
            probe.write_bytes(b"")
            if os.stat(probe).st_ctime_ns > ref:
                return
            time.sleep(0.001)
    finally:
        probe.unlink(missing_ok=True)
