"""The clock from which a file system takes the times of its files."""

from __future__ import annotations

import os
import time
from pathlib import Path


#: File systems whose files get their times from the clock of this machine.
_OF_THIS_MACHINE = {"btrfs", "ext2", "ext3", "ext4", "overlay", "tmpfs", "xfs", "zfs"}


def _is_of_this_machine(path: str | os.PathLike[str]) -> bool:
    device = os.stat(path).st_dev
    try:
        mounts = Path("/proc/self/mountinfo").read_text(errors="replace")
    except OSError:  # no Linux
        return True
    for line in mounts.splitlines():
        about, _, source = line.partition(" - ")
        if about.split()[2] == f"{os.major(device)}:{os.minor(device)}":
            return source.split()[0] in _OF_THIS_MACHINE
    return False


def wait_until_settled(*paths: str | os.PathLike[str]) -> None:
    """Wait until torchfits keeps what it learns about these files.

    It does so when each later change is sure to give them another time: after three
    seconds, or after a minute if the times can come from the clock of a server.
    """
    least = 3.2 if all(map(_is_of_this_machine, paths)) else 60.2
    last = max(os.stat(path).st_ctime for path in paths)
    time.sleep(min(max(last + least - time.time(), 0), least))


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
