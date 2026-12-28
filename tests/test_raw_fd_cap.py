"""Images that were read stay open for the next read, up to TORCHFITS_MAX_CACHED_FDS.

Each has a descriptor of its own. Without a bound, a loop over N files would
leave N of them open for the life of the process, and the next open fails with
EMFILE.

The cap is read once, when the library is loaded, so it can only be set in a
child, and the images that are open are counted there too. The run without a bound
(``TORCHFITS_MAX_CACHED_FDS=0``) is the control: it proves that images stay open
at all, so a green bounded run is not vacuous.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time

import pytest
import torch

import torchfits

_FD_PROBE = textwrap.dedent(
    """
    import os, sys, time
    import torchfits
    import torch

    paths = sys.argv[1:]
    images = {(i.st_dev, i.st_ino) for i in map(os.stat, paths)}

    def open_images():
        # Python and the libraries have descriptors of their own.
        d = "/proc/self/fd" if os.path.isdir("/proc/self/fd") else "/dev/fd"
        count = 0
        for name in os.listdir(d):
            try:
                info = os.fstat(int(name))
            except OSError:
                continue  # that of the list itself
            count += (info.st_dev, info.st_ino) in images
        return count

    # While the process makes room for more descriptors in the background, that takes
    # one of its own, and not all images stay open. A second pass finds the room there.
    for _ in range(2):
        for p in paths:
            torchfits.read_subset(p, 0, 0, 0, 4, 4)
        time.sleep(0.2)
    retained = open_images()
    # Saving a different FITS file should preserve the warm read descriptors.
    torchfits.write(paths[0] + ".output.fits", torch.ones((4, 4)), overwrite=True)
    assert open_images() == retained, "write flushed unrelated raw descriptors"
    print(retained)
    """
)

N_FILES = 40
CAP = 8
# Files younger than this can change once more without a new time stamp, so
# their images are not kept.
MIN_AGE_S = 3.0


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    root = tmp_path_factory.mktemp("descriptors")
    data = torch.arange(64, dtype=torch.int16).reshape(8, 8)
    paths = [os.path.realpath(root / f"f{i:03d}.fits") for i in range(N_FILES)]
    for path in paths:
        torchfits.write(path, data)
    time.sleep(MIN_AGE_S + 0.5)
    return paths


def _retained(paths: list[str], cap: int) -> int:
    env = {**os.environ, "TORCHFITS_MAX_CACHED_FDS": str(cap)}
    result = subprocess.run(
        [sys.executable, "-c", _FD_PROBE, *paths],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return int(result.stdout.strip().splitlines()[-1])


@pytest.mark.skipif(
    not (os.path.isdir("/proc/self/fd") or os.path.isdir("/dev/fd")),
    reason="no per-process descriptor listing on this platform",
)
def test_shared_read_cache_does_not_retain_one_descriptor_per_path(paths):
    unbounded = _retained(paths, 0)
    assert unbounded >= N_FILES, (
        f"control: with the cap disabled {N_FILES} reads retained only "
        f"{unbounded} descriptors, so no image stays open"
    )
    bounded = _retained(paths, CAP)
    assert bounded <= CAP, (
        f"the shared read cache kept {bounded} descriptors open after "
        f"{N_FILES} reads with TORCHFITS_MAX_CACHED_FDS={CAP}"
    )


_RECENCY_PROBE = textwrap.dedent(
    """
    import os, sys
    import torchfits
    import torch
    import torch.utils.dlpack

    a, b, c, d = sys.argv[1:5]

    def open_paths():
        out = set()
        for e in os.listdir("/proc/self/fd"):
            try:
                out.add(os.readlink(os.path.join("/proc/self/fd", e)))
            except OSError:
                pass
        return out

    def held_after(*reads):
        for p in reads:
            torchfits.read_subset(p, 0, 0, 0, 2, 2)
        held = open_paths()
        return "".join(name for name, p in zip("abcd", (a, b, c, d)) if p in held)

    print(held_after(a, b), held_after(c, d), held_after(a, c, c), held_after(d, d))
    """
)


@pytest.mark.skipif(
    not os.path.isdir("/proc/self/fd"), reason="needs /proc/self/fd readlinks"
)
def test_raw_descriptor_cache_evicts_the_least_recently_read_path(paths):
    # A file that is read twice takes the place of the one that was not read for the
    # longest time. One that is read once does so only if it took long to open, which
    # depends on how busy the machine is.
    env = {**os.environ, "TORCHFITS_MAX_CACHED_FDS": "2"}
    result = subprocess.run(
        [sys.executable, "-c", _RECENCY_PROBE, *paths[:4]],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    first, once, twice, last = result.stdout.splitlines()[-1].split()
    assert first == "ab"
    assert len(once) == len(twice) == 2
    assert "c" in twice
    assert last == "cd"
