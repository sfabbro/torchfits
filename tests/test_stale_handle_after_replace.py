"""A handle opened before its file was replaced must keep reading the file it opened.

The shared per-path metadata (raw fd, shape, scale) follows the path. After an
out-of-band replace, a fresh reader refreshed it in place, and an old handle
then read the new file's bytes at the old data offset, or picked up the new
file's BZERO.

Runs in a subprocess so the revalidation interval can be shortened.
"""

import os
import subprocess
import sys
import textwrap


def _run(code: str, tmp_path) -> str:
    env = dict(os.environ, TORCHFITS_SHARED_META_VALIDATE_INTERVAL_MS="0")
    res = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code), str(tmp_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    return res.stdout.strip()


def test_old_handle_does_not_read_replacement_bytes(tmp_path):
    out = _run(
        """
        import os, sys, torch, torchfits
        from torchfits import _native as C
        torchfits.read_num_hdus  # sets up the library for tensors
        d = sys.argv[1]
        p, newp = os.path.join(d, "a.fits"), os.path.join(d, "b.fits")
        old = torch.arange(64, dtype=torch.int16).reshape(8, 8)
        C.write_file(p, [{"data": old}], replace=True)
        header = {f"K{i:03d}": i for i in range(60)}  # moves the data offset
        C.write_file(newp, [{"data": old + 1000, "header": header}], replace=True)
        h = C.FitsFile(p)
        os.replace(newp, p)
        assert torchfits.read(p, 0).flatten()[0].item() == 1000
        assert torch.equal(h.read_image(0), old)
        print("ok")
        """,
        tmp_path,
    )
    assert out == "ok"


def test_old_handle_does_not_take_replacement_scale(tmp_path):
    out = _run(
        """
        import os, sys, torch, torchfits
        from torchfits import _native as C
        torchfits.read_num_hdus  # sets up the library for tensors
        d = sys.argv[1]
        p, newp = os.path.join(d, "a.fits"), os.path.join(d, "b.fits")
        old = torch.arange(64, dtype=torch.int16).reshape(8, 8)
        C.write_file(p, [{"data": old}], replace=True)
        C.write_file(newp, [{"data": old, "header": {"BZERO": 32768, "BSCALE": 1}}], replace=True)
        h = C.FitsFile(p)
        os.replace(newp, p)
        torchfits.read(p, 0)
        t = h.read_image(0)
        assert t.dtype == torch.int16, t.dtype
        assert torch.equal(t, old)
        print("ok")
        """,
        tmp_path,
    )
    assert out == "ok"


def test_old_handle_raw_read_keeps_reading_the_file_it_opened(tmp_path):
    """A raw read on an 8x8 uint8 image of ones returned the nines of the file
    that replaced it: its descriptor was opened by name after the replace."""
    out = _run(
        """
        import os, sys, torch, torchfits
        from torchfits import _native as C
        torchfits.read_num_hdus  # sets up the library for tensors
        d = sys.argv[1]
        p, newp = os.path.join(d, "a.fits"), os.path.join(d, "b.fits")
        ones = torch.ones(8, 8, dtype=torch.uint8)
        C.write_file(p, [{"data": ones}], replace=True)
        C.write_file(newp, [{"data": ones * 9}], replace=True)
        h = C.FitsFile(p)
        os.replace(newp, p)
        print(int(h.read_image(0, raw=True).flatten()[0]))
        """,
        tmp_path,
    )
    assert out == "1"
