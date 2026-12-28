"""A rewrite that lands during a read must not be pinned in the read cache.

A read with its header took the file signature *after* reading, so data read
from the old file was cached under the new file's signature and then served
as current.
"""

import torch
from torchfits import _native

import torchfits


class _RewrittenAfterRead:
    """An open file that another program replaces after the first read of it."""

    fired = False

    def __init__(self, path):
        self.path = path
        self.file = _open(path)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.file.close()

    def __getattr__(self, name):
        return getattr(self.file, name)

    def read_image(self, *args, **kwargs):
        data = self.file.read_image(*args, **kwargs)
        if not _RewrittenAfterRead.fired:
            _RewrittenAfterRead.fired = True
            _write(self.path, 5)
        return data


_open = _native.FitsFile


def _write(path, size):
    # Only the pixels of compressed images are kept.
    pixels = torch.full((size, size), size, dtype=torch.int16)
    torchfits.write(path, pixels, compress="RICE_1", overwrite=True)


def test_rewrite_during_read_is_not_pinned(tmp_path, monkeypatch):
    path = str(tmp_path / "r6.fits")
    _write(path, 4)
    monkeypatch.setattr(_native, "FitsFile", _RewrittenAfterRead)
    old, header = torchfits.read(path, 1, return_header=True)
    assert _RewrittenAfterRead.fired and old.shape == (4, 4)
    assert header["ZNAXIS1"] == 4
    monkeypatch.undo()
    new, header = torchfits.read(path, 1, return_header=True)
    assert new.shape == (5, 5) and header["ZNAXIS1"] == 5
