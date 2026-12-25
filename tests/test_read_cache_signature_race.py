"""A rewrite that lands during a read must not be pinned in the read cache.

A read with its header took the file signature *after* reading, so data read
from the old file was cached under the new file's signature and then served
as current.
"""

import torch
from bolide import _native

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
            torchfits.write(self.path, torch.zeros(5, 5), overwrite=True)
        return data


_open = _native.FitsFile


def test_rewrite_during_read_is_not_pinned(tmp_path, monkeypatch):
    path = str(tmp_path / "r6.fits")
    torchfits.write(path, torch.ones(4, 4))
    monkeypatch.setattr(_native, "FitsFile", _RewrittenAfterRead)
    old, header = torchfits.read(path, return_header=True)
    assert _RewrittenAfterRead.fired and old.shape == (4, 4)
    assert int(header["NAXIS1"]) == 4
    monkeypatch.undo()
    new, header = torchfits.read(path, return_header=True)
    assert new.shape == (5, 5) and int(header["NAXIS1"]) == 5
