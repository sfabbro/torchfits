"""Every change of a file that the user may read, but not write, or that is in a folder
where they may not make files. It works, or there is an error that says why."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import torchfits
from test_no_room_left import CHANGES, IMAGE, OTHERS, _files

#: These write a whole new file under the name of the old one, as a program does that
#: removes the old one first. The permission to write the old one does not matter.
WRITERS = (
    "image",
    "compressed image",
    "image in blocks",
    "HDUs",
    "table",
    "compressed table",
    "texts",
    "cells of any length",
    "writer",
)
#: These change some bytes of the file, and need no other file.
IN_PLACE = (
    "append_rows",
    "insert_rows",
    "update_rows",
    "delete_rows",
    "drop_columns",
    "rename_columns",
    "card",
    "write_subset",
    "write_checksums",
)


def _change_without_permission(folder: Path, what: str) -> None:
    for name, change in CHANGES.items():
        for entry in folder.iterdir():
            entry.unlink()
        path = folder / "a.fits"
        torchfits.write(str(path), torch.arange(3000.0).reshape(50, 60))
        table = {"C": torch.arange(400), "D": torch.zeros(400)}
        torchfits.insert_hdu(str(path), table, 1)
        torchfits.insert_hdu(str(path), IMAGE, 2)
        if name.startswith(OTHERS):
            change(str(path))
        before = _files(folder)
        mode = path.stat().st_mode  # an access list of the folder can say more than 644
        if what == "file":
            path.chmod(0o444)
            is_possible = name in WRITERS or name.startswith(OTHERS)
            reasons = ["read-only", "Permission denied", "not writable"]
        else:
            folder.chmod(0o555)
            is_possible = name in IN_PLACE
            reasons = [f"{word} {path}" for word in ("Cannot write", "Cannot edit")]
        try:
            change(str(path))
        except PermissionError as error:
            assert not is_possible, (name, error)
            assert any(reason in str(error) for reason in reasons), (name, error)
            assert ".tmp" not in str(error), (name, error)
            assert _files(folder) == before, name
        else:
            assert is_possible, name
            assert _files(folder).keys() == before.keys(), name
            mode = 0o444 if what == "file" else mode & 0o777
            assert path.stat().st_mode & 0o777 == mode, name
        folder.chmod(0o755)


@pytest.mark.skipif(sys.platform == "win32", reason="has other permissions")
@pytest.mark.parametrize("what", ["file", "folder"])
def test_a_change_without_the_permission(tmp_path, what):
    command = [sys.executable, "-P", __file__, str(tmp_path), what]
    if os.geteuid() == 0:
        # An administrator may write everything, unless they give up this right.
        rights = "--bounding-set=-dac_override,-dac_read_search"
        command = ["setpriv", rights, *command]
        if shutil.which("setpriv") is None:
            pytest.skip("needs setpriv to give up rights")
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    done = subprocess.run(
        command, capture_output=True, text=True, timeout=120, env=environment
    )
    assert done.returncode == 0, done.stderr[-3000:]


if __name__ == "__main__":
    os.umask(0o022)
    _change_without_permission(Path(sys.argv[1]), sys.argv[2])
