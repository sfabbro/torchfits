"""Progress callbacks and cancellation of long operations.

``progress=`` callbacks receive :class:`torchfits.Progress` events; an
exception raised from one (``KeyboardInterrupt`` included) or a Ctrl-C in the
middle of a write leaves no partial output and no temp file behind. The CLI's
multi-file commands report ``[k/N] INPUT`` with ``--progress`` and exit 130
on an interrupt with only complete outputs on disk.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch

import torchfits
import torchfits.table as tt


def _batches(n: int = 4, rows: int = 100):
    for i in range(n):
        yield pa.record_batch({"A": pa.array(np.arange(rows) + i * rows)})


def _listing(directory: Path) -> list[str]:
    return sorted(os.listdir(directory))


def test_table_write_stream_reports_rows(tmp_path):
    path = tmp_path / "t.fits"
    events: list[torchfits.Progress] = []
    tt.write(str(path), _batches(), progress=events.append)
    assert [e.done for e in events] == [100, 200, 300, 400]
    assert {e.total for e in events} == {None}
    assert {e.unit for e in events} == {"rows"}
    assert {e.path for e in events} == {str(path)}
    assert torchfits.read_nrows(str(path)) == 400


def test_table_write_single_table_reports_once(tmp_path):
    path = tmp_path / "t.fits"
    events: list[torchfits.Progress] = []
    tt.write(str(path), {"A": np.arange(7)}, progress=events.append)
    assert events == [torchfits.Progress(7, 7, "rows", str(path))]


@pytest.mark.parametrize("compress", [False, "GZIP_2"])
@pytest.mark.parametrize("cancel", [KeyboardInterrupt, RuntimeError])
def test_cancelled_table_stream_leaves_nothing(tmp_path, compress, cancel):
    path = tmp_path / "t.fits"

    def stop(event: torchfits.Progress) -> None:
        if event.done >= 200:
            raise cancel("stop")

    with pytest.raises(cancel):
        tt.write(str(path), _batches(), progress=stop, compress=compress)
    assert _listing(tmp_path) == []


def test_cancelled_overwrite_keeps_the_old_file(tmp_path):
    path = tmp_path / "t.fits"
    tt.write(str(path), {"A": np.arange(3)})
    before = path.read_bytes()

    def stop(event: torchfits.Progress) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        tt.write(str(path), _batches(), overwrite=True, progress=stop)
    assert path.read_bytes() == before
    assert _listing(tmp_path) == ["t.fits"]


def test_interrupted_image_write_leaves_nothing(tmp_path, monkeypatch):
    import torchfits._C as cpp

    def interrupted(path, *args, **kwargs):
        Path(path).write_bytes(b"SIMPLE  =" + b" " * 100)  # a partial file
        raise KeyboardInterrupt

    monkeypatch.setattr(cpp, "write_fits_file", interrupted)
    with pytest.raises(KeyboardInterrupt):
        torchfits.write(str(tmp_path / "i.fits"), torch.zeros(4, 4))
    assert _listing(tmp_path) == []


def test_interrupted_image_stream_leaves_nothing(tmp_path):
    path = tmp_path / "mosaic.fits"
    with pytest.raises(KeyboardInterrupt):
        with torchfits.image.writer(str(path), (64, 64), torch.float32) as w:
            w.write(torch.zeros(32, 64))
            raise KeyboardInterrupt
    assert _listing(tmp_path) == []


def _inputs(tmp_path: Path, n: int = 3) -> list[str]:
    paths = []
    for i in range(n):
        p = tmp_path / f"in{i}.fits"
        torchfits.write(str(p), torch.full((16, 16), float(i)))
        paths.append(str(p))
    return paths


def test_cli_progress_lines(tmp_path, capsys):
    from torchfits.cli.main import main

    inputs = _inputs(tmp_path)
    out = tmp_path / "out"
    assert (
        main(["compress", *inputs, "--out-dir", str(out), "-J", "1", "--progress"]) == 0
    )
    err = capsys.readouterr().err.splitlines()
    assert err == [f"[{k}/3] {p}" for k, p in enumerate(inputs, start=1)]
    # Off by default.
    assert (
        main(
            [
                "decompress",
                *map(str, sorted(out.iterdir())),
                "--out-dir",
                str(tmp_path / "back"),
            ]
        )
        == 0
    )
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("jobs", ["1", "2"])
def test_cli_interrupt_leaves_only_complete_outputs(
    tmp_path, monkeypatch, capsys, jobs
):
    from torchfits.cli import cmds_compress
    from torchfits.cli.main import main

    inputs = _inputs(tmp_path)
    out = tmp_path / "out"
    real = cmds_compress._compress_to
    calls = []

    def flaky(input_path, output_path, **kwargs):
        calls.append(input_path)
        if input_path == inputs[1]:
            Path(output_path).write_bytes(b"SIMPLE  =" + b" " * 100)  # partial
            raise KeyboardInterrupt
        return real(input_path, output_path, **kwargs)

    monkeypatch.setattr(cmds_compress, "_compress_to", flaky)
    assert main(["compress", *inputs, "--out-dir", str(out), "-J", jobs]) == 130
    assert "interrupted" in capsys.readouterr().err
    left = _listing(out)
    # Only finished outputs, each a complete compressed file; no temp files.
    # --out-dir names outputs like fpack: NAME.fz
    assert "in1.fits.fz" not in left
    assert all(name.startswith("in") and name.endswith(".fits.fz") for name in left), (
        left
    )
    for name in left:
        source = tmp_path / name.removesuffix(".fz")
        assert torch.equal(
            torchfits.read(str(out / name), hdu=1), torchfits.read(str(source))
        )


def test_stage_progress_can_cancel(tmp_path):
    (tmp_path / "src").mkdir()
    sources = _inputs(tmp_path / "src")
    dest = tmp_path / "staged"
    seen: list[torchfits.staging.StageProgress] = []

    def stop(event):
        seen.append(event)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        torchfits.stage(sources, to=str(dest), progress=stop, workers=1)
    assert len(seen) == 1
    # Only complete entries (and their lock / metadata sidecars, and the
    # small-copy directory lock) remain.
    for name in _listing(dest):
        if name.startswith("."):
            assert name.endswith((".fits.lock", ".fits.json")) or (
                name == ".small-copies.lock"
            ), name
        else:
            got = (dest / name).read_bytes()
            assert any(got == Path(s).read_bytes() for s in sources), name
