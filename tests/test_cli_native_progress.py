"""``--progress`` inside one long native operation (compress tiles, verify bytes).

The tile-compressed image writes and the chunked checksum verification count
their work in a progress slot of the calling thread; with ``--progress`` the
CLI prints a ``  INPUT: P% (DONE/PLANNED UNIT)`` line on stderr while an
input runs -- for serially coded images too, and for each ``-J`` worker's
input.
"""

from __future__ import annotations

import re

import pytest
import torch

import torchfits
from torchfits.cli import common
from torchfits.cli.main import main


@pytest.fixture
def chatty(monkeypatch):
    monkeypatch.setattr(common, "NATIVE_PROGRESS_INTERVAL", 0.001)


def _lines(text: str, unit: str) -> list[tuple[int, int, int]]:
    found = re.findall(rf"(\d+)% \((\d+)/(\d+) {unit}\)", text)
    return [(int(p), int(d), int(t)) for p, d, t in found]


def _run(capfd, unit: str, inputs: set[str], *args: object) -> str:
    """What the command says when it has reported all of these inputs. The work takes a
    few milliseconds, and can be over before the thread that reports gets a processor."""
    for _ in range(50):
        assert main([str(arg) for arg in args]) == 0
        err = capfd.readouterr().err
        if set(_series(err, unit)) == inputs:
            return err
    raise AssertionError(err)


def test_compress_reports_tiles_while_it_runs(tmp_path, capfd, chatty):
    src = tmp_path / "big.fits"
    torchfits.write(str(src), torch.randn(3000, 512))
    out = tmp_path / "big.fits.fz"
    command = ("compress", "--progress", "--algorithm", "RICE_1")
    err = _run(capfd, "tiles", {str(src)}, *command, src, out)
    lines = _lines(err, "tiles")
    assert all(0 <= p <= 100 and d <= t == 3000 for p, d, t in lines)
    assert "[1/1]" in err


def test_verify_reports_bytes_while_it_runs(tmp_path, capfd, chatty):
    src = tmp_path / "sum.fits"
    torchfits.write(str(src), torch.randn(4096, 4096), checksum=True)
    err = _run(capfd, "bytes", {f"{src}:0"}, "verify", "--progress", src)
    lines = _lines(err, "bytes")
    assert all(0 <= done <= total for _p, done, total in lines)
    assert "[1/1]" in err


def test_no_progress_lines_without_the_flag(tmp_path, capfd, chatty):
    src = tmp_path / "q.fits"
    torchfits.write(str(src), torch.randn(3000, 512), checksum=True)
    assert (
        main(["compress", "--algorithm", "RICE_1", str(src), str(tmp_path / "q.fz")])
        == 0
    )
    assert main(["verify", str(src)]) == 0
    assert "%" not in capfd.readouterr().err


def test_chunked_checksums_match_cfitsio(tmp_path):
    """The chunked verification reports what CFITSIO's ffvcks would."""
    good = tmp_path / "good.fits"
    torchfits.write(str(good), torch.randn(700, 700), checksum=True)
    assert torchfits.verify_checksums(str(good), hdu=0)["ok"]
    raw = bytearray(good.read_bytes())
    raw[-3000] ^= 0xFF  # flip a data byte
    bad = tmp_path / "bad.fits"
    bad.write_bytes(bytes(raw))
    result = torchfits.verify_checksums(str(bad), hdu=0)
    assert not result["ok"]


def test_progress_of_a_multi_hdu_file_never_goes_backwards(tmp_path, capfd, chatty):
    import re as _re

    src = tmp_path / "mef.fits"
    torchfits.write(str(src), [torch.randn(1500, 512) for _ in range(3)])
    out = tmp_path / "mef.fits.fz"
    assert (
        main(["compress", "--progress", "--algorithm", "RICE_1", str(src), str(out)])
        == 0
    )
    err = capfd.readouterr().err
    by_label: dict[str, list[int]] = {}
    for label, pct in _re.findall(r"^  (.*?): (\d+)% \(", err, _re.M):
        by_label.setdefault(label, []).append(int(pct))
    assert by_label
    assert all(series == sorted(series) for series in by_label.values()), by_label


def test_a_zero_argument_build_parser_substitute_still_works(monkeypatch, tmp_path):
    from torchfits.cli import main as cli_main

    real = cli_main.build_parser
    monkeypatch.setattr(cli_main, "build_parser", lambda: real())
    path = tmp_path / "x.fits"
    torchfits.write(str(path), torch.zeros(2, 2))
    assert cli_main.main(["info", str(path)]) == 0


def _series(err: str, unit: str) -> dict[str, list[tuple[int, int, int]]]:
    found: dict[str, list[tuple[int, int, int]]] = {}
    for label, p, d, t in re.findall(
        rf"^  (.*?): (\d+)% \((\d+)/(\d+) {unit}\)", err, re.M
    ):
        found.setdefault(label, []).append((int(p), int(d), int(t)))
    return found


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(["-j", "1", "--algorithm", "RICE_1"], id="one-thread"),
        pytest.param(["--algorithm", "BZIP2_1"], id="bzip2"),
    ],
)
def test_serially_coded_images_report_their_tiles(tmp_path, capfd, monkeypatch, args):
    """The parallel encoder declines one thread and BZIP2_1; CFITSIO's serial
    write is then stored in bands of tile rows, each band's tiles counted."""
    monkeypatch.setattr(common, "NATIVE_PROGRESS_INTERVAL", 0.001)
    src = tmp_path / "serial.fits"
    # Large enough that nobody compresses it between two looks at the progress.
    torchfits.write(str(src), torch.randint(0, 3000, (3000, 4096), dtype=torch.int16))
    out = tmp_path / "serial.fits.fz"
    assert main(["compress", "--progress", *args, str(src), str(out)]) == 0
    series = _series(capfd.readouterr().err, "tiles")
    assert list(series) == [str(src)], series
    lines = series[str(src)]
    assert all(t == 3000 and d <= t for _p, d, t in lines)
    assert [d for _p, d, _t in lines] == sorted(d for _p, d, _t in lines)


def test_each_file_job_reports_its_own_input(tmp_path, capfd, monkeypatch):
    """Under -J each worker's native work counts in its own slot: one series
    per input, each rising to that input's own total."""
    monkeypatch.setattr(common, "NATIVE_PROGRESS_INTERVAL", 0.001)
    paths = []
    for rows in (2000, 3000):
        path = tmp_path / f"r{rows}.fits"
        torchfits.write(
            str(path),
            torch.randint(0, 3000, (rows, 512), dtype=torch.int16),
            checksum=True,
        )
        paths.append(str(path))
    args = ["--progress", "-J", "2"]
    command = ["compress", *args, "--algorithm", "RICE_1", *paths]
    err = _run(capfd, "tiles", set(paths), *command, "--out-dir", tmp_path / "o")
    series = _series(err, "tiles")
    for path, rows in zip(paths, (2000, 3000)):
        assert all(t == rows for _p, _d, t in series[path]), series[path]
        done = [d for _p, d, _t in series[path]]
        assert done == sorted(done)
    big = []
    for i in range(2):  # 64 MB each: summed in 23 chunks, seen by the poller
        path = tmp_path / f"v{i}.fits"
        torchfits.write(str(path), torch.randn(4096, 4096), checksum=True)
        big.append(str(path))
    _run(capfd, "bytes", {f"{p}:0" for p in big}, "verify", *args, *big)


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(["-j", "1", "--algorithm", "RICE_1"], id="rice-one-thread"),
        pytest.param(["--algorithm", "BZIP2_1"], id="bzip2"),
        pytest.param(
            ["-j", "1", "--algorithm", "HCOMPRESS_1"], id="hcompress-one-thread"
        ),
        pytest.param(
            ["--algorithm", "GZIP_2", "-q", "8", "--dither-seed", "3"], id="gzip2-float"
        ),
    ],
)
def test_progress_does_not_change_the_output(tmp_path, args):
    """Banded serial writes store the same bytes as one CFITSIO call (a float
    image is given a fixed dither seed: a clock-picked one differs anyway)."""
    src = tmp_path / "in.fits"
    if "-q" in args:
        torchfits.write(str(src), torch.randn(1500, 600) * 100)
    else:
        torchfits.write(
            str(src), torch.randint(-3000, 3000, (1500, 600), dtype=torch.int16)
        )
    plain, watched = tmp_path / "plain.fz", tmp_path / "watched.fz"
    assert main(["compress", *args, str(src), str(plain)]) == 0
    assert main(["compress", "--progress", *args, str(src), str(watched)]) == 0
    assert plain.read_bytes() == watched.read_bytes()
