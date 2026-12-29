"""``torchfits compress`` / ``decompress`` -F, -D and -T (fpack / funpack parity)."""

from __future__ import annotations

import json

import pytest
import torch

import torchfits
from torchfits.cli.main import main


def _images(tmp_path, n=2):
    paths = []
    for i in range(n):
        path = tmp_path / f"img{i}.fits"
        torchfits.write(str(path), (torch.arange(64 * 64) % 97).reshape(64, 64).short())
        paths.append(path)
    return paths


def test_in_place_rewrites_each_input_under_its_name(tmp_path):
    paths = _images(tmp_path)
    before = [torchfits.read(str(p)) for p in paths]
    assert main(["compress", "-F", "--algorithm", "RICE_1", *map(str, paths)]) == 0
    for path, data in zip(paths, before):
        assert (
            torchfits.read_header(str(path), 1, decompress=False)["ZCMPTYPE"]
            == "RICE_1"
        )
        assert torch.equal(torchfits.read(str(path), hdu=1), data)
    assert main(["decompress", "-F", *map(str, paths)]) == 0
    for path, data in zip(paths, before):
        assert torchfits.read_num_hdus(str(path)) == 1
        assert torch.equal(torchfits.read(str(path)), data)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["img0.fits", "img1.fits"]


def test_delete_input_only_after_the_output_is_complete(tmp_path):
    paths = _images(tmp_path)
    out = tmp_path / "packed"
    assert main(["compress", "-D", "--out-dir", str(out), *map(str, paths)]) == 0
    assert not any(p.exists() for p in paths)
    assert sorted(p.name for p in out.iterdir()) == ["img0.fits.fz", "img1.fits.fz"]
    # A failed output keeps its input: PLIO_1 refuses floats.
    floats = tmp_path / "f.fits"
    torchfits.write(str(floats), torch.rand(8, 8))
    code = main(["compress", "-D", "--algorithm", "PLIO_1", str(floats)])
    assert code != 0 and floats.exists() and not (tmp_path / "f.fits.fz").exists()


def test_delete_input_treats_every_path_as_an_input(tmp_path):
    """Like fpack / funpack -D: two paths are two INPUTs, each written beside
    itself -- never INPUT OUTPUT, which deleted one file and overwrote the
    other."""
    paths = _images(tmp_path)
    data = [torchfits.read(str(p)) for p in paths]
    assert main(["compress", "-D", *map(str, paths)]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "img0.fits.fz",
        "img1.fits.fz",
    ]
    packed = sorted(tmp_path.iterdir())
    assert main(["decompress", "-D", *map(str, packed)]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["img0.fits", "img1.fits"]
    for path, expected in zip(paths, data):
        assert torch.equal(torchfits.read(str(path)), expected)
    # A name the output cannot be derived from is refused before anything runs.
    assert main(["decompress", "-D", str(paths[0])]) == 2
    assert (
        main(["compress", "-D", str(tmp_path / "img0.fits"), str(tmp_path / "x.fz")])
        == 2
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["img0.fits", "img1.fits"]


def test_interrupt_under_jobs_keeps_the_inputs_still_in_flight(tmp_path, monkeypatch):
    import threading
    import time

    from torchfits.cli import cmds_compress

    paths = _images(tmp_path)
    started = threading.Event()
    real = cmds_compress._rewrite_file

    def rewrite(src, dst, **kwargs):
        if src.endswith("img1.fits"):
            started.wait(5)
            raise KeyboardInterrupt  # Ctrl-C while img0 is still running
        started.set()
        time.sleep(0.3)
        real(src, dst, **kwargs)

    monkeypatch.setattr(cmds_compress, "_rewrite_file", rewrite)
    assert main(["compress", "-D", "-J", "2", *map(str, paths)]) == 130
    assert all(p.exists() for p in paths)


@pytest.mark.parametrize(
    "argv",
    [
        ["compress", "-F", "-D", "x.fits"],
        ["compress", "-F", "-o", "y.fits", "x.fits"],
        ["compress", "-F", "x.fits[1]"],
        ["compress", "-F", "https://example.org/x.fits"],
        ["compress", "-T", "-F", "x.fits"],
        ["compress", "-T", "--out-dir", "o", "x.fits"],
        ["decompress", "-D", "missing.fits", "out.fits"],
        ["compress", "-D", "--split", "hdu", "--out-dir", "o", "x.fits"],
        ["decompress", "-F", "--split", "hdu", "--out-dir", "o", "x.fits"],
    ],
)
def test_input_rewrite_usage_errors(tmp_path, monkeypatch, argv):
    monkeypatch.chdir(tmp_path)
    torchfits.write("x.fits", torch.zeros(4, 4))
    assert main(argv) == 2
    assert torchfits.read_num_hdus("x.fits") == 1  # untouched


def test_test_mode_reports_every_codec_and_writes_nothing(tmp_path, capsys):
    (path,) = _images(tmp_path, 1)
    floats = tmp_path / "f.fits"
    torchfits.write(str(floats), torch.rand(32, 32))
    assert main(["compress", "-T", "--json", str(path), str(floats)]) == 0
    records = json.loads(capsys.readouterr().out)
    assert {r["file"] for r in records} == {str(path), str(floats)}
    by = {(r["file"], r["algorithm"]): r for r in records}
    rice = by[(str(path), "RICE_1")]
    assert rice["ratio"] > 1 and rice["bytes"] > 0 and rice["seconds"] >= 0
    assert "error" in by[(str(floats), "PLIO_1")]  # PLIO_1 cannot hold floats
    assert sorted(p.name for p in tmp_path.iterdir()) == ["f.fits", "img0.fits"]
    assert main(["compress", "-T", str(path)]) == 0
    assert "RICE_1" in capsys.readouterr().out


def test_test_mode_measures_a_compressed_input_against_its_pixels(tmp_path, capsys):
    """A .fz input is expanded once; every codec's ratio is against the
    uncompressed bytes, so it matches the plain file's within the padding."""
    (plain,) = _images(tmp_path, 1)
    packed = tmp_path / "img0.fits.fz"
    assert main(["compress", str(plain), str(packed), "--algorithm", "RICE_1"]) == 0
    capsys.readouterr()
    ratios = {}
    for path in (plain, packed):
        assert main(["compress", "-T", "--json", str(path)]) == 0
        records = json.loads(capsys.readouterr().out)
        ratios[path] = {r["algorithm"]: r["ratio"] for r in records if "ratio" in r}
    for codec, ratio in ratios[plain].items():
        assert ratios[packed][codec] == pytest.approx(ratio, rel=0.05), codec


def test_test_mode_measures_what_compress_writes(tmp_path, capsys):
    """-T encodes what compress would: a tile-compressed table stays
    compressed (compress copies it), and --table compresses plain tables."""
    import numpy as np

    ztab = tmp_path / "ztab.fits"
    torchfits.table.write(str(ztab), {"X": np.arange(5000)}, compress=True)
    out = tmp_path / "ztab.fits.fz"
    assert main(["compress", str(ztab), str(out)]) == 0
    capsys.readouterr()
    assert main(["compress", "-T", "--json", "--algorithm", "GZIP_1", str(ztab)]) == 0
    gzip = next(
        r for r in json.loads(capsys.readouterr().out) if r["algorithm"] == "GZIP_1"
    )
    assert gzip["bytes"] == out.stat().st_size
    plain = tmp_path / "tab.fits"
    torchfits.table.write(str(plain), {"X": np.zeros(20000, dtype=np.int64)})
    assert main(["compress", "-T", "--json", "--table", str(plain)]) == 0
    ratios = [r["ratio"] for r in json.loads(capsys.readouterr().out) if "ratio" in r]
    assert ratios and min(ratios) > 2


def test_test_mode_refuses_what_it_cannot_measure(tmp_path):
    (path,) = _images(tmp_path, 1)
    for extra in (["-e", "1"], ["--split", "hdu"], [f"{path}[0][1:8,1:8]"]):
        argv = ["compress", "-T", *extra]
        if not extra[0].startswith(str(path)):
            argv.append(str(path))
        assert main(argv) == 2, extra
    junk = tmp_path / "junk.fits"
    junk.write_bytes(b"not a FITS file" * 300)
    assert main(["compress", "-T", str(junk)]) == 3
    assert main(["compress", "-T", "-q", "4", str(path)]) == 2  # integer image


@pytest.mark.parametrize("xtension", ["BINTABLE", "A3DTABLE", "3DTABLE "])
def test_compress_copies_table_hdus_byte_for_byte(tmp_path, xtension):
    """compress re-encoded the tables of a file from what it read: 8A came
    back 8B, 12X as 12L, a scaled J with TNULL as 1D. Tables are copied, as
    fpack copies them; only the images are compressed."""
    import numpy as np

    from torchfits._io_engine._hdu_splice import scan_hdus

    src = tmp_path / "mef.fits"
    torchfits.write(str(src), torch.arange(64 * 64, dtype=torch.int16).reshape(64, 64))
    with torchfits.table.writer(
        str(src),
        append=True,
        schema={
            "NAME": {"format": "8A"},
            "BITS": {"format": "12X"},
            "FLUX": {"format": "J", "tnull": -1, "tscal": 0.5, "tzero": 10.0},
        },
    ) as w:
        w.write(
            {
                "NAME": np.array([b"ab", b"cdefgh"]),
                "BITS": np.array([[True] * 12, [False] * 12]),
                "FLUX": np.array([5, -1], dtype=np.int32),
            }
        )
    raw = src.read_bytes().replace(
        b"XTENSION= 'BINTABLE'", f"XTENSION= '{xtension}'".encode()
    )
    src.write_bytes(raw)
    table = scan_hdus(str(src))[1]
    out = tmp_path / "mef.fits.fz"
    assert main(["compress", "--algorithm", "RICE_1", str(src), str(out)]) == 0
    spans = scan_hdus(str(out))
    copied = out.read_bytes()[spans[-1][0] : spans[-1][2]]
    assert copied == raw[table[0] : table[2]]
    header = torchfits.read_header(str(out), len(spans) - 1)
    assert (header["TFORM1"], header["TFORM2"], header["TFORM3"]) == ("8A", "12X", "J")
    back = tmp_path / "back.fits"
    assert main(["decompress", str(out), str(back)]) == 0
    spans = scan_hdus(str(back))
    assert back.read_bytes()[spans[-1][0] : spans[-1][2]] == raw[table[0] : table[2]]
    assert torch.equal(torchfits.read(str(back)), torchfits.read(str(src)))


@pytest.mark.parametrize("extra_args", [[], ["--out-dir", "."]])
def test_batch_output_cannot_replace_another_input(tmp_path, monkeypatch, extra_args):
    monkeypatch.chdir(tmp_path)
    paths = ["science.fits.fz.fz", "science.fits.fz"]
    for path, value in zip(paths, [12, 34]):
        torchfits.write(path, torch.full((4, 4), value, dtype=torch.int16))
    before = {path: (tmp_path / path).read_bytes() for path in paths}
    assert main(["decompress", "-D", "-J", "1", *extra_args, *paths]) == 2
    assert {path: (tmp_path / path).read_bytes() for path in paths} == before
    assert not (tmp_path / "science.fits").exists()


def test_in_place_refuses_inputs_its_output_would_misname(tmp_path):
    import bz2
    import gzip

    (path,) = _images(tmp_path, 1)
    gz = tmp_path / "img.fits.gz"
    gz.write_bytes(gzip.compress(path.read_bytes()))
    bz = tmp_path / "img.fits.bz2"
    bz.write_bytes(bz2.compress(path.read_bytes()))
    before = (gz.read_bytes(), bz.read_bytes())
    assert main(["compress", "-F", str(gz)]) == 2
    assert main(["compress", "-F", str(bz)]) == 2
    assert main(["decompress", "-F", str(bz)]) == 2
    assert (gz.read_bytes(), bz.read_bytes()) == before
    assert main(["compress", "-D", str(gz)]) == 0
    assert (tmp_path / "img.fits.gz.fz").exists() and not gz.exists()


@pytest.mark.filterwarnings("ignore:TORCHFITS_ALLOW_PRIVATE_HOSTS:RuntimeWarning")
def test_url_inputs_compress_decompress_and_test(tmp_path, monkeypatch):
    import functools
    import http.server
    import threading
    import warnings

    import numpy as np

    root = tmp_path / "www"
    root.mkdir()
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=str(root)
    )
    handler.log_message = lambda *args: None  # type: ignore[method-assign]
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    monkeypatch.setenv("TORCHFITS_ALLOW_PRIVATE_HOSTS", "1")
    warnings.filterwarnings("ignore", "TORCHFITS_ALLOW_PRIVATE_HOSTS")
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        torchfits.write(str(root / "img.fits"), torch.arange(4096.0).reshape(64, 64))
        with torchfits.table.writer(str(root / "img.fits"), append=True) as w:
            w.write({"X": np.arange(10)})
        torchfits.table.write(
            str(root / "z.fits"), {"X": np.arange(500)}, compress=True
        )
        out = tmp_path / "img.fits.fz"
        assert main(["compress", f"{base}/img.fits", str(out)]) == 0
        assert main(["compress", "-T", f"{base}/img.fits"]) == 0
        assert (
            main(
                [
                    "compress",
                    "--table-only",
                    f"{base}/img.fits",
                    str(tmp_path / "t.fits"),
                ]
            )
            == 0
        )
        assert main(["decompress", f"{base}/z.fits", str(tmp_path / "z.fits")]) == 0
        assert (
            torchfits.read_header(str(tmp_path / "z.fits"), 1, decompress=False)[
                "NAXIS2"
            ]
            == 500
        )
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("command", ["compress", "decompress"])
def test_bang_output_is_refused_like_arith(tmp_path, monkeypatch, capsys, command):
    monkeypatch.chdir(tmp_path)
    (src,) = _images(tmp_path, 1)
    assert main([command, src.name, "!bang.fits"]) == 3
    assert "starts with '!'" in capsys.readouterr().err
    assert sorted(p.name for p in tmp_path.iterdir()) == [src.name]
