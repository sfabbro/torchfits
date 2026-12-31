from __future__ import annotations

import bz2
import gzip
import itertools
import json
import subprocess
import sys
import time
from io import BytesIO
from types import SimpleNamespace

import pytest
import torch

import torchfits
import torchfits.cli.cmds_probe as probe_module
from torchfits import http_util
from torchfits.cli.cmds_probe import (
    _call_with_deadline,
    _complete_header_text,
    _probe_http_now,
    _probe_vos_now,
)
from torchfits.cli.cmds_transform import CLI_TRANSFORM_NAMES, _build_transform
from torchfits.cli.common import IoError
from torchfits.cli.main import main
from torchfits.hdu import Header


def _run_cli(
    *args: str, input_text: str | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "torchfits.cli", *args],
        input=input_text,
        capture_output=True,
        text=True,
        check=False,
    )


def _fake_slow_http() -> dict[str, str]:
    while True:
        time.sleep(0.01)


def _fake_slow_vos() -> dict[str, str]:
    while True:
        time.sleep(0.01)


def test_root_version() -> None:
    result = _run_cli("--version")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"torchfits {torchfits.__version__}"


def test_transform_help_lists_registry() -> None:
    result = _run_cli("transform", "--help")
    assert result.returncode == 0, result.stderr
    for name in CLI_TRANSFORM_NAMES:
        assert name in result.stdout


@pytest.mark.parametrize("name", CLI_TRANSFORM_NAMES)
def test_every_registered_transform_constructs(name: str) -> None:
    built_name, transform = _build_transform(name)
    assert built_name == name
    assert callable(transform)


@pytest.mark.parametrize("name", ["safe_log", "rgb", "Compose"])
def test_non_registered_transform_is_usage_error(tmp_path, name: str) -> None:
    source = tmp_path / "source.fits"
    torchfits.write(source, torch.ones(2, 2), overwrite=True)
    result = _run_cli(
        "transform",
        str(source),
        "--name",
        name,
        "-o",
        str(tmp_path / "out.fits"),
    )
    assert result.returncode == 2
    assert "choose from" in result.stderr
    assert "Traceback" not in result.stderr


def test_transform_constructor_error_is_usage_error(tmp_path) -> None:
    source = tmp_path / "source.fits"
    torchfits.write(source, torch.ones(2, 2), overwrite=True)
    result = _run_cli(
        "transform",
        str(source),
        "--name",
        "ArcsinhStretch:a=0",
        "-o",
        str(tmp_path / "out.fits"),
    )
    assert result.returncode == 2
    assert "invalid ArcsinhStretch constructor" in result.stderr
    assert "Traceback" not in result.stderr


def test_default_float_compression_is_lossless(tmp_path) -> None:
    source = tmp_path / "source.fits"
    output = tmp_path / "compressed.fits"
    data = torch.randn(19, 23, generator=torch.Generator().manual_seed(17)) * 1.0e4
    torchfits.write(source, data, overwrite=True)
    result = _run_cli("compress", str(source), str(output))
    assert result.returncode == 0, result.stderr
    with torchfits.open(output) as hdul:
        image_indices = [
            i for i, hdu in enumerate(hdul) if int(hdu.header.get("NAXIS", 0))
        ]
    assert len(image_indices) == 1
    actual = torchfits.read_tensor(output, hdu=image_indices[0])
    assert torch.equal(actual, data)


def test_compression_codec_validation_and_help(tmp_path) -> None:
    source = tmp_path / "source.fits"
    torchfits.write(source, torch.ones(2, 2), overwrite=True)
    invalid = _run_cli(
        "compress", str(source), str(tmp_path / "bad.fits"), "--algorithm", "TYPO"
    )
    assert invalid.returncode == 2
    float_plio = _run_cli(
        "compress",
        str(source),
        str(tmp_path / "plio.fits"),
        "--algorithm",
        "PLIO_1",
    )
    assert float_plio.returncode == 2
    assert "does not support floating-point" in float_plio.stderr
    compressed = tmp_path / "gzip.fits"
    gzip = _run_cli("compress", str(source), str(compressed), "--algorithm", "GZIP_1")
    assert gzip.returncode == 0, gzip.stderr
    compressed_plio = _run_cli(
        "compress",
        str(compressed),
        str(tmp_path / "compressed-plio.fits"),
        "--algorithm",
        "PLIO_1",
    )
    assert compressed_plio.returncode == 2
    assert "does not support floating-point" in compressed_plio.stderr
    help_result = _run_cli("compress", "--help")
    assert help_result.returncode == 0
    for codec in ("GZIP_1", "GZIP_2", "RICE_1", "HCOMPRESS_1", "PLIO_1"):
        assert codec in help_result.stdout
    assert "lossless" in help_result.stdout
    assert "lossy" in help_result.stdout


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (("--bands", "0"), "--bands applies only to png convert"),
        (("--recipe", "auto"), "--recipe applies only to png convert"),
        (("--brightness", "0.2"), "--brightness applies only to png convert"),
        (("--saturation", "1"), "--saturation applies only to png convert"),
        (("--calibrated",), "--calibrated applies only to png convert"),
        (("--zeropoints", "25"), "--zeropoints applies only to png convert"),
        (("--q", "4"), "--q applies only to png convert"),
        (("--stretch", "0.5"), "--stretch applies only to png convert"),
    ],
)
def test_table_convert_rejects_png_options(tmp_path, extra, message: str) -> None:
    source = tmp_path / "table.fits"
    torchfits.table.write(source, {"x": [1, 2]}, overwrite=True)
    result = _run_cli(
        "convert",
        str(source),
        "-o",
        str(tmp_path / "out.csv"),
        "--to",
        "csv",
        *extra,
    )
    assert result.returncode == 2
    assert message in result.stderr


def test_other_inapplicable_options_are_rejected(tmp_path) -> None:
    source = tmp_path / "source.fits"
    torchfits.write(source, torch.ones(2, 2), overwrite=True)
    png_hdu = _run_cli(
        "convert",
        str(source),
        "-o",
        str(tmp_path / "out.png"),
        "--to",
        "png",
        "--hdu",
        "0",
    )
    assert png_hdu.returncode == 2
    assert "--hdu applies only to table convert" in png_hdu.stderr
    for command in ("compress", "decompress"):
        result = _run_cli(
            command,
            str(source),
            str(tmp_path / f"{command}.fits"),
            "--hdu",
            "0",
        )
        assert result.returncode == 2
        assert "--hdu applies only with --split hdu" in result.stderr
    arith = _run_cli(
        "arith",
        str(source),
        "--op",
        "add",
        "--value",
        "1",
        "--hdu2",
        "0",
        "-o",
        str(tmp_path / "arith.fits"),
    )
    assert arith.returncode == 2
    assert "--hdu2 applies only to image operand B" in arith.stderr
    for extra, message in (
        (("--header-bytes", "2880"), "--header-bytes applies only to remote"),
        (("--timeout", "1"), "--timeout applies only to remote"),
    ):
        probe = _run_cli("probe", str(source), *extra)
        assert probe.returncode == 2
        assert message in probe.stderr
    remote_hdu = _run_cli("probe", "https://example.invalid/a.fits", "--hdu", "0")
    assert remote_hdu.returncode == 2
    assert "--hdu applies only to local probe" in remote_hdu.stderr


def test_remote_header_parser_reads_through_second_block() -> None:
    cards = [f"KEY{i:05d}= {i:20d}".ljust(80) for i in range(40)]
    cards[0] = "SIMPLE  =                    T".ljust(80)
    cards.extend(["BITPIX  =                   16".ljust(80), "END".ljust(80)])
    chunk = "".join(cards).ljust(5760).encode("ascii")
    text = _complete_header_text(chunk, "remote.fits")
    assert len(text) > 2880
    assert "BITPIX" in text


def _multi_block_header() -> bytes:
    cards = [f"KEY{i:05d}= {i:20d}".ljust(80) for i in range(38)]
    cards[0] = "SIMPLE  =                    T".ljust(80)
    cards.extend(
        [
            "BITPIX  =                   16".ljust(80),
            "NAXIS   =                    2".ljust(80),
            "NAXIS1  =                   11".ljust(80),
            "NAXIS2  =                   13".ljust(80),
            "END".ljust(80),
        ]
    )
    return "".join(cards).ljust(5760).encode("ascii")


def test_http_probe_parses_multi_block_header(monkeypatch) -> None:
    chunk = _multi_block_header()
    monkeypatch.setattr(http_util, "http_open", lambda *args, **kwargs: BytesIO(chunk))
    record = _probe_http_now(
        "https://public.example/a.fits", header_bytes=5760, timeout=1
    )
    assert record["bitpix"] == 16
    assert record["naxis2"] == 13


def _long_header(cards: int, first: int = 0) -> bytes:
    """Another word that begins like END is in the middle."""
    begin = ["SIMPLE  =                    T", "BITPIX  =                   16"]
    begin += ["NAXIS   =                    0", "COMMENT END       END     "]
    middle = [f"KEY{i:05d}= {first + i:20d}" for i in range(cards)]
    text = "".join(card.ljust(80) for card in [*begin, *middle, "END"])
    return text.ljust(-(-len(text) // 2880) * 2880).encode("ascii")


@pytest.mark.parametrize("has_ranges", [True, False])
@pytest.mark.parametrize(
    ("cards", "requests"), [(1, 1), (100, 1), (1000, 2), (9000, 4)]
)
def test_probe_reads_on_until_the_end_of_the_header(
    web, capsys, monkeypatch, cards, requests, has_ranges
) -> None:
    """It gave up after 5,760 bytes, and most headers of archives are longer."""
    monkeypatch.setattr(
        probe_module,
        "_call_with_deadline",
        lambda operation, *args, deadline_seconds, **kwargs: operation(*args, **kwargs),
    )
    web.has_ranges = has_ranges
    web.files["a.fits"] = _long_header(cards) + bytes(3_000_000)
    web.files["short.fits"] = _long_header(cards)[:-2880]
    web.files["a.fits.gz"] = gzip.compress(web.files["a.fits"])
    web.files["a.fits.bz2"] = bz2.compress(web.files["a.fits"])
    # What bgzip and pbzip2 write has many parts, each of which ends.
    for name, pack in (
        ("many.fits.gz", gzip.compress),
        ("many.fits.bz2", bz2.compress),
    ):
        data = web.files["a.fits"][:1_000_000]
        parts = [data[at : at + 9000] for at in range(0, len(data), 9000)]
        web.files[name] = b"".join(map(pack, parts))
    web.files["page"] = b"<!DOCTYPE html>" + bytes(1_000_000)
    assert main(["probe", web.url("a.fits"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["bitpix"] == 16
    assert len(web.log) == (requests if has_ranges else 1)
    assert main(["probe", web.url("a.fits.gz"), web.url("a.fits.bz2"), "--json"]) == 0
    assert [each["bitpix"] for each in json.loads(capsys.readouterr().out)] == [16, 16]
    many = web.url("many.fits.gz"), web.url("many.fits.bz2")
    assert main(["probe", *many, "--json"]) == 0
    assert [each["bitpix"] for each in json.loads(capsys.readouterr().out)] == [16, 16]
    assert main(["probe", web.url("short.fits")]) == 3
    told = capsys.readouterr().err
    assert "truncated before END within" in told or "too short" in told
    web.log.clear()
    assert main(["probe", web.url("page")]) == 3
    assert "not a FITS file, for it begins with b'<!DOCTYPE html>" in (
        capsys.readouterr().err
    )
    assert len(web.log) == 1


@pytest.mark.parametrize("pack", [gzip.compress, bz2.compress])
@pytest.mark.parametrize("pieces", [1, 2, 3, 7, 100_000])
def test_a_packed_member_ends_anywhere_in_an_answer(pack, pieces) -> None:
    """The next member was taken for a part of the header if an answer had only a byte or
    two of it, and bzip2 failed if the answer ended with the member."""
    header = _long_header(100)
    data = b"".join(pack(header[at : at + 3000]) for at in range(0, len(header), 3000))
    if pieces < 100:
        sizes = itertools.chain([10], itertools.repeat(pieces))
    else:
        sizes = iter([len(pack(header[:3000])), len(data)])
    file = BytesIO(data)
    found = probe_module._read_header(lambda _: file.read(next(sizes)), 1 << 24)
    assert found.rstrip() == header.rstrip()
    # Zeros and other things may stand behind the last member.
    file = BytesIO(pack(header[:2880]) + bytes(100) + data)
    assert probe_module._read_header(file.read, 1 << 24) == header[:2880]


@pytest.mark.parametrize("has_ranges", [True, False])
def test_probe_says_that_the_connection_broke(web, has_ranges) -> None:
    """It said that the header is truncated."""
    web.files["a.fits"], web.has_ranges = _long_header(1000), has_ranges
    web.cut = lambda path: 10_000
    with pytest.raises(probe_module.IoError, match="the connection broke off"):
        _probe_http_now(web.url("a.fits"), header_bytes=1 << 24, timeout=10)


@pytest.mark.parametrize("has_etag", [True, False])
def test_probe_reads_the_header_of_one_version(web, monkeypatch, has_etag) -> None:
    """The first cards were from one version of a file, and the last from the next."""
    seen: list[dict] = []
    record = probe_module._remote_record
    monkeypatch.setattr(
        probe_module,
        "_remote_record",
        lambda path, cards, **kw: seen.append(cards) or record(path, cards, **kw),
    )
    web.has_etag, web.has_times = has_etag, True
    web.files["a.fits"] = _long_header(1000)

    def change(path: str) -> None:
        web.files["a.fits"] = _long_header(1000, 5000)

    web.halfway = change
    _probe_http_now(web.url("a.fits"), header_bytes=1 << 24, timeout=10)
    assert seen[0]["KEY00000"] == 5000 and seen[0]["KEY00999"] == 5999


def test_vos_probe_parses_multi_block_header(monkeypatch) -> None:
    chunk = _multi_block_header()

    class Client:
        def open(self, uri, mode):
            return BytesIO(chunk)

    real_import = probe_module.importlib.import_module
    monkeypatch.setattr(
        probe_module.importlib,
        "import_module",
        lambda name: (
            SimpleNamespace(Client=Client) if name == "vos" else real_import(name)
        ),
    )
    record = _probe_vos_now("vos:example/a.fits", header_bytes=5760)
    assert record["bitpix"] == 16
    assert record["naxis2"] == 13


class _CloseFails(BytesIO):
    def __init__(self, chunk, *, read_error=None):
        super().__init__(chunk)
        self.read_error = read_error

    def read(self, *args):
        if self.read_error is not None:
            raise self.read_error
        return super().read(*args)

    def close(self):
        if not self.closed:
            super().close()
            raise OSError("transfer aborted")


def _fake_vos_handle(monkeypatch, handle) -> None:
    class Client:
        def open(self, uri, mode):
            return handle

    real_import = probe_module.importlib.import_module
    monkeypatch.setattr(
        probe_module.importlib,
        "import_module",
        lambda name: (
            SimpleNamespace(Client=Client) if name == "vos" else real_import(name)
        ),
    )


def test_vos_probe_reports_close_failure(monkeypatch) -> None:
    _fake_vos_handle(monkeypatch, _CloseFails(_multi_block_header()))
    with pytest.raises(IoError, match="closing the VOSpace handle failed"):
        _probe_vos_now("vos:example/a.fits", header_bytes=5760)


def test_vos_probe_read_error_keeps_close_failure_as_note(monkeypatch) -> None:
    handle = _CloseFails(b"", read_error=OSError("read refused"))
    _fake_vos_handle(monkeypatch, handle)
    with pytest.raises(IoError, match="read refused") as info:
        _probe_vos_now("vos:example/a.fits", header_bytes=5760)
    assert any("transfer aborted" in note for note in info.value.__notes__)


@pytest.mark.parametrize("operation", [_fake_slow_http, _fake_slow_vos])
def test_remote_probe_deadline_stops_periodic_progress(operation) -> None:
    started = time.monotonic()
    with pytest.raises(IoError, match="timed out after 0.1 seconds"):
        _call_with_deadline(operation, deadline_seconds=0.1)
    assert time.monotonic() - started < 1.0


def test_remote_header_parser_reports_truncation() -> None:
    chunk = ("SIMPLE  =                    T".ljust(80) * 72).encode("ascii")
    with pytest.raises(IoError, match="truncated before END"):
        _complete_header_text(chunk, "remote.fits")


def test_diff_compares_repeated_cards_comments_and_order(tmp_path) -> None:
    cases = [
        (
            Header([("HISTORY", "first-a", ""), ("HISTORY", "same-last", "")]),
            Header([("HISTORY", "first-b", ""), ("HISTORY", "same-last", "")]),
        ),
        (Header([("A", 1, "left")]), Header([("A", 1, "right")])),
        (
            Header([("A", 1, ""), ("B", 2, "")]),
            Header([("B", 2, ""), ("A", 1, "")]),
        ),
    ]
    for index, (header_a, header_b) in enumerate(cases):
        path_a = tmp_path / f"a{index}.fits"
        path_b = tmp_path / f"b{index}.fits"
        torchfits.write(path_a, torch.ones(2, 2), header=header_a, overwrite=True)
        torchfits.write(path_b, torch.ones(2, 2), header=header_b, overwrite=True)
        result = _run_cli("diff", str(path_a), str(path_b))
        assert result.returncode == 1, (index, result.stderr)
        assert "card" in result.stderr


def test_diff_compares_duplicate_ordinary_cards(tmp_path) -> None:
    path_a = tmp_path / "a.fits"
    path_b = tmp_path / "b.fits"
    torchfits.write(path_a, torch.ones(2, 2), overwrite=True)
    torchfits.write(path_b, torch.ones(2, 2), overwrite=True)

    def inject(path, values: tuple[int, int]) -> None:
        data = path.read_bytes()
        header = data[:2880]
        end = header.index(b"END     ")
        cards = b"".join(
            f"DUP     = {value:20d}".ljust(80).encode("ascii") for value in values
        )
        shifted = header[:end] + cards + header[end : 2880 - len(cards)]
        path.write_bytes(shifted + data[2880:])

    inject(path_a, (1, 2))
    inject(path_b, (3, 2))
    result = _run_cli("diff", str(path_a), str(path_b))
    assert result.returncode == 1, result.stderr
    assert "DUP" in result.stderr


def test_setkey_stdin_only_and_empty_stdin(tmp_path) -> None:
    source = tmp_path / "source.fits"
    torchfits.write(source, torch.ones(2, 2), overwrite=True)
    result = _run_cli(
        "setkey", "--stdin", "--key", "TEST", "--value", "7", input_text=f"{source}\n"
    )
    assert result.returncode == 0, result.stderr
    assert torchfits.read_header(source, 0)["TEST"] == 7
    empty = _run_cli(
        "setkey", "--stdin", "--key", "TEST", "--value", "8", input_text=""
    )
    assert empty.returncode == 2
    assert "no input paths" in empty.stderr


def test_vos_probe_refuses_a_missing_package_before_spawning(monkeypatch) -> None:
    # The probe runs in a spawned worker (for its deadline), which imported
    # vos itself: a caller that could not import it still spawned one, and
    # the answer depended on the worker's fresh interpreter, not the caller's.
    from torchfits.cli.common import UsageError

    def no_worker(*args, **kwargs):
        raise AssertionError("spawned a probe worker")

    monkeypatch.setitem(sys.modules, "vos", None)
    monkeypatch.setattr(probe_module.multiprocessing, "get_context", no_worker)
    with pytest.raises(UsageError, match="optional 'vos' package"):
        probe_module._probe_vos("vos:example/a.fits", header_bytes=5760, timeout=5.0)


def test_probe_reads_a_header_of_an_archive(monkeypatch) -> None:
    """The default was two blocks, which have room for 72 cards."""
    cards = ["SIMPLE  =                    T", "BITPIX  =                   16"]
    cards += ["NAXIS   =                    0"]
    cards += [f"KEY{i:05d}= {i:20d}" for i in range(1000)]
    text = "".join(card.ljust(80) for card in [*cards, "END"])
    data = text.ljust(-(-len(text) // 2880) * 2880).encode("ascii")
    monkeypatch.setattr(http_util, "http_open", lambda *args, **kwargs: BytesIO(data))
    monkeypatch.setattr(
        probe_module,
        "_call_with_deadline",
        lambda operation, *args, deadline_seconds, **kw: operation(*args, **kw),
    )
    assert main(["probe", "https://public.example/a.fits", "--json"]) == 0
