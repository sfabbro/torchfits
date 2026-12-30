"""Remote files that partial reads cannot serve are downloaded whole, by
torchfits' own sources, and read from the remote cache.

The fixture server has no Range support, so every read here takes that path.
"""

from __future__ import annotations

import pytest
import torch

import _loopback_http_server as fixture_server
import torchfits
from torchfits import http_util
from torchfits.cli.main import main as cli_main

IMAGE = torch.arange(12, dtype=torch.int16).reshape(3, 4)


@pytest.fixture()
def server(tmp_path, monkeypatch):
    proc, port, log = fixture_server.start(tmp_path)
    monkeypatch.setenv("TORCHFITS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(http_util, "_resolve_public_addrs", lambda url: ("127.0.0.1",))
    try:
        yield f"http://localhost:{port}", log
    finally:
        proc.kill()
        proc.wait()


def _open_and_read(url):
    with torchfits.open(url) as hdul:
        return hdul[0].to_tensor()


@pytest.mark.parametrize("partial", ["0", "1"])
@pytest.mark.parametrize("name", ["data.fits", "data.fits.gz"])
def test_every_reader_reads_the_downloaded_copy(server, monkeypatch, name, partial):
    monkeypatch.setenv("TORCHFITS_HTTP_PARTIAL", partial)
    base, log = server
    url = f"{base}/{name}"
    for read in (
        torchfits.read,
        torchfits.read_tensor,
        _open_and_read,
        lambda u: torchfits.read_batch([u])[0],
        lambda u: torchfits.read_subset(u, 0, 0, 0, 4, 3),
    ):
        assert torch.equal(read(url), IMAGE)
    assert torchfits.read_header(url)["NAXIS1"] == 4
    assert torchfits.read_shape(url) == torchfits.read_shape(url + "[0]")
    assert torchfits.read_num_hdus(url) == 1
    assert torchfits.verify_checksums(url)["present"] is False
    if partial == "0":
        assert log.read_text().count("GET ") == 1  # the cache serves the rest


@pytest.mark.parametrize("partial", ["0", "1"])
def test_a_section_of_a_url_selects_from_the_copy(server, monkeypatch, partial):
    monkeypatch.setenv("TORCHFITS_HTTP_PARTIAL", partial)
    url = server[0] + "/data.fits[0][2:3,1:2]"
    assert torchfits.read_tensor(url).tolist() == [[1, 2], [5, 6]]
    assert torchfits.read_header(url)["NAXIS1"] == 2
    assert torchfits.read_subset(url, 0, 1, 0, 2, 2).tolist() == [[2], [6]]
    assert _open_and_read(url).tolist() == [[1, 2], [5, 6]]
    with pytest.raises(ValueError, match="where="):
        torchfits.table.read(server[0] + "/data.fits[1][X > 3]")


@pytest.mark.parametrize("url", ["s3://bucket/k.fits", "vos:me/k.fits"])
def test_a_section_of_other_remote_files(tmp_path, monkeypatch, url):
    # The address was asked for with the section in it, which is no such file.
    from torchfits.data import remote

    copy = str(tmp_path / "copy.fits")
    torchfits.write(copy, IMAGE)
    files = {url: copy}
    monkeypatch.setattr(remote, "resolve_local_path", lambda name, **_: files[name])
    assert torchfits.read_tensor(url + "[2:3,1:2]").tolist() == [[1, 2], [5, 6]]
    assert _open_and_read(url + "[0][2:3,1:2]").tolist() == [[1, 2], [5, 6]]


def test_errors_name_the_url(server):
    url = server[0] + "/data.fits.gz"
    with pytest.raises(torchfits.HDUNotFoundError, match=f"NOPE' not found in {url}"):
        torchfits.read_header(url, hdu="NOPE")
    with pytest.raises(torchfits.HDUNotFoundError, match=f"7 out of range for {url}"):
        torchfits.read(url, hdu=7)
    with torchfits.open(url) as hdul:
        assert f"Filename: {url}" in repr(hdul)
        with pytest.raises(torchfits.HDUNotFoundError, match=url):
            hdul[3]


def test_a_missing_file_and_an_error_page(server):
    for read in (torchfits.read, torchfits.open, torchfits.read_header):
        with pytest.raises(FileNotFoundError, match="404"):
            read(server[0] + "/missing.fits")
        with pytest.raises(OSError, match="not a FITS file"):
            read(server[0] + "/error-page.fits")


def test_a_redirect_is_followed(server):
    base, log = server
    assert torch.equal(_open_and_read(base + "/redirect-same"), IMAGE)
    assert "GET /data.fits" in log.read_text()


@pytest.mark.parametrize("partial", ["0", "1"])
@pytest.mark.parametrize("suffix", ["/x@{other}/data.fits", "/data.fits?q=@{other}/a"])
def test_an_at_sign_in_a_path_or_query_picks_no_host(
    server, monkeypatch, suffix, partial
):
    # CFITSIO's driver took the host after the first '@' anywhere in the URL.
    monkeypatch.setenv("TORCHFITS_HTTP_PARTIAL", partial)
    base, log = server
    url = base + suffix.format(other="127.0.0.1:1")
    if "?" in url:
        assert torch.equal(torchfits.read(url), IMAGE)
    else:
        with pytest.raises(FileNotFoundError):
            torchfits.read(url)
    assert f"Host={base.removeprefix('http://')}" in log.read_text()


@pytest.mark.parametrize("userinfo", ["user:secret", "user"])
def test_credentials_in_a_url_are_refused(server, userinfo):
    base, log = server
    url = base.replace("//", f"//{userinfo}@") + "/data.fits"
    for call in (torchfits.read, torchfits.read_header, torchfits.open):
        with pytest.raises(http_util.HttpBlockedError, match="HTTP_TOKEN") as excinfo:
            call(url)
        assert "secret" not in str(excinfo.value)
    assert log.read_text() == ""


def test_a_remote_file_cannot_be_edited(server, tmp_path):
    url = server[0] + "/data.fits"
    rows = {"A": [1]}
    for edit in (
        lambda: torchfits.update_header(url, {"K": 1}),
        lambda: torchfits.write_checksums(url),
        lambda: torchfits.insert_hdu(url, IMAGE, 1),
        lambda: torchfits.delete_hdu(url, 0),
        lambda: torchfits.write_subset(url, IMAGE, 0, (0, 0)),
        lambda: torchfits.table.append_rows(url, rows),
        lambda: torchfits.table.delete_rows(url, [0]),
        lambda: torchfits.table.rename_columns(url, {"A": "B"}),
    ):
        with pytest.raises(ValueError, match="local file"):
            edit()
    assert server[1].read_text() == ""


def test_a_table_of_an_opened_url_cannot_be_edited(tmp_path, monkeypatch):
    # It is a copy in the cache, which later reads of the URL share.
    from torchfits.data import remote

    copy = tmp_path / "copy.fits"
    torchfits.table.write(str(copy), {"A": [1, 2]})
    before = copy.read_bytes()
    monkeypatch.setattr(http_util, "_resolve_public_addrs", lambda url: ("8.8.8.8",))
    monkeypatch.setattr(remote, "resolve_local_path", lambda *a, **k: str(copy))
    url = "https://archive.example.org/t.fits?X-Amz-Signature=secret"
    with torchfits.open(url) as hdul:
        for table in (hdul[1], hdul[1].select(["A"]), hdul[1].head(1)):
            with pytest.raises(ValueError, match="only a local file") as excinfo:
                table.append_rows_file({"A": [3]})
            assert "archive.example.org" in str(excinfo.value)
            assert "secret" not in str(excinfo.value)
    assert copy.read_bytes() == before


def test_command_line_reads_and_refuses_urls(server, tmp_path, capsys):
    url = server[0] + "/data.fits.gz"
    out = str(tmp_path / "cut.fits")
    assert cli_main(["cutout", url + "[1:2,1:2]", out]) == 0
    assert torchfits.read(out).tolist() == [[0, 1], [4, 5]]
    assert cli_main(["probe", "ftp://archive.example.org/a.fits"]) == 3
    assert "unsupported URL scheme 'ftp'" in capsys.readouterr().err
