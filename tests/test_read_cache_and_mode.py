"""Read-path regressions: cache identity, explicit mode, HDU lists, EXTNAME scan.

- The Python read/header caches stat'ed ``mef.fits[1]`` / ``file://`` names
  literally, failed, and kept the entries forever (stale after a rewrite).
- The read-cache key has no ``mode``, so ``mode='image'`` returned a cached
  table dict; a cached table HDU type also overrode ``mode='image'``.
- ``read(p, hdu=[...])`` dropped ``mode``, sent EXTNAMEs to the native batch
  with ``mmap=True`` (TypeError), and had no fallback when one HDU was a table.
- The EXTNAME scan fallback called ``.get`` on a list of cards.
- An HTTP cutout of a BINTABLE returned raw row bytes as a uint8 image.
"""

import numpy as np
import pytest
import torch

import torchfits
import native_calls as C


class _Table:
    def __init__(self, data, extname):
        self._raw_data = data
        self.header = {"EXTNAME": extname}
        self._schema = None


@pytest.fixture
def mef(tmp_path):
    """Primary 3x4 image, HDU 1 table 'CAT', HDU 2 image 'SCI'."""
    path = str(tmp_path / "mef.fits")
    image = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    C.write_fits_file(
        path,
        [
            {"data": image},
            _Table({"A": torch.arange(5, dtype=torch.int32)}, "CAT"),
            {"data": image + 100, "header": {"EXTNAME": "SCI"}},
        ],
        True,
    )
    return path, image


def test_extended_syntax_cache_sees_rewrite(mef):
    path, image = mef
    data, _hdr = torchfits.read(path + "[2]", return_header=True)
    assert torch.equal(data, image + 100)
    torchfits.replace_hdu(path, 2, torch.full((2, 2), 7.0), header={"NEWKEY": 5})
    data, hdr = torchfits.read(path + "[2]", return_header=True)
    assert torch.equal(data, torch.full((2, 2), 7.0))
    assert torchfits.read_header(path + "[2]").get("NEWKEY") == 5


def test_file_url_cache_sees_rewrite(tmp_path):
    path = tmp_path / "u.fits"
    url = "file://" + str(path)
    torchfits.write(str(path), torch.ones(2, 2), overwrite=True)
    assert torchfits.read(url, return_header=True)[0].shape == (2, 2)
    torchfits.write(str(path), torch.full((3, 3), 2.0), overwrite=True)
    assert torch.equal(
        torchfits.read(url, return_header=True)[0], torch.full((3, 3), 2.0)
    )


def test_explicit_mode_is_not_answered_from_cache(mef):
    path, _ = mef
    torchfits.read(path, 1, return_header=True)  # caches the table read
    torchfits.read(path, 1)
    for kwargs in ({"return_header": True}, {}):
        with pytest.raises(RuntimeError, match="is a binary table, not an image"):
            torchfits.read(path, 1, mode="image", **kwargs)
    torchfits.read(path, 2, return_header=True)
    with pytest.raises(RuntimeError, match="is an image, not a table"):
        torchfits.read(path, 2, mode="table", return_header=True)


def test_explicit_mode_reads_are_cached_under_their_own_key(mef):
    """An explicit mode used to bypass the read cache (every read cold)."""
    path, _ = mef
    torchfits.clear_file_cache()
    first = torchfits.read(path, 1, mode="table", return_header=True)[0]["A"]
    hits = torchfits.get_cache_performance()["hits"]
    for more in 0, 1, 2:  # what is read a second time is kept from then on
        again = torchfits.read(path, 1, mode="table", return_header=True)[0]["A"]
        assert torchfits.get_cache_performance()["hits"] == hits + more
        assert torch.equal(first, again)
        again += 1  # belongs to the caller
    # The auto-mode entry is separate, and mode='image' still refuses.
    torchfits.read(path, 1)
    with pytest.raises(RuntimeError, match="is a binary table, not an image"):
        torchfits.read(path, 1, mode="image")
    image = torchfits.read(path, 2, mode="image")
    assert torch.equal(torchfits.read(path, 2, mode="image"), image)


def test_hdu_list_honors_mode_names_and_mixed_types(mef):
    path, image = mef
    with pytest.raises(RuntimeError, match="is a binary table, not an image"):
        torchfits.read(path, hdu=[1], mode="image")
    with pytest.raises(RuntimeError, match="is an image, not a table"):
        torchfits.read(path, hdu=[2], mode="table")
    got = torchfits.read(path, hdu=["SCI"], mmap=True)
    assert torch.equal(got[0], image + 100)
    mixed = torchfits.read(path, hdu=[1, 2], mmap=True)
    assert mixed[0]["A"].tolist() == [0, 1, 2, 3, 4]
    assert torch.equal(mixed[1], image + 100)


def test_missing_extname_reports_not_found(mef):
    path, _ = mef
    with pytest.raises(torchfits.HDUNotFoundError, match="'NOPE' not found"):
        torchfits.read(path, hdu="NOPE")


def test_table_write_accepts_pathlib_path(tmp_path):
    import torchfits.table as table

    path = tmp_path / "t.fits"
    table.write(path, {"A": np.array([1, 2], dtype=np.uint16)}, overwrite=True)
    assert torchfits.read(str(path), hdu=1)["A"].tolist() == [1, 2]


def test_cli_http_box_cutout_falls_back_to_one_download(tmp_path, monkeypatch):
    """A URL partial reads cannot serve (gzip, no Range support, partial reads
    turned off) is downloaded once and cut out locally."""
    from torchfits.cli.main import main
    import torchfits.data.remote as remote
    from torchfits._io_engine import remote_partial

    path = str(tmp_path / "c.fits")
    image = torch.arange(64, dtype=torch.int16).reshape(8, 8)
    torchfits.write(path, image, compress="RICE", overwrite=True)
    downloads: list[str] = []

    monkeypatch.setattr(remote_partial, "localize_windows", lambda url: None)

    def fake_resolve(url, *args, **kwargs):
        downloads.append(url)
        return path

    monkeypatch.setattr(remote, "resolve_local_path", fake_resolve)
    out = tmp_path / "cut.fits"
    url = "https://example.org/c.fits"
    assert main(["cutout", url, "-e", "1", "--box", "0,0,3,2", "-o", str(out)]) == 0
    assert downloads == [url]
    assert torch.equal(torchfits.read(str(out)), image[0:2, 0:3])


def test_filter_with_trailing_space_opens_the_extension(tmp_path):
    # A trailing space hid the "[1]" filter: path + "[1] " went to CFITSIO
    # as a literal file name and failed to open, while path + "[1]" read
    # PROBE = 'EXT'.
    path = str(tmp_path / "mef.fits")
    torchfits.write(
        path,
        torchfits.HDUList(
            [
                torchfits.TensorHDU(torch.zeros(2), header={"PROBE": "PRI"}),
                torchfits.TensorHDU(torch.ones(3), header={"PROBE": "EXT"}),
            ]
        ),
    )
    assert C.read_keys(path + "[1]", 0, ["PROBE"]) == {"PROBE": "EXT"}
    assert C.read_keys(path + "[1] ", 0, ["PROBE"]) == {"PROBE": "EXT"}
    assert torchfits.read(path + "[1] ").tolist() == [1.0, 1.0, 1.0]
    assert torchfits.read_header(path + "[1] ")["PROBE"] == "EXT"
