"""torchfits.update_header: in-place keyword edits (shared with `torchfits setkey`)."""

from __future__ import annotations

import gzip
import os
import shutil

import numpy as np
import pytest
import torch

import torchfits
from torchfits.cli.main import main
from test_header_conventions import _full_header_file


def _image(path, **kwargs):
    torchfits.write(
        str(path),
        torch.arange(16, dtype=torch.float32).reshape(4, 4),
        header={"OBJECT": ("M31", "target name")},
        overwrite=True,
        **kwargs,
    )
    return str(path)


def test_one_call_sets_a_keyword_in_place(tmp_path):
    path = _image(tmp_path / "img.fits")
    before = os.stat(path)
    blob = open(path, "rb").read()
    torchfits.update_header(path, {"OBJECT": "NGC 1234", "EXPTIME": 30.0})
    after = os.stat(path)
    # The cards fit in the header padding: no rewrite, no byte outside it moves.
    assert (after.st_ino, after.st_size) == (before.st_ino, before.st_size)
    assert open(path, "rb").read()[2880:] == blob[2880:]
    header = torchfits.read_header(path)
    assert header["OBJECT"] == "NGC 1234"
    assert header.card("OBJECT").comment == "target name"  # bare value keeps it
    assert header["EXPTIME"] == 30.0


def test_header_that_must_grow_is_rewritten_atomically(tmp_path):
    path = tmp_path / "full.fits"
    blob = _full_header_file(path, free=0)
    keep = tmp_path / "link.fits"
    os.link(path, keep)
    torchfits.update_header(path, {"OBSERVER": "someone"})  # os.PathLike accepted
    assert keep.read_bytes() == blob  # the old inode was never shifted in place
    after = path.read_bytes()
    assert len(after) == len(blob) + 2880
    assert after[2 * 2880 :] == blob[2880:]
    assert torchfits.read_header(str(path))["OBSERVER"] == "someone"
    assert torchfits.read(str(path)).tolist() == np.arange(16).reshape(4, 4).tolist()


def test_comments_long_strings_and_hierarch(tmp_path):
    path = _image(tmp_path / "img.fits")
    long_text = ("a long provenance string " * 8).strip()  # FITS drops trailing blanks
    torchfits.update_header(
        path,
        {
            "OBJECT": ("NGC 1234", "new target"),
            "PROVNOTE": long_text,
            "ESO DET CHIP NAME": "CCD-44",
            "HIERARCH eso det dit": 1.5,  # upper-cased like the writers
        },
    )
    header = torchfits.read_header(path)
    assert header.card("OBJECT").comment == "new target"
    assert header["PROVNOTE"] == long_text  # CONTINUE chain reassembled
    assert "LONGSTRN" in header
    assert header["ESO DET CHIP NAME"] == "CCD-44"
    assert header["ESO DET DIT"] == 1.5
    torchfits.update_header(path, {"ESO DET DIT": 2.5})
    cards = [c.key for c in torchfits.read_header(path).cards]
    assert cards.count("ESO DET DIT") == 1
    assert torchfits.read_header(path)["ESO DET DIT"] == 2.5


def test_delete_rename_history_and_comment(tmp_path):
    path = _image(tmp_path / "img.fits")
    torchfits.update_header(path, history="first")
    torchfits.update_header(path, {"FILTER": "r"})
    torchfits.update_header(
        path,
        delete="OBJECT",
        rename={"FILTER": "BAND"},
        history=["calibrated", "flat-fielded"],
        comment="checked by hand",
    )
    header = torchfits.read_header(path)
    assert "OBJECT" not in header
    assert "FILTER" not in header and header["BAND"] == "r"
    assert header.get_history() == ["first", "calibrated", "flat-fielded"]
    assert "checked by hand" in header.get_comment()


def test_missing_keyword_is_typed_and_leaves_file_untouched(tmp_path):
    path = _image(tmp_path / "img.fits")
    torchfits.update_header(path, {"OBSERVER": "someone"})
    blob = open(path, "rb").read()
    with pytest.raises(torchfits.KeywordNotFoundError) as excinfo:
        torchfits.update_header(path, {"A": 1}, delete=["NOPE"])
    message = str(excinfo.value)
    assert "'NOPE'" in message and "HDU 0" in message and path in message
    assert excinfo.value.path == path and excinfo.value.hdu == 0
    with pytest.raises(KeyError):
        torchfits.update_header(path, rename={"NOPE": "OTHER"})
    with pytest.raises(ValueError, match="already exists"):
        torchfits.update_header(path, rename={"OBJECT": "OBSERVER"})
    assert open(path, "rb").read() == blob


@pytest.mark.parametrize(
    "kwargs",
    [
        {"updates": {"NAXIS1": 7}},
        {"updates": {"bitpix": 16}},
        {"updates": {"SIMPLE": True}},
        {"updates": {"EXTEND": False}},
        {"updates": {"PCOUNT": 0}},
        {"updates": {"GCOUNT": 1}},
        {"updates": {"END": 1}},
        {"delete": ["NAXIS2"]},
        {"rename": {"OBJECT": "NAXIS3"}},
        {"rename": {"EXTEND": "EXTENDED"}},
    ],
)
def test_structural_keywords_are_refused(tmp_path, kwargs):
    path = _image(tmp_path / "img.fits")
    blob = open(path, "rb").read()
    with pytest.raises(ValueError, match="structural keyword"):
        torchfits.update_header(path, **kwargs)
    assert open(path, "rb").read() == blob


def test_structural_table_and_compression_keywords_are_refused(tmp_path):
    cat = tmp_path / "cat.fits"
    torchfits.table.write(str(cat), {"A": np.array([1.0, 2.0])}, overwrite=True)
    for key in ("TFORM1", "XTENSION", "TFIELDS", "NAXIS2"):
        with pytest.raises(ValueError, match=f"{key} is a structural keyword"):
            torchfits.update_header(cat, {key: "J"}, hdu=1)
    packed = tmp_path / "packed.fits"
    torchfits.write(
        str(packed), torch.arange(64, dtype=torch.int16).reshape(8, 8), compress="RICE"
    )
    blob = packed.read_bytes()
    with pytest.raises(ValueError, match=r"\[1\]: ZCMPTYPE is a structural"):
        torchfits.update_header(packed, {"ZCMPTYPE": "GZIP_1"}, hdu=1)
    assert packed.read_bytes() == blob
    torchfits.update_header(packed, {"ZPOINT": 1}, hdu=1)  # ordinary Z* key
    assert (
        torchfits.read(str(packed), hdu=1).tolist()
        == torch.arange(64).reshape(8, 8).tolist()
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"updates": {"HIERARCH NAXIS1": 7}}, "structural keyword"),
        ({"updates": {"hierarch bitpix": 16}}, "structural keyword"),
        ({"delete": ["HIERARCH NAXIS2"]}, "structural keyword"),
        ({"rename": {"OBJECT": "HIERARCH NAXIS3"}}, "structural keyword"),
        ({"updates": {"HIERARCH CONTINUE": "x"}}, "normal FITS card"),
        ({"updates": {"HIERARCH HISTORY": "x"}}, "pass history="),
        ({"updates": {"HIERARCH COMMENT": "x"}}, "pass comment="),
    ],
)
def test_a_hierarch_spelled_reserved_keyword_is_refused(tmp_path, kwargs, match):
    # The writers drop the token from a short name: "HIERARCH NAXIS1" is
    # written as NAXIS1, and "HIERARCH CONTINUE" added a CONTINUE card on
    # every call. Each is refused as the keyword it is written as.
    path = _image(tmp_path / "img.fits")
    blob = open(path, "rb").read()
    with pytest.raises(ValueError, match=match):
        torchfits.update_header(path, **kwargs)
    assert open(path, "rb").read() == blob


def test_a_hierarch_spelled_compression_keyword_is_refused(tmp_path):
    # "HIERARCH ZNAXIS1" set ZNAXIS1 and reshaped the image.
    packed = tmp_path / "packed.fits"
    image = torch.arange(64, dtype=torch.int16).reshape(8, 8)
    torchfits.write(str(packed), image, compress="RICE")
    blob = packed.read_bytes()
    for key in ("HIERARCH ZNAXIS1", "HIERARCH ZCMPTYPE"):
        with pytest.raises(ValueError, match=r"\[1\]: Z\w+ is a structural"):
            torchfits.update_header(packed, {key: 2}, hdu=1)
    assert packed.read_bytes() == blob


def test_a_hierarch_spelled_short_keyword_sets_that_card(tmp_path):
    path = _image(tmp_path / "img.fits")
    torchfits.update_header(path, {"HIERARCH OBJECT": "M32", "HIERARCH LONG NAME": 1})
    header = torchfits.read_header(path)
    assert header["OBJECT"] == "M32"
    assert [c.key for c in header.cards].count("OBJECT") == 1
    assert header["LONG NAME"] == 1


_UNPRINTABLE = r"printable ASCII characters \(32\.\.126\); unexpected byte"


@pytest.mark.parametrize(
    "edit",
    [
        {"updates": {"OBJECT\t": "x"}},
        {"updates": {"bzero\xa0": 1.0}},
        {"updates": {"\x1cOBJECT": "x"}},
        {"updates": {"HISTORY\t": "x"}},
        {"updates": {"COMMENT\xa0": "x"}},
        {"delete": "OBJECT\t"},
        {"rename": {"OBJECT": "TARGET\t"}},
        {"rename": {"OBJECT\xa0": "TARGET"}},
    ],
)
def test_a_keyword_that_is_not_printable_ascii_is_refused(tmp_path, edit):
    # strip() took "OBJECT\t" for OBJECT and "bzero\xa0" for BZERO, so the
    # card was set, deleted or renamed under another keyword, and "HISTORY\t"
    # was refused as a HISTORY card. Refused now as the writers refuse it,
    # naming the byte, before any byte is written.
    path = _image(tmp_path / "img.fits")
    blob = open(path, "rb").read()
    with pytest.raises(ValueError, match=_UNPRINTABLE):
        torchfits.update_header(path, **edit)
    assert open(path, "rb").read() == blob


def test_checksums_stay_valid(tmp_path):
    path = str(tmp_path / "mef.fits")
    torchfits.write(path, [torch.zeros(2, 2), torch.ones(3, 3)], checksum=True)
    torchfits.update_header(path, {"OBJECT": "M31"}, hdu=1, history="edited")
    for hdu in (0, 1):
        assert torchfits.verify_checksums(path, hdu)["status"] == "ok"
    plain = _image(tmp_path / "plain.fits")
    torchfits.update_header(plain, {"OBJECT": "M32"})
    assert torchfits.verify_checksums(plain, 0)["status"] == "no_checksums"
    torchfits.update_header(plain, {"OBJECT": "M33"}, checksum="write")
    assert torchfits.verify_checksums(plain, 0)["status"] == "ok"
    with pytest.raises(ValueError, match="do not also edit them"):
        torchfits.update_header(plain, {"CHECKSUM": "x"}, checksum="write")
    with pytest.raises(ValueError, match="cannot be deleted or renamed"):
        torchfits.update_header(plain, delete=["DATASUM"])
    with pytest.raises(ValueError, match="'keep' or 'write'"):
        torchfits.update_header(plain, {"A": 1}, checksum=True)  # type: ignore[arg-type]


def test_hdu_by_extname_and_out_of_range(tmp_path):
    path = str(tmp_path / "mef.fits")
    torchfits.write(path, [torch.zeros(2, 2), torch.ones(3, 3)])
    torchfits.update_header(path, {"EXTNAME": "SCI"}, hdu=1)
    torchfits.update_header(path, {"GAIN": 2.0}, hdu="sci")
    assert torchfits.read_header(path, "SCI")["GAIN"] == 2.0
    with pytest.raises(torchfits.HDUNotFoundError):
        torchfits.update_header(path, {"GAIN": 1.0}, hdu=5)
    with pytest.raises(torchfits.HDUNotFoundError):
        torchfits.update_header(path, {"GAIN": 1.0}, hdu="NOPE")


def test_reads_after_an_update_see_the_new_value(tmp_path):
    path = _image(tmp_path / "img.fits")
    # Warm every cache layer first: header, data+header read, HDUList.
    assert torchfits.read_header(path)["OBJECT"] == "M31"
    assert torchfits.read_keys(path, ["OBJECT"])["OBJECT"] == "M31"
    _data, header = torchfits.read(path, return_header=True)
    assert header["OBJECT"] == "M31"
    with torchfits.open(path) as hdul:
        assert hdul[0].header["OBJECT"] == "M31"
    torchfits.update_header(path, {"OBJECT": "M32"})
    assert torchfits.read_header(path)["OBJECT"] == "M32"
    assert torchfits.read_keys(path, ["OBJECT"])["OBJECT"] == "M32"
    _data, header = torchfits.read(path, return_header=True)
    assert header["OBJECT"] == "M32"
    with torchfits.open(path) as hdul:
        assert hdul[0].header["OBJECT"] == "M32"


def test_bad_requests_are_refused_before_any_write(tmp_path):
    path = _image(tmp_path / "img.fits")
    blob = open(path, "rb").read()
    bad = [
        (ValueError, {"updates": {"A": 1, "BAD=K": 2}}),  # would be written as BADK
        (ValueError, {"updates": {"A": 1, "A.B": 2}}),
        (ValueError, {"updates": {"A": 1, "ESO DET=X": 2}}),
        (ValueError, {"updates": {"A": 1, "NANKEY": float("nan")}}),
        (ValueError, {"updates": {"A": 1, "TEXT": "café"}}),
        (TypeError, {"updates": {"A": 1, "LIST": [1, 2]}}),
        (ValueError, {"updates": {"A": 1, "HISTORY": "x"}}),
        (ValueError, {"updates": {"A": (1, "c", "extra")}}),
        (ValueError, {"updates": {"A": 1}, "rename": {"B": "b"}}),
        (TypeError, {"updates": [("A", 1)]}),
    ]
    for exc_type, kwargs in bad:
        with pytest.raises(exc_type):
            torchfits.update_header(path, **kwargs)
    with pytest.raises(ValueError, match="pass history="):
        torchfits.update_header(path, {"HISTORY": "x"})
    assert open(path, "rb").read() == blob
    torchfits.update_header(path, {"npint": np.int16(3)})  # numpy scalar, any case
    assert torchfits.read_header(path)["NPINT"] == 3


def test_compressed_remote_and_filtered_paths_are_refused(tmp_path):
    path = _image(tmp_path / "img.fits")
    gz = tmp_path / "img.fits.gz"
    with open(path, "rb") as src, gzip.open(gz, "wb") as dst:
        shutil.copyfileobj(src, dst)
    blob = gz.read_bytes()
    with pytest.raises(ValueError, match="gzip-compressed as a whole"):
        torchfits.update_header(gz, {"OBJECT": "x"})
    assert gz.read_bytes() == blob
    with pytest.raises(ValueError, match="local file"):
        torchfits.update_header("https://example.org/img.fits", {"OBJECT": "x"})
    with pytest.raises(ValueError, match="hdu="):
        torchfits.update_header(path + "[1:2,1:2]", {"OBJECT": "x"})
    with pytest.raises(FileNotFoundError):
        torchfits.update_header(str(tmp_path / "missing.fits"), {"OBJECT": "x"})


def test_every_whole_file_compression_is_refused(tmp_path):
    # The refusal knew gzip, bzip2, compress and zip, but not pack (1f 1e),
    # which then failed in CFITSIO as "not a FITS file".
    packed = tmp_path / "img.fits.z"
    packed.write_bytes(b"\x1f\x1e" + open(_image(tmp_path / "img.fits"), "rb").read())
    blob = packed.read_bytes()
    with pytest.raises(ValueError, match="pack-compressed as a whole"):
        torchfits.update_header(str(packed), {"OBJECT": "x"})
    assert packed.read_bytes() == blob


def test_setkey_and_update_header_write_the_same_bytes(tmp_path):
    # No checksums here: CHECKSUM's comment carries a timestamp.
    api = _image(tmp_path / "api.fits")
    cli = str(tmp_path / "cli.fits")
    shutil.copyfile(api, cli)
    torchfits.update_header(api, {"OBSERVER": "someone"}, delete=["OBJECT"])
    assert (
        main(
            [
                "setkey",
                cli,
                "-k",
                "OBSERVER",
                "--value",
                "someone",
                "--delete",
                "OBJECT",
            ]
        )
        == 0
    )
    assert open(api, "rb").read() == open(cli, "rb").read()


def test_setkey_refuses_whole_file_compressed_input_clearly(tmp_path, capsys):
    path = _image(tmp_path / "img.fits")
    gz = tmp_path / "img.fits.gz"
    with open(path, "rb") as src, gzip.open(gz, "wb") as dst:
        shutil.copyfileobj(src, dst)
    assert main(["setkey", str(gz), "-k", "OBJECT", "--value", "x"]) == 3
    assert "gzip-compressed as a whole" in capsys.readouterr().err


def test_open_update_mode_points_at_update_header(tmp_path):
    path = _image(tmp_path / "img.fits")
    with pytest.raises(ValueError, match="update_header"):
        torchfits.open(path, mode="update")


def test_setkey_refuses_rewritten_keywords_and_finds_hierarch_in_any_case(tmp_path):
    path = _image(tmp_path / "img.fits")
    blob = open(path, "rb").read()
    # CFITSIO drops '=': this used to write a BADK card.
    assert main(["setkey", path, "-k", "BAD=K", "--value", "1"]) == 2
    assert main(["setkey", path, "--delete", "CHECKSUM"]) == 2
    assert open(path, "rb").read() == blob
    assert main(["setkey", path, "-k", "ESO DET DIT", "--value", "1.5"]) == 0
    assert main(["setkey", path, "--delete", "eso det dit"]) == 0
    assert "ESO DET DIT" not in torchfits.read_header(path)
    torchfits.update_header(path, {"ESO DET DIT": 2.0})
    torchfits.update_header(path, delete=["hierarch eso det dit"])
    assert "ESO DET DIT" not in torchfits.read_header(path)


def test_a_url_is_refused_as_not_editable():
    with pytest.raises(ValueError, match="local file"):
        torchfits.update_header("https://example.org/img.fits", {"OBJECT": "x"})
