"""Error audit: every user-triggerable error names what is wrong.

Each case triggers one user mistake on a public entry point and checks that
the exception is the documented typed one, is still an instance of the
built-in type earlier releases raised (so existing ``except`` clauses keep
working), and that its message names the file, the HDU, the column or the
keyword involved and says what to do. A raw CFITSIO status number never
reaches the user without a sentence.
"""

from __future__ import annotations

import os
import pickle
import re
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
import torch

import torchfits
import torchfits.table as tt
from torchfits import (
    ColumnExistsError,
    FITSFormatError,
    HDUNotFoundError,
    HDUTypeError,
    KeywordNotFoundError,
    TruncatedFITSError,
    UnknownColumnError,
)


@pytest.fixture(scope="module")
def files(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    root = tmp_path_factory.mktemp("errors")
    out = {name: str(root / f"{name}.fits") for name in ("img", "tab", "mef")}
    torchfits.write(out["img"], torch.arange(100, dtype=torch.float32).reshape(10, 10))
    tt.write(
        out["tab"], {"RA": np.arange(4.0), "DEC": np.arange(4.0), "FLUX": np.ones(4)}
    )
    torchfits.write(out["mef"], torch.zeros(4, 4))
    torchfits.insert_hdu(out["mef"], {"X": np.arange(3)}, 1, header={"EXTNAME": "CAT"})
    raw = Path(out["img"]).read_bytes()
    out["trunc_data"] = str(root / "trunc_data.fits")
    Path(out["trunc_data"]).write_bytes(raw[: 2880 + 100])
    out["trunc_header"] = str(root / "trunc_header.fits")
    Path(out["trunc_header"]).write_bytes(raw[:500])
    out["notfits"] = str(root / "notes.fits")
    Path(out["notfits"]).write_text("hello world\n" * 300)
    out["empty"] = str(root / "empty.fits")
    Path(out["empty"]).write_bytes(b"")
    out["missing"] = str(root / "nope.fits")
    out["nodir"] = str(root / "no_such_dir" / "out.fits")
    out["scratch"] = str(root / "scratch.fits")
    return out


# (id, call, typed exception, legacy built-in, substrings the message must hold)
# "{name}" in a substring is replaced by the basename of files[name].
Case = tuple[str, Callable[[dict[str, str]], Any], type, type, tuple[str, ...]]

CASES: list[Case] = [
    # --- missing / non-FITS / truncated files ---
    (
        "read-missing",
        lambda f: torchfits.read(f["missing"]),
        FileNotFoundError,
        RuntimeError,
        ("{missing}",),
    ),
    (
        "read-notfits",
        lambda f: torchfits.read(f["notfits"]),
        FITSFormatError,
        RuntimeError,
        ("{notfits}", "not a FITS file", "SIMPLE"),
    ),
    (
        "read_header-notfits",
        lambda f: torchfits.read_header(f["notfits"]),
        FITSFormatError,
        OSError,
        ("{notfits}", "not a FITS file"),
    ),
    (
        "open-notfits",
        lambda f: torchfits.open(f["notfits"]),
        FITSFormatError,
        RuntimeError,
        ("{notfits}", "not a FITS file"),
    ),
    (
        "read_num_hdus-notfits",
        lambda f: torchfits.read_num_hdus(f["notfits"]),
        FITSFormatError,
        RuntimeError,
        ("{notfits}",),
    ),
    (
        "read-empty",
        lambda f: torchfits.read(f["empty"]),
        FITSFormatError,
        RuntimeError,
        ("{empty}", "empty (0 bytes)"),
    ),
    (
        "read-truncated-data",
        lambda f: torchfits.read(f["trunc_data"]),
        TruncatedFITSError,
        RuntimeError,
        ("{trunc_data}", "truncated", "HDU 0", "copy it again"),
    ),
    (
        "read-truncated-data-nommap",
        lambda f: torchfits.read(f["trunc_data"], mmap=False),
        TruncatedFITSError,
        RuntimeError,
        ("{trunc_data}", "truncated"),
    ),
    (
        "read-truncated-header",
        lambda f: torchfits.read(f["trunc_header"]),
        TruncatedFITSError,
        RuntimeError,
        ("{trunc_header}", "before END"),
    ),
    (
        "read_header-truncated",
        lambda f: torchfits.read_header(f["trunc_header"]),
        TruncatedFITSError,
        OSError,
        ("{trunc_header}", "truncated"),
    ),
    (
        "open-truncated",
        lambda f: torchfits.open(f["trunc_header"]),
        TruncatedFITSError,
        RuntimeError,
        ("{trunc_header}", "truncated"),
    ),
    (
        "table.read-notfits",
        lambda f: tt.read(f["notfits"]),
        FITSFormatError,
        Exception,
        ("{notfits}",),
    ),
    # --- bad HDU index / name / kind ---
    (
        "read-hdu-index",
        lambda f: torchfits.read(f["img"], hdu=5),
        HDUNotFoundError,
        RuntimeError,
        ("{img}", "5", "1 HDU"),
    ),
    (
        "read-hdu-name",
        lambda f: torchfits.read(f["mef"], hdu="SCIX"),
        HDUNotFoundError,
        KeyError,
        ("{mef}", "'SCIX'"),
    ),
    (
        "read-hdu-float",
        lambda f: torchfits.read(f["img"], hdu=1.5),
        TypeError,
        TypeError,
        ("hdu must be", "float"),
    ),
    (
        "open-getitem",
        lambda f: torchfits.open(f["img"])[9],
        HDUNotFoundError,
        IndexError,
        ("{img}", "9"),
    ),
    (
        "read_header-hdu",
        lambda f: torchfits.read_header(f["img"], hdu=9),
        HDUNotFoundError,
        RuntimeError,
        ("{img}",),
    ),
    (
        "verify-hdu",
        lambda f: torchfits.verify_checksums(f["img"], hdu=4),
        HDUNotFoundError,
        RuntimeError,
        ("{img}",),
    ),
    (
        "delete_hdu-hdu",
        lambda f: torchfits.delete_hdu(f["mef"], 7),
        HDUNotFoundError,
        RuntimeError,
        ("{mef}", "2 HDUs"),
    ),
    (
        "read_nrows-image",
        lambda f: torchfits.read_nrows(f["img"], hdu=0),
        HDUTypeError,
        RuntimeError,
        ("{img}", "HDU 0", "an image, not a table", "torchfits.read"),
    ),
    (
        "read_colnames-image",
        lambda f: torchfits.read_colnames(f["img"], hdu=0),
        HDUTypeError,
        RuntimeError,
        ("{img}", "not a table"),
    ),
    (
        "read_table_info-image",
        lambda f: torchfits.read_table_info(f["mef"], hdu=0),
        HDUTypeError,
        RuntimeError,
        ("{mef}", "not a table"),
    ),
    (
        "open_table_reader-image",
        lambda f: torchfits.open_table_reader(f["img"], 0),
        HDUTypeError,
        RuntimeError,
        ("{img}", "HDU 0", "an image, not a table", "torchfits.read"),
    ),
    (
        "read_shape-table",
        lambda f: torchfits.read_shape(f["tab"], hdu=1),
        HDUTypeError,
        RuntimeError,
        ("{tab}", "HDU 1", "binary table, not an image", "table.read"),
    ),
    (
        "read-mode-image-on-table",
        lambda f: torchfits.read(f["tab"], hdu=1, mode="image"),
        HDUTypeError,
        RuntimeError,
        ("{tab}", "not an image"),
    ),
    (
        "read-mode-table-on-image",
        lambda f: torchfits.read(f["img"], hdu=0, mode="table"),
        HDUTypeError,
        RuntimeError,
        ("{img}", "not a table"),
    ),
    (
        "table.read-image",
        lambda f: tt.read(f["img"], hdu=0),
        HDUTypeError,
        RuntimeError,
        ("{img}", "HDU 0", "not a table"),
    ),
    (
        "table.schema-image",
        lambda f: tt.schema(f["img"], hdu=0),
        HDUTypeError,
        RuntimeError,
        ("{img}", "not a table"),
    ),
    # --- unknown / existing columns ---
    (
        "read-columns",
        lambda f: torchfits.read(f["tab"], hdu=1, columns=["flux"]),
        UnknownColumnError,
        KeyError,
        ("{tab}", "HDU 1", "'flux'", "RA, DEC, FLUX", "did you mean 'FLUX'"),
    ),
    (
        "table.read-columns",
        lambda f: tt.read(f["tab"], columns=["FLUXX"]),
        UnknownColumnError,
        ValueError,
        ("{tab}", "'FLUXX'", "did you mean 'FLUX'"),
    ),
    (
        "table.scan-columns",
        lambda f: list(tt.scan(f["tab"], columns=["Q"])),
        UnknownColumnError,
        KeyError,
        ("{tab}", "'Q'"),
    ),
    (
        "table.read-where-column",
        lambda f: tt.read(f["tab"], where="Z > 3"),
        UnknownColumnError,
        ValueError,
        ("{tab}", "where='Z > 3'", "'Z'", "RA, DEC, FLUX"),
    ),
    (
        "table.read-where-syntax",
        lambda f: tt.read(f["tab"], where="RA >>> 3"),
        ValueError,
        ValueError,
        ("where='RA >>> 3'", "MAG < 20"),
    ),
    (
        "table.insert_column-exists",
        lambda f: tt.insert_column(f["tab"], "RA", np.arange(4.0)),
        ColumnExistsError,
        ValueError,
        ("{tab}", "'RA'", "already exists", "replace_column"),
    ),
    (
        "table.rename-unknown",
        lambda f: tt.rename_columns(f["tab"], {"ra": "X"}),
        UnknownColumnError,
        KeyError,
        ("{tab}", "rename_columns", "did you mean 'RA'"),
    ),
    (
        "table.rename-exists",
        lambda f: tt.rename_columns(f["tab"], {"RA": "DEC"}),
        ColumnExistsError,
        KeyError,
        ("{tab}", "'DEC'", "already exists"),
    ),
    (
        "table.drop-unknown",
        lambda f: tt.drop_columns(f["tab"], ["NOPE"]),
        UnknownColumnError,
        ValueError,
        ("{tab}", "drop_columns", "'NOPE'"),
    ),
    (
        "table.update_rows-unknown",
        lambda f: tt.update_rows(
            f["tab"], {"NOPE": np.arange(2)}, row_slice=slice(0, 2)
        ),
        UnknownColumnError,
        ValueError,
        ("{tab}", "update_rows", "'NOPE'"),
    ),
    (
        "table.append_rows-unknown",
        lambda f: tt.append_rows(f["tab"], {"NOPE": np.arange(2)}),
        UnknownColumnError,
        ValueError,
        ("{tab}", "append_rows", "'NOPE'"),
    ),
    (
        "table.replace_column-unknown",
        lambda f: tt.replace_column(f["tab"], "NOPE", np.arange(4)),
        UnknownColumnError,
        KeyError,
        ("{tab}", "'NOPE'"),
    ),
    (
        "TableHDURef-getitem",
        lambda f: torchfits.open(f["tab"])[1]["NOPE"],
        UnknownColumnError,
        KeyError,
        ("{tab}", "HDU 1", "'NOPE'"),
    ),
    (
        "TableHDU-getitem",
        lambda f: torchfits.open(f["tab"])[1].materialize()["NOPE"],
        UnknownColumnError,
        KeyError,
        ("'NOPE'", "RA, DEC, FLUX"),
    ),
    # --- keywords ---
    (
        "read_keys-missing",
        lambda f: torchfits.read_keys(f["img"], ["NAXIS", "NOPE"]),
        KeywordNotFoundError,
        RuntimeError,
        ("{img}", "HDU 0", "'NOPE'", "header.get"),
    ),
    (
        "read_keys-close",
        lambda f: torchfits.read_keys(f["img"], ["NAXIS3X"]),
        KeywordNotFoundError,
        KeyError,
        ("did you mean",),
    ),
    (
        "header-getitem",
        lambda f: torchfits.read_header(f["img"])["BITPX"],
        KeywordNotFoundError,
        KeyError,
        ("'BITPX'", "did you mean 'BITPIX'", "header.get"),
    ),
    # --- writes ---
    (
        "write-exists",
        lambda f: torchfits.write(f["img"], torch.zeros(2)),
        FileExistsError,
        OSError,
        ("{img}", "overwrite=True"),
    ),
    (
        "write-missing-dir",
        lambda f: torchfits.write(f["nodir"], torch.zeros(2)),
        FileNotFoundError,
        RuntimeError,
        ("no_such_dir", "does not exist", "makedirs"),
    ),
    (
        "table.write-missing-dir",
        lambda f: tt.write(f["nodir"], {"A": np.arange(2)}),
        FileNotFoundError,
        OSError,
        ("no_such_dir", "does not exist"),
    ),
    (
        "write-complex",
        lambda f: torchfits.write(
            f["scratch"], torch.zeros(2, dtype=torch.complex64), overwrite=True
        ),
        RuntimeError,
        RuntimeError,
        ("scratch.fits", "complex64", "view_as_real"),
    ),
    (
        "write-bool",
        lambda f: torchfits.write(
            f["scratch"], torch.zeros(2, dtype=torch.bool), overwrite=True
        ),
        RuntimeError,
        RuntimeError,
        ("bool", "torch.uint8"),
    ),
]


def _check(
    exc: BaseException,
    typed: type,
    legacy: type,
    needles: tuple[str, ...],
    files: dict[str, str],
) -> None:
    assert isinstance(exc, typed), (type(exc), exc)
    assert isinstance(exc, legacy), (type(exc).__mro__, legacy)
    text = str(exc)
    for needle in needles:
        needle = re.sub(
            r"\{(\w+)\}", lambda m: os.path.basename(files[m.group(1)]), needle
        )
        assert needle in text, (needle, text)
    # A CFITSIO status number never reaches the user bare.
    assert not re.search(r"status\s*=\s*\d+", text), text


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_user_error_names_what_is_wrong(case: Case, files: dict[str, str]) -> None:
    _id, call, typed, legacy, needles = case
    with pytest.raises(BaseException) as info:
        call(files)
    _check(info.value, typed, legacy, needles, files)


def test_failed_write_leaves_nothing_behind(files: dict[str, str]) -> None:
    directory = os.path.dirname(files["scratch"])
    before = set(os.listdir(directory))
    with pytest.raises(RuntimeError):
        torchfits.write(
            os.path.join(directory, "c.fits"), torch.zeros(2, dtype=torch.complex64)
        )
    assert set(os.listdir(directory)) == before


@pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="root ignores directory permissions",
)
def test_write_into_read_only_directory(tmp_path: Path) -> None:
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o500)
    try:
        with pytest.raises(PermissionError) as info:
            torchfits.write(str(ro / "x.fits"), torch.zeros(2))
        assert isinstance(info.value, RuntimeError)
        assert "permission denied" in str(info.value) and str(ro) in str(info.value)
    finally:
        ro.chmod(0o700)


def test_write_permission_check_uses_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same check as above, runnable as root: the system refuses the file, and
    the directory reports no access."""
    from torchfits import _native

    def refuse(path: str, *args: object, **kwargs: object) -> None:
        raise PermissionError(13, "Permission denied", path)

    monkeypatch.setattr(_native, "write_file", refuse)
    real_access = os.access
    monkeypatch.setattr(
        os,
        "access",
        lambda p, mode, **kw: (
            False if os.fspath(p) == str(tmp_path) else real_access(p, mode, **kw)
        ),
    )
    with pytest.raises(PermissionError, match="permission denied on directory") as info:
        torchfits.write(str(tmp_path / "x.fits"), torch.zeros(2))
    assert isinstance(info.value, RuntimeError)
    assert not list(tmp_path.iterdir())


def test_truncation_after_requested_hdu_is_not_blamed(tmp_path: Path) -> None:
    """A file cut in HDU 2 still reads HDU 0, and a later failure there is
    not reported as truncation of the requested HDU."""
    path = tmp_path / "mef.fits"
    torchfits.write(str(path), [torch.zeros(10, 10), torch.ones(100, 100)])
    raw = path.read_bytes()
    path.write_bytes(raw[: len(raw) - 5000])
    assert torch.equal(torchfits.read(str(path), hdu=0), torch.zeros(10, 10))
    with pytest.raises(TruncatedFITSError) as info:
        torchfits.read(str(path), hdu=1)
    assert info.value.hdu == 1 and info.value.path == str(path)


def test_gzip_wrapped_file_is_not_probed(tmp_path: Path) -> None:
    """The format probe does not decompress: a corrupt .gz keeps CFITSIO's error."""
    path = tmp_path / "bad.fits.gz"
    path.write_bytes(b"\x1f\x8b" + b"\x00" * 100)
    with pytest.raises(RuntimeError) as info:
        torchfits.read(str(path))
    assert not isinstance(info.value, FITSFormatError)


def test_zip_wrapped_file_is_named(tmp_path: Path) -> None:
    """CFITSIO takes a zip for compressed but cannot open it; its bare "Could
    not open FITS file" left out what update_header says: zip-compressed."""
    import zipfile

    plain = tmp_path / "img.fits"
    torchfits.write(str(plain), torch.zeros(4, 4))
    path = tmp_path / "img.fits.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("img.fits", plain.read_bytes())
    with pytest.raises(FITSFormatError, match="zip-compressed as a whole"):
        torchfits.read(str(path))
    with pytest.raises(FITSFormatError, match="zip-compressed as a whole"):
        torchfits.open(str(path))


@pytest.mark.parametrize(
    "error",
    [
        UnknownColumnError.for_names(["X"], ["A"], path="t.fits", hdu=1),
        ColumnExistsError.for_names(["A"], path="t.fits", hdu=1),
        KeywordNotFoundError.for_keys(["K"], path="t.fits", hdu=0),
        HDUTypeError.for_hdu("t.fits", 1, "BINARY_TABLE", "image"),
        FITSFormatError.for_path("t.fits", "is not a FITS file"),
    ],
    ids=lambda e: type(e).__name__,
)
def test_typed_errors_pickle_with_attributes(error: Exception) -> None:
    """DataLoader workers pickle exceptions back to the parent."""
    clone = pickle.loads(pickle.dumps(error))
    assert type(clone) is type(error)
    assert str(clone) == str(error)
    assert clone.__dict__ == error.__dict__


def test_cli_does_not_repeat_the_path(
    files: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    from torchfits.cli.main import main

    assert main(["info", files["notfits"]]) == 3
    err = capsys.readouterr().err
    assert err.count(files["notfits"]) == 1, err
    assert "not a FITS file" in err
