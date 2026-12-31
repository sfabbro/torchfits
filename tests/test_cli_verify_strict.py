"""``torchfits verify``: structure walk for compressed and remote files, and
``--strict`` fitsverify-style standard checks.

Each broken file is a valid FITS file with one byte-level defect, the same
defects the harness cross-checks against ``fitsverify``: every one of them
gives ``fitsverify`` errors (or warnings, for the ``warn_*`` cases) and
``torchfits verify --strict`` the same verdict. Without ``--strict`` only
truncation (exit 3) and checksum mismatches (exit 4) fail, as before.
"""

from __future__ import annotations

import bz2
import functools
import gzip
import http.server
import json
import threading
import warnings

import pytest

import torchfits

from torchfits._fits_verify import check_standard, parse_value
from torchfits.cli.main import main

B = 2880


def card(key: str, value: str = "", comment: str = "") -> str:
    """A fixed-format card (strings start in column 11, others end in 30)."""
    if key == "END":
        return "END".ljust(80)
    text = (
        f"{key:<8}= {value:<20}" if value.startswith("'") else f"{key:<8}= {value:>20}"
    )
    if comment:
        text += f" / {comment}"
    return text[:80].ljust(80)


def header(cards: list[str]) -> bytes:
    text = "".join(c.ljust(80)[:80] for c in cards) + "END".ljust(80)
    return (text + " " * (-len(text) % B)).encode("latin-1")


def pad(data: bytes, fill: bytes = b"\0") -> bytes:
    return data + fill * (-len(data) % B)


def image(extra=(), *, bitpix=16, naxis=(4, 3), order=None) -> bytes:
    cards = [card("SIMPLE", "T"), card("BITPIX", str(bitpix))]
    cards += [card("NAXIS", str(len(naxis)))]
    cards += [card(f"NAXIS{i + 1}", str(n)) for i, n in enumerate(naxis)]
    cards += list(extra)
    if order:
        cards = order(cards)
    nbytes = abs(bitpix) // 8 * functools.reduce(lambda a, b: a * b, naxis, 1)
    return header(cards) + pad(b"\x01" * nbytes)


COLS = [("A", "J", 4), ("B", "D", 8)]


def bintable(cols=COLS, nrows=5, extra=(), *, naxis1=None, gcount="1") -> bytes:
    width = sum(w for _, _, w in cols) if naxis1 is None else naxis1
    cards = [
        card("XTENSION", "'BINTABLE'"),
        card("BITPIX", "8"),
        card("NAXIS", "2"),
        card("NAXIS1", str(width)),
        card("NAXIS2", str(nrows)),
        card("PCOUNT", "0"),
        card("GCOUNT", gcount),
        card("TFIELDS", str(len(cols))),
    ]
    for i, (name, tform, _w) in enumerate(cols, 1):
        cards += [card(f"TTYPE{i}", f"'{name}'"), card(f"TFORM{i}", f"'{tform}'")]
    cards += list(extra)
    return header(cards) + pad(b"\0" * width * nrows)


def ascii_table(rows=3) -> bytes:
    cards = [
        card("XTENSION", "'TABLE   '"),
        card("BITPIX", "8"),
        card("NAXIS", "2"),
        card("NAXIS1", "10"),
        card("NAXIS2", str(rows)),
        card("PCOUNT", "0"),
        card("GCOUNT", "1"),
        card("TFIELDS", "2"),
        card("TTYPE1", "'N'"),
        card("TFORM1", "'I4'"),
        card("TBCOL1", "1"),
        card("TTYPE2", "'F'"),
        card("TFORM2", "'F6.2'"),
        card("TBCOL2", "5"),
    ]
    return header(cards) + pad(b"   1  1.50" * rows, b" ")


def _set_byte(data: bytes, offset: int, value: bytes) -> bytes:
    return data[:offset] + value + data[offset + len(value) :]


def _end_offset(data: bytes) -> int:
    return next(i for i in range(0, len(data), 80) if data[i : i + 8] == b"END     ")


GOOD = {
    "blank_tdim": image()
    + bintable([("X", "J", 4)], 2, [card("TDIM1", "'        '"), card("TDISP1", "''")]),
    "displays": image()
    + bintable(
        [("A", "J", 4), ("B", "D", 8), ("C", "5A", 5), ("D", "L", 1), ("E", "2X", 1)],
        2,
        [
            card("TDISP1", "'I8.3'"),
            card("TDISP2", "'D25.17E3'"),
            card("TDISP3", "'A5'"),
            card("TDISP4", "'L1'"),
            card("TDISP5", "'B2'"),
        ],
    ),
    "world": image(
        [
            card("DATE", "'2023-02-28T23:59:60.5'"),
            card("DATE-OBS", "'31/12/99'"),
            card("WCSAXES", "3"),
            *(card(f"CTYPE{i}", "'LINEAR'") for i in (1, 2, 3)),
            *(card(f"CRPIX{i}", "1") for i in (1, 2, 3)),
            *(card(f"CRVAL{i}", "0.0") for i in (1, 2, 3)),
            card("CDELT3", "1.0D-3"),
            card("PC3_1", "0.5"),
            card("RADESYS", "'ICRS'"),
        ]
    ),
    "image": image(),
    "mef": image() + bintable() + ascii_table(),
    "float": image(bitpix=-32, extra=[card("BUNIT", "'adu'")]),
    "scaled_table": image()
    + bintable([("I", "I", 2)], 3, [card("TSCAL1", "2.0"), card("TNULL1", "-1")]),
}

ERRORS = {
    "order": (
        image(order=lambda c: [c[0], c[2], c[1], *c[3:]]),
        "BITPIX is out of order",
    ),
    "fixed": (
        header([card("SIMPLE", "T"), "BITPIX  = 16".ljust(80), card("NAXIS", "0")]),
        "not in fixed format",
    ),
    "char": (image([card("OBJECT", "'caf\xe9'")]), "illegal characters"),
    "keyname": (image([card("obj", "'x'")]), "keyword name"),
    "value": (image(["EXPTIME = 12.3.4".ljust(80)]), "illegal value"),
    "slash": (
        image(["EXPTIME =                 12.3 seconds".ljust(80)]),
        "not separated by '/'",
    ),
    "quote": (image(["OBJECT  = 'open".ljust(80)]), "no closing quote"),
    "hfill": (
        (lambda d: _set_byte(d, _end_offset(d) + 160, b"x"))(image()),
        "header fill",
    ),
    "endcard": (
        (lambda d: _set_byte(d, _end_offset(d) + 40, b"x"))(image()),
        "END card",
    ),
    "dfill": (_set_byte(image(), 2 * B - 1, b"\x07"), "data fill"),
    "ascii_fill": (
        _set_byte(image() + ascii_table(), 4 * B - 1, b"\0"),
        "not all blanks",
    ),
    "trailing": (image() + b"junk" * 10, "extraneous bytes"),
    "nopad": (image()[: B + 24], "padding"),
    "blank_float": (image([card("BLANK", "0")], bitpix=-32), "BLANK"),
    "tnull_float": (image() + bintable(extra=[card("TNULL2", "0")]), "TNULL2"),
    "xtension_primary": (
        image([card("XTENSION", "'IMAGE'")]),
        "XTENSION is not allowed",
    ),
    "extend_ext": (image() + bintable(extra=[card("EXTEND", "T")]), "EXTEND"),
    "colkey_image": (image([card("TTYPE1", "'X'")]), "not allowed in an image"),
    "bscale_table": (
        image() + bintable(extra=[card("BSCALE", "2.0")]),
        "not allowed in a table",
    ),
    "tbcol_bintable": (
        image() + bintable(extra=[card("TBCOL1", "1")]),
        "binary table",
    ),
    "index": (image() + bintable(extra=[card("TUNIT3", "'m'")]), "exceeds TFIELDS"),
    "type": (image([card("BSCALE", "'two'")]), "must be a number"),
    "dup_mandatory": (image([card("BITPIX", "16")]), "appears 2 times"),
    "tscal_char": (
        image() + bintable([("S", "8A", 8)], 2, [card("TSCAL1", "2.0")]),
        "TSCAL1",
    ),
    "tdim": (
        image() + bintable([("V", "6E", 24)], 2, [card("TDIM1", "'(4,2)'")]),
        "TDIM1",
    ),
    "tform": (image() + bintable([("V", "4Z", 4)], 2), "not a valid binary"),
    "tform_trailing": (
        image() + bintable([("V", "1Jjunk", 4)], 2),
        "TFORM1 = '1Jjunk' is not a valid binary",
    ),
    "tform_space": (
        image() + bintable([("V", " J", 4)], 2),
        "leading spaces",
    ),
    "naxis_extra": (image([card("NAXIS3", "2")]), "NAXIS3 is not allowed"),
    "pcount_image": (
        image()
        + header(
            [
                card("XTENSION", "'IMAGE   '"),
                card("BITPIX", "8"),
                card("NAXIS", "1"),
                card("NAXIS1", "4"),
                card("PCOUNT", "4"),
                card("GCOUNT", "1"),
            ]
        )
        + pad(b"\0" * 8),
        "PCOUNT = 4 must be 0",
    ),
    "tform_sum": (
        image()
        + header(
            [
                card("XTENSION", "'BINTABLE'"),
                card("BITPIX", "8"),
                card("NAXIS", "2"),
                card("NAXIS1", "6"),
                card("NAXIS2", "1"),
                card("PCOUNT", "0"),
                card("GCOUNT", "1"),
                card("TFIELDS", "1"),
                card("TFORM1", "'J'"),
                card("TTYPE1", "'A'"),
            ]
        )
        + pad(b"\0" * 6),
        "differs from NAXIS1",
    ),
    "tbcol_range": (
        (
            lambda d: d.replace(
                card("TBCOL2", "5").encode(), card("TBCOL2", "8").encode()
            )
        )(image() + ascii_table()),
        "does not fit",
    ),
}


def wcs(*cards: tuple[str, str]) -> bytes:
    return image([card(*pair) for pair in cards])


def column(tform: str, width: int, *cards: tuple[str, str]) -> bytes:
    return image() + bintable([("X", tform, width)], 2, [card(*pair) for pair in cards])


# What files of archives have, and what fitsverify says about it.
ERRORS |= {
    "lower_exponent": (wcs(("BSCALE", "2.13360e-10")), "exponent in lower case"),
    "lower_exponent_complex": (wcs(("Z", "(1.0e5, 2.0)")), "exponent in lower case"),
    "date_blank": (wcs(("DATE-END", "'        '")), "'' is not a date"),
    "date_short": (wcs(("DATE", "'28/3/75'")), "'28/3/75' is not a date"),
    "date_no_day": (wcs(("DATE-OBS", "'2023-02-29'")), "is not a date"),
    "date_no_hour": (wcs(("DATE", "'2023-02-28T24:00:00'")), "is not a date"),
    "cdelt": (wcs(("CDELT4", "0.0")), "CDELT4 (card 6) must not be 0"),
    "crder": (wcs(("CRDER1", "-1.0")), "must not be negative"),
    "wcsaxes_late": (
        wcs(("CTYPE1", "'RA---TAN'"), ("WCSAXES", "2")),
        "WCSAXES (card 7) must stand before CTYPE1 (card 6)",
    ),
    "wcsaxes_few": (
        wcs(("WCSAXES", "2"), ("CRPIX3", "1.0")),
        "there is no axis 3, as WCSAXES = 2",
    ),
    "two_matrices": (wcs(("PC1_1", "1.0"), ("CD1_1", "1.0")), "PCi_j and CDi_j"),
    "matrix_and_angle": (wcs(("PC1_1", "1.0"), ("CROTA2", "1.0")), "PCi_j and CROTA2"),
    "no_value": (column("J", 4, ("TUNIT1", "")), "has no value; it must be a string"),
    "pcount": (wcs(("PCOUNT", "0")), "PCOUNT is not allowed in a primary array"),
    "parameter": (wcs(("PSCAL1", "1.0")), "only allowed with random groups"),
    "inherit": (
        column("J", 4, ("INHERIT", "'T'")),
        "INHERIT (card 11) must be a logic",
    ),
    "no_extend": (
        image([card("EXTEND", "F")]) + bintable(),
        "EXTEND = F, but there are extensions",
    ),
    "xtension_blank": (
        (image() + bintable()).replace(b"'BINTABLE' ", b"'BINTABLE '"),
        "XTENSION has ' ' behind",
    ),
    "xtension_unknown": (
        image() + bintable().replace(b"'BINTABLE'", b"'HDRLET  '"),
        "'HDRLET' is not a registered",
    ),
    "tdisp_digits": (column("E", 4, ("TDISP1", "'F3.6'")), "not a valid display"),
    "tdisp_short": (column("E", 4, ("TDISP1", "'1E'")), "not a valid display"),
    "tdisp_width": (column("E", 4, ("TDISP1", "'E9.5'")), "not a valid display"),
    "tdisp_kind": (column("J", 4, ("TDISP1", "'A8'")), "cannot show a J column"),
    "tnull_text": (
        column("8A", 8, ("TNULL1", "5")),
        "only allowed for a column of int",
    ),
}

WARNINGS = {
    "limit_index": (column("J", 4, ("TLMIN4", "0")), "TLMIN4: column index 4"),
    "null": (wcs(("FOO", "")), "FOO (card 6) has no value"),
    "axis": (wcs(("CRPIX3", "1.0")), "there is no axis 3, as NAXIS = 2"),
    "ctype": (
        wcs(("CRPIX1", "1.0"), ("CRVAL1", "1.0")),
        "there is no CTYPEi for some of the 1 axes",
    ),
    "frame": (wcs(("RADESYS", "'FK9'")), "'FK9' is not a known frame"),
    "date_2005": (wcs(("DATE", "'31/12/05'")), "a date of 1905, not of 2005"),
    "same_column": (
        image() + bintable([("a", "J", 4), ("A", "J", 4)], 2),
        "columns 1 and 2 have the same name",
    ),
    "tnull_range": (column("B", 1, ("TNULL1", "256")), "no number that a B column"),
    "dup_key": (image([card("OBJECT", "'a'"), card("OBJECT", "'b'")]), "duplicated"),
    "epoch": (image([card("EPOCH", "2000.0")]), "deprecated"),
    "bscale0": (image([card("BSCALE", "0.0")]), "BSCALE = 0"),
    "ttype": (image() + bintable([("A-B", "J", 4)], 2), "TTYPE1"),
    "simple_f": (
        image().replace(card("SIMPLE", "T").encode(), card("SIMPLE", "F").encode()),
        "SIMPLE = F",
    ),
    "same_extname": (
        image()
        + bintable(extra=[card("EXTNAME", "'X'")])
        + bintable(extra=[card("EXTNAME", "'x'")]),
        "same EXTNAME",
    ),
}


def _strict(path, capsys, *extra):
    code = main(["verify", "--strict", "-f", "json", *extra, str(path)])
    out = capsys.readouterr()
    records = json.loads(out.out) if out.out.strip() else []
    return code, records, out.err


@pytest.mark.parametrize("name", sorted(GOOD))
def test_valid_files_pass_strict(tmp_path, capsys, name):
    path = tmp_path / f"{name}.fits"
    path.write_bytes(GOOD[name])
    code, records, err = _strict(path, capsys)
    assert code == 0, err
    assert records and all(r["ok"] and r["issues"] == [] for r in records)


@pytest.mark.parametrize("name", sorted(ERRORS))
def test_each_standard_error_fails_strict(tmp_path, capsys, name):
    data, needle = ERRORS[name]
    path = tmp_path / f"{name}.fits"
    path.write_bytes(data)
    issues = check_standard(path)
    assert issues is not None
    errors = [i.message for i in issues if i.severity == "error"]
    assert any(needle in m for m in errors), errors
    code, records, err = _strict(path, capsys)
    if code == 3:
        # CFITSIO cannot open it at all: the I/O error carries the findings.
        assert needle in err
        return
    assert code == 4, err
    assert any(not r["ok"] for r in records)
    # The default verdict is unchanged: no standard checks without --strict.
    assert main(["verify", str(path)]) == 0
    capsys.readouterr()


@pytest.mark.parametrize("name", sorted(WARNINGS))
def test_warnings_do_not_fail(tmp_path, capsys, name):
    data, needle = WARNINGS[name]
    path = tmp_path / f"{name}.fits"
    path.write_bytes(data)
    code, records, err = _strict(path, capsys)
    assert code == 0, err
    found = [i for r in records for i in r["issues"]]
    assert found and all(i["severity"] == "warning" for i in found)
    assert any(needle in i["message"] for i in found), found


def test_text_output_lists_issues(tmp_path, capsys):
    path = tmp_path / "bad.fits"
    path.write_bytes(_set_byte(image(), 2 * B - 1, b"\x07"))
    assert main(["verify", "--strict", str(path)]) == 4
    out = capsys.readouterr().out
    assert " INVALID " in out
    assert "  error: data fill bytes" in out


def test_hdu_selection_limits_strict_findings(tmp_path, capsys):
    path = tmp_path / "bad.fits"
    path.write_bytes(image() + bintable(extra=[card("TNULL2", "0")]))
    assert _strict(path, capsys, "-e", "0")[0] == 0
    assert _strict(path, capsys, "-e", "1")[0] == 4


@pytest.mark.parametrize(
    "text,kind,problem",
    [
        ("                   T", "logical", None),
        ("                  42 / c", "integer", None),
        ("              -1.5D3", "real", None),
        ("'it''s' / quote", "string", None),
        ("(1.0, -2)", "complex", None),
        ("", "undefined", None),
        ("   / only a comment", "undefined", None),
        ("'abc", "string", "string value has no closing quote"),
        ("1.0 x", "real", "value and comment are not separated by '/'"),
        ("(1.0)", "complex", "illegal complex value '(1.0)'"),
        ("TRUE", "undefined", "illegal value 'TRUE'"),
    ],
)
def test_parse_value(text, kind, problem):
    got_kind, _text, got_problem = parse_value(text)
    assert (got_kind, got_problem) == (kind, problem)


# -- compressed and remote files ----------------------------------------------


def _truncated_mef() -> bytes:
    data = GOOD["mef"]
    return data[: len(data) - B - 100]


@pytest.mark.parametrize(
    "compress",
    [
        pytest.param(gzip.compress, id="gz"),
        pytest.param(bz2.compress, id="bz2"),
    ],
)
def test_truncated_compressed_file_is_io_error(tmp_path, capsys, compress):
    suffix = ".gz" if compress is gzip.compress else ".bz2"
    good = tmp_path / f"good.fits{suffix}"
    good.write_bytes(compress(GOOD["mef"]))
    assert main(["verify", str(good)]) == 0
    bad = tmp_path / f"bad.fits{suffix}"
    bad.write_bytes(compress(_truncated_mef()))
    capsys.readouterr()
    assert main(["verify", str(bad)]) == 3
    assert "truncated" in capsys.readouterr().err
    assert main(["verify", "--strict", str(bad)]) == 3


def test_cut_gzip_stream_is_io_error(tmp_path, capsys):
    path = tmp_path / "cut.fits.gz"
    path.write_bytes(gzip.compress(GOOD["mef"])[:-50])
    assert main(["verify", str(path)]) == 3
    assert "compressed stream" in capsys.readouterr().err


def test_strict_checks_run_inside_gzip(tmp_path, capsys):
    path = tmp_path / "bad.fits.gz"
    path.write_bytes(gzip.compress(_set_byte(image(), 2 * B - 1, b"\x07")))
    code, records, _ = _strict(path, capsys)
    assert code == 4
    assert "data fill" in records[0]["issues"][0]["message"]


@pytest.fixture
def http_root(tmp_path, monkeypatch):
    root = tmp_path / "www"
    root.mkdir()
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=str(root)
    )
    handler.log_message = lambda *args: None  # type: ignore[method-assign]
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    monkeypatch.setenv("TORCHFITS_ALLOW_PRIVATE_HOSTS", "1")
    warnings.filterwarnings("ignore", "TORCHFITS_ALLOW_PRIVATE_HOSTS")
    yield root, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.mark.filterwarnings("ignore:TORCHFITS_ALLOW_PRIVATE_HOSTS:RuntimeWarning")
def test_remote_files_are_walked(http_root, capsys):
    root, base = http_root
    (root / "good.fits").write_bytes(GOOD["mef"])
    (root / "trunc.fits.gz").write_bytes(gzip.compress(_truncated_mef()))
    (root / "fill.fits").write_bytes(_set_byte(image(), 2 * B - 1, b"\x07"))
    assert main(["verify", f"{base}/good.fits"]) == 0
    assert f"{base}/good.fits:2" in capsys.readouterr().out
    assert main(["verify", f"{base}/trunc.fits.gz"]) == 3
    err = capsys.readouterr().err
    assert "truncated" in err and "torchfits-verify-" not in err
    assert main(["verify", f"{base}/fill.fits"]) == 0
    assert main(["verify", "--strict", f"{base}/fill.fits"]) == 4
    assert main(["verify", f"{base}/missing.fits"]) == 3


def _image_extension(gcount: int) -> bytes:
    cards = [card("XTENSION", "'IMAGE   '"), card("BITPIX", "16")]
    cards += [card("NAXIS", "1"), card("NAXIS1", "6")]
    cards += [card("PCOUNT", "0"), card("GCOUNT", str(gcount))]
    return header(cards) + pad(b"\x00\x01" * 6)


def test_negative_gcount_is_reported_and_the_walk_goes_on(tmp_path):
    primary = header([card("SIMPLE", "T"), card("BITPIX", "8"), card("NAXIS", "0")])
    path = tmp_path / "g.fits"
    path.write_bytes(primary + _image_extension(1) + _image_extension(1))
    assert check_standard(path) == []
    path.write_bytes(primary + _image_extension(-1) + _image_extension(1))
    found = [(i.hdu, i.message) for i in check_standard(path)]
    # A size of -12 bytes read the pixels and the next HDU as 8628
    # extraneous bytes and non-zero data fill.
    assert found == [(1, "GCOUNT = -1 must be 1 in an IMAGE extension")]


def test_negative_gcount_in_a_primary_is_reported(tmp_path):
    cards = [card("SIMPLE", "T"), card("BITPIX", "16"), card("NAXIS", "1")]
    cards += [card("NAXIS1", "6"), card("GCOUNT", "-1")]
    path = tmp_path / "p.fits"
    path.write_bytes(header(cards) + pad(b"\x00\x01" * 6) + _image_extension(1))
    found = [(i.hdu, i.message) for i in check_standard(path)]
    assert found == [(0, "GCOUNT is not allowed in a primary array")]


def test_character_tform_suffixes_stay_valid(tmp_path):
    path = tmp_path / "a.fits"
    path.write_bytes(image() + bintable([("S", "12A4", 12), ("T", "8A:SSTR4", 8)], 2))
    assert [i for i in check_standard(path) if i.severity == "error"] == []


@pytest.mark.parametrize("tool", ["torchfits", "astropy"])
@pytest.mark.parametrize("dtype", ["int16", "uint16", "float32"])
def test_a_compressed_image_has_the_cards_of_an_image(tmp_path, capsys, tool, dtype):
    """``fitsverify`` allows them there, and they were errors here."""
    np = pytest.importorskip("numpy")
    cards = {"BUNIT": "Jy/beam", "DATAMIN": 0.0, "DATAMAX": 99.0}
    pixels = np.arange(100, dtype=dtype).reshape(10, 10)
    path = tmp_path / "small.fits.fz"
    if tool == "torchfits":
        whole = tmp_path / "small.fits"
        torchfits.write(whole, pixels, header=cards)
        assert main(["compress", str(whole), str(path)]) == 0
    else:
        fits = pytest.importorskip("astropy.io.fits")
        hdu = fits.CompImageHDU(pixels, compression_type="GZIP_1")
        hdu.header.update(cards)
        hdu.writeto(path)
    capsys.readouterr()
    assert main(["verify", "--strict", str(path)]) == 0, capsys.readouterr()


def test_a_table_has_no_cards_of_an_image(tmp_path, capsys):
    path = tmp_path / "small.fits"
    torchfits.table.write(path, {"x": [1, 2]}, header={"BUNIT": "Jy"})
    main(["verify", "--strict", str(path)])
    assert "BUNIT is not allowed in a table" in capsys.readouterr().out
