"""CLI regression tests for audit findings (diff, stats, cutout, setkey, arith,
compress/decompress, convert).

Each test drives ``torchfits.cli.main.main`` in-process and checks exit codes
and written files.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess

import numpy as np
import pytest
import torch
from torchfits import _native

import torchfits
import torchfits.table as tf_table
from torchfits.cli.main import main


# --- diff: exit 0 means identical data, not identical summaries -------------


def test_diff_detects_int_difference_below_float32_precision(tmp_path, capsys):
    a = tmp_path / "a.fits"
    b = tmp_path / "b.fits"
    torchfits.write(str(a), torch.tensor([[16777217, 16777216]], dtype=torch.int32))
    torchfits.write(str(b), torch.tensor([[16777216, 16777216]], dtype=torch.int32))
    assert main(["diff", str(a), str(b)]) == 1
    assert "1 of 2 pixels differ" in capsys.readouterr().err


def test_diff_detects_permuted_pixels(tmp_path, capsys):
    a = tmp_path / "a.fits"
    b = tmp_path / "b.fits"
    torchfits.write(str(a), torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    torchfits.write(str(b), torch.tensor([[4.0, 3.0], [2.0, 1.0]]))
    assert main(["diff", str(a), str(b)]) == 1
    assert "4 of 4 pixels differ" in capsys.readouterr().err


def test_diff_identical_nan_images_are_equal(tmp_path):
    a = tmp_path / "a.fits"
    b = tmp_path / "b.fits"
    data = torch.tensor([[1.0, float("nan")], [3.0, 4.0]])
    torchfits.write(str(a), data)
    torchfits.write(str(b), data.clone())
    assert main(["diff", str(a), str(b)]) == 0


def _write_cat(path, ra):
    tf_table.write(
        str(path),
        {
            "RA": np.array(ra),
            "NAME": np.array(["a", "bb", "ccc"]),
            "ID": np.array([1, 2, 3], np.int64),
        },
        overwrite=True,
    )


def test_diff_compares_table_data(tmp_path, capsys):
    a = tmp_path / "a.fits"
    b = tmp_path / "b.fits"
    _write_cat(a, [1.0, 2.0, float("nan")])
    _write_cat(b, [1.0, 2.0, 5.0])
    assert main(["diff", str(a), str(b)]) == 1
    assert "column 'RA': 1 of 3 rows differ" in capsys.readouterr().err


def test_diff_identical_tables_with_nan_are_equal(tmp_path):
    a = tmp_path / "a.fits"
    b = tmp_path / "b.fits"
    _write_cat(a, [1.0, 2.0, float("nan")])
    _write_cat(b, [1.0, 2.0, float("nan")])
    assert main(["diff", str(a), str(b)]) == 0


# --- stats: float64, finite pixels only, midpoint median --------------------


def _stats_json(capsys, path):
    import json

    capsys.readouterr()
    assert main(["stats", str(path), "-e", "0", "-f", "json"]) == 0
    (record,) = json.loads(capsys.readouterr().out)
    return record


def test_stats_excludes_nan_and_counts_it(tmp_path, capsys):
    path = tmp_path / "nan.fits"
    torchfits.write(str(path), torch.tensor([[1.0, float("nan")], [3.0, 4.0]]))
    record = _stats_json(capsys, path)
    assert record["nbad"] == 1
    assert record["min"] == 1.0
    assert record["max"] == 4.0
    assert record["mean"] == np.mean([1.0, 3.0, 4.0])
    assert record["median"] == 3.0


def test_stats_median_is_midpoint_and_float64(tmp_path, capsys):
    path = tmp_path / "big.fits"
    data = torch.tensor([[16777217, 16777216, 1, 2]], dtype=torch.int32)
    torchfits.write(str(path), data)
    record = _stats_json(capsys, path)
    assert record["nbad"] == 0
    assert record["max"] == 16777217
    assert record["median"] == np.median(data.numpy().astype(np.float64))
    assert record["mean"] == np.mean(data.numpy().astype(np.float64))


def test_stats_int64_extrema_are_exact(tmp_path, capsys):
    path = tmp_path / "i64.fits"
    torchfits.write(str(path), torch.tensor([[2**53 + 1, 2**53]], dtype=torch.int64))
    record = _stats_json(capsys, path)
    assert record["max"] == 2**53 + 1
    assert record["min"] == 2**53


# --- cutout ------------------------------------------------------------------


def _compressed_wide_image(tmp_path):
    """20 rows x 30 columns, tile-compressed into HDU 1 (tile table is 8x20)."""
    src = tmp_path / "wide.fits"
    data = torch.arange(20 * 30, dtype=torch.float32).reshape(20, 30)
    torchfits.write(str(src), data, header={"CRPIX1": 10.0, "CRPIX2": 20.0})
    packed = tmp_path / "wide_c.fits"
    assert main(["compress", str(src), str(packed)]) == 0
    return packed, data


def test_cutout_box_uses_compressed_image_geometry(tmp_path):
    packed, data = _compressed_wide_image(tmp_path)
    out = tmp_path / "stamp.fits"
    # x in [20, 25) is inside the 30-pixel-wide image but beyond the tile
    # table's NAXIS1 (8 bytes): it must not be refused.
    argv = ["cutout", str(packed), "-e", "1", "--box", "20,0,25,5", "-o", str(out)]
    assert main(argv) == 0
    assert torch.equal(torchfits.read_tensor(str(out), hdu=0), data[0:5, 20:25])
    # y in [25, 30) lies beyond the 20 image rows: no pixels, usage error.
    out2 = tmp_path / "miss.fits"
    argv = ["cutout", str(packed), "-e", "1", "--box", "0,25,5,30", "-o", str(out2)]
    assert main(argv) == 2
    assert not out2.exists()


def test_info_compressed_shape_is_row_major_like_uncompressed(tmp_path, capsys):
    packed, data = _compressed_wide_image(tmp_path)
    capsys.readouterr()
    assert main(["info", str(tmp_path / "wide.fits"), str(packed), "-f", "json"]) == 0
    records = json.loads(capsys.readouterr().out)
    shapes = [r["shape"] for r in records if r.get("type") == "IMAGE"]
    assert shapes == [str(tuple(data.shape))] * 2


def test_setkey_delete_and_rename_hierarch_keys(tmp_path):
    path = tmp_path / "h.fits"
    torchfits.write(str(path), torch.zeros(2, 2))
    assert main(["setkey", str(path), "-k", "ESO DET DIT", "--value", "1.5"]) == 0
    assert main(["setkey", str(path), "-k", "VERYLONGKEYWORD", "--value", "3"]) == 0
    # Updating an existing HIERARCH key must not add a second card.
    assert main(["setkey", str(path), "-k", "ESO DET DIT", "--value", "2.5"]) == 0
    keys = [c.key for c in torchfits.read_header(str(path), 0).cards]
    assert keys.count("ESO DET DIT") == 1
    assert main(["setkey", str(path), "--delete", "ESO DET DIT"]) == 0
    assert main(["setkey", str(path), "--rename", "VERYLONGKEYWORD=OTHERLONGKEY"]) == 0
    header = torchfits.read_header(str(path), 0)
    assert "ESO DET DIT" not in header
    assert "VERYLONGKEYWORD" not in header
    assert header["OTHERLONGKEY"] == 3


def test_setkey_refuses_structural_keywords(tmp_path):
    path = tmp_path / "img.fits"
    torchfits.write(str(path), torch.zeros(2, 2))
    before = path.read_bytes()
    for argv in (
        ["-k", "NAXIS1", "--value", "7"],
        ["-k", "bitpix", "--value", "16"],
        ["--delete", "NAXIS2"],
        ["--rename", "EXTEND=EXTENDED"],
        ["--rename", "OBJECT=NAXIS3"],
    ):
        assert main(["setkey", str(path), *argv]) == 2, argv
    assert path.read_bytes() == before
    cat = tmp_path / "cat.fits"
    tf_table.write(str(cat), {"A": np.array([1.0, 2.0])}, overwrite=True)
    assert main(["setkey", str(cat), "-e", "1", "-k", "TFORM1", "--value", "J"]) == 2


def test_setkey_refuses_compression_keywords_on_compressed_hdu(tmp_path):
    packed, _ = _compressed_wide_image(tmp_path)
    before = packed.read_bytes()
    argv = ["setkey", str(packed), "-e", "1", "-k", "ZCMPTYPE", "--value", "RICE_1"]
    assert main(argv) == 2
    assert packed.read_bytes() == before
    # Ordinary keys (even Z-prefixed ones) stay editable.
    assert main(["setkey", str(packed), "-e", "1", "-k", "ZPOINT", "--value", "1"]) == 0


def test_setkey_refreshes_existing_checksums(tmp_path):
    path = tmp_path / "ck.fits"
    torchfits.write(str(path), [torch.zeros(2, 2), torch.ones(3, 3)], checksum=True)
    plain = tmp_path / "plain.fits"
    torchfits.write(str(plain), torch.zeros(2, 2))
    assert (
        main(["setkey", str(path), "-e", "all", "-k", "OBJECT", "--value", "M31"]) == 0
    )
    assert main(["setkey", str(path), "-e", "1", "--rename", "OBJECT=TARGET"]) == 0
    assert main(["verify", str(path)]) == 0
    for hdu in (0, 1):
        status = torchfits.verify_checksums(str(path), hdu=hdu)
        assert status["status"] == "ok", status
    # A file without checksums does not grow them.
    assert main(["setkey", str(plain), "-k", "OBJECT", "--value", "M31"]) == 0
    assert "CHECKSUM" not in torchfits.read_header(str(plain), 0)


def test_setkey_failed_edit_leaves_no_copy(tmp_path):
    src = tmp_path / "img.fits"
    torchfits.write(str(src), torch.zeros(2, 2))
    out = tmp_path / "out.fits"
    assert main(["setkey", str(src), "-o", str(out), "--delete", "MISSING"]) == 2
    assert not out.exists()
    out_dir = tmp_path / "edited"
    argv = ["setkey", str(src), "--out-dir", str(out_dir), "--delete", "MISSING"]
    assert main(argv) == 2
    assert not (out_dir / "img.fits").exists()
    # A successful edit still writes the copy and leaves the input alone.
    assert (
        main(["setkey", str(src), "-o", str(out), "-k", "OBJECT", "--value", "x"]) == 0
    )
    assert torchfits.read_header(str(out), 0)["OBJECT"] == "x"
    assert "OBJECT" not in torchfits.read_header(str(src), 0)


def test_cutout_box_shifts_crpix_like_a_section(tmp_path):
    src = tmp_path / "wcs.fits"
    data = torch.arange(20 * 30, dtype=torch.float32).reshape(20, 30)
    hdr = {"CRPIX1": 10.0, "CRPIX2": 20.0, "CRPIX1A": 5.0, "CRPIX3": 1.0}
    torchfits.write(str(src), data, header=hdr)
    boxed = tmp_path / "box.fits"
    sectioned = tmp_path / "section.fits"
    # 0-based half-open box (2,4)-(10,12) == 1-based inclusive [3:10,5:12].
    assert main(["cutout", str(src), "--box", "2,4,10,12", "-o", str(boxed)]) == 0
    assert main(["cutout", f"{src}[3:10,5:12]", "-o", str(sectioned)]) == 0
    box_hdr = torchfits.read_header(str(boxed), 0)
    sec_hdr = torchfits.read_header(str(sectioned), 0)
    assert box_hdr["CRPIX1"] == 8.0
    assert box_hdr["CRPIX2"] == 16.0
    assert box_hdr["CRPIX1A"] == 3.0
    for key in ("CRPIX1", "CRPIX2", "CRPIX1A"):
        assert box_hdr[key] == sec_hdr[key], key
    assert torch.equal(
        torchfits.read_tensor(str(boxed), hdu=0),
        torchfits.read_tensor(str(sectioned), hdu=0),
    )


def test_convert_bad_columns_or_where_is_usage_error(tmp_path):
    cat = tmp_path / "cat.fits"
    _write_cat(cat, [1.0, 2.0, 3.0])
    out = tmp_path / "out.csv"
    for argv in (["-c", "NOPE"], ["-w", "NOPE > 1"], ["-w", "RA >"]):
        assert main(["convert", str(cat), str(out), "-e", "1", *argv]) == 2, argv
        assert not out.exists()
    # An HDU index the file does not have is a usage error, as in every
    # other subcommand (it was exit 3 here and in cutout/transform).
    assert main(["convert", str(cat), str(out), "-e", "7", "-w", "RA > 1"]) == 2
    assert main(["convert", str(cat), str(out), "-e", "1", "-w", "RA > 1"]) == 0


def test_setkey_value_coercion_accepts_only_plain_numeric_literals(tmp_path):
    path = tmp_path / "img.fits"
    torchfits.write(str(path), torch.zeros(2, 2))
    for key, raw, expected in (
        ("SEP", "1_000", "1_000"),
        ("OBSID", "007", "007"),
        ("COUNT", "-12", -12),
        ("EXPTIME", "1.5e3", 1500.0),
    ):
        assert main(["setkey", str(path), "-k", key, "--value", raw]) == 0
        value = torchfits.read_header(str(path), 0)[key]
        assert value == expected and type(value) is type(expected), (key, value)
    before = path.read_bytes()
    assert main(["setkey", str(path), "-k", "HUGE", "--value", "1e400"]) == 2
    assert path.read_bytes() == before


# --- compress / decompress round trip -----------------------------------------


def _layout(path):
    with torchfits.open(str(path)) as hdul:
        return [
            (hdul[i].header.get("NAXIS"), hdul[i].header.get("XTENSION"))
            for i in range(len(hdul))
        ]


def test_decompress_restores_primary_image_layout(tmp_path):
    src = tmp_path / "prim.fits"
    image = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    second = torch.ones(2, 2, dtype=torch.int16)
    torchfits.write(str(src), [image, second], header={"OBJECT": "M31"})
    packed = tmp_path / "prim.fits.fz"
    restored = tmp_path / "restored.fits"
    assert main(["compress", str(src), str(packed)]) == 0
    assert (
        torchfits.read_header(str(packed), 1, decompress=False).get("ZSIMPLE") is True
    )
    assert main(["decompress", str(packed), str(restored)]) == 0
    assert _layout(restored) == _layout(src)
    assert torch.equal(torchfits.read_tensor(str(restored), hdu=0), image)
    assert torch.equal(torchfits.read_tensor(str(restored), hdu=1), second)
    header = torchfits.read_header(str(restored), 0)
    assert header.get("OBJECT") == "M31"
    assert "ZSIMPLE" not in header


def test_decompress_drops_fpack_default_extname(tmp_path):
    """fpack names an unnamed image EXTNAME = 'COMPRESSED_IMAGE'; funpack
    drops that card on expansion, and so does ``decompress`` (a real
    EXTNAME is kept)."""
    src = tmp_path / "img.fits"
    image = torch.arange(12, dtype=torch.int16).reshape(3, 4)
    torchfits.write(str(src), [image, image + 1], header={"OBJECT": "M31"})
    torchfits.io._write_header_cards_if_supported(str(src), 1, {"EXTNAME": "SCI"})
    packed = tmp_path / "img.fits.fz"
    assert main(["compress", str(src), str(packed), "--algorithm", "RICE_1"]) == 0
    torchfits.io._write_header_cards_if_supported(
        str(packed), 1, {"EXTNAME": "COMPRESSED_IMAGE"}
    )
    restored = tmp_path / "restored.fits"
    assert main(["decompress", str(packed), str(restored)]) == 0
    assert "EXTNAME" not in torchfits.read_header(str(restored), 0)
    assert torchfits.read_header(str(restored), 1)["EXTNAME"] == "SCI"
    assert torch.equal(torchfits.read_tensor(str(restored), hdu=0), image)


def test_compressed_primary_image_expands_with_funpack(tmp_path):
    # funpack rebuilds the primary header in card order: ZSIMPLE must come
    # before ZBITPIX, where CFITSIO writes it, or the restored header starts
    # with BITPIX and funpack refuses the file.
    src = tmp_path / "prim.fits"
    image = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    torchfits.write(str(src), image, header={"OBJECT": "M31"})
    packed = tmp_path / "prim.fits.fz"
    assert main(["compress", str(src), str(packed)]) == 0
    keys = [
        card[0]
        for card in torchfits.read_header(str(packed), 1, decompress=False).cards
    ]
    assert keys.index("ZSIMPLE") + 1 == keys.index("ZBITPIX")
    funpack = shutil.which("funpack") or next(
        (
            p
            for p in ("/home/user/torchfits-harness/.pixi/envs/default/bin/funpack",)
            if os.access(p, os.X_OK)
        ),
        None,
    )
    if funpack is None:
        pytest.skip("funpack not available")
    out = tmp_path / "unpacked.fits"
    subprocess.run([funpack, "-O", str(out), str(packed)], check=True)
    assert torch.equal(torchfits.read_tensor(str(out), hdu=0), image)
    assert torchfits.read_header(str(out), 0).get("OBJECT") == "M31"


def test_decompress_restamps_checksums_the_original_had(tmp_path):
    """An HDU compressed with checksums (kept as ZHECKSUM/ZDATASUM) expands
    with fresh CHECKSUM/DATASUM, as funpack writes them; one without stays
    without."""
    image = torch.arange(12, dtype=torch.int16).reshape(3, 4)
    for checksum in (True, False):
        src = tmp_path / f"img{checksum}.fits"
        torchfits.write(str(src), image, checksum=checksum)
        packed = tmp_path / f"img{checksum}.fits.fz"
        restored = tmp_path / f"out{checksum}.fits"
        assert main(["compress", str(src), str(packed)]) == 0
        assert main(["decompress", str(packed), str(restored)]) == 0
        header = torchfits.read_header(str(restored), 0)
        assert ("CHECKSUM" in header) is checksum
        assert "ZHECKSUM" not in header and "ZDATASUM" not in header
        if checksum:
            assert torchfits.verify_checksums(str(restored), hdu=0)["status"] == "ok"


def test_compress_keeps_checksums_like_fpack(tmp_path):
    """fpack keeps an HDU's checksums: the compressed HDU gets fresh
    CHECKSUM/DATASUM and the original values as ZHECKSUM/ZDATASUM; copied
    HDUs keep theirs. ``compress`` used to drop them all."""
    path = tmp_path / "mef.fits"
    image = torch.arange(12, dtype=torch.int16).reshape(3, 4)
    torchfits.write(str(path), [image, image.float()])
    torchfits.write_checksums(str(path), hdu=0)
    with torchfits.table.writer(str(path), append=True, checksum=True) as w:
        w.write({"ID": np.arange(5, dtype=np.int32)})
    original = torchfits.read_header(str(path), 0)
    for flags in ([], ["--table"]):
        packed = tmp_path / f"mef{len(flags)}.fits.fz"
        assert main(["compress", *flags, str(path), str(packed)]) == 0
        with torchfits.open(str(packed)) as hdul:
            count = len(hdul)
        sums = {
            i: torchfits.verify_checksums(str(packed), hdu=i)["status"]
            for i in range(count)
        }
        # 0: new empty primary, 1: the moved primary image, 2: image without
        # checksums, 3: the table.
        assert sums == {0: "ok", 1: "ok", 2: "no_checksums", 3: "ok"}, sums
        moved = torchfits.read_header(str(packed), 1, decompress=False)
        assert moved["ZHECKSUM"] == original["CHECKSUM"]
        assert str(moved["ZDATASUM"]) == str(original["DATASUM"])
        restored = tmp_path / f"back{len(flags)}.fits"
        assert main(["decompress", str(packed), str(restored)]) == 0
        statuses = [
            torchfits.verify_checksums(str(restored), hdu=i)["status"] for i in range(3)
        ]
        assert statuses == ["ok", "no_checksums", "ok"]


def test_table_rows_requires_table_mode(tmp_path, capsys):
    src = tmp_path / "img.fits"
    torchfits.write(str(src), torch.zeros(4, 4))
    out = tmp_path / "img.fits.fz"
    assert main(["compress", str(src), str(out), "--table-rows", "10"]) == 2
    assert "--table-rows" in capsys.readouterr().err
    assert not out.exists()


def test_decompress_keeps_empty_primary_of_mef(tmp_path):
    # Hand-built: a data-less primary followed by two float32 image extensions.
    def block(cards, data=b""):
        head = "".join(f"{c:<80}" for c in [*cards, "END"]).encode("ascii")
        head += b" " * (-len(head) % 2880)
        return head + data + b"\0" * (-len(data) % 2880)

    def card(key, value):
        return f"{key:<8}= {value:>20}"

    def image_ext(array):
        rows, cols = array.shape
        cards = ["XTENSION= 'IMAGE   '", card("BITPIX", -32), card("NAXIS", 2)]
        cards += [card("NAXIS1", cols), card("NAXIS2", rows)]
        cards += [card("PCOUNT", 0), card("GCOUNT", 1)]
        return block(cards, array.astype(">f4").tobytes())

    src = tmp_path / "mef.fits"
    primary = [card("SIMPLE", "T"), card("BITPIX", 8), card("NAXIS", 0)]
    primary.append(card("EXTEND", "T"))
    src.write_bytes(
        block(primary) + image_ext(np.ones((2, 2))) + image_ext(np.zeros((3, 3)))
    )
    packed = tmp_path / "mef.fits.fz"
    restored = tmp_path / "restored.fits"
    assert main(["compress", str(src), str(packed)]) == 0
    assert "ZSIMPLE" not in torchfits.read_header(str(packed), 1, decompress=False)
    assert main(["decompress", str(packed), str(restored)]) == 0
    assert len(_layout(restored)) == 3
    assert torch.equal(torchfits.read_tensor(str(restored), hdu=2), torch.zeros(3, 3))


def test_cutout_section_with_extension_flag_is_usage_error(tmp_path):
    src = tmp_path / "mef.fits"
    torchfits.write(str(src), [torch.ones(4, 4), torch.zeros(4, 4)])
    out = tmp_path / "o.fits"
    assert main(["cutout", f"{src}[1:2,1:2]", "-e", "1", "-o", str(out)]) == 2
    assert not out.exists()
    # The supported spelling puts the extension in the path.
    assert main(["cutout", f"{src}[1][1:2,1:2]", "-o", str(out)]) == 0
    assert torch.equal(torchfits.read_tensor(str(out), hdu=0), torch.zeros(2, 2))


# --- arith ---------------------------------------------------------------------


def test_arith_mixed_dtype_hdus_keep_their_dtypes(tmp_path):
    src = tmp_path / "mixed.fits"
    torchfits.write(
        str(src),
        [
            torch.tensor([[1, 2], [3, 4]], dtype=torch.int16),
            torch.tensor([[1.5, 2.5], [3.5, 4.5]], dtype=torch.float32),
        ],
    )
    out = tmp_path / "out.fits"
    assert main(["arith", str(src), "--op", "add", "--value", "1", "-o", str(out)]) == 0
    first = torchfits.read_tensor(str(out), hdu=0)
    second = torchfits.read_tensor(str(out), hdu=1)
    assert first.dtype == torch.int16
    assert torch.equal(first, torch.tensor([[2, 3], [4, 5]], dtype=torch.int16))
    assert second.dtype == torch.float32


def test_arith_output_dtype_ignores_float64_operand_b(tmp_path):
    a = tmp_path / "a.fits"
    b = tmp_path / "b.fits"
    torchfits.write(str(a), torch.ones(2, 2, dtype=torch.float32))
    torchfits.write(str(b), torch.full((2, 2), 0.5, dtype=torch.float64))
    for dtype in ("float32", "auto"):
        out = tmp_path / f"out_{dtype}.fits"
        argv = [
            "arith",
            str(a),
            str(b),
            "--op",
            "add",
            "--dtype",
            dtype,
            "-o",
            str(out),
        ]
        assert main(argv) == 0
        result = torchfits.read_tensor(str(out), hdu=0)
        assert result.dtype == torch.float32, dtype
        assert torch.equal(result, torch.full((2, 2), 1.5))


def test_arith_huge_integral_scalar_saturates(tmp_path):
    import warnings

    src = tmp_path / "i16.fits"
    torchfits.write(str(src), torch.tensor([[1, -2]], dtype=torch.int16))
    out = tmp_path / "out.fits"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert (
            main(["arith", str(src), "--op", "add", "--value", "1e20", "-o", str(out)])
            == 0
        )
    result = torchfits.read_tensor(str(out), hdu=0)
    assert result.dtype == torch.int16
    assert torch.equal(result, torch.tensor([[32767, 32767]], dtype=torch.int16))


def test_stats_memory_is_bounded_by_the_image_not_float64_copies():
    """stats on a big uint8 image peaked at ~9x the image (float64 copy, mask,
    float64 median copy): `torchfits stats` on a 4.5 GB int16 image asked for
    17.8 GB. Chunked float64 sums + one native-dtype median copy keep it ~2x."""
    import tracemalloc

    from torchfits.cli.cmds_stats import _pixel_stats

    rng = np.random.default_rng(0)
    image = torch.from_numpy(rng.integers(0, 255, size=(4096, 4096), dtype=np.uint8))
    tracemalloc.start()
    try:
        record = _pixel_stats(image)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 3 * image.numel()
    ref = image.numpy().astype(np.float64)
    assert record["min"] == int(ref.min()) and record["max"] == int(ref.max())
    assert record["mean"] == pytest.approx(ref.mean(), rel=1e-12)
    assert record["std"] == pytest.approx(ref.std(), rel=1e-12)
    assert record["median"] == np.median(ref)


def test_stats_match_numpy_with_nonfinite_pixels():
    from torchfits.cli import cmds_stats

    data = np.random.default_rng(1).normal(size=(33, 9)).astype(np.float32)
    data[0, 0] = np.nan
    data[5, 3] = np.inf
    record = cmds_stats._pixel_stats(torch.from_numpy(data))
    finite = data[np.isfinite(data)].astype(np.float64)
    assert record["nbad"] == 2
    assert record["min"] == finite.min() and record["max"] == finite.max()
    assert record["mean"] == pytest.approx(finite.mean(), rel=1e-12)
    assert record["std"] == pytest.approx(finite.std(), rel=1e-12)
    assert record["median"] == np.median(finite)


def test_header_text_quotes_strings_and_keeps_hierarch(tmp_path, capsys):
    cards = [
        "OBJECT  = '123     '",
        "EXTNAME = 'T       '",
        "OBSERVER= 'O''Brien'",
        "NOTE    = 'nan     '",
        "HIERARCH ESO DET DIT = 2.5",
    ]
    path = tmp_path / "quoted.fits"
    torchfits.write(
        str(path), torch.zeros(2, 2), header={f"F{i}": 0 for i in range(len(cards))}
    )
    raw = bytearray(path.read_bytes())
    at = raw.index(b"F0      =")
    blob = b"".join(card.ljust(80).encode("ascii") for card in cards)
    raw[at : at + len(blob)] = blob
    path.write_bytes(bytes(raw))
    assert main(["header", str(path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    for expected in (
        "OBJECT  = '123'",
        "EXTNAME = 'T'",
        "OBSERVER= 'O''Brien'",
        "NOTE    = 'nan'",
        "HIERARCH ESO DET DIT = 2.5",
    ):
        assert expected in lines, lines


@pytest.mark.parametrize("command", ["info", "header", "table"])
def test_the_headers_of_the_next_files_are_read_ahead(
    tmp_path, monkeypatch, capsys, command
):
    """A slow disk brings many of them in the time of one. The output has the order of
    the files, and an error names the file that is wrong."""
    path = tmp_path / "0.fits"
    torchfits.table.write(str(path), {"A": np.arange(3)})
    paths = [str(path)]
    for i in range(1, 70):
        paths.append(str(tmp_path / f"{i}.fits"))
        shutil.copyfile(path, paths[-1])
    calls = []
    ahead = _native.look_ahead
    monkeypatch.setattr(
        _native, "look_ahead", lambda names: calls.append(names) or ahead(names)
    )
    assert main([command, *paths, "-e", "1", "-f", "json"]) == 0
    assert calls == [paths[:64], paths[64:]]
    files = [record["file"] for record in json.loads(capsys.readouterr().out)]
    assert sorted(set(files), key=files.index) == paths

    calls.clear()
    assert main([command, paths[0], "-e", "1"]) == 0
    assert not calls
    os.unlink(paths[40])
    assert main([command, *paths, "-e", "1", "-f", "json"]) == 3
    assert "40.fits" in capsys.readouterr().err
