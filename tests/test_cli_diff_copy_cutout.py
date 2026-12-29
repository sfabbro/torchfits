"""CLI regression tests for ``torchfits diff`` / ``copy`` / ``cutout`` (R7-B).

Covers diff result correctness (float64 means, empty images, type mismatch),
the copy same-path refusal contract (the reference for compress/convert/
decompress), the ``copy-is-binary`` invariant, and ``cutout --box`` edge
validation.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import torch

import torchfits
import torchfits.table as tf_table


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "torchfits.cli", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_diff_float64_mean_is_computed_in_float64(tmp_path):
    """Files whose true means differ must not compare equal.

    [1e8, 1.0, -1e8, 0.0] and [1e8, 0.0, -1e8, 0.0] share min/max/shape and
    share a float32-rounded mean of 0.0, but their true (float64) means are
    0.25 and 0.0 — diff must detect the mean difference.
    """
    path_a = tmp_path / "prec_a.fits"
    path_b = tmp_path / "prec_b.fits"
    torchfits.write(
        str(path_a),
        torch.tensor([1e8, 1.0, -1e8, 0.0], dtype=torch.float64),
        overwrite=True,
    )
    torchfits.write(
        str(path_b),
        torch.tensor([1e8, 0.0, -1e8, 0.0], dtype=torch.float64),
        overwrite=True,
    )
    result = _run_cli("diff", str(path_a), str(path_b))
    assert result.returncode == 1, result.stdout + result.stderr
    assert "pixels differ" in result.stderr


def test_diff_empty_images_compare_clean(tmp_path):
    """Two identical empty-region images are equal: no crash, exit 0."""
    path = tmp_path / "empty.fits"
    torchfits.write(str(path), torch.zeros((0, 4)), overwrite=True)
    result = _run_cli("diff", str(path), str(path))
    assert result.returncode == 0, result.stdout + result.stderr


def test_diff_type_mismatch_reports_diff_without_crash(tmp_path):
    """An IMAGE-vs-TABLE HDU mismatch is a diff line, not an I/O error."""
    img = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    empty = torch.zeros((0, 0))
    path_a = tmp_path / "mix_a.fits"
    path_b = tmp_path / "mix_b.fits"
    torchfits.write(str(path_a), [empty, img], overwrite=True)
    tf_table.write(str(path_b), {"A": np.array([1.0, 2.0])}, overwrite=True)
    result = _run_cli("diff", str(path_a), str(path_b))
    assert result.returncode == 1, result.stdout + result.stderr
    assert "type" in result.stderr
    assert "Traceback" not in result.stderr
    assert "min():" not in result.stderr


def test_diff_missing_file_is_io_error(tmp_path):
    path = tmp_path / "img.fits"
    torchfits.write(str(path), torch.zeros((2, 2)), overwrite=True)
    result = _run_cli("diff", str(tmp_path / "nope.fits"), str(path))
    assert result.returncode == 3, result.stdout + result.stderr


def test_copy_same_path_refused_message_and_exit(tmp_path):
    """Same-path refusal contract (reference for compress/convert/decompress)."""
    path = tmp_path / "img.fits"
    torchfits.write(str(path), torch.zeros((2, 2)), overwrite=True)
    result = _run_cli("copy", str(path), str(path))
    assert result.returncode == 2
    assert result.stderr.strip() == f"refusing same-path rewrite in place: {path}"
    result = _run_cli("copy", str(path), "-o", str(path))
    assert result.returncode == 2
    assert result.stderr.strip() == f"refusing same-path rewrite in place: {path}"


def test_copy_is_byte_identical(tmp_path):
    """copy-is-binary: copy is shutil.copy2, not an HDU rewrite."""
    src = tmp_path / "img.fits"
    dst = tmp_path / "out.fits"
    torchfits.write(
        str(src), torch.arange(16, dtype=torch.float32).reshape(4, 4), overwrite=True
    )
    result = _run_cli("copy", str(src), str(dst))
    assert result.returncode == 0, result.stderr
    assert dst.read_bytes() == src.read_bytes()


def test_cutout_inverted_box_is_usage_error(tmp_path):
    src = tmp_path / "img.fits"
    out = tmp_path / "cut.fits"
    torchfits.write(
        str(src), torch.arange(16, dtype=torch.float32).reshape(4, 4), overwrite=True
    )
    result = _run_cli("cutout", str(src), "-o", str(out), "--box", "3,3,1,1")
    assert result.returncode == 2, result.stdout + result.stderr
    assert not out.exists()


def test_cutout_empty_box_is_usage_error(tmp_path):
    src = tmp_path / "img.fits"
    out = tmp_path / "cut.fits"
    torchfits.write(
        str(src), torch.arange(16, dtype=torch.float32).reshape(4, 4), overwrite=True
    )
    result = _run_cli("cutout", str(src), "-o", str(out), "--box", "2,2,2,2")
    assert result.returncode == 2, result.stdout + result.stderr
    assert not out.exists()


def test_cutout_negative_origin_is_usage_error(tmp_path):
    src = tmp_path / "img.fits"
    out = tmp_path / "cut.fits"
    torchfits.write(
        str(src), torch.arange(16, dtype=torch.float32).reshape(4, 4), overwrite=True
    )
    result = _run_cli("cutout", str(src), "-o", str(out), "--box=-2,-2,2,2")
    assert result.returncode == 2, result.stdout + result.stderr
    assert not out.exists()


def test_cutout_box_extends_past_image_clamps(tmp_path):
    """Boxes reaching past the image edge clamp to it (slice-style semantics)."""
    src = tmp_path / "img.fits"
    out = tmp_path / "cut.fits"
    data = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    torchfits.write(str(src), data, overwrite=True)
    result = _run_cli("cutout", str(src), "-o", str(out), "--box", "0,0,10,10")
    assert result.returncode == 0, result.stdout + result.stderr
    assert torch.equal(torchfits.read_tensor(str(out)), data)


def test_cutout_section_opens_the_section_once(tmp_path, monkeypatch):
    """CFITSIO extracts an image section on every open; the cutout read the
    header and the pixels through two opens, extracting it twice."""
    from torchfits.cli.main import main

    src = tmp_path / "img.fits"
    data = np.arange(30 * 40, dtype=np.int16).reshape(30, 40)
    torchfits.write(str(src), data, header={"CRPIX1": 10.0, "CRPIX2": 5.0})

    def no_header_read(*args, **kwargs):
        raise AssertionError("separate read_header of the section")

    monkeypatch.setattr(torchfits, "read_header", no_header_read)
    out = tmp_path / "cut.fits"
    assert main(["cutout", f"{src}[3:20,5:25]", str(out)]) == 0
    monkeypatch.undo()
    np.testing.assert_array_equal(
        torchfits.read_tensor(str(out), hdu=0).numpy(), data[4:25, 2:20]
    )
    header = torchfits.read_header(str(out), 0)
    assert header["CRPIX1"] == 8.0 and header["CRPIX2"] == 1.0


def _mef(path, *, sci, extra=None):
    hdus = [{"data": sci, "header": {"EXTNAME": "SCI"}}]
    if extra is not None:
        hdus.append({"data": extra, "header": {"EXTNAME": "WHT"}})
    torchfits.write(str(path), hdus, overwrite=True)


def test_diff_ignore_hdus_drops_hdus_by_extname(tmp_path):
    from torchfits.cli.main import main

    sci = np.arange(12, dtype=np.float32).reshape(3, 4)
    a, b, c = tmp_path / "a.fits", tmp_path / "b.fits", tmp_path / "c.fits"
    _mef(a, sci=sci, extra=np.zeros((2, 2), np.int16))
    _mef(b, sci=sci, extra=np.ones((2, 2), np.int16))
    # An extra HDU in one file only: ignoring it re-pairs the rest.
    _mef(c, sci=sci)
    assert main(["diff", str(a), str(b)]) == 1
    assert main(["diff", str(a), str(b), "--ignore-hdus", "wht"]) == 0
    assert main(["diff", str(a), str(b), "--ignore-hdus", "W*"]) == 0
    assert main(["diff", str(a), str(c), "--ignore-hdus", "WHT"]) == 0
    # The primary HDU is named PRIMARY; SCI still differs in b.
    _mef(b, sci=sci + 1, extra=np.zeros((2, 2), np.int16))
    assert main(["diff", str(a), str(b), "--ignore-hdus", "PRIMARY,WHT"]) == 1
    assert main(["diff", str(a), str(b), "--ignore-hdus", "SCI"]) == 0


def test_diff_ignore_fields_skips_table_columns(tmp_path, capsys):
    from torchfits.cli.main import main

    a, b = tmp_path / "a.fits", tmp_path / "b.fits"
    tf_table.write(str(a), {"ID": np.arange(4), "FLUX": np.ones(4)}, overwrite=True)
    tf_table.write(
        str(b), {"ID": np.arange(4), "FLUX": np.full(4, 2.0)}, overwrite=True
    )
    assert main(["diff", str(a), str(b)]) == 1
    assert "'FLUX'" in capsys.readouterr().err
    assert main(["diff", str(a), str(b), "--ignore-fields", "flux"]) == 0
    assert main(["diff", str(a), str(b), "--ignore-fields", "*"]) == 0
    assert main(["diff", str(a), str(b), "--ignore-fields", "ID"]) == 1


def _scaled_float_image(path) -> None:
    """float32 codes [[1, 2], [3, 4]] with BSCALE=2, BZERO=10: [[12, 14], [16, 18]]."""
    cards = [
        "SIMPLE  =                    T",
        "BITPIX  =                  -32",
        "NAXIS   =                    2",
        "NAXIS1  =                    2",
        "NAXIS2  =                    2",
        "BSCALE  =                  2.0",
        "BZERO   =                 10.0",
        "END",
    ]
    header = "".join(card.ljust(80) for card in cards).encode("ascii")
    header += b" " * (-len(header) % 2880)
    data = np.array([[1, 2], [3, 4]], dtype=">f4").tobytes()
    path.write_bytes(header + data + b"\0" * (-len(data) % 2880))


def test_cutout_of_a_scaled_float_image_keeps_the_physical_values(tmp_path):
    src = tmp_path / "scaled.fits"
    _scaled_float_image(src)
    assert torchfits.read(str(src)).tolist() == [[12, 14], [16, 18]]

    # The physical pixels were written under the source BSCALE/BZERO and read
    # back scaled twice: [[34, 38], [42, 46]], [[38]] and [[46]].
    cases = [
        (["--box", "0,0,2,2"], str(src), [[12, 14], [16, 18]]),
        (["--box", "1,0,2,1"], str(src), [[14]]),
        ([], f"{src}[2:2,2:2]", [[18]]),
    ]
    for i, (extra, source, want) in enumerate(cases):
        out = tmp_path / f"cut{i}.fits"
        result = _run_cli("cutout", source, "-o", str(out), *extra)
        assert result.returncode == 0, result.stderr
        assert torchfits.read(str(out)).tolist() == want


def test_diff_of_many_cards_names_only_those_that_differ(tmp_path, capsys):
    """From 200 cards on, a comment that comes often was taken for a difference."""
    from torchfits.cli.main import main

    one, other = str(tmp_path / "1.fits"), str(tmp_path / "2.fits")
    changed = (100, 101)
    for path, prefix in ((one, "K"), (other, "NK")):
        cards = []
        for i in range(220):
            cards.append((f"{prefix if i in changed else 'K'}{i}", i, ""))
            cards.append(("COMMENT", "-----", ""))
        torchfits.write(path, torch.zeros(2, 2), header=torchfits.Header(cards))
    assert main(["diff", one, one]) == 0
    capsys.readouterr()
    assert main(["diff", one, other]) == 1
    said = [line for line in capsys.readouterr().err.splitlines() if "card" in line]
    assert "COMMENT" not in "".join(said)
    names = [name for i in changed for name in (f"'K{i}'", f"'NK{i}'")]
    assert all(any(name in line for line in said) for name in names)
    assert len(said) <= 4


def test_diff_of_headers_with_very_many_cards_ends(tmp_path, capsys):
    """Only the part between the first and the last difference is compared at length."""
    from torchfits.cli.main import main

    one, other = str(tmp_path / "1.fits"), str(tmp_path / "2.fits")
    for path, step in ((one, 7), (other, 5)):
        history = [
            ("HISTORY", f"line {i}" if i % step else "---", "") for i in range(3000)
        ]
        torchfits.write(path, torch.zeros(2, 2), header=torchfits.Header(history))
    assert main(["diff", one, other]) == 1
    assert "HISTORY" in capsys.readouterr().err


def test_diff_pairs_as_many_cards_as_can_be(tmp_path):
    """Against a plain method that takes long, on small headers."""
    import random

    from torchfits.cli.cmds_diff import _common

    def longest(one, other):
        row = [0] * (len(other) + 1)
        for name in one:
            above, row = row, [0]
            for at, of in enumerate(other):
                same = above[at] + 1 if name == of else 0
                row.append(max(same, above[at + 1], row[at]))
        return row[-1]

    chance = random.Random(2)
    for _ in range(1000):
        names = chance.choice(("ab", "abcd", "abcdefghijklmnopqrst"))
        one, other = (
            [chance.choice(names) for _ in range(chance.randrange(14))]
            for _ in range(2)
        )
        pairs = _common(one, other)
        assert len(pairs) == longest(one, other)
        assert all(one[a] == other[b] for a, b in pairs)
        assert all(a < c and b < d for (a, b), (c, d) in zip(pairs, pairs[1:]))


def test_diff_with_other_keywords_between_equal_lines(tmp_path, capsys):
    """The time grew with the third power of their number: 19 s for these."""
    import time

    from torchfits.cli.main import main

    one, other = str(tmp_path / "1.fits"), str(tmp_path / "2.fits")
    for path, prefix in ((one, "A"), (other, "B")):
        cards = []
        for i in range(900):
            cards += [(f"{prefix}{i}", i, ""), ("COMMENT", "-----", "")]
        torchfits.write(path, torch.zeros(2, 2), header=torchfits.Header(cards))
    begin = time.perf_counter()
    assert main(["diff", one, other]) == 1
    assert time.perf_counter() - begin < 10
    said = [line for line in capsys.readouterr().err.splitlines() if "card" in line]
    assert len(said) == 1800 and "COMMENT" not in "".join(said)


def test_diff_of_more_equal_lines_than_anybody_can_compare():
    from torchfits.cli.cmds_diff import _common

    line = ("COMMENT", "-----")
    one = ["A", *[line] * 5000, "X"]
    other = ["B", *[line] * 4000, "Y", *[line] * 500]
    pairs = _common(one, other)
    assert len(pairs) == 4500
    assert all(one[a] == other[b] for a, b in pairs)
