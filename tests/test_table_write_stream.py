"""Incremental FITS table writes: ``table.write`` of batch streams and ``table.writer``.

``table.write`` used to need complete columnar input; a RecordBatchReader or a
generator of batches failed with "data must be a non-empty dictionary or
table/dataframe object". Streams are now written batch by batch into a temp
file that is published atomically on success.
"""

from __future__ import annotations

import gzip
import os
import tracemalloc

import numpy as np
import pyarrow as pa
import pytest
import torch

import torchfits
from torchfits import table


def _batches(n_batches: int, rows: int, *, start: int = 0):
    for k in range(start, start + n_batches):
        base = k * rows
        yield {
            "ID": np.arange(base, base + rows, dtype=np.int64),
            "FLUX": np.full((rows, 3), k, dtype=np.float32),
            "U16": (np.arange(rows) % 60000).astype(np.uint16),
            "I8": (np.arange(rows) % 200 - 100).astype(np.int8),
            "NAME": np.array([f"s{k}_{j % 10}" for j in range(rows)], dtype="S8"),
            "OK": np.arange(rows) % 3 == 0,
        }


def _concat(batches):
    batches = list(batches)
    return {name: np.concatenate([b[name] for b in batches]) for name in batches[0]}


def test_generator_of_dicts_matches_one_shot_write(tmp_path) -> None:
    streamed = str(tmp_path / "streamed.fits")
    oneshot = str(tmp_path / "oneshot.fits")
    table.write(streamed, _batches(4, 250), extname="CAT", header={"ORIGIN": "x"})
    table.write(
        oneshot, _concat(_batches(4, 250)), extname="CAT", header={"ORIGIN": "x"}
    )

    assert table.read(streamed).equals(table.read(oneshot))
    h_stream = torchfits.read_header(streamed, 1)
    h_once = torchfits.read_header(oneshot, 1)
    assert h_stream["NAXIS2"] == 1000
    for key in (
        "NAXIS1",
        "TFORM1",
        "TFORM2",
        "TFORM3",
        "TZERO3",
        "TFORM4",
        "TZERO4",
        "TFORM5",
        "TFORM6",
        "EXTNAME",
        "ORIGIN",
    ):
        assert h_stream[key] == h_once[key], key


def test_record_batch_reader_round_trip(tmp_path) -> None:
    src = str(tmp_path / "src.fits")
    dst = str(tmp_path / "dst.fits")
    table.write(src, _concat(_batches(3, 400)))
    reader = table.reader(src, batch_size=170)
    table.write(dst, reader)
    assert table.read(dst).equals(table.read(src))
    # Vector columns come back as fixed-width vectors, not variable-length.
    assert (
        torchfits.read_header(dst, 1)["TFORM2"]
        == torchfits.read_header(src, 1)["TFORM2"]
    )


def test_list_of_record_batches_and_tables(tmp_path) -> None:
    path = str(tmp_path / "t.fits")
    t = pa.table({"A": pa.array([1, 2, 3], pa.int32()), "B": [1.5, None, 2.5]})
    batches = [t.to_batches()[0], t, t.slice(1)]
    table.write(path, batches)
    out = table.read(path)
    assert out["A"].to_pylist() == [1, 2, 3, 1, 2, 3, 2, 3]
    got = out["B"].to_numpy(zero_copy_only=False)
    assert np.isnan(got[[1, 4, 6]]).all()


def test_writer_context_manager_and_num_rows(tmp_path) -> None:
    path = str(tmp_path / "w.fits")
    with table.writer(path, checksum=True) as w:
        for batch in _batches(3, 100):
            w.write(batch)
        assert w.num_rows == 300
        assert not os.path.exists(path)  # published only on close
    assert w.closed
    assert torchfits.read_nrows(path, 1) == 300
    report = torchfits.verify_checksums(path)
    assert report["ok"], report


def test_many_batches_bounded_memory(tmp_path) -> None:
    path = str(tmp_path / "big.fits")
    rows = 4096
    n_batches = 200  # 200 * 4096 * 40 B ~= 33 MB of table data

    def gen():
        for k in range(n_batches):
            yield {
                "ID": np.arange(k * rows, (k + 1) * rows, dtype=np.int64),
                "V": np.full((rows, 4), k, dtype=np.float64),
            }

    tracemalloc.start()
    try:
        table.write(path, gen())
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    total = n_batches * rows * 40
    assert peak < total / 8, f"peak {peak} B for {total} B of data"

    assert torchfits.read_nrows(path, 1) == n_batches * rows
    ids = table.read(path, columns=["ID"], row_slice=(rows * 150, rows * 150 + 3))
    assert ids["ID"].to_pylist() == [rows * 150 + i for i in range(3)]
    tail = table.read(
        path, columns=["V"], row_slice=(n_batches * rows - 1, n_batches * rows)
    )
    assert tail["V"].to_pylist() == [[n_batches - 1.0] * 4]


def test_string_overflow_is_refused_and_destination_kept(tmp_path) -> None:
    path = str(tmp_path / "s.fits")
    with open(path, "wb") as fh:
        fh.write(b"precious")
    batches = [{"S": ["ab", "c"]}, {"S": ["toolong"]}]
    with pytest.raises(
        ValueError, match=r"does not fit.*schema=\{'S': \{'format': '7A'\}\}"
    ):
        table.write(path, iter(batches), overwrite=True)
    with open(path, "rb") as fh:
        assert fh.read() == b"precious"
    assert sorted(os.listdir(tmp_path)) == ["s.fits"]

    table.write(path, iter(batches), overwrite=True, schema={"S": {"format": "8A"}})
    assert table.read(path)["S"].to_pylist() == ["ab", "c", "toolong"]


def test_schema_mismatches_raise_clearly(tmp_path) -> None:
    path = str(tmp_path / "m.fits")
    with pytest.raises(ValueError, match="do not match the table's columns"):
        table.write(path, [{"A": np.arange(2)}, {"B": np.arange(2)}])
    with pytest.raises(ValueError, match="do not match the table's columns"):
        table.write(
            path,
            [
                {"A": np.arange(2), "B": np.arange(2)},
                {"B": np.arange(2), "A": np.arange(2)},
            ],
        )
    with pytest.raises(TypeError, match="float64 cannot be stored"):
        table.write(path, [{"A": np.arange(2, dtype=np.int32)}, {"A": np.ones(2)}])
    with pytest.raises(ValueError, match="cell shape"):
        table.write(path, [{"A": np.zeros((2, 3))}, {"A": np.zeros((2, 4))}])
    with pytest.raises(TypeError, match="'A' holds text, which its FITS format"):
        table.write(path, [{"A": np.arange(2)}, {"A": ["x", "y"]}])
    assert not os.path.exists(path)
    assert os.listdir(tmp_path) == []

    # Safe widening is accepted and stored in the first batch's type.
    table.write(
        path, [{"A": np.arange(2, dtype=np.int64)}, {"A": np.arange(2, dtype=np.int16)}]
    )
    assert table.read(path)["A"].to_pylist() == [0, 1, 0, 1]


def test_producer_failure_leaves_no_file(tmp_path) -> None:
    path = str(tmp_path / "p.fits")

    def gen():
        yield {"A": np.arange(3)}
        raise RuntimeError("producer died")

    with pytest.raises(RuntimeError, match="producer died"):
        table.write(path, gen())
    assert os.listdir(tmp_path) == []

    with pytest.raises(KeyError):
        with table.writer(path) as w:
            w.write({"A": np.arange(3)})
            raise KeyError("boom")
    assert os.listdir(tmp_path) == []


def test_overwrite_false_refuses_existing_before_consuming(tmp_path) -> None:
    path = str(tmp_path / "x.fits")
    table.write(path, {"A": np.arange(2)})
    consumed = []

    def gen():
        consumed.append(1)
        yield {"A": np.arange(2)}

    with pytest.raises(FileExistsError):
        table.write(path, gen())
    assert consumed == []


def test_empty_streams(tmp_path) -> None:
    path = str(tmp_path / "e.fits")
    with pytest.raises(ValueError, match="no batches were written"):
        table.write(path, iter([]))
    assert not os.path.exists(path)

    schema = pa.schema([("A", pa.int64()), ("S", pa.string())])
    table.write(path, pa.RecordBatchReader.from_batches(schema, []))
    out = table.read(path)
    assert out.num_rows == 0
    assert out.column_names == ["A", "S"]

    # Leading empty batches (a filtered scan yields them) do not fix the
    # string width.
    empty = pa.record_batch([pa.array([], pa.string())], names=["S"])
    full = pa.record_batch([pa.array(["abcdef"])], names=["S"])
    table.write(path, [empty, full, empty], overwrite=True)
    assert table.read(path)["S"].to_pylist() == ["abcdef"]


def test_integer_nulls_need_tnull(tmp_path) -> None:
    path = str(tmp_path / "n.fits")
    first = pa.record_batch([pa.array([1, 2], pa.int32())], names=["A"])
    nulls = pa.record_batch([pa.array([None, 4], pa.int32())], names=["A"])
    with pytest.raises(ValueError, match="null values but no TNULL"):
        table.write(path, [first, nulls])
    assert not os.path.exists(path)

    table.write(path, [first, nulls], schema={"A": {"tnull": -99}})
    assert torchfits.read_header(path, 1)["TNULL1"] == -99
    assert table.read(path)["A"].to_pylist() == [1, 2, None, 4]

    # Boolean nulls need no sentinel: FITS has a logical null (read as False).
    flags = str(tmp_path / "b.fits")
    table.write(flags, [pa.record_batch([pa.array([True, None])], names=["B"])])
    assert table.read(flags)["B"].to_pylist() == [True, False]


def test_schema_scaling_is_applied_once(tmp_path) -> None:
    path = str(tmp_path / "scaled.fits")
    schema = {"A": {"format": "J", "bscale": 0.5, "bzero": 10}}
    stored = [np.array([0, 2], np.int32), np.array([4, 6], np.int32)]
    table.write(path, [{"A": s} for s in stored], schema=schema)
    assert table.read(path)["A"].to_pylist() == [10.0, 11.0, 12.0, 13.0]


@pytest.mark.parametrize(
    "dtype, values",
    [(np.uint16, [0, 1, 32768, 65535]), (np.int8, [-128, -1, 0, 127])],
)
def test_every_batch_keeps_the_callers_tzero(tmp_path, dtype, values) -> None:
    # The first batch was stored as value - TZERO under the caller's TZERO = 0,
    # the later ones in the offset convention (uint16: value - 32768) under
    # the same card, so they read back shifted.
    path = str(tmp_path / "zero.fits")
    batch = {"c": np.array(values, dtype)}
    with table.writer(path, schema={"c": {"bzero": 0}}) as writer:
        writer.write(batch)
        writer.write(batch)
    assert table.read(path)["c"].to_pylist() == values * 2
    assert torchfits.read_header(path, hdu=1)["TZERO1"] == 0


def test_vla_and_ascii_streams(tmp_path) -> None:
    vla = str(tmp_path / "vla.fits")
    rows = [np.arange(k, dtype=np.int32) for k in range(1, 4)]
    table.write(vla, [{"V": rows}, {"V": rows[::-1]}])
    got = table.read(vla)["V"].to_pylist()
    assert got == [list(range(k)) for k in (1, 2, 3, 3, 2, 1)]

    asc = str(tmp_path / "ascii.fits")
    table.write(
        asc,
        [
            {"I": np.arange(3, dtype=np.int32), "S": ["a", "bb", "c"]},
            {"I": np.arange(3, 5, dtype=np.int32), "S": ["dd", "e"]},
        ],
        table_type="ascii",
    )
    out = table.read(asc)
    assert out["I"].to_pylist() == [0, 1, 2, 3, 4]
    assert out["S"].to_pylist() == ["a", "bb", "c", "dd", "e"]


def test_equal_length_vla_first_batch_stays_vla(tmp_path) -> None:
    # A first batch whose VLA cells all have the same length was laid out as
    # a fixed-width vector (table.write makes it a VLA), so a later batch with
    # other lengths was refused.
    path = str(tmp_path / "vla_eq.fits")
    one_shot = str(tmp_path / "one_shot.fits")
    first = [np.arange(2, dtype=np.int32), np.arange(2, dtype=np.int32)]
    table.write(one_shot, {"V": first})
    table.write(path, [{"V": first}, {"V": [np.arange(3, dtype=np.int32)]}])
    assert torchfits.read_table_info(path)["tforms"][0].startswith("1PJ")
    assert torchfits.read_table_info(one_shot)["tforms"][0].startswith("1PJ")
    assert table.read(path)["V"].to_pylist() == [[0, 1], [0, 1], [0, 1, 2]]


def test_gzip_target_is_gzip(tmp_path) -> None:
    path = str(tmp_path / "t.fits.gz")
    table.write(path, _batches(2, 50))
    with gzip.open(path, "rb") as fh:
        assert fh.read(6) == b"SIMPLE"
    assert table.read(path).num_rows == 100


# ---------------------------------------------------------------------------
# quantize=, automatic TNULL, append as a new HDU
# ---------------------------------------------------------------------------


def test_quantized_stream_first_batch_matches_one_shot(tmp_path) -> None:
    rng = np.random.default_rng(0)
    first = rng.normal(10, 2, 5000)
    one_shot = str(tmp_path / "one.fits")
    table.write(one_shot, {"F": first, "I": np.arange(5000)}, quantize="robust")
    path = str(tmp_path / "q.fits")
    later = np.array([10.0, np.nan, 1e9, -1e9])
    table.write(
        path,
        iter([{"F": first, "I": np.arange(5000)}, {"F": later, "I": np.arange(4)}]),
        quantize="robust",
    )
    h, h1 = torchfits.read_header(path, 1), torchfits.read_header(one_shot, 1)
    assert h["TFORM1"] == "I" and h["TFORM2"] == h1["TFORM2"]
    assert h["TSCAL1"] == h1["TSCAL1"] and h["TZERO1"] == h1["TZERO1"]
    assert h["TNULL1"] == -32767  # declared up front: a later batch may hold NaN
    got = table.read_torch(path)["F"]
    ref = table.read_torch(one_shot)["F"]
    assert torch.equal(got[:5000], ref)
    tail = got[5000:]
    assert abs(tail[0].item() - 10.0) <= h["TSCAL1"]
    assert torch.isnan(tail[1])
    assert tail[2].item() == got[:5000].max().item()  # clipped to the range
    assert tail[3].item() == got[:5000].min().item()


def test_quantize_stream_column_selection_and_errors(tmp_path) -> None:
    path = str(tmp_path / "sel.fits")
    with table.writer(path, quantize={"B": {"lo_q": 1, "hi_q": 99}}) as w:
        w.write({"A": np.ones(10), "B": np.linspace(0, 1, 10)})
        w.write({"A": np.ones(3), "B": np.zeros(3, dtype=np.float32)})
    info = torchfits.read_table_info(path)
    assert info["tforms"][0].endswith("D") and info["tforms"][1] == "I"
    with pytest.raises(Exception, match="no table column qualifies"):
        table.write(
            str(tmp_path / "n.fits"), iter([{"A": np.arange(3)}]), quantize=True
        )
    w = table.writer(str(tmp_path / "t.fits"), quantize="robust")
    w.write({"A": np.linspace(0.0, 1.0, 4)})
    with pytest.raises(TypeError, match="floating-point"):
        w.write({"A": np.arange(4)})
    assert w.closed and not os.path.exists(tmp_path / "t.fits")
    with pytest.raises(ValueError, match="binary"):
        table.writer(str(tmp_path / "a.fits"), quantize=True, table_type="ascii")


@pytest.mark.parametrize(
    ("typ", "values", "want"),
    [
        (pa.int32(), [5, None, -3], -(2**31)),
        (pa.int64(), [None, 1, 2], -(2**63)),
        (pa.int16(), [-32768, None, 4], 32767),  # the minimum is in use
        (pa.uint16(), [1, None, 65535], 0),  # unsigned: max first, then 0
        (pa.uint8(), [None, 7], 255),
        (pa.uint32(), [None, 7], 2**32 - 1),
        (pa.uint64(), [3, None], 2**64 - 1),  # past int64: typed comparisons
    ],
)
def test_integer_nulls_get_an_automatic_tnull(tmp_path, typ, values, want) -> None:
    path = str(tmp_path / "n.fits")
    first = pa.record_batch([pa.array(values, typ)], names=["A"])
    later = pa.record_batch([pa.array([None, 9], typ)], names=["A"])
    table.write(path, [first, later])
    hdr = torchfits.read_header(path, 1)
    stored = int(hdr["TNULL1"]) + int(hdr.get("TZERO1", 0))
    assert stored == want
    assert table.read(path)["A"].to_pylist() == [*values, None, 9]


def test_quantize_warns_on_a_degenerate_first_batch(tmp_path) -> None:
    path = str(tmp_path / "q.fits")
    with pytest.warns(UserWarning, match="'f' holds a single value"):
        with table.writer(path, quantize=True) as w:
            w.write({"f": np.full(8, 3.0)})
            w.write({"f": np.linspace(-5.0, 5.0, 8)})
    with pytest.raises(ValueError, match="'f' has no finite value"):
        with table.writer(path, quantize=True, overwrite=True) as w:
            w.write({"f": np.full(8, np.nan)})


def test_automatic_tnull_collision_and_full_range(tmp_path) -> None:
    path = str(tmp_path / "c.fits")
    first = pa.record_batch([pa.array([1, None], pa.int32())], names=["A"])
    hit = pa.record_batch([pa.array([-(2**31), 2], pa.int32())], names=["A"])
    with pytest.raises(ValueError, match="chose as the column's TNULL"):
        table.write(path, [first, hit])
    assert not os.path.exists(path)
    with pytest.raises(ValueError, match="chose as the column's TNULL"):
        table.write(path, iter([first, {"A": np.array([-(2**31)], np.int32)}]))
    big = pa.record_batch([pa.array([1, None], pa.uint64())], names=["U"])
    big_hit = pa.record_batch([pa.array([2**64 - 1], pa.uint64())], names=["U"])
    with pytest.raises(ValueError, match="chose as the column's TNULL"):
        table.write(path, [big, big_hit])
    every = pa.record_batch(
        [pa.array([*range(-128, 128), None], pa.int8())], names=["B"]
    )
    with pytest.raises(ValueError, match="uses every int8 value"):
        table.write(path, [every])
    # A schema TNULL is the caller's choice: values equal to it are allowed.
    table.write(
        path,
        [first, pa.record_batch([pa.array([-1, None], pa.int32())], names=["A"])],
        schema={"A": {"tnull": -1}},
    )
    assert table.read(path)["A"].to_pylist() == [1, None, None, None]


def test_append_adds_a_table_hdu_atomically(tmp_path) -> None:
    path = tmp_path / "mef.fits"
    torchfits.write(path, torch.arange(12, dtype=torch.float32).reshape(3, 4))
    table.write(str(path) + ".tmp.fits", {"X": np.arange(3)})
    before = path.read_bytes()
    with table.writer(path, append=True, extname="CAT", checksum=True) as w:
        w.write({"ID": np.arange(5), "F": np.ones(5)})
        w.write({"ID": np.arange(5, 8), "F": np.zeros(3)})
    assert w.hdu == 1
    assert path.read_bytes()[: len(before)] == before  # old HDUs byte-identical
    assert torchfits.read_num_hdus(str(path)) == 2
    assert table.read(str(path), hdu="CAT")["ID"].to_pylist() == list(range(8))
    assert torchfits.verify_checksums(str(path), hdu=1)["status"] == "ok"
    # A second table goes after it.
    with table.writer(str(path), append=True, extname="MORE") as w:
        w.write(pa.record_batch([pa.array([1, None], pa.int16())], names=["N"]))
    assert w.hdu == 2
    assert table.read(str(path), hdu="MORE")["N"].to_pylist() == [1, None]
    assert torch.equal(
        torchfits.read(str(path), hdu=0),
        torch.arange(12, dtype=torch.float32).reshape(3, 4),
    )
    leftovers = sorted(p.name for p in tmp_path.iterdir())
    assert leftovers == ["mef.fits", "mef.fits.tmp.fits"]


def test_append_failure_leaves_the_file_unchanged(tmp_path) -> None:
    path = tmp_path / "keep.fits"
    torchfits.write(path, torch.ones(2, 2))
    before = path.read_bytes()
    with pytest.raises(RuntimeError, match="producer"):
        with table.writer(path, append=True) as w:
            w.write({"A": np.arange(3)})
            raise RuntimeError("producer failed")
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["keep.fits"]
    with pytest.raises(ValueError, match="pass only one"):
        table.writer(path, append=True, overwrite=True)


def test_append_to_missing_file_creates_it_and_gzip(tmp_path) -> None:
    new = tmp_path / "new.fits"
    with table.writer(new, append=True) as w:
        w.write({"A": np.arange(2)})
    assert w.hdu == 1 and table.read(str(new))["A"].to_pylist() == [0, 1]
    gz = tmp_path / "img.fits.gz"
    torchfits.write(gz, torch.zeros(2, 2))
    with table.writer(gz, append=True) as w:
        w.write({"A": np.arange(4)})
    with gzip.open(gz, "rb") as fh:
        assert fh.read(6) == b"SIMPLE"
    assert table.read(str(gz), hdu=1)["A"].to_pylist() == [0, 1, 2, 3]


def test_checksum_option_on_one_shot_write(tmp_path) -> None:
    path = str(tmp_path / "c.fits")
    table.write(path, {"A": np.arange(4)}, checksum=True)
    assert torchfits.verify_checksums(path)["ok"]
    path2 = str(tmp_path / "c2.fits")
    table.write(path2, {"A": np.arange(4, dtype=np.uint16)}, checksum=True)
    assert torchfits.verify_checksums(path2)["ok"]


@pytest.mark.parametrize("compress", [False, True])
def test_variable_length_string_column_streams_text_cells(tmp_path, compress):
    # A 'PA' column fed str cells: the first batch raised a bare
    # std::bad_cast, and once cells were bytes the second batch crashed the
    # process -- write_rows passed the byte buffer to fits_write_col as
    # TSTRING, which reads it as char* pointers (SIGSEGV).
    path = tmp_path / "pa.fits"
    with torchfits.table.writer(
        str(path), schema={"S": {"format": "PA"}}, compress=compress
    ) as w:
        w.write({"S": ["ab", "cde"], "I": np.arange(2)})
        w.write({"S": ["", b"x"], "I": np.arange(2)})
        w.write({"S": [np.frombuffer(b"yz", np.uint8)], "I": np.arange(1)})
    cells = torchfits.table.read_torch(str(path), hdu=1)["S"]
    assert [bytes(c.tolist()) for c in cells] == [b"ab", b"cde", b"", b"x", b"yz"]
    assert torchfits.read_header(str(path), 1)["TFORM1"].startswith("PA")
    stored = torchfits.read_header(str(path), 1, decompress=False)
    assert stored["TFORM1"].startswith("1QB" if compress else "PA")


def test_text_cells_need_a_character_vla_format(tmp_path):
    with pytest.raises(TypeError, match="'PA' or 'QA'"):
        torchfits.table.write(
            str(tmp_path / "pj.fits"),
            {"S": ["ab", "c"]},
            schema={"S": {"format": "PJ"}},
        )
    torchfits.table.write(
        str(tmp_path / "pa.fits"), {"S": ["ab", "c"]}, schema={"S": {"format": "QA"}}
    )
    cells = torchfits.table.read_torch(str(tmp_path / "pa.fits"), hdu=1)["S"]
    assert [bytes(c.tolist()) for c in cells] == [b"ab", b"c"]


def test_writer_attributes_survive_close(tmp_path):
    """``num_rows`` still counts the published rows after ``close()`` (it
    read 0), and ``hdu`` names the table's HDU."""
    path = str(tmp_path / "n.fits")
    with torchfits.table.writer(path) as w:
        w.write({"A": np.arange(4)})
        w.write({"A": np.arange(3)})
        assert w.num_rows == 7
    assert (w.closed, w.num_rows, w.hdu) == (True, 7, 1)
    assert torchfits.read_nrows(path, w.hdu) == 7


def test_native_stream_writer_close_publishes_the_row_count(tmp_path):
    from torchfits import _native

    path = str(tmp_path / "s.fits")
    torchfits.table.write(path, {"A": torch.tensor([1, 2], dtype=torch.int32)})
    writer = _native.TableStream(path, 1)
    writer.write({"A": torch.tensor([3, 4], dtype=torch.int32)})
    # A read during the stream sees the rows committed so far ...
    assert torchfits.read_nrows(path, 1) == 2
    writer.close()
    # ... and its cached count was still served after close: 2, not 4.
    assert torchfits.read_nrows(path, 1) == 4
    assert torchfits.table.read(path)["A"].to_pylist() == [1, 2, 3, 4]
