"""Replay every input the fuzzers ever crashed or hung on.

``tests/data/fuzz_regressions/`` holds those inputs, named
``<origin>-<input>-<op>-<abort|hang|...>.fits`` after the read path that
failed on them. Each is read through every read path in a child interpreter
(``_fuzz.run_files``): it must be read or refused with a documented error, not
crash, hang or raise anything else. When the fuzz lane or the nightly run
keeps a new failing input (``TORCHFITS_FUZZ_ARTIFACTS``), fix the bug and add
the input here.

The ``wave6-*`` inputs are the hostile-file crashes and hangs found by the
wave-6 bug hunt (CFITSIO aborts in RICE/PLIO/HCOMPRESS/GZIP tile decoding,
table and ASCII-table parsing, a ``read_table_info`` and a dataset hang), all
fixed before 1.4.0. The ``fuzz-*`` inputs come from this lane's own runs
(``fuzz-hostile-s1060-15-comp_rice-num_hdus-sigfpe``: ZNAXIS1 = 0 with
ZTILE1 = 1 divided by zero in CFITSIO;
``fuzz-hostile-s2026113000117-10-comp_gz2-read1-segv``: ZDITHER0 = 2**31 - 1
read before CFITSIO's dither table, intermittently -- test_damaged_files pins
it deterministically;
``fuzz-hostile-s2026120200092-12-comp_plio-open-hang``: ZNAXIS = 2**31
behind an unparsable XTENSION, which ``repr()`` and ``torchfits info``
looped over, ``_fits_structure.axis_count``).
"""

from __future__ import annotations

import _fuzz as fuzz
import pytest

pytestmark = pytest.mark.fuzz

INPUTS = sorted(str(p) for p in fuzz.REGRESSIONS.glob("*.fits"))


def test_the_regression_corpus_is_present():
    assert len(INPUTS) >= 22


def test_every_regression_input_is_refused_cleanly(tmp_path):
    out = fuzz.run_files(INPUTS, tmp_path)
    assert not out.problems, "\n\n".join(out.problems)
    assert len(out.records) == len(INPUTS) * len(fuzz._ops(INPUTS[0]))


@pytest.mark.parametrize(
    ("fault", "verdict"),
    [("abort", "CRASH rc="), ("hang", "HANG>"), ("typeerror", "TypeError in num_hdus")],
)
def test_the_harness_reports_and_keeps_a_failing_input(
    tmp_path, monkeypatch, fault, verdict
):
    # The lane is only as good as its failure detection: a crash, a hang and an
    # undocumented exception in the child must each fail the run, keep the
    # input, and not stop the remaining inputs from being read.
    monkeypatch.setenv("TORCHFITS_FUZZ_SELFTEST", fault)
    if fault == "hang":
        # Short enough to keep the test quick, long enough that a healthy
        # read under ASan (several seconds on macOS) is not taken for a hang.
        # The other faults keep the lane's own limit, so only the injected
        # failure is reported.
        monkeypatch.setattr(fuzz, "HANG_S", 30.0)
    monkeypatch.setattr(fuzz, "ARTIFACTS", str(tmp_path / "kept"))
    inputs = INPUTS[:2]
    out = fuzz.run_files(inputs, tmp_path)
    assert len(out.problems) == 1 and verdict in out.problems[0], out.problems
    kept = sorted(p.name for p in (tmp_path / "kept").iterdir())
    assert any(n.endswith(inputs[0].rsplit("/", 1)[1]) for n in kept), kept
    assert any(r["i"] == 1 for r in out.records)
