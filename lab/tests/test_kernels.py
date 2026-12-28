"""Every kernel gives the right answer, stays inside its memory, and survives damage. The planted ones do not."""

import functools
import os
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from gate.batches import same_bits
from kernels import cases, surveys
from kernels.engines import Crash, Engine

WITH_BUGS = Path(__file__).resolve().parents[1] / "planted"
ENGINES = Path(__file__).resolve().parents[2] / "rust/tiles/engines"
RICE = sorted(p.parent for p in ENGINES.glob("rice_cells/*/engine.toml"))
SCALE = sorted(p.parent for p in ENGINES.glob("to_float32/*/engine.toml"))
LAYOUTS = (0, 1)
SEED = int(os.environ.get("TORCHFITS_SEED", 1))


@pytest.fixture(scope="session")
def compiled(tmp_path_factory):
    """compiled(folder, build) gives an engine that is ready to run. Each one is compiled once."""

    @functools.cache
    def get(folder, build):
        engine = Engine(folder)
        if not engine.runs_here():
            pytest.skip(f"needs {engine.about['needs']} and a compiler for {engine.about['language']}")
        engine.compile(build, tmp_path_factory.mktemp(folder.name))
        return engine

    return get


@functools.cache
def survey(name):
    if not (surveys.DATA / surveys.FILES[name][0]).exists():
        pytest.skip("no survey images, see TORCHFITS_DATA")
    return surveys.Survey(name)


@functools.cache
def problems(kind):
    """The same problems for every engine. `kind` is a function of cases.py, or a survey with what to do."""
    rng = np.random.default_rng(SEED)
    name, _, what = kind.partition(" ")
    if name in surveys.FILES:
        image = survey(name)
        stored = np.flatnonzero(image.table["COMPRESSED_DATA"][:, 0] > 0)
        make, n = (cases.real_cells, 8 if name == "LS10" else 24) if what == "cells" else (cases.real_numbers, 8)
        return make(image, rng.choice(stored, n, replace=False))
    return getattr(cases, kind)(rng)


def is_right(problem, answer):
    if not answer.intact or answer.status != 0:
        return False
    if answer.to is None:
        return same_bits(answer.values, problem.values).all()
    return (
        np.array_equal(answer.to["bit"], problem.end_bit)
        and np.array_equal(answer.to["last"], problem.end_last)
        and np.array_equal(answer.values, problem.pixels)
    )


def wrong(engine, problems, layout):
    """Which problems the engine gets wrong. After a crash it goes on with the next one."""
    result = []
    while len(result) < len(problems):
        left = problems[len(result) :]
        try:
            result += [not is_right(p, a) for p, a in zip(left, engine.run(left, layout), strict=True)]
        except Crash as crash:
            result += [not is_right(p, a) for p, a in zip(left, crash.answers, strict=False)] + [True]
    return result


both_builds = pytest.mark.parametrize("build", ["build", "checked"])
rice_engines = pytest.mark.parametrize("folder", RICE, ids=lambda p: p.name)
scale_engines = pytest.mark.parametrize("folder", SCALE, ids=lambda p: p.name)
CELLS = [*(f"{name} cells" for name in surveys.FILES), "every_field", "every_length", "extremes"]
NUMBERS = [*(f"{name} numbers" for name in surveys.FILES), "numbers"]


@both_builds
@rice_engines
@pytest.mark.parametrize("kind", CELLS)
def test_rice_cells(compiled, folder, build, kind):
    for layout in LAYOUTS:
        for problem, answer in zip(problems(kind), compiled(folder, build).run(problems(kind), layout), strict=True):
            assert is_right(problem, answer), (problem.bytepix, problem.block, problem.n_px, len(problem.bit))


def check_damaged(compiled, engine, damaged):
    """The answers on damage are not specified, but ours agree, because all of them read zeros after the end."""
    expected = compiled(ENGINES / "rice_cells/reference", "build").run(damaged, 0)
    for layout in LAYOUTS:
        for right, answer in zip(expected, engine.run(damaged, layout), strict=True):
            assert answer.intact
            assert answer.status == right.status
            assert np.array_equal(answer.to, right.to)
            assert np.array_equal(answer.values, right.values)


@both_builds
@rice_engines
def test_damaged_cells(compiled, folder, build):
    check_damaged(compiled, compiled(folder, build), problems("damaged"))


@both_builds
@scale_engines
@pytest.mark.parametrize("kind", NUMBERS)
def test_to_float32(compiled, folder, build, kind):
    for layout in LAYOUTS:
        for problem, answer in zip(problems(kind), compiled(folder, build).run(problems(kind), layout), strict=True):
            assert is_right(problem, answer), (len(problem.stored), problem.scale, problem.zero, problem.flags)


def test_encoder_against_cfitsio():
    """The synthetic tiles are valid, and hold what they should according to someone else."""
    rng = np.random.default_rng(SEED)
    for tiles in [*cases.field_tiles(rng), *cases.extreme_tiles(rng)]:
        for tile in tiles:
            decoded = surveys.cfitsio_decode(tile.stream, len(tile.pixels), tile.bytepix, tile.block)
            assert np.array_equal(decoded, tile.pixels)


def outside_16_bits(p):
    pixels = np.concatenate([p.pixels.ravel(), p.last])
    return p.bytepix == 4 and bool((pixels != pixels.astype(np.int16)).any())


def runs_over(p):
    return p.n_px % 8 != 0


def has_blank(p):
    seen = cases.scaled(p.stored, p.scale, p.zero, p.dither, p.blank, p.flags & ~cases.HAS_BLANK)
    return not same_bits(seen.values, p.values).all()


def changes_when_fused(p):
    """A fraction is exact, so its conversion to float64 is the only rounding, as in a fused operation."""
    if p.scale == 0 or not np.isfinite(p.scale):
        return False
    stored = p.stored.astype(np.float64)
    if p.dither is not None:
        stored = stored - p.dither.astype(np.float64) + 0.5
    try:
        fused = [float(Fraction(v) * Fraction(p.scale) + Fraction(p.zero)) for v in stored]
    except OverflowError:
        return False
    kept = ~np.isnan(p.values)
    if p.flags & cases.EXACT_ZERO:
        kept &= p.stored != cases.ZERO_CODE
    with np.errstate(over="ignore"):
        return not same_bits(np.array(fused, np.float64).astype(np.float32), p.values)[kept].all()


PLANTED = {
    "assumes-two-byte-pixels": (CELLS, outside_16_bits),
    "writes-past-the-end": (CELLS, runs_over),
    "blank-as-number": (NUMBERS, has_blank),
    "fused-arithmetic": (NUMBERS, changes_when_fused),
}


@both_builds
@pytest.mark.parametrize(("name", "kind"), [(name, kind) for name, (kinds, _) in PLANTED.items() for kind in kinds])
def test_planted_bugs(compiled, name, kind, build):
    """Each planted kernel fails where its bug shows, and nowhere else."""
    engine, chosen = compiled(WITH_BUGS / name, build), problems(kind)[::5]
    expected = [PLANTED[name][1](p) for p in chosen]
    if kind in ("every_length", "numbers"):
        assert True in expected
        assert False in expected
    for layout in LAYOUTS:
        assert wrong(engine, chosen, layout) == expected


@both_builds
@pytest.mark.parametrize("name", ["assumes-two-byte-pixels", "writes-past-the-end"])
def test_planted_bugs_and_damage(compiled, name, build):
    """Damage does not add to their failures: where the bug cannot show, they are as safe as the engines."""
    harmless = [p for p in problems("damaged") if p.bytepix < 4 and p.n_px % 8 == 0]
    check_damaged(compiled, compiled(WITH_BUGS / name, build), harmless)
