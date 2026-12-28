"""What works on tensors in memory gives None for those that it cannot work with, so that PyTorch can do it: tensors
with gaps, in another order of bytes, or of other types. It never gives numbers that are wrong."""

import numpy as np
import pytest

from torchfits import _native

torch = pytest.importorskip("torch")


def functions(like, flags):
    """Every function that takes a tensor, with arguments that fit to all of these shapes and types. `like` makes a
    tensor of the kind that is asked for, with one number everywhere."""
    ones, half = like(1.0), like(0.5)
    parts = torch.ones(1, dtype=ones.dtype if isinstance(ones, torch.Tensor) else torch.float32)
    return {
        "block_sums": lambda x, keep: _native.block_sums(x, (2, 2), keep),
        "clip_by_deviation": lambda x, keep: _native.clip_by_deviation(x, flags.clone(), 3.0, 5),
        "clipped_medians": lambda x, keep: _native.clipped_medians(x, flags, 3.0, 5),
        "count_differences": lambda x, keep: _native.count_differences(x, ones),
        "count_distant": lambda x, keep: _native.count_differences(x, ones, relative=0.1, absolute=0.1),
        "extremes": lambda x, keep: _native.extremes(x, keep),
        "image_statistics": lambda x, keep: _native.image_statistics(x),
        "median_and_deviation": lambda x, keep: _native.median_and_deviation(x, keep),
        "picked": lambda x, keep: _native.picked(x, torch.tensor([0, 1]), keep),
        "quantile_neighbours": lambda x, keep: _native.quantile_neighbours(x, [0.1, 0.5], keep),
        "tile_medians": lambda x, keep: _native.tile_medians(x, [0, 2, 4], [0, 3, 6], None, 3.0, 5, 0, keep=keep),
        "windows_of": lambda x, keep: _native.windows_of(x, [(0, 6, 1)] * 2, (3, 3)),
        "scaled": lambda x, keep: _native.scaled(x, keep=keep),
        "scaled_back": lambda x, keep: _native.scaled_back(x, parts, parts * 0, none=0, keep=keep),
        "scaled_ivar": lambda x, keep: _native.scaled_ivar(x, half, parts, keep=keep),
        "stretched": lambda x, keep: _native.stretched(x, "arcsinh", 1.0, 1.0, 0.0, keep=keep),
        "stretched_ivar": lambda x, keep: _native.stretched_ivar(x, half, "arcsinh", 1.0, 1.0, 0.0, keep=keep),
        "with_noise": lambda x, keep: _native.with_noise(x, half, ones, 0.0, keep=keep),
        "valid": lambda x, keep: _native.valid(x, 0.5, keep=keep),
        "without_flags": lambda x, keep: _native.without_flags(x, 1, 0),
        "inverse_variances": lambda x, keep: _native.inverse_variances(x, True),
        "sigmas": lambda x, keep: _native.sigmas(x, True),
        "kept_or": lambda x, keep: _native.kept_or(x, flags, parts),
        "zscale": lambda x, keep: _native.zscale(x, 0.25, 1000, keep),
        "lupton_rgb": lambda x, keep: _native.lupton_rgb(x, ones, ones, 8.0, 0.5, 0.0),
        "mixed_rgb": lambda x, keep: _native.mixed_rgb([x], [0.4] * 12, [0.0] * 6, [1.0] * 2, 1.0, 0.5),
        "weighted_quantiles": lambda x, keep: _native.weighted_quantiles(x, half, [0.5], keep),
        "weighted_deviations": lambda x, keep: _native.weighted_deviations(x, half, like(0.0)[..., :1], keep),
        "weighted_clipped_medians": lambda x, keep: _native.weighted_clipped_medians(x, half, 3.0, 5, keep),
    }


SHAPE = (2, 2, 4, 6)


def test_other_tensors_are_left_to_others():
    generator = np.random.default_rng(1)
    image, flags = generator.random(SHAPE).astype("f4"), torch.from_numpy(generator.random(SHAPE) < 0.8)
    kinds = {
        "a gap in each row": lambda x: torch.from_numpy(np.repeat(x, 2, axis=-1))[..., ::2],
        "axes in another order": lambda x: torch.from_numpy(x.transpose(3, 1, 2, 0).copy()).permute(3, 1, 2, 0),
        "one number for all": lambda x: torch.from_numpy(x[:1]).expand(SHAPE),
        "another order of bytes": lambda x: x.astype(x.dtype.newbyteorder(">")),
        "complex numbers": lambda x: torch.from_numpy(x.astype("c8")),
    }
    # These know what to do with some of them.
    known = {("windows_of", "complex numbers")}
    for kind, make in kinds.items():
        for name, work in functions(lambda value: torch.full(SHAPE, value), flags).items():
            for keep in (None, flags):
                found = work(make(image), keep)
                assert found is None or (name, kind) in known, (name, kind, keep is None)


@pytest.mark.parametrize("dtype", ["f2", "f8", "u1", "i1", "i2", "u2", "i4", "u4", "i8", "u8", "?"])
def test_a_type_gives_the_right_numbers_or_none(dtype):
    """Those that work with a type have the numbers that they find for the same values in 32 bits."""
    numbers = np.random.default_rng(2).integers(0, 2 if dtype == "?" else 100, SHAPE)
    flags = torch.from_numpy(np.random.default_rng(3).random(SHAPE) < 0.8)
    x, plain = torch.from_numpy(numbers.astype(dtype)), torch.from_numpy(numbers.astype("f4"))
    here = functions(lambda value: torch.from_numpy(np.full(SHAPE, value, dtype)), flags)
    there = functions(lambda value: torch.from_numpy(np.full(SHAPE, value, "f4")), flags)
    # They get other numbers, because 0.5 is none of an integer type, or they are about the bits of a number.
    about_bits = {"without_flags"}
    count = 0
    for name in here:
        if name in about_bits or np.dtype(dtype).kind != "f" and "ivar" in name + " weighted with_noise":
            continue
        for keep in (None, flags):
            found, right = here[name](x, keep), there[name](plain, keep)
            if found is None:
                continue
            count += 1
            found, right = ([one] if not isinstance(one, tuple) else list(one) for one in (found, right))
            for one, other in zip(found, right, strict=True):
                one, other = (np.asarray(value, "f8") for value in (one, other))
                assert np.allclose(one, other, 2e-3 if dtype == "f2" else 1e-6, 1e-6, equal_nan=True), (name, dtype)
    assert count >= 2
