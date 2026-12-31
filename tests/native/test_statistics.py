"""Statistics, stretches and windows of images that are already in memory."""

import itertools
import math

import numpy as np
import pytest

from torchfits import _native

torch = pytest.importorskip("torch")

NAN, INF = float("nan"), float("inf")


@pytest.fixture
def image():
    generator = torch.Generator().manual_seed(4)
    image = torch.randn((3, 700, 500), generator=generator)
    image[1, 5, 7], image[2, 0, 0], image[2, -1, -1] = NAN, INF, -INF
    return image


@pytest.fixture(params=[False, True])
def keep(request, image):
    if not request.param:
        return None
    return torch.rand(image.shape, generator=torch.Generator().manual_seed(5)) > 0.3


def without(image, keep):
    """The image with NaN for all that is missing."""
    is_there = image.isfinite() if keep is None else image.isfinite() & keep
    return torch.where(is_there, image, NAN)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_line(image, keep, dtype):
    image = image.to(dtype)
    offset, scale = torch.tensor([0.5, 1.5, -2.0], dtype=dtype).reshape(3, 1, 1), torch.tensor(3.0, dtype=dtype)
    expected = (without(image, keep).clamp(-1.0, 2.0) - offset) / scale
    limits = {"least": torch.tensor(-1.0, dtype=dtype), "most": torch.tensor(2.0, dtype=dtype)}
    found = _native.scaled(image, offset=offset, scale=scale, **limits, keep=keep)
    assert found.dtype == dtype
    assert torch.equal(found.nan_to_num(99.0), expected.nan_to_num(99.0))


def test_a_line_that_is_not_for_these_images(image):
    assert _native.scaled(image.half()) is None
    assert _native.scaled(image, offset=torch.zeros(3, 1, 1, dtype=torch.float64)) is None
    assert _native.scaled(image, offset=torch.zeros(1, 700, 1)) is None
    assert _native.scaled(image, offset=torch.zeros(3, 1, 1), scale=torch.ones(3, 700, 1)) is None
    assert _native.scaled(image[:, ::2]) is None


def test_curves(image, keep):
    wide = without(image, keep).double()
    for curve, numbers, expected in (
        ("root", (), wide.clamp_min(0.0).sqrt()),
        ("arcsinh", (10.0, 2.5), (wide * 10.0).arcsinh() / 2.5),
        ("log", (1000.0, 3.0, 1e-10), (1.0 + 1000.0 * wide.clamp_min(0.0)).log10() / 3.0),
    ):
        found = _native.stretched(image, curve, *numbers, keep=keep)
        torch.testing.assert_close(found, expected.float(), rtol=1.5e-7, atol=0.0, equal_nan=True)
    with pytest.raises(ValueError, match="no curve"):
        _native.stretched(image, "sine")


def test_picked_numbers(image, keep):
    rows = image.reshape(3, -1)
    keep = None if keep is None else keep.reshape(3, -1)
    places = torch.arange(0, rows.shape[1], 3)
    values, counts = _native.picked(rows, places, keep)
    expected = without(rows, keep)[:, places]
    assert torch.equal(values.nan_to_num(99.0), expected.nan_to_num(99.0))
    assert counts == expected.isfinite().sum(-1).tolist()
    for place in (-1, rows.shape[1]):
        with pytest.raises(ValueError, match="no such place"):
            _native.picked(rows, torch.tensor([0, place]))


@pytest.mark.parametrize("dtype", ["int8", "uint8", "int16", "uint16", "int32", "uint32", "int64"])
def test_picked_integers_become_real_numbers(dtype):
    dtype = getattr(torch, dtype)
    limits = torch.iinfo(dtype)
    numbers = torch.tensor([[limits.min, 1, 2, limits.max]], dtype=dtype)
    values, counts = _native.picked(numbers, torch.tensor([3, 0, 1]))
    assert values.dtype == (torch.float64 if dtype == torch.int64 else torch.float32)
    assert values.tolist() == torch.tensor([[limits.max, limits.min, 1]]).to(values.dtype).tolist()
    assert counts == [3]


def test_rows_without_numbers_have_no_places():
    empty, none = torch.zeros(3, 0), torch.zeros(0, dtype=torch.int64)
    with pytest.raises(ValueError, match="no such place"):
        _native.picked(empty, torch.tensor([0, 1]))
    for rows in (empty, torch.zeros(3, 4)):
        values, counts = _native.picked(rows, none)
        assert (values.shape, counts) == ((3, 0), [0, 0, 0])
    values, counts = _native.picked(torch.tensor(5.0), torch.tensor([0, 0]))
    assert (values.tolist(), counts) == ([5.0, 5.0], [2])


def test_shapes_with_nothing_in_them_have_no_old_numbers():
    """Memory that is used again still has what was there. Nothing of that may come out."""
    pattern = 1234.5
    shapes = [(), (0,), (1,), (3, 0), (0, 3), (2, 0, 3), (0, 4, 4), (2, 3, 0), (2, 3, 0, 4), (2, 0, 4, 4)]
    two = torch.tensor([0, 0])

    def results(x):
        keep, ones = torch.ones(x.shape, dtype=torch.bool), torch.ones_like(x)
        rows, columns = ([0] * 3, [0] * 3) if x.ndim < 2 else ([0, 0, x.shape[-2]], [0, 0, x.shape[-1]])
        yield lambda: _native.block_sums(x, (1, 1), keep)
        yield lambda: _native.block_sums(x, (2, 2))
        yield lambda: _native.clip_by_deviation(x, keep, 3.0, 5)
        yield lambda: _native.clipped_medians(x, keep, 3.0, 5)
        yield lambda: _native.extremes(x)
        yield lambda: _native.median_and_deviation(x)
        yield lambda: _native.picked(x, two)
        yield lambda: _native.quantile_neighbours(x, [0.0, 0.5, 1.0])
        yield lambda: _native.weighted_quantiles(x, ones, [0.0, 0.5, 1.0])
        yield lambda: _native.weighted_deviations(x, ones, torch.zeros((*x.shape[:-1], 1)))
        yield lambda: _native.weighted_clipped_medians(x, ones, 3.0, 5)
        yield lambda: _native.zscale(x, 0.25, 1000)
        yield lambda: _native.lupton_rgb(x, x, x, 8.0, 0.5, 0.0)
        yield lambda: _native.windows_of(x, [(0, 1, 1)] * (x.shape[0] if x.ndim else 1), (0, 5))
        yield lambda: _native.scaled(x, keep=keep)
        yield lambda: _native.inverse_variances(x, True)
        for together in (False, True):
            yield lambda together=together: _native.tile_medians(x, rows, columns, None, 3.0, 5, 0, together=together)

    for shape in shapes:
        for work in results(torch.full(shape, 2.0)):
            # Memory of all sizes that a small result can have, full of the pattern and free again.
            del [torch.from_dlpack(_native.room((n,), "float32")).fill_(pattern) for n in (1, 2, 3, 6, 9, 18) * 3][:]
            try:
                found = work()
            except ValueError:
                continue
            for one in found if isinstance(found, tuple) else (found,):
                assert one is None or pattern not in torch.as_tensor(one).flatten().tolist(), (shape, one)


def test_block_sums(image, keep):
    for block in ((2, 2), (7, 5), (1, 500), (700, 4)):
        shape = (3, 700 // block[0], block[0], 500 // block[1], block[1])
        blocks = without(image, keep).double().reshape(shape)
        sums, counts = _native.block_sums(image, block, keep)
        assert torch.equal(sums, blocks.nansum(dim=(2, 4)).float())
        assert torch.equal(counts, blocks.isfinite().sum(dim=(2, 4)).float())
    for block in itertools.product(range(1, 10), repeat=2):
        rows, columns = 4 * block[0], 5 * block[1]
        part, there = image[:, :rows, :columns], None if keep is None else keep[:, :rows, :columns].clone()
        blocks = without(part, there).double().reshape(3, 4, block[0], 5, block[1])
        sums, counts = _native.block_sums(part.clone(), block, there)
        assert torch.equal(sums, blocks.nansum(dim=(2, 4)).float()), block
        assert torch.equal(counts, blocks.isfinite().sum(dim=(2, 4)).float()), block
    for block in ((3, 2), (0, 1), (1400, 1)):
        with pytest.raises(ValueError, match="whole number of blocks"):
            _native.block_sums(image, block)


@pytest.mark.parametrize("dtype", ["bool", "int16", "float16", "float32", "complex64"])
def test_windows(dtype):
    images = (torch.arange(2 * 3 * 40 * 40) % 251).reshape(2, 3, 40, 40).to(getattr(torch, dtype))
    whole, turned = (0, 40, 1), (39, -1, 40)
    found = _native.windows_of(images, [whole, turned], (40, 40))
    assert torch.equal(found[0], images[0])
    assert torch.equal(found[1], images[1].rot90(1, (-2, -1)))
    part = _native.windows_of(images, [(5 * 40 + 7, 40, 1), (0, 40, 1)], (20, 33))
    assert torch.equal(part, torch.stack([images[0, :, 5:25, 7:], images[1, :, :20, :33]]))


def test_windows_outside_of_their_images_are_an_error():
    images = torch.zeros(1, 1, 4, 5)
    for window in ((1, 5, 1), (-1, 5, 1), (0, 5, 2), (0, 2**62, 1), (0, 5, -(2**62))):
        with pytest.raises(ValueError, match="inside of its image"):
            _native.windows_of(images, [window], (4, 5))
    with pytest.raises(ValueError, match="one window"):
        _native.windows_of(images, [], (4, 5))
    assert _native.windows_of(images, [(0, 5, 1)], (0, 5)).shape == (1, 1, 0, 5)


def quantiles(row, q):
    """Those of PyTorch. Its version 2.12 had the places between two numbers in float32, which is too few digits."""
    places = torch.tensor(q).double() * (len(row) - 1)
    row = row.sort().values
    return torch.lerp(row[places.floor().long()], row[places.ceil().long()], places.frac().float())


def test_statistics_of_rows(image, keep):
    rows = image.reshape(3, -1)
    keep = None if keep is None else keep.reshape(3, -1)
    known = [row[row.isfinite()] for row in without(rows, keep)]
    least, most = _native.extremes(rows, keep)
    assert least.flatten().tolist() == [row.min().item() for row in known]
    assert most.flatten().tolist() == [row.max().item() for row in known]
    q = [0.0, 0.01, 0.5, 0.999, 1.0]
    found = torch.lerp(*_native.quantile_neighbours(rows, q, keep))
    assert torch.equal(found[..., 0], torch.stack([quantiles(row, q) for row in known], dim=1))
    centre, deviation = _native.median_and_deviation(rows, keep)
    for i, row in enumerate(known):
        middle = row.quantile(0.5)
        assert centre[i] == middle
        assert deviation[i].item() == pytest.approx(1.4826 * (row - middle).abs().quantile(0.5).item())


def test_statistics_of_an_image(image):
    known = image[image.isfinite()].double()
    bad, least, most, mean, deviation, median = _native.image_statistics(image)
    assert (bad, least, most) == (3, known.min().item(), known.max().item())
    assert mean == pytest.approx(known.mean().item(), rel=1e-12, abs=1e-15)
    assert deviation == pytest.approx(known.std(correction=0).item())
    assert median == pytest.approx(known.quantile(0.5).item())
    assert _native.image_statistics(torch.full((2, 2), NAN)) == (4, None, None, None, None, None)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_statistics_at_the_ends_of_a_type(dtype):
    largest = torch.finfo(dtype).max
    bad, least, most, mean, deviation, median = _native.image_statistics(torch.full((3, 7), largest, dtype=dtype))
    assert (bad, least, most, mean, deviation, median) == (0, largest, largest, largest, 0.0, largest)
    both = _native.image_statistics(torch.tensor([-largest, largest], dtype=dtype))
    assert both == (0, -largest, largest, 0.0, largest, 0.0)
    row = torch.tensor([[-1.0, 0.3, 1 / 3, 2 / 3, 1.0]], dtype=dtype) * largest
    centre, deviation = _native.median_and_deviation(row)
    assert centre == row[0, 2]
    assert deviation.item() == pytest.approx(largest / 3 * 1.4826)
    keep = torch.ones(1, 4, dtype=torch.bool)
    mean = _native.clip_by_deviation(torch.tensor([[1.0, 2.0, 3.0, INF]], dtype=dtype), keep, 3.0, 5)
    assert (mean.item(), keep.tolist()) == (2.0, [[True, True, True, False]])


@pytest.mark.parametrize("dtype", ["float32", "float64", "int16"])
def test_statistics_do_not_depend_on_the_threads(dtype):
    generator = torch.Generator().manual_seed(3)
    before = _native.processors()
    try:
        for size in ((1 << 20) - 1, (1 << 20) + 1, 3 * (1 << 20) + 77):
            image = (torch.randn(size, generator=generator) * 1000).to(getattr(torch, dtype))
            found = []
            for threads in (1, 2, 3, 4):
                _native.set_threads(threads)
                found.append(_native.image_statistics(image))
            assert found.count(found[0]) == 4
            numbers = image.double().tolist()
            mean = math.fsum(numbers) / size
            assert found[0][3] == pytest.approx(mean, rel=1e-13, abs=1e-12)
            assert found[0][4] == pytest.approx(image.double().std(correction=0).item(), rel=1e-12)
    finally:
        _native.set_threads(before)


def test_a_clip_takes_out_what_is_far_away():
    row = torch.cat([torch.randn(10_000, generator=torch.Generator().manual_seed(1)), torch.tensor([50.0, -80.0, NAN])])
    keep = row.isfinite()[None]
    mean = _native.clip_by_deviation(row[None], keep, 5.0, 5)
    assert keep[0, -3:].tolist() == [False, False, False]
    assert keep[0, :-3].all()
    assert mean.item() == pytest.approx(row[:-3].double().mean().item(), abs=1e-7)
    filled = _native.kept_or(row[None], keep, mean)
    assert filled[0, -3:].tolist() == [mean.item()] * 3
    assert torch.equal(filled[0, :-3], row[:-3])


def test_room_is_a_tensor_of_its_own():
    one, other = _native.room((3, 4), "float32"), _native.room((3, 4), "float32")
    assert one.shape == (3, 4)
    assert one.dtype == torch.float32
    one.fill_(1.0)
    other.fill_(math.pi)
    assert one.sum() == 12.0


@pytest.mark.parametrize("dtype", ["uint8", "int16", "uint32", "int64", "float32", "float64"])
def test_differences_are_counted(dtype):
    dtype = getattr(torch, dtype)
    numbers = torch.arange(200_000).remainder(120).reshape(2, 1000, 100)
    one = numbers.to(dtype, copy=True)
    numbers[1, 500, 7:20] += 1
    other = numbers.to(dtype)
    assert _native.count_differences(one, other) == 13
    if dtype.is_floating_point:
        one[0, 0, :5] = other[0, 0, :5] = NAN
        assert _native.count_differences(one, other) == 13
        assert _native.count_differences(one, other, absolute=1.5) == 0
        assert _native.count_differences(one, other, relative=0.1) == (other[1, 500, 7:20] < 10).sum()
    assert _native.count_differences(one, other[:1]) is None


def test_differences_between_types_are_counted():
    whole = torch.arange(150_000).remainder(100).reshape(150, 1000)
    kinds = [torch.uint8, torch.int16, torch.uint32, torch.int64, torch.uint64, torch.float32, torch.float64]
    changed = whole.clone()
    changed[140, 3:9] += 1
    for one in kinds:
        for other in kinds:
            assert _native.count_differences(whole.to(one), changed.to(other)) == 6
    # Integers are compared as they are, and others as `float64`.
    large = torch.tensor([2**60, 2**60, -1])
    near = torch.tensor([2**60 + 1, 2**60, 2**64 - 1], dtype=torch.uint64)
    assert _native.count_differences(large, near) == 2
    assert _native.count_differences(large, torch.tensor([2.0**60, 1.0, -1.0], dtype=torch.float32)) == 1
    some = torch.tensor([1.0, NAN, 3.0])
    assert _native.count_differences(some, torch.tensor([1.1, NAN, NAN], dtype=torch.float64), absolute=0.2) == 1
    assert _native.count_differences(some, torch.tensor([1, 2, 4]), relative=0.5) == 1
    assert _native.count_differences(some, some.half()) is None


INTEGERS = [torch.uint8, torch.int8, torch.uint16, torch.int16, torch.uint32, torch.int32, torch.int64]


@pytest.mark.parametrize("dtype", INTEGERS)
@pytest.mark.parametrize("wide", [False, True])
def test_the_way_back_from_integers(dtype, wide):
    numbers = torch.arange(-900, 900, 3).reshape(2, -1).to(dtype)
    real = torch.float64 if wide or dtype == torch.int64 else torch.float32
    expected = numbers.to(real) * 0.1 + 100.0
    found = _native.scaled_back(numbers, 0.1, 100.0, wide=wide)
    assert found.dtype == real
    assert torch.equal(found, expected)
    none = int(numbers[1, 7])
    found = _native.scaled_back(numbers, 0.1, 100.0, none=none, wide=wide)
    assert torch.equal(found.isnan(), numbers == none)
    # An integer that the type does not have stands for nothing.
    assert torch.equal(_native.scaled_back(numbers, 0.1, 100.0, none=1 << 50, wide=wide), expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_the_way_back_from_a_line(image, keep, dtype):
    image = image.to(dtype)
    scale, offset = torch.tensor([0.5, 1.5, -2.0], dtype=dtype).reshape(3, 1, 1), 7.5
    found = _native.scaled_back(image, scale, offset, keep=keep)
    expected = without(image, keep) * scale + offset
    assert torch.equal(found.nan_to_num(99.0), expected.nan_to_num(99.0))
    found = _native.scaled_back(image, 2.0, scale, keep=keep, is_strict=False)
    expected = image * 2.0 + scale
    expected = expected if keep is None else torch.where(keep, expected, NAN)
    assert torch.equal(found.nan_to_num(99.0), expected.nan_to_num(99.0))
    assert found[2, 0, 0] == INF or found[2, 0, 0].isnan() and keep is not None
    assert _native.scaled_back(image, scale[:2], 0.0) is None
    assert _native.scaled_back(image, torch.ones(3, 1, 1, dtype=torch.float16), 0.0) is None
    assert _native.scaled_back(image, 1.0, 0.0, none=3) is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_inverse_variances_after_a_line(image, keep, dtype):
    ivar = torch.rand(image.shape, generator=torch.Generator().manual_seed(6)).to(dtype)
    ivar[0, 0, :3] = torch.tensor([NAN, INF, -1.0])
    is_there = without(image, keep).isfinite()
    for square in (0.01, torch.tensor([1e-3, 4.0, 1e6]).reshape(3, 1, 1)):
        found = _native.scaled_ivar(image, ivar, square, keep=keep)
        expected = torch.where(is_there, (ivar.double() * square).to(dtype), 0.0)
        assert found.dtype == dtype
        assert torch.equal(found.nan_to_num(99.0), expected.nan_to_num(99.0))
    assert _native.scaled_ivar(image, ivar[:, :5], 1.0) is None


def test_inverse_variances_after_a_curve(image, keep):
    ivar = torch.rand(image.shape, generator=torch.Generator().manual_seed(6))
    x = without(image, keep).double().requires_grad_()
    for curve, numbers, f in (
        ("root", (), lambda x: x.clamp_min(0.0).sqrt()),
        ("arcsinh", (10.0, 2.5), lambda x: (x * 10.0).arcsinh() / 2.5),
        ("log", (1000.0, 3.0, 1e-10), lambda x: (1.0 + 1000.0 * x.clamp_min(0.0)).log10() / 3.0),
        ("sinh", (3.0, 1.8), lambda x: (x * 1.8).sinh() / 3.0),
        ("power", (1000.0, 0.3), lambda x: (10.0 ** (x * 0.3) - 1.0) / 1000.0),
    ):
        (slope,) = torch.autograd.grad(f(x).nansum(), x)
        expected = torch.where(x.isfinite() & (slope > 0), ivar.double() / slope.square(), 0.0)
        found = _native.stretched_ivar(image, ivar, curve, *numbers, keep=keep)
        torch.testing.assert_close(found, expected.detach().float(), rtol=3e-7, atol=0.0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_noise(image, keep, dtype):
    generator = torch.Generator().manual_seed(6)
    x, ivar = image.to(dtype), torch.rand(image.shape, generator=generator).to(dtype)
    ivar[0, 0, :5] = torch.tensor([NAN, INF, -1.0, 0.0, 1e-38])
    noise = torch.randn(image.shape, generator=generator).to(dtype)
    found = _native.with_noise(x, ivar, noise, 0.5, keep=keep)
    is_known = without(image, keep).isfinite() & ivar.isfinite() & (ivar > 0)
    # The noise can nearly undo a number, and then what is left has the rounding of both.
    added = noise.double() * 0.5 / ivar.double().sqrt()
    error = (found.double() - (x.double() + added)).abs() / (x.double().abs() + added.abs())
    assert error[is_known].max() <= 4 * torch.finfo(dtype).eps
    assert torch.equal(found[~is_known].nan_to_num(7.0), x[~is_known].nan_to_num(7.0))
    assert _native.with_noise(x, ivar, noise[:, :5], 0.5) is None
    assert _native.with_noise(x, ivar.half(), noise, 0.5) is None


def test_numbers_that_count(image, keep):
    is_there = without(image, keep).isfinite()
    for dtype in (torch.float32, torch.float64):
        assert torch.equal(_native.valid(image.to(dtype), keep=keep), is_there)
        assert torch.equal(_native.valid(image.to(dtype), 0.5, keep=keep), is_there & (image > 0.5))
    assert _native.valid(image.half()) is None


@pytest.mark.parametrize("dtype", [*INTEGERS, torch.uint64])
def test_flags(dtype):
    flags = torch.arange(-300, 300)
    flags = flags.view(dtype) if dtype == torch.uint64 else flags.to(dtype)
    bits = 8 * dtype.itemsize
    wide = [x % (1 << bits) for x in range(-300, 300)]
    for bad, good in ((1, 0), (6, 8), ((1 << 64) - 1, 0), (1 << (bits - 1), 0), (0, 1 << (bits - 1)), (4, 4), (0, 0)):
        expected = [x & bad == 0 and x & good == good for x in wide]
        assert _native.without_flags(flags, bad, good).tolist() == expected, (bad, good)
    if bits < 64:
        assert _native.without_flags(flags, 1 << bits, 0).all()
        assert not _native.without_flags(flags, 0, 1 << bits).any()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_uncertainties(dtype):
    x = torch.tensor([4.0, 0.0, -1.0, NAN, INF, -INF, 1e-30, 1e30, 0.3], dtype=dtype)
    square = x * x
    for found, variance, answer, nothing in (
        (_native.inverse_variances(x, False), x, 1.0 / x, 0.0),
        (_native.inverse_variances(x, True), square, 1.0 / square, 0.0),
        (_native.sigmas(x, False), x, x.sqrt(), INF),
        (_native.sigmas(x, True), x, 1.0 / x.sqrt(), INF),
    ):
        assert found.dtype == dtype
        assert torch.equal(found, torch.where(variance.isfinite() & (variance > 0), answer, nothing))


@pytest.mark.parametrize("size", [(4, 900), (3, 50_000), (1, 300_000)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_statistics_with_weights(size, dtype):
    generator = torch.Generator().manual_seed(7)
    rows, weights = torch.randn(size, generator=generator), torch.rand(size, generator=generator) ** 3
    keep = torch.rand(size, generator=generator) > 0.1
    rows[0, 5], rows[0, 6], weights[0, 7], weights[0, 8], weights[0, 9] = NAN, INF, NAN, -1.0, 0.0
    rows[:, 100:200] = rows[:, 100:200].round()
    weights = weights.to(dtype)
    counts = rows.isfinite() & keep & weights.isfinite() & (weights > 0)
    parts = (0.05, 0.5, 0.95)
    found = _native.weighted_quantiles(rows, weights, parts, keep)
    assert found.shape == (3, size[0], 1)
    deviations = _native.weighted_deviations(rows, weights, found[1], keep)
    assert deviations.shape == (size[0], 1)
    for i, row in enumerate(rows):
        x, order = row[counts[i]].sort()
        w = weights[i][counts[i]][order].double()
        sums = w.cumsum(0)
        for part, medians in zip(parts, found, strict=True):
            assert medians[i, 0] == x[int((sums >= part * sums[-1]).nonzero()[0])]
        expected = ((x - found[1, i]).square() * w).sum() / sums[-1]
        assert math.isclose(deviations[i, 0], expected.sqrt(), rel_tol=1e-6)
    # Without passes it is the median, and with some, nothing far away counts any more.
    assert torch.equal(_native.weighted_clipped_medians(rows, weights, 3.0, 0, keep), found[1])
    far = torch.where(torch.arange(size[1]) % 9 == 0, 1e6, rows)
    clipped = _native.weighted_clipped_medians(far, weights, 3.0, 10, keep)
    assert (clipped - found[1]).abs().max() < 0.3
    assert _native.weighted_quantiles(rows, None, parts, keep).shape == (3, size[0], 1)
    assert _native.weighted_quantiles(rows, weights[:, 1:], parts, keep) is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("size", [0.0, 1.0, 10.0])
def test_a_quantile_at_the_end_is_the_greatest_number(dtype, size):
    generator = torch.Generator().manual_seed(9)
    rows = torch.randn(300, 1024, generator=generator)
    weights = torch.exp(size * torch.randn(rows.shape, dtype=dtype, generator=generator))
    weights *= torch.rand(rows.shape, dtype=dtype, generator=generator)
    low, almost, high = _native.weighted_quantiles(rows, weights, [0.0, 1 - 1e-15, 1.0])
    assert torch.equal(low, rows.amin(-1, keepdim=True))
    assert torch.equal(high, rows.masked_fill(weights == 0, -INF).amax(-1, keepdim=True))
    assert (almost <= high).all()


@pytest.mark.parametrize("scale", [1e-28, 1e-22, 1e-12, 1e19, 1e25])
def test_statistics_with_weights_have_the_unit_of_the_image(scale):
    generator = torch.Generator().manual_seed(10)
    rows, weights = torch.randn(2, 5000, generator=generator) + 10, torch.rand(2, 5000, generator=generator)
    rows[:, ::50] *= 100
    scaled = (rows.double() * scale).float()
    for of in (
        lambda x, unit: _native.weighted_deviations(x, weights, torch.full((2, 1), 10 * unit)),
        lambda x, unit: _native.weighted_clipped_medians(x, weights, 3.0, 5),
    ):
        torch.testing.assert_close(of(scaled, scale).double() / scale, of(rows, 1.0).double(), rtol=1e-5, atol=0.0)


def zscale_of(row, contrast, samples):
    """What IRAF does, step by step."""
    row = [x for x in row if math.isfinite(x)]
    stride = max(1, len(row) // samples)
    sample = sorted(row[::stride][:samples])
    n = len(sample)
    good, before, slope = [True] * n, n + 1, 0.0
    least, width = max(5, int(n * 0.5)), max(1, int(n * 0.01))
    for _ in range(5):
        if sum(good) >= before or sum(good) < least:
            break
        before = sum(good)
        x, y = [i for i in range(n) if good[i]], [sample[i] for i in range(n) if good[i]]
        mx, my = math.fsum(x) / len(x), math.fsum(y) / len(y)
        slope = math.fsum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
        slope /= math.fsum((a - mx) ** 2 for a in x)
        rest = [sample[i] - (my + slope * (i - mx)) for i in range(n)]
        mean = math.fsum(rest[i] for i in x) / len(x)
        limit = 2.5 * math.sqrt(math.fsum((rest[i] - mean) ** 2 for i in x) / len(x))
        far = [not good[i] or abs(rest[i]) > limit for i in range(n)]
        shift = (width - 1) // 2 + 1
        good = [not any(far[max(0, i + shift - width) : i + shift]) for i in range(n)]
    low, high = sample[0], sample[-1]
    if sum(good) >= least:
        slope = slope / contrast
        centre, median = (n - 1) // 2, (sample[(n - 1) // 2] + sample[n // 2]) / 2
        low, high = max(low, median - (centre - 1) * slope), min(high, median + (n - centre) * slope)
    return low, high


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("samples", [1000, 100, 37])
def test_limits_for_a_screen(image, keep, dtype, samples):
    # A few bright sources on a sky.
    rows = (image.to(dtype) + 100.0).reshape(3, -1)
    rows = torch.where(rows > 101.5, rows * 50.0, rows)
    found = _native.zscale(rows, 0.25, samples, None if keep is None else keep.reshape(3, -1))
    there = without(rows, None if keep is None else keep.reshape(3, -1))
    for i in range(3):
        expected = zscale_of(there[i].tolist(), 0.25, samples)
        assert [float(limit[i, 0]) for limit in found] == pytest.approx(expected, rel=1e-6)


KINDS = {
    "sky": lambda rng, n: rng.normal(100, 10, n),
    "counts": lambda rng, n: rng.integers(0, 5, n),
    "steep": lambda rng, n: rng.exponential(1000, n),
    "constant": lambda rng, n: np.full(n, 3.7),
    "two": lambda rng, n: np.where(rng.random(n) < 0.3, 1e5, rng.normal(size=n)),
    "bright": lambda rng, n: np.where(rng.random(n) < 0.02, 5000, rng.normal(100, 10, n)),
}


@pytest.mark.parametrize("kind", KINDS)
def test_clips_and_limits_are_those_of_astropy(kind):
    sigma_clip = pytest.importorskip("astropy.stats").sigma_clip
    ZScaleInterval = pytest.importorskip("astropy.visualization").ZScaleInterval

    rng = np.random.default_rng(6)
    for size in 1, 2, 4, 5, 6, 9, 10, 11, 37, 100, 999, 1000, 1001, 2500, 70_000:
        row = KINDS[kind](rng, size).astype(rng.choice(["f4", "f8"]))
        keep = torch.ones(1, size, dtype=torch.bool)
        _native.clip_by_deviation(torch.from_numpy(row)[None], keep, 3.0, 1000)
        clipped = sigma_clip(row.astype("f8"), 3, maxiters=None, cenfunc="mean", stdfunc="std")
        assert np.array_equal(keep[0], ~np.ma.getmaskarray(clipped)), size

        row[rng.random(size) < 0.1] = NAN
        if not np.isfinite(row).any():
            continue
        contrast, samples = float(rng.choice([0.1, 0.25, 1.0, 3.0])), int(rng.choice([1, 5, 7, 600, 1000]))
        found = [limit.item() for limit in _native.zscale(torch.from_numpy(row)[None], contrast, samples)]
        limits = ZScaleInterval(n_samples=samples, contrast=contrast).get_limits(row.astype("f8"))
        assert found == pytest.approx(limits, rel=1e-5, abs=1e-5 * float(np.nanmax(row))), (size, contrast, samples)


def shown(red, green, blue, q, stretch):
    """The colours after Lupton et al., one step after the other."""
    brightness = (red + green + blue) / 3
    factor = (q * brightness / stretch).arcsinh() * 0.1 / math.asinh(0.1 * q) / brightness
    colours = torch.stack([red, green, blue], -1) * torch.where(brightness > 0, factor, 0.0)[..., None]
    colours = colours.clamp_min(0.0)
    top = colours.amax(-1, keepdim=True)
    # A channel that is infinite or missing takes the others with it.
    return torch.where(brightness.isfinite()[..., None], torch.where(top > 1, colours / top, colours), NAN)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_images_with_colours(image, dtype):
    red, green, blue = image.to(dtype)
    found = _native.lupton_rgb(red, green, blue, 8.0, 0.5, -0.25)
    assert (found.shape, found.dtype) == ((700, 500, 3), dtype)
    expected = shown(red.double() + 0.25, green.double() + 0.25, blue.double() + 0.25, 8.0, 0.5)
    tolerance = 1e-7 if dtype == torch.float32 else 1e-14
    torch.testing.assert_close(found, expected.to(dtype), rtol=0.0, atol=tolerance, equal_nan=True)
    assert _native.lupton_rgb(red, green, blue[1:], 8.0, 0.5, 0.0) is None
    assert _native.lupton_rgb(red, green, blue.half(), 8.0, 0.5, 0.0) is None


@pytest.mark.parametrize("channels", [1, 3, 5])
def test_images_out_of_several_bands(channels):
    generator = torch.Generator().manual_seed(8)
    bands = torch.randn((2, channels, 90, 70), generator=generator)
    bands[0, 0, 3, 4], bands[1, 0, 5, 6] = NAN, INF
    factors, offsets = torch.rand((2, 3, channels), generator=generator).double(), torch.tensor([[0.1, 0.2, -0.3]] * 2)
    numbers = [factors.flatten().tolist(), offsets.flatten().tolist(), [0.4, 2.0], 8.0, 1.5]
    found = _native.mixed_rgb([bands], *numbers)
    assert (found.shape, found.dtype) == ((2, 90, 70, 3), torch.float32)
    apart = [band.contiguous() for band in bands.unbind(1)]
    assert torch.equal(_native.mixed_rgb(apart, *numbers), found)
    for i, stretch in enumerate((0.4, 2.0)):
        mixed = torch.einsum("rc,cij->rij", factors[i], bands[i].double()) + offsets[i][:, None, None].double()
        is_there = bands[i].isfinite().all(0)
        red, green, blue = torch.where(is_there, mixed, 0.0).clamp_min(0.0)
        linear = shown(red, green, blue, 8.0, stretch)
        grey = (linear @ torch.tensor([0.2126, 0.7152, 0.0722], dtype=torch.float64))[..., None]
        linear = (grey + 1.5 * (linear - grey)).clamp(0.0, 1.0)
        expected = torch.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
        torch.testing.assert_close(found[i], expected.float(), rtol=0.0, atol=1e-6)
        assert not found[i, 3 + 2 * i, 4 + 2 * i].any()
    assert _native.mixed_rgb([bands.double()], *numbers) is None
    with pytest.raises(ValueError, match="its own numbers"):
        _native.mixed_rgb([bands], *numbers[:2], [1.0], 8.0, 1.5)


def sky(pixels, limit=3.0, passes=5):
    """The median of the pixels that are not far away from it."""
    pixels = pixels[pixels.isfinite()]
    for _ in range(passes):
        if not pixels.numel():
            return torch.tensor(NAN)
        median = pixels.quantile(0.5)
        distances = (pixels - median).abs()
        most = distances.quantile(0.5) * 1.4826 * limit
        if most > 0:
            pixels = pixels[distances <= most]
    return pixels.quantile(0.5)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int16, torch.uint16, torch.int64, torch.float32, torch.float64])
@pytest.mark.parametrize("places", [None, [0, 3, 200, 409, 4000, 6000, 9999]])
def test_the_sky_in_tiles(image, keep, dtype, places):
    if not dtype.is_floating_point:
        image = (image.nan_to_num(0.0, 0.0, 0.0) * 20 + 100).clamp(0, 250)
    image = image.to(dtype)
    # The tiles are not of one size, and the first one has only a few pixels that count.
    rows, columns = [0, 100, 180, 700], [0, 90, 300, 500]
    counts = torch.ones(image.shape, dtype=torch.bool) if keep is None else keep.clone()
    counts[0, :100, :90] = False
    counts[0, 0, :6] = True
    looks_at = None if places is None else torch.tensor(places)
    found = _native.tile_medians(image, rows, columns, looks_at, 3.0, 5, 7, keep=counts)
    whole = _native.tile_medians(image, rows, columns, looks_at, 3.0, 5, 7, keep=counts, together=True)
    answer = torch.float64 if dtype in (torch.int64, torch.float64) else torch.float32
    assert (found.shape, found.dtype) == ((3, 3, 3), answer)
    assert (whole.shape, whole.dtype) == ((3, 1, 1), answer)
    x = without(image.to(answer), counts)
    for one, medians, median in zip(x, found, whole, strict=True):
        together = []
        for i, (top, bottom) in enumerate(itertools.pairwise(rows)):
            for j, (left, right) in enumerate(itertools.pairwise(columns)):
                tile = one[top:bottom, left:right]
                if places is not None:
                    # They are numbers in a tile that is as wide as the widest.
                    at = [divmod(place, 210) for place in places]
                    tile = torch.stack([tile[y, x] for y, x in at if y < tile.shape[0] and x < tile.shape[1]])
                together.append(tile.flatten())
                is_enough = tile.isfinite().sum() * (bottom - top) * (right - left) >= 7 * tile.numel()
                assert medians[i, j] == sky(tile) if is_enough else medians[i, j].isnan(), (i, j)
        assert median[0, 0] == sky(torch.cat(together))
    if places is None:
        assert found[0, 0, 0].isnan()


def test_tiles_that_are_not_in_the_image(image):
    with pytest.raises(ValueError, match="not in the image"):
        _native.tile_medians(image, [0, 701], [0, 500], None, 3.0, 5, 1)
    with pytest.raises(ValueError, match="not in the image"):
        _native.tile_medians(image, [0, 700], [0, 300, 200], None, 3.0, 5, 1)
    with pytest.raises(ValueError, match="one truth value for each number"):
        _native.tile_medians(image, [0, 700], [0, 500], None, 3.0, 5, 1, keep=image[0] > 0)
    assert _native.tile_medians(image.half(), [0, 700], [0, 500], None, 3.0, 5, 1) is None
    assert _native.tile_medians(image, [0], [0, 500], None, 3.0, 5, 1).shape == (3, 0, 1)
