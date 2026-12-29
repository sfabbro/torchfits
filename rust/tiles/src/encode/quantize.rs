//! From floats to integers, as CFITSIO quantizes them: `value = integer * scale + zero`, where the scale is a part of
//! the noise.

use bolide_pack::wide::{Work, with_wide_vectors};

use super::{Quantize, noise};
use crate::dither;

/// The integer that stands for a missing pixel, which is NaN.
pub const MISSING: i32 = -2147483647;
/// The one that stands for a pixel that is exactly 0.
const EXACT_ZERO: i32 = -2147483646;
/// So many integers from `MISSING` on stand for no other pixels.
const RESERVED: f64 = 10.0;

pub trait Float: noise::Pixel + Into<f64> {
    const LOWEST: Self;
    const HIGHEST: Self;
    /// How CFITSIO writes a missing pixel when the floats stay as they are.
    const MISSING: Self;
    /// `high - low` and `low + high`, rounded to this type.
    fn range_and_sum(low: Self, high: Self) -> (f64, f64);
}

macro_rules! float {
    ($($float:ty)*) => {$(
        impl Float for $float {
            const LOWEST: Self = <$float>::MIN;
            const HIGHEST: Self = <$float>::MAX;
            const MISSING: Self = <$float>::from_bits(!0);
            fn range_and_sum(low: Self, high: Self) -> (f64, f64) {
                ((high - low).into(), (low + high).into())
            }
        }
    )*};
}
float!(f32 f64);

/// The lowest and the highest pixel, and how many are missing.
struct Survey<'a, T>(&'a [T]);

impl<T: Float> Work for Survey<'_, T> {
    type Result = (T, T, usize);

    #[inline(always)]
    fn run(self) -> (T, T, usize) {
        // The compiler turns these into vectors. It keeps the order of a single sequence, because of -0 and NaN.
        const LANES: usize = 16;
        let (mut low, mut high, mut missing) = ([T::HIGHEST; LANES], [T::LOWEST; LANES], [0_u32; LANES]);
        let mut add = |pixels: &[T; LANES]| {
            for i in 0..LANES {
                low[i] = if pixels[i] < low[i] { pixels[i] } else { low[i] };
                high[i] = if pixels[i] > high[i] { pixels[i] } else { high[i] };
                missing[i] += u32::from(is_missing(pixels[i]));
            }
        };
        let (groups, rest) = self.0.as_chunks();
        groups.iter().for_each(&mut add);
        let mut twice = 0;
        if let Some(&last) = rest.last() {
            let mut group = [last; LANES];
            group[..rest.len()].copy_from_slice(rest);
            add(&group);
            twice = usize::from(is_missing(last)) * (LANES - rest.len());
        }
        (
            low.into_iter()
                .fold(T::HIGHEST, |low, pixel| if pixel < low { pixel } else { low }),
            high.into_iter()
                .fold(T::LOWEST, |high, pixel| if pixel > high { pixel } else { high }),
            missing.into_iter().map(|n| n as usize).sum::<usize>() - twice,
        )
    }
}

#[inline(always)]
pub fn is_missing<T: Float>(pixel: T) -> bool {
    let value: f64 = pixel.into();
    value.is_nan()
}

/// The integers of a tile.
pub struct Quantized {
    /// `scale` and `zero`. None means that the tile has to stay as it is, because it has no noise, or not enough
    /// pixels, or a range that is too large. Then there are no integers.
    pub scaling: Option<(f64, f64)>,
    pub has_missing: bool,
}

/// Fill `out` with the integers of a tile. Tiles count from 0.
pub fn quantize<T: Float>(pixels: &[T], columns: usize, how: &Quantize, tile: usize, out: &mut Vec<i32>) -> Quantized {
    let (low, high, missing) = with_wide_vectors(Survey(pixels));
    let scaling = scaling(pixels, columns, how, (low, high), missing);
    if let Some((scale, zero)) = scaling {
        out.clear();
        out.resize(pixels.len(), 0);
        let mut done = 0;
        while done < pixels.len() {
            let random = how.dither.map(|dither| dither::numbers(dither.first + tile, done));
            let end = random.map_or(pixels.len(), |random| pixels.len().min(done + random.len()));
            with_wide_vectors(Convert {
                pixels: &pixels[done..end],
                scale,
                zero,
                random,
                exact_zero: how.dither.is_some_and(|dither| dither.exact_zero),
                out: &mut out[done..end],
            });
            done = end;
        }
    }
    Quantized {
        scaling,
        has_missing: missing > 0,
    }
}

fn scaling<T: Float>(
    pixels: &[T],
    columns: usize,
    how: &Quantize,
    (low, high): (T, T),
    missing: usize,
) -> Option<(f64, f64)> {
    let (range, sum) = T::range_and_sum(low, high);
    let (low, high): (f64, f64) = (low.into(), high.into());
    let limit = f64::from(i32::MAX);
    if pixels.len() < 2 || !low.is_finite() || !high.is_finite() {
        return None;
    }
    let is_empty = missing == pixels.len();
    let (low, high, range) = if is_empty { (0.0, 1.0, 1.0) } else { (low, high, range) };
    let scale = if how.level < 0.0 {
        f64::from(-how.level)
    } else {
        let noise = match missing {
            0 => noise::estimate(pixels, columns, None),
            _ if is_empty => 1.0,
            _ => noise::estimate(pixels, columns, Some(is_missing)),
        };
        noise / if how.level == 0.0 { 4.0 } else { f64::from(how.level) }
    };
    // This is false for NaN too.
    let is_usable = scale > 0.0 && scale.is_finite();
    if !is_usable || range / scale > 2.0 * limit - RESERVED {
        return None;
    }
    let is_reserved = missing > 0 || how.dither.is_some_and(|dither| dither.exact_zero);
    let zero = if is_reserved {
        // The lowest value comes right after the reserved integers.
        low - scale * (f64::from(MISSING) + RESERVED)
    } else if range / scale < limit - RESERVED {
        // A multiple of the scale, so that quantizing the values again finds the same integers.
        let multiple = low / scale + 0.5;
        if !(-I64_LIMIT..I64_LIMIT).contains(&multiple) {
            return None;
        }
        (multiple as i64) as f64 * scale
    } else {
        sum / 2.0
    };
    // Close to the largest number that there is, a pixel would come back as an infinite one, or as none if the steps
    // between them are so large. CFITSIO loses such pixels.
    let (highest, largest): (f64, f64) = (T::HIGHEST.into(), low.abs().max((low + range).abs()));
    let can_return = largest + scale < highest && zero.is_finite() && (scale * -f64::from(i32::MIN)).is_finite();
    // `zero` is not exact, and with very small steps it is so many of them away that a pixel gets the integer of a
    // missing one, or none at all. CFITSIO loses such pixels, too. The dither moves each by half a step.
    let lowest = if is_reserved { EXACT_ZERO } else { i32::MIN };
    let has_room = (low - zero) / scale - 1.0 > lowest.into() && (high - zero) / scale <= limit;
    (can_return && has_room).then_some((scale, zero))
}

/// Integers of 64 bits are smaller.
const I64_LIMIT: f64 = 9_223_372_036_854_775_808.0;

struct Convert<'a, T> {
    pixels: &'a [T],
    scale: f64,
    zero: f64,
    /// At least one number for every pixel.
    random: Option<&'a [f32]>,
    exact_zero: bool,
    out: &'a mut [i32],
}

impl<T: Float> Work for Convert<'_, T> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        let Convert {
            pixels,
            scale,
            zero,
            random,
            exact_zero,
            out,
        } = self;
        let integer = |value: f64, number: f64| {
            let integer = rounded(number);
            let integer = if exact_zero & (value == 0.0) {
                EXACT_ZERO.into()
            } else {
                integer
            };
            let integer = if value.is_nan() { MISSING.into() } else { integer };
            // This puts the integer into the lowest bits, much faster than `as` does it, which looks after the limits.
            (integer + 1.5 * (1_u64 << 52) as f64).to_bits() as i32
        };
        if let Some(random) = random {
            for ((out, &pixel), &random) in out.iter_mut().zip(pixels).zip(random) {
                let value = pixel.into();
                *out = integer(value, (value - zero) / scale + f64::from(random) - 0.5);
            }
        } else {
            for (out, &pixel) in out.iter_mut().zip(pixels) {
                let value = pixel.into();
                *out = integer(value, (value - zero) / scale);
            }
        }
    }
}

/// Round to an integer. Numbers that do not fit into 32 bits become the lowest one, as in C on x86.
#[inline(always)]
fn rounded(number: f64) -> f64 {
    let integer = (number + 0.5_f64.copysign(number)).trunc();
    let fits = (integer >= f64::from(i32::MIN)) & (integer <= f64::from(i32::MAX));
    if fits { integer } else { i32::MIN.into() }
}

pub fn nearest(number: f64) -> i32 {
    rounded(number) as i32
}
