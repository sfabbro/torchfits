//! What becomes of each number by itself: lines, the question whether it counts, and uncertainties.
//!
//! All functions put their answers in another slice of the same length, and panic if it has another one.

use std::ops::BitAnd;

use bolide_pack::wide::{Work, with_wide_vectors};

use crate::each;
use crate::math::{not_above, not_below};
use crate::statistics::{Number, PIECE, Partial, Real};

/// `(x - offset) / scale`, where `x` is brought between the limits first.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Line<T> {
    pub limits: [T; 2],
    pub offset: T,
    pub scale: T,
}

/// What a line makes of these numbers, computed in their type, and NaN for those that are missing.
pub fn scale<T: Real>(numbers: Partial<'_, T>, out: &mut [T], line: Line<T>) {
    let Line { limits, offset, scale } = line;
    map(
        numbers,
        out,
        #[inline(always)]
        move |x, is_there| {
            let y = (not_above(not_below(x, limits[0]), limits[1]) - offset) / scale;
            if is_there & x.is_finite() { y } else { T::NAN }
        },
    );
}

/// The way back, `x * scale + offset`. That is also how files keep real numbers as integers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Back<T, R> {
    pub scale: R,
    pub offset: R,
    /// A number that stands for none.
    pub none: Option<T>,
    /// Whether infinity counts as missing, as in the rest of this crate. If not, it is a number like others.
    pub is_strict: bool,
}

/// What the way back makes of these numbers, computed in the type of the answers, and NaN for those that are missing.
pub fn scale_back<T: Number, R: Real>(numbers: Partial<'_, T>, out: &mut [R], line: Back<T, R>) {
    let Back { scale, offset, .. } = line;
    let (has_none, none, takes_all) = (line.none.is_some(), line.none, !line.is_strict);
    let Some(none) = none.or(numbers.numbers.first().copied()) else {
        return;
    };
    map(
        numbers,
        out,
        #[inline(always)]
        move |x, is_there| {
            let y = R::of_number(x) * scale + offset;
            let is_there = is_there & !(has_none & (x == none)) & (takes_all | x.is_finite());
            if is_there { y } else { R::NAN }
        },
    );
}

/// Which numbers are there and greater than `above`: 1 for those, and 0 for the others.
pub fn mark<T: Number>(numbers: Partial<'_, T>, above: Option<T>, out: &mut [u8]) {
    if let Some(least) = above {
        map(
            numbers,
            out,
            #[inline(always)]
            move |x, is_there| u8::from(is_there & x.is_finite() & (x > least)),
        );
    } else {
        map(
            numbers,
            out,
            #[inline(always)]
            |x, is_there| u8::from(is_there & x.is_finite()),
        );
    }
}

/// Adds noise that is as large as the inverse variances say: `x + noise * scale / sqrt(variance)`. A number that is
/// missing stays as it is, and so does one about whose variance nothing is known.
pub fn add_noise<T: Real>(numbers: Partial<'_, T>, variances: &[T], noise: &[T], scale: T, out: &mut [T]) {
    assert_eq!(numbers.len(), noise.len());
    let parts = variances.chunks(PIECE).zip(noise.chunks(PIECE));
    let parts = parts.map(|(variances, noise)| variances.iter().copied().zip(noise.iter().copied()));
    assert!(numbers.len() == variances.len() && numbers.len() == out.len());
    each(
        numbers.pieces().zip(out.chunks_mut(PIECE)).zip(parts),
        |((numbers, out), others)| {
            with_wide_vectors(Map::new(
                numbers,
                others,
                out,
                #[inline(always)]
                move |x: T, is_there, (variance, noise): (T, T)| {
                    let sigma = T::of(1.0) / variance.sqrt() * scale;
                    let is_known = is_there & x.is_finite() & says_something(variance);
                    if is_known { x + noise * sigma } else { x }
                },
            ));
        },
    );
}

/// Integers whose bits have a meaning of their own.
pub trait Flags: Number + BitAnd<Output = Self> {
    fn bits(self) -> u64;
    /// The same bits, without those that this type has no room for.
    fn of_bits(bits: u64) -> Self;
}

macro_rules! flags {
    ($($type:ty as $unsigned:ty),*) => {$(
        impl Flags for $type {
            fn bits(self) -> u64 {
                (self as $unsigned).into()
            }
            fn of_bits(bits: u64) -> $type {
                bits as $type
            }
        }
    )*};
}
flags!(
    u8 as u8, i8 as u8, u16 as u16, i16 as u16, u32 as u32, i32 as u32, u64 as u64, i64 as u64
);

/// Which numbers have none of the bits `without` and all of the bits `with`: 1 for those, and 0 for the others.
pub fn mark_flags<T: Flags>(numbers: &[T], without: u64, with: u64, out: &mut [u8]) {
    let is_possible = without & with == 0 && T::of_bits(with).bits() == with;
    if !is_possible {
        return out.fill(0);
    }
    let (looked_at, wanted) = (T::of_bits(without | with), T::of_bits(with));
    map(
        Partial::new(numbers, None),
        out,
        #[inline(always)]
        move |x, _| u8::from(x & looked_at == wanted),
    );
}

/// The inverse variances for these variances, or for the sigmas whose squares they are. A variance that is not finite
/// or not greater than 0 says nothing about its number, and its inverse is 0.
pub fn inverse_variances<T: Real>(numbers: &[T], are_sigmas: bool, out: &mut [T]) {
    let nothing = T::of(0.0);
    map(
        Partial::new(numbers, None),
        out,
        #[inline(always)]
        move |x, _| {
            let variance = if are_sigmas { x * x } else { x };
            let inverse = T::of(1.0) / variance;
            if says_something(variance) { inverse } else { nothing }
        },
    );
}

/// The sigmas for these variances, or for the variances whose inverse they are. For one that says nothing, it is
/// infinity.
pub fn sigmas<T: Real>(numbers: &[T], are_inverse: bool, out: &mut [T]) {
    let nothing = T::of(f64::INFINITY);
    let numbers = Partial::new(numbers, None);
    if are_inverse {
        map(
            numbers,
            out,
            #[inline(always)]
            move |x, _| {
                let sigma = T::of(1.0) / x.sqrt();
                if says_something(x) { sigma } else { nothing }
            },
        );
    } else {
        map(
            numbers,
            out,
            #[inline(always)]
            move |x, _| {
                let sigma = x.sqrt();
                if says_something(x) { sigma } else { nothing }
            },
        );
    }
}

#[inline(always)]
fn says_something<T: Real>(variance: T) -> bool {
    variance.is_finite() & (variance > T::of(0.0))
}

/// The inverse variances of numbers that somebody has multiplied, where `square` is the square of the inverse factor.
/// It is computed in 64 bits. For a number that is missing, nothing is known.
pub fn scale_inverse_variances<T: Number, W: Real>(
    numbers: Partial<'_, T>,
    variances: &[W],
    out: &mut [W],
    square: f64,
) {
    map_both(
        numbers,
        variances,
        out,
        #[inline(always)]
        move |_, variance| W::of(variance.to_f64() * square),
    );
}

/// `f` of each number and of its inverse variance, and 0 for a number that is missing.
pub(crate) fn map_both<T: Number, W: Real>(
    numbers: Partial<'_, T>,
    variances: &[W],
    out: &mut [W],
    f: impl Fn(T, W) -> W + Copy + Send + Sync,
) {
    assert!(numbers.len() == variances.len() && numbers.len() == out.len());
    let parts = variances.chunks(PIECE).zip(out.chunks_mut(PIECE));
    each(numbers.pieces().zip(parts), |(numbers, (variances, out))| {
        with_wide_vectors(Map::new(
            numbers,
            variances.iter(),
            out,
            #[inline(always)]
            move |x: T, is_there, variance: &W| {
                let y = f(x, *variance);
                if is_there & x.is_finite() { y } else { W::of(0.0) }
            },
        ));
    });
}

/// `f` of each number and whether it is to keep.
pub(crate) fn map<T: Number, R: Send>(
    numbers: Partial<'_, T>,
    out: &mut [R],
    f: impl Fn(T, bool) -> R + Copy + Send + Sync,
) {
    assert_eq!(numbers.len(), out.len());
    each(numbers.pieces().zip(out.chunks_mut(PIECE)), |(numbers, out)| {
        let others = std::iter::repeat_n((), out.len());
        with_wide_vectors(Map::new(
            numbers,
            others,
            out,
            #[inline(always)]
            move |x, is_there, ()| f(x, is_there),
        ));
    });
}

struct Map<'a, T, I, R, F> {
    numbers: Partial<'a, T>,
    others: I,
    out: &'a mut [R],
    f: F,
}

impl<'a, T: Number, I: Iterator, R, F: Fn(T, bool, I::Item) -> R> Map<'a, T, I, R, F> {
    fn new(numbers: Partial<'a, T>, others: I, out: &'a mut [R], f: F) -> Map<'a, T, I, R, F> {
        Map {
            numbers,
            others,
            out,
            f,
        }
    }
}

impl<T: Number, I: Iterator, R, F: Fn(T, bool, I::Item) -> R> Work for Map<'_, T, I, R, F> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        let all = self.out.iter_mut().zip(self.numbers.numbers).zip(self.others);
        if let Some(keep) = self.numbers.keep {
            for (((out, &x), other), &keep) in all.zip(keep) {
                *out = (self.f)(x, keep != 0, other);
            }
        } else {
            for ((out, &x), other) in all {
                *out = (self.f)(x, true, other);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_brings_numbers_between_limits() {
        let numbers = [f64::NAN, -9.0, 1.0, 5.0, 40.0, f64::INFINITY, 2.0];
        let line = Line {
            limits: [0.0, 10.0],
            offset: 1.0,
            scale: 4.0,
        };
        let mut out = [7.0; 7];
        scale(Partial::new(&numbers, Some(&[1, 1, 1, 1, 1, 1, 0])), &mut out, line);
        assert_eq!(out[1..5], [-0.25, 0.0, 1.0, 2.25]);
        assert!(out[0].is_nan() && out[5].is_nan() && out[6].is_nan());
    }

    #[test]
    fn a_line_back_leaves_out_what_stands_for_none() {
        let mut out = [7.0_f64; 5];
        let line = Back {
            scale: 0.5,
            offset: 100.0,
            none: Some(-32768_i16),
            is_strict: true,
        };
        scale_back(
            Partial::new(&[4, -32768, 0, 32767, 8], Some(&[1, 1, 1, 1, 0])),
            &mut out,
            line,
        );
        assert_eq!([out[0], out[2], out[3]], [102.0, 100.0, 16483.5]);
        assert!(out[1].is_nan() && out[4].is_nan());
        let mut out = [7.0_f32; 3];
        for is_strict in [true, false] {
            let line = Back {
                scale: 2.0,
                offset: 1.0,
                none: None,
                is_strict,
            };
            scale_back(Partial::new(&[f32::INFINITY, f32::NAN, 3.0], None), &mut out, line);
            assert!(out[2] == 7.0 && out[1].is_nan() && out[0].is_nan() == is_strict);
            assert!(is_strict || out[0] == f32::INFINITY);
        }
        // Integers become the nearest number, and large ones keep all their digits in 64 bits.
        let mut out = [0.0_f64; 1];
        let line = Back {
            scale: 1.0,
            offset: 0.0,
            none: None,
            is_strict: true,
        };
        scale_back(Partial::new(&[(1_i64 << 53) - 1], None), &mut out, line);
        assert_eq!(out, [9_007_199_254_740_991.0]);
        scale_back(
            Partial::new(&[] as &[i32], None),
            &mut [] as &mut [f32],
            Back {
                scale: 1.0,
                offset: 0.0,
                none: None,
                is_strict: true,
            },
        );
    }

    #[test]
    fn numbers_that_count_are_marked() {
        let numbers = [1.0_f32, f32::NAN, 0.0, f32::INFINITY, -2.0, 3.0];
        let mut out = [9; 6];
        mark(Partial::new(&numbers, None), None, &mut out);
        assert_eq!(out, [1, 0, 1, 0, 1, 1]);
        mark(Partial::new(&numbers, Some(&[1, 1, 1, 1, 1, 0])), Some(0.0), &mut out);
        assert_eq!(out, [1, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn flags_are_bits_of_the_type() {
        let mut out = [9; 4];
        mark_flags(&[0_i16, 1, -32768, 5], u64::MAX, 0, &mut out);
        assert_eq!(out, [1, 0, 0, 0]);
        mark_flags(&[0_i16, 1, -32768, 5], 1 << 15, 0, &mut out);
        assert_eq!(out, [1, 1, 0, 1]);
        // The sign does not go on into bits that the type does not have.
        mark_flags(&[0_i16, 1, -32768, 5], 1 << 16, 0, &mut out);
        assert_eq!(out, [1; 4]);
        mark_flags(&[0_i16, 1, -32768, 5], 0, 1 << 16, &mut out);
        assert_eq!(out, [0; 4]);
        mark_flags(&[0_u32, 1, 4, 5], 1, 4, &mut out);
        assert_eq!(out, [0, 0, 1, 0]);
        mark_flags(&[0_u32, 1, 4, 5], 4, 4, &mut out);
        assert_eq!(out, [0; 4]);
    }

    #[test]
    fn uncertainties_that_say_nothing() {
        let numbers = [4.0_f32, 0.0, -1.0, f32::NAN, f32::INFINITY, 1e-30];
        let mut out = [9.0; 6];
        inverse_variances(&numbers, false, &mut out);
        assert_eq!(out, [0.25, 0.0, 0.0, 0.0, 0.0, 1e30]);
        // The square of the last sigma is too small for its type.
        inverse_variances(&numbers, true, &mut out);
        assert_eq!(out, [0.0625, 0.0, 1.0, 0.0, 0.0, 0.0]);
        const INF: f32 = f32::INFINITY;
        sigmas(&numbers, false, &mut out);
        assert_eq!(out, [2.0, INF, INF, INF, INF, 1e-15]);
        sigmas(&numbers, true, &mut out);
        assert_eq!(out[..5], [0.5, INF, INF, INF, INF]);
        assert!((out[5] / 1e15 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn inverse_variances_follow_a_factor() {
        let mut out = [9.0_f32; 4];
        let numbers = Partial::new(&[1.0_f32, f32::NAN, 2.0, 3.0], Some(&[1, 1, 0, 1]));
        scale_inverse_variances(numbers, &[2.0, 3.0, 4.0, f32::INFINITY], &mut out, 0.25);
        assert_eq!(out, [0.5, 0.0, 0.0, f32::INFINITY]);
    }
}
