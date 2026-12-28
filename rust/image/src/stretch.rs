//! Curves that make faint things visible next to bright ones.
//!
//! They are computed in 64 bits, because a factor can make a number of 32 bits too large, and then rounded once.

use bolide_pack::wide::{Work, with_widest_vectors};

use crate::each;
use crate::math::{arcsinh, exp, ln, not_above, not_below, sinh};
use crate::pixels::map_both;
use crate::statistics::{PIECE, Partial};

/// What becomes of a pixel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Curve {
    /// `arcsinh(x * factor) / norm`
    Arcsinh { factor: f64, norm: f64 },
    /// `log10(1 + x * factor) / norm`, where `x` and the number in the brackets are no less than 0 and `least`.
    Log { factor: f64, least: f64, norm: f64 },
    /// `(10^(x * norm) - 1) / factor`, the way back from `Log`, but no more than the largest number of `f32`.
    Power { factor: f64, norm: f64 },
    /// The square root, or 0 for a number below 0.
    Root,
    /// `sinh(x * norm) / factor`, the way back from `Arcsinh`.
    Sinh { factor: f64, norm: f64 },
}

/// Put what becomes of these numbers in the other slice, which has the same length, and NaN for those that are missing.
///
/// # Panics
/// If the lengths differ.
pub fn stretch(numbers: Partial<'_, f32>, out: &mut [f32], curve: Curve) {
    assert_eq!(numbers.len(), out.len());
    each(numbers.pieces().zip(out.chunks_mut(PIECE)), |(numbers, out)| {
        with_widest_vectors(Piece { numbers, out, curve });
    });
}

struct Piece<'a> {
    numbers: Partial<'a, f32>,
    out: &'a mut [f32],
    curve: Curve,
}

impl Work for Piece<'_> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        match self.curve {
            Curve::Arcsinh { factor, norm } => self.map(|x| (arcsinh(f64::from(x) * factor) / norm) as f32),
            Curve::Log { factor, least, norm } => {
                let norm = norm * std::f64::consts::LN_10;
                self.map(|x| {
                    let inner = 1.0 + factor * not_below(f64::from(x), 0.0);
                    (ln(not_below(inner, least)) / norm) as f32
                });
            }
            Curve::Power { factor, norm } => {
                let norm = norm * std::f64::consts::LN_10;
                self.map(|x| not_above((power(f64::from(x) * norm) - 1.0) / factor, f32::MAX.into()) as f32);
            }
            Curve::Root => self.map(|x| not_below(x, 0.0).sqrt()),
            Curve::Sinh { factor, norm } => self.map(|x| (sinh(f64::from(x) * norm) / factor) as f32),
        }
    }
}

/// The power of e, also to a number that is far from 0. It is very large then, or very small.
#[inline(always)]
fn power(x: f64) -> f64 {
    exp(not_above(not_below(x, -700.0), 700.0))
}

impl Piece<'_> {
    #[inline(always)]
    fn map(self, f: impl Fn(f32) -> f32) {
        self.numbers.put(self.out, f);
    }
}

/// What becomes of the inverse variances of numbers that go through a curve, in another slice of the same length. Each
/// of them is divided by the square of the slope that the curve has there. Nothing is known about a number that is
/// missing, or that is at a place where the curve is flat, so it gets a 0.
///
/// # Panics
/// If the lengths differ.
pub fn stretch_inverse_variances(numbers: Partial<'_, f32>, variances: &[f32], out: &mut [f32], curve: Curve) {
    match curve {
        Curve::Arcsinh { factor, norm } => map_both(
            numbers,
            variances,
            out,
            #[inline(always)]
            move |x, variance| {
                let size = f64::from(x) * factor;
                let width = norm / factor;
                let answer = f64::from(variance) * (width * width) * (1.0 + size * size);
                // So far away, `f32` has no slope but 0.
                let is_flat = size * size > f64::from(f32::MAX);
                if is_flat { 0.0 } else { answer as f32 }
            },
        ),
        Curve::Log { factor, norm, .. } => map_both(
            numbers,
            variances,
            out,
            #[inline(always)]
            move |x, variance| {
                let width = (1.0 + f64::from(x) * factor) * (norm * std::f64::consts::LN_10 / factor);
                let answer = f64::from(variance) * (width * width);
                if x > 0.0 { answer as f32 } else { 0.0 }
            },
        ),
        Curve::Power { factor, norm } => map_both(
            numbers,
            variances,
            out,
            #[inline(always)]
            move |x, variance| {
                let norm = norm * std::f64::consts::LN_10;
                let width = factor / (norm * power(f64::from(x) * norm));
                (f64::from(variance) * (width * width)) as f32
            },
        ),
        Curve::Root => map_both(
            numbers,
            variances,
            out,
            #[inline(always)]
            move |x, variance| {
                let answer = f64::from(variance) * 4.0 * f64::from(not_below(x, f32::MIN_POSITIVE));
                if x > 0.0 { answer as f32 } else { 0.0 }
            },
        ),
        Curve::Sinh { factor, norm } => map_both(
            numbers,
            variances,
            out,
            #[inline(always)]
            move |x, variance| {
                let height = sinh(f64::from(x) * norm);
                let width = factor / norm;
                (f64::from(variance) * (width * width) / (1.0 + height * height)) as f32
            },
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers of all sizes, and both signs.
    fn many() -> Vec<f32> {
        let mut state = 5_u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f32::from_bits(state ^ state >> 15)
        };
        let special = [
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::MAX,
            f32::MIN_POSITIVE,
        ];
        (0..300_000).map(|_| next()).chain(special).collect()
    }

    fn compare(curve: Curve, expected: impl Fn(f64) -> f64) {
        let numbers = many();
        let mut out = vec![0.0; numbers.len()];
        stretch(Partial::new(&numbers, None), &mut out, curve);
        for (&x, &found) in numbers.iter().zip(&out) {
            let expected = expected(f64::from(x)) as f32;
            assert!(
                found == expected || found.is_nan() && !x.is_finite(),
                "{curve:?} of {x:e}: {found:e}, not {expected:e}"
            );
        }
    }

    #[test]
    fn curves_are_those_of_the_standard_library() {
        for factor in [1.0, 0.1, 1e3] {
            // With a simple number here, many results would be right between two numbers of 32 bits.
            let norm = 7.0_f64.asinh();
            compare(Curve::Arcsinh { factor, norm }, |x| (x * factor).asinh() / norm);
            let least = 1e-9;
            compare(Curve::Log { factor, least, norm }, |x| {
                (1.0 + factor * x.max(0.0)).max(least).log10() / norm
            });
        }
        compare(Curve::Root, |x| x.max(0.0).sqrt());
        let (factor, norm) = (3.0, 7.0_f64.asinh());
        compare(Curve::Sinh { factor, norm }, |x| (x * norm).sinh() / factor);
        let most = f64::from(f32::MAX);
        compare(Curve::Power { factor, norm }, |x| {
            ((10_f64.powf(x * norm) - 1.0) / factor).min(most)
        });
    }

    #[test]
    fn inverse_variances_follow_the_slope() {
        let numbers = [-2.0, -1e-3, 0.0, 1e-3, 0.5, 2.0, 700.0, f32::NAN, 1.0, 1e30];
        let keep = [1, 1, 1, 1, 1, 1, 1, 1, 0, 1];
        let variances = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 1e10];
        let (factor, norm, least) = (3.0, 2.5, 1e-9);
        for (curve, slope) in [
            (
                Curve::Arcsinh { factor, norm },
                &(|x: f64| factor / (1.0 + (x * factor).powi(2)).sqrt() / norm) as &dyn Fn(f64) -> f64,
            ),
            (Curve::Log { factor, least, norm }, &|x| {
                if x > 0.0 {
                    factor / ((1.0 + x * factor) * 10_f64.ln() * norm)
                } else {
                    0.0
                }
            }),
            (Curve::Power { factor, norm }, &|x| {
                10_f64.powf(x * norm) * 10_f64.ln() * norm / factor
            }),
            (Curve::Root, &|x| if x > 0.0 { 0.5 / x.sqrt() } else { 0.0 }),
            (Curve::Sinh { factor, norm }, &|x| (x * norm).cosh() * norm / factor),
        ] {
            let mut out = [9.0_f32; 10];
            stretch_inverse_variances(Partial::new(&numbers, Some(&keep)), &variances, &mut out, curve);
            for i in 0..7 {
                let slope = slope(f64::from(numbers[i]));
                let expected = if slope > 0.0 {
                    f64::from(variances[i]) / (slope * slope)
                } else {
                    0.0
                };
                let found = f64::from(out[i]);
                assert!(
                    (found - expected).abs() <= 1e-6 * expected,
                    "{curve:?}: {found}, not {expected}"
                );
            }
            // One is not a number, and one is not to keep. There is no room for the last answer, or for the slope
            // there.
            assert_eq!(out[7..9], [0.0, 0.0], "{curve:?}");
            let is_steep = matches!(curve, Curve::Log { .. } | Curve::Root);
            assert_eq!(out[9], if is_steep { f32::INFINITY } else { 0.0 }, "{curve:?}");
        }
    }
}
