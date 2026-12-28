//! Functions of real numbers that the compiler can compute for several numbers at a time.
//!
//! Those of the standard library call the C library for one number after the other. These have no calls, no branches
//! and no tables. They calculate in 64 bits and are wrong by no more than a few in the last place, so an answer that is
//! rounded to 32 bits is hardly ever another one than that of the exact number.

/// The larger one of both, without the care that `f64::max` takes of NaN.
#[inline(always)]
pub fn not_below<T: PartialOrd>(x: T, least: T) -> T {
    if x < least { least } else { x }
}

/// The smaller one of both. NaN stays NaN.
#[inline(always)]
pub fn not_above<T: PartialOrd>(x: T, most: T) -> T {
    if x > most { most } else { x }
}

/// Of a finite number.
#[inline(always)]
pub fn arcsinh(x: f64) -> f64 {
    // There is no square of larger numbers, and the 1 does not matter for them: the answer is ln(2x).
    const LARGE: f64 = 1e150;
    let size = x.abs();
    let square = size * size;
    // arcsinh(x) = ln(1 + rest), without the loss that the usual formula has near 0.
    let rest = size + square / (1.0 + (1.0 + square).sqrt());
    let sum = 1.0 + rest;
    // The digits of a small number that the sum has no room for. Those of a large one do not matter for the logarithm.
    let lost = if rest < 1.0 { rest - (sum - 1.0) } else { 0.0 };
    let is_large = size > LARGE;
    let answer = ln(if is_large { size } else { sum }) + if is_large { std::f64::consts::LN_2 } else { lost };
    answer.copysign(x)
}

/// Of any number. It is infinity from 700 on, which is far too much for 32 bits.
#[inline(always)]
pub fn sinh(x: f64) -> f64 {
    let size = x.abs();
    // The difference of two powers has few digits near 0, and few terms of the series are enough there.
    let z = size * size;
    let terms = [
        1_307_674_368_000.0,
        6_227_020_800.0,
        39_916_800.0,
        362_880.0,
        5_040.0,
        120.0,
        6.0,
    ];
    let mut sum = 1.0 / 355_687_428_096_000.0;
    for term in terms {
        sum = sum * z + 1.0 / term;
    }
    let power = exp(not_above(size, 700.0));
    let far = (power - 1.0 / power) * if size > 700.0 { f64::INFINITY } else { 0.5 };
    let answer = if size < 1.0 { size + size * z * sum } else { far };
    answer.copysign(x)
}

/// The power of e to a number between -700 and 700. The way and the constants are those of fdlibm.
#[inline(always)]
pub fn exp(x: f64) -> f64 {
    const LN_2: [f64; 2] = [6.931_471_803_691_238e-1, 1.908_214_929_270_587_7e-10];
    const EVEN: [f64; 5] = [
        1.666_666_666_666_660_2e-1,
        -2.777_777_777_701_559_3e-3,
        6.613_756_321_437_934e-5,
        -1.653_390_220_546_525_2e-6,
        4.138_136_797_057_238_5e-8,
    ];
    // Its last bits are a whole number if one adds something that is much smaller.
    const WHOLE: f64 = 6_755_399_441_055_744.0;
    // x = turns * ln(2) + r, with r between -ln(2)/2 and ln(2)/2
    let shifted = x * std::f64::consts::LOG2_E + WHOLE;
    let turns = shifted - WHOLE;
    let (high, low) = (x - turns * LN_2[0], turns * LN_2[1]);
    let r = high - low;
    let z = r * r;
    let c = r - z * (EVEN[0] + z * (EVEN[1] + z * (EVEN[2] + z * (EVEN[3] + z * EVEN[4]))));
    let power = 1.0 - ((low - (r * c) / (2.0 - c)) - high);
    // 2^turns, by the bits of the exponent.
    f64::from_bits(power.to_bits().wrapping_add(shifted.to_bits() << 52))
}

/// The natural logarithm of a number that is greater than 0, finite, and not so small that it has fewer digits than
/// others. It is wrong by no more than one in the last place.
///
/// It has no branches and no tables, so the compiler can do several at a time. The constants are those of fdlibm.
#[inline(always)]
pub fn ln(x: f64) -> f64 {
    const LN_2: [f64; 2] = [6.931_471_803_691_238e-1, 1.908_214_929_270_587_7e-10];
    const ODD: [f64; 7] = [
        6.666_666_666_666_735e-1,
        3.999_999_999_940_942e-1,
        2.857_142_874_366_239e-1,
        2.222_219_843_214_978_4e-1,
        1.818_357_216_161_805e-1,
        1.531_383_769_920_937_3e-1,
        1.479_819_860_511_658_6e-1,
    ];
    // The bits of sqrt(1/2), and of an exponent that keeps the difference above 0.
    const LEAST: u64 = 0x3fe6_a09e_667f_3bcd;
    const ABOVE: u64 = 1024;
    // x = 2^exponent * (1 + f), with 1 + f between sqrt(1/2) and sqrt(2)
    let turns = x.to_bits().wrapping_sub(LEAST).wrapping_add(ABOVE << 52) >> 52;
    let f = f64::from_bits(x.to_bits().wrapping_sub(turns.wrapping_sub(ABOVE) << 52)) - 1.0;
    // An integer below 2^52 as a float, by its bits: there is no instruction for that before AVX-512.
    let shifted = f64::from_bits(turns | 0x4330_0000_0000_0000);
    let exponent = shifted - (4_503_599_627_370_496.0 + ABOVE as f64);

    let s = f / (2.0 + f);
    let z = s * s;
    let w = z * z;
    let one = w * (ODD[1] + w * (ODD[3] + w * ODD[5]));
    let other = z * (ODD[0] + w * (ODD[2] + w * (ODD[4] + w * ODD[6])));
    let half = 0.5 * f * f;
    exponent * LN_2[0] - ((half - (s * (half + (one + other)) + exponent * LN_2[1])) - f)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How many numbers of 64 bits are between two of them.
    fn distance(a: f64, b: f64) -> u64 {
        (a.to_bits() as i64).abs_diff(b.to_bits() as i64)
    }

    #[test]
    fn a_logarithm_is_wrong_by_one_in_the_last_place_at_most() {
        for i in 1..200_000 {
            for x in [
                f64::from(i) * 1e-5,
                1.0 + f64::from(i) * 1e-12,
                f64::from(i) * 1e300,
                f64::from(i) * 1e-300,
            ] {
                assert!(distance(ln(x), x.ln()) <= 1, "{x:e}: {:e}", ln(x));
            }
        }
    }

    #[test]
    fn a_power_is_wrong_by_one_in_the_last_place_at_most() {
        for i in -200_000..=200_000 {
            for x in [f64::from(i) * 0.0035, f64::from(i) * 1e-6, f64::from(i) * 1e-14] {
                assert!(distance(exp(x), x.exp()) <= 1, "{x:e}: {:e}", exp(x));
            }
        }
    }

    #[test]
    fn hyperbolic_functions_are_right_for_all_sizes() {
        for i in -100_000..=100_000 {
            for size in [1e-300, 1e-12, 1e-5, 1e-3, 0.00699, 1e-2, 1e145, 1e300] {
                let x = f64::from(i) * size;
                assert!(distance(arcsinh(x), x.asinh()) <= 8, "{x:e}: {:e}", arcsinh(x));
                assert!(
                    distance(sinh(x), x.sinh()) <= 8 || x.abs() > 700.0,
                    "{x:e}: {:e}, not {:e}",
                    sinh(x),
                    x.sinh()
                );
            }
        }
        assert!(sinh(700.5) == f64::INFINITY && sinh(f64::NEG_INFINITY) == f64::NEG_INFINITY);
        assert!(sinh(f64::NAN).is_nan());
    }
}
