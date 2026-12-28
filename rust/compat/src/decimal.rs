//! The decimal digits of a number, rounded exactly as C does, but only with whole numbers of 128 bits.
//!
//! That is several times as fast as the formatter of Rust, which works for all numbers. This one gives up when a number
//! is so large or so small that 128 bits are not enough. There is a table of a million rows with them otherwise.

/// `number * 10^power` as a whole number: the nearest one, and of two that are as near, the even one. It is `None` if
/// this takes more than 128 bits, or if the result needs more than 64. The sign does not count.
pub fn scaled(number: f64, power: i32) -> Option<u64> {
    let (mantissa, exponent) = parts(number);
    let ten = 10u128.checked_pow(power.unsigned_abs())?;
    let (mut above, mut below) = if power >= 0 {
        (mantissa.checked_mul(ten)?, 1)
    } else {
        (mantissa, ten)
    };
    let shift = exponent.unsigned_abs();
    let side = if exponent >= 0 { &mut above } else { &mut below };
    if side.leading_zeros() <= shift {
        return None;
    }
    *side <<= shift;
    // Most of the time, that is all there is below.
    let (whole, rest) = if below.is_power_of_two() {
        (above >> below.trailing_zeros(), above & (below - 1))
    } else {
        (above / below, above % below)
    };
    let is_up = match rest.cmp(&(below - rest)) {
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => whole % 2 == 1,
        std::cmp::Ordering::Greater => true,
    };
    u64::try_from(whole + u128::from(is_up)).ok()
}

/// The first `count` digits of a number that is not zero, as a whole number, and the power of ten of the first one.
pub fn digits(number: f64, count: usize) -> Option<(u64, i32)> {
    let last = i32::try_from(count).ok().filter(|count| (1..=18).contains(count))? - 1;
    let (mantissa, exponent) = parts(number);
    // The power of ten of the largest power of two that is not above the number. That of the number can be one more.
    let two = exponent + 127 - mantissa.leading_zeros() as i32;
    let mut ten = ((i64::from(two) * 1_292_913_986) >> 32) as i32;
    let mut digits = scaled(number, last - ten)?;
    if digits >= 10u64.pow(last as u32 + 1) {
        ten += 1;
        digits = scaled(number, last - ten)?;
    }
    Some((digits, ten))
}

/// A finite number is `mantissa * 2^exponent`, and the mantissa is odd or zero.
fn parts(number: f64) -> (u128, i32) {
    let bits = number.to_bits();
    let (fraction, exponent) = (bits & ((1 << 52) - 1), (bits >> 52 & 0x7ff) as i32);
    let (mantissa, exponent) = if exponent == 0 {
        (fraction, -1074)
    } else {
        (fraction | 1 << 52, exponent - 1075)
    };
    if mantissa == 0 {
        return (0, 0);
    }
    let zeros = mantissa.trailing_zeros();
    (u128::from(mantissa >> zeros), exponent + zeros as i32)
}

/// Add a whole number to a text, with zeros before it up to `least` digits.
pub fn push(text: &mut String, mut number: u64, least: usize) {
    let mut digits = [b'0'; 20];
    let mut start = digits.len();
    while number > 0 {
        start -= 1;
        digits[start] = b'0' + (number % 10) as u8;
        number /= 10;
    }
    let start = start.min(digits.len().saturating_sub(least));
    // They are all digits.
    text.push_str(std::str::from_utf8(&digits[start..]).unwrap_or_default());
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers of all sizes, and those that are in the middle of two results.
    fn numbers() -> impl Iterator<Item = f64> {
        let mut state = 88172645463325252u64;
        let random = std::iter::repeat_with(move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        });
        let any = random.take(200_000).enumerate().map(|(i, bits)| match i % 5 {
            0 => f64::from_bits(bits),
            1 => f64::from(f32::from_bits(bits as u32)),
            2 => (bits >> 40) as f64 / 64.0,
            3 => (bits >> 30) as f64 * 1e-5,
            _ => (bits as i32) as f64,
        });
        let special = [
            0.0,
            1.0,
            9.5,
            99.5,
            0.5,
            1.5,
            2.5,
            9.999_999_96,
            9.999_999_996,
            1e22,
            1e23,
            5e-324,
            f64::MAX,
        ];
        any.chain(special).filter(|number| number.is_finite())
    }

    #[test]
    fn digits_are_those_of_the_formatter() {
        let (mut fast, mut all) = (0, 0);
        for number in numbers().filter(|&number| number != 0.0) {
            for count in [1, 2, 8, 16, 18] {
                all += 1;
                let Some((digits, ten)) = digits(number, count) else {
                    continue;
                };
                fast += 1;
                let text = format!("{:.*e}", count - 1, number.abs());
                let (wanted, power) = text.split_once('e').unwrap();
                assert_eq!(
                    (digits.to_string(), ten.to_string()),
                    (wanted.replace('.', ""), power.to_string()),
                    "{number}"
                );
            }
        }
        assert!(fast > all / 2, "{fast} of {all}");
    }

    #[test]
    fn decimals_are_those_of_the_formatter() {
        for number in numbers() {
            for decimals in [0, 1, 4, 7] {
                let Some(scaled) = scaled(number, decimals) else {
                    continue;
                };
                let mut text = String::new();
                push(&mut text, scaled, decimals as usize + 1);
                let wanted = format!("{:.*}", decimals as usize, number.abs());
                assert_eq!(text, wanted.replace('.', ""), "{number}");
            }
        }
    }
}
