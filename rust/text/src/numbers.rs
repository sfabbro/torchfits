//! Numbers as text: the fewest digits that mean them, as Arrow writes them.

use bolide_base::arrow::bit;
use bolide_base::{DType, Error, Result};

/// What a format calls the values that have no digits.
pub struct Words {
    pub yes: &'static str,
    pub no: &'static str,
    pub nan: &'static str,
    pub infinite: &'static str,
    pub minus_infinite: &'static str,
}

/// Two digits for each number below 100.
const PAIRS: [[u8; 2]; 100] = {
    let mut pairs = [[0; 2]; 100];
    let mut i = 0;
    while i < 100 {
        pairs[i] = [b'0' + (i / 10) as u8, b'0' + (i % 10) as u8];
        i += 1;
    }
    pairs
};

/// Whether [`put`] knows the text of these numbers.
pub fn is_known(dtype: DType) -> bool {
    bolide_base::arrow::format(dtype).is_some()
}

/// Write the number at place `i` of a buffer of Arrow.
#[inline]
pub fn put(out: &mut Vec<u8>, dtype: DType, bytes: &[u8], i: usize, words: &Words) -> Result<()> {
    match dtype {
        DType::Bool => {
            let word = if bit(bytes, i) { words.yes } else { words.no };
            out.extend_from_slice(word.as_bytes());
        }
        DType::Int8 => put_signed(out, i8::from_ne_bytes(number(bytes, i)).into()),
        DType::Int16 => put_signed(out, i16::from_ne_bytes(number(bytes, i)).into()),
        DType::Int32 => put_signed(out, i32::from_ne_bytes(number(bytes, i)).into()),
        DType::Int64 => put_signed(out, i64::from_ne_bytes(number(bytes, i))),
        DType::UInt8 => put_whole(out, u8::from_ne_bytes(number(bytes, i)).into()),
        DType::UInt16 => put_whole(out, u16::from_ne_bytes(number(bytes, i)).into()),
        DType::UInt32 => put_whole(out, u32::from_ne_bytes(number(bytes, i)).into()),
        DType::UInt64 => put_whole(out, u64::from_ne_bytes(number(bytes, i))),
        DType::Float16 => put_double(out, half(u16::from_ne_bytes(number(bytes, i))), words),
        DType::Float32 => {
            let number = f32::from_ne_bytes(number(bytes, i));
            let is_usual = number == 0.0 || (1e-5..1e10).contains(&number.abs());
            put_digits(out, zmij::Buffer::new().format(number), is_usual, words);
        }
        DType::Float64 => put_double(out, f64::from_ne_bytes(number(bytes, i)), words),
        _ => return Err(Error::Internal("nobody knows the text of these numbers".into())),
    }
    Ok(())
}

#[inline]
fn number<const N: usize>(bytes: &[u8], i: usize) -> [u8; N] {
    bytes.as_chunks().0[i]
}

fn put_signed(out: &mut Vec<u8>, number: i64) {
    if number < 0 {
        out.push(b'-');
    }
    put_whole(out, number.unsigned_abs());
}

fn put_whole(out: &mut Vec<u8>, mut number: u64) {
    let mut digits = [0; 20];
    let mut from = digits.len();
    while number >= 100 {
        from -= 2;
        digits[from..from + 2].copy_from_slice(&PAIRS[(number % 100) as usize]);
        number /= 100;
    }
    if number >= 10 {
        from -= 2;
        digits[from..from + 2].copy_from_slice(&PAIRS[number as usize]);
    } else {
        from -= 1;
        digits[from] = b'0' + number as u8;
    }
    out.extend_from_slice(&digits[from..]);
}

/// The value of a number with 16 bits.
fn half(bits: u16) -> f64 {
    let (exponent, digits) = (i32::from(bits >> 10 & 31), f64::from(bits & 1023));
    let size = match exponent {
        0 => digits * 2f64.powi(-24),
        31 if digits == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        _ => (digits + 1024.0) * 2f64.powi(exponent - 25),
    };
    if bits >> 15 == 1 { -size } else { size }
}

#[inline]
fn put_double(out: &mut Vec<u8>, number: f64, words: &Words) {
    let is_usual = number == 0.0 || (1e-5..1e10).contains(&number.abs());
    put_digits(out, zmij::Buffer::new().format(number), is_usual, words);
}

/// zmij has written the digits of a number. Those from 1e-6 up to 1e10 have no exponent here, and whole ones have no
/// point. The `usual` ones begin at 1e-5, from where on zmij writes them without an exponent as well.
#[inline]
fn put_digits(out: &mut Vec<u8>, text: &str, is_usual: bool, words: &Words) {
    if is_usual {
        out.extend_from_slice(text.strip_suffix(".0").unwrap_or(text).as_bytes());
    } else {
        put_unusual(out, text, words);
    }
}

#[cold]
fn put_unusual(out: &mut Vec<u8>, text: &str, words: &Words) {
    let word = match text {
        "NaN" => Some(words.nan),
        "inf" => Some(words.infinite),
        "-inf" => Some(words.minus_infinite),
        _ => None,
    };
    if let Some(word) = word {
        return out.extend_from_slice(word.as_bytes());
    }
    let digits = text.trim_start_matches('-');
    out.extend_from_slice(&text.as_bytes()[..text.len() - digits.len()]);
    if let Some(digits) = digits.strip_suffix("e-6") {
        out.extend_from_slice(b"0.00000");
        out.extend(digits.bytes().filter(|&byte| byte != b'.'));
    } else if let (Some(point @ 2..), None) = (digits.find('.'), digits.find('e')) {
        // It is 1e10 or more, without an exponent.
        let (whole, rest) = (&digits[..point], &digits[point + 1..]);
        let digits = [whole, rest].concat();
        let digits = digits.trim_end_matches('0');
        out.extend_from_slice(&digits.as_bytes()[..1]);
        if digits.len() > 1 {
            out.push(b'.');
            out.extend_from_slice(&digits.as_bytes()[1..]);
        }
        out.extend_from_slice(b"e+");
        put_whole(out, point as u64 - 1);
    } else {
        out.extend_from_slice(digits.as_bytes());
    }
}
