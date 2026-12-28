//! Conversions between the numbers in a file and those of the caller, with scaling, missing values and overflow.
//!
//! [`write`](fn@write) is for images and binary tables, whose numbers are big-endian, [`read_text`] and [`write_text`]
//! for the fields of ASCII tables. torchfits reads all others on its own. Elements can stand next to each other or
//! `stride` bytes apart, as in the rows of a table. Both sides hold the same number of elements. If one is longer, the
//! rest of it stays as it is.
//!
//! Something always comes out, as in CFITSIO: a number that does not fit becomes the closest one that does, and the
//! answer tells about it.
//!
//! ```
//! use torchfits_compat::formats::TSHORT;
//! use torchfits_compat::numbers::{Meaning, write};
//!
//! let meaning = Meaning { scale: 0.5, zero: 100.0 };
//! let mut stored = [0; 6];
//! let overflow = write(TSHORT, &[100.5f32, 98.5, 1e9], meaning, &mut stored, 2).unwrap();
//! assert_eq!(stored, [0, 1, 0xff, 0xfd, 0x7f, 0xff]);
//! assert!(overflow);
//! ```

use bolide_pack::wide::{Work, with_wide_vectors};

use crate::cards::printf;
use crate::errors::{Done, Fail, fail, push};
use crate::formats::{Print, TBYTE, TDOUBLE, TFLOAT, TLONG, TLONGLONG, TSBYTE, TSHORT, TULONG, TUSHORT};
use crate::status;

/// The value of `tnull` in a column that has no TNULL, or BLANK in an image. torchfits knows it too.
pub const NO_BLANK: i64 = 1_234_554_321;

/// What stored numbers mean: `stored * scale + zero`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Meaning {
    pub scale: f64,
    pub zero: f64,
}

/// Fail when a number did not fit. CFITSIO does this once everything is written.
pub fn check(overflow: bool) -> Done {
    if overflow {
        let message = "Numerical overflow during type conversion while writing FITS data.";
        return fail(status::NUM_OVERFLOW, message);
    }
    Ok(())
}

/// Convert numbers to those of a file, and tell whether one did not fit. Their type is `code`: TBYTE, TSBYTE, TSHORT,
/// TUSHORT, TLONG and TULONG (which have 4 bytes there), TLONGLONG, TFLOAT or TDOUBLE. Nothing is missing here: what
/// stands for a missing value in the file has to be written on its own. Bytes between the elements stay as they are.
pub fn write<T: Number>(code: i32, values: &[T], meaning: Meaning, stored: &mut [u8], stride: usize) -> Done<bool> {
    convert(code, values, meaning, Some((stored, stride)))
}

/// Whether [`write`](fn@write) would tell that one of these numbers does not fit. This is much faster.
pub fn overflows<T: Number>(code: i32, values: &[T], meaning: Meaning) -> Done<bool> {
    convert(code, values, meaning, None)
}

/// Where converted numbers go, and how many bytes apart, if somebody wants them.
type Place<'a> = Option<(&'a mut [u8], usize)>;

fn convert<T: Number>(code: i32, values: &[T], meaning: Meaning, place: Place) -> Done<bool> {
    Ok(match code {
        TBYTE => convert_to::<u8, T>(values, meaning, place),
        TSBYTE => convert_to::<i8, T>(values, meaning, place),
        TSHORT => convert_to::<i16, T>(values, meaning, place),
        TUSHORT => convert_to::<u16, T>(values, meaning, place),
        TLONG => convert_to::<i32, T>(values, meaning, place),
        TULONG => convert_to::<u32, T>(values, meaning, place),
        TLONGLONG => convert_to::<i64, T>(values, meaning, place),
        TFLOAT => convert_to::<f32, T>(values, meaning, place),
        TDOUBLE => convert_to::<f64, T>(values, meaning, place),
        _ => return Err(Fail(status::BAD_DATATYPE)),
    })
}

fn convert_to<S, T>(values: &[T], meaning: Meaning, place: Place) -> bool
where
    S: Stored,
    T: Number + Becomes<S> + Becomes<S::Shifted>,
{
    let Meaning { scale, zero } = meaning;
    // Real numbers are rounded when they are scaled. Only into 8 bytes they are not, because doubles lack the digits.
    let shifts = !T::IS_REAL || size_of::<S>() == 8;
    if scale == 1.0 && zero == 0.0 {
        store::<S, T>(values, place, T::becomes)
    } else if scale == 1.0 && zero == S::SHIFT && shifts {
        store(values, place, |value| {
            let (shifted, overflow): (S::Shifted, bool) = value.becomes();
            (S::unshifted(shifted), overflow)
        })
    } else {
        store(values, place, |value| S::rounded((value.to_f64() - zero) / scale))
    }
}

fn store<S: Stored, T: Copy>(values: &[T], place: Place, convert: impl Fn(T) -> (S, bool)) -> bool {
    let Some((stored, stride)) = place else {
        return with_wide_vectors(Check { values, convert });
    };
    if stride == size_of::<S>() {
        return with_wide_vectors(Store {
            values,
            stored,
            convert,
        });
    }
    let mut any_overflow = false;
    for (stored, &value) in stored.chunks_mut(stride.max(1)).zip(values) {
        let (number, overflow) = convert(value);
        number.to_file(stored);
        any_overflow |= overflow;
    }
    any_overflow
}

/// Only the overflow counts.
struct Check<'a, T, F> {
    values: &'a [T],
    convert: F,
}

impl<S, T: Copy, F: Fn(T) -> (S, bool)> Work for Check<'_, T, F> {
    type Result = bool;

    #[inline(always)]
    fn run(self) -> bool {
        // To look at all of them is faster than to stop at the first one.
        let overflows = self.values.iter().map(|&value| (self.convert)(value).1);
        overflows.fold(false, |any, overflow| any | overflow)
    }
}

/// Elements side by side.
struct Store<'a, T, F> {
    values: &'a [T],
    stored: &'a mut [u8],
    convert: F,
}

impl<S: Stored, T: Copy, F: Fn(T) -> (S, bool)> Work for Store<'_, T, F> {
    type Result = bool;

    #[inline(always)]
    fn run(self) -> bool {
        let mut any_overflow = false;
        for (stored, &value) in self.stored.chunks_exact_mut(size_of::<S>()).zip(self.values) {
            let (number, overflow) = (self.convert)(value);
            number.to_file(stored);
            any_overflow |= overflow;
        }
        any_overflow
    }
}

/// The closest number of this type, and whether it is another one.
pub trait Closest<S>: Sized {
    fn closest(number: S) -> (Self, bool);
}

/// The same from the other side.
pub trait Becomes<S> {
    fn becomes(self) -> (S, bool);
}

impl<S, T: Closest<S>> Becomes<T> for S {
    fn becomes(self) -> (T, bool) {
        T::closest(self)
    }
}

/// The types that a caller can have.
pub trait Number:
    Copy
    + Default
    + PartialEq
    + Closest<u8>
    + Closest<i8>
    + Closest<i16>
    + Closest<u16>
    + Closest<i32>
    + Closest<u32>
    + Closest<i64>
    + Closest<u64>
    + Closest<f32>
    + Closest<f64>
    + Becomes<u8>
    + Becomes<i8>
    + Becomes<i16>
    + Becomes<u16>
    + Becomes<i32>
    + Becomes<u32>
    + Becomes<i64>
    + Becomes<u64>
    + Becomes<f32>
    + Becomes<f64>
{
    const IS_REAL: bool = false;
    fn to_f64(self) -> f64;
    /// Integers lose their decimals. A `f32` becomes infinite when the number is too large, except that numbers that
    /// were doubles before become the largest one instead, and count as an overflow.
    fn from_f64(number: f64, was_double: bool) -> (Self, bool);
}

/// The types that a file can have.
pub trait Stored: Number {
    /// The type with as many bits that is signed when this one is not, and the other way round. Files hold its numbers
    /// by adding `SHIFT` to theirs, which only changes the first bit.
    type Shifted: Copy;
    const SHIFT: f64;
    fn unshifted(number: Self::Shifted) -> Self;

    fn to_file(self, bytes: &mut [u8]);
    /// The closest number to one that comes out of a division.
    fn rounded(number: f64) -> (Self, bool);
}

macro_rules! integers {
    ($($t:ident, $lowest:literal, $highest:literal, $nan:expr;)*) => { $(
        impl Number for $t {
            fn to_f64(self) -> f64 {
                self as f64
            }
            fn from_f64(number: f64, _: bool) -> (Self, bool) {
                // C leaves open what NaN becomes. This is what it is on x86. It is no overflow.
                let value = if number.is_nan() { $nan } else { number as $t };
                (value, !number.is_nan() && !($lowest..=$highest).contains(&number))
            }
        }
        from_integers!($t, u8 i8 i16 u16 i32 u32 i64 u64);
        impl Closest<f32> for $t {
            fn closest(number: f32) -> (Self, bool) {
                Self::from_f64(number.into(), false)
            }
        }
        impl Closest<f64> for $t {
            fn closest(number: f64) -> (Self, bool) {
                Self::from_f64(number, true)
            }
        }
    )* };
}

macro_rules! from_integers {
    ($t:ident, $($s:ident)*) => { $(
        impl Closest<$s> for $t {
            fn closest(number: $s) -> (Self, bool) {
                // The limits of the new type, where the old one goes beyond them.
                const LOWEST: $s = if $t::MIN as i128 > $s::MIN as i128 { $t::MIN as $s } else { $s::MIN };
                const HIGHEST: $s = if ($t::MAX as i128) < $s::MAX as i128 { $t::MAX as $s } else { $s::MAX };
                let closest = number.clamp(LOWEST, HIGHEST);
                (closest as $t, closest != number)
            }
        }
    )* };
}

// The 53 bits of a double do not reach the limits of 64-bit integers, so their limits are the closest doubles inside.
integers! {
    u8, -0.49, 255.49, 0;
    i8, -128.49, 127.49, 0;
    u16, -0.49, 65535.49, 0;
    i16, -32768.49, 32767.49, 0;
    u32, -0.49, 4294967295.49, 0;
    i32, -2147483648.49, 2147483647.49, i32::MIN;
    u64, -0.49, 18446744073709549568.0, 1 << 63;
    i64, -9223372036854775808.0, 9223372036854774784.0, i64::MIN;
}

macro_rules! reals {
    ($($t:ident, $($s:ident)*;)*) => { $( $(
        impl Closest<$s> for $t {
            fn closest(number: $s) -> (Self, bool) {
                (number as $t, false)
            }
        }
    )* )* };
}

reals! {
    f32, u8 i8 i16 u16 i32 u32 i64 u64 f32 f64;
    f64, u8 i8 i16 u16 i32 u32 i64 u64 f32 f64;
}

impl Number for f32 {
    const IS_REAL: bool = true;
    fn to_f64(self) -> f64 {
        self.into()
    }
    fn from_f64(number: f64, was_double: bool) -> (Self, bool) {
        let largest = f64::from(f32::MAX);
        if was_double {
            (number.clamp(-largest, largest) as f32, number.abs() > largest)
        } else {
            (number as f32, false)
        }
    }
}

impl Number for f64 {
    const IS_REAL: bool = true;
    fn to_f64(self) -> f64 {
        self
    }
    fn from_f64(number: f64, _: bool) -> (Self, bool) {
        (number, false)
    }
}

macro_rules! stored_integers {
    ($($t:ident, $shifted:ident, $shift:literal;)*) => { $(
        impl Stored for $t {
            type Shifted = $shifted;
            const SHIFT: f64 = $shift;
            fn unshifted(number: $shifted) -> Self {
                number as $t ^ (1 << ($t::BITS - 1))
            }
            fn to_file(self, bytes: &mut [u8]) {
                if let Some(bytes) = bytes.first_chunk_mut() {
                    *bytes = self.to_be_bytes();
                }
            }
            fn rounded(number: f64) -> (Self, bool) {
                let (value, _) = Self::from_f64(number + 0.5f64.copysign(number), true);
                (value, Self::from_f64(number, true).1)
            }
        }
    )* };
}

stored_integers! {
    u8, i8, -128.0;
    i8, u8, 128.0;
    i16, u16, 32768.0;
    u16, i16, -32768.0;
    i32, u32, 2147483648.0;
    u32, i32, -2147483648.0;
    i64, u64, 9223372036854775808.0;
}

macro_rules! stored_reals {
    ($($t:ident)*) => { $(
        impl Stored for $t {
            type Shifted = Self;
            const SHIFT: f64 = f64::NAN;
            fn unshifted(number: Self) -> Self {
                number
            }
            fn to_file(self, bytes: &mut [u8]) {
                if let Some(bytes) = bytes.first_chunk_mut() {
                    *bytes = self.to_be_bytes();
                }
            }
            fn rounded(number: f64) -> (Self, bool) {
                (number as $t, false)
            }
        }
    )* };
}

stored_reals!(f32 f64);

/// What the fields of an ASCII table mean.
#[derive(Clone, Copy, Debug)]
pub struct Fields<'a> {
    /// The bytes of a field.
    pub width: usize,
    pub meaning: Meaning,
    /// What a field begins with that stands for a missing value. An empty text means that all of them are missing.
    pub blank: Option<&'a [u8]>,
    /// What a number without a decimal point is divided by.
    pub power: f64,
}

/// What there was in the fields of an ASCII table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Found {
    pub missing: bool,
    /// At least one number did not fit into its new type.
    pub overflow: bool,
}

/// Convert the fields of an ASCII table. A missing one becomes `instead`, or leaves its place in `out` as it is when
/// that is nothing.
pub fn read_text<T: Number>(
    text: &[u8],
    stride: usize,
    fields: &Fields,
    instead: Option<T>,
    out: &mut [T],
) -> Done<Found> {
    let mut found = Found::default();
    for (out, field) in out.iter_mut().zip(text.chunks(stride.max(1))) {
        let field = &field[..field.len().min(fields.width)];
        let field = &field[..field.iter().position(|&c| c == 0).unwrap_or(field.len())];
        if fields.blank.is_some_and(|blank| field.starts_with(blank)) {
            if let Some(instead) = instead {
                *out = instead;
                found.missing = true;
            }
            continue;
        }
        let Some(number) = number(field, fields.power) else {
            push("Cannot read number from ASCII table");
            let mut message = [b"Column field = ", field, b"."].concat();
            message.truncate(80);
            return fail(status::BAD_C2D, message);
        };
        let (value, overflow) = T::from_f64(number * fields.meaning.scale + fields.meaning.zero, false);
        *out = value;
        found.overflow |= overflow;
    }
    Ok(found)
}

/// The number in a field. Blanks can be anywhere, and the decimal point can be a comma. The steps are those of CFITSIO,
/// because others would round differently.
fn number(field: &[u8], power: f64) -> Option<f64> {
    let mut rest = field.iter().copied().filter(|&c| c != b' ').peekable();
    let is_digit = |c: &u8| c.is_ascii_digit();
    let is_sign = |c: &u8| b"+-".contains(c);

    let sign = if rest.next_if(is_sign) == Some(b'-') { -1.0 } else { 1.0 };
    let (mut value, mut divisor) = (0.0, power);
    while let Some(digit) = rest.next_if(is_digit) {
        value = value * 10.0 + f64::from(digit) - 48.0;
    }
    if rest.next_if(|c| b".,".contains(c)).is_some() {
        divisor = 1.0;
        while let Some(digit) = rest.next_if(is_digit) {
            value = value * 10.0 + f64::from(digit) - 48.0;
            divisor *= 10.0;
        }
    }
    let mut exponent = 0i32;
    if rest.next_if(|c| b"ED".contains(c)).is_some() {
        let is_negative = rest.next_if(is_sign) == Some(b'-');
        while let Some(digit) = rest.next_if(is_digit) {
            exponent = exponent.wrapping_mul(10).wrapping_add(i32::from(digit - b'0'));
        }
        if is_negative {
            exponent = exponent.wrapping_neg();
        }
    }
    if rest.next().is_some() {
        return None;
    }
    let number = sign * value / divisor;
    Some(if exponent == 0 {
        number
    } else {
        number * 10f64.powf(exponent.into())
    })
}

/// Write numbers into the fields of an ASCII table, which have `width` bytes, and tell whether one was too long for
/// that. Then its end is missing.
pub fn write_text<T: Number>(
    values: &[T],
    print: Print,
    meaning: Meaning,
    width: usize,
    text: &mut [u8],
    stride: usize,
) -> bool {
    let mut overflow = false;
    let Meaning { scale, zero } = meaning;
    let is_plain = scale == 1.0 && zero == 0.0;
    let mut number = String::new();
    for (field, value) in text.chunks_mut(stride.max(1)).zip(values) {
        let value = value.to_f64();
        let value = if is_plain { value } else { (value - zero) / scale };
        printf(&mut number, value, print.letter, print.decimals);
        let width = field.len().min(width);
        overflow |= number.len() > width;
        let shown = &number.as_bytes()[..number.len().min(width)];
        let (blanks, digits) = field[..width].split_at_mut(width - shown.len());
        blanks.fill(b' ');
        digits.copy_from_slice(shown);
    }
    overflow
}
