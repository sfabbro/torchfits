//! Fields of tables that consist of text.

use bolide_base::DType;
use torchfits_compat::numbers::{self, Fields};
use torchfits_compat::{errors, status};

use super::cells::{Cells, copy};
use super::layout::{Column, Element, Meaning, Null};

/// How the text of a column becomes values.
#[derive(Clone, Debug)]
pub struct Field {
    element: Element,
    width: usize,
    /// A number without a decimal point has so many digits behind it.
    decimals: i32,
    null: Null,
    /// The scale and the zero of a column that has them.
    scale: Option<(f64, f64)>,
}

/// What the text of a number consists of, if it is like the numbers that programs write: a sign, up to 19 digits that
/// can have a decimal point among them, and an exponent, with nothing but blanks around all of it.
struct Usual<'a> {
    text: &'a [u8],
    is_negative: bool,
    /// All digits before the exponent as one number.
    digits: u64,
    /// How many of them come after the decimal point, if there is one.
    behind: Option<i32>,
    exponent: Option<i32>,
}

impl<'a> Usual<'a> {
    #[inline(always)]
    fn read(field: &'a [u8]) -> Option<Usual<'a>> {
        fn digits(text: &mut &[u8], number: &mut u64) -> usize {
            let before = text.len();
            while let [digit @ b'0'..=b'9', rest @ ..] = *text {
                *number = number.wrapping_mul(10).wrapping_add(u64::from(digit - b'0'));
                *text = rest;
            }
            before - text.len()
        }
        fn is_negative(text: &mut &[u8]) -> bool {
            if let [sign @ (b'-' | b'+'), rest @ ..] = *text {
                *text = rest;
                return *sign == b'-';
            }
            false
        }
        let text = trimmed(field);
        let mut rest = text;
        let mut out = Usual {
            text,
            is_negative: is_negative(&mut rest),
            digits: 0,
            behind: None,
            exponent: None,
        };
        let mut count = digits(&mut rest, &mut out.digits);
        if let [b'.', more @ ..] = rest {
            rest = more;
            let behind = digits(&mut rest, &mut out.digits);
            out.behind = Some(i32::try_from(behind).ok()?);
            count += behind;
        }
        if let [b'E' | b'D' | b'e' | b'd', more @ ..] = rest {
            rest = more;
            let (is_negative, mut exponent) = (is_negative(&mut rest), 0);
            if !(1..=4).contains(&digits(&mut rest, &mut exponent)) {
                return None;
            }
            let exponent = exponent as i32;
            out.exponent = Some(if is_negative { -exponent } else { exponent });
        }
        ((1..=19).contains(&count) && rest.is_empty()).then_some(out)
    }

    /// The number, if one step makes it from two that are exact, because then it is the closest one that there is.
    #[inline(always)]
    fn real(&self, decimals: i32) -> Option<f64> {
        const POWERS: [f64; 23] = [
            1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18,
            1e19, 1e20, 1e21, 1e22,
        ];
        if self.digits > 1 << f64::MANTISSA_DIGITS {
            return None;
        }
        let power = self.exponent.unwrap_or(0) - self.behind.unwrap_or(decimals);
        let digits = self.digits as f64;
        let by = *POWERS.get(power.unsigned_abs() as usize)?;
        let number = if power < 0 { digits / by } else { digits * by };
        Some(if self.is_negative { -number } else { number })
    }

    /// The same text, if this is how Rust reads it.
    #[inline(always)]
    fn text<'b>(&self, decimals: i32, room: &'b mut Vec<u8>) -> Option<&'b str> {
        if self.behind.is_none() && decimals != 0 {
            return None;
        }
        room.clear();
        room.extend(
            self.text
                .iter()
                .map(|&c| if matches!(c, b'D' | b'd') { b'E' } else { c }),
        );
        std::str::from_utf8(room).ok()
    }
}

/// A real number of a type that rounds once.
trait Real: Sized + std::str::FromStr {
    /// The number of this type that is closest to what `number` was rounded from, if that is certain.
    fn round(number: f64) -> Option<Self>;
}

impl Real for f64 {
    fn round(number: f64) -> Option<f64> {
        Some(number)
    }
}

impl Real for f32 {
    fn round(number: f64) -> Option<f32> {
        // The number before it was rounded lies on the same side of the middle between two neighbours, unless this is
        // the middle. Numbers that are too large or too small for that are rare.
        const BITS: u32 = f64::MANTISSA_DIGITS - f32::MANTISSA_DIGITS;
        let is_middle = number.to_bits() & ((1 << BITS) - 1) == 1 << (BITS - 1);
        let is_usual = (f64::from(f32::MIN_POSITIVE)..f64::from(f32::MAX)).contains(&number.abs()) || number == 0.0;
        (is_usual && !is_middle).then_some(number as f32)
    }
}

/// A number that the text of a field can stand for.
trait Number: numbers::Number + PartialEq {
    const MISSING: Self;
    /// The number in a field that looks like most of them, or None if [`Number::read`] has to find out more.
    fn usual(field: &[u8], decimals: i32, room: &mut Vec<u8>) -> Option<Self>;
    fn read(field: &[u8], decimals: i32, room: &mut Vec<u8>) -> Option<Self>;
    fn is(self, null: i64) -> bool;
    /// Whether a number became infinite for want of room in 32 bits.
    fn is_too_large(self, field: &[u8]) -> bool;
}

macro_rules! integers {
    ($($type:ty)*) => {$(
        impl Number for $type {
            const MISSING: $type = <$type>::MIN;

            #[inline(always)]
            fn usual(field: &[u8], _decimals: i32, _room: &mut Vec<u8>) -> Option<$type> {
                let number = Usual::read(field).filter(|number| number.behind.is_none() && number.exponent.is_none())?;
                let size = i64::try_from(number.digits).ok()?;
                (if number.is_negative { -size } else { size }).try_into().ok()
            }

            fn read(field: &[u8], _decimals: i32, _room: &mut Vec<u8>) -> Option<$type> {
                let field = field.trim_ascii();
                let digits = field.strip_prefix(b"-").or_else(|| field.strip_prefix(b"+")).unwrap_or(field);
                if digits.iter().all(u8::is_ascii_digit) && !digits.is_empty() {
                    return std::str::from_utf8(field).ok()?.parse().ok();
                }
                // CFITSIO also takes blanks between the digits, a decimal point and an exponent, but no small letters.
                let capital = Usual::read(field).map(|_| field.to_ascii_uppercase());
                let field = capital.as_deref().unwrap_or(field);
                let how = Fields {
                    width: field.len(),
                    meaning: numbers::Meaning { scale: 1.0, zero: 0.0 },
                    blank: None,
                    power: 1.0,
                };
                let mut number = [0];
                let found = numbers::read_text(field, field.len(), &how, None, &mut number);
                found.is_ok_and(|found| !found.overflow).then_some(number[0])
            }

            fn is(self, null: i64) -> bool {
                i64::from(self) == null
            }

            #[inline(always)]
            fn is_too_large(self, _field: &[u8]) -> bool {
                false
            }
        }
    )*};
}
integers!(i16 i32 i64);

macro_rules! reals {
    ($($type:ty)*) => {$(
        impl Number for $type {
            const MISSING: $type = <$type>::NAN;

            #[inline(always)]
            fn usual(field: &[u8], decimals: i32, room: &mut Vec<u8>) -> Option<$type> {
                let number = Usual::read(field)?;
                number
                    .real(decimals)
                    .and_then(Real::round)
                    .or_else(|| number.text(decimals, room)?.parse().ok())
            }

            fn read(field: &[u8], decimals: i32, room: &mut Vec<u8>) -> Option<$type> {
                // Rust also knows NaN and infinity, in letters of any size.
                let text = spell(field, decimals, room).map_or(trimmed(field), |()| room);
                std::str::from_utf8(text).ok()?.parse().ok()
            }

            fn is(self, _null: i64) -> bool {
                false
            }

            #[inline(always)]
            fn is_too_large(self, field: &[u8]) -> bool {
                size_of::<$type>() == 4 && self.is_infinite() && field.iter().any(u8::is_ascii_digit)
            }
        }
    )*};
}
reals!(f32 f64);

/// Write a real number the way that Rust reads it, which rounds once. CFITSIO rounds up to three times, so its last
/// digit can be another one. There can be blanks anywhere, the decimal point can be a comma, and the exponent follows
/// after E or D. The standard wants these to be capital letters, but some programs write small ones, and those only
/// count between digits.
fn spell(field: &[u8], decimals: i32, out: &mut Vec<u8>) -> Option<()> {
    out.clear();
    // A zero byte ends the text.
    let mut rest = field
        .iter()
        .copied()
        .take_while(|&c| c != 0)
        .filter(|&c| c != b' ')
        .peekable();
    if let Some(sign) = rest.next_if(|c| b"+-".contains(c)) {
        out.push(sign);
    }
    let start = out.len();
    let mut power = -i64::from(decimals);
    while let Some(digit) = rest.next_if(u8::is_ascii_digit) {
        out.push(digit);
    }
    if rest.next_if(|c| b".,".contains(c)).is_some() {
        power = 0;
        while let Some(digit) = rest.next_if(u8::is_ascii_digit) {
            out.push(digit);
            power -= 1;
        }
    }
    if let Some(letter) = rest.next_if(|c| b"EDed".contains(c)) {
        let is_negative = rest.next_if(|c| b"+-".contains(c)) == Some(b'-');
        let mut exponent = 0;
        if letter.is_ascii_lowercase() && (out.len() == start || !rest.peek().is_some_and(u8::is_ascii_digit)) {
            return None;
        }
        while let Some(digit) = rest.next_if(u8::is_ascii_digit) {
            // More digits change nothing any more.
            if exponent < 1_000_000 {
                exponent = exponent * 10 + i64::from(digit - b'0');
            }
        }
        power += if is_negative { -exponent } else { exponent };
    }
    if rest.next().is_some() {
        return None;
    }
    if out.len() == start {
        out.push(b'0');
    }
    if power != 0 {
        use std::io::Write;
        write!(out, "e{power}").ok()?;
    }
    Some(())
}

impl Field {
    pub fn new(column: &Column, decimals: i32) -> Field {
        Field {
            element: column.element,
            width: column.cell.len(),
            decimals,
            null: column.null.clone(),
            scale: match column.meaning {
                Meaning::Scaled { scale, zero } => Some((scale, zero)),
                _ => None,
            },
        }
    }

    pub fn run(&self, cells: Cells<'_>, out: &mut [u8]) -> Result<(), String> {
        match self.element {
            Element::Number(DType::Int16) => self.numbers::<i16, 2>(cells, out, i16::to_ne_bytes),
            Element::Number(DType::Int32) => self.numbers::<i32, 4>(cells, out, i32::to_ne_bytes),
            Element::Number(DType::Int64) => self.numbers::<i64, 8>(cells, out, i64::to_ne_bytes),
            // With a scale, a number becomes one of 64 bits, and has all digits of the text then.
            Element::Number(DType::Float32) if self.scale.is_none() => {
                self.numbers::<f32, 4>(cells, out, f32::to_ne_bytes)
            }
            Element::Number(_) => self.numbers::<f64, 8>(cells, out, f64::to_ne_bytes),
            _ => {
                copy_text(cells, out);
                Ok(())
            }
        }
    }

    fn numbers<T: Number, const N: usize>(
        &self,
        cells: Cells<'_>,
        out: &mut [u8],
        bytes: impl Fn(T) -> [u8; N],
    ) -> Result<(), String> {
        let mut room = Vec::new();
        let width = self.width;
        // The number, and whether it is missing.
        let mut read = |field: &[u8]| {
            if let Null::Text(null) = &self.null
                && trimmed(field) == null
            {
                return Ok((T::MISSING, true));
            }
            let number = T::usual(field, self.decimals, &mut room)
                .or_else(|| T::read(field, self.decimals, &mut room).filter(|_| ends(field)));
            let number = number.ok_or_else(|| why_not(field))?;
            if number.is_too_large(field) {
                let field = String::from_utf8_lossy(trimmed(field));
                return Err(format!("the number {field} is too large for float32"));
            }
            Ok::<_, String>((number, matches!(self.null, Null::Number(null) if number.is(null))))
        };
        let fields = cells.bytes.chunks(cells.stride).map(|row| &row[..width]);
        match self.scale {
            None => {
                for (field, out) in fields.zip(out.as_chunks_mut::<N>().0) {
                    *out = bytes(read(field)?.0);
                }
            }
            Some((scale, zero)) => {
                for (field, out) in fields.zip(out.as_chunks_mut::<8>().0) {
                    let (number, is_missing) = read(field)?;
                    let scaled = number.to_f64() * scale + zero;
                    *out = if is_missing { f64::NAN } else { scaled }.to_ne_bytes();
                }
            }
        }
        Ok(())
    }
}

/// Whether nothing but blanks follows the first zero byte, which ends the text. Anything else there means that the
/// field is damaged, and that its first digits are not the number.
fn ends(field: &[u8]) -> bool {
    let mut rest = field.iter().skip_while(|&&c| c != 0);
    rest.all(|&c| c == 0 || c == b' ')
}

fn why_not(field: &[u8]) -> String {
    errors::clear();
    let shown: String = field
        .iter()
        .map(|&c| if (b' '..=b'~').contains(&c) { c as char } else { '?' })
        .collect();
    // Only a number that is too large consists of digits.
    let digits = field.trim_ascii();
    let digits = digits
        .strip_prefix(b"-")
        .or(digits.strip_prefix(b"+"))
        .unwrap_or(digits);
    let is_number = !digits.is_empty() && digits.iter().all(u8::is_ascii_digit);
    let why = if is_number {
        status::NUM_OVERFLOW
    } else {
        status::BAD_C2D
    };
    format!("{}: '{shown}'", status::text(why))
}

/// Text without the blanks around it.
pub fn trimmed(text: &[u8]) -> &[u8] {
    let start = text.iter().position(|&c| c != b' ').unwrap_or(text.len());
    let end = text.iter().rposition(|&c| c != b' ').map_or(start, |last| last + 1);
    &text[start..end]
}

/// What somebody sees of the text in a cell. A zero byte ends it, and so do blanks if `strips`.
pub fn shown(cell: &[u8], strips: bool) -> &[u8] {
    let text = &cell[..cell.iter().position(|&c| c == 0).unwrap_or(cell.len())];
    if strips { without_blanks(text) } else { text }
}

/// Text without the blanks at its end.
pub fn without_blanks(text: &[u8]) -> &[u8] {
    let end = text.iter().rposition(|&c| c != b' ');
    &text[..end.map_or(0, |last| last + 1)]
}

/// A zero byte ends the text, and blanks follow.
fn copy_text(cells: Cells<'_>, out: &mut [u8]) {
    let size = cells.repeat;
    copy(cells, out);
    // To look at all of them at once is a lot faster, and hardly any text has a zero.
    if !out.contains(&0) {
        return;
    }
    for text in out.chunks_exact_mut(size) {
        let end = text.iter().position(|&c| c == 0).unwrap_or(size);
        text[end..].fill(b' ');
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers of all kinds as programs write them, and what comes close to that.
    fn fields() -> impl Iterator<Item = Vec<u8>> {
        let mut state = 1_u64;
        let mut next = move |below: u64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) % below
        };
        let digits = |count: u64, next: &mut dyn FnMut(u64) -> u64| -> String {
            (0..count).map(|_| (b'0' + next(10) as u8) as char).collect()
        };
        (0..300_000).map(move |_| {
            let mut text = " ".repeat(next(3) as usize);
            text += ["", "", "-", "+"][next(4) as usize];
            let most = [3, 9, 21][next(3) as usize];
            text += &digits(next(most), &mut next);
            if next(4) > 0 {
                text += ".";
                text += &digits(next(most), &mut next);
            }
            if next(2) > 0 {
                text += ["E", "D", "E+", "E-", "D+", "D-", "e", "d-"][next(8) as usize];
                let most = [2, 3, 6][next(3) as usize];
                text += &digits(next(most), &mut next);
            }
            text += &" ".repeat(next(3) as usize);
            let mut text = text.into_bytes();
            // Something that does not belong there.
            if next(8) == 0 && !text.is_empty() {
                let at = next(text.len() as u64) as usize;
                text[at] = b" ,.xe\0-E1\t"[next(10) as usize];
            }
            text
        })
    }

    #[test]
    fn usual_numbers_are_what_any_other_way_makes_of_them() {
        let mut room = Vec::new();
        let (mut whole, mut real, mut narrow) = (0, 0, 0);
        for field in fields() {
            let shown = String::from_utf8_lossy(&field);
            for decimals in [0, 3] {
                if let Some(number) = <f64 as Number>::usual(&field, decimals, &mut room) {
                    let same = <f64 as Number>::read(&field, decimals, &mut room).filter(|_| ends(&field));
                    assert_eq!(Some(number.to_bits()), same.map(f64::to_bits), "{shown:?} {decimals}");
                    real += 1;
                }
                if let Some(number) = <f32 as Number>::usual(&field, decimals, &mut room) {
                    let same = <f32 as Number>::read(&field, decimals, &mut room).filter(|_| ends(&field));
                    assert_eq!(Some(number.to_bits()), same.map(f32::to_bits), "{shown:?} {decimals}");
                    narrow += 1;
                }
            }
            macro_rules! integer {
                ($type:ty) => {
                    if let Some(number) = <$type as Number>::usual(&field, 0, &mut room) {
                        let same = <$type as Number>::read(&field, 0, &mut room).filter(|_| ends(&field));
                        assert_eq!(Some(number), same, "{shown:?}");
                        whole += 1;
                    }
                };
            }
            integer!(i16);
            integer!(i32);
            integer!(i64);
        }
        assert!(
            whole > 10_000 && real > 300_000 && narrow > 300_000,
            "{whole} {real} {narrow}"
        );
    }

    #[test]
    fn real_numbers_in_the_middle_between_two_others() {
        let mut room = Vec::new();
        // The first one lies between two numbers with 24 bits, and the others next to it. As a number with 53 bits, the
        // last two are the same as the first.
        for (text, number) in [
            ("16777217", 16777216.0),
            ("16777217.5", 16777218.0),
            ("16777219", 16777220.0),
            ("16777217.0000000001", 16777218.0),
            ("16777216.9999999999", 16777216.0),
            ("3.4028235E38", f32::MAX),
            ("3.5E38", f32::INFINITY),
            ("1E-45", 1e-45),
            ("-0", -0.0),
            // Not as the standard has them.
            ("1e5", 1e5),
            (" -1.5 d-3", -1.5e-3),
            ("16777217.0000000001d0", 16777218.0),
            ("NaN", f32::NAN),
            (" -inf ", f32::NEG_INFINITY),
            ("Infinity", f32::INFINITY),
        ] {
            let field = text.as_bytes();
            let found = <f32 as Number>::usual(field, 0, &mut room);
            let found = found.or_else(|| <f32 as Number>::read(field, 0, &mut room));
            assert_eq!(found.map(f32::to_bits), Some(f32::to_bits(number)), "{text}");
        }
    }

    #[test]
    fn whole_numbers_and_what_is_none() {
        let mut room = Vec::new();
        let mut read = |text: &str| {
            let field = text.as_bytes();
            let found = <i32 as Number>::usual(field, 0, &mut room);
            found.or_else(|| <i32 as Number>::read(field, 0, &mut room))
        };
        for (text, number) in [
            ("12", 12),
            (" 1 2 ", 12),
            ("12E2", 1200),
            (" 12e2 ", 1200),
            ("-1.2d1", -12),
            ("", 0),
            ("E", 0),
            ("12E", 12),
        ] {
            assert_eq!(read(text), Some(number), "{text}");
        }
        for text in ["nan", "inf", "0x10", "e", "1f3", "12e", "3000000000", "1,2,3"] {
            assert_eq!(read(text), None, "{text}");
        }
        for text in [
            "nano", "in f", "0x10", "1f3", "1.2.3", "1e5e5", "- -1", "e nan", "e", "3d", "-e5", "3e-",
        ] {
            let field = text.as_bytes();
            assert!(<f64 as Number>::usual(field, 0, &mut room).is_none(), "{text}");
            assert!(<f64 as Number>::read(field, 0, &mut room).is_none(), "{text}");
        }
    }
}
