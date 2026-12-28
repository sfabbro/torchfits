//! TFORM, which says what a column of a table holds.

use std::borrow::Cow;

use crate::cards;
use crate::errors::{Done, Fail, fail, push};
use crate::status;

pub const TBIT: i32 = 1;
pub const TBYTE: i32 = 11;
pub const TSBYTE: i32 = 12;
pub const TLOGICAL: i32 = 14;
pub const TSTRING: i32 = 16;
pub const TUSHORT: i32 = 20;
pub const TSHORT: i32 = 21;
pub const TUINT: i32 = 30;
pub const TINT: i32 = 31;
pub const TULONG: i32 = 40;
pub const TLONG: i32 = 41;
pub const TFLOAT: i32 = 42;
pub const TULONGLONG: i32 = 80;
pub const TLONGLONG: i32 = 81;
pub const TDOUBLE: i32 = 82;
pub const TCOMPLEX: i32 = 83;
pub const TDBLCOMPLEX: i32 = 163;

/// A column of a binary table. Repeat and width are what the file says, so they can be 0, negative or enormous.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binary {
    /// One of the constants here, negative for arrays of variable length.
    pub code: i32,
    pub repeat: i64,
    /// The bytes of one element, or of one string.
    pub width: i64,
}

/// Read TFORM of a binary table, as `ffbnfm` does.
pub fn binary(tform: &[u8]) -> Done<Binary> {
    let text = tidy(tform, "binary", " (ffbnfm).", " (ffbnfm).")?;
    let digits = text.iter().take_while(|c| c.is_ascii_digit()).count();
    let repeat = if digits == 0 {
        1
    } else {
        leading_integer(&text).unwrap_or(1)
    };
    let mut rest = &text[digits..];
    let is_variable = matches!(rest.first(), Some(b'P' | b'Q'));
    if is_variable {
        rest = &rest[1..];
    }
    let (code, width) = match rest.first() {
        Some(b'L') => (TLOGICAL, 1),
        Some(b'X') => (TBIT, 1),
        Some(b'B') => (TBYTE, 1),
        Some(b'S') => (TSBYTE, 1),
        Some(b'I') => (TSHORT, 2),
        Some(b'U') => (TUSHORT, 2),
        Some(b'J') => (TLONG, 4),
        Some(b'V') => (TULONG, 4),
        Some(b'K') => (TLONGLONG, 8),
        Some(b'W') => (TULONGLONG, 8),
        Some(b'E') => (TFLOAT, 4),
        Some(b'D') => (TDOUBLE, 8),
        Some(b'C') => (TCOMPLEX, 8),
        Some(b'M') => (TDBLCOMPLEX, 16),
        Some(b'A') => (TSTRING, width_of_strings(&rest[1..], repeat, is_variable)),
        _ => {
            return illegal(
                status::BAD_TFORM_DTYPE,
                "Illegal binary table TFORMn datatype",
                tform,
                " ",
            );
        }
    };
    Ok(Binary {
        code: if is_variable { -code } else { code },
        repeat,
        width,
    })
}

/// The `w` in `rAw`, a column that holds strings of `w` characters side by side. For columns of variable length it is
/// in parentheses, and says how long the longest string is.
fn width_of_strings(rest: &[u8], repeat: i64, is_variable: bool) -> i64 {
    match leading_integer(rest.strip_prefix(b"(").unwrap_or(rest)) {
        Some(width) if is_variable || width <= repeat => width,
        _ => repeat,
    }
}

/// A column of an ASCII table. Its width is positive, except that nonsense such as `F.5` makes it 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ascii {
    /// TSTRING, TSHORT, TLONG, TFLOAT or TDOUBLE, whichever holds all numbers that are so wide.
    pub code: i32,
    pub width: i64,
    pub decimals: i32,
}

/// Read TFORM of an ASCII table, as `ffasfm` does.
pub fn ascii(tform: &[u8]) -> Done<Ascii> {
    let text = tidy(tform, "ASCII", "", " (ffasfm)")?;
    let code = match text[0] {
        b'A' => TSTRING,
        b'I' => TLONG,
        b'F' | b'E' => TFLOAT,
        b'D' => TDOUBLE,
        _ => {
            return illegal(
                status::BAD_TFORM_DTYPE,
                "Illegal ASCII table TFORMn datatype",
                tform,
                "",
            );
        }
    };
    let is_real = code == TFLOAT || code == TDOUBLE;
    let sizes = if is_real {
        width_and_decimals(&text[1..])
    } else {
        width(&text[1..]).map(|width| (width, 0))
    };
    let Ok((width, decimals)) = sizes else {
        return illegal(status::BAD_TFORM, "Illegal ASCII table TFORMn code", tform, "");
    };
    let code = match text[0] {
        b'I' if width <= 4 => TSHORT,
        b'F' if width > 7 => TDOUBLE,
        b'E' if decimals > 6 => TDOUBLE,
        _ => code,
    };
    Ok(Ascii {
        code,
        // A blank has to fit behind the column.
        width: width.min(i64::MAX - 1),
        decimals: decimals as i32,
    })
}

fn width(text: &[u8]) -> Done<i64> {
    let width = cards::whole_long(text)?;
    if width > 0 {
        Ok(width)
    } else {
        Err(Fail(status::BAD_TFORM))
    }
}

/// `w` and `d` of `w.d`. CFITSIO reads both as one number, and then looks for the decimal point after one digit of `w`,
/// or after two if it is 10 or more.
fn width_and_decimals(text: &[u8]) -> Done<(i64, i64)> {
    let width = cards::real_f32(text)?;
    if width <= 0.0 {
        return Err(Fail(status::BAD_TFORM));
    }
    let width = width as i64;
    let rest = text.get(if width < 10 { 1.. } else { 2.. }).unwrap_or_default();
    let Some(rest) = rest.strip_prefix(b".") else {
        return Ok((width, 0));
    };
    let decimals = cards::whole_long(rest)?;
    if decimals < width {
        Ok((width, decimals))
    } else {
        Err(Fail(status::BAD_TFORM))
    }
}

/// How a column of an ASCII table shows numbers: with a letter of C's `printf`, and so many decimals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Print {
    pub letter: u8,
    pub decimals: usize,
}

/// Derive it from TFORM, as `ffcfmt` does. A column of strings has none, and small letters are not understood.
pub fn print(tform: &[u8]) -> Option<Print> {
    let (letter, sizes) = cards::without_blanks_at_start(tform).split_first()?;
    let mut sizes = sizes.split(|&c| c == b'.');
    if !sizes.clone().flatten().all(u8::is_ascii_digit) {
        return None;
    }
    let (_width, decimals, more) = (sizes.next(), sizes.next(), sizes.next());
    let value = |digits: &[u8]| {
        digits
            .iter()
            .fold(0usize, |n, c| n.saturating_mul(10).saturating_add((c - b'0').into()))
    };
    // C shows 6 decimals when the format does not say how many.
    let decimals = decimals.map_or(6, value);
    let print = match letter {
        b'I' => Print {
            letter: b'f',
            decimals: 0,
        },
        b'F' => Print { letter: b'f', decimals },
        b'E' | b'D' => Print { letter: b'E', decimals },
        _ => return None,
    };
    more.is_none().then_some(print)
}

/// TFORM in capitals and without the blanks before it.
fn tidy<'a>(tform: &'a [u8], table: &str, blank: &str, long: &str) -> Done<Cow<'a, [u8]>> {
    let start = tform.iter().position(|&c| c != b' ').unwrap_or(tform.len());
    let mut text = Cow::from(&tform[start..]);
    if text.iter().any(u8::is_ascii_lowercase) {
        text.to_mut().make_ascii_uppercase();
    }
    match text.len() {
        0 => fail(
            status::BAD_TFORM,
            format!("Error: {table} table TFORM code is blank{blank}"),
        ),
        1..=cards::LONGEST_VALUE => Ok(text),
        _ => fail(
            status::BAD_TFORM,
            format!("Error: {table} table TFORM code is too long{long}"),
        ),
    }
}

fn illegal<T>(status: i32, what: &str, tform: &[u8], end: &str) -> Done<T> {
    let mut message = [format!("{what}: '").as_bytes(), tform, b"'", end.as_bytes()].concat();
    message.truncate(80);
    push(message);
    Err(Fail(status))
}

/// What C's `%ld` reads: the integer at the start, or the closest one that 8 bytes can hold.
fn leading_integer(text: &[u8]) -> Option<i64> {
    let (.., after) = cards::leading_integer(text);
    (after.len() < text.len()).then(|| cards::whole_part(text))
}
