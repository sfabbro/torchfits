//! Rows of a VOTable: <https://www.ivoa.net/documents/VOTable/>. This is the part between `<TABLEDATA>` and its end.

use std::ops::Range;

use bolide_base::arrow::{Lent, Values};
use bolide_base::{DType, Error, Result};

use crate::numbers::{self, Words};

const WORDS: Words = Words {
    yes: "T",
    no: "F",
    nan: "NaN",
    infinite: "+Inf",
    minus_infinite: "-Inf",
};
/// 2^63 - 1.
const LARGEST: &[u8] = b"9223372036854775807";
/// What stands for a character that XML cannot hold.
const UNKNOWN: &str = "\u{fffd}";

/// Whether a cell can hold a value of this column: one number or text, or numbers in lists. Only the outermost of these
/// lists may have any length. Otherwise, nobody could tell where one of them ends, or one of several texts.
pub fn is_known(column: &Lent<'_>) -> bool {
    fn has_fixed_size(column: &Lent<'_>) -> bool {
        match &column.values {
            Values::Numbers(dtype, _) => numbers::is_known(*dtype),
            Values::Fixed { items, .. } => has_fixed_size(items),
            _ => false,
        }
    }
    match &column.values {
        Values::Texts { .. } => true,
        Values::Lists { items, .. } => has_fixed_size(items),
        _ => has_fixed_size(column),
    }
}

/// About so many values a cell of this column has.
pub fn width(column: &Lent<'_>) -> usize {
    match &column.values {
        // A column without rows can have lists of any size.
        Values::Fixed { size, items } => size.saturating_mul(width(items)),
        Values::Lists { items, .. } => {
            let mean = items.length / column.length.max(1);
            mean.saturating_mul(width(items)).saturating_add(1)
        }
        _ => 1,
    }
}

/// The line for a row of columns, which [`is_known`] all are. In a cell with several values, each one that is missing
/// gets the text in `missing` for this column. If there is none, that is an error.
pub fn put_row(out: &mut Vec<u8>, columns: &[Lent<'_>], row: usize, missing: &[Option<String>]) -> Result<()> {
    out.extend_from_slice(b"<TR>");
    for (column, missing) in columns.iter().zip(missing) {
        let i = column.first + row;
        if column.is_missing(i) && has_one_value(column) {
            out.extend_from_slice(b"<TD/>");
            continue;
        }
        out.extend_from_slice(b"<TD>");
        let begin = out.len();
        let missing = missing.as_deref();
        put_values(out, column, i..i + 1, false, &Cell { column, missing })?;
        // Every value has a space behind it.
        if out.len() > begin {
            out.pop();
        }
        out.extend_from_slice(b"</TD>");
    }
    out.extend_from_slice(b"</TR>\n");
    Ok(())
}

/// Whether nothing is left of a cell if it is missing. A cell with a fixed number of values has the text for a missing
/// one so many times.
fn has_one_value(column: &Lent<'_>) -> bool {
    match &column.values {
        Values::Fixed { size, items } => *size == 1 && has_one_value(items),
        _ => true,
    }
}

/// What the values in lists have to know about the cell that they are in.
struct Cell<'a> {
    column: &'a Lent<'a>,
    /// The text for a value that is missing.
    missing: Option<&'a str>,
}

fn put_values(
    out: &mut Vec<u8>,
    column: &Lent<'_>,
    places: Range<usize>,
    is_missing: bool,
    cell: &Cell<'_>,
) -> Result<()> {
    for i in places {
        let is_missing = is_missing || column.is_missing(i);
        match &column.values {
            Values::Fixed { size, items } => {
                let first = items.first + i * size;
                put_values(out, items, first..first + size, is_missing, cell)?;
                continue;
            }
            Values::Lists { starts, items } => {
                let places = starts.range(i, items.length)?;
                let places = items.first + places.start..items.first + places.end;
                put_values(out, items, places, is_missing, cell)?;
                continue;
            }
            _ if is_missing => {
                let text = cell.missing.ok_or_else(|| {
                    Error::Argument(format!(
                        "column '{}': a null array element of an integer column has no VOTable form without a TNULL \
                         sentinel; fill it or select other columns",
                        cell.column.name
                    ))
                })?;
                out.extend_from_slice(text.as_bytes());
            }
            &Values::Numbers(dtype, bytes) => {
                let begin = out.len();
                numbers::put(out, dtype, bytes, i, &WORDS)?;
                // The largest type of a VOTable has 64 bits with a sign.
                let text = &out[begin..];
                if dtype == DType::UInt64 && (text.len(), text) > (LARGEST.len(), LARGEST) {
                    return Err(Error::Argument(format!(
                        "column '{}': {} does not fit VOTable's 64-bit signed 'long'",
                        cell.column.name,
                        String::from_utf8_lossy(text)
                    )));
                }
            }
            Values::Texts(texts) => put_text(out, texts.get(i)?),
            Values::Others => return Err(Error::Internal("nobody knows the text of these values".into())),
        }
        out.push(b' ');
    }
    Ok(())
}

/// Text for XML. A carriage return would become a new line for whoever reads it, so it is written as a number.
fn put_text(out: &mut Vec<u8>, text: &[u8]) {
    let mut from = 0;
    for (i, &byte) in text.iter().enumerate() {
        let (instead, length) = match byte {
            b'&' => ("&amp;", 1),
            b'<' => ("&lt;", 1),
            b'>' => ("&gt;", 1),
            b'\r' => ("&#13;", 1),
            b'\t' | b'\n' => continue,
            0..b' ' => (UNKNOWN, 1),
            // U+FFFE and U+FFFF mean nothing.
            0xef if matches!(text[i..], [0xef, 0xbf, 0xbe | 0xbf, ..]) => (UNKNOWN, 3),
            _ => continue,
        };
        out.extend_from_slice(&text[from..i]);
        out.extend_from_slice(instead.as_bytes());
        from = i + length;
    }
    out.extend_from_slice(&text[from..]);
}
