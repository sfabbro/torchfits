//! Values with a delimiter between them, as pyarrow writes them, byte for byte.

use bolide_base::arrow::{Lent, Values};
use bolide_base::{Error, Result};

use crate::numbers::{self, Words};

const WORDS: Words = Words {
    yes: "true",
    no: "false",
    nan: "nan",
    infinite: "inf",
    minus_infinite: "-inf",
};

/// Whether a line can hold a value of this column.
pub fn is_known(column: &Lent<'_>) -> bool {
    match column.values {
        Values::Numbers(dtype, _) => numbers::is_known(dtype),
        Values::Texts { .. } => true,
        _ => false,
    }
}

/// The line with the names of columns.
pub fn names(columns: &[Lent<'_>], delimiter: u8) -> Vec<u8> {
    let mut line = Vec::new();
    for column in columns {
        put_text(&mut line, column.name.as_bytes());
        line.push(delimiter);
    }
    end(&mut line);
    line
}

/// The line for a row of columns, which [`is_known`] all are.
pub fn put_row(out: &mut Vec<u8>, columns: &[Lent<'_>], row: usize, delimiter: u8) -> Result<()> {
    for column in columns {
        let i = column.first + row;
        // A value that is missing has no text at all, not even quotes.
        if !column.is_missing(i) {
            match &column.values {
                &Values::Numbers(dtype, bytes) => numbers::put(out, dtype, bytes, i, &WORDS)?,
                Values::Texts(texts) => put_text(out, texts.get(i)?),
                _ => return Err(Error::Internal("nobody knows the text of these values".into())),
            }
        }
        out.push(delimiter);
    }
    end(out);
    Ok(())
}

/// A line ends where another delimiter would be.
fn end(line: &mut [u8]) {
    if let Some(last) = line.last_mut() {
        *last = b'\n';
    }
}

/// Text in quotes. A quote in it becomes two.
fn put_text(out: &mut Vec<u8>, text: &[u8]) {
    out.push(b'"');
    let mut parts = text.split(|&byte| byte == b'"');
    out.extend_from_slice(parts.next().unwrap_or_default());
    for part in parts {
        out.extend_from_slice(b"\"\"");
        out.extend_from_slice(part);
    }
    out.push(b'"');
}
