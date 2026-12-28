//! New tables.

use std::collections::HashSet;

use bolide_base::{DType, Error, Result};
use torchfits_compat::file::File;
use torchfits_compat::structure::{ASCII_TBL, BINARY_TBL, RECORD};
use torchfits_compat::{formats, heap, tables};

use super::cards::{self, Header, Put, Value, check_text, fits_card};
use super::columns::{CREATE, Payload, Target, can_have};
use super::rows::{self, MOST_SHORT, Rows};
use super::{failed, set_checksums};
use crate::checksums::Sum;

/// A column of a new table.
pub struct New<'a> {
    /// TTYPE.
    pub name: String,
    /// Its values.
    pub payload: Payload<'a>,
    /// What the caller says about it.
    pub schema: Schema,
}

/// What the caller says about a column. Everything else follows from its values, which are those that the file stores,
/// whatever `scale` and `zero` say they mean. Only the formats S, U, V and W, which CFITSIO has for signed bytes and
/// unsigned integers, are for the values that a reader finds. Without a format, scale and zero, they are taken for such
/// numbers.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Schema {
    /// TFORM.
    pub format: Option<String>,
    /// TUNIT, or nothing.
    pub unit: String,
    /// What marks a missing value.
    pub null: Option<Null>,
    /// TSCAL.
    pub scale: Option<f64>,
    /// TZERO.
    pub zero: Option<f64>,
    /// TDIM.
    pub dim: String,
}

/// TNULL, which is a text in an ASCII table.
#[derive(Clone, Debug, PartialEq)]
pub enum Null {
    /// The number in a binary table.
    Number(i64),
    /// The text in an ASCII table.
    Text(String),
}

/// A format of a binary table in its parts, such as `3PJ(5)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Format {
    /// How many values a row has.
    pub repeat: usize,
    /// Whether the row says only where the values are, which is `P` or `Q`.
    pub is_array: bool,
    /// The letter of the type, in capitals.
    pub letter: u8,
}

impl Format {
    /// The parts of a format that somebody has written, in letters of any size.
    pub fn new(text: &str) -> Result<Format> {
        let text = text.trim().to_ascii_uppercase();
        let digits = text.bytes().take_while(u8::is_ascii_digit).count();
        let repeat = match &text[..digits] {
            "" => 1,
            digits => digits
                .parse()
                .map_err(|_| Error::Internal(format!("TFORM repeat count overflows long: {text}")))?,
        };
        let rest = &text.as_bytes()[digits..];
        let is_array = matches!(rest.first(), Some(b'P' | b'Q'));
        let letter = rest.get(usize::from(is_array)).copied().unwrap_or_default();
        // A repeat of 0 is not one that anybody can write.
        Ok(Format {
            repeat: repeat.max(1),
            is_array,
            letter,
        })
    }
}

/// The letters of CFITSIO for types that FITS does not have. They mean another type, and a TZERO that is added to it.
const WITH_OFFSET: [u8; 4] = *b"SUVW";

/// The letter for all numbers of a type. If they are `scaled`, a column has them as they are, and nothing is added.
fn letter(dtype: DType, is_scaled: bool) -> Result<char> {
    Ok(match dtype {
        DType::Int8 if !is_scaled => 'S',
        DType::UInt16 if !is_scaled => 'U',
        DType::UInt32 if !is_scaled => 'V',
        DType::UInt64 if !is_scaled => 'W',
        DType::Bool => 'L',
        DType::UInt8 => 'B',
        DType::Int8 | DType::Int16 => 'I',
        DType::UInt16 | DType::Int32 => 'J',
        DType::UInt32 | DType::UInt64 | DType::Int64 => 'K',
        DType::Float32 => 'E',
        DType::Float64 => 'D',
        DType::Complex64 => 'C',
        DType::Complex128 => 'M',
        _ => return Err(Error::Internal(format!("Unsupported table dtype: {}", dtype.name()))),
    })
}

fn ascii_format(dtype: DType) -> Result<&'static str> {
    let cannot = |what| {
        Err(Error::Internal(format!(
            "ASCII table writing does not support {what} columns"
        )))
    };
    Ok(match dtype {
        DType::UInt8 => "I3",
        DType::Int8 => "I4",
        DType::Int16 => "I6",
        DType::Int32 => "I11",
        DType::Int64 => "I20",
        // So many digits give every number back.
        DType::Float32 => "E16.8",
        DType::Float64 => "E24.16",
        DType::Bool => return cannot("logical (bool)"),
        DType::Complex64 | DType::Complex128 => return cannot("complex"),
        _ => return Err(Error::Internal(format!("Unsupported table dtype: {}", dtype.name()))),
    })
}

/// Make sure that a column can have this name, and that readers find the whole of it.
pub(super) fn check_name(name: &str) -> Result<()> {
    check_text(name, "table column name")?;
    let why = if name.trim_end_matches(' ').is_empty() {
        "it is empty"
    } else if !fits_card("TTYPE", name) {
        "it has more than 68 characters, with every ' counted twice"
    } else {
        return Ok(());
    };
    Err(Error::Argument(format!(
        "'{name}' cannot be the name of a column: {why}"
    )))
}

/// Readers take two names for the same one if this is the same.
pub(super) fn same_name(name: &str) -> String {
    name.trim_end_matches(' ').to_ascii_uppercase()
}

impl New<'_> {
    fn wrong<T>(&self, why: impl std::fmt::Display) -> Result<T> {
        Err(Error::Argument(format!("Column '{}': {why}", self.name)))
    }

    fn rows(&self) -> Option<usize> {
        match &self.payload {
            Payload::Numbers(from) | Payload::Logicals(from, _) => Some(from.shape().first().copied().unwrap_or(1)),
            Payload::Texts(texts) => Some(texts.count()),
            Payload::Arrays(arrays) => Some(arrays.rows()),
            &Payload::Missing(rows) => rows,
        }
    }

    /// TFORM for the values, or the one of the caller when they fit it.
    fn format(&self, is_ascii: bool) -> Result<String> {
        let wanted = self.schema.format.as_deref();
        let parts = wanted.map(Format::new).transpose()?;
        let is_scaled = self.schema.scale.is_some() || self.schema.zero.is_some();
        let unknown = |from: &str| {
            Error::Argument(format!(
                "column '{0}': cannot infer a FITS format from {from}; pass an array or schema={{'{0}': {{'format': \
                 ...}}}}",
                self.name
            ))
        };
        match &self.payload {
            Payload::Numbers(from) | Payload::Logicals(from, _) => {
                let (rows, each) = match *from.shape() {
                    [] => (1, 1),
                    [rows] => (rows, 1),
                    [rows, each] => (rows, each),
                    ref shape => {
                        let shape: Vec<_> = shape.iter().map(ToString::to_string).collect();
                        let text = format!("must be 1D or 2D, got {}D (shape {})", shape.len(), shape.join("x"));
                        return Err(Error::Internal(format!("Column '{}' {text}", self.name)));
                    }
                };
                if each == 0 {
                    let why = "zero-width vector columns are not supported: drop the column or give it at least one \
                               element";
                    let text = format!("has zero elements per row (shape ({rows}, 0)); {why}");
                    return Err(Error::Argument(format!("Column '{}' {text}", self.name)));
                }
                let (Some(wanted), Some(parts)) = (wanted, parts) else {
                    let dtype = from.dtype();
                    return if is_ascii {
                        Ok(ascii_format(dtype)?.into())
                    } else {
                        Ok(format!("{each}{}", letter(dtype, is_scaled)?))
                    };
                };
                if !is_ascii && rows > 0 && parts.repeat != each {
                    return self.wrong(format_args!(
                        "schema format '{wanted}' has {} elements per row but the data has {each}; pass a (rows, \
                         repeat) array",
                        parts.repeat
                    ));
                }
                Ok(wanted.into())
            }
            Payload::Texts(texts) => {
                texts.check(&self.name)?;
                Ok(match wanted {
                    Some(wanted) => wanted.into(),
                    None if is_ascii => format!("A{}", texts.longest().max(1)),
                    None => format!("{}A", texts.longest().max(1)),
                })
            }
            Payload::Arrays(arrays) => {
                let rows = arrays.whole();
                // An array without numbers says nothing about the others.
                let mut found = rows.iter().filter(|row| row.count() > 0).map(|row| row.dtype);
                let dtype = found.next();
                if found.any(|other| Some(other) != dtype) {
                    return Err(Error::Internal("VLA column rows must share a single dtype".into()));
                }
                match (wanted, dtype.or(rows.first().map(|row| row.dtype))) {
                    (Some(wanted), _) => Ok(wanted.into()),
                    (None, Some(dtype)) => Ok(format!("1P{}", letter(dtype, is_scaled)?)),
                    (None, None) => Err(unknown("an empty sequence")),
                }
            }
            Payload::Missing(_) => wanted.map(Into::into).ok_or_else(|| unknown("nothing but None")),
        }
    }

    /// Whether descriptors of 8 bytes are too short for one of the arrays, and how many bytes they have together.
    fn heap(&self, format: &str) -> (bool, u64) {
        let Payload::Arrays(arrays) = &self.payload else {
            return (false, 0);
        };
        let code = formats::binary(format.as_bytes()).map_or(0, |format| -format.code.abs());
        let bytes = |count: usize| heap::bytes(code, count as i64).unwrap_or(i64::MAX) as u64;
        let is_long = arrays.counts().any(|count| count as u64 > MOST_SHORT);
        (is_long, arrays.counts().map(bytes).fold(0, u64::saturating_add))
    }
}

/// Add a table to a file.
pub fn add(
    file: &mut File,
    mut columns: Vec<New<'_>>,
    header: Header<'_>,
    is_ascii: bool,
    has_checksums: bool,
    threads: usize,
) -> Result<()> {
    let Some(first) = columns.first() else {
        return Err(Error::Internal("a table needs at least one column".into()));
    };
    let Some(rows) = columns.iter().find_map(New::rows) else {
        return Err(Error::Internal(format!("column '{}' has no values", first.name)));
    };
    for column in &mut columns {
        let format = column.schema.format.as_deref().map(Format::new).transpose()?;
        if let Payload::Texts(texts) = &column.payload
            && format.is_some_and(|format| format.is_array && format.letter == b'A')
        {
            column.payload = Payload::Arrays(texts.lists());
        }
    }
    let mut table = Vec::new();
    let mut names = HashSet::new();
    let (mut is_long, mut bytes) = (false, 0u64);
    for column in &columns {
        check_name(&column.name)?;
        if !names.insert(same_name(&column.name)) {
            return column.wrong("another one has the same name, whatever the case of its letters");
        }
        check_text(&column.schema.unit, "table column unit")?;
        let format = column.format(is_ascii)?;
        if let Some(found) = column.rows().filter(|&found| found != rows) {
            let text = format!(
                "Column row count mismatch: '{}' has {found} rows, not {rows}",
                column.name
            );
            return Err(Error::Internal(text));
        }
        let (has_long, added) = column.heap(&format);
        (is_long, bytes) = (is_long | has_long, bytes.saturating_add(added));
        table.push(format);
    }
    if is_long || bytes > MOST_SHORT {
        for (format, column) in table.iter_mut().zip(&columns) {
            if let Payload::Arrays(_) = column.payload {
                *format = format.replace(['P', 'p'], "Q");
            }
        }
    }
    let formats: Vec<_> = table.iter().map(|format| Format::new(format)).collect::<Result<_>>()?;
    let table: Vec<_> = table
        .iter()
        .zip(&columns)
        .map(|(format, column)| tables::New {
            name: column.name.as_bytes(),
            format: format.as_bytes(),
            unit: Some(&column.schema.unit)
                .filter(|unit| fits_card("TUNIT", unit))
                .map_or(b"", |unit| unit.as_bytes()),
        })
        .collect();
    let cannot = |fail| failed("Failed to create table", fail);
    let kind = if is_ascii { ASCII_TBL } else { BINARY_TBL };
    let name: &[u8] = if header.is_unnamed { b"" } else { b"Table" };
    tables::create(file, kind, rows as i64, &table, name).map_err(cannot)?;
    // Not every format that can be written can be read, and nothing below works without the columns.
    file.kind().map_err(cannot)?;

    // The header comes before the rows, which would have to move when it gets longer later.
    let left = cards::put_keys(file, header)?;
    for (number, column) in (1..).zip(&columns) {
        put_schema(file, number, column)?;
    }
    cards::put_all(file, left)?;
    cards::end(file, if has_checksums { 2 } else { 0 }).map_err(cannot)?;

    let mut ready = Vec::new();
    for (index, column) in columns.into_iter().enumerate().filter(|_| rows > 0) {
        let target = Target {
            index,
            name: &column.name,
            is_stored: !WITH_OFFSET.contains(&formats[index].letter),
            what: CREATE,
        };
        ready.push(target.prepare(file, column.payload, rows)?);
    }
    let sum = has_checksums.then(Sum::default);
    let rows = Rows {
        first: 0,
        count: rows,
        are_new: true,
    };
    let heap = rows::place_arrays(file, &mut ready, rows).map_err(cannot)?;
    rows::put(file, ready, rows, heap, sum.as_ref(), threads, CREATE)?;
    let Some(sum) = sum else { return Ok(()) };
    if is_ascii {
        // The blanks that fill the last record count too.
        const FILL: [u8; RECORD as usize] = [b' '; RECORD as usize];
        let bytes = file.layout.heapstart as usize;
        sum.add(bytes, &FILL[..bytes.next_multiple_of(FILL.len()) - bytes]);
    }
    set_checksums(file, Some(sum.get()))
}

/// The cards that say what the numbers of a column mean.
fn put_schema(file: &mut File, number: usize, new: &New) -> Result<()> {
    let (schema, column) = (&new.schema, &file.columns[number - 1]);
    if let Some(Null::Number(null)) = schema.null
        && !can_have(column.tdatatype, null)
    {
        let format = String::from_utf8_lossy(column.format());
        return new.wrong(format_args!(
            "TNULL{number} = {null} is no number of its format '{format}'"
        ));
    }
    let null = schema.null.as_ref().map(|null| match null {
        &Null::Number(null) => Value::Integer(null),
        Null::Text(null) => Value::Text(null.into()),
    });
    let zero = schema.zero.map(|zero| match zero {
        // An offset for integers that `i64` does not have, with all its digits.
        9223372036854775808.0 => Value::Large("9223372036854775808".into()),
        zero if zero == (zero as i64) as f64 => Value::Integer(zero as i64),
        zero => Value::Real(zero),
    });
    let dim = Some(&schema.dim).filter(|dim| !dim.is_empty());
    // A unit that needs more than one card is not there yet.
    let unit = Some(&schema.unit).filter(|unit| !fits_card("TUNIT", unit));
    let values = [
        ("TUNIT", unit.map(|unit| Value::Text(unit.into()))),
        ("TNULL", null),
        ("TSCAL", schema.scale.map(Value::Real)),
        ("TZERO", zero),
        ("TDIM", dim.map(|dim| Value::Text(dim.into()))),
    ];
    for (name, value) in values {
        if let Some(value) = value {
            cards::put(file, &format!("{name}{number}"), &value, "", Put::Set)?;
        }
    }
    Ok(())
}
