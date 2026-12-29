//! Where the values of a table are, and how the bytes in the file become values.

use std::ops::Range;
use std::sync::Arc;

use bolide_base::direct::Direct;
use bolide_base::{DType, Error, Result};
use torchfits_compat::cards::{self, Card};
use torchfits_compat::errors::Done;
use torchfits_compat::formats::{
    TBIT, TBYTE, TCOMPLEX, TDBLCOMPLEX, TDOUBLE, TFLOAT, TINT, TLOGICAL, TLONG, TLONGLONG, TSBYTE, TSHORT, TSTRING,
    TUINT, TULONG, TULONGLONG, TUSHORT,
};
use torchfits_compat::{formats, structure};

use super::packed::Packed;
use crate::about;
use crate::fits::{CUT_OFF, Hdu, Kind};

/// The table in an HDU.
pub struct Table {
    /// How many there are.
    pub rows: usize,
    /// Bytes from one row to the next.
    pub row: usize,
    /// Where the rows are in the file, and where the heap is, which holds the arrays of variable length.
    pub data: Range<u64>,
    /// The heap, which is empty for most tables.
    pub heap: Range<u64>,
    /// Reads of the rows that go past the page cache.
    pub direct: Direct,
    /// Whether the rows are text.
    pub is_text: bool,
    /// The columns, in the order of the file.
    pub columns: Vec<Column>,
    /// How the file has it, if it is compressed. Then there are no rows and no heap in the file.
    pub packed: Option<Packed>,
}

/// What the header says about a column.
#[derive(Clone, Debug)]
pub struct Column {
    /// What users call it. See [`about::columns`].
    pub name: String,
    /// The bytes that it has in each row.
    pub cell: Range<usize>,
    /// How many values a row has. An array of variable length counts as one.
    pub repeat: usize,
    /// What one value is.
    pub element: Element,
    /// How a row has its values.
    pub form: Form,
    /// What the numbers mean.
    pub meaning: Meaning,
    /// How many characters each text has if a cell has several, as TDIM or a format such as `15A5` says. Each of them has
    /// its own end.
    pub split: Option<usize>,
    /// What marks a missing value.
    pub null: Null,
    /// Why nobody can say what its numbers mean.
    pub trouble: Option<String>,
}

/// What one value is in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Element {
    /// Eight of them make a byte, the first one in its highest bit.
    Bit,
    /// `T` or `F`.
    Logical,
    /// One byte of a string.
    Character,
    /// A number of this type, with its highest byte first.
    Number(DType),
}

/// How a row has its values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    /// As bytes in the row itself.
    Binary,
    /// They are in the heap. The row says how many they are, and where, as two numbers of 8 bytes, or else 4. If the
    /// cell has no bytes, there are no values.
    Array {
        /// Whether the two numbers have 8 bytes each.
        is_long: bool,
    },
    /// As text. If a number has no decimal point, it belongs in front of so many digits.
    Text {
        /// What the format says behind the point, such as 2 for `F8.2`.
        decimals: i32,
    },
}

/// What the numbers in the file mean.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Meaning {
    /// What they are.
    Themselves,
    /// The same bits, but for the first one, are a number of this type.
    Shifted(DType),
    /// `number * scale + zero`.
    Scaled {
        /// TSCAL.
        scale: f64,
        /// TZERO.
        zero: f64,
    },
}

/// What marks a missing value.
#[derive(Clone, Debug, PartialEq)]
pub enum Null {
    /// Nothing. A float can still be NaN.
    None,
    /// This number, as it is in the file.
    Number(i64),
    /// This text, apart from the blanks around it.
    Text(Vec<u8>),
}

/// What a missing value has become in the array that somebody gets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Missing {
    /// This number of an array of integers.
    Integer(i128),
    /// NaN in an array of floats.
    NaN,
}

impl Element {
    /// The type of the numbers in the file, or of those that they become.
    pub fn dtype(self) -> DType {
        match self {
            Element::Bit | Element::Logical => DType::Bool,
            Element::Character => DType::UInt8,
            Element::Number(dtype) => dtype,
        }
    }

    /// Bytes for so many values in the file.
    pub fn bytes(self, count: usize) -> Option<usize> {
        match self {
            Element::Bit => Some(count.div_ceil(8)),
            _ => count.checked_mul(self.dtype().size()),
        }
    }

    fn from_code(code: i32) -> Option<Element> {
        let number = match code {
            TBIT => return Some(Element::Bit),
            TLOGICAL => return Some(Element::Logical),
            TSTRING => return Some(Element::Character),
            TBYTE => DType::UInt8,
            TSBYTE => DType::Int8,
            TSHORT => DType::Int16,
            TUSHORT => DType::UInt16,
            TINT | TLONG => DType::Int32,
            TUINT | TULONG => DType::UInt32,
            TLONGLONG => DType::Int64,
            TULONGLONG => DType::UInt64,
            TFLOAT => DType::Float32,
            TDOUBLE => DType::Float64,
            TCOMPLEX => DType::Complex64,
            TDBLCOMPLEX => DType::Complex128,
            _ => return None,
        };
        Some(Element::Number(number))
    }
}

impl Column {
    /// Whether anybody can say what the numbers mean.
    pub fn check(&self) -> Result<()> {
        self.trouble
            .as_ref()
            .map_or(Ok(()), |why| Err(Error::Argument(why.clone())))
    }

    /// The type of its values.
    pub fn dtype(&self) -> DType {
        match (self.element, self.meaning) {
            (_, Meaning::Shifted(dtype)) => dtype,
            (Element::Number(dtype @ (DType::Complex64 | DType::Complex128)), _) => dtype,
            (Element::Number(_), Meaning::Scaled { .. }) => DType::Float64,
            _ => self.element.dtype(),
        }
    }

    /// Whether each row has a number of values that is its own.
    pub fn is_ragged(&self) -> bool {
        matches!(self.form, Form::Array { .. })
    }

    /// The shape of the values in `rows` rows, unless it is ragged. Text has an axis for its characters, and so have
    /// other columns with several values in a row.
    pub fn shape(&self, rows: usize) -> Vec<usize> {
        if self.repeat == 1 && self.element != Element::Character {
            vec![rows]
        } else {
            vec![rows, self.repeat]
        }
    }

    /// What a missing value has become, if there can be any.
    pub fn missing(&self) -> Option<Missing> {
        let Element::Number(dtype) = self.element else {
            return None;
        };
        let is_real = matches!(dtype, DType::Float32 | DType::Float64);
        match (&self.null, self.meaning) {
            (Null::None, _) => None,
            (_, Meaning::Scaled { .. }) => Some(Missing::NaN),
            (Null::Text(_), _) if is_real => Some(Missing::NaN),
            (Null::Text(_), _) => Some(Missing::Integer(range(dtype).0)),
            (&Null::Number(null), Meaning::Themselves) => Some(Missing::Integer(null.into())),
            (&Null::Number(null), Meaning::Shifted(to)) => {
                Some(Missing::Integer(i128::from(null) - range(dtype).0 + range(to).0))
            }
        }
    }
}

/// The smallest and the largest integer of a type.
pub fn range(dtype: DType) -> (i128, i128) {
    match dtype {
        DType::Bool => (0, 1),
        DType::UInt8 => (0, u8::MAX.into()),
        DType::Int8 => (i8::MIN.into(), i8::MAX.into()),
        DType::UInt16 => (0, u16::MAX.into()),
        DType::Int16 => (i16::MIN.into(), i16::MAX.into()),
        DType::UInt32 => (0, u32::MAX.into()),
        DType::Int32 => (i32::MIN.into(), i32::MAX.into()),
        DType::UInt64 => (0, u64::MAX.into()),
        _ => (i64::MIN.into(), i64::MAX.into()),
    }
}

/// The cards that say what the numbers of a column mean. The first one of each kind counts.
#[derive(Clone, Copy, Default)]
struct Cards<'a> {
    scale: Option<&'a Card>,
    zero: Option<&'a Card>,
    null: Option<&'a Card>,
}

fn cards_of(hdu: &Hdu) -> Vec<Cards<'_>> {
    let mut all = vec![Cards::default(); hdu.columns.len()];
    for card in hdu.header.cards() {
        if !matches!(&card[..5], b"TSCAL" | b"TZERO" | b"TNULL") {
            continue;
        }
        if let Some(cards) = about::number_in_name(card).and_then(|number| all.get_mut(number - 1)) {
            let place = match card[1] {
                b'S' => &mut cards.scale,
                b'Z' => &mut cards.zero,
                _ => &mut cards.null,
            };
            place.get_or_insert(card);
        }
    }
    all
}

fn value<T>(card: Option<&Card>, read: impl Fn(&[u8]) -> Done<T>) -> Option<T> {
    let (value, _) = cards::parse(cards::text(card?)).ok()?;
    read(&value).ok()
}

fn wrong(what: impl std::fmt::Display) -> Error {
    Error::File(format!("Invalid table geometry{what}"))
}

impl Table {
    /// Understand the header of a table in a source with so many bytes.
    pub fn new(hdu: &Hdu, size: u64) -> Result<Table> {
        // The first HDU of most files with tables is an image without pixels, and counts as a table without columns.
        if hdu.kind == Kind::Image && hdu.axes.is_empty() {
            let nothing = hdu.data.start..hdu.data.start;
            return Ok(Table {
                rows: 0,
                row: 0,
                data: nothing.clone(),
                heap: nothing,
                direct: Direct::default(),
                is_text: false,
                columns: Vec::new(),
                packed: None,
            });
        }
        let is_text = hdu.kind == Kind::AsciiTable;
        let count = |n: i64, what: &str| usize::try_from(n).map_err(|_| wrong(format_args!(": {what} {n}")));
        let (rows, row) = (count(hdu.rows, "NAXIS2")?, count(hdu.row, "NAXIS1")?);
        let columns = columns_of(hdu)?;
        let end = columns.iter().map(|column| column.cell.end).max().unwrap_or(0);
        if end > row {
            return Err(wrong(format_args!(
                ": aggregate column storage {end} exceeds NAXIS1 {row}"
            )));
        }

        let table = rows.checked_mul(row).ok_or_else(|| wrong(": table extent"))? as u64;
        let more = if is_text { Some(0) } else { hdu.integer(b"PCOUNT") };
        let more = more
            .and_then(|more| u64::try_from(more).ok())
            .ok_or_else(|| wrong(": PCOUNT"))?;
        let start = hdu.data.start;
        let end = table.checked_add(more).and_then(|all| all.checked_add(start));
        let end = end.ok_or_else(|| wrong(": HDU data extent"))?;
        if end > size {
            return Err(wrong(format_args!(
                ": {CUT_OFF} data through offset {end} but the file holds only {size} bytes"
            )));
        }
        let heap = u64::try_from(hdu.heap).ok().and_then(|heap| heap.checked_add(start));
        let last = hdu.data.end.min(size).max(end);
        let heap = match heap.filter(|heap| (start + table..=last).contains(heap)) {
            // CFITSIO does not count a gap before the heap when it writes there. All of the HDU can belong to the heap
            // then.
            Some(heap) if heap > start + table => heap..heap.saturating_add(more).min(last).max(end),
            Some(heap) => heap..end,
            // Where nothing can be, no array has any values, and all others are damaged.
            None => end..end,
        };
        Ok(Table {
            rows,
            row,
            data: start..start + table,
            heap,
            direct: Direct::new(start..start + table),
            is_text,
            columns,
            packed: None,
        })
    }

    /// The table that an HDU holds in compressed tiles. `plain` describes it.
    pub fn unpacked(hdu: &Hdu, plain: Arc<Hdu>, size: u64) -> Result<Table> {
        let packed = Packed::new(hdu, plain.clone(), size)?;
        let nothing = hdu.data.start..hdu.data.start;
        let table = Table {
            rows: usize::try_from(plain.rows).map_err(|_| wrong(": NAXIS2"))?,
            row: usize::try_from(plain.row).map_err(|_| wrong(": NAXIS1"))?,
            data: nothing.clone(),
            heap: nothing,
            direct: Direct::default(),
            is_text: false,
            columns: columns_of(&plain)?,
            packed: None,
        };
        packed.check(&table)?;
        Ok(Table {
            packed: Some(packed),
            ..table
        })
    }

    /// The columns with these names, or all of them. A name that comes twice counts once.
    pub fn find(&self, names: Option<&[String]>) -> Result<Vec<usize>> {
        let Some(names) = names else {
            return Ok((0..self.columns.len()).collect());
        };
        let mut found = Vec::with_capacity(names.len());
        for name in names {
            let index = self.index(name)?;
            if !found.contains(&index) {
                found.push(index);
            }
        }
        Ok(found)
    }

    /// The number of the column with this name. If there is none, the error lists those that the table has.
    pub fn index(&self, name: &str) -> Result<usize> {
        let found = self.columns.iter().position(|column| column.name == name);
        found.ok_or_else(|| {
            let all: Vec<_> = self.columns.iter().map(|column| &column.name[..]).collect();
            Error::Argument(format!(
                "Column not found: {name}. Available columns: {}",
                all.join(", ")
            ))
        })
    }

    /// About how much memory this takes.
    pub fn memory(&self) -> usize {
        size_of::<Table>() + self.columns.len() * (size_of::<Column>() + 32)
    }
}

fn columns_of(hdu: &Hdu) -> Result<Vec<Column>> {
    let is_text = hdu.kind == Kind::AsciiTable;
    let names = &about::columns(hdu, "read_table")?.names;
    let cards = cards_of(hdu);
    let mut columns = Vec::with_capacity(names.len());
    let mut end = 0;
    for (index, ((name, stored), cards)) in names.iter().zip(&hdu.columns).zip(&cards).enumerate() {
        let mut column = if is_text {
            text_column(name, stored)?
        } else {
            binary_column(name, stored, end)?
        };
        find_meaning(&mut column, cards);
        let of_scale = [("TSCAL", cards.scale), ("TZERO", cards.zero)];
        column.trouble = of_scale.iter().find_map(|(key, card)| {
            let text = no_number(*card)?;
            Some(format!(
                "{key}{} = '{text}' is not a number (column '{name}')",
                index + 1
            ))
        });
        end = end.max(column.cell.end);
        columns.push(column);
    }
    Ok(columns)
}

fn binary_column(name: &str, stored: &structure::Column, start: usize) -> Result<Column> {
    let place = || format!(" for column {name}");
    let element = Element::from_code(stored.tdatatype.abs())
        .ok_or_else(|| Error::Unsupported(format!("column {name} has the unknown type {}", stored.tdatatype)))?;
    let repeat = usize::try_from(stored.trepeat).map_err(|_| wrong(place()))?;
    let is_array = stored.tdatatype < 0;
    let is_long = stored.format().contains(&b'Q');
    let (form, size) = if is_array {
        let size = if is_long { 16 } else { 8 };
        (Form::Array { is_long }, repeat.checked_mul(size))
    } else {
        (Form::Binary, element.bytes(repeat))
    };
    let end = size
        .and_then(|size| start.checked_add(size))
        .ok_or_else(|| wrong(place()))?;
    Ok(Column {
        name: name.to_owned(),
        cell: start..end,
        repeat: if is_array { 1 } else { repeat },
        element,
        form,
        meaning: Meaning::Themselves,
        split: usize::try_from(stored.twidth)
            .ok()
            .filter(|width| element == Element::Character && !is_array && (1..repeat).contains(width)),
        null: Null::None,
        trouble: None,
    })
}

fn text_column(name: &str, stored: &structure::Column) -> Result<Column> {
    let failed = || wrong(format_args!(" for column {name}: TBCOL/TFORM"));
    let format = formats::ascii(stored.format()).map_err(|_| failed())?;
    let width = usize::try_from(format.width).map_err(|_| failed())?;
    let start = usize::try_from(stored.tbcol).map_err(|_| failed())?;
    let end = start.checked_add(width).filter(|_| width > 0).ok_or_else(failed)?;
    // Integers of 10 digits and more need 8 bytes. Numbers with an exponent can be larger than 32 bits have room for,
    // and with 7 digits more exact. CFITSIO gives them 32 bits if they have up to 6 decimals.
    let element = match format.code {
        TLONG if width >= 10 => Element::Number(DType::Int64),
        TFLOAT if stored.format().trim_ascii_start().starts_with(b"E") => Element::Number(DType::Float64),
        code => Element::from_code(code).ok_or_else(failed)?,
    };
    Ok(Column {
        name: name.to_owned(),
        cell: start..end,
        repeat: if element == Element::Character { width } else { 1 },
        element,
        form: Form::Text {
            decimals: format.decimals,
        },
        meaning: Meaning::Themselves,
        split: None,
        null: Null::None,
        trouble: None,
    })
}

/// The number in a card, which can stand in quotes. There is none in an empty text, where C finds a 0.
fn number<T>(card: Option<&Card>, read: impl Fn(&[u8]) -> Done<T>) -> Option<T> {
    value(card, |value| {
        let is_empty = value.starts_with(b"'") && cards::string(value)?.trim_ascii().is_empty();
        Ok((!is_empty).then_some(read(value)?))
    })?
}

/// The text in a card that should have a number. CFITSIO ignores such a card, and then the numbers can be wrong.
fn no_number(card: Option<&Card>) -> Option<String> {
    if number(card, cards::real).is_some() {
        return None;
    }
    let text = value(card, cards::string)?;
    let text = text.trim_ascii();
    (!text.is_empty()).then(|| String::from_utf8_lossy(text).into_owned())
}

/// Offsets that make a column with a sign one without, or the other way round. A header can have rounded them.
fn shifted(dtype: DType, zero: f64) -> Option<DType> {
    let (offset, to) = match dtype {
        DType::UInt8 => (-128.0, DType::Int8),
        DType::Int16 | DType::UInt16 => (32_768.0, DType::UInt16),
        DType::Int32 => (2_147_483_648.0, DType::UInt32),
        DType::Int64 => (9_223_372_036_854_775_808.0, DType::UInt64),
        _ => return None,
    };
    ((zero - offset).abs() < 1e-5).then_some(to)
}

fn find_meaning(column: &mut Column, cards: &Cards<'_>) {
    let Element::Number(dtype) = column.element else {
        // The bits of a column can be scaled in theory. All others have no numbers.
        return;
    };
    let (scale, zero) = (number(cards.scale, cards::real), number(cards.zero, cards::real));
    let has_scale = scale.is_some() || zero.is_some();
    let (scale, zero) = (scale.unwrap_or(1.0), zero.unwrap_or(0.0));
    let is_text = matches!(column.form, Form::Text { .. });
    if is_text {
        column.null = text_null(dtype, cards.null);
    }
    let mut null = number(cards.null, cards::integer).map(i128::from);
    // Only what torchfits 1.3 has written can be so large, see below.
    null = null
        .or_else(|| number(cards.null, cards::unsigned).map(i128::from))
        .filter(|_| !is_text);
    let is_scaled = scale != 1.0 || zero != 0.0;
    column.meaning = match shifted(dtype, zero).filter(|_| scale == 1.0 && !is_text) {
        Some(to) => Meaning::Shifted(to),
        // With a missing value, these cards ask for numbers that can be NaN, also if they change no other number. But
        // integers of 64 bits would lose their last digits.
        None if is_scaled || has_scale && null.is_some() && dtype != DType::Int64 => Meaning::Scaled { scale, zero },
        None => Meaning::Themselves,
    };
    let Some(mut null) = null else { return };
    let (first, last) = range(dtype);
    let is_integer = !matches!(
        dtype,
        DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128
    );
    if let Meaning::Shifted(to) = column.meaning {
        // torchfits 1.3 wrote what the missing value means, and not what is in the file.
        let in_file = null - range(to).0 + first;
        if !(first..=last).contains(&null) && (first..=last).contains(&in_file) {
            null = in_file;
        }
    }
    // Only integers can mark missing values, and only those that the column can hold.
    column.null = match i64::try_from(null) {
        Ok(number) if is_integer && (first..=last).contains(&null) => Null::Number(number),
        _ => Null::None,
    };
}

/// An integer in a column of integers stands for itself. All else is compared with the text of the field.
fn text_null(dtype: DType, card: Option<&Card>) -> Null {
    let Some(text) = value(card, cards::string) else {
        return Null::None;
    };
    let text = text.trim_ascii();
    let number = std::str::from_utf8(text).ok().and_then(|text| text.parse::<i64>().ok());
    let (first, last) = range(dtype);
    match number {
        Some(number) if !is_real(dtype) && (first..=last).contains(&number.into()) => Null::Number(number),
        _ => Null::Text(text.to_vec()),
    }
}

fn is_real(dtype: DType) -> bool {
    matches!(dtype, DType::Float32 | DType::Float64)
}
