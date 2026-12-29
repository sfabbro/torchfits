//! Columns for Apache Arrow.

use bolide_base::arrow::{self, pack};
use bolide_base::{Array, DType, Element as Number, Error, Result, pool};

use super::layout::{Column, Element, Missing};
use super::read::Values;
use super::text::shown;

/// Rows that a thread takes at once.
const ROWS: usize = 32 << 10;
/// Arrow counts the characters of a column and the values of its lists with 32 bits, or in another type with 64.
const MOST: usize = i32::MAX as usize;

/// What the bytes of a text mean.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    /// Bytes below 128, which mean the same in the two others.
    Ascii,
    /// UTF-8, which Arrow wants.
    Utf8,
    /// ISO 8859-1, in which every byte is a character.
    Latin1,
}

impl Encoding {
    /// Whether the text in all of these cells of `width` bytes is right.
    pub fn has(self, cells: &[u8], width: usize) -> bool {
        cells.is_ascii()
            || match self {
                Encoding::Latin1 => true,
                // What follows on a zero byte is no text.
                Encoding::Ascii => texts(cells, width).all(<[u8]>::is_ascii),
                Encoding::Utf8 => texts(cells, width).all(|text| std::str::from_utf8(text).is_ok()),
            }
    }
}

fn texts(cells: &[u8], width: usize) -> impl Iterator<Item = &[u8]> {
    cells.chunks_exact(width.max(1)).map(|cell| shown(cell, false))
}

/// How somebody wants to have the columns.
#[derive(Clone, Copy, Debug)]
pub struct Wishes {
    /// With an encoding, bytes become text. They stay bytes if one of them is wrong in this encoding.
    pub text: Option<Encoding>,
    /// Whether text loses the blanks at its end.
    pub strips: bool,
    /// Whether nothing takes the place of a number that stands for a missing value.
    pub sees_missing: bool,
}

/// The values of a column in so many rows.
pub fn column(column: &Column, values: Values, rows: usize, wishes: Wishes, threads: usize) -> Result<arrow::Column> {
    let missing = column.missing().filter(|_| wishes.sees_missing);
    let made = match values {
        Values::Same(mut array) if column.element == Element::Character => {
            if let Some(width) = column.split.filter(|_| wishes.text.is_some()) {
                blank(&mut array, column.repeat, width)?;
            }
            return text(&column.name, array, wishes, threads);
        }
        Values::Same(array) => {
            let made = numbers(column, array, missing)?;
            if column.repeat == 1 {
                made
            } else {
                made.in_lists_of(column.repeat, rows)
            }
        }
        Values::Ragged { values, offsets } if column.element == Element::Character => {
            return texts_of_any_length(&column.name, values, offsets, wishes, threads);
        }
        Values::Ragged { values, offsets } => {
            let count = values.shape()[0];
            let child = arrow::Column {
                name: "item".into(),
                ..numbers(column, values, missing)?
            };
            let is_short = count <= MOST;
            let offsets = if is_short { short(&offsets, threads)? } else { offsets };
            arrow::Column {
                name: column.name.clone(),
                format: if is_short { "+l" } else { "+L" }.into(),
                notes: Vec::new(),
                length: rows,
                missing: 0,
                buffers: vec![None, Some(offsets)],
                children: vec![child],
            }
        }
    };
    Ok(made)
}

/// Several texts of this `width` in cells of `size` bytes, as one text with all of them. A zero byte ends its text, and
/// what is behind it means nothing, so blanks take the place of both.
pub(super) fn blank(cells: &mut Array, size: usize, width: usize) -> Result<()> {
    if cells.bytes().contains(&0) {
        if !cells.is_unshared() {
            *cells = cells.copied()?;
        }
        let texts = cells
            .bytes_mut()
            .chunks_mut(size)
            .flat_map(|cell| cell.chunks_mut(width));
        for text in texts {
            if let Some(end) = text.iter().position(|byte| *byte == 0) {
                text[end..].fill(b' ');
            }
        }
    }
    Ok(())
}

fn short(offsets: &Array, threads: usize) -> Result<Array> {
    let long = offsets.numbers::<i64>();
    let mut short = Array::new(DType::Int32, &[long.len()])?;
    let parts = short.numbers_mut::<i32>().chunks_mut(ROWS).zip(long.chunks(ROWS));
    pool::run_each(parts.collect(), threads, |(short, long): (&mut [i32], &[i64])| {
        for (short, long) in short.iter_mut().zip(long) {
            *short = *long as i32;
        }
        Ok::<_, Error>(())
    })?;
    Ok(short)
}

/// Numbers and logical values, one after the other.
fn numbers(column: &Column, array: Array, missing: Option<Missing>) -> Result<arrow::Column> {
    let dtype = array.dtype();
    let format = arrow::format(dtype).ok_or_else(|| {
        Error::Unsupported(format!(
            "column {} has {}, and Arrow has no such type",
            column.name,
            dtype.name()
        ))
    })?;
    let length: usize = array.shape().iter().product();
    let is_there = match missing {
        Some(missing) => those_there(&array, missing),
        None => None,
    };
    let count = is_there.as_ref().map_or(0, |there| {
        length - there.iter().map(|&one| usize::from(one)).sum::<usize>()
    });
    let validity = is_there.map(|there| pack(&there)).transpose()?;
    let values = if dtype == DType::Bool {
        pack(array.bytes())?
    } else {
        array
    };
    Ok(arrow::Column {
        name: column.name.clone(),
        format: format.into(),
        notes: Vec::new(),
        length,
        missing: count,
        buffers: vec![validity, Some(values)],
        children: Vec::new(),
    })
}

/// 1 for each value that is there, or nothing if all are.
fn those_there(array: &Array, missing: Missing) -> Option<Vec<u8>> {
    fn find<T: Copy>(values: &[T], is_missing: impl Fn(T) -> bool) -> Option<Vec<u8>> {
        // Most columns that could have a missing value have none.
        if !values
            .chunks(1024)
            .any(|some| some.iter().fold(false, |any, &value| any | is_missing(value)))
        {
            return None;
        }
        Some(values.iter().map(|&value| u8::from(!is_missing(value))).collect())
    }
    macro_rules! integers {
        ($type:ty) => {{
            let Missing::Integer(number) = missing else { return None };
            let number = <$type>::try_from(number).ok()?;
            find(array.numbers::<$type>(), |value| value == number)
        }};
    }
    match array.dtype() {
        DType::UInt8 => integers!(u8),
        DType::Int8 => integers!(i8),
        DType::UInt16 => integers!(u16),
        DType::Int16 => integers!(i16),
        DType::UInt32 => integers!(u32),
        DType::Int32 => integers!(i32),
        DType::UInt64 => integers!(u64),
        DType::Int64 => integers!(i64),
        DType::Float32 => find(array.numbers::<f32>(), |value| value.is_nan()),
        DType::Float64 => find(array.numbers::<f64>(), |value| value.is_nan()),
        _ => None,
    }
}

/// Strings, which are one after the other in the memory of Arrow, or as many bytes in each row as in the file. The
/// cells have two axes.
pub fn text(name: &str, cells: Array, wishes: Wishes, threads: usize) -> Result<arrow::Column> {
    let &[rows, width] = cells.shape() else {
        return Err(Error::Argument("text has two axes".into()));
    };
    let make = |format: String, buffers| arrow::Column {
        name: name.to_owned(),
        format,
        notes: Vec::new(),
        length: rows,
        missing: 0,
        buffers,
        children: Vec::new(),
    };
    let raw = |cells| Ok(make(format!("w:{width}"), vec![None, Some(cells)]));
    let Some(encoding) = wishes.text else { return raw(cells) };
    let is_ascii = cells.bytes().is_ascii();
    if !is_ascii && !encoding.has(cells.bytes(), width) {
        return raw(cells);
    }
    let texts = Texts {
        cells: &cells,
        width,
        strips: wishes.strips,
        // Arrow has UTF-8, where the other characters of this encoding take two bytes.
        is_wider: encoding == Encoding::Latin1 && !is_ascii,
        threads,
    };
    let most = cells.bytes().len() * (1 + usize::from(texts.is_wider));
    let (format, (offsets, text)) = if most <= MOST {
        ("u", texts.join::<i32>(rows)?)
    } else {
        ("U", texts.join::<i64>(rows)?)
    };
    Ok(make(format.into(), vec![None, Some(offsets), Some(text)]))
}

/// The strings of a column whose cells have as many characters as they need. If they stay bytes, they are those of the
/// file.
fn texts_of_any_length(
    name: &str,
    values: Array,
    offsets: Array,
    wishes: Wishes,
    threads: usize,
) -> Result<arrow::Column> {
    let bytes = values.bytes();
    let ends = offsets.numbers::<i64>();
    let cells = || ends.windows(2).map(|ends| &bytes[ends[0] as usize..ends[1] as usize]);
    let is_ascii = bytes.is_ascii();
    let is_text = wishes
        .text
        .is_some_and(|encoding| is_ascii || cells().all(|cell| encoding.has(cell, cell.len())));
    let is_same = |cell: &[u8]| shown(cell, wishes.strips).len() == cell.len();
    let is_wider = !is_ascii && wishes.text == Some(Encoding::Latin1);
    let (values, offsets) = if is_text && (is_wider || !cells().all(is_same)) {
        let (mut text, mut ends) = (String::new(), vec![0]);
        for cell in cells() {
            let cell = shown(cell, wishes.strips);
            match str::from_utf8(cell).ok().filter(|_| !is_wider) {
                Some(cell) => text.push_str(cell),
                None => text.extend(cell.iter().map(|&c| char::from(c))),
            }
            ends.push(text.len() as i64);
        }
        let mut offsets = Array::new(DType::Int64, &[ends.len()])?;
        offsets.numbers_mut::<i64>().copy_from_slice(&ends);
        let mut values = Array::new(DType::UInt8, &[text.len()])?;
        values.bytes_mut().copy_from_slice(text.as_bytes());
        (values, offsets)
    } else {
        (values, offsets)
    };
    let is_short = values.bytes().len() <= MOST;
    let format = match (is_text, is_short) {
        (true, true) => "u",
        (true, false) => "U",
        (false, true) => "z",
        (false, false) => "Z",
    };
    let length = offsets.shape()[0] - 1;
    let offsets = if is_short { short(&offsets, threads)? } else { offsets };
    Ok(arrow::Column {
        name: name.to_owned(),
        format: format.into(),
        notes: Vec::new(),
        length,
        missing: 0,
        buffers: vec![None, Some(offsets), Some(values)],
        children: Vec::new(),
    })
}

/// Cells of the same width that are text.
struct Texts<'a> {
    cells: &'a Array,
    width: usize,
    strips: bool,
    is_wider: bool,
    threads: usize,
}

/// How Arrow counts the bytes of a text.
trait Count: Number + std::ops::AddAssign + std::ops::Sub<Output = Self> {
    fn of(count: usize) -> Self;
    fn size(self) -> usize;
}

macro_rules! counts {
    ($type:ty) => {
        impl Count for $type {
            fn of(count: usize) -> $type {
                count as $type
            }

            fn size(self) -> usize {
                self as usize
            }
        }
    };
}
counts!(i32);
counts!(i64);

impl Texts<'_> {
    /// Where the text of each row begins and the last one ends, and all texts, one after the other.
    fn join<T: Count + Send + Sync>(&self, rows: usize) -> Result<(Array, Array)> {
        let mut offsets = Array::new(T::DTYPE, &[rows + 1])?;
        let ends = offsets.numbers_mut::<T>();
        ends.fill(T::of(0));
        let (width, bytes) = (self.width.max(1), self.cells.bytes());
        // First the length of each text, and then where it ends.
        let parts = ends[1..].chunks_mut(ROWS).zip(bytes.chunks(ROWS * width)).collect();
        pool::run_each(parts, self.threads, |(lengths, cells): (&mut [T], &[u8])| {
            for (length, cell) in lengths.iter_mut().zip(cells.chunks_exact(width)) {
                let text = shown(cell, self.strips);
                let more = if self.is_wider {
                    text.iter().filter(|c| !c.is_ascii()).count()
                } else {
                    0
                };
                *length = T::of(text.len() + more);
            }
            Ok::<_, Error>(())
        })?;
        let mut total = T::of(0);
        for end in ends[1..].iter_mut() {
            total += *end;
            *end = total;
        }
        let mut text = Array::new(DType::UInt8, &[total.size()])?;
        let (mut parts, mut rest) = (Vec::new(), text.bytes_mut());
        for (part, cells) in bytes.chunks(ROWS * width).enumerate() {
            let some = &ends[part * ROWS..ends.len().min((part + 1) * ROWS + 1)];
            let size = (some[some.len() - 1] - some[0]).size();
            let (out, more) = std::mem::take(&mut rest).split_at_mut(size);
            parts.push((some, cells, out));
            rest = more;
        }
        pool::run_each(parts, self.threads, |(ends, cells, out): (&[T], &[u8], &mut [u8])| {
            let mut rest = out;
            for (ends, cell) in ends.windows(2).zip(cells.chunks_exact(width)) {
                let length = (ends[1] - ends[0]).size();
                let (out, more) = rest.split_at_mut(length);
                if self.is_wider {
                    let text: String = shown(cell, self.strips).iter().map(|&c| char::from(c)).collect();
                    out.copy_from_slice(text.as_bytes());
                } else {
                    out.copy_from_slice(&cell[..length]);
                }
                rest = more;
            }
            Ok::<_, Error>(())
        })?;
        Ok((offsets, text))
    }
}
