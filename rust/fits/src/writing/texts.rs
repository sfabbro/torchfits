//! Texts for a column.

use std::borrow::Cow;

use bolide_base::{DType, Result};
use bolide_pack::wide::{Work, with_wide_vectors};

use super::cards::check_text;
use super::columns::{Lists, Row, one_in_each_row};

/// One text for each row.
#[derive(Clone)]
pub enum Texts<'a> {
    /// All of them take the same number of bytes, and a text ends where zeros begin.
    Fixed {
        /// The bytes of all texts.
        bytes: Cow<'a, [u8]>,
        /// So many bytes for each text.
        size: usize,
    },
    /// They follow each other without a gap.
    List {
        /// The bytes of all texts.
        bytes: Vec<u8>,
        /// Where each text ends.
        ends: Vec<usize>,
    },
}

impl Texts<'_> {
    /// So many texts without any character.
    pub fn empty(rows: usize) -> Texts<'static> {
        Texts::List {
            bytes: Vec::new(),
            ends: vec![0; rows],
        }
    }

    /// How many texts there are.
    pub fn count(&self) -> usize {
        match self {
            Texts::Fixed { size: 0, .. } => 0,
            Texts::Fixed { bytes, size } => bytes.len() / size,
            Texts::List { ends, .. } => ends.len(),
        }
    }

    /// The text of a row, with the zeros that fill it up.
    fn get(&self, row: usize) -> &[u8] {
        match self {
            Texts::Fixed { bytes, size } => &bytes[row * size..][..*size],
            Texts::List { bytes, ends } => &bytes[row.checked_sub(1).map_or(0, |before| ends[before])..ends[row]],
        }
    }

    /// The same as arrays of characters, for a column that has them.
    pub(super) fn lists(&self) -> Lists<'static> {
        let list = |row| Row {
            dtype: DType::UInt8,
            bytes: without_zeros(self.get(row)).to_vec().into(),
        };
        Lists::Each((0..self.count()).map(list).collect())
    }

    /// The length of the longest one.
    pub fn longest(&self) -> usize {
        match self {
            Texts::Fixed { size: 0, .. } => 0,
            Texts::Fixed { bytes, size } => with_wide_vectors(Longest { bytes, size: *size }),
            Texts::List { .. } => (0..self.count())
                .map(|row| without_zeros(self.get(row)).len())
                .max()
                .unwrap_or(0),
        }
    }

    /// Make sure that all of them are printable ASCII. They are for the column with this name.
    pub fn check(&self, column: &str) -> Result<()> {
        let are_fine = match self {
            Texts::Fixed { size: 0, .. } => true,
            Texts::Fixed { bytes, size } => with_wide_vectors(AreFine { bytes, size: *size }),
            Texts::List { bytes, .. } => are_printable(bytes),
        };
        if are_fine {
            return Ok(());
        }
        (0..self.count()).try_for_each(|row| {
            let text = self.get(row);
            let text = match self {
                Texts::Fixed { .. } => without_zeros(text),
                Texts::List { .. } => text,
            };
            check_row(text, column, row)
        })
    }

    /// Write the texts from the row `first` on into cells of `size` bytes, which begin `stride` bytes apart. They are
    /// cut or filled up with blanks. A cell consists of parts with `part` bytes, and a zero byte ends each of them.
    pub fn write(&self, first: usize, size: usize, part: usize, out: &mut [u8], stride: usize) {
        if let Texts::Fixed { bytes, size: given } = self
            && *given == size
            && part >= size
        {
            let count = out.len().div_ceil(stride);
            let from = &bytes[first * size..][..count * size];
            macro_rules! short {
                ($($size:literal)*) => {
                    match size {
                        $($size => return one_in_each_row::<$size>(from, out, stride, until_zero),)*
                        _ => {}
                    }
                };
            }
            short!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16);
        }
        for (row, out) in (first..).zip(out.chunks_mut(stride)) {
            let mut text = self.get(row);
            for out in out[..size].chunks_mut(part) {
                let (here, rest) = text.split_at(text.len().min(out.len()));
                let end = here.iter().position(|&c| c == 0).unwrap_or(here.len());
                out[..end].copy_from_slice(&here[..end]);
                out[end..].fill(b' ');
                text = rest;
            }
        }
    }
}

fn is_printable(c: &u8) -> bool {
    (b' '..=b'~').contains(c)
}

/// Whether a header can hold all of these bytes.
pub fn are_printable(text: &[u8]) -> bool {
    text.iter().fold(true, |all, c| all & is_printable(c))
}

/// A text without the zeros that fill it up.
pub fn without_zeros(text: &[u8]) -> &[u8] {
    &text[..text.iter().rposition(|&c| c != 0).map_or(0, |last| last + 1)]
}

/// Make sure that the text for a row of this column is printable ASCII.
pub fn check_row(text: &[u8], column: &str, row: usize) -> Result<()> {
    check_text(text, &format!("column '{column}', row {row}: a text"))
}

/// A short text up to its first zero byte, and blanks from there on.
#[inline(always)]
fn until_zero<const N: usize>(text: &[u8; N]) -> [u8; N] {
    macro_rules! in_one {
        ($type:ty) => {{
            const ONES: $type = <$type>::MAX / 255;
            let mut bytes = [0; size_of::<$type>()];
            bytes[..N].copy_from_slice(text);
            let text = <$type>::from_le_bytes(bytes);
            // The lowest bit that is left here is the last one of the first zero byte.
            let zeros = text.wrapping_sub(ONES) & !text & (ONES << 7);
            let before = ((zeros & zeros.wrapping_neg()) >> 7).wrapping_sub(1);
            let text = text & before | (ONES * b' ' as $type) & !before;
            *text.to_le_bytes().first_chunk().expect("N bytes fit in here")
        }};
    }
    if N <= 8 { in_one!(u64) } else { in_one!(u128) }
}

struct Longest<'a> {
    bytes: &'a [u8],
    size: usize,
}

impl Work for Longest<'_> {
    type Result = usize;

    #[inline(always)]
    fn run(self) -> usize {
        // Some rows at once, so that short texts fill a vector as well.
        const AT_LEAST: usize = 64;
        let mut all = vec![0; self.size * AT_LEAST.div_ceil(self.size)];
        for rows in self.bytes.chunks(all.len()) {
            all.iter_mut().zip(rows).for_each(|(all, c)| *all |= c);
        }
        let lengths = all.chunks(self.size).map(|text| without_zeros(text).len());
        lengths.max().unwrap_or(0)
    }
}

/// Whether there is nothing but printable characters, and zeros at the ends of the texts.
struct AreFine<'a> {
    bytes: &'a [u8],
    size: usize,
}

impl Work for AreFine<'_> {
    type Result = bool;

    #[inline(always)]
    fn run(self) -> bool {
        let AreFine { bytes, size } = self;
        // A character after a zero is the first one of its text, or the zero is in the middle of a text.
        let begins = |(&before, &c): (&u8, &u8)| before == 0 && c != 0;
        let mut found = 0;
        let mut are_fine = true;
        // So many can be counted in a byte, and are whole vectors.
        const AT_ONCE: usize = 128;
        let after = &bytes[bytes.len().min(1)..];
        for (before, here) in bytes.chunks(AT_ONCE).zip(after.chunks(AT_ONCE)) {
            let count: u8 = before.iter().zip(here).map(|pair| u8::from(begins(pair))).sum();
            found += usize::from(count);
        }
        for part in bytes.chunks(AT_ONCE) {
            are_fine &= part.iter().fold(true, |all, c| all & (*c == 0 || is_printable(c)));
        }
        let texts = (size..bytes.len()).step_by(size);
        let wanted = || texts.filter(|&at| begins((&bytes[at - 1], &bytes[at]))).count();
        are_fine && (found == 0 || found == wanted())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixed(texts: &[&[u8]], size: usize) -> Texts<'static> {
        let mut bytes = vec![0; texts.len() * size];
        for (text, out) in texts.iter().zip(bytes.chunks_mut(size)) {
            out[..text.len()].copy_from_slice(text);
        }
        Texts::Fixed {
            bytes: bytes.into(),
            size,
        }
    }

    #[test]
    fn texts_of_each_size_are_cut_at_zeros_and_filled_with_blanks() {
        for size in 1..40 {
            let full: Vec<u8> = (0..size).map(|i| b'a' + (i % 26) as u8).collect();
            let mut has_zero = full.clone();
            has_zero[size / 2] = 0;
            let texts = [
                &full[..],
                b"",
                &has_zero,
                &full[..size - 1],
                &full,
                b"x",
                &full[..size / 3],
            ];
            let fixed = fixed(&texts, size);
            assert_eq!(fixed.longest(), size);
            // The zero in the middle is wrong unless it is at the end.
            assert_eq!(fixed.check("s").is_ok(), size / 2 == size - 1, "{size}");
            for (given, part, stride) in [
                (size, size, size),
                (size, size, size + 5),
                (size + 2, size + 2, size + 2),
            ] {
                for first in [0, 3] {
                    let count = texts.len() - first;
                    let mut out = vec![b'-'; (count - 1) * stride + given];
                    fixed.write(first, given, part, &mut out, stride);
                    for (text, cell) in texts[first..].iter().zip(out.chunks(stride)) {
                        let end = text.iter().position(|&c| c == 0).unwrap_or(text.len());
                        let mut wanted = text[..end].to_vec();
                        wanted.resize(given, b' ');
                        assert_eq!(&cell[..given], wanted);
                        assert!(cell[given..].iter().all(|&c| c == b'-'));
                    }
                }
            }
        }
    }

    #[test]
    fn what_is_not_printable_is_found_everywhere() {
        for size in [1, 3, 8, 17] {
            let good = vec![b'~'; size];
            let texts: Vec<&[u8]> = vec![&good; 700 / size];
            assert!(fixed(&texts, size).check("s").is_ok());
            for at in [0, 254, 255, 256, 509, 510, 511, texts.len() * size - 1] {
                for wrong in [0, 1, 31, 127, 128, 255] {
                    let Texts::Fixed { bytes, .. } = fixed(&texts, size) else {
                        unreachable!()
                    };
                    let mut bytes = bytes.into_owned();
                    bytes[at] = wrong;
                    let is_end = wrong == 0 && (at + 1) % size == 0;
                    let texts = Texts::Fixed {
                        bytes: bytes.into(),
                        size,
                    };
                    assert_eq!(texts.check("s").is_ok(), is_end, "{wrong} at {at} of {size}");
                }
            }
        }
    }
}
