//! The sums in DATASUM and CHECKSUM.

use std::cell::RefCell;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use bolide_base::{Error, Result, pool};
use bolide_pack::wide::{Work, with_wide_vectors};

use crate::{Fits, Kind};

/// Bytes to read at once, a multiple of 4.
const PIECE: u64 = 256 << 10;

/// A sum of 32-bit numbers in which every overflow counts as one, as DATASUM has it. The order of its parts does not
/// matter.
#[derive(Debug, Default)]
pub struct Sum(AtomicU64);

impl Sum {
    /// Add bytes that are written so many bytes behind the begin of the data.
    pub fn add(&self, from: usize, bytes: &[u8]) {
        // Bytes that do not begin with a whole number are worth something else, which a rotation makes up for.
        let part = with_wide_vectors(Add(bytes)).rotate_right(from as u32 % 4 * 8);
        self.0.fetch_add(part.into(), Relaxed);
    }

    /// The sum of all parts that have been added.
    pub fn get(&self) -> u32 {
        fold(self.0.load(Relaxed))
    }
}

fn fold(mut sum: u64) -> u32 {
    while sum > u32::MAX.into() {
        sum = (sum & u64::from(u32::MAX)) + (sum >> 32);
    }
    sum as u32
}

/// The sum of two parts.
pub fn add(a: u32, b: u32) -> u32 {
    fold(u64::from(a) + u64::from(b))
}

/// The new sum when bytes with the sum `before` have made room for others with the sum `after`. There are two zeros,
/// and this cannot tell which one is right, so the result is `None` for them.
pub fn difference(sum: u32, before: u32, after: u32) -> Option<u32> {
    const MOST: u64 = u32::MAX as u64;
    let sum = (u64::from(sum) + MOST - u64::from(before) + u64::from(after)) % MOST;
    (sum != 0).then_some(sum as u32)
}

/// The sum of a part of a file, whose bytes `read` gets from there. `done` hears of every piece.
pub fn sum(
    range: Range<u64>,
    threads: usize,
    read: impl Fn(&mut [u8], u64) -> Result<()> + Sync,
    done: impl Fn(u64) + Sync,
) -> Result<u32> {
    thread_local! {
        static ROOM: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }
    let (sum, length) = (Sum::default(), range.end.saturating_sub(range.start));
    pool::try_run(length.div_ceil(PIECE) as usize, threads, |i| {
        let from = i as u64 * PIECE;
        ROOM.with_borrow_mut(|room| {
            room.resize(PIECE as usize, 0);
            let bytes = &mut room[..(length - from).min(PIECE) as usize];
            read(bytes, range.start + from)?;
            sum.add(from as usize, bytes);
            done(bytes.len() as u64);
            Ok(())
        })
    })?;
    Ok(sum.get())
}

/// What a sum in a header says about the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Answer {
    /// The header has none.
    Unknown,
    /// Both sums are those of the bytes.
    Right,
    /// The bytes are others than those from which somebody has made the sum.
    Wrong,
}

/// Whether DATASUM and CHECKSUM of an HDU are right. `progress` hears how many bytes there are to read, and how many
/// more are done.
pub fn verify(fits: &Fits, hdu: i64, threads: usize, progress: impl Fn(u64, u64) + Sync) -> Result<(Answer, Answer)> {
    let source = fits.source();
    let hdu = fits.hdu(hdu, "verify_checksums")?;
    let text = |name: &[u8]| hdu.string(name).filter(|text| !text.is_empty());
    let (wanted, has_checksum) = (text(b"DATASUM"), text(b"CHECKSUM").is_some());
    if wanted.is_none() && !has_checksum {
        return Ok((Answer::Unknown, Answer::Unknown));
    }
    let size = source.size();
    if hdu.data.end.saturating_sub(size) >= 2880 {
        // A header can claim far more than anybody could read.
        return Err(Error::File(format!(
            "FITS file is truncated: HDU {} declares data up to byte {} but the file has {size} bytes",
            hdu.index, hdu.data.end
        )));
    }
    progress(hdu.data.end - hdu.start, 0);
    let fill = if hdu.kind == Kind::AsciiTable { b' ' } else { 0 };
    let read = |bytes: &mut [u8], at: u64| {
        // Only what fills the last record can be missing.
        let there = size.saturating_sub(at).min(bytes.len() as u64) as usize;
        bytes[there..].fill(fill);
        source.read_at(&mut bytes[..there], at)
    };
    let done = |bytes| progress(0, bytes);
    let data = sum(hdu.data.clone(), threads, read, done)?;
    let header = sum(hdu.start..hdu.data.start, threads, read, done)?;
    let answer = |is_right| if is_right { Answer::Right } else { Answer::Wrong };
    // Some programs write it as a real number.
    let number = |text: Vec<u8>| str::from_utf8(&text).ok()?.trim().parse::<f64>().ok();
    let datasum = wanted.map_or(Answer::Unknown, |text| {
        answer(number(text).unwrap_or(0.0) as u32 == data)
    });
    // Both of these are zero in this arithmetic.
    let is_zero = matches!(fold(u64::from(data) + u64::from(header)), 0 | u32::MAX);
    Ok((datasum, if has_checksum { answer(is_zero) } else { Answer::Unknown }))
}

struct Add<'a>(&'a [u8]);

impl Work for Add<'_> {
    type Result = u32;

    #[inline(always)]
    fn run(self) -> u32 {
        let (words, rest) = self.0.as_chunks::<4>();
        let mut last = [0; 4];
        last[..rest.len()].copy_from_slice(rest);
        // Fewer than 2^32 numbers cannot overflow 64 bits.
        let sum: u64 = words.iter().map(|&word| u64::from(u32::from_be_bytes(word))).sum();
        fold(sum + u64::from(u32::from_be_bytes(last)))
    }
}

#[cfg(test)]
mod tests {
    use super::Sum;

    #[test]
    fn pieces_have_the_sum_of_the_whole() {
        let bytes: Vec<u8> = (0..10_007u32).map(|i| (i * i % 251) as u8).collect();
        let whole = Sum::default();
        whole.add(0, &bytes);
        for size in [1, 3, 4, 6, 1000, 4999] {
            let sum = Sum::default();
            for (i, piece) in bytes.chunks(size).enumerate() {
                sum.add(i * size, piece);
            }
            assert_eq!(sum.get(), whole.get(), "pieces of {size} bytes");
        }
    }
}
