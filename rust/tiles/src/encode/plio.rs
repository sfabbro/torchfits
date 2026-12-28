//! PLIO_1, line lists of IRAF. [`crate::plio`] describes the format and decodes it.

use bolide_pack::wide::{Work, with_wide_vectors};

/// The largest number that fits into 12 bits.
const LONGEST: usize = 4095;

/// Instructions, in the highest 4 bits of a word.
const ZEROS: u16 = 0 << 12;
const SET: u16 = 1 << 12;
const ADD: u16 = 2 << 12;
const SUBTRACT: u16 = 3 << 12;
const RUN: u16 = 4 << 12;
const ZEROS_AND_ONE: u16 = 5 << 12;
/// Added to `ADD` or `SUBTRACT`: write one pixel with the new value.
const AND_ONE: u16 = 4 << 12;

/// Write a tile, as big-endian words. Negative pixels count as zeros, and only the lowest 28 bits of others are kept.
pub fn encode(pixels: &[i32]) -> Vec<u8> {
    if pixels.is_empty() {
        return Vec::new();
    }
    with_wide_vectors(Encode(pixels))
}

struct Encode<'a>(&'a [i32]);

impl Work for Encode<'_> {
    type Result = Vec<u8>;

    #[inline(always)]
    fn run(self) -> Vec<u8> {
        // The header holds its own length and that of the list, which comes last.
        let mut words = Vec::with_capacity(self.0.len() + 16);
        words.extend([0, 7, -100_i16 as u16, 0, 0, 0, 0]);
        let (mut rest, mut value, mut zeros) = (self.0, 1, 0);
        while let Some(&pixel) = rest.first() {
            let step = pixel.wrapping_sub(value);
            let (how, size) = (if step > 0 { ADD } else { SUBTRACT }, step.unsigned_abs());
            if zeros == 0 && pixel > 0 && size.wrapping_sub(1) < LONGEST as u32 {
                // Most pixels of noise are like that: one word for each.
                (value, rest) = (pixel, &rest[1..]);
                if rest.first().is_none_or(|&next| next != pixel) {
                    words.push((AND_ONE + how) | size as u16);
                } else {
                    words.push(how | size as u16);
                    let n = run(rest);
                    push_runs(&mut words, RUN, 1 + n);
                    rest = &rest[n..];
                }
                continue;
            }
            let n = run(rest);
            rest = &rest[n..];
            if pixel <= 0 {
                zeros = n;
                continue;
            }
            value = pixel;
            if size as usize > LONGEST {
                words.extend([SET | (pixel & 0xfff) as u16, (pixel >> 12) as u16]);
            } else if step != 0 {
                words.push(how | size as u16);
            }
            push_runs(&mut words, ZEROS, zeros);
            match words.last_mut() {
                // CFITSIO does this for a full word as well, where the number does not fit, and the pixels are lost.
                Some(last) if n == 1 && zeros % LONGEST != 0 => *last += ZEROS_AND_ONE + 1,
                _ => push_runs(&mut words, RUN, n),
            }
            zeros = 0;
        }
        push_runs(&mut words, ZEROS, zeros);
        (words[3], words[4]) = ((words.len() % 32768) as u16, (words.len() / 32768) as u16);
        let mut bytes = vec![0; words.len() * 2];
        for (bytes, word) in bytes.as_chunks_mut().0.iter_mut().zip(&words) {
            *bytes = word.to_be_bytes();
        }
        bytes
    }
}

/// How many pixels from the first one on are the same.
#[inline(always)]
fn run(pixels: &[i32]) -> usize {
    let first = pixels[0].max(0);
    let is_same = |pixel: &i32| (*pixel).max(0) == first;
    if pixels.get(1).is_some_and(|pixel| !is_same(pixel)) {
        return 1;
    }
    let chunks = pixels.as_chunks::<16>().0.iter();
    let all_same = |chunk: &&[i32; 16]| chunk.iter().fold(true, |all, pixel| all & is_same(pixel));
    let n = 16 * chunks.take_while(all_same).count();
    n + pixels[n..].iter().take_while(|pixel| is_same(pixel)).count()
}

#[inline(always)]
fn push_runs(words: &mut Vec<u16>, instruction: u16, mut n: usize) {
    while n > 0 {
        words.push(instruction | n.min(LONGEST) as u16);
        n -= n.min(LONGEST);
    }
}
