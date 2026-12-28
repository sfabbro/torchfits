//! RICE_1, with blocks of 32 pixels as CFITSIO writes them. [`crate::rice`] describes the format and decodes it.
//!
//! The numbers of a block turn into codes, short ones are joined to groups of 2 and then 4, and only the groups are
//! written one by one. Everything before the writing is plain loops over arrays, which run on vectors.

use bolide_pack::wide::{Work, with_wide_vectors};

use super::bits::MOST_BITS;
pub use super::bits::Writer;
use crate::rice::zigzag;

/// Pixels per block.
pub const BLOCK: usize = 32;

/// A pixel, as it is stored.
pub trait Number: Copy {
    /// Bits of a pixel.
    const BITS: u32;
    /// The difference from the pixel before, which wraps around, as a number without a sign.
    fn step(self, before: Self) -> u32;
    fn bits(self) -> u64;
}

macro_rules! number {
    ($pixel:ty, $signed:ty, $unsigned:ty) => {
        impl Number for $pixel {
            const BITS: u32 = <$pixel>::BITS;

            #[inline(always)]
            fn step(self, before: Self) -> u32 {
                zigzag((self.wrapping_sub(before) as $signed).into())
            }

            #[inline(always)]
            fn bits(self) -> u64 {
                (self as $unsigned).into()
            }
        }
    };
}
number!(u8, i8, u8);
number!(i16, i16, u16);
number!(i32, i32, u32);

/// Write a tile into this memory, and return its bytes. No pixels take no room.
pub fn encode<'a, T: Number>(pixels: &[T], out: &'a mut Writer) -> &'a [u8] {
    out.clear();
    with_wide_vectors(Encode { pixels, out });
    out.finish()
}

struct Encode<'a, T> {
    pixels: &'a [T],
    out: &'a mut Writer,
}

impl<T: Number> Work for Encode<'_, T> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        let Some(&first) = self.pixels.first() else { return };
        self.out.put(first.bits(), T::BITS);
        let mut before = first;
        let (blocks, rest) = self.pixels.as_chunks::<BLOCK>();
        let mut numbers = [0; BLOCK];
        for block in blocks {
            numbers[0] = block[0].step(before);
            for i in 1..BLOCK {
                numbers[i] = block[i].step(block[i - 1]);
            }
            before = block[BLOCK - 1];
            encode_block::<T>(&numbers, BLOCK, self.out);
        }
        if !rest.is_empty() {
            numbers = [0; BLOCK];
            for (number, &pixel) in numbers.iter_mut().zip(rest) {
                *number = pixel.step(before);
                before = pixel;
            }
            encode_block::<T>(&numbers, rest.len(), self.out);
        }
    }
}

/// Write the first `n` numbers, which the others, if there are any, follow as zeros.
#[inline(always)]
fn encode_block<T: Number>(numbers: &[u32; BLOCK], n: usize, out: &mut Writer) {
    // The field in front of the block, and the number of low bits from which on there are no codes any more.
    let (field_bits, too_many) = match T::BITS {
        8 => (3, 6),
        16 => (4, 14),
        _ => (5, 25),
    };
    let sum: u64 = numbers.iter().map(|&number| u64::from(number)).sum();
    if sum == 0 {
        return out.put(0, field_bits);
    }
    // Half of the mean says how many low bits are worth writing as they are.
    let mean = sum.saturating_sub(n as u64 / 2 + 1) / n as u64;
    let low = 64 - (mean / 2).leading_zeros();
    if low >= too_many {
        out.put(u64::from(too_many + 1), field_bits);
        for &number in &numbers[..n] {
            out.put(number.into(), T::BITS);
        }
        return;
    }
    out.put(u64::from(low + 1), field_bits);
    let put_one = |out: &mut Writer, number: u32| {
        out.put_zeros_and_one(number >> low);
        out.put(u64::from(number & ((1 << low) - 1)), low);
    };
    if n < BLOCK {
        return numbers[..n].iter().for_each(|&number| put_one(out, number));
    }
    let largest = numbers.iter().fold(0, |largest, &number| number.max(largest));
    let longest = (largest >> low) + 1 + low;
    let (mut codes, mut lengths) = ([0; BLOCK / 2], [0; BLOCK / 2]);
    let code = |number: u32| (number & ((1 << low) - 1) | 1 << low, (number >> low) + 1 + low);
    if longest <= 14 {
        for i in 0..BLOCK / 2 {
            let ((a, a_bits), (b, b_bits)) = (code(numbers[2 * i]), code(numbers[2 * i + 1]));
            (codes[i], lengths[i]) = (a << b_bits | b, a_bits + b_bits);
        }
        let (mut groups, mut sizes) = ([0; BLOCK / 4], [0; BLOCK / 4]);
        for i in 0..BLOCK / 4 {
            groups[i] = u64::from(codes[2 * i]) << lengths[2 * i + 1] | u64::from(codes[2 * i + 1]);
            sizes[i] = lengths[2 * i] + lengths[2 * i + 1];
        }
        for (&group, &size) in groups.iter().zip(&sizes) {
            out.put(group, size);
        }
    } else {
        for pair in numbers.as_chunks().0 {
            let [(a, a_bits), (b, b_bits)] = pair.map(code);
            if a_bits.max(b_bits) <= MOST_BITS / 2 {
                out.put(u64::from(a) << b_bits | u64::from(b), a_bits + b_bits);
            } else {
                pair.iter().for_each(|&number| put_one(out, number));
            }
        }
    }
}
