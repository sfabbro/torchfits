//! Blocks of bytes, as compressed tables hold them: a column of some rows, or one array of variable length. Other than
//! the tiles of images, they are always wanted as a whole, and as the big-endian bytes that a file has.

use std::cell::RefCell;

use bolide_pack::deflate::{Job, Jobs, Trouble, Unpacker, Wrapper};

use crate::encode;
use crate::rice::{self, Rice, State};
use crate::{Error, Result, file_error};

/// So many numbers of RICE_1 are decoded at once.
const AT_ONCE: usize = 1 << 12;
/// The codes of so many numbers are never as long as this, and 32 bits can count its bits.
const MOST_BYTES: usize = 1 << 28;
/// The begin of a gzip stream.
const GZIP: &[u8] = &[0x1f, 0x8b];

thread_local! {
    static UNPACKER: RefCell<Unpacker> = RefCell::default();
}

/// Unpack gzip or zlib into exactly this room. Several streams of gzip in a row count as one. Other bytes behind them
/// do not count, as for the program gzip and for CFITSIO.
pub fn gunzip(packed: &[u8], out: &mut [u8]) -> Result<()> {
    let is_gzip = packed.starts_with(GZIP);
    let wrapper = if is_gzip { Wrapper::Gzip } else { Wrapper::Zlib };
    let (room, mut read, mut written) = (out.len(), 0, 0);
    loop {
        let (packed, out) = (&packed[read..], &mut out[written..]);
        let done = UNPACKER.with_borrow_mut(|unpacker| unpacker.unpack(packed, wrapper, out));
        let (bytes_read, bytes_written) = done.map_err(|trouble| match trouble {
            Trouble::Cut => file_error!("a gzip stream is cut off"),
            Trouble::Invalid => file_error!("this is no valid gzip stream"),
            Trouble::TooLong => file_error!("more than {room} bytes come out"),
        })?;
        read += bytes_read;
        written += bytes_written;
        if is_gzip && packed[bytes_read..].starts_with(GZIP) {
            continue; // Even if the room is full. When more comes out, that is an error.
        }
        if written < room {
            return Err(file_error!("only {written} of {room} bytes came out"));
        }
        return Ok(());
    }
}

/// [`gunzip`] for many blocks, some of them at the same time on one core, which takes about half as long. An error
/// comes with the number of its block, and is that of the first one that has any.
pub fn gunzip_each<'a>(blocks: impl IntoIterator<Item = (&'a [u8], &'a mut [u8])>) -> Result<(), (usize, Error)> {
    let mut blocks = Blocks {
        blocks: blocks.into_iter().enumerate(),
        failed: None,
    };
    // What the blocks come from can need this too, and gets another one.
    let mut unpacker = UNPACKER.take();
    unpacker.unpack_each(Wrapper::Gzip, &mut blocks);
    UNPACKER.set(unpacker);
    blocks.failed.map_or(Ok(()), Err)
}

struct Blocks<I> {
    blocks: I,
    /// The first error. Nobody wants the blocks behind it.
    failed: Option<(usize, Error)>,
}

impl<I> Blocks<I> {
    /// Unpack a block that is not a single stream of gzip, or wrong.
    fn alone(&mut self, block: usize, packed: &[u8], out: &mut [u8]) {
        if let Err(error) = gunzip(packed, out)
            && self.failed.as_ref().is_none_or(|&(first, _)| block < first)
        {
            self.failed = Some((block, error));
        }
    }
}

impl<'a, I: Iterator<Item = (usize, (&'a [u8], &'a mut [u8]))>> Jobs<'a> for Blocks<I> {
    type Label = usize;

    fn next(&mut self) -> Option<Job<'a, usize>> {
        while self.failed.is_none() {
            let (label, (packed, out)) = self.blocks.next()?;
            if packed.starts_with(GZIP) {
                return Some(Job { packed, out, label });
            }
            self.alone(label, packed, out);
        }
        None
    }

    fn done(&mut self, job: Job<'a, usize>, result: Result<(usize, usize), Trouble>) {
        let is_done =
            result.is_ok_and(|(read, written)| written == job.out.len() && !job.packed[read..].starts_with(GZIP));
        if !is_done {
            self.alone(job.label, job.packed, job.out);
        }
    }
}

/// Decode as many numbers as `out` has room for. They have a `size` of 1, 2 or 4 bytes. No numbers are no bytes.
pub fn rice_decode(mut stream: &[u8], size: usize, out: &mut [u8]) -> Result<()> {
    if out.is_empty() {
        return Ok(());
    }
    let rice = Rice {
        bytepix: size as i32,
        block: encode::rice::BLOCK as i32,
    };
    let cut_off = || file_error!("a RICE_1 stream is cut off");
    if stream.len() < size {
        return Err(cut_off());
    }
    let mut state = State::first(stream, rice);
    let mut numbers = [0; AT_ONCE];
    for out in out.chunks_mut(AT_ONCE * size) {
        let numbers = &mut numbers[..out.len() / size];
        // Go on with the byte that has the next bit.
        stream = &stream[(state.bit / 8) as usize..];
        let ahead = &stream[..stream.len().min(MOST_BYTES)];
        state = rice::decode(ahead, state.later(state.bit & !7), rice, numbers);
        if u64::from(state.bit) > 8 * ahead.len() as u64 {
            return Err(cut_off());
        }
        match size {
            1 => write::<1>(numbers, out),
            2 => write::<2>(numbers, out),
            _ => write::<4>(numbers, out),
        }
    }
    Ok(())
}

/// The lowest bytes of every number.
fn write<const SIZE: usize>(numbers: &[i32], out: &mut [u8]) {
    for (out, number) in out.as_chunks_mut::<SIZE>().0.iter_mut().zip(numbers) {
        out.copy_from_slice(&number.to_be_bytes()[4 - SIZE..]);
    }
}

/// Encode numbers that have a `size` of 1, 2 or 4 bytes.
pub fn rice_encode<'a>(bytes: &[u8], size: usize, out: &'a mut encode::rice::Writer) -> &'a [u8] {
    match size {
        1 => encode::rice::encode(bytes, out),
        2 => encode::rice::encode(&numbers(bytes, i16::from_be_bytes), out),
        _ => encode::rice::encode(&numbers(bytes, i32::from_be_bytes), out),
    }
}

fn numbers<T, const SIZE: usize>(bytes: &[u8], number: fn([u8; SIZE]) -> T) -> Vec<T> {
    bytes.as_chunks().0.iter().map(|&bytes| number(bytes)).collect()
}

#[cfg(test)]
mod tests {
    use bolide_pack::deflate::Packer;

    use super::*;

    fn pack(bytes: &[u8], wrapper: Wrapper) -> Vec<u8> {
        let mut out = vec![0; Packer::most(bytes.len())];
        let size = Packer::default().pack(bytes, wrapper, &mut out).unwrap();
        out.truncate(size);
        out
    }

    #[test]
    fn many_blocks_are_unpacked_like_single_ones() {
        let bytes: Vec<u8> = (0..3000_u32).map(|i| ((i * i) >> 7) as u8).collect();
        let gzip = pack(&bytes, Wrapper::Gzip);
        let two = [pack(&bytes[..1000], Wrapper::Gzip), pack(&bytes[1000..], Wrapper::Gzip)].concat();
        let nothing = pack(&[], Wrapper::Gzip);
        let blocks = [
            (gzip.clone(), 3000),
            (pack(&bytes, Wrapper::Zlib), 3000),
            (two.clone(), 3000),
            // What follows is not a stream, and nobody looks at it.
            ([&gzip[..], b"more"].concat(), 3000),
            ([&two[..], &nothing].concat(), 3000),
            (nothing, 0),
            // From here on they are wrong.
            (two.clone(), 1000),
            (gzip.clone(), 2999),
            (gzip, 3001),
            (two[..two.len() - 9].to_vec(), 3000),
            (b"no stream".to_vec(), 3000),
        ];
        for first in 0..blocks.len() {
            for step in 1..blocks.len() {
                let some: Vec<_> = (0..5).map(|i| &blocks[(first + i * step) % blocks.len()]).collect();
                let mut single: Vec<_> = some.iter().map(|(_, size)| vec![0; *size]).collect();
                let mut together = single.clone();
                let mut each = some.iter().zip(&mut single).enumerate();
                let expected =
                    each.try_for_each(|(i, ((packed, _), out))| gunzip(packed, out).map_err(|error| (i, error)));
                let rooms = some
                    .iter()
                    .zip(&mut together)
                    .map(|((packed, _), out)| (&packed[..], &mut out[..]));
                let found = gunzip_each(rooms);
                let text = |result: &Result<(), (usize, Error)>| {
                    result.as_ref().err().map(|(i, error)| (*i, error.to_string()))
                };
                assert_eq!(text(&found), text(&expected), "{first}, {step}");
                let right = expected.map_or_else(|(i, _)| i, |()| some.len());
                assert!(together[..right] == single[..right], "{first}, {step}");
            }
        }
    }
}
