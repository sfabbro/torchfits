//! RICE_1, as section 10.4.1 of the FITS standard 4.0 defines it, and the built-in scalar decoder.
//!
//! A tile starts with its first pixel. The rest are blocks of 16 or 32 differences, each from the pixel before. In
//! front of a block is a field that says how its differences are stored: not at all, because they are all 0, as plain
//! numbers, or as Rice codes. Such a code has the high bits of the number as so many zeros and a one, and then its low
//! bits.

use bolide_pack::wide::{Work, with_wide_vectors};

/// How the tiles of an image were compressed: bytes per stored pixel, and pixels per block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Rice {
    pub bytepix: i32,
    pub block: i32,
}

impl Rice {
    /// What the standard says about files that leave out these parameters.
    pub const DEFAULT: Rice = Rice { bytepix: 4, block: 32 };

    /// Bits of the first pixel, which every tile starts with.
    pub fn first_bits(&self) -> u32 {
        8 * self.bytepix as u32
    }

    /// The fewest bits that a tile can take, when all pixels are the same.
    pub fn least_bits(&self, pixels: u64) -> u64 {
        let blocks = pixels.div_ceil(self.block as u64);
        u64::from(self.first_bits()) + blocks * u64::from(field_bits(self.bytepix))
    }
}

/// `bl_state`: a point between two pixels of a compressed tile, from which decoding can start.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct State {
    pub bit: u32,
    pub last: i32,
}

impl State {
    /// The state before the first block. A block starts with a difference, so the first one of a tile is 0.
    pub fn first(stream: &[u8], rice: Rice) -> State {
        let bytes = &stream[..rice.bytepix as usize];
        let pixel = bytes.iter().fold(0, |pixel, &byte| pixel << 8 | u32::from(byte));
        State {
            bit: rice.first_bits(),
            last: wrap(pixel, rice.bytepix),
        }
    }

    /// The same state in a stream that starts `bits` later.
    pub fn later(self, bits: u32) -> State {
        State {
            bit: self.bit - bits,
            last: self.last,
        }
    }
}

/// Keep the low `bytepix` bytes of a pixel. A single byte is unsigned, wider pixels are signed.
#[inline(always)]
pub fn wrap(pixel: u32, bytepix: i32) -> i32 {
    match bytepix {
        1 => i32::from(pixel as u8),
        2 => i32::from(pixel as i16),
        _ => pixel as i32,
    }
}

/// Small differences of either sign are small numbers: 0, -1, 1, -2, 2 and so on.
#[inline(always)]
pub fn zigzag(difference: i32) -> u32 {
    (difference << 1 ^ difference >> 31) as u32
}

#[inline(always)]
pub fn unzigzag(number: u32) -> i32 {
    (number >> 1 ^ (number & 1).wrapping_neg()) as i32
}

/// Bits of the field in front of every block.
#[inline(always)]
pub fn field_bits(bytepix: i32) -> u32 {
    3 + bytepix.ilog2()
}

/// Decode as many pixels as `out` has. Bits past the end of the stream count as zero.
pub fn decode(stream: &[u8], from: State, rice: Rice, out: &mut [i32]) -> State {
    let mut end = [from];
    decode_cells(stream, from, rice, out.len().max(1), out, &mut end);
    end[0]
}

/// Decode cells of `n_px` pixels that follow each other, and note the state after each of them. Only the last one can
/// be shorter.
pub fn decode_cells(stream: &[u8], from: State, rice: Rice, n_px: usize, out: &mut [i32], ends: &mut [State]) {
    with_wide_vectors(Decode {
        stream,
        from,
        rice,
        n_px,
        out,
        ends,
    });
}

struct Decode<'a> {
    stream: &'a [u8],
    from: State,
    rice: Rice,
    n_px: usize,
    out: &'a mut [i32],
    ends: &'a mut [State],
}

impl Work for Decode<'_> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        match self.rice.bytepix {
            1 => decode_width::<1>(self),
            2 => decode_width::<2>(self),
            _ => decode_width::<4>(self),
        }
    }
}

#[inline(always)]
fn decode_width<const BYTEPIX: i32>(work: Decode) {
    let Decode { stream, from, n_px, .. } = work;
    // The field is 0 for no differences at all, this number for differences as they are, and otherwise one more than
    // the number of low bits in a code.
    let as_they_are = match BYTEPIX {
        1 => 7,
        2 => 15,
        _ => 26,
    };
    let mut decoder = Decoder::<BYTEPIX> {
        stream,
        next: 0,
        buffer: 0,
        valid: 0,
        last: from.last as u32,
    };
    decoder.seek(from.bit.into());
    for (cell, end) in work.out.chunks_mut(n_px).zip(work.ends) {
        for pixels in cell.chunks_mut(work.rice.block as usize) {
            decoder.fill();
            match decoder.take(field_bits(BYTEPIX)) {
                0 => pixels.fill(decoder.pixel()),
                field if field == as_they_are => {
                    for pixel in pixels {
                        decoder.fill();
                        let number = decoder.take(8 * BYTEPIX as u32);
                        *pixel = decoder.step(number);
                    }
                }
                // The buffer holds at least 56 bits. That is usually enough for four short codes, or for two longer
                // ones.
                field @ 1..=10 => decoder.codes::<4>(field - 1, pixels),
                field @ 11..=17 => decoder.codes::<2>(field - 1, pixels),
                field => decoder.codes::<1>(field - 1, pixels),
            }
        }
        *end = State {
            bit: decoder.bit() as u32,
            last: decoder.pixel(),
        };
    }
}

struct Decoder<'a, const BYTEPIX: i32> {
    stream: &'a [u8],
    /// The bits ahead, the first one highest, and how many of them are there for sure.
    buffer: u64,
    valid: i32,
    /// The byte that comes after these bits.
    next: usize,
    /// The pixel before, in the lowest `BYTEPIX` bytes.
    last: u32,
}

impl<const BYTEPIX: i32> Decoder<'_, BYTEPIX> {
    /// Go to a bit of the stream.
    #[inline(always)]
    fn seek(&mut self, bit: u64) {
        let (byte, skip) = ((bit / 8) as usize, (bit % 8) as i32);
        self.buffer = self.load(byte) << skip;
        self.valid = 56 - skip;
        self.next = byte + 7;
    }

    /// Where the decoder is in the stream.
    #[inline(always)]
    fn bit(&self) -> u64 {
        8 * self.next as u64 - self.valid as u64
    }

    /// Eight bytes of the stream, the first one highest.
    #[inline(always)]
    fn load(&self, at: usize) -> u64 {
        match self.stream.get(at..at + 8) {
            Some(bytes) => u64::from_be_bytes(bytes.try_into().unwrap()),
            None => self.load_at_the_end(at),
        }
    }

    #[cold]
    fn load_at_the_end(&self, at: usize) -> u64 {
        let rest = self.stream.get(at..).unwrap_or_default();
        let mut bytes = [0; 8];
        bytes[..rest.len()].copy_from_slice(rest);
        u64::from_be_bytes(bytes)
    }

    /// Load as many whole bytes as there is room for. Then at least 56 bits are valid.
    #[inline(always)]
    fn fill(&mut self) {
        self.buffer |= self.load(self.next) >> self.valid;
        self.next += (63 - self.valid) as usize / 8;
        self.valid |= 56;
    }

    /// The next `n` bits, from 1 to 32 of them.
    #[inline(always)]
    fn take(&mut self, n: u32) -> u32 {
        let bits = self.buffer >> (64 - n);
        self.buffer <<= n;
        self.valid -= n as i32;
        bits as u32
    }

    #[inline(always)]
    fn pixel(&self) -> i32 {
        wrap(self.last, BYTEPIX)
    }

    /// The next pixel, from its difference.
    #[inline(always)]
    fn step(&mut self, number: u32) -> i32 {
        self.last = self.last.wrapping_add(unzigzag(number) as u32);
        self.pixel()
    }

    /// Decode pixels whose codes have `low` low bits. The buffer is filled once for every `GROUP` of them. When that
    /// was not enough, the group is decoded again, one code at a time.
    #[inline(always)]
    fn codes<const GROUP: usize>(&mut self, low: u32, pixels: &mut [i32]) {
        let (groups, rest) = pixels.as_chunks_mut::<GROUP>();
        for group in groups {
            self.fill();
            let (mut buffer, mut valid, last) = (self.buffer, self.valid, self.last);
            for pixel in group.iter_mut() {
                let zeros = buffer.leading_zeros();
                let bits = buffer.wrapping_shl(zeros) << 1 >> 1 >> (63 - low);
                *pixel = self.step(zeros << low | bits as u32);
                buffer = buffer.wrapping_shl(zeros + 1 + low);
                valid -= (zeros + 1 + low) as i32;
            }
            if valid >= 0 {
                (self.buffer, self.valid) = (buffer, valid);
            } else {
                self.last = last;
                group.fill_with(|| self.long_code(low));
            }
        }
        rest.fill_with(|| self.long_code(low));
    }

    /// Decode a code of any length.
    #[inline(never)]
    fn long_code(&mut self, low: u32) -> i32 {
        let (start, end) = (self.bit(), 8 * self.stream.len() as u64);
        let mut one = start;
        while one < end {
            // The lowest bits are not there for sure, because the first byte can be in use already.
            let zeros = (self.load((one / 8) as usize) << (one % 8)).leading_zeros();
            one += u64::from(zeros.min(56));
            if zeros <= 56 {
                break;
            }
        }
        self.seek(one + 1);
        let bits = self.buffer >> 1 >> (63 - low);
        self.buffer <<= low;
        self.valid -= low as i32;
        self.step(((one - start) as u32) << low | bits as u32)
    }
}
