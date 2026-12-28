//! The algorithm of scalar-c in Rust: one cell at a time, groups of codes that share one fetch, and no branch that
//! depends on the data. Everything between the C interface at the end of the file and the output is safe code.

const PADDING: usize = 8;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct State {
    bit: u32,
    last: i32,
}

#[repr(C)]
pub struct Cell {
    src: *const u8,
    len: u32,
    from: State,
}

/// A stream, and the padding that a load may touch but that never counts.
#[derive(Clone, Copy)]
struct Stream<'a> {
    padded: &'a [u8],
}

impl Stream<'_> {
    fn bits(&self) -> u64 {
        8 * (self.padded.len() - PADDING) as u64
    }

    /// Eight bytes, from the end of the stream when `byte` lies after it.
    #[inline(always)]
    fn load(&self, byte: u64) -> u64 {
        let at = byte.min((self.padded.len() - PADDING) as u64) as usize;
        u64::from_be_bytes(self.padded[at..at + 8].try_into().unwrap())
    }
}

/// How pixels of `BYTES` bytes are stored.
struct Pixel<const BYTES: usize>;

impl<const BYTES: usize> Pixel<BYTES> {
    const BITS: u32 = 8 * BYTES as u32;
    const FIELD_BITS: u32 = [0, 3, 4, 0, 5][BYTES];
    /// The field that announces plain numbers.
    const RAW: u32 = [0, 7, 15, 0, 26][BYTES];

    #[inline(always)]
    fn wrap(value: i32) -> i32 {
        match BYTES {
            1 => value as u8 as i32,
            2 => value as i16 as i32,
            _ => value,
        }
    }
}

#[inline(always)]
fn unfold(folded: u32) -> i32 {
    ((folded >> 1) ^ (folded & 1).wrapping_neg()) as i32
}

/// Reads one code at a time. It serves the rare codes that are longer than a fetch, and cells that run past the end of
/// a damaged stream.
struct Reader<'a> {
    stream: Stream<'a>,
    at: u64,
}

impl Reader<'_> {
    /// The next bits, left aligned: at least 57 of them, with zeros after the end of the stream.
    fn peek(&self) -> u64 {
        let left = self.stream.bits().saturating_sub(self.at);
        let word = self.stream.load(self.at / 8) << (self.at % 8);
        word & !u64::MAX.checked_shr(left.min(64) as u32).unwrap_or(0)
    }

    fn number(&mut self, bits: u32) -> u32 {
        let number = self.peek() >> 1 >> (63 - bits);
        self.at += bits as u64;
        number as u32
    }

    fn code(&mut self, low_bits: u32) -> u32 {
        let (from, end) = (self.at, self.stream.bits());
        while self.peek() == 0 && self.at < end {
            self.at += 57;
        }
        self.at = match self.peek() {
            0 => from.max(end), // the stream ends inside the zeros
            word => self.at + word.leading_zeros() as u64,
        };
        let zeros = (self.at - from) as u32;
        self.at += 1;
        zeros << low_bits | self.number(low_bits)
    }
}

fn decode_slowly<const BYTES: usize>(stream: Stream, from: State, block: usize, out: &mut [i32]) -> State {
    let mut reader = Reader {
        stream,
        at: from.bit as u64,
    };
    let mut last = from.last;
    for pixels in out.chunks_mut(block) {
        let field = reader.number(Pixel::<BYTES>::FIELD_BITS);
        for pixel in pixels {
            let folded = match field {
                0 => 0,
                f if f == Pixel::<BYTES>::RAW => reader.number(Pixel::<BYTES>::BITS),
                f => reader.code(f - 1),
            };
            last = Pixel::<BYTES>::wrap(last.wrapping_add(unfold(folded)));
            *pixel = last;
        }
    }
    State {
        bit: reader.at as u32,
        last,
    }
}

/// The bits after some point of a stream, fetched eight bytes at a time.
struct Window<'a> {
    stream: Stream<'a>,
    /// The next byte to load.
    byte: u64,
    /// The next bits, left aligned.
    bits: u64,
    /// How many of them are known.
    valid: i64,
}

impl<'a> Window<'a> {
    fn new(stream: Stream<'a>, bit: u64) -> Self {
        let mut window = Window {
            stream,
            byte: bit / 8,
            bits: 0,
            valid: 0,
        };
        window.refill();
        window.bits <<= bit % 8;
        window.valid -= (bit % 8) as i64;
        window
    }

    /// Afterwards at least 56 bits are valid.
    #[inline(always)]
    fn refill(&mut self) {
        self.bits |= self.stream.load(self.byte) >> self.valid;
        self.byte += (63 - self.valid) as u64 / 8;
        self.valid |= 56;
    }

    #[inline(always)]
    fn number(&mut self, bits: u32) -> u32 {
        let number = (self.bits >> (64 - bits)) as u32;
        self.bits <<= bits;
        self.valid -= bits as i64;
        number
    }

    #[inline(always)]
    fn position(&self) -> u64 {
        (8 * self.byte).wrapping_sub(self.valid as u64)
    }

    /// Reads codes that share one fetch. Each is written together with the one in front of its low bits.
    #[inline(always)]
    fn group<const SIZE: usize>(&mut self, field: u32, folded: &mut [i32; SIZE]) {
        self.refill();
        let from = self.position();
        let mut valid = self.valid - SIZE as i64 * field as i64;
        for value in folded.iter_mut() {
            let zeros = self.bits.leading_zeros();
            let low = self.bits.wrapping_shr(64u32.wrapping_sub(field + zeros)) as u32;
            *value = low.wrapping_add(zeros << (field - 1)) as i32;
            self.bits = (self.bits << field).wrapping_shl(zeros);
            valid -= zeros as i64;
        }
        self.valid = valid;
        if valid < 0 {
            *self = self.read_again(from, field, folded);
        }
    }

    #[cold]
    #[inline(never)]
    fn read_again(&self, from: u64, field: u32, folded: &mut [i32]) -> Self {
        let mut reader = Reader {
            stream: self.stream,
            at: from,
        };
        for value in folded {
            *value = reader.code(field - 1).wrapping_add(1 << (field - 1)) as i32;
        }
        Window::new(self.stream, reader.at)
    }

    #[inline(always)]
    fn codes<const SIZE: usize>(&mut self, field: u32, folded: &mut [i32]) {
        let mut groups = folded.chunks_exact_mut(SIZE);
        for group in &mut groups {
            self.group::<SIZE>(field, group.try_into().unwrap());
        }
        for one in groups.into_remainder().chunks_exact_mut(1) {
            self.group::<1>(field, one.try_into().unwrap());
        }
    }
}

/// Returns where decoding ended, or None when that is past the end of the stream.
#[inline(always)]
fn decode<const BYTES: usize>(stream: Stream, from: State, block: usize, out: &mut [i32]) -> Option<State> {
    let mut window = Window::new(stream, from.bit as u64);
    let mut last = Pixel::<BYTES>::wrap(from.last);
    for pixels in out.chunks_mut(block) {
        window.refill();
        let field = window.number(Pixel::<BYTES>::FIELD_BITS);
        let mut offset = 1 << field >> 1; // the ones that group() leaves in front of the low bits
        match field {
            0 => {
                pixels.fill(last);
                continue;
            }
            f if f == Pixel::<BYTES>::RAW => {
                for pixel in pixels.iter_mut() {
                    window.refill();
                    *pixel = window.number(Pixel::<BYTES>::BITS) as i32;
                }
                offset = 0;
            }
            1..=4 => window.codes::<8>(field, pixels),
            5..=9 => window.codes::<4>(field, pixels),
            10..=14 => window.codes::<3>(field, pixels),
            _ => window.codes::<1>(field, pixels),
        }
        // Two loops, because the compiler can vectorize the first.
        for pixel in pixels.iter_mut() {
            *pixel = unfold((*pixel as u32).wrapping_sub(offset));
        }
        for pixel in pixels {
            last = Pixel::<BYTES>::wrap(last.wrapping_add(*pixel));
            *pixel = last;
        }
    }
    (window.position() <= stream.bits()).then(|| State {
        bit: window.position() as u32,
        last,
    })
}

fn decode_all<const BYTES: usize>(cells: &[Cell], block: usize, n_px: usize, out: &mut [i32], to: &mut [State]) -> i32 {
    let mut status = 0;
    for ((cell, pixels), to) in cells.iter().zip(out.chunks_exact_mut(n_px)).zip(to) {
        // SAFETY: the contract promises `len` bytes at `src` and the padding after them, for as long as this call runs.
        let stream = Stream {
            padded: unsafe { std::slice::from_raw_parts(cell.src, cell.len as usize + PADDING) },
        };
        *to = decode::<BYTES>(stream, cell.from, block, pixels).unwrap_or_else(|| {
            status = -1; // the padding was read as data, so decode again without it
            decode_slowly::<BYTES>(stream, cell.from, block, pixels)
        });
    }
    status
}

/// # Safety
/// The pointers must be valid as rust/docs/contract.md describes: `cells` and `to` for `n_cells` entries, `out` for
/// `n_cells * n_px` pixels.
#[no_mangle]
pub unsafe extern "C" fn rice_cells(
    cells: *const Cell,
    n_cells: i64,
    bytepix: i32,
    block: i32,
    n_px: i32,
    out: *mut i32,
    to: *mut State,
) -> i32 {
    if n_cells == 0 {
        return 0; // the pointers may be null
    }
    let (n, block, n_px) = (n_cells as usize, block as usize, n_px as usize);
    // SAFETY: the caller vouches for the sizes, and the output overlaps nothing else.
    let (cells, out, to) = unsafe {
        (
            std::slice::from_raw_parts(cells, n),
            std::slice::from_raw_parts_mut(out, n * n_px),
            std::slice::from_raw_parts_mut(to, n),
        )
    };
    match bytepix {
        1 => decode_all::<1>(cells, block, n_px, out, to),
        2 => decode_all::<2>(cells, block, n_px, out, to),
        _ => decode_all::<4>(cells, block, n_px, out, to),
    }
}
