//! From the bytes of cells to values.

use bolide_base::DType;
use bolide_pack::wide::{Work, with_wide_vectors};

use super::layout::{Column, Element, Form, Meaning, Null};
use super::text::Field;

/// Cells of one column, in rows that follow each other.
#[derive(Clone, Copy)]
pub struct Cells<'a> {
    /// From the first cell on.
    pub bytes: &'a [u8],
    /// Bytes from one cell to the next.
    pub stride: usize,
    /// How many values each of them has.
    pub repeat: usize,
}

/// Copy `count` bytes of each row. The next row begins `step` bytes later here, and `stride` bytes there.
pub fn copy_cells(from: &[u8], step: usize, out: &mut [u8], stride: usize, count: usize) {
    fn copy<const N: usize>(from: &[u8], step: usize, out: &mut [u8], stride: usize) {
        for (from, out) in from.chunks(step).zip(out.chunks_mut(stride)) {
            if let (Some(from), Some(out)) = (from.first_chunk::<N>(), out.first_chunk_mut()) {
                *out = *from;
            }
        }
    }
    // A number of bytes that the compiler knows is copied a lot faster than any other.
    let mut done = 0;
    while done < count {
        let (from, out) = (&from[done..], &mut out[done..]);
        done += match count - done {
            32.. => {
                copy::<32>(from, step, out, stride);
                32
            }
            8.. => {
                copy::<8>(from, step, out, stride);
                8
            }
            4.. => {
                copy::<4>(from, step, out, stride);
                4
            }
            2.. => {
                copy::<2>(from, step, out, stride);
                2
            }
            _ => {
                copy::<1>(from, step, out, stride);
                1
            }
        };
    }
}

/// How values are made.
#[derive(Clone, Debug)]
pub enum How {
    Copy,
    /// Turn the bytes of each number around, and then flip these bits.
    Swap2(u16),
    Swap4(u32),
    Swap8(u64),
    /// The same for complex numbers, which consist of two.
    SwapPairs4,
    SwapPairs8,
    Flip1(u8),
    Bits,
    /// Whether the byte has this bit.
    Bit(u8),
    Logical,
    /// The place of an array and its length, as two numbers of 8 bytes.
    Places {
        is_long: bool,
    },
    /// The same for arrays without a place in the row, which have no values.
    NoPlaces,
    Scale(DType, Scale),
    Text(Field),
}

#[derive(Clone, Copy, Debug)]
pub struct Scale {
    pub scale: f64,
    pub zero: f64,
    pub null: Option<i64>,
}

impl How {
    /// How the values of a column are made.
    pub fn new(column: &Column) -> How {
        if let Form::Text { decimals } = column.form {
            return How::Text(Field::new(column, decimals));
        }
        let dtype = match column.element {
            Element::Bit => return How::Bits,
            Element::Logical => return How::Logical,
            Element::Character => return How::Copy,
            Element::Number(dtype) => dtype,
        };
        let is_shifted = match column.meaning {
            Meaning::Themselves => false,
            Meaning::Shifted(_) => true,
            Meaning::Scaled { scale, zero } => {
                let null = match column.null {
                    Null::Number(null) => Some(null),
                    _ => None,
                };
                // Adding -0 changes no number, and adding 0 would change -0.
                let zero = if zero == 0.0 { -0.0 } else { zero };
                return How::Scale(dtype, Scale { scale, zero, null });
            }
        };
        match dtype.unit() {
            4 if dtype == DType::Complex64 => How::SwapPairs4,
            8 if dtype == DType::Complex128 => How::SwapPairs8,
            1 if is_shifted => How::Flip1(1 << 7),
            1 => How::Copy,
            2 => How::Swap2(u16::from(is_shifted) << 15),
            4 => How::Swap4(u32::from(is_shifted) << 31),
            _ => How::Swap8(u64::from(is_shifted) << 63),
        }
    }

    /// Make the values of all cells. `out` has room for as many cells as there are. A thread that runs this in
    /// `with_wide_vectors` has it done faster.
    #[inline(always)]
    pub fn run(&self, cells: Cells<'_>, out: &mut [u8]) -> Result<(), String> {
        match self {
            How::Copy => each(cells, out, 1, |byte: [u8; 1]| byte),
            How::Flip1(flip) => each(cells, out, 1, |[byte]| [byte ^ flip]),
            How::Swap2(flip) => each(cells, out, 1, |b| (u16::from_be_bytes(b) ^ flip).to_ne_bytes()),
            How::Swap4(flip) => each(cells, out, 1, |b| (u32::from_be_bytes(b) ^ flip).to_ne_bytes()),
            How::Swap8(flip) => each(cells, out, 1, |b| (u64::from_be_bytes(b) ^ flip).to_ne_bytes()),
            How::SwapPairs4 => each(cells, out, 2, |b| u32::from_be_bytes(b).to_ne_bytes()),
            How::SwapPairs8 => each(cells, out, 2, |b| u64::from_be_bytes(b).to_ne_bytes()),
            // Without a branch, which nobody can guess for values that look like chance.
            How::Logical => each(cells, out, 1, |[byte]| {
                [u8::from(byte == b'T') | u8::from(byte == b'1') | u8::from(byte == 1)]
            }),
            How::Places { is_long: true } => {
                each(cells, out, 2, |b| i64::from_be_bytes(b).to_ne_bytes());
            }
            How::Places { is_long: false } => {
                each(cells, out, 2, |b| u64::from(u32::from_be_bytes(b)).to_ne_bytes());
            }
            How::NoPlaces => out.fill(0),
            How::Bits => bits(cells, out),
            How::Bit(bit) => each(cells, out, 1, |[byte]| [u8::from(byte & bit != 0)]),
            How::Scale(dtype, scale) => scaled(*dtype, *scale, cells, out),
            How::Text(field) => return field.run(cells, out),
        }
        Ok(())
    }
}

/// Copy cells whose values are bytes.
pub fn copy(cells: Cells<'_>, out: &mut [u8]) {
    each(cells, out, 1, |byte: [u8; 1]| byte);
}

/// Make each value of `M` bytes from `N` bytes. A cell has `parts` of these for each of its `repeat` values.
#[inline(always)]
fn each<const N: usize, const M: usize>(
    cells: Cells<'_>,
    out: &mut [u8],
    parts: usize,
    make: impl Fn([u8; N]) -> [u8; M] + Copy,
) {
    let count = cells.repeat * parts;
    let (size, room) = (count * N, count * M);
    if room == 0 || out.is_empty() {
        return;
    }
    if cells.stride == size {
        // There is nothing between the cells.
        let (from, to) = (cells.bytes.as_chunks::<N>().0, out.as_chunks_mut::<M>().0);
        assert!(from.len() >= to.len(), "there are fewer cells than room for them");
        for (from, to) in from.iter().zip(to) {
            *to = make(*from);
        }
        return;
    }
    assert!(cells.stride > size, "cells lie over each other");
    // Numbers, vectors of a few numbers and texts of a few letters are the rule.
    let done = match (M, count) {
        (_, 1) => return apart::<N, M, 1>(cells, out, make),
        (2.., 2) => return apart::<N, M, 2>(cells, out, make),
        (2.., 3) => return apart::<N, M, 3>(cells, out, make),
        (2.., 4) => return apart::<N, M, 4>(cells, out, make),
        (1, ..=64) => short::<N, M, 16>(cells, out, count, &make),
        (2.., ..=32) => short::<N, M, 8>(cells, out, count, &make),
        _ => 0,
    };
    let rest = cells.bytes.get(done * cells.stride..).unwrap_or_default();
    let rest = rest.chunks(cells.stride);
    for (from, to) in rest.zip(out[done * room..].chunks_exact_mut(room)) {
        for (from, to) in from[..size].as_chunks().0.iter().zip(to.as_chunks_mut().0) {
            *to = make(*from);
        }
    }
}

/// Make cells of `K` values. A processor works on several rows at the same time if it sees them all in one step.
#[inline(always)]
fn apart<const N: usize, const M: usize, const K: usize>(
    cells: Cells<'_>,
    out: &mut [u8],
    make: impl Fn([u8; N]) -> [u8; M] + Copy,
) {
    const ROWS: usize = 4;
    let stride = cells.stride;
    let cell = |bytes: &[u8]| -> [[u8; N]; K] {
        let values = bytes.as_chunks().0.first_chunk();
        *values.expect("a row has the whole cell")
    };
    let (steps, rest) = out.as_chunks_mut().0.as_chunks_mut().0.as_chunks_mut::<ROWS>();
    let mut at = 0;
    for step in steps {
        // The last row can end with its cell.
        let rows = &cells.bytes[at..at + (ROWS - 1) * stride + K * N];
        let values: [_; ROWS] = std::array::from_fn(|row| cell(&rows[row * stride..]));
        *step = values.map(|cell| cell.map(make));
        at += ROWS * stride;
    }
    for out in rest {
        *out = cell(&cells.bytes[at..]).map(make);
        at += stride;
    }
}

/// Make cells of `count` values in steps of `K` values, which a processor does at once. The last step also writes to
/// the next cell, whose turn comes later. This leaves out the last cells, where there is no room for that, and returns
/// how many are done.
#[inline(always)]
fn short<const N: usize, const M: usize, const K: usize>(
    cells: Cells<'_>,
    out: &mut [u8],
    count: usize,
    make: &(impl Fn([u8; N]) -> [u8; M] + Copy),
) -> usize {
    let steps = count.div_ceil(K);
    let (read, written) = (steps * K * N, steps * K * M);
    let room = count * M;
    let (Some(from), Some(to)) = (cells.bytes.len().checked_sub(read), out.len().checked_sub(written)) else {
        return 0;
    };
    let n = (from / cells.stride + 1).min(to / room + 1);
    for row in 0..n {
        let from = cells.bytes[row * cells.stride..][..read]
            .as_chunks::<N>()
            .0
            .as_chunks::<K>()
            .0;
        let to = out[row * room..][..written]
            .as_chunks_mut::<M>()
            .0
            .as_chunks_mut::<K>()
            .0;
        for (from, to) in from.iter().zip(to) {
            *to = from.map(*make);
        }
    }
    n
}

/// One byte for each bit. The first bit is the highest one of the first byte.
#[inline(always)]
fn bits(cells: Cells<'_>, out: &mut [u8]) {
    let eight = |byte: u8| {
        let copies = u64::from(byte) * 0x0101_0101_0101_0101;
        // Each byte keeps the bit that it stands for, and adding 127 then sets the highest one.
        let kept = copies & u64::from_be_bytes([0x80, 0x40, 0x20, 0x10, 8, 4, 2, 1]);
        (((kept + 0x7F7F_7F7F_7F7F_7F7F) >> 7) & 0x0101_0101_0101_0101).to_be_bytes()
    };
    let size = cells.repeat.div_ceil(8);
    if size == 0 {
        return;
    }
    for (from, to) in cells.bytes.chunks(cells.stride).zip(out.chunks_exact_mut(cells.repeat)) {
        let (whole, rest) = to.as_chunks_mut::<8>();
        for (from, to) in from[..size].iter().zip(&mut *whole) {
            *to = eight(*from);
        }
        if !rest.is_empty() {
            rest.copy_from_slice(&eight(from[size - 1])[..rest.len()]);
        }
    }
}

struct Scaled<'a> {
    dtype: DType,
    scale: Scale,
    cells: Cells<'a>,
    out: &'a mut [u8],
}

/// These loops have many constants. In one function with the loops of all other columns there are not enough registers
/// for them, and then each step moves them about.
#[inline(never)]
fn scaled(dtype: DType, scale: Scale, cells: Cells<'_>, out: &mut [u8]) {
    with_wide_vectors(Scaled {
        dtype,
        scale,
        cells,
        out,
    });
}

impl Work for Scaled<'_> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        make_scaled(self.dtype, self.scale, self.cells, self.out);
    }
}

#[inline(always)]
fn make_scaled(dtype: DType, Scale { scale, zero, null }: Scale, cells: Cells<'_>, out: &mut [u8]) {
    macro_rules! integers {
        ($type:ty) => {{
            let make = |number: $type| number as f64 * scale + zero;
            // A missing value that the type cannot hold is in no cell.
            match null.and_then(|null| <$type>::try_from(null).ok()) {
                Some(null) => each(cells, out, 1, |bytes| {
                    let number = <$type>::from_be_bytes(bytes);
                    let made = if number == null { f64::NAN } else { make(number) };
                    made.to_ne_bytes()
                }),
                None => each(cells, out, 1, |bytes| make(<$type>::from_be_bytes(bytes)).to_ne_bytes()),
            }
        }};
    }
    // All are computed with 64 bits, and those that become 32 are rounded once, as CFITSIO does it.
    macro_rules! reals {
        ($type:ty as $made:ty, $parts:expr) => {
            each(cells, out, $parts, |bytes| {
                ((<$type>::from_be_bytes(bytes) as f64 * scale + zero) as $made).to_ne_bytes()
            })
        };
    }
    match dtype {
        DType::UInt8 => integers!(u8),
        DType::Int8 => integers!(i8),
        DType::UInt16 => integers!(u16),
        DType::Int16 => integers!(i16),
        DType::UInt32 => integers!(u32),
        DType::Int32 => integers!(i32),
        DType::UInt64 => integers!(u64),
        DType::Int64 => integers!(i64),
        DType::Float32 => reals!(f32 as f64, 1),
        DType::Float64 => reals!(f64 as f64, 1),
        // Both parts of a complex number are scaled, which CFITSIO does as well.
        DType::Complex64 => reals!(f32 as f32, 2),
        DType::Complex128 => reals!(f64 as f64, 2),
        DType::Bool | DType::Float16 | DType::BFloat16 => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cells_between_others_become_the_same_values_as_cells_side_by_side() {
        let scale = Scale {
            scale: 0.5,
            zero: 3.0,
            null: Some(0x0202),
        };
        // How the values are made, and the bytes of a value there and here.
        let ways = [
            (How::Copy, 1, 1),
            (How::Flip1(1 << 7), 1, 1),
            (How::Swap2(1 << 15), 2, 2),
            (How::Swap4(0), 4, 4),
            (How::Swap8(1 << 63), 8, 8),
            (How::SwapPairs4, 8, 8),
            (How::SwapPairs8, 16, 16),
            (How::Logical, 1, 1),
            (How::Bit(2), 1, 1),
            (How::Places { is_long: true }, 16, 16),
            (How::Places { is_long: false }, 8, 16),
            (How::Scale(DType::Int16, scale), 2, 8),
        ];
        for (how, size, room) in ways {
            for repeat in [1, 2, 3, 4, 5, 9, 33, 70] {
                for (gap, rows) in [0, 1, 30, 200]
                    .into_iter()
                    .flat_map(|gap| (1..=9).map(move |rows| (gap, rows)))
                {
                    let (cell, stride) = (repeat * size, repeat * size + gap);
                    // The last row ends with its cell.
                    let bytes: Vec<u8> = (0..(rows - 1) * stride + cell)
                        .map(|i| b"T1\x01F\x02\x02\0\xFE"[i * i % 8])
                        .collect();
                    let make = |bytes, stride, out: &mut [u8]| {
                        let cells = Cells { bytes, stride, repeat };
                        how.run(cells, out).unwrap();
                    };
                    let mut one_by_one = vec![0; rows * repeat * room];
                    for (row, out) in one_by_one.chunks_exact_mut(repeat * room).enumerate() {
                        make(&bytes[row * stride..][..cell], cell, out);
                    }
                    let mut out = vec![0; one_by_one.len()];
                    make(&bytes, stride, &mut out);
                    assert!(
                        out == one_by_one,
                        "{how:?}, {rows} rows of {repeat} values, {gap} bytes apart"
                    );
                }
            }
        }
    }
}
