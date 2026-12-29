//! From what the caller has to the bytes of a column.

use std::borrow::Cow;

use bolide_base::array::typed;
use bolide_base::numbers::Numbers;
use bolide_base::{DType, Element, Error, Result};
use bolide_pack::wide::{Work, with_wide_vectors};
use torchfits_compat::file::File;
use torchfits_compat::formats::{
    self, Print, TBIT, TBYTE, TCOMPLEX, TDBLCOMPLEX, TDOUBLE, TFLOAT, TLOGICAL, TLONG, TLONGLONG, TSBYTE, TSHORT,
    TSTRING, TULONG, TULONGLONG, TUSHORT,
};
use torchfits_compat::numbers::{self, Meaning};
use torchfits_compat::structure::{ASCII_TBL, Column, NULL_UNDEFINED};
use torchfits_compat::{errors, heap, status};

use super::texts::{self, Texts};

/// What goes into a column.
pub enum Payload<'a> {
    /// Numbers or truth values. The first axis is that of the rows, and there can be one more.
    Numbers(&'a dyn Numbers),
    /// Truth values, and which of them are missing.
    Logicals(&'a dyn Numbers, &'a dyn Numbers),
    /// A text for each row.
    Texts(Texts<'a>),
    /// Arrays of different lengths.
    Arrays(Lists<'a>),
    /// Nothing in any row, of which there are so many, or as many as the others have.
    Missing(Option<usize>),
}

impl Payload<'_> {
    /// Whether these are the very numbers that a column of a binary table stores in so many rows, so that nothing is
    /// left to decide about them.
    pub fn is_as_stored(&self, column: &Column, rows: usize) -> bool {
        let Payload::Numbers(from) = self else { return false };
        let repeat = column.trepeat.max(0) as usize;
        let fits = match *from.shape() {
            [found] => found == rows && repeat == 1,
            [found, each] => found == rows && repeat == each && each > 1,
            _ => false,
        };
        let dtype = match column.tdatatype {
            TLOGICAL => Some(DType::Bool),
            code => stored_type(code),
        };
        fits && (column.tscale, column.tzero) == (1.0, 0.0) && dtype == Some(from.dtype())
    }
}

/// An array of variable length. Its numbers lie side by side, in the order of bytes of this machine.
#[derive(Clone)]
pub struct Row<'a> {
    /// The type of its numbers.
    pub dtype: DType,
    /// The numbers themselves.
    pub bytes: Cow<'a, [u8]>,
}

impl Row<'_> {
    /// How many numbers it has.
    pub fn count(&self) -> usize {
        self.bytes.len() / self.dtype.size()
    }
}

/// An array of variable length for each row.
pub enum Lists<'a> {
    /// Every row has memory of its own.
    Each(Vec<Row<'a>>),
    /// The numbers of all rows one after the other, where those of each row begin, and where the last ones end.
    Joined(Row<'a>, &'a [usize]),
}

impl<'a> Lists<'a> {
    /// How many rows there are.
    pub fn rows(&self) -> usize {
        match self {
            Lists::Each(rows) => rows.len(),
            Lists::Joined(_, starts) => starts.len().saturating_sub(1),
        }
    }

    /// How many numbers a row has.
    pub fn count(&self, row: usize) -> usize {
        match self {
            Lists::Each(rows) => rows[row].count(),
            Lists::Joined(_, starts) => starts[row + 1] - starts[row],
        }
    }

    /// How many numbers each row has.
    pub fn counts(&self) -> impl Iterator<Item = usize> {
        (0..self.rows()).map(|row| self.count(row))
    }

    fn bytes(&self, row: usize) -> &[u8] {
        match self {
            Lists::Each(rows) => &rows[row].bytes,
            Lists::Joined(all, starts) => {
                let size = all.dtype.size();
                &all.bytes[starts[row] * size..starts[row + 1] * size]
            }
        }
    }

    /// Every array, or a single one with the numbers of all rows.
    pub fn whole(&self) -> &[Row<'a>] {
        match self {
            Lists::Each(rows) => rows,
            Lists::Joined(all, starts) if starts.len() > 1 => std::slice::from_ref(all),
            Lists::Joined(..) => &[],
        }
    }

    /// The array of each row for itself.
    fn apart(self) -> Vec<Row<'a>> {
        let (all, starts) = match self {
            Lists::Each(rows) => return rows,
            Lists::Joined(all, starts) => (all, starts),
        };
        let (dtype, size) = (all.dtype, all.dtype.size());
        let row = |ends: &[usize]| {
            let place = ends[0] * size..ends[1] * size;
            let bytes = match &all.bytes {
                Cow::Borrowed(bytes) => Cow::Borrowed(&bytes[place]),
                Cow::Owned(bytes) => Cow::Owned(bytes[place].to_vec()),
            };
            Row { dtype, bytes }
        };
        starts.windows(2).map(row).collect()
    }
}

/// How numbers become those of a file.
#[derive(Clone, Copy, Debug)]
pub(super) enum Change {
    /// The same bits in the order of bytes that a file has. Complex numbers consist of two units. The first bit of each
    /// number can change, which stands for an offset.
    Swap {
        size: usize,
        unit: usize,
        flips: bool,
        swaps: bool,
    },
    /// One byte for a truth value, `T` or `F`.
    Logical,
    /// Every eight truth values become a byte.
    Bits,
    /// Everything else, with scaling. Complex numbers have two parts. In a column of integers, `null` is for NaN.
    Convert {
        dtype: DType,
        code: i32,
        meaning: Meaning,
        parts: usize,
        null: Option<i64>,
    },
    /// Text in a field of so many bytes.
    Print {
        dtype: DType,
        print: Print,
        meaning: Meaning,
        width: usize,
    },
}

/// The letter for each byte of a truth value. Compilers make a branch of anything else in a loop over rows, and nobody
/// can guess where values go that look like chance.
const LETTERS: [u8; 256] = {
    let mut letters = [b'T'; 256];
    letters[0] = b'F';
    letters
};

const PLAIN: Meaning = Meaning { scale: 1.0, zero: 0.0 };
/// So many numbers are checked at once.
const AT_ONCE: usize = 4096;

/// The type of numbers that a column has.
fn stored_type(code: i32) -> Option<DType> {
    Some(match code {
        TBYTE => DType::UInt8,
        TSBYTE => DType::Int8,
        TSHORT => DType::Int16,
        TUSHORT => DType::UInt16,
        TLONG => DType::Int32,
        TULONG => DType::UInt32,
        TLONGLONG => DType::Int64,
        TULONGLONG => DType::UInt64,
        TFLOAT => DType::Float32,
        TDOUBLE => DType::Float64,
        TCOMPLEX => DType::Complex64,
        TDBLCOMPLEX => DType::Complex128,
        _ => return None,
    })
}

/// Whether a column with this code, if it has integers, can have this one.
pub(super) fn can_have(code: i32, number: i64) -> bool {
    stored_type(code.abs()).is_none_or(|stored| has(stored, number))
}

/// Whether a column with such integers can have this one.
fn has(stored: DType, number: i64) -> bool {
    match stored {
        DType::UInt8 => u8::try_from(number).is_ok(),
        DType::Int8 => i8::try_from(number).is_ok(),
        DType::UInt16 => u16::try_from(number).is_ok(),
        DType::Int16 => i16::try_from(number).is_ok(),
        DType::UInt32 => u32::try_from(number).is_ok(),
        DType::Int32 => i32::try_from(number).is_ok(),
        DType::UInt64 => u64::try_from(number).is_ok(),
        _ => true,
    }
}

impl Change {
    /// `is_swapped` tells that the numbers do not have the order of bytes of this machine.
    pub fn swap(dtype: DType, flips: bool, is_swapped: bool) -> Change {
        let swaps = is_swapped != cfg!(target_endian = "little");
        Change::Swap {
            size: dtype.size(),
            unit: dtype.unit(),
            flips,
            swaps,
        }
    }

    /// How numbers of a type go into a column. If `is_stored`, they are what the file has, whatever TSCAL and TZERO
    /// say.
    pub fn new((dtype, is_swapped): (DType, bool), column: &Column, is_ascii: bool, is_stored: bool) -> Option<Change> {
        let is_shifted = !is_stored && (column.tscale, column.tzero) == (1.0, 32768.0);
        let code = match column.tdatatype.abs() {
            // The offset for unsigned numbers means that the file has signed ones, also under this letter.
            TUSHORT if is_shifted => TSHORT,
            code => code,
        };
        let is_truth = matches!(dtype, DType::Bool | DType::UInt8);
        let meaning = Meaning {
            scale: column.tscale,
            zero: column.tzero,
        };
        let meaning = if is_stored { PLAIN } else { meaning };
        let is_number = !matches!(
            dtype,
            DType::Bool | DType::Float16 | DType::BFloat16 | DType::Complex64 | DType::Complex128
        );
        if is_ascii {
            let print = formats::print(column.format()).filter(|_| is_number)?;
            return Some(Change::Print {
                dtype,
                print,
                meaning,
                width: column.twidth as usize,
            });
        }
        if code == TBIT && is_truth {
            return Some(Change::Bits);
        } else if code == TLOGICAL && is_truth {
            return Some(Change::Logical);
        }
        let stored = stored_type(code)?;
        let same = |flips| Some(Change::swap(dtype, flips, is_swapped));
        if dtype == stored && meaning == PLAIN {
            return same(false);
        }
        let shift = match (dtype, stored) {
            (DType::Int8, DType::UInt8) => -128.0,
            (DType::UInt16, DType::Int16) => 32768.0,
            (DType::UInt32, DType::Int32) => 2147483648.0,
            (DType::UInt64, DType::Int64) => 9223372036854775808.0,
            _ => f64::NAN,
        };
        if meaning.scale == 1.0 && meaning.zero == shift {
            return same(true);
        }
        let part = |dtype| match dtype {
            DType::Complex64 => Some(DType::Float32),
            DType::Complex128 => Some(DType::Float64),
            _ => None,
        };
        Some(match (part(dtype), part(stored)) {
            (Some(dtype), Some(stored)) => {
                let code = if stored == DType::Float32 { TFLOAT } else { TDOUBLE };
                Change::Convert {
                    dtype,
                    code,
                    meaning,
                    parts: 2,
                    null: None,
                }
            }
            // `numbers::write` does not know the last one, which no file should have.
            (None, None) if is_number && code != TULONGLONG => Change::Convert {
                dtype,
                code,
                meaning,
                parts: 1,
                null: Some(column.tnull).filter(|&null| null != NULL_UNDEFINED && has(stored, null)),
            },
            _ => return None,
        })
    }

    /// Whether nothing can be wrong with the numbers.
    fn always_fits(&self) -> bool {
        match *self {
            Change::Swap { .. } | Change::Logical | Change::Bits => true,
            // Only a `f64` can be larger than every other float.
            Change::Convert {
                dtype, code, meaning, ..
            } => meaning == PLAIN && (code == TDOUBLE || code == TFLOAT && dtype != DType::Float64),
            Change::Print {
                dtype,
                print,
                meaning,
                width,
            } => always_fits(dtype, print, meaning, width),
        }
    }

    /// The place of the first number that the column cannot hold, and its text. They have the order of bytes of this
    /// machine.
    fn find_wrong(&self, numbers: &[u8]) -> Option<(usize, String)> {
        let (dtype, parts) = match *self {
            Change::Convert { dtype, parts, .. } => (dtype, parts),
            Change::Print { dtype, .. } => (dtype, 1),
            _ => return None,
        };
        let size = dtype.size();
        let mut pieces = numbers.chunks(AT_ONCE * size).enumerate();
        let (piece, numbers) = pieces.find(|(_, numbers)| self.is_wrong(numbers))?;
        let (index, number) = numbers
            .chunks_exact(size)
            .enumerate()
            .find(|(_, number)| self.is_wrong(number))?;
        Some(((piece * AT_ONCE + index) / parts, text_of(dtype, number)))
    }

    fn is_wrong(&self, numbers: &[u8]) -> bool {
        match *self {
            Change::Convert {
                dtype,
                code: code @ (TFLOAT | TDOUBLE),
                meaning,
                ..
            } => becomes_infinite(dtype, numbers, meaning, code == TDOUBLE),
            Change::Convert {
                dtype,
                code,
                meaning,
                null,
                ..
            } => for_type(dtype, IsOutside(numbers, code, meaning, null)),
            Change::Print { dtype, width, .. } => {
                let mut cells = vec![0; numbers.len() / dtype.size() * width];
                self.run(numbers, 1, &mut cells, width)
            }
            _ => false,
        }
    }

    /// The bytes in the file of so many numbers side by side.
    pub fn bytes(&self, count: usize) -> usize {
        match *self {
            Change::Swap { size, .. } => count * size,
            Change::Logical => count,
            Change::Bits => count.div_ceil(8),
            Change::Convert { code, parts, .. } => count * parts * stored_type(code).map_or(1, DType::size),
            Change::Print { width, .. } => count * width,
        }
    }

    /// Write cells with `each` numbers, which begin `stride` bytes apart. It tells whether a number did not fit.
    pub fn run(&self, from: &[u8], each: usize, out: &mut [u8], stride: usize) -> bool {
        match *self {
            Change::Swap {
                size,
                unit,
                flips,
                swaps,
            } => {
                let cell = each * size;
                if swaps {
                    with_wide_vectors(Swap::<true> {
                        from,
                        unit,
                        flips,
                        cell,
                        out,
                        stride,
                    });
                } else if flips || cell != stride {
                    with_wide_vectors(Swap::<false> {
                        from,
                        unit,
                        flips,
                        cell,
                        out,
                        stride,
                    });
                } else {
                    out.copy_from_slice(from);
                }
            }
            Change::Logical => {
                if each == 1 {
                    one_in_each_row(from, out, stride, |&[is_true]| [LETTERS[usize::from(is_true)]]);
                } else {
                    for (from, out) in from.chunks_exact(each).zip(out.chunks_mut(stride)) {
                        for (out, &is_true) in out.iter_mut().zip(from) {
                            *out = if is_true == 0 { b'F' } else { b'T' };
                        }
                    }
                }
            }
            Change::Bits => {
                for (from, out) in from.chunks_exact(each).zip(out.chunks_mut(stride)) {
                    for (out, from) in out.iter_mut().zip(from.chunks(8)) {
                        let bits = from
                            .iter()
                            .enumerate()
                            .map(|(i, &is_true)| u8::from(is_true != 0) << (7 - i));
                        *out = bits.sum();
                    }
                }
            }
            Change::Convert {
                dtype,
                code,
                meaning,
                parts,
                null,
            } => {
                let size = stored_type(code).map_or(1, DType::size);
                let convert = Convert {
                    from,
                    each: each * parts,
                    out,
                    stride,
                    size,
                    code,
                    meaning,
                    null,
                };
                return for_type(dtype, convert);
            }
            Change::Print {
                dtype,
                print,
                meaning,
                width,
            } => {
                return for_type(
                    dtype,
                    PrintAll {
                        from,
                        each,
                        out,
                        stride,
                        width,
                        print,
                        meaning,
                    },
                );
            }
        }
        false
    }
}

/// Write one cell into each row, whose cells begin `stride` bytes apart. The last row can end with its cell.
#[inline(always)]
pub(super) fn one_in_each_row<const N: usize>(
    from: &[u8],
    out: &mut [u8],
    stride: usize,
    change: impl Fn(&[u8; N]) -> [u8; N],
) {
    let Some((last, from)) = from.as_chunks::<N>().0.split_last() else {
        return;
    };
    // The compiler sees here that each row has room, so that it does not ask for every one of them.
    assert!(stride >= N, "a cell is longer than its row");
    let (rows, end) = out.split_at_mut(from.len() * stride);
    for (from, out) in from.iter().zip(rows.chunks_exact_mut(stride)) {
        *out.first_chunk_mut().expect("a row has the whole cell") = change(from);
    }
    *end.first_chunk_mut().expect("there is room for a cell") = change(last);
}

struct Swap<'a, const SWAPS: bool> {
    from: &'a [u8],
    unit: usize,
    flips: bool,
    cell: usize,
    out: &'a mut [u8],
    stride: usize,
}

impl<const SWAPS: bool> Work for Swap<'_, SWAPS> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        let Swap {
            from,
            unit,
            flips,
            cell,
            out,
            stride,
        } = self;
        macro_rules! swap {
            ($type:ty) => {{
                const N: usize = size_of::<$type>();
                let flip: $type = if flips { 1 << (<$type>::BITS - 1) } else { 0 };
                let flip = <$type>::from_ne_bytes(flip.to_be_bytes());
                let change = |from: &[u8; N]| {
                    let number = <$type>::from_ne_bytes(*from);
                    (if SWAPS { number.swap_bytes() } else { number } ^ flip).to_ne_bytes()
                };
                if stride == cell {
                    for (from, out) in from.as_chunks::<N>().0.iter().zip(out.as_chunks_mut::<N>().0) {
                        *out = change(from);
                    }
                    return;
                }
                // Loops for short arrays, such as a color or a place in space, in which the compiler knows the length.
                macro_rules! short {
                    ($count:literal) => {
                        one_in_each_row::<{ $count * N }>(from, out, stride, |from| {
                            let mut cell = *from;
                            cell.as_chunks_mut::<N>()
                                .0
                                .iter_mut()
                                .for_each(|number| *number = change(number));
                            cell
                        })
                    };
                }
                match cell / N {
                    1 => short!(1),
                    2 => short!(2),
                    3 => short!(3),
                    4 => short!(4),
                    5 => short!(5),
                    _ => {
                        for (from, out) in from.chunks_exact(cell).zip(out.chunks_mut(stride)) {
                            for (from, out) in from.as_chunks::<N>().0.iter().zip(out.as_chunks_mut::<N>().0) {
                                *out = change(from);
                            }
                        }
                    }
                }
            }};
        }
        match unit {
            1 => swap!(u8),
            2 => swap!(u16),
            4 => swap!(u32),
            _ => swap!(u64),
        }
    }
}

/// Numbers of the caller, in the order of bytes of this machine.
pub(super) fn in_order<'b>(from: &'b dyn Numbers, first: usize, count: usize, room: &'b mut Vec<u8>) -> Cow<'b, [u8]> {
    let bytes = from.part(first, count, room);
    if !from.is_swapped() {
        return Cow::Borrowed(bytes);
    }
    let (dtype, mut turned) = (from.dtype(), vec![0; bytes.len()]);
    let turn = Change::Swap {
        size: dtype.size(),
        unit: dtype.unit(),
        flips: false,
        swaps: true,
    };
    turn.run(bytes, 1, &mut turned, dtype.size());
    Cow::Owned(turned)
}

/// Something that works with numbers of any type.
pub(super) trait ForType {
    fn run<T: numbers::Number + Exact>(self, read: impl Fn(&[u8]) -> T) -> bool;
}

pub(super) fn for_type(dtype: DType, work: impl ForType) -> bool {
    macro_rules! read {
        ($type:ty) => {
            work.run(|bytes| <$type>::from_ne_bytes(*bytes.first_chunk().expect("these are whole numbers")))
        };
    }
    match dtype {
        DType::UInt8 => read!(u8),
        DType::Int8 => read!(i8),
        DType::UInt16 => read!(u16),
        DType::Int16 => read!(i16),
        DType::UInt32 => read!(u32),
        DType::Int32 => read!(i32),
        DType::UInt64 => read!(u64),
        DType::Int64 => read!(i64),
        DType::Float32 => read!(f32),
        _ => read!(f64),
    }
}

/// Numbers where they are, or a copy if the processor cannot read them there.
fn numbers_of<T: Element>(from: &[u8], read: impl Fn(&[u8]) -> T) -> Cow<'_, [T]> {
    match typed(from) {
        Some(numbers) => Cow::Borrowed(numbers),
        None => from.chunks_exact(size_of::<T>()).map(read).collect(),
    }
}

/// Whether some number does not fit into integers with this code and meaning, or is NaN without a TNULL.
struct IsOutside<'a>(&'a [u8], i32, Meaning, Option<i64>);

impl ForType for IsOutside<'_> {
    fn run<T: numbers::Number + Exact>(self, read: impl Fn(&[u8]) -> T) -> bool {
        let IsOutside(from, code, meaning, null) = self;
        let values = numbers_of(from, read);
        if code == TLONGLONG && !T::IS_REAL && has_own_offset(meaning) {
            return values.iter().any(|&value| less(value, meaning.zero as i128).is_none());
        }
        null.is_none() && has_nan(&values) || numbers::overflows(code, &values, meaning).unwrap_or(true)
    }
}

fn has_nan<T: numbers::Number>(values: &[T]) -> bool {
    struct Look<'a, T>(&'a [T]);

    impl<T: numbers::Number> Work for Look<'_, T> {
        type Result = bool;

        #[inline(always)]
        fn run(self) -> bool {
            // To look at all of them is faster than to stop at the first one.
            self.0.iter().fold(false, |any, value| any | value.to_f64().is_nan())
        }
    }

    T::IS_REAL && with_wide_vectors(Look(values))
}

/// Whether some finite number becomes an infinite one when it is scaled, or rounded to a float with 4 bytes.
pub(super) fn becomes_infinite(dtype: DType, from: &[u8], meaning: Meaning, is_double: bool) -> bool {
    struct Growth<'a>(&'a [u8], Meaning, f64);

    impl ForType for Growth<'_> {
        fn run<T: numbers::Number + Exact>(self, read: impl Fn(&[u8]) -> T) -> bool {
            let Growth(from, meaning, limit) = self;
            with_wide_vectors(Grows {
                from,
                read,
                meaning,
                limit,
            })
        }
    }

    // The smallest number that a `f32` has not.
    const TOO_LARGE: f64 = f64::from_bits(0x47ef_ffff_f000_0000);
    let limit = if is_double { f64::INFINITY } else { TOO_LARGE };
    for_type(dtype, Growth(from, meaning, limit))
}

struct Grows<'a, F> {
    from: &'a [u8],
    read: F,
    meaning: Meaning,
    limit: f64,
}

impl<T: numbers::Number, F: Fn(&[u8]) -> T> Work for Grows<'_, F> {
    type Result = bool;

    #[inline(always)]
    fn run(self) -> bool {
        let Grows {
            from,
            read,
            meaning: Meaning { scale, zero },
            limit,
        } = self;
        let values = from.chunks_exact(size_of::<T>()).map(|bytes| read(bytes).to_f64());
        let grows = |value: f64, number: f64| {
            let fits = number.abs() < limit;
            value.is_finite() & !fits
        };
        // A division takes longer than all of the rest.
        if (scale, zero) == (1.0, 0.0) {
            values.fold(false, |any, value| any | grows(value, value))
        } else {
            values.fold(false, |any, value| any | grows(value, (value - zero) / scale))
        }
    }
}

/// The number that these bytes are, for the text of an error.
pub(super) fn text_of(dtype: DType, bytes: &[u8]) -> String {
    struct Show<'a>(&'a [u8], &'a mut String);

    impl ForType for Show<'_> {
        fn run<T: numbers::Number + Exact>(self, read: impl Fn(&[u8]) -> T) -> bool {
            *self.1 = format!("{:?}", read(self.0));
            false
        }
    }

    let mut text = String::new();
    for_type(dtype, Show(bytes, &mut text));
    text
}

/// Integers whose digits a `f64` may lack.
pub(super) trait Exact: Element + std::fmt::Debug {
    fn digits(self) -> Option<i128>;
}

macro_rules! exact {
    ($($type:ty)*) => {$(impl Exact for $type {
        fn digits(self) -> Option<i128> {
            Some(self.into())
        }
    })*};
}
exact!(u8 i8 u16 i16 u32 i32 u64 i64);

impl Exact for f32 {
    fn digits(self) -> Option<i128> {
        None
    }
}

impl Exact for f64 {
    fn digits(self) -> Option<i128> {
        None
    }
}

struct Convert<'a> {
    from: &'a [u8],
    each: usize,
    out: &'a mut [u8],
    stride: usize,
    size: usize,
    code: i32,
    meaning: Meaning,
    null: Option<i64>,
}

impl ForType for Convert<'_> {
    fn run<T: numbers::Number + Exact>(self, read: impl Fn(&[u8]) -> T) -> bool {
        let Convert {
            from,
            each,
            out,
            stride,
            size,
            code,
            meaning,
            null,
        } = self;
        let values = numbers_of(from, read);
        let is_real = matches!(code, TFLOAT | TDOUBLE);
        let mut overflow = false;
        if code == TLONGLONG && !T::IS_REAL && has_own_offset(meaning) {
            overflow = subtract(&values, meaning.zero as i128, each, out, stride);
        } else if each == 1 {
            overflow = numbers::write(code, &values, meaning, out, stride).unwrap_or(true);
        } else {
            for (values, out) in values.chunks_exact(each).zip(out.chunks_mut(stride)) {
                overflow |= numbers::write(code, values, meaning, out, size).unwrap_or(true);
            }
        }
        // CFITSIO makes some number of NaN. Without a TNULL, `is_wrong` lets none come here.
        if let Some(null) = null.filter(|_| !is_real && has_nan(&values)) {
            let missing = values.iter().enumerate().filter(|(_, value)| value.to_f64().is_nan());
            for (index, _) in missing {
                let cell = &mut out[index / each * stride + index % each * size..][..size];
                cell.copy_from_slice(&null.to_be_bytes()[8 - size..]);
            }
        }
        overflow
    }
}

/// Whether a column of long integers has a whole TZERO of its own. The one of unsigned integers is in good hands with
/// `numbers::write`, but all others are subtracted from a `f64` there, as in CFITSIO, which lacks digits of the values.
fn has_own_offset(Meaning { scale, zero }: Meaning) -> bool {
    scale == 1.0 && zero.fract() == 0.0 && zero != 0.0 && zero != 9223372036854775808.0
}

/// The long integer that is less than this one by `zero`, if there is one.
fn less(value: impl Exact, zero: i128) -> Option<i64> {
    i64::try_from(value.digits()?.checked_sub(zero)?).ok()
}

/// Write long integers, which are less than their values by `zero`. It tells whether one does not fit.
fn subtract(values: &[impl Exact], zero: i128, each: usize, out: &mut [u8], stride: usize) -> bool {
    let mut overflow = false;
    for (values, out) in values.chunks_exact(each).zip(out.chunks_mut(stride)) {
        for (value, out) in values.iter().zip(out.as_chunks_mut().0) {
            let number = less(*value, zero);
            overflow |= number.is_none();
            *out = number.unwrap_or(0).to_be_bytes();
        }
    }
    overflow
}

struct PrintAll<'a> {
    from: &'a [u8],
    each: usize,
    out: &'a mut [u8],
    stride: usize,
    width: usize,
    print: Print,
    meaning: Meaning,
}

impl ForType for PrintAll<'_> {
    fn run<T: numbers::Number + Exact>(self, read: impl Fn(&[u8]) -> T) -> bool {
        use std::io::Write;

        let PrintAll {
            from,
            each,
            out,
            stride,
            width,
            print,
            meaning,
        } = self;
        let is_whole = meaning == PLAIN
            && print
                == Print {
                    letter: b'f',
                    decimals: 0,
                };
        let mut overflow = false;
        for (from, out) in from.chunks_exact(size_of::<T>() * each).zip(out.chunks_mut(stride)) {
            for (from, out) in from.chunks_exact(size_of::<T>()).zip(out.chunks_mut(width)) {
                let value = read(from);
                let Some(digits) = value.digits().filter(|_| is_whole) else {
                    overflow |= numbers::write_text(&[value], print, meaning, width, out, width);
                    continue;
                };
                let mut text = [0; 40];
                let mut rest = &mut text[..];
                let _ = write!(rest, "{digits}");
                let length = 40 - rest.len();
                overflow |= length > out.len();
                let shown = length.min(out.len());
                let (blanks, field) = out.split_at_mut(out.len() - shown);
                blanks.fill(b' ');
                field.copy_from_slice(&text[..shown]);
            }
        }
        overflow
    }
}

/// How the cells of a column are made.
pub(super) enum How<'a> {
    Numbers {
        from: &'a dyn Numbers,
        nulls: Option<&'a dyn Numbers>,
        each: usize,
        change: Change,
    },
    /// Texts, cut or filled up with blanks. A cell can have several parts.
    Texts { texts: Texts<'a>, part: usize },
    /// The same in every row.
    Same(Vec<u8>),
    /// Lengths and places of arrays.
    Places { places: Vec<(u64, u64)>, is_long: bool },
}

/// A column that is ready to be written.
pub(super) struct Put<'a> {
    /// The number of the column, counted from 0.
    pub index: usize,
    /// The first byte of its cells in a row, and how many there are.
    pub start: usize,
    pub size: usize,
    pub how: How<'a>,
    /// Fields of an ASCII table that mean a missing number, and their text.
    pub missing: (Vec<usize>, Vec<u8>),
}

impl Put<'_> {
    /// Write the cells of `count` rows from the row `first` on. Each has `row` bytes, and `rows` begins with this one,
    /// but without its first `skipped` bytes. All numbers have to fit, see [`Target::prepare`].
    pub fn write(&self, first: usize, count: usize, rows: &mut [u8], row: usize, skipped: usize, room: &mut Vec<u8>) {
        if self.size > 0 && count > 0 {
            let start = self.start - skipped;
            let end = (count - 1) * row + start + self.size;
            self.fill(first, count, &mut rows[start..end], row, room);
        }
    }

    /// The same for memory that begins with the first cell.
    fn fill(&self, first: usize, count: usize, out: &mut [u8], row: usize, room: &mut Vec<u8>) {
        match &self.how {
            How::Numbers {
                from,
                nulls,
                each,
                change,
            } => {
                let (at, numbers) = (first * each, count * each);
                if let Change::Swap { .. } = change {
                    change.run(from.part(at, numbers, room), *each, out, row);
                } else {
                    change.run(&in_order(*from, at, numbers, room), *each, out, row);
                }
                if let Some(nulls) = nulls {
                    let mut room = Vec::new();
                    let nulls = nulls.part(at, numbers, &mut room).chunks_exact(*each);
                    for (out, nulls) in out.chunks_mut(row).zip(nulls) {
                        let missing = out.iter_mut().zip(nulls).filter(|(_, is_null)| **is_null != 0);
                        missing.for_each(|(out, _)| *out = 0);
                    }
                }
            }
            How::Texts { texts, part } => texts.write(first, self.size, *part, out, row),
            How::Same(cell) => {
                for out in out.chunks_mut(row) {
                    out[..self.size].copy_from_slice(cell);
                }
            }
            How::Places { places, is_long } => {
                for (&(length, at), out) in places[first..].iter().zip(out.chunks_mut(row)) {
                    // An array without numbers is nowhere.
                    let at = if length > 0 { at } else { 0 };
                    if *is_long {
                        out[..8].copy_from_slice(&length.to_be_bytes());
                        out[8..16].copy_from_slice(&at.to_be_bytes());
                    } else {
                        out[..4].copy_from_slice(&(length as u32).to_be_bytes());
                        out[4..8].copy_from_slice(&(at as u32).to_be_bytes());
                    }
                }
            }
        }
        let (missing, text) = &self.missing;
        let begin = missing.partition_point(|&index| index < first);
        for index in missing[begin..].iter().take_while(|&&index| index < first + count) {
            out[(index - first) * row..][..self.size].copy_from_slice(text);
        }
    }

    /// The row of the first number that the column cannot hold, and its text.
    fn find_wrong(&self) -> Option<(usize, String)> {
        let How::Numbers { from, each, change, .. } = &self.how else {
            return None;
        };
        if change.always_fits() {
            return None;
        }
        let (count, mut room) = (from.count(), Vec::new());
        (0..count).step_by(AT_ONCE).find_map(|first| {
            let these = first..count.min(first + AT_ONCE);
            let numbers = in_order(*from, first, these.len(), &mut room);
            let missing = &self.missing.0;
            if missing.partition_point(|&row| row < first) == missing.partition_point(|&row| row < these.end) {
                let (index, value) = change.find_wrong(&numbers)?;
                return Some(((first + index) / each, value));
            }
            // Something else is written for those that are missing, one in each row.
            let there: Vec<_> = these.filter(|index| missing.binary_search(index).is_err()).collect();
            let size = from.dtype().size();
            let numbers = there
                .iter()
                .flat_map(|index| &numbers[(index - first) * size..][..size]);
            let (index, value) = change.find_wrong(&numbers.copied().collect::<Vec<_>>())?;
            Some((there[index], value))
        })
    }
}

/// Whether every number of a type fits into fields of an ASCII table that are so wide.
fn always_fits(dtype: DType, print: Print, meaning: Meaning, width: usize) -> bool {
    let digits = match dtype {
        // A sign, a digit, a point, and an exponent as long as `E-308`.
        _ if print.letter == b'E' => print.decimals.saturating_add(8),
        // With the sign.
        DType::UInt8 | DType::Int8 => 4,
        DType::UInt16 | DType::Int16 => 6,
        DType::UInt32 | DType::Int32 => 11,
        DType::UInt64 | DType::Int64 => 20,
        _ => return false,
    };
    width >= digits && (print.letter == b'E' || (print.decimals == 0 && meaning == PLAIN))
}

/// Everything in an ASCII table is text, but not everything is meant to be.
fn holds_text(column: &Column, is_ascii: bool) -> bool {
    if is_ascii {
        column.format().starts_with(b"A")
    } else {
        column.tdatatype == TSTRING
    }
}

/// A column of a table that rows are written to.
pub(super) struct Target<'a> {
    /// Counted from 0.
    pub index: usize,
    pub name: &'a str,
    /// Whether the values are what the file has, whatever TSCAL and TZERO say.
    pub is_stored: bool,
    /// What the caller does with the rows, for the text of an error.
    pub what: &'a str,
}

impl Target<'_> {
    fn wrong(&self, why: impl std::fmt::Display) -> Error {
        Error::Internal(format!("{} {why} for {}", self.what, self.name))
    }

    /// A column cannot hold a value of a row, which is counted among those that the caller has.
    fn does_not_fit(&self, column: &Column, (row, value): (usize, String)) -> Error {
        let (name, format) = (self.name, String::from_utf8_lossy(column.format()));
        let why = if value == "NaN" { " and no valid TNULL" } else { "" };
        let overflow = status::text(status::NUM_OVERFLOW);
        Error::Internal(format!(
            "Failed to write table column '{name}': {overflow}. The value {value} of row {row} does not go into a \
             column with TFORM = '{format}', TSCAL = {}, TZERO = {}{why}",
            column.tscale, column.tzero
        ))
    }

    /// Bring what the caller has into the form that is needed to write `rows` rows. Arrays have no place yet.
    pub fn prepare<'a>(&self, file: &mut File, payload: Payload<'a>, rows: usize) -> Result<Ready<'a>> {
        let is_ascii = file.layout.hdutype == ASCII_TBL;
        let column = file.columns.get(self.index).cloned();
        let column = column.ok_or_else(|| self.wrong("found no such column"))?;
        let code = column.tdatatype;
        let start = usize::try_from(column.tbcol).map_err(|_| self.wrong("found a column that begins nowhere"))?;
        let put = |size: usize, how, missing| Put {
            index: self.index,
            start,
            size,
            how,
            missing,
        };
        let count = |found: usize| {
            if found == rows {
                Ok(())
            } else {
                Err(self.wrong("column length mismatch"))
            }
        };
        let payload = match payload {
            Payload::Missing(found) => {
                found.map_or(Ok(()), count)?;
                if code < 0 {
                    let nothing = Row {
                        dtype: DType::UInt8,
                        bytes: Cow::Borrowed(&[]),
                    };
                    Payload::Arrays(Lists::Each(vec![nothing; rows]))
                } else if holds_text(&column, is_ascii) {
                    Payload::Texts(Texts::empty(rows))
                } else {
                    let (size, cell) = self.missing_cell(file, &column, is_ascii)?;
                    return Ok(Ready::Cells(put(size, How::Same(cell), Default::default())));
                }
            }
            payload => payload,
        };
        if code < 0 {
            let arrays = match payload {
                Payload::Arrays(arrays) => arrays,
                Payload::Texts(texts) if code == -TSTRING => texts.lists(),
                _ => return Err(self.wrong("VLA column expects list/tuple")),
            };
            count(arrays.rows())?;
            if column.trepeat < 1 {
                // The format 0PJ makes a column without descriptors.
                if arrays.whole().iter().any(|part| !part.bytes.is_empty()) {
                    let format = String::from_utf8_lossy(column.format()).into_owned();
                    return Err(self.wrong(format_args!("found no room for arrays in the format '{format}'")));
                }
                return Ok(Ready::Cells(put(0, How::Same(Vec::new()), Default::default())));
            }
            let change = |row| self.change_array(row, &column);
            let mut changes: Vec<_> = arrays.whole().iter().map(change).collect::<Result<_>>()?;
            if code == -TSTRING && !arrays.whole().iter().all(|row| texts::are_printable(&row.bytes)) {
                let check = |row| texts::check_row(texts::without_zeros(arrays.bytes(row)), self.name, row);
                (0..rows).try_for_each(check)?;
            }
            let mut lists = arrays;
            if let (Lists::Joined(..), Some(&Change::Bits)) = (&lists, changes.first()) {
                // Each row begins with a new byte.
                changes = vec![Change::Bits; rows];
                lists = Lists::Each(lists.apart());
            }
            let is_long = column.format().contains(&b'Q');
            let arrays = Arrays {
                index: self.index,
                start,
                is_long,
                code,
                lists,
                changes,
                places: Vec::new(),
            };
            return match arrays.find_wrong() {
                Some(wrong) => Err(self.does_not_fit(&column, wrong)),
                None => Ok(Ready::Arrays(arrays)),
            };
        }
        if holds_text(&column, is_ascii) {
            let texts = match payload {
                Payload::Texts(texts) => texts,
                Payload::Numbers(from) => self.texts_of(from)?,
                _ => return Err(self.wrong("string column expects list/tuple/str")),
            };
            count(texts.count())?;
            if self.what != CREATE {
                texts.check(self.name)?;
            }
            // An ASCII table says how wide its fields are, and a binary one how many characters they have.
            let size = if is_ascii { column.twidth } else { column.trepeat }.max(0) as usize;
            if let Texts::Fixed { size: given, .. } = texts
                && given > size
                && self.what != CREATE
            {
                return Err(self.wrong(format_args!("string width {given} exceeds column {size}")));
            }
            let part = if is_ascii { size } else { column.twidth.max(1) as usize };
            return Ok(Ready::Cells(put(
                size,
                How::Texts {
                    texts,
                    part: part.max(1),
                },
                Default::default(),
            )));
        }
        let (from, nulls) = match payload {
            Payload::Numbers(from) => (from, None),
            Payload::Logicals(from, nulls) => (from, Some(nulls)),
            _ => return Err(self.wrong("expects numbers, not texts or arrays of different lengths,")),
        };
        let (found, each) = match *from.shape() {
            [] => (1, 1),
            [rows] => (rows, 1),
            [rows, each] => (rows, each),
            _ => return Err(self.wrong("only supports 1D/2D columns")),
        };
        count(found)?;
        let repeat = if is_ascii { 1 } else { column.trepeat.max(0) as usize };
        if each != repeat {
            let why = format!("column repeat={repeat} payload width={each}");
            return Err(Error::Internal(format!(
                "{} repeat mismatch for {}: {why}",
                self.what, self.name
            )));
        }
        if nulls.is_some() && code == TBIT {
            let why = "a bit (X) column has no null value; fill the nulls or write a fixed-width logical (L) column";
            return Err(Error::Argument(format!("column '{}': {why}", self.name)));
        }
        let change = Change::new((from.dtype(), from.is_swapped()), &column, is_ascii, self.is_stored);
        let change = change.ok_or_else(|| self.wrong_type(from.dtype(), &column))?;
        let mut missing = Default::default();
        if is_ascii {
            missing = self.missing_fields(file, from, &column, change)?;
        }
        let put = put(
            change.bytes(each),
            How::Numbers {
                from,
                nulls,
                each,
                change,
            },
            missing,
        );
        match put.find_wrong() {
            Some(wrong) => Err(self.does_not_fit(&column, wrong)),
            None => Ok(Ready::Cells(put)),
        }
    }

    fn wrong_type(&self, dtype: DType, column: &Column) -> Error {
        let format = String::from_utf8_lossy(column.format()).into_owned();
        Error::Internal(format!(
            "Failed to write table column '{}': {} values do not go into a column with the format '{format}'",
            self.name,
            dtype.name()
        ))
    }

    /// Texts that somebody has as an array of bytes.
    fn texts_of<'a>(&self, from: &'a dyn Numbers) -> Result<Texts<'a>> {
        let (rows, size) = match *from.shape() {
            [] => (1, 1),
            [rows] => (rows, 1),
            [rows, size] => (rows, size),
            _ => return Err(self.wrong("string ndarray must be 1D/2D")),
        };
        if from.count() == 0 {
            // No row has a character.
            return Ok(Texts::empty(rows));
        }
        if from.dtype() != DType::UInt8 {
            return Err(self.wrong("string ndarray must be uint8"));
        }
        let mut room = Vec::new();
        let bytes = from.part(0, from.count(), &mut room).to_vec();
        Ok(Texts::Fixed {
            bytes: bytes.into(),
            size,
        })
    }

    fn change_array(&self, row: &Row, column: &Column) -> Result<Change> {
        let code = -column.tdatatype;
        let is_byte = matches!(row.dtype, DType::UInt8 | DType::Int8);
        if code == TSTRING && (is_byte || row.bytes.is_empty()) {
            return Ok(Change::swap(DType::UInt8, false, false));
        }
        // An array without numbers can have any type.
        let dtype = if row.bytes.is_empty() {
            stored_type(code).unwrap_or(DType::Bool)
        } else {
            row.dtype
        };
        let change = Change::new((dtype, false), column, false, self.is_stored);
        change.ok_or_else(|| self.wrong_type(dtype, column))
    }

    /// The bytes that stand for a missing value.
    fn missing_cell(&self, file: &mut File, column: &Column, is_ascii: bool) -> Result<(usize, Vec<u8>)> {
        let code = column.tdatatype;
        if is_ascii && !holds_text(column, true) {
            let text = self.missing_text(file, column)?;
            return Ok((text.len(), text));
        }
        let repeat = column.trepeat.max(0) as usize;
        if code == TLOGICAL {
            return Ok((repeat, vec![0; repeat]));
        }
        let none = || Error::Internal(format!("No undefined value to fill column {}", self.name));
        let stored = stored_type(code).filter(|_| !is_ascii).ok_or_else(none)?;
        let cell = match stored {
            DType::Float32 | DType::Float64 | DType::Complex64 | DType::Complex128 => vec![0xff; stored.size()],
            _ => {
                let name = format!("TNULL{}", self.index + 1);
                file.header.next = 0;
                let null = file.header.integer(name.as_bytes());
                let null = null.map_err(|_| Error::Internal(format!("No TNULL to fill column {}", self.name)))?;
                if !has(stored, null) {
                    return Err(Error::Argument(format!(
                        "column '{}' has a value that is missing, but its {name} = {null} is no number of its \
                         format '{}'",
                        self.name,
                        String::from_utf8_lossy(column.format())
                    )));
                }
                null.to_be_bytes()[8 - stored.size()..].to_vec()
            }
        };
        Ok((repeat * stored.size(), cell.repeat(repeat)))
    }

    /// The field of an ASCII table that stands for a missing number: the text of TNULL.
    fn missing_text(&self, file: &mut File, column: &Column) -> Result<Vec<u8>> {
        let (key, name) = (format!("TNULL{}", self.index + 1), self.name);
        file.header.next = 0;
        let text = file.header.text(key.as_bytes()).map_err(|_| {
            errors::clear();
            Error::Argument(format!(
                "column '{name}' has null values, which an ASCII table stores as the column's TNULLn text, and the \
                 column has no TNULLn; give it one (torchfits.update_header(path, {{'{key}': 'NULL'}}, hdu=...)) or use \
                 a binary table"
            ))
        })?;
        let (mut text, width) = (text.trim_ascii_end().to_vec(), column.twidth.max(0) as usize);
        if text.len() > width {
            return Err(Error::Argument(format!(
                "column '{name}': its TNULLn '{}' ({} characters) does not fit its {width}-character field, so a null \
                 cannot be written; give the column a shorter TNULLn",
                String::from_utf8_lossy(&text),
                text.len()
            )));
        }
        text.resize(width, b' ');
        Ok(text)
    }

    /// The rows of an ASCII table whose number is NaN. Text has no such number, so they get the text of TNULL.
    fn missing_fields(
        &self,
        file: &mut File,
        from: &dyn Numbers,
        column: &Column,
        change: Change,
    ) -> Result<(Vec<usize>, Vec<u8>)> {
        let Change::Print {
            dtype: dtype @ (DType::Float32 | DType::Float64),
            ..
        } = change
        else {
            return Ok(Default::default());
        };
        let (mut room, mut rows) = (Vec::new(), Vec::new());
        let size = dtype.size();
        for (index, number) in from.part(0, from.count(), &mut room).chunks_exact(size).enumerate() {
            let mut number: [u8; 8] = std::array::from_fn(|i| number.get(i).copied().unwrap_or(0));
            if from.is_swapped() {
                number[..size].reverse();
            }
            let number = match dtype {
                DType::Float32 => f32::from_ne_bytes(*number.first_chunk().expect("it has 8 bytes")).into(),
                _ => f64::from_ne_bytes(number),
            };
            if number.is_infinite() {
                return Err(Error::Argument(format!(
                    "column '{}': an ASCII table cannot store infinite values (no field reads back as one); write a \
                     binary table instead",
                    self.name
                )));
            } else if number.is_nan() {
                rows.push(index);
            }
        }
        if rows.is_empty() {
            return Ok(Default::default());
        }
        Ok((rows, self.missing_text(file, column)?))
    }
}

/// What the caller does when the table is new.
pub(super) const CREATE: &str = "write_table";

/// A column that is ready to be written.
pub(super) enum Ready<'a> {
    Cells(Put<'a>),
    Arrays(Arrays<'a>),
}

impl Ready<'_> {
    /// The column is somewhere else in the rows now, because all descriptors have 16 bytes.
    pub fn follow(&mut self, columns: &[Column]) {
        let start = |index: usize| columns[index].tbcol as usize;
        match self {
            Ready::Cells(put) => put.start = start(put.index),
            Ready::Arrays(arrays) => (arrays.start, arrays.is_long) = (start(arrays.index), true),
        }
    }
}

/// Arrays of variable length that need a place behind the rows.
pub(super) struct Arrays<'a> {
    /// The number of the column, counted from 0.
    pub index: usize,
    pub start: usize,
    pub is_long: bool,
    /// The type of the column, which is negative.
    pub code: i32,
    pub lists: Lists<'a>,
    /// One for each array, or for the numbers of all rows.
    changes: Vec<Change>,
    /// How many numbers each array has, and where it begins in the heap, as soon as that is known.
    pub places: Vec<(u64, u64)>,
}

impl Arrays<'_> {
    /// How many bytes so many numbers take in the file.
    pub fn bytes(&self, count: u64) -> u64 {
        heap::bytes(self.code, count as i64).unwrap_or(i64::MAX) as u64
    }

    /// A piece of the heap has whole numbers when it is a multiple of so many bytes.
    pub fn unit(&self) -> usize {
        stored_type(-self.code).map_or(1, DType::size)
    }

    /// Write what a row has in the file, from the byte `from` on, and what the next rows have if there is more room. It
    /// tells how many bytes it wrote.
    pub fn write(&self, row: usize, from: usize, out: &mut [u8]) -> usize {
        let (bytes, dtype, change) = match &self.lists {
            Lists::Each(rows) => (&rows[row].bytes[..], rows[row].dtype, self.changes[row]),
            Lists::Joined(all, starts) => (&all.bytes[starts[row] * all.dtype.size()..], all.dtype, self.changes[0]),
        };
        let count = bytes.len() / dtype.size();
        let (first, count) = match change {
            Change::Bits => (from * 8, (out.len() * 8).min(count - from * 8)),
            _ => {
                let one = change.bytes(1);
                (from / one, (out.len() / one).min(count - from / one))
            }
        };
        let length = change.bytes(count);
        let numbers = &bytes[first * dtype.size()..][..count * dtype.size()];
        change.run(numbers, count.max(1), &mut out[..length], length.max(1));
        length
    }

    /// The row of the first number that the column cannot hold, and its text.
    fn find_wrong(&self) -> Option<(usize, String)> {
        let find = |change: &Change, numbers: &[u8]| match change.always_fits() {
            true => None,
            false => change.find_wrong(numbers),
        };
        match &self.lists {
            Lists::Each(rows) => {
                let mut rows = rows.iter().zip(&self.changes).enumerate();
                rows.find_map(|(row, (array, change))| Some((row, find(change, &array.bytes)?.1)))
            }
            Lists::Joined(all, starts) => {
                // What comes before the first row or after the last one is not for this column.
                let (size, first) = (all.dtype.size(), *starts.first()?);
                let numbers = &all.bytes[first * size..starts.last()? * size];
                let (index, value) = find(self.changes.first()?, numbers)?;
                Some((starts.partition_point(|&start| start <= first + index) - 1, value))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cells_go_between_others_as_they_go_side_by_side() {
        let types = [
            DType::Int8,
            DType::Int16,
            DType::Float32,
            DType::Float64,
            DType::Complex64,
        ];
        let swaps = types.iter().flat_map(|&dtype| {
            let each = |(flips, is_swapped)| (Change::swap(dtype, flips, is_swapped), dtype.size());
            [(false, false), (true, false), (true, true)].map(each)
        });
        for (change, size) in swaps.chain([(Change::Logical, 1)]) {
            for (each, gap, rows) in (1..=7).flat_map(|each| {
                [0, 1, 40]
                    .into_iter()
                    .flat_map(move |gap| (1..=6).map(move |rows| (each, gap, rows)))
            }) {
                let (cell, stride) = (each * size, each * size + gap);
                let from: Vec<u8> = (0..rows * cell).map(|i| (i * 37 % 5 * 60) as u8).collect();
                let mut expected = vec![b'.'; (rows - 1) * stride + cell];
                for (from, out) in from.chunks_exact(cell).zip(expected.chunks_mut(stride)) {
                    change.run(from, each, &mut out[..cell], cell);
                }
                let mut out = vec![b'.'; expected.len()];
                change.run(&from, each, &mut out, stride);
                assert!(
                    out == expected,
                    "{change:?}, {rows} rows of {each} values, {gap} bytes apart"
                );
            }
        }
    }
}
