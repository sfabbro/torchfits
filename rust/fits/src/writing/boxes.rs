//! New values for a box of pixels of an image that a file has already. They take the place of the old ones, and nothing
//! else in the file changes except for its checksums.

use std::borrow::Cow;
use std::cell::RefCell;
use std::time::Instant;

use bolide_base::{DType, Error, Numbers, Result, Version, changing, pool};
use torchfits_compat::numbers::{Meaning, Number};
use torchfits_compat::structure::NULL_UNDEFINED;

use super::columns::{Change, Exact, ForType, becomes_infinite, for_type, in_order, text_of};
use super::edit::{PATIENCE, incomplete};
use super::sums::stated;
use super::{Edit, set_datasum};
use crate::checksums::{Sum, difference};
use crate::fits::{CUT_OFF, Which};
use crate::{Fits, Hdu, Kind, about};

/// Bytes that are written at once, when so many follow each other.
const PIECE: usize = 1 << 18;
/// Another thread helps when there are so many bytes to write.
const BYTES_PER_THREAD: usize = 1 << 22;

/// How values become the numbers of a file, so that a reader finds the values again.
#[derive(Clone, Copy)]
enum Way {
    /// With the same bits.
    Same(Change),
    /// The closest integers to the values, minus this. A `f64` has no digits for both of them if this is 2^63.
    Whole { zero: i128 },
    /// The closest integers after scaling.
    Rounded { scale: f64, zero: f64 },
    /// Floats.
    Real { scale: f64, zero: f64 },
}

/// Write pixels into the box that begins at `start`. If they have fewer axes than the image, the first ones are
/// missing. If the new checksums do not follow from the old ones, the result is the number of the HDU that needs them.
pub fn write(path: &str, hdu: &Which, start: &[i64], pixels: &dyn Numbers, threads: usize) -> Result<Option<usize>> {
    let failed = |error| Error::io(path.as_ref(), &error);
    let opening = Instant::now();
    // Whatever the file says about the image stays true from here on.
    let change = changing::open(path.as_ref(), PATIENCE).map_err(failed)?;
    let mut edit = Edit::in_place(change, path, opening)?;
    let fits = Fits::open_path(path)?;
    let hdu = fits.hdu(fits.number(hdu)?, "write_subset")?;
    let wrong = |text: String| Err(Error::Argument(format!("{path}: {text}")));
    let Some(old) = fits.source().version() else {
        return wrong("it is compressed as a whole, and its pixels cannot be changed in their place".into());
    };
    let image: Vec<usize> = match hdu.kind {
        Kind::Image if about::kind(&hdu) == "RANDOM_GROUPS" => {
            return wrong(format!("HDU {} holds random groups, not an image", hdu.index));
        }
        Kind::Image if hdu.axes.is_empty() => return wrong(format!("HDU {} has no data (NAXIS = 0)", hdu.index)),
        Kind::Image => hdu.axes.iter().rev().map(|&side| side as usize).collect(),
        Kind::CompressedImage => {
            return wrong(format!(
                "HDU {} is a tile-compressed image, whose pixels cannot be changed in their place",
                hdu.index
            ));
        }
        _ => return wrong(format!("HDU {} is a table, not an image", hdu.index)),
    };
    let there = Place::new(&image, pixels.shape(), start)?;
    let [_, about] = &hdu.columns[..] else {
        return wrong(format!("HDU {} has no pixels", hdu.index));
    };
    let size = (hdu.bitpix.unsigned_abs() / 8) as usize;
    let work = Work {
        pixels,
        way: way(pixels, &hdu, about.tscale, about.tzero)?,
        bitpix: hdu.bitpix,
        blank: Some(about.tnull).filter(|&blank| blank != NULL_UNDEFINED),
    };
    let threads = threads.min(there.count * size / BYTES_PER_THREAD + 1);
    work.check(about.tscale, about.tzero, threads)?;
    if there.count == 0 {
        return Ok(None);
    }

    if Version::now(edit.disk()).map_err(failed)? != old {
        return Err(Error::File(format!("{path}: another program has just changed it")));
    }
    let begin = hdu.data.start + about.tbcol as u64;
    let end = (there.last + 1) * size as u64 + begin;
    if end > hdu.data.end {
        return wrong(format!("the pixels of HDU {} do not end where its data do", hdu.index));
    } else if end > old.size {
        return Err(Error::File(format!(
            "{path}: {CUT_OFF} pixels up to byte {end}, and the file has {} bytes. Nothing was written",
            old.size
        )));
    }

    let has = |name: &[u8]| hdu.header.find(name, 0).is_some();
    let sums = (has(b"DATASUM") || has(b"CHECKSUM")).then(<(Sum, Sum)>::default);
    let storage = edit.storage();
    let over = storage.over().map_err(failed)?;
    let done = there.in_pieces(size, threads, |from, pixel, count| {
        thread_local! {
            static ROOM: RefCell<[Vec<u8>; 2]> = const { RefCell::new([Vec::new(), Vec::new()]) };
        }
        ROOM.with_borrow_mut(|[bytes, was]| {
            bytes.resize(count * size, 0);
            work.store(from, count, bytes);
            let at = begin + pixel * size as u64;
            if let Some((before, after)) = &sums {
                was.resize(count * size, 0);
                storage.read_shared(at, was).map_err(failed)?;
                let from = (at - hdu.data.start) as usize;
                before.add(from, was);
                after.add(from, bytes);
            }
            over.write(at, bytes).map_err(failed)
        })
    });
    let done = done.and_then(|()| edit.hand_over().map_err(|fail| incomplete("a box of pixels", fail)));
    done.map_err(|error| edit.give_up_at(&format!("in HDU {}", hdu.index), error))?;
    let Some((before, after)) = sums else {
        return Ok(None);
    };
    let known = hdu.string(b"DATASUM").and_then(|text| stated(&text));
    // There are two zeros, and only all of the data can tell which one is right.
    let Some(sum) = known.and_then(|known| difference(known, before.get(), after.get())) else {
        return Ok(Some(hdu.index));
    };
    edit.go_to(hdu.index, "to update its checksums")?;
    set_datasum(&mut edit, &sum.to_string())?;
    edit.finish("a box of pixels")?;
    Ok(None)
}

fn way(pixels: &dyn Numbers, hdu: &Hdu, scale: f64, zero: f64) -> Result<Way> {
    let (dtype, is_swapped) = (pixels.dtype(), pixels.is_swapped());
    let dtype = if dtype == DType::Bool { DType::UInt8 } else { dtype };
    // The types that are stored with all of their bits, but a different first one, and the BZERO that says so.
    let (stored, shifted, shift) = match hdu.bitpix {
        8 => (DType::UInt8, DType::Int8, -128.0),
        16 => (DType::Int16, DType::UInt16, 32768.0),
        32 => (DType::Int32, DType::UInt32, 2147483648.0),
        64 => (DType::Int64, DType::UInt64, 9223372036854775808.0),
        -32 => (DType::Float32, DType::Float32, f64::NAN),
        _ => (DType::Float64, DType::Float64, f64::NAN),
    };
    if scale == 0.0 {
        return Err(Error::Argument(
            "BSCALE is 0: every pixel of this image reads as BZERO, so no value can be written".into(),
        ));
    }
    Ok(match (scale, zero) {
        (1.0, 0.0) if dtype == stored => Way::Same(Change::swap(dtype, false, is_swapped)),
        (1.0, zero) if zero == shift && dtype == shifted => Way::Same(Change::swap(dtype, true, is_swapped)),
        _ if hdu.bitpix < 0 => Way::Real { scale, zero },
        (1.0, zero) if zero.fract() == 0.0 => Way::Whole { zero: zero as i128 },
        _ => Way::Rounded { scale, zero },
    })
}

/// Where a box is in an image. All of its pixels that follow each other in the file make a run.
struct Place {
    /// How many runs there are along each axis that has several, and how far apart these are in the file.
    runs: Vec<(usize, u64)>,
    /// Pixels in a run.
    run: usize,
    first: u64,
    last: u64,
    count: usize,
}

impl Place {
    fn new(image: &[usize], shape: &[usize], start: &[i64]) -> Result<Place> {
        let wrong = |text: String| Err(Error::Argument(text));
        if start.len() != image.len() {
            return wrong(format!(
                "start has {} axes but the image has {}",
                start.len(),
                image.len()
            ));
        }
        let Some(missing) = image.len().checked_sub(shape.len()) else {
            return wrong(format!(
                "data has {} axes but the image has {}",
                shape.len(),
                image.len()
            ));
        };
        let shape = [&vec![1; missing], shape].concat();
        for (axis, ((&first, &side), &most)) in start.iter().zip(&shape).zip(image).enumerate() {
            let end = usize::try_from(first).ok().and_then(|first| first.checked_add(side));
            if end.is_none_or(|end| end > most) {
                return wrong(format!(
                    "data of shape {shape:?} at {start:?} does not fit the image {image:?} (axis {axis})"
                ));
            }
        }
        let mut place = Place {
            runs: Vec::new(),
            run: 1,
            first: 0,
            last: 0,
            count: shape.iter().product(),
        };
        let (mut stride, mut is_run) = (1, true);
        for ((&start, &side), &most) in start.iter().zip(&shape).zip(image).rev() {
            if is_run {
                place.run *= side;
            } else {
                place.runs.insert(0, (side, stride));
            }
            is_run &= side == most;
            place.first += start as u64 * stride;
            place.last += (start as u64 + side.max(1) as u64 - 1) * stride;
            stride *= most as u64;
        }
        Ok(place)
    }

    /// The pixel in the image where a run begins.
    fn of_run(&self, mut run: usize) -> u64 {
        let mut pixel = self.first;
        for &(count, stride) in self.runs.iter().rev() {
            pixel += (run % count) as u64 * stride;
            run /= count;
        }
        pixel
    }

    /// Do something with every piece of the box: with its first pixel in the box and in the image, and how many it has.
    fn in_pieces(
        &self,
        size: usize,
        threads: usize,
        work: impl Fn(usize, u64, usize) -> Result<()> + Sync,
    ) -> Result<()> {
        let most = PIECE / size;
        // Several short runs, or a part of a long one.
        let step = if self.run < most {
            most / self.run * self.run
        } else {
            most
        };
        pool::try_run(self.count.div_ceil(step), threads, |i| {
            let (mut first, end) = (i * step, ((i + 1) * step).min(self.count));
            while first < end {
                let (run, inside) = (first / self.run, first % self.run);
                let count = (self.run - inside).min(end - first);
                work(first, self.of_run(run) + inside as u64, count)?;
                first += count;
            }
            Ok(())
        })
    }
}

/// Values on their way to the file.
struct Work<'a> {
    pixels: &'a dyn Numbers,
    way: Way,
    bitpix: i32,
    /// The number that stands for a missing value.
    blank: Option<i64>,
}

impl Work<'_> {
    /// Whether all values fit into the file. That has to be known before the first one is written.
    fn check(&self, scale: f64, zero: f64, threads: usize) -> Result<()> {
        const AT_ONCE: usize = 1 << 14;
        let always_fits = match self.way {
            Way::Same(_) => true,
            // Only a `f64` can be larger than every other float.
            Way::Real { scale, zero } => (scale, zero) == (1.0, 0.0) && self.pixels.dtype() != DType::Float64,
            _ => false,
        };
        if always_fits {
            return Ok(());
        }
        let count = self.pixels.count();
        pool::try_run(count.div_ceil(AT_ONCE), threads, |i| {
            let (first, end) = (i * AT_ONCE, ((i + 1) * AT_ONCE).min(count));
            let found = self.look(first, end - first);
            if found.has_nan {
                let why = match self.blank {
                    Some(blank) => format!("this HDU's BLANK = {blank} is outside its stored range"),
                    None => "this HDU has none".into(),
                };
                return Err(Error::Argument(format!(
                    "NaN values need a BLANK card to be stored in an integer image; {why}"
                )));
            } else if found.is_outside {
                let is_it = |&pixel: &usize| self.look(pixel, 1).is_outside;
                return Err(self.does_not_fit((first..end).find(is_it), scale, zero));
            }
            Ok(())
        })
    }

    /// What is wrong with some pixels.
    fn look(&self, first: usize, count: usize) -> Found {
        if let Way::Real { scale, zero } = self.way {
            let mut room = Vec::new();
            let (dtype, from) = self.numbers(first, count, &mut room);
            return Found {
                has_nan: false,
                is_outside: becomes_infinite(dtype, &from, Meaning { scale, zero }, self.size() == 8),
            };
        }
        self.convert(first, count, &mut vec![0; count * self.size()])
    }

    fn does_not_fit(&self, pixel: Option<usize>, scale: f64, zero: f64) -> Error {
        let (mut rest, mut place, mut room) = (pixel.unwrap_or(0), Vec::new(), Vec::new());
        let (dtype, number) = self.numbers(rest, 1, &mut room);
        for side in self.pixels.shape().iter().rev() {
            place.insert(0, rest % side);
            rest /= side;
        }
        let blank = self.blank.map_or(String::new(), |blank| format!(", BLANK = {blank}"));
        Error::Argument(format!(
            "the value {} at {place:?} does not fit this image's stored range (BITPIX = {}, BSCALE = {scale}, BZERO = \
             {zero}{blank})",
            text_of(dtype, &number),
            self.bitpix
        ))
    }

    fn size(&self) -> usize {
        (self.bitpix.unsigned_abs() / 8) as usize
    }

    /// Fill `out` with the numbers for the file.
    fn store(&self, first: usize, count: usize, out: &mut [u8]) {
        if let Way::Same(change) = self.way {
            change.run(self.pixels.part(first, count, &mut Vec::new()), 1, out, self.size());
        } else {
            self.convert(first, count, out);
        }
    }

    /// Pixels in the order of bytes of this machine, with a type that [`for_type`] knows.
    fn numbers<'b>(&'b self, first: usize, count: usize, room: &'b mut Vec<u8>) -> (DType, Cow<'b, [u8]>) {
        let (dtype, bytes) = (self.pixels.dtype(), in_order(self.pixels, first, count, room));
        let number = match dtype {
            DType::Bool => return (DType::UInt8, bytes),
            DType::Float16 => from_half,
            DType::BFloat16 => |half| f32::from_bits(u32::from(half) << 16),
            _ => return (dtype, bytes),
        };
        let halves = bytes.as_chunks().0.iter().map(|&half| u16::from_ne_bytes(half));
        let wide = halves.flat_map(|half| number(half).to_ne_bytes()).collect();
        (DType::Float32, Cow::Owned(wide))
    }

    fn convert(&self, first: usize, count: usize, out: &mut [u8]) -> Found {
        let (mut room, mut found) = (Vec::new(), Found::default());
        let (dtype, from) = self.numbers(first, count, &mut room);
        for_type(
            dtype,
            Convert {
                from: &from,
                way: self.way,
                bitpix: self.bitpix,
                blank: self.blank,
                out,
                found: &mut found,
            },
        );
        found
    }
}

/// What is wrong with some values.
#[derive(Default)]
struct Found {
    /// One is NaN, and there is no number for that.
    has_nan: bool,
    /// One is too large, or a reader would take it for a missing one.
    is_outside: bool,
}

struct Convert<'a> {
    from: &'a [u8],
    way: Way,
    bitpix: i32,
    blank: Option<i64>,
    out: &'a mut [u8],
    found: &'a mut Found,
}

impl ForType for Convert<'_> {
    fn run<T: Number + Exact>(self, read: impl Fn(&[u8]) -> T) -> bool {
        let Convert {
            from,
            way,
            bitpix,
            blank,
            out,
            found,
        } = self;
        let size = (bitpix.unsigned_abs() / 8) as usize;
        // A file has integers with a sign, except for the shortest ones.
        let (low, high) = match bitpix {
            8 => (0, i128::from(u8::MAX)),
            bits => (
                -(1i128 << (bits.unsigned_abs() - 1)),
                (1i128 << (bits.unsigned_abs() - 1)) - 1,
            ),
        };
        let blank = blank.map(i128::from).filter(|blank| (low..=high).contains(blank));
        for (from, out) in from.chunks_exact(size_of::<T>()).zip(out.chunks_exact_mut(size)) {
            let value = read(from);
            let real = value.to_f64();
            // Whatever is too large becomes the largest integer, which no file can have.
            let number = match way {
                Way::Whole { zero } => {
                    let whole = value.digits().unwrap_or_else(|| real.round_ties_even() as i128);
                    whole.saturating_sub(zero)
                }
                Way::Rounded { scale, zero } => ((real - zero) / scale).round_ties_even() as i128,
                Way::Real { scale, zero } => {
                    let is_plain = (scale, zero) == (1.0, 0.0);
                    let number = (real - zero) / scale;
                    match (bitpix, value.digits()) {
                        (-64, _) => out.copy_from_slice(&number.to_be_bytes()),
                        // An integer with many digits is rounded only once.
                        (_, Some(digits)) if is_plain => out.copy_from_slice(&(digits as f32).to_be_bytes()),
                        _ => out.copy_from_slice(&(number as f32).to_be_bytes()),
                    }
                    continue;
                }
                Way::Same(_) => unreachable!("that way needs no numbers"),
            };
            let number = if real.is_nan() {
                found.has_nan |= blank.is_none();
                blank.unwrap_or(0)
            } else {
                // Integers have no NaN, so who writes the number for a missing value means that.
                let is_hidden = T::IS_REAL && Some(number) == blank;
                found.is_outside |= is_hidden || !(low..=high).contains(&number);
                number
            };
            out.copy_from_slice(&number.to_be_bytes()[16 - size..]);
        }
        false
    }
}

/// A number with 5 bits for the exponent and 10 for the digits.
pub(crate) fn from_half(half: u16) -> f32 {
    let (sign, exponent, digits) = (half >> 15, half >> 10 & 31, f32::from(half & 1023));
    let size = match exponent {
        0 => digits / 16_777_216.0,
        31 if digits == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + digits / 1024.0) * f32::powi(2.0, i32::from(exponent) - 15),
    };
    if sign == 1 { -size } else { size }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_are_as_long_as_they_can_be() {
        let place = Place::new(&[5, 6, 7], &[2, 3], &[1, 2, 4]).unwrap();
        assert_eq!((place.run, place.count, place.first), (3, 6, 42 + 14 + 4));
        assert_eq!([place.of_run(0), place.of_run(1)], [60, 67]);
        assert_eq!(place.last, 69);
        let place = Place::new(&[5, 6, 7], &[2, 6, 7], &[3, 0, 0]).unwrap();
        assert_eq!((place.run, place.first, place.last), (84, 126, 209));
        let place = Place::new(&[5, 6, 7], &[2, 3, 7], &[3, 1, 0]).unwrap();
        assert_eq!((place.run, place.of_run(1)), (21, 126 + 7 + 42));
        for (shape, start) in [
            (&[1, 1][..], &[0, 0][..]),
            (&[1; 4], &[0, 0, 0]),
            (&[8], &[0, 0, 0]),
            (&[1], &[0, 0, -1]),
            (&[usize::MAX], &[0, 0, 1]),
        ] {
            assert!(Place::new(&[5, 6, 7], shape, start).is_err());
        }
    }

    #[test]
    fn pieces_have_every_pixel_once() {
        for (shape, start) in [
            (&[700, 300][..], &[5, 100][..]),
            (&[3, 200_000], &[1, 0]),
            (&[0, 5], &[0, 0]),
        ] {
            let image = [1000, 200_000];
            let place = Place::new(&image, shape, start).unwrap();
            let found = std::sync::Mutex::new(Vec::new());
            place
                .in_pieces(8, 3, |first, pixel, count| {
                    assert!(count * 8 <= PIECE);
                    found
                        .lock()
                        .unwrap()
                        .extend((0..count).map(|i| (first + i, pixel + i as u64)));
                    Ok(())
                })
                .unwrap();
            let mut found = found.into_inner().unwrap();
            found.sort_unstable();
            let wanted = |i: usize| {
                let (y, x) = (i / shape[1] + start[0] as usize, i % shape[1] + start[1] as usize);
                (i, (y * image[1] + x) as u64)
            };
            assert!(found.into_iter().eq((0..place.count).map(wanted)));
        }
    }

    #[test]
    fn halves() {
        let numbers = [0x0000, 0x3c00, 0xc000, 0x3555, 0x7bff, 0x0001, 0x0400, 0x7c00, 0xfc00];
        let wanted = [
            0.0,
            1.0,
            -2.0,
            0.333_251_95,
            65504.0,
            5.960_464_5e-8,
            6.103_515_6e-5,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        assert_eq!(numbers.map(from_half), wanted);
        assert!(from_half(0x7e00).is_nan());
    }
}
