//! Creating images, and writing their pixels. [`crate::compressed`] does it for compressed ones.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use torchfits_tiles::encode::Pixels;

use crate::cards;
use crate::compressed;
use crate::errors::{Done, Fail, fail};
use crate::file::File;
use crate::formats::TBYTE;
use crate::numbers::{self, Meaning, Number};
use crate::status;
use crate::storage::Pieces;
use crate::structure::IMAGE_HDU;

/// What an image says about itself when it is the first HDU.
const COMMENTS: [&[u8]; 2] = [
    b"COMMENT   FITS (Flexible Image Transport System) format is defined in 'Astronomy",
    b"COMMENT   and Astrophysics', volume 376, page 359; bibcode: 2001A&A...376..359H",
];

/// The most axes that CFITSIO writes.
const MOST_AXES: usize = 999;

/// BITPIX for a type of images. FITS has no code for some of them, and stores them minus a BZERO.
pub fn bitpix(kind: i32) -> Done<(i32, Option<(&'static str, &'static str)>)> {
    Ok(match kind {
        8 | 16 | 32 | 64 | -32 | -64 => (kind, None),
        10 => (8, Some(("-128", "signed byte"))),
        20 => (16, Some(("32768", "unsigned short"))),
        40 => (32, Some(("2147483648", "unsigned long"))),
        80 => (64, Some(("9223372036854775808", "unsigned long long"))),
        _ => {
            return fail(status::BAD_BITPIX, format!("Illegal value for BITPIX keyword: {kind}"));
        }
    })
}

/// Begin a new image at the end of the file, or in the current HDU when that has no cards yet (`ffcrim`). It becomes a
/// compressed one if the caller asked for that, and if it has axes.
pub fn create(file: &mut File, kind: i32, axes: &[i64]) -> Done {
    let (bitpix, offset) = bitpix(kind)?;
    if axes.len() > MOST_AXES {
        return fail(
            status::BAD_NAXIS,
            format!("Illegal value for NAXIS keyword: {}", axes.len()),
        );
    }
    if let Some((axis, length)) = (1..).zip(axes).find(|(_, length)| **length < 0) {
        let message = format!("Illegal negative value for NAXIS{axis} keyword: {length}");
        return fail(status::BAD_NAXES, message);
    }
    if let Some(codec) = file.request.codec.filter(|_| !axes.is_empty()) {
        return compressed::create(file, codec, kind, axes);
    }
    create_plain(file, bitpix, axes)?;
    put_offset(file, offset)
}

/// Begin a new image that is not compressed, and whose pixels are what the file stores.
pub fn create_plain(file: &mut File, bitpix: i32, axes: &[i64]) -> Done {
    file.add_hdu()?;
    let is_first = file.current() == 0;
    if is_first {
        put(file, "SIMPLE", "T", "file does conform to FITS standard")?;
    } else {
        put(file, "XTENSION", "'IMAGE   '", "IMAGE extension")?;
    }
    put(file, "BITPIX", bitpix, "number of bits per data pixel")?;
    put(file, "NAXIS", axes.len(), "number of data axes")?;
    for (axis, length) in (1..).zip(axes) {
        let comment = format!("length of data axis {axis}");
        put(file, &format!("NAXIS{axis}"), length, &comment)?;
    }
    if is_first {
        put(file, "EXTEND", "T", "FITS dataset may contain extensions")?;
        COMMENTS.iter().try_for_each(|text| file.append(text))?;
    } else {
        put(file, "PCOUNT", 0, "required keyword; must = 0")?;
        put(file, "GCOUNT", 1, "required keyword; must = 1")?;
    }
    Ok(())
}

fn put(file: &mut File, name: &str, value: impl ToString, comment: &str) -> Done {
    let value = value.to_string();
    file.append(&cards::make(name.as_bytes(), value.as_bytes(), comment.as_bytes())?)
}

/// Write the cards of pixels that a file cannot store as they are.
pub fn put_offset(file: &mut File, offset: Option<(&str, &str)>) -> Done {
    if let Some((zero, what)) = offset {
        put(file, "BZERO", zero, &format!("offset data range to that of {what}"))?;
        put(file, "BSCALE", 1, "default scaling factor")?;
    }
    Ok(())
}

/// Say what the pixels of the current image mean, whatever its BSCALE and BZERO are (`ffpscl`). The next change to its
/// layout forgets that.
pub fn set_scale(file: &mut File, scale: f64, zero: f64) -> Done {
    if scale == 0.0 {
        return Err(Fail(status::ZERO_SCALE));
    }
    if file.kind()? != IMAGE_HDU {
        return Err(Fail(status::NOT_IMAGE));
    }
    if file.layout.compressimg != 0 {
        (file.layout.cn_bscale, file.layout.cn_bzero) = (scale, zero);
    } else if let Some(image) = file.columns.get_mut(1) {
        (image.tscale, image.tzero) = (scale, zero);
    }
    Ok(())
}

/// Types that pixels can have in memory.
pub trait Pixel: Number + Sync {
    /// The type of images that hold them as they are, as for [`create`].
    const KIND: i32;
    /// The same pixels for the encoder. It does not take integers of 64 bits.
    fn pixels(_: &[Self]) -> Option<Pixels<'_>>;
}

macro_rules! pixels {
    ($($t:ty, $kind:literal, $wrap:expr;)*) => {$(
        impl Pixel for $t {
            const KIND: i32 = $kind;
            fn pixels(pixels: &[$t]) -> Option<Pixels<'_>> {
                $wrap(pixels)
            }
        }
    )*};
}
pixels! {
    u8, 8, |pixels| Some(Pixels::U8(pixels));
    i8, 10, |pixels| Some(Pixels::I8(pixels));
    u16, 20, |pixels| Some(Pixels::U16(pixels));
    i16, 16, |pixels| Some(Pixels::I16(pixels));
    u32, 40, |pixels| Some(Pixels::U32(pixels));
    i32, 32, |pixels| Some(Pixels::I32(pixels));
    u64, 80, |_| None;
    i64, 64, |_| None;
    f32, -32, |pixels| Some(Pixels::F32(pixels));
    f64, -64, |pixels| Some(Pixels::F64(pixels));
}

/// Write pixels of the current image, beginning with the one that has the number `first`, counted from 1. On more than
/// one thread if there are so many that it helps, but not on more than `threads`. `progress` hears about the tiles of a
/// compressed image, as [`compressed::write`] says.
pub fn write<T: Pixel>(
    file: &mut File,
    first: i64,
    pixels: &[T],
    threads: usize,
    progress: &mut (dyn FnMut(i64, i64) + Send),
) -> Done {
    file.define()?;
    if file.layout.compressimg != 0 {
        let count = pixels.len() as i64;
        return match T::pixels(pixels) {
            None => fail(status::BAD_DATATYPE, "unsupported datatype for compressing image"),
            Some(_) if count == 0 => Ok(()),
            Some(pixels) => compressed::write(file, T::KIND, first, pixels, count, threads, progress),
        };
    }
    if file.layout.hdutype != IMAGE_HDU {
        return Err(Fail(status::NOT_IMAGE));
    }
    let Some(image) = file.columns.get(1) else {
        return if pixels.is_empty() {
            Ok(())
        } else {
            fail(status::BAD_ELEM_NUM, "this image has no pixels")
        };
    };
    let (start, count) = (first.wrapping_sub(1), pixels.len() as i64);
    if first < 1 || start.checked_add(count).is_none_or(|end| end > image.trepeat) {
        let message = format!("pixels {first} to {} are not in the image", start.saturating_add(count));
        return fail(status::BAD_ELEM_NUM, message);
    }
    let (code, size) = (image.tdatatype, image.twidth as usize);
    let meaning = Meaning {
        scale: image.tscale,
        zero: image.tzero,
    };
    let start = start.saturating_mul(image.twidth).saturating_add(image.tbcol);
    let at = file.layout.datastart.saturating_add(start) as u64;
    if let Some(Pixels::U8(bytes)) = T::pixels(pixels)
        && code == TBYTE
        && (meaning.scale, meaning.zero) == (1.0, 0.0)
    {
        return file.put(at, bytes);
    }
    let overflow = AtomicBool::new(false);
    let pieces = Pieces {
        unit: size,
        keeps: false,
        threads,
    };
    file.put_pieces(at, pixels.len() * size, pieces, |from, out| {
        let part = &pixels[from / size..][..out.len() / size];
        let any = numbers::write(code, part, meaning, out, size).unwrap_or_default();
        overflow.fetch_or(any, Relaxed);
    })?;
    numbers::check(overflow.into_inner())
}
