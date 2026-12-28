//! Creating images, and writing their pixels.

use std::ffi::{c_double, c_float, c_int, c_long, c_void};
use std::ptr::null;
use std::sync::{Arc, Mutex};

use torchfits_tiles::encode::Codec;

use super::pointers::{Out, elements};
use super::{Handle, answer, reporting, with};
use crate::compressed::{Dithering, Request};
use crate::errors::{Done, Fail, fail};
use crate::file::File;
use crate::formats::{
    TBYTE, TDOUBLE, TFLOAT, TINT, TLONG, TLONGLONG, TSBYTE, TSHORT, TUINT, TULONG, TULONGLONG, TUSHORT,
};
use crate::images;
use crate::status;

/// # Safety
/// See [`with`], and `axes` points to `naxis` numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffcrim(
    handle: *mut Handle,
    kind: c_int,
    naxis: c_int,
    axes: *const c_long,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            if naxis < 0 {
                return fail(status::BAD_NAXIS, format!("Illegal value for NAXIS keyword: {naxis}"));
            }
            images::create(file, kind, elements(axes, naxis.into())?)
        })
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffpscl(
    handle: *mut Handle,
    scale: c_double,
    zero: c_double,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, |file| images::set_scale(file, scale, zero)) }
}

type Progress = unsafe extern "C" fn(context: *mut c_void, planned: i64, done: i64);

/// Somebody who wants to know how far the work on a file is.
struct Watcher {
    progress: Option<Progress>,
    context: *mut c_void,
    file: *const Mutex<File>,
}

// SAFETY: `torchfits_fits_write_pixels` demands a function that can run on any thread. Nobody follows the pointer to the
// file, which only tells it from others.
unsafe impl Send for Watcher {}

impl Watcher {
    fn tell(&mut self, planned: i64, done: i64) {
        if let Some(progress) = self.progress {
            // SAFETY: whoever made this says that the function can be called with this context.
            reporting(self.file, || unsafe { progress(self.context, planned, done) });
        }
    }
}

/// # Safety
/// See [`with`], and `pixels` points to `count` numbers of the type `code`. `progress` can be called with `context` on
/// any thread, but never on two at once. If it uses the file, it gets an error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_fits_write_pixels(
    handle: *mut Handle,
    code: c_int,
    first: i64,
    count: i64,
    pixels: *const c_void,
    threads: c_int,
    progress: Option<Progress>,
    context: *mut c_void,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    let file = unsafe { handle.as_ref() }.and_then(|handle| handle.file.as_ref());
    let mut watcher = Watcher {
        progress,
        context,
        file: file.map_or(null(), Arc::as_ptr),
    };
    let mut tell = |planned, done| watcher.tell(planned, done);
    let threads = threads.max(1) as usize;
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            if count < 0 {
                let message = format!("Tried to read or write less than 0 elements: {count}");
                return fail(status::NEG_BYTES, message);
            }
            macro_rules! write {
                ($t:ty) => {
                    images::write::<$t>(
                        file,
                        first,
                        elements(pixels.cast(), count)?,
                        threads,
                        &mut tell,
                    )
                };
            }
            match code {
                TBYTE => write!(u8),
                TSBYTE => write!(i8),
                TUSHORT => write!(u16),
                TSHORT => write!(i16),
                TUINT => write!(u32),
                TINT => write!(i32),
                TULONG | TULONGLONG => write!(u64),
                TLONG | TLONGLONG => write!(i64),
                TFLOAT => write!(f32),
                TDOUBLE => write!(f64),
                _ => Err(Fail(status::BAD_DATATYPE)),
            }
        })
    }
}

/// Change how the next images are compressed. As in CFITSIO, this also works after an error, and does not go to the HDU
/// of the handle.
///
/// # Safety
/// See [`with`].
unsafe fn ask(handle: *const Handle, status: Out<c_int>, change: impl FnOnce(&mut Request) -> Done) -> c_int {
    // SAFETY: the caller says so.
    let handle = unsafe { handle.as_ref() }.ok_or(Fail(status::NULL_INPUT_PTR));
    let done = handle.and_then(|handle| change(&mut handle.file()?.request));
    answer(status, done)
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_fits_set_compression_type(
    handle: *mut Handle,
    kind: c_int,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        ask(handle, status, |request| {
            request.codec = match kind {
                0 | -1 => None,
                11 => Some(Codec::Rice),
                21 => Some(Codec::Gzip { shuffled: false }),
                22 => Some(Codec::Gzip { shuffled: true }),
                31 => Some(Codec::Plio),
                41 => Some(Codec::Hcompress { scale: 0.0 }),
                51 => Some(Codec::Bzip2),
                _ => {
                    let message = "unknown compression algorithm (fits_set_compression_type)";
                    return fail(status::DATA_COMPRESSION_ERR, message);
                }
            };
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`], and `sides` points to `naxis` numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_fits_set_tile_dim(
    handle: *mut Handle,
    naxis: c_int,
    sides: *const c_long,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        ask(handle, status, |request| {
            let tile = usize::try_from(naxis)
                .ok()
                .and_then(|naxis| request.tile.get_mut(..naxis));
            let Some(tile) = tile else {
                let message = "illegal number of tile dimensions (fits_set_tile_dim)";
                return fail(status::BAD_DIMEN, message);
            };
            tile.copy_from_slice(elements(sides, naxis.into())?);
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_fits_set_quantize_level(
    handle: *mut Handle,
    level: c_float,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        ask(handle, status, |request| {
            request.level = (level != 0.0).then_some(level);
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_fits_set_quantize_method(
    handle: *mut Handle,
    method: c_int,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        ask(handle, status, |request| {
            request.dithering = match method {
                -1 => Dithering::No,
                0 | 1 => Dithering::Subtractive,
                2 => Dithering::SubtractiveButZero,
                _ => {
                    let message = "illegal dithering value (fits_set_quantize_method)";
                    return fail(status::DATA_COMPRESSION_ERR, message);
                }
            };
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_fits_set_dither_seed(handle: *mut Handle, seed: c_int, status: Out<c_int>) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        ask(handle, status, |request| {
            if seed > 10_000 {
                let message = "illegal dithering seed value (fits_set_dither_seed)";
                return fail(status::DATA_COMPRESSION_ERR, message);
            }
            request.seed = seed;
            Ok(())
        })
    }
}
