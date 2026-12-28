//! HDUs and bytes.

use std::ffi::{c_char, c_int, c_long, c_ulong, c_void};

use super::pointers::{Out, elements, elements_mut, take};
use super::{Handle, with};
use crate::errors::Fail;
use crate::file::Insert;
use crate::status;
use crate::structure::DATA_UNDEFINED;

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffthdu(handle: *mut Handle, count: Out<c_int>, status: Out<c_int>) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            count.set(file.count()?);
            Ok(())
        })
    }
}

/// # Safety
/// `handle` is open.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffghdn(handle: *const Handle, number: Out<c_int>) -> c_int {
    // SAFETY: the caller says so.
    let current = unsafe { handle.as_ref() }.map_or(0, |handle| handle.position.get() + 1);
    number.set(current);
    current
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffghdt(handle: *mut Handle, kind: Out<c_int>, status: Out<c_int>) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            kind.set(file.kind()?);
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffmahd(
    handle: *mut Handle,
    number: c_int,
    kind: Out<c_int>,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            file.move_to(number)?;
            if !kind.is_null() {
                kind.set(file.kind()?);
            }
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`], and `name` is a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffmnhd(
    handle: *mut Handle,
    kind: c_int,
    name: *const c_char,
    version: c_int,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, |file| file.move_to_name(kind, take(name), version)) }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffghadll(
    handle: *mut Handle,
    header: Out<i64>,
    data: Out<i64>,
    end: Out<i64>,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            file.define()?;
            header.set(file.start());
            data.set(file.layout.datastart);
            end.set(file.next_start());
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffrdef(handle: *mut Handle, status: Out<c_int>) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, |file| file.redefine()) }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffhdef(handle: *mut Handle, cards: c_int, status: Out<c_int>) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            // CFITSIO moves nothing for it.
            if file.layout.datastart == DATA_UNDEFINED {
                file.reserve(cards.into())?;
            }
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffiblk(
    handle: *mut Handle,
    blocks: c_long,
    place: c_int,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| match place {
            0 => file.insert_blocks(blocks, Insert::Header),
            1 => file.insert_blocks(blocks, Insert::Data),
            // CFITSIO can also insert them before the first HDU, but torchfits never does.
            _ => Err(Fail(status::BAD_OPTION)),
        })
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffshft(
    handle: *mut Handle,
    first: i64,
    length: i64,
    by: i64,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, |file| file.shift(first, length, by)) }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffmbyt(handle: *mut Handle, at: i64, may_grow: c_int, status: Out<c_int>) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, |file| file.seek(at, may_grow != 0)) }
}

/// # Safety
/// See [`with`], and `bytes` points to so many bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffgbyt(
    handle: *mut Handle,
    length: i64,
    bytes: *mut c_void,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| match length {
            0 => Ok(()),
            1.. => file.read(elements_mut(bytes.cast(), length)?),
            _ => Err(Fail(status::NEG_BYTES)),
        })
    }
}

/// # Safety
/// See [`with`], and `bytes` points to so many bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffpbyt(
    handle: *mut Handle,
    length: i64,
    bytes: *const c_void,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| match length {
            0 => Ok(()),
            1.. => file.write(elements(bytes.cast(), length)?),
            _ => Err(Fail(status::NEG_BYTES)),
        })
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffcsum(
    handle: *mut Handle,
    blocks: c_long,
    sum: Out<c_ulong>,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            sum.set(file.checksum(blocks, sum.get() as u32)?.into());
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_fits_is_compressed_image(handle: *mut Handle, status: Out<c_int>) -> c_int {
    let mut is_compressed = false;
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            file.define()?;
            is_compressed = file.layout.compressimg != 0;
            Ok(())
        });
    }
    is_compressed.into()
}

/// # Safety
/// See [`with`], and `axes` points to room for `most` numbers or to NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffgiprll(
    handle: *mut Handle,
    most: c_int,
    bitpix: Out<c_int>,
    naxis: Out<c_int>,
    axes: Out<i64>,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so, and the last function writes at most `most` numbers.
    unsafe {
        if !bitpix.is_null() {
            torchfits_ffgidt(handle, bitpix, status);
        }
        if !naxis.is_null() {
            torchfits_ffgidm(handle, naxis, status);
        }
        if axes.is_null() {
            status.get()
        } else {
            torchfits_ffgisz(handle, most, axes, status)
        }
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffgidt(handle: *mut Handle, bitpix: Out<c_int>, status: Out<c_int>) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            bitpix.set(file.type_of_image()?);
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffgidm(handle: *mut Handle, naxis: Out<c_int>, status: Out<c_int>) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            naxis.set(file.size_of_image()?.len() as c_int);
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`], and `axes` points to room for `most` numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffgisz(
    handle: *mut Handle,
    most: c_int,
    axes: Out<c_long>,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            for (i, &length) in file.size_of_image()?.iter().take(most.max(0) as usize).enumerate() {
                axes.at(i).set(length);
            }
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`], and `starts` points to `count` numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_fits_set_hdu_starts(
    handle: *mut Handle,
    starts: *const i64,
    count: c_int,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            if !starts.is_null() {
                file.know(elements(starts, count.into())?);
            }
            Ok(())
        })
    }
}
