//! Cards of the current HDU.

use std::ffi::{c_char, c_int, c_void};

use super::pointers::{Out, elements, give, take};
use super::{Handle, with};
use crate::cards;
use crate::errors::Fail;
use crate::header::matches;
use crate::status;
use crate::structure::{CARD, DATA_UNDEFINED};

unsafe extern "C" {
    fn malloc(size: usize) -> *mut c_void;
    fn free(memory: *mut c_void);
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffghsp(
    handle: *mut Handle,
    count: Out<c_int>,
    room: Out<c_int>,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            count.set(file.cards().len() as c_int);
            let layout = &file.layout;
            let is_open = layout.datastart == DATA_UNDEFINED;
            room.set(if is_open {
                -1
            } else {
                ((layout.datastart - layout.headend) / CARD - 1) as c_int
            });
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`], and `card` points to room for 81 bytes. For the card 0 it can be NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffgrec(
    handle: *mut Handle,
    number: c_int,
    card: *mut c_char,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    unsafe {
        with(handle, status, |file| {
            if let Ok(number) = usize::try_from(number) {
                let text = file.record(number);
                if !card.is_null() {
                    give(text.as_deref().unwrap_or_default(), card, 81);
                }
                text?;
            }
            Ok(())
        })
    }
}

/// # Safety
/// See [`with`], and `card` is a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffprec(handle: *mut Handle, card: *const c_char, status: Out<c_int>) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, |file| file.append(take(card))) }
}

/// # Safety
/// See [`with`], and `name` is a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffdkey(handle: *mut Handle, name: *const c_char, status: Out<c_int>) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, |file| file.remove_key(take(name))) }
}

/// # Safety
/// See [`with`], and `excluded` points to so many C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffhdr2str(
    handle: *mut Handle,
    without_comments: c_int,
    excluded: *const *const c_char,
    exclusions: c_int,
    header: Out<*mut c_char>,
    count: Out<c_int>,
    status: Out<c_int>,
) -> c_int {
    count.set(0);
    // SAFETY: the caller says so, and there is room for as many bytes as are written.
    unsafe {
        with(handle, status, |file| {
            let excluded = elements(excluded, exclusions.into())?;
            let is_excluded = |name: &[u8]| {
                without_comments != 0 && matches!(name, b"COMMENT " | b"HISTORY " | b"        ")
                    || excluded.iter().any(|&text| matches(take(text), name, false).0)
            };
            let mut text = Vec::with_capacity((file.cards().len() + 1) * CARD as usize);
            for card in file.cards() {
                let start = text.len();
                text.extend(cards::text(card));
                text.resize(start + CARD as usize, b' ');
                if is_excluded(&text[start..start + 8]) {
                    text.truncate(start);
                }
            }
            file.header.next = file.cards().len();
            text.extend(b"END");
            text.resize(text.len().next_multiple_of(CARD as usize), b' ');
            if header.is_null() {
                return Err(Fail(status::NULL_INPUT_PTR));
            }
            let memory: *mut c_char = malloc(text.len() + 1).cast();
            if memory.is_null() {
                return Err(Fail(status::MEMORY_ALLOCATION));
            }
            give(&text, memory, text.len() + 1);
            header.set(memory);
            count.set((text.len() / CARD as usize) as c_int);
            Ok(())
        })
    }
}

/// # Safety
/// `memory` is NULL, or came from `torchfits_ffhdr2str`, or from `malloc`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_fffree(memory: *mut c_void, status: Out<c_int>) -> c_int {
    if status.get() <= 0 {
        // SAFETY: the caller says so, and `free` accepts NULL.
        unsafe { free(memory) };
    }
    status.get()
}
