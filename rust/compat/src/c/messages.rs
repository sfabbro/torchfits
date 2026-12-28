//! The stack of messages, and the texts of the statuses.

use std::ffi::{c_char, c_int};

use super::pointers::{give, take};
use crate::errors;
use crate::status;

/// # Safety
/// `text` is a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffpmsg(text: *const c_char) {
    // SAFETY: the caller says so.
    errors::push(unsafe { take(text) });
}

/// # Safety
/// `text` points to room for 81 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffgmsg(text: *mut c_char) -> c_int {
    let message = errors::pop();
    // SAFETY: the caller says so.
    unsafe { give(message.as_deref().unwrap_or_default(), text, 81) };
    message.map_or(0, |message| c_int::from(message[0] as c_char))
}

/// # Safety
/// `text` points to room for 31 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffgerr(status: c_int, text: *mut c_char) {
    // SAFETY: the caller says so.
    unsafe { give(status::text(status).as_bytes(), text, 31) }
}

#[unsafe(no_mangle)]
pub extern "C" fn torchfits_ffcmsg() {
    errors::clear();
}

#[unsafe(no_mangle)]
pub extern "C" fn torchfits_ffpmrk() {
    errors::mark();
}

#[unsafe(no_mangle)]
pub extern "C" fn torchfits_ffcmrk() {
    errors::clear_to_mark();
}
