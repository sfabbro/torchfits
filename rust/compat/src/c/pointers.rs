//! What C gives: pointers to values, texts and arrays, and to the places where answers go.
//!
//! What they point to is up to the caller. No reference is made from the address of an output, because the same
//! variable may take several answers that a program does not want, and no slice before its length is known to be
//! possible.

use std::ffi::{CStr, c_char, c_void};
use std::slice::{from_raw_parts, from_raw_parts_mut};

use crate::errors::{Done, Fail};
use crate::status::{BAD_ELEM_NUM, NULL_INPUT_PTR};

/// Where one answer goes, or the first one of several. When it is NULL, nobody wants to know. Two of them can be the
/// same, and then the last answer stays.
///
/// C makes them. Who calls a function with it promises that it is NULL or points to room for a `T`.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct Out<T: Copy>(*mut T);

impl<T: Copy> Out<T> {
    /// The place for an answer whose type C says in another way.
    ///
    /// # Safety
    /// `place` is NULL or points to room for a `T`.
    pub(super) unsafe fn to(place: *mut c_void) -> Self {
        Self(place.cast())
    }

    pub(super) fn set(self, value: T) {
        if !self.0.is_null() {
            // SAFETY: the caller of the function promises that there is room.
            unsafe { self.0.write(value) }
        }
    }

    /// What the caller has put there.
    pub(super) fn get(self) -> T
    where
        T: Default,
    {
        if self.0.is_null() {
            T::default()
        } else {
            // SAFETY: as above. Only functions whose caller has to put something there look at it.
            unsafe { self.0.read() }
        }
    }

    pub(super) fn is_null(self) -> bool {
        self.0.is_null()
    }

    /// The place of a later answer, counted from 0.
    ///
    /// # Safety
    /// This is NULL, or there is room for so many.
    pub(super) unsafe fn at(self, index: usize) -> Out<T> {
        // SAFETY: the caller says so.
        if self.0.is_null() {
            self
        } else {
            Out(unsafe { self.0.add(index) })
        }
    }
}

/// One value.
///
/// # Safety
/// `value` is NULL or points to one.
pub(super) unsafe fn given<T: Copy>(value: *const T) -> Done<T> {
    // SAFETY: the caller says so.
    unsafe { value.as_ref() }.copied().ok_or(Fail(NULL_INPUT_PTR))
}

/// The number of elements in an array, of which a negative one means none.
fn length<T>(values: *const T, count: i64) -> Done<usize> {
    let count = count.max(0) as u64;
    if count > 0 && values.is_null() {
        Err(Fail(NULL_INPUT_PTR))
    } else if count > isize::MAX as u64 / size_of::<T>() as u64 {
        // No memory has room for them.
        Err(Fail(BAD_ELEM_NUM))
    } else {
        Ok(count as usize)
    }
}

/// An array, whose address does not matter when it is empty.
///
/// # Safety
/// `values` points to `count` elements, unless `count` is not positive.
pub(super) unsafe fn elements<'a, T>(values: *const T, count: i64) -> Done<&'a [T]> {
    Ok(match length(values, count)? {
        0 => &[],
        // SAFETY: the caller says so.
        count => unsafe { from_raw_parts(values, count) },
    })
}

/// The same for an array to write into.
///
/// # Safety
/// `values` points to `count` elements, unless `count` is not positive, and nothing else uses them meanwhile.
pub(super) unsafe fn elements_mut<'a, T>(values: *mut T, count: i64) -> Done<&'a mut [T]> {
    Ok(match length(values, count)? {
        0 => &mut [],
        // SAFETY: the caller says so.
        count => unsafe { from_raw_parts_mut(values, count) },
    })
}

/// Copy a text to the caller, who has room for `size` bytes with the 0 at the end, or does not want it.
///
/// # Safety
/// `to` is NULL, or points to room for `size` bytes, and `size` is not 0.
pub(super) unsafe fn give(text: &[u8], to: *mut c_char, size: usize) {
    if to.is_null() {
        return;
    }
    let length = text.len().min(size - 1);
    // SAFETY: the caller says that there is room for `length + 1` bytes.
    unsafe {
        to.copy_from_nonoverlapping(text.as_ptr().cast(), length);
        to.add(length).write(0);
    }
}

/// The text of a C string, which is empty when there is none.
///
/// # Safety
/// `text` is NULL or a C string that stays as it is for `'a`.
pub(super) unsafe fn take<'a>(text: *const c_char) -> &'a [u8] {
    if text.is_null() {
        b""
    } else {
        // SAFETY: the caller says so.
        unsafe { CStr::from_ptr(text) }.to_bytes()
    }
}
