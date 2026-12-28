//! The C interface, which `include/fitsio.h` describes.
//!
//! What the caller's pointers point to is up to the caller, as in CFITSIO. Everything else is checked, and no panic
//! crosses this border.

use std::cell::{Cell, RefCell};
use std::ffi::c_int;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use self::pointers::Out;
use crate::errors::{self, Done, Fail, fail};
use crate::file::File;
use crate::status::{BAD_FILEPTR, NULL_INPUT_PTR};

mod cards;
mod files;
mod hdus;
mod headers;
mod images;
mod keys;
mod messages;
mod numbers;
mod pointers;
mod tables;

/// What CFITSIO's guide calls a "non-CFITSIO program error".
const PROGRAM_ERROR: i32 = 1;

/// What C calls `fitsfile`. Several of them can share a file, and each has a current HDU of its own.
#[repr(C)]
pub struct Handle {
    /// Counted from 0.
    position: Cell<c_int>,
    /// The file once more, for C to look at. It is NULL when the handle is closed.
    members: *const File,
    /// None when the handle is closed.
    file: Option<Arc<Mutex<File>>>,
}

impl Handle {
    /// The file, as soon as no other thread uses it.
    fn file(&self) -> Done<MutexGuard<'_, File>> {
        let file = self.file.as_ref();
        lock_file(file.ok_or_else(|| {
            errors::push("this file is closed already");
            Fail(BAD_FILEPTR)
        })?)
    }
}

thread_local! {
    /// The files whose `progress` functions run on this thread now. Another thread has them locked, and waits.
    static REPORTING: RefCell<Vec<*const Mutex<File>>> = const { RefCell::new(Vec::new()) };
}

/// Call a function of the caller while this file is locked.
fn reporting(file: *const Mutex<File>, call: impl FnOnce()) {
    REPORTING.with_borrow_mut(|files| files.push(file));
    call();
    REPORTING.with_borrow_mut(Vec::pop);
}

/// The same as [`lock`], but an error for somebody who would wait for himself.
fn lock_file(file: &Arc<Mutex<File>>) -> Done<MutexGuard<'_, File>> {
    let is_reported = REPORTING.try_with(|files| files.borrow().contains(&Arc::as_ptr(file)));
    if is_reported.unwrap_or(false) {
        return fail(
            PROGRAM_ERROR,
            "a progress function cannot use the file that is being written",
        );
    }
    Ok(lock(file))
}

/// Wait until no other thread uses this. What a panic left behind is still good enough to be closed.
fn lock<T>(what: &Mutex<T>) -> MutexGuard<'_, T> {
    what.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Carry out one function. As in CFITSIO, nearly all of them do nothing when `status` holds an error already, and a new
/// error goes there. The answer is the status.
fn run(status: Out<c_int>, work: impl FnOnce() -> Done) -> c_int {
    if status.get() > 0 {
        status.get()
    } else {
        answer(status, caught(work))
    }
}

/// The same for a function that works on a file. Before it begins, the file goes to the HDU of the handle.
///
/// # Safety
/// `handle` is NULL, or came from here. No other thread uses it, and not more than 1000 were closed after it.
unsafe fn with(handle: *const Handle, status: Out<c_int>, work: impl FnOnce(&mut File) -> Done) -> c_int {
    run(status, || {
        // SAFETY: the caller says so.
        let handle = unsafe { handle.as_ref() }.ok_or(Fail(NULL_INPUT_PTR))?;
        let mut file = handle.file()?;
        // What a panic leaves behind has to get to C as well.
        let done = caught(|| {
            file.move_to(handle.position.get() + 1)?;
            work(&mut file)
        });
        handle.position.set(file.current());
        file.publish();
        done
    })
}

/// Note what came out of a function. An error that was there before gives way to the new one.
fn answer(status: Out<c_int>, done: Done) -> c_int {
    match done {
        Ok(()) => status.get(),
        Err(Fail(code)) => {
            status.set(code);
            code
        }
    }
}

fn caught(work: impl FnOnce() -> Done) -> Done {
    catch_unwind(AssertUnwindSafe(work)).unwrap_or_else(|_| {
        errors::push("this is a bug in torchfits, and stderr says where");
        Err(Fail(PROGRAM_ERROR))
    })
}
