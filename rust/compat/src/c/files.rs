//! Opening, creating, flushing and closing files.

use std::cell::Cell;
use std::collections::VecDeque;
use std::ffi::{c_char, c_int};
use std::fs;
use std::os::fd::AsRawFd;
use std::os::unix::fs::MetadataExt;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError, Weak};

use bolide_base::lock::Lock;

use super::pointers::{Out, give, take};
use super::{Handle, answer, caught, lock, lock_file, run, with};
use crate::errors::{Done, Fail, fail, push};
use crate::file::File;
use crate::names::{Existing, New};
use crate::open;
use crate::status;
use crate::storage::Storage;

/// The version of CFITSIO's interface that `fitsio.h` describes.
const SONAME: c_int = 10;

unsafe extern "C" {
    fn pthread_atfork(before: extern "C" fn(), parent: extern "C" fn(), child: extern "C" fn()) -> c_int;
}

/// Files on disk that are open for writing. Who opens one of them for writing once more gets a handle on the same
/// [`File`], as in CFITSIO, because two that do not know of each other would undo each other's changes.
///
/// Nobody holds this lock while waiting for the one of a file.
static WRITTEN: Mutex<Vec<Written>> = Mutex::new(Vec::new());

struct Written {
    device: u64,
    inode: u64,
    file: Weak<Mutex<File>>,
}

thread_local! {
    /// The lock of [`WRITTEN`] while this thread forks.
    static HELD: Cell<Option<MutexGuard<'static, Vec<Written>>>> = const { Cell::new(None) };
}

/// [`WRITTEN`], locked. The child of a fork has only the thread that forked, and a lock that another thread held at
/// that moment would stay locked in it for ever. So a fork waits for this one.
fn written() -> MutexGuard<'static, Vec<Written>> {
    see_forks();
    lock(&WRITTEN)
}

extern "C" fn see_forks() {
    // Not a `Once`, for which the same holds. So two threads can be here at the same time, and all three functions are
    // called twice then.
    static IS_KNOWN: AtomicBool = AtomicBool::new(false);
    if !IS_KNOWN.load(Ordering::Acquire) {
        // SAFETY: the three functions can be called at any time.
        unsafe { pthread_atfork(before_fork, parent_forked, child_forked) };
        IS_KNOWN.store(true, Ordering::Release);
    }
}
bolide_base::at_load!(see_forks);

extern "C" fn before_fork() {
    let held = HELD.take().unwrap_or_else(|| lock(&WRITTEN));
    HELD.set(Some(held));
}

extern "C" fn parent_forked() {
    HELD.set(None);
}

extern "C" fn child_forked() {
    let Some(mut written) = HELD.take() else { return };
    // Nobody is left to go on with a file that another thread was in the middle of.
    written.retain(|other| {
        let file = other.file.upgrade();
        file.is_some_and(|file| !matches!(file.try_lock(), Err(TryLockError::WouldBlock)))
    });
}

// SAFETY: its pointers lead to what it owns, and only C uses them.
unsafe impl Send for File {}

/// The handles that were closed last, in this order. Their memory stays as it is for a while, so that whoever closes a
/// handle twice, or goes on with it, gets an error. Another handle could be there otherwise.
static CLOSED: Lock<VecDeque<Closed>> = Lock::new(VecDeque::new());
const MOST_CLOSED: usize = 1000;

struct Closed(*mut Handle);

// SAFETY: nothing but its memory is left of a handle that is closed.
unsafe impl Send for Closed {}

/// # Safety
/// The handle came from [`hand_over`] and was closed just now.
unsafe fn keep(handle: *mut Handle) {
    let mut closed = CLOSED.lock();
    closed.push_back(Closed(handle));
    if closed.len() > MOST_CLOSED
        && let Some(Closed(oldest)) = closed.pop_front()
    {
        // SAFETY: it came from a `Box`, and only here does it leave the list.
        drop(unsafe { Box::from_raw(oldest) });
    }
}

/// Which file on disk it is.
fn identity(storage: &Storage) -> Option<(u64, u64)> {
    let about = storage.file()?.metadata().ok()?;
    Some((about.dev(), about.ino()))
}

impl Handle {
    fn new(file: Arc<Mutex<File>>) -> Done<Handle> {
        let mut there = lock_file(&file)?;
        there.publish();
        let (position, members) = (Cell::new(there.current()), &raw const *there);
        drop(there);
        let file = Some(file);
        Ok(Handle {
            position,
            members,
            file,
        })
    }

    /// The first handle on a file. If it can be written, others can find it.
    fn first(file: File, written: Option<&mut Vec<Written>>) -> Done<Handle> {
        let place = identity(file.storage());
        let file = Arc::new(Mutex::new(file));
        if let Some((written, (device, inode))) = written.zip(place) {
            let file = Arc::downgrade(&file);
            written.push(Written { device, inode, file });
        }
        Handle::new(file)
    }

    fn open(name: &Existing, is_writable: bool) -> Done<Handle> {
        // A section is a copy of what is on the disk, so the file is not shared with others who write to it.
        let mut written = (is_writable && name.section.is_none()).then(written);
        let storage = open::find(name, is_writable)?;
        let known = written.as_ref().and_then(|written| {
            let place = identity(&storage)?;
            let known = written.iter().find(|file| (file.device, file.inode) == place)?;
            known.file.upgrade()
        });
        let mut handle = if let Some(file) = known {
            drop(written);
            let handle = Handle::new(file)?;
            handle.position.set(0);
            handle
        } else {
            let file = open::begin(name, storage, is_writable)?;
            let handle = Handle::first(file, written.as_deref_mut());
            drop(written);
            handle?
        };
        let mut file = handle.file()?;
        let done = name.extension.as_ref().map_or(Ok(()), |to| open::go_to(&mut file, to));
        let copy = done.and_then(|()| {
            let section = name.section.as_ref();
            section
                .map(|section| open::copy_section(&mut file, name, section))
                .transpose()
        });
        // Without a name for it, this is the first HDU, wherever others who have the file are.
        if name.extension.is_some() || name.section.is_some() {
            handle.position.set(file.current());
        }
        file.publish();
        drop(file);
        match copy {
            Ok(None) => Ok(handle),
            Ok(Some(copy)) => handle.close(true).and_then(|()| Handle::first(copy, None)),
            Err(error) => {
                let _ = handle.close(false);
                Err(error)
            }
        }
    }

    fn create(name: &New) -> Done<Handle> {
        Handle::first(open::create(name)?, Some(&mut written()))
    }

    /// Close the file if this is the last handle on it. After an error, nothing is added to the file anymore, but what
    /// was written before gets into it.
    fn close(&mut self, is_fine: bool) -> Done {
        drop(self.file()?);
        self.members = null();
        let Some(shared) = self.file.take() else { return Ok(()) };
        let mut file = lock(&shared);
        let mut done = Ok(());
        if is_fine {
            let position = self.position.get();
            done = if file.current() == position {
                file.finish()
            } else {
                file.move_to(position + 1)
            };
        }
        done = done.and(file.flush());
        file.publish();
        let is_writable = file.is_writable();
        drop(file);
        // As long as this is locked, nobody can get another handle on the file.
        let written = is_writable.then(written);
        let Some(file) = Arc::into_inner(shared) else {
            return done;
        };
        if let Some(mut written) = written {
            written.retain(|other| other.file.strong_count() > 0);
        }
        let file = file.into_inner().unwrap_or_else(PoisonError::into_inner);
        let name = file.name.clone();
        done.and(file.end().and_then(close_disk).inspect_err(|_| {
            push("failed to close the following file: (ffclos)");
            push(&name);
        }))
    }
}

/// Storage behind a network can tell only now that there was no room for something.
fn close_disk(file: Option<fs::File>) -> Done {
    file.map_or(Ok(()), bolide_base::file::close)
        .map_err(|_| Fail(status::FILE_NOT_CLOSED))
}

fn hand_over(to: Out<*mut Handle>, status: Out<c_int>, open: impl FnOnce() -> Done<Handle>) -> c_int {
    to.set(null_mut());
    run(status, || {
        if to.is_null() {
            return Err(Fail(status::NULL_INPUT_PTR));
        }
        to.set(Box::into_raw(Box::new(open()?)));
        Ok(())
    })
}

/// # Safety
/// `name` is a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffdkopn(
    handle: Out<*mut Handle>,
    name: *const c_char,
    mode: c_int,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    let name = unsafe { take(name) };
    hand_over(handle, status, || Handle::open(&Existing::literal(name)?, mode != 0))
}

/// # Safety
/// `name` is a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffopentest(
    soname: c_int,
    handle: Out<*mut Handle>,
    name: *const c_char,
    mode: c_int,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    let name = unsafe { take(name) };
    hand_over(handle, status, || {
        if soname != SONAME {
            return fail(
                status::FILE_NOT_OPENED,
                "this program was compiled with another fitsio.h",
            );
        }
        Handle::open(&Existing::parse(name)?, mode != 0)
    })
}

/// # Safety
/// `name` is a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffdkinit(
    handle: Out<*mut Handle>,
    name: *const c_char,
    status: Out<c_int>,
) -> c_int {
    // SAFETY: the caller says so.
    let name = unsafe { take(name) };
    hand_over(handle, status, || Handle::create(&New::literal(name)?))
}

/// # Safety
/// `name` is a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffinit(handle: Out<*mut Handle>, name: *const c_char, status: Out<c_int>) -> c_int {
    // SAFETY: the caller says so.
    let name = unsafe { take(name) };
    hand_over(handle, status, || Handle::create(&New::parse(name)?))
}

/// # Safety
/// `handle` is open, and `name` points to room for 1025 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffflnm(handle: *const Handle, name: *mut c_char, status: Out<c_int>) -> c_int {
    // SAFETY: the caller says so.
    let done = unsafe { file_of(handle) }.map(|file| unsafe { give(&file.name, name, 1025) });
    answer(status, done)
}

/// # Safety
/// See [`with`].
unsafe fn file_of<'a>(handle: *const Handle) -> Done<MutexGuard<'a, File>> {
    // SAFETY: the caller says so.
    unsafe { handle.as_ref() }.ok_or(Fail(status::NULL_INPUT_PTR))?.file()
}

/// The descriptor of the file, or -1 if it is only in memory. It still belongs to the file.
///
/// # Safety
/// `handle` is NULL or open.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_fits_get_diskfile_fd(handle: *const Handle) -> c_int {
    // SAFETY: the caller says so.
    let file = unsafe { file_of(handle) }.ok();
    let disk = file.as_ref().and_then(|file| file.storage().file());
    disk.map_or(-1, AsRawFd::as_raw_fd)
}

/// The bytes of a file that is only in memory, and how many there are, or NULL if it is on disk. They stay where they
/// are until somebody writes to the file or closes it.
///
/// # Safety
/// `handle` is NULL or open.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_fits_get_memory(handle: *const Handle, size: Out<i64>) -> *const u8 {
    // SAFETY: the caller says so.
    let file = unsafe { file_of(handle) }.ok();
    let bytes = file.as_ref().and_then(|file| file.storage().bytes());
    size.set(bytes.map_or(0, <[u8]>::len) as i64);
    bytes.map_or(std::ptr::null(), <[u8]>::as_ptr)
}

/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffflus(handle: *mut Handle, status: Out<c_int>) -> c_int {
    // SAFETY: the caller says so.
    unsafe { with(handle, status, File::save) }
}

/// This also works after an error, which then stays the answer.
///
/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffflsh(handle: *mut Handle, _clear: c_int, status: Out<c_int>) -> c_int {
    let before = status.get().max(0);
    status.set(0);
    // SAFETY: the caller says so.
    let here = unsafe { with(handle, status, File::flush) };
    status.set(if before > 0 { before } else { here });
    status.get()
}

/// The file is closed afterwards, whatever the answer is, unless this handle was closed before, or the file is in the
/// middle of [`super::images::torchfits_fits_write_pixels`].
///
/// # Safety
/// See [`with`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn torchfits_ffclos(handle: *mut Handle, status: Out<c_int>) -> c_int {
    // SAFETY: the caller says so.
    if let Err(error) = unsafe { file_of(handle) } {
        return answer(status, Err(error));
    }
    let is_fine = status.get() <= 0;
    // SAFETY: the caller says so. Handles come from `hand_over`, and nobody uses this one meanwhile.
    let done = caught(|| unsafe { &mut *handle }.close(is_fine));
    // SAFETY: as above.
    unsafe { keep(handle) };
    if is_fine { answer(status, done) } else { status.get() }
}
