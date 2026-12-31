//! What a file is for a program in C: a name with bytes, or a descriptor.

use std::ffi::c_int;
use std::fs::File;
use std::io;
use std::path::Path;

/// The file with this name. It has none if the name cannot be one here.
#[cfg(unix)]
#[allow(clippy::unnecessary_wraps)]
pub fn path(name: &[u8]) -> Option<&Path> {
    use std::os::unix::ffi::OsStrExt;
    Some(Path::new(std::ffi::OsStr::from_bytes(name)))
}

/// The file with this name in UTF-8, which is not what a call of the C library takes.
#[cfg(not(unix))]
pub fn path(name: &[u8]) -> Option<&Path> {
    std::str::from_utf8(name).ok().map(Path::new)
}

/// Another one for the file that the caller has opened.
///
/// # Safety
/// Nobody closes the descriptor meanwhile.
#[cfg(unix)]
pub unsafe fn open(descriptor: c_int) -> io::Result<File> {
    use std::os::fd::BorrowedFd;
    // SAFETY: the caller says so.
    let file = unsafe { BorrowedFd::borrow_raw(descriptor) };
    Ok(file.try_clone_to_owned()?.into())
}

/// The same. On Windows, descriptors are those of the C library, and the system has handles.
///
/// # Safety
/// Nobody closes the descriptor meanwhile.
#[cfg(windows)]
pub unsafe fn open(descriptor: c_int) -> io::Result<File> {
    use std::ffi::c_uint;
    use std::os::windows::io::{BorrowedHandle, RawHandle};

    type Handler = extern "C" fn(*const u16, *const u16, *const u16, c_uint, usize);
    unsafe extern "C" {
        fn _get_osfhandle(descriptor: c_int) -> isize;
        fn _set_thread_local_invalid_parameter_handler(handler: Option<Handler>) -> Option<Handler>;
    }
    extern "C" fn go_on(_: *const u16, _: *const u16, _: *const u16, _: c_uint, _: usize) {}

    // Without this, the library ends the process for a descriptor that is none.
    // SAFETY: both can be called at any time.
    let handle = unsafe {
        let before = _set_thread_local_invalid_parameter_handler(Some(go_on));
        let handle = _get_osfhandle(descriptor);
        _set_thread_local_invalid_parameter_handler(before);
        handle
    };
    // -1 is for none, and -2 for the output of a program without a window.
    if handle < 0 {
        return Err(io::Error::from(io::ErrorKind::InvalidInput));
    }
    // SAFETY: the caller says so.
    let file = unsafe { BorrowedHandle::borrow_raw(handle as RawHandle) };
    Ok(file.try_clone_to_owned()?.into())
}

/// The descriptor of an open file, or -1 where the system has none.
#[cfg(unix)]
pub fn descriptor(file: &File) -> c_int {
    use std::os::fd::AsRawFd;
    file.as_raw_fd()
}

/// The descriptor of an open file, or -1 where the system has none.
#[cfg(not(unix))]
pub fn descriptor(_: &File) -> c_int {
    -1
}
