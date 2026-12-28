//! The first file is written when a fork has begun already. That happens once in a process, so this test makes many.

use std::ffi::{CString, c_char, c_int, c_long, c_uint, c_void};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use torchfits_compat as _; // where the first functions below are

unsafe extern "C" {
    #[link_name = "torchfits_ffinit"]
    fn ffinit(handle: *mut *mut c_void, name: *const c_char, status: *mut c_int) -> c_int;
    #[link_name = "torchfits_ffcrim"]
    fn ffcrim(handle: *mut c_void, kind: c_int, naxis: c_int, axes: *const c_long, status: *mut c_int) -> c_int;
    #[link_name = "torchfits_ffclos"]
    fn ffclos(handle: *mut c_void, status: *mut c_int) -> c_int;

    fn alarm(seconds: c_uint) -> c_uint;
    fn fork() -> c_int;
    fn pthread_atfork(
        before: Option<extern "C" fn()>,
        parent: Option<extern "C" fn()>,
        child: Option<extern "C" fn()>,
    ) -> c_int;
    fn waitpid(child: c_int, status: *mut c_int, options: c_int) -> c_int;
    fn _exit(status: c_int) -> !;
}

/// Whether there is a new file with this name now, in the place of the last one.
fn write(name: &str) -> bool {
    let path = CString::new(format!("!{}/{name}.fits", env!("CARGO_TARGET_TMPDIR"))).unwrap();
    let (mut handle, mut status) = (null_mut(), 0);
    // SAFETY: the name ends with 0, nobody else has the handle, and an image without axes needs no list of them.
    unsafe {
        ffinit(&mut handle, path.as_ptr(), &mut status);
        ffcrim(handle, 8, 0, null(), &mut status);
        ffclos(handle, &mut status) == 0
    }
}

/// Whether `work` is true in a child process, which has some seconds for it.
fn holds_in_a_child(work: impl FnOnce() -> bool) -> bool {
    // SAFETY: the child does its work and ends, and a signal ends it if it has to wait for ever.
    unsafe {
        let child = fork();
        if child == 0 {
            alarm(5);
            _exit(work().into());
        }
        let mut status = 0;
        waitpid(child, &mut status, 0);
        status == 1 << 8
    }
}

/// What another library does before a fork. Meanwhile, some threads write files, and go on with that.
extern "C" fn meanwhile() {
    static HAS_WRITTEN: AtomicBool = AtomicBool::new(false);
    for name in ["a", "b", "c"] {
        thread::spawn(move || {
            while write(name) {
                HAS_WRITTEN.store(true, Ordering::Relaxed)
            }
        });
    }
    while !HAS_WRITTEN.load(Ordering::Relaxed) {
        thread::yield_now();
    }
}

fn forks_while_it_writes_first() -> bool {
    // SAFETY: the handler only starts threads.
    unsafe { pthread_atfork(Some(meanwhile), None, None) };
    holds_in_a_child(|| write("child"))
}

#[test]
fn a_child_writes_files_when_the_first_one_was_written_during_the_fork() {
    assert!(holds_in_a_child(|| write("alone")));
    assert!((0..100).all(|_| holds_in_a_child(forks_while_it_writes_first)));
}
