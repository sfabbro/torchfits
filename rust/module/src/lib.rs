//! `torchfits._native`: arrays, threads, FITS files and work on images for Python.
//!
//! The Python part of torchfits calls this module, and it changes with it. `src/torchfits/_native.pyi` has all of its
//! functions, most of which are in the modules `python` of the other crates. For cutouts from images, there
//! is `torchfits.open_image`, which does not change like that.
//!
//! ```python
//! from torchfits import _native
//!
//! with _native.FitsFile("image.fits") as file:
//!     print(file.num_hdus(), file.header_values(0)["BITPIX"])
//! ```

use std::path::PathBuf;

#[cfg(target_os = "linux")]
use bolide_base::between;
use bolide_base::python::{gpu, os_error};
use bolide_base::{direct, files, memory, pool, publish, recent};
use pyo3::prelude::*;
use torchfits::guess;

/// How many files are open because somebody has used them not long ago. The system keeps the space of a deleted file,
/// and does not unmount a file system, as long as such a file is open. `forget_file` and `forget_all_files` close them.
#[pyfunction]
fn open_files() -> usize {
    files::count()
}

/// Close a file, and forget what is known about it, before and after it changes.
#[pyfunction]
fn forget_file(path: PathBuf) {
    files::forget(path);
}

/// Close all files, and forget them, what they say about others, and what was read of them.
#[pyfunction]
fn forget_all_files() {
    files::clear();
    guess::forget();
    direct::forget();
}

/// Give back what was unpacked last, the memory that has waited too long for the next array, and that on the way to a
/// GPU or to another process.
#[pyfunction]
fn give_memory_back() {
    gpu::give_back();
    recent::clear();
    memory::trim();
    #[cfg(target_os = "linux")]
    between::clear();
}

/// Keep no more files open than this, and with them so many bytes of what is known about them, or as many as before.
#[pyfunction]
#[pyo3(signature = (files, bytes=None))]
fn keep_files(files: usize, bytes: Option<usize>) {
    files::keep(files, bytes);
}

/// Keep no more bytes than this of the memory that arrays give back, for the next ones. With 0, the batches of a worker
/// process do not go to the main process in memory that comes back either.
#[pyfunction]
fn keep_memory(bytes: usize) {
    memory::keep(bytes);
}

/// Keep no more bytes than this of what was unpacked, for whoever wants other parts of it: tiles, blocks of tables and
/// files, and rows of images that were wanted often.
#[pyfunction]
fn keep_unpacked(bytes: usize) {
    recent::limit(bytes);
}

/// Give a finished file the name `target` in one step, in place of the file that has it, or only if there is none. Both
/// are in the same folder. It is for the same people as the file that it replaces: the owner, the group, the permissions
/// and, on Linux, the access list and the notes of users are those of the old one. If it `lasts`, it is there after a
/// power failure as well, which takes a lot longer.
#[pyfunction]
#[pyo3(signature = (path, target, *, replace, lasts=false))]
fn publish_file(py: Python<'_>, path: PathBuf, target: PathBuf, replace: bool, lasts: bool) -> PyResult<()> {
    let done = py.detach(|| publish::publish(&path, &target, replace, lasts));
    done.map_err(|error| os_error(&target, error))
}

/// The threads that one call can have now.
#[pyfunction]
fn threads() -> usize {
    pool::available()
}

/// The processors that this process may use.
#[pyfunction]
fn processors() -> usize {
    pool::processors()
}

/// Have so many threads, but at most 64, whatever the number of processors, or with 0 as many as there are. Call it
/// before the first read, because later it cannot add any.
#[pyfunction]
fn set_threads(threads: usize) {
    pool::set_size(threads);
}

/// Let no call have more threads than this, or with 0, as many as there are.
#[pyfunction]
fn set_thread_limit(threads: usize) {
    pool::set_limit(threads);
}

// Many functions look at several tensors, and use what they have seen, while no other code of Python can run.
#[pymodule(gil_used = true)]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    bolide_base::python::register(module)?;
    torchfits::python::register(module)?;
    torchfits_image::python::register(module)?;
    torchfits_text::python::register(module)?;
    module.add_function(wrap_pyfunction!(open_files, module)?)?;
    module.add_function(wrap_pyfunction!(forget_file, module)?)?;
    module.add_function(wrap_pyfunction!(forget_all_files, module)?)?;
    module.add_function(wrap_pyfunction!(give_memory_back, module)?)?;
    module.add_function(wrap_pyfunction!(keep_files, module)?)?;
    module.add_function(wrap_pyfunction!(keep_memory, module)?)?;
    module.add_function(wrap_pyfunction!(keep_unpacked, module)?)?;
    module.add_function(wrap_pyfunction!(publish_file, module)?)?;
    module.add_function(wrap_pyfunction!(threads, module)?)?;
    module.add_function(wrap_pyfunction!(processors, module)?)?;
    module.add_function(wrap_pyfunction!(set_threads, module)?)?;
    module.add_function(wrap_pyfunction!(set_thread_limit, module)?)
}
