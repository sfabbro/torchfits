//! The functions for Python. The package torchfits is built on them, and checks what its users ask for.

mod file;
mod headers;
mod images;
mod lists;
mod progress;
mod tables;
mod texts;
mod writing;

use std::ffi::CString;
use std::hash::Hash;
use std::sync::Arc;

use bolide_base::changing::UNDER_WAY;
use bolide_base::intern;
use bolide_base::steady::steady;
use bolide_base::{Error, Version};
use pyo3::exceptions::{
    PyMemoryError, PyNotImplementedError, PyRuntimeError, PyTypeError, PyUnicodeError, PyUserWarning, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyString, PyTuple};

use crate::cut::END_IS_MISSING;
use crate::fits::CUT_OFF;
use crate::images::DAMAGED as DAMAGED_TILES;
use crate::tables::packed::DAMAGED as DAMAGED_TABLE;
use crate::{Fits, Hdu, Which, cut};

/// Adds the functions for FITS files to a module.
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    headers::register(module)?;
    images::register(module)?;
    file::register(module)?;
    tables::register(module)?;
    progress::register(module)?;
    lists::register(module)?;
    texts::register(module)?;
    writing::register(module)
}

/// A number, a name, or a name and a version, as in `("SCI", 2)`. The package has such a pair as a kind of string with
/// the attribute `name_and_version`, because most of it takes numbers and strings only.
impl<'py> FromPyObject<'_, 'py> for Which {
    type Error = PyErr;

    fn extract(object: Borrowed<'_, 'py, PyAny>) -> PyResult<Which> {
        let pair = |pair: &Bound<'_, PyAny>| pair.extract().map(|(name, version)| Which::Version(name, version));
        if let Ok(name) = object.cast_exact::<PyString>() {
            return Ok(Which::Name(name.to_cow()?.into_owned()));
        }
        if object.is_instance_of::<PyString>() {
            let named = object.getattr_opt(intern!(object.py(), "name_and_version"))?;
            return named.map_or_else(|| object.extract().map(Which::Name), |named| pair(&named));
        }
        let which = match object.is_instance_of::<PyTuple>() {
            true => pair(&object),
            false => object.extract().map(Which::Number),
        };
        which.map_err(|_| {
            let text = r#"hdu must be a number counted from 0, a name, or a name and a version as in ("SCI", 2)"#;
            let object = object.repr().map(|repr| repr.to_string()).unwrap_or_default();
            PyTypeError::new_err(format!("{text}, and not {object}"))
        })
    }
}

/// What Python raises. The users of torchfits have always caught a `RuntimeError` for everything about a file, and the
/// classes of torchfits itself are one, too.
pub fn raised(error: Error) -> PyErr {
    match error {
        Error::Forbidden(text) => of_torchfits("FITSPermissionError", text),
        Error::File(text) if text.contains(CUT_OFF) || text.contains(END_IS_MISSING) => {
            of_torchfits("TruncatedFITSError", text)
        }
        Error::File(text) if text.contains(DAMAGED_TILES) => of_torchfits("FITSFormatError", text),
        Error::File(text) if text.contains(DAMAGED_TABLE) => of_torchfits("_DamagedTableError", text),
        Error::File(text) if text.contains(UNDER_WAY) => of_torchfits("FileChangedError", text),
        Error::Argument(text) => PyValueError::new_err(text),
        Error::Encoding(text) => PyUnicodeError::new_err(text),
        Error::Unsupported(text) => PyNotImplementedError::new_err(text),
        Error::Memory(text) => PyMemoryError::new_err(text),
        Error::File(text) | Error::Missing(text) | Error::Internal(text) => PyRuntimeError::new_err(text),
    }
}

/// An error of this class in `torchfits._errors`.
fn of_torchfits(class: &str, text: String) -> PyErr {
    Python::attach(|py| {
        let make = || py.import("torchfits._errors")?.getattr(class)?.call1((text,));
        make().map_or_else(|error| error, PyErr::from_value)
    })
}

/// Do something without Python, so that other threads of the caller go on meanwhile. All work that opens files goes
/// this way, because it ends with the warnings about those that are [`cut`].
fn detached<T: Send>(py: Python<'_>, work: impl FnOnce() -> T + Send) -> PyResult<T> {
    let done = py.detach(work);
    cut::tell(|text| warn(py, text))?;
    Ok(done)
}

fn warn(py: Python<'_>, text: &str) -> PyResult<()> {
    PyErr::warn(py, &py.get_type::<PyUserWarning>(), &CString::new(text)?, 1)
}

/// The same for what can go wrong.
fn away<T: Send>(py: Python<'_>, work: impl FnOnce() -> bolide_base::Result<T> + Send) -> PyResult<T> {
    detached(py, work)?.map_err(raised)
}

/// The same for something that is made of files, which `work` opens. It is made again if another program writes to one
/// of them meanwhile.
fn from_files<T: Hash + Send>(py: Python<'_>, work: impl FnMut() -> bolide_base::Result<T> + Send) -> PyResult<T> {
    away(py, || steady(work))
}

/// The same for the file with this name.
fn from_file<T: Hash + Send>(
    py: Python<'_>,
    name: &str,
    mut work: impl FnMut(&Fits) -> bolide_base::Result<T> + Send,
) -> PyResult<T> {
    from_files(py, || Fits::open(name)?.make(&mut work))
}

/// The same for what follows from its headers alone.
fn from_headers<T: Hash + Send>(
    py: Python<'_>,
    name: &str,
    mut work: impl FnMut(&Fits) -> bolide_base::Result<T> + Send,
) -> PyResult<T> {
    from_files(py, || Fits::open(name)?.make_from_headers(&mut work))
}

fn hdu_of(py: Python<'_>, path: &str, hdu: &Which, reader: &str) -> PyResult<Arc<Hdu>> {
    from_headers(py, path, |fits| fits.hdu(fits.number(hdu)?, reader))
}

/// The same for a function about tables. An image can have the same name as a table, and then it does not count.
fn table_of(py: Python<'_>, path: &str, hdu: &Which, reader: &str) -> PyResult<Arc<Hdu>> {
    from_headers(py, path, |fits| fits.hdu(fits.number_of_table(hdu)?, reader))
}

/// (st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns), as `os.stat` gives them.
type VersionTuple = (u64, u64, u64, i64, i64);

fn version_tuple(version: Option<Version>) -> Option<VersionTuple> {
    version.map(|v| (v.device, v.inode, v.size, v.modified_ns, v.changed_ns))
}
