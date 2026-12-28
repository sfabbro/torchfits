//! The same for rows of Python. They come from any object with the method `__arrow_c_array__`.

use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use bolide_base::arrow::Lent;
use bolide_base::python::arrow::LentRows;
use bolide_base::python::os_error;
use bolide_base::{Error, file, pool};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::{csv, votable, write_rows};

/// Adds the functions to a module.
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(append_csv, module)?)?;
    module.add_function(wrap_pyfunction!(append_votable_rows, module)?)?;
    module.add_function(wrap_pyfunction!(votable_rows, module)?)
}

/// What can go wrong while the lines are written.
enum Failure {
    Rows(Error),
    File(io::Error),
}

impl From<Error> for Failure {
    fn from(error: Error) -> Failure {
        Failure::Rows(error)
    }
}

impl From<io::Error> for Failure {
    fn from(error: io::Error) -> Failure {
        Failure::File(error)
    }
}

impl Failure {
    fn at(self, path: &Path) -> PyErr {
        match self {
            Failure::Rows(error) => error.into(),
            Failure::File(error) => os_error(path, error),
        }
    }
}

/// Let `write` add something to the end of a file.
fn append(py: Python<'_>, path: &Path, write: impl FnOnce(&mut File) -> Result<(), Failure> + Send) -> PyResult<()> {
    let done = py.detach(|| {
        let mut file = OpenOptions::new().append(true).create(true).open(path)?;
        write(&mut file)?;
        Ok(file::close(file)?)
    });
    done.map_err(|failure: Failure| failure.at(path))
}

/// Write rows to the end of a file as the text that pyarrow would write, and before them the `names` of the columns, if
/// somebody wants them. If a column has a type that nobody knows here, the answer is False, and the file stays as it
/// is.
#[pyfunction]
#[pyo3(signature = (path, rows, *, delimiter=",", names=false))]
fn append_csv(py: Python<'_>, path: PathBuf, rows: &Bound<'_, PyAny>, delimiter: &str, names: bool) -> PyResult<bool> {
    let &[delimiter] = delimiter.as_bytes() else {
        return Err(Error::Argument("one character of ASCII separates the values".into()).into());
    };
    if matches!(delimiter, b'"' | b'\r' | b'\n' | 0) {
        return Err(Error::Argument("this character cannot separate values".into()).into());
    }
    let lent = LentRows::of(rows)?;
    let (count, columns) = lent.columns()?;
    if columns.is_empty() || !columns.iter().all(csv::is_known) {
        return Ok(false);
    }
    append(py, &path, |file| {
        if names {
            file.write_all(&csv::names(&columns, delimiter))?;
        }
        write_rows(file, count, columns.len(), pool::available(), |out, row| {
            csv::put_row(out, &columns, row, delimiter)
        })
    })?;
    Ok(true)
}

/// Write rows to the end of a file as the `<TR>` elements of a VOTable. In a cell with several values, each missing one
/// gets the text that `missing` has for the column. If that is None, a missing one is a `ValueError`.
#[pyfunction]
fn append_votable_rows(
    py: Python<'_>,
    path: PathBuf,
    rows: &Bound<'_, PyAny>,
    missing: Vec<Option<String>>,
) -> PyResult<()> {
    let lent = LentRows::of(rows)?;
    let (count, columns) = votable_columns(&lent, &missing)?;
    append(py, &path, |file| write_votable_rows(file, count, &columns, &missing))
}

/// The same as bytes.
#[pyfunction]
fn votable_rows<'py>(
    py: Python<'py>,
    rows: &Bound<'py, PyAny>,
    missing: Vec<Option<String>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let lent = LentRows::of(rows)?;
    let (count, columns) = votable_columns(&lent, &missing)?;
    let mut bytes = Vec::new();
    let done = py.detach(|| write_votable_rows(&mut bytes, count, &columns, &missing));
    done.map_err(|failure| failure.at(Path::new("")))?;
    Ok(PyBytes::new(py, &bytes))
}

fn votable_columns<'a>(lent: &'a LentRows<'_>, missing: &[Option<String>]) -> PyResult<(usize, Vec<Lent<'a>>)> {
    let (count, columns) = lent.columns()?;
    if columns.len() != missing.len() {
        return Err(Error::Argument("every column needs an entry in the list `missing`".into()).into());
    }
    if let Some(column) = columns.iter().find(|column| !votable::is_known(column)) {
        let text = format!("a VOTable has no values like those of the column {:?}", column.name);
        return Err(Error::Unsupported(text).into());
    }
    Ok((count, columns))
}

fn write_votable_rows<W: Write + Send>(
    to: &mut W,
    rows: usize,
    columns: &[Lent<'_>],
    missing: &[Option<String>],
) -> Result<(), Failure> {
    let values = columns.iter().map(votable::width).fold(0, usize::saturating_add);
    write_rows(to, rows, values, pool::available(), |out, row| {
        votable::put_row(out, columns, row, missing)
    })
}
