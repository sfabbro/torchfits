//! A file that stays open.

use std::hash::Hash;
use std::sync::Arc;

use bolide_base::{Array, Version, pool, steady};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::{PyDict, PyList, PySlice, PyTuple, PyType};
use torchfits_tiles::Image;

use super::headers::{Headers, card_texts, keywords, table_info};
use super::images::{give, integer};
use super::tables::Table;
use super::{VersionTuple, away, from_files, raised, version_tuple, warn};
use crate::{Fits, Hdu, Held, Kind, Which, about, cards, cut, images};

const CLOSED: &str = "FITSFile is closed";

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFile>()
}

/// An open file, whatever its name leads to later. If another program writes to it, the next call sees that.
///
/// The order of the axes differs between two methods: `shape()` has that of a tensor, and `image_info()` that of
/// NAXISn, as the header has it.
#[pyclass(frozen, name = "FitsFile", module = "torchfits._native")]
struct PyFile {
    held: Held,
    name: String,
    /// The version that was opened.
    first: Option<Version>,
}

impl PyFile {
    /// Make something of the file as it is now, without Python.
    fn with<T: Hash + Send>(
        &self,
        py: Python<'_>,
        work: impl FnMut(&Fits) -> bolide_base::Result<T> + Send,
    ) -> PyResult<T> {
        away(py, || self.held.make(CLOSED, work))
    }

    /// Pixels of an image in the file as it is now.
    fn pixels<'py>(
        &self,
        py: Python<'py>,
        hdu: i64,
        work: impl FnMut(&Image) -> bolide_base::Result<Array> + Send,
    ) -> PyResult<Bound<'py, PyAny>> {
        give(py, away(py, || self.held.ask(CLOSED, hdu, work))?)
    }

    fn at(&self, py: Python<'_>, hdu: i64) -> PyResult<Arc<Hdu>> {
        self.with(py, |fits| fits.hdu(hdu, ""))
    }
}

/// What a file is opened from.
#[derive(FromPyObject)]
pub(super) enum Name {
    Path(String),
    Bytes(PyBackedBytes),
}

#[pymethods]
impl PyFile {
    /// `path` is the name of a file, or the bytes of one.
    #[new]
    fn new(py: Python<'_>, path: Name) -> PyResult<PyFile> {
        let (fits, name) = match path {
            Name::Path(path) => (from_files(py, || Fits::open(&path))?, path),
            Name::Bytes(bytes) => {
                let (fits, is_cut) = away(py, || Fits::from_bytes(Arc::new(bytes)))?;
                if is_cut {
                    warn(py, cut::END_IS_MISSING)?;
                }
                (fits, "bytes in memory".to_owned())
            }
        };
        Ok(PyFile {
            first: fits.version(),
            held: Held::new(fits, &name),
            name,
        })
    }

    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    /// `(st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns)` of the file, or None if it is in memory.
    fn version(&self, py: Python<'_>) -> PyResult<Option<VersionTuple>> {
        self.with(py, |fits| Ok(version_tuple(fits.version())))
    }

    /// Whether the file is compressed as a whole, with gzip or something else.
    fn is_packed(&self, py: Python<'_>) -> PyResult<bool> {
        self.with(py, |fits| Ok(fits.is_packed()))
    }

    /// The number of the HDU to read if nobody says which one, or None if no HDU has any data.
    fn first_with_data(&self, py: Python<'_>) -> PyResult<Option<i64>> {
        self.with(py, about::first_with_data)
    }

    /// The number of the first table, or None if there is none.
    fn first_table(&self, py: Python<'_>) -> PyResult<Option<i64>> {
        self.with(py, Fits::first_table)
    }

    /// The number of the first HDU with this name, and with this version if there is one.
    fn find(&self, py: Python<'_>, name: Which) -> PyResult<i64> {
        self.with(py, |fits| fits.number(&name))
    }

    /// The same for a table. Images that have the same name do not count.
    fn find_table(&self, py: Python<'_>, name: Which) -> PyResult<i64> {
        self.with(py, |fits| fits.number_of_table(&name))
    }

    /// The pixels of an image, or with `raw` the numbers in the file, without BSCALE and BZERO.
    #[pyo3(signature = (hdu, *, raw=false))]
    fn read_image<'py>(&self, py: Python<'py>, hdu: i64, raw: bool) -> PyResult<Bound<'py, PyAny>> {
        self.pixels(py, hdu, |image| images::read_whole(image, raw, pool::available()))
    }

    /// The pixels from (x1, y1) to (x2, y2), without the last row and column, or as many of them as the image has.
    fn read_window<'py>(
        &self,
        py: Python<'py>,
        hdu: i64,
        x1: i64,
        y1: i64,
        x2: i64,
        y2: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.pixels(py, hdu, |image| images::read_window(image, [x1, y1, x2, y2]))
    }

    /// The window of an image that `key` names, with a number or a slice for the rows and one for the columns, or one
    /// alone for the rows, or for the pixels if there are no rows. A number stands for a slice of one row or column.
    ///
    /// This is a quick way to what is asked for most of the time. None if `key` is something else, if nobody has read
    /// this image before, or if the file is not the one any more that was opened.
    fn cut<'py>(&self, py: Python<'py>, hdu: i64, key: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let Some(fits) = self.held.last().filter(|fits| fits.version() == self.first) else {
            return Ok(None);
        };
        let Some(image) = fits.known_image(hdu) else {
            return Ok(None);
        };
        let Some(window) = window(&image.layout().grid.shape, key) else {
            return Ok(None);
        };
        let read = || steady::once(|| fits.ask(&image, |image| images::read_window(image, window)));
        let array = py.detach(read).and_then(Result::ok);
        array.map(|array| give(py, array)).transpose()
    }

    fn num_hdus(&self, py: Python<'_>) -> PyResult<usize> {
        self.with(py, Fits::count)
    }

    fn hdu_type(&self, py: Python<'_>, hdu: i64) -> PyResult<&'static str> {
        Ok(about::kind(&*self.at(py, hdu)?))
    }

    /// The shape of a tensor: NAXISn in reverse order. `image_info()` has them in the order of the header.
    fn shape(&self, py: Python<'_>, hdu: i64) -> PyResult<Vec<i64>> {
        let hdu = self.at(py, hdu)?;
        if !hdu.is_image() {
            return Err(PyRuntimeError::new_err("Could not read image dimensions"));
        }
        if hdu.axes.len() > 9 {
            about::image(&hdu).map_err(raised)?;
        }
        Ok(hdu.axes.iter().rev().copied().collect())
    }

    fn bitpix(&self, py: Python<'_>, hdu: i64) -> PyResult<i32> {
        let hdu = self.at(py, hdu)?;
        hdu.is_image()
            .then_some(hdu.bitpix)
            .ok_or_else(|| PyRuntimeError::new_err("Could not read image type"))
    }

    fn nrows(&self, py: Python<'_>, hdu: i64) -> PyResult<i64> {
        about::rows(&*self.at(py, hdu)?, "read_nrows").map_err(raised)
    }

    fn colnames<'py>(&self, py: Python<'py>, hdu: i64) -> PyResult<Bound<'py, PyList>> {
        PyList::new(
            py,
            &about::columns(&*self.at(py, hdu)?, "read_colnames")
                .map_err(raised)?
                .names,
        )
    }

    fn table_info<'py>(&self, py: Python<'py>, hdu: i64) -> PyResult<Bound<'py, PyDict>> {
        table_info(py, "", &*self.at(py, hdu)?)
    }

    fn keywords<'py>(&self, py: Python<'py>, hdu: i64, keys: Vec<String>) -> PyResult<Bound<'py, PyDict>> {
        keywords(py, &*self.at(py, hdu)?, &keys, false)
    }

    /// A table of the file. It stays open when this file is closed.
    fn table(&self, py: Python<'_>, hdu: i64) -> PyResult<Table> {
        let fits = self.with(py, |fits| fits.table(hdu).map(|_| fits.clone()))?;
        Ok(Table::of(fits, &self.name, Which::Number(hdu), hdu))
    }

    /// The values of the keywords as text. Of several cards with one keyword, the first one counts, as for everybody
    /// who looks for a name.
    fn header_values<'py>(&self, py: Python<'py>, hdu: i64) -> PyResult<Bound<'py, PyDict>> {
        let values = PyDict::new(py);
        for (name, value, _comment) in card_texts(&*self.at(py, hdu)?) {
            if cards::shows_last(&name) || !values.contains(&name)? {
                values.set_item(name, value)?;
            }
        }
        Ok(values)
    }

    /// The header as an object of `header`, see [`Headers::of`].
    fn header<'py>(
        &self,
        hdu: i64,
        header: &Bound<'py, PyType>,
        card: &Bound<'py, PyType>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (fits, hdu) = self.with(header.py(), |fits| Ok((fits.clone(), fits.hdu(hdu, "read_header")?)))?;
        Headers::new(header, card).of(&fits, &hdu)
    }

    /// The text of all cards as they are in the file.
    fn header_text(&self, py: Python<'_>, hdu: i64) -> PyResult<String> {
        Ok(cards::whole_text(self.at(py, hdu)?.header.cards()))
    }

    /// Whether the values differ from the stored numbers, whether the header could be read, BSCALE and BZERO.
    fn scale_info(&self, py: Python<'_>, hdu: i64) -> PyResult<(bool, bool, f64, f64)> {
        let hdu = self.at(py, hdu)?;
        about::image(&hdu).map_err(raised)?;
        let scale = about::scale(&hdu);
        Ok((scale.changes, scale.is_sound, scale.scale, scale.zero))
    }

    /// (bitpix, naxis, (NAXIS1 .. NAXISn)) in the order of the header, which is not that of a tensor.
    fn image_info<'py>(&self, py: Python<'py>, hdu: i64) -> PyResult<(i32, usize, Bound<'py, PyTuple>)> {
        let hdu = self.at(py, hdu)?;
        let (bitpix, axes) = about::image(&hdu).map_err(raised)?;
        Ok((bitpix, axes.len(), PyTuple::new(py, axes)?))
    }

    fn is_compressed_image(&self, py: Python<'_>, hdu: i64) -> PyResult<bool> {
        Ok(self.at(py, hdu)?.kind == Kind::CompressedImage)
    }

    fn close(&self) {
        self.held.close();
    }

    #[getter]
    fn closed(&self) -> bool {
        self.held.is_closed()
    }

    fn __enter__(this: PyRef<'_, Self>) -> PyRef<'_, Self> {
        this
    }

    #[pyo3(signature = (*_args))]
    fn __exit__(&self, _args: &Bound<'_, PyTuple>) -> bool {
        self.close();
        false
    }

    fn __repr__(&self) -> String {
        let state = if self.closed() { "closed" } else { "open" };
        format!("<FitsFile {:?}, {state}>", self.name)
    }
}

/// The window that an index names in an image of this shape, as [`images::read_window`] takes it.
fn window(shape: &[usize], key: &Bound<'_, PyAny>) -> Option<[i64; 4]> {
    let (&columns, rest) = shape.split_last()?;
    let all = |length: usize| Some([0, length as i64]);
    let (rows, columns) = match (rest.last(), key.cast_exact::<PyTuple>()) {
        (None, _) => (Some([0, 1]), range(columns, key)),
        (Some(&rows), Err(_)) => (range(rows, key), all(columns)),
        (Some(&rows), Ok(both)) if both.len() == 2 => {
            let of = |place, length| range(length, &*both.get_borrowed_item(place).ok()?);
            (of(0, rows), of(1, columns))
        }
        _ => return None,
    };
    let ([y, bottom], [x, right]) = (rows?, columns?);
    Some([x, y, right, bottom])
}

/// The numbers of an axis with this length that a number or a slice names, if it is a usual one.
fn range(length: usize, key: &Bound<'_, PyAny>) -> Option<[i64; 2]> {
    if let Ok(slice) = key.cast_exact::<PySlice>() {
        let range = slice.indices(length as isize).ok().filter(|range| range.step == 1)?;
        return Some([range.start as i64, range.stop as i64]);
    }
    let number = integer(key)?;
    let index = if number < 0 { number + length as i64 } else { number };
    (0..length as i64).contains(&index).then_some([index, index + 1])
}
