//! Columns whose texts all have the same length, for Python's texts of any length.

use std::borrow::Cow;
use std::iter;
use std::ops::Range;

use bolide_base::python::{Library, View};
use bolide_base::{Array, DType, Numbers};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString, PyTuple};
use pyo3::wrap_pyfunction;

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(list_texts, module)?)?;
    module.add_function(wrap_pyfunction!(pad_texts, module)?)?;
    module.add_function(wrap_pyfunction!(pad_arrow_texts, module)?)
}

/// The rows of a column of bytes as a list of `str`. A zero ends a text. If each of several texts in a cell has so many
/// characters (`each`), blanks take the place of the zeros and of what is behind them. With `strip`, a row ends before
/// the spaces behind it. It is None if not all bytes are ASCII, because the other ones depend on the encoding.
#[pyfunction]
#[pyo3(signature = (cells, *, strip = true, each = None))]
fn list_texts<'py>(
    cells: &Bound<'py, PyAny>,
    strip: bool,
    each: Option<usize>,
) -> PyResult<Option<Bound<'py, PyList>>> {
    let view = View::of(cells)?;
    let width = match (view.dtype(), view.shape()) {
        (DType::UInt8, &[_, width]) if width > 0 => width,
        _ => return Ok(None),
    };
    let Ok(text) = str::from_utf8(view.bytes()?) else {
        return Ok(None);
    };
    if !text.is_ascii() {
        return Ok(None);
    }
    let has_zeros = text.as_bytes().contains(&0);
    let each = each.filter(|each| (1..width).contains(each));
    let texts = (0..text.len() / width).map(|row| {
        let cell = &text[row * width..][..width];
        let cell = match each {
            _ if !has_zeros => Cow::from(cell),
            None => Cow::from(before_a_zero(cell)),
            Some(each) => Cow::from(with_blanks(cell, each)),
        };
        PyString::new(cells.py(), if strip { cell.trim_end_matches(' ') } else { &cell })
    });
    PyList::new(cells.py(), texts).map(Some)
}

fn before_a_zero(text: &str) -> &str {
    text.split('\0').next().unwrap_or("")
}

/// The texts in a cell, which have so many characters each, with blanks behind their ends.
fn with_blanks(cell: &str, each: usize) -> String {
    let mut whole = String::with_capacity(cell.len());
    for start in (0..cell.len()).step_by(each) {
        let part = &cell[start..cell.len().min(start + each)];
        whole.push_str(before_a_zero(part));
        whole.extend(iter::repeat_n(' ', start + part.len() - whole.len()));
    }
    whole
}

/// The texts of a list or tuple as an array of bytes, with one row for each and zeros behind the shorter ones. It is
/// None if one is no `str`, or has something else than printable ASCII, or if all are empty.
#[pyfunction]
fn pad_texts<'py>(py: Python<'py>, texts: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    // Both stay as they are while this looks at them, because no other thread of Python runs.
    let text = |object: Bound<'py, PyAny>| object.cast_into_exact::<PyString>().ok();
    let texts: Option<Vec<Bound<'py, PyString>>> = match (texts.cast_exact::<PyList>(), texts.cast_exact::<PyTuple>()) {
        (Ok(list), _) => list.iter().map(text).collect(),
        (_, Ok(tuple)) => tuple.iter().map(text).collect(),
        _ => None,
    };
    let Some(texts) = texts else { return Ok(None) };
    let bytes: Option<Vec<&[u8]>> = texts.iter().map(|text| text.to_str().ok().map(str::as_bytes)).collect();
    let Some(bytes) = bytes else { return Ok(None) };
    pad(py, bytes.iter().copied())
}

/// The same for the texts of an array of Arrow: `offsets` says where in `bytes` each of them begins, and has one more
/// entry for the end of the last one.
#[pyfunction]
fn pad_arrow_texts<'py>(
    py: Python<'py>,
    offsets: &Bound<'py, PyAny>,
    bytes: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let (offsets, bytes) = (View::of(offsets)?, View::of(bytes)?);
    let all = bytes.bytes()?;
    let part = |range: Range<Option<usize>>| all.get(range.start?..range.end?);
    let ranges = |place: &dyn Fn(usize) -> Option<usize>| -> Option<Vec<&[u8]>> {
        (1..offsets.count())
            .map(|end| part(place(end - 1)..place(end)))
            .collect()
    };
    let texts = match offsets.dtype() {
        DType::Int32 => {
            let offsets = offsets.numbers::<i32>().unwrap_or_default();
            ranges(&|index| usize::try_from(*offsets.get(index)?).ok())
        }
        DType::Int64 => {
            let offsets = offsets.numbers::<i64>().unwrap_or_default();
            ranges(&|index| usize::try_from(*offsets.get(index)?).ok())
        }
        _ => None,
    };
    let Some(texts) = texts else { return Ok(None) };
    pad(py, texts.iter().copied())
}

fn pad<'py, 'a>(
    py: Python<'py>,
    texts: impl ExactSizeIterator<Item = &'a [u8]> + Clone,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let width = texts.clone().map(<[u8]>::len).max().unwrap_or(0);
    if width == 0 {
        return Ok(None);
    }
    let mut padded = Array::zeros(DType::UInt8, &[texts.len(), width])?;
    for (text, out) in texts.zip(padded.bytes_mut().chunks_exact_mut(width)) {
        // This looks at all bytes, which is faster than to stop at the first that is wrong.
        let is_printable = text.iter().fold(true, |good, c| good & (b' '..=b'~').contains(c));
        if !is_printable {
            return Ok(None);
        }
        out[..text.len()].copy_from_slice(text);
    }
    padded.into_python(py, Library::NumPy).map(Some)
}
