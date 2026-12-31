//! New files, and changes to files, from what Python has.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::io::ErrorKind;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Duration;

use bolide_base::changing::{self, Changing};
use bolide_base::lock::{Lock, process};
use bolide_base::publish::Draft;
use bolide_base::python::{View, os_error};
use bolide_base::steady::steady;
use bolide_base::{DType, Error, Numbers, files, intern, pool};
use pyo3::exceptions::{PyFileNotFoundError, PyOSError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyComplex, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use pyo3::wrap_pyfunction;
use torchfits_compat::compressed::Dithering;
use torchfits_compat::file::File;
use torchfits_tiles::encode::Codec;

use super::progress::Progress;
use super::{away, detached, from_file, from_files, raised};
use crate::checksums::{self, Answer};
use crate::cut::END_IS_MISSING;
use crate::writing::boxes;
use crate::writing::cards::{self, Entry, Header, Value};
use crate::writing::columns::{Lists, Payload, Row};
use crate::writing::edit::NoFile;
use crate::writing::images::Stream;
use crate::writing::images::{self, Compression};
use crate::writing::packed;
use crate::writing::rows::{self, Batch, MOST_SHORT, Stored, Way};
use crate::writing::splice::{self, Piece};
use crate::writing::sums::What;
use crate::writing::tables::{self, Format, New, Null, Schema};
use crate::writing::texts::Texts;
use crate::writing::{At, Edit};
use crate::{Fits, about, compare};
use crate::{Which, names, writing};

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(write_file, module)?)?;
    module.add_function(wrap_pyfunction!(write_table, module)?)?;
    module.add_function(wrap_pyfunction!(write_box, module)?)?;
    module.add_function(wrap_pyfunction!(read_places, module)?)?;
    module.add_function(wrap_pyfunction!(assemble_file, module)?)?;
    module.add_function(wrap_pyfunction!(format_cards, module)?)?;
    module.add_function(wrap_pyfunction!(pack_gzip, module)?)?;
    module.add_function(wrap_pyfunction!(pack_table, module)?)?;
    module.add_function(wrap_pyfunction!(unpack_table, module)?)?;
    module.add_function(wrap_pyfunction!(append_rows, module)?)?;
    module.add_function(wrap_pyfunction!(append_plain, module)?)?;
    module.add_function(wrap_pyfunction!(insert_rows, module)?)?;
    module.add_function(wrap_pyfunction!(update_rows, module)?)?;
    module.add_function(wrap_pyfunction!(delete_rows, module)?)?;
    module.add_function(wrap_pyfunction!(rename_columns, module)?)?;
    module.add_function(wrap_pyfunction!(drop_columns, module)?)?;
    module.add_function(wrap_pyfunction!(write_cards, module)?)?;
    module.add_function(wrap_pyfunction!(delete_key, module)?)?;
    module.add_function(wrap_pyfunction!(write_checksums, module)?)?;
    module.add_function(wrap_pyfunction!(write_datasum, module)?)?;
    module.add_function(wrap_pyfunction!(changed_columns, module)?)?;
    module.add_function(wrap_pyfunction!(verify_checksums, module)?)?;
    module.add_function(wrap_pyfunction!(hold_file, module)?)?;
    module.add_class::<HeldFile>()?;
    module.add_class::<ImageStream>()?;
    module.add_class::<TableStream>()
}

// ---- one after the other ----

/// Nobody else changes a file before this is released.
#[pyclass(frozen)]
struct HeldFile(Lock<Option<Changing>>);

#[pymethods]
impl HeldFile {
    fn release(&self, py: Python<'_>) {
        let held = self.0.lock().take();
        py.detach(|| drop(held));
    }
}

/// Keep all others who use this library from [changing a file](changing::open), for somebody who makes a new one that
/// takes its place. So nobody may change this one here before `release()`. The result is None if this program cannot
/// change the file, and the change itself says why.
#[pyfunction]
fn hold_file(py: Python<'_>, path: PathBuf, patience: f64) -> PyResult<Option<HeldFile>> {
    let patience = Duration::try_from_secs_f64(patience).map_err(|error| PyValueError::new_err(error.to_string()))?;
    match py.detach(|| changing::hold(&path, patience)) {
        Ok(held) => Ok(Some(HeldFile(Lock::new(Some(held))))),
        Err(error) if error.kind() == ErrorKind::ResourceBusy => {
            let path = path.display();
            Err(PyRuntimeError::new_err(format!(
                "Could not change FITS file {path}: {error}"
            )))
        }
        Err(_) => Ok(None),
    }
}

// ---- keywords ----

/// A value of a keyword. Numbers of other libraries are none, because nobody knows how many of their digits count.
fn value(key: &str, object: &Bound<'_, PyAny>) -> PyResult<Value<'static>> {
    if object.is_none() {
        Ok(Value::Nothing)
    } else if let Ok(object) = object.cast::<PyBool>() {
        Ok(Value::Logical(object.is_true()))
    } else if let Ok(object) = object.cast::<PyString>() {
        // A lone surrogate has no bytes, and is no ASCII either.
        Ok(Value::Text(object.to_string_lossy().into_owned().into()))
    } else if object.is_instance_of::<PyInt>() {
        match object.extract() {
            Ok(number) => Ok(Value::Integer(number)),
            Err(_) => Ok(Value::Large(object.str()?.to_string_lossy().into_owned().into())),
        }
    } else if object.is_instance_of::<PyFloat>() {
        Ok(Value::Real(object.extract()?))
    } else if let Ok(object) = object.cast::<PyComplex>() {
        Ok(Value::Complex(object.real(), object.imag()))
    } else {
        Err(PyRuntimeError::new_err(format!(
            "Unsupported FITS header value type for key '{key}': expected str, bool, int, float, complex, or None"
        )))
    }
}

/// Keywords from a mapping.
fn keys(mapping: Option<&Bound<'_, PyDict>>) -> PyResult<Vec<Entry>> {
    let Some(mapping) = mapping else { return Ok(Vec::new()) };
    let entry = |(key, object): (Bound<'_, PyAny>, Bound<'_, PyAny>)| {
        let key: &str = key.extract()?;
        Entry::new(key, value(key, &object)?, "").map_err(raised)
    };
    mapping.iter().map(entry).collect()
}

/// Keywords from a list of cards: objects with a key, a value and maybe a comment, or tuples.
fn cards(list: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<Entry>> {
    let Some(list) = list else { return Ok(Vec::new()) };
    let mut entries = Vec::new();
    for card in list.try_iter()? {
        let card = card?;
        let py = card.py();
        let (key, object, comment) = if let Ok(parts) = card.cast::<PyTuple>() {
            if parts.len() < 2 {
                let text = "header card tuples must be (key, value[, comment])";
                return Err(PyRuntimeError::new_err(text));
            }
            (parts.get_item(0)?, parts.get_item(1)?, parts.get_item(2).ok())
        } else {
            let comment = card.getattr_opt(intern!(py, "comment"))?;
            (
                card.getattr(intern!(py, "key"))?,
                card.getattr(intern!(py, "value"))?,
                comment,
            )
        };
        let key: &str = key.extract()?;
        let comment: &str = comment.as_ref().map_or(Ok(""), |text| text.extract())?;
        let bare = key.trim();
        let is_text = ["", "HISTORY", "COMMENT"]
            .iter()
            .any(|name| bare.eq_ignore_ascii_case(name));
        if is_text && !object.is_none() && !object.is_instance_of::<PyString>() {
            let (key, kind) = (bare.to_ascii_uppercase(), object.get_type().name()?);
            return Err(PyRuntimeError::new_err(format!("{key} text must be a str, got {kind}")));
        }
        entries.push(Entry::new(key, value(key, &object)?, comment).map_err(raised)?);
    }
    Ok(entries)
}

// ---- columns ----

/// The values of a column, which stay where Python has them if they can.
enum Column {
    Numbers(View),
    /// Truth values, and which of them are missing.
    Logicals(View, View),
    /// Texts of so many bytes.
    Fixed(View),
    Texts(Texts<'static>),
    Arrays(Vec<View>),
    /// The arrays of all rows in one, and where each of them begins and the last one ends.
    Joined(View, Vec<usize>),
    /// Nothing but None, for so many rows or for all of them.
    Missing(Option<usize>),
}

impl Column {
    /// `format` is what the caller says that the column is.
    fn new(name: &str, object: &Bound<'_, PyAny>, format: Option<Format>) -> PyResult<Column> {
        let py = object.py();
        if object.is_none() {
            return Ok(Column::Missing(None));
        }
        let has_letters = format.is_some_and(|format| format.letter == b'A');
        let is_array = format.is_some_and(|format| format.is_array);
        let is_text = has_letters && !is_array;
        if let Some(joined) = object.getattr_opt(intern!(py, "_fits_ragged"))? {
            let (values, starts) = joined.extract()?;
            return Column::joined(name, &values, &starts);
        }
        let mut object = object.clone();
        if let Some(bytes) = object.getattr_opt(intern!(py, "_fits_fixed_bytes"))? {
            if format.is_none() || is_text {
                return Column::fixed(name, &bytes);
            }
            object = object.call_method0(intern!(py, "tolist"))?;
        }
        let is_list = object.is_instance_of::<PyList>() || object.is_instance_of::<PyTuple>();
        let first = if is_list { first_of(&object)? } else { None };
        let is_str =
            |object: &Bound<'_, PyAny>| object.is_instance_of::<PyString>() || object.is_instance_of::<PyBytes>();
        // An array of letters can be a text as well.
        let is_each_str = first.as_ref().is_some_and(is_str);
        if (is_array && !(has_letters && is_each_str)) || (!is_text && first.is_some() && !is_each_str) {
            return Column::arrays(name, &object);
        } else if is_list && (is_text || first.is_some()) {
            return Column::texts(name, &object);
        } else if is_str(&object) {
            return Column::texts(name, PyTuple::new(py, [object])?.as_any());
        } else if is_list {
            return Ok(match object.len()? {
                0 => Column::Arrays(Vec::new()),
                rows => Column::Missing(Some(rows)),
            });
        }
        let numbers = View::of(&object).map_err(|error| wrong_column(py, name, &error))?;
        if is_text {
            // Texts without any character can be an array of anything.
            if numbers.count() > 0 {
                let text = format!("column '{name}' has a character TFORM ('A') but non-string values");
                return Err(PyValueError::new_err(text));
            }
            return Ok(Column::Texts(Texts::empty(numbers.shape()[0])));
        }
        Ok(Column::Numbers(numbers))
    }

    /// Texts of a fixed size, as the rows of an array of bytes.
    fn fixed(name: &str, bytes: &Bound<'_, PyAny>) -> PyResult<Column> {
        let view = View::of(bytes)?;
        if view.dtype() != DType::UInt8 || view.shape().len() != 2 || !view.is_contiguous() {
            let text = "fixed-width strings must be a C-contiguous (rows, width) uint8 CPU array";
            return Err(PyRuntimeError::new_err(format!("column '{name}': {text}")));
        }
        Ok(Column::Fixed(view))
    }

    fn joined(name: &str, values: &Bound<'_, PyAny>, starts: &Bound<'_, PyAny>) -> PyResult<Column> {
        let (values, starts) = (View::of(values)?, View::of(starts)?);
        let wrong = |why| Err(PyValueError::new_err(format!("column '{name}': {why}")));
        if values.shape().len() != 1 || !values.is_contiguous() || values.is_swapped() {
            return wrong("the arrays of all rows have to be one array without gaps");
        }
        if starts.dtype() != DType::Int64 || starts.shape().len() != 1 || starts.is_swapped() {
            return wrong("the places where arrays begin have to be int64");
        }
        let mut bytes = vec![0; starts.count() * 8];
        starts.copy_to(&mut bytes);
        let starts = bytes.as_chunks().0.iter().map(|&start| i64::from_ne_bytes(start));
        let starts: Vec<_> = starts
            .map(|start| usize::try_from(start).unwrap_or(usize::MAX))
            .collect();
        if !starts.is_sorted() || starts.last().is_none_or(|&end| end > values.count()) {
            return wrong("the places where arrays begin do not fit the arrays");
        }
        Ok(Column::Joined(values, starts))
    }

    fn arrays(name: &str, list: &Bound<'_, PyAny>) -> PyResult<Column> {
        let mut arrays = Vec::with_capacity(list.len()?);
        for row in list.try_iter()? {
            let row = row?;
            if row.is_none() {
                let text = "VLA column has a None row but no dtype context: pass an empty typed array instead";
                return Err(PyRuntimeError::new_err(format!("column '{name}': {text}")));
            }
            let view = View::of(&row).map_err(|error| wrong_column(list.py(), name, &error))?;
            if view.shape().len() > 1 {
                return Err(PyRuntimeError::new_err(format!(
                    "column '{name}': VLA column rows must be 1D"
                )));
            }
            arrays.push(view);
        }
        Ok(Column::Arrays(arrays))
    }

    fn texts(name: &str, list: &Bound<'_, PyAny>) -> PyResult<Column> {
        let (mut bytes, mut ends) = (Vec::new(), Vec::with_capacity(list.len()?));
        for text in list.try_iter()? {
            let text = text?;
            if let Ok(text) = text.cast::<PyString>() {
                bytes.extend_from_slice(text.to_string_lossy().as_bytes());
            } else if let Ok(text) = text.cast::<PyBytes>() {
                bytes.extend_from_slice(text.as_bytes());
            } else if !text.is_none() {
                let kind = text.get_type().name()?;
                return Err(PyTypeError::new_err(format!(
                    "column '{name}' holds texts, and not {kind}"
                )));
            }
            ends.push(bytes.len());
        }
        Ok(Column::Texts(Texts::List { bytes, ends }))
    }

    /// How many rows it has, unless it stands for missing values.
    fn rows(&self) -> Option<usize> {
        match self {
            Column::Numbers(view) | Column::Logicals(view, _) | Column::Fixed(view) => {
                Some(view.shape().first().copied().unwrap_or(1))
            }
            Column::Texts(texts) => Some(texts.count()),
            Column::Arrays(rows) => Some(rows.len()),
            Column::Joined(_, starts) => Some(starts.len() - 1),
            &Column::Missing(rows) => rows,
        }
    }

    /// Say which of the truth values are missing.
    fn with_nulls(self, name: &str, mask: &Bound<'_, PyAny>) -> PyResult<Column> {
        let wrong = |why: String| Err(PyValueError::new_err(format!("column '{name}': {why}")));
        let Column::Numbers(values) = self else {
            return wrong("only truth values have nulls apart from them".into());
        };
        let mask = View::of(mask)?;
        for view in [&values, &mask] {
            if view.dtype() != DType::Bool {
                return wrong(format!(
                    "logical values and their nulls are bool, not {}",
                    view.dtype().name()
                ));
            }
        }
        if values.count() != mask.count() {
            return wrong(format!("{} null flags for {} values", mask.count(), values.count()));
        }
        // Whether each row has one value or an axis with one value makes no difference.
        let rows = |view: &View| view.shape().first().copied().unwrap_or(1);
        if rows(&values) != rows(&mask) {
            let (values, mask) = (rows(&values), rows(&mask));
            return wrong(format!("the null flags have {mask} rows, and the values {values}"));
        }
        Ok(Column::Logicals(values, mask))
    }

    /// The values for whoever writes them. It takes texts away, and shows everything else.
    fn payload(&mut self) -> bolide_base::Result<Payload<'_>> {
        Ok(match self {
            Column::Numbers(view) => Payload::Numbers(view),
            Column::Logicals(view, nulls) => Payload::Logicals(view, nulls),
            Column::Fixed(view) => match *view.shape() {
                // Texts without any character are there all the same.
                [rows, 0] => Payload::Texts(Texts::empty(rows)),
                ref shape => Payload::Texts(Texts::Fixed {
                    bytes: view.bytes()?.into(),
                    size: shape[1],
                }),
            },
            Column::Texts(texts) => Payload::Texts(std::mem::replace(texts, Texts::empty(0))),
            Column::Arrays(rows) => Payload::Arrays(Lists::Each(rows.iter().map(row).collect())),
            Column::Joined(values, starts) => Payload::Arrays(Lists::Joined(row(values), starts)),
            &mut Column::Missing(rows) => Payload::Missing(rows),
        })
    }
}

fn row(view: &View) -> Row<'_> {
    let dtype = view.dtype();
    let bytes = match view.bytes() {
        Ok(bytes) if !view.is_swapped() => Cow::Borrowed(bytes),
        _ => {
            let mut bytes = vec![0; view.count() * dtype.size()];
            view.copy_to(&mut bytes);
            if view.is_swapped() {
                bytes.chunks_exact_mut(dtype.unit()).for_each(<[u8]>::reverse);
            }
            Cow::Owned(bytes)
        }
    };
    Row { dtype, bytes }
}

/// The first element that is not None.
fn first_of<'py>(list: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    for object in list.try_iter()? {
        let object = object?;
        if !object.is_none() {
            return Ok(Some(object));
        }
    }
    Ok(None)
}

fn wrong_column(py: Python<'_>, name: &str, error: &PyErr) -> PyErr {
    let text = format!("column '{name}': {}", error.value(py));
    if error.is_instance_of::<PyTypeError>(py) {
        PyTypeError::new_err(text)
    } else {
        PyRuntimeError::new_err(text)
    }
}

/// Columns from a mapping. Truth values have those that are missing in another one.
fn columns(
    mapping: &Bound<'_, PyDict>,
    nulls: Option<&Bound<'_, PyDict>>,
    format: impl Fn(&str) -> Option<Format>,
) -> PyResult<Vec<(String, Column)>> {
    for name in nulls.iter().flat_map(|nulls| nulls.keys()) {
        if !mapping.contains(&name)? {
            let text = format!("logical_nulls names column '{name}', which the table does not have");
            return Err(PyValueError::new_err(text));
        }
    }
    let column = |(name, object): (Bound<'_, PyAny>, Bound<'_, PyAny>)| {
        let nulls = nulls.map(|nulls| nulls.get_item(&name)).transpose()?.flatten();
        let name: String = name.extract()?;
        let mut column = Column::new(&name, &object, format(&name))?;
        if let Some(nulls) = nulls {
            column = column.with_nulls(&name, &nulls)?;
        }
        Ok((name, column))
    };
    mapping.iter().map(column).collect()
}

// ---- schemas ----

fn schema(column: &str, object: &Bound<'_, PyAny>, is_ascii: bool) -> PyResult<Schema> {
    let Ok(object) = object.cast::<PyDict>() else {
        return Ok(Schema::default());
    };
    // Every name has the one of its keyword as well.
    let get = |name: &str| match object.get_item(name)? {
        Some(value) => Ok(Some(value)),
        None => object.get_item(format!("t{name}")),
    };
    let text = |name: &str| get(name)?.map(|text| text.extract::<String>()).transpose();
    let real = |name: &str| object.get_item(name)?.map(|value| real(&value)).transpose();
    let format = object.get_item("format")?.or(object.get_item("tform")?);
    let null = match get("null")? {
        Some(null) if is_ascii && null.is_instance_of::<PyString>() => Some(Null::Text(null.extract()?)),
        Some(null) => Some(Null::Number(whole(column, &null)?)),
        None => None,
    };
    Ok(Schema {
        format: format.map(|format| format.extract()).transpose()?,
        unit: text("unit")?.unwrap_or_default(),
        null,
        scale: real("bscale")?,
        zero: real("bzero")?,
        dim: text("dim")?.unwrap_or_default(),
    })
}

/// A whole number, which may be a text from a header.
fn whole(column: &str, object: &Bound<'_, PyAny>) -> PyResult<i64> {
    if object.is_instance_of::<PyInt>() {
        return object.extract();
    }
    let number = if object.is_instance_of::<PyFloat>() {
        let number: f64 = object.extract()?;
        (number == number.trunc() && (-2f64.powi(63)..2f64.powi(63)).contains(&number)).then_some(number as i64)
    } else {
        object
            .extract::<String>()
            .ok()
            .and_then(|text| text.trim().parse().ok())
    };
    number.ok_or_else(|| PyValueError::new_err(format!("column '{column}': a null is a whole number, not {object:?}")))
}

fn real(object: &Bound<'_, PyAny>) -> PyResult<f64> {
    match object.extract::<String>() {
        Ok(text) => text
            .trim()
            .parse()
            .map_err(|_| PyValueError::new_err(format!("'{text}' is no number"))),
        Err(_) => object.extract(),
    }
}

// ---- files ----

/// Everything that a table needs, taken from Python.
struct Table {
    columns: Vec<(String, Column)>,
    schemas: Vec<Schema>,
}

impl Table {
    fn new(
        mapping: &Bound<'_, PyDict>,
        nulls: Option<&Bound<'_, PyDict>>,
        schemas: Option<&Bound<'_, PyDict>>,
        is_ascii: bool,
    ) -> PyResult<Table> {
        let mut found = HashMap::new();
        for (name, object) in schemas.iter().flat_map(|schemas| schemas.iter()) {
            let name: String = name.extract()?;
            if !mapping.contains(&name)? {
                return Err(PyRuntimeError::new_err(format!("Schema column missing data: {name}")));
            }
            let place = found.len();
            let schema = schema(&name, &object, is_ascii)?;
            let format = schema.format.as_deref().map(Format::new).transpose().map_err(raised)?;
            found.insert(name, (place, schema, format));
        }
        if schemas.is_some() && found.len() != mapping.len() {
            return Err(PyRuntimeError::new_err("Schema/data column count mismatch"));
        }
        let mut columns = columns(mapping, nulls, |name| found.get(name)?.2)?;
        // The schema says in which order they come.
        columns.sort_by_key(|(name, _)| found.get(name).map(|(place, ..)| *place));
        let schema = |(name, _): &(String, Column)| found.remove(name).map_or_else(Schema::default, |found| found.1);
        let schemas = columns.iter().map(schema).collect();
        Ok(Table { columns, schemas })
    }

    fn write(mut self, file: &mut File, header: Header<'_>, is_ascii: bool, checksum: bool) -> bolide_base::Result<()> {
        let mut columns = Vec::new();
        for ((name, column), schema) in self.columns.iter_mut().zip(self.schemas) {
            columns.push(New {
                name: name.clone(),
                payload: column.payload()?,
                schema,
            });
        }
        tables::add(file, columns, header, is_ascii, checksum, pool::available())
    }
}

/// An HDU for `write_file`: an object with some attributes, or a mapping that has them.
struct Hdu<'py>(Bound<'py, PyAny>);

impl<'py> Hdu<'py> {
    /// What nobody would read is an error. Names that begin with `_` are notes of the caller.
    fn new(object: Bound<'py, PyAny>) -> PyResult<Self> {
        if let Ok(mapping) = object.cast::<PyDict>() {
            for name in mapping.keys() {
                let name = name.str()?;
                let name = name.to_string_lossy();
                if !name.starts_with('_') && name != "data" && name != "header" {
                    let text = format!("an HDU has `data` and `header`, and no '{name}'");
                    return Err(PyValueError::new_err(text));
                }
            }
            return Ok(Hdu(object));
        }
        for name in ["to_tensor", "data", "header", "_raw_data"] {
            if object.hasattr(name)? {
                return Ok(Hdu(object));
            }
        }
        let text = "an HDU is a dict with `data` and `header`, or an object with these attributes, and not";
        Err(PyTypeError::new_err(format!("{text} {}", object.get_type().name()?)))
    }

    fn get(&self, name: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
        let value = match self.0.cast::<PyDict>() {
            Ok(mapping) => mapping.get_item(name)?,
            Err(_) => self.0.getattr_opt(name)?,
        };
        Ok(value.filter(|value| !value.is_none()))
    }

    fn mapping(&self, name: &str) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(value) = self.get(name)? else { return Ok(None) };
        let kind = value.get_type();
        match value.cast_into() {
            Ok(mapping) => Ok(Some(mapping)),
            Err(_) => Err(PyTypeError::new_err(format!(
                "the `{name}` of an HDU is a dict, and not {}",
                kind.name()?
            ))),
        }
    }

    fn pixels(&self) -> PyResult<Option<View>> {
        let pixels = match self.0.getattr_opt(intern!(self.0.py(), "to_tensor"))? {
            Some(make) => Some(make.call0()?),
            None => self.get("data")?,
        };
        pixels.map(|pixels| View::of(&pixels)).transpose()
    }
}

/// How an image is compressed, from the options that the caller has for it.
fn compression(codec: Codec, options: Option<&Bound<'_, PyDict>>) -> PyResult<Compression> {
    let get = |name: &str| {
        options
            .map(|options| options.get_item(name))
            .transpose()
            .map(Option::flatten)
    };
    // The axes of a header are the other way round.
    let tile = get("tile_dims")?
        .map(|sides| sides.extract::<Vec<usize>>())
        .transpose()?;
    let method = get("quantize_method")?.map_or(Ok(0), |method| method.extract::<i32>())?;
    Ok(Compression {
        codec,
        tile: tile.map(|sides| sides.into_iter().rev().collect()),
        level: get("quantize_level")?.map(|level| level.extract()).transpose()?,
        dithering: match method {
            -1 => Dithering::No,
            0 | 1 => Dithering::Subtractive,
            2 => Dithering::SubtractiveButZero,
            _ => return Err(PyValueError::new_err(format!("{method} is no way to dither"))),
        },
        seed: match get("dither_seed")?.map_or(Ok(0), |seed| seed.extract())? {
            seed @ 0..=10_000 => seed,
            seed => {
                return Err(PyValueError::new_err(format!(
                    "dither_seed is a number from 0 to 10000, not {seed}"
                )));
            }
        },
    })
}

/// Do something with a [new file](Edit::create), of which there may be none.
fn into_new<T: Send>(
    py: Python<'_>,
    file: &mut Edit,
    path: &str,
    work: impl FnOnce(&mut Edit) -> bolide_base::Result<T> + Send,
) -> PyResult<T> {
    let done = away(py, || work(&mut *file));
    done.map_err(|error| file.no_file().map_or(error, |why| no_file(path, why)))
}

fn no_file(path: &str, why: NoFile) -> PyErr {
    match why {
        NoFile::System(error) => os_error(path.as_ref(), error),
        NoFile::Other(error) => raised(error),
    }
}

fn finish(py: Python<'_>, mut file: Edit, path: &str, lasts: bool, what: &str) -> PyResult<()> {
    into_new(py, &mut file, path, |file| file.complete(what))?;
    py.detach(|| file.publish(what, lasts))
        .map_err(|why| no_file(path, why))
}

/// Create a file with these HDUs. `replace` says whether it may replace another file, which stays as it is until the
/// new one is complete. Without it, nothing may be there. If the file `lasts`, it survives a power failure. With
/// `at_end`, the HDUs come behind those of a file that exists, whose bytes stay as they are, and which has to end where
/// its last HDU does. After an error, nothing is left of what is new.
///
/// Each has the pixels of an image in `data`, or what its method `to_tensor()` returns, or the columns of a table in
/// `_raw_data`, with `_schema` and `_logical_nulls`. `header` has its keywords, and `_cards` more of them with their
/// comments. A table with `_unnamed` and without `EXTNAME` gets no name. With an algorithm, images are compressed as
/// `_compression` says, and an empty HDU comes before all others.
#[pyfunction]
#[expect(clippy::too_many_arguments, reason = "all but two have names in Python")]
#[pyo3(signature = (path, hdus, *, checksum=false, algorithm=None, replace=None, lasts=false, at_end=false))]
fn write_file(
    py: Python<'_>,
    path: &str,
    hdus: &Bound<'_, PyAny>,
    checksum: bool,
    algorithm: Option<&str>,
    replace: Option<bool>,
    lasts: bool,
    at_end: bool,
) -> PyResult<()> {
    let codec = algorithm.map(images::codec).transpose().map_err(raised)?;
    let mut headers = Vec::new();
    for hdu in hdus.try_iter()? {
        let hdu = Hdu::new(hdu?)?;
        // Whatever is wrong with a header should be known before there is a file.
        let keys = keys(hdu.mapping("header")?.as_ref())?;
        let cards = cards(hdu.get("_cards")?.as_ref())?;
        headers.push((hdu, keys, cards));
    }
    let mut file = if at_end {
        away(py, || Edit::behind(path))?
    } else {
        Edit::create(path, replace).map_err(raised)?
    };
    if codec.is_some() && !at_end {
        away(py, || images::add(&mut file, None, Header::default(), checksum, 1))?;
    } else if headers.is_empty() {
        return Err(PyValueError::new_err("there is no HDU to write"));
    }
    for (hdu, keys, cards) in headers {
        let header = Header {
            keys: &keys,
            cards: &cards,
            was_compressed: codec.is_some(),
            is_unnamed: hdu.get("_unnamed")?.is_some_and(|it| it.is_truthy().unwrap_or(false)),
        };
        let threads = pool::available();
        if let Some(columns) = hdu.mapping("_raw_data")? {
            let nulls = hdu.mapping("_logical_nulls")?;
            let table = Table::new(&columns, nulls.as_ref(), hdu.mapping("_schema")?.as_ref(), false)?;
            let header = Header {
                was_compressed: false,
                ..header
            };
            into_new(py, &mut file, path, |file| table.write(file, header, false, checksum))?;
            continue;
        }
        let pixels = hdu.pixels()?;
        let options = hdu.mapping("_compression")?;
        let how = codec
            .flatten()
            .map(|codec| compression(codec, options.as_ref()))
            .transpose()?;
        let progress = Progress::of_thread();
        into_new(py, &mut file, path, |file| match (&pixels, &how) {
            (Some(pixels), Some(how)) => {
                images::add_compressed(file, pixels, how, header, threads, &mut |more, done| {
                    progress.add(more as u64, done as u64)
                })?;
                if checksum {
                    writing::sum_up(file, threads)
                } else {
                    Ok(())
                }
            }
            _ => {
                let pixels = pixels.as_ref().map(|pixels| pixels as &dyn Numbers);
                images::add(file, pixels, header, checksum, threads)
            }
        })?;
    }
    finish(py, file, path, lasts, "a new FITS file")
}

/// Put pixels into the box of an image that begins at `start`, in the place of the old ones. The numbers are those that
/// a reader finds, whatever BSCALE and BZERO make of them. The result is the number of the HDU if only all of its data
/// can tell the new checksums, which is left to the caller, and `None` otherwise. If the program is stopped meanwhile,
/// some of these pixels have their old values, and the checksums are wrong.
#[pyfunction]
fn write_box(
    py: Python<'_>,
    path: &str,
    hdu: Which,
    start: Vec<i64>,
    pixels: &Bound<'_, PyAny>,
) -> PyResult<Option<usize>> {
    let pixels = View::of(pixels)?;
    if matches!(pixels.dtype(), DType::Complex64 | DType::Complex128) {
        let text = format!("cannot write {} values into a FITS image", pixels.dtype().name());
        return Err(PyTypeError::new_err(text));
    }
    let done = py.detach(|| {
        let done = boxes::write(path, &hdu, &start, &pixels, pool::available());
        files::changed(path);
        done
    });
    done.map_err(about_file)
}

/// What Python itself would raise when something is wrong with a file.
fn about_file(error: Error) -> PyErr {
    match error {
        Error::Missing(text) => PyFileNotFoundError::new_err(text),
        error @ Error::Forbidden(_) => raised(error),
        Error::File(text) => PyOSError::new_err(text),
        error => raised(error),
    }
}

/// Create a file with one table. `replace` and `lasts` are those of `write_file`. `schema` has a mapping for each
/// column, with its `format`, `unit`, `null`, `bscale`, `bzero` and `dim`. The name of a column has 1 to 68 characters
/// of printable ASCII, and two of them differ in more than the case of their letters.
///
/// The values are the numbers that the file stores, whatever `bscale` and `bzero` say. Only under the letters S, U, V
/// and W, which CFITSIO has for types that FITS lacks, they are those that a reader finds. Without any of that, each
/// type comes back as it is. `append_rows` says what happens to values that the format cannot hold.
///
/// A table without `EXTNAME` in its header gets the name "Table", as from CFITSIO, unless it is `unnamed`.
#[pyfunction]
#[pyo3(signature = (path, columns, header=None, *, schema=None, ascii=false, cards=None, checksum=false,
                    logical_nulls=None, replace=None, lasts=false, unnamed=false))]
#[expect(clippy::too_many_arguments, reason = "all but two have names in Python")]
fn write_table(
    py: Python<'_>,
    path: &str,
    columns: &Bound<'_, PyDict>,
    header: Option<&Bound<'_, PyDict>>,
    schema: Option<&Bound<'_, PyDict>>,
    ascii: bool,
    cards: Option<&Bound<'_, PyAny>>,
    checksum: bool,
    logical_nulls: Option<&Bound<'_, PyDict>>,
    replace: Option<bool>,
    lasts: bool,
    unnamed: bool,
) -> PyResult<()> {
    let (keys, cards) = (keys(header)?, self::cards(cards)?);
    let table = Table::new(columns, logical_nulls, schema, ascii)?;
    let mut file = Edit::create(path, replace).map_err(raised)?;
    into_new(py, &mut file, path, |file| {
        images::add(file, None, Header::default(), checksum, 1)?;
        let header = Header {
            keys: &keys,
            cards: &cards,
            was_compressed: false,
            is_unnamed: unnamed,
        };
        table.write(file, header, ascii, checksum)
    })?;
    finish(py, file, path, lasts, "a new FITS table")
}

/// Where an HDU begins, where its data begin, where the next HDU does, and the header.
type PyPlace<'py> = (u64, u64, u64, Bound<'py, PyBytes>);

/// Where each HDU of a file begins, where its data begin, where the next HDU does, and its header as the file has it.
/// If the file is packed as a whole, all of that is about the file inside. Somebody who writes it anew says `to_change`,
/// and gets an error if its end is missing, which nobody would see any more after that.
#[pyfunction]
#[pyo3(signature = (path, *, to_change=false))]
fn read_places<'py>(py: Python<'py>, path: &str, to_change: bool) -> PyResult<Vec<PyPlace<'py>>> {
    let places = || match Fits::open_path(path) {
        Ok(fits) => {
            let places = fits.make(splice::places)?;
            if to_change {
                names::refuse_programs(path)?;
                if fits.is_cut() {
                    return Err(Error::File(format!("{path}: {END_IS_MISSING}")));
                }
            }
            Ok(places)
        }
        // Whoever meant a part of a file hears that nothing but a reader takes one.
        Err(missing @ Error::Missing(_)) => Err(match Fits::open(path) {
            Err(error @ Error::Argument(_)) => error,
            _ => missing,
        }),
        Err(error) => Err(error),
    };
    let places = detached(py, || steady(places))?.map_err(|error| match error {
        Error::Missing(_) | Error::Forbidden(_) => about_file(error),
        error => raised(error),
    })?;
    let place = |place: splice::Place| {
        (
            place.start,
            place.data.start,
            place.data.end,
            PyBytes::new(py, &place.header),
        )
    };
    Ok(places.into_iter().map(place).collect())
}

/// Create a file, where none is, of pieces. With `at_end`, put them behind what a file has already. After an error,
/// nothing is left of what is new.
///
/// A piece is bytes, or `(path, start, end)` for a range of a FITS file, which goes to the end of it with None, or
/// `(count, tables, cells)` for the rows of a table. Those take their cells, `(table, start, size)` each, from the same
/// rows of others, which are `(path, first byte, bytes of a row)`.
#[pyfunction]
#[pyo3(signature = (path, pieces, *, at_end=false))]
fn assemble_file(py: Python<'_>, path: &str, pieces: &Bound<'_, PyAny>, at_end: bool) -> PyResult<()> {
    let piece = |piece: PyResult<Bound<'_, PyAny>>| {
        let piece = piece?;
        if let Ok(bytes) = piece.cast::<PyBytes>() {
            return Ok(Piece::Bytes(bytes.as_bytes().to_vec()));
        }
        if let Ok((path, from, to)) = piece.extract() {
            return Ok(Piece::Part { path, from, to });
        }
        let (count, tables, cells): (usize, Vec<_>, Vec<_>) = piece.extract()?;
        let table = |(path, from, size)| splice::Rows { path, from, size };
        let cell = |(table, start, size)| splice::Cells { table, start, size };
        let (tables, cells) = (
            tables.into_iter().map(table).collect(),
            cells.into_iter().map(cell).collect(),
        );
        PyResult::Ok(Piece::Rows { count, tables, cells })
    };
    let pieces: Vec<Piece> = pieces.try_iter()?.map(piece).collect::<PyResult<_>>()?;
    away(py, || splice::assemble(path, &pieces, at_end))
}

/// The bytes of each card as a writer writes them: of more than one if a text is too long for it. A header with such a
/// text says so with the card `LONGSTRN`, which is up to the caller.
#[pyfunction]
fn format_cards<'py>(py: Python<'py>, cards: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyBytes>>> {
    let made = cards::format(&self::cards(Some(cards))?).map_err(raised)?;
    Ok(made.iter().map(|card| PyBytes::new(py, card)).collect())
}

/// The number of tiles, the rows of each, the bytes of the heap, those of the longest block of every column, and the
/// codecs.
type OfPacked = (usize, usize, u64, Vec<usize>, Vec<&'static str>);

/// Pack a whole file with gzip into a new one.
#[pyfunction]
fn pack_gzip(py: Python<'_>, path: PathBuf, target: PathBuf) -> PyResult<()> {
    let pack = |bytes: &[u8]| {
        let (draft, file) = Draft::with_its_name(&target)?;
        torchfits_tiles::packed::pack(bytes, &file)?;
        draft.publish(file, false)
    };
    let done = py.detach(|| match std::fs::read(&path) {
        Ok(bytes) => pack(&bytes).map_err(|error| (&target, error)),
        Err(error) => Err((&path, error)),
    });
    done.map_err(|(path, error)| os_error(path, error))
}

/// Compress a table, and write the data of the new one from the byte `at` of the file `out`, which exists. After an
/// error, that has its old length. Returns what the header has to say.
#[pyfunction]
fn pack_table(
    py: Python<'_>,
    path: &str,
    hdu: usize,
    out: &str,
    at: u64,
    codecs: Vec<String>,
    rows: usize,
) -> PyResult<OfPacked> {
    let made = away(py, || packed::pack(path, hdu, out, at, &codecs, rows))?;
    Ok((made.tiles, made.rows, made.heap, made.longest, made.codecs))
}

/// Write a compressed table as it was before, with its header, from the byte `at` of the file `out`, which exists and
/// ends there. After an error, it still does. Returns where the file ends then.
#[pyfunction]
fn unpack_table(py: Python<'_>, path: &str, hdu: usize, out: &str, at: u64) -> PyResult<u64> {
    away(py, || packed::unpack(path, hdu, out, at))
}

// ---- changes ----
//
// Whatever goes wrong, a file that one of these has changed is as it was before, unless the error says that it is
// damaged. Only a disk that breaks can do that. What a program leaves that is stopped in the middle of a change is
// another question, and each function has its answer. All of them make the change in a copy if it is `atomic`, which
// then takes the place of the file. So the file is whole at any time, for a program that is stopped and for one that
// reads.
//
// Only one of them at a time changes a file, also among all programs that use this. The others wait, as do those who
// fill a box or put HDUs behind a file, and whoever opens the file to read it meanwhile, if it has changed just now.
// After ten seconds that is an error. On a file system without locks, nobody waits, and it is up to the caller that no
// two changes meet.

/// Change a file. What is known about it is wrong from then on.
fn change<T: Send>(
    py: Python<'_>,
    (path, hdu, is_atomic): (&str, usize, bool),
    work: impl FnOnce(At<'_>) -> bolide_base::Result<T> + Send,
) -> PyResult<T> {
    away(py, || {
        files::forget(on_disk(path));
        let done = work(At { path, hdu, is_atomic });
        files::changed(on_disk(path));
        done
    })
}

/// The file that a name leads to, which can end with the name of an HDU.
fn on_disk(name: &str) -> &str {
    names::parse(name).map_or(name, |name| name.path)
}

/// Rows for a table, taken from Python.
struct NewRows {
    columns: Vec<(String, Column)>,
    rows: usize,
}

impl NewRows {
    fn new(mapping: &Bound<'_, PyDict>, nulls: Option<&Bound<'_, PyDict>>) -> PyResult<NewRows> {
        let columns = columns(mapping, nulls, |_| None)?;
        let rows = columns.iter().find_map(|(_, column)| column.rows()).unwrap_or(0);
        Ok(NewRows { columns, rows })
    }

    fn batch(&mut self, stored: Stored) -> bolide_base::Result<Batch<'_>> {
        let columns = self
            .columns
            .iter_mut()
            .map(|(name, column)| Ok((name.clone(), column.payload()?)));
        Ok(Batch {
            columns: columns.collect::<bolide_base::Result<_>>()?,
            rows: self.rows,
            stored,
        })
    }
}

/// How rows get into a table.
fn way(may_widen: bool, most_heap: u64) -> Way {
    Way {
        threads: pool::available(),
        most_heap,
        may_widen,
    }
}

/// Add rows to a table. Columns that are not there get no values, and those with None, or with a list of nothing else,
/// get missing ones: NaN, an empty text or array, or the number that a column of integers has for them, if it has one.
/// `stored` names columns whose values are what the file has, whatever TSCAL and TZERO say.
///
/// A value that its column cannot hold is an error with the number of its row among the new ones, and so is a text with
/// anything but printable ASCII. NaN becomes the number that a column of integers has for missing values, if it has
/// one. As in CFITSIO, such a column cuts what is behind the point of a float, or rounds it if there is a scale or an
/// offset, a column of texts cuts those that are too long, and one of floats with 4 bytes has fewer digits than those
/// with 8.
///
/// Without `may_widen`, it returns False and changes nothing when a table with arrays of different lengths gets so much
/// of them that all rows have to become longer.
///
/// If the table is the last HDU and has no arrays of different lengths, a program that is stopped leaves it as it was.
/// Otherwise the arrays or the HDUs behind it have to move, and the file is damaged if that is not finished. An
/// `atomic` change is safe from that, and takes as long as to copy the file.
#[pyfunction]
#[pyo3(signature = (path, hdu, columns, *, logical_nulls=None, stored=Vec::new(), may_widen=true, most_heap=MOST_SHORT,
                    atomic=false))]
#[expect(clippy::too_many_arguments, reason = "all but three have names in Python")]
fn append_rows(
    py: Python<'_>,
    path: &str,
    hdu: usize,
    columns: &Bound<'_, PyDict>,
    logical_nulls: Option<&Bound<'_, PyDict>>,
    stored: Vec<String>,
    may_widen: bool,
    most_heap: u64,
    atomic: bool,
) -> PyResult<bool> {
    let mut new = NewRows::new(columns, logical_nulls)?;
    change(py, (path, hdu, atomic), |at| {
        rows::append(at, new.batch(Stored::Those(stored))?, way(may_widen, most_heap))
    })
}

/// Add rows of numbers to a table which stores them as they are. Returns False, and changes nothing, if a column is
/// missing or has another type, a scale or an offset, or if the table cannot be changed. `append_rows` is for all of
/// that, and says what happens if the program is stopped, and for whom `atomic` is.
#[pyfunction]
#[pyo3(signature = (path, hdu, columns, *, atomic=false))]
fn append_plain(py: Python<'_>, path: &str, hdu: usize, columns: &Bound<'_, PyDict>, atomic: bool) -> PyResult<bool> {
    let mut new = NewRows::new(columns, None)?;
    change(py, (path, hdu, atomic), |at| {
        rows::append_plain(at, new.batch(Stored::Those(Vec::new()))?, pool::available())
    })
}

/// The same as `append_rows` for rows that come before the one with the number `first`, counted from 0. Those behind it
/// have to move, so if the program is stopped meanwhile and the change is not `atomic`, the file is damaged.
#[pyfunction]
#[pyo3(signature = (path, hdu, first, columns, *, logical_nulls=None, stored=Vec::new(), may_widen=true,
                    most_heap=MOST_SHORT, atomic=false))]
#[expect(clippy::too_many_arguments, reason = "all but four have names in Python")]
fn insert_rows(
    py: Python<'_>,
    path: &str,
    hdu: usize,
    first: usize,
    columns: &Bound<'_, PyDict>,
    logical_nulls: Option<&Bound<'_, PyDict>>,
    stored: Vec<String>,
    may_widen: bool,
    most_heap: u64,
    atomic: bool,
) -> PyResult<bool> {
    let mut new = NewRows::new(columns, logical_nulls)?;
    change(py, (path, hdu, atomic), |at| {
        rows::insert(at, first, new.batch(Stored::Those(stored))?, way(may_widen, most_heap))
    })
}

/// The same for rows that are there already, from the one with the number `first` on. Other columns stay as they are.
///
/// If the program is stopped meanwhile and the change is not `atomic`, some of these cells have their old values and
/// some the new ones. Only if HDUs behind the table have to move for longer arrays, the file can be damaged.
#[pyfunction]
#[pyo3(signature = (path, hdu, first, columns, *, logical_nulls=None, stored=Vec::new(), may_widen=true,
                    most_heap=MOST_SHORT, atomic=false))]
#[expect(clippy::too_many_arguments, reason = "all but four have names in Python")]
fn update_rows(
    py: Python<'_>,
    path: &str,
    hdu: usize,
    first: usize,
    columns: &Bound<'_, PyDict>,
    logical_nulls: Option<&Bound<'_, PyDict>>,
    stored: Vec<String>,
    may_widen: bool,
    most_heap: u64,
    atomic: bool,
) -> PyResult<bool> {
    let mut new = NewRows::new(columns, logical_nulls)?;
    change(py, (path, hdu, atomic), |at| {
        rows::update(at, first, new.batch(Stored::Those(stored))?, way(may_widen, most_heap))
    })
}

/// Delete up to `count` rows from the one with the number `first` on, counted from 0. All that follows has to move, so
/// if the program is stopped meanwhile and the change is not `atomic`, the file is damaged.
#[pyfunction]
#[pyo3(signature = (path, hdu, first, count, *, atomic=false))]
fn delete_rows(py: Python<'_>, path: &str, hdu: usize, first: usize, count: usize, atomic: bool) -> PyResult<()> {
    change(py, (path, hdu, atomic), |at| rows::delete(at, first, count))
}

/// Give columns other names, from a mapping of the old ones to the new ones, for which the same is true as for
/// `write_table`. This is a change of the header, see `write_cards`.
#[pyfunction]
#[pyo3(signature = (path, hdu, names, *, atomic=false))]
fn rename_columns(
    py: Python<'_>,
    path: &str,
    hdu: usize,
    names: BTreeMap<String, String>,
    atomic: bool,
) -> PyResult<()> {
    change(py, (path, hdu, atomic), |at| rows::rename(at, &names))
}

/// Remove columns. All rows have to move, so if the program is stopped meanwhile and the change is not `atomic`, the
/// file is damaged.
#[pyfunction]
#[pyo3(signature = (path, hdu, names, *, atomic=false))]
fn drop_columns(py: Python<'_>, path: &str, hdu: usize, names: Vec<String>, atomic: bool) -> PyResult<()> {
    change(py, (path, hdu, atomic), |at| rows::drop(at, &names))
}

/// Write keywords into the header of an HDU, from cards with a key, a value and a comment. What follows from the data
/// stays as it is. When `is_alone` is true, the file ends with this header, and its data come later. When they are
/// there, another call, which can be without cards, does what depends on them.
///
/// A header with room for all of them is written at once. Otherwise everything behind it has to move, and if the
/// program is stopped meanwhile and the change is not `atomic`, the file is damaged.
#[pyfunction]
#[pyo3(name = "write_cards", signature = (path, hdu, cards, *, is_alone=false, atomic=false))]
fn write_cards(
    py: Python<'_>,
    path: &str,
    hdu: usize,
    cards: &Bound<'_, PyAny>,
    is_alone: bool,
    atomic: bool,
) -> PyResult<()> {
    let cards = self::cards(Some(cards))?;
    change(py, (path, hdu, atomic), |at| {
        change_header(at, is_alone, "writing a header", |header| {
            cards::put_all(header, &cards)
        })
    })
}

/// Change nothing but a header. If its data are there, its checksums stay right.
fn change_header(
    at: At<'_>,
    is_alone: bool,
    what: &str,
    work: impl FnOnce(&mut File) -> bolide_base::Result<()>,
) -> bolide_base::Result<()> {
    let open = if is_alone { Edit::open_alone } else { Edit::open };
    open(at, "to write its header")?.change(what, |file| {
        if !is_alone {
            file.keep_sums(What::Header)?;
        }
        file.change_header(work)
    })
}

/// Take a keyword out of the header of an HDU. `is_alone` and `atomic` are the same as for `write_cards`.
#[pyfunction]
#[pyo3(signature = (path, hdu, key, *, is_alone=false, atomic=false))]
fn delete_key(py: Python<'_>, path: &str, hdu: usize, key: &str, is_alone: bool, atomic: bool) -> PyResult<()> {
    change(py, (path, hdu, atomic), |at| {
        let key = cards::clean_key(key)?;
        if cards::is_structural(&key) {
            return Err(Error::Internal(format!(
                "Refusing to delete structural FITS keyword: {key}"
            )));
        }
        change_header(at, is_alone, "deleting a keyword", |header| cards::remove(header, &key))
    })
}

/// Write DATASUM and CHECKSUM of an HDU, or bring them up to date. After a change of nothing but its header, a DATASUM
/// that is there is believed, and no data are read. When `is_alone` is true, the file ends with this header, and its
/// data come later. Another call has to follow then, and does not have to move them. This is a change of the header,
/// see `write_cards`.
#[pyfunction]
#[pyo3(signature = (path, hdu, *, only_header=false, is_alone=false, atomic=false))]
fn write_checksums(
    py: Python<'_>,
    path: &str,
    hdu: usize,
    only_header: bool,
    is_alone: bool,
    atomic: bool,
) -> PyResult<()> {
    let why = "to write its checksums";
    change(py, (path, hdu, atomic), |at| {
        if is_alone {
            return writing::make_room_for_sums(at, why);
        }
        let what = if only_header { What::Header } else { What::Anything };
        Edit::open(at, why)?.change("writing FITS checksums", |file| file.renew_sums(what))
    })
}

/// What DATASUM and CHECKSUM of an HDU say: 1 if they are right, -1 if not, and 0 if they are not there.
#[pyfunction]
fn verify_checksums(py: Python<'_>, path: &str, hdu: i64) -> PyResult<(i32, i32)> {
    let progress = Progress::of_thread();
    let answers = from_file(py, path, |fits| {
        checksums::verify(fits, hdu, pool::available(), |more, done| progress.add(more, done))
    })?;
    let number = |answer| match answer {
        Answer::Unknown => 0,
        Answer::Right => 1,
        Answer::Wrong => -1,
    };
    Ok((number(answers.0), number(answers.1)))
}

/// The names of the columns whose bytes differ between two HDUs, or None if only the values can tell (see
/// [`compare::changed_columns`]).
#[pyfunction]
fn changed_columns(
    py: Python<'_>,
    path: &str,
    hdu: i64,
    other_path: &str,
    other_hdu: i64,
) -> PyResult<Option<Vec<String>>> {
    from_files(py, || {
        let (one, other) = (Fits::open(path)?, Fits::open(other_path)?);
        one.make(|one| {
            other.make(|other| {
                let (a, b) = (
                    one.hdu(hdu, "changed_columns")?,
                    other.hdu(other_hdu, "changed_columns")?,
                );
                let changed = compare::changed_columns((one, &a), (other, &b), pool::available())?;
                let name = |i: usize| Ok(about::columns(&a, "changed_columns")?.names[i].clone());
                changed
                    .map(|changed| changed.into_iter().map(name).collect::<Result<_, Error>>())
                    .transpose()
            })
        })
    })
}

/// Write a DATASUM that the caller has computed, and bring CHECKSUM up to date if there is one. This is a change of the
/// header, see `write_cards`.
#[pyfunction]
#[pyo3(signature = (path, hdu, sum, *, atomic=false))]
fn write_datasum(py: Python<'_>, path: &str, hdu: usize, sum: &str, atomic: bool) -> PyResult<()> {
    change(py, (path, hdu, atomic), |at| {
        Edit::open(at, "to write its checksums")?
            .change("writing FITS checksums", |file| writing::set_datasum(file, sum))
    })
}

// ---- streams ----

/// A file that is open until somebody closes it. No two threads can write to it at the same time, and a child process
/// not at all: what it writes would be where its parent writes too, and nobody would know of it.
struct Open<T> {
    stream: Mutex<Option<T>>,
    process: u32,
}

impl<T: Send> Open<T> {
    fn new(stream: T) -> Open<T> {
        Open {
            stream: Mutex::new(Some(stream)),
            process: process(),
        }
    }

    fn with<R>(&self, name: &str, work: impl FnOnce(&mut Option<T>) -> PyResult<R>) -> PyResult<R> {
        if self.process != process() {
            let text = format!("{name} belongs to the process that has opened it, and this is a child of that one");
            return Err(PyRuntimeError::new_err(text));
        }
        // Whoever has it needs Python to come to an end, so nobody waits here.
        match self.stream.try_lock() {
            Ok(mut stream) => work(&mut stream),
            Err(_) => Err(PyRuntimeError::new_err(format!("{name} is in use by another thread"))),
        }
    }

    /// Do something with the file, unless it is closed.
    fn go_on<R: Send>(
        &self,
        py: Python<'_>,
        name: &str,
        work: impl FnOnce(&mut T) -> bolide_base::Result<R> + Send,
    ) -> PyResult<R> {
        self.with(name, |stream| match stream {
            Some(stream) => away(py, || work(stream)),
            None => Err(PyRuntimeError::new_err(format!("{name} is closed"))),
        })
    }

    /// Close it. Nothing happens the second time.
    fn close(
        &self,
        py: Python<'_>,
        name: &str,
        work: impl FnOnce(T) -> bolide_base::Result<()> + Send,
    ) -> PyResult<()> {
        self.with(name, |stream| match stream.take() {
            Some(stream) => away(py, || work(stream)),
            None => Ok(()),
        })
    }
}

/// A new file with one compressed image, whose rows come one block after the other. It has all of its rows when it is
/// closed, or it goes away.
#[pyclass(frozen, module = "torchfits._native")]
struct ImageStream {
    stream: Open<Stream>,
    /// So many rows make a row of tiles. All blocks but the last one have a multiple of them.
    #[pyo3(get)]
    tile_rows: usize,
}

#[pymethods]
impl ImageStream {
    /// `reserve` makes room for so many more cards. `write_file` says what `cards` are.
    #[new]
    #[pyo3(signature = (path, shape, dtype, algorithm, options=None, header=None, reserve=0, *, cards=None))]
    #[expect(clippy::too_many_arguments, reason = "an image has all of them")]
    fn new(
        py: Python<'_>,
        path: &str,
        shape: Vec<usize>,
        dtype: &str,
        algorithm: &str,
        options: Option<&Bound<'_, PyDict>>,
        header: Option<&Bound<'_, PyDict>>,
        reserve: usize,
        cards: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<ImageStream> {
        let codec = images::codec(algorithm).map_err(raised)?;
        let codec = codec.ok_or_else(|| PyValueError::new_err("a compressed image stream needs an algorithm"))?;
        let dtype = DType::named(dtype).ok_or_else(|| {
            PyValueError::new_err(format!(
                "Unsupported storage dtype for a compressed image stream: {dtype}"
            ))
        })?;
        let (how, keys, cards) = (compression(codec, options)?, keys(header)?, self::cards(cards)?);
        let header = Header {
            keys: &keys,
            cards: &cards,
            was_compressed: true,
            is_unnamed: false,
        };
        let stream = away(py, || Stream::create(path, dtype, &shape, &how, header, reserve))?;
        Ok(ImageStream {
            tile_rows: stream.tile_rows(),
            stream: Open::new(stream),
        })
    }

    /// Write the rows from `first` on, which are those that follow the last ones.
    fn write(&self, py: Python<'_>, block: &Bound<'_, PyAny>, first: usize) -> PyResult<()> {
        let (view, progress) = (View::of(block)?, Progress::of_thread());
        self.stream.go_on(py, "the stream", |stream| {
            stream.write(&view, first, pool::available(), &mut |more, done| {
                progress.add(more as u64, done as u64)
            })
        })
    }

    /// Complete the file. If rows are missing, that is an error, and there is no file.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.stream.close(py, "the stream", Stream::finish)
    }
}

/// A table whose rows come one batch after the other. When it is closed, or nobody has it any more, the file has all of
/// them. If the program is stopped before that, the table is as it was. Until then, nobody else can change the file.
///
/// If the table has arrays of different lengths or is not the last HDU, other bytes have to move for each batch. Then
/// the file has its rows as soon as they are written, and only a program that is stopped in the middle of it leaves a
/// damaged file. If the table has checksums, they are wrong before the end.
#[pyclass(frozen, module = "torchfits._native")]
struct TableStream {
    stream: Open<rows::Stream>,
    path: String,
    rows: AtomicUsize,
    /// The bytes of a row.
    #[pyo3(get)]
    row_bytes: usize,
}

impl TableStream {
    fn go_on(
        &self,
        py: Python<'_>,
        work: impl FnOnce(&mut rows::Stream) -> bolide_base::Result<()> + Send,
    ) -> PyResult<()> {
        self.stream.go_on(py, "the stream", |stream| {
            work(stream)?;
            self.rows.store(stream.rows(), Relaxed);
            Ok(())
        })
    }
}

#[pymethods]
impl TableStream {
    #[new]
    fn new(py: Python<'_>, path: String, hdu: usize) -> PyResult<TableStream> {
        let stream = change(py, (&path, hdu, false), rows::Stream::open)?;
        Ok(TableStream {
            path,
            rows: stream.rows().into(),
            row_bytes: stream.row_bytes(),
            stream: Open::new(stream),
        })
    }

    /// Add rows, whose values are what the file has, whatever TSCAL and TZERO say. If something is wrong with them, or
    /// if the disk is full, those before them stay, and others can follow. When a disk fails for good, `close` is an
    /// error as well, because the file may lack all of them.
    #[pyo3(signature = (columns, logical_nulls=None))]
    fn write(
        &self,
        py: Python<'_>,
        columns: &Bound<'_, PyDict>,
        logical_nulls: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let mut new = NewRows::new(columns, logical_nulls)?;
        self.go_on(py, |stream| {
            stream.append(new.batch(Stored::All)?, way(true, MOST_SHORT))
        })
    }

    /// Add rows as their bytes, from an array with one axis for the rows and one for the bytes.
    fn write_bytes(&self, py: Python<'_>, rows: &Bound<'_, PyAny>) -> PyResult<()> {
        let view = View::of(rows)?;
        let bytes = view
            .bytes()
            .ok()
            .filter(|_| view.dtype() == DType::UInt8 && view.shape().len() == 2);
        let bytes = bytes.ok_or_else(|| PyValueError::new_err("rows are a C-contiguous 2-D uint8 CPU array"))?;
        let width = view.shape()[1];
        if !bytes.is_empty() && width != self.row_bytes {
            let text = format!("rows are {width} bytes wide, the table's are {}", self.row_bytes);
            return Err(PyValueError::new_err(text));
        }
        self.go_on(py, |stream| stream.append_bytes(bytes))
    }

    /// So many rows does the table have, also when the file is closed.
    #[getter]
    fn num_rows(&self) -> usize {
        self.rows.load(Relaxed)
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.stream.close(py, "the stream", |stream| {
            let done = stream.finish();
            files::changed(on_disk(&self.path));
            done
        })
    }
}
