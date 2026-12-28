//! Headers, and what they say about an HDU.

use std::collections::HashMap;
use std::ffi::c_int;
use std::sync::Arc;

use bolide_base::files::Fact;
use bolide_base::intern;
use bolide_base::lock::Lock;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyDict, PyInt, PyList, PyString, PyTuple, PyType};
use pyo3::{IntoPyObjectExt, ffi, wrap_pyfunction};
use torchfits_compat::cards as raw;

use super::file::Name;
use super::{VersionTuple, away, detached, from_files, from_headers, hdu_of, raised, version_tuple, warn};
use crate::cards::{self, Entry, Value};
use crate::{Fits, Hdu, Which, about, cut, names, stacks};

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(check_open_name, module)?)?;
    module.add_function(wrap_pyfunction!(is_plain, module)?)?;
    module.add_function(wrap_pyfunction!(split_value, module)?)?;
    module.add_function(wrap_pyfunction!(type_value, module)?)?;
    module.add_function(wrap_pyfunction!(parse_header, module)?)?;
    module.add_function(wrap_pyfunction!(read_header, module)?)?;
    module.add_function(wrap_pyfunction!(read_headers, module)?)?;
    module.add_function(wrap_pyfunction!(read_header_dict, module)?)?;
    module.add_function(wrap_pyfunction!(read_header_string, module)?)?;
    module.add_function(wrap_pyfunction!(read_header_and_version, module)?)?;
    module.add_function(wrap_pyfunction!(find_hdu, module)?)?;
    module.add_function(wrap_pyfunction!(split_name, module)?)?;
    module.add_function(wrap_pyfunction!(names_of_hdus, module)?)?;
    module.add_function(wrap_pyfunction!(first_with_data, module)?)?;
    module.add_function(wrap_pyfunction!(read_num_hdus, module)?)?;
    module.add_function(wrap_pyfunction!(contents, module)?)?;
    module.add_function(wrap_pyfunction!(read_hdu_type, module)?)?;
    module.add_function(wrap_pyfunction!(read_nrows, module)?)?;
    module.add_function(wrap_pyfunction!(read_colnames, module)?)?;
    module.add_function(wrap_pyfunction!(read_table_info, module)?)?;
    module.add_function(wrap_pyfunction!(read_keys, module)?)?;
    module.add_function(wrap_pyfunction!(read_keys_of_files, module)?)?;
    module.add_function(wrap_pyfunction!(look_ahead, module)?)?;
    module.add_function(wrap_pyfunction!(read_shape, module)?)
}

/// Raises `ValueError` for a name that asks for more than a file, an extension and the section of an image.
#[pyfunction]
fn check_open_name(filename: &str) -> PyResult<()> {
    names::parse(filename).map(drop).map_err(raised)
}

/// A sentence that says which HDUs of a file have names.
#[pyfunction]
fn names_of_hdus(py: Python<'_>, filename: &str) -> PyResult<String> {
    from_headers(py, filename, |fits| {
        for number in 0.. {
            if fits.hdu_if_there(number)?.is_none() {
                break;
            }
        }
        Ok(fits.names())
    })
}

/// The path of a file, or its URL, and the HDU that stands behind it in brackets, as in `file.fits[SCI,2]`. None if there
/// is no such HDU, or if more is asked for, or if something is wrong with the name.
#[pyfunction]
fn split_name<'py>(py: Python<'py>, filename: &str) -> PyResult<Option<(String, Bound<'py, PyAny>)>> {
    let Some((path, hdu)) = names::split(filename) else {
        return Ok(None);
    };
    let hdu = match hdu {
        Which::Number(number) => number.into_bound_py_any(py)?,
        Which::Name(name) => name.into_bound_py_any(py)?,
        Which::Version(name, version) => (name, version).into_bound_py_any(py)?,
    };
    Ok(Some((path, hdu)))
}

/// Whether something is the path of a file on disk and nothing more, so that no other way to read it has to be tried.
#[pyfunction]
fn is_plain(filename: &Bound<'_, PyAny>) -> bool {
    let text = filename
        .cast_exact::<PyString>()
        .ok()
        .and_then(|text| text.to_str().ok());
    text.is_some_and(names::is_plain)
}

/// The value and the comment in the text behind the `=` of a card, both as text.
#[pyfunction]
fn split_value(text: &str) -> (&str, &str) {
    cards::split(text)
}

/// The value that `text` stands for on a card of `keyword`, and whether it is a string that ends with the `&` that lets
/// it go on on the next card.
#[pyfunction]
fn type_value<'py>(py: Python<'py>, text: &str, keyword: &str) -> PyResult<(Bound<'py, PyAny>, bool)> {
    let (value, goes_on) = cards::value(text, keyword);
    Ok((python_value(py, &value)?, goes_on))
}

fn read_text(py: Python<'_>, filename: &str, hdu: &Which) -> PyResult<(String, Option<VersionTuple>)> {
    from_headers(py, filename, |fits| {
        let hdu = fits.hdu(fits.number(hdu)?, "read_header_string")?;
        Ok((cards::whole_text(hdu.header.cards()), version_tuple(fits.version())))
    })
}

fn python_value<'py>(py: Python<'py>, value: &Value<'_>) -> PyResult<Bound<'py, PyAny>> {
    match value {
        Value::Nothing => Ok(py.None().into_bound(py)),
        Value::Logical(value) => value.into_bound_py_any(py),
        Value::Integer(value) => value.into_bound_py_any(py),
        Value::Large(text) => py.get_type::<PyInt>().call1((text.as_ref(),)),
        Value::Real(value) => value.into_bound_py_any(py),
        Value::Complex(real, imaginary) => PyComplex::from_doubles(py, *real, *imaginary).into_bound_py_any(py),
        Value::Text(text) => text.into_bound_py_any(py),
    }
}

/// The function behind `__new__` of a type that is written in C.
fn new_of(class: &Bound<'_, PyType>) -> PyResult<ffi::newfunc> {
    // SAFETY: the slot holds a function of this type or nothing.
    let new = unsafe {
        let slot = ffi::PyType_GetSlot(class.as_type_ptr(), ffi::Py_tp_new);
        std::mem::transmute::<*mut std::ffi::c_void, Option<ffi::newfunc>>(slot)
    };
    new.ok_or_else(|| PyRuntimeError::new_err("a type without __new__"))
}

/// Makes tuples of a subclass, such as `Card`, without its `__new__`, which is written in Python.
struct Maker<'py> {
    class: Bound<'py, PyType>,
    new: ffi::newfunc,
}

impl<'py> Maker<'py> {
    fn new(class: Bound<'py, PyType>) -> PyResult<Maker<'py>> {
        let tuple = class.py().get_type::<PyTuple>();
        if !class.is_subclass(&tuple)? {
            return Err(PyValueError::new_err("a card has to be a tuple"));
        }
        Ok(Maker {
            class,
            new: new_of(&tuple)?,
        })
    }

    fn make(&self, card: (&Bound<'py, PyAny>, &Bound<'py, PyAny>, &Bound<'py, PyAny>)) -> PyResult<Bound<'py, PyAny>> {
        let py = self.class.py();
        let arguments = (card.into_pyobject(py)?,).into_pyobject(py)?;
        // SAFETY: this is how Python itself calls `tuple.__new__(class, card)`.
        unsafe {
            let made = (self.new)(self.class.as_type_ptr(), arguments.as_ptr(), std::ptr::null_mut());
            Bound::from_owned_ptr_or_err(py, made)
        }
    }
}

/// Append the cards of a header to a list, and set what they say in a mapping. A keyword that is there twice shows its
/// first value, and `COMMENT` and `HISTORY` show their last line.
fn fill<'py>(text: &str, class: Bound<'py, PyType>, mapping: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyList>> {
    let (py, maker) = (class.py(), Maker::new(class)?);
    let (out, empty) = (PyList::empty(py), PyString::new(py, "").into_any());
    for card in cards::read(text) {
        let Entry {
            key: name,
            value,
            comment,
        } = card.entry();
        let (key, value) = (PyString::new(py, name).into_any(), python_value(py, &value)?);
        let comment = if comment.is_empty() {
            empty.clone()
        } else {
            PyString::new(py, &comment).into_any()
        };
        out.append(maker.make((&key, &value, &comment))?)?;
        // This is a method of dict, and not the one that a subclass has.
        // SAFETY: all three objects are alive, and `mapping` is a dict.
        let failed = unsafe {
            if cards::shows_last(name) {
                ffi::PyDict_SetItem(mapping.as_ptr(), key.as_ptr(), value.as_ptr())
            } else {
                set_default(mapping, &key, &value)
            }
        };
        if failed < 0 {
            return Err(PyErr::fetch(py));
        }
    }
    Ok(out)
}

/// # Safety
/// `mapping` has to be a dict, which its type says.
unsafe fn set_default(mapping: &Bound<'_, PyDict>, key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> c_int {
    // SAFETY: the objects are alive.
    unsafe {
        match ffi::PyDict_Contains(mapping.as_ptr(), key.as_ptr()) {
            0 => ffi::PyDict_SetItem(mapping.as_ptr(), key.as_ptr(), value.as_ptr()),
            known => known.min(0),
        }
    }
}

/// The cards of a header text as a list of `card`, a subclass of tuple for (keyword, value, comment). `mapping` gets
/// the value for each keyword.
#[pyfunction]
fn parse_header<'py>(
    text: &str,
    card: Bound<'py, PyType>,
    mapping: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyList>> {
    if text.is_ascii() {
        return fill(text, card, mapping);
    }
    // The same number of characters, because cards are counted in them.
    let text: String = text.chars().map(|c| if c.is_ascii() { c } else { ' ' }).collect();
    fill(&text, card, mapping)
}

/// Keywords with their values, and all cards.
type Contents = (Py<PyDict>, Py<PyTuple>);

/// The headers of a file that somebody asked for, as objects of Python, with the class of the cards.
#[derive(Default)]
struct Parsed(Lock<HashMap<usize, (Py<PyType>, Contents)>>);

impl Fact for Parsed {
    fn memory(&self) -> usize {
        // The cards are not counted, because that needs Python. A usual header has some hundred.
        self.0.lock().len() * 50_000
    }
}

/// What a function of the caller has made of the texts of the headers of a file: that function, the class of what it
/// gave, and the contents.
type Made = (Py<PyAny>, Py<PyType>, Contents);

/// The same for each HDU that somebody asked for.
#[derive(Default)]
struct AllMade(Lock<HashMap<usize, Made>>);

impl Fact for AllMade {
    fn memory(&self) -> usize {
        self.0.lock().len() * 50_000
    }
}

/// A new header: an object of a subclass of dict, with a tuple of the cards as `_cards`. The caller can change what it
/// gets, so each one gets a dict of its own. The cards never change.
fn new_header<'py>(
    class: &Bound<'py, PyType>,
    mapping: &Bound<'py, PyDict>,
    cards: Bound<'py, PyTuple>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = class.py();
    if !class.is_subclass_of::<PyDict>()? {
        return Err(PyValueError::new_err("a header has to be a dict"));
    }
    let new = new_of(&py.get_type::<PyDict>())?;
    // SAFETY: `new` is `dict.__new__`, and this is how Python calls it for a subclass.
    let out = unsafe {
        let made = new(class.as_type_ptr(), PyTuple::empty(py).as_ptr(), std::ptr::null_mut());
        Bound::from_owned_ptr_or_err(py, made)?
    };
    // SAFETY: both are dicts that are alive.
    if unsafe { ffi::PyDict_Update(out.as_ptr(), mapping.as_ptr()) } < 0 {
        return Err(PyErr::fetch(py));
    }
    out.setattr(intern!(py, "_cards"), cards)?;
    Ok(out)
}

/// The header that `make` gives for the text of an HDU, for a caller who can change it. It is an object of a subclass
/// of dict with its cards as `_cards`, of which this makes a tuple. `make` is called once for each header.
pub(super) fn header_by<'py>(make: &Bound<'py, PyAny>, fits: &Fits, hdu: &Hdu) -> PyResult<Bound<'py, PyAny>> {
    let py = make.py();
    let all = fits.file().map(|file| file.known::<AllMade>());
    let known = all.as_ref().and_then(|all| {
        let all = all.0.lock();
        let (_, class, (mapping, cards)) = all.get(&hdu.index).filter(|(by, ..)| by.is(make))?;
        Some((class.clone_ref(py), mapping.clone_ref(py), cards.clone_ref(py)))
    });
    if let Some((class, mapping, cards)) = known {
        return new_header(class.bind(py), mapping.bind(py), cards.into_bound(py));
    }
    let header = make.call1((cards::whole_text(hdu.header.cards()),))?;
    let mapping = header.cast::<PyDict>()?.copy()?;
    let name = intern!(py, "_cards");
    let cards = header.getattr(name)?.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    let cards = PyTuple::new(py, cards)?;
    header.setattr(name, &cards)?;
    if let Some(all) = all {
        let contents = (mapping.unbind(), cards.unbind());
        let made = (make.clone().unbind(), header.get_type().unbind(), contents);
        let old = all.0.lock().insert(hdu.index, made);
        drop(old);
    }
    Ok(header)
}

/// Makes headers of a class, with cards of another one.
pub(super) struct Headers<'a, 'py> {
    header: &'a Bound<'py, PyType>,
    card: &'a Bound<'py, PyType>,
}

impl<'a, 'py> Headers<'a, 'py> {
    pub(super) fn new(header: &'a Bound<'py, PyType>, card: &'a Bound<'py, PyType>) -> Headers<'a, 'py> {
        Headers { header, card }
    }

    pub(super) fn of(&self, fits: &Fits, hdu: &Hdu) -> PyResult<Bound<'py, PyAny>> {
        let py = self.header.py();
        let parsed = fits.file().map(|file| file.known::<Parsed>());
        let kept = parsed.as_ref().and_then(|parsed| {
            let parsed = parsed.0.lock();
            let (_, (mapping, cards)) = parsed.get(&hdu.index).filter(|(card, _)| card.is(self.card))?;
            Some((mapping.clone_ref(py).into_bound(py), cards.clone_ref(py).into_bound(py)))
        });
        let (mapping, cards) = match kept {
            Some(kept) => kept,
            None => {
                let mapping = PyDict::new(py);
                let cards = fill(&cards::text(hdu.header.cards()), self.card.clone(), &mapping)?.to_tuple();
                if let Some(parsed) = parsed {
                    let kept = (mapping.clone().unbind(), cards.clone().unbind());
                    let old = parsed.0.lock().insert(hdu.index, (self.card.clone().unbind(), kept));
                    drop(old);
                }
                (mapping, cards)
            }
        };
        new_header(self.header, &mapping, cards)
    }
}

/// The header of an HDU, which its number or its name says, as an object of `header`.
#[pyfunction]
fn read_header<'py>(
    py: Python<'py>,
    filename: &str,
    hdu: Which,
    header: &Bound<'py, PyType>,
    card: &Bound<'py, PyType>,
) -> PyResult<Bound<'py, PyAny>> {
    let (fits, hdu) = from_headers(py, filename, |fits| {
        let hdu = fits.hdu(fits.number(&hdu)?, "read_header")?;
        Ok((fits.clone(), hdu))
    })?;
    Headers::new(header, card).of(&fits, &hdu)
}

/// The type and the header of every HDU of a file.
#[pyfunction]
fn read_headers<'py>(
    py: Python<'py>,
    filename: &str,
    header: &Bound<'py, PyType>,
    card: &Bound<'py, PyType>,
) -> PyResult<Vec<(&'static str, Bound<'py, PyAny>)>> {
    let (fits, hdus) = from_headers(py, filename, |fits| {
        let hdus = (0..).map_while(|number| fits.hdu_if_there(number).transpose());
        let hdus = hdus.collect::<bolide_base::Result<Vec<_>>>()?;
        // This says so if the file was cut.
        fits.count()?;
        Ok((fits.clone(), hdus))
    })?;
    let headers = Headers::new(header, card);
    let hdus = hdus.iter();
    hdus.map(|hdu| Ok((about::kind(hdu), headers.of(&fits, hdu)?)))
        .collect()
}

/// All cards of a header as text, without types: (keyword, value, comment).
pub(super) fn card_texts(hdu: &Hdu) -> Vec<(String, String, String)> {
    let texts = hdu.header.cards().iter().filter_map(|card| {
        let text = raw::text(card);
        let name = raw::name(text);
        let (value, comment) = raw::parse(text).ok()?;
        raw::check_text(name).ok()?;
        if name.is_empty() {
            return (text.len() > 8).then(|| (String::new(), about::printable(&text[8..]), String::new()));
        }
        let mut value = about::printable(&value);
        if value.starts_with('\'') && value.len() >= 2 && value.ends_with('\'') {
            value = value[1..value.len() - 1].trim_end_matches(' ').replace("''", "'");
        }
        let mut comment = about::printable(comment);
        if cards::shows_last(&String::from_utf8_lossy(name)) && value.is_empty() {
            value = std::mem::take(&mut comment);
        }
        let name: String = name
            .iter()
            .map(|&c| if c.is_ascii() { c as char } else { ' ' })
            .collect();
        Some((name.trim_end_matches(' ').to_owned(), value, comment))
    });
    texts.collect()
}

#[pyfunction]
fn read_header_dict(py: Python<'_>, filename: &str, hdu: Which) -> PyResult<Vec<(String, String, String)>> {
    Ok(card_texts(&*hdu_of(py, filename, &hdu, "read_header_dict")?))
}

/// The text of a header, with 80 characters for each card.
#[pyfunction]
fn read_header_string(py: Python<'_>, filename: &str, hdu: Which) -> PyResult<String> {
    Ok(read_text(py, filename, &hdu)?.0)
}

#[pyfunction]
fn read_header_and_version(py: Python<'_>, filename: &str, hdu: Which) -> PyResult<(String, Option<VersionTuple>)> {
    read_text(py, filename, &hdu)
}

/// The number of the first HDU with this EXTNAME or HDUNAME, and with this EXTVER if there is one.
#[pyfunction]
fn find_hdu(py: Python<'_>, filename: &str, name: Which) -> PyResult<i64> {
    from_headers(py, filename, |fits| fits.number(&name))
}

/// The number of the HDU to read if nobody says which one, or None if no HDU has any data.
#[pyfunction]
fn first_with_data(py: Python<'_>, filename: &str) -> PyResult<Option<i64>> {
    from_headers(py, filename, about::first_with_data)
}

#[pyfunction]
fn read_num_hdus(py: Python<'_>, filename: &str) -> PyResult<usize> {
    from_headers(py, filename, Fits::count)
}

/// An HDU as [`about::Content`] has it: name, version, type, shape, type of the values, and codec.
type Content = (
    Option<String>,
    i64,
    &'static str,
    Vec<i64>,
    Option<String>,
    Option<String>,
);

/// What is in the HDUs of a file, up to the first one that is damaged, and what is wrong with that, or None. `source`
/// is the path of the file, in which brackets mean nothing, or its bytes.
#[pyfunction]
fn contents(py: Python<'_>, source: Name) -> PyResult<(Vec<Content>, Option<String>)> {
    let (all, wrong) = match source {
        Name::Path(path) => from_files(py, || Fits::open_path(&path)?.make(about::contents))?,
        Name::Bytes(bytes) => {
            let (found, is_cut) = away(py, || {
                let (fits, is_cut) = Fits::from_bytes(Arc::new(bytes))?;
                Ok((about::contents(&fits)?, is_cut))
            })?;
            if is_cut {
                warn(py, cut::END_IS_MISSING)?;
            }
            found
        }
    };
    let all = all.into_iter();
    let all = all.map(|one| (one.name, one.version, one.kind, one.shape, one.values, one.codec));
    Ok((all.collect(), wrong))
}

#[pyfunction]
fn read_hdu_type(py: Python<'_>, filename: &str, hdu: Which) -> PyResult<&'static str> {
    Ok(about::kind(&*hdu_of(py, filename, &hdu, "read_hdu_type")?))
}

#[pyfunction]
fn read_nrows(py: Python<'_>, filename: &str, hdu: Which) -> PyResult<i64> {
    let hdu = hdu_of(py, filename, &hdu, "read_nrows")?;
    about::rows(&hdu, "read_nrows").map_err(raised)
}

#[pyfunction]
fn read_colnames<'py>(py: Python<'py>, filename: &str, hdu: Which) -> PyResult<Bound<'py, PyList>> {
    let hdu = hdu_of(py, filename, &hdu, "read_colnames")?;
    PyList::new(py, &about::columns(&hdu, "read_colnames").map_err(raised)?.names)
}

pub(super) fn table_info<'py>(py: Python<'py>, hdu: &Hdu) -> PyResult<Bound<'py, PyDict>> {
    let rows = about::rows(hdu, "read_nrows").map_err(raised)?;
    let columns = about::columns(hdu, "read_table_info").map_err(raised)?;
    if let Some(at) = columns.formats.iter().position(String::is_empty)
        && about::is_packed(hdu)
    {
        let (number, name) = (at + 1, &columns.names[at]);
        let text =
            format!("corrupt tile-compressed table: no ZFORM{number} card (the format of column {number}, {name:?})");
        return Err(PyValueError::new_err(text));
    }
    let out = PyDict::new(py);
    out.set_item(intern!(py, "nrows"), rows)?;
    out.set_item(intern!(py, "colnames"), &columns.names)?;
    out.set_item(intern!(py, "tforms"), &columns.formats)?;
    Ok(out)
}

/// `nrows`, `colnames` and `tforms` of a table.
#[pyfunction]
fn read_table_info<'py>(py: Python<'py>, filename: &str, hdu: Which) -> PyResult<Bound<'py, PyDict>> {
    table_info(py, &*hdu_of(py, filename, &hdu, "read_table_info")?)
}

pub(super) fn keywords<'py>(
    py: Python<'py>,
    hdu: &Hdu,
    keys: &[String],
    missing_ok: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let keys: Vec<&str> = keys.iter().map(String::as_str).collect();
    let text = about::text_with(hdu.header.cards(), &keys);
    let out = PyDict::new(py);
    for (key, entry) in about::keywords(&text, &keys, missing_ok).map_err(raised)? {
        out.set_item(key, python_value(py, &entry.value)?)?;
    }
    Ok(out)
}

/// The values of some keywords, as `read_header` shows them. Small letters find capitals if nothing else has the name.
#[pyfunction]
#[pyo3(signature = (filename, hdu, keys, missing_ok=false))]
fn read_keys<'py>(
    py: Python<'py>,
    filename: &str,
    hdu: Which,
    keys: Vec<String>,
    missing_ok: bool,
) -> PyResult<Bound<'py, PyDict>> {
    keywords(py, &*hdu_of(py, filename, &hdu, "read_keys")?, &keys, missing_ok)
}

/// The same for many files, which are read side by side. It is None if one of them cannot be read or lacks a keyword.
#[pyfunction]
fn read_keys_of_files<'py>(
    py: Python<'py>,
    filenames: Vec<String>,
    hdu: Which,
    keys: Vec<String>,
) -> PyResult<Option<Vec<Bound<'py, PyDict>>>> {
    let of_file = |fits: &Fits| fits.hdu(fits.number(&hdu)?, "read_keys");
    let hdus = detached(py, || stacks::from_headers(&filenames, of_file))?;
    Ok(hdus.ok().and_then(|hdus| {
        let found = hdus.iter().map(|hdu| keywords(py, hdu, &keys, false).ok());
        found.collect()
    }))
}

/// Read the headers of many files side by side, for somebody who opens one file after the other next.
#[pyfunction]
fn look_ahead(py: Python<'_>, filenames: Vec<String>) {
    py.detach(|| stacks::look_ahead(&filenames));
}

/// BITPIX and the shape of an image, in the order of a tensor, which is the reverse of NAXISn.
#[pyfunction]
fn read_shape<'py>(py: Python<'py>, filename: &str, hdu: Which) -> PyResult<(i32, Bound<'py, PyTuple>)> {
    let hdu = hdu_of(py, filename, &hdu, "read_shape")?;
    let (bitpix, axes) = about::image(&hdu).map_err(raised)?;
    let shape: Vec<_> = axes.iter().rev().copied().collect();
    Ok((bitpix, PyTuple::new(py, shape)?))
}
