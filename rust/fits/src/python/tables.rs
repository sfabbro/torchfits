//! Tables as tensors, or as columns for Arrow.

use std::hash::Hash;
use std::sync::Arc;

use bolide_base::arrow::Column;
use bolide_base::python::View;
use bolide_base::python::arrow::Batch;
use bolide_base::python::gpu::{self, Gpu};
use bolide_base::{Array, DType, Error, pool};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyInt, PyList, PyTuple};
use pyo3::wrap_pyfunction;

use super::images::give;
use super::{VersionTuple, away, from_file, raised, version_tuple};
use crate::tables::arrow::{self, Encoding, Wishes};
use crate::tables::filter::{self, InMemory, Part, Subject};
use crate::tables::{self, Choice, Function, Literal, Op, Plan, Reader, Step, Term, Terms, Test, Values};
use crate::{Fits, Held, Which, cards};

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Table>()?;
    module.add_function(wrap_pyfunction!(decode_text, module)?)?;
    module.add_function(wrap_pyfunction!(matching_rows, module)?)
}

/// A table that stays open, whatever the name of its file leads to later. If another program writes to the file, the
/// next call sees that.
///
/// All methods take the same arguments for the rows. `start` and `stop` count from 0. `rows` has the numbers of any
/// rows in any order, in place of a window. `where` is a test as `torchfits.where.parse_where_expression` returns it,
/// and leaves those rows of the others for which it holds. A `not` never holds in a row where a value that it compares
/// is missing, which is stricter than in SQL.
#[pyclass(frozen, module = "torchfits._native")]
pub struct Table {
    held: Held,
    /// Whoever asked for a name gets the table that has this name now.
    which: Which,
    /// The number of its HDU when it was opened.
    #[pyo3(get)]
    hdu: i64,
}

/// Which rows somebody wants.
struct Request<'a> {
    start: usize,
    stop: Option<usize>,
    rows: Option<Vec<usize>>,
    test: Option<Test>,
    columns: Option<&'a [String]>,
    terms: Terms,
}

impl<'a> Request<'a> {
    fn new(
        columns: &'a Option<Vec<String>>,
        start: usize,
        stop: Option<usize>,
        rows: Option<&Bound<'_, PyAny>>,
        test: Option<&Bound<'_, PyTuple>>,
        terms: Terms,
    ) -> PyResult<Request<'a>> {
        if rows.is_some() && (start, stop) != (0, None) {
            return Err(PyValueError::new_err("rows cannot be combined with a window"));
        }
        Ok(Request {
            start,
            stop,
            rows: rows.map(numbers).transpose()?,
            test: test.map(read_test).transpose()?,
            columns: columns.as_deref(),
            terms,
        })
    }

    /// The rows of a table that this asks for, before the test.
    fn choice(&self, table: &tables::Table) -> Choice<'_> {
        match &self.rows {
            Some(rows) => Choice::List(rows),
            None => Choice::Span(
                self.start.min(table.rows),
                self.stop.unwrap_or(table.rows).min(table.rows),
            ),
        }
    }

    /// The values of some columns in the rows that this asks for, and how many these are.
    fn read(&self, reader: &Reader<'_>, columns: &[usize]) -> bolide_base::Result<(usize, Vec<Values>)> {
        let choice = self.choice(reader.table);
        match &self.test {
            Some(test) => reader.read_matches(choice, &Plan::new(reader.table, test, self.terms)?, columns),
            None => Ok((choice.len(), reader.read(choice, columns)?)),
        }
    }
}

fn encoding_of(name: &str) -> PyResult<Encoding> {
    match name {
        "ascii" => Ok(Encoding::Ascii),
        "utf-8" => Ok(Encoding::Utf8),
        "latin-1" => Ok(Encoding::Latin1),
        _ => Err(PyValueError::new_err(format!("unknown encoding '{name}'"))),
    }
}

/// The rows of a tensor of bytes with two axes as text for Arrow, as [`Table::read_arrow`] gives it. The batch has one
/// column without a name.
#[pyfunction]
#[pyo3(signature = (cells, encoding, *, strip=true))]
fn decode_text(py: Python<'_>, cells: &Bound<'_, PyAny>, encoding: &str, strip: bool) -> PyResult<Batch> {
    let view = View::of(cells)?;
    if view.dtype() != DType::UInt8 {
        return Err(PyTypeError::new_err("text has to be bytes"));
    }
    let wishes = Wishes {
        text: Some(encoding_of(encoding)?),
        strips: strip,
        sees_missing: true,
    };
    let column = away(py, || {
        let mut bytes = Array::new(DType::UInt8, view.shape())?;
        view.copy_to(bytes.bytes_mut());
        arrow::text("", bytes, wishes, pool::available())
    })?;
    let rows = column.length;
    Ok(Batch::new(Column::rows(vec![column], rows)))
}

/// The numbers of the rows for which `where` holds, as [`Table::find`] has them, for columns in memory. A tensor of
/// bytes with two axes is text. `missing` has the numbers that stand for missing values. In both, one value of a column
/// with several is a column of its own, whose key is what `where` has for it, such as `("element", "MAG", 2)`. With
/// `("each", "MAG")`, a row has another axis for these values.
#[pyfunction]
#[pyo3(signature = (columns, r#where, missing=None, *, strip=true))]
fn matching_rows<'py>(
    py: Python<'py>,
    columns: &Bound<'py, PyDict>,
    r#where: &Bound<'py, PyTuple>,
    missing: Option<&Bound<'py, PyDict>>,
    strip: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let test = read_test(r#where)?;
    let subjects_of = |given: &Bound<'py, PyDict>| -> PyResult<Vec<_>> {
        let subject = |(key, value): (Bound<'py, PyAny>, _)| Ok((read_subject(&key)?, value));
        given.iter().map(subject).collect()
    };
    let missing = missing.map(subjects_of).transpose()?.unwrap_or_default();
    let mut given = Vec::new();
    let wanted = test.subjects();
    for (subject, object) in subjects_of(columns)? {
        if wanted.contains(&&subject) {
            let missing = missing.iter().find(|(other, _)| *other == subject);
            let missing = missing.map(|(_, number)| number.extract()).transpose()?;
            given.push(Given::new(subject, View::of(&object)?, missing)?);
        }
    }
    let terms = Terms {
        strips: strip,
        sees_missing: true,
        encoding: None,
    };
    let rows = away(py, || {
        let rows = given.first().map_or(0, |column| column.view.shape()[0]);
        let columns = given
            .iter()
            .map(Given::column)
            .collect::<bolide_base::Result<Vec<_>>>()?;
        row_numbers(&filter::matches(&columns, rows, &test, terms, pool::available())?)
    })?;
    give(py, rows)
}

/// A column in memory, as somebody gives it.
struct Given {
    subject: Subject,
    view: View,
    /// How many bytes a text has.
    text: Option<usize>,
    /// How many values or texts a row has.
    count: usize,
    missing: Option<i128>,
    /// The values without the gaps that are between them.
    copy: Option<Vec<u8>>,
}

impl Given {
    fn new(subject: Subject, view: View, missing: Option<i128>) -> PyResult<Given> {
        let is_bytes = view.dtype() == DType::UInt8;
        let (count, text) = match (subject.part, view.shape()) {
            (_, [_]) => (1, None),
            (Part::Each, &[_, count]) => (count, None),
            (Part::Each, &[_, count, width]) if is_bytes => (count, Some(width)),
            (Part::Cell | Part::One(_), &[_, width]) if is_bytes => (1, Some(width)),
            _ => {
                let why = format!("where does not support fixed-size vector column '{subject}'");
                return Err(PyValueError::new_err(why));
            }
        };
        if view.is_swapped() {
            return Err(PyTypeError::new_err(format!(
                "column '{subject}' is in another byte order"
            )));
        }
        let copy = (!view.is_contiguous()).then(|| {
            let mut copy = vec![0; view.shape().iter().product::<usize>() * view.dtype().size()];
            view.copy_to(&mut copy);
            copy
        });
        Ok(Given {
            subject,
            view,
            text,
            count,
            missing,
            copy,
        })
    }

    fn column(&self) -> bolide_base::Result<InMemory<'_>> {
        Ok(InMemory {
            subject: self.subject.clone(),
            dtype: self.view.dtype(),
            text: self.text,
            count: self.count,
            missing: self.missing,
            bytes: match &self.copy {
                Some(copy) => copy,
                None => self.view.bytes()?,
            },
        })
    }
}

fn row_numbers(rows: &[usize]) -> bolide_base::Result<Array> {
    let mut numbers = Array::new(DType::Int64, &[rows.len()])?;
    for (number, row) in numbers.numbers_mut::<i64>().iter_mut().zip(rows) {
        *number = *row as i64;
    }
    Ok(numbers)
}

/// Row numbers from a list, or from a tensor or an array of any library.
fn numbers(object: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    let wrong = |row: i64| PyValueError::new_err(format!("there is no row {row}"));
    let check = |row: i64| usize::try_from(row).map_err(|_| wrong(row));
    let view = match object.cast::<PyList>() {
        Ok(_) => None,
        Err(_) => View::of(object).ok(),
    };
    let is_plain = |view: &View| view.dtype() == DType::Int64 && view.shape().len() == 1 && !view.is_swapped();
    let Some(view) = view.filter(is_plain) else {
        return object.extract::<Vec<i64>>()?.into_iter().map(check).collect();
    };
    let mut rows = Array::new(DType::Int64, view.shape()).map_err(raised)?;
    view.copy_to(rows.bytes_mut());
    rows.numbers::<i64>().iter().map(|&row| check(row)).collect()
}

/// A test from tuples such as `("cmp", "MAG", "<", 20)`, or `("not", ..)` and `("and", .., ..)` with others in them.
fn read_test(tuple: &Bound<'_, PyTuple>) -> PyResult<Test> {
    /// What is left to do: a tuple to look into, or a step whose parts are done by then.
    enum Left<'py> {
        Part(Bound<'py, PyTuple>),
        Step(Step),
    }
    let (mut left, mut steps) = (vec![Left::Part(tuple.clone())], Vec::new());
    while let Some(next) = left.pop() {
        let tuple = match next {
            Left::Part(tuple) => tuple,
            Left::Step(step) => {
                steps.push(step);
                continue;
            }
        };
        let kind: String = part(&tuple, 0)?.extract().map_err(|_| no_test())?;
        let (step, parts) = match &kind[..] {
            "and" => (Step::And, 2),
            "or" => (Step::Or, 2),
            "not" => (Step::Not, 1),
            "any" => (Step::Any, 1),
            "all" => (Step::All, 1),
            "count" => {
                let number = match read_literal(&part(&tuple, 3)?)? {
                    Literal::Integer(number) => number,
                    _ => return Err(no_test()),
                };
                (Step::Count(read_op(&part(&tuple, 2)?)?, number), 1)
            }
            _ => (read_question(&kind, &tuple)?, 0),
        };
        left.push(Left::Step(step));
        for number in (1..=parts).rev() {
            left.push(Left::Part(part(&tuple, number)?.cast_into().map_err(|_| no_test())?));
        }
    }
    Ok(Test(steps))
}

fn no_test() -> PyErr {
    PyValueError::new_err("Invalid where AST")
}

fn part<'py>(tuple: &Bound<'py, PyTuple>, number: usize) -> PyResult<Bound<'py, PyAny>> {
    tuple.get_item(number).map_err(|_| no_test())
}

/// What a tuple asks about columns.
fn read_question(kind: &str, tuple: &Bound<'_, PyTuple>) -> PyResult<Step> {
    let part = |number| part(tuple, number);
    let subject = || read_subject(&part(1)?);
    Ok(match kind {
        "cmp" => Step::Compare(subject()?, read_op(&part(2)?)?, read_literal(&part(3)?)?),
        "compare" => Step::Relate(read_formula(part(1)?)?, read_op(&part(2)?)?, read_formula(part(3)?)?),
        "undefined" => Step::IsUndefined(read_formula(part(1)?)?, part(2)?.extract()?),
        "holds" => Step::Holds(subject()?),
        "in" => {
            let literals = part(2)?;
            let literals = literals.try_iter()?.map(|literal| read_literal(&literal?));
            Step::OneOf(subject()?, literals.collect::<PyResult<_>>()?, part(3)?.extract()?)
        }
        "between" => {
            let (low, high) = (read_literal(&part(2)?)?, read_literal(&part(3)?)?);
            Step::Between(subject()?, low, high, part(4)?.extract()?)
        }
        "isnull" => Step::IsMissing(subject()?, part(2)?.extract()?),
        _ => return Err(no_test()),
    })
}

/// The name of a column, a tuple such as `("element", "MAG", 2)` for one of its values, counted from 0, or `("each",
/// "MAG")` for all of them.
fn read_subject(object: &Bound<'_, PyAny>) -> PyResult<Subject> {
    let Ok(tuple) = object.cast::<PyTuple>() else {
        return Ok(Subject {
            column: object.extract()?,
            part: Part::Cell,
        });
    };
    let kind: String = part(tuple, 0)?.extract().map_err(|_| no_test())?;
    Ok(Subject {
        column: part(tuple, 1)?.extract()?,
        part: match &kind[..] {
            "element" => Part::One(part(tuple, 2)?.extract().map_err(|_| no_test())?),
            "each" => Part::Each,
            _ => return Err(no_test()),
        },
    })
}

fn read_op(object: &Bound<'_, PyAny>) -> PyResult<Op> {
    let op: String = object.extract()?;
    Ok(match &op[..] {
        "==" => Op::Equal,
        "!=" => Op::Different,
        "<" => Op::Less,
        "<=" => Op::LessOrEqual,
        ">" => Op::Greater,
        ">=" => Op::GreaterOrEqual,
        _ => return Err(PyValueError::new_err(format!("Unsupported where operator '{op}'"))),
    })
}

/// A formula from tuples such as `("+", ("column", "A"), ("number", 2))`.
fn read_formula(tuple: Bound<'_, PyAny>) -> PyResult<Vec<Term>> {
    // Each function comes with its numbers behind it, the last one first, and so everything is in reverse.
    let (mut left, mut terms) = (vec![tuple], Vec::new());
    while let Some(next) = left.pop() {
        let tuple = next.cast_into::<PyTuple>().map_err(|_| no_test())?;
        let kind: String = part(&tuple, 0)?.extract().map_err(|_| no_test())?;
        let term = match &kind[..] {
            "column" => Term::Column(read_subject(&part(&tuple, 1)?)?),
            "element" | "each" => Term::Column(read_subject(tuple.as_any())?),
            "number" => match read_literal(&part(&tuple, 1)?)? {
                Literal::Integer(number) => Term::Whole(number),
                Literal::Real(number) => Term::Real(number),
                _ => return Err(no_test()),
            },
            name => {
                let function = Function::named(name).ok_or_else(no_test)?;
                if tuple.len() != 1 + function.takes() {
                    return Err(no_test());
                }
                left.extend(tuple.iter().skip(1));
                Term::Call(function)
            }
        };
        terms.push(term);
    }
    terms.reverse();
    Ok(terms)
}

fn read_literal(object: &Bound<'_, PyAny>) -> PyResult<Literal> {
    if object.is_none() {
        return Ok(Literal::Null);
    }
    // A bool is an int in Python.
    if let Ok(value) = object.extract::<bool>() {
        return Ok(Literal::Bool(value));
    }
    if object.is_instance_of::<PyInt>() {
        // Larger numbers are beyond every column.
        let limit = if object.lt(0)? { i128::MIN } else { i128::MAX };
        return Ok(Literal::Integer(object.extract().unwrap_or(limit)));
    }
    if object.is_instance_of::<PyFloat>() {
        return Ok(Literal::Real(object.extract()?));
    }
    match object.extract::<String>() {
        Ok(text) => Ok(Literal::Text(text.into_bytes())),
        Err(_) => Err(PyTypeError::new_err(format!(
            "where compares with numbers and text, and not with {}",
            object.repr()?
        ))),
    }
}

impl Table {
    /// A table in a file that is open.
    pub fn of(fits: Fits, name: &str, which: Which, hdu: i64) -> Table {
        Table {
            held: Held::new(fits, name),
            which,
            hdu,
        }
    }

    fn table(&self, fits: &Fits) -> bolide_base::Result<Arc<tables::Table>> {
        fits.table(fits.number_of_table(&self.which)?)
    }

    /// Make something of the table as it is now, without Python.
    fn with<T: Hash + Send>(
        &self,
        py: Python<'_>,
        mut work: impl FnMut(&Fits, &tables::Table) -> bolide_base::Result<T> + Send,
    ) -> PyResult<T> {
        let work = |fits: &Fits| work(fits, &*self.table(fits)?);
        away(py, || self.held.make("the table is closed", work))
    }

    /// The columns on a GPU, which gets some of the rows while threads read the next ones. The result is None if this
    /// is no GPU, if the table is too small, or if anything goes wrong. Then the usual way does it, or finds out what
    /// is wrong.
    fn bring<'py>(&self, request: &Request<'_>, device: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(fits) = self.held.last().filter(|_| request.test.is_none()) else {
            return Ok(None);
        };
        let Ok(table) = self.table(&fits) else {
            return Ok(None);
        };
        let reader = fits.reader(&table, pool::available());
        let parts = table
            .find(request.columns)
            .and_then(|wanted| Ok((reader.parts(request.choice(&table), &wanted)?, wanted)));
        let Ok((Some(parts), wanted)) = parts else {
            return Ok(None);
        };
        let (rows, kinds) = (parts.rows(), parts.kinds());
        let of_row = |(dtype, shape): &(DType, Vec<usize>)| dtype.size() * shape[1..].iter().product::<usize>();
        let of_row: Vec<_> = kinds.iter().map(of_row).collect();
        let bytes = rows * of_row.iter().sum::<usize>();
        if bytes < gpu::LEAST {
            return Ok(None);
        }
        let Some(mut gpu) = Gpu::for_bytes(device, bytes)? else {
            return Ok(None);
        };
        let at_once = gpu.rows_at_once(rows, &of_row);
        if at_once == 0 {
            return Ok(None);
        }
        let made = gpu.bring_rows(rows, at_once, &kinds, |rows, out| parts.read(rows, out))?;
        let (Ok(made), false) = (made, fits.has_changed()) else {
            return Ok(None);
        };
        gpu.finish()?;
        let found = PyDict::new(device.py());
        for (index, tensor) in wanted.into_iter().zip(made) {
            found.set_item(&table.columns[index].name, tensor)?;
        }
        Ok(Some(found))
    }
}

#[pymethods]
impl Table {
    #[new]
    #[pyo3(signature = (path, hdu=None))]
    fn new(py: Python<'_>, path: &str, hdu: Option<Which>) -> PyResult<Table> {
        let (fits, number) = from_file(py, path, |fits| {
            let number = match &hdu {
                Some(hdu) => fits.number_of_table(hdu)?,
                None => fits
                    .first_table()?
                    .ok_or_else(|| Error::File("the file has no table".into()))?,
            };
            fits.table(number)?;
            Ok((fits.clone(), number))
        })?;
        Ok(Table::of(fits, path, hdu.unwrap_or(Which::Number(number)), number))
    }

    #[getter]
    fn num_rows(&self, py: Python<'_>) -> PyResult<usize> {
        self.with(py, |_, table| Ok(table.rows))
    }

    /// Bytes from one row to the next.
    #[getter]
    fn row_bytes(&self, py: Python<'_>) -> PyResult<usize> {
        self.with(py, |_, table| Ok(table.row))
    }

    /// The names of all columns.
    #[getter]
    fn columns(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.with(py, |_, table| {
            Ok(table.columns.iter().map(|column| column.name.clone()).collect())
        })
    }

    /// The header. That of a compressed table says what it would without the compression.
    fn header_text(&self, py: Python<'_>) -> PyResult<String> {
        self.with(py, |fits, table| match &table.packed {
            Some(packed) => Ok(cards::whole_text(packed.plain.header.cards())),
            None => {
                let hdu = fits.hdu(fits.number_of_table(&self.which)?, "read_table")?;
                Ok(cards::whole_text(hdu.header.cards()))
            }
        })
    }

    /// `(st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns)` of the file, or None if it is in memory.
    #[getter]
    fn version(&self, py: Python<'_>) -> PyResult<Option<VersionTuple>> {
        // Also if the file has no such table any more.
        let version = |fits: &Fits| Ok(version_tuple(fits.version()));
        away(py, || self.held.make("the table is closed", version))
    }

    /// The columns with these names, or all, as a dict. An entry is a tensor, or for a column with arrays of different
    /// lengths a pair of tensors: all values, and where those of each row begin and the last ones end. The values are
    /// on the `device`, and these places never are.
    #[pyo3(signature = (
        columns=None, start=0, stop=None, *, rows=None, r#where=None, nulls=true, strip=true, device=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn read<'py>(
        &self,
        py: Python<'py>,
        columns: Option<Vec<String>>,
        start: usize,
        stop: Option<usize>,
        rows: Option<&Bound<'py, PyAny>>,
        r#where: Option<&Bound<'py, PyTuple>>,
        nulls: bool,
        strip: bool,
        device: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let terms = Terms {
            strips: strip,
            sees_missing: nulls,
            encoding: None,
        };
        let request = Request::new(&columns, start, stop, rows, r#where, terms)?;
        if let Some(device) = device
            && let Some(found) = self.bring(&request, device)?
        {
            return Ok(found);
        }
        let found = self.with(py, |fits, table| {
            let wanted = table.find(request.columns)?;
            let reader = fits.reader(table, pool::available());
            let (_, values) = request.read(&reader, &wanted)?;
            let names = wanted.iter().map(|&index| table.columns[index].name.clone());
            Ok(names.zip(values).collect::<Vec<_>>())
        })?;
        let give_there = |array: Array| match device {
            Some(device) => array.into_torch_on(device),
            None => give(py, array),
        };
        let out = PyDict::new(py);
        for (name, values) in found {
            match values {
                Values::Same(array) => out.set_item(name, give_there(array)?)?,
                Values::Ragged { values, offsets } => {
                    out.set_item(name, (give_there(values)?, give(py, offsets)?))?;
                }
            }
        }
        Ok(out)
    }

    /// The same for Arrow: an object that `pyarrow.record_batch` takes. With an `encoding` of "ascii", "utf-8" or
    /// "latin-1", text becomes strings, or stays bytes if one of them is wrong in this encoding. A `where` that
    /// compares such text raises `UnicodeError`. With `nulls`, numbers that stand for missing values become nulls.
    #[pyo3(signature = (
        columns=None, start=0, stop=None, *, rows=None, r#where=None, nulls=true, strip=true, encoding=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn read_arrow<'py>(
        &self,
        py: Python<'py>,
        columns: Option<Vec<String>>,
        start: usize,
        stop: Option<usize>,
        rows: Option<&Bound<'py, PyAny>>,
        r#where: Option<&Bound<'py, PyTuple>>,
        nulls: bool,
        strip: bool,
        encoding: Option<&str>,
    ) -> PyResult<Batch> {
        let encoding = encoding.map(encoding_of).transpose()?;
        let terms = Terms {
            strips: strip,
            sees_missing: nulls,
            encoding,
        };
        let request = Request::new(&columns, start, stop, rows, r#where, terms)?;
        let wishes = Wishes {
            text: encoding,
            strips: strip,
            sees_missing: nulls,
        };
        let batch = self.with(py, |fits, table| {
            let wanted = table.find(request.columns)?;
            let threads = pool::available();
            let reader = fits.reader(table, threads);
            let (rows, values) = request.read(&reader, &wanted)?;
            let columns = wanted.iter().map(|&index| &table.columns[index]).zip(values);
            let columns = columns.map(|(column, values)| arrow::column(column, values, rows, wishes, threads));
            Ok(Column::rows(columns.collect::<bolide_base::Result<_>>()?, rows))
        })?;
        Ok(Batch::new(batch))
    }

    /// The numbers of the rows for which `where` holds.
    #[pyo3(signature = (r#where, start=0, stop=None, *, rows=None, nulls=true, strip=true))]
    #[allow(clippy::too_many_arguments)]
    fn find<'py>(
        &self,
        py: Python<'py>,
        r#where: &Bound<'py, PyTuple>,
        start: usize,
        stop: Option<usize>,
        rows: Option<&Bound<'py, PyAny>>,
        nulls: bool,
        strip: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let terms = Terms {
            strips: strip,
            sees_missing: nulls,
            encoding: None,
        };
        let request = Request::new(&None, start, stop, rows, Some(r#where), terms)?;
        let rows = self.with(py, |fits, table| {
            let reader = fits.reader(table, pool::available());
            let choice = request.choice(table);
            match &request.test {
                Some(test) => row_numbers(&reader.matches(choice, &Plan::new(table, test, request.terms)?)?),
                None => Err(Error::Internal("there is no test".into())),
            }
        })?;
        give(py, rows)
    }

    fn close(&self) {
        self.held.close();
    }

    #[getter]
    fn closed(&self) -> bool {
        self.held.is_closed()
    }
}
