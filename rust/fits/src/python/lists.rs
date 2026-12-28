//! Numbers from lists of Python, and from lists of tensors.

use bolide_base::python::{self, Library, View};
use bolide_base::{Array, DType, Error, pool, stores};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyFloat, PyInt, PyList};
use pyo3::wrap_pyfunction;

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(copy_tensors, module)?)?;
    module.add_function(wrap_pyfunction!(join_tensors, module)?)?;
    module.add_function(wrap_pyfunction!(mark_sizes, module)?)?;
    module.add_function(wrap_pyfunction!(numbers_of_list, module)?)?;
    module.add_function(wrap_pyfunction!(pad_tensors, module)?)?;
    module.add_function(wrap_pyfunction!(split_tensor, module)?)?;
    module.add_function(wrap_pyfunction!(stack_tensors, module)?)?;
    module.add_function(wrap_pyfunction!(take_rows, module)?)
}

/// Copies of tensors for PyTorch. It is a `ValueError` if one has gaps, or its bytes in the other order. They lie in
/// memory that is used again, because the first use of new memory takes longer than the copy.
#[pyfunction]
fn copy_tensors<'py>(py: Python<'py>, tensors: Vec<Bound<'py, PyAny>>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    const PART: usize = 256 << 10;
    let views = tensors.iter().map(View::of).collect::<PyResult<Vec<_>>>()?;
    let copies = py.detach(|| {
        let copies = views.iter().map(|view| Array::new(view.dtype(), view.shape()));
        let mut copies = copies.collect::<Result<Vec<_>, _>>()?;
        let mut parts = Vec::new();
        for (copy, view) in copies.iter_mut().zip(&views) {
            let (out, from) = (copy.bytes_mut(), view.native_bytes()?);
            let is_long = stores::pays(out);
            parts.extend(out.chunks_mut(PART).zip(from.chunks(PART)).map(|part| (is_long, part)));
        }
        pool::run_each(parts, usize::MAX, |(is_long, (out, mut from))| {
            if is_long {
                stores::fill(out, |block| {
                    let (now, later) = from.split_at(block.len());
                    block.copy_from_slice(now);
                    from = later;
                });
            } else {
                out.copy_from_slice(from);
            }
            Ok::<_, Error>(())
        })?;
        Ok::<_, Error>(copies)
    })?;
    copies
        .into_iter()
        .map(|copy| copy.into_python(py, Library::PyTorch))
        .collect()
}

/// The numbers of all tensors in a list as one tensor of PyTorch, and where each of them begins and the last one ends,
/// for `library`. It is None if they cannot become one without a look at each: see `bolide_base::python::join`.
#[pyfunction]
fn join_tensors<'py>(
    tensors: &Bound<'py, PyList>,
    library: Library,
) -> PyResult<Option<(Bound<'py, PyAny>, Bound<'py, PyAny>)>> {
    let py = tensors.py();
    let Some((values, starts)) = python::join(tensors)? else {
        return Ok(None);
    };
    Ok(Some((
        values.into_python(py, Library::PyTorch)?,
        starts.into_python(py, library)?,
    )))
}

/// Rows of a tensor of PyTorch, from `first` on, as tensors with memory of their own. It is None if there is any reason
/// to ask PyTorch: see `bolide_base::python::split`.
#[pyfunction]
fn split_tensor<'py>(
    tensor: &Bound<'py, PyAny>,
    first: usize,
    count: usize,
) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    python::split(tensor, first, count)
}

/// Tensors of PyTorch with the same type and shape as the rows of a new one, in memory that is used again. `room` can
/// make the new one, out of the shape and the name of the type. It is None if there is any reason to ask `torch.stack`:
/// see `bolide_base::python::stack`.
#[pyfunction]
#[pyo3(signature = (tensors, room=None))]
fn stack_tensors<'py>(
    tensors: &Bound<'py, PyList>,
    room: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    python::stack(tensors, room)
}

/// The same for tensors of different sizes. Each has as much room as the largest one needs, and behind it comes the
/// number in `gap`, a tensor of the same type and the shape (1,), or 0.
#[pyfunction]
#[pyo3(signature = (tensors, gap=None, room=None))]
fn pad_tensors<'py>(
    tensors: &Bound<'py, PyList>,
    gap: Option<&Bound<'py, PyAny>>,
    room: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    python::pad(tensors, gap, room)
}

/// A tensor of PyTorch with rooms of this shape, one for each of the sizes. It has True for the first so many numbers
/// along each axis of a room, and False behind them.
#[pyfunction]
#[pyo3(signature = (sizes, shape, room=None))]
fn mark_sizes<'py>(
    py: Python<'py>,
    sizes: Vec<Vec<usize>>,
    shape: Vec<usize>,
    room: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    python::mark(py, &sizes, &shape, room)
}

/// Some rows of a table, whose columns are tensors of PyTorch, in memory that is used again. `parts` has the columns of
/// each part of the table, one after the other, and `rows` is a list or a tensor of `int64`. It is None if there is any
/// reason to ask PyTorch: see `bolide_base::python::take`.
#[pyfunction]
fn take_rows<'py>(
    parts: Vec<Vec<Bound<'py, PyAny>>>,
    rows: &Bound<'py, PyAny>,
) -> PyResult<Option<Vec<Bound<'py, PyAny>>>> {
    python::take(&parts, rows)
}

/// The numbers of a list, for `library`: floats, integers that have room in 64 bits, or truth values. It is None if the
/// list is empty, and if it has anything else or more than one kind of these.
#[pyfunction]
fn numbers_of_list<'py>(
    py: Python<'py>,
    list: &Bound<'py, PyList>,
    library: Library,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(first) = list.iter().next() else {
        return Ok(None);
    };
    let array = if first.is_exact_instance_of::<PyFloat>() {
        collect(list, DType::Float64, |item| {
            Some(item.cast_exact::<PyFloat>().ok()?.value().to_ne_bytes())
        })
    } else if first.is_exact_instance_of::<PyInt>() {
        collect(list, DType::Int64, |item| {
            Some(item.cast_exact::<PyInt>().ok()?.extract::<i64>().ok()?.to_ne_bytes())
        })
    } else {
        collect(list, DType::Bool, |item| {
            Some([u8::from(item.cast_exact::<PyBool>().ok()?.is_true())])
        })
    };
    array?.map(|array| array.into_python(py, library)).transpose()
}

fn collect<const N: usize>(
    list: &Bound<'_, PyList>,
    dtype: DType,
    read: impl Fn(&Bound<'_, PyAny>) -> Option<[u8; N]>,
) -> PyResult<Option<Array>> {
    let mut array = Array::new(dtype, &[list.len()])?;
    let room = array.bytes_mut().as_chunks_mut().0;
    if room.len() != list.len() {
        return Ok(None);
    }
    for (item, room) in list.iter().zip(room) {
        let Some(number) = read(&item) else { return Ok(None) };
        *room = number;
    }
    Ok(Some(array))
}
