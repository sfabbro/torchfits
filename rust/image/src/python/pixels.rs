//! What becomes of each number of a tensor by itself.

use bolide_base::python::View;
use bolide_base::{Array, DType, Error, Numbers, Result};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt};

use super::{in_parts, into_tensor, is_for_parts, with_keep, with_some};
use crate::clip;
use crate::pixels::{self, Back, Flags, Line};
use crate::statistics::{Number, Partial, Real};
use crate::stretch::{self, Curve};

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(inverse_variances, module)?)?;
    module.add_function(wrap_pyfunction!(kept_or, module)?)?;
    module.add_function(wrap_pyfunction!(scaled, module)?)?;
    module.add_function(wrap_pyfunction!(scaled_back, module)?)?;
    module.add_function(wrap_pyfunction!(scaled_ivar, module)?)?;
    module.add_function(wrap_pyfunction!(sigmas, module)?)?;
    module.add_function(wrap_pyfunction!(stretched, module)?)?;
    module.add_function(wrap_pyfunction!(stretched_ivar, module)?)?;
    module.add_function(wrap_pyfunction!(valid, module)?)?;
    module.add_function(wrap_pyfunction!(with_noise, module)?)?;
    module.add_function(wrap_pyfunction!(without_flags, module)?)
}

impl Curve {
    fn named(name: &str, factor: f64, norm: f64, least: f64) -> Result<Curve> {
        Ok(match name {
            "arcsinh" => Curve::Arcsinh { factor, norm },
            "log" => Curve::Log { factor, least, norm },
            "power" => Curve::Power { factor, norm },
            "root" => Curve::Root,
            "sinh" => Curve::Sinh { factor, norm },
            other => return Err(Error::Argument(format!("there is no curve {other:?}"))),
        })
    }
}

/// A tensor of `float32` after a [`Curve`]: `arcsinh`, `log`, `power`, `root` or `sinh`. The numbers for the curve are
/// those that it has. What is not finite or not to `keep` becomes NaN.
#[pyfunction]
#[pyo3(signature = (tensor, curve, factor=1.0, norm=1.0, least=0.0, *, keep=None))]
fn stretched<'py>(
    tensor: &Bound<'py, PyAny>,
    curve: &str,
    factor: f64,
    norm: f64,
    least: f64,
    keep: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let curve = Curve::named(curve, factor, norm, least)?;
    let some = with_some(tensor, keep)?;
    let Some((view, keep)) = some.filter(|(view, _)| view.dtype() == DType::Float32) else {
        return Ok(None);
    };
    let out = tensor.py().detach(|| {
        in_parts(&view, keep.as_ref(), 1, |_, numbers, out| {
            stretch::stretch(numbers, out, curve)
        })
    })?;
    into_tensor(tensor.py(), Some(out))
}

/// The inverse variances `ivar` of a tensor after [`stretched`] (see [`stretch::stretch_inverse_variances`]). Both are
/// `float32`.
#[pyfunction]
#[pyo3(signature = (tensor, ivar, curve, factor=1.0, norm=1.0, least=0.0, *, keep=None))]
fn stretched_ivar<'py>(
    tensor: &Bound<'py, PyAny>,
    ivar: &Bound<'py, PyAny>,
    curve: &str,
    factor: f64,
    norm: f64,
    least: f64,
    keep: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let curve = Curve::named(curve, factor, norm, least)?;
    let Some((view, ivar, keep)) = with_ivar(tensor, ivar, keep)? else {
        return Ok(None);
    };
    if view.dtype() != DType::Float32 || ivar.dtype() != DType::Float32 {
        return Ok(None);
    }
    let out = tensor.py().detach(|| {
        let variances = ivar.numbers()?;
        in_parts(&view, keep.as_ref(), 1, |_, numbers, out| {
            stretch::stretch_inverse_variances(numbers, variances, out, curve);
        })
    })?;
    into_tensor(tensor.py(), Some(out))
}

/// The inverse variances `ivar` of a tensor that is multiplied by something, where `square` is one over the square of
/// it: a number, or a tensor that [`is_for_parts`]. For what is not finite or not to `keep`, they are 0.
#[pyfunction]
#[pyo3(signature = (tensor, ivar, square, *, keep=None))]
fn scaled_ivar<'py>(
    tensor: &Bound<'py, PyAny>,
    ivar: &Bound<'py, PyAny>,
    square: &Bound<'py, PyAny>,
    keep: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    fn of_type<T: Number, W: Real>(view: &View, ivar: &View, squares: &[f64], keep: Option<&View>) -> Result<Array> {
        let variances = ivar.numbers::<W>()?;
        in_parts(view, keep, squares.len(), |i, numbers: Partial<'_, T>, out| {
            let variances = &variances[i * numbers.len()..][..numbers.len()];
            pixels::scale_inverse_variances(numbers, variances, out, squares[i]);
        })
    }
    let Some((view, ivar, keep)) = with_ivar(tensor, ivar, keep)? else {
        return Ok(None);
    };
    let Some(squares) = for_parts(&view, square)? else {
        return Ok(None);
    };
    let out = tensor.py().detach(|| {
        for_reals!(view.dtype(), T => for_reals!(ivar.dtype(), W => {
            of_type::<T, W>(&view, &ivar, &squares, keep.as_ref()).map(Some)
        }))
    })?;
    into_tensor(tensor.py(), out)
}

/// A tensor, its inverse variances, and which numbers are to `keep`, if we can work with all of them.
fn with_ivar(
    tensor: &Bound<'_, PyAny>,
    ivar: &Bound<'_, PyAny>,
    keep: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<(View, View, Option<View>)>> {
    let Some((view, keep)) = with_some(tensor, keep)? else {
        return Ok(None);
    };
    let ivar = View::of(ivar)?;
    let fits = !ivar.is_swapped() && ivar.is_contiguous() && ivar.shape() == view.shape();
    Ok(fits.then_some((view, ivar, keep)))
}

/// One number for all of a tensor, or one for each part of it (see [`is_for_parts`]). None stands for something else.
fn for_parts(view: &View, given: &Bound<'_, PyAny>) -> PyResult<Option<Vec<f64>>> {
    if given.is_instance_of::<PyFloat>() || given.is_instance_of::<PyInt>() {
        return Ok(Some(vec![given.extract()?]));
    }
    let given = View::of(given)?;
    if !is_for_parts(view, &given) {
        return Ok(None);
    }
    Ok(match given.dtype() {
        DType::Float32 => Some(given.numbers::<f32>()?.iter().map(|&x| x.into()).collect()),
        DType::Float64 => Some(given.numbers::<f64>()?.to_vec()),
        _ => None,
    })
}

/// `(tensor - offset) / scale`, after the numbers are brought between `least` and `most` (see [`Line`]). What is not
/// finite or not to `keep` becomes NaN. Each of the four is a tensor of the same type that [`is_for_parts`].
#[pyfunction]
#[pyo3(signature = (tensor, *, offset=None, scale=None, least=None, most=None, keep=None))]
fn scaled<'py>(
    tensor: &Bound<'py, PyAny>,
    offset: Option<&Bound<'py, PyAny>>,
    scale: Option<&Bound<'py, PyAny>>,
    least: Option<&Bound<'py, PyAny>>,
    most: Option<&Bound<'py, PyAny>>,
    keep: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    fn of_type<T: Real>(view: &View, keep: Option<&View>, line: &[Option<View>; 4]) -> Result<Array> {
        let mut values = Vec::new();
        for (value, nothing) in line.iter().zip([f64::NEG_INFINITY, f64::INFINITY, 0.0, 1.0]) {
            let some = value.as_ref().map(View::numbers::<T>).transpose()?;
            values.push(some.map_or_else(|| vec![T::of(nothing)], <[T]>::to_vec));
        }
        let count = values.iter().map(Vec::len).max().unwrap_or(1);
        in_parts(view, keep, count, |part, numbers, out| {
            let [least, most, offset, scale] = [0, 1, 2, 3].map(|n| {
                let values: &[T] = &values[n];
                *values.get(part).unwrap_or(&values[0])
            });
            let limits = [least, most];
            pixels::scale(numbers, out, Line { limits, offset, scale });
        })
    }
    let Some((view, keep)) = with_some(tensor, keep)? else {
        return Ok(None);
    };
    let mut line = [None, None, None, None];
    for (value, given) in line.iter_mut().zip([least, most, offset, scale]) {
        *value = given.map(View::of).transpose()?;
    }
    let mut given = line.iter().flatten();
    let counts = given.clone().map(Numbers::count).filter(|&count| count != 1);
    let are_as_many = counts.clone().all(|count| Some(count) == counts.clone().next());
    if !are_as_many || !given.all(|value| value.dtype() == view.dtype() && is_for_parts(&view, value)) {
        return Ok(None);
    }
    let out = tensor
        .py()
        .detach(|| for_reals!(view.dtype(), T => of_type::<T>(&view, keep.as_ref(), &line).map(Some)))?;
    into_tensor(tensor.py(), out)
}

/// `tensor * scale + offset`, the way back from [`scaled`], and also from integers of a file to the numbers that they
/// stand for. Both are numbers, or tensors that [`is_for_parts`]. What is not to `keep` becomes NaN, and so does the
/// integer `none`, and if it `is_strict`, everything that is not finite.
///
/// It is computed in the type of the answer: `float64` if it is `wide`, or for a tensor of `float64` or `int64`, and
/// `float32` otherwise.
#[pyfunction]
#[pyo3(signature = (tensor, scale, offset, *, none=None, keep=None, is_strict=true, wide=false))]
fn scaled_back<'py>(
    tensor: &Bound<'py, PyAny>,
    scale: &Bound<'py, PyAny>,
    offset: &Bound<'py, PyAny>,
    none: Option<i64>,
    keep: Option<&Bound<'py, PyAny>>,
    is_strict: bool,
    wide: bool,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some((view, keep)) = with_some(tensor, keep)? else {
        return Ok(None);
    };
    let (Some(scale), Some(offset)) = (for_parts(&view, scale)?, for_parts(&view, offset)?) else {
        return Ok(None);
    };
    let count = scale.len().max(offset.len());
    let keep = keep.as_ref();
    let line = |i: usize| [&scale, &offset].map(|values| *values.get(i).unwrap_or(&values[0]));
    if [&scale, &offset]
        .iter()
        .any(|values| ![1, count].contains(&values.len()))
    {
        return Ok(None);
    }
    macro_rules! back {
        ($type:ty, $answer:ty, $none:expr) => {
            in_parts(&view, keep, count, |i, numbers, out: &mut [$answer]| {
                let [scale, offset] = line(i).map(<$answer>::of);
                let none: Option<$type> = $none;
                pixels::scale_back(
                    numbers,
                    out,
                    Back {
                        scale,
                        offset,
                        none,
                        is_strict,
                    },
                );
            })
            .map(Some)
        };
    }
    macro_rules! of_types {
        ($($dtype:ident = $type:ty),*) => {
            tensor.py().detach(|| match view.dtype() {
                $(DType::$dtype if wide => back!($type, f64, none.and_then(|none| none.try_into().ok())),
                DType::$dtype => back!($type, f32, none.and_then(|none| none.try_into().ok())),)*
                DType::Int64 => back!(i64, f64, none),
                DType::Float32 if none.is_none() && wide => back!(f32, f64, None),
                DType::Float32 if none.is_none() => back!(f32, f32, None),
                DType::Float64 if none.is_none() => back!(f64, f64, None),
                _ => Ok(None),
            })
        };
    }
    let out = of_types!(
        UInt8 = u8,
        Int8 = i8,
        UInt16 = u16,
        Int16 = i16,
        UInt32 = u32,
        Int32 = i32
    )?;
    into_tensor(tensor.py(), out)
}

/// Which numbers are finite, greater than `above`, and to `keep`, as a tensor of truth values.
#[pyfunction]
#[pyo3(signature = (tensor, above=None, *, keep=None))]
fn valid<'py>(
    tensor: &Bound<'py, PyAny>,
    above: Option<f64>,
    keep: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    fn of_type<T: Real>(view: &View, above: Option<f64>, keep: Option<&View>) -> Result<Array> {
        let mut out = Array::new(DType::Bool, view.shape())?;
        let numbers = Partial::new(view.numbers::<T>()?, keep.map(View::bytes).transpose()?);
        pixels::mark(numbers, above.map(T::of), out.bytes_mut());
        Ok(out)
    }
    let Some((view, keep)) = with_some(tensor, keep)? else {
        return Ok(None);
    };
    let keep = keep.as_ref();
    let out = tensor
        .py()
        .detach(|| for_reals!(view.dtype(), T => of_type::<T>(&view, above, keep).map(Some)))?;
    into_tensor(tensor.py(), out)
}

/// Which integers have none of the `bad` bits and all of the `good` ones, as a tensor of truth values. The bits are
/// those of the type that the tensor has.
#[pyfunction]
fn without_flags<'py>(tensor: &Bound<'py, PyAny>, bad: u64, good: u64) -> PyResult<Option<Bound<'py, PyAny>>> {
    fn of_type<T: Flags>(view: &View, bad: u64, good: u64) -> Result<Array> {
        let mut out = Array::new(DType::Bool, view.shape())?;
        pixels::mark_flags(view.numbers::<T>()?, bad, good, out.bytes_mut());
        Ok(out)
    }
    let Some((view, _)) = with_some(tensor, None)? else {
        return Ok(None);
    };
    macro_rules! of_types {
        ($($dtype:ident = $type:ty),*) => {
            tensor.py().detach(|| match view.dtype() {
                $(DType::$dtype => of_type::<$type>(&view, bad, good).map(Some),)*
                _ => Ok(None),
            })
        };
    }
    let out = of_types!(
        UInt8 = u8,
        Int8 = i8,
        UInt16 = u16,
        Int16 = i16,
        UInt32 = u32,
        Int32 = i32,
        UInt64 = u64,
        Int64 = i64
    )?;
    into_tensor(tensor.py(), out)
}

/// The inverse variances for a tensor of variances, or if they `are_sigmas`, of their square roots. For one that is not
/// finite and greater than 0, it is 0.
#[pyfunction]
fn inverse_variances<'py>(tensor: &Bound<'py, PyAny>, are_sigmas: bool) -> PyResult<Option<Bound<'py, PyAny>>> {
    fn of_type<T: Real>(view: &View, are_sigmas: bool) -> Result<Array> {
        in_parts(view, None, 1, |_, numbers: Partial<'_, T>, out| {
            pixels::inverse_variances(numbers.numbers, are_sigmas, out);
        })
    }
    let Some((view, _)) = with_some(tensor, None)? else {
        return Ok(None);
    };
    let out = tensor
        .py()
        .detach(|| for_reals!(view.dtype(), T => of_type::<T>(&view, are_sigmas).map(Some)))?;
    into_tensor(tensor.py(), out)
}

/// The square roots of a tensor of variances, or if they `are_inverse`, of one over them. For one that is not finite
/// and greater than 0, it is infinity.
#[pyfunction]
fn sigmas<'py>(tensor: &Bound<'py, PyAny>, are_inverse: bool) -> PyResult<Option<Bound<'py, PyAny>>> {
    fn of_type<T: Real>(view: &View, are_inverse: bool) -> Result<Array> {
        in_parts(view, None, 1, |_, numbers: Partial<'_, T>, out| {
            pixels::sigmas(numbers.numbers, are_inverse, out);
        })
    }
    let Some((view, _)) = with_some(tensor, None)? else {
        return Ok(None);
    };
    let out = tensor
        .py()
        .detach(|| for_reals!(view.dtype(), T => of_type::<T>(&view, are_inverse).map(Some)))?;
    into_tensor(tensor.py(), out)
}

/// A tensor with noise as large as its inverse variances `ivar` say (see [`pixels::add_noise`]). The noise for a
/// variance of 1 is given, and all three have the same shape and type. What is not to `keep` stays as it is.
#[pyfunction]
#[pyo3(signature = (tensor, ivar, noise, scale, *, keep=None))]
fn with_noise<'py>(
    tensor: &Bound<'py, PyAny>,
    ivar: &Bound<'py, PyAny>,
    noise: &Bound<'py, PyAny>,
    scale: f64,
    keep: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let (Some((view, ivar, keep)), Some((_, noise, _))) =
        (with_ivar(tensor, ivar, keep)?, with_ivar(tensor, noise, None)?)
    else {
        return Ok(None);
    };
    if ivar.dtype() != view.dtype() || noise.dtype() != view.dtype() {
        return Ok(None);
    }
    let out = tensor.py().detach(|| {
        for_reals!(view.dtype(), T => {
            let (variances, noise) = (ivar.numbers::<T>()?, noise.numbers::<T>()?);
            in_parts(&view, keep.as_ref(), 1, |_, numbers, out| {
                pixels::add_noise(numbers, variances, noise, T::of(scale), out);
            })
            .map(Some)
        })
    })?;
    into_tensor(tensor.py(), out)
}

/// The numbers of a tensor that are to `keep`, and those of `fill` in place of the others (see [`is_for_parts`]).
#[pyfunction]
fn kept_or<'py>(
    tensor: &Bound<'py, PyAny>,
    keep: &Bound<'py, PyAny>,
    fill: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    fn of_type<T: Real>(view: &View, keep: &View, fill: &View) -> Result<Array> {
        let (keep, fill) = (keep.bytes()?, fill.numbers::<T>()?);
        in_parts(view, None, fill.len(), |i, numbers, out| {
            let size = numbers.len();
            clip::or_else(numbers.numbers, &keep[i * size..][..size], fill[i], out);
        })
    }
    let Some((view, keep)) = with_keep(tensor, keep)? else {
        return Ok(None);
    };
    let fill = View::of(fill)?;
    if fill.dtype() != view.dtype() || !is_for_parts(&view, &fill) {
        return Ok(None);
    }
    let out = tensor
        .py()
        .detach(|| for_reals!(view.dtype(), T => of_type::<T>(&view, &keep, &fill).map(Some)))?;
    into_tensor(tensor.py(), out)
}
