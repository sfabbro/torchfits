//! Statistics of tensors whose numbers do not all count the same.
//!
//! The rows are the last axis, and the weights are a tensor of the same shape. One that is not finite or not greater
//! than 0 does not count, and nothing that is not finite or not to `keep`. Without weights, all others count the same.

use bolide_base::python::View;
use bolide_base::{Array, DType, Numbers, Result};
use pyo3::prelude::*;

use super::{into_tensor, is_for_parts, of_rows, with_some};
use crate::statistics::Real;
use crate::weighted::Weighted;

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(weighted_clipped_medians, module)?)?;
    module.add_function(wrap_pyfunction!(weighted_deviations, module)?)?;
    module.add_function(wrap_pyfunction!(weighted_quantiles, module)?)
}

/// A tensor, the weights of its numbers, and which of them are to keep.
struct Given {
    view: View,
    weights: Option<View>,
    keep: Option<View>,
}

impl Given {
    /// It is None if we cannot work with all of them.
    fn of(
        tensor: &Bound<'_, PyAny>,
        weights: Option<&Bound<'_, PyAny>>,
        keep: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Option<Given>> {
        let Some((view, keep)) = with_some(tensor, keep)? else {
            return Ok(None);
        };
        let weights = weights.map(View::of).transpose()?;
        let fits = weights
            .as_ref()
            .is_none_or(|weights| !weights.is_swapped() && weights.is_contiguous() && weights.shape() == view.shape());
        Ok(fits.then_some(Given { view, weights, keep }))
    }

    fn type_of_weights(&self) -> DType {
        self.weights.as_ref().map_or(DType::Float32, View::dtype)
    }

    /// What `of_row` says about each row: one number, or one for each of so many `parts`, which are one more axis in
    /// front.
    fn of_rows<T: Real, W: Real>(
        &self,
        parts: Option<usize>,
        of_row: impl Fn(usize, Weighted<'_, T, W>) -> Vec<T> + Sync,
    ) -> Result<Option<Array>> {
        let weights = self.weights.as_ref().map(View::numbers::<W>).transpose()?;
        let found = of_rows::<T, 1>(&self.view, self.keep.as_ref(), parts, |i, row| {
            let weights = weights.map(|weights| &weights[i * row.len()..][..row.len()]);
            let found = of_row(i, Weighted::new(row, weights));
            found.into_iter().map(|number| [number]).collect()
        })?;
        Ok(found.and_then(|mut found| found.pop()))
    }
}

/// For each of these parts of the sum of all weights in a row: the first number, in rising order, at which the sum of
/// the weights reaches it (see [`Weighted::quantiles`]). The answer has one more axis in front for the parts, and one
/// number in each row.
#[pyfunction]
#[pyo3(signature = (tensor, weights, parts, keep=None))]
fn weighted_quantiles<'py>(
    tensor: &Bound<'py, PyAny>,
    weights: Option<&Bound<'py, PyAny>>,
    parts: Vec<f64>,
    keep: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(given) = Given::of(tensor, weights, keep)? else {
        return Ok(None);
    };
    let found = tensor.py().detach(|| {
        for_reals!(given.view.dtype(), T => for_reals!(given.type_of_weights(), W => {
            given.of_rows::<T, W>(Some(parts.len()), |_, row| row.quantiles(&parts))
        }))
    })?;
    into_tensor(tensor.py(), found)
}

/// The deviation of each row from its number in `centres`, a tensor of the same type that [`is_for_parts`]: the square
/// root of the mean of the squares of the distances (see [`Weighted::deviation`]). There is one number in each row.
#[pyfunction]
#[pyo3(signature = (tensor, weights, centres, keep=None))]
fn weighted_deviations<'py>(
    tensor: &Bound<'py, PyAny>,
    weights: Option<&Bound<'py, PyAny>>,
    centres: &Bound<'py, PyAny>,
    keep: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let (Some(given), centres) = (Given::of(tensor, weights, keep)?, View::of(centres)?) else {
        return Ok(None);
    };
    let rows = given
        .view
        .shape()
        .split_last()
        .map_or(1, |(_, lead)| lead.iter().product());
    let fits = centres.count() == rows && is_for_parts(&given.view, &centres);
    if !fits || centres.dtype() != given.view.dtype() {
        return Ok(None);
    }
    let found = tensor.py().detach(|| {
        for_reals!(given.view.dtype(), T => for_reals!(given.type_of_weights(), W => {
            let centres = centres.numbers::<T>()?;
            given.of_rows::<T, W>(None, |i, row| vec![row.deviation(centres[i])])
        }))
    })?;
    into_tensor(tensor.py(), found)
}

/// The median of each row after some passes that take out what is more than `limit` deviations away from it (see
/// [`Weighted::clipped_median`]). There is one number in each row.
#[pyfunction]
#[pyo3(signature = (tensor, weights, limit, passes, keep=None))]
fn weighted_clipped_medians<'py>(
    tensor: &Bound<'py, PyAny>,
    weights: Option<&Bound<'py, PyAny>>,
    limit: f64,
    passes: usize,
    keep: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(given) = Given::of(tensor, weights, keep)? else {
        return Ok(None);
    };
    let found = tensor.py().detach(|| {
        for_reals!(given.view.dtype(), T => for_reals!(given.type_of_weights(), W => {
            given.of_rows::<T, W>(None, |_, row| vec![row.clipped_median(limit, passes)])
        }))
    })?;
    into_tensor(tensor.py(), found)
}
