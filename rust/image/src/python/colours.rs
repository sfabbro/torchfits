//! Images for a screen, out of tensors.

use bolide_base::python::View;
use bolide_base::{Array, DType, Error, Result, pool};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use super::{into_tensor, into_tuple, of_rows, threads_for, with_some};
use crate::colours::{self, Lupton, Mix};
use crate::contrast;
use crate::statistics::Real;

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(lupton_rgb, module)?)?;
    module.add_function(wrap_pyfunction!(mixed_rgb, module)?)?;
    module.add_function(wrap_pyfunction!(zscale, module)?)
}

/// The limits between which a screen shows each row best, which is the last axis (see [`contrast::zscale`]): two
/// tensors with one number in each row. What is not finite or not to `keep` does not count.
#[pyfunction]
#[pyo3(signature = (tensor, contrast, samples, keep=None))]
fn zscale<'py>(
    tensor: &Bound<'py, PyAny>,
    contrast: f64,
    samples: usize,
    keep: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyTuple>>> {
    let Some((view, keep)) = with_some(tensor, keep)? else {
        return Ok(None);
    };
    let found = tensor.py().detach(|| {
        for_reals!(view.dtype(), T => of_rows::<T, 2>(&view, keep.as_ref(), None, |_, row| {
            vec![contrast::zscale(row, contrast, samples)]
        }))
    })?;
    into_tuple(tensor.py(), found)
}

/// The colours of three bands of the same shape and type after Lupton et al. (see [`Lupton`]), as a tensor with one
/// more axis at the end for red, green and blue. They are computed in 64 bits, and have the type of the bands.
#[pyfunction]
fn lupton_rgb<'py>(
    red: &Bound<'py, PyAny>,
    green: &Bound<'py, PyAny>,
    blue: &Bound<'py, PyAny>,
    q: f64,
    stretch: f64,
    minimum: f64,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    fn of_type<T: Real>(bands: &[View; 3], minimum: f64, how: Lupton) -> Result<Array> {
        let shape: Vec<usize> = bands[0].shape().iter().copied().chain([3]).collect();
        let mut out = Array::new(T::DTYPE, &shape)?;
        let [red, green, blue] = bands;
        let bands = [red.numbers::<T>()?, green.numbers()?, blue.numbers()?];
        colours::lupton(bands, minimum, how, out.numbers_mut());
        Ok(out)
    }
    let bands = [View::of(red)?, View::of(green)?, View::of(blue)?];
    if !are_alike(&bands) {
        return Ok(None);
    }
    let how = Lupton { q, stretch };
    let out = red
        .py()
        .detach(|| for_reals!(bands[0].dtype(), T => of_type::<T>(&bands, minimum, how).map(Some)))?;
    into_tensor(red.py(), out)
}

fn are_alike(bands: &[View]) -> bool {
    bands.iter().all(|band| {
        let is_like_first = band.shape() == bands[0].shape() && band.dtype() == bands[0].dtype();
        is_like_first && !band.is_swapped() && band.is_contiguous()
    })
}

/// Images for a screen out of several bands (see [`colours::mix`]), as a tensor of `float32` with the axes images,
/// rows, columns, and red, green and blue. The bands are `float32` as well: either one tensor for each of them with the
/// axes images, rows and columns, or a single one that has the bands as second axis.
///
/// Each image has its own `stretches` (one number), `offsets` (three, for red, green and blue) and `factors` (three
/// times as many as there are bands).
#[pyfunction]
fn mixed_rgb<'py>(
    py: Python<'py>,
    bands: Vec<Bound<'py, PyAny>>,
    factors: Vec<f64>,
    offsets: Vec<f64>,
    stretches: Vec<f64>,
    q: f64,
    saturation: f64,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let views = bands.iter().map(View::of).collect::<PyResult<Vec<_>>>()?;
    let of_first = views.first().filter(|first| first.dtype() == DType::Float32);
    let Some(first) = of_first.filter(|_| are_alike(&views)) else {
        return Ok(None);
    };
    let (images, channels, rows, columns) = match (first.shape(), views.len()) {
        (&[images, rows, columns], channels) => (images, channels, rows, columns),
        (&[images, channels, rows, columns], 1) => (images, channels, rows, columns),
        _ => return Ok(None),
    };
    let wanted = [3 * channels * images, 3 * images, images];
    if [factors.len(), offsets.len(), stretches.len()] != wanted {
        return Err(Error::Argument("each image needs its own numbers".into()).into());
    }
    let out = py.detach(|| {
        let mut out = Array::new(DType::Float32, &[images, rows, columns, 3])?;
        let all = views.iter().map(View::numbers::<f32>).collect::<Result<Vec<_>>>()?;
        let size = rows * columns;
        if images * size > 0 {
            let images_out = out.numbers_mut::<f32>().chunks_exact_mut(3 * size).enumerate();
            pool::run_each(images_out.collect(), threads_for(images), |(i, out)| {
                let band = |c: usize| match &all[..] {
                    [one] => &one[(i * channels + c) * size..][..size],
                    several => &several[c][i * size..][..size],
                };
                let bands: Vec<&[f32]> = (0..channels).map(band).collect();
                let mix = Mix {
                    factors: &factors[3 * channels * i..][..3 * channels],
                    offsets: [0, 1, 2].map(|c| offsets[3 * i + c]),
                    how: Lupton {
                        q,
                        stretch: stretches[i],
                    },
                    saturation,
                };
                colours::mix(&bands, mix, out);
                Ok::<_, Error>(())
            })?;
        }
        Ok::<_, Error>(out)
    })?;
    into_tensor(py, Some(out))
}
