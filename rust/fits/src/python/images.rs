//! Images as tensors.

use std::cell::Cell;
use std::hash::Hash;
use std::sync::Arc;

use bolide_base::python::{self, Gpu, Library, View, gpu};
use bolide_base::steady::{self, steady, steady_by};
use bolide_base::{Array, DType, Error, intern, pool};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyInt, PyList, PyString, PyTuple, PyType};
use pyo3::wrap_pyfunction;
use torchfits_tiles::Image;

use super::headers::Headers;
use super::{VersionTuple, away, detached, from_file, from_files, raised, version_tuple};
use crate::images::{self, Cutouts};
use crate::stacks::{self, Hdus, Padded, Rows, Stack, Window};
use crate::{Fits, Held, Kind, Needs, Which};

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ImageReader>()?;
    module.add_function(wrap_pyfunction!(set_library, module)?)?;
    module.add_function(wrap_pyfunction!(read_image, module)?)?;
    module.add_function(wrap_pyfunction!(read_if_image, module)?)?;
    module.add_function(wrap_pyfunction!(read_image_and_header, module)?)?;
    module.add_function(wrap_pyfunction!(send, module)?)?;
    module.add_function(wrap_pyfunction!(read_window, module)?)?;
    module.add_function(wrap_pyfunction!(read_windows, module)?)?;
    module.add_function(wrap_pyfunction!(read_cutouts, module)?)?;
    module.add_function(wrap_pyfunction!(cut_if_there, module)?)?;
    module.add_function(wrap_pyfunction!(read_images, module)?)?;
    module.add_function(wrap_pyfunction!(bring_images, module)?)?;
    module.add_function(wrap_pyfunction!(read_stack, module)?)?;
    module.add_function(wrap_pyfunction!(read_padded, module)?)?;
    module.add_function(wrap_pyfunction!(read_hdus, module)?)?;
    module.add_function(wrap_pyfunction!(read_images_and_headers, module)?)
}

thread_local! {
    static LIBRARY: Cell<Library> = const { Cell::new(Library::PyTorch) };
}

/// Give the results of this thread to `torch`, `jax`, `numpy`, or with None to nobody. Returns what it was before.
#[pyfunction]
fn set_library(library: Library) -> Option<&'static str> {
    LIBRARY.replace(library).name()
}

/// Numbers for the library that this thread has chosen.
pub fn give(py: Python<'_>, array: Array) -> PyResult<Bound<'_, PyAny>> {
    array.into_python(py, LIBRARY.get())
}

type Objects<'py> = Vec<Bound<'py, PyAny>>;

/// A GPU gets the pixels of one image in parts of so many bytes, or more.
const LEAST_PART: usize = 2 << 20;

fn give_all(py: Python<'_>, arrays: Vec<Array>) -> PyResult<Objects<'_>> {
    arrays.into_iter().map(|array| give(py, array)).collect()
}

/// All pixels of an image. With `raw`, these are the numbers in the file, without BSCALE and BZERO. With `device`, they
/// are a tensor of PyTorch there.
#[pyfunction]
#[pyo3(signature = (filename, hdu, *, raw=false, device=None))]
fn read_image<'py>(
    py: Python<'py>,
    filename: &str,
    hdu: Which,
    raw: bool,
    device: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let open = || Fits::open_image_of(filename, &hdu, Needs::All);
    if let Some(device) = device {
        return read_on(device, raw, open)?.map_err(raised);
    }
    let array = from_files(py, || images::read_whole(&*open()?, raw, pool::available()))?;
    give(py, array)
}

/// All pixels of an image, on a device. The inner error is about the file, and the outer one about the device.
fn read_on<'py>(
    device: &Bound<'py, PyAny>,
    raw: bool,
    open: impl Fn() -> bolide_base::Result<Arc<Image>> + Sync,
) -> PyResult<bolide_base::Result<Bound<'py, PyAny>>> {
    let py = device.py();
    let image = match open_first(py, &open)? {
        Ok(image) => image,
        Err(error) => return Ok(Err(error)),
    };
    let bytes = images::bytes_of(&image, raw);
    if bytes >= gpu::LEAST
        && let Some(mut gpu) = Gpu::for_bytes(device, bytes)?
    {
        let made = bring(&mut gpu, &image, raw)?;
        gpu.finish()?;
        if !image.has_changed() {
            return Ok(made);
        }
    }
    read_through_memory(device, open, Some(image), |image| {
        images::read_whole(image, raw, pool::available())
    })
}

/// What is read on its way to a GPU cannot be made again so easily, so a file that changes meanwhile takes the longer
/// way through the memory of the processor, and so does what is too small for a GPU. `first` is what `open` has given
/// before.
fn read_through_memory<'py, T: Send>(
    device: &Bound<'py, PyAny>,
    open: impl Fn() -> bolide_base::Result<T> + Sync,
    mut first: Option<T>,
    read: impl Fn(&T) -> bolide_base::Result<Array> + Sync,
) -> PyResult<bolide_base::Result<Bound<'py, PyAny>>> {
    let work = || match first.take() {
        Some(first) => read(&first),
        None => read(&open()?),
    };
    match detached(device.py(), || steady(work))? {
        Ok(array) => array.into_torch_on(device).map(Ok),
        Err(error) => Ok(Err(error)),
    }
}

/// What is wrong, for somebody who only wants to know that there is nothing.
fn nothing() -> Error {
    Error::Argument(String::new())
}

/// Open something. If another program writes to the file meanwhile, that only matters if this fails, because whoever
/// reads what was opened finds that out.
fn open_first<T: Send>(
    py: Python<'_>,
    open: impl Fn() -> bolide_base::Result<T> + Send,
) -> PyResult<bolide_base::Result<T>> {
    detached(py, || steady_by(open, |_| 0))
}

/// The same for a GPU, which gets the first pixels while the next ones are read. They are complete when it has
/// finished.
fn bring<'py>(gpu: &mut Gpu<'py>, image: &Image, raw: bool) -> PyResult<bolide_base::Result<Bound<'py, PyAny>>> {
    let py = gpu.py();
    let (dtype, shape) = images::kind_of(image, raw);
    let most = (images::bytes_of(image, raw) / 4).clamp(LEAST_PART, gpu.piece());
    let parts = py.detach(|| images::parts(image, most / dtype.size()));
    let parts = match parts {
        Ok(parts) => parts,
        Err(error) => return Ok(Err(error)),
    };
    if parts.is_empty() {
        let array = py.detach(|| images::read_whole(image, raw, pool::available()));
        return match array {
            Ok(array) => gpu.send(dtype, shape, array.bytes()).map(Ok),
            Err(error) => Ok(Err(error)),
        };
    }
    let lengths = parts
        .iter()
        .map(|(_, sides)| dtype.size() * sides.iter().product::<usize>());
    gpu.bring(dtype, shape, lengths, |i, out| {
        images::read_part(image, raw, &parts[i], out)
    })
}

/// The same as `read_images`, on a GPU. It is None if the first one is so small that it takes less time to put many of
/// them into one tensor first, or if the device is no GPU.
#[pyfunction]
fn bring_images<'py>(
    paths: Vec<String>,
    hdu: Option<Which>,
    device: &Bound<'py, PyAny>,
) -> PyResult<Option<Objects<'py>>> {
    let (py, hdu) = (device.py(), hdu.as_ref());
    let open = |path: &str| images::open_or_first(path, hdu);
    let wrong = |path: &str, error: Error| raised(images::in_file(path, error));
    let Some(first) = paths.first() else {
        return Ok(None);
    };
    let of_first = open_first(py, || open(first))?.map_err(|error| wrong(first, error))?;
    let of_first = images::bytes_of(&of_first, false);
    if of_first < gpu::LEAST {
        return Ok(None);
    }
    let Some(mut gpu) = Gpu::for_bytes(device, of_first.saturating_mul(paths.len()))? else {
        return Ok(None);
    };
    let mut made = Vec::with_capacity(paths.len());
    for names in paths.chunks(stacks::OPEN) {
        let opened = away(py, || stacks::open_files(names, hdu))?;
        let mut at = 0;
        while at < names.len() {
            // Threads read several images side by side, if more than one of them goes into a piece.
            let is_short = |image: &&Arc<Image>| images::bytes_of(image, false) <= gpu.piece() / 2;
            let together = at..at + opened[at..].iter().take_while(is_short).count();
            if together.len() > 1 {
                let (names, opened) = (&names[together.clone()], &opened[together.clone()]);
                let kinds: Vec<_> = opened.iter().map(|image| images::kind_of(image, false)).collect();
                let tensors = gpu.bring_many(&kinds, |first, places| {
                    stacks::read_opened(&names[first..], hdu, &opened[first..], places)
                })?;
                if let Ok(tensors) = tensors {
                    made.extend(tensors);
                    at = together.end;
                    continue;
                }
            }
            // The same for the others, and to find out which one is wrong.
            for (path, image) in names[at..].iter().zip(&opened[at..]).take(together.len().max(1)) {
                let tensor = bring(&mut gpu, image, false)?;
                let tensor = if image.has_changed() {
                    let read = |image: &Arc<Image>| images::read_whole(image, false, pool::available());
                    read_through_memory(device, || open(path), None, read)?
                } else {
                    tensor
                };
                made.push(tensor.map_err(|error| wrong(path, error))?);
                at += 1;
            }
        }
    }
    gpu.finish()?;
    Ok(Some(made))
}

/// A tensor on a device. This is quicker than `tensor.to(device)` if the device is a GPU and the tensor is large and
/// has its numbers in the memory of the processor, without gaps between them. All others go the way of PyTorch, for
/// example those that are sparse, or that want gradients.
#[pyfunction]
fn send<'py>(tensor: &Bound<'py, PyAny>, device: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(view) = View::of(tensor)
        && let Ok(bytes) = view.native_bytes()
        && bytes.len() >= gpu::LEAST
        && let Some(mut gpu) = Gpu::for_bytes(device, bytes.len())?
    {
        let made = gpu.send(view.dtype(), view.shape(), bytes)?;
        gpu.finish()?;
        return Ok(made);
    }
    tensor.call_method1("to", (device,))
}

/// The same, or None if there is no image to read, whatever the reason. With None or "auto" for `hdu`, it is the HDU
/// that `first_with_data` finds. Only the path of a file on disk will do for `filename`.
#[pyfunction]
#[pyo3(signature = (filename, hdu, *, raw=false, device=None))]
fn read_if_image<'py>(
    filename: &Bound<'py, PyAny>,
    hdu: &Bound<'py, PyAny>,
    raw: bool,
    device: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Ok(name) = filename.cast_exact::<PyString>().map(|name| name.to_str()) else {
        return Ok(None);
    };
    let (name, py) = (name?, filename.py());
    let Some(which) = which_or_first(hdu) else {
        return Ok(None);
    };
    let open = || images::open_if_there(name, which.as_ref()).ok_or_else(nothing);
    if let Some(device) = device {
        return read_on(device, raw, || Ok(open()?.2)).map(bolide_base::Result::ok);
    }
    let read = || images::read_whole(&open()?.2, raw, pool::available());
    let array = detached(py, || steady(read))?.ok();
    array.map(|array| give(py, array)).transpose()
}

/// The same with the header, an object of `header` with cards of `card`. There is nothing for a compressed image either,
/// because it can be quicker to keep its pixels.
#[pyfunction]
fn read_image_and_header<'py>(
    filename: &Bound<'py, PyAny>,
    hdu: &Bound<'py, PyAny>,
    header: &Bound<'py, PyType>,
    card: &Bound<'py, PyType>,
) -> PyResult<Option<(Bound<'py, PyAny>, Bound<'py, PyAny>)>> {
    let Ok(name) = filename.cast_exact::<PyString>().map(|name| name.to_str()) else {
        return Ok(None);
    };
    let (name, py) = (name?, filename.py());
    let Some(which) = which_or_first(hdu) else {
        return Ok(None);
    };
    let read = || {
        let (fits, number, image) = images::open_if_there(name, which.as_ref()).ok_or_else(nothing)?;
        let hdu = fits.hdu(number, "read_header")?;
        if hdu.kind != Kind::Image {
            return Err(nothing());
        }
        let array = fits.ask(&image, |image| images::read_whole(image, false, pool::available()))?;
        Ok((fits, hdu, array))
    };
    let Ok((fits, hdu, array)) = detached(py, || steady(read))? else {
        return Ok(None);
    };
    Ok(Some((give(py, array)?, Headers::new(header, card).of(&fits, &hdu)?)))
}

/// The HDU that an object names. The inner value is None if that is the first one with data, for None or "auto", and
/// the outer one if this is no name.
fn which_or_first(hdu: &Bound<'_, PyAny>) -> Option<Option<Which>> {
    if hdu.is_none() {
        return Some(None);
    }
    match which(hdu)? {
        Which::Name(name) if name.trim().eq_ignore_ascii_case("auto") => Some(None),
        which => Some(Some(which)),
    }
}

/// The HDU that an object names, if it is nothing but a number, a string, or one of each.
fn which(hdu: &Bound<'_, PyAny>) -> Option<Which> {
    let is_number = |object: &Bound<'_, PyAny>| object.is_exact_instance_of::<PyInt>();
    let is_text = |object: &Bound<'_, PyAny>| object.is_exact_instance_of::<PyString>();
    let is_pair = |pair: &Bound<'_, PyTuple>| {
        let (name, version) = (pair.get_item(0), pair.get_item(1));
        pair.len() == 2 && name.is_ok_and(|name| is_text(&name)) && version.is_ok_and(|version| is_number(&version))
    };
    let is_usual = is_number(hdu) || is_text(hdu) || hdu.cast_exact().is_ok_and(is_pair);
    is_usual.then(|| hdu.extract().ok()).flatten()
}

/// An integer that is nothing else.
pub(super) fn integer(object: &Bound<'_, PyAny>) -> Option<i64> {
    object.cast_exact::<PyInt>().ok()?.extract().ok()
}

/// Two integers in a tuple.
fn pair(object: &Bound<'_, PyAny>) -> Option<[i64; 2]> {
    let pair = object.cast_exact::<PyTuple>().ok().filter(|pair| pair.len() == 2)?;
    let number = |place: usize| integer(&*pair.get_borrowed_item(place).ok()?);
    Some([number(0)?, number(1)?])
}

/// The pixels from (x1, y1) to (x2, y2), without the last row and column, or as many of them as the image has.
#[pyfunction]
fn read_window<'py>(
    py: Python<'py>,
    filename: &str,
    hdu: Which,
    x1: i64,
    y1: i64,
    x2: i64,
    y2: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let array = from_files(py, || {
        let (corners, size) = (&[x1, y1], [x2.saturating_sub(x1), y2.saturating_sub(y1)]);
        let image = images::open_with_two_axes(filename, &hdu, Needs::Boxes { corners, size })?;
        images::read_window(&image, [x1, y1, x2, y2])
    })?;
    give(py, array)
}

/// The same for windows of many images, which are read at the same time. Each is a name, an HDU and four numbers. It is
/// None if one of them cannot be read, whatever the reason.
#[pyfunction]
fn read_windows(
    py: Python<'_>,
    windows: Vec<(String, Which, i64, i64, i64, i64)>,
) -> PyResult<Option<Vec<Bound<'_, PyAny>>>> {
    let window = |(name, hdu, x1, y1, x2, y2)| -> Window { (name, hdu, [x1, y1, x2, y2]) };
    let windows: Vec<_> = windows.into_iter().map(window).collect();
    let arrays = detached(py, || stacks::read_windows(&windows))?.ok();
    arrays.map(|arrays| give_all(py, arrays)).transpose()
}

/// The first column and row of each cutout.
enum Corners {
    Tensor(View),
    List(Vec<[i64; 2]>),
}

impl Corners {
    /// They are a tensor (n, 2) or a list.
    fn of(object: &Bound<'_, PyAny>) -> PyResult<Corners> {
        match Corners::of_list(object) {
            Some(list) => Ok(Corners::List(list)),
            None => View::of(object).map(Corners::Tensor),
        }
    }

    /// A list with nothing but tuples of two integers. To make a tensor of a short one takes longer than to read a
    /// small cutout.
    fn of_list(object: &Bound<'_, PyAny>) -> Option<Vec<[i64; 2]>> {
        let list = object.cast_exact::<PyList>().ok()?;
        list.iter().map(|corner| pair(&corner)).collect()
    }

    /// Column and row, one corner after the other.
    fn numbers(&self) -> bolide_base::Result<&[i64]> {
        match self {
            Corners::Tensor(tensor) => match *tensor.shape() {
                [_, 2] => tensor.numbers(),
                _ => Err(Error::Argument(format!(
                    "corners have the shape {:?}, and not (n, 2)",
                    tensor.shape()
                ))),
            },
            Corners::List(corners) => Ok(corners.as_flattened()),
        }
    }
}

/// Cutouts of an image: a new array, or what [`steady::filled`] says about the memory that they are in.
type Made = (Option<Array>, Option<u64>);
type Work<'a> = dyn FnMut(Arc<Image>) -> bolide_base::Result<Made> + Send + 'a;

/// What a caller wants to have cut out. See [`Corners`].
#[derive(Clone, Copy)]
struct Request<'a, 'py> {
    corners: &'a Bound<'py, PyAny>,
    width: i64,
    height: i64,
    out: Option<&'a Bound<'py, PyAny>>,
    threads: usize,
}

impl<'py> Request<'_, 'py> {
    /// The cutouts on a device. `open` gives the image, and gets to know what they need of it.
    fn read_on(
        self,
        device: &Bound<'py, PyAny>,
        open: impl Fn(Needs) -> bolide_base::Result<Arc<Image>> + Sync,
    ) -> PyResult<Bound<'py, PyAny>> {
        if self.out.is_some() {
            return Err(PyValueError::new_err("cutouts go into `out` or to a device, not both"));
        }
        let corners = Corners::of(self.corners)?;
        let (width, height) = (self.width, self.height);
        let cut = || {
            let corners = corners.numbers()?;
            let size = [width, height];
            Cutouts::new(open(Needs::Boxes { corners, size })?, corners, width, height)
        };
        bring_cutouts(device, self.threads, cut)?.map_err(raised)
    }

    /// Fills `out` and returns None, or returns a new tensor (n, ..., height, width), also when `out` has a type that
    /// the pixels have to be cast to. `with` gives the image to the work, and gets to know what that needs of it.
    fn read(
        self,
        with: impl FnOnce(Needs, &mut Work) -> bolide_base::Result<Made> + Send,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let py = self.corners.py();
        let corners = Corners::of(self.corners)?;
        let mut out = self.out.map(|out| View::of_argument(out, "out")).transpose()?;
        let (width, height) = (self.width, self.height);
        let threads = if self.threads > 0 {
            self.threads
        } else {
            pool::available()
        };
        let mut work = |image| {
            let cutouts = Cutouts::new(image, corners.numbers()?, width, height)?;
            let new = || cutouts.read(threads).map(|array| (Some(array), None));
            let Some(out) = &mut out else { return new() };
            if out.shape() != cutouts.shape {
                return Err(Error::Argument(format!(
                    "out has the shape {}, but the cutouts have {}",
                    text(out.shape()),
                    text(&cutouts.shape)
                )));
            }
            let Some(to) = cutouts.type_for(out.dtype()) else {
                return new();
            };
            let out = out.bytes_mut()?;
            cutouts.read_into(to, out, threads)?;
            Ok((None, steady::filled(out)))
        };
        let size = [width, height];
        let needs = corners.numbers();
        let needs = needs.map_or(Needs::Some, |corners| Needs::Boxes { corners, size });
        let (array, _) = away(py, || with(needs, &mut work))?;
        array.map(|array| give(py, array)).transpose()
    }
}

/// Cutouts on a device, which gets the first ones while the next ones are read. `cut` finds out where they are. The
/// errors are as those of [`read_on`].
fn bring_cutouts<'py>(
    device: &Bound<'py, PyAny>,
    threads: usize,
    cut: impl Fn() -> bolide_base::Result<Cutouts> + Sync,
) -> PyResult<bolide_base::Result<Bound<'py, PyAny>>> {
    let threads = if threads > 0 { threads } else { pool::available() };
    let cutouts = match open_first(device.py(), &cut)? {
        Ok(cutouts) => cutouts,
        Err(error) => return Ok(Err(error)),
    };
    let (to, shape) = (cutouts.values(), &cutouts.shape);
    let (dtype, count) = (images::dtype(to), shape[0]);
    let of_one = dtype.size() * shape[1..].iter().product::<usize>();
    let bytes = of_one * count;
    if bytes >= gpu::LEAST
        && of_one <= gpu::PIECE
        && let Some(mut gpu) = Gpu::for_bytes(device, bytes)?
    {
        let each = (bytes / 4).clamp(gpu::PIECE, gpu.piece()) / of_one;
        let some = |i: usize| i * each..count.min((i + 1) * each);
        let lengths = (0..count.div_ceil(each)).map(|i| some(i).len() * of_one);
        let made = gpu.bring(dtype, shape, lengths, |i, out| {
            cutouts.read_some(some(i), to, out, threads)
        })?;
        gpu.finish()?;
        if !cutouts.image.has_changed() {
            return Ok(made);
        }
    }
    read_through_memory(device, cut, Some(cutouts), |cutouts| cutouts.read(threads))
}

/// A shape as Python writes it.
fn text(shape: &[usize]) -> String {
    let sides: Vec<_> = shape.iter().map(ToString::to_string).collect();
    format!("({})", sides.join(", "))
}

/// Cutouts of one size from an image. See `Request`. With `device`, they are a new tensor of PyTorch there.
#[pyfunction]
#[pyo3(signature = (filename, hdu, corners, width, height, out=None, threads=0, device=None))]
#[allow(clippy::too_many_arguments)]
fn read_cutouts<'py>(
    filename: &str,
    hdu: Which,
    corners: &Bound<'py, PyAny>,
    width: i64,
    height: i64,
    out: Option<&Bound<'py, PyAny>>,
    threads: usize,
    device: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let request = Request {
        corners,
        width,
        height,
        out,
        threads,
    };
    let open = |needs: Needs| images::open_with_two_axes(filename, &hdu, needs);
    if let Some(device) = device {
        return request.read_on(device, open).map(Some);
    }
    request.read(|needs, work| steady(|| work(open(needs)?)))
}

/// Cutouts from an image in a file on disk, or None if there are none or anything is not as usual, whatever the reason.
/// `corners` is a list of tuples (x, y), and `size` is one number or a tuple (height, width).
#[pyfunction]
#[pyo3(signature = (filename, hdu, corners, size, threads=None, device=None))]
fn cut_if_there<'py>(
    filename: &Bound<'py, PyAny>,
    hdu: &Bound<'py, PyAny>,
    corners: &Bound<'py, PyAny>,
    size: &Bound<'py, PyAny>,
    threads: Option<&Bound<'py, PyAny>>,
    device: Option<&Bound<'py, PyAny>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let py = filename.py();
    let asked = || {
        let path = if filename.is_exact_instance_of::<PyString>() {
            filename.clone()
        } else {
            filename.call_method0(intern!(py, "__fspath__")).ok()?
        };
        let name = path.cast_into_exact::<PyString>().ok()?;
        let size = integer(size).map_or_else(|| pair(size), |side| Some([side; 2]))?;
        let [height, width] = Some(size).filter(|size| size.iter().all(|&side| side > 0))?;
        let threads = match threads {
            None => 0,
            Some(threads) => usize::try_from(integer(threads)?).ok()?,
        };
        let threads = if threads > 0 { threads } else { pool::available() };
        Some((name, which(hdu)?, Corners::of_list(corners)?, width, height, threads))
    };
    let Some((name, hdu, corners, width, height, threads)) = asked() else {
        return Ok(None);
    };
    let name = name.to_str()?;
    let cut = || images::cutouts_if_there(name, &hdu, corners.as_flattened(), width, height).ok_or_else(nothing);
    if let Some(device) = device {
        return bring_cutouts(device, threads, cut).map(bolide_base::Result::ok);
    }
    let array = detached(py, || steady(|| cut()?.read(threads)))?.ok();
    array.map(|array| give(py, array)).transpose()
}

/// The images in the same HDU of many files, or with None the one with data in each, as `first_with_data` finds it.
#[pyfunction]
fn read_images(py: Python<'_>, paths: Vec<String>, hdu: Option<Which>) -> PyResult<Vec<Bound<'_, PyAny>>> {
    let arrays = away(py, || stacks::read_files(&paths, hdu.as_ref()))?;
    give_all(py, arrays)
}

/// The images in the same HDU of many files as one tensor, whose first axis goes through the files. With a list for
/// `hdu`, the second one goes through the HDUs. It is None if the images do not all have the same type and shape, or if
/// one of them has no pixels or cannot be read, whatever the reason.
///
/// `room` can make the tensor for them, for example in shared memory, out of the shape and the name of the type. With
/// None it leaves that to us. With `apart`, there is no such tensor, but a list with one for each file, and these can
/// have different types and shapes. To PyTorch, each of them has memory of its own.
///
/// With `rows`, a pair (start, stop), only these come of the first axis of each image, or as many of them as there are.
#[pyfunction]
#[pyo3(signature = (paths, hdu, room=None, *, apart=false, rows=None))]
fn read_stack<'py>(
    py: Python<'py>,
    paths: Vec<String>,
    hdu: Hdus,
    room: Option<&Bound<'py, PyAny>>,
    apart: bool,
    rows: Option<(usize, usize)>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let rows = rows.map(|(start, stop)| -> Rows { [start, stop] });
    if apart {
        let Some(arrays) = detached(py, || stacks::read_apart(&paths, &hdu, rows))? else {
            return Ok(None);
        };
        return Ok(Some(give_all(py, arrays)?.into_pyobject(py)?.into_any()));
    }
    let Some(stack) = detached(py, || Stack::of(&paths, &hdu, rows))? else {
        return Ok(None);
    };
    if let Some((made, mut view)) = python::room_for(py, room, stack.dtype(), &stack.shape())? {
        let out = view.bytes_mut()?;
        return Ok(py.detach(|| stack.read_into(out)).is_ok().then_some(made));
    }
    match py.detach(|| stack.read()) {
        Ok(array) => give(py, array).map(Some),
        Err(_) => Ok(None),
    }
}

/// A tensor, one that marks what is there in it, and the shape of that for each file.
type PaddedObjects<'py> = (Bound<'py, PyAny>, Option<Bound<'py, PyAny>>, Vec<Bound<'py, PyTuple>>);

/// The same for images of different sizes. Each file has as much room in the tensor as the largest one needs, and there
/// are zeros behind the pixels of the others. With `marks`, a second tensor has True where there is a pixel. The last
/// thing is the shape of what was read from each file.
#[pyfunction]
#[pyo3(signature = (paths, hdu, room=None, *, marks=false))]
fn read_padded<'py>(
    py: Python<'py>,
    paths: Vec<String>,
    hdu: Hdus,
    room: Option<&Bound<'py, PyAny>>,
    marks: bool,
) -> PyResult<Option<PaddedObjects<'py>>> {
    let Some(padded) = detached(py, || Padded::of(&paths, &hdu))? else {
        return Ok(None);
    };
    let fill = |dtype: DType, work: &(dyn Fn(&mut [u8]) -> bolide_base::Result<()> + Sync)| {
        if let Some((made, mut view)) = python::room_for(py, room, dtype, &padded.shape())? {
            let out = view.bytes_mut()?;
            return Ok(py.detach(|| work(out)).is_ok().then_some(made));
        }
        let mut array = Array::new(dtype, &padded.shape()).map_err(raised)?;
        let is_done = py.detach(|| work(array.bytes_mut())).is_ok();
        is_done.then(|| give(py, array)).transpose()
    };
    let Some(images) = fill(padded.dtype(), &|out| padded.read_into(out))? else {
        return Ok(None);
    };
    let marked = if marks {
        fill(DType::Bool, &|out| padded.mark_into(out))?
    } else {
        None
    };
    let shapes = padded.shapes().map(|shape| PyTuple::new(py, shape));
    Ok(Some((images, marked, shapes.collect::<PyResult<_>>()?)))
}

/// The images in some HDUs of one version of a file.
#[pyfunction]
fn read_hdus<'py>(py: Python<'py>, path: &str, hdus: Vec<Which>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let arrays = from_file(py, path, |fits| images::read_hdus(fits, path, &hdus, false))?;
    give_all(py, arrays)
}

/// The same with the headers of these HDUs, as objects of `header`.
#[pyfunction]
#[pyo3(signature = (path, hdus, header, card, *, raw=false))]
fn read_images_and_headers<'py>(
    py: Python<'py>,
    path: &str,
    hdus: Vec<Which>,
    header: &Bound<'py, PyType>,
    card: &Bound<'py, PyType>,
    raw: bool,
) -> PyResult<(Objects<'py>, Objects<'py>)> {
    let (fits, arrays, hdus) = from_file(py, path, |fits| {
        let arrays = images::read_hdus(fits, path, &hdus, raw)?;
        let hdus = hdus.iter().map(|hdu| fits.hdu(fits.number(hdu)?, "read_header"));
        let hdus = hdus.collect::<bolide_base::Result<Vec<_>>>()?;
        Ok((fits.clone(), arrays, hdus))
    })?;
    let headers = Headers::new(header, card);
    let headers = hdus.iter().map(|hdu| headers.of(&fits, hdu));
    Ok((give_all(py, arrays)?, headers.collect::<PyResult<_>>()?))
}

/// What an image that somebody has closed answers.
const CLOSED: &str = "the image is closed";

/// An image for somebody who reads many parts of it. If another program writes to the file, the next call sees that.
///
/// With `shares`, it uses what other readers have found out about the file, and they use what this one does.
#[pyclass(frozen, module = "torchfits._native")]
struct ImageReader {
    held: Held,
    path: String,
    /// Whoever asked for a name gets the image that has this name now.
    which: Which,
    /// The number of its HDU when it was opened.
    #[pyo3(get)]
    hdu: i64,
    /// The height and the width when it was opened.
    first: [usize; 2],
}

impl ImageReader {
    /// Make something of the image as it is now, and make it again if another program writes to the file meanwhile.
    fn with<T: Hash>(&self, mut work: impl FnMut(Arc<Image>) -> bolide_base::Result<T>) -> bolide_base::Result<T> {
        // Each request looks at the file when it is done, unless that was unpacked. If nobody has written to it until
        // then, nobody had before, and one question to the system is enough.
        let last = self.held.last().and_then(|fits| self.image_of(&fits).ok());
        let mut last = last.filter(|image| image.file().is_some());
        steady(|| match last.take() {
            Some(image) => work(image),
            None => work(self.image()?),
        })
    }

    fn image(&self) -> bolide_base::Result<Arc<Image>> {
        let changed = |error: Error| {
            let what = "was truncated or changed after it was opened";
            Error::File(format!("{} {what}: {error}", self.path))
        };
        let fits = self.held.now().map_err(changed)?;
        let fits = fits.ok_or_else(|| Error::File(CLOSED.into()))?;
        self.image_of(&fits).map_err(changed)
    }

    fn image_of(&self, fits: &Fits) -> bolide_base::Result<Arc<Image>> {
        fits.image(fits.number(&self.which)?)
    }

    /// The height and the width that the image has now. If nobody can say that, whoever reads it learns why.
    fn size(&self, py: Python<'_>) -> [usize; 2] {
        let size = |fits: &Fits| size_of(&*self.image_of(fits)?);
        away(py, || self.held.make("", size)).unwrap_or(self.first)
    }
}

fn size_of(image: &Image) -> bolide_base::Result<[usize; 2]> {
    let axes = images::check_axes(image)?;
    let shape = &image.layout().grid.shape;
    Ok([shape[axes - 2], shape[axes - 1]])
}

#[pymethods]
impl ImageReader {
    #[new]
    #[pyo3(signature = (filename, hdu=Which::Number(0), shares=false))]
    fn new(py: Python<'_>, filename: &str, hdu: Which, shares: bool) -> PyResult<ImageReader> {
        let open = || {
            let mut fits = Fits::open(filename)?;
            let number = fits.make(|fits| fits.number(&hdu))?;
            if !shares {
                fits = fits.for_many_parts();
            }
            let image = fits.image(number)?;
            image.rest();
            Ok(ImageReader {
                first: size_of(&image)?,
                held: Held::new(fits, filename),
                path: filename.to_owned(),
                which: hdu.clone(),
                hdu: number,
            })
        };
        open_first(py, open)?.map_err(raised)
    }

    #[getter]
    fn height(&self, py: Python<'_>) -> usize {
        self.size(py)[0]
    }

    #[getter]
    fn width(&self, py: Python<'_>) -> usize {
        self.size(py)[1]
    }

    /// `(st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns)` of the file, or None if it is in memory.
    fn version(&self, py: Python<'_>) -> PyResult<Option<VersionTuple>> {
        let version = |fits: &Fits| Ok(version_tuple(fits.version()));
        away(py, || self.held.make(CLOSED, version))
    }

    /// As the function `read_window`.
    fn read<'py>(&self, py: Python<'py>, x1: i64, y1: i64, x2: i64, y2: i64) -> PyResult<Bound<'py, PyAny>> {
        let array = away(py, || self.with(|image| images::read_window(&image, [x1, y1, x2, y2])))?;
        give(py, array)
    }

    /// As the function `read_cutouts`.
    #[pyo3(signature = (corners, width, height, out=None, threads=0, device=None))]
    #[allow(clippy::too_many_arguments)]
    fn read_cutouts<'py>(
        &self,
        corners: &Bound<'py, PyAny>,
        width: i64,
        height: i64,
        out: Option<&Bound<'py, PyAny>>,
        threads: usize,
        device: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let request = Request {
            corners,
            width,
            height,
            out,
            threads,
        };
        let Some(device) = device else {
            return request.read(|_, work| self.with(work));
        };
        request.read_on(device, |_| self.image()).map(Some)
    }

    fn close(&self) {
        self.held.close();
    }
}
