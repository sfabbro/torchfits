//! Pixels of images: whole ones, and parts of one.

use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use bolide_base::{Array, DType, Error, Result, pool, stores};
use torchfits_tiles::Image;
use torchfits_tiles::numbers::Type;

use crate::{Fits, Needs, Which, about, names};

/// The type of the numbers that a caller gets for those of an image.
pub fn dtype(to: Type) -> DType {
    match to {
        Type::U8 => DType::UInt8,
        Type::I8 => DType::Int8,
        Type::U16 => DType::UInt16,
        Type::I16 => DType::Int16,
        Type::U32 => DType::UInt32,
        Type::I32 => DType::Int32,
        Type::U64 => DType::UInt64,
        Type::I64 => DType::Int64,
        Type::F32 => DType::Float32,
        Type::F64 => DType::Float64,
    }
}

/// The type of the values of an image, or with `is_raw` that of the numbers in the file, without BSCALE and BZERO.
pub(crate) fn type_of(image: &Image, is_raw: bool) -> Type {
    let layout = image.layout();
    if is_raw { layout.kind.into() } else { layout.values }
}

/// With this, an error about the pixels of an image begins.
const ABOUT_PIXELS: &str = "Error reading image data of HDU ";

/// The beginning of such an error, with the number of the HDU and the name of the file, unless that is in memory.
pub(crate) fn about_pixels(hdu: impl std::fmt::Display, path: Option<&Path>) -> String {
    let path = path.map(|path| format!(" in {}", path.display()));
    format!("{ABOUT_PIXELS}{hdu}{}", path.unwrap_or_default())
}

/// What an error says about tiles that nobody can unpack.
pub(crate) const DAMAGED: &str = "compressed tile data is truncated or corrupt";

/// Why the pixels of an image could not be read, for somebody who reads thousands of files.
pub(crate) fn failed(image: &Image, error: &torchfits_tiles::Error) -> Error {
    let layout = image.layout();
    let about = about_pixels(layout.hdu, image.disk().path());
    if layout.is_compressed {
        Error::File(format!("{about}: {DAMAGED}: {error}"))
    } else {
        Error::File(format!("{about}: {error}"))
    }
}

/// The same error with the name of its file in front, if it does not say that by itself.
pub(crate) fn in_file(name: &str, error: Error) -> Error {
    let is_there = error.text().starts_with(ABOUT_PIXELS) && error.text().contains(name);
    if is_there {
        error
    } else {
        error.at(format_args!("Error reading {name}"))
    }
}

/// All pixels of an image.
pub fn read_whole(image: &Image, is_raw: bool, threads: usize) -> Result<Array> {
    read_one_of(1, image, is_raw, threads)
}

/// The same for one of so many images that somebody reads one after the other.
pub(crate) fn read_one_of(count: usize, image: &Image, is_raw: bool, threads: usize) -> Result<Array> {
    let (to, shape) = (type_of(image, is_raw), &image.layout().grid.shape);
    let place = image.place(to, is_raw).unwrap_or(0);
    let mut array = Array::for_bytes_at(place, dtype(to), shape)?;
    let (start, is_long) = (vec![0; shape.len()], stores::pays_for_each(array.bytes_mut(), count));
    image
        .read_with(to, is_raw, &start, shape, threads, is_long, array.bytes_mut())
        .map_err(|error| failed(image, &error))?;
    Ok(array)
}

/// What somebody gets who reads an image: the type and the shape of its numbers.
pub fn kind_of(image: &Image, is_raw: bool) -> (DType, &[usize]) {
    (dtype(type_of(image, is_raw)), &image.layout().grid.shape)
}

/// The size of all of them.
pub fn bytes_of(image: &Image, is_raw: bool) -> usize {
    let (dtype, shape) = kind_of(image, is_raw);
    dtype.size() * shape.iter().product::<usize>()
}

/// An image in parts of up to so many pixels, for [`read_part`]. There are none if it takes less time to read all of it
/// at once.
pub fn parts(image: &Image, most: usize) -> Result<Vec<(Vec<i64>, Vec<usize>)>> {
    // From a disk, a part of a long image comes more slowly than all of it.
    let is_near = image.is_near().map_err(|error| failed(image, &error))?;
    Ok(if is_near {
        image.layout().grid.parts(most)
    } else {
        Vec::new()
    })
}

/// Read one of these [`parts`] into `out`, which has room for it and for nothing else.
pub fn read_part(image: &Image, is_raw: bool, (start, shape): &(Vec<i64>, Vec<usize>), out: &mut [u8]) -> Result<()> {
    let (to, threads) = (type_of(image, is_raw), pool::available());
    let done = image.read_with(to, is_raw, start, shape, threads, false, out);
    done.map_err(|error| failed(image, &error))
}

/// The pixels from the corner `(x, y)` to the one before `(right, bottom)`, or as many of them as the image has. An
/// image with one axis is a row.
pub fn read_window(image: &Image, [x, y, right, bottom]: [i64; 4]) -> Result<Array> {
    let mut shape = image.layout().grid.shape.clone();
    let (axes, mut start) = (shape.len(), vec![0; shape.len()]);
    let mut cut = |axis: usize, first: i64, end: i64| {
        start[axis] = first.max(0);
        shape[axis] = end.min(shape[axis] as i64).saturating_sub(start[axis]).max(0) as usize;
    };
    match axes {
        0 => {}
        1 if y > 0 || bottom < 1 => cut(0, 0, 0),
        1 => cut(0, x, right),
        _ => {
            cut(axes - 1, x, right);
            cut(axes - 2, y, bottom);
        }
    }
    let to = type_of(image, false);
    let mut array = Array::new(dtype(to), &shape)?;
    let done = if array.bytes().is_empty() {
        image.look_at_file()
    } else {
        image.read(to, false, &start, &shape, pool::available(), array.bytes_mut())
    };
    done.map_err(|error| failed(image, &error))?;
    Ok(array)
}

/// Parts of the same size, at any places of an image. Of an image with more than two axes, each has all planes.
pub struct Cutouts {
    /// The image that they are from.
    pub image: Arc<Image>,
    starts: Vec<i64>,
    /// The number of cutouts, and the size of each.
    pub shape: Vec<usize>,
}

impl Cutouts {
    /// `corners` holds the first column and row of each. All have to lie inside of the image.
    pub fn new(image: Arc<Image>, corners: &[i64], width: i64, height: i64) -> Result<Cutouts> {
        check_axes(&image)?;
        let (starts, of_each) = boxes(&image.layout().grid.shape, corners, [width, height])?;
        let shape = [&[corners.len() / 2][..], &of_each].concat();
        Ok(Cutouts { image, starts, shape })
    }

    /// The type of the pixels in an output with numbers of this type, if they can be read straight into it.
    pub fn type_for(&self, output: DType) -> Option<Type> {
        let types = [self.values(), Type::F32, Type::F64];
        types.into_iter().find(|&to| dtype(to) == output)
    }

    /// All of them, with numbers of the type [`Cutouts::values`].
    pub fn read(&self, threads: usize) -> Result<Array> {
        let to = self.values();
        let mut array = Array::new(dtype(to), &self.shape)?;
        self.read_into(to, array.bytes_mut(), threads)?;
        Ok(array)
    }

    /// The same into memory of the caller, which has room for all of them and for nothing else.
    pub fn read_into(&self, to: Type, out: &mut [u8], threads: usize) -> Result<()> {
        self.read_some(0..self.shape[0], to, out, threads)
    }

    /// The same for some of the cutouts, and an output that has no room for others.
    pub fn read_some(&self, which: Range<usize>, to: Type, out: &mut [u8], threads: usize) -> Result<()> {
        let shape = &self.shape[1..];
        let done = if out.is_empty() {
            self.image.look_at_file()
        } else {
            let starts = &self.starts[which.start * shape.len()..which.end * shape.len()];
            self.image.read(to, false, starts, shape, threads, out)
        };
        done.map_err(|error| failed(&self.image, &error))
    }

    /// The type of their pixels, if nobody asks for another one.
    pub fn values(&self) -> Type {
        type_of(&self.image, false)
    }
}

/// The first pixel of each box, with a number for every axis of the image, and the size of all of them. An image with
/// more than two axes gives all of its planes. `corners` holds the first column and row of each box, and `size` the
/// number of columns and rows.
pub(crate) fn boxes(of_image: &[usize], corners: &[i64], [width, height]: [i64; 2]) -> Result<(Vec<i64>, Vec<usize>)> {
    let (Ok(wide), Ok(high)) = (usize::try_from(width), usize::try_from(height)) else {
        return Err(Error::Argument("the size of a cutout cannot be negative".into()));
    };
    let [outer @ .., rows, columns] = of_image else {
        return Err(Error::Argument("a cutout needs an image with two axes".into()));
    };
    let (axes, most) = (of_image.len(), (*columns as i64, *rows as i64));
    let (corners, _) = corners.as_chunks::<2>();
    let mut starts = vec![0; corners.len() * axes];
    for (i, (&[x, y], start)) in corners.iter().zip(starts.chunks_exact_mut(axes)).enumerate() {
        if x < 0 || y < 0 || x > most.0 - width || y > most.1 - height {
            return Err(Error::Argument(format!(
                "cutout {i} with {width} x {height} pixels at x = {x}, y = {y} reaches outside of the image with {} x {} \
                 pixels. With a number for the pixels outside (`fill`), it may",
                most.0, most.1
            )));
        }
        (start[axes - 1], start[axes - 2]) = (x, y);
    }
    Ok((starts, [outer, &[high, wide]].concat()))
}

/// The number of axes, which has to be two for a cutout.
pub fn check_axes(image: &Image) -> Result<usize> {
    let axes = image.layout().grid.shape.len();
    if axes < 2 {
        let hdu = image.layout().hdu;
        let text = format!("a cutout needs an image with two axes or more, and HDU {hdu} has none");
        return Err(Error::File(text));
    }
    Ok(axes)
}

/// The image in an HDU of a file, which has rows and columns.
pub fn open_with_two_axes(name: &str, hdu: &Which, needs: Needs) -> Result<Arc<Image>> {
    let image = Fits::open_image_of(name, hdu, needs)?;
    check_axes(&image)?;
    Ok(image)
}

/// The image in an HDU of a file. Without `hdu`, that is the first one with any data, or the first one of all if none
/// has any.
pub fn open_or_first(name: &str, hdu: Option<&Which>) -> Result<Arc<Image>> {
    if let Some(hdu) = hdu {
        return Fits::open_image_of(name, hdu, Needs::All);
    }
    let fits = Fits::open(name)?;
    let first = fits.make(about::first_with_data)?;
    fits.image(first.unwrap_or(0))
}

/// An image if there is one, or else nothing, as [`Fits::open_with_image`] gives it. Without `hdu`, it is the first HDU
/// with any data.
pub fn open_if_there(name: &str, hdu: Option<&Which>) -> Option<(Fits, i64, Arc<Image>)> {
    if !names::is_plain(name) {
        return None;
    }
    let open = |hdu: &Which| Fits::open_with_image(name, hdu, Needs::All).ok();
    if let Some(hdu) = hdu {
        return open(hdu);
    }
    // Most images are in the first HDU, which can be read at once.
    let has_pixels = |sides: &[usize]| !sides.is_empty() && !sides.contains(&0);
    let found = open(&Which::Number(0)).filter(|(.., image)| has_pixels(&image.layout().grid.shape));
    found.or_else(|| {
        let first = Fits::open(name).ok()?.make(about::first_with_data);
        open(&Which::Number(first.ok()??))
    })
}

/// Cutouts of an image if there is one that has them all, or else nothing.
pub fn cutouts_if_there(name: &str, hdu: &Which, corners: &[i64], width: i64, height: i64) -> Option<Cutouts> {
    if !names::is_plain(name) || corners.is_empty() {
        return None;
    }
    let size = [width, height];
    let image = Fits::open_image_of(name, hdu, Needs::Boxes { corners, size }).ok()?;
    Cutouts::new(image, corners, width, height).ok()
}

/// The images in some HDUs of one version of a file.
pub fn read_hdus(fits: &Fits, name: &str, hdus: &[Which], is_raw: bool) -> Result<Vec<Array>> {
    let read = |hdu: &Which| {
        let image = fits.number(hdu).and_then(|number| fits.image(number));
        let array = image.and_then(|image| read_whole(&image, is_raw, pool::available()));
        array.map_err(|error| match error.text().starts_with(ABOUT_PIXELS) {
            true => in_file(name, error),
            false => error.at(format_args!("Error reading {name} HDU {hdu}")),
        })
    };
    hdus.iter().map(read).collect()
}
