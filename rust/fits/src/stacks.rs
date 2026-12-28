//! The images of many files as one array, or as one for each file.

use std::hash::Hash;
use std::slice::{self, ChunksExactMut};
use std::sync::Arc;

use bolide_base::memory::Buffer;
use bolide_base::padding::place;
use bolide_base::steady::{self, steady};
use bolide_base::{Array, DType, Error, Result, pool, slow, stores};
use torchfits_tiles::Image;
use torchfits_tiles::numbers::Type;

use crate::images::{self, dtype, failed, read_one_of, type_of};
use crate::{Fits, Needs, Which, names};

/// Which images of each file.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "python", derive(pyo3::FromPyObject))]
pub enum Hdus {
    /// The array has no axis for the HDUs.
    One(Which),
    /// These have an axis of their own, behind the one for the files.
    Several(Vec<Which>),
}

impl Hdus {
    fn list(&self) -> &[Which] {
        match self {
            Hdus::One(hdu) => slice::from_ref(hdu),
            Hdus::Several(hdus) => hdus,
        }
    }

    /// The shape of what is read from one file.
    fn shape(&self, of_image: &[usize]) -> Vec<usize> {
        match self {
            Hdus::One(_) => of_image.to_vec(),
            Hdus::Several(hdus) => [&[hdus.len()], of_image].concat(),
        }
    }
}

/// So many images stay open from a look at their sizes until somebody reads them. A process often has no more than 256
/// or 1024 files.
pub(crate) const OPEN: usize = 64;

/// Some rows along the first axis of an image: the first one, and the one before which they end.
pub type Rows = [usize; 2];

/// The images in the same HDUs of many files as one array, or only some of their rows. All of them have the type and
/// the shape of the first one.
pub struct Stack<'a> {
    names: &'a [String],
    hdus: &'a Hdus,
    needs: Needs<'static>,
    to: Type,
    /// The sides of each image.
    whole: Vec<usize>,
    /// The first pixel of each that is wanted, and how many along each side.
    start: Vec<i64>,
    sides: Vec<usize>,
}

impl<'a> Stack<'a> {
    /// It is None if the first file has no image there, or one without pixels, or if it cannot be read. Rows that the
    /// images do not have are left out, and it is None as well if they have none of them.
    pub fn of(names: &'a [String], hdus: &'a Hdus, rows: Option<Rows>) -> Option<Stack<'a>> {
        if !names.iter().all(|name| names::is_plain(name)) {
            return None;
        }
        let needs = if rows.is_none() { Needs::All } else { Needs::Some };
        let first = Fits::open_image_of(names.first()?, hdus.list().first()?, needs).ok()?;
        let whole = first.layout().grid.shape.clone();
        let (mut start, mut sides) = (vec![0; whole.len()], whole.clone());
        if let Some([begin, end]) = rows {
            let count = sides.first_mut()?;
            *count = end.min(*count).saturating_sub(begin);
            start[0] = begin as i64;
        }
        (!sides.contains(&0)).then(|| Stack {
            names,
            hdus,
            needs,
            to: type_of(&first, false),
            whole,
            start,
            sides,
        })
    }

    /// The type of the array.
    pub fn dtype(&self) -> DType {
        dtype(self.to)
    }

    /// The sides of the array, the number of files first.
    pub fn shape(&self) -> Vec<usize> {
        [&[self.names.len()][..], &self.hdus.shape(&self.sides)].concat()
    }

    /// Read all of them.
    pub fn read(&self) -> Result<Array> {
        let mut array = Array::new(self.dtype(), &self.shape())?;
        self.read_into(array.bytes_mut())?;
        Ok(array)
    }

    /// The same into memory of the caller.
    pub fn read_into(&self, out: &mut [u8]) -> Result<()> {
        let is_long = stores::pays(out);
        let which = images_of(self.names, self.hdus);
        let (images, threads) = threads_for(which.len());
        let pieces = pieces(out, self.to, &self.sides, which.len())?;
        slow::run_each(which.into_iter().zip(pieces).collect(), images, |((name, hdu), out)| {
            steady(|| {
                let image = Fits::open_image_of(name, hdu, self.needs)?;
                if type_of(&image, false) != self.to || image.layout().grid.shape != self.whole {
                    return Err(is_another(name));
                }
                let done = image.read_with(self.to, false, &self.start, &self.sides, threads, is_long, out);
                done.map_err(|error| failed(&image, &error))?;
                Ok(steady::filled(out))
            })
            .map(drop)
        })
    }
}

/// The images in the same HDUs of many files as one array, in which each file has as much room as the largest one
/// needs. Behind the pixels of the others, there are zeros. All images have the type of the first one, and those of one
/// file have one shape.
pub struct Padded<'a> {
    names: &'a [String],
    hdus: &'a Hdus,
    to: Type,
    /// The sides of each image, one file after the other.
    sides: Vec<Vec<usize>>,
    /// The images themselves, if they are few.
    opened: Vec<Arc<Image>>,
    /// The sides of the room for each image.
    room: Vec<usize>,
}

impl<'a> Padded<'a> {
    /// It is None if they cannot be one array, or if one of them has no pixels or cannot be read.
    pub fn of(names: &'a [String], hdus: &'a Hdus) -> Option<Padded<'a>> {
        if !names.iter().all(|name| names::is_plain(name)) {
            return None;
        }
        let which = images_of(names, hdus);
        let (files, _) = threads_for(which.len());
        let stay = which.len() <= OPEN;
        let images = slow::map_each(which, files, |(name, hdu)| {
            let image = Fits::open_image_of(name, hdu, Needs::All)?;
            let (of_type, sides) = (type_of(&image, false), sides_of(&image).to_vec());
            Ok::<_, Error>((of_type, sides, stay.then_some(image)))
        });
        let images = images.ok()?;
        let (to, mut room) = images.first().map(|(of_type, sides, _)| (*of_type, sides.clone()))?;
        for of_file in images.chunks_exact(hdus.list().len()) {
            let (_, sides, _) = &of_file[0];
            let is_like_it = |(of_type, others, _): &(Type, Vec<usize>, _)| *of_type == to && others == sides;
            if sides.len() != room.len() || sides.contains(&0) || !of_file.iter().all(is_like_it) {
                return None;
            }
            room.iter_mut()
                .zip(sides)
                .for_each(|(room, &side)| *room = side.max(*room));
        }
        let (sides, opened): (_, Vec<_>) = images.into_iter().map(|(_, sides, image)| (sides, image)).unzip();
        Some(Padded {
            names,
            hdus,
            to,
            sides,
            opened: opened.into_iter().flatten().collect(),
            room,
        })
    }

    /// The type of the array.
    pub fn dtype(&self) -> DType {
        dtype(self.to)
    }

    /// The sides of the array, the number of files first.
    pub fn shape(&self) -> Vec<usize> {
        [&[self.names.len()][..], &self.hdus.shape(&self.room)].concat()
    }

    /// The shape of what is there of each file.
    pub fn shapes(&self) -> impl Iterator<Item = Vec<usize>> {
        let of_files = self.sides.chunks_exact(self.hdus.list().len());
        of_files.map(|images| self.hdus.shape(&images[0]))
    }

    /// Read all of them into memory of the caller.
    pub fn read_into(&self, out: &mut [u8]) -> Result<()> {
        let is_long = stores::pays(out);
        let which = images_of(self.names, self.hdus);
        let (images, threads) = threads_for(which.len());
        let pieces = pieces(out, self.to, &self.room, which.len())?;
        let parts = which.into_iter().enumerate().zip(pieces).collect();
        slow::run_each(parts, images, |((i, which), out)| {
            let sides = &self.sides[i][..];
            let (name, hdu) = which;
            make_of((name, Some(hdu)), (self.to, sides), self.opened.get(i), |image| {
                let read = |is_long: bool, out: &mut [u8]| read_all(image, threads, is_long, out);
                if sides[1..] == self.room[1..] {
                    let (pixels, gap) = out.split_at_mut(self.to.size() * sides.iter().product::<usize>());
                    read(is_long, pixels)?;
                    gap.fill(0);
                } else {
                    let mut pixels = Buffer::new(self.to.size() * sides.iter().product::<usize>())?;
                    read(false, &mut pixels)?;
                    let mut rest = &pixels[..];
                    let mut put = |out: &mut [u8]| {
                        let (now, later) = rest.split_at(out.len());
                        out.copy_from_slice(now);
                        rest = later;
                    };
                    place(out, &self.room, sides, &mut put, &mut |out| out.fill(0));
                }
                Ok(steady::filled(out))
            })
        })
    }

    /// Fill an array of the same shape with 1 where there is a pixel of an image, and with 0 behind it.
    pub fn mark_into(&self, out: &mut [u8]) -> Result<()> {
        let (images, _) = threads_for(self.sides.len());
        let pieces = pieces(out, Type::U8, &self.room, self.sides.len())?;
        pool::run_each(self.sides.iter().zip(pieces).collect(), images, |(sides, out)| {
            let (mut one, mut zero) = (|out: &mut [u8]| out.fill(1), |out: &mut [u8]| out.fill(0));
            place(out, &self.room, sides, &mut one, &mut zero);
            Ok(())
        })
    }
}

/// The same images as one array for each file, which can have different types and shapes. It is None if one of them has
/// no pixels or cannot be read, or if those of one file cannot be one array.
pub fn read_apart(names: &[String], hdus: &Hdus, rows: Option<Rows>) -> Option<Vec<Array>> {
    if names.is_empty() {
        return None;
    }
    // One piece of memory for all of them takes less time than many.
    if let Some(stack) = Stack::of(names, hdus, rows)
        && let Ok(array) = stack.read()
    {
        return Some(array.into_rows());
    }
    let (files, _) = threads_for(names.len());
    let read = |name: &[String]| {
        let stack = Stack::of(name, hdus, rows).ok_or_else(|| is_another(&name[0]))?;
        Ok::<_, Error>(stack.read()?.into_rows())
    };
    let arrays = slow::map_each(names.chunks(1).collect(), files, read).ok()?;
    Some(arrays.into_iter().flatten().collect())
}

/// The images in the same HDU of many files, without their pixels, or what is wrong with the first one that has none.
/// Without `hdu`, it is the first one with data in each file.
pub fn open_files(names: &[String], hdu: Option<&Which>) -> Result<Vec<Arc<Image>>> {
    slow::map_each(names.iter().collect(), pool::available(), |name| {
        // If another program writes to the file now, whoever reads the image finds that out.
        let open = steady::steady_by(|| images::open_or_first(name, hdu), |_| 0);
        open.map_err(|error| images::in_file(name, error))
    })
}

/// Read the first ones of these images, which are open already, each into a place for all of its pixels.
pub fn read_opened(names: &[String], hdu: Option<&Which>, images: &[Arc<Image>], places: Vec<&mut [u8]>) -> Result<()> {
    let (files, of_each) = threads_for(places.len());
    let parts = names.iter().zip(images).zip(places).collect();
    slow::run_each(parts, files, |((name, first), out)| {
        let kind = (type_of(first, false), sides_of(first));
        make_of((name, hdu), kind, Some(first), |image| {
            read_all(image, of_each, false, out)?;
            Ok(steady::filled(out))
        })
    })
}

/// Make something of an image that has this type and these sides. `opened` is this image if it is open already. If
/// another program writes to its file meanwhile, it is opened again, and has to be like that even so.
fn make_of(
    (name, hdu): (&String, Option<&Which>),
    kind: (Type, &[usize]),
    opened: Option<&Arc<Image>>,
    mut work: impl FnMut(&Image) -> Result<Option<u64>>,
) -> Result<()> {
    let mut opened = opened.cloned();
    let made = steady(|| {
        let image = match opened.take() {
            Some(image) => image,
            None => images::open_or_first(name, hdu)?,
        };
        if (type_of(&image, false), sides_of(&image)) != kind {
            return Err(is_another(name));
        }
        work(&image)
    });
    made.map(drop)
}

/// All pixels of an image, in the usual type for them.
fn read_all(image: &Image, threads: usize, is_long: bool, out: &mut [u8]) -> Result<()> {
    let (to, sides) = (type_of(image, false), sides_of(image));
    let done = image.read_with(to, false, &vec![0; sides.len()], sides, threads, is_long, out);
    done.map_err(|error| failed(image, &error))
}

/// The images in the same HDU of many files, or what is wrong with the first one that cannot be read. Without `hdu`, it
/// is the first one with data in each file.
pub fn read_files(names: &[String], hdu: Option<&Which>) -> Result<Vec<Array>> {
    let (files, of_each) = threads_for(names.len());
    slow::map_each(names.iter().collect(), files, |name| {
        let read = steady(|| {
            let image = images::open_or_first(name, hdu)?;
            read_one_of(names.len(), &image, false, of_each)
        });
        read.map_err(|error| images::in_file(name, error))
    })
}

/// What `work` makes of the headers of each of many files, or what is wrong with the first one for which it fails.
pub fn from_headers<T: Hash + Send>(names: &[String], work: impl Fn(&Fits) -> Result<T> + Sync) -> Result<Vec<T>> {
    slow::map_each(names.iter().collect(), pool::available(), |name| {
        let made = steady(|| Fits::open(name)?.make_from_headers(&work));
        made.map_err(|error| images::in_file(name, error))
    })
}

/// Find out where the HDUs of these files are, side by side, for somebody who opens one file after the other next. From
/// a slow disk, that one would have to wait for each of them otherwise. What is wrong with a file has to be found out
/// then.
pub fn look_ahead(names: &[String]) {
    let looked = slow::map_each(names.iter().collect(), pool::available(), |name| {
        let count = Fits::open(name).and_then(|fits| fits.count());
        Ok::<_, Error>(count.is_ok())
    });
    debug_assert!(looked.is_ok());
}

/// An image in a file, and the pixels of it from the corner `(x, y)` to the one before `(right, bottom)`.
pub type Window = (String, Which, [i64; 4]);

/// One window from each of many images, as [`images::read_window`] gives it, or what is wrong with the first one that
/// cannot be read.
pub fn read_windows(windows: &[Window]) -> Result<Vec<Array>> {
    let (files, _) = threads_for(windows.len());
    slow::map_each(windows.iter().collect(), files, |(name, hdu, window)| {
        let [x, y, right, bottom] = *window;
        let (corners, size) = (&[x, y], [right.saturating_sub(x), bottom.saturating_sub(y)]);
        let read = steady(|| {
            let image = images::open_with_two_axes(name, hdu, Needs::Boxes { corners, size })?;
            images::read_window(&image, *window)
        });
        read.map_err(|error| images::in_file(name, error))
    })
}

/// How many of so many images to read at the same time, and with how many threads each. With fewer images than threads,
/// all threads read one after the other. Files that keep the threads waiting are read side by side in any case.
fn threads_for(images: usize) -> (usize, usize) {
    let threads = pool::available();
    if images < threads { (1, threads) } else { (threads, 1) }
}

/// Each image in the order of an array.
fn images_of<'a>(names: &'a [String], hdus: &'a Hdus) -> Vec<(&'a String, &'a Which)> {
    let of_file = |name| hdus.list().iter().map(move |hdu| (name, hdu));
    names.iter().flat_map(of_file).collect()
}

/// The part of an output for each of so many images with these sides.
fn pieces<'a>(out: &'a mut [u8], to: Type, sides: &[usize], images: usize) -> Result<ChunksExactMut<'a, u8>> {
    let of_each = to.size() * sides.iter().product::<usize>();
    if out.len() != of_each * images {
        let text = "the output does not have the size of these images";
        return Err(Error::Argument(text.into()));
    }
    Ok(out.chunks_exact_mut(of_each))
}

fn sides_of(image: &Image) -> &[usize] {
    &image.layout().grid.shape
}

fn is_another(name: &str) -> Error {
    Error::File(format!("{name} has an image that is not like the first one"))
}
