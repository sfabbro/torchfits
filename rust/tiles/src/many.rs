//! Boxes from many images with one call.
//!
//! Whoever trains on a survey wants a few boxes from each of dozens of images, in an order that has nothing to do with
//! where they are. Here, the boxes of an image become one request, and threads share the images.

use std::fmt::Display;

use bolide_base::{slow, steady, stores};

#[cfg(feature = "c")]
use crate::held::Held;
use crate::image::{Image, as_many_as_there_are};
use crate::layout::Layout;
use crate::numbers::Type;
use crate::outputs::{Outputs, output_of_each};
use crate::{Error, Result};

/// An image that somebody has open.
pub(crate) trait Open: Sync {
    fn look<T>(&self, look: impl FnOnce(&Image) -> T) -> T;

    /// Read something. `work` returns what [`steady::filled`] says about each output.
    fn read(&self, work: impl FnMut(&Image) -> Result<Vec<Option<u64>>>) -> Result<()>;
}

impl Open for Image {
    fn look<T>(&self, look: impl FnOnce(&Image) -> T) -> T {
        look(self)
    }

    fn read(&self, mut work: impl FnMut(&Image) -> Result<Vec<Option<u64>>>) -> Result<()> {
        work(self).map(drop)
    }
}

#[cfg(feature = "c")]
impl Open for Held {
    fn look<T>(&self, look: impl FnOnce(&Image) -> T) -> T {
        look(&self.last())
    }

    fn read(&self, work: impl FnMut(&Image) -> Result<Vec<Option<u64>>>) -> Result<()> {
        self.with(work).map(drop)
    }
}

/// Boxes of one shape. What they are is in [`Image::read_many`].
#[derive(Clone, Copy)]
pub(crate) struct Boxes<'a> {
    pub which: &'a [usize],
    pub to: Type,
    pub is_raw: bool,
    pub starts: &'a [i64],
    pub shape: &'a [usize],
    pub threads: usize,
    pub fill: Option<&'a [u8]>,
}

/// One of the boxes.
struct One<'a, 'o> {
    /// Its number, and that of its image.
    number: usize,
    image: usize,
    start: &'a [i64],
    out: &'o mut [u8],
}

impl Image {
    /// Fill `out` with boxes from many images, as [`read`](Image::read) does with those of one, and
    /// [`read_filled`](Image::read_filled) if there is a number to `fill` the pixels outside. Box `i` is from the image
    /// `images[which[i]]`. The boxes of an image are read together, in whatever order they are, and the threads share
    /// the images.
    #[allow(clippy::too_many_arguments)]
    pub fn read_many(
        images: &[&Image],
        which: &[usize],
        to: Type,
        is_raw: bool,
        starts: &[i64],
        shape: &[usize],
        threads: usize,
        fill: Option<&[u8]>,
        out: &mut [u8],
    ) -> Result<()> {
        let boxes = Boxes {
            which,
            to,
            is_raw,
            starts,
            shape,
            threads,
            fill,
        };
        let image = |number: usize| {
            images
                .get(number)
                .copied()
                .ok_or_else(|| no_image(number, images.len()))
        };
        boxes.read(image, out)
    }
}

impl Boxes<'_> {
    /// Read them from the images that `image` has for their numbers.
    pub fn read<'i, I: Open + 'i>(&self, image: impl Fn(usize) -> Result<&'i I>, out: &mut [u8]) -> Result<()> {
        let (n, axes, size) = (self.which.len(), self.shape.len(), self.to.size());
        let is_right = axes > 0 && n.checked_mul(axes) == Some(self.starts.len());
        if !is_right || self.fill.is_some_and(|fill| fill.len() != size) {
            let text = "the boxes or the number for pixels outside do not have the size that they need";
            return Err(Error::Argument(text.to_owned()));
        }
        let is_long = stores::pays(out);
        let outs = output_of_each(n, self.shape, size, out)?;
        let each = self.which.iter().zip(self.starts.chunks(axes)).zip(outs).enumerate();
        let mut all: Vec<One> = each
            .map(|(number, ((&image, start), out))| One {
                number,
                image,
                start,
                out,
            })
            .collect();
        all.sort_by_key(|one| one.image);
        let mut groups = Vec::new();
        let mut work = 0.0;
        for group in all.chunk_by_mut(|one, next| one.image == next.image) {
            let number = group[0].image;
            let image = image(number)?;
            let of_image = image.look(|image| {
                self.check(image.layout(), group)?;
                Ok(image.threads_for(group.len(), self.shape.iter().product(), size))
            });
            work += of_image.map_err(|error| about(number, error))?;
            groups.push((image, group));
        }
        let threads = as_many_as_there_are(self.threads).min(work as usize + 1);
        // Threads share an image that has more boxes than one of them should read. Each other one is for one thread.
        let (large, small): (Vec<_>, Vec<_>) = groups.into_iter().partition(|(_, group)| group.len() * threads > n);
        for (image, group) in large {
            self.read_from(image, group, threads, is_long)?;
        }
        slow::run_each(small, threads, |(image, group)| {
            self.read_from(image, group, 1, is_long)
        })
    }

    /// Whether an image has these boxes, or what is wrong.
    fn check(&self, layout: &Layout, boxes: &[One]) -> Result<()> {
        layout.check_type(self.to, self.is_raw)?;
        if self.fill.is_none() {
            let each = boxes.iter().map(|one| (one.number, one.start));
            return layout.check_each(each, self.shape);
        }
        layout.check_axes(self.shape)
    }

    fn read_from(&self, image: &impl Open, boxes: &mut [One], threads: usize, is_long: bool) -> Result<()> {
        let (number, mut starts) = (boxes[0].image, Vec::with_capacity(boxes.len() * self.shape.len()));
        let mut outs = Vec::with_capacity(boxes.len());
        for one in boxes {
            starts.extend_from_slice(one.start);
            outs.push(&mut *one.out);
        }
        let Boxes { to, is_raw, shape, .. } = *self;
        let done = image.read(|image| {
            match self.fill {
                Some(fill) => image.read_apart_filled(to, is_raw, &starts, shape, threads, fill, is_long, &mut outs),
                None => {
                    let outs = Outputs::apart(&mut outs);
                    image.read_to(to, is_raw, &starts, shape, threads, is_long, outs)
                }
            }?;
            Ok(outs.iter().map(|out| steady::filled(out)).collect())
        });
        done.map_err(|error| about(number, error))
    }
}

pub(crate) fn no_image(number: impl Display, images: usize) -> Error {
    Error::Argument(format!(
        "there is no image {number}, only {images} of them, counted from 0"
    ))
}

/// The same error with the number of the image that it is about.
fn about(number: usize, error: Error) -> Error {
    match error {
        Error::Argument(text) => Error::Argument(format!("image {number}: {text}")),
        Error::File(text) => Error::File(format!("image {number}: {text}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disk::Disk;
    use crate::held::tests::row;
    use crate::image::Options;
    use std::sync::Arc;

    #[test]
    fn boxes_come_from_their_images_in_the_order_of_the_caller() {
        let files = [row(&[1, 2, 3]), row(&[4, 5, 6, 7])];
        let open = |file: Vec<u8>| Image::from(Disk::from_memory(Arc::new(file)), &Options::default()).unwrap();
        let images = files.map(open);
        let images: Vec<&Image> = images.iter().collect();
        let read = |which: &[usize], starts: &[i64], fill, out: &mut [u8]| {
            Image::read_many(&images, which, Type::U8, false, starts, &[1, 2], 2, fill, out)
        };
        let mut out = [0; 6];
        read(&[1, 0, 1], &[0, 2, 0, 0, 0, 1], None, &mut out).unwrap();
        assert_eq!(out, [6, 7, 1, 2, 5, 6]);
        read(&[1, 0, 1], &[0, 3, 0, 0, 5, 5], Some(&[9]), &mut out).unwrap();
        assert_eq!(out, [7, 9, 1, 2, 9, 9]);
        read(&[], &[], None, &mut []).unwrap();
        for (which, starts, n, text) in [
            (vec![2], vec![0, 0], 2, "there is no image 2, only 2 of them"),
            (
                vec![0, 1],
                vec![0, 0, 0, 3],
                4,
                "image 1: box 1 at (0, 3) with 1 x 2 pixels reaches out of",
            ),
            (vec![0], vec![0, 0], 3, "the output does not have the size"),
            (vec![0], vec![0], 2, "the boxes or the number"),
        ] {
            let error = read(&which, &starts, None, &mut out[..n]).unwrap_err().to_string();
            assert!(error.starts_with(text), "{error}");
        }
    }
}
