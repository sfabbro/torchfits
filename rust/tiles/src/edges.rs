//! Boxes that reach over the edges of an image, or lie beside it. Pixels that the image does not have get a number that
//! the caller chooses.
//!
//! Most boxes of a request are inside, and all of them stay one request. Those that are not are moved until they are,
//! and once everything is read, their pixels go where they belong.

use bolide_base::stores;

use crate::image::Image;
use crate::numbers::Type;
use crate::outputs::{Outputs, output_of_each};
use crate::{Error, Result};

impl Image {
    /// Like [`read`](Image::read), for boxes anywhere. `fill` holds the bytes of the number that all other pixels get.
    #[allow(clippy::too_many_arguments)]
    pub fn read_filled(
        &self,
        to: Type,
        is_raw: bool,
        starts: &[i64],
        shape: &[usize],
        threads: usize,
        fill: &[u8],
        out: &mut [u8],
    ) -> Result<()> {
        let (layout, axes) = (self.layout(), shape.len());
        layout.check_axes(shape)?;
        if layout.check_boxes(starts, shape).is_ok() {
            return self.read(to, is_raw, starts, shape, threads, out);
        }
        layout.check_type(to, is_raw)?;
        if !starts.len().is_multiple_of(axes) || fill.len() != to.size() {
            let text = "the boxes or the number for pixels outside do not have the size that they need";
            return Err(Error::Argument(text.to_owned()));
        }
        let is_long = stores::pays(out);
        let mut outs = output_of_each(starts.len() / axes, shape, to.size(), out)?;
        self.read_apart_filled(to, is_raw, starts, shape, threads, fill, is_long, &mut outs)
    }

    /// The same for boxes whose pixels go to different places. The image has as many axes, and numbers of this type,
    /// and each box has an output of its size.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn read_apart_filled(
        &self,
        to: Type,
        is_raw: bool,
        starts: &[i64],
        shape: &[usize],
        threads: usize,
        fill: &[u8],
        is_long: bool,
        outs: &mut [&mut [u8]],
    ) -> Result<()> {
        if shape.contains(&0) {
            self.layout().check_boxes(starts, shape)?;
        }
        let boxes = Boxes::new(starts, shape, &self.layout().grid.shape);
        let Some(moved) = boxes.moved() else {
            outs.iter_mut().for_each(|out| repeat(fill, out));
            return self.look_at_file();
        };
        // Each part goes to the begin of the output of its box, which takes at least as much room.
        let bytes = boxes.part.iter().product::<usize>() * to.size();
        let mut parts: Vec<&mut [u8]> = outs.iter_mut().map(|out| &mut out[..bytes]).collect();
        let parts = Outputs::apart(&mut parts);
        match self.read_to(to, is_raw, &moved, &boxes.part, threads, is_long, parts) {
            // A box that was moved can meet damage where it wants no pixels. Alone, it reads only what it wants.
            Err(Error::File(_)) if outs.len() > 1 => {
                let mut each = starts.chunks(shape.len()).zip(outs.chunks_mut(1));
                each.try_for_each(|(start, out)| {
                    self.read_apart_filled(to, is_raw, start, shape, threads, fill, is_long, out)
                })
            }
            done => {
                done?;
                boxes.spread(&moved, fill, outs);
                Ok(())
            }
        }
    }
}

struct Boxes<'a> {
    starts: &'a [i64],
    shape: &'a [usize],
    image: &'a [usize],
    /// The shape of what is read of each box. The image has it, and all pixels of the box that it has are in there.
    part: Vec<usize>,
}

impl<'a> Boxes<'a> {
    fn new(starts: &'a [i64], shape: &'a [usize], image: &'a [usize]) -> Boxes<'a> {
        let sides = shape.iter().zip(image);
        let part = if starts.len() == shape.len() {
            let sides = sides.zip(starts);
            sides.map(|((&side, &most), &at)| overlap(at, side, most).1).collect()
        } else {
            sides.map(|(&side, &most)| side.min(most)).collect()
        };
        Boxes {
            starts,
            shape,
            image,
            part,
        }
    }

    fn each<'s>(&self, starts: &'s [i64]) -> impl Iterator<Item = &'s [i64]> + use<'s> {
        starts.chunks(self.shape.len())
    }

    /// Whether the image has any pixel of the box.
    fn touches(&self, start: &[i64]) -> bool {
        let mut sides = start.iter().zip(self.shape.iter().zip(self.image));
        sides.all(|(&at, (&side, &most))| overlap(at, side, most).1 > 0)
    }

    /// Where the parts are read: as near to their boxes as the image allows. For a box that lies outside, it is where
    /// another one is. None if all of them do.
    fn moved(&self) -> Option<Vec<i64>> {
        let mut near = self.each(self.starts).find(|start| self.touches(start))?;
        let mut moved = Vec::with_capacity(self.starts.len());
        for start in self.each(self.starts) {
            if self.touches(start) {
                near = start;
            }
            let most = self
                .image
                .iter()
                .zip(&self.part)
                .map(|(&most, &side)| (most - side) as i64);
            moved.extend(near.iter().zip(most).map(|(&at, most)| at.clamp(0, most)));
        }
        Some(moved)
    }

    /// Give each box its own pixels, and the number to all others. Its part is at the begin of its output.
    fn spread(&self, moved: &[i64], fill: &[u8], outs: &mut [&mut [u8]]) {
        let bytes = self.part.iter().product::<usize>() * fill.len();
        let mut part = Vec::new();
        for ((start, moved), out) in self.each(self.starts).zip(self.each(moved)).zip(outs) {
            if start == moved && self.part == self.shape {
                continue;
            }
            part.clear();
            part.extend_from_slice(&out[..bytes]);
            repeat(fill, out);
            if self.touches(start) {
                copy(&self.shared(start, moved), &part, out);
            }
        }
    }

    /// What a box and its part have in common.
    fn shared(&self, start: &[i64], moved: &[i64]) -> Vec<Shared> {
        let axes = start.iter().zip(moved).enumerate();
        let axes = axes.map(|(axis, (&at, &moved))| {
            let (to, n) = overlap(at, self.shape[axis], self.image[axis]);
            Shared {
                from: (at + to as i64 - moved) as usize,
                to,
                n,
                sides: [self.part[axis], self.shape[axis]],
            }
        });
        axes.collect()
    }
}

/// On one axis: the first pixel of a box that the image has, and how many of them follow each other.
fn overlap(at: i64, side: usize, most: usize) -> (usize, usize) {
    let first = usize::try_from(at.saturating_neg()).unwrap_or(0).min(side);
    let end = (most as i64).saturating_sub(at).clamp(first as i64, side as i64);
    (first, end as usize - first)
}

/// The same number everywhere.
fn repeat(number: &[u8], out: &mut [u8]) {
    let mut done = number.len().min(out.len());
    out[..done].copy_from_slice(&number[..done]);
    while done < out.len() {
        let more = done.min(out.len() - done);
        out.copy_within(..more, done);
        done += more;
    }
}

/// What two arrays have in common on one axis: where it begins in both, how long it is, and how long they are.
struct Shared {
    from: usize,
    to: usize,
    n: usize,
    sides: [usize; 2],
}

/// Copy the numbers that two arrays in C order have in common.
fn copy(axes: &[Shared], from: &[u8], to: &mut [u8]) {
    let [axis, rest @ ..] = axes else { return };
    let steps = [from.len() / axis.sides[0], to.len() / axis.sides[1]];
    let from = &from[axis.from * steps[0]..][..axis.n * steps[0]];
    let to = &mut to[axis.to * steps[1]..][..axis.n * steps[1]];
    if rest.is_empty() {
        to.copy_from_slice(from);
    } else {
        let parts = from.chunks(steps[0]).zip(to.chunks_mut(steps[1]));
        parts.for_each(|(from, to)| copy(rest, from, to));
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::disk::Disk;
    use crate::held::tests::{SEEN, row};

    #[test]
    fn boxes_that_no_memory_can_hold_are_an_error() {
        let image = Image::from(Disk::from_memory(Arc::new(row(&[1, 2, 3]))), &SEEN).unwrap();
        let read = |starts: &[i64], shape: [usize; 2], out: &mut [u8]| {
            image.read_filled(Type::U8, false, starts, &shape, 1, &[7], out)
        };
        let mut out = [0; 4];
        read(&[0, 1], [2, 2], &mut out).unwrap();
        assert_eq!(out, [2, 3, 7, 7]);
        // So many pixels are 0 modulo 2^64.
        for starts in [&[0; 2][..], &[0; 4]] {
            assert!(matches!(read(starts, [1 << 32; 2], &mut []), Err(Error::Argument(_))));
        }
        read(&[], [1 << 32; 2], &mut []).unwrap();
    }
}
