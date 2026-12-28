//! Where the pixels of a request go.

use crate::{Error, Result};

/// The places of all boxes of a request, which have the same number of bytes each.
pub(crate) struct Outputs<'a, 'o> {
    /// Those of boxes that follow each other in memory.
    together: &'a mut [u8],
    /// Those of all others. Either these or the ones before are none.
    apart: &'a mut [&'o mut [u8]],
}

impl<'a, 'o> Outputs<'a, 'o> {
    /// For `n` boxes of this shape that follow each other, when numbers have `size` bytes.
    pub fn together(n: usize, shape: &[usize], size: usize, out: &'a mut [u8]) -> Result<Outputs<'a, 'o>> {
        check(n, shape, size, out)?;
        Ok(Outputs {
            together: out,
            apart: &mut [],
        })
    }

    /// For boxes that lie anywhere.
    pub fn apart(outs: &'a mut [&'o mut [u8]]) -> Outputs<'a, 'o> {
        Outputs {
            together: &mut [],
            apart: outs,
        }
    }

    /// How many bytes all of them take.
    pub fn bytes(&self) -> usize {
        self.together.len() + self.apart.iter().map(|out| out.len()).sum::<usize>()
    }

    /// Whether numbers with `size` bytes, which every box has some of, can be in each of them.
    pub fn are_aligned(&self, size: usize) -> bool {
        let is_aligned = |out: &[u8]| out.as_ptr().align_offset(size) == 0;
        (self.together.is_empty() || is_aligned(self.together)) && self.apart.iter().all(|out| is_aligned(out))
    }

    /// All bytes of the only box.
    pub fn one(&mut self) -> &mut [u8] {
        match self.apart {
            [] => self.together,
            [one, ..] => one,
        }
    }

    /// Each of these with the next one of the [`Outputs::parts`].
    pub fn for_each<T>(&mut self, all: Vec<T>, bytes: usize) -> Vec<(T, &mut [u8])> {
        // With many small boxes, this step takes a tenth of all the time if the next part can be in two places.
        let all = all.into_iter();
        match self.apart {
            [] => all.zip(self.together.chunks_exact_mut(bytes)).collect(),
            [one, ..] if one.len() == bytes => all.zip(self.apart.iter_mut().map(|out| &mut **out)).collect(),
            _ => all.zip(self.parts(bytes)).collect(),
        }
    }

    /// The bytes of one box after the other, in parts of so many. A box has one or more of them.
    pub fn parts(&mut self, bytes: usize) -> impl Iterator<Item = &mut [u8]> {
        let apart = self.apart.iter_mut().flat_map(move |out| out.chunks_exact_mut(bytes));
        self.together.chunks_exact_mut(bytes).chain(apart)
    }
}

/// The part of an output that each of `n` boxes gets, when numbers have `size` bytes.
pub(crate) fn output_of_each<'o>(
    n: usize,
    shape: &[usize],
    size: usize,
    out: &'o mut [u8],
) -> Result<Vec<&'o mut [u8]>> {
    check(n, shape, size, out)?;
    Ok(match out.len() {
        0 => (0..n).map(|_| <&mut [u8]>::default()).collect(),
        all => out.chunks_exact_mut(all / n).collect(),
    })
}

/// Whether an output has the size of these boxes.
fn check(n: usize, shape: &[usize], size: usize, out: &[u8]) -> Result<()> {
    let bytes = shape.iter().try_fold(n * size, |bytes, &side| bytes.checked_mul(side));
    if bytes == Some(out.len()) {
        Ok(())
    } else {
        let text = "the output does not have the size of the boxes";
        Err(Error::Argument(text.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boxes_have_the_same_parts_wherever_they_are() {
        let numbers = || (0..24).collect::<Vec<u8>>();
        let mut out = numbers();
        let mut together = Outputs::together(3, &[2, 2], 2, &mut out).unwrap();
        assert_eq!((together.bytes(), together.are_aligned(1)), (24, true));
        let parts: Vec<Vec<u8>> = together.parts(4).map(|part| part.to_vec()).collect();
        assert_eq!(parts, numbers().chunks(4).collect::<Vec<_>>());
        let mut out = numbers();
        let mut each = output_of_each(3, &[2, 2], 2, &mut out).unwrap();
        each.reverse();
        let mut apart = Outputs::apart(&mut each);
        assert_eq!((apart.bytes(), apart.are_aligned(1)), (24, true));
        assert_eq!(apart.one(), &numbers()[16..]);
        let firsts: Vec<u8> = apart.parts(4).map(|part| part[0]).collect();
        assert_eq!(firsts, [16, 20, 8, 12, 0, 4]);
        let places = apart.for_each((0..6).collect(), 4);
        let all: Vec<(u8, u8)> = places.into_iter().map(|(place, part)| (place, part[0])).collect();
        assert_eq!(all, [(0, 16), (1, 20), (2, 8), (3, 12), (4, 0), (5, 4)]);
        let mut out = numbers();
        let mut together = Outputs::together(3, &[2, 2], 2, &mut out).unwrap();
        let places = together.for_each(vec!['a', 'b', 'c'], 8);
        assert!(
            places
                .iter()
                .map(|(place, part)| (*place, part[0]))
                .eq([('a', 0), ('b', 8), ('c', 16)])
        );
    }

    #[test]
    fn outputs_have_the_size_and_the_place_that_numbers_need() {
        let mut numbers = [0; 32];
        let first = numbers.as_ptr().align_offset(8);
        let out = &mut numbers[first..first + 24];
        assert!(Outputs::together(3, &[2, 2], 2, out).unwrap().are_aligned(8));
        assert!(!Outputs::together(1, &[2, 2], 2, &mut out[1..9]).unwrap().are_aligned(2));
        let (first, rest) = out.split_at_mut(8);
        assert!(!Outputs::apart(&mut [first, &mut rest[1..9]]).are_aligned(2));
        for (n, shape, size) in [(3, [2, 3], 2), (2, [2, 2], 2), (3, [usize::MAX, 2], 2)] {
            assert!(Outputs::together(n, &shape, size, &mut [0; 24]).is_err());
            assert!(output_of_each(n, &shape, size, &mut [0; 24]).is_err());
        }
        // Boxes without pixels are nowhere.
        let nothing = output_of_each(3, &[0, 5], 2, &mut []).unwrap();
        assert!(nothing.len() == 3 && nothing.iter().all(|out| out.is_empty()));
        assert!(Outputs::together(3, &[0, 5], 2, &mut []).unwrap().are_aligned(8));
    }
}
