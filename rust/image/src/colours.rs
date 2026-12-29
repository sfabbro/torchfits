//! Images with colours for a screen.

use bolide_pack::wide::{Work, with_widest_vectors};

use crate::each;
use crate::math::{arcsinh, exp, ln, not_above, not_below};
use crate::statistics::{PIECE, Real};

/// So many pixels at a time go through all steps. They stay in the registers and the nearest cache.
const BLOCK: usize = 64;

/// Red, green and blue of some pixels.
type Pixels = [[f64; BLOCK]; 3];

/// How Lupton et al. (2004) make faint things visible next to bright ones. The brightness of a pixel, the mean of its
/// three channels, becomes `arcsinh(q * brightness / stretch)`, times a number that gives 0.1 for a brightness of 0.1 *
/// `stretch`. All channels get the same factor, so the colour stays, also that of a pixel that is too bright for the
/// screen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lupton {
    pub q: f64,
    pub stretch: f64,
}

impl Lupton {
    /// The channels are between 0 and 1 afterwards. A brightness that is not greater than 0 gives black. If it is infinite
    /// or not a number, because one of the channels is, then none of the three is a number.
    #[inline(always)]
    fn show(self, pixels: &mut Pixels) {
        let steepness = self.q / self.stretch;
        let height = 0.1 / (0.1 * self.q).asinh();
        let [red, green, blue] = pixels;
        for i in 0..BLOCK {
            let (r, g, b) = (red[i], green[i], blue[i]);
            let brightness = (r + g + b) * (1.0 / 3.0);
            let shown = arcsinh(brightness * steepness) * height;
            let top = not_below(not_below(r, g), b);
            // One division for both cases: the brightest channel becomes 1 if it would be more.
            let is_full = top * shown > brightness;
            let factor = (if is_full { 1.0 } else { shown }) / if is_full { top } else { brightness };
            let factor = if brightness > 0.0 { factor } else { 0.0 };
            let factor = if brightness.abs() < f64::INFINITY {
                factor
            } else {
                f64::NAN
            };
            red[i] = between_0_and_1(r * factor);
            green[i] = between_0_and_1(g * factor);
            blue[i] = between_0_and_1(b * factor);
        }
    }
}

#[inline(always)]
fn between_0_and_1(x: f64) -> f64 {
    not_above(not_below(x, 0.0), 1.0)
}

/// Puts the colours of three bands in `out`, which has three numbers for each pixel. `minimum` is black.
///
/// # Panics
/// If the lengths do not fit.
pub fn lupton<T: Real>(bands: [&[T]; 3], minimum: f64, how: Lupton, out: &mut [T]) {
    assert!(bands.iter().all(|band| band.len() * 3 == out.len()));
    let pieces = bands[0]
        .chunks(PIECE)
        .zip(bands[1].chunks(PIECE))
        .zip(bands[2].chunks(PIECE));
    each(pieces.zip(out.chunks_mut(3 * PIECE)), |(((red, green), blue), out)| {
        let bands = [red, green, blue];
        with_widest_vectors(Plain {
            bands,
            minimum,
            how,
            out,
        });
    });
}

struct Plain<'a, T> {
    bands: [&'a [T]; 3],
    minimum: f64,
    how: Lupton,
    out: &'a mut [T],
}

impl<T: Real> Work for Plain<'_, T> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        for (block, out) in self.out.chunks_mut(3 * BLOCK).enumerate() {
            let mut pixels = [[0.0; BLOCK]; 3];
            for (pixels, band) in pixels.iter_mut().zip(self.bands) {
                for (pixel, x) in pixels.iter_mut().zip(&band[block * BLOCK..]) {
                    *pixel = x.to_f64() - self.minimum;
                }
            }
            self.how.show(&mut pixels);
            put(&pixels, out);
        }
    }
}

/// How the bands of an image become the colours of a screen.
#[derive(Clone, Copy, Debug)]
pub struct Mix<'a> {
    /// For red, green and blue one after the other, the factors of all bands.
    pub factors: &'a [f64],
    /// What red, green and blue get in addition.
    pub offsets: [f64; 3],
    pub how: Lupton,
    /// How far the channels go away from the grey with the same brightness. 1 leaves them where they are.
    pub saturation: f64,
}

/// Puts the colours of an image in `out`, which has three numbers for each pixel, with the curve that screens expect
/// (sRGB). A channel below 0 counts as 0. A pixel is black if a number is missing in one of the bands.
///
/// # Panics
/// If the lengths do not fit.
pub fn mix(bands: &[&[f32]], mix: Mix<'_>, out: &mut [f32]) {
    assert!(bands.iter().all(|band| band.len() * 3 == out.len()));
    assert_eq!(mix.factors.len(), 3 * bands.len());
    each(out.chunks_mut(3 * PIECE).enumerate(), |(piece, out)| {
        let first = piece * PIECE;
        with_widest_vectors(Mixed { bands, first, mix, out });
    });
}

struct Mixed<'a> {
    bands: &'a [&'a [f32]],
    first: usize,
    mix: Mix<'a>,
    out: &'a mut [f32],
}

impl Work for Mixed<'_> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        let Mix {
            factors,
            offsets,
            how,
            saturation,
        } = self.mix;
        for (block, out) in self.out.chunks_mut(3 * BLOCK).enumerate() {
            let mut pixels = offsets.map(|offset| [offset; BLOCK]);
            let mut is_there = [true; BLOCK];
            for (c, band) in self.bands.iter().enumerate() {
                let mut numbers = [0.0; BLOCK];
                for (number, x) in numbers.iter_mut().zip(&band[self.first + block * BLOCK..]) {
                    *number = *x;
                }
                for i in 0..BLOCK {
                    is_there[i] &= numbers[i].is_finite();
                }
                for (pixels, factors) in pixels.iter_mut().zip(factors.chunks_exact(self.bands.len())) {
                    let factor = factors[c];
                    for i in 0..BLOCK {
                        pixels[i] += f64::from(numbers[i]) * factor;
                    }
                }
            }
            for channel in &mut pixels {
                for i in 0..BLOCK {
                    let is_above = is_there[i] & (channel[i] > 0.0) & (channel[i] < f64::INFINITY);
                    channel[i] = if is_above { channel[i] } else { 0.0 };
                }
            }
            how.show(&mut pixels);
            let [red, green, blue] = &mut pixels;
            for i in 0..BLOCK {
                let grey = 0.2126 * red[i] + 0.7152 * green[i] + 0.0722 * blue[i];
                for x in [&mut red[i], &mut green[i], &mut blue[i]] {
                    *x = for_screen(between_0_and_1(grey + saturation * (*x - grey)));
                }
            }
            put(&pixels, out);
        }
    }
}

/// The curve of sRGB for a number between 0 and 1.
#[inline(always)]
fn for_screen(x: f64) -> f64 {
    let low = 12.92 * x;
    let high = 1.055 * exp(ln(x) * (1.0 / 2.4)) - 0.055;
    if x <= 0.003_130_8 { low } else { high }
}

/// Red, green and blue next to each other. The last block can have fewer pixels.
#[inline(always)]
fn put<T: Real>(pixels: &Pixels, out: &mut [T]) {
    let mut rounded = [[T::NAN; BLOCK]; 3];
    for (rounded, pixels) in rounded.iter_mut().zip(pixels) {
        for i in 0..BLOCK {
            rounded[i] = T::of(pixels[i]);
        }
    }
    let [red, green, blue] = &rounded;
    for (out, ((r, g), b)) in out
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .zip(red.iter().zip(green).zip(blue))
    {
        *out = [*r, *g, *b];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOW: Lupton = Lupton { q: 8.0, stretch: 0.5 };

    /// The same for one pixel, step by step.
    fn slowly([r, g, b]: [f64; 3], how: Lupton) -> [f64; 3] {
        let brightness = (r + g + b) / 3.0;
        let shown = (how.q * brightness / how.stretch).asinh() * 0.1 / (0.1 * how.q).asinh();
        if !brightness.is_finite() {
            return [f64::NAN; 3];
        }
        let factor = if brightness > 0.0 { shown / brightness } else { 0.0 };
        let all = [r, g, b].map(|x| x * factor).map(|x| if x < 0.0 { 0.0 } else { x });
        let top = all.into_iter().fold(0.0, f64::max);
        all.map(|x| if top > 1.0 { x / top } else { x })
    }

    fn close(found: f64, expected: f64) -> bool {
        (found - expected).abs() <= 2e-7 || found.is_nan() && expected.is_nan()
    }

    #[test]
    fn colours_are_those_of_the_formula() {
        let numbers = |start: f32| (0..1000).map(move |i| (start * i as f32).sin() * (i as f32 / 100.0).exp() / 50.0);
        let mut bands = [0.3, 0.7, 1.9].map(|start| numbers(start).collect::<Vec<f32>>());
        (bands[0][3], bands[1][5], bands[2][7]) = (f32::NAN, f32::INFINITY, f32::NEG_INFINITY);
        let mut out = vec![-1.0; 3000];
        lupton(bands.each_ref().map(|band| &band[..]), 0.25, HOW, &mut out);
        for (i, found) in out.as_chunks::<3>().0.iter().enumerate() {
            let pixel = bands.each_ref().map(|band| f64::from(band[i]) - 0.25);
            let expected = slowly(pixel, HOW);
            for (found, expected) in found.iter().zip(expected) {
                assert!(
                    close(f64::from(*found), expected),
                    "{i} {pixel:?}: {found}, not {expected}"
                );
            }
        }
        // A pixel that lacks a band has no color.
        for i in [3, 5, 7] {
            assert!(out[3 * i..][..3].iter().all(|x| x.is_nan()));
        }
    }

    #[test]
    fn numbers_of_all_sizes_have_a_colour() {
        for size in [1e-300, 1e-30, 1.0, 1e30, 1e200, 1e307] {
            let mut out = [0.0_f64; 3];
            lupton([&[size], &[size / 2.0], &[0.0]], 0.0, HOW, &mut out);
            assert!(
                out[0] >= 0.0 && out[0] <= 1.0 && close(out[1] * 2.0, out[0]) && out[2] == 0.0,
                "{size}: {out:?}"
            );
            assert!(out[0] > 1.0 - 1e-15 || size < 10.0);
        }
    }

    #[test]
    fn a_mix_of_bands_is_what_the_screen_expects() {
        let bands: Vec<Vec<f32>> = (0..4)
            .map(|c| (0..500).map(|i| ((i * (c + 3)) % 97) as f32 * 0.02).collect())
            .collect();
        let mut bands: Vec<&[f32]> = bands.iter().map(|band| &band[..]).collect();
        let with_hole: Vec<f32> = bands[2]
            .iter()
            .enumerate()
            .map(|(i, &x)| if i == 9 { f32::NAN } else { x })
            .collect();
        bands[2] = &with_hole;
        let factors = [0.0, 0.0, 0.3, 0.7, 0.1, 0.5, 0.4, 0.0, 1.0, 0.25, 0.0, -0.1];
        let how = Mix {
            factors: &factors,
            offsets: [-0.2, 0.1, 0.0],
            how: HOW,
            saturation: 1.7,
        };
        let mut out = vec![-1.0; 1500];
        mix(&bands, how, &mut out);
        for (i, found) in out.as_chunks::<3>().0.iter().enumerate() {
            let channel = |c: usize| {
                let sum: f64 = (0..4).map(|b| f64::from(bands[b][i]) * factors[4 * c + b]).sum();
                sum + how.offsets[c]
            };
            let linear = slowly([0, 1, 2].map(|c| if i == 9 { 0.0 } else { channel(c).max(0.0) }), HOW);
            let grey = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2];
            for (found, x) in found.iter().zip(linear) {
                let x = (grey + 1.7 * (x - grey)).clamp(0.0, 1.0);
                let expected = if x <= 0.0031308 {
                    12.92 * x
                } else {
                    1.055 * x.powf(1.0 / 2.4) - 0.055
                };
                assert!(close(f64::from(*found), expected), "{i}: {found}, not {expected}");
            }
        }
        assert_eq!(out[27..30], [0.0; 3]);
    }

    #[test]
    fn pieces_fit_together() {
        let count = 2 * PIECE + 77;
        let band: Vec<f32> = (0..count).map(|i| i as f32 / count as f32).collect();
        let mut out = vec![0.0; 3 * count];
        lupton([&band, &band, &band], 0.0, HOW, &mut out);
        assert!(out.is_sorted() && out[0] == 0.0 && out[3 * count - 1] > 0.3);
        let mix_of = Mix {
            factors: &[1.0; 3],
            offsets: [0.0; 3],
            how: HOW,
            saturation: 1.0,
        };
        mix(&[&band], mix_of, &mut out);
        assert!(out.is_sorted() && out[0] == 0.0 && out[3 * count - 1] > 0.6);
    }
}
