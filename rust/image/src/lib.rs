//! What one does with the pixels of an image once it is in memory, wherever it came from.
//!
//! [`statistics`] has medians, quantiles and what else describes many numbers, [`clip`] finds the outliers, [`stretch`]
//! makes faint things visible next to bright ones, and [`windows`] has parts of images, turned if one likes, and larger
//! pixels. Each of them looks at the numbers as few times as it can, with all threads of [`bolide_base::pool`], and the
//! answers do not depend on how many there are.
//!
//! ```
//! use torchfits_image::statistics::{Partial, median_and_deviation};
//!
//! let pixels = [3.0f32, 1.0, 2.0, f32::NAN, 100.0, 4.0];
//! let mut room = pixels;
//! let [median, deviation] = median_and_deviation(Partial::new(&pixels, None), &mut room);
//! assert_eq!(median, 3.0); // of the five that are there
//! assert_eq!(deviation, 1.4826); // which the outlier does not change
//! ```
#![forbid(unsafe_code)]

use std::convert::Infallible;

use bolide_base::pool;

pub mod clip;
pub mod colours;
pub mod contrast;
mod math;
pub mod pixels;
#[cfg(feature = "python")]
pub mod python;
pub mod statistics;
pub mod stretch;
pub mod tiles;
pub mod weighted;
pub mod windows;

/// Numbers that a thread takes at a time. The caches hold them, and other threads wait less long than they work.
const PIECE: usize = 1 << 16;

/// Some work that cannot fail, for each of these.
fn each<T: Send>(parts: impl Iterator<Item = T>, work: impl Fn(T) + Sync) {
    let done = pool::run_each(parts.collect(), usize::MAX, |part| {
        work(part);
        Ok::<_, Infallible>(())
    });
    let Ok(()) = done;
}
