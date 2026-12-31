//! The operations of `include/kernels.h`: how a kernel is called, which of the built-in ones is the best for this
//! processor, and the scalar ones, which run everywhere.
//!
//! Raw pointers leave the core only here. A [`Cell`] can only be made from a slice that includes the padding, and the
//! calls compare the lengths of all slices first, so a kernel that keeps the contract stays inside them.

use std::ffi::{CStr, c_int};
use std::marker::PhantomData;
use std::ops::Range;
use std::{ptr, slice};

pub use bolide_base::stores::prefetch;
#[cfg(all(target_arch = "x86_64", not(target_env = "msvc")))]
use bolide_pack::wide::has_avx2;

use crate::hcompress;
use crate::rice::{self, Rice, State};

/// Bytes after every stream that a kernel may read (`BL_PADDING`).
pub const PADDING: usize = 8;
/// How the pixels that `rice_cells` writes are aligned, in pixels.
pub const ALIGNMENT: usize = 64 / size_of::<i32>();

const HAS_BLANK: i32 = 1;
const EXACT_ZERO: i32 = 2;
/// Pixels that are exactly 0 have this code, when the dithering knows one.
pub const ZERO_CODE: i32 = -2147483646;

const SMOOTH: i32 = 1;
const WIDE: i32 = 2;
/// Larger tiles are damaged for a kernel (`BL_TILE_ROWS` and `BL_TILE_PIXELS`).
const TILE_ROWS: usize = 1 << 22;
const TILE_PIXELS: usize = 1 << 28;

/// `bl_cell`: a run of pixels that can be decoded on its own.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Cell<'a> {
    src: *const u8,
    len: u32,
    from: State,
    stream: PhantomData<&'a [u8]>,
}

impl<'a> Cell<'a> {
    /// `padded` is the stream followed by [`PADDING`] more bytes.
    pub fn new(padded: &'a [u8], from: State) -> Self {
        let len = padded.len().checked_sub(PADDING).and_then(|len| len.try_into().ok());
        let len = len.expect("a stream has its padding and is shorter than 4 GB");
        Cell {
            src: padded.as_ptr(),
            len,
            from,
            stream: PhantomData,
        }
    }

    /// The cell that starts here in the same stream.
    #[inline(always)]
    pub fn go_on(&mut self, from: State) {
        self.from = from;
    }
}

/// `bl_scaling`
#[repr(C)]
pub struct RawScaling {
    scale: f64,
    zero: f64,
    dither: *const f32,
    blank: i32,
    flags: i32,
}

/// `bl_box`: a rectangle of one compressed tile.
#[repr(C)]
pub struct RawBox {
    src: *const u8,
    len: u32,
    rows: i32,
    cols: i32,
    y: i32,
    x: i32,
    height: i32,
    width: i32,
    out: *mut i32,
    pitch: i64,
}

pub type RiceCells = unsafe extern "C" fn(*const Cell<'_>, i64, c_int, c_int, c_int, *mut i32, *mut State) -> i32;
pub type ToFloat32 = unsafe extern "C" fn(*const i32, i64, *const RawScaling, *mut f32) -> i32;
pub type HcompressBoxes = unsafe extern "C" fn(*const RawBox, i64, c_int, *mut u8) -> i32;

/// What turns the stored integers of a tile into physical values.
#[derive(Clone, Copy, Debug)]
pub struct Scaling {
    pub scale: f64,
    pub zero: f64,
    /// The stored integer of missing pixels.
    pub blank: Option<i64>,
}

impl Scaling {
    /// The integers are the values, and none is missing.
    pub const NONE: Scaling = Scaling {
        scale: 1.0,
        zero: 0.0,
        blank: None,
    };

    /// Whether integers of up to 32 bits can be missing pixels, and which one it is then. A number that does not fit
    /// into 32 bits is no pixel's.
    pub fn small_blank(&self) -> (bool, i32) {
        let blank = self.blank.and_then(|blank| i32::try_from(blank).ok());
        (blank.is_some(), blank.unwrap_or(0))
    }
}

/// Engines that `build.rs` compiles into the library, where the compiler for C knows the language of GCC.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(target_env = "msvc")))]
macro_rules! engines {
    ($($rice_cells:ident)*, $($to_float32:ident)*, $($hcompress_boxes:ident)*) => {
        unsafe extern "C" {
            $(fn $rice_cells(
                cells: *const Cell<'_>,
                n_cells: i64,
                bytepix: c_int,
                block: c_int,
                n_px: c_int,
                out: *mut i32,
                to: *mut State,
            ) -> i32;)*
            $(fn $to_float32(stored: *const i32, n: i64, how: *const RawScaling, out: *mut f32) -> i32;)*
            $(fn $hcompress_boxes(boxes: *const RawBox, n_boxes: i64, flags: c_int, is_damaged: *mut u8) -> i32;)*
        }
    };
}
#[cfg(all(target_arch = "x86_64", not(target_env = "msvc")))]
engines!(
    bl_rice_cells_avx512 bl_rice_cells_avx2,
    bl_to_float32_avx512 bl_to_float32_avx2,
    bl_hcompress_boxes_avx512 bl_hcompress_boxes_avx2
);
#[cfg(all(target_arch = "aarch64", not(target_env = "msvc")))]
engines!(bl_rice_cells_neon, bl_to_float32_neon, bl_hcompress_boxes_portable);

/// For fewer cells than this in one call, the scalar kernel is faster than those that decode many cells at once.
pub const FEW_CELLS: usize = 3;

/// The kernels in use.
#[derive(Clone, Copy)]
pub struct Kernels {
    /// What the built-in ones are made for.
    pub name: &'static CStr,
    rice_cells: RiceCells,
    to_float32: ToFloat32,
    hcompress_boxes: HcompressBoxes,
    guests: Guests,
}

/// Which kernels belong to somebody else, who wants to see them at work.
#[derive(Clone, Copy, Default)]
struct Guests {
    rice_cells: bool,
    to_float32: bool,
    hcompress_boxes: bool,
}

impl Default for Kernels {
    /// The fastest ones in the library that this processor can run.
    fn default() -> Self {
        let choose = |name, rice_cells, to_float32, hcompress_boxes| Kernels {
            name,
            rice_cells,
            to_float32,
            hcompress_boxes,
            guests: Guests::default(),
        };
        #[cfg(all(target_arch = "x86_64", not(target_env = "msvc")))]
        {
            // The engines for AVX2 are compiled with all that comes with it.
            let has_avx2 = has_avx2();
            // AVX-512 comes with all of these since Ice Lake and Zen 4. Older processors slow down when they use it.
            let has_avx512 = is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512cd")
                && is_x86_feature_detected!("avx512dq")
                && is_x86_feature_detected!("avx512vl")
                && is_x86_feature_detected!("avx512vbmi")
                && is_x86_feature_detected!("avx512vbmi2")
                && is_x86_feature_detected!("avx512bitalg")
                && is_x86_feature_detected!("gfni");
            if has_avx2 && has_avx512 {
                return choose(
                    c"avx512",
                    bl_rice_cells_avx512,
                    bl_to_float32_avx512,
                    bl_hcompress_boxes_avx512,
                );
            }
            if has_avx2 {
                return choose(c"avx2", bl_rice_cells_avx2, bl_to_float32_avx2, bl_hcompress_boxes_avx2);
            }
        }
        #[cfg(all(target_arch = "aarch64", not(target_env = "msvc")))]
        return choose(
            c"neon",
            bl_rice_cells_neon,
            bl_to_float32_neon,
            bl_hcompress_boxes_portable,
        );
        #[allow(unreachable_code)]
        choose(
            c"scalar",
            bl_rice_cells_scalar,
            bl_to_float32_scalar,
            bl_hcompress_boxes_scalar,
        )
    }
}

impl Kernels {
    /// Use another kernel, or the built-in one again.
    ///
    /// # Safety
    /// The kernel keeps every rule of `rust/docs/contract.md`.
    pub unsafe fn use_rice_cells(&mut self, kernel: Option<RiceCells>) {
        self.rice_cells = kernel.unwrap_or(Kernels::default().rice_cells);
        self.guests.rice_cells = kernel.is_some();
    }

    /// Use another kernel, or the built-in one again.
    ///
    /// # Safety
    /// The kernel keeps every rule of `rust/docs/contract.md`.
    pub unsafe fn use_to_float32(&mut self, kernel: Option<ToFloat32>) {
        self.to_float32 = kernel.unwrap_or(Kernels::default().to_float32);
        self.guests.to_float32 = kernel.is_some();
    }

    /// Use another kernel, or the built-in one again.
    ///
    /// # Safety
    /// The kernel keeps every rule of `rust/docs/contract.md`.
    pub unsafe fn use_hcompress_boxes(&mut self, kernel: Option<HcompressBoxes>) {
        self.hcompress_boxes = kernel.unwrap_or(Kernels::default().hcompress_boxes);
        self.guests.hcompress_boxes = kernel.is_some();
    }

    /// Whether any of them belongs to somebody else.
    pub fn has_guests(&self) -> bool {
        let Guests {
            rice_cells,
            to_float32,
            hcompress_boxes,
        } = self.guests;
        rice_cells || to_float32 || hcompress_boxes
    }

    /// Decode cells of `n_px` pixels each. Returns whether the kernel reported damage.
    pub fn rice_cells(&self, cells: &[Cell], rice: Rice, n_px: usize, out: &mut [i32], to: &mut [State]) -> bool {
        assert!(n_px > 0 && cells.len().checked_mul(n_px) == Some(out.len()) && cells.len() == to.len());
        assert!(out.as_ptr().align_offset(ALIGNMENT * size_of::<i32>()) == 0);
        let n_px = n_px.try_into().expect("a cell is shorter than 2^31 pixels");
        let kernel = if cells.len() < FEW_CELLS && !self.guests.rice_cells {
            bl_rice_cells_scalar
        } else {
            self.rice_cells
        };
        // SAFETY: every cell borrows its stream and the padding, and `out` and `to` are as long as the contract says.
        let status = unsafe {
            kernel(
                cells.as_ptr(),
                cells.len() as i64,
                rice.bytepix,
                rice.block,
                n_px,
                out.as_mut_ptr(),
                to.as_mut_ptr(),
            )
        };
        status != 0
    }

    /// Decode cells of `n_px` pixels each that follow each other in one stream, of which only the first state is known.
    /// `padded` is the stream followed by [`PADDING`] more bytes. Returns whether a kernel reported damage.
    pub fn rice_run(
        &self,
        padded: &[u8],
        from: State,
        rice: Rice,
        n_px: usize,
        out: &mut [i32],
        to: &mut [State],
    ) -> bool {
        assert!(n_px > 0 && out.len().div_ceil(n_px) == to.len());
        if !self.guests.rice_cells {
            let stream = &padded[..padded.len() - PADDING];
            rice::decode_cells(stream, from, rice, n_px, out, to);
            return false;
        }
        let (mut from, mut is_damaged) = (from, false);
        for (pixels, to) in out.chunks_mut(n_px).zip(to) {
            let (cell, to) = (Cell::new(padded, from), slice::from_mut(to));
            is_damaged |= self.rice_cells(&[cell], rice, pixels.len(), pixels, to);
            from = to[0];
        }
        is_damaged
    }

    /// Convert stored integers to float32, which `out` holds as bytes. With `dither` there is one random number per
    /// pixel, and `exact_zero` says whether the code for zero is in use.
    pub fn to_float32(&self, stored: &[i32], how: &Scaling, dither: Option<&[f32]>, exact_zero: bool, out: &mut [u8]) {
        let (n, out) = (stored.len(), out.as_chunks_mut::<{ size_of::<f32>() }>().0);
        assert!(n == out.len() && dither.is_none_or(|dither| dither.len() == n));
        let out: *mut f32 = out.as_mut_ptr().cast();
        assert!(out.is_aligned());
        let (has_blank, blank) = how.small_blank();
        let raw = RawScaling {
            scale: how.scale,
            zero: how.zero,
            dither: dither.map_or(ptr::null(), <[f32]>::as_ptr),
            blank,
            flags: if has_blank { HAS_BLANK } else { 0 } | if exact_zero { EXACT_ZERO } else { 0 },
        };
        // SAFETY: the three arrays are equally long, and `raw` lives until the call is over.
        unsafe { (self.to_float32)(stored.as_ptr(), n as i64, &raw, out) };
    }

    /// Decode a box, which is a range of rows and one of columns, of a tile with `shape` = (rows, columns). `padded` is
    /// the stream followed by [`PADDING`] more bytes, and `out` gets the pixels row by row. None means that the stream
    /// is damaged.
    pub fn hcompress_box(
        &self,
        padded: &[u8],
        shape: (usize, usize),
        (rows, columns): (Range<usize>, Range<usize>),
        wide: bool,
        smooth: bool,
        out: &mut [i32],
    ) -> Option<()> {
        assert!(rows.end <= shape.0 && columns.end <= shape.1 && !out.is_empty());
        assert!(rows.len().checked_mul(columns.len()) == Some(out.len()));
        let int = |n: usize| c_int::try_from(n).ok();
        let raw = RawBox {
            src: padded.as_ptr(),
            len: padded.len().checked_sub(PADDING)?.try_into().ok()?,
            rows: int(shape.0)?,
            cols: int(shape.1)?,
            y: int(rows.start)?,
            x: int(columns.start)?,
            height: int(rows.len())?,
            width: int(columns.len())?,
            out: out.as_mut_ptr(),
            pitch: columns.len() as i64,
        };
        let is_large = shape.0 > TILE_ROWS || shape.0.saturating_mul(shape.1) > TILE_PIXELS;
        let kernel = if is_large {
            bl_hcompress_boxes_scalar
        } else {
            self.hcompress_boxes
        };
        let wide = wide || shape.0.max(shape.1) > hcompress::most_side(2);
        let flags = if wide { WIDE } else { 0 } | if smooth { SMOOTH } else { 0 };
        let mut is_damaged = 0;
        // SAFETY: the box lies in its tile, `padded` includes the padding, and `out` has a pixel for each of the box.
        let status = unsafe { kernel(&raw, 1, flags, &mut is_damaged) };
        (status == 0).then_some(())
    }
}

/// The first `n` pixels of a buffer that are aligned as `rice_cells` wants them. The buffer grows when it is too small.
pub fn aligned(buffer: &mut Vec<i32>, n: usize) -> &mut [i32] {
    if buffer.len() < n + ALIGNMENT {
        buffer.resize(n + ALIGNMENT, 0);
    }
    let first = buffer.as_ptr().align_offset(ALIGNMENT * size_of::<i32>());
    &mut buffer[first..first + n]
}

/// `rice_cells` for every processor.
///
/// # Safety
/// The arguments follow `include/kernels.h`.
#[cfg_attr(feature = "c", unsafe(no_mangle))]
pub unsafe extern "C" fn bl_rice_cells_scalar(
    cells: *const Cell<'_>,
    n_cells: i64,
    bytepix: c_int,
    block: c_int,
    n_px: c_int,
    out: *mut i32,
    to: *mut State,
) -> i32 {
    if n_cells > 0 && (cells.is_null() || out.is_null() || to.is_null()) {
        return -1;
    }
    let how = Rice { bytepix, block };
    for i in 0..n_cells as usize {
        // SAFETY: the caller hands over `n_cells` cells with their streams, and for each `n_px` pixels and a state.
        unsafe {
            let cell = &*cells.add(i);
            let stream = slice::from_raw_parts(cell.src, cell.len as usize);
            let pixels = slice::from_raw_parts_mut(out.add(i * n_px as usize), n_px as usize);
            to.add(i).write(rice::decode(stream, cell.from, how, pixels));
        }
    }
    0
}

/// `to_float32` for every processor.
///
/// # Safety
/// The arguments follow `include/kernels.h`.
#[cfg_attr(feature = "c", unsafe(no_mangle))]
pub unsafe extern "C" fn bl_to_float32_scalar(
    stored: *const i32,
    n: i64,
    how: *const RawScaling,
    out: *mut f32,
) -> i32 {
    if n <= 0 || stored.is_null() || how.is_null() || out.is_null() {
        return if n <= 0 { 0 } else { -1 };
    }
    // SAFETY: the caller hands over `n` pixels, room for `n` values, and `n` random numbers unless `dither` is null.
    let (how, stored, out, dither) = unsafe {
        let (how, n) = (&*how, n as usize);
        let dither = (!how.dither.is_null()).then(|| slice::from_raw_parts(how.dither, n));
        (
            how,
            slice::from_raw_parts(stored, n),
            slice::from_raw_parts_mut(out, n),
            dither,
        )
    };
    match dither {
        None => {
            for (value, &pixel) in out.iter_mut().zip(stored) {
                *value = (f64::from(pixel) * how.scale + how.zero) as f32;
            }
        }
        Some(dither) => {
            for ((value, &pixel), &random) in out.iter_mut().zip(stored).zip(dither) {
                *value = ((f64::from(pixel) - f64::from(random) + 0.5) * how.scale + how.zero) as f32;
            }
        }
    }
    let mut replace = |code: i32, by: f32| {
        for (value, &pixel) in out.iter_mut().zip(stored) {
            *value = if pixel == code { by } else { *value };
        }
    };
    if how.flags & EXACT_ZERO != 0 {
        replace(ZERO_CODE, 0.0);
    }
    if how.flags & HAS_BLANK != 0 {
        replace(how.blank, f32::NAN);
    }
    0
}

/// `hcompress_boxes` for every processor. It also takes tiles that are too large for the others.
///
/// # Safety
/// The arguments follow `include/kernels.h`.
#[cfg_attr(feature = "c", unsafe(no_mangle))]
pub unsafe extern "C" fn bl_hcompress_boxes_scalar(
    boxes: *const RawBox,
    n_boxes: i64,
    flags: c_int,
    is_damaged: *mut u8,
) -> i32 {
    let mut status = 0;
    for i in 0..n_boxes as usize {
        // SAFETY: the caller hands over `n_boxes` boxes with their streams, and a byte for each.
        let (raw, stream) = unsafe {
            let raw = &*boxes.add(i);
            (raw, slice::from_raw_parts(raw.src, raw.len as usize))
        };
        let range = |start: i32, n: i32| start as usize..start as usize + n as usize;
        // SAFETY: a box has `width` pixels in each of its rows, and no two rows share any.
        let rows = (0..raw.height as isize)
            .map(|y| unsafe { slice::from_raw_parts_mut(raw.out.offset(y * raw.pitch as isize), raw.width as usize) });
        let (shape, wanted) = (
            (raw.rows as usize, raw.cols as usize),
            (range(raw.y, raw.height), range(raw.x, raw.width)),
        );
        let decoded = hcompress::decode(stream, shape, wanted, flags & WIDE != 0, flags & SMOOTH != 0, rows);
        // SAFETY: as above.
        unsafe { is_damaged.add(i).write(decoded.is_none().into()) };
        status |= -i32::from(decoded.is_none());
    }
    status
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nobody_is_a_guest_after_the_built_in_kernels_are_back() {
        let mut kernels = Kernels::default();
        assert!(!kernels.has_guests());
        for i in 0..3 {
            for is_guest in [true, false] {
                // SAFETY: nobody calls them.
                unsafe {
                    match i {
                        0 => kernels.use_rice_cells(is_guest.then_some(bl_rice_cells_scalar)),
                        1 => kernels.use_to_float32(is_guest.then_some(bl_to_float32_scalar)),
                        _ => kernels.use_hcompress_boxes(is_guest.then_some(bl_hcompress_boxes_scalar)),
                    }
                }
                assert_eq!(kernels.has_guests(), is_guest, "{i}");
            }
        }
    }
}
