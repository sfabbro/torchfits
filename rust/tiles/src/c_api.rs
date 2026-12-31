//! The C interface, which `include/torchfits.h` describes.
//!
//! References in these signatures are pointers in C, and an [`Option`] is one that can be NULL. What they point to is
//! up to the caller. Everything else is checked, and no panic crosses this border.

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::mem::MaybeUninit;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::ptr::{self, NonNull};
use std::slice;
use std::sync::Arc;

use bolide_base::{recent, steady};
use bolide_pack::deflate::{Packer, Wrapper};

use crate::blocks;
use crate::c_files;
use crate::disk::{Keep, Reading};
use crate::encode::rice::Writer;
use crate::hdus::Name;
use crate::held::Held;
use crate::image::{Cost, Image, Options};
use crate::kernels::{HcompressBoxes, Kernels, RiceCells, ToFloat32};
use crate::layout::{Layout, MOST_AXES, OUTSIDE};
use crate::many::{Boxes, no_image};
use crate::numbers::{DO_NOT_FIT, Type};
use crate::rice::State;
use crate::{Error, Result, file_error};

const OK: i32 = 0;
const ARGUMENT: i32 = 1;
const FILE: i32 = 2;
const INTERNAL: i32 = 3;
/// `BL_VERSION_0`, the version 0 itself, where 0 is any.
const VERSION_0: i64 = i64::MIN;

thread_local! {
    static ERROR: RefCell<CString> = RefCell::default();
    /// The last header that somebody has asked for.
    static HEADER: RefCell<CString> = RefCell::default();
}

/// `bl_options`
#[repr(C)]
pub struct RawOptions {
    hdu: i64,
    header: i64,
    index: *const c_char,
    cell_px: i64,
    keep: i32,
    readers: i32,
    gap: i64,
    name: *const c_char,
    version: i64,
}

/// `bl_about`
#[repr(C)]
pub struct About {
    hdu: i64,
    bitpix: i32,
    stored: Type,
    values: Type,
    is_compressed: i32,
    bytepix: i32,
    block: i32,
    cell_px: i64,
    tiles: i64,
    axes: i64,
    shape: [i64; MOST_AXES],
    tile: [i64; MOST_AXES],
    is_whole: i32,
    unread: i32,
    compression: *const c_char,
}

/// `bl_tile`
#[repr(C)]
#[derive(Hash)]
pub struct RawTile {
    pixels: i64,
    bytes: i64,
    cells: i64,
    states: *const State,
}

/// Do some work, and turn a failure into a code and a text.
fn run(work: impl FnOnce() -> Result<()>) -> i32 {
    let (code, text) = match catch_unwind(AssertUnwindSafe(work)) {
        Ok(Ok(())) => return OK,
        Ok(Err(Error::Argument(text))) => (ARGUMENT, text),
        Ok(Err(Error::File(text))) => (FILE, text),
        Err(_) => (
            INTERNAL,
            "this is a bug in torchfits, and stderr says where".to_string(),
        ),
    };
    ERROR.set(CString::new(text.replace('\0', "?")).unwrap_or_default());
    code
}

/// What a pointer of the caller leads to, which may be NULL only by mistake.
fn given<T>(pointer: Option<T>, what: &str) -> Result<T> {
    pointer.ok_or_else(|| Error::Argument(format!("{what} is NULL")))
}

/// A number that cannot be negative.
fn size(name: &str, value: i64) -> Result<usize> {
    value
        .try_into()
        .map_err(|_| Error::Argument(format!("{name} = {value} is negative")))
}

/// # Safety
/// `text` is null or a C string that lives as long as the result.
unsafe fn path<'a>(text: *const c_char) -> Result<Option<&'a Path>> {
    if text.is_null() {
        return Ok(None);
    }
    // SAFETY: the caller says so.
    let name = unsafe { CStr::from_ptr(text) };
    let not_a_name = || Error::Argument(format!("the name {name:?} is not in UTF-8"));
    c_files::path(name.to_bytes()).map(Some).ok_or_else(not_a_name)
}

/// So many things of the caller. There may be nothing at a null pointer.
///
/// # Safety
/// `first` points to `n` of them, which stay as they are for as long as the result is in use.
unsafe fn list<'a, T>(first: *const T, n: usize, what: &str) -> Result<&'a [T]> {
    if n == 0 {
        return Ok(&[]);
    }
    given(NonNull::new(first.cast_mut()), what)?;
    if n > isize::MAX as usize / size_of::<T>() {
        return Err(Error::Argument(format!("no memory could hold {what} with {n} numbers")));
    }
    // SAFETY: the caller says so, and no array is larger than this.
    Ok(unsafe { slice::from_raw_parts(first, n) })
}

/// The boxes of a request: where they start, and their shape.
///
/// # Safety
/// `starts` points to `n` times as many numbers as the image has axes, and `shape` to one for each axis.
unsafe fn boxes<'a>(layout: &Layout, starts: *const i64, n: i64, shape: *const i64) -> Result<(&'a [i64], Vec<usize>)> {
    let axes = layout.grid.shape.len();
    given(NonNull::new(shape.cast_mut()), "the shape of the boxes")?;
    // SAFETY: the caller says so.
    let shape = unsafe { slice::from_raw_parts(shape, axes) };
    let shape = shape
        .iter()
        .map(|&side| size("the side of a box", side))
        .collect::<Result<_>>()?;
    let count = size("n", n)?.saturating_mul(axes);
    // SAFETY: the caller says so.
    Ok((unsafe { list(starts, count, "the start of the boxes") }?, shape))
}

#[unsafe(no_mangle)]
pub extern "C" fn bl_error() -> *const c_char {
    ERROR.with_borrow(|text| text.as_ptr())
}

/// Open an image, and write where it is.
///
/// # Safety
/// `index` and `name` of the options are null or C strings.
unsafe fn open(
    options: Option<&RawOptions>,
    image: Option<&mut MaybeUninit<*mut Held>>,
    open: impl FnOnce(Option<Name>, &Options) -> Result<Held>,
) -> i32 {
    run(|| {
        let image = given(image, "the place for the image")?;
        image.write(ptr::null_mut());
        let default = RawOptions {
            hdu: -1,
            header: -1,
            index: ptr::null(),
            cell_px: 0,
            keep: 1,
            readers: 0,
            gap: -1,
            name: ptr::null(),
            version: 0,
        };
        let options = options.unwrap_or(&default);
        // -1 stands for nothing, and so does 0 where a number has to be positive.
        let or_none = |name, number, none| {
            if number == none {
                Ok(None)
            } else {
                size(name, number).map(Some)
            }
        };
        let name = (!options.name.is_null()).then(|| {
            // SAFETY: the caller says so.
            let name = unsafe { CStr::from_ptr(options.name) }.to_string_lossy();
            let version = match options.version {
                0 => None,
                VERSION_0 => Some(0),
                version => Some(version),
            };
            Name::new(&name, version)
        });
        let options = Options {
            hdu: or_none("hdu", options.hdu, -1)?,
            header: or_none("header", options.header, -1)?.map(|start| start as u64),
            // SAFETY: the caller says so.
            index: unsafe { path(options.index) }?,
            cell_px: or_none("cell_px", options.cell_px, 0)?,
            keep: match options.keep {
                0 => Keep::Nothing,
                2 => Keep::Mapped,
                _ => Keep::Copied,
            },
            reading: Reading {
                readers: or_none("readers", options.readers.into(), 0)?,
                gap: or_none("gap", options.gap, -1)?.map(|gap| gap as u64),
            },
        };
        image.write(Box::into_raw(Box::new(open(name.transpose()?, &options)?)));
        Ok(())
    })
}

/// # Safety
/// `file` is null or a C string, and `options` are as for `open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_open(
    file: *const c_char,
    options: Option<&RawOptions>,
    image: Option<&mut MaybeUninit<*mut Held>>,
) -> i32 {
    // SAFETY: the caller says so.
    unsafe {
        open(options, image, |hdu, options| {
            let file = given(path(file)?, "the path")?;
            Held::open(file, hdu, options)
        })
    }
}

/// # Safety
/// `file` is an open descriptor, and `options` are as for `open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_open_file(
    file: c_int,
    options: Option<&RawOptions>,
    image: Option<&mut MaybeUninit<*mut Held>>,
) -> i32 {
    // SAFETY: the caller says so.
    unsafe {
        open(options, image, |hdu, options| {
            if file < 0 {
                return Err(Error::Argument(format!("{file} is no descriptor")));
            }
            let own = c_files::open(file).map_err(|error| file_error!("the descriptor {file}: {error}"))?;
            Held::from_file(own, hdu, options)
        })
    }
}

/// Bytes of the caller.
struct Foreign(&'static [u8]);

impl AsRef<[u8]> for Foreign {
    fn as_ref(&self) -> &[u8] {
        self.0
    }
}

/// # Safety
/// `bytes` points to `n` of them, which nobody changes or frees before the image is closed, and `options` are as for
/// `open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_open_memory(
    bytes: *const u8,
    n: i64,
    options: Option<&RawOptions>,
    image: Option<&mut MaybeUninit<*mut Held>>,
) -> i32 {
    // SAFETY: the caller says so.
    unsafe {
        open(options, image, |hdu, options| {
            let bytes = list(bytes, size("the size of the file", n)?, "the memory of the file")?;
            Held::from_memory(Arc::new(Foreign(bytes)), hdu, options)
        })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn bl_close(image: Option<Box<Held>>) {
    run(|| {
        drop(image);
        Ok(())
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn bl_descriptor(image: Option<&Held>) -> c_int {
    let descriptor = |image: &Held| image.last().file().map(c_files::descriptor);
    image.and_then(descriptor).unwrap_or(-1)
}

#[unsafe(no_mangle)]
pub extern "C" fn bl_warning(image: Option<&Held>) -> *const c_char {
    image.and_then(Held::warning).map_or(ptr::null(), CStr::as_ptr)
}

#[unsafe(no_mangle)]
pub extern "C" fn bl_header(image: Option<&Held>, text: Option<&mut MaybeUninit<*const c_char>>) -> i32 {
    run(|| {
        let text = given(text, "the place for the header")?;
        let header = given(image, "the image")?.with(Image::header)?;
        HEADER.set(CString::new(header).expect("a header has no zeros"));
        text.write(HEADER.with_borrow(|header| header.as_ptr()));
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn bl_memory(image: Option<&Held>) -> i64 {
    image.map_or(0, |image| image.last().memory() as i64)
}

#[unsafe(no_mangle)]
pub extern "C" fn bl_keep_unpacked(bytes: i64) {
    recent::limit(bytes.max(0) as usize);
}

#[unsafe(no_mangle)]
pub extern "C" fn bl_build_index(image: Option<&Held>, threads: i32) -> i32 {
    run(|| {
        let threads = size("threads", threads.into())?;
        given(image, "the image")?.with(|image| {
            image.build_index(threads)?;
            image.look_at_file()
        })
    })
}

/// # Safety
/// `file` is null or a C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_save_index(image: Option<&Held>, file: *const c_char) -> i32 {
    run(|| {
        // SAFETY: the caller says so.
        let file = given(unsafe { path(file) }?, "the path")?;
        let mut tries = 0;
        given(image, "the image")?.with(|image| {
            image.save_index(file)?;
            image.look_at_file()?;
            // No try is the same as another one, because this one has not looked at what it has written.
            tries += 1;
            Ok(tries)
        })?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn bl_describe(image: Option<&Held>, about: Option<&mut MaybeUninit<About>>) -> i32 {
    run(|| {
        let about = given(about, "the place for the description")?;
        about.write(describe(&given(image, "the image")?.last()));
        Ok(())
    })
}

fn describe(image: &Image) -> About {
    let layout = image.layout();
    let sides = |sides: &[usize]| {
        let mut all = [0; MOST_AXES];
        all.iter_mut().zip(sides).for_each(|(to, &side)| *to = side as i64);
        all
    };
    let bits = 8 * layout.kind.size() as i32;
    About {
        hdu: layout.hdu as i64,
        bitpix: if layout.kind.is_float() { -bits } else { bits },
        stored: layout.kind.into(),
        values: layout.values,
        is_compressed: layout.is_compressed.into(),
        bytepix: layout.rice.bytepix,
        block: layout.rice.block,
        cell_px: image.index().cell_px as i64,
        tiles: layout.tiles.len() as i64,
        axes: layout.grid.shape.len() as i64,
        shape: sides(&layout.grid.shape),
        tile: sides(&layout.grid.tile),
        is_whole: layout.is_whole().into(),
        unread: layout.unread,
        compression: layout.codec.map_or(ptr::null(), CStr::as_ptr),
    }
}

/// Memory of the caller that belongs to a request: the number for pixels outside of the image, if there is one, and the
/// room for all pixels.
///
/// # Safety
/// `fill` points to a number of this type, and `out` to room for so many boxes, which nobody else uses.
unsafe fn numbers<'a>(
    to: Type,
    n: i64,
    shape: &[usize],
    fill: Option<NonNull<u8>>,
    out: *mut c_void,
) -> Result<(Option<&'a [u8]>, &'a mut [u8])> {
    let bytes = shape
        .iter()
        .try_fold(n as usize * to.size(), |size, &side| size.checked_mul(side))
        .and_then(|bytes| i64::try_from(bytes).ok());
    let bytes = bytes.ok_or_else(|| Error::Argument("no memory could hold the output".to_string()))?;
    // SAFETY: the caller says so, and no array is larger than this.
    let out = unsafe { room(out.cast(), bytes) }?;
    // SAFETY: as above.
    let fill = fill.map(|fill| unsafe { slice::from_raw_parts(fill.as_ptr(), to.size()) });
    Ok((fill, out))
}

fn type_of(number: i32) -> Result<Type> {
    let to = Type::ALL.into_iter().find(|&known| known as i32 == number);
    to.ok_or_else(|| Error::Argument("there is no such type".to_string()))
}

/// The same error with what the caller can do about it.
fn with_advice(error: Error, is_raw: bool) -> Error {
    match error {
        Error::Argument(text) if OUTSIDE.iter().any(|&outside| text.contains(outside)) => {
            Error::Argument(format!("{text}. With a number for the pixels outside (`fill`), it may"))
        }
        Error::File(text) if !is_raw && text.contains(DO_NOT_FIT) => {
            Error::File(format!("{text}. dtype=\"float32\" reads them"))
        }
        error => error,
    }
}

/// Read boxes, and give the pixels outside of the image a number if there is one.
///
/// # Safety
/// `starts` and `shape` are as for `boxes`, and `fill` and `out` as for `numbers`.
#[allow(clippy::too_many_arguments)]
unsafe fn read(
    image: Option<&Held>,
    to: i32,
    is_raw: bool,
    starts: *const i64,
    n: i64,
    shape: *const i64,
    threads: i32,
    fill: Option<NonNull<u8>>,
    out: *mut c_void,
) -> Result<()> {
    let to = type_of(to)?;
    let (threads, image) = (size("threads", threads.into())?, given(image, "the image")?);
    let last = image.last();
    let layout = last.layout();
    layout.check_type(to, is_raw)?;
    // SAFETY: the caller says so.
    let (starts, shape) = unsafe { boxes(layout, starts, n, shape) }?;
    // SAFETY: as above.
    let (fill, out) = unsafe { numbers(to, n, &shape, fill, out) }?;
    let read = |image: &Image| {
        match fill {
            Some(fill) => image.read_filled(to, is_raw, starts, &shape, threads, fill, out),
            None => image.read(to, is_raw, starts, &shape, threads, out),
        }?;
        Ok(steady::filled(out))
    };
    let done = image.with(read).map(drop);
    done.map_err(|error| with_advice(error, is_raw))
}

/// # Safety
/// `starts` and `shape` are as for `boxes`, and `out` points to room for all pixels that nobody else uses.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_read(
    image: Option<&Held>,
    to: i32,
    is_raw: i32,
    starts: *const i64,
    n: i64,
    shape: *const i64,
    threads: i32,
    out: *mut c_void,
) -> i32 {
    // SAFETY: the caller says so.
    run(|| unsafe { read(image, to, is_raw != 0, starts, n, shape, threads, None, out) })
}

/// # Safety
/// As for `bl_read`, and `fill` points to a number of the type `to`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_read_filled(
    image: Option<&Held>,
    to: i32,
    is_raw: i32,
    starts: *const i64,
    n: i64,
    shape: *const i64,
    threads: i32,
    fill: *const c_void,
    out: *mut c_void,
) -> i32 {
    run(|| {
        let fill = given(NonNull::new(fill.cast_mut().cast()), "the number for pixels outside")?;
        // SAFETY: the caller says so.
        unsafe { read(image, to, is_raw != 0, starts, n, shape, threads, Some(fill), out) }
    })
}

/// # Safety
/// `images` points to so many of them or NULL, and `which` to `n` numbers. `starts` and `shape` are as for `boxes`,
/// `fill` is NULL or as for `numbers`, and so is `out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_read_many(
    images: *const Option<&Held>,
    n_images: i64,
    which: *const i64,
    to: i32,
    is_raw: i32,
    starts: *const i64,
    n: i64,
    shape: *const i64,
    threads: i32,
    fill: *const c_void,
    out: *mut c_void,
) -> i32 {
    run(|| {
        // SAFETY: the caller says so.
        let images = unsafe { list(images, size("n_images", n_images)?, "the list of images") }?;
        // SAFETY: as above.
        let which = unsafe { list(which, size("n", n)?, "the image of each box") }?;
        let number = |&image: &i64| {
            let known = usize::try_from(image).ok().filter(|&image| image < images.len());
            known.ok_or_else(|| no_image(image, images.len()))
        };
        let which: Vec<usize> = which.iter().map(number).collect::<Result<_>>()?;
        let (to, threads) = (type_of(to)?, size("threads", threads.into())?);
        let Some(&first) = which.first() else { return Ok(()) };
        let image = |number: usize| given(images[number], &format!("image {number}"));
        let last = image(first)?.last();
        // SAFETY: as above. All images that count have as many axes as the first one, or it is an error.
        let (starts, shape) = unsafe { boxes(last.layout(), starts, n, shape) }?;
        // SAFETY: as above.
        let (fill, out) = unsafe { numbers(to, n, &shape, NonNull::new(fill.cast_mut().cast()), out) }?;
        let wanted = Boxes {
            which: &which,
            to,
            is_raw: is_raw != 0,
            starts,
            shape: &shape,
            threads,
            fill,
        };
        let done = wanted.read(image, out);
        done.map_err(|error| with_advice(error, wanted.is_raw))
    })
}

/// # Safety
/// `starts` and `shape` are as for `boxes`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_explain(
    image: Option<&Held>,
    starts: *const i64,
    n: i64,
    shape: *const i64,
    cost: Option<&mut MaybeUninit<Cost>>,
) -> i32 {
    run(|| {
        let (image, cost) = (given(image, "the image")?, given(cost, "the place for the cost")?);
        // SAFETY: the caller says so.
        let (starts, shape) = unsafe { boxes(image.last().layout(), starts, n, shape) }?;
        cost.write(image.with(|image| {
            let cost = image.explain(starts, &shape)?;
            image.look_at_file()?;
            Ok(cost)
        })?);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn bl_built_in_kernels() -> *const c_char {
    Kernels::default().name.as_ptr()
}

/// # Safety
/// The kernel keeps every rule of `rust/docs/contract.md`, and stays loaded.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_use_rice_cells(image: Option<&Held>, kernel: Option<RiceCells>) -> i32 {
    run(|| {
        // SAFETY: the caller says so.
        given(image, "the image")?.set_kernels(|kernels| unsafe { kernels.use_rice_cells(kernel) });
        Ok(())
    })
}

/// # Safety
/// The kernel keeps every rule of `rust/docs/contract.md`, and stays loaded.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_use_to_float32(image: Option<&Held>, kernel: Option<ToFloat32>) -> i32 {
    run(|| {
        // SAFETY: the caller says so.
        given(image, "the image")?.set_kernels(|kernels| unsafe { kernels.use_to_float32(kernel) });
        Ok(())
    })
}

/// # Safety
/// The kernel keeps every rule of `rust/docs/contract.md`, and stays loaded.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_use_hcompress_boxes(image: Option<&Held>, kernel: Option<HcompressBoxes>) -> i32 {
    run(|| {
        // SAFETY: the caller says so.
        given(image, "the image")?.set_kernels(|kernels| unsafe { kernels.use_hcompress_boxes(kernel) });
        Ok(())
    })
}

fn tile_number(image: &Image, tile: i64) -> Result<usize> {
    let tiles = image.layout().tiles.len();
    let inside = usize::try_from(tile).ok().filter(|&tile| tile < tiles);
    inside.ok_or_else(|| Error::Argument(format!("there is no tile {tile}, only {tiles} of them, counted from 0")))
}

#[unsafe(no_mangle)]
pub extern "C" fn bl_describe_tile(
    image: Option<&Held>,
    tile: i64,
    description: Option<&mut MaybeUninit<RawTile>>,
) -> i32 {
    run(|| {
        let description = given(description, "the place for the description")?;
        let tile = given(image, "the image")?.with_tiles(|image| {
            let tile = tile_number(image, tile)?;
            // They stay where they are until the image is closed.
            let states = image.states(tile)?;
            Ok(RawTile {
                pixels: image.layout().grid.pixels(tile) as i64,
                bytes: image.layout().tiles[tile].len.into(),
                cells: states.map_or(0, |states| states.len() as i64 - 1),
                states: states.map_or(ptr::null(), <[State]>::as_ptr),
            })
        });
        description.write(tile?);
        Ok(())
    })
}

/// # Safety
/// `stream` has room for all bytes of the tile.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_read_tile(image: Option<&Held>, tile: i64, stream: *mut u8) -> i32 {
    run(|| {
        let bytes = given(image, "the image")?.with_tiles(|image| image.stream(tile_number(image, tile)?))?;
        given(NonNull::new(stream), "the output")?;
        // SAFETY: the caller says so.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), stream, bytes.len()) };
        Ok(())
    })
}

/// Memory of the caller to read from.
///
/// # Safety
/// As for `list`.
unsafe fn block<'a>(bytes: *const u8, n: i64) -> Result<&'a [u8]> {
    // SAFETY: the caller says so.
    unsafe { list(bytes, size("the number of bytes", n)?, "the input") }
}

/// Memory of the caller to write to.
///
/// # Safety
/// `out` points to room for `n` bytes, which nobody else uses as long as the result is in use.
unsafe fn room<'a>(out: *mut u8, n: i64) -> Result<&'a mut [u8]> {
    let n = size("the room", n)?;
    if n == 0 {
        return Ok(&mut []);
    }
    given(NonNull::new(out), "the output")?;
    // SAFETY: the caller says so.
    Ok(unsafe { slice::from_raw_parts_mut(out, n) })
}

fn too_small() -> Error {
    Error::Argument("the room is too small for the packed bytes".to_string())
}

/// The bytes of a number of RICE_1, when `n` of them are whole numbers.
fn rice_size(bytepix: i32, n: i64) -> Result<usize> {
    match bytepix {
        1 | 2 | 4 if n % i64::from(bytepix) == 0 => Ok(bytepix as usize),
        _ => Err(Error::Argument(format!(
            "RICE_1 has no {n} bytes with numbers of {bytepix}"
        ))),
    }
}

/// # Safety
/// `packed` and `out` point to so many bytes, which do not overlap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_gunzip(packed: *const u8, n: i64, out: *mut u8, n_out: i64) -> i32 {
    // SAFETY: the caller says so.
    run(|| unsafe { blocks::gunzip(block(packed, n)?, room(out, n_out)?) })
}

/// # Safety
/// `bytes` points to `n` of them, and `packed` to `n_room` other ones.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_gzip(
    bytes: *const u8,
    n: i64,
    packed: *mut u8,
    n_room: i64,
    n_packed: Option<&mut i64>,
) -> i32 {
    thread_local! {
        static PACKER: RefCell<Packer> = RefCell::default();
    }
    run(|| {
        // SAFETY: the caller says so.
        let (bytes, packed) = unsafe { (block(bytes, n)?, room(packed, n_room)?) };
        let n_packed = given(n_packed, "the place for the number of bytes")?;
        let size = PACKER.with_borrow_mut(|packer| packer.pack(bytes, Wrapper::Gzip, packed));
        *n_packed = size.ok_or_else(too_small)? as i64;
        Ok(())
    })
}

/// # Safety
/// `stream` and `out` point to so many bytes, which do not overlap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_rice_decode(stream: *const u8, n: i64, bytepix: i32, out: *mut u8, n_out: i64) -> i32 {
    run(|| {
        let size = rice_size(bytepix, n_out)?;
        // SAFETY: the caller says so.
        unsafe { blocks::rice_decode(block(stream, n)?, size, room(out, n_out)?) }
    })
}

/// # Safety
/// `bytes` points to `n` of them, and `stream` to `n_room` other ones.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bl_rice_encode(
    bytes: *const u8,
    n: i64,
    bytepix: i32,
    stream: *mut u8,
    n_room: i64,
    n_stream: Option<&mut i64>,
) -> i32 {
    run(|| {
        let size = rice_size(bytepix, n)?;
        // SAFETY: the caller says so.
        let (bytes, stream) = unsafe { (block(bytes, n)?, room(stream, n_room)?) };
        let n_stream = given(n_stream, "the place for the number of bytes")?;
        let mut writer = Writer::default();
        let codes = blocks::rice_encode(bytes, size, &mut writer);
        stream
            .get_mut(..codes.len())
            .ok_or_else(too_small)?
            .copy_from_slice(codes);
        *n_stream = codes.len() as i64;
        Ok(())
    })
}
