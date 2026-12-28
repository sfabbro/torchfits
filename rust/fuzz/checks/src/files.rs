//! Whole files: whatever is in them, there are numbers or errors. The same question gets the same answer, however
//! somebody asks.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::{env, fs, process};

use bolide_base::Array;
use torchfits::{Fits, about, checksums, compare, images};
use torchfits_compat::file::File;
use torchfits_compat::storage::Storage;
use torchfits_tiles::disk::{Disk, Keep, Reading};
use torchfits_tiles::image::{Image, Options};
use torchfits_tiles::numbers::Type;

use crate::limits::{USUAL, within};
use crate::{Choices, engines, short, tables};

/// Nobody reads all pixels of larger images here, because a few bytes can stand for very many equal ones.
pub const MOST_PIXELS: usize = 1 << 20;
/// No case looks at more HDUs.
const MOST_HDUS: i64 = 12;

/// A file on disk that goes away at the end.
pub struct Temporary(PathBuf);

impl Temporary {
    pub fn new(bytes: &[u8]) -> Temporary {
        // In memory, if there is such a place, because a run writes millions of them.
        let memory = PathBuf::from("/dev/shm");
        let folder = if memory.is_dir() { memory } else { env::temp_dir() };
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let number = COUNT.fetch_add(1, Relaxed);
        let path = folder.join(format!("torchfits-checks-{}-{number}.fits", process::id()));
        fs::write(&path, bytes).expect("there is room for a small file");
        Temporary(path)
    }

    pub fn name(&self) -> &str {
        self.0.to_str().expect("the name is made of letters")
    }
}

impl Drop for Temporary {
    fn drop(&mut self) {
        fs::remove_file(&self.0).ok();
    }
}

/// So much memory a file can explain: some times its own size, and what one column can share.
fn most(file: &[u8]) -> usize {
    USUAL + tables::MOST_SHARED + 300 * file.len()
}

/// The answers to everything that somebody can ask about a file.
#[derive(Debug, PartialEq)]
struct Answers {
    count: Option<usize>,
    hdus: Vec<String>,
}

/// Any file, from memory and from a disk.
pub fn file(bytes: &[u8]) {
    let (how, bytes) = bytes.split_first().unwrap_or((&0, &[]));
    let file = short::expand(bytes);
    within(most(&file), || {
        let memory = ask(&Fits::in_memory(file.clone()), how & 1 == 1);
        if how & 6 == 6 {
            let temporary = Temporary::new(&file);
            if let Ok(fits) = Fits::open_path(temporary.name()) {
                assert_eq!(ask(&fits, how & 1 == 0), memory, "from a disk");
            }
        }
    });
}

fn ask(fits: &Fits, is_from_the_end: bool) -> Answers {
    let first = if is_from_the_end { fits.count().ok() } else { None };
    let _ = (
        about::first_with_data(fits),
        fits.find("LAST").is_ok(),
        fits.find("primary").is_ok(),
    );
    let mut hdus = Vec::new();
    for number in 0..MOST_HDUS {
        let Ok(Some(hdu)) = fits.hdu_if_there(number) else {
            break;
        };
        let (kind, rows) = (about::kind(&hdu), about::rows(&hdu, "").ok());
        let columns = about::columns(&hdu, "")
            .ok()
            .map(|columns| format!("{:?}", columns.names));
        let sums = checksums::verify(fits, number, 1, |_, _| {}).ok();
        let text = torchfits::cards::whole_text(hdu.header.cards());
        let cards: Vec<_> = torchfits::cards::read(&text).map(|card| card.entry()).collect();
        let image = fits.image(number).map(|image| {
            let layout = image.layout();
            format!("{:?} {:?} {:?}", layout.grid.shape, layout.kind, pixels(&image))
        });
        let table = fits
            .table(number)
            .map(|table| format!("{} rows {:?}", table.rows, table.columns));
        let table = table.unwrap_or_default();
        hdus.push(format!(
            "{kind} {rows:?} {columns:?} {sums:?} {cards:?} {} {:?} {table}",
            about::scale(&hdu).changes,
            image.ok()
        ));
    }
    let count = fits.count().ok();
    assert!(first.is_none() || first == count);
    Answers { count, hdus }
}

/// All pixels of a small image, if they can be read.
fn pixels(image: &Image) -> Option<Vec<u8>> {
    let size = image.layout().grid.size();
    let array = (size <= MOST_PIXELS).then(|| images::read_whole(image, false, 1).ok());
    array.flatten().map(|array| array.bytes().to_vec())
}

/// Two files that are the same but for some bytes. What has other values has to be among what differs.
pub fn compare(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let places = [(); 3].map(|()| (choices.below(1 << 16), choices.byte()));
    let (from_the_end, threads) = (choices.yes(), 1 + choices.below(2));
    let file = short::expand(choices.rest());
    let mut changed = file.clone();
    for (at, bits) in places {
        let last = file.len().saturating_sub(1);
        let at = if from_the_end {
            last.saturating_sub(at % 3000)
        } else {
            at
        };
        if let Some(byte) = changed.get_mut(at) {
            *byte ^= bits;
        }
    }
    within(most(&file), || {
        let (one, other) = (Fits::in_memory(file.clone()), Fits::in_memory(changed));
        for number in 0..MOST_HDUS {
            let (Ok(Some(a)), Ok(Some(b))) = (one.hdu_if_there(number), other.hdu_if_there(number)) else {
                break;
            };
            let same = compare::changed_columns((&one, &a), (&one, &a), threads);
            assert!(
                !matches!(&same, Ok(Some(names)) if !names.is_empty()),
                "HDU {number} is not like itself"
            );
            let Ok(Some(differ)) = compare::changed_columns((&one, &a), (&other, &b), threads) else {
                continue;
            };
            let [first, second] = [&one, &other].map(|fits| fits.image(number).ok().map(|image| pixels(&image)));
            assert!(first == second, "the pixels of HDU {number} are others");
            let [first, second] = [&one, &other].map(|fits| tables::values_of(fits, number));
            let columns = first.unwrap_or_default().into_iter().zip(second.unwrap_or_default());
            for (i, ((name, first), (_, second))) in columns.enumerate() {
                let is_same = match (first, second) {
                    (Some(first), Some(second)) => tables::same(&first, &second),
                    (first, second) => first.is_none() && second.is_none(),
                };
                assert!(
                    is_same || differ.contains(&i),
                    "{name} of HDU {number} has other values"
                );
            }
        }
    });
}

fn options(cell_px: Option<usize>, keep: Keep, index: Option<&std::path::Path>, gap: Option<u64>) -> Options<'_> {
    Options {
        hdu: None,
        header: None,
        index,
        cell_px,
        keep,
        reading: Reading { readers: None, gap },
    }
}

/// Read a box of an image into numbers of this type.
fn read_box(
    image: &Image,
    to: Type,
    is_raw: bool,
    boxes: (&[i64], &[usize]),
    threads: usize,
) -> torchfits_tiles::Result<Vec<u8>> {
    let (starts, shape) = boxes;
    let count = starts.len() / shape.len() * shape.iter().product::<usize>();
    // Eight bytes more, because the numbers have to be aligned.
    let mut out = vec![0; count * to.size() + 8];
    let first = out.as_ptr().align_offset(8);
    let room = &mut out[first..][..count * to.size()];
    image.read(to, is_raw, starts, shape, threads, room)?;
    Ok(room.to_vec())
}

/// The numbers of some boxes, taken from all pixels.
fn cut(whole: &[u8], size: usize, of: &[usize], starts: &[i64], shape: &[usize]) -> Vec<u8> {
    let mut out = Vec::new();
    for start in starts.chunks_exact(shape.len()) {
        for pixel in 0..shape.iter().product::<usize>() {
            let (mut rest, mut at, mut step) = (pixel, 0, 1);
            for axis in (0..shape.len()).rev() {
                at += (start[axis] as usize + rest % shape[axis]) * step;
                rest /= shape[axis];
                step *= of[axis];
            }
            out.extend_from_slice(&whole[at * size..][..size]);
        }
    }
    out
}

/// The first image of a file, whole and in boxes, with every engine, and with a saved index.
pub fn image(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let head = &mut Choices::new(choices.bytes(24));
    let file = short::expand(choices.rest());
    within(USUAL + (64 << 20) + 300 * file.len(), || {
        let is_raw = head.yes();
        let cell_px = head.pick(&[None, Some(32), Some(48), Some(128), Some(1 << 20)]);
        let gap = head.pick(&[None, Some(0), Some(100), Some(u64::MAX)]);
        let disk = || Disk::from_memory(Arc::new(file.clone()));
        let Ok(image) = Image::from(disk(), &options(cell_px, Keep::Nothing, None, gap)) else {
            return;
        };
        let layout = image.layout().clone();
        let of = &layout.grid.shape;
        // A tile is decoded as a whole.
        let largest = layout.grid.tile.iter().product::<usize>().min(layout.grid.size());
        if largest > MOST_PIXELS || of.contains(&0) {
            return;
        }
        let to = if is_raw {
            layout.kind.into()
        } else {
            head.pick(&[layout.values, layout.values, Type::F32, Type::F64])
        };
        let (mut room, count) = (4000_usize, 1 + head.below(4));
        let shape: Vec<usize> = of
            .iter()
            .map(|&side| {
                let side = 1 + head.below(side.min(room).min(200));
                room /= side;
                side
            })
            .collect();
        let starts: Vec<i64> = (0..count * of.len())
            .map(|i| head.below(of[i % of.len()] - shape[i % of.len()] + 1) as i64)
            .collect();
        let boxes = (&starts[..], &shape[..]);
        let cost = image.explain(&starts, &shape);
        let first = read_box(&image, to, is_raw, boxes, 1);
        if layout.grid.size() > MOST_PIXELS {
            return;
        }
        let all = (&vec![0; of.len()][..], &of[..]);
        let whole = read_box(&image, to, is_raw, all, 1 + head.below(3));
        // The boxes can end before what is damaged in their tiles.
        assert!(
            cost.is_ok() || first.is_err() || whole.is_err(),
            "nobody can say what costs these pixels: {cost:?}"
        );
        let expected = whole
            .as_ref()
            .ok()
            .map(|whole| cut(whole, to.size(), of, &starts, &shape));
        let is_right = |found: &torchfits_tiles::Result<Vec<u8>>| match (&expected, found) {
            (Some(expected), Ok(found)) => expected == found,
            (Some(_), Err(_)) => false,
            // A damaged tile can be one that a box does not touch.
            (None, _) => true,
        };
        assert!(
            is_right(&first),
            "boxes before all pixels: {starts:?} {shape:?} {}",
            first.unwrap_err_or_empty()
        );
        for keep in [Keep::Nothing, Keep::Copied] {
            let again = read_box(&image, to, is_raw, boxes, 1);
            assert!(is_right(&again), "boxes after all pixels: {starts:?} {shape:?}");
            let other = Image::from(disk(), &options(None, keep, None, None)).expect("it was read before");
            for (name, kernels) in engines::all() {
                other.set_kernels(|own| *own = kernels);
                let pixels = read_box(&other, to, is_raw, all, 1);
                assert!(
                    same(&pixels, &whole, to),
                    "{name}: {:?} instead of {:?}",
                    pixels.err(),
                    whole.as_ref().err()
                );
            }
        }
        save(&image, &file, (to, is_raw, all, &whole));
    });
}

/// The first image of a file in many small ways: parts that cover all of it, windows and boxes that reach over its
/// edges, and so many small boxes that it keeps whole rows in memory.
pub fn parts(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let head = &mut Choices::new(choices.bytes(24));
    let file = short::expand(choices.rest());
    within(USUAL + (64 << 20) + 300 * file.len(), || {
        let Ok(image) = Image::from(
            Disk::from_memory(Arc::new(file.clone())),
            &options(None, Keep::Copied, None, None),
        ) else {
            return;
        };
        let grid = image.layout().grid.clone();
        let (size, of) = (grid.size(), &grid.shape[..]);
        let largest = grid.tile.iter().product::<usize>().min(size);
        if largest > MOST_PIXELS || size > MOST_PIXELS || size == 0 {
            return;
        }
        let Ok(whole) = images::read_whole(&image, false, 1) else {
            return;
        };
        let each = whole.dtype().size();
        // They cover all pixels once.
        let mut count = 0;
        for (start, shape) in images::parts(&image, 1 + head.below(3000)).expect("it can be read") {
            let mut out = vec![0; shape.iter().product::<usize>() * each];
            images::read_part(&image, false, &(start.clone(), shape.clone()), &mut out).expect("it can be read");
            assert!(
                out == cut(whole.bytes(), each, of, &start, &shape),
                "the part {start:?} {shape:?}"
            );
            count += out.len();
        }
        assert!(count == 0 || count == whole.bytes().len());

        let mut near = |side: usize| head.below(side + 40) as i64 - 20;
        let (width, height) = (of[of.len() - 1], if of.len() > 1 { of[of.len() - 2] } else { 1 });
        let corners = [near(width), near(height), near(width), near(height)];
        let window = images::read_window(&image, corners).expect("it can be read");
        let inside = |from: i64, to: i64, side: usize| to.min(side as i64).saturating_sub(from.max(0)).max(0) as usize;
        let planes = size / width / height;
        let expected = inside(corners[0], corners[2], width) * inside(corners[1], corners[3], height) * planes;
        assert_eq!(window.bytes().len(), expected * each, "{corners:?} of {of:?}");

        // Each pixel of a box is one of the image, or the number for all others.
        let to = image.layout().values;
        let shape: Vec<usize> = of.iter().map(|&side| 1 + head.below(side.min(12) + 3)).collect();
        let starts: Vec<i64> = of.iter().map(|&side| head.below(side + 8) as i64 - 4).collect();
        let (pixels, fill) = (shape.iter().product::<usize>(), [0x41; 8]);
        let mut out = Array::new(whole.dtype(), &[pixels]).expect("it is small");
        let done = image.read_filled(to, false, &starts, &shape, 1, &fill[..each], out.bytes_mut());
        done.expect("all pixels can be read");
        for (pixel, found) in out.bytes().chunks(each).enumerate() {
            let (mut rest, mut place, mut step) = (pixel, Some(0), 1);
            for axis in (0..of.len()).rev() {
                let at = usize::try_from(starts[axis] + (rest % shape[axis]) as i64)
                    .ok()
                    .filter(|&at| at < of[axis]);
                place = place.zip(at).map(|(place, at)| place + at * step);
                rest /= shape[axis];
                step *= of[axis];
            }
            let expected = place.map_or(&fill[..each], |place| &whole.bytes()[place * each..][..each]);
            assert!(
                found == expected,
                "pixel {pixel} of {shape:?} from {starts:?} in {of:?}"
            );
        }

        // Small boxes one after the other, until the image keeps bands.
        let shape: Vec<usize> = of.iter().map(|&side| side.min(3)).collect();
        for i in 0..200 {
            let start: Vec<i64> = of
                .iter()
                .zip(&shape)
                .map(|(of, side)| (i * 7 % (of - side + 1)) as i64)
                .collect();
            let found = read_box(&image, to, false, (&start, &shape), 1).expect("all pixels can be read");
            assert!(
                found == cut(whole.bytes(), each, of, &start, &shape),
                "box {i} at {start:?}"
            );
        }
    });
}

/// A name can ask for a section of an image, as `file.fits[1:20,*:2]` does. What comes out is a file that can be read.
pub fn section(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let (is_alone, number, size) = (choices.yes(), 1 + choices.below(3), choices.below(40));
    let section = choices.bytes(size);
    let file = short::expand(choices.rest());
    within(USUAL + (64 << 20) + 300 * file.len(), || {
        let mut file = File::new(b"a test", Storage::memory(file), false);
        if file.begin().and_then(|()| file.move_to(number as i32)).is_err() {
            return;
        }
        let axes: i64 = file.axes.iter().map(|&side| side.max(1)).fold(1, i64::saturating_mul);
        if axes > MOST_PIXELS as i64 {
            return;
        }
        let Ok(mut made) = torchfits_compat::section::copy(&mut file, section, is_alone) else {
            return;
        };
        // The other HDUs are as they were, so one that is damaged still is. And a card with other bytes than text gets
        // blanks for them, so `GCOUNT\x01` becomes GCOUNT.
        let is_text = |cards: &[[u8; 80]]| cards.as_flattened().iter().all(|byte| (b' '..=b'~').contains(byte));
        let Ok(count) = file.count() else {
            return;
        };
        for other in 1..=count {
            let done = file.move_to(other).and_then(|()| file.finish());
            if done.is_err() || !is_text(file.cards()) {
                return;
            }
        }
        let count = made.count().expect("a new file has no damage");
        for number in 1..=count {
            made.move_to(number).expect("a new file has no damage");
        }
    });
}

/// Tells what went wrong, if something did.
trait Why {
    fn unwrap_err_or_empty(self) -> String;
}

impl<T> Why for torchfits_tiles::Result<T> {
    fn unwrap_err_or_empty(self) -> String {
        self.err().map_or(String::new(), |error| error.to_string())
    }
}

/// The same numbers, or an error for both. Engines can make a NaN of other bits.
fn same(one: &torchfits_tiles::Result<Vec<u8>>, other: &torchfits_tiles::Result<Vec<u8>>, to: Type) -> bool {
    match (one, other) {
        (Ok(one), Ok(other)) if one == other => true,
        (Ok(one), Ok(other)) => match to {
            Type::F32 => one
                .as_chunks()
                .0
                .iter()
                .zip(other.as_chunks().0)
                .all(|(a, b)| a == b || f32::from_ne_bytes(*a).is_nan() && f32::from_ne_bytes(*b).is_nan()),
            Type::F64 => one
                .as_chunks()
                .0
                .iter()
                .zip(other.as_chunks().0)
                .all(|(a, b)| a == b || f64::from_ne_bytes(*a).is_nan() && f64::from_ne_bytes(*b).is_nan()),
            _ => false,
        },
        (Err(_), Err(_)) => true,
        _ => false,
    }
}

type Question<'a> = (
    Type,
    bool,
    (&'a [i64], &'a [usize]),
    &'a torchfits_tiles::Result<Vec<u8>>,
);

/// Save the index of an image, and read all pixels with it.
fn save(image: &Image, file: &[u8], (to, is_raw, all, whole): Question<'_>) {
    if !image.layout().is_compressed {
        return;
    }
    let on_disk = Temporary::new(file);
    let index = PathBuf::from(format!("{}.index", on_disk.name()));
    let from_file = Image::open(on_disk.name().as_ref(), &options(Some(64), Keep::Mapped, None, None));
    let from_file = from_file.expect("it was read from memory");
    if from_file.save_index(&index).is_ok() {
        let with_index = Image::open(
            on_disk.name().as_ref(),
            &options(None, Keep::Nothing, Some(&index), None),
        );
        let pixels = with_index.and_then(|image| read_box(&image, to, is_raw, all, 1));
        assert!(same(&pixels, whole, to), "with an index: {:?}", pixels.err());
    }
    fs::remove_file(index).ok();
}

/// An index that is damaged, or that somebody has saved before the pixels became others.
pub fn index(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let (cell_px, how, count) = (
        choices.pick(&[None, Some(32), Some(64)]),
        choices.below(4),
        choices.below(5),
    );
    // Its sums are right again after the damage, or the image is another one by then with the same header.
    let (renews, is_later) = (how & 1 == 1, how & 2 == 2);
    let damages: Vec<(usize, u8)> = (0..count).map(|_| (choices.below(1 << 16), choices.byte())).collect();
    let is_cut = choices.below(8) == 0;
    let file = short::expand(choices.rest());
    within(USUAL + (64 << 20) + 300 * file.len(), || {
        let on_disk = Temporary::new(&file);
        let Ok(image) = Image::open(on_disk.name().as_ref(), &options(cell_px, Keep::Copied, None, None)) else {
            return;
        };
        let grid = &image.layout().grid;
        if grid.tile.iter().product::<usize>().min(grid.size()) > MOST_PIXELS || grid.size() > MOST_PIXELS {
            return;
        }
        let path = PathBuf::from(format!("{}.index", on_disk.name()));
        let (to, shape) = (image.layout().values, grid.shape.clone());
        let all = (&vec![0; shape.len()][..], &shape[..]);
        let whole = read_box(&image, to, false, all, 1);
        if image.save_index(&path).is_err() {
            return;
        }
        let mut index = fs::read(&path).expect("it was saved");
        for (at, bits) in &damages {
            let at = if is_cut {
                at % index.len()
            } else {
                at % index.len().min(200)
            };
            index[at] ^= bits;
        }
        if is_cut && let Some((at, _)) = damages.first() {
            index.truncate(at % (index.len() + 1));
        }
        if renews {
            renew(&mut index, image.layout().tiles.len());
        }
        fs::write(&path, &index).expect("there is room for a small file");
        if is_later {
            // Tiles are behind the last block of a header.
            let mut file = file.clone();
            let last = file.len() - 1;
            damages
                .iter()
                .for_each(|(at, bits)| file[last - at % last.min(2000)] ^= bits);
            fs::write(on_disk.name(), file).expect("there is room for a small file");
        }
        let with_index = Image::open(
            on_disk.name().as_ref(),
            &options(None, Keep::Nothing, Some(&path), None),
        );
        let pixels = with_index.and_then(|image| read_box(&image, to, false, all, 1));
        fs::remove_file(&path).ok();
        // Whoever renews the sums can write other states that end where the next ones begin.
        if pixels.is_ok() && whole.is_ok() && how == 0 {
            assert!(same(&pixels, &whole, to), "a damaged index changes pixels");
        }
    });
}

/// Write new sums into an index, so that damage reaches the code behind them. `rust/docs/index-format.md` defines them.
fn renew(bytes: &mut [u8], tiles: usize) {
    if bytes.len() < 64 {
        return;
    }
    let sum = hash(0, &bytes[..56]);
    bytes[56..64].copy_from_slice(&sum.to_le_bytes());
    let (states, mut start) = (64 + 8 * tiles, 0);
    for tile in 0..tiles {
        let entry = 64 + 8 * tile;
        let Some(end) = bytes.get(entry..entry + 4) else { break };
        let end = u32::from_le_bytes(end.try_into().expect("these are 4 bytes")) as usize;
        let Some(packed) = bytes.get(states + start..states.saturating_add(end)) else {
            break;
        };
        let sum = hash(tile as u64, packed) as u32;
        bytes[entry + 4..entry + 8].copy_from_slice(&sum.to_le_bytes());
        start = end;
    }
}

fn hash(start: u64, bytes: &[u8]) -> u64 {
    let step = |hash: u64, word: u64| (hash ^ word).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(32);
    let mut padded = bytes.to_vec();
    padded.resize(bytes.len().next_multiple_of(32), 0);
    let mut lanes = [start; 4];
    for (i, word) in padded.as_chunks().0.iter().enumerate() {
        lanes[i % 4] = step(lanes[i % 4], u64::from_le_bytes(*word));
    }
    lanes.iter().fold(bytes.len() as u64, |hash, &lane| step(hash, lane))
}
