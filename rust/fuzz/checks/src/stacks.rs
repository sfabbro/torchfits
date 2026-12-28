//! The images of several files at once. Each of them is what somebody gets who reads its file alone, and one that is
//! damaged spoils the others in no way that nobody notices.

use bolide_base::{Array, DType};
use torchfits::stacks::{self, Hdus, Padded, Stack};
use torchfits::{Which, images};

use crate::files::{MOST_PIXELS, Temporary};
use crate::limits::{USUAL, within};
use crate::{Choices, short};

/// Another version of a file in the short form: the same, one with another size, or a damaged one.
fn vary(file: &[u8], choices: &mut Choices) -> Vec<u8> {
    let mut file = file.to_vec();
    let (how, at, bits) = (choices.below(5), choices.below(1 << 16), 1 << choices.below(8));
    match how {
        0 | 1 => {}
        2 => {
            let name: &[u8] = choices.pick(&[b"\nNAXIS1=", b"\nNAXIS2=", b"\nZNAXIS2=", b"\nBITPIX="]);
            if let Some(first) = file.windows(name.len()).position(|some| some == name) {
                let first = first + name.len();
                let length = file[first..].iter().take_while(|&&byte| byte != b'\n').count();
                let new: &str = choices.pick(&["1", "2", "3", "5", "8", "16"]);
                file.splice(first..first + length, new.bytes());
            }
        }
        3 => {
            let last = file.len().saturating_sub(1);
            if let Some(byte) = file.get_mut(last.saturating_sub(at % 200)) {
                *byte ^= bits;
            }
        }
        _ => file.truncate(at % (file.len() + 1)),
    }
    file
}

/// What an array is, and some rows of it.
type Part = (DType, Vec<usize>, Vec<u8>);

fn rows_of(array: &Array, rows: Option<stacks::Rows>) -> Part {
    let mut shape = array.shape().to_vec();
    let [first, end] = rows.unwrap_or([0, shape[0]]);
    let each = array.bytes().len() / shape[0].max(1);
    let (first, end) = (first.min(shape[0]), end.min(shape[0]));
    shape[0] = end.saturating_sub(first);
    let bytes = &array.bytes()[first * each..][..shape[0] * each];
    (array.dtype(), shape, bytes.to_vec())
}

fn part(array: &Array) -> Part {
    (array.dtype(), array.shape().to_vec(), array.bytes().to_vec())
}

/// The images of a file as one array, with an axis for them if somebody has asked for several.
fn joined(images: &[Part], is_one: bool) -> Option<Part> {
    let (dtype, shape, _) = images.first()?;
    let are_alike = images.iter().all(|(other, sides, _)| (other, sides) == (dtype, shape));
    if !are_alike || shape.contains(&0) {
        return None;
    }
    let mut all = if is_one { Vec::new() } else { vec![images.len()] };
    all.extend(shape);
    let bytes = images.iter().flat_map(|(_, _, bytes)| bytes).copied().collect();
    Some((*dtype, all, bytes))
}

/// Put an image into the first corner of a larger room, one number after the other.
fn padded((_, shape, bytes): &Part, room: &[usize], fill: u8, out: &mut Vec<u8>) {
    let count: usize = shape.iter().product();
    let size = bytes.len() / count;
    for place in 0..room.iter().product::<usize>() {
        let (mut rest, mut at, mut step) = (place, Some(0), 1);
        for axis in (0..room.len()).rev() {
            let here = rest % room[axis];
            at = at.filter(|_| here < shape[axis]).map(|at| at + here * step);
            rest /= room[axis];
            step *= shape[axis];
        }
        match at {
            Some(at) => out.extend(&bytes[at * size..][..size]),
            None => out.extend(vec![fill; size]),
        }
    }
}

/// The same HDU of some files that are much alike.
pub fn stacks(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let head = &mut Choices::new(choices.bytes(32));
    let file = choices.rest();
    let count = 1 + head.below(4);
    let files: Vec<Vec<u8>> = (0..count).map(|_| short::expand(&vary(file, head))).collect();
    let numbers: Vec<i64> = (0..1 + head.below(3)).map(|_| head.below(3) as i64).collect();
    let is_one = numbers.len() == 1;
    let rows = head.yes().then(|| [head.below(12), head.below(24)]);
    let windows = [(); 4].map(|()| [(); 4].map(|()| head.below(30) as i64 - 5));
    let size: usize = files.iter().map(Vec::len).sum();
    within(USUAL + (64 << 20) + 300 * size, || {
        let files: Vec<Temporary> = files.iter().map(|file| Temporary::new(file)).collect();
        let names: Vec<String> = files.iter().map(|file| file.name().to_owned()).collect();
        // What each of them has by itself.
        let mut alone: Vec<Vec<Option<Array>>> = Vec::new();
        for name in &names {
            let mut images = Vec::new();
            for &number in &numbers {
                let image = images::open_or_first(name, Some(&Which::Number(number))).ok();
                let grid = image.as_ref().map(|image| image.layout().grid.clone());
                if grid.is_some_and(|grid| grid.size().max(grid.tile.iter().product()) > MOST_PIXELS / 8) {
                    return;
                }
                images.push(image.and_then(|image| images::read_whole(&image, false, 1).ok()));
            }
            alone.push(images);
        }
        one_by_one(&names, &Which::Number(numbers[0]), &alone);
        look_through_windows(&names, &Which::Number(numbers[0]), &alone, &windows);

        let hdus = if is_one {
            Hdus::One(Which::Number(numbers[0]))
        } else {
            Hdus::Several(numbers.iter().map(|&number| Which::Number(number)).collect())
        };
        let of_files = |rows: Option<stacks::Rows>| -> Option<Vec<Part>> {
            let of_file = |images: &Vec<Option<Array>>| {
                let parts: Option<Vec<Part>> = images
                    .iter()
                    .map(|image| image.as_ref().map(|image| rows_of(image, rows)))
                    .collect();
                joined(&parts?, is_one)
            };
            alone.iter().map(of_file).collect()
        };
        let expected = of_files(rows);
        // Some rows can be there when others are damaged.
        let can_tell = rows.is_none() || alone.iter().flatten().all(Option::is_some);
        let apart = stacks::read_apart(&names, &hdus, rows);
        let apart = apart.map(|arrays| arrays.iter().map(part).collect::<Vec<_>>());
        assert!(
            apart == expected || !can_tell,
            "each file for itself: {:?}, {:?}",
            shapes(&apart),
            shapes(&expected)
        );
        let stack = Stack::of(&names, &hdus, rows);
        let read = stack.and_then(|stack| stack.read().ok()).map(|array| part(&array));
        // All of them are alike as a whole, not only where these rows are.
        let whole = of_files(None);
        let are_alike = whole
            .as_ref()
            .is_some_and(|all| all.iter().all(|one| (one.0, &one.1) == (all[0].0, &all[0].1)));
        let together = expected.filter(|_| are_alike).and_then(|all| joined(&all, false));
        assert!(read == together || !can_tell, "all files as one array");
        pad(&names, &hdus, whole.as_deref(), numbers.len());
    });
}

fn shapes(parts: &Option<Vec<Part>>) -> Option<Vec<(DType, &[usize])>> {
    let parts = parts.as_ref()?;
    Some(parts.iter().map(|(dtype, shape, _)| (*dtype, &shape[..])).collect())
}

/// One array for each file.
fn one_by_one(names: &[String], hdu: &Which, alone: &[Vec<Option<Array>>]) {
    let expected: Option<Vec<Part>> = alone.iter().map(|images| images[0].as_ref().map(part)).collect();
    let found = stacks::read_files(names, Some(hdu)).ok();
    let found = found.map(|arrays| arrays.iter().map(part).collect::<Vec<_>>());
    assert!(found == expected, "the images of all files");
    let Ok(images) = stacks::open_files(names, Some(hdu)) else {
        assert!(expected.is_none(), "an image that somebody has read cannot be opened");
        return;
    };
    let mut places: Vec<Vec<u8>> = images
        .iter()
        .map(|image| vec![0; image.layout().grid.size() * images::dtype(image.layout().values).size()])
        .collect();
    let rooms = places.iter_mut().map(|place| &mut place[..]).collect();
    let done = stacks::read_opened(names, Some(hdu), &images, rooms);
    assert_eq!(done.is_ok(), expected.is_some(), "{done:?}");
    if let Some(expected) = expected {
        assert!(
            expected
                .iter()
                .zip(&places)
                .all(|((_, _, bytes), place)| bytes == place)
        );
    }
}

/// A window of each file.
fn look_through_windows(names: &[String], hdu: &Which, alone: &[Vec<Option<Array>>], windows: &[[i64; 4]]) {
    let windows: Vec<stacks::Window> = names
        .iter()
        .zip(windows)
        .map(|(name, window)| (name.clone(), hdu.clone(), *window))
        .collect();
    let found = stacks::read_windows(&windows);
    let Some(images) = alone
        .iter()
        .map(|images| images[0].as_ref())
        .collect::<Option<Vec<&Array>>>()
    else {
        // A tile that cannot be read may be outside of all windows.
        return;
    };
    if images.iter().any(|image| image.shape().len() < 2) {
        assert!(found.is_err(), "a window has two sides");
        return;
    }
    let found = found.expect("all pixels can be read");
    for ((found, image), (_, _, [x, y, right, bottom])) in found.iter().zip(images).zip(&windows) {
        let sides = image.shape();
        let [planes @ .., height, width] = sides else {
            unreachable!("all of them have two axes")
        };
        let size = image.dtype().size();
        let inside = |from: i64, to: i64, side: usize| {
            let first = from.clamp(0, side as i64) as usize;
            first..(to.clamp(0, side as i64) as usize).max(first)
        };
        let mut expected: Vec<u8> = Vec::new();
        for plane in 0..planes.iter().product::<usize>() {
            for row in inside(*y, *bottom, *height) {
                let columns = inside(*x, *right, *width);
                let first = ((plane * height + row) * width + columns.start) * size;
                expected.extend(&image.bytes()[first..][..columns.len() * size]);
            }
        }
        assert!(found.bytes() == expected, "{x} {y} {right} {bottom} of {sides:?}");
    }
}

/// Images of different sizes in one array.
fn pad(names: &[String], hdus: &Hdus, whole: Option<&[Part]>, of_each: usize) {
    let found = Padded::of(names, hdus);
    let Some(whole) = whole else {
        // The pixels of a tile can be damaged when the header is not.
        if let Some(found) = found {
            let mut out = vec![0; found.shape().iter().product::<usize>() * found.dtype().size()];
            assert!(
                found.read_into(&mut out).is_err(),
                "there is an image that cannot be read"
            );
        }
        return;
    };
    let (dtype, axes) = (whole[0].0, whole[0].1.len());
    if whole
        .iter()
        .any(|(other, shape, _)| (*other, shape.len()) != (dtype, axes))
    {
        assert!(found.is_none(), "these cannot be one array");
        return;
    }
    let found = found.expect("all of them can be read");
    let room: Vec<usize> = (0..axes)
        .map(|axis| whole.iter().map(|(_, shape, _)| shape[axis]).max().unwrap_or(0))
        .collect();
    assert_eq!(found.shape(), [&[names.len()], &room[..]].concat());
    assert!(found.shapes().eq(whole.iter().map(|(_, shape, _)| shape.clone())));
    let count: usize = found.shape().iter().product();
    let (mut pixels, mut marks) = (vec![0x55; count * dtype.size()], vec![0x55; count]);
    found.read_into(&mut pixels).expect("all of them can be read");
    found.mark_into(&mut marks).expect("it is there");
    let (mut expected, mut expected_marks) = (Vec::new(), Vec::new());
    for part in whole {
        padded(part, &room, 0, &mut expected);
        let ones = (part.0, part.1.clone(), vec![1; part.1.iter().product()]);
        padded(&ones, &room, 0, &mut expected_marks);
    }
    assert!(pixels == expected, "{of_each} images of each file in {room:?}");
    assert!(marks == expected_marks);
}
