//! A part of an image, which a name such as `file.fits[1:100,*:2]` asks for. It gets into a file of its own in memory,
//! and the other HDUs come along.

use std::iter::once;
use std::sync::Arc;

use torchfits_tiles::Error;
use torchfits_tiles::disk::{Disk, Keep, Reading};
use torchfits_tiles::image::{Image, Options};
use torchfits_tiles::numbers::Type;

use crate::cards::{self, Card};
use crate::errors::{Done, Fail, fail, push};
use crate::file::File;
use crate::images;
use crate::status;
use crate::storage::Storage;
use crate::structure::{CARD, RECORD};

/// What CFITSIO calls such a file. Callers know it by the beginning.
const NAME: &[u8] = b"mem://_2";

/// Pixels to read at once take so many bytes.
const MOST_BYTES: i64 = 1 << 20;
/// And those to decode at once. The same tiles are decoded again for the next ones.
const MOST_DECODED: i64 = 1 << 26;
/// Every row takes memory of its own, however short it is.
const MOST_ROWS: i64 = 1 << 16;

/// Keywords that do not come along, because the copy has its own ones, or because they are about compression.
const OWN: &str = "SIMPLE XTENSION BITPIX NAXIS EXTEND BLOCKED GROUPS PCOUNT GCOUNT TFIELDS THEAP END ZIMAGE ZCMPTYPE \
                   ZBITPIX ZNAXIS ZSCALE ZZERO ZBLANK ZSIMPLE ZTENSION ZEXTEND ZBLOCKED ZPCOUNT ZGCOUNT ZQUANTIZ \
                   ZDITHER0";
/// The same with a number behind it.
const OWN_WITH_NUMBER: &str = "NAXIS TTYPE TFORM TBCOL ZNAXIS ZTILE ZNAME ZVAL";
/// And comments that begin like this.
const OWN_TEXTS: [&[u8]; 6] = [
    b"COMMENT   FITS (Flexible Image Transport System",
    b"COMMENT   and Astrophysics', volume 376, page 3",
    b"COMMENT   Astrophysics Supplement Series v44/p3",
    b"COMMENT   Contact the NASA Science Office of St",
    b"COMMENT   FITS Definition document #100 and oth",
    b"EXTNAME = 'COMPRESSED_IMAGE'",
];

/// The pixels that a section takes from an axis, counted from 1. With a negative step, they come in reverse.
struct Range {
    first: i64,
    step: i64,
    count: i64,
}

/// Copy a file with nothing but this section of its current image, and the other HDUs as they are unless `is_alone`
/// (`fits_select_image_section`). The section is what stands between the brackets.
pub fn copy(file: &mut File, section: &[u8], is_alone: bool) -> Done<File> {
    let here = file.current() + 1;
    let mut storage = Storage::memory(Vec::new());
    storage.is_scratch = true;
    let mut copy = File::new(NAME, storage, true);
    copy.seek(0, true)?;
    if !is_alone {
        for number in 1..here {
            file.move_to(number)?;
            copy_hdu(file, &mut copy)?;
        }
        file.move_to(here)?;
    }
    copy_image(file, &mut copy, section)?;
    if !is_alone {
        loop {
            match file
                .move_to(file.current() + 2)
                .and_then(|()| copy_hdu(file, &mut copy))
            {
                Err(Fail(status::END_OF_FILE)) => break,
                done => done?,
            }
        }
        // As if the original was closed here, so that its errors come first.
        file.finish()?;
        copy.move_to(here)?;
    }
    copy.redefine()?;
    Ok(copy)
}

/// Copy the current HDU to the end of another file (`ffcopy`), where the same number of HDUs come before it.
fn copy_hdu(from: &mut File, to: &mut File) -> Done {
    to.add_hdu()?;
    for card in from.cards() {
        to.append(cards::text(card))?;
    }
    let (start, end) = (from.layout.datastart, from.next_start());
    let room = (start - from.layout.headend) / CARD - 1;
    to.reserve(room)?;
    to.define()?;
    if start < end {
        from.seek(start, false)?;
        to.seek(to.layout.datastart, true)?;
    }
    // One record after the other, so that as much as possible of a file that is cut gets there.
    let mut record = [0; RECORD as usize];
    for _ in 0..(end - start) / RECORD {
        from.read(&mut record)?;
        to.write(&record)?;
    }
    Ok(())
}

/// Copy a section of the current image (`fits_copy_image_section`).
fn copy_image(from: &mut File, to: &mut File, section: &[u8]) -> Done {
    let bitpix = from.type_of_image()?;
    let axes = from.size_of_image()?.to_vec();
    if !(1..=4).contains(&axes.len()) {
        let message = "Input image either had NAXIS = 0 (NULL image) or has > 4 dimensions";
        return fail(status::BAD_NAXIS, message);
    }
    images::create(to, bitpix, &axes)?;
    for card in from.cards().iter().skip(3).filter(|card| !is_own(card)) {
        to.append(cards::text(card))
            .inspect_err(|_| push("error copying header from input image to output image"))?;
    }

    let mut rest = section;
    let mut ranges = Vec::new();
    for (axis, &length) in (1..).zip(&axes) {
        let (first, last, step) = numbers(&mut rest, length).inspect_err(|_| {
            push("error parsing the following image section specifier:");
            push(section);
        })?;
        if first > length || last > length {
            push("image section exceeds dimensions of input image:");
            return fail(status::BAD_NAXIS, section);
        }
        let range = Range {
            first,
            step: if first > last { -step } else { step },
            count: (last - first).abs() / step + 1,
        };
        change(to, &format!("NAXIS{axis}"), range.count.to_string().as_bytes())?;
        if range.first != 1 || step != 1 {
            change_coordinates(from, to, axis, &range)?;
        }
        ranges.push(range);
    }
    to.redefine()?;
    let done = match bitpix.abs() {
        8 => copy_pixels::<1>(from, to, &axes, &ranges),
        16 => copy_pixels::<2>(from, to, &axes, &ranges),
        32 => copy_pixels::<4>(from, to, &axes, &ranges),
        _ => copy_pixels::<8>(from, to, &axes, &ranges),
    };
    done.inspect_err(|_| push("fits_copy_image_section: error copying image section"))
}

/// Whether a card describes the layout of an image or its compression (`ffgkcl`).
fn is_own(card: &Card) -> bool {
    let name = cards::without_blanks_at_end(&card[..8]).to_ascii_uppercase();
    let has_number = |root: &str| {
        let rest = name.strip_prefix(root.as_bytes());
        rest.is_some_and(|rest| rest.first().is_some_and(u8::is_ascii_digit))
    };
    OWN.split(' ').any(|own| own.as_bytes() == name)
        || OWN_WITH_NUMBER.split(' ').any(has_number)
        || OWN_TEXTS.iter().any(|text| card.starts_with(text))
}

/// The next range of a section, `first:last:step`, for an axis of this length (`fits_get_section_range`). `*` is the
/// whole axis, and `-*` the same in reverse. Pixels are counted from 1. CFITSIO takes 0 for the last one, so that
/// `0:3` would be a part of the image upside down.
fn numbers(rest: &mut &[u8], length: i64) -> Done<(i64, i64, i64)> {
    let token = word(rest, b" ,:")?;
    let (first, last) = if matches!(token, [] | [b'*', ..]) {
        (1, length)
    } else if token.starts_with(b"-*") {
        (length, 1)
    } else {
        let first = number(token)?;
        if !skip(rest, b':') {
            return Err(Fail(status::URL_PARSE_ERROR));
        }
        let last = number(word(rest, b" ,:")?)?;
        if first == 0 || last == 0 {
            return fail(
                status::URL_PARSE_ERROR,
                "The first pixel of an image section is 1, not 0",
            );
        }
        (first, last)
    };
    let step = if skip(rest, b':') {
        number(word(rest, b" ,")?)?
    } else {
        1
    };
    skip(rest, b',');
    while skip(rest, b' ') {}
    if first < 0 || last < 0 || step < 1 {
        return Err(Fail(status::URL_PARSE_ERROR));
    }
    Ok((first, last, step))
}

/// Take what comes before one of these characters.
fn word<'a>(rest: &mut &'a [u8], ends: &[u8]) -> Done<&'a [u8]> {
    while skip(rest, b' ') {}
    let length = rest.iter().position(|c| ends.contains(c)).unwrap_or(rest.len());
    let word;
    (word, *rest) = rest.split_at(length);
    if length > cards::LONGEST_VALUE {
        let message = "Error: image section string too long (fits_get_section_range)";
        return fail(status::URL_PARSE_ERROR, message);
    }
    Ok(word)
}

/// Skip this character if it is the next one.
fn skip(rest: &mut &[u8], character: u8) -> bool {
    let after = rest.strip_prefix(&[character]);
    *rest = after.unwrap_or(rest);
    after.is_some()
}

/// A number of a section. As in CFITSIO, it can have a sign and a point, and what comes behind the point means nothing.
fn number(word: &[u8]) -> Done<i64> {
    if word.is_empty() || !cards::is_number(word) {
        return Err(Fail(status::URL_PARSE_ERROR));
    }
    Ok(cards::whole_part(word))
}

/// Give a keyword of the copy another value.
fn change(to: &mut File, name: &str, value: &[u8]) -> Done {
    let at = to.header.search(name.as_bytes())?;
    to.set_value(at, name.as_bytes(), value)
}

/// Let the world coordinates of all pixels stay where they are, also those with a letter behind their names.
///
/// CFITSIO changes CRPIXj, CDELTj and the column j of the matrix CDi_j, and only if there is a CRPIXj. This is all that
/// such a header needs. But a CRPIXj that is not there means 0, and a CDELTj 1, so that they have to be added. A matrix
/// PCi_j gives distances in the unit of CDELTi for steps of the axis j, and the polynomials of SIP have pixels on both
/// sides, so that they depend on the steps too.
fn change_coordinates(from: &mut File, to: &mut File, axis: usize, range: &Range) -> Done {
    let step = range.step as f64;
    let letters = [String::new()].into_iter().chain(('A'..='Z').map(String::from));
    for letter in letters {
        let is_there = |name: &str| from.find(format!("{name}{letter}"), 0).is_some();
        // An axis that no card tells of has coordinates too, when another one has. They are its pixels.
        let has_coordinates = ["CTYPE#", "CUNIT#", "CRVAL#", "CDELT#", "CD#_#", "PC#_#"]
            .map(is_there)
            .contains(&true);
        let has_size = is_there("CD#_#") || is_there(&format!("CDELT{axis}"));

        let name = format!("CRPIX{axis}{letter}");
        let new = |pixel: f64| cards::from_f64((pixel - range.first as f64) / step + 1.0, 15);
        if let Ok(pixel) = from.header.real(name.as_bytes()) {
            change(to, &name, &new(pixel)?)?;
        } else if has_coordinates && from.find(&name, 0).is_none() {
            add(to, &name, &new(0.0)?)?;
        } else {
            continue;
        }
        if range.step == 1 {
            continue;
        }
        let matrix = (1..=9).map(|row| format!("CD{row}_{axis}{letter}"));
        for name in once(format!("CDELT{axis}{letter}")).chain(matrix) {
            if let Ok(size) = from.header.real(name.as_bytes()) {
                change(to, &name, &cards::from_f64(size * step, 15)?)?;
            }
        }
        if has_coordinates && !has_size {
            add(to, &format!("CDELT{axis}{letter}"), &cards::from_f64(step, 15)?)?;
        }
        // What is on the diagonal stays, because the CDELT of the same axis has changed.
        for other in (1..=9).filter(|other| *other != axis) {
            multiply(to, &format!("PC{other}_{axis}{letter}"), step)?;
            multiply(to, &format!("PC{axis}_{other}{letter}"), 1.0 / step)?;
        }
    }
    if range.step != 1 && axis <= 2 {
        change_distortion(to, axis, step)?;
    }
    Ok(())
}

/// The polynomials of SIP give an offset in pixels for one in pixels: for the first axis, the sum of all
/// `A_p_q * u**p * v**q`, and for the second one the same with `B`. `AP` and `BP` are for the way back.
fn change_distortion(to: &mut File, axis: usize, step: f64) -> Done {
    for (name, of) in [("A", 1), ("B", 2), ("AP", 1), ("BP", 2)] {
        if to.find(format!("{name}_ORDER"), 0).is_none() {
            continue;
        }
        for p in 0..=9 {
            for q in 0..=9 {
                let power = [p, q][axis - 1] - i32::from(of == axis);
                multiply(to, &format!("{name}_{p}_{q}"), step.powi(power))?;
            }
        }
        if of == axis {
            multiply(to, &format!("{name}_DMAX"), 1.0 / step.abs())?;
        }
    }
    Ok(())
}

/// Multiply the number of a card of the copy, if it is there.
fn multiply(to: &mut File, name: &str, factor: f64) -> Done {
    let Some(at) = to.find(name, 0).filter(|_| factor != 1.0) else {
        return Ok(());
    };
    let value = cards::parse(cards::text(&to.cards()[at]))?.0;
    match cards::real(&value) {
        Ok(number) if number != 0.0 => to.set_value(at, name.as_bytes(), &cards::from_f64(number * factor, 15)?),
        _ => Ok(()),
    }
}

/// Add a card behind the others of the copy.
fn add(to: &mut File, name: &str, value: &[u8]) -> Done {
    to.append(&cards::make(name.as_bytes(), value, b"")?)
}

/// Copy the pixels, which take `SIZE` bytes each. Long rows are read in pieces, and short ones several at once.
fn copy_pixels<const SIZE: usize>(from: &mut File, to: &mut File, axes: &[i64], ranges: &[Range]) -> Done {
    let image = (from.layout.compressimg != 0).then(|| decoder(from)).transpose()?;
    let (columns, others) = (&ranges[0], &ranges[1..]);
    let most = if image.is_some() { MOST_DECODED } else { MOST_BYTES } / SIZE as i64;
    let piece = columns.count.min((most / columns.step.abs()).max(1));
    let at_once = if piece < columns.count {
        1
    } else {
        (most / ((piece - 1) * columns.step.abs() + 1)).clamp(1, MOST_ROWS)
    };
    let rows = others.iter().map(|range| range.count).fold(1, i64::saturating_mul);
    let mut room = Vec::new();
    to.seek(to.layout.datastart, true)?;
    for number in (0..rows).step_by(at_once as usize) {
        let numbers = number..rows.min(number + at_once);
        for done in (0..columns.count).step_by(piece as usize) {
            // When the pixels come in reverse, the last one to take is the first one to read.
            let way = (piece.min(columns.count - done) - 1) * columns.step;
            let first = columns.first + done * columns.step + way.min(0);
            let width = way.unsigned_abs() as usize + 1;
            let bytes = aligned(&mut room, (numbers.end - number) as usize * width * SIZE);
            if let Some(image) = &image {
                let mut starts = Vec::new();
                for number in numbers.clone() {
                    starts.extend(places(others, number).into_iter().rev().chain(once(first - 1)));
                }
                let mut shape = vec![1; axes.len()];
                shape[others.len()] = width;
                let kind = Type::from(image.layout().kind);
                match image.read(kind, true, &starts, &shape, 1, bytes) {
                    // Pixel 0. Those behind the end were refused before.
                    Err(Error::Argument(_)) => return Err(Fail(status::BAD_PIX_NUM)),
                    done => done.or_else(|error| fail(status::DATA_DECOMPRESSION_ERR, error.to_string()))?,
                }
                if cfg!(target_endian = "little") {
                    let (pixels, _) = bytes.as_chunks_mut::<SIZE>();
                    pixels.iter_mut().for_each(|pixel| pixel.reverse());
                }
            } else {
                // Parameters of a group can come before the pixels.
                let start = from.layout.datastart.saturating_add(from.columns[1].tbcol);
                for (number, bytes) in numbers.clone().zip(bytes.chunks_exact_mut(width * SIZE)) {
                    // The number of the first pixel in the whole image, counted from 1.
                    let (mut first, mut stride) = (first, axes[0]);
                    for (index, length) in places(others, number).into_iter().zip(&axes[1..]) {
                        first = index.saturating_mul(stride).saturating_add(first);
                        stride = stride.saturating_mul(*length);
                    }
                    if first < 1 {
                        let message = format!("Starting element number less than 1: {first}");
                        return fail(status::BAD_ELEM_NUM, message);
                    }
                    let at = (first - 1).saturating_mul(SIZE as i64).saturating_add(start);
                    from.read_at(at as u64, bytes)?;
                }
            }
            tidy(bytes, to.bitpix);
            if columns.step == 1 {
                to.write(bytes)?;
            } else {
                let rows = bytes.chunks_exact(width * SIZE);
                to.write(
                    &rows
                        .flat_map(|row| take::<SIZE>(row, columns.step))
                        .collect::<Vec<u8>>(),
                )?;
            }
        }
    }
    Ok(())
}

/// The current HDU, which is a compressed image, for `torchfits_tiles`.
fn decoder(file: &File) -> Done<Image> {
    let (start, end) = (file.start() as u64, file.next_start() as usize);
    let options = |header| Options {
        hdu: Some(file.current() as usize),
        header: Some(header),
        index: None,
        cell_px: None,
        keep: Keep::Nothing,
        reading: Reading::default(),
    };
    let image = if let Some(bytes) = file.storage().bytes() {
        let hdu = bytes[..end.min(bytes.len())].get(start as usize..).unwrap_or_default();
        Image::from(Disk::from_memory(Arc::new(hdu.to_vec())), &options(0))
    } else {
        let handle = file.storage().file().and_then(|file| file.try_clone().ok());
        let handle = handle.ok_or(Fail(status::READ_ERROR))?;
        Disk::from_file(Arc::new(handle), Reading::default()).and_then(|disk| Image::from(disk, &options(start)))
    };
    image.or_else(|error| fail(status::DATA_DECOMPRESSION_ERR, error.to_string()))
}

/// Where a row of the section is on all axes but the first one, counted from 0.
fn places(others: &[Range], mut number: i64) -> Vec<i64> {
    let place = |range: &Range| {
        let index = number % range.count;
        number /= range.count;
        range.first - 1 + index * range.step
    };
    others.iter().map(place).collect()
}

/// So many bytes, where any number can start.
fn aligned(room: &mut Vec<u8>, length: usize) -> &mut [u8] {
    room.resize(length + size_of::<f64>(), 0);
    let start = room.as_ptr().align_offset(size_of::<f64>());
    &mut room[start..][..length]
}

/// Every so many pixels, beginning with the first one, or with the last one if the step is negative.
fn take<const SIZE: usize>(bytes: &[u8], step: i64) -> Vec<u8> {
    let pixels = bytes.as_chunks::<SIZE>().0.iter().copied();
    let taken: Vec<[u8; SIZE]> = if step > 0 {
        pixels.step_by(step as usize).collect()
    } else {
        pixels.rev().step_by(step.unsigned_abs() as usize).collect()
    };
    taken.into_flattened()
}

/// Missing pixels become the same NaN, as in CFITSIO. That reads the pixels as numbers and writes them again, and
/// infinite ones are lost there as well, those too small for a normal number, and the one number that means a missing
/// pixel to it. Here they stay as they are.
fn tidy(pixels: &mut [u8], bitpix: i32) {
    macro_rules! tidy {
        ($number:ty) => {
            for pixel in pixels.as_chunks_mut().0 {
                if <$number>::from_be_bytes(*pixel).is_nan() {
                    *pixel = [0xFF; size_of::<$number>()];
                }
            }
        };
    }
    match bitpix {
        -32 => tidy!(f32),
        -64 => tidy!(f64),
        _ => {}
    }
}
