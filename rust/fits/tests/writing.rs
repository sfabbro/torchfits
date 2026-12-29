//! Changes in files, and what happens when these are damaged.

use std::collections::BTreeMap;
use std::fs;

use bolide_base::numbers::Plain;
use bolide_base::{Array, DType, Error};
use common::{BLOCK, Random, Temporary, hdu};
use made::{all_kinds, ragged};
use torchfits::cards::Value;
use torchfits::checksums::{self, Answer};
use torchfits::tables::{Choice, Table, Values};
use torchfits::writing::cards::{self, Header, Put};
use torchfits::writing::columns::{Lists, Payload, Row};
use torchfits::writing::rows::{self, Batch, Stored, Way};
use torchfits::writing::sums::What;
use torchfits::writing::{self, At, Edit, boxes, images, splice, tables};
use torchfits::{Fits, Which};
use torchfits_compat::file::File;

mod common;
mod made;

const WAY: Way = Way {
    threads: 2,
    most_heap: 1 << 31,
    may_widen: true,
};

/// An image of 30 rows of 40 numbers.
fn image(bitpix: i32, more: &[&str]) -> Vec<u8> {
    let bitpix = format!("BITPIX  = {bitpix:20}");
    let cards = [
        &[
            "SIMPLE  =                    T",
            &bitpix,
            "NAXIS   =                    2",
            "NAXIS1  =                   40",
            "NAXIS2  =                   30",
        ],
        more,
    ];
    let data = (0..1200i16).flat_map(i16::to_be_bytes);
    hdu(&cards.concat(), &data.collect::<Vec<_>>())
}

fn plain<'a>(bytes: &'a [u8], dtype: DType, shape: &'a [usize]) -> Plain<'a> {
    Plain { bytes, dtype, shape }
}

fn bytes_of<const N: usize, T>(numbers: &[T], bytes: impl Fn(&T) -> [u8; N]) -> Vec<u8> {
    numbers.iter().flat_map(bytes).collect()
}

fn sums_are_right(name: &str, hdu: i64) -> bool {
    let fits = Fits::open_path(name).unwrap();
    let (data, all) = checksums::verify(&fits, hdu, 1, |_, _| {}).unwrap();
    matches!((data, all), (Answer::Right, Answer::Right))
}

#[test]
fn a_box_of_pixels() {
    let file = Temporary::new(
        "box",
        &image(
            16,
            &["BSCALE  =                  0.5", "BZERO   =                  10."],
        ),
    );
    write_sums(file.name(), 0);

    let before = fs::read(&file.0).unwrap();
    let values = bytes_of(&[1.5f32, 2.0, 10.0, 11.0, 12.0, -7.2], |v| v.to_ne_bytes());
    let which = Which::Number(0);
    let values = plain(&values, DType::Float32, &[2, 3]);
    assert_eq!(boxes::write(file.name(), &which, &[4, 7], &values, 1).unwrap(), None);
    assert!(sums_are_right(file.name(), 0));
    let after = fs::read(&file.0).unwrap();
    let mut wanted: Vec<i16> = (0..1200).collect();
    wanted[4 * 40 + 7..][..3].copy_from_slice(&[-17, -16, 0]);
    wanted[5 * 40 + 7..][..3].copy_from_slice(&[2, 4, -34]);
    assert_eq!(after[BLOCK..][..2400], bytes_of(&wanted, |v| v.to_be_bytes()));
    assert_eq!(before.len(), after.len());

    for (start, value, text) in [
        ([4, 38], 0.0, "does not fit"),
        ([0, 0], 1e6, "stored range"),
        ([0, 0], f32::NAN, "BLANK"),
    ] {
        let mut values = bytes_of(&[1.0f32, 2.0], |v| v.to_ne_bytes());
        values.extend(value.to_ne_bytes());
        let values = plain(&values, DType::Float32, &[1, 3]);
        let error = boxes::write(file.name(), &which, &start, &values, 1).unwrap_err();
        assert!(
            matches!(&error, Error::Argument(why) if why.contains(text)),
            "{error:?}"
        );
    }
    assert_eq!(fs::read(&file.0).unwrap(), after);

    fs::write(&file.0, &after[..BLOCK + 2300]).unwrap();
    let values = plain(&[0; 8], DType::Float32, &[1, 2]);
    let error = boxes::write(file.name(), &which, &[29, 38], &values, 1).unwrap_err();
    assert!(
        matches!(&error, Error::File(why) if why.contains("truncated")),
        "{error:?}"
    );
    assert_eq!(fs::read(&file.0).unwrap(), after[..BLOCK + 2300]);
}

fn shorts(name: &str) -> Vec<i16> {
    let fits = Fits::open_path(name).unwrap();
    let table = fits.table(1).unwrap();
    numbers(&fits, &table, "SHORT").numbers::<i16>().to_vec()
}

fn numbers(fits: &Fits, table: &Table, name: &str) -> Array {
    let index = table.index(name).unwrap();
    match fits.reader(table, 1).read(Choice::Span(0, table.rows), &[index]) {
        Ok(mut values) => match values.remove(0) {
            Values::Same(array) => array,
            Values::Ragged { .. } => panic!("{name} is ragged"),
        },
        Err(error) => panic!("{error:?}"),
    }
}

fn batch<'a>(values: &'a Plain<'a>) -> Batch<'a> {
    Batch {
        columns: vec![("SHORT".into(), Payload::Numbers(values))],
        rows: values.shape[0],
        stored: Stored::All,
    }
}

#[test]
fn rows_of_a_table() {
    let file = Temporary::new("rows", &all_kinds());
    let name = file.name();
    let mut wanted: Vec<i16> = (0..500).collect();
    let bytes = bytes_of(&[-1i16, -2, -3], |v| v.to_ne_bytes());
    let new = plain(&bytes, DType::Int16, &[3]);

    rows::append(At::new(name, 1), batch(&new), WAY).unwrap();
    wanted.extend([-1, -2, -3]);
    assert_eq!(shorts(name), wanted);
    rows::insert(At::new(name, 1), 100, batch(&new), WAY).unwrap();
    wanted.splice(100..100, [-1, -2, -3]);
    assert_eq!(shorts(name), wanted);
    rows::update(At::new(name, 1), 7, batch(&new), WAY).unwrap();
    wanted[7..10].copy_from_slice(&[-1, -2, -3]);
    assert_eq!(shorts(name), wanted);
    rows::delete(At::new(name, 1), 2, 420).unwrap();
    wanted.drain(2..422);
    assert_eq!(shorts(name), wanted);
    assert_eq!(fs::metadata(&file.0).unwrap().len() % BLOCK as u64, 0);

    rows::delete(At::new(name, 1), 80, 1000).unwrap();
    wanted.truncate(80);
    assert_eq!(shorts(name), wanted);
    assert!(rows::delete(At::new(name, 1), 80, 1).is_err());
    rows::drop(At::new(name, 1), &["PAIR".into()]).unwrap();
    rows::rename(At::new(name, 1), &BTreeMap::from([("SHORT".into(), "LONG".into())])).unwrap();
    let fits = Fits::open_path(name).unwrap();
    let table = fits.table(1).unwrap();
    assert!(table.index("PAIR").is_err());
    assert_eq!(numbers(&fits, &table, "LONG").numbers::<i16>(), wanted);
}

#[test]
fn rows_that_are_as_the_table_stores_them() {
    let cards = [
        "XTENSION= 'BINTABLE'",
        "BITPIX  =                    8",
        "NAXIS   =                    2",
        "NAXIS1  =                    8",
        "NAXIS2  =                    1",
        "PCOUNT  =                    0",
        "GCOUNT  =                    1",
        "TFIELDS =                    2",
        "TFORM1  = '1I'",
        "TTYPE1  = 'ONE'",
        "TFORM2  = '3I'",
        "TTYPE2  = 'THREE'",
    ];
    let row = [0, 1, 0, 2, 0, 3, 0, 4];
    let bytes = bytes_of(&[1i16, 2, 3, 1, 2, 3], |v| v.to_ne_bytes());
    let (ones, threes) = (
        plain(&bytes[..4], DType::Int16, &[2]),
        plain(&bytes, DType::Int16, &[2, 3]),
    );
    let (bits, longer) = (
        plain(&bytes[..4], DType::UInt16, &[2]),
        plain(&bytes[..6], DType::Int16, &[3]),
    );
    let scale = [&cards[..], &["TSCAL1  =                  2."]].concat();
    let packed = [&cards[..], &["ZTABLE  =                    T"]].concat();
    let both: &[(&str, &Plain)] = &[("THREE", &threes), ("ONE", &ones)];
    for (cards, columns, fits) in [
        (&cards[..], both, true),
        (&cards, &[("ONE", &ones)], false),
        (&cards, &[("ONE", &ones), ("TWO", &threes)], false),
        (&cards, &[("ONE", &bits), ("THREE", &threes)], false),
        (&cards, &[("ONE", &longer), ("THREE", &threes)], false),
        (&cards, &[("ONE", &ones), ("THREE", &ones)], false),
        (&scale, both, false),
        (&packed, both, false),
    ] {
        let file = Temporary::new("plain", &[image(16, &[]), hdu(cards, &row)].concat());
        let before = fs::read(&file.0).unwrap();
        let columns = columns
            .iter()
            .map(|&(name, values)| (name.into(), Payload::Numbers(values)));
        let batch = Batch {
            columns: columns.collect(),
            rows: 2,
            stored: Stored::Those(Vec::new()),
        };
        assert_eq!(
            rows::append_plain(At::new(file.name(), 1), batch, 1).unwrap(),
            fits,
            "{cards:?}"
        );
        let after = fs::read(&file.0).unwrap();
        if fits {
            let start = after.len() - BLOCK;
            assert_eq!(
                after[start..][..24],
                [&row[..], &[0, 1, 0, 1, 0, 2, 0, 3], &[0, 2, 0, 1, 0, 2, 0, 3]].concat()
            );
        } else {
            assert_eq!(before, after);
        }
    }
    let batch = batch(&ones);
    assert!(!rows::append_plain(At::new("/nowhere/at/all.fits", 1), batch, 1).unwrap());
}

fn write_sums(name: &str, hdu: usize) {
    let edit = Edit::open(At::new(name, hdu), "a test").unwrap();
    edit.change("a test", |file| file.renew_sums(What::Anything)).unwrap();
}

#[test]
fn what_a_file_has_lost_is_no_zeros_after_a_change_before_it() {
    let data: Vec<u8> = (1..=2000i32).flat_map(i32::to_be_bytes).collect();
    let cards = [
        "XTENSION= 'IMAGE   '",
        "BITPIX  =                   32",
        "NAXIS   =                    1",
    ];
    let last = hdu(
        &[
            &cards[..],
            &["NAXIS1  =                 2000", "PCOUNT  =                    0"],
        ]
        .concat(),
        &data,
    );
    let whole = [all_kinds(), last].concat();
    let bytes = bytes_of(&[-1i16; 900], |v| v.to_ne_bytes());
    let new = plain(&bytes, DType::Int16, &[900]);
    // 640 bytes of the last record are fill, which nobody misses.
    for cut in [1, 640, 641, 2879, BLOCK + 7] {
        let file = Temporary::new("cut", &whole[..whole.len() - cut]);
        let still = |step: &str| {
            let fits = Fits::open_path(file.name()).unwrap();
            let pixels = fits
                .image(2)
                .and_then(|image| torchfits::images::read_whole(&image, false, 1));
            assert_eq!(pixels.is_ok(), cut <= 640, "{step} {cut}");
        };
        still("before");
        rows::append(At::new(file.name(), 1), batch(&new), WAY).unwrap();
        still("append");
        rows::insert(At::new(file.name(), 1), 100, batch(&new), WAY).unwrap();
        still("insert");
        writing::make_room_for_sums(At::new(file.name(), 1), "a test").unwrap();
        still("header");
        rows::delete(At::new(file.name(), 1), 2, 2000).unwrap();
        still("delete");
    }
}

#[test]
fn a_header_gets_room_for_checksums_before_its_data_come() {
    // With two more cards it takes another block.
    let more: Vec<String> = (0..30).map(|i| format!("{:8}= {i:20}", format!("KEY{i}"))).collect();
    let bytes = image(16, &more.iter().map(String::as_str).collect::<Vec<_>>());
    let (header, data) = bytes.split_at(BLOCK);
    assert_eq!(data.len(), BLOCK);
    let (once, twice) = (
        Temporary::new("sums-once", &bytes),
        Temporary::new("sums-twice", header),
    );
    write_sums(once.name(), 0);
    writing::make_room_for_sums(At::new(twice.name(), 0), "a test").unwrap();
    let longer = fs::read(&twice.0).unwrap();
    assert_eq!(longer.len(), 2 * BLOCK);
    fs::write(&twice.0, [&longer, data].concat()).unwrap();
    write_sums(twice.name(), 0);
    let read = |file: &Temporary| {
        assert!(sums_are_right(file.name(), 0));
        let (cards, data) = (fs::read(&file.0).unwrap(), BLOCK * 2);
        let names: Vec<Vec<u8>> = cards[..data].chunks(80).map(|card| card[..8].to_vec()).collect();
        (names, cards[data..].to_vec())
    };
    assert_eq!(read(&once), read(&twice));
    assert_eq!(read(&once).1, data);
}

#[test]
fn checksums_follow_from_what_changes() {
    let file = Temporary::new("sums", &[&all_kinds()[..], &ragged()[BLOCK..]].concat());
    let name = file.name();
    write_sums(name, 1);
    write_sums(name, 2);
    let mut random = Random::default();
    let bytes: Vec<u8> = (0..400).map(|i| i as u8).collect();
    for round in 0..200 {
        let rows = shorts(name).len();
        let count = 1 + random.below(if round % 9 == 0 { 200 } else { 5 });
        let shape = [count];
        let new = plain(&bytes[..2 * count], DType::Int16, &shape);
        match random.below(5) {
            0 => assert!(rows::append(At::new(name, 1), batch(&new), WAY).unwrap()),
            1 => assert!(rows::insert(At::new(name, 1), random.below(rows + 1), batch(&new), WAY).unwrap()),
            2 => assert!(rows::update(At::new(name, 1), random.below(rows - count + 1), batch(&new), WAY).unwrap()),
            3 if rows > 300 => rows::delete(At::new(name, 1), random.below(rows), count).unwrap(),
            _ => {
                let new = if round % 2 == 0 { "name" } else { "other" };
                let old = Fits::open_path(name).unwrap().table(1).unwrap().columns[4].name.clone();
                rows::rename(At::new(name, 1), &BTreeMap::from([(old, new.into())])).unwrap();
            }
        }
        assert!(sums_are_right(name, 1) && sums_are_right(name, 2), "round {round}");
    }
    rows::drop(At::new(name, 1), &["PAIR".into()]).unwrap();
    rows::delete(At::new(name, 2), 3, 5).unwrap();
    assert!(sums_are_right(name, 1) && sums_are_right(name, 2));
    assert_eq!(fs::read(&file.0).unwrap().len() % BLOCK, 0);

    // Damage from before a change does not go away with it.
    let mut bytes = fs::read(&file.0).unwrap();
    let start = Fits::open_path(name).unwrap().hdu(1, "a test").unwrap().data.start as usize;
    bytes[start] ^= 1;
    fs::write(&file.0, &bytes).unwrap();
    assert!(!sums_are_right(name, 1));
    rows::delete(At::new(name, 1), 5, 5).unwrap();
    assert!(!sums_are_right(name, 1));
    write_sums(name, 1);
    assert!(sums_are_right(name, 1));
}

/// It can be written into a header, but no table with it can be read.
#[test]
fn a_format_that_nobody_reads() {
    let file = Temporary::new("format", b"");
    fs::remove_file(file.name()).unwrap();
    let row = Row {
        dtype: DType::Int16,
        bytes: vec![0; 4].into(),
    };
    let column = tables::New {
        name: "A".into(),
        payload: Payload::Arrays(Lists::Each(vec![row])),
        schema: tables::Schema {
            format: Some("3PI".into()),
            ..Default::default()
        },
    };
    let mut new = Edit::create(file.name(), None).unwrap();
    let error = tables::add(&mut new, vec![column], Header::default(), false, false, 1).unwrap_err();
    assert!(error.to_string().contains("Failed to create table"), "{error}");
}

#[test]
fn rows_of_a_stream() {
    let file = Temporary::new("stream", &all_kinds());
    let mut wanted = shorts(file.name());
    let mut stream = rows::Stream::open(At::new(file.name(), 1)).unwrap();
    for numbers in [[7i16, 8], [9, 10]] {
        let bytes = bytes_of(&numbers, |v| v.to_ne_bytes());
        stream.append(batch(&plain(&bytes, DType::Int16, &[2])), WAY).unwrap();
        wanted.extend(numbers);
    }
    stream.finish().unwrap();
    assert_eq!(shorts(file.name()), wanted);
    // It would lose all of them with the copy.
    let copy = At {
        is_atomic: true,
        ..At::new(file.name(), 1)
    };
    assert!(rows::Stream::open(copy).is_err());
}

/// A table with an array and a number in each row, and THEAP that leaves a gap before the arrays. An image follows.
fn with_gap(gap: usize, arrays: &[&[i32]]) -> Vec<u8> {
    let (mut rows, mut heap) = (Vec::new(), vec![0x33; gap]);
    for (i, array) in (0i16..).zip(arrays) {
        let descriptor = [array.len(), heap.len() - gap].map(|n| (n as i32).to_be_bytes());
        rows.extend([&descriptor.concat()[..], &i.to_be_bytes()].concat());
        heap.extend(array.iter().flat_map(|number| number.to_be_bytes()));
    }
    let numbers = [
        format!("NAXIS2  = {}", arrays.len()),
        format!("PCOUNT  = {}", heap.len()),
        format!("THEAP   = {}", rows.len() + gap),
    ];
    let cards = [
        "XTENSION= 'BINTABLE'",
        "BITPIX  = 8",
        "NAXIS   = 2",
        "NAXIS1  = 10",
        &numbers[0],
        &numbers[1],
        "GCOUNT  = 1",
        "TFIELDS = 2",
        "TTYPE1  = 'ARRAYS'",
        "TFORM1  = '1PJ(9)'",
        "TTYPE2  = 'SHORT'",
        "TFORM2  = '1I'",
        &numbers[2],
    ];
    let first = hdu(&["SIMPLE  = T", "BITPIX  = 8", "NAXIS   = 0"], &[]);
    let mut last = image(16, &["PCOUNT  = 0", "GCOUNT  = 1"]);
    last[..80].copy_from_slice(format!("{:80}", "XTENSION= 'IMAGE'").as_bytes());
    [first, hdu(&cards, &[rows, heap].concat()), last].concat()
}

/// The standard counts the gap in PCOUNT, and CFITSIO does not. If the gap is longer than what is left of a block, they
/// do not agree where the next HDU starts.
#[test]
fn a_gap_before_the_heap() {
    let found = |name: &str| {
        let fits = Fits::open_path(name).unwrap();
        let table = fits.table(1).unwrap();
        assert!(fits.image(2).is_ok());
        let index = table.index("ARRAYS").unwrap();
        let mut values = fits
            .reader(&table, 1)
            .read(Choice::Span(0, table.rows), &[index])
            .unwrap();
        let Values::Ragged { values, offsets } = values.remove(0) else {
            panic!("they are ragged")
        };
        let (values, offsets): (&[i32], &[i64]) = (values.numbers(), offsets.numbers());
        let array = |at: &[i64]| values[at[0] as usize..at[1] as usize].to_vec();
        offsets.windows(2).map(array).collect::<Vec<_>>()
    };
    let new = |name: &str| {
        let row = |numbers: &[i32]| Row {
            dtype: DType::Int32,
            bytes: bytes_of(numbers, |v| v.to_ne_bytes()).into(),
        };
        Batch {
            columns: vec![(name.to_owned(), Payload::Arrays(Lists::Each(vec![row(&[7, 8, 9, 10])])))],
            rows: 1,
            stored: Stored::All,
        }
    };
    let (a, b, c, d) = (&[1, 2, 3][..], &[][..], &[4, 5][..], &[7, 8, 9, 10][..]);
    let ways: [(Change<'_>, &[&[i32]]); 5] = [
        (
            &|name| rows::append(At::new(name, 1), new("ARRAYS"), WAY).is_ok(),
            &[a, b, c, d],
        ),
        (
            &|name| rows::insert(At::new(name, 1), 1, new("ARRAYS"), WAY).is_ok(),
            &[a, d, b, c],
        ),
        (
            &|name| rows::update(At::new(name, 1), 2, new("ARRAYS"), WAY).is_ok(),
            &[a, b, d],
        ),
        (&|name| rows::delete(At::new(name, 1), 0, 1).is_ok(), &[b, c]),
        (
            &|name| rows::drop(At::new(name, 1), &["SHORT".into()]).is_ok(),
            &[a, b, c],
        ),
    ];
    for (change, expected) in ways {
        for gap in [0, 1, 100, 2800, 9000] {
            let file = Temporary::new("gap", &with_gap(gap, &[a, b, c]));
            assert_eq!(found(file.name()), [a, b, c]);
            assert!(change(file.name()));
            assert_eq!(found(file.name()), expected, "a gap of {gap} bytes");
        }
    }
}

/// Changes the file with this name, and says whether it could.
type Change<'a> = &'a dyn Fn(&str) -> bool;

#[test]
fn new_ones_come_behind_what_a_file_has() {
    // The table has blanks behind its data, which somebody who closes it would repair.
    let mut bytes = ragged();
    *bytes.last_mut().unwrap() = b' ';
    let file = Temporary::new("behind", &bytes);
    let pixels = bytes_of(&[1i16, 2, 3, 4], |v| v.to_ne_bytes());
    let add = |name: &str| {
        let mut file = Edit::behind(name)?;
        let new = plain(&pixels, DType::Int16, &[2, 2]);
        images::add(&mut file, Some(&new), cards::Header::default(), true, 1)?;
        images::add(&mut file, Some(&new), cards::Header::default(), false, 1)?;
        file.finish("a test")
    };
    add(file.name()).unwrap();
    let found = fs::read(file.name()).unwrap();
    assert!(found.starts_with(&bytes));
    assert_eq!(found.len(), bytes.len() + 4 * BLOCK);
    assert_eq!(&found[bytes.len()..][..20], b"XTENSION= 'IMAGE   '");
    assert_eq!(Fits::open_path(file.name()).unwrap().count().unwrap(), 4);
    assert!(sums_are_right(file.name(), 2));

    // The end of the last HDU is missing, or it is not the end of the file.
    let (size, tail) = (bytes.len(), |fill: u8| [&bytes[..], &[fill; BLOCK]].concat());
    let missing = &format!(
        "the file is cut off: its last one ends at byte {size}, and it has {} bytes",
        size - 1
    );
    let more = &format!("behind the last one, which ends at byte {size}, are {BLOCK} bytes that are none. If nobody");
    for (bytes, why) in [
        (bytes[..size - 1].to_vec(), &missing[..]),
        (bytes[..size - BLOCK].to_vec(), "is cut off"),
        (tail(0), more),
        (tail(b'x'), more),
        (vec![], "FITS"),
        (vec![0; 2 * BLOCK], "FITS"),
        ([&bytes[..], b"XTENSION= 'IMAGE   '"].concat(), "truncated"),
    ] {
        let file = Temporary::new("cannot-follow", &bytes);
        let error = add(file.name()).unwrap_err().to_string();
        assert!(error.contains(why) && error.contains(file.name()), "{error}");
        assert!(fs::read(file.name()).unwrap() == bytes);
    }
    // Somebody else changes a file between two that we add.
    add(file.name()).unwrap();
    let longer = [fs::read(file.name()).unwrap(), b"x".to_vec()].concat();
    fs::write(file.name(), longer).unwrap();
    let error = add(file.name()).unwrap_err().to_string();
    assert!(error.contains(" 1 bytes that are none"), "{error}");
}

/// Whatever is wrong with a file, a change of it is made, or it is refused and no byte is another one. The file does
/// not grow without limit.
#[test]
fn damaged_files_are_errors() {
    let sums = ["DATASUM = '1234    '", "CHECKSUM= 'aaaaaaaaaaaaaaaa'"];
    let mut random = Random::default();
    let bytes = bytes_of(&[1i16, 2, 3], |v| v.to_ne_bytes());
    let new = plain(&bytes, DType::Int16, &[3]);
    let ways: [(&str, Change<'_>); 9] = [
        ("box", &|name| {
            boxes::write(
                name,
                &Which::Number(0),
                &[3, 5],
                &plain(&bytes, DType::Int16, &[1, 3]),
                1,
            )
            .is_ok()
        }),
        ("append", &|name| {
            rows::append(At::new(name, 1), batch(&new), WAY).is_ok()
        }),
        ("insert", &|name| {
            rows::insert(At::new(name, 1), 1, batch(&new), WAY).is_ok()
        }),
        ("update", &|name| {
            rows::update(At::new(name, 1), 1, batch(&new), WAY).is_ok()
        }),
        ("delete", &|name| rows::delete(At::new(name, 1), 1, 2).is_ok()),
        ("drop", &|name| {
            rows::drop(At::new(name, 1), &["NAME".into()])
                .or_else(|_| rows::drop(At::new(name, 1), &["ARRAYS".into()]))
                .is_ok()
        }),
        ("card", &|name| {
            let new = |header: &mut File| cards::put(header, "NEW", &Value::Integer(5), "", Put::Set);
            let edit = Edit::open(At::new(name, 0), "a test");
            edit.and_then(|edit| edit.change("a test", |file| file.change_header(new)))
                .is_ok()
        }),
        ("sums", &|name| {
            let edit = Edit::open(At::new(name, 1), "a test");
            edit.and_then(|edit| edit.change("a test", |file| file.renew_sums(What::Anything)))
                .is_ok()
        }),
        ("places", &|name| {
            Fits::open_path(name).and_then(|fits| splice::places(&fits)).is_ok()
        }),
    ];
    let with_sums = Temporary::new("with-sums", &all_kinds());
    write_sums(with_sums.name(), 1);
    let good = [
        [image(16, &sums), all_kinds()[BLOCK..].to_vec()].concat(),
        [image(-32, &["BSCALE  = 2."]), ragged()[BLOCK..].to_vec()].concat(),
        fs::read(&with_sums.0).unwrap(),
        ragged(),
    ];
    for (what, change) in ways {
        let mut done = 0;
        for i in 0..400 {
            let good = &good[i % good.len()];
            let bytes = if i < 4 { good.clone() } else { random.damage(good) };
            let file = Temporary::new(&format!("damaged-{what}"), &bytes);
            let is_done = change(file.name());
            let after = fs::read(&file.0).unwrap();
            assert!(is_done || after == bytes, "{what} leaves something behind an error");
            assert!(
                after.len() <= bytes.len() + 100 * BLOCK,
                "{what} makes {} bytes of {}",
                after.len(),
                bytes.len()
            );
            done += usize::from(is_done);
        }
        assert!(done > 50, "{what} worked {done} times");
    }
}
