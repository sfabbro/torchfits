//! New tables: the values that somebody writes are those that come back, also from a compressed table.

use std::fs;

use bolide_base::numbers::Plain;
use bolide_base::{Array, DType};
use torchfits::Fits;
use torchfits::checksums::{self, Answer};
use torchfits::tables::{Choice, Values};
use torchfits::writing::cards::Header;
use torchfits::writing::columns::{Lists, Payload, Row};
use torchfits::writing::images;
use torchfits::writing::packed::{pack, unpack};
use torchfits::writing::tables::{New, Null, Schema, add};
use torchfits::writing::texts::Texts;
use torchfits::writing::{Edit, sum_up};
use torchfits_compat::{cards as raw, header};

use crate::files::Temporary;
use crate::limits::{USUAL, within};
use crate::tables::{MOST_SHARED, integer, real, row, same, values_of};
use crate::{Choices, short};

const TYPES: [DType; 13] = [
    DType::Bool,
    DType::UInt8,
    DType::Int8,
    DType::Int16,
    DType::UInt16,
    DType::Int32,
    DType::UInt32,
    DType::Int64,
    DType::UInt64,
    DType::Float32,
    DType::Float64,
    DType::Complex64,
    DType::Complex128,
];

/// What a column of a new table can get.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Numbers,
    Logicals,
    Fixed,
    List,
    Each,
    Joined,
}

/// The values of a column, in the memory of the caller.
#[derive(Debug)]
struct Column {
    kind: Kind,
    dtype: DType,
    shape: Vec<usize>,
    /// How many values each row has.
    counts: Vec<usize>,
    bytes: Vec<u8>,
    /// For truth values, those that are missing.
    gone: Vec<u8>,
    schema: Schema,
}

/// Numbers that look like chance. Small ones fit into every type.
fn numbers(dtype: DType, count: usize, seed: u64, are_small: bool) -> Vec<u8> {
    let mut state = seed + 1;
    let mut next = || {
        state = state.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29) ^ 0x55;
        state >> 8
    };
    let mut bytes = Vec::new();
    for _ in 0..count {
        let number = next();
        let small = number % 100;
        match dtype {
            DType::Bool => bytes.push((number & 1) as u8),
            DType::Float32 | DType::Complex64 if are_small => {
                (0..dtype.size() / 4).for_each(|_| bytes.extend((small as f32).to_ne_bytes()));
            }
            DType::Float64 | DType::Complex128 if are_small => {
                (0..dtype.size() / 8).for_each(|_| bytes.extend((small as f64).to_ne_bytes()));
            }
            _ if are_small => bytes.extend(&small.to_le_bytes()[..dtype.size()]),
            _ => (0..dtype.size()).for_each(|_| bytes.push(next() as u8)),
        }
    }
    bytes
}

impl Column {
    fn new(choices: &mut Choices, rows: usize) -> Column {
        let kind = choices.pick(&[
            Kind::Numbers,
            Kind::Numbers,
            Kind::Logicals,
            Kind::Fixed,
            Kind::List,
            Kind::Each,
            Kind::Joined,
        ]);
        let each = choices.pick(&[1, 1, 1, 2, 3, 9]);
        let is_text = matches!(kind, Kind::Fixed | Kind::List);
        let dtype = match kind {
            Kind::Logicals => DType::Bool,
            Kind::Fixed | Kind::List => DType::UInt8,
            _ => choices.pick(&TYPES),
        };
        let seed = u64::from(choices.byte());
        let counts: Vec<usize> = (0..rows)
            .map(|row| match kind {
                Kind::Numbers | Kind::Logicals | Kind::Fixed => each,
                _ => (seed as usize + 1) * (row + 3) % 7,
            })
            .collect();
        let count = counts.iter().sum();
        let mut bytes = numbers(dtype, count, seed, choices.yes());
        if is_text {
            bytes.iter_mut().for_each(|byte| *byte = b' ' + *byte % 95);
        }
        Column {
            kind,
            dtype,
            shape: if each == 1 { vec![rows] } else { vec![rows, each] },
            gone: numbers(DType::Bool, count, seed + 7, true),
            counts,
            bytes,
            schema: schema(choices, each, kind),
        }
    }

    fn payload<'a>(&'a self, (values, gone): (&'a Plain<'a>, &'a Plain<'a>), starts: &'a [usize]) -> Payload<'a> {
        let (dtype, size) = (self.dtype, self.dtype.size());
        let of_row = |ends: &[usize]| Row {
            dtype,
            bytes: self.bytes[ends[0] * size..ends[1] * size].into(),
        };
        match self.kind {
            Kind::Numbers => Payload::Numbers(values),
            Kind::Logicals => Payload::Logicals(values, gone),
            Kind::Fixed => Payload::Texts(Texts::Fixed {
                bytes: (&self.bytes).into(),
                size: self.shape.get(1).copied().unwrap_or(1),
            }),
            Kind::List => Payload::Texts(Texts::List {
                bytes: self.bytes.clone(),
                ends: starts[1..].to_vec(),
            }),
            Kind::Each => Payload::Arrays(Lists::Each(starts.windows(2).map(of_row).collect())),
            Kind::Joined => Payload::Arrays(Lists::Joined(
                Row {
                    dtype,
                    bytes: (&self.bytes).into(),
                },
                starts,
            )),
        }
    }

    fn plain<'a>(&'a self, bytes: &'a [u8]) -> Plain<'a> {
        Plain {
            bytes,
            dtype: self.dtype,
            shape: &self.shape,
        }
    }

    fn starts(&self) -> Vec<usize> {
        let ends = self.counts.iter().scan(0, |end, count| {
            *end += count;
            Some(*end)
        });
        [0].into_iter().chain(ends).collect()
    }

    /// See that the values of a column which has been read are these.
    fn check(&self, found: &Values, is_ascii: bool, rows: usize) {
        let has_format = self.schema.format.is_some();
        let (size, starts) = (self.dtype.size(), self.starts());
        if matches!(self.kind, Kind::Fixed | Kind::List) {
            for at in 0..rows {
                let text = self.bytes[starts[at]..starts[at + 1]].trim_ascii_end();
                let found = row(found, at).split(|&byte| byte == 0).next().unwrap_or_default();
                let found = found.trim_ascii_end();
                assert!(
                    if has_format {
                        text.starts_with(found)
                    } else {
                        found == text
                    },
                    "{:?} is {:?}",
                    text.escape_ascii().to_string(),
                    found.escape_ascii().to_string()
                );
            }
            return;
        }
        // Text ends at the first zero, and gets blanks instead.
        if self.schema.format.as_ref().is_some_and(|format| format.contains('A')) {
            return;
        }
        if !has_format && !is_ascii {
            for at in 0..rows {
                let old = &self.bytes[starts[at] * size..starts[at + 1] * size];
                let new = row(found, at);
                // A reader says for itself which truth values are missing.
                let is_there = |i: &usize| self.kind != Kind::Logicals || self.gone[starts[at] + i] == 0;
                assert_eq!(new.len(), old.len(), "row {at}");
                let same = (0..old.len()).filter(is_there).all(|i| old[i] == new[i]);
                assert!(same, "row {at}: {old:?} is {new:?}");
            }
            return;
        }
        let Values::Same(array) = found else { return };
        let count = self.bytes.len() / size;
        let mut old = Array::new(self.dtype, &[count]).expect("it is small");
        old.bytes_mut().copy_from_slice(&self.bytes);
        if array.bytes().len() / array.dtype().size() != count {
            return;
        }
        // `F12.3` keeps three digits behind the point, however small the number is, and `E12.3` three behind the first.
        let format = self.schema.format.as_deref().unwrap_or_default();
        let digits = format.split_once('.').map_or("", |(_, digits)| digits);
        let step = 0.5001 * 10f64.powi(-digits.trim().parse().unwrap_or(0));
        let (step, of_number) = match format.bytes().next() {
            Some(b'F') if is_ascii => (step, 0.0),
            Some(b'E' | b'D') if is_ascii => (0.0, step),
            _ => (0.0, 0.0),
        };
        for at in 0..count {
            match (integer(&old, at), real(&old, at), integer(array, at), real(array, at)) {
                (Some(old), _, Some(new), _) => assert_eq!(new, old, "number {at}"),
                (Some(old), _, _, Some(new)) => {
                    let old = old as f64;
                    is_near(old, new, step.max(old.abs() * of_number), at);
                }
                (_, Some(old), Some(new), _) => {
                    assert!((new as f64 - old).abs() < 1.0 + old.abs() * 1e-15, "{old:e} is {new}");
                }
                (_, Some(old), _, Some(new)) => is_near(old, new, step.max(old.abs() * of_number), at),
                _ => {}
            }
        }
    }
}

/// A text has some digits, and a float of 32 bits as well. A text can also have a last digit that counts `step` twice.
fn is_near(old: f64, new: f64, step: f64, at: usize) {
    let is_same = new == old || old.is_nan() && new.is_nan();
    let narrow = old as f32;
    let is_near = (new - old).abs() <= step.max(old.abs() * 1e-6) || (new - f64::from(narrow)).abs() <= 1e-40;
    assert!(
        is_same || is_near || f64::from(narrow) == new,
        "number {at}: {old:e} is {new:e}"
    );
}

/// What the caller says about a column: often nothing, and sometimes something that does not fit.
fn schema(choices: &mut Choices, each: usize, kind: Kind) -> Schema {
    if choices.below(3) > 0 {
        return Schema::default();
    }
    let letter = char::from(choices.pick(b"BIJKEDASUVWLXCMZ"));
    let format = match choices.below(8) {
        0 => None,
        1..4 if matches!(kind, Kind::Each | Kind::Joined) => Some(format!("1P{letter}")),
        1..4 => Some(format!("{each}{letter}")),
        4 => Some(choices.pick(&["I10", "F12.3", "E15.7", "D25.17", "A5"]).to_owned()),
        5 => Some(
            choices
                .pick(&["QD(7)", "3PI", "0J", "1000000000000B", "I0", "A", "-1I"])
                .to_owned(),
        ),
        _ => {
            let size = 1 + choices.below(6);
            Some(String::from_utf8_lossy(choices.bytes(size)).into_owned())
        }
    };
    let numbers = [
        None,
        None,
        Some(1.0),
        Some(2.0),
        Some(32768.0),
        Some(0.0),
        Some(f64::NAN),
    ];
    Schema {
        format,
        unit: choices.pick(&["", "Jy", "it's"]).into(),
        null: choices
            .pick(&[None, Some(0), Some(-1), Some(255), Some(i64::MAX), Some(-99)])
            .map(|null| {
                if null == -99 {
                    Null::Text("-".into())
                } else {
                    Null::Number(null)
                }
            }),
        scale: choices.pick(&numbers),
        zero: choices.pick(&numbers),
        dim: choices
            .pick(&["", "", "(2,2)", "(3)", "(9999999999,9999999999)", ")("])
            .into(),
    }
}

/// A new table with columns of any kind.
pub fn created(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let rows = choices.pick(&[3, 0, 1, 2, 40]);
    let (is_ascii, has_checksums, threads) = (choices.below(4) == 3, choices.yes(), 1 + choices.below(2));
    let count = 1 + choices.below(5);
    let columns: Vec<Column> = (0..count).map(|_| Column::new(choices, rows)).collect();
    let name = |i: usize| format!("C{i}");
    within(USUAL + 1000 * bytes.len(), || {
        let disk = Temporary::new(&[]);
        // Nobody writes a new file over one that is there.
        fs::remove_file(disk.name()).expect("it is ours");
        let write = || {
            let mut file = Edit::create(disk.name(), None)?;
            images::add(&mut file, None, Header::default(), false, 1)?;
            let plains: Vec<_> = columns
                .iter()
                .map(|column| (column.plain(&column.bytes), column.plain(&column.gone), column.starts()))
                .collect();
            let new = columns.iter().zip(&plains).enumerate();
            let new = new.map(|(i, (column, (values, gone, starts)))| New {
                name: name(i),
                payload: column.payload((values, gone), starts),
                schema: column.schema.clone(),
            });
            add(
                &mut file,
                new.collect(),
                Header::default(),
                is_ascii,
                has_checksums,
                threads,
            )?;
            sum_up(&mut file, threads)?;
            file.finish("a test")
        };
        if let Err(why) = write() {
            let is_usual = |column: &Column| {
                // Nothing says which numbers an array without rows would have.
                column.schema == Schema::default() && (rows > 0 || !matches!(column.kind, Kind::Each | Kind::Joined))
            };
            assert!(is_ascii || !columns.iter().all(is_usual), "{columns:?}: {why}");
            assert!(
                !fs::exists(disk.name()).unwrap_or(true),
                "a file that nobody has finished"
            );
            return;
        }
        let fits = Fits::open_path(disk.name()).expect("it was written");
        if has_checksums {
            let sums = checksums::verify(&fits, 1, 1, |_, _| {}).expect("it was written");
            assert_eq!(sums, (Answer::Right, Answer::Right), "{columns:?}");
        }
        let table = fits.table(1).unwrap_or_else(|why| panic!("{columns:?}: {why}"));
        assert_eq!((table.rows, table.columns.len()), (rows, count));
        let reader = fits.reader(&table, threads);
        for (i, column) in columns.iter().enumerate() {
            assert_eq!(table.columns[i].name, name(i));
            let schema = &column.schema;
            let found = reader.read(Choice::Span(0, rows), &[i]);
            let has_meaning = schema.scale.is_some() || schema.zero.is_some() || schema.null.is_some();
            // The caller can say things about a column that nobody understands later.
            if schema == &Schema::default() || !has_meaning && schema.dim.is_empty() {
                let found = found.unwrap_or_else(|why| panic!("{column:?}: {why}"));
                column.check(&found[0], is_ascii, rows);
            }
        }
    });
}

/// The header of a compressed table, in the short form. None if the one of the old table says something twice.
fn header_of(old: &Fits, number: i64, made: &torchfits::tables::packed::Summary) -> Option<Vec<u8>> {
    let hdu = old.hdu_if_there(number).ok()??;
    // Its place among the cards says what it is, whatever stands between its name and the `=`.
    let (value, _) = raw::parse(raw::text(hdu.header.cards().get(5)?)).ok()?;
    let heap = raw::integer(&value).ok()?;
    let table = old.table(number).ok()?;
    let columns = table.columns.len();
    let mut short = format!(
        "XTENSION='BINTABLE'\nBITPIX=8\nNAXIS=2\nNAXIS1={}\nNAXIS2={}\nPCOUNT={}\nGCOUNT=1\nTFIELDS={columns}\nZTABLE=T\n\
         ZTILELEN={}\nZNAXIS1={}\nZNAXIS2={}\nZPCOUNT={}\n",
        16 * columns,
        made.tiles,
        made.heap,
        made.rows,
        table.row,
        table.rows,
        heap,
    );
    for (i, (longest, codec)) in (1..).zip(made.longest.iter().zip(&made.codecs)) {
        short.push_str(&format!("TFORM{i}='1QB({longest})'\nZCTYP{i}='{codec}'\n"));
    }
    let mut short = short.into_bytes();
    // What the old table says about its columns. Of two cards with the same name, sometimes the first one counts.
    let cards = hdu.header.cards();
    // A compressed table has to say it in the usual way, and not as in `TFORM02` or `HIERARCH TFORM2`.
    let is_usual = |number: usize| {
        let name = format!("TFORM{number}");
        let has_name =
            |card: &raw::Card| card.starts_with(name.as_bytes()) && raw::name(raw::text(card)) == name.as_bytes();
        cards.iter().any(has_name)
    };
    if !(1..=columns).all(is_usual) {
        return None;
    }
    // Nobody compresses a table with such a card, because all names that begin like THEAP say where the heap is.
    if cards.iter().any(|card| card.starts_with(b"THEAP") && card[5] != b' ') {
        return None;
    }
    for (at, card) in cards.iter().enumerate() {
        let is_of_column = card[0] == b'T' && !card.starts_with(b"TFIELDS ") && !card.starts_with(b"THEAP ");
        // They can have the same name with other bytes behind it, as in `TFORM9` with a zero.
        let is_same = |other: &raw::Card| other[..8] == card[..8] || header::name(other) == header::name(card);
        if is_of_column && cards[..at].iter().any(is_same) {
            return None;
        }
        if is_of_column && !card.contains(&b'\n') {
            let is_format = card.starts_with(b"TFORM");
            short.extend(if is_format { b"Z" } else { &card[..1] });
            short.extend(card[1..].trim_ascii_end());
            short.push(b'\n');
        }
    }
    Some(short)
}

/// A table that somebody compresses, reads, and unpacks again.
pub fn packed_table(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let head = &mut Choices::new(choices.bytes(24));
    let number = 1 + head.below(2);
    let tile = head.pick(&[1, 2, 3, 10, 1000, 0, usize::MAX]);
    let file = short::expand(choices.rest());
    let disk = Temporary::new(&file);
    within(USUAL + MOST_SHARED + 300 * file.len(), || {
        let old = Fits::in_memory(file);
        let Some(before) = values_of(&old, number as i64) else {
            return;
        };
        let codecs: Vec<String> = (0..before.len())
            .map(|_| {
                head.pick(&["GZIP_2", "GZIP_1", "RICE_1", "GZIP_2", "NOCOMPRESS"])
                    .to_owned()
            })
            .collect();
        let out = Temporary::new(b"before");
        let made = pack(disk.name(), number, out.name(), 6, &codecs, tile);
        let data = fs::read(out.name()).expect("it is there");
        let Ok(made) = made else {
            assert!(data == b"before", "an error leaves something behind");
            return;
        };
        let Some(header) = header_of(&old, number as i64, &made) else {
            return;
        };
        let mut packed = short::expand(&[b"SIMPLE=T\nBITPIX=8\nNAXIS=0\n\n\0\0", &header[..], b"\n\0\0"].concat());
        packed.extend(&data[6..]);
        packed.resize(packed.len().next_multiple_of(2880), 0);
        compare(&before, &Fits::in_memory(packed.clone()), "compressed");

        let (from, to) = (Temporary::new(&packed), Temporary::new(&packed[..2880]));
        unpack(from.name(), 1, to.name(), 2880).expect("it was compressed before");
        let again = fs::read(to.name()).expect("it is there");
        compare(&before, &Fits::in_memory(again), "unpacked");
    });
}

/// The table that somebody has made has to have the same values.
fn compare(before: &[(String, Option<Values>)], made: &Fits, what: &str) {
    let after = values_of(made, 1);
    let after = after.unwrap_or_else(|| panic!("the {what} table: {:?}", made.table(1).err()));
    assert_eq!(before.len(), after.len());
    for ((name, old), (new_name, new)) in before.iter().zip(&after) {
        assert_eq!(name, new_name, "{what}");
        if let Some(old) = old {
            let new = new.as_ref().unwrap_or_else(|| panic!("{what}: {name} cannot be read"));
            assert!(same(old, new), "{what}: {name} has other values");
        }
    }
}
