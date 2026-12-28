//! Changes of files. What was there before says what has to be there afterwards, also in a file that is damaged: either
//! the change was made, or no byte is another one.

use std::collections::BTreeMap;
use std::fs;

use bolide_base::DType;
use bolide_base::numbers::Plain;
use torchfits::cards::Value;
use torchfits::checksums::{self, Answer};
use torchfits::tables::layout::{Element, Meaning};
use torchfits::tables::{Choice, Column};
use torchfits::writing::cards::{self, Put};
use torchfits::writing::columns::{Lists, Payload, Row};
use torchfits::writing::packed::unpack;
use torchfits::writing::rows::{self, Batch, Stored, Way};
use torchfits::writing::sums::What;
use torchfits::writing::texts::Texts;
use torchfits::writing::{At, Edit, boxes};
use torchfits::{Fits, Which, images};

use crate::files::Temporary;
use crate::limits::within;
use crate::tables::{MOST_SHARED, row};
use crate::{Choices, limits, short};

/// Larger tables are not compared.
const MOST_ROWS: usize = 400;

/// The columns that a table can have, as cards without the number of the column.
const COLUMNS: [&str; 12] = [
    "TFORM='I'",
    "TFORM='I'\nTZERO=32768",
    "TFORM='3E'",
    "TFORM='5A'",
    "TFORM='PJ(3)'",
    "TFORM='QD'",
    "TFORM='L'",
    "TFORM='9X'",
    "TFORM='PI'\nTZERO=32768",
    "TFORM='4B'\nTDIM='(2,2)'",
    "TFORM='K'\nTNULL=-1",
    "TFORM='PB'",
];

/// A sound file: a table without rows, and an image of 5 rows with 7 numbers behind it.
fn sound(choices: &mut Choices) -> Vec<u8> {
    let count = 1 + choices.below(6);
    let columns: Vec<&str> = (0..count).map(|_| choices.pick(&COLUMNS)).collect();
    // It has no rows, so nobody minds what the length of one is, but it has to be right.
    let size = |cards: &str| match cards.split('\'').nth(1).unwrap_or_default() {
        "I" => 2,
        "3E" => 12,
        "5A" => 5,
        "QD" => 16,
        "L" => 1,
        "9X" => 2,
        "4B" => 4,
        _ => 8,
    };
    let row: usize = columns.iter().map(|column| size(column)).sum();
    let mut text = format!(
        "SIMPLE=T\nBITPIX=8\nNAXIS=0\n\n\0\0XTENSION='BINTABLE'\nBITPIX=8\nNAXIS=2\nNAXIS1={row}\nNAXIS2=0\nPCOUNT=0\n\
         GCOUNT=1\nTFIELDS={count}\n"
    );
    for (i, column) in (1..).zip(&columns) {
        text.push_str(&format!("TTYPE{i}='C{i}'\n"));
        for card in column.lines() {
            text.push_str(&card.replacen('=', &format!("{i}="), 1));
            text.push('\n');
        }
    }
    text.push_str("\n\0\0XTENSION='IMAGE'\nBITPIX=16\nNAXIS=2\nNAXIS1=7\nNAXIS2=5\nPCOUNT=0\nGCOUNT=1\n\n\x46\0");
    let pixels = (0..35i16).flat_map(i16::to_be_bytes);
    short::expand(&[text.as_bytes(), &pixels.collect::<Vec<u8>>()].concat())
}

/// New values of a column: the bytes of each row, as a reader finds them.
struct New {
    name: String,
    dtype: DType,
    shape: Vec<usize>,
    is_text: bool,
    is_ragged: bool,
    rows: Vec<Vec<u8>>,
    joined: Vec<u8>,
}

impl New {
    /// Values for a column that a reader can give back, or None if they mean something else in the file.
    fn values(column: &Column, count: usize, choices: &mut Choices) -> Option<New> {
        let is_text = column.element == Element::Character && !column.is_ragged();
        if matches!(column.meaning, Meaning::Scaled { .. }) || column.repeat == 0 || column.repeat > 5000 {
            return None;
        }
        let dtype = column.dtype();
        let mut state = u64::from(choices.byte()) + 1;
        let mut next = || {
            state = state.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29) ^ 0x55;
            (state >> 16) as u8
        };
        let mut row = |_| {
            let each = if column.is_ragged() {
                usize::from(next() % 5)
            } else {
                column.repeat
            };
            let mut bytes = Vec::new();
            for _ in 0..each {
                let first = bytes.len();
                bytes.extend((0..dtype.size()).map(|_| next()));
                match dtype {
                    DType::Bool => bytes[first] &= 1,
                    _ if column.element == Element::Character => bytes[first] = b'a' + bytes[first] % 26,
                    // No NaN, whose bits can become others.
                    DType::Float32 | DType::Complex64 => bytes[first..].chunks_mut(4).for_each(|four| four[3] &= 0xbf),
                    DType::Float64 | DType::Complex128 => {
                        bytes[first..].chunks_mut(8).for_each(|eight| eight[7] &= 0xbf);
                    }
                    _ => {}
                }
            }
            bytes
        };
        let rows: Vec<Vec<u8>> = (0..count).map(&mut row).collect();
        Some(New {
            name: column.name.clone(),
            dtype,
            shape: column.shape(count),
            is_text,
            is_ragged: column.is_ragged(),
            joined: rows.concat(),
            rows,
        })
    }

    fn plain(&self) -> Plain<'_> {
        Plain {
            bytes: &self.joined,
            dtype: self.dtype,
            shape: &self.shape,
        }
    }

    fn payload<'a>(&'a self, plain: &'a Plain<'a>) -> Payload<'a> {
        if self.is_text {
            Payload::Texts(Texts::Fixed {
                bytes: (&self.joined).into(),
                size: self.shape[1],
            })
        } else if self.is_ragged {
            let row = |bytes: &'a Vec<u8>| Row {
                dtype: self.dtype,
                bytes: bytes.into(),
            };
            Payload::Arrays(Lists::Each(self.rows.iter().map(row).collect()))
        } else {
            Payload::Numbers(plain)
        }
    }
}

/// The values of a column, row by row, or None for one that nobody can know.
type Rows = Vec<Option<Vec<u8>>>;

/// What a file has.
struct State {
    /// The cards of each HDU that have a name, and its data.
    hdus: Vec<(Vec<u8>, Vec<u8>)>,
    columns: Vec<Column>,
    /// The number of rows, if the table is one that can be compared.
    rows: Option<usize>,
    /// The columns that somebody can read.
    values: BTreeMap<String, Rows>,
}

impl State {
    fn read(bytes: &[u8], hdu: usize) -> State {
        let fits = Fits::in_memory(bytes.to_vec());
        let part = |range: std::ops::Range<u64>| {
            let end = (range.end as usize).min(bytes.len());
            bytes[(range.start as usize).min(end)..end].to_vec()
        };
        let mut hdus = Vec::new();
        while let Ok(Some(hdu)) = fits.hdu_if_there(hdus.len() as i64) {
            // When a file is written, END moves up to the last card that is not blank. One without a name can go away.
            let cards = part(hdu.start..hdu.data.start);
            let cards = cards
                .chunks(80)
                .filter(|card| !matches!(card[0], 0 | b' ') && !card.starts_with(b"END"));
            hdus.push((cards.collect::<Vec<_>>().concat(), part(hdu.data.clone())));
            if hdus.len() > 20 {
                break;
            }
        }
        let table = fits.table(hdu as i64).ok();
        let table = table.filter(|table| table.rows <= MOST_ROWS && table.packed.is_none());
        let (mut values, mut columns) = (BTreeMap::new(), Vec::new());
        if let Some(table) = &table {
            columns = table.columns.clone();
            for (i, column) in columns.iter().enumerate().take(12) {
                if let Ok(all) = fits.reader(table, 1).read(Choice::Span(0, table.rows), &[i])
                    && table.index(&column.name) == Ok(i)
                {
                    let rows = (0..table.rows).map(|at| Some(row(&all[0], at).to_vec()));
                    values.insert(column.name.clone(), rows.collect());
                }
            }
        }
        State {
            hdus,
            columns,
            rows: table.map(|table| table.rows),
            values,
        }
    }
}

/// Some changes, one after the other, of a sound file or of one that is damaged.
pub fn changes(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let is_sound = !choices.yes();
    let hdu = if is_sound { 1 } else { choices.below(3) };
    let count = 1 + choices.below(8);
    let mut head = Choices::new(choices.bytes(if is_sound { usize::MAX } else { 8 * count }));
    let file = if is_sound {
        sound(&mut head)
    } else {
        short::expand(choices.rest())
    };
    let disk = Temporary::new(&file);
    within(limits::USUAL + MOST_SHARED + 100 * file.len(), || {
        let mut before = file;
        for number in 0..count {
            let state = State::read(&before, hdu);
            let after = change(&disk, &before, state, hdu, &mut head, is_sound);
            before = after.unwrap_or_else(|why| panic!("change {number}: {why}"));
        }
    });
}

/// What one change has made of a file.
fn change(
    disk: &Temporary,
    before: &[u8],
    state: State,
    hdu: usize,
    choices: &mut Choices,
    is_sound: bool,
) -> Result<Vec<u8>, String> {
    let kind = choices.below(13);
    let at = At {
        is_atomic: choices.below(4) == 3,
        ..At::new(disk.name(), hdu)
    };
    let there = state.rows.unwrap_or(0);
    let (first, count) = (choices.below(there + 1), choices.below(7));
    let way = Way {
        threads: 1,
        most_heap: 1 << 31,
        may_widen: true,
    };
    let mut expected = state.values;
    let mut is_box = false;
    let mut news = Vec::new();
    if matches!(kind, 0..=2 | 10..) {
        // A change of values does not have to be about all columns.
        let new = |column| {
            if kind == 2 && choices.yes() {
                None
            } else {
                New::values(column, count, choices)
            }
        };
        news = state.columns.iter().filter_map(new).collect();
    }
    let plains: Vec<Plain> = news.iter().map(New::plain).collect();
    let batch = || Batch {
        columns: news
            .iter()
            .zip(&plains)
            .map(|(new, plain)| (new.name.clone(), new.payload(plain)))
            .collect(),
        rows: count,
        stored: Stored::Those(Vec::new()),
    };
    let mut put = |first: usize, old: usize| {
        for (name, rows) in &mut expected {
            let new = news.iter().find(|new| new.name == *name);
            let end = (first + old).min(rows.len());
            // What a new row has in a column without values is a matter of the format.
            let new: Rows = match new {
                Some(new) => new.rows.iter().cloned().map(Some).collect(),
                None if old == count => continue,
                None => vec![None; count],
            };
            rows.splice(first..end, new).for_each(drop);
        }
    };
    let done = match kind {
        0 => rows::append(at, batch(), way).map(|_| put(there, 0)),
        1 => rows::insert(at, first, batch(), way).map(|_| put(first, 0)),
        2 => rows::update(at, first, batch(), way).map(|_| put(first, count)),
        3 | 4 => rows::delete(at, first, count).map(|()| {
            let end = first + count;
            expected
                .values_mut()
                .for_each(|rows| drop(rows.drain(first..end.min(rows.len()))));
        }),
        5 => {
            let old = state
                .columns
                .get(choices.below(state.columns.len()))
                .map_or("C1", |column| &column.name);
            let new = choices.pick(&["NEW", "C2", "other", "A LONG NAME", "C1"]);
            rows::rename(at, &BTreeMap::from([(old.to_owned(), new.to_owned())])).map(|()| {
                if let Some(rows) = expected.remove(old) {
                    expected.insert(new.into(), rows);
                }
            })
        }
        6 => {
            let old = state
                .columns
                .get(choices.below(state.columns.len()))
                .map_or("C1", |column| &column.name);
            rows::drop(at, &[old.to_owned()]).map(|()| {
                let mut others = std::mem::take(&mut expected);
                others.remove(old);
                expected = without_column(others, &state.columns, old);
            })
        }
        7 => put_card(at, choices),
        10 => {
            let stream = rows::Stream::open(At::new(disk.name(), hdu)).and_then(|mut stream| {
                stream.append(batch(), way)?;
                stream.append(batch(), way)?;
                stream.finish()
            });
            stream.map(|()| {
                put(there, 0);
                put(there, 0);
            })
        }
        // The descriptors of 8 bytes have to become longer.
        11 => rows::append(
            at,
            batch(),
            Way {
                threads: 2,
                most_heap: 20,
                ..way
            },
        )
        .map(|_| put(there, 0)),
        12 => {
            let done = rows::append_plain(
                at,
                Batch {
                    stored: Stored::All,
                    ..batch()
                },
                1,
            );
            done.map(|is_done| {
                if is_done {
                    put(there, 0)
                }
            })
        }
        8 => {
            let edit = Edit::open(at, "a test");
            edit.and_then(|edit| edit.change("a test", |file| file.renew_sums(What::Anything)))
        }
        _ => {
            is_box = is_sound;
            put_box(disk, if is_sound { 2 } else { hdu }, choices)
        }
    };
    let after = fs::read(disk.name()).expect("the file is still there");
    if let Err(why) = done {
        if after != before {
            return Err(format!("{why} ({kind}), and something is left"));
        }
        // What is refused in a sound file has a reason: no such rows, a name that is taken, or the last column.
        let may_refuse = matches!(kind, 1..=6) || news.is_empty();
        return if is_sound && !may_refuse {
            Err(format!("{why} ({kind})"))
        } else {
            Ok(after)
        };
    }
    if after.len() > before.len() + 200 * 2880 {
        return Err(format!("{kind} makes {} bytes of {}", after.len(), before.len()));
    }
    let new = State::read(&after, hdu);
    // Nothing else has changed.
    let others = |state: &[(Vec<u8>, Vec<u8>)]| {
        let others = state
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != if is_box { 2 } else { hdu });
        others.map(|(_, hdu)| hdu.clone()).collect::<Vec<_>>()
    };
    if others(&state.hdus) != others(&new.hdus) {
        return Err(format!("{kind} changes another HDU"));
    }
    for (name, rows) in expected {
        let Some(found) = new.values.get(&name) else {
            return Err(format!("{kind}: nobody can read {name} any more"));
        };
        let same = |(old, new): (&Option<Vec<u8>>, &Option<Vec<u8>>)| old.is_none() || old == new;
        if found.len() != rows.len() || !rows.iter().zip(found).all(same) {
            return Err(format!(
                "{kind} at {first}, {count} rows: {name} is {found:?}, not {rows:?}"
            ));
        }
    }
    let fits = Fits::in_memory(after.clone());
    if kind == 8
        || is_sound
            && fits
                .hdu(hdu as i64, "")
                .is_ok_and(|hdu| hdu.header.find(b"DATASUM", 0).is_some())
    {
        let sums = checksums::verify(&fits, hdu as i64, 1, |_, _| {});
        if !matches!(sums, Ok((Answer::Right, Answer::Right))) {
            return Err(format!("{kind}: the sums are {sums:?}"));
        }
    }
    Ok(after)
}

/// The values of the other columns after one is gone. A column without a name is called COL3 when it is the third one.
/// So it has another name now, which can also be that of another column.
fn without_column(values: BTreeMap<String, Rows>, columns: &[Column], gone: &str) -> BTreeMap<String, Rows> {
    let number = columns.iter().position(|column| column.name == gone);
    let new = |(name, rows): (String, Rows)| {
        let place = columns.iter().position(|column| column.name == name)?;
        let is_behind = number.is_some_and(|number| number < place);
        let is_nameless = is_behind && name == format!("COL{}", place + 1);
        Some((if is_nameless { format!("COL{place}") } else { name }, rows))
    };
    let mut there: Vec<(String, Rows)> = values.into_iter().filter_map(new).collect();
    let names: Vec<String> = there.iter().map(|(name, _)| name.clone()).collect();
    there.retain(|(name, _)| names.iter().filter(|other| other.eq_ignore_ascii_case(name)).count() == 1);
    there.into_iter().collect()
}

/// Give a keyword some value, and find it again.
fn put_card(at: At<'_>, choices: &mut Choices) -> bolide_base::Result<()> {
    let key = choices.pick(&["NEW", "SOME-KEY", "NAME WITH BLANKS", "TOOLONGFORACARD"]);
    let value = match choices.below(4) {
        0 => Value::Integer(choices.number() as i64),
        1 => Value::Real(f64::from_bits(choices.number() & !(1 << 62))),
        2 => Value::Logical(choices.yes()),
        _ => {
            let (count, step) = (choices.below(200), choices.byte());
            let letter = |i: usize| char::from(b' ' + (i * usize::from(step) % 95) as u8);
            Value::Text((0..count).map(letter).collect::<String>().trim_end().to_owned().into())
        }
    };
    let new = |file: &mut _| cards::put(file, key, &value, "a comment", Put::Set);
    Edit::open(at, "a test")?.change("a test", |file| {
        file.keep_sums(What::Header)?;
        file.change_header(new)
    })?;
    let fits = Fits::open_path(at.path)?;
    let hdu = fits.hdu(at.hdu as i64, "")?;
    let text = torchfits::cards::whole_text(hdu.header.cards());
    let found = torchfits::cards::read(&text)
        .map(|card| card.entry())
        .find(|entry| entry.key == key);
    assert_eq!(found.map(|entry| entry.value), Some(value), "{key}");
    Ok(())
}

/// Write a box of numbers into an image, and find it among the others.
fn put_box(disk: &Temporary, hdu: usize, choices: &mut Choices) -> bolide_base::Result<()> {
    let pixels = |disk: &Temporary| {
        let image = Fits::open_path(disk.name())?.image(hdu as i64)?;
        let array = images::read_whole(&image, true, 1)?;
        Ok::<_, bolide_base::Error>((array.dtype(), array.shape().to_vec(), array.bytes().to_vec()))
    };
    let before = pixels(disk);
    let (y, x) = (choices.below(5), choices.below(7));
    let shape = [1 + choices.below(5 - y), 1 + choices.below(7 - x)];
    let new: Vec<i16> = (0..shape[0] * shape[1]).map(|i| 100 + i as i16).collect();
    let bytes: Vec<u8> = new.iter().flat_map(|number| number.to_ne_bytes()).collect();
    let box_ = Plain {
        bytes: &bytes,
        dtype: DType::Int16,
        shape: &shape,
    };
    boxes::write(disk.name(), &Which::Number(hdu as i64), &[y as i64, x as i64], &box_, 1)?;
    let (Ok((DType::Int16, of, before)), Ok((_, _, after))) = (before, pixels(disk)) else {
        return Ok(());
    };
    let mut expected = before;
    for (i, number) in new.iter().enumerate() {
        let at = (y + i / shape[1]) * of[1] + x + i % shape[1];
        expected[2 * at..2 * at + 2].copy_from_slice(&number.to_ne_bytes());
    }
    // With a scale, other numbers mean the new ones.
    assert!(expected == after || of != [5, 7], "a box at ({y}, {x})");
    Ok(())
}

/// Arrays of variable length whose descriptors point anywhere: into each other, behind the end, or at numbers that no
/// file has. Whoever reads them gets the bytes that are there or an error, and a change of the table keeps them.
pub fn heap(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let (is_long, count) = (choices.yes(), 1 + choices.below(12));
    let (letter, size) = choices.pick(&[
        ('J', 4),
        ('B', 1),
        ('I', 2),
        ('D', 8),
        ('A', 1),
        ('M', 16),
        ('L', 1),
        ('X', 0),
    ]);
    let (heap, gap) = (choices.below(700), choices.pick(&[0, 0, 0, 1, 100]));
    let changes = choices.below(4);
    let head = &mut Choices::new(choices.bytes(8 * changes));
    // Numbers at which something ends.
    let odd = [
        0,
        1,
        1 << 31,
        (1 << 31) - 1,
        u32::MAX.into(),
        1 << 32,
        i64::MAX as u64,
        u64::MAX,
        1 << 63,
        1 << 60,
    ];
    let mut arrays = Vec::new();
    for _ in 0..count {
        let how = choices.byte();
        let mut length = choices.below(48) as u64;
        let mut offset = choices.below(heap + 20) as u64;
        if how & 31 == 1 {
            length = choices.pick(&odd).wrapping_sub(length);
        }
        if how & 31 == 2 || how & 127 == 1 {
            offset = choices.pick(&odd).wrapping_sub(offset);
        }
        arrays.push(if is_long {
            (length, offset)
        } else {
            (length & 0xffff_ffff, offset & 0xffff_ffff)
        });
    }
    let descriptor = |&(length, offset): &(u64, u64)| match is_long {
        true => [length.to_be_bytes(), offset.to_be_bytes()].concat(),
        false => [(length as u32).to_be_bytes(), (offset as u32).to_be_bytes()].concat(),
    };
    let table: Vec<u8> = arrays.iter().flat_map(descriptor).collect();
    // Truth values are letters, and other bytes are never the same as their neighbours.
    let content: Vec<u8> = (0..heap)
        .map(|i| {
            if letter == 'L' {
                b"TF"[i % 3 % 2]
            } else {
                (i * 7 + 1) as u8
            }
        })
        .collect();
    let (p, row) = if is_long { ('Q', 16) } else { ('P', 8) };
    let start = format!(
        "SIMPLE=T\nBITPIX=8\nNAXIS=0\n\n\0\0XTENSION='BINTABLE'\nBITPIX=8\nNAXIS=2\nNAXIS1={row}\nNAXIS2={count}\n\
         PCOUNT={}\nGCOUNT=1\nTFIELDS=1\nTTYPE1='C1'\nTFORM1='1{p}{letter}(9)'\nTHEAP={}\n\n",
        gap + heap,
        table.len() + gap
    );
    let data = [&table[..], &vec![0x33; gap], &content].concat();
    let file = short::expand(&[start.as_bytes(), &(data.len() as u16).to_le_bytes(), &data].concat());
    let bytes_of = |length: u64| {
        if letter == 'X' {
            length.div_ceil(8)
        } else {
            length.saturating_mul(size)
        }
    };
    let all_fit = |size: usize| {
        let is_there = |&(length, offset): &(u64, u64)| offset.saturating_add(bytes_of(length)) <= size as u64;
        arrays.iter().all(|array| array.0 == 0 || is_there(array))
    };
    let disk = Temporary::new(&file);
    within(limits::USUAL + 300 * file.len(), || {
        let state = State::read(&file, 1);
        let found = state.values.get("C1");
        assert_eq!(state.rows, Some(count), "nothing is wrong with the table itself");
        // PCOUNT need not count the gap, so nobody can tell whether the heap is longer by as many bytes.
        let is_right = if found.is_some() {
            all_fit(heap + gap)
        } else {
            !all_fit(heap)
        };
        assert!(is_right, "{arrays:?} in a heap of {heap} bytes behind a gap of {gap}");
        if let Some(rows) = found.filter(|_| all_fit(heap) && !matches!(letter, 'L' | 'X')) {
            for (&(length, offset), row) in arrays.iter().zip(rows) {
                let there = if length == 0 {
                    &[]
                } else {
                    &content[offset as usize..][..bytes_of(length) as usize]
                };
                let numbers = there
                    .chunks(size as usize)
                    .map(|number| number.iter().rev().copied().collect::<Vec<u8>>());
                // Both parts of a complex number turn around.
                let expected: Vec<u8> = if letter == 'M' {
                    there.chunks(8).flat_map(|half| half.iter().rev().copied()).collect()
                } else {
                    numbers.flatten().collect()
                };
                assert_eq!(row.as_ref(), Some(&expected), "{length} at {offset}");
            }
        }
        let mut before = file;
        for number in 0..changes {
            let state = State::read(&before, 1);
            let after = change(&disk, &before, state, 1, head, false);
            before = after.unwrap_or_else(|why| panic!("change {number}: {why}"));
        }
    });
}

/// A compressed table that somebody unpacks into another file. That one has the same values, or there is an error.
pub fn unpacked(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let hdu = 1 + choices.below(2);
    let file = short::expand(choices.rest());
    let disk = Temporary::new(&file);
    within(limits::USUAL + MOST_SHARED + 100 * file.len(), || {
        let start = short::expand(b"SIMPLE=T\nBITPIX=8\nNAXIS=0\n\n");
        let out = format!("{}.out", disk.name());
        fs::write(&out, &start).expect("there is room for a small file");
        let done = unpack(disk.name(), hdu, &out, start.len() as u64);
        let made = fs::read(&out).expect("it is there");
        fs::remove_file(&out).expect("it is there");
        if done.is_err() {
            assert!(made == start, "an error leaves something behind");
            return;
        }
        assert_eq!(done, Ok(made.len() as u64));
        // Whoever reads the compressed one takes all of it, or each column alone.
        let packed = Fits::in_memory(file);
        let (packed_table, new) = (
            packed.table(hdu as i64).expect("it was read before"),
            State::read(&made, 1),
        );
        for (i, column) in packed_table.columns.iter().enumerate().take(12) {
            let rows = packed_table.rows;
            let all = packed.reader(&packed_table, 1).read(Choice::Span(0, rows), &[i]);
            if let (Ok(all), Some(found)) = (all, new.values.get(&column.name))
                && packed_table.index(&column.name) == Ok(i)
            {
                assert_eq!(found.len(), rows);
                let same = found
                    .iter()
                    .enumerate()
                    .all(|(at, found)| found.as_deref() == Some(row(&all[0], at)));
                assert!(same, "{} has other values", column.name);
            }
        }
    });
}
