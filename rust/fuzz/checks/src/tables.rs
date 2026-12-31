//! Tables: all rows, some rows, and those that pass a test have the same values, and arrays in the heap can point
//! anywhere.

use bolide_base::{Array, DType};
use torchfits::Fits;
use torchfits::tables::arrow::{self, Encoding, Wishes};
use torchfits::tables::layout::{Element, Missing};
use torchfits::tables::{Choice, Column, Literal, Op, Part, Plan, Reader, Step, Subject, Table, Terms, Test, Values};

use crate::limits::{USUAL, within};
use crate::{Choices, short};

/// Rows can share a place in the heap, or have no bytes at all. So much may come out of a small file.
pub const MOST_SHARED: usize = 256 << 20;
/// No case reads more rows.
const MOST_ROWS: usize = 5000;

/// Any table of a file.
pub fn table(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let head = &mut Choices::new(choices.bytes(24));
    let file = short::expand(choices.rest());
    // The numbers of an array have eight times as many bytes at most, and an array of Arrow is a copy.
    within(USUAL + 4 * MOST_SHARED + 300 * file.len(), || {
        let fits = Fits::in_memory(file);
        for number in 0..4 {
            if let Ok(table) = fits.table(number) {
                look_at(&fits, &table, head);
            }
        }
    });
}

pub fn look_at(fits: &Fits, table: &Table, choices: &mut Choices) {
    let reader = fits.reader(table, 1 + choices.below(3));
    let rows = table.rows.min(MOST_ROWS);
    // Some rows, in any order, also more than once.
    let first = choices.below(rows + 1);
    let last = first + choices.below(rows - first + 1);
    let list: Vec<usize> = (0..choices.below(20))
        .filter(|_| rows > 0)
        .map(|_| choices.below(rows.max(1)))
        .collect();
    let behind = [table.rows];
    assert!(reader.check(&Choice::List(&behind)).is_err());

    let mut good = Vec::new();
    for (index, column) in table.columns.iter().enumerate().take(12) {
        let all = reader.read(Choice::Span(0, rows), &[index]);
        let Ok(mut all) = all else {
            // Whoever reads less can have more luck, but nobody may see anything else than an error.
            let _ = reader.read(Choice::List(&list), &[index]).is_ok();
            continue;
        };
        let all = all.remove(0);
        check_kind(column, &all, rows);
        for choice in [Choice::Span(first, last), Choice::List(&list)] {
            let some = reader.read(choice, &[index]);
            let some = some.unwrap_or_else(|error| panic!("{}: only all rows can be read: {error}", column.name));
            for at in 0..choice.len() {
                assert!(
                    row(&some[0], at) == row(&all, choice.row(at)),
                    "{}: row {} among {} rows",
                    column.name,
                    choice.row(at),
                    choice.len()
                );
            }
        }
        find(&reader, column, index, &all, rows, choices);
        good.push((index, all));
    }
    // Several columns at once, and in parts.
    let indexes: Vec<usize> = good.iter().map(|(index, _)| *index).collect();
    if let Ok(together) = reader.read(Choice::Span(0, rows), &indexes) {
        for ((index, all), other) in good.iter().zip(&together) {
            assert!(same(all, other), "column {index} is another one among others");
        }
    }
    read_in_parts(&reader, &good, rows, choices);
    for (index, all) in good {
        let column = &table.columns[index];
        let wishes = Wishes {
            text: choices.pick(&[
                Some(Encoding::Utf8),
                Some(Encoding::Latin1),
                Some(Encoding::Ascii),
                None,
            ]),
            strips: choices.yes(),
            sees_missing: choices.yes(),
        };
        if let Ok(made) = arrow::column(column, all, rows, wishes, 1) {
            assert_eq!(made.length, rows, "{}", column.name);
        }
    }
}

fn check_kind(column: &Column, values: &Values, rows: usize) {
    match values {
        Values::Same(array) => {
            assert_eq!(
                (array.dtype(), array.shape()),
                (column.dtype(), &column.shape(rows)[..]),
                "{}",
                column.name
            );
        }
        Values::Ragged { values, offsets } => {
            let offsets: &[i64] = offsets.numbers();
            assert!(offsets.len() == rows + 1 && offsets.is_sorted() && offsets[0] == 0);
            assert_eq!(values.shape(), [offsets[rows] as usize]);
        }
    }
}

/// The bytes of the values in a row.
pub fn row(values: &Values, at: usize) -> &[u8] {
    match values {
        Values::Same(array) => {
            let size = array.bytes().len() / array.shape()[0].max(1);
            &array.bytes()[at * size..][..size]
        }
        Values::Ragged { values, offsets } => {
            let offsets: &[i64] = offsets.numbers();
            let size = values.dtype().size();
            &values.bytes()[offsets[at] as usize * size..offsets[at + 1] as usize * size]
        }
    }
}

pub fn same(one: &Values, other: &Values) -> bool {
    match (one, other) {
        (Values::Same(a), Values::Same(b)) => a.bytes() == b.bytes(),
        (Values::Ragged { values: a, offsets: i }, Values::Ragged { values: b, offsets: j }) => {
            a.bytes() == b.bytes() && i.bytes() == j.bytes()
        }
        _ => false,
    }
}

/// All columns of a table that somebody can read.
pub fn values_of(fits: &Fits, number: i64) -> Option<Vec<(String, Option<Values>)>> {
    let table = fits.table(number).ok()?;
    let reader = fits.reader(&table, 1);
    let read = |i: usize| {
        let values = reader.read(Choice::Span(0, table.rows), &[i]);
        (table.columns[i].name.clone(), values.ok().map(|mut all| all.remove(0)))
    };
    Some((0..table.columns.len()).map(read).collect())
}

/// Read columns with values of one size a few rows at a time.
fn read_in_parts(reader: &Reader<'_>, good: &[(usize, Values)], rows: usize, choices: &mut Choices) {
    let same = good.iter().filter_map(|(index, values)| match values {
        Values::Same(array) => Some((*index, array)),
        Values::Ragged { .. } => None,
    });
    let (indexes, arrays): (Vec<usize>, Vec<&Array>) = same.unzip();
    let Ok(Some(parts)) = reader.parts(Choice::Span(0, rows), &indexes) else {
        return;
    };
    let step = 1 + choices.below(rows.max(1));
    for first in (0..rows).step_by(step) {
        let some = first..rows.min(first + step);
        let mut rooms: Vec<Vec<u8>> = arrays
            .iter()
            .map(|array| vec![0; array.bytes().len() / rows * some.len()])
            .collect();
        parts
            .read(some.clone(), rooms.iter_mut().map(|room| &mut room[..]).collect())
            .expect("all rows can be read");
        for (room, array) in rooms.iter().zip(&arrays) {
            let size = array.bytes().len() / rows;
            assert!(
                room[..] == array.bytes()[some.start * size..some.end * size],
                "rows {some:?} by themselves"
            );
        }
    }
}

/// The value of a number in an array, if it is no float and no truth value.
pub fn integer(array: &Array, at: usize) -> Option<i128> {
    macro_rules! get {
        ($($dtype:ident $type:ty),*) => {
            match array.dtype() {
                $(DType::$dtype => array.numbers::<$type>()[at].into(),)*
                _ => return None,
            }
        };
    }
    Some(get!(UInt8 u8, Int8 i8, UInt16 u16, Int16 i16, UInt32 u32, Int32 i32, UInt64 u64, Int64 i64))
}

pub fn real(array: &Array, at: usize) -> Option<f64> {
    match array.dtype() {
        DType::Float32 => Some(array.numbers::<f32>()[at].into()),
        DType::Float64 => Some(array.numbers::<f64>()[at]),
        _ => None,
    }
}

/// The rows that pass a test are those whose values do.
fn find(reader: &Reader<'_>, column: &Column, index: usize, all: &Values, rows: usize, choices: &mut Choices) {
    let sees_missing = choices.yes();
    let terms = Terms {
        strips: choices.yes(),
        sees_missing,
        encoding: None,
    };
    let limit = choices.pick(&[0, 1, -1, 7, 100, 255, -128, 32768, i64::MAX, i64::MIN]);
    let op = choices.pick(&[
        Op::Less,
        Op::Equal,
        Op::Greater,
        Op::LessOrEqual,
        Op::GreaterOrEqual,
        Op::Different,
    ]);
    let literal = match column.element {
        Element::Character => Literal::Text(b"A".to_vec()),
        Element::Logical | Element::Bit => Literal::Bool(true),
        _ => Literal::Integer(limit.into()),
    };
    // One value of a cell with several, or one that it may not have.
    let element = (column.repeat != 1 && choices.yes()).then(|| choices.below(column.repeat.min(300) + 1));
    let subject = Subject {
        column: column.name.clone(),
        part: element.map_or(Part::Cell, Part::One),
    };
    let test = Test(vec![Step::Compare(subject, op, literal)]);
    // Several columns can have the same name, and the first one counts.
    let is_first = reader.table.index(&column.name) == Ok(index);
    let Ok(plan) = Plan::new(reader.table, &test, terms) else {
        return;
    };
    let Ok(found) = reader.matches(Choice::Span(0, rows), &plan) else {
        return;
    };
    assert!(found.is_sorted() && found.last().is_none_or(|&last| last < rows));
    let (count, values) = reader
        .read_matches(Choice::Span(0, rows), &plan, &[index])
        .expect("both were read before");
    assert_eq!(count, found.len());
    for (at, &row_number) in found.iter().enumerate() {
        assert!(
            row(&values[0], at) == row(all, row_number),
            "{}: a row that passes",
            column.name
        );
    }
    let Values::Same(array) = all else { return };
    if !is_first || column.element == Element::Character {
        return;
    }
    assert!(if column.repeat == 1 {
        element.is_none()
    } else {
        element < Some(column.repeat)
    });
    let holds = |ordering: std::cmp::Ordering| match op {
        Op::Less => ordering.is_lt(),
        Op::LessOrEqual => ordering.is_le(),
        Op::Equal => ordering.is_eq(),
        Op::Different => ordering.is_ne(),
        Op::GreaterOrEqual => ordering.is_ge(),
        Op::Greater => ordering.is_gt(),
    };
    let missing = column.missing().filter(|_| sees_missing);
    let expected: Vec<usize> = (0..rows)
        .filter(|&row| {
            let at = row * column.repeat + element.unwrap_or(0);
            if array.dtype() == DType::Bool {
                holds(array.bytes()[at].cmp(&1))
            } else if let Some(number) = integer(array, at) {
                missing != Some(Missing::Integer(number)) && holds(number.cmp(&limit.into()))
            } else if let Some(number) = real(array, at) {
                // Every limit here is a float, or as far away as the next one.
                number.partial_cmp(&(limit as f64)).is_some_and(holds)
            } else {
                found.contains(&row)
            }
        })
        .collect();
    assert_eq!(
        found, expected,
        "{} {op:?} {limit}, with a missing value of {missing:?}",
        column.name
    );
}
