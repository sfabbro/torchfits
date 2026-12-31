//! Tables with so many rows that torchfits looks at them where the page cache has them, and takes the values in the same
//! go as the test. Whoever has the file in memory gets them in a simpler way, and both have to be the same.

use torchfits::Fits;
use torchfits::tables::{Choice, Literal, Op, Part, Plan, Reader, Step, Subject, Terms, Test, Values};

use crate::files::Temporary;
use crate::limits::{USUAL, within};
use crate::tables::same;
use crate::{Choices, short};

/// The format of a column, with other cards that it can have, and the bytes of a cell.
const COLUMNS: [(&str, usize); 15] = [
    ("I", 2),
    ("I'\nTZERO?='32768", 2),
    ("E", 4),
    ("J", 4),
    ("D", 8),
    ("K", 8),
    ("K'\nTNULL?='3", 8),
    ("B", 1),
    ("L", 1),
    ("9X", 2),
    ("5A", 5),
    ("12A4", 12),
    ("3E", 12),
    ("300A", 300),
    ("5000B", 5000),
];
/// Smaller tables are read in the simple way only.
const LEAST: usize = 256 << 10;

/// A table whose rows consist of small numbers and letters, and the names of its columns.
fn table(choices: &mut Choices) -> (Vec<u8>, usize, usize) {
    let columns: Vec<_> = (0..1 + choices.below(6)).map(|_| choices.pick(&COLUMNS)).collect();
    let row: usize = columns.iter().map(|(_, size)| size).sum();
    let rows = LEAST / row + 1 + choices.below(1500).min(LEAST / row);
    let (seed, lasts) = (choices.number(), 1 + choices.below(100));
    let mut text = format!(
        "SIMPLE=T\nBITPIX=8\nNAXIS=0\n\n\0\0XTENSION='BINTABLE'\nBITPIX=8\nNAXIS=2\nNAXIS1={row}\nNAXIS2={rows}\nPCOUNT=0\n\
         GCOUNT=1\nTFIELDS={}\n",
        columns.len()
    );
    for (i, (format, _)) in columns.iter().enumerate() {
        let cards = format.replace("?='", &format!("{}=", i + 1));
        let quote = if cards.contains('\n') { "" } else { "'" };
        text.push_str(&format!("TTYPE{0}='C{0}'\nTFORM{0}='{cards}{quote}\n", i + 1));
    }
    let mut file = short::expand(&[text.as_bytes(), b"\n\0\0"].concat());
    for number in 0..rows {
        // The same for some rows, so that those that pass a test lie together.
        let mut state = (number / lasts) as u64 ^ seed;
        for (format, size) in &columns {
            state = (state ^ state >> 31)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .rotate_left(29);
            let first = file.len();
            file.resize(first + size, b'a' + (state % 3) as u8);
            match format.as_bytes()[0] {
                b'E' => file[first..].copy_from_slice(&((state % 9) as f32 - 4.0).to_be_bytes()),
                b'D' => file[first..].copy_from_slice(&((state % 9) as f64 - 4.0).to_be_bytes()),
                b'I'..=b'K' => {
                    file[first..].copy_from_slice(&((state % 9) as i64 - 4).to_be_bytes()[8 - size..]);
                }
                b'L' => file[first] = b"TF\0"[(state % 3) as usize],
                _ => {}
            }
        }
    }
    file.resize(file.len().next_multiple_of(2880), 0);
    (file, rows, columns.len())
}

/// Some rows of so many: all, a part, some in order, or any.
fn rows_of(choices: &mut Choices, rows: usize) -> Vec<usize> {
    let (first, step) = (choices.below(rows / 4 + 1), 1 + choices.below(60));
    match choices.below(4) {
        0 => (0..rows).collect(),
        1 => (first..rows).collect(),
        2 => (first..rows).step_by(step).collect(),
        _ => (0..rows).map(|i| (first + i * step) % rows).collect(),
    }
}

fn test(choices: &mut Choices, columns: usize) -> Test {
    let mut steps = Vec::new();
    for number in 0..1 + choices.below(3) {
        let subject = Subject {
            column: format!("C{}", 1 + choices.below(columns)),
            part: if choices.yes() {
                Part::One(choices.below(4))
            } else {
                Part::Cell
            },
        };
        let op = choices.pick(&[Op::Less, Op::Equal, Op::Greater, Op::Different]);
        let literal = match choices.below(4) {
            0 => Literal::Text(b"aaaaa".to_vec()),
            1 => Literal::Bool(true),
            _ => Literal::Integer(i128::from(choices.byte() % 12) - 5),
        };
        steps.push(Step::Compare(subject, op, literal));
        if number > 0 {
            steps.push(if choices.yes() { Step::And } else { Step::Or });
        }
    }
    Test(steps)
}

/// A table on a disk against the same one in memory, and the test against all rows one by one.
pub fn seen(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let (mut file, rows, columns) = table(choices);
    let lost = choices.pick(&[0, 0, 0, 1, 5000, 200_000]);
    file.truncate(file.len() - lost);
    within(USUAL + 40 * file.len(), || {
        let disk = Temporary::new(&file);
        let (there, here) = (
            Fits::open_path(disk.name()).expect("its first HDU is whole"),
            Fits::in_memory(file),
        );
        let (Ok(table), Ok(other)) = (there.table(1), here.table(1)) else {
            assert!(there.table(1).is_err() && here.table(1).is_err());
            return;
        };
        for _ in 0..3 {
            let some = rows_of(choices, rows);
            let is_span = some.windows(2).all(|two| two[0] + 1 == two[1]);
            let choice = if is_span {
                Choice::Span(some[0], some[0] + some.len())
            } else {
                Choice::List(&some)
            };
            let indexes: Vec<usize> = (0..1 + choices.below(3)).map(|_| choices.below(columns)).collect();
            let terms = Terms {
                strips: choices.yes(),
                sees_missing: choices.yes(),
                encoding: None,
            };
            let test = test(choices, columns);
            let far = there.reader(&table, 1 + choices.below(3));
            let near = here.reader(&other, 1);
            let (one, two) = (far.read(choice, &indexes).ok(), near.read(choice, &indexes).ok());
            assert!(are_same(&one, &two), "columns {indexes:?} of {} rows", some.len());
            let Ok(plan) = Plan::new(&table, &test, terms) else {
                assert!(Plan::new(&other, &test, terms).is_err());
                continue;
            };
            let same_plan = Plan::new(&other, &test, terms).expect("the tables are the same");
            find([&far, &near], [&plan, &same_plan], choice, &indexes);
        }
    });
}

fn are_same(one: &Option<Vec<Values>>, two: &Option<Vec<Values>>) -> bool {
    match (one, two) {
        (Some(one), Some(two)) => one.len() == two.len() && one.iter().zip(two).all(|(one, two)| same(one, two)),
        (None, None) => true,
        _ => false,
    }
}

/// Which rows pass, and their values: from both, taken in the same go, and one after the other.
fn find([far, near]: [&Reader<'_>; 2], [plan, same_plan]: [&Plan; 2], choice: Choice<'_>, indexes: &[usize]) {
    let found = far.matches(choice, plan).ok();
    assert_eq!(found, near.matches(choice, same_plan).ok(), "rows that pass");
    let taken = far.read_matches(choice, plan, indexes).ok();
    let Some(found) = found else {
        assert!(taken.is_none(), "nobody knows which rows pass");
        return;
    };
    let expected = near.read(Choice::List(&found), indexes).ok();
    assert_eq!(
        taken.as_ref().map(|(count, _)| *count),
        expected.as_ref().map(|_| found.len())
    );
    assert!(
        are_same(&taken.map(|(_, values)| values), &expected),
        "the values of rows that pass"
    );
}
