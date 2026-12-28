//! Tests of rows with several steps. The rows that pass follow from those that pass each step alone.

use std::collections::BTreeSet;

use torchfits::Fits;
use torchfits::tables::arrow::Encoding;
use torchfits::tables::filter::{InMemory, matches};
use torchfits::tables::{Choice, Literal, Op, Plan, Reader, Step, Terms, Test, Values};

use crate::limits::{USUAL, within};
use crate::{Choices, short};

const NAMES: [&str; 6] = ["SHORT", "UNSIGNED", "REAL", "TEXT", "YES", "nothing"];
const ROW: usize = 2 + 2 + 4 + 4 + 1;

/// A table with a few types, whose rows take their values from few numbers, so that many are equal.
fn table(choices: &mut Choices, rows: usize) -> Vec<u8> {
    let mut data = Vec::new();
    for _ in 0..rows {
        let (a, b, text) = (choices.byte(), choices.byte(), choices.byte());
        let short = [-1, 0, 1, i16::MAX, i16::MIN, 7, 100, -100][usize::from(a % 8)];
        let unsigned = [0, 1, i16::MIN, i16::MAX, 5, -5, 9, -1][usize::from(a / 8 % 8)];
        let real = [f32::NAN, 0.0, -0.0, 1.5, -7.0, f32::INFINITY, 1e-40, 100.0][usize::from(b % 8)];
        data.extend(short.to_be_bytes());
        data.extend(i16::to_be_bytes(unsigned));
        data.extend(real.to_be_bytes());
        data.extend(
            [
                b"A   ",
                b"AB  ",
                b"A\0B ",
                b"    ",
                b"\0\0\0\0",
                b"ab\xe9z",
                b"zzzz",
                b" A  ",
            ][usize::from(text % 8)],
        );
        data.push(b"TF\0T"[usize::from(b / 8 % 4)]);
    }
    let start = format!(
        "SIMPLE=T\nBITPIX=8\nNAXIS=0\n\n\0\0XTENSION='BINTABLE'\nBITPIX=8\nNAXIS=2\nNAXIS1={ROW}\nNAXIS2={rows}\n\
         PCOUNT=0\nGCOUNT=1\nTFIELDS=5\nTTYPE1='SHORT'\nTFORM1='I'\nTNULL1=-1\nTTYPE2='UNSIGNED'\nTFORM2='I'\n\
         TZERO2=32768\nTNULL2=5\nTTYPE3='REAL'\nTFORM3='E'\nTTYPE4='TEXT'\nTFORM4='4A'\nTTYPE5='YES'\nTFORM5='L'\n\n"
    );
    short::expand(&[start.as_bytes(), &(data.len() as u16).to_le_bytes(), &data].concat())
}

fn literal(choices: &mut Choices, name: &str) -> Literal {
    let integers = [
        0,
        -1,
        1,
        7,
        100,
        32767,
        32768,
        32773,
        65535,
        -32768,
        1 << 40,
        i128::MAX,
        i128::MIN,
    ];
    let reals = [0.0, -0.0, 1.5, 0.5, f64::NAN, f64::INFINITY, -1e300, 1e-40, 32768.5];
    match (name, choices.below(12)) {
        (_, 11) => Literal::Null,
        // Something of another type, which can be an error.
        (_, 10) => choices.pick(&[0, 1]).then_literal(),
        ("TEXT", how) => {
            Literal::Text([&b"A"[..], b"AB", b"A  ", b"", b"\xc3\xa9", b"abc", b"zzzz", b"A\0B"][how % 8].into())
        }
        ("YES", how) => Literal::Bool(how % 2 == 0),
        (_, 0..=2) => Literal::Real(choices.pick(&reals)),
        _ => Literal::Integer(choices.pick(&integers)),
    }
}

/// A literal that hardly any column can be compared with.
trait Odd {
    fn then_literal(self) -> Literal;
}

impl Odd for i32 {
    fn then_literal(self) -> Literal {
        if self == 0 {
            Literal::Text(b"1".into())
        } else {
            Literal::Bool(true)
        }
    }
}

type Found = Option<BTreeSet<usize>>;

pub fn conditions(bytes: &[u8]) {
    let choices = &mut Choices::new(bytes);
    let (rows, count) = (choices.below(70), 1 + choices.below(10));
    let encoding = choices.pick(&[
        None,
        None,
        Some(Encoding::Latin1),
        Some(Encoding::Ascii),
        Some(Encoding::Utf8),
    ]);
    let terms = Terms {
        strips: choices.yes(),
        sees_missing: choices.yes(),
        encoding,
    };
    let mut steps = Vec::new();
    for _ in 0..count {
        let (how, name) = (choices.below(10), choices.pick(&NAMES[..]));
        let op = [
            Op::Equal,
            Op::Different,
            Op::Less,
            Op::LessOrEqual,
            Op::Greater,
            Op::GreaterOrEqual,
        ];
        let value = |choices: &mut Choices| literal(choices, name);
        steps.push(match how {
            0 => Step::And,
            1 => Step::Or,
            2 => Step::Not,
            3 => Step::OneOf(
                name.into(),
                (0..choices.below(20)).map(|_| value(choices)).collect(),
                choices.yes(),
            ),
            4 => Step::Between(name.into(), value(choices), value(choices), choices.yes()),
            5 => Step::IsMissing(name.into(), choices.yes()),
            _ => Step::Compare(name.into(), choices.pick(&op), value(choices)),
        });
    }
    let file = table(choices, rows);
    within(USUAL, || {
        let fits = Fits::in_memory(file);
        let table = fits.table(1).expect("nothing is wrong with it");
        let reader = fits.reader(&table, 1);
        let ask = |steps: Vec<Step>| -> Found {
            let plan = Plan::new(&table, &Test(steps), terms).ok()?;
            let rows = reader.matches(Choice::Span(0, rows), &plan).ok()?;
            Some(rows.into_iter().collect())
        };
        let all = ask(steps.clone());
        let expected = follow(&steps, rows, &ask);
        // What no step alone can compare is an error as a whole. A test that does not end with one answer is one as
        // well.
        assert_eq!(all, expected, "{steps:?} {terms:?}");
        if let Some(all) = all {
            in_memory(&reader, rows, &Test(steps), terms, &all);
        }
    });
}

/// What a step finds for a row. The one in the middle is the answer when the value is missing that it compares.
const NO: u8 = 0;
const UNKNOWN: u8 = 1;
const YES: u8 = 2;

/// A part of a test.
struct Part {
    answers: Vec<u8>,
    /// The rows in which a value of a column is missing that this part names.
    missing: BTreeSet<usize>,
    /// Whether it compares values, and does not only ask whether they are missing.
    compares: bool,
}

/// The rows that pass, from what each step finds by itself.
fn follow(steps: &[Step], rows: usize, ask: &dyn Fn(Vec<Step>) -> Found) -> Found {
    let mut parts: Vec<Part> = Vec::new();
    for step in steps {
        let part = match step {
            Step::And | Step::Or => {
                let (first, second) = (parts.pop()?, parts.pop()?);
                let join = |(a, b): (u8, u8)| if matches!(step, Step::And) { a.min(b) } else { a.max(b) };
                Part {
                    answers: first.answers.into_iter().zip(second.answers).map(join).collect(),
                    missing: &first.missing | &second.missing,
                    compares: first.compares || second.compares,
                }
            }
            Step::Not => {
                let part = parts.pop()?;
                let is_missing = |row: &usize| part.compares && part.missing.contains(row);
                let not = |(row, &answer): (usize, &u8)| if is_missing(&row) || answer == YES { NO } else { YES };
                Part {
                    answers: part.answers.iter().enumerate().map(not).collect(),
                    ..part
                }
            }
            Step::IsMissing(name, _) | Step::Compare(name, ..) | Step::OneOf(name, ..) | Step::Between(name, ..) => {
                let compares = !matches!(step, Step::IsMissing(..));
                let (yes, missing) = (
                    ask(vec![step.clone()])?,
                    ask(vec![Step::IsMissing(name.clone(), false)])?,
                );
                assert!(!compares || yes.is_disjoint(&missing), "{step:?}");
                let answer = |row| match yes.contains(&row) {
                    true => YES,
                    false if compares && missing.contains(&row) => UNKNOWN,
                    false => NO,
                };
                Part {
                    answers: (0..rows).map(answer).collect(),
                    missing,
                    compares,
                }
            }
        };
        parts.push(part);
    }
    // Every other one is a comparison made of two or more.
    for step in steps {
        let passes = |steps| ask(steps);
        let of = |name: &String, op, value: &Literal| Step::Compare(name.clone(), op, value.clone());
        let same = match step {
            Step::Between(name, low, high, false) => {
                vec![
                    of(name, Op::GreaterOrEqual, low),
                    of(name, Op::LessOrEqual, high),
                    Step::And,
                ]
            }
            Step::Between(name, low, high, true) => {
                vec![of(name, Op::Less, low), of(name, Op::Greater, high), Step::Or]
            }
            Step::OneOf(name, values, false) if !values.is_empty() => {
                let steps = values.iter().map(|value| of(name, Op::Equal, value));
                steps.chain(vec![Step::Or; values.len() - 1]).collect()
            }
            _ => continue,
        };
        // Nothing compares with these, so a number is not between them, but also on no side of them.
        let text = format!("{step:?}");
        if !text.contains("Null")
            && !text.contains("NaN")
            && let (Some(one), Some(other)) = (passes(vec![step.clone()]), passes(same))
        {
            assert_eq!(one, other, "{step:?}");
        }
    }
    let last = parts.pop().filter(|_| parts.is_empty())?;
    Some((0..rows).filter(|&row| last.answers[row] == YES).collect())
}

/// Arrays in memory have the same rows as a table with their values.
fn in_memory(reader: &Reader<'_>, rows: usize, test: &Test, terms: Terms, expected: &BTreeSet<usize>) {
    let columns = &reader.table.columns;
    let read = |i: usize| match reader.read(Choice::Span(0, rows), &[i]).map(|mut all| all.remove(0)) {
        Ok(Values::Same(array)) => array,
        _ => panic!("nothing is wrong with {}", columns[i].name),
    };
    let arrays: Vec<_> = (0..columns.len()).map(read).collect();
    let lent = columns.iter().zip(&arrays).map(|(column, array)| InMemory {
        name: column.name.clone(),
        dtype: array.dtype(),
        text: (column.name == "TEXT").then_some(4),
        missing: match column.missing() {
            Some(torchfits::tables::layout::Missing::Integer(number)) => Some(number),
            _ => None,
        },
        bytes: array.bytes(),
    });
    let lent: Vec<_> = lent.collect();
    let found = matches(&lent, rows, test, terms, 1).expect("the table can be asked the same");
    assert_eq!(
        &found.into_iter().collect::<BTreeSet<_>>(),
        expected,
        "in memory: {test:?} {terms:?}"
    );
}
