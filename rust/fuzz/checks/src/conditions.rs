//! Tests of rows with several steps. The rows that pass follow from those that pass each step alone.

use std::collections::BTreeSet;

use torchfits::Fits;
use torchfits::tables::arrow::Encoding;
use torchfits::tables::filter::{InMemory, Part as Pick, matches};
use torchfits::tables::{Choice, Function, Literal, Op, Plan, Reader, Step, Subject, Term, Terms, Test, Values};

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

/// A formula with some functions. It can have columns with text, which is an error.
fn formula(choices: &mut Choices) -> Vec<Term> {
    let mut terms = Vec::new();
    let mut waiting = 0;
    for _ in 0..1 + choices.below(8) {
        let function = choices.pick(&FUNCTIONS[..]);
        let function = Function::named(function).unwrap_or_else(|| panic!("there is no {function}"));
        if waiting >= function.takes() && choices.yes() {
            waiting -= function.takes();
            terms.push(Term::Call(function));
        } else {
            let real = [0.0, 1.0, -0.5, 1e300, f64::NAN, f64::INFINITY];
            terms.push(match choices.below(16) {
                0..=2 => Term::Whole([0, 1, -1, 7, 1 << 40, i64::MIN.into(), 1 << 90, i128::MIN][choices.below(8)]),
                3 | 4 => Term::Real(choices.pick(&real)),
                5 => Term::Column(choices.pick(&NAMES[..]).into()),
                other => Term::Column(["SHORT", "UNSIGNED", "REAL", "YES"][other % 4].into()),
            });
        }
        waiting += 1;
    }
    terms.extend(vec![Term::Call(Function::Subtract); waiting - 1]);
    terms
}

const FUNCTIONS: [&str; 30] = [
    "+", "-", "*", "/", "%", "**", "&", "|", "neg", "abs", "sqrt", "exp", "log", "log10", "sin", "cos", "tan",
    "arcsin", "arccos", "arctan", "arctan2", "sinh", "cosh", "tanh", "floor", "ceil", "round", "min", "max", "angsep",
];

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
            9 => match choices.below(8) {
                0 => Step::Holds(name.into()),
                1 => Step::IsUndefined(formula(choices), choices.yes()),
                _ => Step::Relate(formula(choices), choices.pick(&op), formula(choices)),
            },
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

/// The rows in which a column of a formula has no value.
fn missing_in(formula: &[Term], ask: &dyn Fn(Vec<Step>) -> Found) -> Found {
    let mut rows = BTreeSet::new();
    for term in formula {
        if let Term::Column(name) = term {
            rows.extend(ask(vec![Step::IsMissing(name.clone(), false)])?);
        }
    }
    Some(rows)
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
                let not = |(row, &answer): (usize, &u8)| if is_missing(&row) { NO } else { YES - answer };
                Part {
                    answers: part.answers.iter().enumerate().map(not).collect(),
                    ..part
                }
            }
            Step::Relate(left, op, right) => {
                let undefined = |formula: &[Term]| ask(vec![Step::IsUndefined(formula.to_vec(), false)]);
                let unknown = &undefined(left)? | &undefined(right)?;
                let yes = ask(vec![step.clone()])?;
                let other = match op {
                    Op::Equal => Op::Different,
                    Op::Different => Op::Equal,
                    Op::Less => Op::GreaterOrEqual,
                    Op::LessOrEqual => Op::Greater,
                    Op::Greater => Op::LessOrEqual,
                    Op::GreaterOrEqual => Op::Less,
                };
                let no = ask(vec![Step::Relate(left.clone(), other, right.clone())])?;
                assert!(yes.is_disjoint(&no), "{step:?}");
                assert_eq!(&unknown | &(&yes | &no), (0..rows).collect(), "{step:?}");
                assert!(unknown.is_disjoint(&(&yes | &no)), "{step:?}");
                let answer = |row| match (yes.contains(&row), no.contains(&row)) {
                    (true, _) => YES,
                    (_, true) => NO,
                    _ => UNKNOWN,
                };
                Part {
                    answers: (0..rows).map(answer).collect(),
                    missing: &missing_in(left, ask)? | &missing_in(right, ask)?,
                    compares: true,
                }
            }
            Step::IsUndefined(formula, _) => {
                let (yes, missing) = (ask(vec![step.clone()])?, missing_in(formula, ask)?);
                Part {
                    answers: (0..rows).map(|row| if yes.contains(&row) { YES } else { NO }).collect(),
                    missing,
                    compares: false,
                }
            }
            Step::IsMissing(name, _)
            | Step::Holds(name)
            | Step::Compare(name, ..)
            | Step::OneOf(name, ..)
            | Step::Between(name, ..) => {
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
            // These are for cells with several values.
            Step::Any | Step::All | Step::Count(..) => return None,
        };
        parts.push(part);
    }
    // Every other one is a comparison made of two or more.
    for step in steps {
        let passes = |steps| ask(steps);
        let of = |name: &Subject, op, value: &Literal| Step::Compare(name.clone(), op, value.clone());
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
        subject: column.name[..].into(),
        dtype: array.dtype(),
        text: (column.name == "TEXT").then_some(4),
        count: 1,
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
    for count in [1, 2, 3, 7] {
        in_cells(&lent, rows / count, count, test, terms, expected);
    }
}

/// The same values as cells of `count`: a cell passes if one of the rows does that it was made of, or all, or so many.
fn in_cells(
    columns: &[InMemory<'_>],
    cells: usize,
    count: usize,
    test: &Test,
    terms: Terms,
    expected: &BTreeSet<usize>,
) {
    let each = |subject: &Subject| Subject {
        part: Pick::Each,
        ..subject.clone()
    };
    let columns = columns.iter().map(|column| InMemory {
        subject: each(&column.subject),
        count,
        bytes: &column.bytes[..column.text.unwrap_or(1) * column.dtype.size() * cells * count],
        ..*column
    });
    let columns: Vec<_> = columns.collect();
    let formula = |terms: &[Term]| -> Vec<Term> {
        let of_each = |term: &Term| match term {
            Term::Column(subject) => Term::Column(each(subject)),
            other => other.clone(),
        };
        terms.iter().map(of_each).collect()
    };
    let steps = test.0.iter().map(|step| match step.clone() {
        Step::Compare(subject, op, value) => Step::Compare(each(&subject), op, value),
        Step::OneOf(subject, values, is_other) => Step::OneOf(each(&subject), values, is_other),
        Step::Between(subject, low, high, is_other) => Step::Between(each(&subject), low, high, is_other),
        Step::IsMissing(subject, is_other) => Step::IsMissing(each(&subject), is_other),
        Step::Holds(subject) => Step::Holds(each(&subject)),
        Step::Relate(left, op, right) => Step::Relate(formula(&left), op, formula(&right)),
        Step::IsUndefined(terms, is_other) => Step::IsUndefined(formula(&terms), is_other),
        other => other,
    });
    let steps: Vec<_> = steps.collect();
    let passing = |cell: usize| {
        (cell * count..(cell + 1) * count)
            .filter(|row| expected.contains(row))
            .count()
    };
    let has_columns = !test.subjects().is_empty();
    let folds: [(Step, &dyn Fn(usize) -> bool); 4] = [
        (Step::Any, &|passing| passing > 0),
        (Step::All, &|passing| passing == count),
        (Step::Count(Op::GreaterOrEqual, 2), &|passing| passing >= 2),
        (Step::Count(Op::Different, 1), &|passing| passing != 1),
    ];
    for (fold, passes) in folds {
        // Without a column, there is one answer for a cell, and no more to count.
        if !has_columns && matches!(fold, Step::Count(..)) {
            continue;
        }
        let test = Test([&steps[..], &[fold]].concat());
        let found = matches(&columns, cells, &test, terms, 1).expect("the rows can be asked the same");
        let expected: Vec<_> = (0..cells).filter(|&cell| passes(passing(cell))).collect();
        assert_eq!(found, expected, "cells of {count}: {test:?} {terms:?}");
    }
}
