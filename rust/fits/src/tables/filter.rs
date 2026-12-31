//! Which rows of a table somebody wants.
//!
//! A test knows three answers, as in SQL: nobody can say whether a missing value is larger than another one. A row is
//! chosen only if the answer is yes. But `not` is stricter than in SQL: it never chooses a row in which a value that it
//! compares is missing. So `NOT (A = 1 AND B = 1)` leaves out a row without A also if B is 2, and SQL does not.
//!
//! Programs write conditions with 100,000 parts, and a thread can have a small stack. So nothing here calls itself for
//! the parts of a condition: they are in a list, in the order in which their answers are found.

use std::cmp;
use std::ops::Range;
use std::sync::Arc;

use bolide_base::{Array, DType, Element as Number, Error, Result, pool};
use bolide_pack::wide::{Work, with_wide_vectors};

use super::arrow::{Encoding, blank};
use super::formula::{Formula, Relation, Term};
use super::layout::{Column, Element, Missing, Table, range};
use super::read::{Choice, Job, Near, Reader, Values};
use super::text;
use crate::writing::boxes::from_half;

/// Rows in memory that a thread takes at once.
const ROWS: usize = 32 << 10;

/// A test as somebody writes it. What joins or turns around the answers of other parts comes right behind these: `A and
/// not B` is `[A, B, Not, And]`.
#[derive(Clone, Debug)]
pub struct Test(pub Vec<Step>);

/// One step of a [`Test`]. It asks something about a value, or joins the answers of the steps before it.
#[derive(Clone, Debug)]
pub enum Step {
    /// Yes if the last two answers are yes.
    And,
    /// Yes if one of the last two answers is yes.
    Or,
    /// The other answer, but no for a row in which a value is missing of any column that the part names. If the part
    /// does nothing but ask whether values are missing, it is the other answer for all rows.
    Not,
    /// Whether the value of the column with this name compares like this with a constant.
    Compare(String, Op, Literal),
    /// Whether the value is one of these, or with `true` none of them.
    OneOf(String, Vec<Literal>, bool),
    /// Whether it is between these two, or with `true` outside of them.
    Between(String, Literal, Literal, bool),
    /// Whether it is missing, or with `true` whether it is there.
    IsMissing(String, bool),
    /// Whether the value of the column is TRUE. It has to have truth values.
    Holds(String),
    /// Whether the number of the first formula compares like this with that of the second one.
    Relate(Vec<Term>, Op, Vec<Term>),
    /// Whether the formula has no number, or with `true` whether it has one.
    IsUndefined(Vec<Term>, bool),
}

/// How a value compares with a [`Literal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// `==`
    Equal,
    /// `!=`
    Different,
    /// `<`
    Less,
    /// `<=`
    LessOrEqual,
    /// `>`
    Greater,
    /// `>=`
    GreaterOrEqual,
}

/// A constant that somebody compares with a column.
#[derive(Clone, Debug, PartialEq)]
pub enum Literal {
    /// No value. Nothing is equal to it, and everything is different from it.
    Null,
    /// For a column of truth values.
    Bool(bool),
    /// One that is larger than any column can hold can be cut to the largest number of this type.
    Integer(i128),
    /// For a column of numbers of any type.
    Real(f64),
    /// In UTF-8. If the [`Terms`] have no encoding, it has to have the bytes of the column.
    Text(Vec<u8>),
}

/// What the text of a column is compared as.
#[derive(Clone, Copy, Debug)]
pub struct Terms {
    /// Whether the blanks at the end of a text do not count, in the table and in the test.
    pub strips: bool,
    /// Whether a number that stands for a missing value counts as one.
    pub sees_missing: bool,
    /// What the bytes of a text mean, and they have to be right. Without it they are compared as they are.
    pub encoding: Option<Encoding>,
}

/// Answers that are looked at together, because most tests hold for few rows.
const BLOCK: usize = 16;

/// The answers, in this order so that `and` is the least of two, and `or` the largest.
pub(super) const NO: u8 = 0;
pub(super) const UNKNOWN: u8 = 1;
pub(super) const YES: u8 = 2;

/// A test of a certain table.
pub struct Plan {
    /// Each finds its answers from the last ones that are there, and leaves its own in their place.
    nodes: Vec<Node>,
    pub(super) columns: Vec<Tested>,
    /// The same by their numbers in the table.
    pub(super) indexes: Vec<usize>,
    terms: Terms,
}

/// A column that a test needs.
pub(super) struct Tested {
    pub name: String,
    /// Bytes of a text.
    width: usize,
    pub dtype: DType,
    /// The type that the numbers had before somebody made them wider, because there are no loops for it.
    stored: DType,
    pub is_text: bool,
    /// How many characters each text has if a cell has several.
    split: Option<usize>,
    /// The number that stands for a missing value.
    pub missing: Option<i128>,
}

enum Node {
    And,
    Or,
    /// The other answer, if there is one.
    Inverse,
    /// The other answer, but no if a value of these columns is missing.
    Not(Arc<Vec<usize>>),
    Check(usize, Check),
    IsMissing(usize, bool),
    Relate(Box<Relation>),
    IsUndefined(Formula, bool),
}

enum Check {
    /// Integers from the first to the last of these, or with `true` all others.
    Within(i128, i128, bool),
    Real(Op, f64),
    Text(Op, Vec<u8>),
    /// Integers as they are in the memory, or the bits of real numbers, in order.
    Numbers(Vec<i64>),
    Texts(Vec<Vec<u8>>),
    Always(bool),
}

impl Op {
    fn holds(self, order: cmp::Ordering) -> bool {
        match self {
            Op::Equal => order.is_eq(),
            Op::Different => order.is_ne(),
            Op::Less => order.is_lt(),
            Op::LessOrEqual => order.is_le(),
            Op::Greater => order.is_gt(),
            Op::GreaterOrEqual => order.is_ge(),
        }
    }

    fn sign(self) -> &'static str {
        match self {
            Op::Equal => "==",
            Op::Different => "!=",
            Op::Less => "<",
            Op::LessOrEqual => "<=",
            Op::Greater => ">",
            Op::GreaterOrEqual => ">=",
        }
    }
}

impl std::fmt::Display for Literal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Literal::Null => f.write_str("NULL"),
            Literal::Bool(value) => f.write_str(if *value { "TRUE" } else { "FALSE" }),
            Literal::Integer(value) => write!(f, "{value}"),
            Literal::Real(value) => write!(f, "{value:?}"),
            Literal::Text(value) => write!(f, "'{}'", String::from_utf8_lossy(value)),
        }
    }
}

impl Step {
    /// Do something with the name of each column that it asks about.
    fn each_column<'a>(&'a self, mut work: impl FnMut(&'a str)) {
        let mut each = |terms: &'a [Term]| {
            for term in terms {
                if let Term::Column(name) = term {
                    work(name);
                }
            }
        };
        match self {
            Step::And | Step::Or | Step::Not => {}
            Step::Compare(name, ..)
            | Step::OneOf(name, ..)
            | Step::Between(name, ..)
            | Step::IsMissing(name, _)
            | Step::Holds(name) => work(name),
            Step::Relate(left, _, right) => {
                each(left);
                each(right);
            }
            Step::IsUndefined(terms, _) => each(terms),
        }
    }
}

impl Test {
    /// The names of the columns that it needs, each once.
    pub fn columns(&self) -> Vec<&str> {
        let mut names = Vec::new();
        for step in &self.0 {
            step.each_column(|name| {
                if !names.contains(&name) {
                    names.push(name);
                }
            });
        }
        names
    }
}

/// A part of a test, while a plan comes together.
struct Part {
    nodes: Vec<Node>,
    /// The most answers for the same rows that are in memory at once until it has its own.
    answers: usize,
}

impl Part {
    fn new(node: Node) -> Part {
        Part {
            nodes: vec![node],
            answers: 1,
        }
    }

    /// The part for which both are needed. What needs more memory comes first, because then hardly any answers have to
    /// wait for others: 100,000 parts need 18 at most, in whatever way they are nested.
    fn join(self, other: Part, node: Node) -> Part {
        let (mut first, second) = if self.answers < other.answers {
            (other, self)
        } else {
            (self, other)
        };
        first.answers += usize::from(first.answers == second.answers);
        first.nodes.extend(second.nodes);
        first.with(node)
    }

    fn with(mut self, node: Node) -> Part {
        self.nodes.push(node);
        self
    }
}

/// Tell each `not` which columns the part before it needs, if that compares a value of any of them.
fn tell_columns(nodes: &mut [Node]) -> Option<()> {
    let mut parts: Vec<(Arc<Vec<usize>>, bool)> = Vec::new();
    for node in nodes {
        match node {
            Node::Check(column, _) => parts.push((Arc::new(vec![*column]), true)),
            Node::IsMissing(column, _) => parts.push((Arc::new(vec![*column]), false)),
            Node::Relate(relation) => {
                let (mut columns, others) = (relation.left.columns(), relation.right.columns());
                columns.extend(others);
                parts.push((Arc::new(columns), true));
            }
            Node::IsUndefined(formula, _) => parts.push((Arc::new(formula.columns()), false)),
            Node::And | Node::Or => {
                let (others, compares) = parts.pop()?;
                let (columns, also) = parts.last_mut()?;
                *also |= compares;
                for other in &*others {
                    if !columns.contains(other) {
                        Arc::make_mut(columns).push(*other);
                    }
                }
            }
            Node::Inverse => {}
            Node::Not(needed) => {
                let (columns, compares) = parts.last()?;
                *needed = if *compares { columns.clone() } else { Arc::default() };
            }
        }
    }
    Some(())
}

/// A column in memory, with a value for each row, or as many bytes of a text.
pub struct InMemory<'a> {
    /// What the test calls it.
    pub name: String,
    /// The type of its numbers.
    pub dtype: DType,
    /// How many bytes a text has.
    pub text: Option<usize>,
    /// The number that stands for a missing value.
    pub missing: Option<i128>,
    /// The values of all rows, one behind the other.
    pub bytes: &'a [u8],
}

impl Plan {
    /// Find the columns that the test names, and turn its constants into numbers of their types.
    pub fn new(table: &Table, test: &Test, terms: Terms) -> Result<Plan> {
        let mut indexes = Vec::new();
        let tested = |name: &str| {
            let index = table.index(name)?;
            let column = &table.columns[index];
            column.check()?;
            check_shape(column)?;
            let missing = match column.missing() {
                Some(Missing::Integer(number)) if terms.sees_missing => Some(number),
                _ => None,
            };
            indexes.push(index);
            Ok(Tested {
                name: column.name.clone(),
                width: column.repeat,
                dtype: column.dtype(),
                stored: column.dtype(),
                is_text: column.element == Element::Character,
                split: column.split,
                missing,
            })
        };
        let plan = Plan::of(test, terms, tested)?;
        Ok(Plan { indexes, ..plan })
    }

    fn of(test: &Test, terms: Terms, tested: impl FnMut(&str) -> Result<Tested>) -> Result<Plan> {
        let names = test.columns();
        let mut plan = Plan {
            nodes: Vec::new(),
            columns: names.iter().copied().map(tested).collect::<Result<_>>()?,
            indexes: Vec::new(),
            terms,
        };
        let lacks_a_part = || Error::Internal("a part of a condition is missing".into());
        let mut parts: Vec<Part> = Vec::new();
        for step in &test.0 {
            let mut last = || parts.pop().ok_or_else(lacks_a_part);
            let part = match step {
                Step::And | Step::Or => {
                    let (second, first) = (last()?, last()?);
                    let is_and = matches!(step, Step::And);
                    first.join(second, if is_and { Node::And } else { Node::Or })
                }
                Step::Not => last()?.with(Node::Not(Arc::default())),
                _ => plan.question(step, &names)?,
            };
            parts.push(part);
        }
        plan.nodes = parts.pop().filter(|_| parts.is_empty()).ok_or_else(lacks_a_part)?.nodes;
        if test.0.iter().any(|step| matches!(step, Step::Not)) {
            tell_columns(&mut plan.nodes).ok_or_else(lacks_a_part)?;
        }
        Ok(plan)
    }

    /// What asks about columns, of which there are the names in the order of the plan.
    fn question(&self, step: &Step, names: &[&str]) -> Result<Part> {
        let place = |name: &str| names.iter().position(|other| *other == name).unwrap_or(0);
        let mut at = 0;
        step.each_column(|name| at = place(name));
        let check = |name: &str, op, literal| self.columns[at].check(name, op, literal, self.terms);
        let part = |check| Part::new(Node::Check(at, check));
        let formula = |terms: &[Term]| Formula::new(terms, &self.columns, place);
        let (part, is_inverse) = match step {
            Step::Compare(name, op, literal) => (part(check(name, *op, literal)?), false),
            Step::OneOf(name, literals, is_inverse) => {
                let check = self.columns[at].one_of(name, literals, self.terms)?;
                (part(check), *is_inverse)
            }
            Step::Between(name, low, high, is_inverse) => {
                if [low, high].contains(&&Literal::Null) {
                    return Err(Error::Argument("where BETWEEN does not support NULL bounds".into()));
                }
                let low = part(check(name, Op::GreaterOrEqual, low)?);
                let high = part(check(name, Op::LessOrEqual, high)?);
                (low.join(high, Node::And), *is_inverse)
            }
            Step::IsMissing(_, is_inverse) => (Part::new(Node::IsMissing(at, *is_inverse)), false),
            Step::Holds(name) if self.columns[at].dtype != DType::Bool => {
                return Err(Error::Argument(format!(
                    "where needs a comparison for column '{name}', which has no truth values"
                )));
            }
            Step::Holds(_) => (part(Check::Within(1, 1, false)), false),
            Step::Relate(left, op, right) => {
                let (left, op, right) = (formula(left)?, *op, formula(right)?);
                (Part::new(Node::Relate(Box::new(Relation { left, op, right }))), false)
            }
            Step::IsUndefined(terms, is_inverse) => (Part::new(Node::IsUndefined(formula(terms)?, *is_inverse)), false),
            Step::And | Step::Or | Step::Not => return Err(Error::Internal("this asks about no column".into())),
        };
        Ok(if is_inverse { part.with(Node::Inverse) } else { part })
    }
}

/// Only one value for each row can be compared, and only if one of two values is the larger one.
fn check_shape(column: &Column) -> Result<()> {
    let name = &column.name;
    let why = if column.is_ragged() {
        "list/VLA column"
    } else if column.element != Element::Character && column.repeat != 1 {
        "fixed-size vector column"
    } else {
        return check_type(name, column.dtype());
    };
    Err(Error::Argument(format!("where does not support {why} '{name}'")))
}

fn check_type(name: &str, dtype: DType) -> Result<()> {
    if matches!(dtype, DType::Complex64 | DType::Complex128) {
        return Err(Error::Argument(format!(
            "where does not support complex column '{name}'"
        )));
    }
    Ok(())
}

impl Tested {
    fn check_text(&self, values: &Array, encoding: Option<Encoding>) -> Result<()> {
        match encoding {
            Some(encoding) if self.is_text && !encoding.has(values.bytes(), self.width) => Err(Error::Encoding(
                format!("column '{}' has text that is wrong in its encoding", self.name),
            )),
            _ => Ok(()),
        }
    }

    pub fn is_real(&self) -> bool {
        matches!(self.dtype, DType::Float32 | DType::Float64)
    }

    fn check(&self, name: &str, op: Op, literal: &Literal, terms: Terms) -> Result<Check> {
        let failed = || {
            Error::Argument(format!(
                "where cannot compare column '{name}' ({}) with {literal} using '{}'",
                if self.is_text { "text" } else { self.stored.name() },
                op.sign()
            ))
        };
        if self.is_text {
            return match (literal, op) {
                (Literal::Text(text), _) if terms.strips => Ok(Check::Text(op, text::without_blanks(text).to_vec())),
                (Literal::Text(text), _) => Ok(Check::Text(op, text.clone())),
                // Text is never missing.
                (Literal::Null, Op::Equal | Op::Different) => Ok(Check::Always(op == Op::Different)),
                (Literal::Null, _) => {
                    let why = "where comparisons with null only support == and !=";
                    Err(Error::Argument(why.into()))
                }
                _ => Err(failed()),
            };
        }
        if *literal == Literal::Null {
            return Err(Error::Argument(format!(
                "where cannot compare numeric column '{name}' with NULL using '{}'; use '{name} IS NULL' or '{name} \
                 IS NOT NULL'",
                op.sign()
            )));
        }
        if self.dtype == DType::Bool {
            return Ok(within(op, logical(name, literal)?.into(), None, self.dtype));
        }
        if self.is_real() {
            let number = match literal {
                Literal::Bool(value) => f64::from(*value),
                Literal::Integer(value) => *value as f64,
                Literal::Real(value) => *value,
                Literal::Text(text) => as_number(text).ok_or_else(failed)?,
                Literal::Null => return Err(failed()),
            };
            return Ok(real_check(op, number, self.stored));
        }
        match literal {
            Literal::Bool(value) => Ok(within(op, (*value).into(), None, self.dtype)),
            Literal::Integer(value) => Ok(within(op, *value, None, self.dtype)),
            Literal::Real(value) if value.is_nan() => Ok(Check::Always(op == Op::Different)),
            Literal::Real(value) => {
                // This is beyond all integers of any column.
                let value = value.clamp(-1e30, 1e30);
                Ok(within(
                    op,
                    value.floor() as i128,
                    Some(value.ceil() as i128),
                    self.dtype,
                ))
            }
            _ => Err(failed()),
        }
    }

    fn one_of(&self, name: &str, literals: &[Literal], terms: Terms) -> Result<Check> {
        let literals = literals.iter().filter(|literal| **literal != Literal::Null);
        let checks = literals.map(|literal| self.check(name, Op::Equal, literal, terms));
        let (mut numbers, mut texts) = (Vec::new(), Vec::new());
        for check in checks {
            match check? {
                Check::Within(first, last, false) if first == last => numbers.push(first as i64),
                Check::Real(_, number) if !number.is_nan() => numbers.push(bits(number)),
                Check::Text(_, text) => texts.push(text),
                // No row has this value.
                _ => {}
            }
        }
        numbers.sort_unstable();
        texts.sort_unstable();
        Ok(if self.is_text {
            Check::Texts(texts)
        } else {
            Check::Numbers(numbers)
        })
    }
}

fn as_number(text: &[u8]) -> Option<f64> {
    std::str::from_utf8(text).ok()?.trim().parse().ok()
}

/// Compare the values of a column, whose numbers were `stored` as this type, with a number.
fn real_check(op: Op, number: f64, stored: DType) -> Check {
    // It becomes the closest one that the column can hold, so that it finds what it looks like.
    if let Some(closest) = closest(number, stored) {
        return Check::Real(op, closest);
    }
    // No value of the column is this number, and none lies between it and the closest one of 32 bits.
    let near = f64::from(number as f32);
    let op = match (op, near < number) {
        (Op::Equal | Op::Different, _) => return Check::Always(op == Op::Different),
        (Op::Less | Op::LessOrEqual, true) => Op::LessOrEqual,
        (Op::Less | Op::LessOrEqual, false) => Op::Less,
        (Op::Greater | Op::GreaterOrEqual, true) => Op::Greater,
        (Op::Greater | Op::GreaterOrEqual, false) => Op::GreaterOrEqual,
    };
    Check::Real(op, near)
}

/// The number of this type that is closest to another one. There is none for a number that is larger than all of them,
/// or so small that it would become 0.
fn closest(number: f64, dtype: DType) -> Option<f64> {
    // With so many binary digits behind the first one, and no exponent that is less than this.
    let rounded = |digits: i32, least: i32| {
        let exponent = (number.to_bits() >> 52 & 0x7ff) as i32 - 1023;
        let step = f64::powi(2.0, exponent.max(least) - digits);
        (number / step).round_ties_even() * step
    };
    let (closest, largest) = match dtype {
        DType::Float16 => (rounded(10, -14), 65504.0),
        DType::BFloat16 => (rounded(7, -126), f64::from(f32::from_bits(0x7f7f_0000))),
        DType::Float32 => (f64::from(number as f32), f64::from(f32::MAX)),
        _ => (number, f64::MAX),
    };
    let is_beyond = number.is_finite() && closest.abs() > largest || closest == 0.0 && number != 0.0;
    (!is_beyond).then_some(closest)
}

/// The bits of a number, which are the same for 0 and -0.
fn bits(number: f64) -> i64 {
    (number + 0.0).to_bits() as i64
}

/// The integers of a type for which a comparison holds. A fraction lies between `floor` and `ceil`.
fn within(op: Op, floor: i128, ceil: Option<i128>, dtype: DType) -> Check {
    let ceil = ceil.unwrap_or(floor);
    let (low, high) = range(dtype);
    let (first, last) = match op {
        // No integer is equal to a fraction, and then the first comes after the last.
        Op::Equal | Op::Different => (ceil, floor),
        Op::Greater => (floor.saturating_add(1), high),
        Op::GreaterOrEqual => (ceil, high),
        Op::Less => (low, ceil.saturating_sub(1)),
        Op::LessOrEqual => (low, floor),
    };
    let (first, last, is_other) = (first.max(low), last.min(high), op == Op::Different);
    if first > last {
        return Check::Always(is_other);
    }
    Check::Within(first, last, is_other)
}

fn logical(name: &str, literal: &Literal) -> Result<bool> {
    let found = match literal {
        Literal::Bool(value) => Some(*value),
        Literal::Integer(value @ 0..=1) => Some(*value == 1),
        Literal::Real(value) if *value == 0.0 || *value == 1.0 => Some(*value == 1.0),
        Literal::Text(text) => match &text.trim_ascii().to_ascii_lowercase()[..] {
            b"true" | b"t" | b"yes" => Some(true),
            b"false" | b"f" | b"no" => Some(false),
            _ => None,
        },
        _ => None,
    };
    found.ok_or_else(|| {
        Error::Argument(format!(
            "where compares logical column '{name}' with {literal}, which is not a logical value; use TRUE/FALSE, \
             T/F or 0/1"
        ))
    })
}

impl Reader<'_> {
    /// The rows of `choice` for which the answer is yes, in their order.
    pub fn matches(&self, choice: Choice<'_>, plan: &Plan) -> Result<Vec<usize>> {
        self.check_empty(choice.len(), &plan.indexes)?;
        if self.table.packed.is_some() {
            let values = self.read(choice, &plan.indexes)?;
            let cells: Vec<_> = values
                .iter()
                .filter_map(|values| match values {
                    Values::Same(array) => Some((array.bytes(), array.bytes().len() / choice.len().max(1))),
                    Values::Ragged { .. } => None,
                })
                .collect();
            let gather = |rows, out: &mut [&mut [u8]]| copy(&cells, rows, out);
            return plan.select(choice, ROWS, self.threads, gather);
        }
        let jobs = plan.indexes.iter().map(|&index| Job::new(&self.table.columns[index]));
        let jobs: Vec<_> = jobs.collect();
        let near = Near::new(*self, choice, &jobs)?;
        near.with_soon(|soon| {
            let gather = |rows, out: &mut [&mut [u8]]| {
                near.gather(rows, out, soon).map_err(|(index, error)| match index {
                    Some(index) => error.at(format_args!("Failed to read column {}", plan.columns[index].name)),
                    None => error,
                })
            };
            plan.select(choice, near.at_once, self.threads, gather)
        })
    }

    /// The values of some columns in the rows of `choice` for which the answer is yes, and how many these are.
    pub fn read_matches(&self, choice: Choice<'_>, plan: &Plan, indexes: &[usize]) -> Result<(usize, Vec<Values>)> {
        self.check_empty(choice.len(), indexes)?;
        if let Some(found) = self.read_in_passing(choice, plan, indexes)? {
            return Ok(found);
        }
        let rows = self.matches(choice, plan)?;
        Ok((rows.len(), self.read(Choice::List(&rows), indexes)?))
    }
}

/// The rows of columns in memory for which the answer to a test is yes. All columns have so many rows.
pub fn matches(columns: &[InMemory<'_>], rows: usize, test: &Test, terms: Terms, threads: usize) -> Result<Vec<usize>> {
    let (mut cells, mut are_halves) = (Vec::new(), Vec::new());
    let tested = |name: &str| {
        let column = columns.iter().find(|column| column.name == name);
        let column = column.ok_or_else(|| Error::Argument(format!("Column not found: {name}")))?;
        check_type(name, column.dtype)?;
        let width = column.text.unwrap_or(1);
        let size = width * column.dtype.size();
        if column.bytes.len() != rows * size {
            return Err(Error::Argument(format!("column '{name}' has another number of rows")));
        }
        cells.push((column.bytes, size));
        let is_half = matches!(column.dtype, DType::Float16 | DType::BFloat16);
        are_halves.push(is_half.then_some(column.dtype));
        Ok(Tested {
            name: name.to_owned(),
            width,
            dtype: if is_half { DType::Float32 } else { column.dtype },
            stored: column.dtype,
            is_text: column.text.is_some(),
            split: None,
            missing: column.missing.filter(|_| terms.sees_missing),
        })
    };
    let plan = Plan::of(test, terms, tested)?;
    let gather = |rows: Range<usize>, out: &mut [&mut [u8]]| {
        for ((out, &(bytes, size)), half) in out.iter_mut().zip(&cells).zip(&are_halves) {
            let bytes = &bytes[rows.start * size..rows.end * size];
            match half {
                Some(dtype) => widen(bytes, *dtype, out),
                None => out.copy_from_slice(bytes),
            }
        }
        Ok(())
    };
    plan.select(Choice::Span(0, rows), ROWS, threads, gather)
}

/// Numbers with 16 bits as the same numbers with 32.
fn widen(halves: &[u8], dtype: DType, out: &mut [u8]) {
    for (&half, out) in halves.as_chunks().0.iter().zip(out.as_chunks_mut().0) {
        let half = u16::from_ne_bytes(half);
        let number = if dtype == DType::Float16 {
            from_half(half)
        } else {
            f32::from_bits(u32::from(half) << 16)
        };
        *out = number.to_ne_bytes();
    }
}

/// Fill `out` with some rows of columns in memory, of which there are the bytes and the size of a cell.
fn copy(cells: &[(&[u8], usize)], rows: Range<usize>, out: &mut [&mut [u8]]) -> Result<()> {
    for (out, (bytes, size)) in out.iter_mut().zip(cells) {
        out.copy_from_slice(&bytes[rows.start * size..rows.end * size]);
    }
    Ok(())
}

/// What `work` makes of the rows of `choice`, which it gets in pieces.
pub(super) fn in_pieces<T: Send>(
    choice: Choice<'_>,
    at_once: usize,
    threads: usize,
    work: impl Fn(Range<usize>) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let mut done: Vec<_> = (0..choice.len().div_ceil(at_once)).map(|_| None).collect();
    let pieces = done.iter_mut().enumerate().collect();
    pool::run_each(pieces, threads, |(piece, done): (usize, &mut Option<T>)| {
        let start = piece * at_once;
        *done = Some(work(start..choice.len().min(start + at_once))?);
        Ok::<_, Error>(())
    })?;
    Ok(done.into_iter().flatten().collect())
}

/// The places where the answer is yes.
pub(super) fn chosen(answers: &[u8]) -> Vec<u32> {
    let mut found = vec![0; answers.iter().filter(|&&answer| answer == YES).count() + BLOCK];
    let mut kept = 0;
    let mut keep = |place: usize, answer: u8| {
        // Without a branch, which would be a guess for every row.
        found[kept] = place as u32;
        kept += usize::from(answer == YES);
    };
    let (blocks, rest) = answers.as_chunks::<BLOCK>();
    for (block, start) in blocks.iter().zip((0..).step_by(BLOCK)) {
        if block.contains(&YES) {
            block.iter().zip(start..).for_each(|(answer, at)| keep(at, *answer));
        }
    }
    let start = answers.len() - rest.len();
    rest.iter().zip(start..).for_each(|(answer, at)| keep(at, *answer));
    found.truncate(kept);
    found
}

impl Plan {
    /// The rows for which the answer is yes. `gather` gets the values of the columns in some rows.
    fn select(
        &self,
        choice: Choice<'_>,
        at_once: usize,
        threads: usize,
        gather: impl Fn(Range<usize>, &mut [&mut [u8]]) -> Result<()> + Sync,
    ) -> Result<Vec<usize>> {
        let found = in_pieces(choice, at_once, threads, |rows| {
            let answers = self.answers(rows.len(), |mut out| gather(rows.clone(), &mut out))?;
            let row = |place: u32| choice.row(rows.start + place as usize);
            Ok(chosen(&answers).into_iter().map(row).collect::<Vec<_>>())
        })?;
        Ok(found.concat())
    }

    /// The answers for some rows. `gather` fills the room for the values of each column.
    pub(super) fn answers(&self, rows: usize, gather: impl FnOnce(Vec<&mut [u8]>) -> Result<()>) -> Result<Vec<u8>> {
        let room = |column: &Tested| Array::new(column.dtype, &[rows * column.width]);
        let mut values = self.columns.iter().map(room).collect::<Result<Vec<_>>>()?;
        gather(values.iter_mut().map(Array::bytes_mut).collect())?;
        for (column, values) in self.columns.iter().zip(&mut values) {
            if let Some(width) = column.split {
                blank(values, column.width, width)?;
            }
            column.check_text(values, self.terms.encoding)?;
        }
        with_wide_vectors(Answer {
            plan: self,
            values: &values,
            rows,
        })
    }
}

fn no_answer() -> Error {
    Error::Internal("an answer is missing".into())
}

/// Answer a test for so many rows with these values.
struct Answer<'a> {
    plan: &'a Plan,
    values: &'a [Array],
    rows: usize,
}

impl Work for Answer<'_> {
    type Result = Result<Vec<u8>>;

    #[inline(always)]
    fn run(self) -> Result<Vec<u8>> {
        let Answer { plan, values, rows } = self;
        // The first of these wait for somebody who needs them, and nobody needs the others any more.
        let (mut answers, mut waiting): (Vec<Vec<u8>>, usize) = (Vec::new(), 0);
        for node in &plan.nodes {
            if !matches!(node, Node::And | Node::Or | Node::Inverse | Node::Not(_)) {
                if answers.len() == waiting {
                    answers.push(vec![NO; rows]);
                }
                waiting += 1;
            }
            let out = &mut answers[..waiting];
            match node {
                Node::And => {
                    let [out, other] = out.last_chunk_mut().ok_or_else(no_answer)?;
                    out.iter_mut().zip(other).for_each(|(a, b)| *a = (*b).min(*a));
                    waiting -= 1;
                }
                Node::Or => {
                    let [out, other] = out.last_chunk_mut().ok_or_else(no_answer)?;
                    out.iter_mut().zip(other).for_each(|(a, b)| *a = (*b).max(*a));
                    waiting -= 1;
                }
                Node::Inverse => out
                    .last_mut()
                    .ok_or_else(no_answer)?
                    .iter_mut()
                    .for_each(|answer| *answer = YES - *answer),
                Node::Not(needed) => {
                    let out = out.last_mut().ok_or_else(no_answer)?;
                    // Unknown stays unknown, which is what a formula without a number is.
                    out.iter_mut().for_each(|answer| *answer = YES - *answer);
                    for &index in &**needed {
                        plan.columns[index].mark_missing(&values[index], out, NO);
                    }
                }
                Node::Check(index, check) => {
                    check.answer(
                        &plan.columns[*index],
                        &values[*index],
                        plan.terms,
                        out.last_mut().ok_or_else(no_answer)?,
                    );
                }
                Node::IsMissing(index, is_inverse) => {
                    let (found, other) = if *is_inverse { (NO, YES) } else { (YES, NO) };
                    let out = out.last_mut().ok_or_else(no_answer)?;
                    out.fill(other);
                    plan.columns[*index].mark_missing(&values[*index], out, found);
                }
                Node::Relate(relation) => {
                    relation.answer(&plan.columns, values, out.last_mut().ok_or_else(no_answer)?)?;
                }
                Node::IsUndefined(formula, is_inverse) => {
                    let out = out.last_mut().ok_or_else(no_answer)?;
                    formula.find_missing(&plan.columns, values, out)?;
                    if *is_inverse {
                        out.iter_mut().for_each(|answer| *answer = YES - *answer);
                    }
                }
            }
        }
        if waiting != 1 {
            return Err(no_answer());
        }
        Ok(answers.swap_remove(0))
    }
}

impl Tested {
    /// Give this answer for all rows whose value is missing.
    #[inline(always)]
    fn mark_missing(&self, values: &Array, out: &mut [u8], answer: u8) {
        match self.dtype {
            DType::Float32 => mark(values.numbers::<f32>(), out, answer, |x| x.is_nan()),
            DType::Float64 => mark(values.numbers::<f64>(), out, answer, |x| x.is_nan()),
            _ => {
                let Some(missing) = self.missing else { return };
                integers(values, IsOne { missing, answer, out });
            }
        }
    }
}

#[inline(always)]
fn mark<T: Copy>(values: &[T], out: &mut [u8], answer: u8, is_missing: impl Fn(T) -> bool) {
    for (value, out) in values.iter().zip(out) {
        *out = if is_missing(*value) { answer } else { *out };
    }
}

/// Something to do with integers of any type.
trait WithIntegers {
    fn run<T: Number + Ord + TryFrom<i128> + Into<i128>>(self, values: &[T]);
}

#[inline(always)]
fn integers(values: &Array, work: impl WithIntegers) {
    match values.dtype() {
        DType::UInt8 => work.run(values.numbers::<u8>()),
        DType::Int8 => work.run(values.numbers::<i8>()),
        DType::UInt16 => work.run(values.numbers::<u16>()),
        DType::Int16 => work.run(values.numbers::<i16>()),
        DType::UInt32 => work.run(values.numbers::<u32>()),
        DType::Int32 => work.run(values.numbers::<i32>()),
        DType::UInt64 => work.run(values.numbers::<u64>()),
        DType::Int64 => work.run(values.numbers::<i64>()),
        _ => {}
    }
}

struct IsOne<'a> {
    missing: i128,
    answer: u8,
    out: &'a mut [u8],
}

impl WithIntegers for IsOne<'_> {
    #[inline(always)]
    fn run<T: Number + Ord + TryFrom<i128> + Into<i128>>(self, values: &[T]) {
        // No row has a value that the type cannot hold.
        if let Ok(missing) = T::try_from(self.missing) {
            mark(values, self.out, self.answer, |value| value == missing);
        }
    }
}

struct IsWithin<'a> {
    first: i128,
    last: i128,
    is_other: bool,
    out: &'a mut [u8],
}

impl WithIntegers for IsWithin<'_> {
    #[inline(always)]
    fn run<T: Number + Ord + TryFrom<i128> + Into<i128>>(self, values: &[T]) {
        if let (Ok(first), Ok(last)) = (T::try_from(self.first), T::try_from(self.last)) {
            let is_other = self.is_other;
            answer(values, self.out, |value| {
                ((first <= value) & (value <= last)) != is_other
            });
        }
    }
}

struct IsOneOf<'a>(&'a [i64], &'a mut [u8]);

impl WithIntegers for IsOneOf<'_> {
    #[inline(always)]
    fn run<T: Number + Ord + TryFrom<i128> + Into<i128>>(self, values: &[T]) {
        answer(values, self.1, |value| {
            self.0.binary_search(&(value.into() as i64)).is_ok()
        });
    }
}

#[inline(always)]
fn answer<T: Copy>(values: &[T], out: &mut [u8], is_so: impl Fn(T) -> bool) {
    for (value, out) in values.iter().zip(out) {
        *out = if is_so(*value) { YES } else { NO };
    }
}

/// The same with [`UNKNOWN`] for what is not a number.
#[inline(always)]
fn answer_real<T: Copy>(values: &[T], out: &mut [u8], is_nan: impl Fn(T) -> bool, is_so: impl Fn(T) -> bool) {
    for (&value, out) in values.iter().zip(out) {
        let answer = if is_so(value) { YES } else { NO };
        *out = if is_nan(value) { UNKNOWN } else { answer };
    }
}

macro_rules! real {
    ($type:ty, $values:expr, $op:expr, $number:expr, $out:expr) => {{
        let (values, number) = ($values.numbers::<$type>(), $number as $type);
        // A missing value is not a number, so one look at each is enough for both questions.
        match $op {
            Op::Equal => answer_real(values, $out, <$type>::is_nan, |x| x == number),
            Op::Different => answer_real(values, $out, <$type>::is_nan, |x| x != number),
            Op::Less => answer_real(values, $out, <$type>::is_nan, |x| x < number),
            Op::LessOrEqual => answer_real(values, $out, <$type>::is_nan, |x| x <= number),
            Op::Greater => answer_real(values, $out, <$type>::is_nan, |x| x > number),
            Op::GreaterOrEqual => answer_real(values, $out, <$type>::is_nan, |x| x >= number),
        }
    }};
}

impl Check {
    #[inline(always)]
    fn answer(&self, column: &Tested, values: &Array, terms: Terms, out: &mut [u8]) {
        match self {
            Check::Always(value) => out.fill(if *value { YES } else { NO }),
            &Check::Within(first, last, is_other) if column.dtype == DType::Bool => {
                answer(values.bytes(), out, |x| {
                    ((first..=last).contains(&x.into())) != is_other
                });
            }
            &Check::Within(first, last, is_other) => integers(
                values,
                IsWithin {
                    first,
                    last,
                    is_other,
                    out,
                },
            ),
            Check::Real(op, number) if column.dtype == DType::Float32 => {
                return real!(f32, values, op, *number, out);
            }
            Check::Real(op, number) => return real!(f64, values, op, *number, out),
            Check::Numbers(numbers) => match column.dtype {
                DType::Bool => answer(values.bytes(), out, |x| numbers.contains(&x.into())),
                DType::Float32 => answer(values.numbers::<f32>(), out, |x| {
                    numbers.binary_search(&bits(x.into())).is_ok()
                }),
                DType::Float64 => answer(values.numbers::<f64>(), out, |x| {
                    numbers.binary_search(&bits(x)).is_ok()
                }),
                _ => integers(values, IsOneOf(numbers, out)),
            },
            Check::Text(op, literal) => texts(column, values, terms, out, |text| op.holds(text.cmp(literal))),
            Check::Texts(all) => texts(column, values, terms, out, |text| {
                all.binary_search_by(|other| other[..].cmp(text)).is_ok()
            }),
        }
        column.mark_missing(values, out, UNKNOWN);
    }
}

fn texts(column: &Tested, values: &Array, terms: Terms, out: &mut [u8], is_so: impl Fn(&[u8]) -> bool) {
    let width = column.width;
    let is_latin = terms.encoding == Some(Encoding::Latin1);
    for (row, out) in out.iter_mut().enumerate() {
        let cell = text::shown(&values.bytes()[row * width..][..width], terms.strips);
        let holds = if is_latin && !cell.is_ascii() {
            // The text of a test is in UTF-8.
            is_so(cell.iter().map(|&c| char::from(c)).collect::<String>().as_bytes())
        } else {
            is_so(cell)
        };
        *out = if holds { YES } else { NO };
    }
}
