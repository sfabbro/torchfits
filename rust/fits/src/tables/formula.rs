//! Numbers that a test computes from the columns of a row, such as `FLAGS & 4` or `sqrt(X * X + Y * Y)`.
//!
//! Integers stay integers, and none is rounded. A division, a power and a function other than `abs`, `min`, `max`,
//! `floor`, `ceil`, `round` and `sum` makes a real number of 64 bits. A result is missing if one of its numbers is, or if
//! there is none, as for a division by 0 or the root of -1.
//!
//! A row can have a number for each value of a cell. A function of two takes them in pairs, or one with each of the
//! others, and `sum`, `mean`, `median`, `stddev`, `cellmin` and `cellmax` make one number of those that are not missing.

use bolide_base::{Array, DType, Error, Result};

use super::filter::{NO, Op, Subject, Tested, UNKNOWN, YES, together};

/// Rows for which all steps are done before the next ones come, so that their numbers stay in the cache.
const AT_ONCE: usize = 1024;

/// One step of a formula. It is a number, or takes the last numbers before it and leaves its own: `A + 2` is
/// `[A, 2, Add]`.
#[derive(Clone, Debug, PartialEq)]
pub enum Term {
    /// The value of a column. TRUE counts as 1.
    Column(Subject),
    /// An integer.
    Whole(i128),
    /// A real number.
    Real(f64),
    /// What this makes of as many numbers as it takes.
    Call(Function),
}

macro_rules! functions {
    ($($(#[$about:meta])* $function:ident = $name:literal, $takes:literal;)*) => {
        /// What a formula can do with numbers.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Function {
            $($(#[$about])* $function,)*
        }

        impl Function {
            /// The one that a condition calls so.
            pub fn named(name: &str) -> Option<Function> {
                match name {
                    $($name => Some(Function::$function),)*
                    _ => None,
                }
            }

            fn name(self) -> &'static str {
                match self {
                    $(Function::$function => $name,)*
                }
            }

            /// How many numbers it needs.
            pub fn takes(self) -> usize {
                match self {
                    $(Function::$function => $takes,)*
                }
            }
        }
    };
}

functions! {
    /// The sum.
    Add = "+", 2;
    /// The difference.
    Subtract = "-", 2;
    /// The product.
    Multiply = "*", 2;
    /// The quotient, which is a real number also for integers.
    Divide = "/", 2;
    /// What a division leaves over, with the sign of the first number.
    Remainder = "%", 2;
    /// The first number to the power of the second one.
    Power = "**", 2;
    /// The bits that both integers have.
    BitAnd = "&", 2;
    /// The bits that one of the integers has.
    BitOr = "|", 2;
    /// The number with the other sign.
    Negative = "neg", 1;
    /// The number without its sign.
    Absolute = "abs", 1;
    /// The square root.
    Root = "sqrt", 1;
    /// e to the power of the number.
    Exp = "exp", 1;
    /// The natural logarithm.
    Log = "log", 1;
    /// The logarithm to base 10.
    Log10 = "log10", 1;
    /// Of an angle in radians, as all others.
    Sin = "sin", 1;
    /// The cosine.
    Cos = "cos", 1;
    /// The tangent.
    Tan = "tan", 1;
    /// The angle with this sine.
    ArcSin = "arcsin", 1;
    /// The angle with this cosine.
    ArcCos = "arccos", 1;
    /// The angle with this tangent.
    ArcTan = "arctan", 1;
    /// The angle of the point (x, y), which it gets as y and x.
    ArcTan2 = "arctan2", 2;
    /// The hyperbolic sine.
    Sinh = "sinh", 1;
    /// The hyperbolic cosine.
    Cosh = "cosh", 1;
    /// The hyperbolic tangent.
    Tanh = "tanh", 1;
    /// The largest integer that is not above the number.
    Floor = "floor", 1;
    /// The smallest integer that is not below the number.
    Ceil = "ceil", 1;
    /// The closest integer, and the larger one of two.
    Round = "round", 1;
    /// The smaller one of two numbers.
    Least = "min", 2;
    /// The larger one of two numbers.
    Largest = "max", 2;
    /// The sum of the numbers of a cell.
    Sum = "sum", 1;
    /// Their mean.
    Mean = "mean", 1;
    /// The one in the middle, or the mean of the two there.
    Median = "median", 1;
    /// The standard deviation of the population that they are a sample of. It is missing for a single number.
    Deviation = "stddev", 1;
    /// The smallest one of them.
    CellLeast = "cellmin", 1;
    /// The largest one of them.
    CellLargest = "cellmax", 1;
    /// The angle in degrees between two places on the sky, from right ascension and declination of each in degrees.
    Separation = "angsep", 4;
}

impl Function {
    /// Whether it makes an integer of integers.
    fn keeps_integers(self) -> bool {
        use Function::*;
        match self {
            Add | Subtract | Multiply | Remainder | BitAnd | BitOr | Negative | Absolute | Floor | Ceil | Round
            | Least | Largest | Sum | CellLeast | CellLargest => true,
            Mean | Median | Deviation | Divide | Power | Root | Exp | Log | Log10 | Sin | Cos | Tan | ArcSin
            | ArcCos | ArcTan | ArcTan2 | Sinh | Cosh | Tanh | Separation => false,
        }
    }

    /// Whether it makes one number of all that a cell has.
    fn folds(self) -> bool {
        matches!(
            self,
            Function::Sum
                | Function::Mean
                | Function::Median
                | Function::Deviation
                | Function::CellLeast
                | Function::CellLargest
        )
    }

    fn needs_integers(self) -> bool {
        matches!(self, Function::BitAnd | Function::BitOr)
    }

    /// An error if its numbers have no bits, of which there is the last kind.
    fn check_integers(self, kind: Kind) -> Result<()> {
        let (word, name) = (if self == Function::BitAnd { "AND" } else { "OR" }, self.name());
        let why = match kind {
            Kind::Whole => return Ok(()),
            Kind::Truth => format!("a column of truth values is on one side of '{name}' in the condition; use {word}"),
            Kind::Real => format!("'{name}' takes the bits of integers, and has a real number in the condition"),
        };
        Err(Error::Argument(why))
    }
}

/// What a number of a formula is. A function has to know the last of these that it gets.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    Whole,
    Truth,
    Real,
}

/// The steps of a formula for a certain table.
pub(super) struct Formula {
    steps: Vec<Do>,
    /// How many numbers a row has in the end, and the most that it has before.
    pub count: usize,
    widest: usize,
}

enum Do {
    Column(usize),
    Whole(i128),
    Real(f64),
    Call(Function),
}

impl Formula {
    /// `at` says which of the columns it is.
    pub(super) fn new(terms: &[Term], columns: &[Tested], at: impl Fn(&Subject) -> usize) -> Result<Formula> {
        let lacks_a_number = || Error::Argument("a number is missing in a formula of a condition".into());
        // The kind of each number that waits for a function, and how many of these a row has.
        let mut waiting: Vec<(Kind, usize)> = Vec::new();
        let mut steps = Vec::with_capacity(terms.len());
        let mut widest = 1;
        for term in terms {
            let (step, kind, count) = match term {
                Term::Column(subject) => {
                    let index = at(subject);
                    let column = &columns[index];
                    if column.is_text {
                        return Err(Error::Argument(format!(
                            "where cannot compute with column '{subject}', which has text"
                        )));
                    }
                    let kind = match column.dtype {
                        DType::Bool => Kind::Truth,
                        _ if column.is_real() => Kind::Real,
                        _ => Kind::Whole,
                    };
                    (Do::Column(index), kind, column.count)
                }
                Term::Whole(number) => (Do::Whole(*number), Kind::Whole, 1),
                Term::Real(number) => (Do::Real(*number), Kind::Real, 1),
                Term::Call(function) => {
                    let first = waiting.len().checked_sub(function.takes()).ok_or_else(lacks_a_number)?;
                    let (mut kind, mut count) = (Kind::Whole, 1);
                    for (other, number) in waiting.drain(first..) {
                        (kind, count) = (kind.max(other), together(count, number)?);
                    }
                    if function.needs_integers() {
                        function.check_integers(kind)?;
                    }
                    let is_whole = kind != Kind::Real && function.keeps_integers();
                    let count = if function.folds() { 1 } else { count };
                    let kind = if is_whole { Kind::Whole } else { Kind::Real };
                    (Do::Call(*function), kind, count)
                }
            };
            steps.push(step);
            waiting.push((kind, count));
            widest = widest.max(count);
        }
        let [(_, count)] = waiting[..] else {
            return Err(lacks_a_number());
        };
        Ok(Formula { steps, count, widest })
    }

    /// The columns without which a row has no number, each once. That is none of those whose cells it makes one number of.
    pub(super) fn columns(&self) -> Vec<usize> {
        let mut waiting: Vec<Vec<usize>> = Vec::new();
        for step in &self.steps {
            let mut found = Vec::new();
            match step {
                Do::Column(index) => found.push(*index),
                Do::Whole(_) | Do::Real(_) => {}
                Do::Call(function) => {
                    let taken = waiting.split_off(waiting.len().saturating_sub(function.takes()));
                    for index in taken.into_iter().flatten().filter(|_| !function.folds()) {
                        if !found.contains(&index) {
                            found.push(index);
                        }
                    }
                }
            }
            waiting.push(found);
        }
        waiting.pop().unwrap_or_default()
    }

    /// Its numbers for some rows. It is None if one of them has more bits than `W`.
    #[inline(always)]
    fn numbers<W: Whole>(&self, columns: &[Tested], values: &[Array], from: usize, rows: usize) -> Option<Numbers<W>> {
        // With how many there are for each row.
        let mut waiting: Vec<(Numbers<W>, usize)> = Vec::new();
        let common = |one: usize, other: usize| if one == 1 { other } else { one };
        for step in &self.steps {
            let numbers = match step {
                Do::Column(index) => {
                    let (column, values) = (&columns[*index], &values[*index]);
                    let count = column.count;
                    (Numbers::of(column, values, from * count, rows * count)?, count)
                }
                Do::Whole(number) => (Numbers::whole(vec![W::try_from(*number).ok()?; rows]), 1),
                Do::Real(number) => (Numbers::Real(vec![*number; rows]), 1),
                Do::Call(Function::Separation) => {
                    let places = waiting.split_off(waiting.len().checked_sub(4)?);
                    let count = places.iter().fold(1, |count, (_, other)| common(count, *other));
                    let mut places = places.into_iter().map(|(place, has)| place.spread(has, count).real());
                    let found = separation(places.next()?, &places.next()?, &places.next()?, &places.next()?);
                    (found, count)
                }
                Do::Call(function) if function.takes() == 2 => {
                    let ((second, other), (first, count)) = (waiting.pop()?, waiting.pop()?);
                    let both = common(count, other);
                    let found = two(*function, first.spread(count, both), second.spread(other, both))?;
                    (found, both)
                }
                Do::Call(function) => {
                    let (numbers, count) = waiting.pop()?;
                    if function.folds() {
                        (fold(*function, numbers, count, rows)?, 1)
                    } else {
                        (one(*function, numbers)?, count)
                    }
                }
            };
            waiting.push(numbers);
        }
        waiting.pop().map(|(numbers, _)| numbers)
    }

    /// How many rows it does at once.
    fn rows_at_once(&self) -> usize {
        (AT_ONCE / self.widest.max(1)).max(1)
    }
}

/// Integers of 64 bits, and of 128 for the few rows where those are too short.
trait Whole: Copy + Ord + TryFrom<i128> {
    const ZERO: Self;
    /// The result, and whether it has too many bits.
    fn add(self, other: Self) -> (Self, bool);
    fn subtract(self, other: Self) -> (Self, bool);
    fn multiply(self, other: Self) -> (Self, bool);
    /// 0 if the other one is 0.
    fn remainder(self, other: Self) -> Self;
    fn and(self, other: Self) -> Self;
    fn or(self, other: Self) -> Self;
    fn real(self) -> f64;
}

macro_rules! whole {
    ($type:ty) => {
        impl Whole for $type {
            const ZERO: $type = 0;

            #[inline(always)]
            fn add(self, other: $type) -> ($type, bool) {
                self.overflowing_add(other)
            }

            #[inline(always)]
            fn subtract(self, other: $type) -> ($type, bool) {
                self.overflowing_sub(other)
            }

            #[inline(always)]
            fn multiply(self, other: $type) -> ($type, bool) {
                self.overflowing_mul(other)
            }

            #[inline(always)]
            fn remainder(self, other: $type) -> $type {
                // The one that does not fit is that of a division by -1, which leaves nothing.
                self.checked_rem(other).unwrap_or(0)
            }

            #[inline(always)]
            fn and(self, other: $type) -> $type {
                self & other
            }

            #[inline(always)]
            fn or(self, other: $type) -> $type {
                self | other
            }

            #[inline(always)]
            fn real(self) -> f64 {
                self as f64
            }
        }
    };
}

whole!(i64);
whole!(i128);

/// One number for each of some rows.
enum Numbers<W> {
    /// Integers, and for each whether it is missing. Without the second list none is.
    Whole(Vec<W>, Option<Vec<bool>>),
    /// A missing one is not a number.
    Real(Vec<f64>),
}

impl<W: Whole> Numbers<W> {
    fn whole(numbers: Vec<W>) -> Numbers<W> {
        Numbers::Whole(numbers, None)
    }

    #[inline(always)]
    fn of(column: &Tested, values: &Array, from: usize, rows: usize) -> Option<Numbers<W>> {
        macro_rules! integers {
            ($type:ty) => {{
                let values = &values.numbers::<$type>()[from..from + rows];
                let mut are_short = true;
                let number = |&value: &$type| match W::try_from(value.into()) {
                    Ok(number) => number,
                    Err(_) => {
                        are_short = false;
                        W::ZERO
                    }
                };
                let numbers = values.iter().map(number).collect();
                // No row has a number that the type cannot hold.
                let missing = column.missing.and_then(|missing| <$type>::try_from(missing).ok());
                let missing = missing.map(|missing| values.iter().map(|&value| value == missing).collect());
                are_short.then_some(Numbers::Whole(numbers, missing))
            }};
        }
        match column.dtype {
            DType::Float32 => {
                let values = &values.numbers::<f32>()[from..from + rows];
                Some(Numbers::Real(values.iter().map(|&value| value.into()).collect()))
            }
            DType::Float64 => Some(Numbers::Real(values.numbers::<f64>()[from..from + rows].to_vec())),
            DType::Bool => {
                let values = &values.bytes()[from..from + rows];
                let numbers: Option<Vec<W>> = values.iter().map(|&value| W::try_from(value.into()).ok()).collect();
                numbers.map(Numbers::whole)
            }
            DType::UInt8 => integers!(u8),
            DType::Int8 => integers!(i8),
            DType::UInt16 => integers!(u16),
            DType::Int16 => integers!(i16),
            DType::UInt32 => integers!(u32),
            DType::Int32 => integers!(i32),
            DType::UInt64 => integers!(u64),
            DType::Int64 => integers!(i64),
            _ => None,
        }
    }

    /// The same for `count` values in each row, of which there are so many until now: that or 1.
    #[inline(always)]
    fn spread(self, has: usize, count: usize) -> Numbers<W> {
        fn each<T: Copy>(of: &[T], count: usize) -> Vec<T> {
            of.iter().flat_map(|&one| std::iter::repeat_n(one, count)).collect()
        }
        if has == count {
            return self;
        }
        match self {
            Numbers::Whole(numbers, missing) => {
                Numbers::Whole(each(&numbers, count), missing.map(|missing| each(&missing, count)))
            }
            Numbers::Real(numbers) => Numbers::Real(each(&numbers, count)),
        }
    }

    #[inline(always)]
    fn real(self) -> Vec<f64> {
        match self {
            Numbers::Real(numbers) => numbers,
            Numbers::Whole(numbers, None) => numbers.into_iter().map(W::real).collect(),
            Numbers::Whole(numbers, Some(missing)) => {
                let real = |(number, is_missing): (W, bool)| if is_missing { f64::NAN } else { number.real() };
                numbers.into_iter().zip(missing).map(real).collect()
            }
        }
    }
}

/// The rows where one of two numbers is missing.
#[inline(always)]
fn either(first: Option<Vec<bool>>, second: Option<Vec<bool>>) -> Option<Vec<bool>> {
    match (first, second) {
        (Some(mut first), Some(second)) => {
            first
                .iter_mut()
                .zip(second)
                .for_each(|(first, second)| *first |= second);
            Some(first)
        }
        (first, second) => first.or(second),
    }
}

/// What a function makes of two numbers in each row.
#[inline(always)]
fn two<W: Whole>(function: Function, first: Numbers<W>, second: Numbers<W>) -> Option<Numbers<W>> {
    let (mut first, second) = match (first, second) {
        (Numbers::Whole(first, missing), Numbers::Whole(second, also)) if function.keeps_integers() => {
            return two_whole(function, first, &second, either(missing, also));
        }
        (first, second) => (first.real(), second.real()),
    };
    macro_rules! each {
        ($make:expr) => {
            first
                .iter_mut()
                .zip(&second)
                .for_each(|(first, &second)| *first = $make(*first, second))
        };
    }
    match function {
        Function::Add => each!(|a, b| a + b),
        Function::Subtract => each!(|a, b| a - b),
        Function::Multiply => each!(|a, b| a * b),
        Function::Divide => each!(|a: f64, b| if b == 0.0 { f64::NAN } else { a / b }),
        Function::Remainder => each!(|a: f64, b| a % b),
        Function::Power => each!(power),
        Function::ArcTan2 => each!(f64::atan2),
        // A comparison with a missing one is never true.
        Function::Least => each!(|a: f64, b: f64| if a <= b {
            a
        } else if b < a {
            b
        } else {
            f64::NAN
        }),
        Function::Largest => each!(|a: f64, b: f64| if a >= b {
            a
        } else if b > a {
            b
        } else {
            f64::NAN
        }),
        _ => return None,
    }
    Some(Numbers::Real(first))
}

#[inline(always)]
fn power(number: f64, power: f64) -> f64 {
    if power == 2.0 {
        number * number
    } else if number.is_nan() || power.is_nan() || number == 0.0 && power < 0.0 {
        // The result would be 1 for a missing number to the power of 0, and infinite for a division by 0.
        f64::NAN
    } else {
        number.powf(power)
    }
}

#[inline(always)]
fn two_whole<W: Whole>(
    function: Function,
    mut first: Vec<W>,
    second: &[W],
    mut missing: Option<Vec<bool>>,
) -> Option<Numbers<W>> {
    let mut is_too_long = false;
    macro_rules! each {
        ($make:expr) => {
            for (first, &second) in first.iter_mut().zip(second) {
                let (number, is_long) = $make(*first, second);
                *first = number;
                is_too_long |= is_long;
            }
        };
    }
    match function {
        Function::Add => each!(W::add),
        Function::Subtract => each!(W::subtract),
        Function::Multiply => each!(W::multiply),
        Function::Remainder => {
            each!(|a: W, b| (a.remainder(b), false));
            if second.contains(&W::ZERO) {
                let by_zero = second.iter().map(|&number| number == W::ZERO).collect();
                missing = either(missing, Some(by_zero));
            }
        }
        Function::BitAnd => each!(|a: W, b| (a.and(b), false)),
        Function::BitOr => each!(|a: W, b| (a.or(b), false)),
        Function::Least => each!(|a: W, b| (a.min(b), false)),
        Function::Largest => each!(|a: W, b| (a.max(b), false)),
        _ => return None,
    }
    (!is_too_long).then_some(Numbers::Whole(first, missing))
}

/// What a function makes of the number of each row.
#[inline(always)]
fn one<W: Whole>(function: Function, numbers: Numbers<W>) -> Option<Numbers<W>> {
    let mut numbers = match numbers {
        Numbers::Whole(mut numbers, missing) if function.keeps_integers() => {
            let mut is_too_long = false;
            if matches!(function, Function::Negative | Function::Absolute) {
                for number in &mut numbers {
                    let (other, is_long) = W::ZERO.subtract(*number);
                    let stays = function == Function::Absolute && *number >= W::ZERO;
                    *number = if stays { *number } else { other };
                    is_too_long |= is_long & !stays;
                }
            }
            return (!is_too_long).then_some(Numbers::Whole(numbers, missing));
        }
        numbers => numbers.real(),
    };
    macro_rules! each {
        ($make:expr) => {
            numbers.iter_mut().for_each(|number| *number = $make(*number))
        };
    }
    let log = |number: f64, log: fn(f64) -> f64| if number > 0.0 { log(number) } else { f64::NAN };
    match function {
        Function::Negative => each!(|number: f64| -number),
        Function::Absolute => each!(f64::abs),
        Function::Root => each!(f64::sqrt),
        Function::Exp => each!(f64::exp),
        Function::Log => each!(|number| log(number, f64::ln)),
        Function::Log10 => each!(|number| log(number, f64::log10)),
        Function::Sin => each!(f64::sin),
        Function::Cos => each!(f64::cos),
        Function::Tan => each!(f64::tan),
        Function::ArcSin => each!(f64::asin),
        Function::ArcCos => each!(f64::acos),
        Function::ArcTan => each!(f64::atan),
        Function::Sinh => each!(f64::sinh),
        Function::Cosh => each!(f64::cosh),
        Function::Tanh => each!(f64::tanh),
        Function::Floor => each!(f64::floor),
        Function::Ceil => each!(f64::ceil),
        // The half of the last digit in front of 0.5 would make 1 of it if it were added.
        Function::Round => each!(|number: f64| {
            let below = number.floor();
            if number - below >= 0.5 { below + 1.0 } else { below }
        }),
        _ => return None,
    }
    Some(Numbers::Real(numbers))
}

/// What a function makes of the numbers of each cell that are there. It has none if all of them are missing.
#[inline(always)]
fn fold<W: Whole>(function: Function, numbers: Numbers<W>, count: usize, rows: usize) -> Option<Numbers<W>> {
    let numbers = match numbers {
        Numbers::Whole(numbers, missing) if function.keeps_integers() => {
            let (mut found, mut are_missing) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
            let mut is_too_long = false;
            for row in 0..rows {
                let cell = row * count..(row + 1) * count;
                let there = |at: &usize| missing.as_ref().is_none_or(|missing| !missing[*at]);
                let one = cell
                    .filter(there)
                    .map(|at| numbers[at])
                    .reduce(|all, number| match function {
                        Function::CellLeast => all.min(number),
                        Function::CellLargest => all.max(number),
                        _ => {
                            let (sum, is_long) = all.add(number);
                            is_too_long |= is_long;
                            sum
                        }
                    });
                are_missing.push(one.is_none());
                found.push(one.unwrap_or(W::ZERO));
            }
            return (!is_too_long).then_some(Numbers::Whole(found, Some(are_missing)));
        }
        numbers => numbers.real(),
    };
    let mut sorted = Vec::new();
    let one = |row: usize| {
        let cell = &numbers[row * count..(row + 1) * count];
        let mean = |numbers: &mut dyn Iterator<Item = f64>| {
            let (mut sum, mut there) = (0.0, 0);
            for number in numbers.filter(|number| !number.is_nan()) {
                sum += number;
                there += 1;
            }
            (if there == 0 { f64::NAN } else { sum / there as f64 }, there)
        };
        // Comparisons with a missing one are never true.
        let best = |is_better: fn(f64, f64) -> bool| {
            let pick = |best: f64, &number: &f64| {
                if best.is_nan() || is_better(number, best) {
                    number
                } else {
                    best
                }
            };
            cell.iter().fold(f64::NAN, pick)
        };
        match function {
            Function::CellLeast => best(|a, b| a < b),
            Function::CellLargest => best(|a, b| a > b),
            Function::Mean => mean(&mut cell.iter().copied()).0,
            Function::Median => {
                sorted.clear();
                sorted.extend(cell.iter().copied().filter(|number| !number.is_nan()));
                sorted.sort_unstable_by(f64::total_cmp);
                match sorted.len() {
                    0 => f64::NAN,
                    there if there % 2 == 1 => sorted[there / 2],
                    there => f64::midpoint(sorted[there / 2 - 1], sorted[there / 2]),
                }
            }
            Function::Deviation => {
                let (middle, _) = mean(&mut cell.iter().copied());
                let (square, there) = mean(&mut cell.iter().map(|number| (number - middle).powi(2)));
                // 0 / 0 for a single number.
                (square * there as f64 / (there as f64 - 1.0)).sqrt()
            }
            _ => {
                let is_empty = cell.iter().all(|number| number.is_nan());
                let there = cell.iter().filter(|number| !number.is_nan());
                if is_empty { f64::NAN } else { there.sum() }
            }
        }
    };
    Some(Numbers::Real((0..rows).map(one).collect()))
}

fn separation<W>(mut ra: Vec<f64>, dec: &[f64], other_ra: &[f64], other_dec: &[f64]) -> Numbers<W> {
    let others = dec.iter().zip(other_ra).zip(other_dec);
    for (ra, ((&dec, &other_ra), &other_dec)) in ra.iter_mut().zip(others) {
        let half = |difference: f64| (difference.to_radians() / 2.0).sin().powi(2);
        let across = half(other_ra - *ra) * dec.to_radians().cos() * other_dec.to_radians().cos();
        let part = half(other_dec - dec) + across;
        // It can be a little more than 1 on the other side of the sky. `min` would make 1 of a missing number.
        let part = if part > 1.0 { 1.0 } else { part };
        *ra = 2.0 * part.sqrt().atan2((1.0 - part).sqrt()).to_degrees();
    }
    Numbers::Real(ra)
}

/// Two formulas whose numbers are compared.
pub(super) struct Relation {
    pub left: Formula,
    pub op: Op,
    pub right: Formula,
    /// How many answers a row has.
    pub count: usize,
}

const TOO_LARGE: &str =
    "an integer in a formula of a condition has more than 128 bits; with '1.0 * ' in front, they are real numbers";

impl Relation {
    #[inline(always)]
    pub(super) fn answer(&self, columns: &[Tested], values: &[Array], out: &mut [u8]) -> Result<()> {
        if self.count == 0 {
            return Ok(());
        }
        let at_once = self.left.rows_at_once().min(self.right.rows_at_once());
        for (part, out) in out.chunks_mut(at_once * self.count).enumerate() {
            let from = part * at_once;
            self.answer_part::<i64>(columns, values, from, out)
                .or_else(|| self.answer_part::<i128>(columns, values, from, out))
                .ok_or_else(|| Error::Argument(TOO_LARGE.into()))?;
        }
        Ok(())
    }

    #[inline(always)]
    fn answer_part<W: Whole>(&self, columns: &[Tested], values: &[Array], from: usize, out: &mut [u8]) -> Option<()> {
        let numbers = |formula: &Formula| {
            let numbers = formula.numbers::<W>(columns, values, from, out.len() / self.count)?;
            Some(numbers.spread(formula.count, self.count))
        };
        let (left, right) = (numbers(&self.left)?, numbers(&self.right)?);
        match (left, right) {
            (Numbers::Whole(left, missing), Numbers::Whole(right, also)) => {
                compare(self.op, &left, &right, out, |_, _| false);
                if let Some(missing) = either(missing, also) {
                    let missing = out.iter_mut().zip(missing).filter(|(_, is_missing)| *is_missing);
                    missing.for_each(|(out, _)| *out = UNKNOWN);
                }
            }
            (left, right) => {
                compare(self.op, &left.real(), &right.real(), out, |a: f64, b: f64| {
                    a.is_nan() | b.is_nan()
                });
            }
        }
        Some(())
    }
}

#[inline(always)]
fn compare<T: Copy + PartialOrd>(op: Op, left: &[T], right: &[T], out: &mut [u8], is_unknown: impl Fn(T, T) -> bool) {
    macro_rules! each {
        ($holds:expr) => {
            for ((out, &left), &right) in out.iter_mut().zip(left).zip(right) {
                let answer = if $holds(left, right) { YES } else { NO };
                *out = if is_unknown(left, right) { UNKNOWN } else { answer };
            }
        };
    }
    match op {
        Op::Equal => each!(|a, b| a == b),
        Op::Different => each!(|a, b| a != b),
        Op::Less => each!(|a, b| a < b),
        Op::LessOrEqual => each!(|a, b| a <= b),
        Op::Greater => each!(|a, b| a > b),
        Op::GreaterOrEqual => each!(|a, b| a >= b),
    }
}

impl Formula {
    /// Yes for each row without a number, and no for the others.
    #[inline(always)]
    pub(super) fn find_missing(&self, columns: &[Tested], values: &[Array], out: &mut [u8]) -> Result<()> {
        if self.count == 0 {
            return Ok(());
        }
        let at_once = self.rows_at_once();
        for (part, out) in out.chunks_mut(at_once * self.count).enumerate() {
            let (from, rows) = (part * at_once, out.len() / self.count);
            let numbers = match self.numbers::<i64>(columns, values, from, rows) {
                Some(numbers) => Some(numbers.real()),
                None => self.numbers::<i128>(columns, values, from, rows).map(Numbers::real),
            };
            let numbers = numbers.ok_or_else(|| Error::Argument(TOO_LARGE.into()))?;
            for (out, number) in out.iter_mut().zip(numbers) {
                *out = if number.is_nan() { YES } else { NO };
            }
        }
        Ok(())
    }
}
