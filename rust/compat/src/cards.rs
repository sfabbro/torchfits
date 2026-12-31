//! One card of a header: from a name, a value and a comment to 80 bytes, and back.
//!
//! Text is bytes, because some headers hold bytes that are not ASCII, and none of them may change. A [`Card`] is what a
//! file holds. All functions here that read take its [`text`], which ends before the blanks that fill it up.

use std::borrow::Cow;
use std::fmt::Write;

use crate::errors::{Done, Fail, fail, fail_line, push, push_line};
use crate::{decimal, status};

pub type Card = [u8; 80];

/// The longest name, which only HIERARCH allows.
const LONGEST_NAME: usize = 74;
/// The longest value, with its quotes.
pub const LONGEST_VALUE: usize = 70;
/// The longest comment.
const LONGEST_COMMENT: usize = 72;
/// The cards that never have a value, whatever is in them.
const COMMENTARY: [&[u8]; 4] = [b"COMMENT ", b"HISTORY ", b"CONTINUE", b"        "];

/// The text of a card, without the blanks at its end. As a C string, it ends at a 0.
pub fn text(card: &Card) -> &[u8] {
    let text = without_blanks_at_end(card);
    // Looking at all of them is faster than to stop at the first one.
    if text.iter().fold(true, |good, &c| good & (c != 0)) {
        return text;
    }
    &text[..position(text, b"\0").unwrap_or(text.len())]
}

/// The name of a card. It is longer than 8 characters after HIERARCH, and when the `=` stands further to the right.
pub fn name(text: &[u8]) -> &[u8] {
    if let Some(rest) = text.strip_prefix(b"HIERARCH ") {
        return position(rest, b"=").map_or(b"HIERARCH", |end| without_blanks(&rest[..end]));
    }
    let text = first(text, LONGEST_NAME);
    &text[..position(text, b" =").unwrap_or(text.len())]
}

/// The value and the comment of a card, as `ffpsvc` finds them. The value is as it is written, so a string has its
/// quotes, and it is empty when there is none.
pub fn parse(text: &[u8]) -> Done<(Vec<u8>, &[u8])> {
    split(text).map(|(value, comment)| (value.into_owned(), comment))
}

/// The same without a copy of the value, unless it is a string with quotes in it.
pub(crate) fn split(text: &[u8]) -> Done<(Cow<'_, [u8]>, &[u8])> {
    if text.len() > size_of::<Card>() {
        push("The card string starting with the chars below is too long:");
        return fail(status::BAD_KEYCHAR, &text[..20]);
    }
    let after_equals = || position(text, b"=").map(|equals| equals + 1);
    let start = if text.starts_with(b"HIERARCH ") {
        after_equals()
    } else if text.len() < 9 || text.starts_with(b"END     ") || COMMENTARY.contains(&first(text, 8)) {
        None
    } else if text[8..].starts_with(b"= ") {
        Some(10)
    } else {
        after_equals()
    };
    let Some(start) = start else {
        return Ok((Cow::default(), without_blanks_at_end(text.get(8..).unwrap_or_default())));
    };

    let rest = without_blanks_at_start(&text[start..]);
    let (value, rest) = match rest.first() {
        None => return Ok((Cow::default(), rest)),
        Some(b'/') => (Cow::default(), &rest[1..]),
        Some(b'\'') => {
            let (value, rest, closed) = quoted(rest);
            if !closed {
                push("This keyword string value has no closing quote:");
                push(text);
            }
            (value, rest)
        }
        Some(b'(') => match position(rest, b")") {
            Some(end) if end < LONGEST_VALUE => (rest[..=end].into(), &rest[end + 1..]),
            _ => {
                push("This complex keyword value has no closing ')' within range:");
                return fail(status::NO_QUOTE, text);
            }
        },
        Some(_) => {
            let (value, rest) = rest.split_at(position(rest, b" /").unwrap_or(rest.len()).min(LONGEST_VALUE));
            (value.into(), rest)
        }
    };

    let mut comment = without_blanks_at_start(rest);
    if let Some(rest) = comment.strip_prefix(b"/") {
        comment = rest.strip_prefix(b" ").unwrap_or(rest);
    }
    Ok((value, without_blanks_at_end(first(comment, LONGEST_COMMENT))))
}

/// A string with its quotes, what follows it, and whether it had a closing quote. It gets one in any case.
fn quoted(text: &[u8]) -> (Cow<'_, [u8]>, &[u8], bool) {
    if let Some(length) = simple_string(text) {
        return (text[..length].into(), &text[length..], true);
    }
    let mut value = vec![b'\''];
    let mut at = 1;
    while at < text.len() && value.len() < LONGEST_VALUE {
        value.push(text[at]);
        if text[at] == b'\'' {
            if text.get(at + 1) != Some(&b'\'') {
                return (value.into(), &text[at + 1..], true);
            }
            value.push(b'\'');
            at += 1;
        }
        at += 1;
    }
    value.truncate(LONGEST_VALUE - 1);
    value.push(b'\'');
    (value.into(), &text[at..], false)
}

/// The length of a string with its quotes, if there is no quote in it.
fn simple_string(text: &[u8]) -> Option<usize> {
    let length = 2 + text.strip_prefix(b"'")?.iter().position(|&c| c == b'\'')?;
    (length <= LONGEST_VALUE && text.get(length) != Some(&b'\'')).then_some(length)
}

/// Whether the rest of the cards could do without this one: it is a usual one with a value, and nothing in it needs a
/// warning.
pub fn is_usual(card: &Card) -> bool {
    let value = without_blanks_at_start(&card[10..]);
    !matches!(card[0], b' ' | b'=')
        && &card[8..10] == b"= "
        && card.iter().fold(true, |good, c| good & (b' '..=b'~').contains(c))
        && match value.first() {
            Some(b'(') => false,
            Some(b'\'') => simple_string(value).is_some(),
            _ => true,
        }
}

/// What a value is written as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    Text = b'C',
    Logical = b'L',
    Complex = b'X',
    Real = b'F',
    /// Also what is nothing else.
    Integer = b'I',
}

/// Tell from its first characters what a value is, as `ffdtyp` does. Whether it is a good one does not matter.
pub fn kind(value: &[u8]) -> Done<Kind> {
    match value.first() {
        None => Err(Fail(status::VALUE_UNDEFINED)),
        Some(b'\'') => Ok(Kind::Text),
        Some(b'T' | b'F') => Ok(Kind::Logical),
        Some(b'(') => Ok(Kind::Complex),
        _ if position(value, b".ED").is_some() => Ok(Kind::Real),
        _ => Ok(Kind::Integer),
    }
}

/// A value as an integer, whatever it is written as (`ffc2j`).
pub fn integer(value: &[u8]) -> Done<i64> {
    let limits = i64::MIN as f64..=i64::MAX as f64;
    converted(
        value,
        "ffc2j evaluating string as a long integer",
        whole_i64,
        limits,
        |number| number as i64,
    )
}

/// A value as an integer without a sign, whatever it is written as (`ffc2uj`). One with a minus wraps around.
pub fn unsigned(value: &[u8]) -> Done<u64> {
    let limits = -0.49..=u64::MAX as f64;
    converted(
        value,
        "ffc2j evaluating string as a long integer",
        whole_u64,
        limits,
        |number| number as u64,
    )
}

fn converted<T: From<bool>>(
    value: &[u8],
    what: &str,
    whole: fn(&[u8]) -> Done<T>,
    limits: std::ops::RangeInclusive<f64>,
    truncate: fn(f64) -> T,
) -> Done<T> {
    let fit = |number| {
        if limits.contains(&number) {
            Ok(truncate(number))
        } else {
            Err(Fail(status::NUM_OVERFLOW))
        }
    };
    explained(value, what, |kind| match kind {
        Kind::Integer => whole(value),
        Kind::Real => {
            let (number, done) = number(value, false);
            let fitted = fit(number)?;
            done.map(|()| fitted)
        }
        Kind::Text => fit(real_f64(&string(value)?)?),
        Kind::Logical => Ok(T::from(value[0] == b'T')),
        Kind::Complex => Err(Fail(status::BAD_INTKEY)),
    })
}

/// A value as a logical, whatever it is written as (`ffc2l`). Numbers are true unless they are 0.
pub fn logical(value: &[u8]) -> Done<bool> {
    explained(value, "ffc2l evaluating string as a logical", |kind| match kind {
        Kind::Integer => Ok(whole_long(value)? != 0),
        Kind::Real => Ok(real_f64(value)? != 0.0),
        Kind::Logical => Ok(value[0] == b'T'),
        Kind::Text | Kind::Complex => {
            let _ = string(value); // for its messages
            Err(Fail(status::BAD_LOGICALKEY))
        }
    })
}

/// A value as a real number, whatever it is written as (`ffc2d`).
pub fn real(value: &[u8]) -> Done<f64> {
    explained(value, "ffc2d evaluating string as a double", |kind| match kind {
        Kind::Integer | Kind::Real => real_f64(value),
        Kind::Text => real_f64(&string(value)?),
        Kind::Logical => Ok(f64::from(value[0] == b'T')),
        Kind::Complex => Err(Fail(status::BAD_DOUBLEKEY)),
    })
}

/// A value as a real number of 4 bytes, whatever it is written as (`ffc2r`).
pub fn real32(value: &[u8]) -> Done<f32> {
    explained(value, "ffc2r evaluating string as a float", |kind| match kind {
        Kind::Integer | Kind::Real => real_f32(value),
        Kind::Text => real_f32(&string(value)?),
        Kind::Logical => Ok(f32::from(value[0] == b'T')),
        Kind::Complex => Err(Fail(status::BAD_FLOATKEY)),
    })
}

/// Convert a value of any kind, and say in a message which one when that fails.
fn explained<T>(value: &[u8], what: &str, convert: impl FnOnce(Kind) -> Done<T>) -> Done<T> {
    let kind = kind(value)?;
    convert(kind).inspect_err(|_| {
        let message = format!("Error in {what}: ");
        let shown = first(value, 30.min(80 - message.len()));
        push([message.as_bytes(), shown].concat());
    })
}

/// A string without its quotes and without the blanks at its end (`ffc2s`). A value without quotes stays as it is.
pub fn string(value: &[u8]) -> Done<Vec<u8>> {
    unquoted(value).map(Cow::into_owned)
}

/// The same without a copy, unless there are quotes in it.
pub(crate) fn unquoted(value: &[u8]) -> Done<Cow<'_, [u8]>> {
    if value.is_empty() {
        return Err(Fail(status::VALUE_UNDEFINED));
    }
    let Some(mut rest) = value.strip_prefix(b"'") else {
        return Ok(value.into());
    };
    if let Some(length) = simple_string(value) {
        return Ok(without_blanks_at_end(&value[1..length - 1]).into());
    }
    let mut text = Vec::with_capacity(rest.len());
    while let Some(quote) = position(rest, b"'") {
        text.extend(&rest[..quote]);
        rest = &rest[quote + 1..];
        if !rest.starts_with(b"'") {
            text.truncate(without_blanks_at_end(&text).len());
            return Ok(text.into());
        }
        text.push(b'\'');
        rest = &rest[1..];
    }
    push("This string value has no closing quote (ffc2s):");
    fail(status::NO_QUOTE, value)
}

/// Read an integer, and nothing else (`ffc2jj`).
pub fn whole_i64(text: &[u8]) -> Done<i64> {
    whole(text, "ffc2jj converting string to longlong int", 23, signed)
}

/// The same with the other message of `ffc2ii`.
pub fn whole_long(text: &[u8]) -> Done<i64> {
    whole(text, "ffc2ii converting string to long int", 25, signed)
}

/// Read an integer without a sign (`ffc2ujj`). One with a minus wraps around, as in C.
pub fn whole_u64(text: &[u8]) -> Done<u64> {
    whole(
        text,
        "ffc2ujj converting string to unsigned longlong int",
        23,
        |negative, size| Some(if negative { size.wrapping_neg() } else { size }),
    )
}

pub(crate) fn signed(negative: bool, size: u64) -> Option<i64> {
    if negative {
        0i64.checked_sub_unsigned(size)
    } else {
        size.try_into().ok()
    }
}

/// Read an integer. After a blank, there may be anything.
fn whole<T>(text: &[u8], what: &str, shown: usize, fit: impl FnOnce(bool, u64) -> Option<T>) -> Done<T> {
    let (negative, size, after) = leading_integer(text);
    let Some(number) = size.and_then(|size| fit(negative, size)) else {
        let message = [format!("Range Error in {what}: ").as_bytes(), first(text, shown)].concat();
        return fail(status::NUM_OVERFLOW, message);
    };
    if after.first().is_some_and(|&next| next != b' ') {
        Err(Fail(status::BAD_C2I))
    } else {
        Ok(number)
    }
}

/// The integer that a text begins with, as C's `strtol` reads it: whether it has a minus, its size, unless that is too
/// large, and what comes after it. That is the whole text when there is no integer.
pub(crate) fn leading_integer(text: &[u8]) -> (bool, Option<u64>, &[u8]) {
    let (negative, rest) = sign(text);
    let digits = count_digits(rest);
    if digits == 0 {
        return (false, Some(0), text);
    }
    let size = rest[..digits].iter().try_fold(0u64, |size, digit| {
        size.checked_mul(10)?.checked_add(u64::from(digit - b'0'))
    });
    (negative, size, &rest[digits..])
}

/// The integer that a text begins with, or the one closest to it that there is (`strtol`).
pub fn whole_part(text: &[u8]) -> i64 {
    let (negative, size, _) = leading_integer(text);
    let limit = if negative { i64::MIN } else { i64::MAX };
    size.and_then(|size| signed(negative, size)).unwrap_or(limit)
}

/// Whether a text is a number and nothing else, whatever its size.
pub fn is_number(text: &[u8]) -> bool {
    leading_number(text).1.is_empty()
}

/// Read a number, and nothing else (`ffc2dd`).
pub fn real_f64(text: &[u8]) -> Done<f64> {
    let (number, done) = number(text, false);
    done.map(|()| number)
}

/// Read a number that has to fit into 4 bytes, and nothing else (`ffc2rr`).
pub fn real_f32(text: &[u8]) -> Done<f32> {
    let (number, done) = number(text, true);
    done.map(|()| number as f32)
}

/// Read a number as far as it goes, and say what is wrong with it. The exponent may begin with `D`.
pub fn number(text: &[u8], single: bool) -> (f64, Done) {
    let (what, error) = if single {
        ("float", status::BAD_C2F)
    } else {
        ("double", status::BAD_C2D)
    };
    let function = if single { "ffc2rr" } else { "ffc2dd" };
    let mut with_e = text.to_vec();
    if let Some(d) = position(text, b"D") {
        if text.len() > 72 {
            return (
                0.0,
                fail(error, format!("Error: Invalid string to {what} in {function}")),
            );
        }
        with_e[d] = b'E';
    }
    let message = [
        format!("Error in {function} converting string to {what}: ").as_bytes(),
        first(text, 30),
    ]
    .concat();
    let (mut number, after, mut fits) = leading_number(&with_e);
    if single {
        number = f64::from(number as f32);
    }
    fits &= number.is_finite();
    let mut done = Ok(());
    if after.first().is_some_and(|&next| next != b' ') {
        done = fail(error, &message);
    }
    if !fits {
        (number, done) = (0.0, fail(status::NUM_OVERFLOW, &message));
    }
    (number, done)
}

/// The number that a text begins with, what comes after it, and whether a double can hold it, as C's `strtod` says it.
/// The only difference: hexadecimal numbers are not numbers here.
fn leading_number(text: &[u8]) -> (f64, &[u8], bool) {
    let (negative, rest) = sign(text);
    for (word, value) in [("infinity", f64::INFINITY), ("inf", f64::INFINITY), ("nan", f64::NAN)] {
        if first(rest, word.len()).eq_ignore_ascii_case(word.as_bytes()) {
            return (value, &rest[word.len()..], true);
        }
    }
    let mut end = count_digits(rest);
    if rest.get(end) == Some(&b'.') {
        let decimals = count_digits(&rest[end + 1..]);
        if end + decimals > 0 {
            end += 1 + decimals;
        }
    }
    if end == 0 {
        return (0.0, text, true);
    }
    let is_zero = rest[..end].iter().all(|digit| b"0.".contains(digit));
    if let Some(b'e' | b'E') = rest.get(end) {
        let signs = usize::from(matches!(rest.get(end + 1), Some(b'+' | b'-')));
        let digits = count_digits(&rest[end + 1 + signs..]);
        if digits > 0 {
            end += 1 + signs + digits;
        }
    }
    let digits = str::from_utf8(&rest[..end]).unwrap_or_default();
    let number: f64 = digits.parse().unwrap_or_default();
    // Below the smallest normal number, digits get lost, and C calls that an error too.
    let fits = is_zero || number >= f64::MIN_POSITIVE;
    (if negative { -number } else { number }, &rest[end..], fits)
}

/// Skip white space and a sign, and tell whether that is a minus.
fn sign(text: &[u8]) -> (bool, &[u8]) {
    let start = text
        .iter()
        .position(|c| !matches!(c, b' ' | 9..=13))
        .unwrap_or(text.len());
    let rest = &text[start..];
    (
        rest.starts_with(b"-"),
        rest.strip_prefix(b"-").or(rest.strip_prefix(b"+")).unwrap_or(rest),
    )
}

fn count_digits(text: &[u8]) -> usize {
    text.iter().take_while(|c| c.is_ascii_digit()).count()
}

/// Write a card as `ffmkky` does: `value` as it is, so a string needs its quotes, and as much of the comment as fits. A
/// name that is too long for the standard, or has other characters, comes after HIERARCH. There are no blanks at the
/// end, and [`legal`] makes a [`Card`] of it.
pub fn make(name: &[u8], value: &[u8], comment: &[u8]) -> Done<Vec<u8>> {
    let asked = name;
    let name = without_blanks_at_end(first(without_blanks_at_start(name), LONGEST_NAME));
    if name.contains(&b'=') {
        push("Illegal keyword name; contains an equals sign (=)");
        return fail(status::BAD_KEYCHAR, name);
    }
    let mut unusual = false;
    let mut card = Vec::with_capacity(size_of::<Card>());
    if name.len() <= 8 && is_standard(name) {
        card.extend(name);
        card.resize(8, b' ');
        card.extend(b"= ");
    } else {
        if !name.starts_with(b"HIERARCH ") && !name.starts_with(b"hierarch ") {
            if name.len() + 11 > size_of::<Card>() {
                push("The following keyword is too long to fit on a card:");
                return fail(status::BAD_KEYCHAR, asked);
            }
            card.extend(b"HIERARCH ");
            let words = || name.split(|&c| c == b' ').filter(|word| !word.is_empty());
            unusual = words().count() == 1 || !words().all(is_standard);
        }
        card.extend(name);
        let tight = card.len() + 3 + value.len() > size_of::<Card>();
        card.extend(if tight { b"= ".as_slice() } else { b" = " });
    }

    let is_string = value.starts_with(b"'");
    if value.is_empty() {
        if card.len() == 10 {
            card[8] = b' ';
            card.extend(first(comment, 70));
        }
    } else if (is_string && card.len() > 77) || (!is_string && card.len() + value.len() > size_of::<Card>()) {
        push("The following keyword + value is too long to fit on a card:");
        push(asked);
        return fail(status::BAD_KEYCHAR, value);
    } else {
        if !is_string {
            card.resize(card.len().max(30usize.saturating_sub(value.len())), b' ');
        }
        card.extend(value);
        if is_string && card.len() >= size_of::<Card>() {
            card.truncate(79);
            card.push(b'\'');
        }
        if !comment.is_empty() && card.len() < 77 {
            card.resize(card.len().max(30), b' ');
            card.extend(b" / ");
            card.extend(first(comment, size_of::<Card>() - card.len()));
        }
    }
    if unusual {
        push("Warning: the following keyword does not conform to the HIERARCH convention");
        push(&card);
    }
    Ok(card)
}

/// Whether a name of up to 8 characters needs no HIERARCH. Small letters are fine, and become capitals in the file.
pub(crate) fn is_standard(name: &[u8]) -> bool {
    without_blanks_at_end(first(name, 8))
        .iter()
        .all(|c| c.is_ascii_alphanumeric() || b"-_".contains(c))
}

/// The name of the keyword number `number` of an array, such as TFORM12.
pub fn numbered(root: &[u8], number: i32) -> Done<Vec<u8>> {
    let name = [without_blanks_at_end(root), number.to_string().as_bytes()].concat();
    if root.is_empty() || number < 0 || name.len() > 8 {
        Err(Fail(status::BAD_INDEX_KEY))
    } else {
        Ok(name)
    }
}

/// Make the card that gets into a file, as `ffprec` and `ffikey` do: with capitals in its name, blanks at its end, and
/// blanks instead of all that is not printable ASCII.
pub fn legal(text: &[u8]) -> Done<Card> {
    let card = known(text);
    check_name(&card).map(|()| card)
}

/// The same for a card that comes from another file, whatever characters are in its name. CFITSIO does not copy an image
/// with a keyword such as `IRAF-B/P`.
pub fn known(text: &[u8]) -> Card {
    let card = printable(text);
    let is_commentary = COMMENTARY.iter().any(|name| card[..8].eq_ignore_ascii_case(name));
    with_capitals(card, is_commentary)
}

/// The same for a card that takes the place of another one, as `ffmkey` does. It takes a comment with `=` in it for a
/// keyword, and writes everything before that in capitals.
pub fn legal_again(text: &[u8]) -> Done<Card> {
    let card = with_capitals(printable(text), false);
    check_name(&card).map(|()| card)
}

/// Write the name of a card in capitals. It ends before the first `=`, but for a comment that can have one.
fn with_capitals(mut card: Card, is_commentary: bool) -> Card {
    let end = position(&card, b"=").filter(|_| !is_commentary).unwrap_or(8);
    card[..end].make_ascii_uppercase();
    card
}

/// A card of printable ASCII, with blanks in place of everything else.
fn printable(text: &[u8]) -> Card {
    let mut card = [b' '; size_of::<Card>()];
    let text = first(text, card.len());
    card[..text.len()].copy_from_slice(text);
    let is_good = |c: &u8| matches!(c, b' '..=b'~');
    // Looking at all of them is faster than to stop at the first one.
    if !card.iter().fold(true, |good, c| good & is_good(c)) {
        // A C string ends at a 0.
        let end = position(&card, b"\0").unwrap_or(card.len());
        card[end..].fill(b' ');
        card.iter_mut().filter(|c| !is_good(c)).for_each(|c| *c = b' ');
    }
    card
}

/// Check the name in the first 8 characters of a card as `fftkey` does: capitals, digits, `-` and `_`, and blanks at
/// the end.
pub fn check_name(text: &[u8]) -> Done {
    let name = first(text, 8);
    let used = without_blanks_at_end(name);
    let is_good = |c: &u8| matches!(c, b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'_');
    let Some(bad) = used.iter().position(|c| !is_good(c)) else {
        return Ok(());
    };
    // A blank is wrong only because of what comes after it, unless that is wrong itself.
    let next = used[bad..]
        .iter()
        .position(|&c| c != b' ')
        .map_or(bad, |blanks| bad + blanks);
    if is_good(&used[next]) {
        let message = [b"Keyword name contains embedded space(s): ", name].concat();
        return fail(status::BAD_KEYCHAR, message);
    }
    push(
        [
            format!("Character {} in this keyword is illegal: ", next + 1).as_bytes(),
            name,
        ]
        .concat(),
    );
    if used[next] == b'\t' {
        push(" (This an ASCII TAB (9) character).");
    }
    Err(Fail(status::BAD_KEYCHAR))
}

/// Check that the characters from the ninth on are printable ASCII, as `fftrec` does.
pub fn check_text(text: &[u8]) -> Done {
    let Some(at) = (8..text.len()).find(|&at| !matches!(text[at], b' '..=b'~')) else {
        return Ok(());
    };
    let name = match text[at] {
        9 => " (TAB char.)",
        10 => " (Line Feed char.)",
        11 => " (Vertical Tab)",
        12 => " (Form Feed char.)",
        13 => " (Carriage Return)",
        27 => " (Escape char.)",
        127 => " (Delete char.)",
        _ => "",
    };
    // C has a sign in its characters.
    let code = i32::from(text[at] as i8);
    push_line(format!(
        "Character {} in this keyword is illegal. Hex Value = {code:X}{name}",
        at + 1
    ));
    fail_line(status::BAD_KEYCHAR, text)
}

/// Put a string into quotes, as `ffs2c` does: at most 68 characters, quotes in it doubled, and filled up with blanks to
/// 8 characters.
pub fn quote(text: &[u8]) -> Vec<u8> {
    let mut value = quote_tightly(text);
    if value.len() < 10 {
        value.pop();
        value.resize(9, b' ');
        value.push(b'\'');
    }
    value
}

/// The same without the blanks (`ffs2c_nopad`).
pub fn quote_tightly(text: &[u8]) -> Vec<u8> {
    let text = first(text, 68);
    let mut value = Vec::with_capacity(LONGEST_VALUE + 1);
    value.push(b'\'');
    if !text.contains(&b'\'') {
        value.extend_from_slice(text);
        value.push(b'\'');
        return value;
    }
    for &c in text {
        if value.len() >= 69 {
            break;
        }
        value.push(c);
        if c == b'\'' {
            value.push(c);
        }
    }
    // A pair of quotes that does not fit loses its second one, which then closes the string.
    if value.len() == 70 {
        value.pop();
    } else {
        value.push(b'\'');
    }
    value
}

/// Write a number for a card, as `ffd2e` does: with an exponent and so many decimals, or in the shortest way with at
/// most `-decimals` digits.
pub fn from_f64(number: f64, decimals: i32) -> Done<Vec<u8>> {
    from_real(number, decimals, "Error in ffd2e: double value is a NaN or INDEF")
}

/// The same with as many digits as it takes to give the number back. Most numbers need no more than 15, and none needs
/// more than 17.
pub fn exactly(number: f64) -> Done<Vec<u8>> {
    let text = from_f64(number, -15)?;
    if str::from_utf8(&text).is_ok_and(|text| text.parse() == Ok(number)) {
        return Ok(text);
    }
    from_f64(number, -17)
}

/// The same as [`from_f64`] for a number of 4 bytes (`ffr2e`).
pub fn from_f32(number: f32, decimals: i32) -> Done<Vec<u8>> {
    from_real(number.into(), decimals, "Error in ffr2e: float value is a NaN or INDEF")
}

fn from_real(number: f64, decimals: i32, message: &str) -> Done<Vec<u8>> {
    if !number.is_finite() {
        return fail(status::BAD_F2C, message);
    }
    let digits = decimals.unsigned_abs() as usize;
    let mut text = String::with_capacity(32);
    printf(&mut text, number, if decimals < 0 { b'G' } else { b'E' }, digits);
    if decimals < 0 && !text.contains('.') {
        // It has to look like a real number, not like an integer.
        if text.contains('E') {
            printf(&mut text, number, b'E', 1);
        } else if text.len() < LONGEST_VALUE {
            text.push('.');
        }
    }
    text.truncate(LONGEST_VALUE);
    Ok(text.into_bytes())
}

/// Write a number as C does with `%.{digits}` and the letter `f`, `E` or `G`, in the place of what is in `text`.
pub fn printf(text: &mut String, number: f64, letter: u8, digits: usize) {
    text.clear();
    if !number.is_finite() {
        text.push_str(if number.is_sign_negative() { "-" } else { "" });
        text.push_str(if number.is_nan() { "nan" } else { "inf" });
        if letter != b'f' {
            text.make_ascii_uppercase();
        }
        return;
    }
    let digits = digits.min(1100); // no double has more, and only zeros follow
    // Writing to a string cannot fail.
    let _ = match letter {
        // Most numbers without decimals are integers, which is much faster. Only they do not know -0.
        b'f' if digits == 0 && number as i32 as f64 == number && number != 0.0 => write!(text, "{}", number as i32),
        b'f' => match decimal::scaled(number, digits as i32).filter(|_| digits < 20) {
            Some(scaled) => {
                text.push_str(if number.is_sign_negative() { "-" } else { "" });
                decimal::push(text, scaled, digits + 1);
                if digits > 0 {
                    text.insert(text.len() - digits, '.');
                }
                Ok(())
            }
            None => write!(text, "{number:.digits$}"),
        },
        b'E' => {
            let exponent = with_exponent(text, number, digits);
            push_exponent(text, exponent);
            Ok(())
        }
        _ => {
            let digits = digits.max(1);
            let exponent = with_exponent(text, number, digits - 1);
            let decimals = digits as i32 - 1 - exponent;
            let is_short = exponent >= -4 && decimals >= 0;
            if is_short {
                printf(text, number, b'f', decimals as usize);
            }
            if text.contains('.') {
                text.truncate(text.trim_end_matches('0').trim_end_matches('.').len());
            }
            if is_short {
                return;
            }
            push_exponent(text, exponent);
            Ok(())
        }
    };
}

fn push_exponent(text: &mut String, exponent: i32) {
    text.push_str(if exponent < 0 { "E-" } else { "E+" });
    decimal::push(text, exponent.unsigned_abs().into(), 2);
}

/// Write a number as `1.23`, and return the exponent that belongs to it.
fn with_exponent(text: &mut String, number: f64, decimals: usize) -> i32 {
    if number != 0.0
        && let Some((digits, exponent)) = decimal::digits(number, decimals + 1)
    {
        text.push_str(if number.is_sign_negative() { "-" } else { "" });
        let start = text.len();
        decimal::push(text, digits, 0);
        if decimals > 0 {
            text.insert(start + 1, '.');
        }
        return exponent;
    }
    let _ = write!(text, "{number:.decimals$e}");
    let end = text.rfind('e').unwrap_or(text.len());
    let exponent = text.get(end + 1..).and_then(|exponent| exponent.parse().ok());
    text.truncate(end);
    exponent.unwrap_or(0)
}

/// Where the first of some characters is.
fn position(text: &[u8], characters: &[u8]) -> Option<usize> {
    text.iter().position(|c| characters.contains(c))
}

/// The first `most` bytes, or all.
fn first(text: &[u8], most: usize) -> &[u8] {
    &text[..text.len().min(most)]
}

pub fn without_blanks_at_end(mut text: &[u8]) -> &[u8] {
    while let Some((rest, b"        ")) = text.split_last_chunk::<8>() {
        text = rest;
    }
    &text[..text.iter().rposition(|&c| c != b' ').map_or(0, |last| last + 1)]
}

pub fn without_blanks_at_start(text: &[u8]) -> &[u8] {
    &text[text.iter().position(|&c| c != b' ').unwrap_or(text.len())..]
}

fn without_blanks(text: &[u8]) -> &[u8] {
    without_blanks_at_end(without_blanks_at_start(text))
}
