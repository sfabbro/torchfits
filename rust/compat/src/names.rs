//! What a file name asks for.
//!
//! `file.fits[2]`, `file.fits+2`, `file.fits[SCI,1]` and `file.fits[1:100,1:200]` mean what they mean in CFITSIO. What
//! else CFITSIO finds in names, such as rows that an expression selects, ends with an error.

use std::ffi::c_int;

use crate::cards::{leading_integer, signed, without_blanks_at_end};
use crate::errors::{Done, Fail, fail, push};
use crate::file::ANY_HDU;
use crate::status::{FILE_NOT_CREATED, FILE_NOT_OPENED, NO_MATCHING_DRIVER, URL_PARSE_ERROR};
use crate::structure::{ASCII_TBL, BINARY_TBL, IMAGE_HDU};

/// The longest name of a file.
const LONGEST: usize = 1024;
/// The longest name of an HDU.
const LONGEST_EXTENSION: usize = 70;
/// The longest `scheme://`.
const LONGEST_SCHEME: usize = 19;
const DISK: &[u8] = b"file://";
const NO_BRACKET: &str = "input file URL is missing closing bracket ']'";

/// A file to open.
pub struct Existing {
    /// As the caller wrote it, but without blanks before it.
    pub name: Vec<u8>,
    pub path: Vec<u8>,
    pub extension: Option<Extension>,
    /// Whether a copy, which a section makes, holds only this HDU.
    pub is_alone: bool,
    /// A part of the image, without the brackets.
    pub section: Option<Vec<u8>>,
}

/// An HDU that a name asks for.
#[derive(Debug, PartialEq, Eq)]
pub enum Extension {
    /// Counted from 0.
    Number(c_int),
    Name {
        kind: c_int,
        name: Vec<u8>,
        version: c_int,
    },
}

/// A file to create.
pub struct New {
    /// As the caller wrote it, but without blanks and `!` before it.
    pub name: Vec<u8>,
    pub path: Vec<u8>,
    /// Whether it may replace another one.
    pub replaces: bool,
    /// Whether it is packed with gzip when it is closed.
    pub is_packed: bool,
}

impl Existing {
    /// A name of a file and nothing else (`ffdkopn`).
    pub fn literal(name: &[u8]) -> Done<Existing> {
        let name = without_blanks(name);
        if name.is_empty() {
            return fail(FILE_NOT_OPENED, "Name of file to open is blank. (ffopen)");
        }
        if name.len() > LONGEST {
            return fail(FILE_NOT_OPENED, "Name of file to open is too long. (ffopen)");
        }
        Ok(Existing {
            name: name.to_vec(),
            path: name.to_vec(),
            extension: None,
            is_alone: false,
            section: None,
        })
    }

    /// A name that can ask for an HDU and a section (`ffopen`).
    pub fn parse(name: &[u8]) -> Done<Existing> {
        let name = without_blanks(name);
        if name.is_empty() {
            return fail(FILE_NOT_OPENED, "Name of file to open is blank. (ffopen)");
        }
        let parts = split(name).inspect_err(|_| {
            push("could not parse the input filename: (ffopen)");
            push(name);
        })?;
        let extension = parts.extension.strip_suffix(b"#");
        let is_alone = extension.is_some();
        let extension = extension.unwrap_or(parts.extension);
        let extension = if extension.is_empty() {
            None
        } else {
            Some(parse_extension(extension)?)
        };
        if parts.scheme != DISK {
            push("could not find driver for this file: (ffopen)");
            push(parts.scheme);
            return fail(NO_MATCHING_DRIVER, name);
        }
        Ok(Existing {
            name: name.to_vec(),
            path: parts.path.to_vec(),
            extension,
            is_alone,
            section: (!parts.section.is_empty()).then(|| parts.section.to_vec()),
        })
    }
}

impl New {
    /// A name of a file and nothing else (`ffdkinit`).
    pub fn literal(name: &[u8]) -> Done<New> {
        let name = without_blanks(name);
        if name.is_empty() {
            return fail(FILE_NOT_CREATED, "Name of file to create is blank. (ffinit)");
        }
        if name.len() > LONGEST {
            return fail(FILE_NOT_CREATED, "Filename is too long. (ffinit)");
        }
        Ok(New {
            name: name.to_vec(),
            path: name.to_vec(),
            replaces: false,
            is_packed: false,
        })
    }

    /// A name with `!` before it when it may replace a file, and `.gz` behind it when it has to be packed (`ffinit`).
    pub fn parse(name: &[u8]) -> Done<New> {
        let name = without_blanks(name);
        if name.is_empty() {
            return fail(FILE_NOT_CREATED, "Name of file to create is blank. (ffinit)");
        }
        let new = name.strip_prefix(b"!");
        let (name, replaces) = (new.unwrap_or(name), new.is_some());
        let path = without_blanks(name);
        let (scheme, path) = match find(path, b"://") {
            Some(end) => path.split_at(end + 3),
            None if matches!(path, b"-" | b"stdout" | b"STDOUT") => (&b"stdout://"[..], path),
            None => (DISK, path),
        };
        let has_more = path.iter().any(|c| b"([".contains(c));
        if has_more || path.len() > LONGEST || scheme.len() > LONGEST_SCHEME {
            if has_more {
                push("names of new files cannot ask for templates or compression here");
            }
            push("could not parse the output filename: (ffinit)");
            return fail(URL_PARSE_ERROR, name);
        }
        if scheme != DISK {
            push("could not find driver for this file: (ffinit)");
            return fail(NO_MATCHING_DRIVER, name);
        }
        let is_packed = find(path, b".gz").is_some_and(|at| matches!(path.get(at + 3), None | Some(b' ')));
        Ok(New {
            name: name.to_vec(),
            path: path.to_vec(),
            replaces,
            is_packed,
        })
    }
}

fn without_blanks(name: &[u8]) -> &[u8] {
    &name[blanks(name)..]
}

fn blanks(text: &[u8]) -> usize {
    text.iter().take_while(|&&c| c == b' ').count()
}

fn find(text: &[u8], what: &[u8]) -> Option<usize> {
    text.windows(what.len()).position(|part| part == what)
}

/// The parts of a name as they are written. Those that are not there are empty.
struct Parts<'a> {
    scheme: &'a [u8],
    path: &'a [u8],
    extension: &'a [u8],
    section: &'a [u8],
}

/// Take a name to pieces (`ffifile2`).
fn split(name: &[u8]) -> Done<Parts<'_>> {
    let (scheme, rest) = split_scheme(name)?;
    // Brackets at the very beginning and after a colon belong to the path.
    let from = match rest {
        [b'[', ..] => 1,
        _ => find(rest, b":[").map_or(0, |at| at + 2),
    };
    let bracket = position(rest, from, |c| c == b'[').unwrap_or(rest.len());
    if start_of_copy(rest, from).is_some_and(|at| at < bracket) {
        return fail(URL_PARSE_ERROR, "names cannot ask for a copy of the file here");
    }
    let (path, brackets) = rest.split_at(bracket);
    let mut path = without_blanks_at_end(path);
    if path.ends_with(b".imh") {
        return fail(URL_PARSE_ERROR, "IRAF images cannot be read here");
    }
    let mut extension = &b""[..];
    let mut section = brackets;
    let plus = path
        .iter()
        .rposition(|&c| c == b'+')
        .filter(|&at| at > 0 && path.len() - at < 7);
    if let Some(at) = plus.filter(|&at| path[at + 1..].iter().all(u8::is_ascii_digit)) {
        (path, extension) = (&path[..at], &path[at + 1..]);
    } else if let Some(text) = brackets.strip_prefix(b"[") {
        let Some(end) = text.iter().position(|&c| c == b']') else {
            return fail(URL_PARSE_ERROR, NO_BRACKET);
        };
        if !is_section(text) && !is_expression(&text[..end]) {
            (extension, section) = (&text[..end], &text[end + 1..]);
        }
    }
    if path.len() > LONGEST || extension.len() > LONGEST {
        return Err(Fail(URL_PARSE_ERROR));
    }
    let section = match without_blanks_at_end(section) {
        [] => &[],
        [b'[', inner @ .., b']'] if inner.iter().all(|c| b"0123456789:*,-+. ".contains(c)) => inner,
        other => {
            push("names can only ask for an HDU and a section of an image here, not for:");
            return fail(URL_PARSE_ERROR, other);
        }
    };
    Ok(Parts {
        scheme,
        path,
        extension,
        section,
    })
}

/// The driver that a name asks for, and the rest of the name.
fn split_scheme(name: &[u8]) -> Done<(&[u8], &[u8])> {
    if let [b'-', rest @ ..] = name
        && matches!(rest.first(), None | Some(b' ' | b'[' | b'('))
    {
        return Ok((b"stdin://", rest));
    }
    if let Some(end) = find(name, b"://")
        && !name[..end].contains(&b'(')
    {
        if end + 3 > LONGEST_SCHEME {
            return fail(URL_PARSE_ERROR, "Name of urltype is too long.");
        }
        return Ok(name.split_at(end + 3));
    }
    let short = [&b"file:"[..], b"ftp:", b"gsiftp:", b"http:", b"mem:", b"shmem:"];
    let scheme = short.into_iter().find(|scheme| name.starts_with(scheme));
    Ok(match scheme {
        None | Some(b"file:") => (DISK, &name[scheme.map_or(0, <[u8]>::len)..]),
        Some(scheme) => name.split_at(scheme.len()),
    })
}

fn position(text: &[u8], from: usize, what: impl Fn(u8) -> bool) -> Option<usize> {
    let found = text.get(from..)?.iter().position(|&c| what(c));
    found.map(|at| from + at)
}

/// Where parentheses begin with the name of a copy that CFITSIO would make. They end the name, or a bracket follows.
/// Others belong to the path.
fn start_of_copy(name: &[u8], from: usize) -> Option<usize> {
    let mut open = position(name, from, |c| c == b'(')?;
    let mut close = position(name, open, |c| c == b')');
    while let Some(at) = close {
        let next = position(name, at + 1, |c| c != b' ').unwrap_or(name.len());
        if matches!(name.get(next), None | Some(b'[')) {
            break;
        }
        open = position(name, open + 1, |c| c == b'(')?;
        close = position(name, next, |c| c == b')');
    }
    Some(open)
}

/// Whether brackets ask for a part of an image: a colon, a star or a minus come first, or after a number.
fn is_section(text: &[u8]) -> bool {
    let text = without_blanks(text);
    let digits = text.iter().take_while(|c| c.is_ascii_digit()).count();
    matches!(text.get(digits), Some(b':' | b'*' | b'-'))
}

/// Whether CFITSIO takes the text in brackets for an expression, a new column, a histogram or the like, instead of an
/// HDU.
fn is_expression(text: &[u8]) -> bool {
    let text = without_blanks(text);
    let starts = |word: &str| {
        text.get(..word.len())
            .is_some_and(|start| start.eq_ignore_ascii_case(word.as_bytes()))
    };
    if starts("gtifilter(") || starts("regfilter(") || starts("compress ") || text.eq_ignore_ascii_case(b"compress") {
        return true;
    }
    let end = text.iter().position(|c| b",; ".contains(c)).unwrap_or(text.len());
    let word = &text[..end];
    let has = |what: &[u8]| find(word, what).is_some();
    if has(b"=") || has(b">") || has(b"<") || has(b"||") || has(b"&&") || (word.starts_with(b"@") && has(b".")) {
        return true;
    }
    // What follows after blanks.
    let next = without_blanks(&text[end..])
        .first()
        .filter(|_| text.get(end) == Some(&b' '));
    let is_filter = starts("col ") || (end <= 4 && (starts("bin") || starts("pix"))) || starts("pix");
    next.is_some_and(|next| is_filter || b"=><|&!+-*/%".contains(next))
}

/// The HDU that a text in brackets asks for (`ffexts`).
fn parse_extension(text: &[u8]) -> Done<Extension> {
    let wrong = |message: &str| {
        push(message);
        fail(URL_PARSE_ERROR, text)
    };
    if text.contains(&b';') {
        return wrong("names cannot ask for an image in a table here:");
    }
    let rest = without_blanks(text);
    let digits = rest.iter().take_while(|c| c.is_ascii_digit()).count();
    if without_blanks(&rest[digits..]).is_empty()
        && let (_, Some(number), _) = leading_integer(rest)
    {
        return match c_int::try_from(number) {
            Ok(number @ 0..=99999) => Ok(Extension::Number(number)),
            _ => wrong("specified extension number is out of range:"),
        };
    }
    let (name, rest) = rest.split_at(position(rest, 0, |c| b",:".contains(&c)).unwrap_or(rest.len()));
    if name.len() > LONGEST_EXTENSION {
        return Err(Fail(URL_PARSE_ERROR));
    }
    let name = without_blanks_at_end(name).to_vec();
    let is_separator = |c| b" ,:".contains(&c);
    let word = |text: &[u8]| {
        let start = position(text, 0, |c| !is_separator(c)).unwrap_or(text.len());
        let end = position(text, start, is_separator).unwrap_or(text.len());
        start..end
    };
    let version = word(rest);
    if version.is_empty() {
        let is_first = name.is_empty() || name.eq_ignore_ascii_case(b"PRIMARY") || name.eq_ignore_ascii_case(b"P");
        let (kind, version) = (ANY_HDU, 0);
        return Ok(if is_first {
            Extension::Number(0)
        } else {
            Extension::Name { kind, name, version }
        });
    }
    let kind = rest[word(&rest[version.end..]).start + version.end..].first();
    let (negative, size, after) = leading_integer(&rest[version.clone()]);
    if after.len() == version.len() {
        return wrong("illegal EXTVER value in input URL:");
    }
    let version = size.and_then(|size| signed(negative, size)).unwrap_or(0) as c_int;
    let kind = match kind.map(u8::to_ascii_lowercase) {
        None => ANY_HDU,
        Some(b'b') => BINARY_TBL,
        Some(b't' | b'a') => ASCII_TBL,
        Some(b'i') => IMAGE_HDU,
        Some(_) => return wrong("unknown type of HDU in input URL:"),
    };
    Ok(if name.is_empty() {
        Extension::Number(0)
    } else {
        Extension::Name { kind, name, version }
    })
}
