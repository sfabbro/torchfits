//! Which names of files are allowed, and what they ask for.
//!
//! CFITSIO finds a small language in names: rows that an expression selects, columns that it computes, programs that it
//! runs. Here a name is a file on disk, alone or with an extension, the section of an image, or both, as in
//! `file.fits[SCI,1]` and `file.fits[2][1:100,1:200]`. For all else, the error says what does the same.

use bolide_base::{Error, Result};
use torchfits_compat::names::{Existing, Extension};

use crate::Which;

/// What a name asks for.
#[derive(Debug, PartialEq, Eq)]
pub struct Name<'a> {
    /// The file on disk.
    pub path: &'a str,
    /// The text from the first bracket on, if there is one that belongs to the name.
    pub rest: &'a str,
    /// Whether `rest` ends with the section of an image.
    pub has_section: bool,
}

/// Whether a name is nothing but the path of a file: no URL, no prefix, no extension and no section. It says no for
/// some that are, and then somebody has to look closer.
pub fn is_plain(name: &str) -> bool {
    // Only the first part of a path can be a scheme.
    let first = name.split('/').next().unwrap_or_default();
    !name.is_empty()
        && !name.starts_with([' ', '!', '-', '|', '~'])
        && !name.ends_with([' ', '|'])
        && !first.contains(':')
        && !name.contains(['[', '('])
        && !name.ends_with(".imh")
}

/// Take a name to pieces, or say what is wrong with it.
pub fn parse(name: &str) -> Result<Name<'_>> {
    refuse_programs(name)?;
    if has_scheme(name) {
        return refuse(name, "a URL is not a local file");
    }
    let start = blanks(name);
    if !has_brackets(name) {
        return Ok(Name {
            path: &name[start..],
            rest: "",
            has_section: false,
        });
    }
    let end = name.trim_end_matches(' ').len() - 1;
    let leaf = leaf(name, end);
    let mut at = leaf + name[leaf..].find('[').expect("has_brackets has found it");
    if name.find('[').is_some_and(|first| first < leaf) {
        return refuse(
            name,
            "a [...] section cannot follow a directory with a '[' in its name; pass hdu=, or use read_subset for a \
             cutout",
        );
    }
    let path = &name[..at];
    let file = path.trim_end_matches(' ');
    if file.is_empty() || file.ends_with('/') {
        return refuse(name, "no file name before the '['");
    }
    if file.ends_with(')') && file.contains('(') {
        return refuse(name, "a file name does not make a copy; use `torchfits copy`");
    }
    let number = file.trim_end_matches(|c: char| c.is_ascii_digit()).len();
    if number < file.len() && file[..number].ends_with('+') {
        let number = &file[number..];
        return refuse(name, &format!("write the extension as [{number}], not as +{number}"));
    }
    if file.len() > 4 && file.ends_with(".imh") {
        return refuse(name, "IRAF images are not read any more; convert it to FITS first");
    }
    let rest = &name[at..];
    for is_second in [false, true] {
        let close = at + name[at..].find(']').expect("the name ends with one");
        let text = &name[at + 1..close];
        let is_section = is_section(text);
        if is_section && text.contains(|c: char| !"0123456789:*-, ".contains(c)) {
            return refuse(
                name,
                "the section of an image is made of numbers, as in [1:100,1:200]; pass where= to torchfits.table.read \
                 for rows, and hdu= for an extension of this name",
            );
        }
        if let Some(reason) = (!is_section).then(|| wrong_extension(text)).flatten() {
            return refuse(name, reason);
        }
        let is_last = close == end;
        if (is_second && !is_section) || (is_section && !is_last) || (!is_last && !name[close + 1..].starts_with('[')) {
            break;
        }
        if is_last {
            return Ok(Name {
                path: &path[start.min(at)..],
                rest,
                has_section: is_section,
            });
        }
        at = close + 1;
    }
    refuse(
        name,
        "a file name takes one extension and one section of an image, as in file.fits[2][1:100,1:200]",
    )
}

/// The path of a file, or its URL, and the extension behind it, as in `file.fits[SCI,2]`. None if the name has none, if
/// it asks for more, such as a type or a section, or if something is wrong with it.
pub fn split(name: &str) -> Option<(String, Which)> {
    let scheme = if has_scheme(name) { name.find("://")? + 3 } else { 0 };
    let (scheme, local) = name.split_at(scheme);
    let parts = parse(local).ok()?;
    if parts.rest.is_empty() || parts.has_section {
        return None;
    }
    let parts = Existing::parse(local.as_bytes()).ok()?;
    let which = match parts.extension? {
        Extension::Number(number) => Which::Number(number.into()),
        Extension::Name { kind: 0.., .. } => return None,
        Extension::Name { name, version: 0, .. } => Which::Name(String::from_utf8(name).ok()?),
        Extension::Name { name, version, .. } => Which::Version(String::from_utf8(name).ok()?, version.into()),
    };
    Some((format!("{scheme}{}", String::from_utf8(parts.path).ok()?), which))
}

pub(crate) fn refuse<T>(name: &str, reason: &str) -> Result<T> {
    Err(Error::Argument(format!("'{name}': {reason}")))
}

/// CFITSIO runs a program for such names. Nobody does that here, and this makes sure that nobody ever will.
pub fn refuse_programs(name: &str) -> Result<()> {
    let is_space = |c: char| c == ' ' || ('\t'..='\r').contains(&c);
    let start = name.trim_start_matches(|c| is_space(c) || c == '!');
    let is_shell = start
        .get(..5)
        .is_some_and(|scheme| scheme.eq_ignore_ascii_case("sh://"));
    let how = if start.starts_with('|') {
        "starting with '|'"
    } else if is_shell {
        "starting with 'sh://'"
    } else if name.trim_end_matches(is_space).ends_with('|') {
        "ending with '|'"
    } else {
        return Ok(());
    };
    let text = format!("Security Error: Filenames {how} are not allowed to prevent command execution.");
    Err(Error::Internal(text))
}

fn blanks(name: &str) -> usize {
    name.len() - name.trim_start_matches(' ').len()
}

/// Whether a name begins with a scheme, such as `https://`. A `!` can stand before it.
fn has_scheme(name: &str) -> bool {
    let name = name.trim_start_matches(' ');
    let name = name.strip_prefix('!').unwrap_or(name).trim_start_matches(' ');
    let Some(end) = name.find("://") else { return false };
    let is_part = |c: char| c.is_ascii_alphanumeric() || "+.-".contains(c);
    end >= 2 && name.starts_with(|c: char| c.is_ascii_alphabetic()) && name[..end].chars().all(is_part)
}

/// Whether a name ends with brackets that ask for something. Those in the name of a folder are a part of it.
fn has_brackets(name: &str) -> bool {
    let name = name.trim_end_matches(' ');
    name.ends_with(']') && name[leaf(name, name.len() - 1)..].contains('[')
}

/// Where the last part of a path begins, if its brackets end at `end`. A slash in them is a part of an expression.
fn leaf(name: &str, end: usize) -> usize {
    let limit = match brackets(name, end) {
        Some(start) if start > 0 && !name[..start].ends_with('/') => start,
        _ => end,
    };
    name[..limit].rfind('/').map_or(0, |slash| slash + 1)
}

/// Where the brackets begin that end at `end`, of which there can be several, one after the other or nested.
fn brackets(name: &str, end: usize) -> Option<usize> {
    let bytes = name.as_bytes();
    let (mut start, mut close) = (None, end);
    loop {
        let mut depth = 0;
        let open = (0..=close).rev().find(|&at| {
            depth += i32::from(bytes[at] == b']') - i32::from(bytes[at] == b'[');
            bytes[at] == b'[' && depth == 0
        });
        let Some(open) = open else { return start };
        start = Some(open);
        if open == 0 || bytes[open - 1] != b']' {
            return start;
        }
        close = open - 1;
    }
}

/// Whether CFITSIO takes this text for the section of an image: `1:100,1:200` or `-*,*`. The first characters decide.
fn is_section(text: &str) -> bool {
    let rest = text
        .trim_start_matches(' ')
        .trim_start_matches(|c: char| c.is_ascii_digit());
    rest.starts_with([':', '*', '-'])
}

/// Why this text is no extension. The rules are those of CFITSIO, so that an extension whose name only looks like
/// something else is found.
fn wrong_extension(text: &str) -> Option<&'static str> {
    let text = text.to_ascii_lowercase();
    if let Some(rest) = text.strip_prefix(['b', 'i', 'j', 'd', 'r', 'f', 'u']) {
        let rest = rest.strip_prefix(['b', 'l']).unwrap_or(rest);
        let after = rest.trim_start_matches(|c: char| c.is_ascii_digit());
        if after.len() < rest.len() && (after.is_empty() || after.starts_with([',', ':'])) {
            return Some(
                "CFITSIO takes this section for the layout of a raw binary file; read one with numpy.fromfile, and an \
                 extension of this name with hdu=",
            );
        }
    }
    let text = text.trim_start_matches(' ');
    let (word, rest) = text.split_at(text.find([' ', ',', ';']).unwrap_or(text.len()));
    // What follows the word after a space.
    let next = rest.trim_start_matches(' ');
    let next = next.chars().next().filter(|_| rest.starts_with(' '));
    let has = |part: &str| word.contains(part);
    let reason = if word == "compress" {
        "a file name does not choose a compression; pass compress= to the writer"
    } else if next.is_some() && word == "col" {
        "a file name does not choose or compute columns; pass columns= to torchfits.table.read"
    } else if next.is_some() && word.len() <= 4 && word.starts_with("bin") {
        "a file name does not make histograms; read the columns with columns= and bin them with torch.histogramdd"
    } else if next.is_some() && word.starts_with("pix") {
        "a file name does not compute pixels; read the image, or a cutout with read_subset, and compute with the tensor"
    } else if text.contains(';') {
        "a file name does not read an image in a table cell; pass columns= and rows= to torchfits.table.read"
    } else if ["=", "<", ">", "||", "&&", "["].into_iter().any(has)
        || (word.starts_with('@') && has("."))
        || word.starts_with("gtifilter(")
        || word.starts_with("regfilter(")
        || next.is_some_and(|next| "=<>|&!+-*/%".contains(next))
    {
        "a file name does not select rows by an expression; pass where= to torchfits.table.read"
    } else if text.ends_with('#') {
        "a file name does not copy one extension; pass hdu="
    } else {
        return None;
    };
    Some(reason)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_ask_for_files_extensions_and_sections() {
        for (name, path, rest, has_section) in [
            ("f.fits", "f.fits", "", false),
            ("  f.fits", "f.fits", "", false),
            ("!f.fits", "!f.fits", "", false),
            ("f.fits[1]", "f.fits", "[1]", false),
            (" f.fits [SCI,1] ", "f.fits ", "[SCI,1] ", false),
            ("/a/f.fits[2][1:100,1:200]", "/a/f.fits", "[2][1:100,1:200]", true),
            ("/a/f.fits[-*,*]", "/a/f.fits", "[-*,*]", true),
            ("/home/[data]/f.fits", "/home/[data]/f.fits", "", false),
            ("/data/http://x.fits", "/data/http://x.fits", "", false),
            ("f.fits[bin]", "f.fits", "[bin]", false),
            ("f.fits[GOODS-S]", "f.fits", "[GOODS-S]", false),
            ("f.fits[1]\t", "f.fits[1]\t", "", false),
        ] {
            assert_eq!(
                parse(name),
                Ok(Name {
                    path,
                    rest,
                    has_section
                }),
                "{name}"
            );
        }
    }

    #[test]
    fn an_extension_can_be_taken_from_a_name() {
        for (name, path, which) in [
            ("f.fits[1]", "f.fits", "1"),
            (" /a[b]c/f.fits[ 2 ] ", "/a[b]c/f.fits", ""),
            (" /a/f.fits[ 2 ] ", "/a/f.fits", "2"),
            ("f.fits[SCI]", "f.fits", "'SCI'"),
            ("f.fits[sci x , 3]", "f.fits", "('sci x', 3)"),
            ("f.fits[SCI:3]", "f.fits", "('SCI', 3)"),
            ("f.fits[PRIMARY]", "f.fits", "0"),
            ("https://a.org/b/f.fits[SCI,2]", "https://a.org/b/f.fits", "('SCI', 2)"),
            ("s3://f.fits[2]", "s3://f.fits", "2"),
            ("f.fits", "", ""),
            ("https://a.org/b/f.fits", "", ""),
            ("f.fits[1:2,1:2]", "", ""),
            ("f.fits[1][1:2,1:2]", "", ""),
            ("f.fits[SCI,2,B]", "", ""),
            ("f.fits[1][2]", "", ""),
            ("f.fits[X > 1]", "", ""),
            ("f.fits[SCI,x]", "", ""),
        ] {
            let found = split(name).map(|(path, which)| (path, which.to_string()));
            let right = (!which.is_empty()).then(|| (path.to_owned(), which.to_owned()));
            assert_eq!(found, right, "{name}");
        }
    }

    #[test]
    fn plain_names_are_paths() {
        for name in ["f.fits", "/a/f.fits", "a b/f.fits", "d/http://f.fits", "../f"] {
            assert!(is_plain(name), "{name}");
            assert_eq!(parse(name).map(|parts| parts.path), Ok(name));
        }
        for name in [
            "",
            "http://f.fits",
            "vos:f.fits",
            "f.fits[1]",
            "!f.fits",
            "~/f.fits",
            "f.fits ",
            "|f",
        ] {
            assert!(!is_plain(name), "{name}");
        }
    }

    #[test]
    fn other_names_are_refused() {
        for (name, why) in [
            ("https://x/f.fits", "URL"),
            ("f.fits[1][X/2 > 3]", "expression"),
            ("f.fits[X[2] > 1]", "expression"),
            ("f.fits[col X]", "columns"),
            ("f.fits[1:X]", "numbers"),
            ("f.fits[1:2][1]", "one extension"),
            ("f.fits[1][2]", "one extension"),
            ("f.fits+2[1]", "[2]"),
            ("f(g.fits)[1]", "copy"),
            ("[1]", "no file name"),
            ("/a[b]/f.fits[1]", "directory"),
            ("f.fits[b100]", "raw binary"),
            ("f.imh[1]", "IRAF"),
            ("f.fits[compress R]", "choose a compression"),
            ("f.fits[1][bin X,Y]", "histograms"),
            ("f.fits[pixr1 X+1]", "compute pixels"),
            ("f.fits[1; c(3)]", "table cell"),
            ("f.fits[1#]", "hdu="),
            ("| rm", "Security"),
            (" ! SH://rm", "Security"),
            ("f.fits |\n", "Security"),
        ] {
            let error = parse(name).expect_err(name);
            assert!(error.text().contains(why), "{name}: {error}");
        }
    }
}
