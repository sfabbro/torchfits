//! From a header to the layout of an image or a table, with the checks of CFITSIO in their order.
//!
//! Numbers in a header can be anything. Those that say where something is are checked, or stop at the largest number
//! that there is, and the next HDU always starts behind the header of this one.

use std::borrow::Cow;
use std::ffi::c_int;
#[cfg(unix)]
use std::ffi::c_long;

use crate::cards::{self, Card};
use crate::errors::{self, Done, Fail, fail, fail_line, push, push_line};
use crate::formats::{self, TBIT, TSTRING};
use crate::header::{self, Header, matches};
use crate::status;

pub const IMAGE_HDU: c_int = 0;
pub const ASCII_TBL: c_int = 1;
pub const BINARY_TBL: c_int = 2;

/// `long` has 32 bits on Windows, and the lengths of these files have more.
#[cfg(not(unix))]
#[allow(non_camel_case_types)]
type c_long = i64;

/// Files consist of records of this size.
pub const RECORD: i64 = 2880;
pub const CARD: i64 = 80;

/// The start of the data as long as the header can still grow.
pub const DATA_UNDEFINED: i64 = -1;
/// The missing value of a column that has none.
pub const NULL_UNDEFINED: i64 = 1234554321;
/// The same for ASCII tables, as the first byte of the text.
pub const ASCII_NULL_UNDEFINED: u8 = 1;
/// The type of a column whose TFORM was not seen yet.
const TYPE_UNDEFINED: c_int = -9999;

const MOST_AXES: usize = 6;

/// A column of a table, or one of the two that an image has: its parameters, and its pixels.
#[repr(C)]
#[derive(Clone, Debug)]
pub struct Column {
    pub ttype: [u8; 70],
    /// Its first byte in a row.
    pub tbcol: i64,
    /// One of the constants in [`formats`], negative for arrays of variable length.
    pub tdatatype: c_int,
    pub trepeat: i64,
    pub tscale: f64,
    pub tzero: f64,
    pub tnull: i64,
    pub strnull: [u8; 20],
    pub tform: [u8; 10],
    pub twidth: c_long,
}

impl Default for Column {
    fn default() -> Column {
        Column {
            ttype: [0; 70],
            tbcol: 0,
            tdatatype: TYPE_UNDEFINED,
            trepeat: 1,
            tscale: 1.0,
            tzero: 0.0,
            tnull: NULL_UNDEFINED,
            strnull: [0; 20],
            tform: [0; 10],
            twidth: 0,
        }
    }
}

impl Column {
    pub fn name(&self) -> &[u8] {
        c_text(&self.ttype)
    }

    pub fn format(&self) -> &[u8] {
        c_text(&self.tform)
    }

    /// Bytes that it takes in a row of a binary table. That is a descriptor when the arrays have variable length.
    fn bytes(&self) -> Done<i64> {
        let digits = self.tform.iter().take_while(|c| c.is_ascii_digit()).count();
        match (self.tdatatype, self.tform[digits..].first()) {
            (TSTRING, _) => Ok(self.trepeat),
            (TBIT, _) => Ok(self.trepeat.saturating_add(7) / 8),
            (1.., _) => Ok(self.trepeat.saturating_mul(i64::from(self.tdatatype / 10))),
            (_, Some(b'P')) => Ok(self.trepeat.saturating_mul(8)),
            (_, Some(b'Q')) => Ok(self.trepeat.saturating_mul(16)),
            _ => {
                let message = [b"unknown binary table column type: ", self.format()].concat();
                fail_line(status::BAD_TFORM, message)
            }
        }
    }
}

/// What a header says about its HDU. The names are those of `fitsio.h`.
#[repr(C)]
#[derive(Clone, Debug)]
pub struct Layout {
    pub headend: i64,
    pub datastart: i64,
    pub hdutype: c_int,
    pub tfield: c_int,
    /// Points to the columns of the file. Only C needs it, and `File::publish` sets it.
    pub tableptr: *const Column,
    pub origrows: i64,
    pub numrows: i64,
    pub rowlength: i64,
    pub heapstart: i64,
    pub heapsize: i64,
    pub compressimg: c_int,
    pub zbitpix: c_int,
    pub zndim: c_int,
    pub znaxis: [c_long; MOST_AXES],
    pub tilesize: [c_long; MOST_AXES],
    pub cn_compressed: c_int,
    pub cn_uncompressed: c_int,
    pub cn_gzip_data: c_int,
    pub cn_zscale: c_int,
    pub cn_zzero: c_int,
    pub cn_zblank: c_int,
    pub zblank: c_int,
    pub cn_bscale: f64,
    pub cn_bzero: f64,
}

impl Layout {
    /// An HDU without any card.
    pub fn empty(start: i64) -> Layout {
        Layout {
            headend: start,
            datastart: DATA_UNDEFINED,
            hdutype: IMAGE_HDU,
            tfield: 0,
            tableptr: std::ptr::null(),
            origrows: 0,
            numrows: 0,
            rowlength: 0,
            heapstart: 0,
            heapsize: 0,
            compressimg: 0,
            zbitpix: 0,
            zndim: 0,
            znaxis: [0; MOST_AXES],
            tilesize: [0; MOST_AXES],
            cn_compressed: 0,
            cn_uncompressed: 0,
            cn_gzip_data: 0,
            cn_zscale: 0,
            cn_zzero: 0,
            cn_zblank: 0,
            zblank: 0,
            cn_bscale: 1.0,
            cn_bzero: 0.0,
        }
    }
}

impl Layout {
    /// So many bytes are between the rows of a table and its heap. The number is negative if the heap begins within the
    /// rows, which is wrong.
    pub fn gap(&self) -> i64 {
        self.heapstart
            .saturating_sub(self.rowlength.saturating_mul(self.numrows))
    }
}

/// A header that was understood.
pub struct Hdu {
    pub header: Header,
    pub layout: Layout,
    pub columns: Vec<Column>,
    /// The size of an image, as NAXISn say it.
    pub axes: Vec<i64>,
    pub bitpix: i32,
    /// Where the next HDU starts.
    pub next: i64,
    /// The same as the FITS standard says it. It counts the gap between the rows of a table and a heap that THEAP puts
    /// further back in PCOUNT, and CFITSIO adds the gap once more. If THEAP points into the rows, CFITSIO looks for the
    /// next HDU among them.
    pub next_by_standard: i64,
}

/// The cards of a header, of which more are read when they are needed.
pub struct Cards<'a> {
    pub found: Vec<Card>,
    /// Adds at least one card, or says why there are no more.
    pub more: &'a mut dyn FnMut(&mut Vec<Card>) -> Done,
}

/// Longer headers are none. Without a limit, a file without the card END would become cards up to its last byte.
pub const MOST_CARDS: usize = 1 << 20;

impl Cards<'_> {
    /// One card, counted from 0.
    fn card(&mut self, index: usize) -> Done<&Card> {
        if index >= MOST_CARDS {
            return Err(Fail(status::END_OF_FILE));
        }
        while index >= self.found.len() {
            (self.more)(&mut self.found)?;
        }
        Ok(&self.found[index])
    }

    fn text(&mut self, index: usize) -> Done<&[u8]> {
        self.card(index).map(cards::text)
    }

    /// Name, value and comment of a card (`ffgkyn`). What is there of them is there after an error as well.
    fn entry(&mut self, index: usize) -> (Entry<'_>, Done) {
        let mut entry = Entry::default();
        let text = match self.text(index) {
            Ok(text) => text,
            Err(error) => return (entry, Err(error)),
        };
        entry.name = cards::name(text);
        let done = cards::split(text).and_then(|(value, comment)| {
            entry.value = value;
            entry.has_comment = !comment.is_empty();
            check_long_name(entry.name, index)
        });
        (entry, done)
    }
}

#[derive(Default)]
struct Entry<'a> {
    name: &'a [u8],
    value: Cow<'a, [u8]>,
    has_comment: bool,
}

/// Names of more than 8 characters can have any of them, but they have to be printable.
fn check_long_name(name: &[u8], index: usize) -> Done {
    cards::check_text(name).inspect_err(|_| {
        let number = index + 1;
        let start = format!("Name of keyword no. {number} contains illegal character(s): ");
        push_line([start.as_bytes(), name].concat());
        if number.is_multiple_of(36) {
            push("  (This may indicate a missing END keyword).");
        }
    })
}

/// Read the header of the HDU number `index`, counted from 0, which starts at `start`.
pub fn read(mut cards: Cards, index: usize, start: i64) -> Done<Hdu> {
    let first = cards.text(0).map(<[u8]>::to_vec);
    let first = first.inspect_err(|_| push("Cannot read first keyword in header (ffrhdu)."))?;
    let value = match cards::parse(&first) {
        Ok((value, _)) => value,
        Err(error) => {
            push("Cannot read value of first  keyword in header (ffrhdu):");
            push(&first);
            return Err(error);
        }
    };
    let mut hdu = Hdu {
        header: Header::default(),
        layout: Layout::empty(start),
        columns: Vec::new(),
        axes: Vec::new(),
        bitpix: 0,
        next: start,
        next_by_standard: start,
    };
    match cards::without_blanks_at_end(&first[..first.len().min(8)]) {
        b"SIMPLE" => image(&mut cards, index, &mut hdu)?,
        b"XTENSION" => {
            let name = cards::string(&value).inspect_err(|_| {
                push("Bad value string for XTENSION keyword:");
                push(&value);
            })?;
            let blanks = name.iter().take_while(|&&c| c == b' ').count();
            match &name[blanks..] {
                b"TABLE" => table(&mut cards, ASCII_TBL, &mut hdu)?,
                b"BINTABLE" | b"A3DTABLE" | b"3DTABLE" => table(&mut cards, BINARY_TBL, &mut hdu)?,
                _ => image(&mut cards, index, &mut hdu)?,
            }
        }
        _ if matches!(first.first(), None | Some(10)) => return Err(Fail(status::END_OF_FILE)),
        _ => {
            push("Extension doesn't start with SIMPLE or XTENSION keyword. (ffrhdu)");
            return fail(status::UNKNOWN_REC, first);
        }
    }
    let used = (hdu.layout.headend - start) / CARD;
    cards.found.truncate(used as usize);
    hdu.header = Header::new(cards.found);
    if hdu.layout.compressimg != 0 {
        compressed_image(&mut hdu)?;
    }
    Ok(hdu)
}

/// The end of the last record of `bytes` bytes.
pub fn whole_records(bytes: i64) -> i64 {
    bytes.saturating_add(RECORD - 1) / RECORD * RECORD
}

impl Hdu {
    /// The card END is number `end`, counted from 0, and `blanks` cards before it are empty. Behind them are so many
    /// `bytes` of rows and heap.
    fn ends_at(&mut self, start: i64, end: usize, blanks: usize, bytes: i64) {
        let end = start + end as i64 * CARD;
        self.layout.headend = end - blanks as i64 * CARD;
        self.layout.datastart = (end / RECORD + 1) * RECORD;
        // Negative numbers must not lead back to an HDU that was there before.
        let behind = |bytes: i64| self.layout.datastart.saturating_add(whole_records(bytes.max(0)));
        self.next_by_standard = behind(bytes);
        self.next = behind(bytes.saturating_add(self.layout.gap()));
    }
}

/// Whether there is nothing on a card. As a C string, it ends at a 0.
fn is_blank(card: &Card) -> bool {
    card[0] == 0 || card[0] == b' ' && card == &[b' '; CARD as usize]
}

/// The names that [`image`] looks for.
const MATTER_FOR_IMAGES: [u64; 6] = [
    header::short(b"END"),
    header::short(b"BSCALE"),
    header::short(b"BZERO"),
    header::short(b"BLANK"),
    header::short(b"PCOUNT"),
    header::short(b"GCOUNT"),
];

/// Read the header of an image (`ffpinit` and `ffgphd`).
fn image(cards: &mut Cards, index: usize, hdu: &mut Hdu) -> Done {
    let start = hdu.layout.headend;
    let (first, _) = cards.entry(0);
    if index == 0 {
        if first.name != b"SIMPLE" {
            let message = [b"First keyword of the file is not SIMPLE: ", first.name].concat();
            return fail_line(status::NO_SIMPLE, message);
        }
        if !matches!(first.value.first(), Some(b'T' | b'F')) {
            return Err(Fail(status::BAD_SIMPLE));
        }
    } else if first.name != b"XTENSION" {
        let message = [b"First keyword of the extension is not XTENSION: ", first.name].concat();
        return fail_line(status::NO_XTENSION, message);
    } else {
        let name = cards::string(&first.value)?;
        if !first.value.starts_with(b"'") || !matches!(&name[..], b"IMAGE" | b"IUEIMAGE") {
            // It is taken for one all the same.
            push_line([b"This is not an IMAGE extension: ", &first.value[..]].concat());
        }
    }

    let (second, done) = cards.entry(1);
    if second.name != b"BITPIX" {
        let message = [b"Second keyword of the extension is not BITPIX: ", second.name].concat();
        return fail_line(status::NO_BITPIX, message);
    }
    let Ok(bitpix) = done.and_then(|()| cards::whole_long(&second.value)) else {
        let message = [b"Value of BITPIX keyword is not an integer: ", &second.value[..]].concat();
        return fail_line(status::BAD_BITPIX, message);
    };
    let (code, bytes) = match bitpix {
        8 => (formats::TBYTE, 1),
        16 => (formats::TSHORT, 2),
        32 => (formats::TLONG, 4),
        64 => (formats::TLONGLONG, 8),
        -32 => (formats::TFLOAT, 4),
        -64 => (formats::TDOUBLE, 8),
        _ => {
            let message = [b"Illegal value for BITPIX keyword: ", &second.value[..]].concat();
            return fail_line(status::BAD_BITPIX, message);
        }
    };
    let failed = |error: Fail| {
        push("Failed to find the END keyword in header (ffgphd).");
        push(if index == 0 {
            "Failed to read the required primary array header keywords."
        } else {
            "Failed to read the required image extension header keywords."
        });
        error
    };
    let naxis = match size(cards, 2, "NAXIS", "ffgtkn") {
        Err((Fail(status::BAD_ORDER), _)) => return Err(Fail(status::NO_NAXIS)),
        Err((Fail(status::NOT_POS_INT), naxis)) | Ok(naxis @ 1000..) => {
            return fail_line(status::BAD_NAXIS, format!("NAXIS = {naxis} is illegal"));
        }
        Err((error, _)) => return Err(failed(error)),
        Ok(naxis) => naxis as usize,
    };
    for axis in 1..=naxis {
        match size(cards, 2 + axis, &format!("NAXIS{axis}"), "ffgtknjj") {
            Err((Fail(status::BAD_ORDER), _)) => return Err(Fail(status::NO_NAXES)),
            Err((Fail(status::NOT_POS_INT), _)) => return Err(Fail(status::BAD_NAXES)),
            Err((error, _)) => return Err(failed(error)),
            Ok(length) => hdu.axes.push(length),
        }
    }

    let (mut scale, mut zero, mut missing) = (1.0, 0.0, NULL_UNDEFINED);
    let (mut pcount, mut gcount) = (0, 1);
    let (mut blanks, mut at) = (0, 3 + naxis);
    let end = loop {
        let card = cards.card(at).map_err(failed)?;
        // Most cards of long headers say nothing about the pixels, and some have no name.
        let name = header::short_name(card);
        if name.is_some_and(|name| !MATTER_FOR_IMAGES.contains(&name)) {
            blanks = if is_blank(card) { blanks + 1 } else { 0 };
            at += 1;
            continue;
        }
        let name = header::name(card);
        if name == b"END" {
            break at;
        }
        blanks = 0;
        let named = check_long_name(name, at);
        let value = match name {
            b"BSCALE" | b"BZERO" | b"BLANK" | b"PCOUNT" | b"GCOUNT" => {
                cards::parse(cards::text(card)).unwrap_or_default().0
            }
            _ => Vec::new(),
        };
        let wrong = |what: &str| {
            let start = [
                b"Error reading ",
                name,
                format!(" keyword value as {what}: ").as_bytes(),
            ]
            .concat();
            push_line([&start, &value[..]].concat());
        };
        let mut done = Ok(());
        match name {
            b"BSCALE" => {
                scale = cards::real_f64(&value)
                    .inspect_err(|_| wrong("a double"))
                    .unwrap_or(1.0)
            }
            b"BZERO" => {
                zero = cards::real_f64(&value)
                    .inspect_err(|_| wrong("a double"))
                    .unwrap_or(0.0)
            }
            b"BLANK" => {
                let number = cards::whole_i64(&value).inspect_err(|_| wrong("an integer"));
                missing = number.unwrap_or(NULL_UNDEFINED);
            }
            b"PCOUNT" | b"GCOUNT" => match cards::whole_long(&value).inspect_err(|_| wrong("an integer")) {
                Ok(number) if name == b"PCOUNT" => pcount = number,
                Ok(number) => gcount = number,
                Err(error) => done = Err(error),
            },
            _ => {}
        }
        if let Err(error) = named.and(done) {
            push(if index == 0 {
                "Failed to read the required primary array header keywords."
            } else {
                "Failed to read the required image extension header keywords."
            });
            return Err(error);
        }
        at += 1;
    };
    if naxis > 99 {
        return fail(status::BAD_NAXIS, "NAXIS > 99 is not supported (ffpinit)");
    }

    // Random groups are images with some parameters before each of them, and say so with a first axis of 0.
    let mut counted = &hdu.axes[..];
    if counted.first() == Some(&0) && has_groups(&cards.found[..end]) {
        counted = &counted[1..];
    }
    let pixels = if naxis == 0 {
        0
    } else {
        counted.iter().fold(1, |pixels: i64, &axis| pixels.saturating_mul(axis))
    };
    let row = pcount.saturating_add(pixels).saturating_mul(bytes);
    hdu.bitpix = bitpix as i32;
    hdu.ends_at(start, end, blanks, row.saturating_mul(gcount));
    let layout = &mut hdu.layout;
    layout.hdutype = IMAGE_HDU;
    layout.heapstart = row.saturating_mul(gcount);
    if naxis > 0 {
        layout.numrows = gcount;
        layout.origrows = gcount;
        layout.rowlength = row;
        let column = Column {
            tdatatype: code,
            twidth: bytes,
            tnull: missing,
            ..Column::default()
        };
        hdu.columns = vec![
            Column {
                trepeat: pcount,
                ..column.clone()
            },
            Column {
                tbcol: pcount.saturating_mul(bytes),
                trepeat: pixels,
                tscale: scale,
                tzero: zero,
                ..column
            },
        ];
    }
    Ok(())
}

fn has_groups(cards: &[Card]) -> bool {
    let found = Header::new(cards.to_vec()).find(b"GROUPS", 1);
    let value = found.and_then(|at| cards::parse(cards::text(&cards[at])).ok());
    value.is_some_and(|(value, _)| cards::logical(&value).unwrap_or(false))
}

/// Read a number that is not negative from the card number `index`, which has to have this name (`ffgtkn`). With an
/// error comes the number that was there.
fn size(cards: &mut Cards, index: usize, name: &str, function: &str) -> Result<i64, (Fail, i64)> {
    let (entry, done) = cards.entry(index);
    done.map_err(|error| (error, 0))?;
    let (error, number) = if entry.name != name.as_bytes() {
        (status::BAD_ORDER, 0)
    } else {
        let read = if function == "ffgtkn" {
            cards::whole_long
        } else {
            cards::whole_i64
        };
        match read(&entry.value) {
            Ok(number @ 0..) => return Ok(number),
            Ok(number) => (status::NOT_POS_INT, number),
            Err(_) => (status::NOT_POS_INT, cards::whole_part(&entry.value)),
        }
    };
    unexpected(
        function,
        index,
        &format!("positive integer keyword {name}, but instead"),
        &entry,
    );
    Err((Fail(error), number))
}

/// Check that the card number `index` has this name and this value (`fftkyn`).
fn expect(cards: &mut Cards, index: usize, name: &str, value: &str) -> Done {
    let (entry, mut done) = cards.entry(index);
    if done.is_ok() {
        if entry.name != name.as_bytes() {
            done = Err(Fail(status::BAD_ORDER));
        }
        if entry.value != value.as_bytes() {
            done = Err(Fail(status::NOT_POS_INT));
        }
    }
    if done.is_err() {
        unexpected(
            "fftkyn",
            index,
            &format!("keyword {name} with value {value}, but"),
            &entry,
        );
    }
    done
}

fn unexpected(function: &str, index: usize, expected: &str, entry: &Entry) {
    push_line(format!(
        "{function} found unexpected keyword or value for keyword no. {}.",
        index + 1
    ));
    push_line(format!(" Expected {expected}"));
    push_line([b" found keyword ", entry.name, b" with value ", &entry.value].concat());
}

/// Read the header of a table (`ffainit` and `ffbinit`).
fn table(cards: &mut Cards, kind: c_int, hdu: &mut Hdu) -> Done {
    let start = hdu.layout.headend;
    let function = if kind == ASCII_TBL { "ffainit" } else { "ffbinit" };
    let sizes = sizes_of_table(cards)?;
    let layout = &mut hdu.layout;
    layout.hdutype = kind;
    layout.rowlength = sizes.row;
    layout.tfield = sizes.columns as c_int;
    layout.numrows = sizes.rows;
    layout.origrows = sizes.rows;
    layout.heapstart = sizes.row.saturating_mul(sizes.rows);
    if kind == ASCII_TBL {
        if sizes.pcount != 0 {
            push("PCOUNT keyword not equal to 0 in ASCII table (ffainit).");
            return fail_line(status::BAD_PCOUNT, format!("  PCOUNT = {}", sizes.pcount));
        }
        let mut column = Column {
            tbcol: -1,
            tnull: 0,
            trepeat: 0,
            ..Column::default()
        };
        column.strnull[0] = ASCII_NULL_UNDEFINED;
        hdu.columns = vec![column; sizes.columns];
    } else {
        layout.heapsize = sizes.pcount;
        hdu.columns = vec![Column::default(); sizes.columns];
    }

    let (mut blanks, mut at) = (0, 7);
    let end = loop {
        let (mut entry, done) = match cards.card(at) {
            Ok(card) if is_no_matter(card) => {
                (blanks, at) = (0, at + 1);
                continue;
            }
            Ok(_) => cards.entry(at),
            Err(error) => (Entry::default(), Err(error)),
        };
        match done {
            Ok(()) | Err(Fail(status::BAD_KEYCHAR)) => {}
            Err(Fail(status::NO_QUOTE)) => entry.value.to_mut().push(b'\''),
            Err(Fail(status::END_OF_FILE)) => {
                let kind = if kind == ASCII_TBL { "ASCII" } else { "binary" };
                let message = format!("END keyword not found in {kind} table header ({function}).");
                return fail(status::NO_END, message);
            }
            Err(error) => return Err(error),
        }
        if entry.name.starts_with(b"T") {
            column_keyword(&entry, hdu)?;
        } else if entry.name == b"ZIMAGE" && kind == BINARY_TBL {
            if entry.value.starts_with(b"T") {
                hdu.layout.compressimg = 1;
            }
        } else if entry.name == b"END" {
            break at;
        }
        let is_blank = entry.name.is_empty() && entry.value.is_empty() && !entry.has_comment;
        blanks = if is_blank { blanks + 1 } else { 0 };
        at += 1;
    };

    let missing = |status, root, column| {
        fail_line(
            status,
            format!("Required {root}{} keyword not found ({function}).", column + 1),
        )
    };
    for (i, column) in hdu.columns.iter().enumerate() {
        let row = hdu.layout.rowlength;
        if column.tdatatype == TYPE_UNDEFINED {
            return missing(status::NO_TFORM, "TFORM", i);
        } else if kind == BINARY_TBL {
            continue;
        } else if column.tbcol == -1 {
            return missing(status::NO_TBCOL, "TBCOL", i);
        } else if row != 0 && !(0..row).contains(&column.tbcol) {
            let message = format!(
                "Value of TBCOL{} keyword out of range: {} (ffainit).",
                i + 1,
                column.tbcol
            );
            return fail_line(status::BAD_TBCOL, message);
        } else if row != 0 && column.tbcol.saturating_add(column.twidth) > row {
            push_line(format!("Column {} is too wide to fit in table (ffainit)", i + 1));
            let message = [b" TFORM = ", column.format(), format!(" and NAXIS1 = {row}").as_bytes()].concat();
            return fail_line(status::COL_TOO_WIDE, message);
        }
    }
    let rows = sizes.row.saturating_mul(sizes.rows);
    hdu.ends_at(start, end, blanks, rows.saturating_add(hdu.layout.heapsize));
    if kind == BINARY_TBL {
        let mut width: i64 = 0;
        let done = hdu.columns.iter_mut().try_for_each(|column| {
            column.tbcol = width;
            width = width.saturating_add(column.bytes()?);
            Ok(())
        });
        if width != sizes.row {
            let message = format!(
                "NAXIS1 = {} is not equal to the sum of column widths: {width}",
                sizes.row
            );
            return fail_line(status::BAD_ROW_WIDTH, message);
        }
        done?;
    }
    Ok(())
}

/// Whether a card of a table says nothing about its columns or its size. Most cards of long headers do not.
fn is_no_matter(card: &Card) -> bool {
    let matters = match card[0] {
        b'T' => match &card[..5] {
            b"TTYPE" | b"TFORM" | b"TBCOL" | b"TSCAL" | b"TZERO" | b"TNULL" | b"THEAP" => true,
            name => name.starts_with(b"TDIM"),
        },
        b'E' | b'Z' => true,
        _ => false,
    };
    !matters && cards::is_usual(card)
}

struct Sizes {
    row: i64,
    rows: i64,
    pcount: i64,
    columns: usize,
}

/// Read the cards that every table begins with (`ffgttb`).
fn sizes_of_table(cards: &mut Cards) -> Done<Sizes> {
    let other = |error| {
        push("Error reading required keywords in the table header (FTGTTB).");
        error
    };
    // What the status is when the name or the value is wrong.
    let named = |Fail(error), name, value| match error {
        status::BAD_ORDER => Fail(name),
        status::NOT_POS_INT => Fail(value),
        _ => other(Fail(error)),
    };
    let is = |cards: &mut Cards, index, name, value, wrong: (i32, i32)| {
        expect(cards, index, name, value).map_err(|error| named(error, wrong.0, wrong.1))
    };
    let number = |cards: &mut Cards, index, name, wrong: (i32, i32)| {
        size(cards, index, name, "ffgtknjj").map_err(|(error, _)| named(error, wrong.0, wrong.1))
    };
    is(cards, 1, "BITPIX", "8", (status::NO_BITPIX, status::BAD_BITPIX))?;
    is(cards, 2, "NAXIS", "2", (status::NO_NAXIS, status::BAD_NAXIS))?;
    let row = number(cards, 3, "NAXIS1", (status::NO_NAXES, status::BAD_NAXES))?;
    let rows = number(cards, 4, "NAXIS2", (status::NO_NAXES, status::BAD_NAXES))?;
    let pcount = number(cards, 5, "PCOUNT", (status::NO_PCOUNT, status::BAD_PCOUNT))?;
    is(cards, 6, "GCOUNT", "1", (status::NO_GCOUNT, status::BAD_GCOUNT))?;
    let columns = size(cards, 7, "TFIELDS", "ffgtkn")
        .map_err(|(error, _)| named(error, status::NO_TFIELDS, status::BAD_TFIELDS))?;
    if columns > 999 {
        return Err(Fail(status::BAD_TFIELDS));
    }
    Ok(Sizes {
        row,
        rows,
        pcount,
        columns: columns as usize,
    })
}

/// Take what a keyword that begins with T says about a column (`ffgtbp`).
fn column_keyword(entry: &Entry, hdu: &mut Hdu) -> Done {
    let (name, value) = (entry.name, &entry.value[..]);
    let is_ascii = hdu.layout.hdutype == ASCII_TBL;
    let wrong = |what: &str| {
        let start = [b"Error reading value of ", name, format!(" as {what}: ").as_bytes()].concat();
        push_line([&start, value].concat());
    };
    if name.starts_with(b"THEAP") {
        if !is_ascii {
            match cards::whole_i64(value) {
                Ok(number) => hdu.layout.heapstart = number,
                Err(_) => wrong("an integer"),
            }
        }
        return Ok(());
    }
    let is_size = name.starts_with(b"TDIM");
    let Some((root, number)) = name.split_at_checked(if is_size { 4 } else { 5 }) else {
        return Ok(());
    };
    if !matches!(
        root,
        b"TTYPE" | b"TFORM" | b"TBCOL" | b"TSCAL" | b"TZERO" | b"TNULL" | b"TDIM"
    ) {
        return Ok(());
    }
    let number = cards::whole_long(number)
        .ok()
        .and_then(|number| usize::try_from(number).ok()?.checked_sub(1));
    let Some(column) = number.and_then(|number| hdu.columns.get_mut(number)) else {
        return Ok(());
    };
    match root {
        b"TTYPE" => {
            if let Ok(text) = cards::unquoted(value) {
                store(&mut column.ttype, &text);
            }
        }
        b"TFORM" => {
            let Ok(text) = cards::unquoted(value) else {
                return Ok(());
            };
            column.tform = [0; 10];
            store(&mut column.tform, &text);
            if is_ascii {
                column.twidth = formats::ascii(&text)?.width;
                column.tdatatype = TSTRING;
                column.trepeat = 1;
            } else {
                let format = formats::binary(&text)?;
                column.tdatatype = format.code;
                column.trepeat = format.repeat;
                // TDIM may have said before how long the strings are.
                if format.code != TSTRING || column.twidth == 0 || column.twidth > format.repeat {
                    column.twidth = format.width;
                }
            }
        }
        b"TBCOL" if !is_ascii => {}
        b"TBCOL" => {
            column.tbcol = cards::whole_long(value)
                .inspect_err(|_| wrong("an integer"))?
                .wrapping_sub(1)
        }
        b"TSCAL" | b"TZERO" => match cards::real_f64(value) {
            Ok(number) if root == b"TSCAL" => column.tscale = number,
            Ok(number) => column.tzero = number,
            Err(_) => wrong("a double"),
        },
        b"TNULL" if is_ascii => {
            if let Ok(text) = cards::unquoted(value) {
                column.strnull = [0; 20];
                store(&mut column.strnull, &text[..text.len().min(17)]);
            }
        }
        b"TNULL" => match cards::whole_i64(value) {
            Ok(number) => column.tnull = number,
            Err(_) => wrong("an integer"),
        },
        _ => {
            // TDIM of strings says how long each of them is.
            if is_ascii || !matches!(column.tdatatype, TYPE_UNDEFINED | TSTRING) {
                return Ok(());
            }
            if let Some(open) = value.iter().position(|&c| c == b'(') {
                let width = cards::whole_part(&value[open + 1..]);
                if column.trepeat == 1 || column.trepeat >= width {
                    column.twidth = width;
                }
            }
        }
    }
    Ok(())
}

/// Put a text into a field for a C string, as much of it as fits.
fn store(field: &mut [u8], text: &[u8]) {
    let length = text.len().min(field.len() - 1);
    field[..length].copy_from_slice(&text[..length]);
    field[length] = 0;
}

/// What is before the first 0.
pub fn c_text(field: &[u8]) -> &[u8] {
    &field[..field.iter().position(|&c| c == 0).unwrap_or(field.len())]
}

/// Read what the header of a table says about the image that is compressed in it (`imcomp_get_compressed_image_par`).
/// Only what is needed to tell whether it is one, and to find its parts.
fn compressed_image(hdu: &mut Hdu) -> Done {
    let (header, layout, columns) = (&mut hdu.header, &mut hdu.layout, &hdu.columns[..]);
    let broken = |message: &str| fail(status::DATA_DECOMPRESSION_ERR, message);
    let missing = |message: &'static str| {
        move |error| {
            push(message);
            error
        }
    };
    let int = |number| i32::try_from(number).map_err(|_| Fail(status::NUM_OVERFLOW));

    let kind = header
        .value(b"ZCMPTYPE")
        .and_then(|value| cards::string(&value))
        .inspect_err(|_| {
            push("required ZCMPTYPE compression keyword not found in");
            push(" imcomp_get_compressed_image_par");
        })?;
    let is_rice = matches!(&kind[..], b"RICE_1" | b"RICE_ONE");
    let is_hcompress = kind == b"HCOMPRESS_1";
    if !is_rice
        && !is_hcompress
        && !matches!(
            &kind[..],
            b"GZIP_1" | b"GZIP_2" | b"BZIP2_1" | b"PLIO_1" | b"NOCOMPRESS"
        )
    {
        push("Unknown image compression type:");
        return fail(status::DATA_DECOMPRESSION_ERR, kind);
    }
    layout.zbitpix = header
        .integer(b"ZBITPIX")
        .and_then(int)
        .map_err(missing("required ZBITPIX compression keyword not found"))?;
    let column = |name: &str| {
        let (number, done) = find_column(columns, name.as_bytes(), false);
        done.map(|()| number)
    };
    let has_no = |name: &str| column(name).is_err_and(|error| error == Fail(status::COL_NOT_FOUND));
    // That they are missing is no reason for messages.
    errors::mark();
    let keeps_all = layout.zbitpix < 0 && has_no("ZZERO") && has_no("ZSCALE");
    errors::clear_to_mark();
    if !keeps_all
        && let Ok(how) = header.value(b"ZQUANTIZ").and_then(|value| cards::string(&value))
        && !matches!(
            &how[..],
            b"NONE" | b"SUBTRACTIVE_DITHER_1" | b"SUBTRACTIVE_DITHER_2" | b"NO_DITHER"
        )
    {
        push("Unknown quantization type:");
        return fail(status::DATA_DECOMPRESSION_ERR, how);
    }
    let _ = header.integer(b"ZDITHER0");
    layout.zndim = header
        .integer(b"ZNAXIS")
        .and_then(int)
        .map_err(missing("required ZNAXIS compression keyword not found"))?;
    match layout.zndim {
        ..1 => return fail(status::BAD_NAXIS, "Compressed image has no data (ZNAXIS < 1)"),
        1..=6 => {}
        _ => return fail(status::BAD_NAXIS, "Compressed image has too many dimensions"),
    }
    let mut tiles: i64 = 1;
    let mut longest: i64 = 1;
    for axis in 0..layout.zndim as usize {
        let name = |root: &str| format!("{root}{}", axis + 1).into_bytes();
        let size = header
            .integer(&name("ZNAXIS"))
            .map_err(missing("required ZNAXISn compression keyword not found"))?;
        let tile = header
            .integer(&name("ZTILE"))
            .unwrap_or(if axis == 0 { size } else { 1 });
        (layout.znaxis[axis], layout.tilesize[axis]) = (size, tile);
        if tile == 0 {
            return broken("invalid ZTILE value = 0 in compressed image");
        } else if tile < 0 {
            return broken("invalid negative ZTILE value in compressed image");
        }
        let overflow = "numerical overflow in imcomp_get_compressed_image_par";
        let Some(last) = size.checked_sub(1) else {
            return broken(overflow);
        };
        let here = last / tile + 1;
        if here < 1 {
            return broken("invalid ZNAXISn or ZTILEn in compressed image (imcomp_get_compressed_image_par)");
        }
        let (Some(all), Some(length)) = (tiles.checked_mul(here), longest.checked_mul(tile)) else {
            return broken(overflow);
        };
        (tiles, longest) = (all, length);
    }
    if tiles != layout.numrows {
        return broken("number of table rows != the number of tiles in compressed image");
    }
    if is_rice {
        let block = header
            .integer(b"ZVAL1")
            .and_then(int)
            .map_err(missing("required ZVAL1 compression keyword not found"))?;
        let is_old = header
            .value(b"ZNAME2")
            .is_ok_and(|value| cards::string(&value).is_ok_and(|name| name == b"NOISEBIT"));
        let mut bytes = 4;
        if !is_old && let Ok(number) = header.integer(b"ZVAL2").and_then(int) {
            bytes = number;
        }
        // Some files have the two the wrong way round.
        if (if block < 16 && bytes > 8 { bytes } else { block }) == 0 {
            return broken("Invalid RICE_1 blocksize = 0  (fits_get_compressed_img_par)");
        }
    } else if is_hcompress {
        header
            .real(b"ZVAL1")
            .map_err(missing("required ZVAL1 compression keyword not found"))?;
        let _ = header.integer(b"ZVAL2");
    }
    let Ok(number) = column("COMPRESSED_DATA") else {
        return broken("couldn't find COMPRESSED_DATA column (fits_get_compressed_img_par)");
    };
    layout.cn_compressed = number;

    // The rest can be missing, and that is no reason for messages.
    errors::mark();
    layout.cn_uncompressed = column("UNCOMPRESSED_DATA").unwrap_or(0);
    layout.cn_gzip_data = column("GZIP_COMPRESSED_DATA").unwrap_or(0);
    let mut constant = |name: &str| match column(name) {
        Ok(number) => number,
        Err(_) => -c_int::from(header.real(name.as_bytes()).is_ok()),
    };
    layout.cn_zscale = constant("ZSCALE");
    layout.cn_zzero = constant("ZZERO");
    layout.cn_zblank = column("ZBLANK").unwrap_or(0);
    if layout.cn_zblank == 0 {
        let number = header
            .integer(b"ZBLANK")
            .and_then(int)
            .or_else(|_| header.integer(b"BLANK").and_then(int));
        if let Ok(number) = number {
            (layout.cn_zblank, layout.zblank) = (-1, number);
        }
    }
    layout.cn_bscale = header.real(b"BSCALE").unwrap_or(1.0);
    layout.cn_bzero = header.real(b"BZERO").unwrap_or(0.0);
    errors::clear_to_mark();
    Ok(())
}

/// The number of the column with this name, counted from 1 (`ffgcno`). The name can have wildcards, or be the number.
/// When there is more than one, the first of them comes with an error, and without any, the number is 0.
pub fn find_column(columns: &[Column], name: &[u8], sees_case: bool) -> (c_int, Done) {
    find_next_column(columns, name, sees_case, None)
}

/// The same behind the column that was found `last`, if there was one. As long as there is another one, it comes with
/// the error that it is not the only one.
pub fn find_next_column(columns: &[Column], name: &[u8], sees_case: bool, last: Option<c_int>) -> (c_int, Done) {
    let mut exact = 0;
    let mut similar = Vec::new();
    for (number, column) in (1..).zip(columns).skip(last.unwrap_or(0) as usize) {
        match matches(name, column.name(), sees_case) {
            (true, true) if exact != 0 => return (exact, Err(Fail(status::COL_NOT_UNIQUE))),
            (true, true) => exact = number,
            (true, false) => similar.push(number),
            _ => {}
        }
    }
    let found = if exact != 0 { &[exact][..] } else { &similar[..] };
    match (found, last) {
        (&[number], None) => return (number, Ok(())),
        (&[number, ..], _) => return (number, Err(Fail(status::COL_NOT_UNIQUE))),
        ([], Some(_)) => return (0, Err(Fail(status::COL_NOT_FOUND))),
        ([], None) => {}
    }
    match cards::whole_long(name) {
        Ok(number) if (1..=columns.len() as i64).contains(&number) => (number as c_int, Ok(())),
        _ => {
            let name = &name[..name.len().min(45)];
            let message = [b"ffgcnn could not find column: ", name].concat();
            (0, fail_line(status::COL_NOT_FOUND, message))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_header_without_an_end_is_not_read_forever() {
        let mut cards: Vec<Card> = Vec::new();
        for (name, value) in [("SIMPLE", "T"), ("BITPIX", "8"), ("NAXIS", "0")] {
            cards.push(cards::legal(&cards::make(name.as_bytes(), value.as_bytes(), b"").unwrap()).unwrap());
        }
        let mut blocks = 0;
        let mut more = |found: &mut Vec<Card>| {
            blocks += 1;
            assert!(blocks < 100_000, "300 MB for one header");
            found.extend([[b' '; 80]; 36]);
            Ok(())
        };
        let cards = Cards {
            found: cards,
            more: &mut more,
        };
        assert_eq!(read(cards, 0, 0).err(), Some(Fail(status::END_OF_FILE)));
    }
}
