//! An open file: its HDUs, the one that is current, moving between them, and everything that changes where they are.
//!
//! All reads and writes end up in [`File::read_at`] and [`File::write_at`]. They know what CFITSIO does at the end of a
//! file: it always has whole records of 2880 bytes when it was written, and the last one may be cut when it is read.

use std::ffi::c_int;
use std::fmt::Display;
use std::ops::Range;

use crate::cards::{self, Card};
use crate::compressed::{Encoding, Request};
use crate::errors::{self, Done, Fail, fail, push};
use crate::header::{Header, matches};
use crate::status;
use crate::storage::{Pieces, Storage, are_all};
use crate::structure::{
    self, ASCII_TBL, BINARY_TBL, CARD, Cards, Column, DATA_UNDEFINED, Hdu, IMAGE_HDU, Layout, MOST_CARDS, RECORD,
    whole_records,
};

/// Any type of HDU, for [`File::move_to_name`].
pub const ANY_HDU: c_int = -1;
/// CFITSIO reads so many bytes and more directly from the file, and that shows when the file ends too early.
const DIRECT: u64 = 8640;
/// Bytes that are moved or added up at once.
const CHUNK: usize = 1 << 18;

const BLANK: Card = [b' '; 80];
const END: Card = {
    let mut card = BLANK;
    [card[0], card[1], card[2]] = *b"END";
    card
};

/// An open file, which is `FITSfile` in C. It starts with the members that `fitsio.h` shows.
#[repr(C)]
pub struct File {
    writemode: c_int,
    logfilesize: i64,
    curhdu: c_int,
    maxhdu: c_int,
    headstart: *const i64,
    /// The current HDU.
    pub layout: Layout,
    // C knows nothing of what follows.
    pub columns: Vec<Column>,
    /// The number of the column that somebody has found by its name last, or 0 (`startcol` in CFITSIO).
    pub found_column: c_int,
    /// The size of the current HDU, if it is an image.
    pub axes: Vec<i64>,
    pub bitpix: i32,
    pub header: Header,
    /// Whether the current HDU was the last one of the file when its header was read.
    pub is_last: bool,
    /// Whether some data of the current HDU were missing in the file when it was loaded.
    pub is_cut_off: bool,
    /// Whether the file ends with the header of the current HDU for now, and its data come later. Then closing the HDU
    /// leaves out everything that belongs to the data.
    pub is_alone: bool,
    /// Whether a last record that is cut stays so when it moves, and nobody takes the file for a whole one then. CFITSIO
    /// fills it up.
    pub keeps_cut: bool,
    /// As the caller wrote it, but without `!`.
    pub name: Vec<u8>,
    /// How the next images are compressed.
    pub request: Request,
    /// How the current one is, if it is new.
    pub encoding: Option<Encoding>,
    storage: Storage,
    /// Where the HDUs start that are known so far, and the one behind them.
    starts: Vec<i64>,
    /// Where [`File::read`] and [`File::write`] go on.
    position: u64,
    /// Whether the disk has failed. A file that ends too early is another matter, although CFITSIO has the same status.
    has_failed: bool,
}

/// Where [`File::insert_blocks`] puts them.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Insert {
    /// Behind the header.
    Header,
    /// Behind the data with their heap.
    Data,
}

// SAFETY: its pointers lead to what it owns, and only C uses them.
#[allow(unsafe_code)]
unsafe impl Send for File {}

impl File {
    /// A file that exists. Nothing is known about it before the first HDU is loaded with [`File::begin`].
    pub fn new(name: &[u8], storage: Storage, is_writable: bool) -> File {
        File {
            writemode: c_int::from(is_writable),
            logfilesize: 0,
            curhdu: 0,
            maxhdu: 0,
            headstart: std::ptr::null(),
            layout: Layout::empty(0),
            columns: Vec::new(),
            found_column: 0,
            axes: Vec::new(),
            bitpix: 0,
            header: Header::default(),
            is_last: false,
            is_cut_off: false,
            is_alone: false,
            keeps_cut: false,
            name: name.to_vec(),
            request: Request::default(),
            encoding: None,
            storage,
            starts: vec![0, 0],
            position: 0,
            has_failed: false,
        }
    }

    /// A file for new HDUs, which come behind those that it has. Nobody looks at these, so all of their bytes stay.
    pub fn behind(name: &[u8], storage: Storage) -> File {
        let mut file = File::new(name, storage, true);
        let end = file.size();
        // How many there are does not matter, only that there is a first one.
        (file.starts, file.curhdu, file.maxhdu) = (vec![0, end, end], 1, 1);
        file.layout = Layout::empty(end);
        file
    }

    /// Read the first header.
    pub fn begin(&mut self) -> Done {
        self.load(0)
    }

    /// Bring the members up to date that only C looks at. This has to happen after every call.
    pub fn publish(&mut self) {
        self.logfilesize = self.storage.size() as i64;
        self.headstart = self.starts.as_ptr();
        self.layout.tfield = self.columns.len() as c_int;
        self.layout.tableptr = if self.columns.is_empty() {
            std::ptr::null()
        } else {
            self.columns.as_ptr()
        };
    }

    pub fn storage(&self) -> &Storage {
        &self.storage
    }

    pub fn is_writable(&self) -> bool {
        self.writemode != 0
    }

    /// The number of the current HDU, counted from 0.
    pub fn current(&self) -> c_int {
        self.curhdu
    }

    /// Where the current HDU starts.
    pub fn start(&self) -> i64 {
        self.starts[self.curhdu as usize]
    }

    /// Where the next HDU starts, or will start.
    pub fn next_start(&self) -> i64 {
        self.starts[self.curhdu as usize + 1]
    }

    /// The number of bytes that the file has, with those that are not on disk yet.
    pub fn size(&self) -> i64 {
        self.storage.size() as i64
    }

    // ---- moving ----

    /// Move to the HDU with this number, counted from 1 (`ffmahd`). If that fails, the current one stays, except that a
    /// file that is written may already have moved a part of the way.
    pub fn move_to(&mut self, number: c_int) -> Done {
        self.travel(number, true)
    }

    /// The same for a file in which nothing has changed yet. All HDUs on the way keep their bytes. Usually, whoever
    /// leaves one that can be written puts it in order, even if they have not touched it.
    pub fn go_to(&mut self, number: c_int) -> Done {
        self.travel(number, false)
    }

    fn travel(&mut self, number: c_int, finishes: bool) -> Done {
        if number < 1 {
            return Err(Fail(status::BAD_HDU_NUM));
        }
        while self.curhdu + 1 != number {
            let index = (number - 1).min(self.maxhdu + 1);
            self.step(index, finishes).inspect_err(|&error| {
                if error != Fail(status::END_OF_FILE) {
                    push(format!("Failed to move to HDU number {number} (ffmahd)."));
                }
            })?;
        }
        Ok(())
    }

    /// Move to an HDU if there is one. Nothing follows a header that is damaged. But when the disk fails, nobody knows
    /// what there is, and a new HDU could take the place of others.
    fn move_if_there(&mut self, number: c_int) -> Done<bool> {
        self.has_failed = false;
        match self.move_to(number) {
            Err(error) if self.has_failed => Err(error),
            done => Ok(done.is_ok()),
        }
    }

    fn step(&mut self, index: c_int, finishes: bool) -> Done {
        if self.starts[index as usize] >= self.size() {
            return Err(Fail(status::END_OF_FILE));
        }
        if finishes {
            self.finish()?;
        }
        self.load(index).inspect_err(|_| {
            // As CFITSIO does. This also takes back what was changed only in memory.
            let _ = self.understand();
        })
    }

    /// Read the header of an HDU whose place is known, and make it the current one.
    fn load(&mut self, index: c_int) -> Done {
        let start = self.starts[index as usize];
        self.seek(start, false)?;
        let mut more = |cards: &mut Vec<Card>| self.read_cards((start + cards.len() as i64 * CARD) as u64, cards);
        let cards = Cards {
            found: Vec::new(),
            more: &mut more,
        };
        let hdu = structure::read(cards, index as usize, start)?;
        let hdu = self.with_next(hdu)?;
        self.encoding = None;
        self.curhdu = index;
        self.maxhdu = self.maxhdu.max(index);
        let size = self.size();
        self.install(hdu);
        self.is_cut_off = self.end_of_data() > size;
        Ok(())
    }

    /// Read the cards from here to the end of the block, or as many as the file has. That there are no more is an error
    /// only for somebody who needs the next one.
    fn read_cards(&mut self, at: u64, cards: &mut Vec<Card>) -> Done {
        let (record, size) = (RECORD as u64, CARD as u64);
        let mut count = (record - at % record) / size;
        if !self.is_writable() {
            count = count.min(self.storage.size().saturating_sub(at) / size).max(1);
        }
        let mut block = [BLANK; 36];
        let block = &mut block[..count as usize];
        self.read_at(at, block.as_flattened_mut())?;
        cards.extend_from_slice(block);
        Ok(())
    }

    /// Decide where the next HDU begins, if that is not certain.
    fn with_next(&mut self, mut hdu: Hdu) -> Done<Hdu> {
        if hdu.next_by_standard != hdu.next && self.may_begin(hdu.next_by_standard)? {
            hdu.next = hdu.next_by_standard;
        }
        Ok(hdu)
    }

    fn install(&mut self, hdu: Hdu) {
        self.header = hdu.header;
        self.layout = hdu.layout;
        self.columns = hdu.columns;
        self.axes = hdu.axes;
        self.bitpix = hdu.bitpix;
        self.is_last = hdu.next >= self.size();
        let next = self.curhdu as usize + 1;
        self.starts.resize(self.starts.len().max(next + 1), 0);
        self.starts[next] = hdu.next;
        // For a file that is only in memory, CFITSIO makes room for a whole HDU at once.
        if self.storage.is_scratch && hdu.next <= i64::MAX - RECORD {
            self.storage.grow(hdu.next as u64);
        }
    }

    /// Whether an extension begins here, or the file ends. When the disk fails, nobody knows.
    fn may_begin(&mut self, at: i64) -> Done<bool> {
        let mut name = [0; 8];
        let there = self.size().saturating_sub(at);
        if there >= name.len() as i64 {
            self.read_at(at as u64, &mut name)?;
        }
        Ok(there <= 0 || name == *b"XTENSION")
    }

    /// Understand the cards that are in memory once more.
    fn understand(&mut self) -> Done {
        let start = self.start();
        let end = self.layout.headend.max(self.layout.datastart - RECORD);
        let mut found = self.cards().to_vec();
        found.resize(((end - start) / CARD) as usize, BLANK);
        found.push(END);
        let mut more = |_: &mut Vec<Card>| Err(Fail(status::END_OF_FILE));
        let cards = Cards { found, more: &mut more };
        let hdu = structure::read(cards, self.curhdu as usize, start)?;
        let hdu = self.with_next(hdu)?;
        self.install(hdu);
        Ok(())
    }

    /// Take over what an earlier handle on the same file found out: where the HDUs start, and the one behind them.
    /// Moving to one of them then needs no other header. Nothing happens if that contradicts what is known already, or
    /// if the file can change.
    pub fn know(&mut self, starts: &[i64]) {
        let is_new = starts.len() > self.starts.len() && starts.starts_with(&self.starts);
        let is_sound = starts.is_sorted_by(|a, b| a < b) && starts.iter().all(|start| start % RECORD == 0);
        if is_new && is_sound && !self.is_writable() {
            self.starts = starts.to_vec();
            self.maxhdu = starts.len() as c_int - 2;
        }
    }

    /// The number of HDUs (`ffthdu`). One that has just begun does not count yet.
    pub fn count(&mut self) -> Done<c_int> {
        let here = self.curhdu + 1;
        if self.layout.datastart == DATA_UNDEFINED {
            return Ok(here - 1);
        }
        let mut last = here;
        if !self.is_writable() && here <= self.maxhdu {
            // All of them up to there were read before.
            last = self.maxhdu + 1;
            self.move_to(last)?;
        }
        while self.move_if_there(last + 1)? {
            last += 1;
        }
        self.move_to(here)?;
        Ok(last)
    }

    /// The type of the current HDU (`ffghdt`). One with a compressed image is an image.
    pub fn kind(&mut self) -> Done<c_int> {
        if self.curhdu == 0 && self.layout.headend == 0 {
            return Ok(IMAGE_HDU);
        }
        self.define()?;
        Ok(if self.layout.compressimg != 0 {
            IMAGE_HDU
        } else {
            self.layout.hdutype
        })
    }

    /// Move to the first HDU of this type, or of any, whose EXTNAME or HDUNAME is `name`, and whose EXTVER is `version`
    /// unless that is 0 (`ffmnhd`).
    pub fn move_to_name(&mut self, kind: c_int, name: &[u8], version: c_int) -> Done {
        let here = self.curhdu + 1;
        for number in 1.. {
            if !self.move_if_there(number)? {
                break;
            }
            let its_kind = self.kind()?;
            let is_compressed = self.layout.compressimg != 0;
            if kind != ANY_HDU && its_kind != kind && !(is_compressed && kind == BINARY_TBL) {
                continue;
            }
            self.header.next = 1;
            let mut is_named = |root: &[u8]| {
                let value = self.header.value(root).and_then(|value| cards::string(&value));
                value.is_ok_and(|value| matches(name, &value, false).1)
            };
            if (is_named(b"EXTNAME") || is_named(b"HDUNAME"))
                && (version == 0 || self.header.integer(b"EXTVER").unwrap_or(1) as c_int == version)
            {
                return Ok(());
            }
        }
        self.move_to(here)?;
        Err(Fail(status::BAD_HDU_NUM))
    }

    // ---- the current HDU ----

    /// Make sure that it is known where the data are. As long as the header is written, that is still open.
    pub fn define(&mut self) -> Done {
        if self.layout.datastart == DATA_UNDEFINED {
            self.redefine()
        } else {
            Ok(())
        }
    }

    /// End the header, and understand it again after it was changed (`ffrdef`).
    pub fn redefine(&mut self) -> Done {
        if !self.is_writable() {
            return Ok(());
        }
        if self.layout.datastart != DATA_UNDEFINED {
            if self.layout.hdutype != IMAGE_HDU {
                self.header.next = 1;
                let rows = self.header.integer(b"NAXIS2").unwrap_or(self.layout.numrows);
                // More rows were written, and nobody has changed NAXIS2 since.
                if self.layout.numrows > rows && self.layout.origrows == rows {
                    self.set_number(b"NAXIS2", self.layout.numrows)?;
                }
            }
            if self.layout.heapsize > 0 {
                self.header.next = 1;
                if self.header.integer(b"PCOUNT")? != self.layout.heapsize {
                    self.set_number(b"PCOUNT", self.layout.heapsize)?;
                }
            }
        }
        self.end_header()?;
        self.understand()
    }

    fn set_number(&mut self, name: &[u8], number: i64) -> Done {
        self.header.next = 1;
        let at = self.header.search(name)?;
        self.set_value(at, name, number.to_string().as_bytes())
    }

    /// Give a keyword that exists another value, and keep the comment.
    pub fn set_value(&mut self, at: usize, name: &[u8], value: &[u8]) -> Done {
        let old = self.cards()[at];
        let (_, comment) = cards::parse(cards::text(&old))?;
        self.replace(at, &cards::legal(&cards::make(name, value, comment)?)?)
    }

    /// Write the card END and the blanks around it, unless they are there (`ffwend`).
    pub(crate) fn end_header(&mut self) -> Done {
        let headend = self.layout.headend;
        if self.layout.datastart == DATA_UNDEFINED {
            self.layout.datastart = (headend / RECORD + 1) * RECORD;
        }
        let mut tail = vec![BLANK; ((self.layout.datastart - headend) / CARD) as usize];
        // Room for more cards comes before it, but never a whole block.
        let end = (self.layout.datastart - RECORD - headend).max(0) / CARD;
        tail[end as usize] = END;
        let mut there = vec![BLANK; tail.len()];
        if self.size() >= self.layout.datastart {
            self.read_at(headend as u64, there.as_flattened_mut())?;
        }
        let is_done = there.iter().all(|card| *card == BLANK || *card == END) && there[end as usize] == END;
        if !is_done {
            self.put(headend as u64, tail.as_flattened())
                .inspect_err(|_| push("Error while writing END card (ffwend)."))?;
        }
        Ok(())
    }

    /// End the header with room for so many more cards. If the data have a place already, everything behind the header
    /// moves, unless there is enough room (`ffhdef` does nothing then).
    pub fn reserve(&mut self, cards: i64) -> Done {
        if cards < 1 {
            return Ok(());
        }
        let end = |file: &File| file.layout.headend.saturating_add(cards.saturating_mul(CARD));
        self.check_header(end(self))?;
        let is_open = self.layout.datastart == DATA_UNDEFINED;
        self.define()?;
        let more = (end(self) / RECORD + 1) * RECORD - self.layout.datastart;
        if !is_open {
            return self.insert_blocks(more / RECORD, Insert::Header);
        }
        self.layout.datastart += more;
        self.move_starts(more);
        Ok(())
    }

    /// Whether the last block of the header can be the one with the byte `end`. Nobody could read a longer one again.
    pub(crate) fn check_header(&self, end: i64) -> Done {
        const MOST_BYTES: i64 = MOST_CARDS as i64 * CARD / RECORD * RECORD;
        if end.saturating_sub(self.start()) >= MOST_BYTES {
            let message = format!("a header cannot have more than {} cards", MOST_BYTES / CARD);
            return fail(status::KEY_OUT_BOUNDS, message);
        }
        Ok(())
    }

    /// Everything behind the current HDU is now so many bytes further back.
    fn move_starts(&mut self, bytes: i64) {
        for start in &mut self.starts[self.curhdu as usize + 1..] {
            *start = start.saturating_add(bytes);
        }
    }

    /// Put the current HDU in order before it is left (`ffchdu`).
    pub fn finish(&mut self) -> Done {
        if !self.is_writable() {
            return Ok(());
        }
        let mut work = || {
            self.redefine()?;
            if self.is_alone {
                return Ok(());
            }
            if self.layout.heapsize > 0 {
                self.update_formats()?;
            }
            self.fill_up()
        };
        work().inspect_err(|_| push(format!("Error while closing HDU number {} (ffchdu).", self.curhdu)))
    }

    /// Say in TFORM how long the longest array of each column with variable length is (`ffuptf`).
    fn update_formats(&mut self) -> Done {
        let layout = &self.layout;
        let (row, start) = (layout.rowlength, layout.datastart);
        // Rows without bytes are all the same, and there can be any number of them.
        let rows = if row == 0 {
            layout.numrows.min(1)
        } else {
            layout.numrows
        };
        let mut found = Vec::new();
        self.header.next = 1;
        for (index, column) in self.columns.iter().enumerate() {
            let name = format!("TFORM{}", index + 1).into_bytes();
            let format = self
                .header
                .value(&name)
                .and_then(|value| cards::string(&value))
                .inspect_err(|_| {
                    push("Error while updating variable length vector TFORMn values (ffuptf).");
                })?;
            let is = |kind| format.first() == Some(&kind) || format.get(1) == Some(&kind);
            if is(b'P') || is(b'Q') {
                if column.tdatatype >= 0 {
                    return Err(Fail(status::NOT_VARI_LEN));
                }
                let at = self.header.next - 1;
                let is_short = column.format()[..2].contains(&b'P');
                found.push((at, name, format, column.tbcol, is_short, 0i64));
            }
        }
        if found.is_empty() {
            return Ok(());
        }
        let mut number = 0;
        while number < rows {
            let row = number
                .checked_mul(row)
                .and_then(|at| at.checked_add(start))
                .ok_or(Fail(status::BAD_ROW_NUM))?;
            for (.., column, is_short, longest) in &mut found {
                let mut length = [0; 8];
                let room = if *is_short { &mut length[4..] } else { &mut length[..] };
                self.read_at(row.saturating_add(*column) as u64, room)?;
                *longest = i64::from_be_bytes(length).max(*longest);
            }
            number += 1;
            if self.storage.bytes().is_some_and(|bytes| row >= bytes.len() as i64) {
                // All others are 0 as well, however many there are, if the last one exists.
                number = number.max(rows - 1);
            }
        }
        for (at, name, format, .., longest) in found {
            let kept = &format[..format.iter().position(|&c| c == b'(').unwrap_or(format.len())];
            let length = format!("({:.0})", longest as f64); // as CFITSIO, also beyond 2^53
            if kept.len() + length.len() + 2 > cards::LONGEST_VALUE {
                return fail(status::BAD_TFORM, "Error assembling TFORMn string (ffuptf).");
            }
            let mut value = [b"'", kept, length.as_bytes()].concat();
            value.resize(value.len().max(9), b' ');
            value.push(b'\'');
            self.set_value(at, &name, &value)?;
        }
        Ok(())
    }

    /// Fill the last record of the data, unless that was done (`ffpdfl`). If the file ends before, it gets longer.
    pub(crate) fn fill_up(&mut self) -> Done {
        if self.layout.heapstart == 0 {
            return Ok(());
        }
        let end = self.end_of_data();
        if !(0..=i64::MAX - RECORD).contains(&end) {
            return Err(Fail(status::BAD_HEAP_PTR));
        }
        let mut room = [0; RECORD as usize];
        let mut there = &mut room[..(whole_records(end) - end) as usize];
        let (mut start, fill) = (end as u64, self.fill());
        let has_fill = !there.is_empty();
        if !has_fill {
            // Then the last byte of the data tells whether all of them are there.
            start -= 1;
            there = &mut room[..1];
        }
        self.has_failed = false;
        let is_there = self.read_at(start, there);
        // Nobody writes over a byte that could not be read.
        if self.has_failed || is_there.is_ok() && (!has_fill || are_all(there, fill)) {
            return is_there;
        }
        there.fill(fill);
        self.put(start, there)
            .inspect_err(|_| push("Error writing Data Unit fill bytes (ffpdfl)."))
    }

    /// Let the file end with the data of the current HDU, which is the last one.
    pub(crate) fn cut(&mut self) -> Done {
        let end = whole_records(self.end_of_data()) as u64;
        self.storage.truncate(end).map_err(|error| self.unwritable(error))?;
        self.fill_up()
    }

    /// What records are filled up with.
    pub(crate) fn fill(&self) -> u8 {
        if self.layout.hdutype == ASCII_TBL { b' ' } else { 0 }
    }

    /// BITPIX of the image, also when it is compressed (`ffgidt`).
    pub fn type_of_image(&mut self) -> Done<i32> {
        self.define()?;
        let name: &[u8] = match (self.layout.hdutype, self.layout.compressimg) {
            (IMAGE_HDU, _) => b"BITPIX",
            (_, 0) => return Err(Fail(status::NOT_IMAGE)),
            _ => b"ZBITPIX",
        };
        self.header.next = 0;
        i32::try_from(self.header.integer(name)?).map_err(|_| Fail(status::NUM_OVERFLOW))
    }

    /// The axes of the image, also when it is compressed (`ffgisz`).
    pub fn size_of_image(&mut self) -> Done<&[i64]> {
        self.define()?;
        match (self.layout.hdutype, self.layout.compressimg) {
            (IMAGE_HDU, _) => Ok(&self.axes),
            (_, 0) => Err(Fail(status::NOT_IMAGE)),
            _ => Ok(&self.layout.znaxis[..self.layout.zndim as usize]),
        }
    }

    // ---- changes to the file ----

    /// Begin a new HDU at the end of the file, unless the current one is still empty (`ffcrhd`).
    pub fn add_hdu(&mut self) -> Done {
        if self.layout.headend == self.start() {
            return Ok(());
        }
        while self.move_if_there(self.curhdu + 2)? {}
        self.finish()?;
        let start = self.starts[self.maxhdu as usize + 1];
        self.begin_write(start as u64, 1)?;
        self.encoding = None;
        self.maxhdu += 1;
        self.curhdu = self.maxhdu;
        self.install(Hdu {
            header: Header::default(),
            layout: Layout::empty(start),
            columns: Vec::new(),
            axes: Vec::new(),
            bitpix: 0,
            next: start,
            next_by_standard: start,
        });
        self.is_cut_off = false;
        Ok(())
    }

    /// Insert empty blocks behind the header or behind the data of the current HDU, and move everything that follows
    /// (`ffiblk`).
    pub fn insert_blocks(&mut self, count: i64, place: Insert) -> Done {
        if count <= 0 {
            return Ok(());
        }
        self.define()?;
        let (at, fill) = match place {
            Insert::Header => (self.layout.datastart, b' '),
            Insert::Data => (whole_records(self.end_of_data()), self.fill()),
        };
        let bytes = count.saturating_mul(RECORD);
        self.check_writable()?;
        if place == Insert::Header {
            self.check_header(at.saturating_add(bytes - 1))?;
        }
        let end = self.whole_end(at)?;
        // If the disk has no room for all of it, that shows before anything changes.
        self.take_room(end.max(at).checked_add(bytes).ok_or(Fail(status::NEG_FILE_POS))?)?;
        if end > at {
            self.move_bytes(at, end - at, bytes)?;
        }
        self.put_fill(at, bytes, fill)?;
        if self.keeps_cut && end > at && end % RECORD != 0 {
            // To write the last record has made it whole.
            let done = self.storage.truncate((end + bytes) as u64);
            done.map_err(|error| self.unwritable(error))?;
        }
        if place == Insert::Header {
            self.layout.datastart += bytes;
        }
        self.move_starts(bytes);
        Ok(())
    }

    /// Make sure that the disk has room for a file that is so long.
    pub fn take_room(&mut self, size: i64) -> Done {
        self.begin_write(size as u64, 0)?;
        self.storage
            .reserve(size as u64)
            .map_err(|error| self.unwritable(error))
    }

    /// The same for somebody who needs a little more again and again, and should not ask the system each time.
    pub(crate) fn take_room_ahead(&mut self, size: i64) -> Done {
        const AT_ONCE: u64 = 1 << 16;
        let ahead = (size as u64 / AT_ONCE + 1) * AT_ONCE;
        if self.is_writable() && self.storage.reserve(ahead).is_ok() {
            return Ok(());
        }
        // There may still be room for this one.
        self.take_room(whole_records(size))
    }

    /// Remove blocks at the end of the data of the current HDU, and move everything that follows (`ffdblk`).
    pub fn remove_blocks(&mut self, count: i64) -> Done {
        if count <= 0 {
            return Ok(());
        }
        let from = whole_records(self.end_of_data());
        let bytes = count.saturating_mul(RECORD);
        let end = match self.mark() {
            // Whatever this byte is, it goes away. The caller has moved the data of this HDU by now, and an error would
            // leave them under the old header.
            Some(mark) if from >= 0 => mark as i64,
            _ => self.whole_end(from)?,
        };
        if end > from {
            self.move_bytes(from, end - from, -bytes)
                .inspect_err(|_| push("Error deleting FITS blocks (ffdblk)"))?;
        }
        self.storage
            .truncate((end.max(from) - bytes).max(0) as u64)
            .map_err(|error| self.unwritable(error))?;
        self.move_starts(-bytes);
        Ok(())
    }

    /// Where the last record ends that can be moved, when everything from `at` on is. A record that is cut is made
    /// whole first, unless it should stay as it is. A cut that hides data is an error before anything has changed, and
    /// so is a place before the file, which comes from a header that claims less than no data.
    fn whole_end(&mut self, at: i64) -> Done<i64> {
        if at < 0 {
            return Err(Fail(status::NEG_FILE_POS));
        }
        let size = self.size();
        let last = size - size % RECORD;
        if self.keeps_cut && size - last > 1 {
            return Ok(size);
        }
        if last < size && at < size {
            match self.read_at(last as u64, &mut [0; RECORD as usize]) {
                Err(Fail(status::END_OF_FILE)) => return Ok(last), // a mark behind the last record, which nobody needs
                done => done?,
            }
            self.make_whole(last as u64, size as u64)?;
        }
        Ok(self.size())
    }

    /// Move bytes by so many, forward or back, and fill the place that they leave (`ffshft`).
    pub fn shift(&mut self, at: i64, length: i64, by: i64) -> Done {
        let (Ok(_), Ok(_), Some(end)) = (u64::try_from(at), u64::try_from(length), at.checked_add(length)) else {
            return Err(Fail(status::NEG_FILE_POS));
        };
        self.move_bytes(at, length, by)?;
        let from = if by < 0 { end.saturating_add(by) } else { at };
        if from >= self.size() {
            return Err(Fail(status::END_OF_FILE));
        }
        self.put_fill(from, by.saturating_abs(), self.fill())
    }

    pub(crate) fn move_bytes(&mut self, at: i64, length: i64, by: i64) -> Done {
        let mut chunk = vec![0; length.min(CHUNK as i64) as usize];
        let mut done = 0;
        while done < length {
            let part = &mut chunk[..(length - done).min(CHUNK as i64) as usize];
            // The last bytes first when they move forward, so that none is overwritten before it was read.
            let from = if by > 0 {
                at + length - done - part.len() as i64
            } else {
                at + done
            };
            let moved = from
                .checked_add(by)
                .and_then(|to| u64::try_from(to).ok())
                .ok_or(Fail(status::NEG_FILE_POS));
            let work = self
                .read_at(from as u64, part)
                .and_then(|()| self.write_at(moved?, part));
            work.inspect_err(|_| push("Error while shifting block (ffshft)"))?;
            done += part.len() as i64;
            // From now on, nothing makes the file longer, so a full disk cannot leave a part of the bytes behind.
            let rest = (length - done) as u64;
            let start = if by > 0 { at } else { at + done };
            if done >= by {
                let moved = self.storage.shift(start as u64, rest, by);
                let moved = moved.map_err(|error| self.unwritable(error));
                if moved.inspect_err(|_| push("Error while shifting block (ffshft)"))? {
                    break;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn put_fill(&mut self, at: i64, length: i64, fill: u8) -> Done {
        let chunk = vec![fill; length.min(CHUNK as i64) as usize];
        let mut done = 0;
        while done < length {
            let part = &chunk[..(length - done).min(CHUNK as i64) as usize];
            self.write_at(at.saturating_add(done) as u64, part)?;
            done += part.len() as i64;
        }
        Ok(())
    }

    // ---- bytes ----

    /// Fill `out` with the bytes of the file from `at` on. Large arrays do not take a detour.
    pub fn read_at(&mut self, at: u64, out: &mut [u8]) -> Done {
        let end = at.saturating_add(out.len() as u64);
        if end > self.mark().unwrap_or(self.storage.size()) {
            self.reach(at, end)?;
        }
        let there = self.storage.size().saturating_sub(at).min(out.len() as u64);
        let (out, missing) = out.split_at_mut(there as usize);
        missing.fill(self.fill());
        self.storage.read(at, out).map_err(|error| {
            self.has_failed = true;
            errors::push_reason(&error);
            self.unreadable()
        })
    }

    /// A read goes past the end of the file. When the file can be written, a record that is cut counts as whole, and
    /// becomes so if it belongs to the current data. Everything else is an error, and which one depends on where and
    /// how CFITSIO notices it.
    fn reach(&mut self, at: u64, end: u64) -> Done {
        let record = RECORD as u64;
        let size = self.storage.size();
        let there = size % record;
        let last = size - there;
        let is_memory = self.storage.file().is_none();
        let is_long = end - at >= DIRECT;
        if at >= size && (!self.is_writable() || there == 0 || at >= last + record) {
            return Err(Fail(status::END_OF_FILE));
        }
        if there == 1
            && (at >= last || (end == size && !is_long))
            && (self.mark().is_some() || (self.is_writable() && self.is_cut()))
        {
            let mut mark = [0];
            let done = self.storage.read(last, &mut mark);
            return match mark[0] {
                0 | b'\n' | b' ' if done.is_ok() => Err(Fail(status::END_OF_FILE)),
                _ if is_memory => Err(Fail(status::END_OF_FILE)),
                _ => Err(self.unreadable()),
            };
        }
        if end <= size {
            return Ok(());
        }
        if self.is_writable() && there != 0 && !self.is_cut() {
            if self.has_data_in(last) {
                self.make_whole(last, size)?;
            }
            if end <= last + record {
                return Ok(());
            }
        } else if there != 0 && !self.is_writable() && !is_long {
            return Err(self.unreadable());
        }
        if is_memory || (there == 0 && !is_long) {
            Err(Fail(status::END_OF_FILE))
        } else {
            Err(self.unreadable())
        }
    }

    /// One byte behind the last record is a mark that some systems used to write. This is where it is.
    fn mark(&self) -> Option<u64> {
        let last = self.storage.size().wrapping_sub(1);
        (last.is_multiple_of(RECORD as u64) && !self.has_data_in(last)).then_some(last)
    }

    /// Whether a record belongs to the data of the current HDU.
    fn has_data_in(&self, record: u64) -> bool {
        self.layout.datastart != DATA_UNDEFINED && (self.layout.datastart..self.next_start()).contains(&(record as i64))
    }

    /// Whether the file ends within the data of the current HDU.
    fn is_cut(&self) -> bool {
        let start = self.layout.datastart;
        start != DATA_UNDEFINED && (start..self.end_of_data()).contains(&self.size())
    }

    /// Whether nothing of the current table comes behind its rows.
    pub fn ends_with_rows(&self) -> bool {
        self.layout.heapsize == 0 && self.layout.gap() == 0
    }

    /// Where the data of the current HDU end, with their heap. THEAP can be wrong, but rows are never behind the end.
    fn end_of_data(&self) -> i64 {
        let layout = &self.layout;
        let end = layout.heapstart.saturating_add(layout.heapsize);
        let rows = layout.rowlength.saturating_mul(layout.numrows);
        let end = layout.datastart.saturating_add(end.max(rows));
        // With a gap before the heap, this can be too far.
        if layout.gap() > 0 {
            end.min(self.next_start())
        } else {
            end
        }
    }

    /// Write bytes anywhere, also behind the end of the file.
    pub fn write_at(&mut self, at: u64, bytes: &[u8]) -> Done {
        self.put(at, bytes)?;
        if (at as i64) < self.layout.headend && at.saturating_add(bytes.len() as u64) as i64 > self.start() {
            self.refresh_cards(at, bytes.len())?;
        }
        Ok(())
    }

    /// The same without a look at the cards in memory.
    pub(crate) fn put(&mut self, at: u64, bytes: &[u8]) -> Done {
        self.begin_write(at, bytes.len())?;
        self.storage.write(at, bytes).map_err(|error| self.unwritable(error))
    }

    /// Write many bytes, of which `make` makes one piece after the other, as [`Storage::write_pieces`] says.
    pub fn put_pieces(
        &mut self,
        at: u64,
        length: usize,
        pieces: Pieces,
        make: impl Fn(usize, &mut [u8]) + Sync,
    ) -> Done {
        self.begin_write(at, length)?;
        let done = self.storage.write_pieces(at, length, pieces, make);
        done.map_err(|error| self.unwritable(error))
    }

    /// Let `work` write bytes from `at` on without this file, which cannot go to other threads. It tells where they
    /// end. When it fails, the file does not get longer.
    pub fn write_behind(&mut self, at: u64, work: impl FnOnce(&mut Storage) -> torchfits_tiles::Result<u64>) -> Done {
        let size = self.storage.size();
        self.begin_write(at, 1)?;
        match work(&mut self.storage) {
            Ok(end) => self.begin_write(end.max(1) - 1, 1),
            Err(error) => {
                let _ = self.storage.truncate(size);
                Err(match error {
                    torchfits_tiles::Error::Argument(text) => {
                        push(text);
                        Fail(status::DATA_COMPRESSION_ERR)
                    }
                    torchfits_tiles::Error::File(why) => self.unwritable(why),
                })
            }
        }
    }

    fn check_writable(&self) -> Done {
        if self.is_writable() {
            Ok(())
        } else {
            fail(status::READONLY_FILE, "Error: trying to write to READONLY file.")
        }
    }

    /// Make sure that so many bytes can be written, and that the file has whole records with them.
    fn begin_write(&mut self, at: u64, length: usize) -> Done {
        self.check_writable()?;
        let end = at
            .checked_add(length as u64)
            .filter(|&end| end <= i64::MAX as u64 - RECORD as u64);
        let end = end.ok_or(Fail(status::NEG_FILE_POS))?;
        if length > 0 {
            self.make_whole(at, end)?;
        }
        Ok(())
    }

    /// Give the file whole records up to the one with the byte before `end`. All bytes from `at` to `end` are about to
    /// be written. What is new in the records around them is filled up, and records before them are zero.
    fn make_whole(&mut self, at: u64, end: u64) -> Done {
        let record = RECORD as u64;
        let size = self.storage.size();
        let last = end.next_multiple_of(record);
        if last <= size {
            return Ok(());
        }
        let old = self.mark().filter(|&mark| at <= mark + 1).unwrap_or(size);
        let fill = [self.fill(); RECORD as usize];
        for (from, to) in [((at - at % record).max(old), at), (end.max(old), last)] {
            if from < to && (fill[0] != 0 || from < size) {
                let done = self.storage.write(from, &fill[..(to - from) as usize]);
                done.map_err(|error| self.unwritable(error))?;
            }
        }
        self.storage.grow(last);
        Ok(())
    }

    fn unreadable(&self) -> Fail {
        push("Error reading data buffer from file:");
        push(&self.name);
        Fail(status::READ_ERROR)
    }

    fn unwritable(&self, why: impl Display) -> Fail {
        push("Error writing data buffer to file:");
        push(&self.name);
        // CFITSIO does not say why. That the disk is full is good to know.
        push(why.to_string());
        Fail(status::WRITE_ERROR)
    }

    /// Go to a place in the file, for [`File::read`] and [`File::write`] (`ffmbyt`). With `may_grow`, that can be
    /// behind its end, and the file grows.
    pub fn seek(&mut self, at: i64, may_grow: bool) -> Done {
        let Ok(at) = u64::try_from(at) else {
            return Err(Fail(status::NEG_FILE_POS));
        };
        if may_grow {
            if self.is_writable() {
                self.make_whole(at, at.saturating_add(1))?;
            }
        } else if at >= self.storage.size() || self.mark().is_some_and(|mark| at >= mark) {
            self.reach(at, at.saturating_add(1))?;
        }
        self.position = at;
        Ok(())
    }

    /// Read what comes next.
    pub fn read(&mut self, out: &mut [u8]) -> Done {
        self.read_at(self.position, out)?;
        self.position += out.len() as u64;
        Ok(())
    }

    /// Write what comes next.
    pub fn write(&mut self, bytes: &[u8]) -> Done {
        self.write_at(self.position, bytes)?;
        self.position += bytes.len() as u64;
        Ok(())
    }

    /// Add the next blocks to a checksum (`ffcsum`): a sum of 32-bit numbers in which every overflow counts as one.
    pub fn checksum(&mut self, blocks: i64, sum: u32) -> Done<u32> {
        let mut rest = blocks.max(0).saturating_mul(RECORD);
        let mut chunk = vec![0; rest.min(CHUNK as i64 / RECORD * RECORD) as usize];
        let mut sum = u64::from(sum);
        while rest > 0 {
            let part = rest.min(chunk.len() as i64) as usize;
            self.read(&mut chunk[..part])?;
            sum += chunk[..part]
                .as_chunks()
                .0
                .iter()
                .map(|&word| u64::from(u32::from_be_bytes(word)))
                .sum::<u64>();
            while sum > u64::from(u32::MAX) {
                sum = (sum & u64::from(u32::MAX)) + (sum >> 32);
            }
            rest -= part as i64;
        }
        Ok(sum as u32)
    }

    // ---- a header for itself ----

    /// A copy in memory of the current HDU without its data. What happens to its header changes nothing here before
    /// [`File::take_header`].
    pub fn header_alone(&self) -> File {
        let (start, end) = (self.start(), self.layout.datastart);
        let mut bytes = self.cards().as_flattened().to_vec();
        bytes.resize((end - start) as usize, b' ');
        let mut copy = File::new(&self.name, Storage::memory(bytes), true);
        // It has the same number, because the first HDU of a file begins in another way than the others.
        (copy.curhdu, copy.maxhdu) = (self.curhdu, self.curhdu);
        copy.starts = vec![0; self.curhdu as usize + 1];
        copy.starts.push(end - start);
        copy.layout = self.layout.clone();
        copy.layout.headend -= start;
        copy.layout.datastart -= start;
        (copy.columns, copy.axes, copy.bitpix) = (self.columns.clone(), self.axes.clone(), self.bitpix);
        copy.header = Header::new(self.cards().to_vec());
        (copy.is_last, copy.is_alone) = (true, true);
        copy
    }

    /// Give the current HDU the header of a copy that [`File::header_alone`] has made. What is behind it moves once,
    /// however many cards are new.
    pub fn take_header(&mut self, mut copy: File) -> Done {
        copy.end_header()?;
        let start = self.start();
        let more = copy.layout.datastart - (self.layout.datastart - start);
        self.insert_blocks(more / RECORD, Insert::Header)?;
        let new = copy.storage.bytes().unwrap_or_default();
        let mut old = vec![0; new.len()];
        self.read_at(start as u64, &mut old)?;
        let differs = |(old, new): (&u8, &u8)| old != new;
        if let Some(first) = old.iter().zip(new).position(differs) {
            let last = old.iter().zip(new).rposition(differs).unwrap_or(first);
            self.put(start as u64 + first as u64, &new[first..=last])?;
        }
        self.layout.headend = start + copy.layout.headend;
        self.header = copy.header;
        Ok(())
    }

    // ---- the end ----

    /// Give everything to the system that is not in the file yet (`ffflsh`).
    pub fn flush(&mut self) -> Done {
        self.storage.flush().map_err(|error| self.unwritable(error))
    }

    /// Hear whether the system had room for everything, after [`File::settle`] and before [`File::flush`].
    pub fn hand_over(&mut self) -> Done {
        self.storage.hand_over().map_err(|error| self.unwritable(error))
    }

    /// Whether a new file is [still in memory](Storage::is_small), all of it.
    pub fn is_small(&mut self) -> Done<bool> {
        self.storage.is_small().map_err(|error| self.unwritable(error))
    }

    /// [Flush](File::flush) after the header knows all rows. How long the longest array is has to wait for
    /// [`File::finish`], which looks at every one.
    pub fn save_rows(&mut self) -> Done {
        self.redefine()?;
        self.fill_up()?;
        self.flush()
    }

    /// Let what comes behind the data of the last HDU take the place of the bytes that fill its last record, as if the
    /// file ended before them. If all of that is taken back, they are there again.
    pub fn free_fill(&mut self) -> Done {
        let end = self.end_of_data();
        if self.is_last && (0..RECORD).contains(&(self.size() - end)) {
            self.storage
                .free_end(end as u64, self.fill())
                .map_err(|_| Fail(status::READ_ERROR))?;
        }
        Ok(())
    }

    /// The same in the middle of a change, so that everything else comes after it.
    pub fn settle(&mut self) -> Done {
        self.storage.settle().map_err(|error| self.unwritable(error))
    }

    /// Say that the file is whole now, to those who [wait](Storage::shared) for that.
    pub fn rest(&self) {
        self.storage.rest();
    }

    /// Give up all changes since the last [`File::flush`]. The file is as it was then, unless some of the bytes that it
    /// had were written over already. Then the result is where.
    pub fn undo(&mut self) -> Option<Range<u64>> {
        self.storage.undo();
        self.storage.lost()
    }

    /// Come to an end. What remains is a file that has to be closed, if there is one.
    pub fn end(self) -> Done<Option<std::fs::File>> {
        self.storage.finish().map_err(|_| {
            push("failed to copy memory file to file (mem_close_comp)");
            Fail(status::FILE_NOT_CLOSED)
        })
    }

    /// Put the current HDU in order, write everything, and go on with the HDU as the file has it now (`ffflus`).
    pub fn save(&mut self) -> Done {
        let finished = self
            .finish()
            .inspect_err(|_| push("ffflus could not close the current HDU."));
        let flushed = self.flush();
        let encoding = self.encoding.take();
        let done = finished.and(flushed).and_then(|()| self.load(self.curhdu));
        self.encoding = encoding;
        done.inspect_err(|_| push("ffflus could not reopen the current HDU."))
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;

    /// A new HDU goes behind the last one. When the disk fails on the way there, that is not known, and the new one
    /// would take the place of others.
    #[test]
    fn a_disk_that_fails_is_not_the_end_of_the_file() {
        const ROWS: usize = 200;
        let hdu = |first: &str| {
            let cards = [
                first,
                "BITPIX  = 8",
                "NAXIS   = 2",
                "NAXIS1  = 2880",
                "NAXIS2  = 200",
                "END",
            ];
            let header = cards.map(|card| format!("{card:80}")).concat();
            [format!("{header:2880}").into_bytes(), vec![0; ROWS * 2880]].concat()
        };
        let extension = hdu("XTENSION= 'IMAGE   '");
        let bytes = [hdu("SIMPLE  = T"), extension.clone(), extension.clone(), extension].concat();
        let path = std::env::temp_dir().join(format!("torchfits-failing-{}.fits", std::process::id()));
        let begin = Instant::now();
        std::fs::write(&path, &bytes).unwrap();
        let disk = std::fs::File::options().read(true).write(true).open(&path).unwrap();
        let storage = Storage::disk(disk.try_clone().unwrap(), begin).unwrap();
        let mut file = File::new(b"failing", storage, true);
        file.begin().unwrap();

        disk.set_len(bytes.len() as u64 / 2).unwrap();
        for _ in 0..2 {
            assert_eq!(file.count(), Err(Fail(status::READ_ERROR)));
            assert_eq!(file.move_to_name(ANY_HDU, b"X", 0), Err(Fail(status::READ_ERROR)));
            assert!(file.add_hdu().is_err());
            assert_eq!(disk.metadata().unwrap().len(), bytes.len() as u64 / 2);
        }
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(file.count(), Ok(4));
        assert_eq!(file.move_to_name(ANY_HDU, b"X", 0), Err(Fail(status::BAD_HDU_NUM)));
        file.add_hdu().unwrap();
        assert_eq!((file.current(), file.start()), (4, bytes.len() as i64));
        std::fs::remove_file(path).unwrap();
    }
}
