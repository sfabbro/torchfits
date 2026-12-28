//! Files that are packed as a whole, with gzip, bzip2 or compress. They are unpacked into memory when they are opened,
//! and packed with gzip when they are closed.
//!
//! A packed file that ends too early is like any other file that does: what is there can be read. Whoever opens it
//! should tell the user, because a single wrong bit can also look like that. Memory grows with what comes out. The size
//! that somebody wrote into the file only says for how much there should be room, and room takes no memory before
//! something is written there.

use std::fs::File;
use std::io::{self, ErrorKind};

use bolide_base::{memory, pool};
use bolide_pack::bzip2;
use bolide_pack::deflate::{self, Job, Jobs, Packer, Parts, Trouble, Unpacker, Wrapper};

const GZIP: &[u8] = &[0x1f, 0x8b];
const BZIP2: &[u8] = b"BZ";
const COMPRESS: &[u8] = &[0x1f, 0x9d];
/// Old formats that CFITSIO recognizes and cannot unpack: zip, pack and lzh.
const OTHERS: [&[u8]; 3] = [b"PK", &[0x1f, 0x1e], &[0x1f, 0xa0]];

/// Whether a file that begins with these bytes is packed.
pub fn is_packed(start: [u8; 2]) -> bool {
    [GZIP, BZIP2, COMPRESS].contains(&&start[..]) || OTHERS.contains(&&start[..])
}

/// What has packed a file that begins with these bytes. This is stricter than [`is_packed`], and knows some packers of
/// today as well, for whoever tells a user what the file is.
pub fn packer(start: &[u8]) -> Option<&'static str> {
    const PACKERS: [(&[u8], &str); 8] = [
        (GZIP, "gzip"),
        (b"BZh", "bzip2"),
        (COMPRESS, "compress"),
        (b"PK\x03\x04", "zip"),
        (&[0x1f, 0x1e], "pack"),
        (&[0x1f, 0xa0], "lzh"),
        (b"\xfd7zXZ", "xz"),
        (b"\x28\xb5\x2f\xfd", "zstd"),
    ];
    let found = PACKERS.iter().find(|(magic, _)| start.starts_with(magic));
    found.map(|&(_, name)| name)
}

/// What came out of a packed file.
pub struct Unpacked {
    pub bytes: Vec<u8>,
    /// Whether the end of the packed file is missing. Its checksum stood there, so nobody could check these bytes. What
    /// `compress` wrote has none, and does not show it.
    pub is_cut: bool,
}

/// All that was packed. It is an error when there is nothing.
pub fn unpack(packed: &[u8]) -> io::Result<Unpacked> {
    let mut bytes = Vec::new();
    let is_cut = match packed.get(..2) {
        Some(GZIP) => unpack_gzip(packed, &mut bytes),
        Some(BZIP2) => unpack_bzip2(packed, &mut bytes),
        Some(COMPRESS) => unpack_codes(packed, &mut bytes).map(|()| false),
        _ => Err(ErrorKind::Unsupported.into()),
    }?;
    if bytes.is_empty() {
        return Err(ErrorKind::UnexpectedEof.into());
    }
    // There was a guess for how much there should be room.
    if bytes.capacity() / 2 > bytes.len() {
        bytes.shrink_to_fit();
    }
    Ok(Unpacked { bytes, is_cut })
}

/// Unpack all members of a gzip file, and say whether the last one is cut. Most files have a single one. Tools that use
/// several threads write several, one after the other. Something else behind them does not count.
fn unpack_gzip(packed: &[u8], out: &mut Vec<u8>) -> io::Result<bool> {
    let mut rest = packed;
    if let Some((bytes, read)) = unpack_members(packed).or_else(|| unpack_together(packed)) {
        *out = bytes;
        rest = &packed[read..];
    } else if let Some(size) = deflate::size_of_all(packed)
        && out.try_reserve_exact(size + deflate::ROOM_BEHIND).is_ok()
    {
        memory::prefer_large_pages(out.spare_capacity_mut());
    }
    let mut unpacker = Unpacker::default();
    while rest.starts_with(GZIP) {
        match unpacker.unpack_more(rest, Wrapper::Gzip, usize::MAX, out) {
            Ok(read) => rest = &rest[read..],
            Err(Trouble::Cut) => return Ok(true),
            Err(Trouble::Invalid) => return Err(ErrorKind::InvalidData.into()),
            Err(Trouble::TooLong) => return Err(ErrorKind::OutOfMemory.into()),
        }
    }
    Ok(false)
}

/// Unpack a long stream of gzip on several threads, if that works. Returns how many bytes it has as well.
fn unpack_together(packed: &[u8]) -> Option<(Vec<u8>, usize)> {
    let threads = pool::available();
    let mut parts = Parts::new(packed, threads)?;
    memory::prefer_large_pages(parts.room());
    pool::run(parts.count(), threads, |part| parts.unpack(part));
    parts.finish()
}

/// Unpack the members at the beginning that say how long they are, on several threads, if there are enough of them and
/// all are right. Returns how many bytes they have as well.
fn unpack_members(packed: &[u8]) -> Option<(Vec<u8>, usize)> {
    /// Fewer take no longer one after the other.
    const FEWEST: usize = 4;
    /// So many make a part, from which up to 1 MB comes out.
    const TOGETHER: usize = 16;
    let mut sizes = Vec::new();
    let mut read = 0;
    while let Some(member) = sizes_of(&packed[read..]) {
        read += member.0;
        sizes.push(member);
    }
    if sizes.len() < FEWEST {
        return None;
    }
    let size = sizes.iter().map(|&(_, size)| size).sum();
    let mut bytes = memory::zeros(size).ok()?;
    bytes.truncate(size);
    let (mut packed, mut out) = (packed, &mut bytes[..]);
    let parts = sizes.chunks(TOGETHER).map(|sizes| {
        let sum = |of: fn(&(usize, usize)) -> usize| sizes.iter().map(of).sum::<usize>();
        Some(Members {
            packed: packed.split_off(..sum(|&(packed, _)| packed))?,
            out: out.split_off_mut(..sum(|&(_, size)| size))?,
            are_right: true,
        })
    });
    let parts = parts.collect::<Option<Vec<_>>>()?;
    let unpack = |mut members: Members| {
        Unpacker::default().unpack_each(Wrapper::Gzip, &mut members);
        (members.are_right && members.out.is_empty()).then_some(()).ok_or(())
    };
    pool::run_each(parts, pool::available(), unpack).ok()?;
    Some((bytes, read))
}

/// How many bytes the member at the beginning has, and how many come out of it, if it says so. Those from `bgzip` do
/// that in an extra field, and none of them holds more than 64 KB.
fn sizes_of(packed: &[u8]) -> Option<(usize, usize)> {
    // The field has 6 bytes: its name, the size of what follows, and that of the whole member less 1.
    let &[0x1f, 0x8b, 8, 4, _, _, _, _, _, _, 6, 0, b'B', b'C', 2, 0, low, high] = packed.first_chunk()? else {
        return None;
    };
    let member = packed.get(..=u16::from_le_bytes([low, high]).into())?;
    let size = u32::from_le_bytes(*member.last_chunk()?) as usize;
    (size <= 1 << 16).then_some((member.len(), size))
}

/// Members that follow each other, and room for what they say that they hold.
struct Members<'a> {
    packed: &'a [u8],
    out: &'a mut [u8],
    are_right: bool,
}

impl<'a> Jobs<'a> for Members<'a> {
    type Label = ();

    fn next(&mut self) -> Option<Job<'a, ()>> {
        let (packed, size) = sizes_of(self.packed)?;
        Some(Job {
            packed: self.packed.split_off(..packed)?,
            out: self.out.split_off_mut(..size)?,
            label: (),
        })
    }

    fn done(&mut self, job: Job<'a, ()>, result: Result<(usize, usize), Trouble>) {
        self.are_right &= result == Ok((job.packed.len(), job.out.len()));
    }
}

/// The same as [`unpack_gzip`] for bzip2, whose blocks have checksums of their own.
fn unpack_bzip2(packed: &[u8], out: &mut Vec<u8>) -> io::Result<bool> {
    /// So many blocks for each thread, because some take longer than others.
    const FOR_EACH_THREAD: usize = 2;
    let threads = pool::available();
    let mut at_once = if threads > 1 { FOR_EACH_THREAD * threads } else { 1 };
    let mut rest = packed;
    while rest.starts_with(BZIP2) {
        let run = |n: usize, work: &(dyn Fn(usize) + Sync)| pool::run(n, threads, work);
        rest = &rest[bzip2::unpack_together(rest, at_once, &run, out)..];
        if !rest.starts_with(BZIP2) {
            break;
        }
        // The next one is damaged, or cut, or from before 1997.
        match bzip2::unpack_more(rest, out) {
            Ok(read) => rest = &rest[read..],
            Err(error) if error.kind() == ErrorKind::UnexpectedEof => return Ok(true),
            Err(error) => return Err(error),
        }
        // Many like it can follow, and it would take too long to begin with several blocks for each of them.
        at_once = 1;
    }
    Ok(false)
}

/// What `compress` wrote: numbers of 9 bits and more, lowest bits first. Each one is a byte, or something that was
/// there already: what an earlier number stood for, with the byte that followed it.
fn unpack_codes(packed: &[u8], out: &mut Vec<u8>) -> io::Result<()> {
    const CLEAR: usize = 256;
    let [_, _, flags, packed @ ..] = packed else {
        return Ok(());
    };
    let widest = usize::from(flags & 0x1f);
    let can_clear = flags & 0x80 != 0;
    if !(9..=16).contains(&widest) {
        return Err(ErrorKind::InvalidData.into());
    }
    let first = CLEAR + usize::from(can_clear);
    // Where in `out` numbers from `first` on have their bytes, and how many.
    let mut known: Vec<(usize, usize)> = Vec::new();
    let mut last = None;
    let mut width = 9;
    // Numbers come in groups of eight. When the width changes, the rest of a group is empty.
    let mut group = packed;
    let mut index = 0;
    loop {
        let is_full = width < widest && first + known.len() >= 1 << width;
        if is_full || index == 8 {
            group = group.get(width..).unwrap_or_default();
            index = 0;
            width += usize::from(is_full);
        }
        let from = index * width;
        if from + width > group.len() * 8 {
            return Ok(());
        }
        let bytes = group[from / 8..].iter().take(3);
        let bits = bytes.rev().fold(0, |bits, &byte| bits << 8 | usize::from(byte));
        let code = bits >> (from % 8) & ((1 << width) - 1);
        index += 1;
        if code == CLEAR && can_clear {
            known.clear();
            last = None;
            group = group.get(width..).unwrap_or_default();
            (index, width) = (0, 9);
            continue;
        }
        if let Some((at, length)) = last
            && first + known.len() < 1 << widest
        {
            known.push((at, length + 1));
        }
        let begin = out.len();
        if let Ok(byte) = u8::try_from(code) {
            out.push(byte);
        } else {
            let (at, length) = *known.get(code - first).ok_or(ErrorKind::InvalidData)?;
            out.try_reserve(length).map_err(|_| ErrorKind::OutOfMemory)?;
            // The last byte can be the first one that comes out here.
            for at in at..at + length {
                out.push(out[at]);
            }
        }
        last = Some((begin, out.len() - begin));
    }
}

/// Pack everything into a new file, as fast as it goes.
pub fn pack(bytes: &[u8], file: &File) -> io::Result<()> {
    Packer::default().pack_into(bytes, Wrapper::Gzip, file)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpacks_long_files() {
        // Numbers with some noise. They take a few megabytes, so several threads unpack them.
        let mut number = 1_u32;
        let mut noise = || {
            number = number.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (number >> 25) as u16
        };
        let numbers = (0..2_000_000).map(|i| 1000 + (i / 5000) as u16 + noise());
        let bytes: Vec<u8> = numbers.flat_map(u16::to_be_bytes).collect();
        let packed = |bytes: &[u8]| {
            let mut out = Vec::new();
            Packer::default().pack_into(bytes, Wrapper::Gzip, &mut out).unwrap();
            out
        };
        let (mut long, short) = (packed(&bytes), packed(b"short"));
        let whole = |packed: &[u8]| unpack(packed).ok().filter(|unpacked| !unpacked.is_cut).unwrap().bytes;
        assert!(whole(&long) == bytes);
        for (behind, more) in [(&short[..], &b"short"[..]), (b"something else", b"")] {
            assert!(whole(&[&long, behind].concat()) == [&bytes, more].concat());
        }
        assert!(whole(&[&short[..], &long].concat()) == [b"short", &bytes[..]].concat());

        let part = unpack(&long[..long.len() / 2]).unwrap();
        assert!(part.is_cut && part.bytes.len() > bytes.len() / 3 && bytes.starts_with(&part.bytes));
        let begun = unpack(&[&long[..], b"\x1f\x8b"].concat()).unwrap();
        assert!(begun.is_cut && begun.bytes == bytes);
        let middle = long.len() / 2;
        long[middle] ^= 1;
        assert!(unpack(&long).is_err());
    }

    fn members(kind: &[u8], contents: &[&[u8]]) -> Vec<Vec<u8>> {
        let pack = |content: &&[u8]| {
            let mut out = Vec::new();
            if kind == GZIP {
                Packer::default().pack_into(content, Wrapper::Gzip, &mut out).unwrap();
            } else {
                bzip2::Packer::default().pack(content, &mut out);
            }
            out
        };
        contents.iter().map(pack).collect()
    }

    /// What `bgzip` writes: members of 65,280 bytes that say how long they are, and an empty one at the end.
    fn members_with_sizes(content: &[u8]) -> Vec<Vec<u8>> {
        let contents: Vec<_> = content.chunks(65_280).chain([&b""[..]]).collect();
        let with_size = |member: Vec<u8>| {
            let [low, high] = u16::try_from(member.len() + 7).unwrap().to_le_bytes();
            let start = [0x1f, 0x8b, 8, 4, 0, 0, 0, 0, 0, 255, 6, 0, b'B', b'C', 2, 0, low, high];
            [&start, &member[10..]].concat()
        };
        members(GZIP, &contents).into_iter().map(with_size).collect()
    }

    #[test]
    fn members_that_say_how_long_they_are_get_several_threads() {
        let content: Vec<u8> = (0..400_000_u32)
            .flat_map(|i| (i.wrapping_mul(i) >> 12).to_be_bytes())
            .collect();
        let all = members_with_sizes(&content);
        let file = all.concat();
        assert_eq!(unpack_members(&file), Some((content.clone(), file.len())));
        let whole = |file: &[u8]| unpack(file).ok().filter(|unpacked| !unpacked.is_cut).unwrap().bytes;
        // Others can follow them, or stand in front of them, or something else.
        let other = members(GZIP, &[b"short"]).concat();
        assert!(whole(&[&file[..], &other].concat()) == [&content[..], b"short"].concat());
        assert!(whole(&[&other[..], &file].concat()) == [b"short", &content[..]].concat());
        assert!(whole(&[&file[..], b"something else"].concat()) == content);
        // The end can be missing.
        let (begin, size) = (all[..9].concat().len(), all[9].len());
        let cut = unpack(&file[..begin + 100]).unwrap();
        assert!(cut.is_cut && cut.bytes.len() >= 9 * 65_280 && content.starts_with(&cut.bytes));
        // A wrong bit is an error, if it is not only about where the next one begins.
        for (at, is_right) in [(16, true), (30, false), (size - 6, false), (size - 1, false)] {
            let mut file = file.clone();
            file[begin + at] ^= 1;
            assert_eq!(unpack(&file).is_ok_and(|unpacked| unpacked.bytes == content), is_right);
        }
    }

    #[test]
    fn what_is_missing_is_said() {
        let content: Vec<u8> = (0..100_u32).flat_map(|i| (i * i).to_be_bytes()).collect();
        for kind in [GZIP, BZIP2] {
            let two = members(kind, &[&content, b"more"]);
            let all = two.concat();
            for size in 2..all.len() {
                let unpacked = unpack(&all[..size]);
                let Ok(Unpacked { bytes, is_cut }) = unpacked else {
                    // Nothing has come out yet.
                    assert!(size < two[0].len(), "{size}");
                    continue;
                };
                assert!([&content[..], b"more"].concat().starts_with(&bytes), "{size}");
                // One byte of the next one does not say what it is.
                assert_eq!(is_cut, size != two[0].len() && size != two[0].len() + 1, "{size}");
                assert!(size < two[0].len() || bytes.len() >= content.len(), "{size}");
            }
        }
    }

    #[test]
    fn empty_members_take_no_time() {
        for kind in [GZIP, BZIP2] {
            let one = members(kind, &[b"", b"content"]);
            let file = [one[0].repeat(250_000), one[1].clone()].concat();
            let begin = std::time::Instant::now();
            let unpacked = unpack(&file).unwrap();
            assert!(unpacked.bytes == b"content" && !unpacked.is_cut);
            // It would take minutes to look for the best way again for each of them.
            assert!(begin.elapsed().as_secs() < 5, "{:?}", begin.elapsed());
            // They have no room that was only a guess.
            assert!(unpacked.bytes.capacity() < 1000);
        }
    }
}
