//! Damaged files and damaged indexes: errors or some pixels, but no panic, no endless loop and no huge allocation.
//!
//! `TORCHFITS_FUZZ=1000000 cargo test --release --test fuzz` tries more cases than usual.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};
use std::{env, fs, process, thread};

use common::{Example, Random, filled, same};
use torchfits_tiles::Result;
use torchfits_tiles::disk::{Disk, Keep, Reading};
use torchfits_tiles::image::{Image, Options};
use torchfits_tiles::numbers::Type;

/// Counts the bytes in use, and the highest number so far.
struct Counting;
static USED: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        MOST.fetch_max(USED.fetch_add(layout.size(), Relaxed) + layout.size(), Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, memory: *mut u8, layout: Layout) {
        USED.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(memory, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Names the case that caused a panic.
struct Case(u64);

impl Drop for Case {
    fn drop(&mut self) {
        if thread::panicking() {
            eprintln!("this was seed {}", self.0);
        }
    }
}

/// Read a few boxes in any way that there is.
fn read(random: &mut Random, path: &Path) -> Result<Image> {
    let hdu = random.pick(&[None, None, Some(1), Some(1), Some(0)]);
    let options = Options {
        hdu,
        header: hdu.map(|hdu| hdu as u64 * 2880).filter(|_| random.below(2) == 0),
        index: None,
        cell_px: random.pick(&[None, None, Some(32), Some(128), Some(1 << 20), Some(48)]),
        keep: random.pick(&[Keep::Nothing, Keep::Mapped, Keep::Copied]),
        reading: Reading {
            readers: random.pick(&[None, None, Some(1), Some(3)]),
            gap: random.pick(&[None, Some(0), Some(100), Some(u64::MAX)]),
        },
    };
    let image = if random.below(4) > 0 {
        Image::open(path, &options)?
    } else {
        let file = fs::read(path).unwrap();
        Image::from(Disk::from_memory(Arc::new(file)), &options)?
    };
    let layout = image.layout();
    let mut most = 5000;
    let mut side = |&side: &usize| {
        let side = random.below(side.min(most).min(70) + 1);
        most /= side.max(1);
        side
    };
    let shape: Vec<usize> = layout.grid.shape.iter().map(&mut side).collect();
    let mut start = |i: usize| random.below(layout.grid.shape[i % shape.len()] - shape[i % shape.len()] + 1) as i64;
    let starts: Vec<i64> = (0..5 * shape.len()).map(&mut start).collect();
    if random.below(2) == 0 {
        image.explain(&starts, &shape)?;
    }
    let is_raw = random.below(3) == 0;
    let to = if is_raw {
        layout.kind.into()
    } else {
        random.pick(&[Type::F32, Type::F64, layout.values])
    };
    let n = 5 * shape.iter().product::<usize>() * to.size();
    let mut out = vec![0; n + 8];
    let first = out.as_ptr().align_offset(8);
    image.read(
        to,
        is_raw,
        &starts,
        &shape,
        random.pick(&[1, 1, 1, 3]),
        &mut out[first..][..n],
    )?;
    Ok(image)
}

fn read_all(path: &Path, index: Option<&Path>) -> Result<Vec<f32>> {
    let options = Options {
        hdu: None,
        header: None,
        index,
        cell_px: None,
        keep: Keep::Copied,
        reading: Reading::default(),
    };
    let image = Image::open(path, &options)?;
    let shape = &image.layout().grid.shape;
    let starts = vec![0; shape.len()];
    let n = shape.iter().product();
    let values = filled(n, |out| image.read(Type::F32, false, &starts, shape, 1, out));
    Ok(values?.into_iter().map(f32::from_ne_bytes).collect::<Vec<f32>>())
}

fn damage(random: &mut Random, file: &mut Vec<u8>) {
    let numbers = [
        "0",
        "-1",
        "1",
        "2",
        "3",
        "16",
        "97",
        "4294967295",
        "4294967296",
        "9223372036854775807",
        "1E300",
        "T",
        "'",
        "",
    ];
    for _ in 0..1 + random.below(3) {
        let at = random.below(file.len());
        match random.below(8) {
            0 => file[at] = random.next() as u8,
            1 => file[at] ^= 1 << random.below(8),
            // A card of the header gets another value.
            2..=4 => {
                let card = random.below(file.len().min(5760) / 80) * 80;
                let value = format!("{:70}", random.pick(&numbers));
                file[card + 10..card + 80].copy_from_slice(value.as_bytes());
            }
            // Something else in the table, which starts after two blocks of header.
            5 | 6 => {
                let at = (5760 + 4 * random.below(100)).min(file.len() - 4);
                let number = random
                    .pick(&[0, 1, 1 << 31, u32::MAX, file.len() as u32])
                    .wrapping_add(random.below(20) as u32);
                file[at..at + 4].copy_from_slice(&number.to_be_bytes());
            }
            _ => file.truncate(at.max(5764)),
        }
    }
}

#[test]
fn damage_is_survived() {
    let cases = env::var("TORCHFITS_FUZZ").map_or(5_000, |text| text.parse().unwrap());
    let name = |kind: &str| env::temp_dir().join(format!("torchfits-fuzz-{}.{kind}", process::id()));
    let (path, index): (PathBuf, PathBuf) = (name("fits"), name("index"));
    let mut opened = 0;
    let mut example = Example::new(&mut Random(0));
    for seed in 0..cases {
        let _case = Case(seed);
        let random = &mut Random(seed);
        if seed % 20 == 0 {
            example = Example::new(random);
            fs::write(&path, &example.file).unwrap();
            assert!(same(&read_all(&path, None).unwrap(), &example.values), "seed {seed}");
        }
        let mut file = example.file.clone();
        damage(random, &mut file);
        fs::write(&path, &file).unwrap();

        let (used, start) = (USED.load(Relaxed), Instant::now());
        MOST.store(used, Relaxed);
        if let Ok(image) = read(random, &path) {
            opened += 1;
            // A tile that no cutout touched can still be damaged.
            if image.save_index(&index).is_ok() {
                damaged_index(random, &path, &index, image.layout().tiles.len());
            }
        }
        let most = MOST.load(Relaxed) - used;
        assert!(
            most < (32 << 20) + 100 * file.len(),
            "seed {seed}: {most} bytes for a file of {}",
            file.len()
        );
        assert!(start.elapsed() < Duration::from_secs(10), "seed {seed}");
    }
    assert!(
        opened > cases / 10 && opened < cases * 9 / 10,
        "{opened} of {cases} damaged files could be read"
    );
    fs::remove_file(path).unwrap();
    fs::remove_file(index).unwrap();
}

fn damaged_index(random: &mut Random, path: &Path, index: &Path, tiles: usize) {
    let mut bytes = fs::read(index).unwrap();
    let (at, bit) = (random.below(bytes.len()), 1 << random.below(8));
    if random.below(4) == 0 {
        bytes.truncate(at)
    } else {
        bytes[at] ^= bit
    }
    fs::write(index, &bytes).unwrap();
    // Only the entries of tiles that hold floats are not looked at. An index leads to its image, so the headers before
    // it can be damaged.
    if let (Ok(values), Ok(expected)) = (read_all(path, Some(index)), read_all(path, None)) {
        assert!(same(&values, &expected));
    }
    // With new checksums, the damage reaches the code behind them.
    if bytes.len() < 64 {
        return;
    }
    let sum = hash(0, &bytes[..56]);
    bytes[56..64].copy_from_slice(&sum.to_le_bytes());
    let (states, mut start) = (64 + 8 * tiles, 0);
    for tile in 0..tiles {
        let entry = 64 + 8 * tile;
        let Some(end) = bytes.get(entry..entry + 4) else { break };
        let end = u32::from_le_bytes(end.try_into().unwrap()) as usize;
        let Some(packed) = bytes.get(states + start..states.saturating_add(end)) else {
            break;
        };
        let sum = hash(tile as u64, packed) as u32;
        bytes[entry + 4..entry + 8].copy_from_slice(&sum.to_le_bytes());
        start = end;
    }
    fs::write(index, &bytes).unwrap();
    let _ = read_all(path, Some(index));
}

/// As `rust/docs/index-format.md` defines it.
fn hash(start: u64, bytes: &[u8]) -> u64 {
    let step = |hash: u64, word: u64| (hash ^ word).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(32);
    let mut padded = bytes.to_vec();
    padded.resize(bytes.len().next_multiple_of(32), 0);
    let mut lanes = [start; 4];
    for (i, word) in padded.chunks(8).enumerate() {
        lanes[i % 4] = step(lanes[i % 4], u64::from_le_bytes(word.try_into().unwrap()));
    }
    lanes.iter().fold(bytes.len() as u64, |hash, &lane| step(hash, lane))
}
