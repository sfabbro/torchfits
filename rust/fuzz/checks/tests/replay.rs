//! All files of `fuzz/corpus`, and some thousand cases that are made from them, without libFuzzer.
//!
//! `TORCHFITS_FUZZ=100000 cargo test --release -p torchfits-checks` makes so many cases for each target. For a single file:
//! `TORCHFITS_CASE=rice/12ab cargo test -p torchfits-checks`, or any path whose folder has the name of a target.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::{env, fs, thread};

use torchfits_checks::{TARGETS, run};

/// Who counts memory and time has to be alone.
static ALONE: Mutex<()> = Mutex::new(());

/// Says which case has failed, and keeps its bytes.
struct Case<'a> {
    target: &'a str,
    about: String,
    bytes: &'a [u8],
}

impl Drop for Case<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            let folder = env::temp_dir().join("torchfits-finds").join(self.target);
            let path = folder.join(self.about.replace([' ', '/', ','], "-"));
            let is_kept = fs::create_dir_all(&folder)
                .and_then(|()| fs::write(&path, self.bytes))
                .is_ok();
            eprintln!("this was {}: {}", self.target, self.about);
            if is_kept {
                eprintln!(
                    "again: TORCHFITS_CASE={} cargo test -p torchfits-checks",
                    path.display()
                );
            }
        }
    }
}

fn check(target: &str, about: String, bytes: &[u8]) {
    let _case = Case { target, about, bytes };
    run(target, bytes);
}

/// The same seed always gives the same numbers (splitmix64).
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

/// Numbers at which something ends, as text and as bytes.
const TEXTS: [&str; 12] = [
    "0",
    "1",
    "-1",
    "2",
    "255",
    "999",
    "32768",
    "2147483648",
    "4294967295",
    "9223372036854775807",
    "1E300",
    "'",
];

/// Change a few places of a case, or join it with another one.
fn change(random: &mut Random, bytes: &mut Vec<u8>, others: &[(String, Vec<u8>)]) {
    for _ in 0..1 + random.below(4) {
        let at = random.below(bytes.len() + 1);
        let end = (at + 1 + random.below(8)).min(bytes.len());
        match random.below(10) {
            0 => bytes.truncate(at),
            1 => drop(bytes.drain(at..end)),
            2 => bytes.extend_from_within(at..end),
            3 => {
                let text = TEXTS[random.below(TEXTS.len())];
                bytes.splice(at..end, text.bytes()).for_each(drop);
            }
            4 => {
                let number = [0, 1, 0x7f, 0x80, 0xff][random.below(5)];
                bytes[at..end].fill(number);
            }
            5 => {
                let (_, other) = &others[random.below(others.len())];
                bytes.truncate(at);
                bytes.extend(&other[random.below(other.len() + 1)..]);
            }
            _ => {
                if let Some(byte) = bytes.get_mut(at) {
                    *byte ^= 1 << random.below(8);
                }
            }
        }
    }
}

fn corpus(target: &str) -> Vec<(String, Vec<u8>)> {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../corpus").join(target);
    let files = fs::read_dir(&folder).unwrap_or_else(|error| panic!("{}: {error}", folder.display()));
    let mut paths: Vec<PathBuf> = files.map(|file| file.unwrap().path()).collect();
    paths.sort();
    let name = |path: &Path| path.file_name().unwrap().to_string_lossy().into_owned();
    paths.iter().map(|path| (name(path), fs::read(path).unwrap())).collect()
}

/// Go through the corpus of a target, and make more cases of it.
fn replay(target: &str) {
    let _alone = ALONE.lock().unwrap_or_else(PoisonError::into_inner);
    if let Ok(path) = env::var("TORCHFITS_CASE") {
        let path = Path::new(&path);
        let here = Path::new(env!("CARGO_MANIFEST_DIR")).join("../corpus").join(path);
        let path = if path.exists() { path } else { &here };
        if path
            .parent()
            .and_then(Path::file_name)
            .is_some_and(|name| name == target)
        {
            run(target, &fs::read(path).unwrap());
        }
        return;
    }
    let cases: u64 = env::var("TORCHFITS_FUZZ").map_or(300, |text| text.parse().unwrap());
    let corpus = corpus(target);
    assert!(!corpus.is_empty(), "{target} has no corpus");
    for (name, bytes) in &corpus {
        check(target, name.clone(), bytes);
    }
    for seed in 0..cases {
        let mut random = Random(seed);
        let (name, bytes) = &corpus[random.below(corpus.len())];
        let mut bytes = bytes.clone();
        change(&mut random, &mut bytes, &corpus);
        check(target, format!("seed {seed}, from {name}"), &bytes);
    }
}

macro_rules! replay {
    ($($target:ident)*) => {
        $(#[test]
        fn $target() {
            replay(stringify!($target));
        })*

        #[test]
        fn every_target_is_here() {
            let here = [$(stringify!($target)),*];
            assert!(TARGETS.iter().all(|(name, _)| here.contains(name)));
        }
    };
}

replay!(
    rice states plio hcompress deflate deflate_together deflate_parts bzip2 packed_file floats cards headers names file compare image
    parts section stacks index table seen packed_table created numbers formats conditions changes heap unpacked written
);
