//! What the tests of whole files share.

use std::path::PathBuf;

pub const BLOCK: usize = 2880;

/// The bytes of an HDU with these cards.
pub fn hdu(cards: &[&str], data: &[u8]) -> Vec<u8> {
    let mut bytes: Vec<u8> = cards
        .iter()
        .chain(&["END"])
        .flat_map(|card| format!("{card:80}").into_bytes())
        .collect();
    bytes.resize(bytes.len().next_multiple_of(BLOCK), b' ');
    bytes.extend(data);
    bytes.resize(bytes.len().next_multiple_of(BLOCK), 0);
    bytes
}

/// A file on disk that goes away at the end.
pub struct Temporary(pub PathBuf);

impl Temporary {
    pub fn new(name: &str, bytes: &[u8]) -> Temporary {
        let path = std::env::temp_dir().join(format!("torchfits-{}-{name}.fits", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        Temporary(path)
    }

    pub fn name(&self) -> &str {
        self.0.to_str().unwrap()
    }
}

impl Drop for Temporary {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).ok();
    }
}

/// Numbers that look like chance, and are the same each time.
pub struct Random(u64);

impl Default for Random {
    fn default() -> Random {
        Random(0x9e37_79b9_7f4a_7c15)
    }
}

impl Random {
    pub fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % limit as u64) as usize
    }

    /// Change up to three bytes of a file, mostly in what its cards say, or cut it.
    pub fn damage(&mut self, good: &[u8]) -> Vec<u8> {
        let mut bytes = good.to_vec();
        for _ in 0..=self.below(3) {
            let block = self.below(bytes.len() / BLOCK);
            let at = block * BLOCK + self.below(BLOCK / 80) * 80 + self.below(40);
            let letters = b" 0123456789-+.'/=TFEND&\x00\xff";
            bytes[at] = letters[self.below(letters.len())];
        }
        if self.below(10) == 0 {
            bytes.truncate(self.below(good.len()));
        }
        bytes
    }
}
