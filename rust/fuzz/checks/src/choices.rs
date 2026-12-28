//! Turns the bytes of a case into choices.

/// Choices that some bytes make, one after the other. When there are no more bytes, every choice is the first one.
pub struct Choices<'a>(&'a [u8]);

impl<'a> Choices<'a> {
    pub fn new(bytes: &'a [u8]) -> Choices<'a> {
        Choices(bytes)
    }

    pub fn byte(&mut self) -> u8 {
        self.0.split_off_first().copied().unwrap_or(0)
    }

    pub fn yes(&mut self) -> bool {
        self.byte() & 1 == 1
    }

    /// Eight bytes as a number, the lowest one first.
    pub fn number(&mut self) -> u64 {
        u64::from_le_bytes([(); 8].map(|()| self.byte()))
    }

    /// From 0 up to `n`, without `n`. Small limits take one byte, others two or four, so that few bytes say much.
    pub fn below(&mut self, n: usize) -> usize {
        let number = match n {
            0..=0x100 => self.byte().into(),
            0x101..=0x1_0000 => usize::from(u16::from_le_bytes([self.byte(), self.byte()])),
            _ => u32::from_le_bytes([(); 4].map(|()| self.byte())) as usize,
        };
        number % n.max(1)
    }

    pub fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len())]
    }

    /// The next bytes, or as many as are left.
    pub fn bytes(&mut self, n: usize) -> &'a [u8] {
        let (bytes, rest) = self.0.split_at(n.min(self.0.len()));
        self.0 = rest;
        bytes
    }

    /// All bytes that are left.
    pub fn rest(&mut self) -> &'a [u8] {
        std::mem::take(&mut self.0)
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whole numbers of 32 bits in as many bytes as a choice says, so that small ones take few bytes. `n` are wanted,
    /// and the last ones repeat the first ones when the bytes are too few.
    pub fn numbers(&mut self, n: usize, bytepix: usize) -> Vec<i32> {
        let size = 1 + self.below(bytepix);
        let bytes = self.rest();
        let read = |bytes: &[u8]| {
            let number = bytes.iter().fold(0_i64, |number, &byte| number << 8 | i64::from(byte));
            // Small numbers have a sign as well, except in bytes.
            let shift = 64 - 8 * bytes.len();
            if bytepix == 1 {
                number as i32
            } else {
                (number << shift >> shift) as i32
            }
        };
        let some: Vec<i32> = bytes.chunks_exact(size).take(n).map(read).collect();
        if some.is_empty() {
            return vec![0; n];
        }
        some.iter().copied().cycle().take(n).collect()
    }
}
