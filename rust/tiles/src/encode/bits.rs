//! Codes of any length, one after the other in bytes, the highest bits first.

/// The most bits that [`Writer::put`] takes at once.
pub const MOST_BITS: u32 = 56;

#[derive(Default)]
pub struct Writer {
    /// Everything before `end` is complete. After it is some room, and nothing that counts.
    bytes: Vec<u8>,
    end: usize,
    /// The bits after `end`, the first one highest: fewer than 8, and then zeros.
    buffer: u64,
    used: u32,
}

impl Writer {
    /// Write a code of `n` bits, from 0 to `MOST_BITS`. The higher bits of `code` are zero.
    #[inline(always)]
    pub fn put(&mut self, code: u64, n: u32) {
        // This stores 8 bytes every time, without asking how many of them are complete.
        self.buffer |= code << 1 << (63 - self.used - n);
        match self.bytes.get_mut(self.end..self.end + 8) {
            Some(room) => room.copy_from_slice(&self.buffer.to_be_bytes()),
            None => self.grow(),
        }
        let used = self.used + n;
        self.end += (used / 8) as usize;
        self.buffer <<= used & !7;
        self.used = used % 8;
    }

    #[cold]
    fn grow(&mut self) {
        self.bytes.resize(2 * self.bytes.len() + 64, 0);
        self.bytes[self.end..self.end + 8].copy_from_slice(&self.buffer.to_be_bytes());
    }

    /// Write `n` zeros and a one.
    pub fn put_zeros_and_one(&mut self, mut n: u32) {
        while n >= MOST_BITS {
            self.put(0, MOST_BITS);
            n -= MOST_BITS;
        }
        self.put(1, n + 1);
    }

    /// Forget everything, but keep the memory.
    pub fn clear(&mut self) {
        (self.end, self.buffer, self.used) = (0, 0, 0);
    }

    /// All bytes so far. The last one is filled up with zeros.
    pub fn finish(&mut self) -> &[u8] {
        self.put(0, (8 - self.used) % 8);
        &self.bytes[..self.end]
    }
}
