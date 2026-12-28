//! The random numbers of subtractive dithering, as the FITS standard 4.0 fixes them.

const COUNT: usize = 10_000;

/// All numbers that are ever used. Sequence `i` starts at place `500 * RANDOM[i]` and runs to the end.
static RANDOM: [f32; COUNT] = {
    let mut random = [0.0; COUNT];
    let (mut seed, mut i) = (1_u64, 0);
    while i < COUNT {
        seed = seed * 16_807 % 2_147_483_647;
        random[i] = (seed as f64 / 2_147_483_647.0) as f32;
        i += 1;
    }
    assert!(seed == 1_043_618_065, "the standard gives the last seed as a check");
    random
};

/// `USED[i]` is the length of all sequences before `i`.
static USED: [usize; COUNT + 1] = {
    let mut used = [0; COUNT + 1];
    let mut i = 0;
    while i < COUNT {
        used[i + 1] = used[i] + COUNT - start(i);
        i += 1;
    }
    used
};

const fn start(sequence: usize) -> usize {
    (RANDOM[sequence] * 500.0) as usize
}

/// The random numbers for the pixels of a tile from `pixel` on. There can be fewer of them than there are pixels, and
/// then the next call goes on. A tile starts with the sequence of its own number, and when that is used up, it takes
/// the following ones.
pub fn numbers(tile: usize, pixel: usize) -> &'static [f32] {
    let sequence = tile % COUNT;
    if let Some(numbers) = RANDOM
        .get(start(sequence) + pixel..)
        .filter(|numbers| !numbers.is_empty())
    {
        return numbers;
    }
    let place = (USED[sequence] + pixel) % USED[COUNT];
    let sequence = USED.partition_point(|&used| used <= place) - 1;
    &RANDOM[start(sequence) + place - USED[sequence]..]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows_the_standard_pixel_by_pixel() {
        for tile in [0, 1, 4_711, 9_999, 10_000, 123_456] {
            let (mut sequence, mut place) = (tile % COUNT, start(tile % COUNT));
            for pixel in 0..50_000 {
                assert_eq!(numbers(tile, pixel)[0], RANDOM[place]);
                place += 1;
                if place == COUNT {
                    sequence = (sequence + 1) % COUNT;
                    place = start(sequence);
                }
            }
        }
    }

    #[test]
    fn starts_over_after_the_last_sequence() {
        let all = USED[COUNT];
        assert_eq!(numbers(3, all + 17), numbers(3, 17));
        assert_eq!(numbers(3, 5 * all + 60_000), numbers(3, 60_000));
    }
}
