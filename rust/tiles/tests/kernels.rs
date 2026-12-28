//! The built-in kernels against the formulas that `rust/docs/contract.md` gives.

mod common;

use common::{Random, encode, filled, same};
use torchfits_tiles::kernels::{Kernels, Scaling};
use torchfits_tiles::rice::{Rice, State, decode};

/// Compress pixels, decode them cell by cell, and compare every pixel and the last state.
#[test]
fn cells_decode_to_the_pixels_that_were_encoded() {
    for seed in 0..3000 {
        let random = &mut Random(seed);
        let (bytepix, block) = (random.pick(&[1, 2, 4]), random.pick(&[16, 32]));
        let n = 1 + random.below(700);
        let pixels = random.pixels(n, bytepix);
        let stream = encode(random, &pixels, bytepix, block);
        let mut state = State {
            bit: 8 * bytepix as u32,
            last: pixels[0],
        };
        let cell_px = block * (1 + random.below(8));
        for cell in pixels.chunks(cell_px) {
            let mut decoded = vec![0; cell.len()];
            state = decode(
                &stream.bytes,
                state,
                Rice {
                    bytepix,
                    block: block as i32,
                },
                &mut decoded,
            );
            assert_eq!(decoded, cell, "seed {seed}");
            assert_eq!(state.last, *cell.last().unwrap(), "seed {seed}");
        }
        assert_eq!(state.bit as usize, stream.count, "seed {seed}");
    }
}

#[test]
fn any_bytes_and_any_state_are_safe() {
    for seed in 0..20_000 {
        let random = &mut Random(seed);
        let n = random.below(60);
        let mut stream = random.bytes(n);
        if random.below(3) == 0 {
            stream.fill(random.pick(&[0, 1, 0xff]));
        }
        let bit = random.pick(&[0, 8, 100, 8 * stream.len() as u32, u32::MAX - 40, u32::MAX]);
        let from = State {
            bit,
            last: random.next() as i32,
        };
        let mut pixels = vec![0; 1 + random.below(300)];
        let rice = Rice {
            bytepix: random.pick(&[1, 2, 4]),
            block: random.pick(&[16, 32]),
        };
        decode(&stream, from, rice, &mut pixels);
    }
}

#[test]
fn values_follow_the_formula_of_the_contract() {
    for seed in 0..2000 {
        let random = &mut Random(seed);
        let n = random.below(100);
        let zero_code = -2147483646;
        let stored: Vec<i32> = (0..n)
            .map(|_| random.pick(&[zero_code, 5, 0, i32::MIN, i32::MAX, seed as i32]))
            .collect();
        let dither: Vec<f32> = (0..n)
            .map(|_| random.below(1 << 24) as f32 / (1 << 24) as f32)
            .collect();
        let dither = (random.below(2) == 0).then_some(&dither[..]);
        let (scale, zero) = (random.pick(&[1.0, 0.1, 1e-30, 3e38]), random.pick(&[0.0, 0.3, -1e9]));
        let (blank, exact_zero) = (random.pick(&[None, Some(5), Some(zero_code)]), random.below(2) == 0);
        let expected: Vec<f32> = (0..n)
            .map(|i| match f64::from(stored[i]) {
                _ if Some(stored[i]) == blank => f32::NAN,
                _ if exact_zero && stored[i] == zero_code => 0.0,
                number => match dither {
                    Some(dither) => ((number - f64::from(dither[i]) + 0.5) * scale + zero) as f32,
                    None => (number * scale + zero) as f32,
                },
            })
            .collect();
        let how = Scaling {
            scale,
            zero,
            blank: blank.map(i64::from),
        };
        let values = filled(n, |out| {
            Kernels::default().to_float32(&stored, &how, dither, exact_zero, out);
            Ok::<_, ()>(())
        });
        let values: Vec<f32> = values.unwrap().into_iter().map(f32::from_ne_bytes).collect();
        assert!(
            same(&values, &expected),
            "seed {seed}: {values:?} instead of {expected:?}"
        );
    }
}
