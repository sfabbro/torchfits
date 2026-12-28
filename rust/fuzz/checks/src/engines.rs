//! All kernels in the library that this processor can run.

use torchfits_tiles::kernels::{self, HcompressBoxes, Kernels, RiceCells, ToFloat32};

/// The scalar kernels, which run everywhere.
fn scalar() -> (RiceCells, ToFloat32, HcompressBoxes) {
    (
        kernels::bl_rice_cells_scalar,
        kernels::bl_to_float32_scalar,
        kernels::bl_hcompress_boxes_scalar,
    )
}

fn with((rice_cells, to_float32, hcompress_boxes): (RiceCells, ToFloat32, HcompressBoxes)) -> Kernels {
    let mut kernels = Kernels::default();
    // SAFETY: they are the kernels of the library, which keep the contract.
    unsafe {
        kernels.use_rice_cells(Some(rice_cells));
        kernels.use_to_float32(Some(to_float32));
        kernels.use_hcompress_boxes(Some(hcompress_boxes));
    }
    kernels
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::ffi::c_int;

    use torchfits_tiles::kernels::{Cell, RawBox, RawScaling};
    use torchfits_tiles::rice::State;

    unsafe extern "C" {
        pub fn bl_rice_cells_avx2(
            cells: *const Cell<'_>,
            n_cells: i64,
            bytepix: c_int,
            block: c_int,
            n_px: c_int,
            out: *mut i32,
            to: *mut State,
        ) -> i32;
        pub fn bl_to_float32_avx2(stored: *const i32, n: i64, how: *const RawScaling, out: *mut f32) -> i32;
        pub fn bl_hcompress_boxes_avx2(boxes: *const RawBox, n_boxes: i64, flags: c_int, is_damaged: *mut u8) -> i32;
    }
}

/// The names of the kernels, and the kernels. The first ones are the scalar ones, and the last ones those that the
/// library chooses.
pub fn all() -> Vec<(&'static str, Kernels)> {
    #[allow(unused_mut)]
    let mut all = vec![("scalar", with(scalar()))];
    #[cfg(target_arch = "x86_64")]
    if bolide_pack::wide::has_avx2() {
        let avx2 = with((
            avx2::bl_rice_cells_avx2,
            avx2::bl_to_float32_avx2,
            avx2::bl_hcompress_boxes_avx2,
        ));
        all.push(("AVX2", avx2));
    }
    all.push(("the best", Kernels::default()));
    all
}
