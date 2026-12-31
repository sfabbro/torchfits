//! Compiles the fastest engines that the gate has accepted into the library, with the flags of their `engine.toml`. So
//! what runs in it is what was judged. `src/kernels.rs` chooses among them for the processor at hand.

use std::process::Command;
use std::{env, fs};

/// The `engine.toml` of each in `engines/`, without `.toml`, and the names that their functions get in the library.
const X86_64: [(&str, &str); 6] = [
    ("rice_cells/lockstep-avx512/engine", "bl_rice_cells_avx512"),
    ("rice_cells/lockstep-avx2/engine", "bl_rice_cells_avx2"),
    ("to_float32/avx512/engine", "bl_to_float32_avx512"),
    ("to_float32/avx2/engine", "bl_to_float32_avx2"),
    ("hcompress_boxes/planes/engine", "bl_hcompress_boxes_avx512"),
    ("hcompress_boxes/planes/avx2", "bl_hcompress_boxes_avx2"),
];
const AARCH64: [(&str, &str); 3] = [
    ("rice_cells/neon/engine", "bl_rice_cells_neon"),
    ("to_float32/neon/engine", "bl_to_float32_neon"),
    ("hcompress_boxes/planes/portable", "bl_hcompress_boxes_portable"),
];

/// The Clang that takes the place of Microsoft's compiler.
const CLANG: &str = "clang-cl";

fn main() {
    println!("cargo::rerun-if-changed=engines");
    println!("cargo::rerun-if-changed=include");
    println!("cargo::rustc-check-cfg=cfg(engines)");
    // The engines are written for GCC and Clang. The kernels in Rust take their place for the compiler of Microsoft.
    let is_windows = env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    if is_windows && Command::new(CLANG).arg("--version").output().is_err() {
        println!("cargo::warning=without {CLANG}, compressed images take longer to read");
        return;
    }
    let engines = match env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
        Ok("x86_64") => &X86_64[..],
        Ok("aarch64") => &AARCH64[..],
        _ => return,
    };
    println!("cargo::rustc-cfg=engines");
    for (engine, symbol) in engines {
        let (operation, _) = engine.split_once('/').unwrap();
        let (folder, _) = engine.rsplit_once('/').unwrap();
        let mut build = cc::Build::new();
        build
            .file(format!("engines/{folder}/kernel.c"))
            .include("include")
            .define(operation, *symbol);
        let about = fs::read_to_string(format!("engines/{engine}.toml")).unwrap();
        if is_windows {
            // It takes the words of the compiler of Microsoft, and its own behind this one.
            build.compiler(CLANG);
            for flag in flags(&about).filter(|&flag| flag != "-fPIC") {
                build.flag(format!("/clang:{flag}"));
            }
        } else {
            build.flags(flags(&about));
        }
        build.compile(symbol);
    }
}

/// The options of the command `build` that decide about the code.
fn flags(about: &str) -> impl Iterator<Item = &str> {
    let build = about.lines().find_map(|line| line.strip_prefix("build = "));
    let words = build
        .expect("an engine has a command to build it")
        .trim_matches('"')
        .split(' ');
    words.filter(|word| ["-O", "-f", "-m", "-std="].iter().any(|start| word.starts_with(start)))
}
