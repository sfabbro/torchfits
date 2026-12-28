//! Every target of `torchfits-checks` for libFuzzer. TORCHFITS_TARGET is the name of the one to run.
#![no_main]

use std::env;

use torchfits_checks::{TARGETS, Target};
use libfuzzer_sys::fuzz_target;

fn target() -> Target {
    let name = env::var("TORCHFITS_TARGET").expect("TORCHFITS_TARGET is the name of a target");
    let target = TARGETS.iter().find(|(known, _)| *known == name);
    target.unwrap_or_else(|| panic!("there is no target {name}")).1
}

// Nothing asks for the name again, because every case would.
thread_local!(static CHOSEN: Target = target());

fuzz_target!(|bytes: &[u8]| CHOSEN.with(|run| run(bytes)));
