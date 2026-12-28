//! Gives the library for C a name of its own, so that a program finds it where its run path points to, and not where cargo
//! built it. Cargo hands the name on to every library that has this crate inside, so only the one with these functions may
//! ask for it.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    if std::env::var_os("CARGO_FEATURE_C").is_none() {
        return;
    }
    match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("linux") => println!("cargo::rustc-cdylib-link-arg=-Wl,-soname,libtorchfits_compat.so"),
        Ok("macos") => println!("cargo::rustc-cdylib-link-arg=-Wl,-install_name,@rpath/libtorchfits_compat.dylib"),
        _ => {}
    }
}
