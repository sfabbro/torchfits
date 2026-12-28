//! Gives the library a name of its own, so that a program finds it where its run path points to, and not where cargo
//! built it.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("linux") => println!("cargo::rustc-cdylib-link-arg=-Wl,-soname,libtorchfits_compat.so"),
        Ok("macos") => println!("cargo::rustc-cdylib-link-arg=-Wl,-install_name,@rpath/libtorchfits_compat.dylib"),
        _ => {}
    }
}
