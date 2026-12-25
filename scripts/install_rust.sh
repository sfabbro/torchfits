#!/usr/bin/env bash
# Install the Rust that the wheels are built with into a folder: one version from rust-lang.org, checked against the
# hashes below. The wheel builds use it in the manylinux containers and on macOS. Any other build takes what is there.
#
#   bash scripts/install_rust.sh PREFIX
#
# To move to another version, take the hashes from https://static.rust-lang.org/dist/rust-VERSION-TARGET.tar.xz.sha256
set -euo pipefail

version=1.97.0
case "$(uname -sm)" in
  "Linux x86_64")
    target=x86_64-unknown-linux-gnu
    hash=1cf17e4905b841d4c8e3f76467ac148d55fb3f54bf213c86f0d287a36471d904 ;;
  "Linux aarch64")
    target=aarch64-unknown-linux-gnu
    hash=4c88fe30a748a8853c19f4e8876a64b32005bc4cbcde48e93732d06a430e808a ;;
  "Darwin arm64")
    target=aarch64-apple-darwin
    hash=44f35089605c8ab8cafb7d21e3497a57c24ae48e789729b5924fd2719dae0388 ;;
  *)
    echo "no wheels are built on $(uname -sm)" >&2
    exit 1 ;;
esac
prefix="${1:?usage: install_rust.sh PREFIX}"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
name="rust-$version-$target"
curl -fsSL --retry 3 "https://static.rust-lang.org/dist/$name.tar.xz" -o "$work/rust.tar.xz"
# macOS has shasum, and not always a sha256sum that can check.
if command -v shasum >/dev/null; then
  found="$(shasum -a 256 "$work/rust.tar.xz")"
else
  found="$(sha256sum "$work/rust.tar.xz")"
fi
if [[ "${found%% *}" != "$hash" ]]; then
  echo "$name.tar.xz has the hash ${found%% *}, and not $hash" >&2
  exit 1
fi
tar -xJf "$work/rust.tar.xz" -C "$work"
"$work/$name/install.sh" --prefix="$prefix" --components="rustc,cargo,rust-std-$target" --disable-ldconfig
"$prefix/bin/cargo" --version
