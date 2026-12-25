#!/usr/bin/env bash
# Put the source of rawlight into extern/rawlight:
#
#   extern/vendor.sh               the commit that extern/VERSIONS.txt names, and the crates that it needs
#   extern/vendor.sh --from PATH   a link to your own copy of the repository, to work on both at once
#
# Afterwards, building torchfits needs no network. In a git checkout, CMake runs the first command by itself. It returns
# at once when that commit is there already, and leaves a link alone.
set -euo pipefail

extern="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
target="$extern/rawlight"
# This file holds the commit, and shows that the folder may be replaced.
stamp="$target/.vendored"

fail() {
  echo "extern/vendor.sh: $*" >&2
  exit 1
}

pinned() {
  sed -n "s/^$1=//p" "$extern/VERSIONS.txt"
}

check_replaceable() {
  [[ ! -e "$target" || -L "$target" || -f "$stamp" ]] || fail "$target is not from this script. Remove it first"
}

if [[ $# == 2 && "$1" == --from ]]; then
  [[ -f "$2/compat/Cargo.toml" ]] || fail "there is no rawlight in $2"
  check_replaceable
  source="$(cd "$2" && pwd)"
  rm -rf "$target"
  ln -s "$source" "$target"
  echo "extern/rawlight is a link to $source"
  exit
fi
[[ $# == 0 ]] || fail "usage: extern/vendor.sh [--from PATH]"

if [[ -L "$target" ]]; then
  echo "extern/rawlight is a link to $(readlink "$target"). Remove it to get the commit of extern/VERSIONS.txt"
  exit
fi
repo="$(pinned rawlight_repo)"
commit="$(pinned rawlight_commit)"
tree="$(pinned rawlight_tree)"
[[ -n "$repo" && -n "$commit" && -n "$tree" ]] || fail "extern/VERSIONS.txt needs rawlight_repo, _commit and _tree"
if [[ -f "$stamp" && "$(<"$stamp")" == "$commit" ]]; then
  exit
fi
check_replaceable
for tool in git tar cargo; do
  command -v "$tool" >/dev/null || fail "this needs $tool"
done

# "owner/name" is on GitHub. Everything else is something that git can fetch from.
[[ "$repo" =~ ^[A-Za-z0-9_-]+/[A-Za-z0-9._-]+$ ]] && repo="https://github.com/$repo"
echo "Fetching rawlight $commit from $repo"
work="$(mktemp -d "$extern/.rawlight.XXXXXX")"
trap 'rm -rf "$work"' EXIT
git init -q "$work/git"
git -C "$work/git" fetch -q --depth 1 "$repo" "$commit"
found="$(git -C "$work/git" rev-parse "$commit^{tree}")"
[[ "$found" == "$tree" ]] || fail "commit $commit has the tree $found, and not $tree"
mkdir "$work/rawlight"
git -C "$work/git" archive "$commit" | tar -x -C "$work/rawlight"
(
  cd "$work/rawlight"
  # cargo compares the crates with the hashes in Cargo.lock.
  cargo vendor --quiet --locked vendor >/dev/null
  mkdir -p .cargo
  cat >>.cargo/config.toml <<CONFIG
[source.crates-io]
replace-with = "vendored-sources"

[source.vendored-sources]
directory = "vendor"
CONFIG
  echo "$commit" >.vendored
)
rm -rf "$target"
mv "$work/rawlight" "$target"
