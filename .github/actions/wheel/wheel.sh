#!/usr/bin/env bash
# The part of action.yml that makes the wheel and .wheel/requirements.txt. Everybody
# can read the cache of a public repository, so the wheel is encrypted in it, with the
# key that opens the repository of the core.
set -euo pipefail

PASSWORD="$(printf %s "${KEY}" | openssl dgst -sha256 | sed 's/.* //')"
export PASSWORD
cipher=(openssl enc -aes-256-cbc -pbkdf2 -pass env:PASSWORD)
cached=.wheel-cache/wheel.tar.enc
wheels="${PWD}/.wheel/wheels"
mkdir -p .wheel-cache "${wheels}"
if [ -f "${cached}" ]; then
  "${cipher[@]}" -d -in "${cached}" | tar -xf - -C "${wheels}"
else
  # Cargo takes the core from the copy that action.yml has just made.
  export CARGO_NET_GIT_FETCH_WITH_CLI=true GIT_CONFIG_COUNT=1
  export GIT_CONFIG_KEY_0="url.file://${PWD}/.wheel/bolide.insteadOf"
  export GIT_CONFIG_VALUE_0=https://github.com/astroai/bolide
  CARGO_TARGET_DIR="${RUNNER_TEMP:-/tmp}/cargo" python -m pip wheel . --no-deps -w "${wheels}"
  tar -cf - -C "${wheels}" . | "${cipher[@]}" -out "${cached}"
fi

python - "${wheels}"/torchfits-*.whl > .wheel/requirements.txt <<'PY'
import sys
import tomllib

with open("pyproject.toml", "rb") as file:
    needed = tomllib.load(file)["project"]["dependencies"]
# Each job installs the PyTorch that it tests.
print(*(r for r in needed if not r.startswith("torch")), sep="\n")
print(*sys.argv[1:], sep="\n")
PY
