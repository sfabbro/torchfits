#!/usr/bin/env bash
# The part of action.yml that makes the wheel and .bolide/requirements.txt. Everybody
# can read the cache of a public repository, so the wheel is encrypted in it, with the
# key that opens the repository of bolide.
set -euo pipefail

PASSWORD="$(printf %s "${KEY}" | openssl dgst -sha256 | sed 's/.* //')"
export PASSWORD
cipher=(openssl enc -aes-256-cbc -pbkdf2 -pass env:PASSWORD)
cached=.bolide-cache/wheel.tar.enc
wheels="${PWD}/.bolide/wheels"
mkdir -p .bolide-cache "${wheels}"
if [ -f "${cached}" ]; then
  "${cipher[@]}" -d -in "${cached}" | tar -xf - -C "${wheels}"
else
  python -m pip wheel ./.bolide --no-deps -w "${wheels}"
  tar -cf - -C "${wheels}" . | "${cipher[@]}" -out "${cached}"
fi

python - "${wheels}"/bolide-*.whl > .bolide/requirements.txt <<'PY'
import sys
import tomllib

with open("pyproject.toml", "rb") as file:
    needed = tomllib.load(file)["project"]["dependencies"]
# Each job installs the PyTorch that it tests.
print(*(r for r in needed if not r.startswith(("bolide", "torch"))), sep="\n")
print(*sys.argv[1:], sep="\n")
PY
