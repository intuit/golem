#!/usr/bin/env bash
# Compile the guest from source. No generated Python bindings or binary in Git.
set -euo pipefail
cd "$(dirname "$0")/.."
out="$PWD/target/golem-script"
mkdir -p "$out"
cd crates/golem-script-wasm/guest
version=0.25.1
if command -v uvx >/dev/null; then
    compiler=(uvx "componentize-py@$version")
else
    python3 -m venv "$out/venv"
    "$out/venv/bin/python" -m pip install --disable-pip-version-check "componentize-py==$version"
    compiler=("$out/venv/bin/componentize-py")
fi
"${compiler[@]}" -d wit -w runner componentize app -o "$out/guest.wasm"
