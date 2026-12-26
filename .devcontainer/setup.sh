#!/usr/bin/env bash
set -euo pipefail

git submodule update --init --recursive

export PATH="$HOME/.local/bin:$PATH"
if ! command -v ghr >/dev/null 2>&1; then
  curl -fsSL https://raw.githubusercontent.com/cataggar/ghr/main/install.sh | sh
fi

GHR_BIN="$(ghr path bin)"
export PATH="$GHR_BIN:$HOME/.local/bin:$PATH"

ghr install \
  cataggar/zig@v0.17.1 RWSGOq2NVecA2UPNdBUZykf1CCb147pkmdtYxgb3Ti+JO/wCYvhbAb/U \
  wazig-dev/zabt@v1.0.0-beta.1 \
  bytecodealliance/wasmtime@v51.0.2 \
  bytecodealliance/wasm-tools@v1.264.0

zig version
zabt version
wasmtime --version
wasm-tools --version
