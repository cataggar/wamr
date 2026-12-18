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
  cataggar/wabt@v3.0.0-dev.21 RWSBnHWjwk/kkqdYc74cGupHMNVobpmF3lPc7b8RIllYMmYBr5G2EyF0 \
  bytecodealliance/wasmtime@v51.0.2 \
  bytecodealliance/wasm-tools@v1.264.0

zig version
wabt version
wasmtime --version
wasm-tools --version
