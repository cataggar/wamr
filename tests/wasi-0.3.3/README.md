# WASI 0.3.3 Component Conformance Fixtures

Minimal binary WebAssembly components exercising cumulative WASI v0.3.3
Component Model features, verified with `wasm-tools validate --features all`
and exercised in both interpreter and AOT modes by
`src/tests/wasi_0_3_3_conformance_test.zig` (`zig build test-wasi-0-3-3` and
`zig build test`):

- `map.wasm` — WASI 0.3.1 `map<string, u32>` (`0x63`) round-trip across host
  import `local:p/kv-in@0.1.0` and component export `local:p/kv-out@0.1.0`.
- `implements.wasm` — WASI 0.3.1 `implements` and `@external-id` (`0x02`
  `ExternNameAttribute`): dual plain-named imports (`users`, `catalog`)
  implementing the same `local:p/store@0.1.0` interface with distinct
  `@external-id`s and plain-named export `merged`.
- `http-filter.wasm` — WASI 0.3.3 `wasi:http/filter-handler@0.3.3` covering
  `handle-request` (`filter-action::forward`, `filter-action::respond`, and
  error return) and `handle-response`.
- `thread-coop.wasm` — WASI 0.3.3 cooperative threading (`0x26..0x2d`,
  `thread.yield`, per-thread `context.{get,set}` slots `0`/`1`, and
  `$shim`/`$fixup` `thread.new-indirect` table dispatch), cross-validated
  against Wasmtime 51.0.2 (`ok`).
- `thread-root.wasm` — WASI 0.3.3 root-thread `thread.suspend` / `thread.yield`
  with `thread.resume-later`, cross-validated against Wasmtime 51.0.2 (`ok`).
- `thread-globals.wasm` — WASI 0.3.3 AOT/interpreter regression fixture
  verifying mutable core globals and `__stack_pointer` remain valid on a
  cooperative worker resumed after `thread.yield-then-resume` and parent
  return, cross-validated against Wasmtime 51.0.2 (`ok`).
