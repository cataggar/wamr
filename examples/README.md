# WebAssembly Component examples

Source-only Zig (and one mixed Zig+Rust) examples that exercise the
[bytecodealliance Component-Model][bca] story end-to-end through
[`wazig-dev/zabt`][cw] and zamr. The examples mirror the structure of the
[component-docs][cd] adder/calculator/command tutorial — Zig is the
language column the upstream docs do not yet cover.

[bca]: https://component-model.bytecodealliance.org/
[cd]: https://github.com/bytecodealliance/component-docs/tree/main/component-model/examples/tutorial
[cw]: https://github.com/wazig-dev/zabt

No `.wasm` artifacts are checked in; everything is built reproducibly
from the sources in this directory via the repo's root `build.zig`.

## Layout

```
examples/
├── README.md                       (this file)
├── stdio-echo/                     (existing Rust example, see #156)
├── zig-hello/                      smallest end-to-end Zig command
├── zig-adder/                      library exporting docs:adder/add@0.1.0
├── zig-calculator-cmd/             Zig command importing docs:adder
├── mixed-zig-rust-calc/            Zig adder + Rust command, composed
│   └── command/                    cargo + wit-bindgen, wasm32-wasip1
├── zig-http/                       Zig wasi:http/incoming-handler component
└── zig-http-petstore/              TypeSpec petstore over wasi:http + wasi:keyvalue
```

Each example directory has its own `README.md` with example-specific
build details, source-walkthrough notes, and runtime status.

## Build steps

Two opt-in `build.zig` steps drive the pipeline. Neither runs as part
of the default `zig build` or `zig build test` graph — they are skipped
on machines that do not have the external toolchain installed.

| Step                    | What it does                                                     |
|-------------------------|------------------------------------------------------------------|
| `zig build examples`     | Build, encode, and validate every component below.               |
| `zig build examples-run` | Run the runnable examples through `./zig-out/bin/zamr` — `zig-hello` greeting + exit code, the two composed calculator commands, and the `zig-http` and `zig-http-petstore` curl-equivalent smokes (compile with `zamrc compile-component`, spin up `zamr serve --addr …`, send requests, assert the answers, such as `200 "Hello, world!\n"` / `404`). |

Outputs land under `zig-out/examples/`:

```
zig-out/examples/
├── zig-hello.wasm
├── zig-adder.wasm
├── zig-calculator-cmd.wasm
├── mixed-zig-rust-calc.wasm
├── zig-http.wasm
└── zig-http-petstore.wasm
```

## Pinned tool versions

| Tool                                  | Version    | Notes                                                    |
|---------------------------------------|-----------:|----------------------------------------------------------|
| Zig                                   | 0.16.x     | Toolchain already required by the rest of the repo.       |
| `zabt` (wazig-dev/zabt)                | v1.0.0-beta.1 | `component new` embeds the WIT on the fly (`--wit <dir> --world <name>`) and wraps + validates in one call, so no separate `component embed` step is needed. Also provides `component compose`. The wasi-preview1 → component adapter is bundled inside `zabt` and auto-attached by `zabt component new`. |
| Rust toolchain (`cargo`, `rustup`)    | recent stable | Mixed example only.                                  |
| `wasm32-wasip1` Rust target           | —          | `rustup target add wasm32-wasip1`. Mixed example only.    |

## What runs in zamr today

| Example                   | Builds | Validates | Runs in zamr today | Notes                                                      |
|---------------------------|:------:|:---------:|:------------------:|------------------------------------------------------------|
| `zig-hello`               |   ✓    |     ✓     |         ✓          | End-to-end (greeting written via the captured-stdout flush); returns an explicit exit code via `wasi:cli/exit`. |
| `zig-adder`               |   ✓    |     ✓     |        n/a         | Library component — no `wasi:cli/run`.                     |
| `zig-calculator-cmd` (composed) | ✓ |     ✓     |         ✓          | Composed end-to-end through `zabt component compose`.       |
| `mixed-zig-rust-calc`     |   ✓    |     ✓     |         ✓          | Composed end-to-end through `zabt component compose`.       |
| `zig-http`                |   ✓    |     ✓     |         ✓          | Hand-rolled canonical-ABI handler; first real-world end-to-end exercise of zamr's `runHttpComponent`. |

All composed examples produce valid components that run in
[Wasmtime][wasmtime] and on zamr today. `zabt component compose` emits
the cross-component plumbing in the inline-export form (rather than the
aliased-instance form `wasm-tools compose` historically used); both
shapes are spec-valid, and zamr's component loader handles both.

The `zig-hello` runtime test asserts that zamr exits 0 and emits the
greeting on host stdout (fd 1).

[wasmtime]: https://wasmtime.dev/

## Caveats

- Component-Model support in zamr is still in **preview**; behaviour
  may shift between releases. Each example's README pins its
  expectations to the current state of the runtime.
- The wasi-preview1 → Component adapter is bundled inside the
  `wazig-dev/zabt` CLI (see `wazig-dev/zabt#145`/#156) and is
  auto-attached by `zabt component new` for command-style embeds
  whose `wasi_snapshot_preview1.*` imports are otherwise unresolved.
  Languages (Zig, Rust, …) whose toolchains target `wasm32-wasip1`
  natively but do not yet emit Component-Model artifacts directly
  reach the preview2 surface through this adapter.
- The adapter lowers preview1 `proc_exit(code)` through
  `wasi:cli/exit.exit-with-code(u8)` (with a defensive fallback to
  the stable `exit(result<_, _>)`). `exit-with-code` is the
  `@unstable(feature = cli-exit-with-code)` extension of the
  wasi-cli@0.2.6 interface — zamr supports it unconditionally,
  while Wasmtime v44 gates the linker binding behind
  `-S cli-exit-with-code`. To run `zig-hello` / `mixed-zig-rust-calc`
  on wasmtime: `wasmtime run -S cli-exit-with-code <component>.wasm`.
