# Benchmarks

Benchmark inputs and harnesses for wamr.

## Layout

- [`compute/`](compute/) — pure-Zig `wasm32-wasi` compute, cold-start,
  bulk-memory (`memory.copy` / `memory.fill`, tracking #1139), and opt-in
  SIMD-128 (`v128`, tracking #1143) benchmark suite compiled directly by
  `build.zig` with zero external toolchains. Driven by
  `scripts/bench_compute.zig`:
  - `zig build build-bench-compute` — compile all guest `.wasm` fixtures
    into `zig-out/bench-compute/` and build `zig-out/bin/bench-compute`.
  - `zig build bench-compute` — run compile-latency, cold-start (wall time +
    peak RSS), and steady-state compute comparisons across `wamr` AOT, `wamr`
    JIT `.fast`, `wamr` JIT `.full` (`WAMR_JIT_FULL_OPT=1`), optional
    `wasmtime` AOT/JIT, and optional `zwasm` AOT/JIT with deterministic
    checksum verification. Forward runner flags after `--`, e.g.
    `zig build bench-compute -- --samples 5 --warmup 1 --filter memmove --include-simd --out report.md --json report.json`.
  - `zig build test-bench-compute` — unit tests for option parsing,
    statistics/geomean, checksum verification, and Markdown/JSON rendering.
- [`coremark/`](coremark/) — EEMBC CoreMark via `zig build` (native, wasm,
  AOT). See [`coremark/README.md`](coremark/README.md) and the
  `coremark-aot` step exposed by the repo's root `build.zig`.
- [`leaf-cancel-cost/`](leaf-cancel-cost/) — isolated #963 AOT function-entry
  cancel-poll cost evidence using a leaf-call-heavy worker pthread.
- `coremark/coremark_wasi*.wasm` — prebuilt CoreMark wasm modules used
  by the `coremark-aot` step in the root build to gate the Zig AOT
  backend on real CoreMark workloads.
- [`loop-passes/`](loop-passes/) — checksum-pinned focused AOT fixtures for
  induction-variable simplification and bounded loop unrolling, compared
  across refs by `scripts/bench_loop_passes.py`.

The SIMD comparison also has an experimental native implementation:
`zig build build-bench-simd` builds `zig-out/bin/bench-simd`. The existing
`scripts/bench_simd.py` remains authoritative while real-ref and platform
behavior are validated. SIGINT and SIGTERM cleanup has been exercised with
mock builds, and interrupted Git checkout cleanup with a small real repository,
on Linux. Execution on macOS remains unverified; check for leftover worktrees
after interruption.
