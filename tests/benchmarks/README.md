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
    JIT (default), `wamr` JIT `.full` (`WAMR_JIT_FULL_OPT=1`), optional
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

## On-demand CI

Heavy timed benchmark suites do not run automatically on pull requests and are
not required status checks on `main` (see issue #1148). Instead, run them on
demand through the unified workflow
[`.github/workflows/benchmarks.yml`](../../.github/workflows/benchmarks.yml):

```sh
# Run PR #1147's pure-Zig compute suite on x86_64 + aarch64 (default suite;
# measures a single target ref across wamr AOT/JIT and Wasmtime). Passing
# `-f pr_number=<pr>` from `main` automatically resolves `refs/pull/<pr>/head`:
gh workflow run benchmarks.yml -f suite=compute -f pr_number=<pr>

# Or target any branch/commit explicitly (works even for branches created before
# benchmarks.yml merged):
gh workflow run benchmarks.yml --ref main -f suite=coremark -f target=<branch> -f pr_number=<pr>

# Run all fast/medium suites (compute, coremark, coldstart, codegen, wasi-microbench):
gh workflow run benchmarks.yml -f suite=all -f pr_number=<pr>

# Run the ~60 min paired WASI thread benchmark on demand (PR comments via benchmarks.yml):
gh workflow run benchmarks.yml -f suite=wasi-threads -f pr_number=<pr>
```

Each specialized workflow (`coremark-x86_64.yml`, `coremark-aarch64.yml`,
`coldstart-aarch64.yml`, `bench.yml`, `wasi-microbench.yml`, and
`wasi-thread-bench.yml`) also remains directly dispatchable via
`workflow_dispatch` for specialized modes (such as `coremark-aarch64.yml`
`profile` / `paired-profile` and `wasi-thread-bench.yml` authoritative cohort
runs). Fast correctness checks stay in required PR CI: `Zig CI` runs a
1,000-iteration CoreMark AOT CRC smoke check on Linux x86_64 and AArch64, and
`Coding Guidelines` builds and unit-tests all benchmark harnesses including
`test-bench-compute` / `build-bench-compute`.
