# CoreMark Benchmark

For matched Linux/native Unikraft AOT collection, use the existing host harness's
[`native-*` evidence adapter](../../../docs/bench/unikraft-native.md). It also pins
`coremark_wasi_nofp.wasm`, keeps guest phase timers separate from host observation,
and requires exact native image and memory receipts. Native producers and paired
real measurements remain integration work; software tests are explicitly synthetic.

[CoreMark](https://www.eembc.org/coremark) is a simple processor benchmark. This directory
builds and runs CoreMark using Zig's cross-compiler for both native and wasm32-wasi targets.

## Prerequisites

1. Build `zamr` and `zamrc` from the repo root:
   ```
   zig build
   ```
2. Clone the CoreMark source at the pinned revision used for reproducible
   source rebuilds:
   ```
   cd tests/benchmarks/coremark
   git clone https://github.com/eembc/coremark.git
   git -C coremark checkout cfa9ab377835911f23d9b0831c7be302ed1f58de
   ```

The comparison harness does not rebuild from this checkout. It always uses the
tracked canonical fixture `coremark_wasi.wasm`
(`sha256:f4b7591296ead10264e0f101f355bdf848865c31329325594e66fbabefec235b`)
and verifies that checksum before running, eliminating upstream-source drift.

## Building

```
zig build                          # compile native + wasm
zig build aot                      # compile .wasm → .aot via zamrc
```

## Running

```
zig build run-native               # run native benchmark
zig build run-aot                  # run AOT benchmark via zamr
zig build run-interp               # run interpreter benchmark via zamr
zig build bench                    # run all three
```

## Reproducible cross-engine comparison

From the repository root:

```
python3 scripts/bench_coremark.py \
  --baseline origin/main \
  --target HEAD \
  --wasmtime-baseline auto \
  --wasmtime /path/to/current/wasmtime
```

The authoritative defaults are two discarded warmups and ten measured runs
per engine. Reports include architecture, CPU model, optimize mode, exact git
refs and Wasmtime versions, fixture checksum, every measured sample,
mean/median/range, and same-host Zamr/Wasmtime ratios. Every sample must contain
CoreMark's `Correct operation validated.` CRC result; command failures, CRC
errors, missing results, and ambiguous output fail the run.

Every authoritative invocation receives the fixed guest arguments
`0 0 0 400000 0`: the three zero seeds select CoreMark's canonical 2K
performance parameters, `400000` fixes the timed iteration count, and the zero
execution mask selects all algorithms. The affordable PR profile uses the same
explicit seed/mask contract with 200,000 fixed iterations. The harness requires
exactly one `2K performance run parameters for coremark.` marker, the selected
fixed `Iterations` value, and one CRC-success marker, so independent
self-calibration cannot silently produce unequal workloads.

Authoritative mode also reads the runner's allowed CPU set, selects one CPU,
verifies `taskset` can restrict a child to that CPU, and pins every engine
invocation to it. Engines are fully built/installed before timing and warmups
and measured samples use a counterbalanced forward/reverse order (ABBA for two
engines). The Markdown and JSON reports retain the exact order, per-sample UTC
start/end timestamps, CPU selection, iterations, and raw throughput.
Authoritative JSON reports use schema version 2. Each Zamr row contains the
exact source SHA plus SHA-256 identities for `zamr`, `zamrc`, and the compiled
CoreMark cwasm. Wasmtime rows contain the exact release/channel and runtime
SHA-256. Report provenance includes a unique report ID, generation time,
benchmark-harness source/script identity, and the GitHub Actions run identity
(or an explicit local run ID). Schema-version-1 reports remain recognizable as
legacy data, but lack these identities and cannot authorize a current profile.

Run 33576430466 predates these controls and is explicitly non-authoritative:
it allowed each engine to self-calibrate a different iteration count and
measured the engines in separate unpinned blocks.

`--wasmtime-baseline auto` downloads Wasmtime 44.0.1 (the latest Wasmtime
release line available before #393's 2026-05-07 reference measurement), the
pinned historical baseline for future comparisons, and verifies the official
release archive checksum. Pass
`--wasmtime /path/to/wasmtime` separately for a caller-selected or current
binary; the report keeps the two versions in distinct rows. Automatic download
supports Linux x86_64 and aarch64; other hosts can pass an explicit 44.0.1
binary.

On-demand CI comparisons via `benchmarks.yml` (`suite=coremark`) and
`coremark-x86_64.yml` use `--profile ci` (zero warmups, three measured runs) to
keep ad-hoc comparisons affordable, while `Zig CI` runs a fast 1,000-iteration
CoreMark AOT CRC smoke check on every PR (see issue #1148). Use the default
`--profile authoritative` (or `coremark-aarch64.yml` with `mode=benchmark`) for
publishable cross-engine numbers.

The AArch64 workflow also exposes a manual `profile` mode. For the requested
`profile_ref` (or `target` when `profile_ref` is empty), it first resolves an
exact SHA and runs a fresh authoritative Zamr/Wasmtime 44.0.1 benchmark on the
profiling host. The profiler requires that schema-version-2 benchmark report;
there is no historical-run fallback. It verifies the architecture, fixture and
workload, host fingerprint and CPU affinity, GitHub run identity, tooling
source SHA, exact Zamr source/runtime/compiler/cwasm identities, and exact
Wasmtime version/runtime identity before collecting samples. The profile JSON
retains the benchmark report ID and SHA-256, so a profile cannot silently claim
association with an unrelated benchmark. Because optimized Zig binaries retain
build-path identity, the benchmark explicitly copies the exact measured
`zamr`, `zamrc`, and cwasm into an ephemeral runner-local handoff directory.
The profiler validates its manifest and reuses those bytes; normal benchmark
runs retain no build artifacts, and the handoff directory is not uploaded.
The retained profile report records the ephemeral handoff manifest SHA-256.
The handoff directory must not already exist; existing files are never replaced.

Invoke a pinned current profile with:

```
gh workflow run coremark-aarch64.yml \
  --ref <profiling-tooling-sha> \
  -f mode=profile \
  -f profile_ref=<zamr-source-sha>
```

The uploaded artifact is named
`coremark-aarch64-profile-<zamr-source-sha>` and includes
`benchmark-report.json`, `benchmark-table.md`, `profile.json`, and
`profile.md`. The workflow installs Ubuntu `linux-tools-$(uname -r)`, verifies
native `cycles:u` sampling, uses Wasmtime's documented v44
`--profile=jitdump` integration followed by `perf inject --jit`, and maps Zamr
`local_func` indices and Wasmtime full wasm indices through the fixture name
section. Profiling uses the benchmark's fixed arguments and selected CPU, runs
ABBA warmups, then records two captures per engine in ABBA order. Each Zamr
capture must independently find exactly one anonymous executable mmap with the
precise host-page-rounded cwasm text size and attribute at least 99% of all self
samples; both Wasmtime captures must independently clear the same coverage
gate. Manual mapping overrides are diagnostic-only and non-authoritative.

The profile preserves the existing broad `all_alu` partition and also builds a
complete common gating universe with
`scripts/aarch64_instruction_provenance.py`. That second universe is based on
architectural instruction effects rather than the legacy display classifier,
so widening multiply/add forms and future opaque computational instructions
cannot disappear merely because one engine calls them `other`. Immediate,
register, and SIMD move forms participate too, so aliases such as `orr` and
`movz` cannot create false cross-engine headroom. The same
architecture-only CFG, reaching-definition, and producer/consumer analysis is
used for Zamr and Wasmtime. Every candidate instruction lands in exactly one
category:

- `address_generation`: every proven value path terminates as a memory address;
- `structural_address_guard`: a complete CFG path reaches an architectural
  trap while the other path dominates an eventual address using the compared
  definition. This is diagnostic only: it does not prove an engine
  linear-memory limit, a removable bounds check, or optimizer authorization;
- `algorithmic_alu`: every terminal use has explicit typed non-address data
  provenance;
- `mixed`: the value has proven consumers in multiple semantic categories;
- `unknown`: joins, loops, calls, opaque instructions, unproven control,
  untyped stores, signatureless returns, missing consumers, or incomplete
  paths prevent a sound classification.

`Wn`/`Xn` aliases, zero extension, NZCV definitions/clobbers, pre/post-indexed
addressing, literal-load definitions, scaled/extended indices, floating and
opaque NZCV clobbers, AAPCS64 call clobbers, and multi-use values are modeled
explicitly. Register names, adjacency to a load, stores, signatureless returns,
and trap-looking branches are never semantic proof. Both the legacy partition
and complete common universe reconcile independently; mapped instruction
samples are also accounted as common candidates plus explicitly excluded
recognized non-candidates.
Mapped instruction counts must fit the globally attributed sample budget,
and serialized analyses are checked against both function and full-run
totals. Gate percentages are derived from validated integer counts.

The >=5 percentage-point optimizer gate uses only eligible categories from the
complete common universe. Its Wasmtime upper bound includes common-universe
unknown/mixed samples, target-function instruction-unresolved samples, and
globally unattributed samples. Those sets are disjoint and retain full-run
denominators. The legacy `all_alu` differential and structural guard diagnostic
never authorize optimization.

Authoritative local captures require committed analysis tooling. The profiler
verifies and records hashes for every loaded in-repository dependency,
including the disassembly helper, comparison parser, and benchmark helpers,
against the recorded commit. It rejects modified or untracked dependencies
and detects changes during capture; a clean-looking `HEAD` alone is not proof
of the code that produced an authorization decision.

For forward reanalysis, the upload retains the exact benchmark-handoff Zamr
cwasm as `zamr-profiled.cwasm.gz`, bound by SHA-256 in `profile.json`. Older
profile downloads that contain perf captures and summary JSON but not that
exact cwasm do not contain enough Zamr native bytes for sound def-use
reclassification; rebuilding from source is not an evidence-preserving
substitute.

For the retained #986 capture (run `34197146825`), download artifact
`coremark-aarch64-profile-613865671a7eeabe5b0659ce8d7b4a74ddabd20e`
into a local directory and audit the sample-level partitions and gate offline:

```sh
mkdir -p .cache/issue-986
gh run download 34197146825 -R wazig-dev/zamr \
  -n coremark-aarch64-profile-613865671a7eeabe5b0659ce8d7b4a74ddabd20e \
  -D .cache/issue-986
python3 scripts/reanalyze_coremark_986.py \
  --artifact-dir .cache/issue-986 \
  --json-out .cache/issue-986/reanalysis.json
COREMARK_986_ARTIFACT_DIR=.cache/issue-986 \
  python3 -m unittest scripts.test_reanalyze_coremark_986 -q
```

The audit checks the benchmark report hash/ID, exact uncompressed cwasm
SHA-256, nonduplicate sampled instruction offsets, category sample totals,
deterministic `unknown_reason_clusters` partitions, and the recomputed >=5 pp
conservative gate. `top_uncertain_paths` ranks the sampled `unknown`/`mixed`
instructions and their recorded def-use evidence for each engine:

- **Zamr (`13,027` uncertain common-universe samples = `11,724` `unknown` + `1,303` `mixed`, `18.9214%` of run)**:
  `non_trap_control` = `8,769` samples (`12.7368%` of run, led by offset 708 `add x17, x15, #4` with `5,129` samples whose out-of-bounds branch targets an indirect call `blr x16` before `brk #0x0`), `ambiguous_cfg_join` = `2,879` samples (`4.1817%`), `mixed_categories` = `1,303` samples (`1.8926%`), `untyped_escape` = `66` samples (`0.0959%`), `opaque_or_call_boundary` = `9` samples (`0.0131%`), and `dead_or_unconsumed` = `1` sample (`0.0015%`).
- **Wasmtime (`5,740` uncertain common-universe samples = `5,740` `unknown` + `0` `mixed`, `17.3314%` of run)**:
  `non_trap_control` = `3,411` samples (`10.2992%` of run, led by offset 176 `cmp w2, w3` with `1,318` samples), `ambiguous_cfg_join` = `2,025` samples (`6.1143%`, led by offset 284 `mov x3, x19` with `1,495` samples), `untyped_escape` = `216` samples (`0.6522%`), `opaque_or_call_boundary` = `76` samples (`0.2295%`), and `combined_memory_writeback` = `12` samples (`0.0362%`).

When `wasmtime-objdump.txt` is present in `--artifact-dir`, `reanalyze_coremark_986.py`
also reruns the native AArch64 classifier on Wasmtime's `core_bench_list`
(`wasm_index=15`, `address_base=0x600`, `410` static instructions, `208`
common-universe candidates) to verify 100% reproduction of `profile.json` and
executes `analyze_terminal_sink_exhaustion` / `compare_terminal_sink_exhaustion`
across all multi-definition CFG joins, loop cycles, and `cmp -> nzcv -> cset/csel`
flag chains (`wasmtime_native_exhaustion`):

- Unblocking CFG joins and loop cycles reclassifies only **`2` Wasmtime samples**
  (`0.0060%` of run, at offsets `540` `mov x28, x19` and `1224` `mov x3, x19`)
  from `unknown` (`5,740 -> 5,738`) into `pure_address` (`254 -> 256` samples,
  `0.7730%` of run) and **`0` samples** into `pure_structural_guard` or
  `pure_algorithmic` (Wasmtime `core_bench_list` emits zero `udf`/`brk` traps).
- The remaining `5,738` Wasmtime common-universe samples terminate in
  `non_trap_control` (`3,555` samples, `10.7340%`), `untyped_escape` (`1,735`
  samples, `5.2387%`, led by offset `284` `mov x3, x19` storing guest list
  pointers via `str w3, [x24, w19, uxtw]`),
  `mixed_address_and_control_or_escape` (`336` samples, `1.0145%`),
  `opaque_or_call_boundary` (`100` samples, `0.3019%`), and
  `combined_memory_writeback` (`12` samples, `0.0362%`).
- Because moving `2` Wasmtime samples from `unknown` to `pure_address` leaves
  `unblocked_wasmtime_samples + wasmtime_remaining_upper_bound_samples`
  invariant at `256 + 5,738 + 38 = 6,032` (`18.2131%` of run), conservative
  `address_generation` headroom remains **`-7.4314 pp`** (and **`-5.5388 pp`**
  even if all `1,303` Zamr `mixed` samples were credited to Zamr
  `address_generation`), proving that the `+5.00 pp` conservative gate is
  exhausted (`status: "exhausted"`, `proven_exhausted: true`).

The optional artifact-backed test also rejects modified benchmark/cwasm bytes,
tampered `wasmtime-objdump.txt` disassembly, changed sample partitions, and
gate tampering; without the environment variable it skips only that test. The
downloaded archive extracts `profile.json`, `benchmark-report.json`,
`zamr-profiled.cwasm.gz`, and `wasmtime-objdump.txt` directly into the
specified directory.

Exact frame-origin attribution is opt-in: pass `--frame-func 10` to the
profiler, or set the workflow's `frame_func` input to `10`, for
`core_state_transition` (module 0, local function 10, full wasm index 22).
The benchmark target must contain the AArch64 sidecar feature: an older
retained compiler cannot provide it, and a missing sidecar is a hard error.
The profiler uses the exact retained benchmark compiler, requires the
diagnostic compilation to reproduce the entire measured cwasm byte-for-byte,
and validates the sidecar against that measured artifact before profiling.
The sidecar and its SHA-256 are retained with the reports.

Frame origins supplement, rather than replace, the existing broad instruction
classes. Samples from both captures are combined by function-relative native
address before origin attribution, so a paired instruction contributes its
samples only once. Its two allocator components still contribute separately
to emitted load/store counts. Static counts and per-vreg IR snapshots are not
summed across captures. The selected function's spill metric is emitter-traced;
unselected functions retain the pre-emission estimate. Unknown origins remain
explicit. Mixed-origin pairs retain allocator component counts outside the
contributor ranking without assigning their samples to either component.
Origin attribution alone does not establish an optimization gain.

For a local native AArch64 host, create and consume the identity explicitly:

```
sha="$(git rev-parse HEAD)"
execution_id="coremark-${sha}-$(date -u +%Y%m%dT%H%M%SZ)"
artifact_dir="$PWD/.cache/coremark-profile-${execution_id}"
python3 scripts/bench_coremark.py \
  --baseline "$sha" --target "$sha" \
  --profile authoritative \
  --wasmtime-baseline auto \
  --require-native-arch aarch64 \
  --execution-id "$execution_id" \
  --json-out coremark-report.json \
  --retain-target-artifacts "$artifact_dir"
python3 scripts/profile_coremark_aarch64.py \
  --benchmark-report coremark-report.json \
  --benchmark-artifacts "$artifact_dir" \
  --execution-id "$execution_id" \
  --zamr-ref "$sha" \
  --out-dir coremark-profile
```

Local benchmark/profile commands must receive the same nonempty
`--execution-id` (or `COREMARK_RUN_ID`). A missing, stale, or mismatched local
ID fails validation; a profile never becomes authoritative by copying the
benchmark's ID into its output.
Standalone JSON benchmarks still work without an explicit ID: they generate
one in the report. Profiling that report requires explicitly supplying its ID.

Profiles from separate workflow runs are independent snapshots, not a same-host
paired experiment. Each is linked to its own same-host authoritative benchmark;
optimization acceptance still requires a same-host baseline/target comparison.
The mean-based `--min-delta-pct` benchmark option is not a median optimization
gate.

## Options

```
zig build -Diterations=1000        # reduce iterations for quick testing
zig build -Dzamrc=/path/to/zamrc   # custom zamrc path
zig build -Dzamr=/path/to/zamr     # custom zamr path
```

## Notes

- The AOT and interpreter modes require `zamrc`/`zamr` to support all wasm opcodes
  used by CoreMark. As the Zig-based toolchain matures, these modes will become functional.
- Native mode works immediately and can be used as the baseline comparison.

## Profiling

To dig into where the AOT spends its time, run the in-process sampling
profiler (linux + aarch64/x86_64; SIGPROF + setitimer at 1 ms):

```
zig build coremark-profile
```

It prints a header line, a deterministic top-10 hot-function table, and the
disassembly of the top-3 hot functions. Function names are resolved from the
wasm `name` custom section; samples that land in import trampolines or runtime
helpers are aggregated under `<helper>` / `<host>` synthetic buckets so the
counts add up.

Sample (aarch64, `coremark_wasi_nofp.wasm`):

```
[coremark-profile] total_samples=3725 dropped=0 wall_ms=14904 interval_us=1000
[coremark-profile] top-10 hot functions:
    idx    samples     self_ms   self_pct  name
  -----  ---------  ----------  ---------  ----
     15       1512      1512.0     40.32%  core_bench_list
     22       1070      1070.0     28.53%  core_state_transition
     19        799       799.0     21.31%  matrix_test
     ...
```

The top-3 set is stable across runs; the tail of the top-10 has minor jitter
between runs (a couple of single-digit-sample functions exchange positions),
which is expected of any sampling profiler.

To bisect against the wasmtime gap, the equivalent invocation on the wasmtime
side is provided as a documented helper (not built into `zig build`):

```
bash scripts/profile_wasmtime_coremark.sh
```

This script runs `wasmtime compile` followed by `perf record -F 1000 -e
cycles:u` and then `perf report --stdio --no-children`, finishing with the
first 80 lines of `llvm-objdump -d` on the precompiled `.cwasm`. The `perf`
path requires `kernel.perf_event_paranoid <= 2`; bump it once with
`sudo sysctl -w kernel.perf_event_paranoid=1`. The zamr `coremark-profile`
step does **not** depend on `perf_event_paranoid` (it only uses POSIX SIGPROF).
