# Zamr

Zamr is a WebAssembly runtime and ahead-of-time compiler. It is a fork of [WAMR](https://github.com/bytecodealliance/wasm-micro-runtime), rewritten in Zig and maintained with AI assistance.

It passes the [WebAssembly/spec](https://github.com/WebAssembly/spec) test suite: 257 `.wast` files and 65,135 assertions, gated against `tests/spec-baseline.tsv` on every PR (`zig build spec-testsuite`). It supports the [Component Model](https://github.com/webassembly/component-model). It has a very fast cold start, small engine binary size with no dependencies, and is easy to build & fork.

This is an independent project. It is not affiliated with, sponsored by, or endorsed by the upstream WAMR project or the Bytecode Alliance. Please report problems in [this repository's issues](https://github.com/wazig-dev/zamr/issues), not upstream.

[Wasmtime](https://github.com/bytecodealliance/wasmtime) is currently about 2.1x faster in CoreMark steady-state throughput. For cold start, this repo's in-process JIT mode is instead ~4.9x *faster* than wasmtime's default run on small modules — see [docs/bench/jit-cold-start-comparison-2026-07-10.md](docs/bench/jit-cold-start-comparison-2026-07-10.md) for the full measured comparison (AOT, JIT `.fast`/`.full` presets, and wasmtime, across both cold-start and steady-state axes). Wasmtime has years of production usage and use with a proven track record and security audits.

## Install

Install pre-built binaries from GitHub Releases with [ghr](https://cataggar.github.io/ghr/):

```console
$ ghr install wazig-dev/zamr
```

See [INSTALL.md](INSTALL.md) for verifying downloads, upgrading from `wamr`, and building from source.

## Tools

 - **zamrc**: AOT compiler — compile a `.wasm` module to a native `.cwasm` binary (`zamrc compile foo.wasm`)
 - **zamr**: run a precompiled `.cwasm` file (`zamr run foo.cwasm`), or a plain `.wasm` module directly when built with `-Djit=true` — see [JIT mode](#jit-mode) below

### Guest environment

`zamr run` and `zamr serve` start guests with an empty environment. Pass
`--env NAME=VALUE` to set one variable, or `--env NAME` to copy a variable
from the host when it exists. Pass `--inherit-env` to expose the full host
environment. These options can be combined; explicit `--env` values override
inherited values, repeated names use the last explicit value, and the guest
receives no duplicate names.

`zamrc run` and `zamrc serve` forward the same options. Host environment
variables used by the runtime itself, including `ZAMR_LOG_LEVEL`,
`ZAMR_LOG_FORMAT`, `ZAMR_CONFIG_*`, JIT settings, and cache-directory
settings, remain available to the runtime without being exposed to the guest.

## JIT mode

By default `zamr` is **AOT-only**: it links only the runtime, not the
compiler, so it stays small (~17 MB) and requires a precompiled
`.cwasm` artifact for every module. Building with `-Djit=true` instead
links the compiler in and adds an opt-in **in-process JIT**: `zamr run
foo.wasm` compiles the module in memory and executes it in the same
process, one command, no `.cwasm` artifact ever hits disk —
[`wasmtime run`](https://wasmtime.dev)-style ergonomics, at the cost of
a bigger binary (~25 MB) and per-invocation compile latency.

| | AOT-only (default) | JIT (`-Djit=true`) |
|---|---|---|
| Build | `zig build -Doptimize=safe` | `zig build -Doptimize=safe -Djit=true` |
| Core wasm | `zamrc compile foo.wasm` → `zamr run foo.cwasm` | `zamr run foo.wasm` |
| Component | `zamrc compile-component foo.wasm` → `zamr run foo.wasm` (auto-detects the sidecar manifest) | `zamr run foo.wasm` (no manifest needed) |
| One-shot testing | `zamrc run foo.wasm` (compiles, then runs `zamr` in its place) | `zamr run foo.wasm` (single process, no subprocess) |
| Binary size / compiler | Small; no compiler linked in | Larger; compiler linked in |

Both flows produce identical guest-observable behavior — the JIT path
reuses the exact same compiler (`src/compiler`) and AOT loader/runtime
(`src/runtime/aot`) as the two-step flow, just without the disk
round-trip. `zamr serve` (the `wasi:http` server) supports the same
JIT fallback for components with no sidecar manifest. See issue
[#863](https://github.com/wazig-dev/zamr/issues/863) for the full plan
and design rationale.

On x86_64 the JIT first compiles with a fast single-pass baseline
compiler and moves hot functions and loops to optimized code in the
background. Functions the baseline compiler does not support, such as
those with vectors or tail calls, go straight to the optimizer that
`zamrc compile` uses. On other architectures, and with
`ZAMR_JIT_FULL_OPT=1`, that optimizer compiles the whole module before
the program starts, in parallel if that helps. See
[docs/bench/jit-cold-start-comparison-2026-07-10.md](docs/bench/jit-cold-start-comparison-2026-07-10.md)
for measured cold-start and throughput numbers across every mode
(two-step AOT, `zamrc run`, both JIT presets, and wasmtime).

### Compile cache

Pass `--cache` to `zamr run` / `zamr serve` (JIT builds) to keep the
compiled `.cwasm` code in a content-keyed on-disk cache, so repeated
runs of the same module skip compilation:

```console
$ zamr run --cache foo.wasm            # default directory
$ zamr run --cache=./cwasm foo.wasm    # explicit directory
$ zamr run --cache-clear               # delete cached entries and exit
```

Entries are keyed by a SHA-256 over the exact input bytes (each core
module of a component is cached separately), the compiler build (a
build-time digest of the zamr sources and build options, plus the `zamr`
executable's size/mtime/inode, so any rebuild or upgrade invalidates
everything) and every option that changes emitted code (target, pass
preset, JIT tier, `--fuel` / `--timeout` instrumentation). The default
directory is `$XDG_CACHE_HOME/zamr/cwasm`, else
`~/Library/Caches/zamr/cwasm` on macOS or `~/.cache/zamr/cwasm`
elsewhere; only `--cache=DIR` (not `--cache DIR`) selects another.
Entries are written atomically (temp file + rename) and verified on load
(header, key, length, SHA-256); a corrupt or stale entry, or an unusable
directory, falls back to a normal compile instead of failing the run.
Set `ZAMR_AOT_DEBUG=1` to log hits and misses to stderr. Lazy-JIT cores
and diagnostic compile options are never cached.

Because cached code is executed, the cache only trusts files nobody else
could have planted: the directory must be reached without symlinks, be
owned by you and not be group/other-writable, and entries must be
regular files with the same owner and mode rules (new directories are
created `0700`, entries `0600`). Anything else is ignored, and
`--cache-clear` refuses to clear such a directory. These checks
use POSIX ownership and mode bits, so on Windows (where ACLs are not
verified) the cache is always skipped and `--cache-clear` fails. Embedders can use the same cache
through `zamr.cwasm_cache` (`Cache`, `compileCoreWasm`) and
`component_aot_compile.precompileComponentInMemoryCached`.

## Building

Requires [Zig](https://ziglang.org/) 0.17.1. No other dependencies.

```console
$ git clone https://github.com/wazig-dev/zamr
$ cd zamr
$ zig build
```

For release builds:

```console
$ zig build -Doptimize=safe
```

`ReleaseSafe` is the primary source-build recommendation. The 2026-05-29 optimize-mode comparison shows cold-start `noop.cwasm` at ×0.54 Safe/Fast and SIMD interpreter rows at ×0.99 median on the project VM, while also showing `ReleaseSafe` catching a CoreMark AOT compiler invariant before timing; see [`docs/bench/optimize-mode-comparison-2026-05-29.md`](docs/bench/optimize-mode-comparison-2026-05-29.md).

Cross-compilation works out of the box:

```console
$ zig build -Dtarget=aarch64-linux -Doptimize=safe
$ zig build -Dtarget=aarch64-macos -Doptimize=safe
$ zig build -Dtarget=x86_64-windows -Doptimize=safe
$ zig build -Dtarget=wasm32-wasi -Doptimize=safe
```

The `wasm32-wasi` target produces an interpreter-only `zamr.wasm` that can
run core WebAssembly modules inside a WASI runtime such as Wasmtime. Native
AOT/JIT execution, `zamrc`, Component Model execution, `serve`, shared
memory, and host threads are intentionally excluded from this target.

Native Unikraft integration is documented separately:
**[`docs/unikraft-aot.md`](docs/unikraft-aot.md)** defines the compiler-free
library boundary, while **[`docs/unikraft-images.md`](docs/unikraft-images.md)**
documents the source-pinned raw/QCOW2/fixed-VHD image workflow, six local
acceptance modes, evidence records, and Azure authority boundary.

## Running tests

Unit tests:

```console
$ zig build test
```

Architecture guardrails (module layer imports and the file-size growth
ratchet, see [`docs/architecture-guardrails.md`](docs/architecture-guardrails.md)):

```console
$ zig build check-architecture
```

Spec tests:

```console
$ zig build
$ ./zig-out/bin/spec-test-runner tests/spec-json
```

WASI conformance ([WebAssembly/wasi-testsuite][wts]):

```console
$ git submodule update --init tests/wasi-testsuite
$ pip install -r tests/wasi-testsuite/test-runner/requirements.txt
$ zig build wasi-testsuite      # WASI Preview 1 + Preview 2 — 71 / 72 passing
$ zig build wasi-p3-testsuite-unfiltered # WASI Preview 3 — 55 / 55 passing
$ zig build wasi-p3-testsuite-jit-unfiltered -Djit=true # Same 55-fixture contract with no sidecars
$ zig build wasi-p3-parity      # Same fixtures via zamr + wasmtime, diff the reports
$ zig build test-wasi-0-3-3     # WASI 0.3.3 cumulative component conformance (map, implements, http/filter, threading)
```

The upstream `do_wait` timeout is 5s; that matches GitHub Actions runner
timings but is tight on slow developer VMs (e.g. `http-fields` takes
~11s on the project Azure dev VM). Set `ZAMR_TESTSUITE_TIMEOUT=<seconds>`
to override it — see
[`tests/wasi-testsuite-runner-patch/`](tests/wasi-testsuite-runner-patch/wasi_test_runner.py)
([#583](https://github.com/wazig-dev/zamr/issues/583) A7).

The suite drives the freshly-built `zamr` CLI through the in-tree adapter at
[`tests/wasi-testsuite-adapter/zamr-zig.py`](tests/wasi-testsuite-adapter/zamr-zig.py)
and applies the curated expectations at
[`tests/wasi-testsuite-expectations.toml`](tests/wasi-testsuite-expectations.toml) (Preview 1 / 2)
and [`tests/wasi-p3-testsuite-expectations.toml`](tests/wasi-p3-testsuite-expectations.toml)
(Preview 3, currently empty). The unfiltered P3 contract requires all 55
fixtures to execute and pass. Every entry
in either expectation file must carry a one-line rationale and a follow-up issue number.
When a previously-skipped test starts passing, delete the entry — the suite is
the gate against regressions in already-shipped WASI host functions.

`zig build wasi-p3-parity` is the cross-runtime gate ([#583
C1](https://github.com/wazig-dev/zamr/issues/583)): it runs the same
`wasm32-wasip3` corpus through zamr **and** upstream
[Wasmtime](https://wasmtime.dev/) (CI pin `v51.0.2`, matching the
updated upstream suite) and diffs the JSON reports via
[`scripts/diff_testsuite_reports.zig`](scripts/diff_testsuite_reports.zig).
The classifier exits non-zero on:

* *Regressions* — zamr fails a fixture that Wasmtime still passes
  (a true zamr regression).
* *Stale skip-list entries* — a fixture listed in
  [`tests/wasi-p3-parity-skip.json`](tests/wasi-p3-parity-skip.json)
  is no longer in the zamr-pass / Wasmtime-fail shape (e.g. the
  upstream Wasmtime / wasi-testsuite fix has landed and the entry
  must be retired).
* *Undocumented Wasmtime-side bugs* under `--strict` — a fixture
  zamr passes but Wasmtime fails for which the skip-list has no
  tracking entry.

The skip-list at
[`tests/wasi-p3-parity-skip.json`](tests/wasi-p3-parity-skip.json)
maps each known Wasmtime-side or fixture-side bug to an upstream
tracking issue. Entries listed there are *documented* deltas — they
are reported on stderr but never fail the parity gate. On the
55-fixture `prod/testsuite-base` (`de056c60`, WASI 0.3.2) corpus,
Zamr passes all 55 fixtures and Wasmtime v51.0.2 passes 53 / 55
(with `http-client-path-none` and `http-request` documented). To document a new Wasmtime delta,
file an upstream issue at `bytecodealliance/wasmtime` (or
`WebAssembly/wasi-testsuite` for fixture bugs) and add an entry
keyed by fixture name with the tracking URL as the value. The CI
workflow at
[`.github/workflows/wasi-p3-parity.yml`](.github/workflows/wasi-p3-parity.yml)
runs the gate on push to `main` and nightly and is *required* — a
new zamr regression or new undocumented Wasmtime delta blocks the
merge queue.

[wts]: https://github.com/WebAssembly/wasi-testsuite

## WASI

`zamr` ships the WASI 0.2.x **and** cumulative 0.3.0–0.3.3 interface surface
(`wasi:cli`, `wasi:clocks` including `timezone`, `wasi:filesystem`,
`wasi:http` including `filter@0.3.3`, `wasi:io`, `wasi:random`,
`wasi:sockets`) plus the Component Model features required by WASI 0.3.3
(`map<K, V>`, `implements` / `@external-id`, and cooperative threading
`0x26..0x2d` with per-thread `context.{get,set}`). The Preview 1 gate is
green (`zig build wasi-testsuite` — **71 / 72** Preview 1 fixtures; the
remaining skip is a flaky upstream fixture that compares clock reads without
accounting for second rollover, not a crash). The Preview 3 gate
(`zig build wasi-p3-testsuite-unfiltered`) executes all 55 fixtures:
all 55 pass through both manifest AOT and no-sidecar JIT, and
`zig build test-wasi-0-3-3` verifies cumulative WASI 0.3.3 features in
both interpreter and AOT modes. Outbound HTTP and HTTPS issue real
requests via `std.http.Client` and Zig's `std.crypto.tls`.

See **[`docs/wasi.md`](docs/wasi.md)** for the full feature matrix —
interface → version → method count → fixture pass-rate → known
limitations — and [#583](https://github.com/wazig-dev/zamr/issues/583)
for post-Preview-3 hardening items.

To exercise the real outbound HTTPS path in unit tests (off by default
so CI stays hermetic):

```console
$ zig build test -Dnetwork_tests=true
```

### wasi:http

The `wasi:http/handler@0.3.0` incoming-handler server (PRs #580 + #595)
accepts plaintext HTTP/1.1 — keep-alive, chunked Transfer-Encoding,
response trailers, and 431 / 413 oversize limits are all in. **HTTPS
termination** ([#609](https://github.com/wazig-dev/zamr/issues/609)) is
live:

```console
$ zamr serve --addr <addr> --tls-cert=<cert.pem> --tls-key=<key.pem> app.wasm
$ zamr serve --addr <addr> --tls-pem=<combined.pem> app.wasm   # cert + key in one file
```

The cert chain (`std.crypto.Certificate.Bundle`) and PEM-encoded private
key (PKCS#8 / RSA / EC) are parsed + validated at startup, so a missing
file, malformed PEM, or key/cert mismatch surfaces before `bind(2)`.
Each accepted connection is upgraded with a TLS 1.3 server-side handshake
(RSA and ECDSA server certificates) before HTTP/1.1 is served over the
encrypted stream. Server-side TLS comes from the pure-Zig
[`cataggar/tls.zig`](https://github.com/cataggar/tls.zig) dependency —
Zig 0.16's `std.crypto.tls` ships only a client. When `--tls-cert` /
`--tls-pem` is omitted the listener serves plaintext HTTP/1.1.

## Configuration

`wasi:config@0.2.0-rc.1` (`store.get` / `store.get-all`) is wired
through a layered host adapter (#583 B6). Guest components import
`wasi:config/store@0.2.0-rc.1` and read `string → string` pairs from
two sources:

1. **Environment variables** prefixed with `ZAMR_CONFIG_`. The
   prefix is stripped and the remainder lower-cased ASCII
   (`ZAMR_CONFIG_API_KEY=secret` → `api_key=secret`).
2. **JSON file** passed via `--config-store=PATH`. The file must
   be a flat object of string values (`{"key":"value", …}`); nested
   objects, arrays, or non-string scalars are rejected at startup.

**Precedence: file overrides env.** When the same lower-cased key
appears in both layers, the env entry is dropped and the file value
wins. Surviving env-only entries are appended after the file entries.

```console
$ cat config.json
{ "host": "api.example.com", "timeout_ms": "5000" }

$ ZAMR_CONFIG_HOST=localhost ZAMR_CONFIG_DEBUG=1 \
    zamr run --config-store=config.json my-component.wasm
# Guest sees: host=api.example.com (file wins), timeout_ms=5000 (file),
#             debug=1 (env-only).
```

The in-memory store never surfaces the `error` arms (`upstream` /
`io`) defined by `wasi:config@0.2.0-rc.1` — every lookup returns
`Ok(Some)` or `Ok(None)`. Those arms are reserved for future Vault /
Kubernetes ConfigMaps / etc. back-ends.

## License

[Apache 2.0](LICENSE)
