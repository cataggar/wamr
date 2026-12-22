//! Help texts of the `wamrc` subcommands that compile.

pub const compile =
    \\Usage: wamrc compile [options] <input.wasm> [-o <output.cwasm>]
    \\
    \\Compile a .wasm module to a .cwasm AOT binary. If `-o` is omitted,
    \\the output filename is derived by replacing the `.wasm` suffix on the
    \\input with `.cwasm` (or appending `.cwasm` if no `.wasm` suffix).
    \\
    \\Options:
    \\  -o <path>                     Output .cwasm path (default: <input>.cwasm)
    \\  --target=<x86_64|aarch64>     Target architecture (default: host)
    \\  --profile=unikraft-x86_64    Validate and emit the native embedding contract
    \\  -O0                           Disable IR optimizations
    \\  --jobs <N>                    Compile functions on up to N threads
    \\                                 (default: one per CPU). The output is
    \\                                 the same for every N. IR dumps, timing
    \\                                 and the other diagnostics that follow
    \\                                 function order use one thread.
    \\  --fuel-points                 Emit deterministic fuel polls (for `wamr run --fuel` / `--timeout`)
    \\  --cancel-points               Emit cooperative cancel polls (for `wamr run --timeout`)
    \\  --aarch64-no-scheduler        Disable AArch64 instruction scheduler
    \\  --aarch64-no-xreg-alloc       Disable AArch64 X-register allocator
    \\  --benchmark-disable-cancel-points
    \\                                 Suppress entry/loop cancel polls only
    \\                                 in a wamrc built with
    \\                                 -Dbenchmark-cancel-point-toggle=true.
    \\
    \\IR diagnostics (post-frontend IR snapshots; one snapshot per
    \\matching function-pass pair, last-write-wins on repeated runs):
    \\  --dump-ir-after=<name>        Dump IR after the named pass. Use
    \\                                 `initial` for the post-frontend
    \\                                 pre-opt state and `final` for the
    \\                                 fully-optimised state. Pass names
    \\                                 are the Zig pipeline function
    \\                                 names (e.g. `forwardLocalGet`,
    \\                                 `forwardRedundantLoads`,
    \\                                 `lowerPhisToLocals`). Repeat to
    \\                                 dump after multiple passes.
    \\  --dump-ir-functions=<glob>    Restrict dumps to functions whose
    \\                                 wasm name matches the glob.
    \\                                 Supports `*` wildcards. Repeat to
    \\                                 union multiple globs. Default: `*`.
    \\                                 Each function is tried against the
    \\                                 glob under three names: its IR
    \\                                 name (currently only set via
    \\                                 frontend name-section parsing —
    \\                                 not yet implemented), the first
    \\                                 matching wasm export, and the
    \\                                 synthetic `func<N>` /
    \\                                 `func<0N>` (zero-padded) indices.
    \\  --dump-ir-out=<dir>           Directory to write dumps into
    \\                                 (created if missing). Default:
    \\                                 stdout, one snapshot per pass per
    \\                                 function preceded by a header
    \\                                 comment.
    \\  --verify-ir[=<mode>]          Run the IR invariant checker (#624)
    \\                                 after every pass that mutated the
    \\                                 function. Modes:
    \\                                   off
    \\                                   after-each-pass (default with --verify-ir)
    \\                                   load-forwarding (adds the #738/#794
    \\                                                    load-forwarding
    \\                                                    soundness check)
    \\                                   paranoid        (adds operand-width
    \\                                                    sanity check, #628)
    \\                                 Default: on for safety builds, off
    \\                                 for release builds; overridden by
    \\                                 WAMR_AOT_VERIFY_IR when set.
    \\  --no-verify-ir                Disable the IR verifier (overrides
    \\                                 the safety-build default).
    \\  --cache <path>                #761 Phase 2 codegen cache sidecar.
    \\                                 Read on entry (if exists) to reuse
    \\                                 cached native code per function
    \\                                 whose IR hash still matches; write
    \\                                 the (possibly-updated) cache back
    \\                                 to <path> after a successful emit.
    \\                                 Cache is invalidated wholesale on
    \\                                 any header mismatch (build id,
    \\                                 target arch+abi, module-level
    \\                                 codegen invariants, func count).
    \\
;

pub const compile_component =
    \\Usage: wamrc compile-component [options] <component.wasm> [-o <manifest.json>]
    \\
    \\Precompile every embedded core module of a component, writing each
    \\as `<stem>.<N>.cwasm` next to the source `.wasm` and a versioned
    \\`<stem>.cwasm.json` manifest sidecar (with build-id and component
    \\sha256; rejected on mismatch). If `-o` is omitted, the manifest
    \\path is derived from the input by stripping `.wasm` and appending
    \\`.cwasm.json`; per-core artifacts land in the manifest's directory.
    \\
    \\Options:
    \\  -o <manifest.json>            Manifest path (default: <input>.cwasm.json)
    \\  --target=<x86_64|aarch64>     Target architecture (default: host)
    \\  -O0                           Disable IR optimizations (every core)
    \\  --jobs <N>                    Compile functions on up to N threads
    \\                                 (default: one per CPU). The output is
    \\                                 the same for every N. IR dumps, timing
    \\                                 and the other diagnostics that follow
    \\                                 function order use one thread.
    \\  --fuel-points                 Emit deterministic fuel polls in every core
    \\  --cancel-points               Emit cooperative cancel polls in every core
    \\  --verify-ir[=<mode>]          Run the IR verifier after optimized IR
    \\                                 passes. Modes: off, after-each-pass,
    \\                                 load-forwarding, paranoid, default.
    \\                                 Default: on for safety builds, off for
    \\                                 release builds; overridden by
    \\                                 WAMR_AOT_VERIFY_IR when set.
    \\  --no-verify-ir                Disable the IR verifier.
    \\  --cache-dir <dir>             #761 Phase 2 codegen cache root. Per
    \\                                 core: read/write `<dir>/core<N>.cache`
    \\                                 to reuse cached native code for any
    \\                                 function whose IR hash still matches.
    \\                                 Header-incompatible caches fall back
    \\                                 to full recompile of that core
    \\                                 (warn-only, never errors).
    \\
    \\Diagnostics env:
    \\  WAMR_AOT_PASS_TIMING=1        Log slow pass and verifier phases
    \\                                 (existing pass-timing diagnostics).
    \\  WAMR_AOT_PASS_TIMING_THRESHOLD_MS=<ms>
    \\                                 Pass/verifier threshold (default: 100).
    \\  WAMR_AOT_ANALYSIS_TIMING=1    Log slow buildSuccessors /
    \\                                 computeDominators calls.
    \\  WAMR_AOT_ANALYSIS_TIMING_THRESHOLD_MS=<ms>
    \\                                 Slow-call threshold (default: 100).
    \\  WAMR_AOT_ANALYSIS_TIMING_MODULE=<N>
    \\  WAMR_AOT_ANALYSIS_TIMING_FUNC=<N>
    \\                                 Optional module/function filters.
    \\  WAMR_AOT_CODEGEN_TIMING=1     Log native-codegen cost per function
    \\                                 (x86_64: setup/liveness/regalloc/emit
    \\                                 sub-phases + hash; module summary).
    \\  WAMR_AOT_CODEGEN_TIMING_THRESHOLD_MS=<ms>
    \\                                 Per-function threshold (default: 100).
    \\  WAMR_AOT_CODEGEN_TIMING_EVERY_N_FUNCS=<N>
    \\                                 Also log every Nth function.
    \\  WAMR_AOT_CODEGEN_TIMING_MODULE=<N>
    \\  WAMR_AOT_CODEGEN_TIMING_FUNC=<N>
    \\                                 Optional module/function filters.
    \\
;
