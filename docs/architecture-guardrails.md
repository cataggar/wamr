# Architecture guardrails

Two pure-Zig checks keep `src/` modular as it grows. Both run in CI (`Zig CI`, linux-x64) through one build step:

```console
$ zig build check-architecture   # = check-layers + check-file-sizes
```

They are inspired by [zwasm](https://github.com/zwasm/zwasm)'s `zone_check` and `file_growth_ratchet`, adapted to wamr's zero-Python automation policy ([`scripts/automation_policy.zig`](../scripts/automation_policy.zig)) and committed-baseline style.

Both `--write-baseline` commands write and sync a temporary file in the destination directory, then close it and atomically replace the baseline. A failed scan, write, or rename leaves the previous baseline intact.

## Module layer dependency checker

[`scripts/layer_check.zig`](../scripts/layer_check.zig) tokenizes every `src/**/*.zig` file with `std.zig.Tokenizer`, so imports in comments and string literals are ignored. It resolves relative file imports and checks named imports against an explicit registry. An unregistered name fails the check rather than silently hiding a dependency.

When adding a build alias, list all its possible `src/` roots in `named_modules`, including bindings used by other build profiles (for example, `guest` can refer to either native JIT or its AOT comparator). Only names known to point outside `src/`, such as standard modules, external packages, generated options and fixtures, or helpers in `scripts/`, belong in `non_source_modules`.

Every `src/` file must belong to exactly one layer of the `layers` table; the most specific path pattern wins. A file may import its own layer and any layer reachable through its declared `deps`. Siblings and higher layers are forbidden. The policy itself is validated: unknown dependencies, patterns owned by two layers, and dependency cycles are errors.

```mermaid
flowchart BT
  platform & shared --> config
  runtime-common --> platform & shared
  runtime-interpreter & runtime-aot --> runtime-common
  wasi --> runtime-interpreter
  compiler-ir --> compiler-support & shared
  compiler-codegen --> compiler-ir
  compiler-aarch64 --> compiler-codegen
  compiler-x86_64 --> compiler-codegen & runtime-aot
  compiler-baseline --> runtime-interpreter
  compiler --> compiler-aarch64 & compiler-x86_64 & runtime-interpreter
  component --> compiler & compiler-baseline & wasi
  api --> component
  library["library (src/root.zig)"] --> api
  bench --> api & wasi
  cli --> library
  entry["entry (other src/*.zig roots)"] --> library & bench & cli
  tests --> entry
```

Consequences of that graph include:

* `compiler-aarch64` and `compiler-x86_64` cannot import each other;
* `runtime-*`, `wasi`, `platform`, and `shared` never import `compiler*` or `component`;
* `compiler-ir` stays independent of the runtime.

In addition, the non-test import closure of `src/aot_native.zig`, the root of the compiler-free `wamr-aot` library, must never reach `src/compiler/`. A violation prints the full import chain.

Imports inside `test` declarations are exempt, because test code is only compiled into test binaries.

Pre-existing violations, currently runtime → WASI coupling, one WASI Preview 3 → component edge, and `src/root.zig` exporting a test harness, are listed in [`scripts/layer-check-baseline.txt`](../scripts/layer-check-baseline.txt). New violations fail the check. A baseline entry that no longer occurs also fails, so the list only shrinks. When you remove a dependency, regenerate the baseline:

```console
$ zig run scripts/layer_check.zig -- --write-baseline
```

To add a new `src/` subsystem, or to deliberately allow a new dependency, edit the `layers` table in `scripts/layer_check.zig` and explain the change in the pull request.

## File-size growth ratchet

[`scripts/file_size_ratchet.zig`](../scripts/file_size_ratchet.zig) counts the lines in every `src/**/*.zig` file:

* **Grandfathered files.** Files in [`scripts/file-size-baseline.txt`](../scripts/file-size-baseline.txt), such as `aarch64/compile.zig`, `x86_64/compile.zig`, and `ir/passes.zig`, may shrink but must never exceed their recorded ceiling. When a file shrinks, the check prints a note suggesting that you lock in the lower ceiling.
* **All other files.** Every other file has a hard limit of 2,000 lines and gets a non-fatal note above the soft limit of 1,500 lines.
* **Stale entries.** A baseline entry fails when its file is deleted or drops back within the hard limit.

Move code out of an oversized file into a focused module, such as one for register allocation, bounds and memory, calls, SIMD, or tests. Do not grow the oversized file. If growth is genuinely justified, regenerate the baseline and justify the ceiling change in review:

```console
$ zig run scripts/file_size_ratchet.zig -- --write-baseline
```
