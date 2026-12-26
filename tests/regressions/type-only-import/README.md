# Imports of interfaces that have only types

`zig build test` runs `run.wasm` with `wamrc run` and expects exit code 0. Nothing provides its imports `test:types/*`, and nothing has to: they have no functions and no resources of their own, also not in the instances that they export. A nested component gets one of them with `with`, as in composed components, passes it on to its own child and exports it again; the component exports it again too. Two of them reach their type through an outer alias. componentize-py builds such an import into every component (`componentize-py:init/types`). Wasmtime runs this component too.

The `.wasm` file is checked in, so the build needs no `wasm-tools`. Rebuild it after editing the `.wat`:

```sh
wasm-tools parse run.wat -o run.wasm && wasm-tools strip -a run.wasm -o run.wasm
```
