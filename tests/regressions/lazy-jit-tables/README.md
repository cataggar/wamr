# Deferred functions in tables

`zig build test-lazy-jit -Djit=true -Dlazy_jit=true` runs this component in `src/tests/component_precompile_test.zig`. Each export reaches, through a table or a reference, a function that nothing calls directly, so that the lazy JIT defers it. One of them is a function of another instance in a table that both instances share. The last export uses a second instance of the same core module.

The `.wasm` file is checked in, so the build needs no `wasm-tools`. Rebuild it after editing the `.wat`:

```sh
wasm-tools parse tables.wat -o tables.wasm && wasm-tools strip -a tables.wasm -o tables.wasm
```
