# Shared function tables

`cores.wat` has three core modules that share a function table and a mutable
funcref global. The 15 success exports return zero in Wasmtime:

```sh
wasmtime run --invoke 'owner()' cores.wasm
wasmtime run --invoke 'multi-reexport()' cores.wasm
wasmtime run --invoke 'tail()' cores.wasm
```

The `null`, `wrong`, and `trap` exports trap. `src/tests/shared_tables_test.zig`
runs every export in the interpreter, AOT with and without optimization, every
JIT tier, forced OSR, and lazy JIT.
