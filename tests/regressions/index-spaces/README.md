# Index spaces of components

A component names what it instantiates, calls or exports by an index into the index space of its sort. Nested definitions, imports, aliases and exports all add indices, in binary order.

- `outer-alias.wat` instantiates components and core modules that an outer alias (one or two levels up) or an export names, next to a definition that would get the same index if aliases and exports were not counted. The function `f` of each exported instance returns 7 for the right one and 9 for the wrong one.
- `outer-alias-start.wat` instantiates a component whose start function traps, only through an outer alias.
- `outer-alias-types.wat` instantiates, through an outer alias, a component whose import has a type of the component that defines it, not of the one that instantiates it.
- `func-exports.wat` names functions whose index comes after an export of a function, or after an alias that follows a lift, also through the shim component that wit-component makes for `wasi:cli/run`. Each returns 7 for the right function and 9 for the wrong one.
- `host-func-args.wat` passes functions of the host to nested components: a function of an imported instance, an imported function, and one that a nested component passes on. The test binds them to a host function.

`src/tests/index_spaces_test.zig` and `zig build test-index-spaces` run them in every mode. Wasmtime gives the same results:

```sh
wasmtime run --invoke 'alias-first.f()' outer-alias.wasm   # 7, and the same for the other instances
wasmtime run --invoke 'shim.f()' func-exports.wasm          # 7, and the same for the other exports
wasmtime run outer-alias-start.wasm                        # traps in the start function
wasmtime run outer-alias-types.wasm                        # exit code 0
```

The `.wasm` files are checked in, so the build needs no `wasm-tools`. Rebuild one after editing its `.wat`:

```sh
wasm-tools parse outer-alias.wat -o outer-alias.wasm && wasm-tools strip -a outer-alias.wasm -o outer-alias.wasm
```
