# Traps behind imports of other core modules

`src/tests/cross_core_trap_test.zig` and `zig build test-cross-core-trap` run these
components. The `.wasm` files are checked in, so the build needs no `wasm-tools`.
Rebuild one after editing its `.wat`:

```sh
wasm-tools parse cores.wat -o cores.wasm && wasm-tools strip -a cores.wasm -o cores.wasm
```
