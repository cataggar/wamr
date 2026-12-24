# Mutable globals that several core modules share

`src/tests/shared_globals_test.zig` and `zig build test-shared-globals` run this
component in every mode. The `.wasm` file is checked in, so the build needs no
`wasm-tools`. Rebuild it after editing the `.wat`:

```sh
wasm-tools parse cores.wat -o cores.wasm && wasm-tools strip -a cores.wasm -o cores.wasm
```
