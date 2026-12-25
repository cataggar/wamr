# WASI P3 handler for `wamr serve`

`src/tests/serve_p3_test.zig` and `zig build test-serve-p3` run this component. The
`.wasm` file is checked in, so the build needs no `wasm-tools`. Rebuild it after editing
the `.wat` (needs `wasm-tools` 1.264):

```sh
wasm-tools parse handler.wat -o handler.wasm && wasm-tools strip -a handler.wasm -o handler.wasm
```
