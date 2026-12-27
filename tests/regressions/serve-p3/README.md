# Handlers for `zamr serve`

`src/tests/serve_p3_test.zig` and `zig build test-serve-p3` run these components:

- `handler.wat`: a WASI P3 handler without a body, see its first lines.
- `body.wat` (WASI P3) and `body-p2.wat` (WASI 0.2) answer every request with a body of unknown length, which an HTTP/1.1 client gets chunked and an HTTP/1.0 client until the connection ends.
- `length.wat` (WASI P3) answers with the same body and `content-length: 6`; like `body.wat` it settles its trailers after the response.

The `.wasm` files are checked in, so the build needs no `wasm-tools`. Rebuild one after editing its `.wat` (needs `wasm-tools` 1.264):

```sh
wasm-tools parse handler.wat -o handler.wasm && wasm-tools strip -a handler.wasm -o handler.wasm
```
