# Execution context of a finished thread

`zig build test-aot-threads -Dlib_wasi_threads=true -Dinterp=false` runs this component.
Three cooperative threads enter one core module and leave it in another order. The last
one must not bring back the execution context of a thread that is gone.

The `.wasm` file is checked in, so the build needs no `wasm-tools`. Rebuild it after
editing the `.wat` (needs `wasm-tools` 1.264):

```sh
wasm-tools parse run.wat -o run.wasm && wasm-tools strip -a run.wasm -o run.wasm
```
