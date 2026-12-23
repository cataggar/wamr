# End of a stream in WASI 0.2

`stdin.wat` reads its standard input to the end. The last `blocking-read` has to fail with `closed`. It used to fail with `last-operation-failed`, so every program that read a file or standard input to its end got an I/O error. Run by `src/tests/cli_sandbox_invoke_test.zig`.

Build the binary with `wasm-tools parse stdin.wat -o stdin.wasm`.
