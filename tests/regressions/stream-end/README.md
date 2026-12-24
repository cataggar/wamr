# End of a stream in WASI 0.2

`stdin.wat` reads its standard input to the end with `read`, `skip` and `splice` and their blocking forms.

- At the end, each of them has to fail with `closed`. They used to fail with `last-operation-failed`, so every program that read a file or standard input to its end got an I/O error.
- A request of length 0 has to succeed, also at the end. It says nothing about the stream.

The input is empty or 8 bytes long, and the exit code is its length. Run by `src/tests/cli_sandbox_invoke_test.zig`.

Build the binary with `wasm-tools parse stdin.wat -o stdin.wasm`.
