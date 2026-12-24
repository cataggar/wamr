# Host resources that a component drops

`canon resource.drop` of an imported resource type has to release the resource of the host at once. It used to have no effect before the end of the program, so a program could open only as many files as the host allows at the same time.

`files.wat` opens and drops a file 500 times while only 64 files may be open. Then it drops a file whose stream it still has, opens another one, and reads the stream: it has to belong to the first file. Run by `src/tests/cli_sandbox_invoke_test.zig`.

`send.wat` sends a request with `wasi:http/client.send` and returns, exits or traps while the response is outstanding, from `wasi:cli/run` and from `wasi:http/handler`. The host has to end the request, its worker included, before the instance is destroyed, also when the server never answers. Run by `src/tests/http_resource_ownership_test.zig`.

Build the binaries with `wasm-tools parse files.wat -o files.wasm` and `wasm-tools parse send.wat -o send.wasm`.
