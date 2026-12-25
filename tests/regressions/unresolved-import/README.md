# Unresolved imports in components

A call of an import that nothing was linked to has to trap.

- `component.wat` instantiates a core module without passing anything for its import of an unknown WASI Preview 1 function. Compiled code used to jump to address 0, which ended `wamr` with SIGSEGV. Run by `src/tests/cli_sandbox_invoke_test.zig`.
- `ignored-result.wat` does the same for an import that is not a WASI function. The name of the import contains an escape sequence, which messages used to print as it is. Run by `src/tests/cli_sandbox_invoke_test.zig`.
- `sibling.wat` makes the call from a core module that another one called. The trap ends both calls. Run by `src/tests/cli_sandbox_invoke_test.zig`.
- `interpreter.wat` leaves imports open next to linked ones. The interpreter used to call another function instead, or to read an uninitialized slot. Run by `src/tests/unresolved_import_test.zig`.

Build a binary with `wasm-tools parse NAME.wat -o NAME.wasm`. The components are not valid, because every import of a core module needs an argument, so `wasm-tools validate` rejects them.
