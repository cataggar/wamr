//! End-to-end checks of how WebAssembly is lowered to compiled code: which
//! modules are accepted, where code that is never reached ends, and how
//! results travel between functions.
//!
//! Part of the `trap_order_test.zig` binary.

const expectScriptPasses = @import("trap_order_test.zig").expectScriptPasses;

test "AOT lowering: tail calls that return several values" {
    // Six parameters leave no register for the address of the second result on
    // every target, so the call may need the stack.
    try expectScriptPasses("tail-call-results",
        \\(module
        \\  (type $p (func (param i64 i64 i64 i64 i64 i64) (result i64 i64)))
        \\  (table funcref (elem $swap))
        \\  (func $swap (type $p) (local.get 5) (local.get 4))
        \\  (func $direct (type $p)
        \\    (return_call $swap (local.get 0) (local.get 1) (local.get 2) (local.get 3) (local.get 5) (local.get 4)))
        \\  (func $indirect (type $p)
        \\    (return_call_indirect (type $p) (local.get 0) (local.get 1) (local.get 2) (local.get 3) (local.get 5) (local.get 4) (i32.const 0)))
        \\  (func $ref (type $p)
        \\    (return_call_ref $p (local.get 0) (local.get 1) (local.get 2) (local.get 3) (local.get 5) (local.get 4) (ref.func $swap)))
        \\  (func (export "direct") (param i64 i64) (result i64)
        \\    (i64.sub (call $direct (i64.const 1) (i64.const 2) (i64.const 3) (i64.const 4) (local.get 0) (local.get 1))))
        \\  (func (export "indirect") (param i64 i64) (result i64)
        \\    (i64.sub (call $indirect (i64.const 1) (i64.const 2) (i64.const 3) (i64.const 4) (local.get 0) (local.get 1))))
        \\  (func (export "ref") (param i64 i64) (result i64)
        \\    (i64.sub (call $ref (i64.const 1) (i64.const 2) (i64.const 3) (i64.const 4) (local.get 0) (local.get 1)))))
        \\(assert_return (invoke "direct" (i64.const 50) (i64.const 8)) (i64.const 42))
        \\(assert_return (invoke "indirect" (i64.const 50) (i64.const 8)) (i64.const 42))
        \\(assert_return (invoke "ref" (i64.const 50) (i64.const 8)) (i64.const 42))
    );
}
