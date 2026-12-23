//! End-to-end checks that compiled code computes the right values in shapes
//! that native backends have got wrong before: partial-width operands, results
//! that share a register with an operand, and immediates or frame offsets
//! outside the short encodings.
//!
//! Part of the `trap_order_test.zig` binary.

const expectScriptPasses = @import("trap_order_test.zig").expectScriptPasses;

test "AOT values: i32.popcnt ignores the upper half of its register" {
    try expectScriptPasses("popcnt",
        \\(module
        \\  (func (export "wrap") (param i64) (result i32) (i32.popcnt (i32.wrap_i64 (local.get 0))))
        \\  (func (export "sub") (param i32) (result i32) (i32.popcnt (i32.sub (i32.const 1) (local.get 0))))
        \\  (func (export "mul") (param i32) (result i32) (i32.popcnt (i32.mul (local.get 0) (local.get 0))))
        \\  (func (export "i64") (param i64) (result i64) (i64.popcnt (i64.sub (i64.const 1) (local.get 0)))))
        \\(assert_return (invoke "wrap" (i64.const 0xffffffff00000001)) (i32.const 1))
        \\(assert_return (invoke "sub" (i32.const 3)) (i32.const 31))
        \\(assert_return (invoke "mul" (i32.const 0x10001)) (i32.const 2))
        \\(assert_return (invoke "i64" (i64.const 3)) (i64.const 63))
    );
}
