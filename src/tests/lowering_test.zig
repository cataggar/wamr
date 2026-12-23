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

test "AOT lowering: comparisons as scalar operands of SIMD instructions" {
    try expectScriptPasses("simd-comparison-operands",
        \\(module
        \\  (func (export "splat") (param i64) (result v128) (i32x4.splat (i64.eqz (local.get 0))))
        \\  (func (export "lane") (param f64 i32) (result v128)
        \\    (i8x16.replace_lane 1 (v128.const i64x2 0 0)
        \\      (select (f64.lt (local.get 0) (f64.const 0)) (f64.gt (local.get 0) (f64.const 0)) (local.get 1))))
        \\  (func (export "shift") (param i64) (result v128)
        \\    (i64x2.shl (v128.const i64x2 3 4) (i64.gt_s (local.get 0) (i64.const 0)))))
        \\(assert_return (invoke "splat" (i64.const 0)) (v128.const i32x4 1 1 1 1))
        \\(assert_return (invoke "lane" (f64.const -1) (i32.const 1)) (v128.const i64x2 256 0))
        \\(assert_return (invoke "lane" (f64.const -1) (i32.const 0)) (v128.const i64x2 0 0))
        \\(assert_return (invoke "shift" (i64.const 9)) (v128.const i64x2 6 8))
    );
}
