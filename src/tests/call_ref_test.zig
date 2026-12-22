//! `call_ref` and `return_call_ref` in compiled code. The spec suite runs these
//! instructions in the interpreter only.
//!
//! Part of the `trap_order_test.zig` binary.

const aot_harness = @import("aot_harness.zig");
const expectScriptPasses = @import("trap_order_test.zig").expectScriptPasses;

const script =
    \\(module
    \\  (type $unary (func (param i64) (result i64)))
    \\  (type $many (func (param i64 i32 f64 i64 f32 i64 i64 i64 i64 i64) (result i64)))
    \\  (type $two (func (param i64) (result i64 i64)))
    \\  (type $none (func))
    \\  (global $calls (mut i32) (i32.const 0))
    \\  (global $square (ref null $unary) (ref.func $square))
    \\  (table $t 2 (ref null $unary))
    \\  (elem (table $t) (i32.const 0) (ref null $unary) (ref.func $square))
    \\  (elem declare func $negate $sum $pair $count $down)
    \\  (func $square (type $unary) (i64.mul (local.get 0) (local.get 0)))
    \\  (func $negate (type $unary) (i64.sub (i64.const 0) (local.get 0)))
    \\  (func $sum (type $many)
    \\    (i64.add (local.get 0) (i64.add (i64.extend_i32_s (local.get 1)) (i64.add (i64.trunc_f64_s (local.get 2))
    \\      (i64.add (local.get 3) (i64.add (i64.trunc_f32_s (local.get 4)) (i64.add (local.get 5)
    \\        (i64.add (local.get 6) (i64.add (local.get 7) (i64.add (local.get 8) (i64.mul (local.get 9) (i64.const 100))))))))))))
    \\  (func $pair (type $two) (local.get 0) (i64.add (local.get 0) (i64.const 1)))
    \\  (func $count (type $none) (global.set $calls (i32.add (global.get $calls) (i32.const 1))))
    \\  (func (export "calls") (result i32) (global.get $calls))
    \\
    \\  (func (export "nested") (param i64) (result i64)
    \\    (call_ref $unary (call_ref $unary (local.get 0) (ref.func $square)) (ref.func $negate)))
    \\  (func (export "global") (param i64) (result i64) (call_ref $unary (local.get 0) (global.get $square)))
    \\  (func (export "table") (param i64 i32) (result i64) (call_ref $unary (local.get 0) (table.get $t (local.get 1))))
    \\  (func (export "stack arguments") (param i64) (result i64)
    \\    (i64.add (local.get 0)
    \\      (call_ref $many (local.get 0) (i32.const 1) (f64.const 2) (i64.const 3) (f32.const 4)
    \\        (i64.const 5) (i64.const 6) (i64.const 7) (i64.const 8) (i64.const 9) (ref.func $sum))))
    \\  (func (export "two results") (param i64) (result i64)
    \\    (i64.sub (i64.mul (call_ref $two (local.get 0) (ref.func $pair))) (i64.const 1)))
    \\  (func (export "no result") (call_ref $none (ref.func $count)))
    \\  (func (export "null") (param i32) (result i64)
    \\    (local $f (ref null $unary))
    \\    (global.set $calls (i32.const 10))
    \\    (if (local.get 0) (then (local.set $f (ref.func $square))))
    \\    (call_ref $unary (i64.const 5) (local.get $f))
    \\    (global.set $calls (i32.const 11)))
    \\
    \\  (func (export "tail") (param i64) (result i64) (return_call_ref $unary (local.get 0) (ref.func $square)))
    \\  (func (export "tail null") (param i64) (result i64) (return_call_ref $unary (local.get 0) (ref.null $unary)))
    \\  (func $down (export "tail loop") (type $unary)
    \\    (if (result i64) (i64.eqz (local.get 0))
    \\      (then (i64.const 42))
    \\      (else (return_call_ref $unary (i64.sub (local.get 0) (i64.const 1)) (ref.func $down))))))
    \\(assert_return (invoke "nested" (i64.const 16)) (i64.const -256))
    \\(assert_return (invoke "global" (i64.const 16)) (i64.const 256))
    \\(assert_return (invoke "table" (i64.const 16) (i32.const 0)) (i64.const 256))
    \\(assert_trap (invoke "table" (i64.const 16) (i32.const 1)) "null function reference")
    \\(assert_return (invoke "stack arguments" (i64.const 1000)) (i64.const 2936))
    \\(assert_return (invoke "two results" (i64.const 6)) (i64.const 41))
    \\(assert_return (invoke "no result"))
    \\(assert_return (invoke "calls") (i32.const 1))
    \\(assert_trap (invoke "null" (i32.const 0)) "null function reference")
    \\(assert_return (invoke "calls") (i32.const 10))
    \\(assert_return (invoke "null" (i32.const 1)) (i64.const 25))
    \\(assert_return (invoke "calls") (i32.const 11))
    \\(assert_return (invoke "tail" (i64.const 16)) (i64.const 256))
    \\(assert_trap (invoke "tail null" (i64.const 16)) "null function reference")
    \\(assert_return (invoke "tail loop" (i64.const 1000000)) (i64.const 42))
;

test "call_ref: valid, null and tail calls" {
    try expectScriptPasses("call-ref", script);
    aot_harness.g_optimize = false;
    defer aot_harness.g_optimize = true;
    try expectScriptPasses("call-ref", script);
}
