//! `br_on_null`, `br_on_non_null` and `ref.as_non_null` in compiled code. The
//! spec suite runs these instructions in the interpreter only.
//!
//! Part of the `trap_order_test.zig` binary.

const aot_harness = @import("aot_harness.zig");
const expectScriptPasses = @import("trap_order_test.zig").expectScriptPasses;

/// Every function takes a number that chooses between $seven and null. The
/// label is the one of the function, of a block, or of a loop.
const script =
    \\(module
    \\  (type $number (func (result i32)))
    \\  (global $steps (mut i32) (i32.const 0))
    \\  (elem declare func $seven $nine)
    \\  (func $seven (type $number) (i32.const 7))
    \\  (func $nine (type $number) (i32.const 9))
    \\  (func $pick (param i32) (result (ref null $number))
    \\    (if (result (ref null $number)) (local.get 0) (then (ref.func $seven)) (else (ref.null $number))))
    \\  (func (export "steps") (result i32) (global.get $steps) (global.set $steps (i32.const 0)))
    \\
    \\  (func (export "null, no value") (param i32)
    \\    (br_on_null 0 (call $pick (local.get 0)))
    \\    (global.set $steps (call_ref $number)))
    \\  (func (export "null, one value") (param i32) (result i32)
    \\    (i32.const 41)
    \\    (br_on_null 0 (call $pick (local.get 0)))
    \\    (i32.add (call_ref $number)))
    \\  (func (export "null, three values") (param i32) (result i32 i64 f64)
    \\    (local $f (ref null $number))
    \\    (i32.const 1) (i64.const 2) (f64.const 3)
    \\    (br_on_null 0 (call $pick (local.get 0)))
    \\    (local.set $f) (drop) (f64.convert_i64_s) (drop) (drop)
    \\    (call_ref $number (local.get $f)) (i64.const 20) (f64.const 30))
    \\  (func (export "null, from inside") (param i32) (result i32)
    \\    (block (result i32)
    \\      (loop (result i32)
    \\        (i32.const 41)
    \\        (br_on_null 2 (call $pick (local.get 0)))
    \\        (i32.add (call_ref $number)))
    \\      (i32.add (i32.const 100))))
    \\  (func (export "null, block") (param i32) (result i32)
    \\    (block (result i32)
    \\      (i32.const 41)
    \\      (br_on_null 0 (call $pick (local.get 0)))
    \\      (i32.add (call_ref $number)))
    \\    (i32.add (i32.const 100)))
    \\  (func (export "null, loop") (param i32) (result i32)
    \\    (local $n i32)
    \\    (i32.const 1)
    \\    (loop (param i32) (result i32)
    \\      (i32.mul (i32.const 2))
    \\      (local.set $n (i32.add (local.get $n) (i32.const 1)))
    \\      (br_on_null 0 (call $pick (i32.gt_u (local.get $n) (local.get 0))))
    \\      (i32.add (call_ref $number))))
    \\
    \\  (func $non-null (param i32) (result (ref null $number))
    \\    (br_on_non_null 0 (call $pick (local.get 0)))
    \\    (ref.func $nine))
    \\  (func (export "non-null, reference") (param i32) (result i32) (call_ref $number (call $non-null (local.get 0))))
    \\  (func $non-null-many (param i32) (result i32 i64 (ref null $number))
    \\    (block
    \\      (i32.const 5) (i64.const 6)
    \\      (br_on_non_null 1 (call $pick (local.get 0)))
    \\      (drop) (drop))
    \\    (i32.const 50) (i64.const 60) (ref.func $nine))
    \\  (func (export "non-null, three values") (param i32) (result i32 i64 i32)
    \\    (call $non-null-many (local.get 0))
    \\    (call_ref $number))
    \\  (func (export "non-null, block") (param i32) (result i32)
    \\    (block (result (ref $number))
    \\      (br_on_non_null 0 (call $pick (local.get 0)))
    \\      (ref.func $nine))
    \\    (call_ref $number))
    \\
    \\  (func (export "as non-null") (param i32) (result i32)
    \\    (global.set $steps (i32.const 1))
    \\    (i32.const 100)
    \\    (ref.as_non_null (call $pick (local.get 0)))
    \\    (global.set $steps (i32.const 2))
    \\    (i32.add (call_ref $number)))
    \\  (func (export "as non-null, dropped") (param i32)
    \\    (drop (ref.as_non_null (call $pick (local.get 0)))))
    \\  (func (export "as non-null, extern") (param externref) (result i32)
    \\    (drop (ref.as_non_null (local.get 0)))
    \\    (i32.const 1)))
    \\(assert_return (invoke "null, no value" (i32.const 0)))
    \\(assert_return (invoke "steps") (i32.const 0))
    \\(assert_return (invoke "null, no value" (i32.const 1)))
    \\(assert_return (invoke "steps") (i32.const 7))
    \\(assert_return (invoke "null, one value" (i32.const 0)) (i32.const 41))
    \\(assert_return (invoke "null, one value" (i32.const 1)) (i32.const 48))
    \\(assert_return (invoke "null, three values" (i32.const 0)) (i32.const 1) (i64.const 2) (f64.const 3))
    \\(assert_return (invoke "null, three values" (i32.const 1)) (i32.const 7) (i64.const 20) (f64.const 30))
    \\(assert_return (invoke "null, from inside" (i32.const 0)) (i32.const 41))
    \\(assert_return (invoke "null, from inside" (i32.const 1)) (i32.const 148))
    \\(assert_return (invoke "null, block" (i32.const 0)) (i32.const 141))
    \\(assert_return (invoke "null, block" (i32.const 1)) (i32.const 148))
    \\(assert_return (invoke "null, loop" (i32.const 0)) (i32.const 9))
    \\(assert_return (invoke "null, loop" (i32.const 4)) (i32.const 39))
    \\(assert_return (invoke "non-null, reference" (i32.const 0)) (i32.const 9))
    \\(assert_return (invoke "non-null, reference" (i32.const 1)) (i32.const 7))
    \\(assert_return (invoke "non-null, three values" (i32.const 0)) (i32.const 50) (i64.const 60) (i32.const 9))
    \\(assert_return (invoke "non-null, three values" (i32.const 1)) (i32.const 5) (i64.const 6) (i32.const 7))
    \\(assert_return (invoke "non-null, block" (i32.const 0)) (i32.const 9))
    \\(assert_return (invoke "non-null, block" (i32.const 1)) (i32.const 7))
    \\(assert_return (invoke "as non-null" (i32.const 1)) (i32.const 107))
    \\(assert_return (invoke "steps") (i32.const 2))
    \\(assert_trap (invoke "as non-null" (i32.const 0)) "null reference")
    \\(assert_return (invoke "steps") (i32.const 1))
    \\(assert_return (invoke "as non-null, dropped" (i32.const 1)))
    \\(assert_trap (invoke "as non-null, dropped" (i32.const 0)) "null reference")
    \\(assert_return (invoke "as non-null, extern" (ref.extern 3)) (i32.const 1))
    \\(assert_trap (invoke "as non-null, extern" (ref.null extern)) "null reference")
;

test "branches on null references take the values of their label" {
    try expectScriptPasses("reference-branches", script);
    aot_harness.g_optimize = false;
    defer aot_harness.g_optimize = true;
    try expectScriptPasses("reference-branches", script);
}
