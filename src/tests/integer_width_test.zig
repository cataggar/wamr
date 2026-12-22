//! End-to-end checks that optimized code keeps 32- and 64-bit integers apart:
//! results wrap to 32 bits, i64 conditions look at all 64 bits, and removed
//! width conversions leave the right value behind.
//!
//! Part of the `trap_order_test.zig` binary. Random programs cover the same
//! ground at the IR level in `src/compiler/ir/integer_width_test.zig`.

const expectScriptPasses = @import("trap_order_test.zig").expectScriptPasses;

test "AOT integer width: folded i32 constants wrap" {
    try expectScriptPasses("i32-constants",
        \\(module
        \\  (func (export "shl") (result i32) (i32.eqz (i32.shl (i32.const 0x80000000) (i32.const 1))))
        \\  (func (export "mul") (result i32)
        \\    (if (result i32) (i32.mul (i32.const 65536) (i32.const 65536)) (then (i32.const 7)) (else (i32.const 9))))
        \\  (func (export "add") (result i32)
        \\    (if (result i32) (i32.add (i32.const -1) (i32.const 1)) (then (i32.const 7)) (else (i32.const 9))))
        \\  (func (export "sub") (param i32 i32) (result i32)
        \\    (select (local.get 0) (local.get 1)
        \\      (i32.sub (i32.add (i32.const 0x7fffffff) (i32.const 1)) (i32.const 0x80000000))))
        \\  (func (export "shr_u") (result i32) (i32.eq (i32.shr_u (i32.const -1) (i32.const 0)) (i32.const -1)))
        \\  (func (export "rotl") (result i32) (i32.eq (i32.rotl (i32.const 1) (i32.const 31)) (i32.const 0x80000000)))
        \\  (func (export "rotr") (result i32) (i32.eq (i32.rotr (i32.const 1) (i32.const 1)) (i32.const 0x80000000)))
        \\  (func (export "div_u") (result i32) (i32.eq (i32.div_u (i32.const -2) (i32.const 1)) (i32.const -2)))
        \\  (func (export "rem_u") (result i32) (i32.eq (i32.rem_u (i32.const -2) (i32.const -1)) (i32.const -2)))
        \\  (func (export "div by wrapped 0") (result i32)
        \\    (i32.div_u (i32.const 5) (i32.mul (i32.const 65536) (i32.const 65536)))))
        \\(assert_return (invoke "shl") (i32.const 1))
        \\(assert_return (invoke "mul") (i32.const 9))
        \\(assert_return (invoke "add") (i32.const 9))
        \\(assert_return (invoke "sub" (i32.const 5) (i32.const 6)) (i32.const 6))
        \\(assert_return (invoke "shr_u") (i32.const 1))
        \\(assert_return (invoke "rotl") (i32.const 1))
        \\(assert_return (invoke "rotr") (i32.const 1))
        \\(assert_return (invoke "div_u") (i32.const 1))
        \\(assert_return (invoke "rem_u") (i32.const 1))
        \\(assert_trap (invoke "div by wrapped 0") "integer divide by zero")
    );
}

test "AOT integer width: i64 zero tests" {
    try expectScriptPasses("i64-eqz",
        \\(module
        \\  (func (export "if") (param i64) (result i32)
        \\    (if (result i32) (i64.eqz (local.get 0)) (then (i32.const 1)) (else (i32.const 2))))
        \\  (func (export "select") (param i64 i32 i32) (result i32)
        \\    (select (local.get 1) (local.get 2) (i64.eqz (local.get 0))))
        \\  (func (export "loop") (param i64) (result i32)
        \\    (local $n i32)
        \\    (loop $l
        \\      (local.set $n (i32.add (local.get $n) (i32.const 1)))
        \\      (local.set 0 (i64.shl (local.get 0) (i64.const 1)))
        \\      (br_if $l (i32.eqz (i64.eqz (local.get 0)))))
        \\    (local.get $n)))
        \\(assert_return (invoke "if" (i64.const 0)) (i32.const 1))
        \\(assert_return (invoke "if" (i64.const 1)) (i32.const 2))
        \\(assert_return (invoke "if" (i64.const 0x100000000)) (i32.const 2))
        \\(assert_return (invoke "select" (i64.const 0) (i32.const 1) (i32.const 2)) (i32.const 1))
        \\(assert_return (invoke "select" (i64.const 0x100000000) (i32.const 1) (i32.const 2)) (i32.const 2))
        \\(assert_return (invoke "loop" (i64.const 1)) (i32.const 64))
    );
}

test "AOT integer width: sign-extending loads of the same bytes" {
    try expectScriptPasses("narrow-loads",
        \\(module
        \\  (memory 1)
        \\  (data (i32.const 0) "\80\ff")
        \\  (func (export "load8_s") (param i32) (result i64)
        \\    (local $narrow i32)
        \\    (local.set $narrow (i32.load8_s (local.get 0)))
        \\    (i64.add (i64.extend_i32_s (local.get $narrow)) (i64.load8_s (local.get 0))))
        \\  (func (export "load16_s") (param i32) (result i64)
        \\    (local $narrow i32)
        \\    (local.set $narrow (i32.load16_s (local.get 0)))
        \\    (i64.add (i64.extend_i32_s (local.get $narrow)) (i64.load16_s (local.get 0))))
        \\  (func (export "other block") (param i32 i32) (result i64)
        \\    (local $narrow i32)
        \\    (local.set $narrow (i32.load8_s (local.get 0)))
        \\    (if (result i64) (local.get 1)
        \\      (then (i64.add (i64.extend_i32_s (local.get $narrow)) (i64.load8_s (local.get 0))))
        \\      (else (i64.const 5)))))
        \\(assert_return (invoke "load8_s" (i32.const 0)) (i64.const -256))
        \\(assert_return (invoke "load16_s" (i32.const 0)) (i64.const -256))
        \\(assert_return (invoke "other block" (i32.const 0) (i32.const 1)) (i64.const -256))
    );
}

test "AOT multi-value return: the first result does not overwrite the others" {
    try expectScriptPasses("multi-return",
        \\(module
        \\  (func (export "const") (result i32 i32) (local $z i32)
        \\    (local.set $z (i32.const 0)) (i32.const 1) (local.get $z))
        \\  (func (export "calc") (param i32 i32) (result i32 i32 i32) (local $a i32)
        \\    (local.set $a (i32.add (local.get 0) (i32.const 10)))
        \\    (i32.mul (local.get 1) (i32.const 3)) (local.get $a) (i32.sub (local.get $a) (local.get 1)))
        \\  (func (export "swap") (param i64 i64) (result i64 i64) (local.get 1) (local.get 0))
        \\  (func (export "mixed") (param f64 i32) (result i32 f64) (local.get 1) (local.get 0)))
        \\(assert_return (invoke "const") (i32.const 1) (i32.const 0))
        \\(assert_return (invoke "calc" (i32.const 1) (i32.const 2)) (i32.const 6) (i32.const 11) (i32.const 9))
        \\(assert_return (invoke "swap" (i64.const 5) (i64.const 6)) (i64.const 6) (i64.const 5))
        \\(assert_return (invoke "mixed" (f64.const 1.5) (i32.const 7)) (i32.const 7) (f64.const 1.5))
    );
}
