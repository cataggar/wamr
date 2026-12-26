//! End-to-end checks that compiled code computes the right values in shapes
//! that native backends have got wrong before: partial-width operands, results
//! that share a register with an operand, and immediates or frame offsets
//! outside the short encodings.
//!
//! Part of the `trap_order_test.zig` binary.

const std = @import("std");
const builtin = @import("builtin");

const expectScriptPasses = @import("trap_order_test.zig").expectScriptPasses;
const expectModesPass = @import("trap_order_test.zig").expectModesPass;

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

fn times(comptime text: []const u8, comptime count: usize) []const u8 {
    comptime {
        @setEvalBranchQuota(10_000 + count);
        var out: [count][text.len]u8 = undefined;
        for (&out) |*copy| copy.* = text[0..text.len].*;
        const flat: [count * text.len]u8 = @bitCast(out);
        return &flat;
    }
}

/// `count` lines of `template`, with `#` replaced by the line number.
fn repeat(comptime template: []const u8, comptime count: usize) []const u8 {
    comptime {
        @setEvalBranchQuota(1_000_000);
        var out: []const u8 = "";
        for (0..count) |i| {
            for (template) |c| {
                out = out ++ if (c == '#') std.fmt.comptimePrint("{d}", .{i}) else &[_]u8{c};
            }
            out = out ++ "\n";
        }
        return out;
    }
}

test "AOT values: copysign with a shared result register and with spilled operands" {
    try expectScriptPasses("copysign",
        \\(module
        \\  (type $t (func (param f64) (result f64)))
        \\  (table funcref (elem $id))
        \\  (func $id (type $t) (local.get 0))
        \\  (func (export "shared") (param $s i32) (param $m i32) (result f64) (local $c f64)
        \\    (local.set $c (f64.copysign (f64.convert_i32_s (local.get $m)) (f64.convert_i32_s (local.get $s))))
        \\    (loop $l
        \\      (local.set $c (select (local.get $c) (f64.const 0) (local.get $s)))
        \\      (local.set $c (call_indirect (type $t) (local.get $c) (i32.const 0)))
        \\      (br_if $l (i32.const 0)))
        \\    (local.get $c)))
        \\(assert_return (invoke "shared" (i32.const -7) (i32.const 1)) (f64.const -1))
        \\(assert_return (invoke "shared" (i32.const 7) (i32.const -1)) (f64.const 1))
    );
    // More values live across a call than there are callee-saved registers.
    const count = 24;
    try expectScriptPasses("copysign-spilled", comptime "(module (global $g (mut i32) (i32.const 0))\n" ++
        "(func $nop (if (global.get $g) (then (call $nop))))\n" ++
        spilledCopysign("f64", "f64.convert_i32_s", count) ++ spilledCopysign("f32", "f32.convert_i32_s", count) ++ ")\n" ++
        \\(assert_return (invoke "f64" (i32.const -5)) (f64.const -300))
        \\(assert_return (invoke "f64" (i32.const 5)) (f64.const 300))
        \\(assert_return (invoke "f32" (i32.const -5)) (f32.const -300))
        \\(assert_return (invoke "f32" (i32.const 5)) (f32.const 300))
    );
}

/// `ty` : (param i32) returning the sum of `count` copysigns of 1..count with
/// the sign of the parameter, all of them live across calls.
fn spilledCopysign(comptime ty: []const u8, comptime convert: []const u8, comptime count: usize) []const u8 {
    return comptime "(func (export \"" ++ ty ++ "\") (param i32) (result " ++ ty ++ ")\n" ++
        repeat("(local $m# " ++ ty ++ ") (local $s# " ++ ty ++ ") (local $r# " ++ ty ++ ")", count) ++
        repeat("(local.set $m# (" ++ convert ++ " (i32.add (i32.eqz (local.get 0)) (i32.const #)))) (local.set $s# (" ++ convert ++
            " (i32.mul (local.get 0) (i32.const 3))))", count) ++
        "(call $nop)\n" ++
        repeat("(local.set $r# (" ++ ty ++ ".copysign (" ++ ty ++ ".add (local.get $m#) (" ++ ty ++ ".const 1)) (local.get $s#)))", count) ++
        "(call $nop)\n(" ++ ty ++ ".const 0)\n" ++
        repeat("(" ++ ty ++ ".add (local.get $r#))", count) ++
        ")\n";
}

test "AOT values: comparison results are i32 whatever they compare" {
    try expectScriptPasses("comparison-types",
        \\(module
        \\  (global $g (mut i32) (i32.const 5))
        \\  (func (export "set folded") (result i32)
        \\    (global.set $g (i64.eq (i64.const 0) (i64.const 0))) (global.get $g))
        \\  (func (export "set select") (param f64 i64 i32) (result i32)
        \\    (global.set $g (select (f64.ge (local.get 0) (f64.const 0)) (i64.lt_u (local.get 1) (i64.const 9)) (local.get 2)))
        \\    (global.get $g))
        \\  (func (export "return folded") (result i32) (i64.lt_u (i64.const 0) (i64.const 1)))
        \\  (func (export "return select") (param f32 i32) (result i32)
        \\    (select (f32.lt (local.get 0) (f32.const 0)) (i32.const 7) (local.get 1)))
        \\  (func (export "return two") (param f64 i32) (result i32 i32)
        \\    (i64.ne (i64.const 1) (i64.const 1)) (select (f64.eq (local.get 0) (f64.const 0)) (i32.const 7) (local.get 1))))
        \\(assert_return (invoke "set folded") (i32.const 1))
        \\(assert_return (invoke "set select" (f64.const -1) (i64.const 1) (i32.const 1)) (i32.const 0))
        \\(assert_return (invoke "set select" (f64.const -1) (i64.const 1) (i32.const 0)) (i32.const 1))
        \\(assert_return (invoke "return folded") (i32.const 1))
        \\(assert_return (invoke "return select" (f32.const -1) (i32.const 1)) (i32.const 1))
        \\(assert_return (invoke "return select" (f32.const -1) (i32.const 0)) (i32.const 7))
        \\(assert_return (invoke "return two" (f64.const 0) (i32.const 1)) (i32.const 0) (i32.const 1))
    );
}

test "AOT values: bitfields that end at bit 63 and the smallest immediate" {
    try expectScriptPasses("extreme-immediates",
        \\(module
        \\  (func (export "high u") (param i64) (result i64)
        \\    (i64.and (i64.shr_u (local.get 0) (i64.const 32)) (i64.const 0xffffffff)))
        \\  (func (export "high s") (param i64) (result i64)
        \\    (i64.shr_s (i64.shl (local.get 0) (i64.const 1)) (i64.const 2)))
        \\  (func (export "high u32") (param i32) (result i32)
        \\    (i32.and (i32.shr_u (local.get 0) (i32.const 16)) (i32.const 0xffff)))
        \\  (func (export "add") (param i64) (result i64) (i64.add (local.get 0) (i64.const 0x8000000000000000)))
        \\  (func (export "sub") (param i64) (result i64) (i64.sub (local.get 0) (i64.const 0x8000000000000000))))
        \\(assert_return (invoke "high u" (i64.const 0x8765432112345678)) (i64.const 0x87654321))
        \\(assert_return (invoke "high s" (i64.const 0x4000000000000008)) (i64.const 0xe000000000000004))
        \\(assert_return (invoke "high u32" (i32.const 0x87654321)) (i32.const 0x8765))
        \\(assert_return (invoke "add" (i64.const 1)) (i64.const 0x8000000000000001))
        \\(assert_return (invoke "sub" (i64.const 1)) (i64.const 0x8000000000000001))
    );
}

test "AOT values: a product added to itself" {
    try expectScriptPasses("double-product",
        \\(module
        \\  (type $t (func (param i64) (result i64)))
        \\  (table funcref (elem $id))
        \\  (func $id (type $t) (local.get 0))
        \\  (func (export "twice") (param $s i64) (param $m i64) (result i64) (local $c i64)
        \\    (local.set $c (i64.mul (local.get $m) (local.get $s)))
        \\    (local.set $c (i64.add (local.get $c) (local.get $c)))
        \\    (loop $l
        \\      (local.set $c (select (local.get $c) (i64.const 0) (i32.wrap_i64 (local.get $s))))
        \\      (local.set $c (call_indirect (type $t) (local.get $c) (i32.const 0)))
        \\      (br_if $l (i32.const 0)))
        \\    (local.get $c)))
        \\(assert_return (invoke "twice" (i64.const -7) (i64.const 3)) (i64.const -42))
    );
}

test "AOT values: copies whose results are never read" {
    // The outer loop runs once, which leaves copies into $i, $j and $k behind.
    try expectScriptPasses("dead-copies",
        \\(module
        \\  (func (export "run") (param $x i64) (result i64)
        \\    (local $a i64) (local $i i32) (local $j i64) (local $k i64) (local $s i64) (local $n i32)
        \\    (local.set $a (i64.clz (local.get $x)))
        \\    (block $out (loop $outer
        \\      (local.set $n (i32.const 3))
        \\      (loop $l
        \\        (local.set $s (i64.add (i64.mul (local.get $s) (i64.const 10)) (local.get $a)))
        \\        (local.set $a (i64.add (local.get $a) (i64.const 1)))
        \\        (br_if $l (local.tee $n (i32.sub (local.get $n) (i32.const 1)))))
        \\      (br_if $out (i32.const 1))
        \\      (local.set $i (i32.sub (local.get $i) (i32.const 1)))
        \\      (local.set $j (i64.sub (local.get $j) (i64.const 1)))
        \\      (local.set $k (i64.sub (local.get $k) (i64.const 1)))
        \\      (br_if $outer (i64.eq (i64.extend_i32_u (local.get $i)) (i64.mul (local.get $k) (local.get $j))))))
        \\    (local.get $s)))
        \\(assert_return (invoke "run" (i64.const 65535)) (i64.const 5340))
    );
}

test "AOT values: SIMD multiply and add round separately" {
    // x*x needs more bits than a lane has; a fused multiply-add keeps them.
    try expectScriptPasses("simd-mul-add",
        \\(module
        \\  (func (export "f32x4") (param $x f32) (param $y f32) (result v128)
        \\    (f32x4.sub (f32x4.mul (f32x4.splat (local.get $x)) (f32x4.splat (local.get $x))) (f32x4.splat (local.get $y))))
        \\  (func (export "f32x4 add") (param $x f32) (param $y f32) (result v128)
        \\    (f32x4.add (f32x4.splat (local.get $y)) (f32x4.mul (f32x4.splat (local.get $x)) (f32x4.splat (local.get $x)))))
        \\  (func (export "f64x2 sub") (param $x f64) (param $y f64) (result v128)
        \\    (f64x2.sub (f64x2.splat (local.get $y)) (f64x2.mul (f64x2.splat (local.get $x)) (f64x2.splat (local.get $x)))))
        \\  (func (export "f64x2 add") (param $x f64) (param $y f64) (result v128)
        \\    (f64x2.add (f64x2.mul (f64x2.splat (local.get $x)) (f64x2.splat (local.get $x))) (f64x2.splat (local.get $y)))))
        \\(assert_return (invoke "f32x4" (f32.const 0x1.001p0) (f32.const 0x1.002p0)) (v128.const f32x4 0 0 0 0))
        \\(assert_return (invoke "f32x4 add" (f32.const 0x1.001p0) (f32.const -0x1.002p0)) (v128.const f32x4 0 0 0 0))
        \\(assert_return (invoke "f64x2 sub" (f64.const 0x1.0000002p0) (f64.const 0x1.0000004p0)) (v128.const f64x2 0 0))
        \\(assert_return (invoke "f64x2 add" (f64.const 0x1.0000002p0) (f64.const -0x1.0000004p0)) (v128.const f64x2 0 0))
    );
}

test "relaxed SIMD multiply-add agrees between the interpreter and native code" {
    const f32_bits = if (builtin.cpu.arch == .aarch64) "0x33800000" else "0";
    const f64_bits = if (builtin.cpu.arch == .aarch64) "0x3c90000000000000" else "0";
    try expectScriptPasses("relaxed-mul-add",
        \\(module
        \\  (func (export "f32") (result i32)
        \\    (i32.reinterpret_f32 (f32x4.extract_lane 0 (f32x4.relaxed_madd
        \\      (v128.const f32x4 0x1.001p0 0 0 0) (v128.const f32x4 0x1.001p0 0 0 0)
        \\      (v128.const f32x4 -0x1.002p0 0 0 0)))))
        \\  (func (export "f64") (result i64)
        \\    (i64.reinterpret_f64 (f64x2.extract_lane 0 (f64x2.relaxed_madd
        \\      (v128.const f64x2 0x1.0000002p0 0) (v128.const f64x2 0x1.0000002p0 0)
        \\      (v128.const f64x2 -0x1.0000004p0 0))))))
    ++ "\n(assert_return (invoke \"f32\") (i32.const " ++ f32_bits ++ "))" ++
        "\n(assert_return (invoke \"f64\") (i64.const " ++ f64_bits ++ "))");
}

test "AOT values: v128 arguments that trade places" {
    try expectScriptPasses("v128-arguments",
        \\(module
        \\  (type $t (func (param v128 v128 v128 v128 v128 v128 v128 v128) (result i32)))
        \\  (table funcref (elem $digits))
        \\  (func $digits (type $t) (local $h i32)
        \\    (local.set $h (i32.add (i32.mul (local.get $h) (i32.const 10)) (i32x4.extract_lane 0 (local.get 0))))
        \\    (local.set $h (i32.add (i32.mul (local.get $h) (i32.const 10)) (i32x4.extract_lane 0 (local.get 1))))
        \\    (local.set $h (i32.add (i32.mul (local.get $h) (i32.const 10)) (i32x4.extract_lane 0 (local.get 2))))
        \\    (local.set $h (i32.add (i32.mul (local.get $h) (i32.const 10)) (i32x4.extract_lane 0 (local.get 3))))
        \\    (local.set $h (i32.add (i32.mul (local.get $h) (i32.const 10)) (i32x4.extract_lane 0 (local.get 4))))
        \\    (local.set $h (i32.add (i32.mul (local.get $h) (i32.const 10)) (i32x4.extract_lane 0 (local.get 5))))
        \\    (local.set $h (i32.add (i32.mul (local.get $h) (i32.const 10)) (i32x4.extract_lane 0 (local.get 6))))
        \\    (i32.add (i32.mul (local.get $h) (i32.const 10)) (i32x4.extract_lane 0 (local.get 7))))
        \\  (func (export "run") (param $x i32) (result i32) (local $a v128) (local $b v128) (local $c v128) (local $d v128)
        \\    (local.set $a (i32x4.splat (local.get $x)))
        \\    (local.set $b (i32x4.splat (i32.add (local.get $x) (i32.const 1))))
        \\    (local.set $c (i32x4.splat (i32.add (local.get $x) (i32.const 2))))
        \\    (local.set $d (i32x4.splat (i32.add (local.get $x) (i32.const 3))))
        \\    (call_indirect (type $t) (local.get $a) (local.get $b) (local.get $c)
        \\      (local.get $d) (local.get $a) (local.get $b) (local.get $a) (local.get $c) (i32.const 0))))
        \\(assert_return (invoke "run" (i32.const 1)) (i32.const 12341213))
    );
}

test "AOT values: cmpxchg whose replacement shares a register with the result" {
    // The Zabt text parser cannot spell atomics, so this is the binary of:
    //   (module (memory 1 1 shared)
    //     (func (export "run") (param $x i64) (result i64)
    //       (drop (call $f (i32.const 0) (local.get $x))) (i64.load (i32.const 0)))
    //     (func $f (param $p i32) (param $x i64) (result i64) (local $e i64)
    //       (local.set $e (i64.load offset=8 (local.get $p)))
    //       (i64.mul (local.get $e) (i64.extend_i32_u (i32.add
    //         (i32.wrap_i64 (i64.atomic.rmw.cmpxchg (local.get $p) (local.get $e) (local.get $x)))
    //         (i32.load offset=16 (local.get $p)))))))
    try expectScriptPasses("cmpxchg",
        \\(module binary
        \\  "\00\61\73\6d\01\00\00\00\01\0c\02\60\01\7e\01\7e\60\02\7f\7e\01\7e\03\03\02\00\01\05\04\01\03\01"
        \\  "\01\07\07\01\03\72\75\6e\00\00\0a\31\02\0e\00\41\00\20\00\10\01\1a\41\00\29\03\00\0b\20\01\01\7e"
        \\  "\20\00\29\03\08\21\02\20\02\20\00\20\02\20\01\fe\49\03\00\a7\20\00\28\02\10\6a\ad\7e\0b")
        \\(assert_return (invoke "run" (i64.const 5)) (i64.const 5))
    );
}

test "AOT values: tail calls out of a frame beyond the short offsets" {
    // The interpreter's stack in these tests is too small for that many locals.
    try expectModesPass(&.{.aot}, std.testing.allocator, "large-frame-tail-call", comptime "(module\n" ++
        \\  (type $t (func (param i64 i64) (result i64)))
        \\  (table funcref (elem $f))
        \\  (func $f (type $t) (i64.sub (local.get 0) (local.get 1)))
    ++ "\n(func (export \"indirect\") (param i64) (result i64) (local" ++ times(" i64", 4100) ++ ")\n" ++
        \\    (local.set 4000 (i64.mul (local.get 0) (i64.const 3)))
        \\    (return_call_indirect (type $t) (local.get 4000) (local.get 0) (i32.const 0))))
        \\(assert_return (invoke "indirect" (i64.const 21)) (i64.const 42))
    );
}

test "AOT values: function and type indices beyond the short offsets" {
    try expectScriptPasses("far-indices", comptime "(module (table $t 1 funcref)\n" ++
        times("(type (func))(func)\n", 4200) ++
        \\  (type $i (func (param i64 i32) (result i32)))
        \\  (func $last (type $i) (i32.sub (i32.wrap_i64 (local.get 0)) (local.get 1)))
        \\  (elem declare func $last)
        \\  (func (export "run") (param i64) (result i32)
        \\    (table.set $t (i32.const 0) (ref.func $last))
        \\    (call_indirect $t (type $i) (local.get 0) (i32.const 2) (i32.const 0))))
        \\(assert_return (invoke "run" (i64.const 44)) (i32.const 42))
    );
}

test "AOT values: more stack arguments than fit a short offset" {
    try expectScriptPasses("many-arguments", comptime "(module\n" ++
        "(type $i (func (param" ++ times(" i64", 600) ++ ") (result i64)))\n" ++
        "(type $v (func (param" ++ times(" v128", 300) ++ ") (result i32)))\n" ++
        \\  (table funcref (elem $i $v))
        \\  (func $i (type $i) (i64.sub (i64.mul (local.get 7) (local.get 598)) (local.get 599)))
        \\  (func $v (type $v) (i32.sub (i32.mul (i32x4.extract_lane 0 (local.get 8)) (i32x4.extract_lane 3 (local.get 298)))
        \\    (i32x4.extract_lane 2 (local.get 299))))
        \\  (func (export "i64") (param i64) (result i64) (call_indirect (type $i)
    ++ times("(i64.const 10)", 598) ++ "(local.get 0) (i64.const 3) (i32.const 0)))\n" ++
        \\  (func (export "v128") (param i32) (result i32) (call_indirect (type $v)
    ++ times("(v128.const i32x4 10 0 0 0)", 298) ++
        \\    (i32x4.splat (local.get 0)) (v128.const i32x4 1 2 3 4) (i32.const 1))))
        \\(assert_return (invoke "i64" (i64.const 9)) (i64.const 87))
        \\(assert_return (invoke "v128" (i32.const 9)) (i32.const 87))
    );
}

test "AOT values: tail calls with stack arguments" {
    // $few has less room for arguments than the functions it leaves to, and
    // $pair returns its second result in memory. Deep recursion needs constant
    // stack space, which the x86-64 backend does not have for such calls.
    const aarch64 = builtin.cpu.arch == .aarch64;
    const deep = if (aarch64) "100000" else "100";
    try expectScriptPasses("tail-call-arguments",
        \\(module
        \\  (type $t (func (param i64 i64 i64 i64 i64 i64 i64 i64 v128 i64) (result i64)))
        \\  (type $p (func (param i64 i64 i64 i64 i64 i64 i64 i64 i64) (result i64 i64)))
        \\  (table funcref (elem $count $pair))
        \\  (func $count (type $t)
        \\    (if (i64.eqz (local.get 0)) (then
        \\      (return (i64.add (i64.mul (local.get 7) (i64.const 100)) (i64.add (local.get 9) (i64x2.extract_lane 1 (local.get 8)))))))
        \\    (return_call $count (i64.sub (local.get 0) (i64.const 1)) (local.get 2) (local.get 1) (local.get 4) (local.get 3)
        \\      (local.get 6) (local.get 5) (local.get 9) (local.get 8) (local.get 7)))
        \\  (func $pair (type $p)
        \\    (if (i64.eqz (local.get 0)) (then (return (local.get 7) (local.get 8))))
        \\    (return_call_indirect (type $p) (i64.sub (local.get 0) (i64.const 1)) (local.get 2) (local.get 1) (local.get 4) (local.get 3)
        \\      (local.get 6) (local.get 5) (local.get 8) (local.get 7) (i32.const 1)))
        \\  (func $few (param i64) (result i64)
        \\    (return_call_indirect (type $t) (local.get 0) (i64.const 1) (i64.const 2) (i64.const 3) (i64.const 4) (i64.const 5)
        \\      (i64.const 6) (i64.const 7) (v128.const i64x2 0 1000000) (i64.const 8) (i32.const 0)))
        \\  (func (export "count") (param i64) (result i64) (return_call $few (local.get 0)))
        \\  (func (export "pair") (param i64) (result i64 i64)
        \\    (return_call $pair (local.get 0) (i64.const 1) (i64.const 2) (i64.const 3) (i64.const 4) (i64.const 5)
        \\      (i64.const 6) (i64.const 7) (i64.const 8))))
        \\(assert_return (invoke "count" (i64.const 2)) (i64.const 1000708))
    ++ "\n(assert_return (invoke \"count\" (i64.const " ++ deep ++ "1)) (i64.const 1000807))" ++ (if (aarch64)
        "\n(assert_return (invoke \"pair\" (i64.const 1)) (i64.const 8) (i64.const 7))" ++
            "\n(assert_return (invoke \"pair\" (i64.const " ++ deep ++ "0)) (i64.const 7) (i64.const 8))"
    else
        ""));
}

test "AOT atomic wait and notify keep the carry of address plus offset" {
    // The Zabt text parser cannot spell atomics, so this is the binary of:
    //   (module (memory 1 1 shared)
    //     (func (export "notify") (param i32) (result i32)
    //       (memory.atomic.notify offset=8 (local.get 0) (i32.const 1)))
    //     (func (export "notify far") (param i32) (result i32)
    //       (memory.atomic.notify offset=0xfffffff8 (local.get 0) (i32.const 1)))
    //     (func (export "wait32") (param i32) (result i32)
    //       (memory.atomic.wait32 offset=8 (local.get 0) (i32.const 1) (i64.const 0)))
    //     (func (export "wait64") (param i32) (result i32)
    //       (memory.atomic.wait64 offset=0xfffffff8 (local.get 0) (i64.const 1) (i64.const 0))))
    try expectModesPass(&.{.aot}, std.testing.allocator, "atomic-carry",
        \\(module binary
        \\  "\00\61\73\6d\01\00\00\00\01\06\01\60\01\7f\01\7f\03\05\04\00\00\00\00\05\04\01\03\01\01\07\29\04"
        \\  "\06\6e\6f\74\69\66\79\00\00\0a\6e\6f\74\69\66\79\20\66\61\72\00\01\06\77\61\69\74\33\32\00\02\06"
        \\  "\77\61\69\74\36\34\00\03\0a\39\04\0a\00\20\00\41\01\fe\00\02\08\0b\0e\00\20\00\41\01\fe\00\02\f8"
        \\  "\ff\ff\ff\0f\0b\0c\00\20\00\41\01\42\00\fe\01\02\08\0b\10\00\20\00\42\01\42\00\fe\02\03\f8\ff\ff"
        \\  "\ff\0f\0b")
        \\(assert_return (invoke "notify" (i32.const 0)) (i32.const 0))
        \\(assert_return (invoke "wait32" (i32.const 0)) (i32.const 1))
        \\(assert_trap (invoke "notify" (i32.const -8)) "out of bounds memory access")
        \\(assert_trap (invoke "notify far" (i32.const 8)) "out of bounds memory access")
        \\(assert_trap (invoke "wait32" (i32.const -8)) "out of bounds memory access")
        \\(assert_trap (invoke "wait64" (i32.const 8)) "out of bounds memory access")
    );
}

test "AOT values: switches with more variables than a dispatch should copy" {
    const count = 20;
    try expectScriptPasses("switch-copies", comptime "(module\n" ++
        // The cases fall through, share targets and go back to the loop from
        // the switch itself.
        "(func (export \"cases\") (param $pc i32) (param $fuel i32) (result i64)\n" ++
        repeat("(local $l# i64)", count) ++
        "(block $done (loop $top\n" ++
        "(br_if $done (i32.eqz (local.get $fuel)))\n" ++
        "(local.set $fuel (i32.sub (local.get $fuel) (i32.const 1)))\n" ++
        repeat("(local.set $l# (i64.add (local.get $l#) (i64.const #)))", count) ++
        "(block $c2 (block $c1 (block $c0 (br_table $c0 $c1 $c0 $top $c1 $c2 (local.get $pc)))\n" ++
        repeat("(local.set $l# (i64.add (local.get $l#) (i64.extend_i32_u (local.get $pc))))", count) ++
        "(local.set $pc (i32.const 4)))\n" ++
        repeat("(local.set $l# (i64.rotl (local.get $l#) (i64.const #)))", count) ++
        "(local.set $pc (i32.add (local.get $pc) (i32.const 1))))\n" ++
        repeat("(local.set $l# (i64.mul (local.get $l#) (i64.const 3)))", count) ++
        "(local.set $pc (i32.and (local.get $fuel) (i32.const 3))) (br $top)))\n" ++
        "(i64.const 0)\n" ++ repeat("(i64.mul (i64.const 31)) (i64.xor (local.get $l#))", count) ++ ")\n" ++
        // The switch is the loop: every value it copies is one it has read, the
        // number among them. `$old` is one from before the last copy, and also
        // what the loop would find in `$old` if it went on.
        "(func (export \"self\") (param $pc i32) (result i64) (local $old i64)\n" ++
        repeat("(local $l# i64)", count) ++
        "(block $done (loop $self\n" ++
        "(local.set $l3 (i64.add (local.get $l3) (local.get $old)))\n" ++
        "(local.set $old (local.get $l7))\n" ++
        repeat("(local.set $l# (i64.add (i64.mul (local.get $l#) (i64.const 3)) (i64.extend_i32_u (i32.add (local.get $pc) (i32.const #)))))", count) ++
        "(local.get $pc) (local.set $pc (i32.sub (local.get $pc) (i32.const 1)))\n" ++
        "(br_table $done $self $self $self)))\n" ++
        "(local.get $old)\n" ++ repeat("(i64.mul (i64.const 31)) (i64.xor (local.get $l#))", count) ++ ")\n" ++
        ")\n" ++
        \\(assert_return (invoke "cases" (i32.const 0) (i32.const 9)) (i64.const -5661034370139267558))
        \\(assert_return (invoke "cases" (i32.const 1) (i32.const 9)) (i64.const -5661034370139267558))
        \\(assert_return (invoke "cases" (i32.const 2) (i32.const 10)) (i64.const 606048630743377813))
        \\(assert_return (invoke "cases" (i32.const 3) (i32.const 3)) (i64.const 1060315633643039036))
        \\(assert_return (invoke "cases" (i32.const 9) (i32.const 11)) (i64.const 2614357077177296657))
        \\(assert_return (invoke "self" (i32.const 0)) (i64.const -1487480165684947104))
        \\(assert_return (invoke "self" (i32.const 5)) (i64.const 5881230249819384508))
    );
}
