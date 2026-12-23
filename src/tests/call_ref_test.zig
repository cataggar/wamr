//! `call_ref` and `return_call_ref` in compiled code. The spec suite runs these
//! instructions in the interpreter only.
//!
//! Part of the `trap_order_test.zig` binary.

const std = @import("std");
const aot_harness = @import("aot_harness.zig");
const wast_runner = @import("wast_runner.zig");
const expectScriptPasses = @import("trap_order_test.zig").expectScriptPasses;
const expectScriptPassesIn = @import("trap_order_test.zig").expectScriptPassesIn;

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

// The importer keeps values of its own at the places that the callee changes, so
// it notices a call that runs on the wrong globals or memory.
const imported_script =
    \\(module $E
    \\  (global $g (mut i32) (i32.const 10))
    \\  (global (export "inc global") funcref (ref.func $inc))
    \\  (memory 1)
    \\  (func $inc (export "inc") (global.set $g (i32.add (global.get $g) (i32.const 1))))
    \\  (func (export "get") (result i32) (global.get $g))
    \\  (func (export "poke") (param i32) (i32.store (i32.const 0) (local.get 0)))
    \\  (func (export "peek") (result i32) (i32.load (i32.const 0))))
    \\(register "E" $E)
    \\(module $R
    \\  (import "E" "inc" (func $inc))
    \\  (global $mine (mut i32) (i32.const 1000))
    \\  (memory 1)
    \\  (func (export "add") (param i32) (global.set $mine (i32.add (global.get $mine) (local.get 0))))
    \\  (func (export "mine") (result i32) (global.get $mine))
    \\  (export "inc" (func $inc)))
    \\(register "R" $R)
    \\(module
    \\  (type $none (func))
    \\  (type $i32 (func (result i32)))
    \\  (type $take (func (param i32)))
    \\  (import "E" "inc" (func $inc))
    \\  (import "E" "get" (func $get (result i32)))
    \\  (import "E" "poke" (func $poke (param i32)))
    \\  (import "E" "peek" (func $peek (result i32)))
    \\  (import "R" "inc" (func $again))
    \\  (import "R" "add" (func $add (param i32)))
    \\  (import "R" "mine" (func $theirs (result i32)))
    \\  (import "E" "inc global" (global $inc funcref))
    \\  (global $mine (mut i32) (i32.const 42))
    \\  (memory 1)
    \\  (table $t 8 funcref)
    \\  (elem (table $t) (i32.const 0) func $inc $get $again)
    \\  (elem (table $t) (i32.const 3) funcref (global.get $inc))
    \\  (elem $later funcref (ref.func $inc))
    \\  (elem declare func $inc $get $poke $peek $again $add)
    \\  (func $start (call $inc) (i32.store (i32.const 0) (i32.const 7)))
    \\  (start $start)
    \\  (func (export "direct") (call $inc))
    \\  (func (export "call_ref") (call_ref $none (ref.func $inc)))
    \\  (func (export "call_ref get") (result i32) (call_ref $i32 (ref.func $get)))
    \\  (func (export "tail") (return_call_ref $none (ref.func $inc)))
    \\  (func (export "table") (param i32) (call_indirect $t (type $none) (local.get 0)))
    \\  (func (export "table get") (result i32) (call_indirect $t (type $i32) (i32.const 1)))
    \\  (func (export "fill")
    \\    (table.init $later (i32.const 4) (i32.const 0) (i32.const 1))
    \\    (table.set $t (i32.const 5) (ref.func $again))
    \\    (table.set $t (i32.const 6) (table.get $t (i32.const 0))))
    \\  (func (export "poke") (param i32) (call_ref $take (local.get 0) (ref.func $poke)))
    \\  (func (export "peek") (result i32) (i32.add (i32.mul (call $peek) (i32.const 100)) (call_ref $i32 (ref.func $peek))))
    \\  (func (export "add") (param i32) (result i32) (call_ref $take (local.get 0) (ref.func $add)) (call $theirs))
    \\  (func (export "get") (result i32) (call $get))
    \\  (func (export "mine") (result i32) (i32.add (i32.mul (global.get $mine) (i32.const 100)) (i32.load (i32.const 0)))))
    \\(assert_return (invoke "get") (i32.const 11))
    \\(assert_return (invoke "direct"))
    \\(assert_return (invoke "call_ref"))
    \\(assert_return (invoke "tail"))
    \\(assert_return (invoke "get") (i32.const 14))
    \\(assert_return (invoke "table" (i32.const 0)))
    \\(assert_return (invoke "table" (i32.const 2)))
    \\(assert_return (invoke "table" (i32.const 3)))
    \\(assert_return (invoke "get") (i32.const 17))
    \\(assert_return (invoke "fill"))
    \\(assert_return (invoke "table" (i32.const 4)))
    \\(assert_return (invoke "table" (i32.const 5)))
    \\(assert_return (invoke "table" (i32.const 6)))
    \\(assert_return (invoke "get") (i32.const 20))
    \\(assert_return (invoke "call_ref get") (i32.const 20))
    \\(assert_return (invoke "table get") (i32.const 20))
    \\(assert_return (invoke "poke" (i32.const 9)))
    \\(assert_return (invoke "peek") (i32.const 909))
    \\(assert_return (invoke "add" (i32.const 5)) (i32.const 1005))
    \\(assert_return (invoke "mine") (i32.const 4207))
;

test "call_ref and tables: an imported function runs in its own instance" {
    // The interpreter runner leaks the globals it creates for funcref imports.
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    try expectScriptPassesIn(arena.allocator(), "imported-refs", imported_script);
    aot_harness.g_optimize = false;
    defer aot_harness.g_optimize = true;
    try expectScriptPassesIn(arena.allocator(), "imported-refs", imported_script);
}

test "calls: twenty results in order" {
    const twenty = comptime repeat(" i32", 20);
    // Each result is worth a digit's weight, so a lost or moved one changes the sum.
    try expectScriptPasses("twenty-results", comptime "(module (type $t (func (result" ++ twenty ++ ")))\n(table funcref (elem $f $tail))\n" ++
        "(func $f (type $t)" ++ repeat(" (i32.const 1)", 18) ++ " (i32.const 2) (i32.const 3))\n" ++
        "(func $tail (type $t) (return_call $f))\n" ++
        "(func (export \"direct\") (result i32) (call $f) (i32.sub)" ++ repeat(" (i32.add)", 18) ++ ")\n" ++
        "(func (export \"tail\") (result i32) (call $tail) (i32.sub)" ++ repeat(" (i32.add)", 18) ++ ")\n" ++
        "(func (export \"indirect\") (param i32) (result i32) (call_indirect (type $t) (local.get 0)) (i32.sub)" ++ repeat(" (i32.add)", 18) ++ "))\n" ++
        \\(assert_return (invoke "direct") (i32.const 17))
        \\(assert_return (invoke "tail") (i32.const 17))
        \\(assert_return (invoke "indirect" (i32.const 0)) (i32.const 17))
        \\(assert_return (invoke "indirect" (i32.const 1)) (i32.const 17))
    );
}

test "calls: more results than fit eight bits in compiled code" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const keep_ends = comptime " (local.set $last)" ++ repeat(" (drop)", 298) ++ " (i64.sub (local.get $last))";
    const many = comptime "(module (type $many (func (param i64) (result" ++ repeat(" i64", 300) ++ ")))\n" ++
        "(table funcref (elem $f))\n(func $f (type $many) (local.get 0)" ++ repeat(" (i64.const 5)", 298) ++ " (i64.const 7))\n" ++
        "(func (export \"direct\") (param i64) (result i64) (local $last i64) (call $f (local.get 0))" ++ keep_ends ++ ")\n" ++
        "(func (export \"indirect\") (param i64) (result i64) (local $last i64) (call_indirect (type $many) (local.get 0) (i32.const 0))" ++ keep_ends ++ ")\n" ++
        "(func (export \"ref\") (param i64) (result i64) (local $last i64) (call_ref $many (local.get 0) (ref.func $f))" ++ keep_ends ++ "))\n" ++
        \\(assert_return (invoke "direct" (i64.const 49)) (i64.const 42))
        \\(assert_return (invoke "indirect" (i64.const 49)) (i64.const 42))
        \\(assert_return (invoke "ref" (i64.const 49)) (i64.const 42))
    ;
    const result = wast_runner.runMode(std.testing.allocator, many, "many-results", std.testing.io, .aot);
    try std.testing.expectEqual(@as(u32, 0), result.failed + result.skipped);
    try std.testing.expect(result.passed >= 3);
}

fn repeat(comptime text: []const u8, comptime count: usize) []const u8 {
    comptime {
        const copies: [count][text.len]u8 = @splat(text[0..text.len].*);
        const flat: [count * text.len]u8 = @bitCast(copies);
        return &flat;
    }
}
