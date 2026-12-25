//! End-to-end checks that AOT code traps exactly where the wasm program does:
//! every effect before the trap has happened, none after it has, and a loop
//! that never reaches an access never traps. Also covers loop unrolling, whose
//! trip count decides which effects happen.
//!
//! Each script runs through the interpreter, which executes the bytecode in
//! order, and then through the AOT pipeline with explicit bounds checks.
//! `src/compiler/ir/trap_order_test.zig` covers the guard-page mode and random
//! programs at the IR level.

const std = @import("std");
const wamr = @import("wamr");
const aot_runtime = wamr.aot_runtime;
const aot_harness = @import("aot_harness.zig");
const spec_json_runner = @import("spec_json_runner.zig");
const wast_runner = @import("wast_runner.zig");

test {
    // Shares this binary, which links the whole runtime.
    _ = @import("immediates_test.zig");
    _ = @import("index64_test.zig");
    _ = @import("integer_width_test.zig");
    _ = @import("call_ref_test.zig");
    _ = @import("reference_branches_test.zig");
    _ = @import("codegen_values_test.zig");
    _ = @import("exception_ops_test.zig");
    _ = @import("gc_values_test.zig");
    _ = @import("validation_test.zig");
    _ = @import("lowering_test.zig");
    _ = @import("initializers_test.zig");
    _ = @import("unresolved_import_test.zig");
}

pub fn expectScriptPasses(name: []const u8, script: []const u8) !void {
    return expectScriptPassesIn(std.testing.allocator, name, script);
}

pub fn expectScriptPassesIn(allocator: std.mem.Allocator, name: []const u8, script: []const u8) !void {
    return expectModesPass(&.{ .interp, .aot }, allocator, name, script);
}

pub fn expectModesPass(comptime modes: []const spec_json_runner.Mode, allocator: std.mem.Allocator, name: []const u8, script: []const u8) !void {
    inline for (modes) |mode| {
        if (comptime mode == .aot and !aot_harness.can_exec_aot) continue;
        const result = wast_runner.runMode(allocator, script, name, std.testing.io, mode);
        errdefer std.debug.print("{s} ({s}): {any}\n", .{ name, @tagName(mode), result });
        try std.testing.expectEqual(@as(u32, 0), result.failed);
        try std.testing.expectEqual(@as(u32, 0), result.skipped);
        try std.testing.expect(result.passed > 0);
    }
}

test "AOT trap order: a store lands before a larger access traps" {
    try expectScriptPasses("scalar",
        \\(module
        \\  (memory 1 1)
        \\  (func (export "scalar") (param $p i32)
        \\    (i32.store8 (local.get $p) (i32.const 7))
        \\    (i32.store (local.get $p) (i32.const 0x01010101)))
        \\  (func (export "peek") (param i32) (result i32) (i32.load8_u (local.get 0))))
        \\(assert_trap (invoke "scalar" (i32.const 65535)) "out of bounds memory access")
        \\(assert_return (invoke "peek" (i32.const 65535)) (i32.const 7))
        \\(module
        \\  (memory i64 1 1)
        \\  (func (export "scalar") (param $p i64)
        \\    (i32.store8 (local.get $p) (i32.const 7))
        \\    (i32.store (local.get $p) (i32.const 0x01010101)))
        \\  (func (export "peek") (param i64) (result i32) (i32.load8_u (local.get 0))))
        \\(assert_trap (invoke "scalar" (i64.const 65535)) "out of bounds memory access")
        \\(assert_return (invoke "peek" (i64.const 65535)) (i32.const 7))
        \\(module
        \\  (memory 1 1)
        \\  (func (export "mixed") (param $base i32)
        \\    (local $i i32)
        \\    (loop $l
        \\      (i32.store8 (i32.add (local.get $base) (local.get $i)) (i32.const 42))
        \\      (drop (i32x4.extract_lane 0 (v128.load8x8_u (i32.add (local.get $base) (local.get $i)))))
        \\      (local.set $i (i32.add (local.get $i) (i32.const 1)))
        \\      (br_if $l (i32.lt_s (local.get $i) (i32.const 10)))))
        \\  (func (export "peek") (param i32) (result i32) (i32.load8_u (local.get 0))))
        \\(assert_trap (invoke "mixed" (i32.const 65535)) "out of bounds memory access")
        \\(assert_return (invoke "peek" (i32.const 65535)) (i32.const 42))
    );
}

test "AOT trap order: effects between accesses with the same base" {
    try expectScriptPasses("effects",
        \\(module
        \\  (memory 1 1)
        \\  (table $t 4 8 funcref)
        \\  (global $g (mut i32) (i32.const 0))
        \\  (func $f)
        \\  (elem declare func $f)
        \\  (elem $e func $f)
        \\  (data $d "abcd")
        \\  (func (export "store") (param $p i32) (param $q i32) (result i32)
        \\    (local $s i32)
        \\    (local.set $s (i32.load (local.get $p)))
        \\    (i32.store (local.get $q) (i32.const 7))
        \\    (i32.add (local.get $s) (i32.load offset=4 (local.get $p))))
        \\  (func (export "v128.store") (param $p i32) (param $q i32) (result i32)
        \\    (local $s i32)
        \\    (local.set $s (i32.load (local.get $p)))
        \\    (v128.store (local.get $q) (v128.const i32x4 1 2 3 4))
        \\    (i32.add (local.get $s) (i32.load offset=4 (local.get $p))))
        \\  (func (export "v128.store32_lane") (param $p i32) (param $q i32) (result i32)
        \\    (local $s i32)
        \\    (local.set $s (i32.load (local.get $p)))
        \\    (v128.store32_lane 1 (local.get $q) (v128.const i32x4 1 2 3 4))
        \\    (i32.add (local.get $s) (i32.load offset=4 (local.get $p))))
        \\  (func (export "global.set") (param $p i32) (param $q i32) (result i32)
        \\    (local $s i32)
        \\    (local.set $s (i32.load (local.get $p)))
        \\    (global.set $g (i32.const 9))
        \\    (i32.add (local.get $s) (i32.load offset=4 (local.get $p))))
        \\  (func (export "table.set") (param $p i32) (param $q i32) (result i32)
        \\    (local $s i32)
        \\    (local.set $s (i32.load (local.get $p)))
        \\    (table.set $t (i32.const 1) (ref.func $f))
        \\    (i32.add (local.get $s) (i32.load offset=4 (local.get $p))))
        \\  (func (export "table.grow") (param $p i32) (param $q i32) (result i32)
        \\    (local $s i32)
        \\    (local.set $s (i32.load (local.get $p)))
        \\    (drop (table.grow $t (ref.null func) (i32.const 1)))
        \\    (i32.add (local.get $s) (i32.load offset=4 (local.get $p))))
        \\  (func (export "data.drop") (param $p i32) (param $q i32) (result i32)
        \\    (local $s i32)
        \\    (local.set $s (i32.load (local.get $p)))
        \\    (data.drop $d)
        \\    (i32.add (local.get $s) (i32.load offset=4 (local.get $p))))
        \\  (func (export "elem.drop") (param $p i32) (param $q i32) (result i32)
        \\    (local $s i32)
        \\    (local.set $s (i32.load (local.get $p)))
        \\    (elem.drop $e)
        \\    (i32.add (local.get $s) (i32.load offset=4 (local.get $p))))
        \\  (func (export "memory.fill") (param $p i32) (param $q i32) (result i32)
        \\    (local $s i32)
        \\    (local.set $s (i32.load (local.get $p)))
        \\    (memory.fill (local.get $q) (i32.const 5) (i32.const 4))
        \\    (i32.add (local.get $s) (i32.load offset=4 (local.get $p))))
        \\  (func (export "peek") (param i32) (result i32) (i32.load (local.get 0)))
        \\  (func (export "g") (result i32) (global.get $g))
        \\  (func (export "is_null") (result i32) (ref.is_null (table.get $t (i32.const 1))))
        \\  (func (export "size") (result i32) (table.size $t))
        \\  (func (export "memory.init") (memory.init $d (i32.const 0) (i32.const 0) (i32.const 1)))
        \\  (func (export "table.init") (table.init $t $e (i32.const 0) (i32.const 0) (i32.const 1))))
        \\(assert_trap (invoke "store" (i32.const 65532) (i32.const 16)) "out of bounds memory access")
        \\(assert_return (invoke "peek" (i32.const 16)) (i32.const 7))
        \\(assert_trap (invoke "v128.store" (i32.const 65532) (i32.const 32)) "out of bounds memory access")
        \\(assert_return (invoke "peek" (i32.const 44)) (i32.const 4))
        \\(assert_trap (invoke "v128.store32_lane" (i32.const 65532) (i32.const 48)) "out of bounds memory access")
        \\(assert_return (invoke "peek" (i32.const 48)) (i32.const 2))
        \\(assert_trap (invoke "global.set" (i32.const 65532) (i32.const 0)) "out of bounds memory access")
        \\(assert_return (invoke "g") (i32.const 9))
        \\(assert_trap (invoke "table.set" (i32.const 65532) (i32.const 0)) "out of bounds memory access")
        \\(assert_return (invoke "is_null") (i32.const 0))
        \\(assert_trap (invoke "table.grow" (i32.const 65532) (i32.const 0)) "out of bounds memory access")
        \\(assert_return (invoke "size") (i32.const 5))
        \\(assert_trap (invoke "data.drop" (i32.const 65532) (i32.const 0)) "out of bounds memory access")
        \\(assert_trap (invoke "memory.init") "out of bounds memory access")
        \\(assert_trap (invoke "elem.drop" (i32.const 65532) (i32.const 0)) "out of bounds memory access")
        \\(assert_trap (invoke "table.init") "out of bounds table access")
        \\(assert_trap (invoke "memory.fill" (i32.const 65532) (i32.const 64)) "out of bounds memory access")
        \\(assert_return (invoke "peek" (i32.const 64)) (i32.const 0x05050505))
    );
}

test "AOT trap order: bulk operations check the whole range before they write" {
    const module =
        \\(module (memory 1 1)
        \\  (func (export "fill") (param $p i32) (param $n i32) (memory.fill (local.get $p) (i32.const 0xA5) (local.get $n)))
        \\  (func (export "copy") (param $p i32) (param $q i32) (param $n i32) (memory.copy (local.get $p) (local.get $q) (local.get $n)))
        \\  (func (export "peek") (param $p i32) (result i32) (i32.load8_u (local.get $p)))
        \\
    ;
    comptime var functions: []const u8 = "";
    comptime var calls: []const u8 =
        \\(assert_return (invoke "fill" (i32.const 65536) (i32.const 0)))
        \\(assert_return (invoke "copy" (i32.const 65536) (i32.const 65536) (i32.const 0)))
        \\(assert_trap (invoke "fill" (i32.const 65537) (i32.const 0)) "out of bounds memory access")
        \\(assert_trap (invoke "copy" (i32.const 65537) (i32.const 0) (i32.const 0)) "out of bounds memory access")
        \\(assert_trap (invoke "copy" (i32.const 0) (i32.const 65537) (i32.const 0)) "out of bounds memory access")
        \\(assert_trap (invoke "fill" (i32.const 16) (i32.const -1)) "out of bounds memory access")
        \\(assert_trap (invoke "copy" (i32.const -16) (i32.const 0) (i32.const 32)) "out of bounds memory access")
        \\
    ;
    inline for (.{ 1, 7, 16, 64, 65, 128, 129, 256, 300, 2048 }) |n| {
        functions = functions ++ std.fmt.comptimePrint(
            \\  (func (export "fill{[n]d}") (param $p i32) (memory.fill (local.get $p) (i32.const 0xA5) (i32.const {[n]d})))
            \\  (func (export "copy{[n]d}") (param $p i32) (param $q i32) (memory.copy (local.get $p) (local.get $q) (i32.const {[n]d})))
            \\
        , .{ .n = n });
        // One byte too far, then exactly up to the end. The last byte is 0 before every fill.
        calls = calls ++ std.fmt.comptimePrint(
            \\(assert_trap (invoke "fill" (i32.const {[over]d}) (i32.const {[n]d})) "out of bounds memory access")
            \\(assert_trap (invoke "fill{[n]d}" (i32.const {[over]d})) "out of bounds memory access")
            \\(assert_return (invoke "peek" (i32.const {[inside]d})) (i32.const 0))
            \\(assert_return (invoke "fill" (i32.const {[last]d}) (i32.const {[n]d})))
            \\(assert_return (invoke "peek" (i32.const 65535)) (i32.const 0xA5))
            \\(assert_trap (invoke "copy" (i32.const 8) (i32.const {[over]d}) (i32.const {[n]d})) "out of bounds memory access")
            \\(assert_trap (invoke "copy{[n]d}" (i32.const 8) (i32.const {[over]d})) "out of bounds memory access")
            \\(assert_return (invoke "peek" (i32.const 8)) (i32.const 0))
            \\(assert_return (invoke "copy{[n]d}" (i32.const {[last]d}) (i32.const 4096)))
            \\(assert_return (invoke "peek" (i32.const 65535)) (i32.const 0))
            \\(assert_return (invoke "fill{[n]d}" (i32.const {[last]d})))
            \\(assert_return (invoke "peek" (i32.const {[last]d})) (i32.const 0xA5))
            \\(assert_trap (invoke "copy" (i32.const {[over]d}) (i32.const 4096) (i32.const {[n]d})) "out of bounds memory access")
            \\(assert_trap (invoke "copy{[n]d}" (i32.const {[over]d}) (i32.const 4096)) "out of bounds memory access")
            \\(assert_return (invoke "peek" (i32.const 65535)) (i32.const 0xA5))
            \\(assert_return (invoke "copy" (i32.const {[last]d}) (i32.const 4096) (i32.const {[n]d})))
            \\(assert_return (invoke "peek" (i32.const {[last]d})) (i32.const 0))
            \\
        , .{ .n = n, .last = 65536 - n, .over = 65537 - n, .inside = @min(65537 - n, 65535) });
    }
    try expectScriptPasses("bulk", module ++ functions ++ ")\n" ++ calls);
}

test "AOT trap order: loop bounds checks" {
    try expectScriptPasses("loop-bounds",
        \\;; A loop that runs zero times never reaches its access.
        \\(module (memory 1 1)
        \\  (func (export "zero") (param $p i32) (param $n i32) (result i32)
        \\    (local $s i32)
        \\    (block $x (loop $l
        \\      (br_if $x (i32.eqz (local.get $n)))
        \\      (local.set $s (i32.add (local.get $s) (i32.load (local.get $p))))
        \\      (local.set $n (i32.sub (local.get $n) (i32.const 1)))
        \\      (br $l)))
        \\    (local.get $s)))
        \\(assert_return (invoke "zero" (i32.const 70000) (i32.const 0)) (i32.const 0))
        \\(assert_trap (invoke "zero" (i32.const 70000) (i32.const 1)) "out of bounds memory access")
        \\;; A store before the access.
        \\(module (memory 1 1) (global $g (mut i32) (i32.const 0))
        \\  (func (export "eff") (param $p i32) (param $q i32) (param $n i32) (result i32)
        \\    (local $s i32)
        \\    (loop $l
        \\      (i32.store (local.get $q) (local.get $n))
        \\      (local.set $s (i32.add (local.get $s) (i32.load (local.get $p))))
        \\      (br_if $l (local.tee $n (i32.sub (local.get $n) (i32.const 1)))))
        \\    (local.get $s))
        \\  (func (export "peek") (param i32) (result i32) (i32.load (local.get 0))))
        \\(assert_trap (invoke "eff" (i32.const 70000) (i32.const 16) (i32.const 3)) "out of bounds memory access")
        \\(assert_return (invoke "peek" (i32.const 16)) (i32.const 3))
        \\;; A conditional store before the access.
        \\(module (memory 1 1)
        \\  (func (export "eff") (param $p i32) (param $q i32) (param $n i32) (result i32)
        \\    (local $s i32)
        \\    (loop $l
        \\      (if (i32.and (local.get $n) (i32.const 1)) (then
        \\        (i32.store (local.get $q) (local.get $n))
        \\        (i32.store offset=4 (local.get $q) (local.get $n))
        \\        (i32.store offset=8 (local.get $q) (local.get $n))
        \\        (i32.store offset=12 (local.get $q) (local.get $n))))
        \\      (local.set $s (i32.add (local.get $s) (i32.load (local.get $p))))
        \\      (local.set $s (i32.mul (local.get $s) (i32.load offset=4 (local.get $p))))
        \\      (local.set $s (i32.xor (local.get $s) (i32.load offset=8 (local.get $p))))
        \\      (br_if $l (local.tee $n (i32.sub (local.get $n) (i32.const 1)))))
        \\    (local.get $s))
        \\  (func (export "peek") (param i32) (result i32) (i32.load (local.get 0))))
        \\(assert_trap (invoke "eff" (i32.const 70000) (i32.const 16) (i32.const 3)) "out of bounds memory access")
        \\(assert_return (invoke "peek" (i32.const 16)) (i32.const 3))
        \\(assert_return (invoke "peek" (i32.const 28)) (i32.const 3))
        \\;; An exit before the access.
        \\(module (memory 1 1) (global $g (mut i32) (i32.const 0))
        \\  (func (export "exit") (param $p i32) (param $q i32) (param $n i32) (result i32)
        \\    (local $s i32)
        \\    (block $x (loop $l
        \\      (local.set $s (i32.add (local.get $s) (i32.load (local.get $q))))
        \\      (br_if $x (i32.eq (local.get $s) (i32.const 0)))
        \\      (local.set $s (i32.add (local.get $s) (i32.load offset=4 (local.get $p))))
        \\      (i32.store (local.get $q) (i32.const 0))
        \\      (br_if $l (local.tee $n (i32.sub (local.get $n) (i32.const 1))))))
        \\    (local.get $s)))
        \\(assert_return (invoke "exit" (i32.const 70000) (i32.const 16) (i32.const 3)) (i32.const 0))
        \\;; A larger access after an effect needs its own check.
        \\(module (memory 1 2)
        \\  (func (export "esc") (param $p i32) (param $n i32) (result i32)
        \\    (local $s i32)
        \\    (loop $l
        \\      (local.set $s (i32.load (local.get $p)))
        \\      (drop (memory.grow (i32.const 0)))
        \\      (local.set $s (i32.add (local.get $s) (i32.load (local.get $p))))
        \\      (local.set $s (i32.add (local.get $s) (i32.load offset=65536 (local.get $p))))
        \\      (br_if $l (local.tee $n (i32.sub (local.get $n) (i32.const 1)))))
        \\    (local.get $s)))
        \\(assert_trap (invoke "esc" (i32.const 16) (i32.const 1)) "out of bounds memory access")
        \\;; A store between two accesses with the same base.
        \\(module (memory 1 1)
        \\  (func (export "eff") (param $p i32) (param $q i32) (param $n i32) (result i32)
        \\    (local $s i32)
        \\    (loop $l
        \\      (local.set $s (i32.load (local.get $p)))
        \\      (i32.store (local.get $q) (local.get $n))
        \\      (local.set $s (i32.add (local.get $s) (i32.load offset=4 (local.get $p))))
        \\      (br_if $l (local.tee $n (i32.sub (local.get $n) (i32.const 1)))))
        \\    (local.get $s))
        \\  (func (export "peek") (param i32) (result i32) (i32.load (local.get 0))))
        \\(assert_trap (invoke "eff" (i32.const 65532) (i32.const 16) (i32.const 3)) "out of bounds memory access")
        \\(assert_return (invoke "peek" (i32.const 16)) (i32.const 3))
    );
}

test "AOT trap order: shared memory and atomics" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    // The WABT text parser cannot spell shared memories, so this is the binary of:
    //   (module
    //     (memory 1 1 shared)
    //     (func (export "scalar") (param $p i32) (param $q i32)
    //       (i32.store8 (local.get $p) (i32.const 7))
    //       (i32.store (local.get $p) (i32.const 1)))
    //     (func (export "atomic.store") (param $p i32) (param $q i32)
    //       (drop (i32.load (local.get $p)))
    //       (i32.atomic.store (local.get $q) (i32.const 7))
    //       (drop (i32.load offset=4 (local.get $p))))
    //     (func (export "atomic.rmw") (param $p i32) (param $q i32)
    //       (drop (i32.load (local.get $p)))
    //       (drop (i32.atomic.rmw.add (local.get $q) (i32.const 7)))
    //       (drop (i32.load offset=4 (local.get $p))))
    //     (func (export "atomic.cmpxchg") (param $p i32) (param $q i32)
    //       (drop (i32.load (local.get $p)))
    //       (drop (i32.atomic.rmw.cmpxchg (local.get $q) (i32.const 0) (i32.const 7)))
    //       (drop (i32.load offset=4 (local.get $p))))
    //     (func (export "peek") (param $p i32) (result i32)
    //       (i32.load8_u (local.get $p))))
    const hex =
        "0061736d01000000010b0260027f7f0060017f017f0306050000000001050401" ++
        "030101073e05067363616c617200000c61746f6d69632e73746f726500010a61" ++
        "746f6d69632e726d7700020e61746f6d69632e636d7078636867000304706565" ++
        "6b00040a63051000200041073a0000200041013602000b160020002802001a20" ++
        "014107fe17020020002802041a0b170020002802001a20014107fe1e02001a20" ++
        "002802041a0b190020002802001a200141004107fe4802001a20002802041a0b" ++
        "070020002d00000b";
    var wasm: [hex.len / 2]u8 = undefined;
    _ = try std.fmt.hexToBytes(&wasm, hex);
    const h = try aot_harness.Harness.init(std.testing.allocator, &wasm);
    defer h.deinit();

    const peek = h.findFuncExport("peek").?;
    const last_word = 65532;
    inline for (.{ "scalar", "atomic.store", "atomic.rmw", "atomic.cmpxchg" }, 1..) |name, i| {
        // `scalar` stores a byte at `$p` before its larger store traps; the
        // others write `$q` between two loads from `$p`.
        const target: i32 = if (i == 1) 65535 else 16 * i;
        const p: i32 = if (i == 1) target else last_word;
        var results: [1]aot_runtime.ScalarResult = undefined;
        try std.testing.expectError(error.WasmTrap, h.callScalar(h.findFuncExport(name).?, &.{ .{ .i32 = p }, .{ .i32 = target } }, &results));
        const after = try h.callScalar(peek, &.{.{ .i32 = target }}, &results);
        try std.testing.expectEqual(@as(i32, 7), after[0].i32);
    }
}

test "AOT trap order: hoisted loop loads" {
    try expectScriptPasses("loop-loads",
        \\;; global.set before an invariant load.
        \\(module (memory 1 1) (global $g (mut i32) (i32.const 0))
        \\  (func (export "eff") (param $p i32) (param $n i32) (result i32)
        \\    (local $s i32)
        \\    (loop $l
        \\      (global.set $g (local.get $n))
        \\      (local.set $s (i32.add (local.get $s) (i32.load (local.get $p))))
        \\      (br_if $l (local.tee $n (i32.sub (local.get $n) (i32.const 1)))))
        \\    (local.get $s))
        \\  (func (export "g") (result i32) (global.get $g)))
        \\(assert_trap (invoke "eff" (i32.const 70000) (i32.const 3)) "out of bounds memory access")
        \\(assert_return (invoke "g") (i32.const 3))
        \\;; table.set before an invariant load.
        \\(module (memory 1 1) (table $t 4 funcref) (func $f) (elem declare func $f)
        \\  (func (export "eff") (param $p i32) (param $n i32) (result i32)
        \\    (local $s i32)
        \\    (loop $l
        \\      (table.set $t (local.get $n) (ref.func $f))
        \\      (local.set $s (i32.add (local.get $s) (i32.load (local.get $p))))
        \\      (br_if $l (local.tee $n (i32.sub (local.get $n) (i32.const 1)))))
        \\    (local.get $s))
        \\  (func (export "isnull") (param i32) (result i32) (ref.is_null (table.get $t (local.get 0)))))
        \\(assert_trap (invoke "eff" (i32.const 70000) (i32.const 3)) "out of bounds memory access")
        \\(assert_return (invoke "isnull" (i32.const 3)) (i32.const 0))
        \\(assert_return (invoke "isnull" (i32.const 2)) (i32.const 1))
        \\;; table.grow before an invariant load.
        \\(module (memory 1 1) (table $t 1 100 funcref)
        \\  (func (export "eff") (param $p i32) (param $n i32) (result i32)
        \\    (local $s i32)
        \\    (loop $l
        \\      (drop (table.grow $t (ref.null func) (i32.const 1)))
        \\      (local.set $s (i32.add (local.get $s) (i32.load (local.get $p))))
        \\      (br_if $l (local.tee $n (i32.sub (local.get $n) (i32.const 1)))))
        \\    (local.get $s))
        \\  (func (export "size") (result i32) (table.size $t)))
        \\(assert_trap (invoke "eff" (i32.const 70000) (i32.const 3)) "out of bounds memory access")
        \\(assert_return (invoke "size") (i32.const 2))
        \\;; A division trap before an invariant load.
        \\(module (memory 1 1)
        \\  (func (export "div") (param $p i32) (param $n i32) (param $d i32) (result i32)
        \\    (local $s i32)
        \\    (loop $l
        \\      (local.set $s (i32.div_u (local.get $n) (local.get $d)))
        \\      (local.set $s (i32.add (local.get $s) (i32.load (local.get $p))))
        \\      (br_if $l (local.tee $n (i32.sub (local.get $n) (i32.const 1)))))
        \\    (local.get $s)))
        \\(assert_trap (invoke "div" (i32.const 70000) (i32.const 3) (i32.const 0)) "integer divide by zero")
        \\;; data.drop before an invariant load.
        \\(module (memory 1 1) (data $d "abcd")
        \\  (func (export "eff") (param $p i32) (param $n i32) (result i32)
        \\    (local $s i32)
        \\    (loop $l
        \\      (data.drop $d)
        \\      (local.set $s (i32.add (local.get $s) (i32.load (local.get $p))))
        \\      (br_if $l (local.tee $n (i32.sub (local.get $n) (i32.const 1)))))
        \\    (local.get $s))
        \\  (func (export "init") (memory.init $d (i32.const 0) (i32.const 0) (i32.const 4))))
        \\(assert_trap (invoke "eff" (i32.const 70000) (i32.const 3)) "out of bounds memory access")
        \\(assert_trap (invoke "init") "out of bounds memory access")
    );
}

test "AOT trap order: values hoisted out of nested loops" {
    try expectScriptPasses("nested-loops",
        \\;; An inner loop entered from both arms of an if shares a constant with the
        \\;; rest of the outer loop.
        \\(module (memory 1 1)
        \\  (func (export "nest") (param $p i32) (param $n i32) (param $m i32) (result i32)
        \\    (local $i i32) (local $s i32)
        \\    (loop $outer
        \\      (if (i32.and (local.get $n) (i32.const 1))
        \\        (then (local.set $i (i32.const 0)) (i32.store offset=100 (local.get $p) (i32.const 1)))
        \\        (else (local.set $i (i32.const 1)) (i32.store offset=104 (local.get $p) (i32.const 1)) (i32.store offset=108 (local.get $p) (i32.const 1))))
        \\      (loop $inner
        \\        (local.set $s (i32.add (local.get $s) (i32.xor (local.get $i) (i32.const 24))))
        \\        (i32.store offset=200 (local.get $p) (local.get $s))
        \\        (br_if $inner (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 1))) (local.get $m))))
        \\      (i32.store (i32.mul (local.get $p) (i32.const 24)) (local.get $s))
        \\      (br_if $outer (local.tee $n (i32.sub (local.get $n) (i32.const 1)))))
        \\    (local.get $s))
        \\  (func (export "peek") (param i32) (result i32) (i32.load (local.get 0))))
        \\(assert_return (invoke "nest" (i32.const 16) (i32.const 3) (i32.const 2)) (i32.const 123))
        \\(assert_return (invoke "peek" (i32.const 384)) (i32.const 123))
    );
}

test "AOT trap order: dead stores" {
    try expectScriptPasses("dead-stores",
        \\;; A trap between the two stores exposes the first.
        \\(module (memory 1 1)
        \\  (func (export "div") (param $p i32) (param $d i32) (result i32)
        \\    (local $s i32)
        \\    (i32.store (local.get $p) (i32.const 1))
        \\    (local.set $s (i32.div_u (i32.const 7) (local.get $d)))
        \\    (i32.store (local.get $p) (i32.const 2))
        \\    (local.get $s))
        \\  (func (export "other") (param $p i32) (param $q i32)
        \\    (i32.store (local.get $p) (i32.const 5))
        \\    (i32.store (local.get $q) (i32.const 6))
        \\    (i32.store (local.get $p) (i32.const 7)))
        \\  (func (export "samebase") (param $p i32)
        \\    (i32.store (local.get $p) (i32.const 5))
        \\    (i32.store offset=4 (local.get $p) (i32.const 6))
        \\    (i32.store (local.get $p) (i32.const 7)))
        \\  (func (export "tget") (param $p i32) (param $q i32) (result i32)
        \\    (local $s i32)
        \\    (i32.store (local.get $p) (i32.const 11))
        \\    (local.set $s (i32.trunc_f32_s (f32.reinterpret_i32 (local.get $q))))
        \\    (i32.store (local.get $p) (i32.const 12)) (local.get $s))
        \\  (func (export "peek") (param i32) (result i32) (i32.load (local.get 0))))
        \\(assert_trap (invoke "div" (i32.const 16) (i32.const 0)) "integer divide by zero")
        \\(assert_return (invoke "peek" (i32.const 16)) (i32.const 1))
        \\(assert_trap (invoke "other" (i32.const 32) (i32.const 70000)) "out of bounds memory access")
        \\(assert_return (invoke "peek" (i32.const 32)) (i32.const 5))
        \\(assert_trap (invoke "samebase" (i32.const 65532)) "out of bounds memory access")
        \\(assert_return (invoke "peek" (i32.const 65532)) (i32.const 5))
        \\(assert_trap (invoke "tget" (i32.const 48) (i32.const 0x7fc00000)) "invalid conversion to integer")
        \\(assert_return (invoke "peek" (i32.const 48)) (i32.const 11))
        \\;; A SIMD load between the two stores reads the first.
        \\(module (memory 1 1)
        \\  (func (export "v") (param $p i32) (param $q i32) (result i32)
        \\    (local $v v128)
        \\    (i32.store (local.get $p) (i32.const 1))
        \\    (local.set $v (v128.load (local.get $q)))
        \\    (i32.store (local.get $p) (i32.const 2))
        \\    (i32x4.extract_lane 0 (local.get $v)))
        \\  (func (export "splat") (param $p i32) (param $q i32) (result i32)
        \\    (local $v v128)
        \\    (i32.store (local.get $p) (i32.const 1))
        \\    (local.set $v (v128.load32_splat (local.get $q)))
        \\    (i32.store (local.get $p) (i32.const 2))
        \\    (i32x4.extract_lane 0 (local.get $v))))
        \\(assert_return (invoke "v" (i32.const 16) (i32.const 16)) (i32.const 1))
        \\(assert_return (invoke "splat" (i32.const 16) (i32.const 16)) (i32.const 1))
        \\;; The first store traps, so the effect in between must not happen.
        \\(module (memory 1 1) (global $g (mut i32) (i32.const 0))
        \\  (func (export "s") (param $p i32) (param $q i32)
        \\    (i32.store (local.get $p) (i32.const 1))
        \\    (global.set $g (i32.const 9))
        \\    (i32.store (local.get $p) (i32.const 2)))
        \\  (func (export "s2") (param $p i32) (param $q i32)
        \\    (i32.store (local.get $p) (i32.const 1))
        \\    (i32.store (local.get $q) (i32.const 8))
        \\    (i32.store (local.get $p) (i32.const 2)))
        \\  (func (export "g") (result i32) (global.get $g))
        \\  (func (export "peek") (param i32) (result i32) (i32.load (local.get 0))))
        \\(assert_trap (invoke "s" (i32.const 70000) (i32.const 0)) "out of bounds memory access")
        \\(assert_return (invoke "g") (i32.const 0))
        \\(assert_trap (invoke "s2" (i32.const 70000) (i32.const 16)) "out of bounds memory access")
        \\(assert_return (invoke "peek" (i32.const 16)) (i32.const 0))
    );
}

test "AOT trap order: unrolled loops run every iteration" {
    try expectScriptPasses("unroll",
        \\;; The exit test reads $old, the value from before the update.
        \\(module (memory 1)
        \\  (func (export "run") (param $base i32) (result i32)
        \\    (local $i i32) (local $old i32)
        \\    (loop $l
        \\      (i32.store8 (i32.add (local.get $base) (local.get $i)) (i32.const 1))
        \\      (i32.store8 offset=16 (i32.add (local.get $base) (local.get $i)) (i32.const 2))
        \\      (local.set $old (local.get $i))
        \\      (local.set $i (i32.add (local.get $i) (i32.const 1)))
        \\      (br_if $l (i32.lt_s (local.get $old) (i32.const 4))))
        \\    (local.get $i))
        \\  (func (export "peek") (param i32) (result i32) (i32.load8_u (local.get 0))))
        \\(assert_return (invoke "run" (i32.const 100)) (i32.const 5))
        \\(assert_return (invoke "peek" (i32.const 104)) (i32.const 1))
        \\(assert_return (invoke "peek" (i32.const 105)) (i32.const 0))
        \\(assert_return (invoke "peek" (i32.const 120)) (i32.const 2))
        \\(assert_return (invoke "peek" (i32.const 121)) (i32.const 0))
        \\(module (memory 1 1)
        \\  ;; Two updates, exit test on the value between them.
        \\  (func (export "two") (param $b i32) (result i32)
        \\    (local $i i32) (local $m i32)
        \\    (loop $l
        \\      (i32.store8 (i32.add (local.get $b) (local.get $i)) (i32.const 1))
        \\      (local.set $m (local.tee $i (i32.add (local.get $i) (i32.const 1))))
        \\      (local.set $i (i32.add (local.get $i) (i32.const 1)))
        \\      (br_if $l (i32.lt_s (local.get $m) (i32.const 6))))
        \\    (local.get $i))
        \\  ;; Loops that repeat while the comparison is false.
        \\  (func (export "inv") (param $b i32) (result i32)
        \\    (local $i i32)
        \\    (block $x (loop $l
        \\      (i32.store8 (i32.add (local.get $b) (local.get $i)) (i32.const 1))
        \\      (local.set $i (i32.add (local.get $i) (i32.const 1)))
        \\      (br_if $x (i32.lt_s (local.get $i) (i32.const 4)))
        \\      (br $l)))
        \\    (local.get $i))
        \\  (func (export "inv2") (param $b i32) (result i32)
        \\    (local $i i32)
        \\    (loop $l
        \\      (i32.store8 (i32.add (local.get $b) (local.get $i)) (i32.const 1))
        \\      (local.set $i (i32.add (local.get $i) (i32.const 1)))
        \\      (br_if $l (i32.eqz (i32.lt_s (local.get $i) (i32.const 4)))))
        \\    (local.get $i))
        \\  ;; Exit test computed before the update; old and new values live out.
        \\  (func (export "pre") (param $b i32) (result i32)
        \\    (local $i i32) (local $c i32) (local $o i32)
        \\    (loop $l
        \\      (i32.store8 (i32.add (local.get $b) (local.get $i)) (i32.const 1))
        \\      (local.set $o (local.get $i))
        \\      (local.set $c (i32.lt_s (local.get $i) (i32.const 4)))
        \\      (local.set $i (i32.add (local.get $i) (i32.const 1)))
        \\      (br_if $l (local.get $c)))
        \\    (i32.add (i32.mul (local.get $o) (i32.const 100)) (local.get $i)))
        \\  ;; The body reads the counter after the update.
        \\  (func (export "post") (param $b i32) (result i32)
        \\    (local $i i32)
        \\    (loop $l
        \\      (local.set $i (i32.add (local.get $i) (i32.const 1)))
        \\      (i32.store8 (i32.add (local.get $b) (local.get $i)) (local.get $i))
        \\      (br_if $l (i32.lt_s (local.get $i) (i32.const 4))))
        \\    (local.get $i))
        \\  (func (export "peek") (param i32) (result i32) (i32.load8_u (local.get 0))))
        \\(assert_return (invoke "two" (i32.const 100)) (i32.const 8))
        \\(assert_return (invoke "peek" (i32.const 106)) (i32.const 1))
        \\(assert_return (invoke "peek" (i32.const 101)) (i32.const 0))
        \\(assert_return (invoke "inv" (i32.const 200)) (i32.const 1))
        \\(assert_return (invoke "peek" (i32.const 201)) (i32.const 0))
        \\(assert_return (invoke "inv2" (i32.const 300)) (i32.const 1))
        \\(assert_return (invoke "peek" (i32.const 301)) (i32.const 0))
        \\(assert_return (invoke "pre" (i32.const 400)) (i32.const 405))
        \\(assert_return (invoke "peek" (i32.const 404)) (i32.const 1))
        \\(assert_return (invoke "peek" (i32.const 405)) (i32.const 0))
        \\(assert_return (invoke "post" (i32.const 500)) (i32.const 4))
        \\(assert_return (invoke "peek" (i32.const 500)) (i32.const 0))
        \\(assert_return (invoke "peek" (i32.const 504)) (i32.const 4))
        \\(module (memory 1 1)
        \\  (func (export "pol") (param $b i32) (result i32)
        \\    (local $i i32) (local $c i32)
        \\    (loop $l
        \\      (i32.store8 (i32.add (local.get $b) (local.get $i)) (i32.const 1))
        \\      (local.set $i (i32.add (local.get $i) (i32.const 1)))
        \\      (local.set $c (i32.lt_s (local.get $i) (i32.const 4)))
        \\      (br_if $l (i32.eqz (local.get $c))))
        \\    (i32.add (local.get $i) (i32.mul (i32.const 100) (local.get $c))))
        \\  (func (export "peek") (param i32) (result i32) (i32.load8_u (local.get 0))))
        \\(assert_return (invoke "pol" (i32.const 100)) (i32.const 101))
        \\(assert_return (invoke "peek" (i32.const 101)) (i32.const 0))
    );
}

test "AOT trap order: induction pointers" {
    try expectScriptPasses("induction",
        \\;; Address from the pre-update counter, access after the update.
        \\(module (memory 1 1)
        \\  (func (export "fill") (param $base i32)
        \\    (local $i i32) (local $old i32)
        \\    (loop $l
        \\      (local.set $old (local.get $i))
        \\      (local.set $i (i32.add (local.get $i) (i32.const 1)))
        \\      (i32.store8 (i32.add (local.get $base) (local.get $old)) (i32.const 1))
        \\      (br_if $l (i32.lt_s (local.get $i) (i32.const 100)))))
        \\  (func (export "peek") (param i32) (result i32) (i32.load8_u (local.get 0))))
        \\(assert_return (invoke "fill" (i32.const 1000)))
        \\(assert_return (invoke "peek" (i32.const 1000)) (i32.const 1))
        \\(assert_return (invoke "peek" (i32.const 1099)) (i32.const 1))
        \\(assert_return (invoke "peek" (i32.const 1100)) (i32.const 0))
        \\;; Counter reset inside the loop.
        \\(module (memory 1 1)
        \\  (func (export "ring") (param $base i32) (param $n i32)
        \\    (local $i i32)
        \\    (loop $l
        \\      (i32.store8 (i32.add (local.get $base) (local.get $i)) (i32.const 1))
        \\      (local.set $i (i32.add (local.get $i) (i32.const 1)))
        \\      (if (i32.eq (local.get $i) (i32.const 4)) (then (local.set $i (i32.const 0))))
        \\      (br_if $l (local.tee $n (i32.sub (local.get $n) (i32.const 1))))))
        \\  (func (export "peek") (param i32) (result i32) (i32.load8_u (local.get 0))))
        \\(assert_return (invoke "ring" (i32.const 1000) (i32.const 50)))
        \\(assert_return (invoke "peek" (i32.const 1003)) (i32.const 1))
        \\(assert_return (invoke "peek" (i32.const 1004)) (i32.const 0))
        \\;; Two alternative updates.
        \\(module (memory 1 1)
        \\  (func (export "two") (param $base i32) (param $n i32) (param $c i32)
        \\    (local $i i32)
        \\    (loop $l
        \\      (i32.store8 (i32.add (local.get $base) (local.get $i)) (i32.const 1))
        \\      (if (local.get $c)
        \\        (then (local.set $i (i32.add (local.get $i) (i32.const 1))))
        \\        (else (local.set $i (i32.add (local.get $i) (i32.const 2)))))
        \\      (br_if $l (local.tee $n (i32.sub (local.get $n) (i32.const 1))))))
        \\  (func (export "peek") (param i32) (result i32) (i32.load8_u (local.get 0))))
        \\(assert_return (invoke "two" (i32.const 1000) (i32.const 10) (i32.const 0)))
        \\(assert_return (invoke "peek" (i32.const 1018)) (i32.const 1))
        \\(assert_return (invoke "peek" (i32.const 1017)) (i32.const 0))
        \\(assert_return (invoke "two" (i32.const 2000) (i32.const 10) (i32.const 1)))
        \\(assert_return (invoke "peek" (i32.const 2009)) (i32.const 1))
        \\(assert_return (invoke "peek" (i32.const 2010)) (i32.const 0))
        \\(module (memory 1 1)
        \\  (func (export "two") (param $base i32) (param $c i32)
        \\    (local $i i32)
        \\    (loop $l
        \\      (i32.store8 (i32.add (local.get $base) (local.get $i)) (i32.const 1))
        \\      (if (local.get $c)
        \\        (then (local.set $i (i32.add (local.get $i) (i32.const 1))))
        \\        (else (local.set $i (i32.add (local.get $i) (i32.const 2)))))
        \\      (br_if $l (i32.lt_s (local.get $i) (i32.const 40)))))
        \\  (func (export "ring") (param $base i32) (param $n i32)
        \\    (local $i i32)
        \\    (loop $l
        \\      (i32.store8 (i32.add (local.get $base) (local.get $i)) (i32.const 1))
        \\      (local.set $i (i32.add (local.get $i) (i32.const 1)))
        \\      (if (i32.eq (local.get $i) (i32.const 4)) (then (local.set $i (i32.const 0)) (local.set $n (i32.sub (local.get $n) (i32.const 1)))))
        \\      (br_if $l (local.get $n))))
        \\  (func (export "peek") (param i32) (result i32) (i32.load8_u (local.get 0))))
        \\(assert_return (invoke "two" (i32.const 1000) (i32.const 0)))
        \\(assert_return (invoke "peek" (i32.const 1038)) (i32.const 1))
        \\(assert_return (invoke "peek" (i32.const 1037)) (i32.const 0))
        \\(assert_return (invoke "two" (i32.const 2000) (i32.const 1)))
        \\(assert_return (invoke "peek" (i32.const 2039)) (i32.const 1))
        \\(assert_return (invoke "peek" (i32.const 2040)) (i32.const 0))
        \\(assert_return (invoke "ring" (i32.const 3000) (i32.const 50)))
        \\(assert_return (invoke "peek" (i32.const 3003)) (i32.const 1))
        \\(assert_return (invoke "peek" (i32.const 3004)) (i32.const 0))
    );
}
