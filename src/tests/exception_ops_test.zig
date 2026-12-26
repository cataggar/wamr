//! Functions with `try_table`, `throw` or `throw_ref` in compiled code.
//!
//! The backends do not implement catching, so every throw must end the call
//! with an uncaught-exception trap: execution never continues past it, and what
//! happened before it stays visible. The optimizer leaves these functions
//! alone, so all compiler configurations must agree with `-O0`.
//!
//! Part of the `trap_order_test.zig` binary.

const std = @import("std");
const builtin = @import("builtin");
const wamr = @import("wamr");
const wabt = @import("wabt");
const aot_harness = @import("aot_harness.zig");
const wast_runner = @import("wast_runner.zig");
const spec_json_runner = @import("spec_json_runner.zig");
const trap_order = @import("trap_order_test.zig");

const aot_runtime = wamr.aot_runtime;
const ir = wamr.ir;
const Value = wamr.types.Value;
const allocator = std.testing.allocator;

const Config = enum {
    unoptimized,
    optimized,
    baseline,
    tiered,
    /// `tiered`, moving to optimized code at the second loop header.
    osr,

    const all: []const Config = if (builtin.cpu.arch == .x86_64)
        &.{ .unoptimized, .optimized, .baseline, .tiered, .osr }
    else
        &.{ .unoptimized, .optimized };

    fn select(self: Config) void {
        aot_harness.g_optimize = self != .unoptimized;
        aot_harness.g_jit_tier = switch (self) {
            .unoptimized, .optimized => .ssa,
            .baseline => .baseline,
            .tiered, .osr => .tiered,
        };
        aot_harness.g_osr = if (self == .osr) .force else .off;
        aot_harness.g_osr_threshold = 2;
    }

    fn reset() void {
        Config.optimized.select();
    }
};

/// Caller owns the result. The text parser leaks the parameter types of tags,
/// so it gets an arena.
fn compileText(wat: []const u8) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    var module = try wabt.text.Parser.parseModule(arena.allocator(), wat);
    return allocator.dupe(u8, try wabt.binary.writer.writeModule(arena.allocator(), &module));
}

fn expectScriptPasses(script: []const u8, mode: spec_json_runner.Mode) !void {
    var arena = std.heap.ArenaAllocator.init(allocator); // as in `compileText`
    defer arena.deinit();
    const result = wast_runner.runMode(arena.allocator(), script, "exceptions", std.testing.io, mode);
    errdefer std.debug.print("{s}: {any}\n", .{ @tagName(mode), result });
    try std.testing.expectEqual(@as(u32, 0), result.failed + result.skipped);
    try std.testing.expect(result.passed > 0);
}

test "exception ops: uncaught throws end the call" {
    const script =
        \\(module
        \\  (memory 1)
        \\  (global $g (mut i32) (i32.const 0))
        \\  (tag $e)
        \\  (tag $i32 (param i32))
        \\  (tag $mixed (param i32 i64 f32 f64))
        \\  (func (export "g") (result i32) (global.get $g))
        \\  (func (export "loaded") (if (i32.eqz (i32.load (i32.const 0))) (then (throw $i32 (i32.const 7)))))
        \\  (func (export "effects") (param i32) (result i32)
        \\    (global.set $g (i32.const 1))
        \\    (if (local.get 0) (then (global.set $g (i32.const 2)) (throw $e)))
        \\    (global.set $g (i32.const 3))
        \\    (i32.const 5))
        \\  (func (export "mixed") (param i32 i64 f32 f64)
        \\    (local $x i32)
        \\    (local.set $x (i32.add (local.get 0) (i32.const 1)))
        \\    (throw $mixed (local.get $x) (local.get 1) (local.get 2) (local.get 3)))
        \\  (func (export "last block") (param i32) (result i32)
        \\    (block (br_if 0 (local.get 0)) (throw $e))
        \\    (i32.const 9))
        \\  (func (export "loop") (param $n i32) (result i32)
        \\    (local $s i32)
        \\    (loop $l
        \\      (local.set $s (i32.add (local.get $s) (local.get $n)))
        \\      (if (i32.eq (local.get $n) (i32.const 3)) (then (throw $i32 (local.get $s))))
        \\      (br_if $l (local.tee $n (i32.sub (local.get $n) (i32.const 1)))))
        \\    (local.get $s))
        \\  (func $throws (param i32) (if (local.get 0) (then (throw $i32 (local.get 0)))))
        \\  (func (export "callee") (param i32) (result i32)
        \\    (global.set $g (i32.const 10))
        \\    (call $throws (local.get 0))
        \\    (global.set $g (i32.const 11))
        \\    (i32.const 1))
        \\  (func (export "loop callee") (param $n i32) (result i32)
        \\    (local $i i32)
        \\    (loop $l
        \\      (global.set $g (local.get $i))
        \\      (call $throws (i32.eq (local.get $i) (local.get $n)))
        \\      (br_if $l (i32.lt_u (local.tee $i (i32.add (local.get $i) (i32.const 1))) (i32.const 6))))
        \\    (local.get $i))
        \\  (func (export "tail callee") (param i32) (result i32)
        \\    (block $h (try_table (catch_all $h) (return_call $tail (local.get 0))) (unreachable))
        \\    (i32.const 1))
        \\  (func $tail (param i32) (result i32) (throw $i32 (local.get 0)))
        \\  (func $rethrow (throw_ref (ref.null exn)))
        \\  (func (export "throw_ref") (param i32) (result i32)
        \\    (if (local.get 0) (then (call $rethrow)))
        \\    (i32.const 4)))
        \\(assert_exception (invoke "loaded"))
        \\(assert_exception (invoke "effects" (i32.const 1)))
        \\(assert_return (invoke "g") (i32.const 2))
        \\(assert_return (invoke "effects" (i32.const 0)) (i32.const 5))
        \\(assert_return (invoke "g") (i32.const 3))
        \\(assert_exception (invoke "mixed" (i32.const 1) (i64.const 2) (f32.const 3) (f64.const 4)))
        \\(assert_exception (invoke "last block" (i32.const 0)))
        \\(assert_return (invoke "last block" (i32.const 1)) (i32.const 9))
        \\(assert_exception (invoke "loop" (i32.const 5)))
        \\(assert_return (invoke "loop" (i32.const 2)) (i32.const 3))
        \\(assert_exception (invoke "callee" (i32.const 1)))
        \\(assert_return (invoke "g") (i32.const 10))
        \\(assert_return (invoke "callee" (i32.const 0)) (i32.const 1))
        \\(assert_return (invoke "g") (i32.const 11))
        \\(assert_exception (invoke "loop callee" (i32.const 4)))
        \\(assert_return (invoke "g") (i32.const 4))
        \\(assert_return (invoke "loop callee" (i32.const 9)) (i32.const 6))
        \\(assert_exception (invoke "tail callee" (i32.const 1)))
        \\(assert_trap (invoke "throw_ref" (i32.const 1)) "null exception reference")
        \\(assert_return (invoke "throw_ref" (i32.const 0)) (i32.const 4))
        \\;; Across modules, through an imported function and an imported tag.
        \\(module (tag $e (export "e")) (func (export "throw") (throw $e)) (func (export "six") (result i32) (i32.const 6)))
        \\(register "test")
        \\(module
        \\  (tag $e (import "test" "e"))
        \\  (func $throw (import "test" "throw"))
        \\  (func $six (import "test" "six") (result i32))
        \\  (func (export "six") (result i32) (call $six))
        \\  (func (export "imported function") (result i32) (call $throw) (i32.const 1))
        \\  (func (export "imported tag") (throw $e)))
        \\(assert_return (invoke "six") (i32.const 6))
        \\(assert_exception (invoke "imported function"))
        \\(assert_exception (invoke "imported tag"))
    ;
    try expectScriptPasses(script, .interp);
    if (comptime !aot_harness.can_exec_aot) return;
    defer Config.reset();
    for (Config.all) |config| {
        errdefer std.debug.print("{s}\n", .{@tagName(config)});
        config.select();
        const transfers = aot_harness.g_osr_transfers;
        try expectScriptPasses(script, .aot);
        try std.testing.expectEqual(config == .osr, aot_harness.g_osr_transfers > transfers);
    }
}

test "the interpreter's caller catches an exception thrown through call_ref" {
    const script =
        \\(module
        \\  (type $f (func))
        \\  (tag $e (export "e"))
        \\  (func $throws (type $f) (throw $e))
        \\  (table (export "t") 1 (ref null $f))
        \\  (elem (table 0) (i32.const 0) (ref null $f) (ref.func $throws))
        \\  (func (export "run") (result i32)
        \\    (block $caught
        \\      (try_table (catch_all $caught)
        \\        (call_ref $f (ref.func $throws))))
        \\    (i32.const 7)))
        \\(assert_return (invoke "run") (i32.const 7))
        \\(register "owner")
        \\(module
        \\  (type $f (func))
        \\  (tag $e (import "owner" "e"))
        \\  (table $t (import "owner" "t") 1 (ref null $f))
        \\  (func (export "foreign") (result i32)
        \\    (block $caught
        \\      (try_table (catch $e $caught)
        \\        (call_ref $f (table.get $t (i32.const 0)))))
        \\    (i32.const 8)))
        \\(assert_return (invoke "foreign") (i32.const 8))
    ;
    try expectScriptPasses(script, .interp);
}

test "exception ops: trap reason and payload" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    // `$product` is computed first and thrown first: its register must survive
    // the computation of the second operand.
    const wasm = try compileText(
        \\(module
        \\  (tag $t (param i32 i32 i64))
        \\  (func (export "throw") (param $a i32) (param $b i32)
        \\    (local $product i32) (local $difference i32)
        \\    (throw $t
        \\      (local.tee $product (i32.mul (local.get $a) (local.get $b)))
        \\      (i32.add (local.tee $difference (i32.sub (local.get $a) (local.get $b))) (i32.const 5))
        \\      (i64.const -2)))
        \\  (func (export "unreachable") (param i32 i32) (unreachable)))
    );
    defer allocator.free(wasm);
    defer Config.reset();
    for (Config.all) |config| {
        config.select();
        const h = try aot_harness.Harness.init(allocator, wasm);
        defer h.deinit();
        const args = [_]Value{ .{ .i32 = 6 }, .{ .i32 = 7 } };
        var results: [1]Value = undefined;
        try std.testing.expectError(error.WasmTrap, h.callValues(h.findFuncExport("throw").?, &args, &results));
        try std.testing.expectEqual(.uncaught_exception, aot_runtime.lastTrapReason(h.inst));
        const vmctx = &h.inst.vmctx;
        try std.testing.expectEqual(@as(u32, 3), vmctx.exception_param_count);
        try std.testing.expectEqual(@as(u32, 42), @as(u32, @truncate(vmctx.exception_params[0])));
        try std.testing.expectEqual(@as(u32, 4), @as(u32, @truncate(vmctx.exception_params[1])));
        try std.testing.expectEqual(@as(i64, -2), @as(i64, @bitCast(vmctx.exception_params[2])));

        try std.testing.expectError(error.WasmTrap, h.callValues(h.findFuncExport("unreachable").?, &args, &results));
        try std.testing.expectEqual(.unreachable_or_invalid_table_use, aot_runtime.lastTrapReason(h.inst));
    }
}

test "exception ops: payload values that need spilling" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    // Sixteen values are live at the throw, more than x86-64 has registers for,
    // and most of them also across the calls that compute others.
    const count = 16;
    const text = comptime text: {
        @setEvalBranchQuota(20_000);
        var types: []const u8 = "";
        var values: []const u8 = "";
        for (0..count) |i| {
            types = types ++ switch (i) {
                11 => " f64",
                12 => " i32",
                13 => " f32",
                else => " i64",
            };
            values = values ++ switch (i) {
                5, 14 => "(call $twice (local.get $a))",
                11 => "(f64.convert_i64_s (local.get $b))",
                12 => "(i32.wrap_i64 (local.get $a))",
                13 => "(f32.convert_i64_s (local.get $a))",
                else => std.fmt.comptimePrint("(i64.add (i64.mul (local.get $a) (i64.const {d})) (local.get $b))", .{i + 3}),
            } ++ "\n";
        }
        break :text "(module (tag $t (param" ++ types ++ "))\n" ++
            "(func $twice (param i64) (result i64) (i64.mul (local.get 0) (i64.const 2)))\n" ++
            "(func (export \"throw\") (param $a i64) (param $b i64) (throw $t " ++ values ++ ")))";
    };
    const wasm = try compileText(text);
    defer allocator.free(wasm);
    defer Config.reset();
    for (Config.all) |config| {
        errdefer std.debug.print("{s}\n", .{@tagName(config)});
        config.select();
        const h = try aot_harness.Harness.init(allocator, wasm);
        defer h.deinit();
        const a: i64 = 0x1_2345_6789;
        const b: i64 = -1000;
        var results: [1]Value = undefined;
        try std.testing.expectError(error.WasmTrap, h.callValues(h.findFuncExport("throw").?, &.{ .{ .i64 = a }, .{ .i64 = b } }, &results));
        try std.testing.expectEqual(.uncaught_exception, aot_runtime.lastTrapReason(h.inst));
        const vmctx = &h.inst.vmctx;
        try std.testing.expectEqual(@as(u32, count), vmctx.exception_param_count);
        for (vmctx.exception_params[0..count], 0..) |bits, i| {
            errdefer std.debug.print("value {d}\n", .{i});
            const low: u32 = @truncate(bits);
            switch (i) {
                5, 14 => try std.testing.expectEqual(2 * a, @as(i64, @bitCast(bits))),
                11 => try std.testing.expectEqual(@as(f64, @floatFromInt(b)), @as(f64, @bitCast(bits))),
                12 => try std.testing.expectEqual(@as(u32, 0x2345_6789), low),
                13 => try std.testing.expectEqual(@as(f32, @floatFromInt(a)), @as(f32, @bitCast(low))),
                else => try std.testing.expectEqual(a * @as(i64, @intCast(i + 3)) + b, @as(i64, @bitCast(bits))),
            }
        }
    }
}

test "exception ops: try_table with every clause kind" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const wasm = try compileText(
        \\(module
        \\  (tag $t (param i32))
        \\  (func $f (param i32) (result i32)
        \\    (if (local.get 0) (then (throw $t (local.get 0))))
        \\    (i32.const 1))
        \\  (func (export "catch") (param i32) (result i32)
        \\    (block $h (result i32) (try_table (result i32) (catch $t $h) (call $f (local.get 0)))))
        \\  (func (export "catch_ref") (param i32) (result i32)
        \\    (block $h (result i32 exnref)
        \\      (return (try_table (result i32) (catch_ref $t $h) (call $f (local.get 0)))))
        \\    (drop))
        \\  (func (export "catch_all") (param i32) (result i32)
        \\    (block $h (return (try_table (result i32) (catch_all $h) (call $f (local.get 0)))))
        \\    (i32.const 2))
        \\  (func (export "catch_all_ref") (param i32) (result i32)
        \\    (block $h (result exnref)
        \\      (return (try_table (result i32) (catch_all_ref $h) (call $f (local.get 0)))))
        \\    (throw_ref))
        \\  (func (export "same function") (param i32) (result i32)
        \\    (block $h
        \\      (return (try_table (result i32) (catch_all $h)
        \\        (if (local.get 0) (then (throw $t (i32.const 3))))
        \\        (i32.const 1))))
        \\    (i32.const 2))
        \\  (func (export "loop") (param $n i32) (result i32)
        \\    (local $s i32)
        \\    (loop $l
        \\      (try_table (catch_all $l)
        \\        (local.set $s (i32.add (local.get $s) (i32.const 1)))
        \\        (if (local.get $n) (then (throw $t (local.get $s))))))
        \\    (local.get $s)))
    );
    defer allocator.free(wasm);
    defer Config.reset();
    for (Config.all) |config| {
        config.select();
        const h = try aot_harness.Harness.init(allocator, wasm);
        defer h.deinit();
        for ([_][]const u8{ "catch", "catch_ref", "catch_all", "catch_all_ref", "same function", "loop" }) |name| {
            errdefer std.debug.print("{s}: {s}\n", .{ @tagName(config), name });
            const func = h.findFuncExport(name).?;
            var buffer: [1]Value = undefined;
            const results = try h.callValues(func, &.{.{ .i32 = 0 }}, &buffer);
            try std.testing.expectEqual(@as(i32, 1), results[0].i32);
            try std.testing.expectError(error.WasmTrap, h.callValues(func, &.{.{ .i32 = 7 }}, &buffer));
            try std.testing.expectEqual(.uncaught_exception, aot_runtime.lastTrapReason(h.inst));
        }
    }
}

test "exception ops: baseline tier falls back per function and callers still promote" {
    if (comptime builtin.cpu.arch != .x86_64) return error.SkipZigTest;
    const jit_tiering = wamr.component_jit_tiering;
    const wasm = try compileText(
        \\(module
        \\  (tag $t (param i32))
        \\  (global $g (mut i32) (i32.const 0))
        \\  (func $throws (param i32) (if (local.get 0) (then (throw $t (local.get 0)))))
        \\  (func $middle (param i32) (result i32)
        \\    (global.set $g (i32.const 1))
        \\    (call $throws (local.get 0))
        \\    (global.set $g (i32.const 2))
        \\    (i32.const 5))
        \\  (func (export "run") (param i32) (result i32) (i32.add (call $middle (local.get 0)) (i32.const 1)))
        \\  (func (export "g") (param i32) (result i32) (global.get $g))
        \\  (func (export "dead throw") (param i32) (result i32) (return (local.get 0)) (throw $t (i32.const 2)))
        \\  (func (export "try") (param i32) (result i32)
        \\    (block $h (try_table (catch_all $h) (return (call $middle (local.get 0)))))
        \\    (i32.const 9)))
    );
    defer allocator.free(wasm);
    {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const parsed = try wamr.loader.load(wasm, arena.allocator());
        for ([_]jit_tiering.JitTier{ .baseline, .tiered }) |tier| {
            var compiled = try jit_tiering.compileModuleBaseline(allocator, &parsed, .{ .jit_tier = tier });
            defer compiled.deinit(allocator);
            try std.testing.expectEqualSlices(bool, &.{ true, false, false, false, false, true }, compiled.fell_back_to_ssa);
        }
    }

    const cwasm = try wamr.component_aot_compile.compileCoreWasm(allocator, wasm, .{ .jit_tier = .tiered });
    defer allocator.free(cwasm);
    var module = try wamr.aot_loader.load(cwasm, allocator);
    defer wamr.aot_loader.unload(&module, allocator);
    const inst = try aot_runtime.instantiate(&module, allocator);
    defer aot_runtime.destroy(inst);
    try aot_runtime.mapCodeExecutable(inst);
    try jit_tiering.attachTiering(inst, wasm, .{ .tier1_threshold = 4 }, allocator);

    const call = struct {
        fn f(i: *aot_runtime.AotInstance, name: []const u8, arg: i32) !i32 {
            var out: [1]aot_runtime.ScalarResult = undefined;
            const func = aot_runtime.findExportFunc(i, name).?;
            return (try aot_runtime.callFuncScalar(i, func, &.{.i32}, &.{.i32}, &.{.{ .i32 = arg }}, &out))[0].i32;
        }
    }.f;
    const tier0_address = inst.tiering.activeAddr(1);
    for ([_]bool{ false, true }) |promoted| {
        if (promoted) {
            for (0..16) |_| try std.testing.expectEqual(@as(i32, 6), try call(inst, "run", 0));
            inst.tiering.waitForIdle();
            for ([_]u32{ 1, 2 }) |func| try std.testing.expectEqual(.tier1_ready, inst.tiering.slotState(func));
            try std.testing.expect(inst.tiering.activeAddr(1) != tier0_address);
            // Compiled by the optimizing tier from the start, so never hot.
            try std.testing.expectEqual(.tier0_ready, inst.tiering.slotState(0));
        }
        for ([_][]const u8{ "run", "try" }) |name| {
            try std.testing.expectError(error.WasmTrap, call(inst, name, 7));
            try std.testing.expectEqual(.uncaught_exception, aot_runtime.lastTrapReason(inst));
            try std.testing.expectEqual(@as(i32, 1), try call(inst, "g", 0));
        }
        try std.testing.expectEqual(@as(i32, 6), try call(inst, "run", 0));
        try std.testing.expectEqual(@as(i32, 5), try call(inst, "try", 0));
        try std.testing.expectEqual(@as(i32, 2), try call(inst, "g", 0));
        try std.testing.expectEqual(@as(i32, 3), try call(inst, "dead throw", 3));
    }
}

test "exception ops: the optimizer leaves such functions alone" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    // `$leaf` is an inlining candidate, and so would be the callees that throw.
    const wasm = try compileText(
        \\(module
        \\  (tag $t (param i32))
        \\  (func $leaf (result i32) (i32.const 3))
        \\  (func $throws (param i32) (if (local.get 0) (then (throw $t (local.get 0)))))
        \\  (func $catches (param i32) (block $h (try_table (catch_all $h) (call $throws (local.get 0)))))
        \\  (func $rethrows (param exnref) (throw_ref (local.get 0)))
        \\  (func (export "f") (param i32) (result i32)
        \\    (local $x i32)
        \\    (local.set $x (i32.add (call $leaf) (i32.const 0)))
        \\    (call $throws (local.get $x))
        \\    (call $catches (local.get $x))
        \\    (try_table (call $rethrows (ref.null exn)))
        \\    (local.get $x)))
    );
    defer allocator.free(wasm);
    defer Config.reset();
    Config.unoptimized.select();
    const unoptimized = try aot_harness.compileWasmToAot(allocator, wasm);
    defer allocator.free(unoptimized);
    Config.optimized.select();
    const optimized = try aot_harness.compileWasmToAot(allocator, wasm);
    defer allocator.free(optimized);
    try std.testing.expectEqualSlices(u8, unoptimized, optimized);
}

test "exception ops: the interpreter takes tags of up to sixteen parameters" {
    inline for (.{ " i64 i64 i64 i64 i64 i64 i64 i64 i64 i64 i64 i64 i64 i64 i64 i64", " i64 i64 i64 i64 i64 i64 i64 i64 i64 i64 i64 i64 i64 i64 i64 i64 i64" }, .{ true, false }) |params, accepted| {
        const wasm = try compileText("(module (tag (param" ++ params ++ ")))");
        defer allocator.free(wasm);
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const module = try wamr.loader.load(wasm, arena.allocator());
        if (wamr.instance.instantiate(&module, allocator)) |inst| {
            defer wamr.instance.destroy(inst);
            try std.testing.expect(accepted);
        } else |err| {
            try std.testing.expect(!accepted);
            try std.testing.expectEqual(error.TooManyTagParameters, err);
        }
    }
}

test "codegen rejects a block without a terminator" {
    inline for (.{ wamr.x86_64_compile, wamr.aarch64_compile }) |backend| {
        for ([_]bool{ true, false }) |terminated| {
            var module = ir.IrModule.init(allocator);
            defer module.deinit();
            var func = ir.IrFunction.init(allocator, 0, 0, 0);
            const cond = func.newVReg();
            for (0..3) |_| _ = try func.newBlock();
            try func.getBlock(0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond });
            try func.getBlock(0).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = 1, .else_block = 2 } } });
            if (terminated) try func.getBlock(1).append(.{ .op = .@"unreachable" });
            try func.getBlock(2).append(.{ .op = .{ .ret = null } });
            // Dead code may follow a terminator.
            try func.getBlock(2).append(.{ .op = .{ .iconst_32 = 2 }, .dest = func.newVReg() });
            _ = try module.addFunction(func);
            if (backend.compileModule(&module, allocator)) |result| {
                allocator.free(result.code);
                allocator.free(result.offsets);
                try std.testing.expect(terminated);
            } else |err| {
                try std.testing.expect(!terminated);
                try std.testing.expectEqual(error.MissingTerminator, err);
            }
        }
    }
}

test "a try block that delegates is skipped as a whole" {
    // run:    local.get 0, if, try, nop, delegate 0, end, i32.const 7
    // nested: block, local.get 0, br_if 0, try, nop, delegate 0, end, i32.const 7
    // The compilers do not take this form.
    try trap_order.expectModesPass(&.{.interp}, allocator, "delegate",
        \\(module binary
        \\  "\00\61\73\6d\01\00\00\00\01\06\01\60\01\7f\01\7f\03\03\02\00\00"
        \\  "\07\10\02\03\72\75\6e\00\00\06\6e\65\73\74\65\64\00\01\0a\21\02"
        \\  "\0e\00\20\00\04\40\06\40\01\18\00\0b\41\07\0b"
        \\  "\10\00\02\40\20\00\0d\00\06\40\01\18\00\0b\41\07\0b")
        \\(assert_return (invoke "run" (i32.const 0)) (i32.const 7))
        \\(assert_return (invoke "nested" (i32.const 1)) (i32.const 7))
    );
}
