//! Interpreter-vs-AOT differential tests for scalar f32/f64 register
//! allocation: values of both register classes under spill pressure, across
//! calls, through loop phis and swaps, in `select`, and next to `v128` values.
//!
//! Every module exports `run : () -> i64`, a bit-exact digest of its results.
//! Each one is compiled both with inline bounds checks and with guard-page
//! elision, which use different addressing and prologue forms.

const std = @import("std");
const builtin = @import("builtin");
const wamr = @import("wamr");
const wabt = @import("wabt");
const aot_harness = @import("aot_harness.zig");

const testing = std.testing;

fn runInterp(allocator: std.mem.Allocator, wasm: []const u8) !i64 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const module = try wamr.loader.load(wasm, arena.allocator());
    const inst = try wamr.instance.instantiate(&module, allocator);
    defer wamr.instance.destroy(inst);
    const exp = inst.module.findExport("run", .function) orelse return error.FunctionNotFound;
    var env = try wamr.exec_env.ExecEnv.create(inst, 4096, allocator);
    defer env.destroy();
    try wamr.interp.executeFunction(env, exp.index);
    return env.popI64();
}

fn runAot(allocator: std.mem.Allocator, wasm: []const u8, guard_pages: bool) !i64 {
    const h = try aot_harness.Harness.initWithOptions(allocator, wasm, null, .{
        .guard_page_bounds_elision = guard_pages,
    });
    defer h.deinit();
    const func_idx = h.findFuncExport("run") orelse return error.FunctionNotFound;
    var results: [1]wamr.aot_runtime.ScalarResult = undefined;
    const actual = try h.callScalar(func_idx, &.{}, &results);
    return actual[0].i64;
}

fn expectAgreement(wat: []const u8) !void {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const allocator = testing.allocator;
    var module = try wabt.text.Parser.parseModule(allocator, wat);
    defer module.deinit();
    const wasm = try wabt.binary.writer.writeModule(allocator, &module);
    defer allocator.free(wasm);

    const expected = try runInterp(allocator, wasm);
    for ([_]bool{ false, true }) |guard_pages| {
        const actual = try runAot(allocator, wasm, guard_pages);
        if (actual != expected) {
            std.debug.print("guard_pages={} interp=0x{x} aot=0x{x}\n{s}\n", .{ guard_pages, expected, actual, wat });
            return error.TestExpectedEqual;
        }
    }
}

/// A module whose functions can see one page of memory, an i64/f64 table
/// callee, and mutable globals of each scalar type.
fn testModule(comptime body: []const u8) []const u8 {
    return
    \\(module
    \\  (memory 1)
    \\  (type $ff (func (param f64 f32) (result f64)))
    \\  (table funcref (elem $callee))
    \\  (global $gf (mut f32) (f32.const 0.5))
    \\  (global $gd (mut f64) (f64.const -2.25))
    \\  ;; Recursive, so that it is never inlined into its callers.
    \\  (func $callee (type $ff)
    \\    (if (result f64) (f64.gt (local.get 0) (f64.const 1e6))
    \\      (then (call $callee (f64.mul (local.get 0) (f64.const 0.001)) (local.get 1)))
    \\      (else (f64.add (f64.mul (local.get 0) (f64.const 1.5)) (f64.promote_f32 (local.get 1))))))
    \\  (func $mix (param $h i64) (param $v i64) (result i64)
    \\    (i64.mul (i64.xor (i64.rotl (local.get $h) (i64.const 7)) (local.get $v)) (i64.const 0x9E3779B97F4A7C15)))
    \\  (func $mixd (param $h i64) (param $v f64) (result i64)
    \\    (call $mix (local.get $h) (i64.reinterpret_f64 (local.get $v))))
    \\
    ++ body ++ "\n)";
}

/// `count` lines of `template`, with `#` replaced by the line number.
fn repeat(comptime template: []const u8, comptime count: usize) []const u8 {
    comptime {
        @setEvalBranchQuota(100_000);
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

test "fp differential: a constant that seeds a loop counter keeps its value" {
    // The counter's copy from the constant was once coalesced although the
    // constant is still read inside the loop.
    try expectAgreement(comptime testModule(
        \\(func (export "run") (result i64) (local $n i32) (local $h i64)
        \\  (loop $top
        \\    (local.set $h (i64.add (local.get $h) (i64.extend_i32_u (memory.grow (i32.const 0)))))
        \\    (local.set $h (call $mixd (local.get $h) (call_indirect (type $ff) (f64.const 3) (f32.const 4) (i32.const 0))))
        \\    (br_if $top (i32.lt_u (local.tee $n (i32.add (local.get $n) (i32.const 1))) (i32.const 5))))
        \\  (local.get $h))
    ));
}
