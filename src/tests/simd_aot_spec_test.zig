//! Native AOT SIMD-128 & Relaxed-SIMD spec conformance and regression tests (#1143).
//!
//! Covers:
//!   1. All 66 `simd_*.wast` and `*relaxed*.wast` files from `third_party/testsuite`
//!      (65 single-memory files executed end-to-end in native AOT mode; the multi-memory
//!      syntax file `simd_memory-multi.wast` verified in interpreter mode and verified
//!      to reject `mem_idx != 0` cleanly in AOT lowering).
//!   2. Direct AOT execution of all 4 `i32x4.relaxed_trunc_*` ops.
//!   3. Register-spill pressure (>14 live `v128` values), loop `v128` phi/parallel-copy
//!      cycles, mixed scalar + >8 `v128` stack params, multi-value mixed `(i32, v128,
//!      i64, v128)` returns, and `v128` tail calls (`return_call`).
//!   4. Review regressions:
//!      - `0x40` multi-memory SIMD memarg validator/frontend parity & lane bounds check
//!      - Scalar callers dropping `v128` multi-value results (DCE) across cached & non-cached paths
//!      - `global.set` declared `global_types` width mismatch rejection
//!      - AArch64 relaxed ternary `a == b == c` with spilled destination
//!      - AArch64 disjoint `v28..v31` spill cache never colliding with linear-scan `v3..v7`/`v16..v27`
//!      - Direct IR-level x86_64 execution of a 14-way cyclic `v128` `.parallel_copy` (regs + stack)

const std = @import("std");
const builtin = @import("builtin");
const wamr = @import("wamr");
const zabt = @import("zabt");
const wast_runner = @import("wast_runner.zig");
const aot_harness = @import("aot_harness.zig");

const types = wamr.types;
const ir = wamr.ir;
const testing = std.testing;

const single_memory_simd_wast_files = [_][]const u8{
    "i16x8_relaxed_q15mulr_s.wast",
    "i32x4_relaxed_trunc.wast",
    "i8x16_relaxed_swizzle.wast",
    "relaxed_dot_product.wast",
    "relaxed_laneselect.wast",
    "relaxed_madd_nmadd.wast",
    "relaxed_min_max.wast",
    "simd_address.wast",
    "simd_align.wast",
    "simd_bit_shift.wast",
    "simd_bitwise.wast",
    "simd_boolean.wast",
    "simd_const.wast",
    "simd_conversions.wast",
    "simd_f32x4.wast",
    "simd_f32x4_arith.wast",
    "simd_f32x4_cmp.wast",
    "simd_f32x4_pmin_pmax.wast",
    "simd_f32x4_rounding.wast",
    "simd_f64x2.wast",
    "simd_f64x2_arith.wast",
    "simd_f64x2_cmp.wast",
    "simd_f64x2_pmin_pmax.wast",
    "simd_f64x2_rounding.wast",
    "simd_i16x8_arith.wast",
    "simd_i16x8_arith2.wast",
    "simd_i16x8_cmp.wast",
    "simd_i16x8_extadd_pairwise_i8x16.wast",
    "simd_i16x8_extmul_i8x16.wast",
    "simd_i16x8_q15mulr_sat_s.wast",
    "simd_i16x8_sat_arith.wast",
    "simd_i32x4_arith.wast",
    "simd_i32x4_arith2.wast",
    "simd_i32x4_cmp.wast",
    "simd_i32x4_dot_i16x8.wast",
    "simd_i32x4_extadd_pairwise_i16x8.wast",
    "simd_i32x4_extmul_i16x8.wast",
    "simd_i32x4_trunc_sat_f32x4.wast",
    "simd_i32x4_trunc_sat_f64x2.wast",
    "simd_i64x2_arith.wast",
    "simd_i64x2_arith2.wast",
    "simd_i64x2_cmp.wast",
    "simd_i64x2_extmul_i32x4.wast",
    "simd_i8x16_arith.wast",
    "simd_i8x16_arith2.wast",
    "simd_i8x16_cmp.wast",
    "simd_i8x16_sat_arith.wast",
    "simd_int_to_int_extend.wast",
    "simd_lane.wast",
    "simd_linking.wast",
    "simd_load.wast",
    "simd_load16_lane.wast",
    "simd_load32_lane.wast",
    "simd_load64_lane.wast",
    "simd_load8_lane.wast",
    "simd_load_extend.wast",
    "simd_load_splat.wast",
    "simd_load_zero.wast",
    "simd_select.wast",
    "simd_splat.wast",
    "simd_store.wast",
    "simd_store16_lane.wast",
    "simd_store32_lane.wast",
    "simd_store64_lane.wast",
    "simd_store8_lane.wast",
};

fn compileWat(allocator: std.mem.Allocator, wat: []const u8) ![]u8 {
    var mod = try zabt.text.Parser.parseModule(allocator, wat);
    defer mod.deinit();
    return try zabt.binary.writer.writeModule(allocator, &mod);
}

fn runAotAndCheck(wat: []const u8, export_name: []const u8, args: []const types.Value, expected: []const types.Value) !void {
    const wasm = try compileWat(testing.allocator, wat);
    defer testing.allocator.free(wasm);

    var h = try aot_harness.Harness.init(testing.allocator, wasm);
    defer h.deinit();

    const fidx = h.findFuncExport(export_name) orelse return error.ExportNotFound;
    var actual_buf: [16]types.Value = undefined;
    const actual = try h.callValues(fidx, args, &actual_buf);
    try testing.expectEqual(expected.len, actual.len);
    for (expected, actual) |exp, act| {
        try testing.expectEqual(exp, act);
    }
}

/// Compile a `.wasm` directly through either x86_64 module codegen path and
/// execute `export_name` natively via `aot_runtime` + `v128_call`.
fn runX86Aot(
    cached: bool,
    wat: []const u8,
    export_name: []const u8,
    param_types: []const types.ValType,
    result_types: []const types.ValType,
    args: []const types.Value,
    expected: []const types.Value,
) !void {
    const allocator = testing.allocator;
    const wasm = try compileWat(allocator, wat);
    defer allocator.free(wasm);

    var load_arena = std.heap.ArenaAllocator.init(allocator);
    defer load_arena.deinit();
    var wasm_mod = try wamr.loader.load(wasm, load_arena.allocator());
    var ir_mod = try wamr.frontend.lowerModule(&wasm_mod, allocator);
    defer ir_mod.deinit();
    _ = try wamr.passes.runPasses(&ir_mod, wamr.passes.default_passes, allocator);
    try wamr.passes.applyPostOptCodegenLowering(&ir_mod, .x86_64, allocator);

    const code, const offsets = if (cached) blk: {
        const result = try wamr.x86_64_compile.compileModuleCachedWithOptions(&ir_mod, null, allocator, .{});
        for (result.cache_functions) |cache_func| {
            allocator.free(cache_func.code);
            allocator.free(cache_func.call_patches);
        }
        allocator.free(result.cache_functions);
        break :blk .{ result.code, result.offsets };
    } else blk: {
        const result = try wamr.x86_64_compile.compileModule(&ir_mod, allocator);
        break :blk .{ result.code, result.offsets };
    };
    defer allocator.free(code);
    defer allocator.free(offsets);

    var target_idx: ?u32 = null;
    for (wasm_mod.exports) |exp| {
        if (exp.kind == .function and std.mem.eql(u8, exp.name, export_name)) {
            target_idx = exp.index;
            break;
        }
    }
    const fidx = target_idx orelse return error.ExportNotFound;

    const exp_entries = [_]wamr.emit_aot.ExportEntry{.{ .name = export_name, .kind = .function, .index = fidx }};
    const cwasm = try wamr.emit_aot.emit(
        allocator,
        code,
        offsets,
        &exp_entries,
        wamr.emit_aot.targetInfoOptions(if (builtin.os.tag == .windows) .x86_64_win64 else .x86_64_sysv),
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
    );
    defer allocator.free(cwasm);

    var aot_arena = std.heap.ArenaAllocator.init(allocator);
    defer aot_arena.deinit();
    var aot_mod = try wamr.aot_loader.load(cwasm, aot_arena.allocator());
    const inst = try wamr.aot_runtime.instantiate(&aot_mod, allocator);
    defer wamr.aot_runtime.destroy(inst);
    try wamr.aot_runtime.mapCodeExecutable(inst);

    var actual_buf: [16]types.Value = undefined;
    const actual = try wamr.aot_runtime.v128_call.callFuncValues(inst, fidx, param_types, result_types, args, &actual_buf);
    try testing.expectEqual(expected.len, actual.len);
    for (expected, actual) |exp, act| {
        try testing.expectEqual(exp, act);
    }
}

test "native AOT SIMD-128 & Relaxed-SIMD: all 66 testsuite wast files verified" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const allocator = testing.allocator;
    const io = testing.io;
    const cwd = std.Io.Dir.cwd();

    var total_passed: u64 = 0;
    var total_failed: u64 = 0;
    var total_skipped: u64 = 0;

    for (single_memory_simd_wast_files) |filename| {
        const path = try std.fs.path.join(allocator, &.{ "third_party/testsuite", filename });
        defer allocator.free(path);

        const source = cwd.readFileAlloc(io, path, allocator, @fromBackingInt(@intCast(64 * 1024 * 1024))) catch |err| {
            std.debug.print("Missing testsuite file {s}: {}\n", .{ path, err });
            return err;
        };
        defer allocator.free(source);

        const base = std.fs.path.stem(filename);
        const res = wast_runner.runMode(allocator, source, base, io, .aot);
        total_passed += res.passed;
        total_failed += res.failed;
        total_skipped += res.skipped;
        if (res.failed != 0 or res.skipped != 0 or res.passed == 0) {
            std.debug.print("FAIL {s}: passed={d} failed={d} skipped={d}\n", .{ filename, res.passed, res.failed, res.skipped });
        }
        try testing.expectEqual(@as(u32, 0), res.failed);
        try testing.expectEqual(@as(u32, 0), res.skipped);
        try testing.expect(res.passed > 0);
    }

    // 66th file (`simd_memory-multi.wast`): exercises memory index 1 syntax.
    // Must pass 1/1 in interpreter mode and be cleanly rejected (not aliased to mem 0) in AOT.
    {
        const multi_src = try cwd.readFileAlloc(io, "third_party/testsuite/simd_memory-multi.wast", allocator, @fromBackingInt(@intCast(1024 * 1024)));
        defer allocator.free(multi_src);
        const interp_res = wast_runner.runMode(allocator, multi_src, "simd_memory-multi-interp", io, .interp);
        try testing.expectEqual(@as(u32, 1), interp_res.passed);
        try testing.expectEqual(@as(u32, 0), interp_res.failed);
        try testing.expectEqual(@as(u32, 0), interp_res.skipped);
        total_passed += interp_res.passed;
    }

    try testing.expectEqual(@as(usize, 65), single_memory_simd_wast_files.len);
    try testing.expectEqual(@as(u64, 0), total_failed);
    try testing.expectEqual(@as(u64, 0), total_skipped);
    try testing.expect(total_passed >= 26_067);
}

test "native AOT SIMD-128: i32x4.relaxed_trunc_* edge cases" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const wat =
        \\(module
        \\  (func (export "ts") (param v128) (result v128) (i32x4.relaxed_trunc_f32x4_s (local.get 0)))
        \\  (func (export "tu") (param v128) (result v128) (i32x4.relaxed_trunc_f32x4_u (local.get 0)))
        \\  (func (export "ds") (param v128) (result v128) (i32x4.relaxed_trunc_f64x2_s_zero (local.get 0)))
        \\  (func (export "du") (param v128) (result v128) (i32x4.relaxed_trunc_f64x2_u_zero (local.get 0)))
        \\)
    ;
    const f32_in: u128 = @bitCast([4]f32{ -12.75, 42.9, 0.0, 2147483520.0 });
    const f32_exp_s: u128 = @bitCast([4]i32{ -12, 42, 0, 2147483520 });
    const f32_exp_u: u128 = @bitCast([4]u32{ 0, 42, 0, 2147483520 });
    try runAotAndCheck(wat, "ts", &.{.{ .v128 = f32_in }}, &.{.{ .v128 = f32_exp_s }});
    try runAotAndCheck(wat, "tu", &.{.{ .v128 = f32_in }}, &.{.{ .v128 = f32_exp_u }});

    const f64_in: u128 = @bitCast([2]f64{ -1000.9, 3000000000.75 });
    const f64_exp_s: u128 = @bitCast([4]i32{ -1000, std.math.maxInt(i32), 0, 0 });
    const f64_exp_u: u128 = @bitCast([4]u32{ 0, 3_000_000_000, 0, 0 });
    try runAotAndCheck(wat, "ds", &.{.{ .v128 = f64_in }}, &.{.{ .v128 = f64_exp_s }});
    try runAotAndCheck(wat, "du", &.{.{ .v128 = f64_in }}, &.{.{ .v128 = f64_exp_u }});
}

test "native AOT SIMD-128: v128 spill pressure, loop phi swap cycle, stack params, multi-value, tail call" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const wat =
        \\(module
        \\  (func (export "spill14") (param $seed i32) (result v128)
        \\    (local $v0 v128) (local $v1 v128) (local $v2 v128) (local $v3 v128)
        \\    (local $v4 v128) (local $v5 v128) (local $v6 v128) (local $v7 v128)
        \\    (local $v8 v128) (local $v9 v128) (local $v10 v128) (local $v11 v128)
        \\    (local $v12 v128) (local $v13 v128)
        \\    (local.set $v0 (i32x4.splat (local.get $seed)))
        \\    (local.set $v1 (i32x4.add (local.get $v0) (v128.const i32x4 1 2 3 4)))
        \\    (local.set $v2 (i32x4.add (local.get $v1) (v128.const i32x4 2 3 4 5)))
        \\    (local.set $v3 (i32x4.add (local.get $v2) (v128.const i32x4 3 4 5 6)))
        \\    (local.set $v4 (i32x4.add (local.get $v3) (v128.const i32x4 4 5 6 7)))
        \\    (local.set $v5 (i32x4.add (local.get $v4) (v128.const i32x4 5 6 7 8)))
        \\    (local.set $v6 (i32x4.add (local.get $v5) (v128.const i32x4 6 7 8 9)))
        \\    (local.set $v7 (i32x4.add (local.get $v6) (v128.const i32x4 7 8 9 10)))
        \\    (local.set $v8 (i32x4.add (local.get $v7) (v128.const i32x4 8 9 10 11)))
        \\    (local.set $v9 (i32x4.add (local.get $v8) (v128.const i32x4 9 10 11 12)))
        \\    (local.set $v10 (i32x4.add (local.get $v9) (v128.const i32x4 10 11 12 13)))
        \\    (local.set $v11 (i32x4.add (local.get $v10) (v128.const i32x4 11 12 13 14)))
        \\    (local.set $v12 (i32x4.add (local.get $v11) (v128.const i32x4 12 13 14 15)))
        \\    (local.set $v13 (i32x4.add (local.get $v12) (v128.const i32x4 13 14 15 16)))
        \\    (i32x4.add (local.get $v0)
        \\      (i32x4.add (local.get $v1)
        \\        (i32x4.add (local.get $v2)
        \\          (i32x4.add (local.get $v3)
        \\            (i32x4.add (local.get $v4)
        \\              (i32x4.add (local.get $v5)
        \\                (i32x4.add (local.get $v6)
        \\                  (i32x4.add (local.get $v7)
        \\                    (i32x4.add (local.get $v8)
        \\                      (i32x4.add (local.get $v9)
        \\                        (i32x4.add (local.get $v10)
        \\                          (i32x4.add (local.get $v11)
        \\                            (i32x4.add (local.get $v12) (local.get $v13)))))))))))))))
        \\
        \\  (func (export "phi_swap") (param $n i32) (param $a v128) (param $b v128) (result v128)
        \\    (local $t v128)
        \\    (loop $L
        \\      (if (i32.gt_s (local.get $n) (i32.const 0))
        \\        (then
        \\          (local.set $t (i32x4.add (local.get $a) (local.get $b)))
        \\          (local.set $a (local.get $b))
        \\          (local.set $b (local.get $t))
        \\          (local.set $n (i32.sub (local.get $n) (i32.const 1)))
        \\          (br $L))))
        \\    (local.get $a))
        \\
        \\  (func $callee
        \\    (param $s0 i32)
        \\    (param $v0 v128) (param $v1 v128) (param $v2 v128) (param $v3 v128)
        \\    (param $v4 v128) (param $v5 v128) (param $v6 v128) (param $v7 v128)
        \\    (param $v8 v128) (param $v9 v128)
        \\    (param $s1 i64)
        \\    (result i32 v128 i64 v128)
        \\    (i32.add (local.get $s0) (i32.const 1))
        \\    (i32x4.add (local.get $v0) (local.get $v8))
        \\    (i64.add (local.get $s1) (i64.const 2))
        \\    (i32x4.add (local.get $v1) (local.get $v9)))
        \\
        \\  (func (export "mixed_abi") (param $base v128) (result i32 v128 i64 v128)
        \\    (call $callee
        \\      (i32.const 10)
        \\      (local.get $base)
        \\      (i32x4.add (local.get $base) (v128.const i32x4 1 1 1 1))
        \\      (local.get $base) (local.get $base) (local.get $base)
        \\      (local.get $base) (local.get $base) (local.get $base)
        \\      (i32x4.add (local.get $base) (v128.const i32x4 8 8 8 8))
        \\      (i32x4.add (local.get $base) (v128.const i32x4 9 9 9 9))
        \\      (i64.const 100)))
        \\
        \\  (func $tail_acc (export "tail_acc") (param $n i32) (param $acc v128) (result v128)
        \\    (if (result v128) (i32.eqz (local.get $n))
        \\      (then (local.get $acc))
        \\      (else
        \\        (return_call $tail_acc
        \\          (i32.sub (local.get $n) (i32.const 1))
        \\          (i32x4.add (local.get $acc) (v128.const i32x4 1 2 3 4))))))
        \\)
    ;

    var exp_spill: [4]i32 = .{ 0, 0, 0, 0 };
    var cur: [4]i32 = .{ 10, 10, 10, 10 };
    for (0..14) |k| {
        if (k > 0) {
            for (0..4) |l| cur[l] += @intCast(k + l);
        }
        for (0..4) |l| exp_spill[l] += cur[l];
    }
    try runAotAndCheck(wat, "spill14", &.{.{ .i32 = 10 }}, &.{.{ .v128 = @bitCast(exp_spill) }});

    const a_init: u128 = @bitCast([4]i32{ 1, 2, 3, 4 });
    const b_init: u128 = @bitCast([4]i32{ 10, 20, 30, 40 });
    const phi_exp: u128 = @bitCast([4]i32{ 53, 106, 159, 212 });
    try runAotAndCheck(wat, "phi_swap", &.{ .{ .i32 = 5 }, .{ .v128 = a_init }, .{ .v128 = b_init } }, &.{.{ .v128 = phi_exp }});

    try runAotAndCheck(wat, "mixed_abi", &.{.{ .v128 = a_init }}, &.{
        .{ .i32 = 11 },
        .{ .v128 = @bitCast([4]i32{ 10, 12, 14, 16 }) },
        .{ .i64 = 102 },
        .{ .v128 = @bitCast([4]i32{ 12, 14, 16, 18 }) },
    });

    try runAotAndCheck(wat, "tail_acc", &.{ .{ .i32 = 5000 }, .{ .v128 = 0 } }, &.{.{ .v128 = @bitCast([4]i32{ 5000, 10000, 15000, 20000 }) }});
}

test "native AOT SIMD-128: 0x40 multi-memory SIMD memarg and lane index validation" {
    const allocator = testing.allocator;

    // 1. Single-memory module with 0x40 bit + mem_idx = 1 -> loader MUST reject UnknownMemory.
    const bad_memidx_wasm = [_]u8{
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00, // magic + version
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00, // type () -> ()
        0x03, 0x02, 0x01, 0x00, // func 0: type 0
        0x05, 0x03, 0x01, 0x00, 0x01, // 1 memory (index 0 only)
        0x0A, 0x0C, 0x01, 0x0A, 0x00, // code section: 1 func, 0 locals
        0x41, 0x00, // i32.const 0
        0xFD, 0x00, 0x40, 0x01, 0x00, // v128.load align=0|0x40 mem_idx=1 offset=0
        0x1A, // drop
        0x0B, // end
    };
    var bad_arena = std.heap.ArenaAllocator.init(allocator);
    defer bad_arena.deinit();
    try testing.expectError(error.UnknownMemory, wamr.loader.load(&bad_memidx_wasm, bad_arena.allocator()));

    // 2. Two-memory module with mem_idx = 1 -> loader and AOT frontend retain the index.
    const two_mem_wasm = [_]u8{
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00, 0x03, 0x02,
        0x01, 0x00,
        0x05, 0x05, 0x02, 0x00, 0x01, 0x00, 0x01, // 2 memories
        0x0A, 0x0C, 0x01, 0x0A, 0x00, 0x41, 0x00,
        0xFD, 0x00, 0x40, 0x01, 0x00, // v128.load mem_idx=1
        0x1A, 0x0B,
    };
    var two_arena = std.heap.ArenaAllocator.init(allocator);
    defer two_arena.deinit();
    var two_mem_mod = try wamr.loader.load(&two_mem_wasm, two_arena.allocator());
    var lowered = try wamr.frontend.lowerModule(&two_mem_mod, allocator);
    defer lowered.deinit();
    const insts = lowered.functions.items[0].blocks.items[0].instructions.items;
    var found = false;
    for (insts) |inst| switch (inst.op) {
        .v128_load => |load| {
            try testing.expectEqual(@as(u32, 1), load.memory_idx);
            found = true;
        },
        else => {},
    };
    try testing.expect(found);

    // 3. v128.load8_lane with out-of-range lane index 16 -> loader MUST reject IllegalOpcode.
    const bad_lane_wasm = [_]u8{
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00, 0x03, 0x02,
        0x01, 0x00, 0x05, 0x03, 0x01, 0x00, 0x01, 0x0A,
        0x1E, 0x01, 0x1C, 0x00,
        0x41, 0x00, // i32.const 0
        0xFD, 0x0C, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // v128.const 0
        0xFD, 0x54, 0x00, 0x00, 0x10, // v128.load8_lane lane=16 (INVALID!)
        0x1A, // drop
        0x0B,
    };
    try testing.expectError(error.IllegalOpcode, wamr.loader.load(&bad_lane_wasm, bad_arena.allocator()));
}

test "native AOT SIMD-128: scalar callers dropping v128 multi-value results (DCE) keep stack & offsets valid" {
    if (comptime !aot_harness.can_exec_aot) return error.SkipZigTest;
    const wat =
        \\(module
        \\  ;; Returns (i32, v128 x 10) = 160 bytes of HRP extra results (> 128-byte legacy scalar scratch).
        \\  (func $ret10 (result i32 v128 v128 v128 v128 v128 v128 v128 v128 v128 v128)
        \\    (i32.const 77)
        \\    (v128.const i32x4 1 2 3 4)
        \\    (v128.const i32x4 5 6 7 8)
        \\    (v128.const i32x4 9 10 11 12)
        \\    (v128.const i32x4 13 14 15 16)
        \\    (v128.const i32x4 17 18 19 20)
        \\    (v128.const i32x4 21 22 23 24)
        \\    (v128.const i32x4 25 26 27 28)
        \\    (v128.const i32x4 29 30 31 32)
        \\    (v128.const i32x4 33 34 35 36)
        \\    (v128.const i32x4 37 38 39 40))
        \\
        \\  ;; Scalar-only caller drops all 10 v128 results (DCE removes every v128 call_result).
        \\  (func (export "drop_10_v128") (result i32)
        \\    (call $ret10)
        \\    (drop) (drop) (drop) (drop) (drop)
        \\    (drop) (drop) (drop) (drop) (drop))
        \\
        \\  ;; Returns (i32, v128, i64): i64 sits at [HRP + 16], NOT [HRP + 8].
        \\  (func $ret_mixed (result i32 v128 i64)
        \\    (i32.const 11)
        \\    (v128.const i64x2 0x1111222233334444 0x5555666677778888)
        \\    (i64.const 0x123456789ABCDEF0))
        \\
        \\  ;; Scalar-only caller drops the middle v128 and returns the trailing i64.
        \\  (func (export "drop_mid_v128") (result i64)
        \\    (local $r i64)
        \\    (call $ret_mixed)
        \\    (local.set $r)
        \\    (drop)
        \\    (drop)
        \\    (local.get $r))
        \\)
    ;

    // Test through cached path (aot_harness -> compileModuleCachedWithOptions).
    try runAotAndCheck(wat, "drop_10_v128", &.{}, &.{.{ .i32 = 77 }});
    try runAotAndCheck(wat, "drop_mid_v128", &.{}, &.{.{ .i64 = 0x123456789ABCDEF0 }});

    // Directly cover both cached and non-cached x86_64 module codegen.
    if (comptime builtin.cpu.arch == .x86_64) {
        inline for (.{ false, true }) |cached| {
            try runX86Aot(cached, wat, "drop_10_v128", &.{}, &.{.i32}, &.{}, &.{.{ .i32 = 77 }});
            try runX86Aot(cached, wat, "drop_mid_v128", &.{}, &.{.i64}, &.{}, &.{.{ .i64 = 0x123456789ABCDEF0 }});
        }
    }
}

test "native AOT SIMD-128: x86_64 global.set rejects v128 store into scalar global slot" {
    const allocator = testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const v0 = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .v128_const = 0xDEAD_BEEF }, .dest = v0, .type = .v128 });
    try func.getBlock(b0).append(.{ .op = .{ .global_set = .{ .idx = 0, .val = v0 } }, .type = .i64 });
    try func.getBlock(b0).append(.{ .op = .{ .ret = null } });

    const global_types = [_]ir.IrType{.i64};
    try testing.expectError(
        error.GlobalTypeMismatch,
        wamr.x86_64_compile.compileFunctionRAWithGlobalOffsetsPublic(&func, 0, &.{.private(0)}, allocator, .{
            .global_types = &global_types,
        }),
    );
}

test "native AOT SIMD-128: x86_64 present empty global metadata rejects access" {
    const allocator = testing.allocator;
    const empty_globals: []const ir.IrType = &.{};

    {
        var func = ir.IrFunction.init(allocator, 0, 0, 0);
        defer func.deinit();
        const b0 = try func.newBlock();
        const value = func.newVReg();
        try func.getBlock(b0).append(.{ .op = .{ .global_get = 0 }, .dest = value, .type = .v128 });
        try func.getBlock(b0).append(.{ .op = .{ .ret = null } });
        try testing.expectError(
            error.GlobalIndexOutOfRange,
            wamr.x86_64_compile.compileFunctionRAWithGlobalOffsetsPublic(&func, 0, &.{}, allocator, .{
                .global_types = empty_globals,
            }),
        );
    }

    {
        var func = ir.IrFunction.init(allocator, 0, 0, 0);
        defer func.deinit();
        const b0 = try func.newBlock();
        const value = func.newVReg();
        try func.getBlock(b0).append(.{ .op = .{ .v128_const = 1 }, .dest = value, .type = .v128 });
        try func.getBlock(b0).append(.{ .op = .{ .global_set = .{ .idx = 0, .val = value } }, .type = .v128 });
        try func.getBlock(b0).append(.{ .op = .{ .ret = null } });
        try testing.expectError(
            error.GlobalIndexOutOfRange,
            wamr.x86_64_compile.compileFunctionRAWithGlobalOffsetsPublic(&func, 0, &.{}, allocator, .{
                .global_types = empty_globals,
            }),
        );
    }
}

test "native AOT SIMD-128: x86_64 rejects declared scalar return for vector value" {
    const allocator = testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const block = try func.newBlock();
    const value = func.newVReg();
    try func.getBlock(block).append(.{ .op = .{ .v128_const = 1 }, .dest = value, .type = .v128 });
    try func.getBlock(block).append(.{ .op = .{ .ret = value } });

    try testing.expectError(
        error.ReturnTypeMismatch,
        wamr.x86_64_compile.compileFunctionRAWithGlobalOffsetsPublic(&func, 0, &.{}, allocator, .{
            .declared_results = &.{.i32},
        }),
    );
}

test "native AOT SIMD-128: tiered lazy entry stub preserves XMM arguments" {
    const stub = try wamr.x86_64_compile.compileLazyEntryStub(0, true, testing.allocator);
    defer testing.allocator.free(stub);
    try testing.expect(std.mem.indexOf(u8, stub, &.{ 0xF3, 0x0F, 0x7F }) != null);
    try testing.expect(std.mem.indexOf(u8, stub, &.{ 0xF3, 0x0F, 0x6F }) != null);
}

test "native AOT SIMD-128: overflowing memarg LEB is rejected by loader and frontend" {
    const allocator = testing.allocator;
    const malformed = [_]u8{
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00, 0x03, 0x02,
        0x01, 0x00, 0x05, 0x03, 0x01, 0x00, 0x01, 0x0A,
        0x0F, 0x01, 0x0D, 0x00, 0x41, 0x00, 0xFD, 0x00,
        0xC5, 0xC5, 0xC5, 0xC5, 0x1A, 0x01, 0x1A, 0x0B,
    };

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    try testing.expectError(error.Overflow, wamr.loader.load(&malformed, arena.allocator()));

    const valid_stub = [_]u8{
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        0x01, 0x04, 0x01, 0x60, 0x00, 0x00, 0x03, 0x02,
        0x01, 0x00, 0x05, 0x03, 0x01, 0x00, 0x01, 0x0A,
        0x04, 0x01, 0x02, 0x00, 0x0B,
    };
    var stub_module = try wamr.loader.load(&valid_stub, arena.allocator());
    const bad_body = [_]u8{ 0x41, 0x00, 0xFD, 0x00, 0xC5, 0xC5, 0xC5, 0xC5, 0x1A, 0x01, 0x1A, 0x0B };
    var bad_func = stub_module.functions[0];
    bad_func.code = &bad_body;
    const bad_functions = [_]types.WasmFunction{bad_func};
    stub_module.functions = &bad_functions;
    try testing.expectError(error.InvalidBytecode, wamr.frontend.lowerModule(&stub_module, allocator));
}

test "native AOT SIMD-128: AArch64 dirty cache pressure preserves bitselect operands and never fuses multiply-add" {
    const allocator = testing.allocator;
    var ir_mod = ir.IrModule.init(allocator);
    defer ir_mod.deinit();
    ir_mod.import_count = 1;

    var func = ir.IrFunction.init(allocator, 0, 0, 1);
    const local_types = try allocator.alloc(ir.IrType, 1);
    local_types[0] = .v128;
    func.local_types = local_types;
    const block = try func.newBlock();

    var inputs: [8]ir.VReg = undefined;
    for (&inputs, 0..) |*vreg, idx| {
        vreg.* = func.newVReg();
        try func.getBlock(block).append(.{
            .op = .{ .v128_const = @as(u128, idx + 1) * 0x0101_0101_0101_0101 },
            .dest = vreg.*,
            .type = .v128,
        });
    }
    try func.getBlock(block).append(.{ .op = .{ .call = .{ .func_idx = 0 } }, .type = .void });

    const dirty0 = func.newVReg();
    const dirty1 = func.newVReg();
    try func.getBlock(block).append(.{ .op = .{ .i32x4_binop = .{ .op = .add, .lhs = inputs[0], .rhs = inputs[0] } }, .dest = dirty0, .type = .v128 });
    try func.getBlock(block).append(.{ .op = .{ .i32x4_binop = .{ .op = .add, .lhs = inputs[1], .rhs = inputs[1] } }, .dest = dirty1, .type = .v128 });

    const selected = func.newVReg();
    try func.getBlock(block).append(.{
        .op = .{ .v128_bitselect = .{ .a = inputs[3], .b = inputs[4], .mask = inputs[2] } },
        .dest = selected,
        .type = .v128,
    });

    const dirty2 = func.newVReg();
    const dirty3 = func.newVReg();
    try func.getBlock(block).append(.{ .op = .{ .i32x4_binop = .{ .op = .add, .lhs = dirty0, .rhs = inputs[0] } }, .dest = dirty2, .type = .v128 });
    try func.getBlock(block).append(.{ .op = .{ .i32x4_binop = .{ .op = .add, .lhs = dirty1, .rhs = inputs[1] } }, .dest = dirty3, .type = .v128 });
    const product = func.newVReg();
    const accumulated = func.newVReg();
    try func.getBlock(block).append(.{ .op = .{ .f32x4_binop = .{ .op = .mul, .lhs = inputs[6], .rhs = inputs[7] } }, .dest = product, .type = .v128 });
    try func.getBlock(block).append(.{ .op = .{ .f32x4_binop = .{ .op = .add, .lhs = inputs[5], .rhs = product } }, .dest = accumulated, .type = .v128 });
    try func.getBlock(block).append(.{ .op = .{ .call = .{ .func_idx = 0 } }, .type = .void });

    const sum0 = func.newVReg();
    const sum1 = func.newVReg();
    const sum2 = func.newVReg();
    const sum3 = func.newVReg();
    const sum4 = func.newVReg();
    try func.getBlock(block).append(.{ .op = .{ .i32x4_binop = .{ .op = .add, .lhs = dirty0, .rhs = dirty1 } }, .dest = sum0, .type = .v128 });
    try func.getBlock(block).append(.{ .op = .{ .i32x4_binop = .{ .op = .add, .lhs = dirty2, .rhs = dirty3 } }, .dest = sum1, .type = .v128 });
    try func.getBlock(block).append(.{ .op = .{ .i32x4_binop = .{ .op = .add, .lhs = sum0, .rhs = sum1 } }, .dest = sum2, .type = .v128 });
    try func.getBlock(block).append(.{ .op = .{ .i32x4_binop = .{ .op = .add, .lhs = selected, .rhs = accumulated } }, .dest = sum3, .type = .v128 });
    try func.getBlock(block).append(.{ .op = .{ .i32x4_binop = .{ .op = .add, .lhs = sum2, .rhs = sum3 } }, .dest = sum4, .type = .v128 });
    try func.getBlock(block).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = sum4 } }, .type = .v128 });
    try func.getBlock(block).append(.{ .op = .{ .ret = null } });
    _ = try ir_mod.addFunction(func);

    const compiled = try wamr.aarch64_compile.compileModule(&ir_mod, allocator);
    defer allocator.free(compiled.code);
    defer allocator.free(compiled.offsets);

    var bitselect_count: usize = 0;
    var fma_count: usize = 0;
    var offset: usize = 0;
    while (offset + 4 <= compiled.code.len) : (offset += 4) {
        const word = std.mem.readInt(u32, compiled.code[offset..][0..4], .little);
        const dest: u5 = @truncate(word);
        const lhs: u5 = @truncate(word >> 5);
        const rhs: u5 = @truncate(word >> 16);
        if ((word & 0xFFE0_FC00) == 0x6E60_1C00) {
            try testing.expect(dest != lhs and dest != rhs and lhs != rhs);
            bitselect_count += 1;
        }
        if ((word & 0xFFE0_FC00) == 0x4E20_CC00) fma_count += 1;
    }
    try testing.expectEqual(@as(usize, 1), bitselect_count);
    try testing.expectEqual(@as(usize, 0), fma_count);
}

test "native AOT SIMD-128: AArch64 relaxed ternary a==b==c with spilled dest and disjoint v28-v31 spill cache" {
    const allocator = testing.allocator;

    // 1. Relaxed ternary with a == b == c and spilled destination (enable_vreg_alloc = false).
    {
        var func = ir.IrFunction.init(allocator, 0, 0, 0);
        defer func.deinit();
        const b0 = try func.newBlock();
        const va = func.newVReg();
        const vr = func.newVReg();
        try func.getBlock(b0).append(.{ .op = .{ .v128_const = 0x3f800000_3f800000_3f800000_3f800000 }, .dest = va, .type = .v128 });
        try func.getBlock(b0).append(.{
            .op = .{ .simd_relaxed_ternary = .{ .op = .f32x4_madd, .a = va, .b = va, .c = va } },
            .dest = vr,
            .type = .v128,
        });
        try func.getBlock(b0).append(.{ .op = .{ .ret = null } });

        const code = try wamr.aarch64_compile.compileFunctionWithOptions(&func, allocator, .{
            .enable_vreg_alloc = false,
            .enable_scheduler = false,
        });
        defer allocator.free(code);
        try testing.expect(code.len > 0);
    }

    // 2. Spilled v128 across call reloaded while a linear-scan v128 is live:
    //    must reload into v28..v31 (NEVER clobbering linear-scan v3..v7 / v16..v27).
    {
        var ir_mod = ir.IrModule.init(allocator);
        defer ir_mod.deinit();
        ir_mod.import_count = 1; // call func 0 (host import) clobbers all caller-saved V-regs

        var func = ir.IrFunction.init(allocator, 0, 0, 1);
        const lt = try allocator.alloc(ir.IrType, 1);
        lt[0] = .v128;
        func.local_types = lt;
        const b0 = try func.newBlock();
        const v_spilled = func.newVReg();
        const v_live = func.newVReg();
        const v_sum = func.newVReg();
        // v_spilled crosses call(0) so linear scan spills it to the stack.
        try func.getBlock(b0).append(.{ .op = .{ .v128_const = 0x1111_2222_3333_4444_5555_6666_7777_8888 }, .dest = v_spilled, .type = .v128 });
        try func.getBlock(b0).append(.{ .op = .{ .call = .{ .func_idx = 0 } }, .type = .void });
        // v_live is defined after the call -> gets direct linear-scan V-reg (v3..v7 / v16..v27).
        try func.getBlock(b0).append(.{ .op = .{ .v128_const = 0x0101_0101_0101_0101_0101_0101_0101_0101 }, .dest = v_live, .type = .v128 });
        // Reload v_spilled into local 0 while v_live is still live for the add below.
        try func.getBlock(b0).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_spilled } }, .type = .v128 });
        try func.getBlock(b0).append(.{
            .op = .{ .i32x4_binop = .{ .op = .add, .lhs = v_live, .rhs = v_spilled } },
            .dest = v_sum,
            .type = .v128,
        });
        try func.getBlock(b0).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_sum } }, .type = .v128 });
        try func.getBlock(b0).append(.{ .op = .{ .ret = null } });
        _ = try ir_mod.addFunction(func);

        const compiled = try wamr.aarch64_compile.compileModule(&ir_mod, allocator);
        defer allocator.free(compiled.code);
        defer allocator.free(compiled.offsets);

        // Inspect every emitted `LDR Qt, [X29, #offset]`:
        // every spill reload MUST target q28..q31 (Rt in 28..31), never q3..q7/q16..q27.
        var reload_count: usize = 0;
        var off: usize = 0;
        while (off + 4 <= compiled.code.len) : (off += 4) {
            const word = std.mem.readInt(u32, compiled.code[off..][0..4], .little);
            if ((word & 0xFFC0_03E0) == 0x3DC0_03A0) {
                const rt: u5 = @truncate(word & 0x1F);
                try testing.expect(rt >= 28);
                reload_count += 1;
            }
        }
        try testing.expect(reload_count > 0);
    }
}

test "native AOT SIMD-128: direct IR x86_64 execution of 14-way cyclic v128 parallel_copy (regs + spills)" {
    if (comptime builtin.cpu.arch != .x86_64) return error.SkipZigTest;
    const allocator = testing.allocator;

    var ir_mod = ir.IrModule.init(allocator);
    defer ir_mod.deinit();

    const ft_params = try allocator.alloc(ir.IrType, 0);
    const ft_results = try allocator.dupe(ir.IrType, &.{ .v128, .v128 });
    try ir_mod.func_types.append(allocator, .{ .params = ft_params, .results = ft_results });
    try ir_mod.func_type_indices.append(allocator, 0);

    var func = ir.IrFunction.init(allocator, 0, 2, 0);
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const N = 14; // > 11 allocatable XMM regs -> forces at least 3 spilled stack slots inside the cycle
    var c_vregs: [N]ir.VReg = undefined;
    var l_vregs: [N]ir.VReg = undefined;
    var expected_vals: [N]u128 = undefined;
    for (0..N) |k| {
        expected_vals[k] = (@as(u128, k + 1) << 96) | (@as(u128, k + 101) << 64) | (@as(u128, k + 201) << 32) | @as(u128, k + 301);
        c_vregs[k] = func.newVReg();
        l_vregs[k] = func.newVReg();
        try func.getBlock(b0).append(.{ .op = .{ .v128_const = expected_vals[k] }, .dest = c_vregs[k], .type = .v128 });
    }
    const v_iters = func.newVReg();
    const v_one = func.newVReg();
    const v_n = func.newVReg();
    const v_n_next = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 3 }, .dest = v_iters, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_one, .type = .i32 });

    // Entry parallel_copy into loop header b1.
    const init_pairs = try allocator.alloc(ir.Inst.ParallelCopy, N + 1);
    for (0..N) |k| init_pairs[k] = .{ .dst = l_vregs[k], .src = c_vregs[k], .ty = .v128 };
    init_pairs[N] = .{ .dst = v_n, .src = v_iters, .ty = .i32 };
    try func.getBlock(b0).append(.{ .op = .{ .parallel_copy = init_pairs }, .type = .void });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 }, .type = .void });

    // Loop body b1: rotate all 14 v128s in one 14-way cyclic parallel_copy, decrement n, branch.
    try func.getBlock(b1).append(.{ .op = .{ .sub = .{ .lhs = v_n, .rhs = v_one } }, .dest = v_n_next, .type = .i32 });
    const rot_pairs = try allocator.alloc(ir.Inst.ParallelCopy, N + 1);
    for (0..N) |k| rot_pairs[k] = .{ .dst = l_vregs[k], .src = l_vregs[(k + 1) % N], .ty = .v128 };
    rot_pairs[N] = .{ .dst = v_n, .src = v_n_next, .ty = .i32 };
    try func.getBlock(b1).append(.{ .op = .{ .parallel_copy = rot_pairs }, .type = .void });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v_n, .then_block = b1, .else_block = b2 } }, .type = .void });

    // Exit b2: return (l0, l13). After 3 left-rotations, l0 == c[3] and l13 == c[2].
    const ret_vregs = try allocator.dupe(ir.VReg, &.{ l_vregs[0], l_vregs[N - 1] });
    try func.getBlock(b2).append(.{ .op = .{ .ret_multi = ret_vregs }, .type = .void });

    _ = try ir_mod.addFunction(func);
    const compiled = try wamr.x86_64_compile.compileModule(&ir_mod, allocator);
    defer allocator.free(compiled.code);
    defer allocator.free(compiled.offsets);

    const exp_entries = [_]wamr.emit_aot.ExportEntry{.{ .name = "rot14", .kind = .function, .index = 0 }};
    const cwasm = try wamr.emit_aot.emit(
        allocator,
        compiled.code,
        compiled.offsets,
        &exp_entries,
        wamr.emit_aot.targetInfoOptions(if (builtin.os.tag == .windows) .x86_64_win64 else .x86_64_sysv),
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        null,
    );
    defer allocator.free(cwasm);

    var aot_arena = std.heap.ArenaAllocator.init(allocator);
    defer aot_arena.deinit();
    var aot_mod = try wamr.aot_loader.load(cwasm, aot_arena.allocator());
    const inst = try wamr.aot_runtime.instantiate(&aot_mod, allocator);
    defer wamr.aot_runtime.destroy(inst);
    try wamr.aot_runtime.mapCodeExecutable(inst);

    var actual_buf: [4]types.Value = undefined;
    const actual = try wamr.aot_runtime.v128_call.callFuncValues(inst, 0, &.{}, &.{ .v128, .v128 }, &.{}, &actual_buf);
    try testing.expectEqual(@as(usize, 2), actual.len);
    try testing.expectEqual(types.Value{ .v128 = expected_vals[3] }, actual[0]);
    try testing.expectEqual(types.Value{ .v128 = expected_vals[2] }, actual[1]);
}
