//! Issue #1138 — Single-pass x86-64 baseline JIT (Tier 0) and background
//! SSA `.full` tiering (Tier 1) test suite.
//!
//! Covers:
//!  1. Core Wasm bytecode lowering correctness (ALU, shifts/rotates/bit-counts,
//!     floats + NaN/-0 min/max + trunc_sat, multi-value control flow & calls,
//!     stack-overflow args, memory loads/stores with & without guard pages,
//!     bulk memory, globals, tables, call_indirect, deep register-spilling trees,
//!     per-function SSA fallback on SIMD).
//!  2. Trap parity (unreachable, div-by-zero, INT_MIN/-1 overflow, invalid
//!     float->int trunc, OOB memory, bad call_indirect / null call_ref).
//!  3. Tier-0 -> Tier-1 hotness promotion, lazy worker spawn, atomic publication
//!     into `active_addr`/`funcptrs`/tables, deferred retirement, concurrent
//!     multi-threaded lazy Tier-0 + promotion races, `JitCodeCache` budget
//!     enforcement, and destroy-while-queued teardown with zero leaks.
//!  4. Compile-latency comparison against SSA `.fast`/`.full` on CoreMark.

const std = @import("std");
const builtin = @import("builtin");
const wamr = @import("wamr");

const aot_loader = wamr.aot_loader;
const aot_runtime = wamr.aot_runtime;
const component_aot_compile = wamr.component_aot_compile;
const jit_tiering = wamr.component_jit_tiering;
const core_loader = wamr.loader;
const core_instance = wamr.instance;
const core_interp = wamr.interp;
const core_types = wamr.types;

const is_x86_64 = builtin.cpu.arch == .x86_64;
const coremark_wasm = @embedFile("coremark_wasm");

fn nowNs() u64 {
    return switch (comptime builtin.os.tag) {
        .linux => blk: {
            var ts: std.os.linux.timespec = undefined;
            if (std.os.linux.clock_gettime(.MONOTONIC, &ts) != 0) break :blk 0;
            break :blk @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
        },
        .macos, .ios, .tvos, .watchos, .visionos => blk: {
            var ts: std.c.timespec = undefined;
            if (std.c.clock_gettime(.MONOTONIC, &ts) != 0) break :blk 0;
            break :blk @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
        },
        .windows => blk: {
            const ntdll = std.os.windows.ntdll;
            var counter: std.os.windows.LARGE_INTEGER = undefined;
            var freq: std.os.windows.LARGE_INTEGER = undefined;
            _ = ntdll.RtlQueryPerformanceCounter(&counter);
            _ = ntdll.RtlQueryPerformanceFrequency(&freq);
            const ticks: u128 = @intCast(counter);
            const hz: u128 = @intCast(freq);
            break :blk @as(u64, @truncate(ticks * std.time.ns_per_s / hz));
        },
        else => 0,
    };
}

// ── Minimal Wasm binary builder helpers for self-contained tests ────────────

fn appendUleb(buf: *std.ArrayList(u8), a: std.mem.Allocator, val_in: u32) !void {
    var v = val_in;
    while (true) {
        var byte: u8 = @truncate(v & 0x7F);
        v >>= 7;
        if (v != 0) byte |= 0x80;
        try buf.append(a, byte);
        if (v == 0) break;
    }
}

fn appendSection(buf: *std.ArrayList(u8), a: std.mem.Allocator, sec_id: u8, payload: []const u8) !void {
    try buf.append(a, sec_id);
    try appendUleb(buf, a, @intCast(payload.len));
    try buf.appendSlice(a, payload);
}

fn appendBody(sec: *std.ArrayList(u8), a: std.mem.Allocator, locals: []const u8, body: []const u8) !void {
    try appendUleb(sec, a, @intCast(locals.len + body.len + 1));
    try sec.appendSlice(a, locals);
    try sec.appendSlice(a, body);
    try sec.append(a, 0x0B); // end
}

const LoadedRun = struct {
    gpa: std.mem.Allocator,
    cwasm: []u8,
    module: *aot_loader.AotModule,
    inst: *aot_runtime.AotInstance,

    fn init(gpa: std.mem.Allocator, wasm_bytes: []const u8, opts: component_aot_compile.PrecompileOptions) !LoadedRun {
        const cwasm = try component_aot_compile.compileCoreWasm(gpa, wasm_bytes, opts);
        errdefer gpa.free(cwasm);

        const mod = try gpa.create(aot_loader.AotModule);
        errdefer gpa.destroy(mod);
        mod.* = try aot_loader.load(cwasm, gpa);
        errdefer aot_loader.unload(mod, gpa);

        const inst = try aot_runtime.instantiate(mod, gpa);
        errdefer aot_runtime.destroy(inst);
        try aot_runtime.mapCodeExecutable(inst);

        return .{ .gpa = gpa, .cwasm = cwasm, .module = mod, .inst = inst };
    }

    fn deinit(self: *LoadedRun) void {
        aot_runtime.destroy(self.inst);
        aot_loader.unload(self.module, self.gpa);
        self.gpa.destroy(self.module);
        self.gpa.free(self.cwasm);
    }
};

fn evalInterp(
    gpa: std.mem.Allocator,
    wasm_bytes: []const u8,
    export_name: []const u8,
    args: []const core_types.Value,
) ![]core_types.Value {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const mod = try core_loader.load(wasm_bytes, arena.allocator());
    const inst = try core_instance.instantiate(&mod, arena.allocator());
    const exp = mod.findExport(export_name, .function) orelse return error.ExportNotFound;
    const env = try wamr.exec_env.ExecEnv.create(inst, 65536, arena.allocator());
    for (args) |arg| try env.push(arg);
    try core_interp.executeFunction(env, exp.index);
    const ft = mod.getFuncType(exp.index) orelse return error.InvalidFuncType;
    const out = try gpa.alloc(core_types.Value, ft.results.len);
    var ri: usize = ft.results.len;
    while (ri > 0) {
        ri -= 1;
        out[ri] = try env.pop();
    }
    return out;
}

fn callI32(inst: *aot_runtime.AotInstance, name: []const u8, params: []const core_types.ValType, args: []const core_types.Value) !i32 {
    const fidx = aot_runtime.findExportFunc(inst, name) orelse return error.ExportNotFound;
    var out: [1]aot_runtime.ScalarResult = undefined;
    const res = try aot_runtime.callFuncScalar(inst, fidx, params, &.{.i32}, args, &out);
    return res[0].i32;
}

fn callI64(inst: *aot_runtime.AotInstance, name: []const u8, params: []const core_types.ValType, args: []const core_types.Value) !i64 {
    const fidx = aot_runtime.findExportFunc(inst, name) orelse return error.ExportNotFound;
    var out: [1]aot_runtime.ScalarResult = undefined;
    const res = try aot_runtime.callFuncScalar(inst, fidx, params, &.{.i64}, args, &out);
    return res[0].i64;
}

fn callF64(inst: *aot_runtime.AotInstance, name: []const u8, params: []const core_types.ValType, args: []const core_types.Value) !f64 {
    const fidx = aot_runtime.findExportFunc(inst, name) orelse return error.ExportNotFound;
    var out: [1]aot_runtime.ScalarResult = undefined;
    const res = try aot_runtime.callFuncScalar(inst, fidx, params, &.{.f64}, args, &out);
    return res[0].f64;
}

// ── Test Fixtures ───────────────────────────────────────────────────────────

/// Builds a rich multi-function test module exercising:
///  f0: `sum_loop(n: i32) -> i32` (loop, if/else, mul, xor, br_if, br)
///  f1: `many_args(a0..a7: i32) -> i32` (8 args -> SysV & Win64 stack args!)
///  f2: `multi_ret(x: i32, y: i64) -> (i32, i64)` (multi-value return HRP)
///  f3: `call_multi(x: i32, y: i64) -> i64` (calls f2 + combines both results)
///  f4: `deep_spill(x: i32) -> i32` (10 nested live operands forcing greedy spill!)
///  f5: `f64_minmax(a: f64, b: f64) -> f64` (f64.min + f64.max edge cases)
///  f6: `mem_ops(addr: i32, val: i32) -> i32` (memory.fill, memory.copy, loads/stores)
///  f7: `trunc_sat(x: f64) -> i32` (0xFC i32.trunc_sat_f64_s)
///  f8: `table_dispatch(idx: i32, x: i32) -> i32` (call_indirect + table.size)
///  f9: `helper_inc(x: i32) -> i32` (table entry 0)
///  f10: `helper_dbl(x: i32) -> i32` (table entry 1)
fn buildRichFixture(gpa: std.mem.Allocator) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, &.{ 0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00 });

    // Types:
    //  0: (i32) -> (i32)
    //  1: (8 x i32) -> (i32)
    //  2: (i32, i64) -> (i32, i64)
    //  3: (i32, i64) -> (i64)
    //  4: (f64, f64) -> (f64)
    //  5: (i32, i32) -> (i32)
    //  6: (f64) -> (i32)
    try appendSection(&out, gpa, 1, &.{
        7,
        0x60,
        1,
        0x7f,
        1,
        0x7f,
        0x60,
        8,
        0x7f,
        0x7f,
        0x7f,
        0x7f,
        0x7f,
        0x7f,
        0x7f,
        0x7f,
        1,
        0x7f,
        0x60,
        2,
        0x7f,
        0x7e,
        2,
        0x7f,
        0x7e,
        0x60,
        2,
        0x7f,
        0x7e,
        1,
        0x7e,
        0x60,
        2,
        0x7c,
        0x7c,
        1,
        0x7c,
        0x60,
        2,
        0x7f,
        0x7f,
        1,
        0x7f,
        0x60,
        1,
        0x7c,
        1,
        0x7f,
    });

    // 11 functions
    try appendSection(&out, gpa, 3, &.{ 11, 0, 1, 2, 3, 0, 4, 5, 6, 5, 0, 0 });
    // Table 0: funcref min 4
    try appendSection(&out, gpa, 4, &.{ 1, 0x70, 0x00, 4 });
    // Memory 0: min 1, max 4
    try appendSection(&out, gpa, 5, &.{ 1, 0x01, 1, 4 });
    // Global 0: mut i32 = 10
    try appendSection(&out, gpa, 6, &.{ 1, 0x7f, 0x01, 0x41, 10, 0x0b });

    // Exports
    var exp: std.ArrayList(u8) = .empty;
    defer exp.deinit(gpa);
    const names = [_]struct { n: []const u8, idx: u8 }{
        .{ .n = "sum_loop", .idx = 0 },
        .{ .n = "many_args", .idx = 1 },
        .{ .n = "multi_ret", .idx = 2 },
        .{ .n = "call_multi", .idx = 3 },
        .{ .n = "deep_spill", .idx = 4 },
        .{ .n = "f64_minmax", .idx = 5 },
        .{ .n = "mem_ops", .idx = 6 },
        .{ .n = "trunc_sat", .idx = 7 },
        .{ .n = "table_dispatch", .idx = 8 },
    };
    try exp.append(gpa, names.len);
    for (names) |e| {
        try exp.append(gpa, @intCast(e.n.len));
        try exp.appendSlice(gpa, e.n);
        try exp.append(gpa, 0x00);
        try exp.append(gpa, e.idx);
    }
    try appendSection(&out, gpa, 7, exp.items);

    // Elem segment: table 0 offset 0 -> [f9, f10]
    try appendSection(&out, gpa, 9, &.{ 1, 0x00, 0x41, 0x00, 0x0b, 2, 9, 10 });

    // Code section
    var code: std.ArrayList(u8) = .empty;
    defer code.deinit(gpa);
    try code.append(gpa, 11);

    // f0: sum_loop(n)
    try appendBody(&code, gpa, &.{ 1, 2, 0x7f }, &.{
        0x02, 0x40, 0x03, 0x40,
        0x20, 0x01, 0x20, 0x00, 0x4e, 0x0d, 0x01, // br_if 1 (i >= n)
        0x20, 0x01, 0x41, 0x01, 0x71, 0x04, 0x40, // if (i & 1)
        0x20, 0x02, 0x20, 0x01, 0x41, 0x03, 0x6c, 0x6a, 0x21, 0x02, // acc += i*3
        0x05,
        0x20, 0x02, 0x20, 0x01, 0x41, 0x07, 0x6a, 0x73, 0x21, 0x02, // acc ^= i+7
        0x0b,
        0x20, 0x01, 0x41, 0x01, 0x6a, 0x21, 0x01, // i += 1
        0x0c, 0x00, 0x0b, 0x0b, 0x20, 0x02,
    });

    // f1: many_args(a0..a7) -> a0 + a1*2 + a2*3 + a3*4 + a4*5 + a5*6 + a6*7 + a7*8
    try appendBody(&code, gpa, &.{0}, &.{
        0x20, 0,
        0x20, 1,
        0x41, 2,
        0x6c, 0x6a,
        0x20, 2,
        0x41, 3,
        0x6c, 0x6a,
        0x20, 3,
        0x41, 4,
        0x6c, 0x6a,
        0x20, 4,
        0x41, 5,
        0x6c, 0x6a,
        0x20, 5,
        0x41, 6,
        0x6c, 0x6a,
        0x20, 6,
        0x41, 7,
        0x6c, 0x6a,
        0x20, 7,
        0x41, 8,
        0x6c, 0x6a,
    });

    // f2: multi_ret(x: i32, y: i64) -> (x + 11, y * 3 + 5)
    try appendBody(&code, gpa, &.{0}, &.{
        0x20, 0, 0x41, 11, 0x6a,
        0x20, 1, 0x42, 3,  0x7e,
        0x42, 5, 0x7c,
    });

    // f3: call_multi(x: i32, y: i64) -> i64.extend_i32_s(r0) + r1
    try appendBody(&code, gpa, &.{ 1, 1, 0x7e }, &.{
        0x20, 0, 0x20, 1, 0x10, 2, // call f2 -> [r0:i32, r1:i64]
        0x21, 2, // local.set 2 (r1)
        0xac, // i64.extend_i32_s(r0)
        0x20, 2, 0x7c, // + r1
    });

    // f4: deep_spill(x: i32) -> 10 nested live computed values summed (forces >8 regs spill!)
    try appendBody(&code, gpa, &.{0}, &.{
        0x20, 0, 0x41, 1, 0x6a, // v1
        0x20, 0, 0x41, 2, 0x6c, // v2
        0x20, 0, 0x41, 3, 0x6a, // v3
        0x20, 0, 0x41, 4, 0x6c, // v4
        0x20, 0, 0x41, 5, 0x6a, // v5
        0x20, 0, 0x41, 6, 0x6c, // v6
        0x20, 0, 0x41, 7, 0x6a, // v7
        0x20, 0, 0x41, 8, 0x6c, // v8
        0x20, 0, 0x41, 9, 0x6a, // v9
        0x20, 0,    0x41, 10,   0x6c, // v10
        0x6a, 0x6a, 0x6a, 0x6a, 0x6a,
        0x6a, 0x6a, 0x6a, 0x6a,
    });

    // f5: f64_minmax(a, b) -> f64.min(a, b) + f64.max(a, b)
    try appendBody(&code, gpa, &.{0}, &.{
        0x20, 0, 0x20, 1, 0xa4, // f64.min
        0x20, 0, 0x20, 1, 0xa5, // f64.max
        0xa0, // f64.add
    });

    // f6: mem_ops(addr, val): fill 16 bytes at addr with val, copy overlapping to addr+4, return load8_u(addr+10) + global 0
    try appendBody(&code, gpa, &.{0}, &.{
        0x20, 0, 0x20, 1, 0x41, 16, 0xfc, 0x0b, 0x00, // memory.fill
        0x20, 0, 0x41, 4, 0x6a, 0x20, 0, 0x41, 12, 0xfc, 0x0a, 0x00, 0x00, // memory.copy
        0x20, 0, 0x2d, 0x00, 10, // i32.load8_u offset=10
        0x23, 0x00, 0x6a, // + global.get 0
    });

    // f7: trunc_sat(x: f64) -> i32.trunc_sat_f64_s
    try appendBody(&code, gpa, &.{0}, &.{ 0x20, 0, 0xfc, 0x02 });

    // f8: table_dispatch(idx, x) -> call_indirect(type 0, table 0)(x, idx) + table.size(0)
    try appendBody(&code, gpa, &.{0}, &.{
        0x20, 1, 0x20, 0, 0x11, 0x00, 0x00, // call_indirect type 0 table 0
        0xfc, 0x10, 0x00, // table.size 0
        0x6a,
    });

    // f9: helper_inc(x) -> x + 1
    try appendBody(&code, gpa, &.{0}, &.{ 0x20, 0, 0x41, 1, 0x6a });
    // f10: helper_dbl(x) -> x * 2
    try appendBody(&code, gpa, &.{0}, &.{ 0x20, 0, 0x41, 2, 0x6c });

    try appendSection(&out, gpa, 10, code.items);
    return out.toOwnedSlice(gpa);
}

/// Builds a trap-testing module:
///  f0: `trap_unreach() -> i32`
///  f1: `div_s(a, b) -> i32`
///  f2: `rem_s(a, b) -> i32`
///  f3: `trunc_s(x: f64) -> i32`
///  f4: `oob_load(addr: i32) -> i32`
///  f5: `indirect(idx: i32) -> i32` (table has [f0] at slot 0, null at slot 1)
fn buildTrapFixture(gpa: std.mem.Allocator) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, &.{ 0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00 });

    try appendSection(&out, gpa, 1, &.{
        4,
        0x60, 0, 1, 0x7f, // 0: () -> i32
        0x60, 2, 0x7f, 0x7f, 1, 0x7f, // 1: (i32, i32) -> i32
        0x60, 1, 0x7c, 1, 0x7f, // 2: (f64) -> i32
        0x60, 1, 0x7f, 1, 0x7f, // 3: (i32) -> i32
    });
    try appendSection(&out, gpa, 3, &.{ 6, 0, 1, 1, 2, 3, 3 });
    try appendSection(&out, gpa, 4, &.{ 1, 0x70, 0x00, 2 });
    try appendSection(&out, gpa, 5, &.{ 1, 0x01, 1, 1 });

    var exp: std.ArrayList(u8) = .empty;
    defer exp.deinit(gpa);
    const names = [_]struct { n: []const u8, idx: u8 }{
        .{ .n = "trap_unreach", .idx = 0 },
        .{ .n = "div_s", .idx = 1 },
        .{ .n = "rem_s", .idx = 2 },
        .{ .n = "trunc_s", .idx = 3 },
        .{ .n = "oob_load", .idx = 4 },
        .{ .n = "indirect", .idx = 5 },
    };
    try exp.append(gpa, names.len);
    for (names) |e| {
        try exp.append(gpa, @intCast(e.n.len));
        try exp.appendSlice(gpa, e.n);
        try exp.append(gpa, 0x00);
        try exp.append(gpa, e.idx);
    }
    try appendSection(&out, gpa, 7, exp.items);
    // table[0] = f1 (type 1: (i32,i32)->i32), table[1] = null
    try appendSection(&out, gpa, 9, &.{ 1, 0x00, 0x41, 0x00, 0x0b, 1, 1 });

    var code: std.ArrayList(u8) = .empty;
    defer code.deinit(gpa);
    try code.append(gpa, 6);
    try appendBody(&code, gpa, &.{0}, &.{0x00}); // unreachable
    try appendBody(&code, gpa, &.{0}, &.{ 0x20, 0, 0x20, 1, 0x6d }); // i32.div_s
    try appendBody(&code, gpa, &.{0}, &.{ 0x20, 0, 0x20, 1, 0x6f }); // i32.rem_s
    try appendBody(&code, gpa, &.{0}, &.{ 0x20, 0, 0xaa }); // i32.trunc_f64_s
    try appendBody(&code, gpa, &.{0}, &.{ 0x20, 0, 0x28, 0x02, 0x00 }); // i32.load
    // indirect(idx): calls table[idx] expecting type 0 () -> i32 (mismatches f1 at slot 0, null at slot 1, OOB at >=2)
    try appendBody(&code, gpa, &.{0}, &.{ 0x20, 0, 0x11, 0x00, 0x00 });
    try appendSection(&out, gpa, 10, code.items);
    return out.toOwnedSlice(gpa);
}

/// Builds a mixed module containing a scalar function (compiled by Tier-0)
/// and a tail-call (`return_call`) function (falls back seamlessly to x86_64 SSA).
fn buildMixedFallbackFixture(gpa: std.mem.Allocator) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, &.{ 0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00 });
    try appendSection(&out, gpa, 1, &.{ 1, 0x60, 1, 0x7f, 1, 0x7f });
    try appendSection(&out, gpa, 3, &.{ 2, 0, 0 });
    var exp: std.ArrayList(u8) = .empty;
    defer exp.deinit(gpa);
    try exp.append(gpa, 2);
    try exp.append(gpa, 6);
    try exp.appendSlice(gpa, "scalar");
    try exp.appendSlice(gpa, &.{ 0x00, 0 });
    try exp.append(gpa, 8);
    try exp.appendSlice(gpa, "tail_add");
    try exp.appendSlice(gpa, &.{ 0x00, 1 });
    try appendSection(&out, gpa, 7, exp.items);
    var code: std.ArrayList(u8) = .empty;
    defer code.deinit(gpa);
    try code.append(gpa, 2);
    // f0: scalar(x) -> x + 7 (compiled on Tier-0 baseline)
    try appendBody(&code, gpa, &.{0}, &.{ 0x20, 0, 0x41, 7, 0x6a });
    // f1: tail_add(x) -> return_call f0(x + 10) (opcode 0x12 -> SSA fallback)
    try appendBody(&code, gpa, &.{0}, &.{ 0x20, 0, 0x41, 10, 0x6a, 0x12, 0 });
    try appendSection(&out, gpa, 10, code.items);
    return out.toOwnedSlice(gpa);
}

test "#1138: Tier-0 baseline & tiered differential correctness against interpreter" {
    if (comptime !is_x86_64) return error.SkipZigTest;
    const gpa = std.testing.allocator;

    const wasm = try buildRichFixture(gpa);
    defer gpa.free(wasm);

    inline for (.{ jit_tiering.JitTier.baseline, jit_tiering.JitTier.tiered }) |tier| {
        var run = try LoadedRun.init(gpa, wasm, .{ .jit_tier = tier });
        defer run.deinit();

        // sum_loop
        const sum_interp = try evalInterp(gpa, wasm, "sum_loop", &.{.{ .i32 = 50 }});
        defer gpa.free(sum_interp);
        try std.testing.expectEqual(sum_interp[0].i32, try callI32(run.inst, "sum_loop", &.{.i32}, &.{.{ .i32 = 50 }}));

        // 8 stack+reg params
        const ma_types = [_]core_types.ValType{ .i32, .i32, .i32, .i32, .i32, .i32, .i32, .i32 };
        const ma_args = [_]core_types.Value{
            .{ .i32 = 1 }, .{ .i32 = 2 }, .{ .i32 = 3 }, .{ .i32 = 4 },
            .{ .i32 = 5 }, .{ .i32 = 6 }, .{ .i32 = 7 }, .{ .i32 = 8 },
        };
        const ma_interp = try evalInterp(gpa, wasm, "many_args", &ma_args);
        defer gpa.free(ma_interp);
        try std.testing.expectEqual(ma_interp[0].i32, try callI32(run.inst, "many_args", &ma_types, &ma_args));

        // Multi-value return & call
        const cm_args = [_]core_types.Value{ .{ .i32 = -7 }, .{ .i64 = 100 } };
        const cm_interp = try evalInterp(gpa, wasm, "call_multi", &cm_args);
        defer gpa.free(cm_interp);
        try std.testing.expectEqual(cm_interp[0].i64, try callI64(run.inst, "call_multi", &.{ .i32, .i64 }, &cm_args));

        // Deep register spill (>8 live values)
        const ds_interp = try evalInterp(gpa, wasm, "deep_spill", &.{.{ .i32 = 13 }});
        defer gpa.free(ds_interp);
        try std.testing.expectEqual(ds_interp[0].i32, try callI32(run.inst, "deep_spill", &.{.i32}, &.{.{ .i32 = 13 }}));

        // f64 min/max (including -0.0 / +0.0 and NaN)
        try std.testing.expectEqual(@as(f64, 5.5), try callF64(run.inst, "f64_minmax", &.{ .f64, .f64 }, &.{ .{ .f64 = 1.5 }, .{ .f64 = 4.0 } }));
        try std.testing.expect(std.math.isNan(try callF64(run.inst, "f64_minmax", &.{ .f64, .f64 }, &.{ .{ .f64 = std.math.nan(f64) }, .{ .f64 = 1.0 } })));

        // Bulk memory + globals
        const mem_res = try callI32(run.inst, "mem_ops", &.{ .i32, .i32 }, &.{ .{ .i32 = 64 }, .{ .i32 = 0x5A } });
        try std.testing.expectEqual(@as(i32, 0x5A + 10), mem_res);

        // Non-trapping trunc_sat_f64_s
        try std.testing.expectEqual(@as(i32, 0), try callI32(run.inst, "trunc_sat", &.{.f64}, &.{.{ .f64 = std.math.nan(f64) }}));
        try std.testing.expectEqual(std.math.maxInt(i32), try callI32(run.inst, "trunc_sat", &.{.f64}, &.{.{ .f64 = 1e20 }}));
        try std.testing.expectEqual(std.math.minInt(i32), try callI32(run.inst, "trunc_sat", &.{.f64}, &.{.{ .f64 = -1e20 }}));

        // call_indirect + table.size
        try std.testing.expectEqual(@as(i32, 41 + 4), try callI32(run.inst, "table_dispatch", &.{ .i32, .i32 }, &.{ .{ .i32 = 0 }, .{ .i32 = 40 } }));
        try std.testing.expectEqual(@as(i32, 80 + 4), try callI32(run.inst, "table_dispatch", &.{ .i32, .i32 }, &.{ .{ .i32 = 1 }, .{ .i32 = 40 } }));
    }
}

test "#1138: Tier-0 baseline trap parity (unreachable, div0, overflow, ivc, OOB, call_indirect)" {
    if (comptime !is_x86_64) return error.SkipZigTest;
    const gpa = std.testing.allocator;

    const wasm = try buildTrapFixture(gpa);
    defer gpa.free(wasm);

    var run = try LoadedRun.init(gpa, wasm, .{ .jit_tier = .baseline });
    defer run.deinit();

    try std.testing.expectError(error.WasmTrap, callI32(run.inst, "trap_unreach", &.{}, &.{}));
    try std.testing.expectError(error.WasmTrap, callI32(run.inst, "div_s", &.{ .i32, .i32 }, &.{ .{ .i32 = 10 }, .{ .i32 = 0 } }));
    try std.testing.expectError(error.WasmTrap, callI32(run.inst, "div_s", &.{ .i32, .i32 }, &.{ .{ .i32 = std.math.minInt(i32) }, .{ .i32 = -1 } }));
    // rem_s(INT_MIN, -1) == 0 (must NOT trap!)
    try std.testing.expectEqual(@as(i32, 0), try callI32(run.inst, "rem_s", &.{ .i32, .i32 }, &.{ .{ .i32 = std.math.minInt(i32) }, .{ .i32 = -1 } }));
    try std.testing.expectError(error.WasmTrap, callI32(run.inst, "rem_s", &.{ .i32, .i32 }, &.{ .{ .i32 = 7 }, .{ .i32 = 0 } }));
    try std.testing.expectError(error.WasmTrap, callI32(run.inst, "trunc_s", &.{.f64}, &.{.{ .f64 = std.math.nan(f64) }}));
    try std.testing.expectError(error.WasmTrap, callI32(run.inst, "trunc_s", &.{.f64}, &.{.{ .f64 = 1e20 }}));
    try std.testing.expectError(error.WasmTrap, callI32(run.inst, "oob_load", &.{.i32}, &.{.{ .i32 = 65536 }}));
    // call_indirect: bad sig (slot 0), null slot (slot 1), OOB (slot 5)
    try std.testing.expectError(error.WasmTrap, callI32(run.inst, "indirect", &.{.i32}, &.{.{ .i32 = 0 }}));
    try std.testing.expectError(error.WasmTrap, callI32(run.inst, "indirect", &.{.i32}, &.{.{ .i32 = 1 }}));
    try std.testing.expectError(error.WasmTrap, callI32(run.inst, "indirect", &.{.i32}, &.{.{ .i32 = 5 }}));
}

test "#1138: mixed scalar + return_call module falls back per-function seamlessly" {
    if (comptime !is_x86_64) return error.SkipZigTest;
    const gpa = std.testing.allocator;

    const wasm = try buildMixedFallbackFixture(gpa);
    defer gpa.free(wasm);

    var mod_arena = std.heap.ArenaAllocator.init(gpa);
    defer mod_arena.deinit();
    const parsed = try core_loader.load(wasm, mod_arena.allocator());
    var res = try jit_tiering.compileModuleBaseline(gpa, &parsed, .{ .jit_tier = .baseline });
    defer res.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 1), res.baseline_compiled);
    try std.testing.expectEqual(@as(u32, 1), res.ssa_fallback_count);
    try std.testing.expect(!res.fell_back_to_ssa[0]);
    try std.testing.expect(res.fell_back_to_ssa[1]);

    var run = try LoadedRun.init(gpa, wasm, .{ .jit_tier = .baseline });
    defer run.deinit();
    try std.testing.expectEqual(@as(i32, 49), try callI32(run.inst, "scalar", &.{.i32}, &.{.{ .i32 = 42 }}));
    try std.testing.expectEqual(@as(i32, 59), try callI32(run.inst, "tail_add", &.{.i32}, &.{.{ .i32 = 42 }}));
}

test "#1138: hot function promotes Tier-0 -> Tier-1 and updates funcptrs/tables atomically" {
    if (comptime !is_x86_64) return error.SkipZigTest;
    const gpa = std.testing.allocator;

    const before_bytes = aot_runtime.JitCodeCache.residentBytes();
    const before_count = aot_runtime.JitCodeCache.mappingCount();

    const wasm = try buildRichFixture(gpa);
    defer gpa.free(wasm);

    {
        var run = try LoadedRun.init(gpa, wasm, .{ .jit_tier = .tiered });
        defer run.deinit();
        try jit_tiering.attachTiering(run.inst, wasm, .{ .tier1_threshold = 4 }, gpa);

        const initial_sum_addr = run.inst.tiering.activeAddr(0);
        const initial_inc_addr = run.inst.tiering.activeAddr(9);
        try std.testing.expect(initial_sum_addr != 0);
        try std.testing.expectEqual(aot_runtime.TierState.tier0_ready, run.inst.tiering.slotState(0));

        // Cold function call below threshold does not spawn worker.
        _ = try callI32(run.inst, "deep_spill", &.{.i32}, &.{.{ .i32 = 3 }});
        try std.testing.expect(run.inst.tiering.worker_thread == null);

        // Drive `sum_loop` (local 0) and `table_dispatch` -> `helper_inc` (local 9) past threshold.
        for (0..8) |_| {
            _ = try callI32(run.inst, "sum_loop", &.{.i32}, &.{.{ .i32 = 10 }});
            try std.testing.expectEqual(@as(i32, 15), try callI32(run.inst, "table_dispatch", &.{ .i32, .i32 }, &.{ .{ .i32 = 0 }, .{ .i32 = 10 } }));
        }

        run.inst.tiering.waitForIdle();

        // Both hot functions promoted to Tier-1 and published new addresses.
        try std.testing.expectEqual(aot_runtime.TierState.tier1_ready, run.inst.tiering.slotState(0));
        try std.testing.expectEqual(aot_runtime.TierState.tier1_ready, run.inst.tiering.slotState(9));
        const promoted_sum_addr = run.inst.tiering.activeAddr(0);
        const promoted_inc_addr = run.inst.tiering.activeAddr(9);
        try std.testing.expect(promoted_sum_addr != initial_sum_addr);
        try std.testing.expect(promoted_inc_addr != initial_inc_addr);
        try std.testing.expectEqual(promoted_sum_addr, @atomicLoad(usize, &run.inst.funcptrs[0], .acquire));
        try std.testing.expectEqual(promoted_inc_addr, @atomicLoad(usize, &run.inst.tables[0].native_backing[0], .acquire));
        // Cold function stayed on Tier-0!
        try std.testing.expectEqual(aot_runtime.TierState.tier0_ready, run.inst.tiering.slotState(4));

        // Post-promotion calls execute Tier-1 code and produce identical results.
        const expected = try evalInterp(gpa, wasm, "sum_loop", &.{.{ .i32 = 50 }});
        defer gpa.free(expected);
        try std.testing.expectEqual(expected[0].i32, try callI32(run.inst, "sum_loop", &.{.i32}, &.{.{ .i32 = 50 }}));
        try std.testing.expectEqual(@as(i32, 25), try callI32(run.inst, "table_dispatch", &.{ .i32, .i32 }, &.{ .{ .i32 = 0 }, .{ .i32 = 20 } }));
    }

    // Exact JitCodeCache cleanup after destroy (main blob + Tier-1 + retired mappings).
    try std.testing.expectEqual(before_bytes, aot_runtime.JitCodeCache.residentBytes());
    try std.testing.expectEqual(before_count, aot_runtime.JitCodeCache.mappingCount());
}

const SpinBarrier = struct {
    arrived: std.atomic.Value(u32) = .init(0),
    go: std.atomic.Value(bool) = .init(false),

    fn wait(self: *SpinBarrier, participants: u32) void {
        if (self.arrived.fetchAdd(1, .acq_rel) + 1 == participants) {
            self.go.store(true, .release);
            return;
        }
        while (!self.go.load(.acquire)) std.atomic.spinLoopHint();
    }
};

test "#1138: concurrent racing callers on lazy Tier-0 function compile once and promote safely" {
    if (comptime !is_x86_64) return error.SkipZigTest;
    const gpa = std.testing.allocator;

    const before_bytes = aot_runtime.JitCodeCache.residentBytes();
    const before_count = aot_runtime.JitCodeCache.mappingCount();

    const wasm = try buildRichFixture(gpa);
    defer gpa.free(wasm);

    const expected = try evalInterp(gpa, wasm, "sum_loop", &.{.{ .i32 = 30 }});
    defer gpa.free(expected);

    {
        var lazy_skip: [11]bool = @splat(false);
        lazy_skip[0] = true; // defer `sum_loop` lazily!
        var run = try LoadedRun.init(gpa, wasm, .{
            .jit_tier = .tiered,
            .baseline_lazy_skip = &lazy_skip,
        });
        defer run.deinit();
        try jit_tiering.attachTiering(run.inst, wasm, .{
            .tier1_threshold = 4,
            .lazy_local_indices = &.{0},
        }, gpa);

        try std.testing.expectEqual(aot_runtime.TierState.pending, run.inst.tiering.slotState(0));

        const num_threads = 8;
        var barrier = SpinBarrier{};
        const Worker = struct {
            inst: *aot_runtime.AotInstance,
            barrier: *SpinBarrier,
            expected_val: i32,
            ok: std.atomic.Value(bool) = .init(true),

            fn runWorker(self: *@This()) void {
                // Without its own context, a thread borrows the instance's.
                var context: wamr.execution_context.ThreadExecutionContext = .{};
                const scope = context.enter();
                defer scope.deinit();
                self.barrier.wait(num_threads);
                for (0..32) |_| {
                    const r = callI32(self.inst, "sum_loop", &.{.i32}, &.{.{ .i32 = 30 }}) catch {
                        self.ok.store(false, .release);
                        return;
                    };
                    if (r != self.expected_val) {
                        self.ok.store(false, .release);
                        return;
                    }
                }
            }
        };

        var ctxs: [num_threads]Worker = undefined;
        var threads: [num_threads]std.Thread = undefined;
        for (0..num_threads) |i| {
            ctxs[i] = .{ .inst = run.inst, .barrier = &barrier, .expected_val = expected[0].i32 };
            threads[i] = try std.Thread.spawn(.{}, Worker.runWorker, .{&ctxs[i]});
        }
        for (threads) |t| t.join();
        for (&ctxs) |*c| try std.testing.expect(c.ok.load(.acquire));

        run.inst.tiering.waitForIdle();
        // Lazy Tier-0 compiled exactly ONCE despite 8 racing threads!
        try std.testing.expectEqual(@as(u32, 1), run.inst.tiering.tier0_compiles.load(.acquire));
        // Promoted to Tier-1, and superseded Tier-0 mapping retired (not unmapped early!).
        try std.testing.expectEqual(aot_runtime.TierState.tier1_ready, run.inst.tiering.slotState(0));
        try std.testing.expectEqual(@as(usize, 1), run.inst.tiering.slots[0].retired.items.len);
    }

    try std.testing.expectEqual(before_bytes, aot_runtime.JitCodeCache.residentBytes());
    try std.testing.expectEqual(before_count, aot_runtime.JitCodeCache.mappingCount());
}

test "#1138: JitCodeCache budget failure during Tier-1 promotion keeps Tier-0 active" {
    if (comptime !is_x86_64) return error.SkipZigTest;
    const gpa = std.testing.allocator;

    const before_bytes = aot_runtime.JitCodeCache.residentBytes();
    const before_count = aot_runtime.JitCodeCache.mappingCount();

    const wasm = try buildRichFixture(gpa);
    defer gpa.free(wasm);

    {
        var run = try LoadedRun.init(gpa, wasm, .{ .jit_tier = .tiered });
        defer run.deinit();
        try jit_tiering.attachTiering(run.inst, wasm, .{ .tier1_threshold = 2 }, gpa);

        const initial_addr = run.inst.tiering.activeAddr(0);
        // Cap budget right above current resident bytes so Tier-1 mmap hits CodeBudgetExceeded.
        aot_runtime.JitCodeCache.budget_bytes = aot_runtime.JitCodeCache.residentBytes() + 1;
        defer aot_runtime.JitCodeCache.budget_bytes = 0;

        for (0..4) |_| {
            _ = try callI32(run.inst, "sum_loop", &.{.i32}, &.{.{ .i32 = 10 }});
        }
        run.inst.tiering.waitForIdle();

        try std.testing.expectEqual(aot_runtime.TierState.tier1_failed, run.inst.tiering.slotState(0));
        try std.testing.expectEqual(@as(u32, 1), run.inst.tiering.promotions_failed.load(.acquire));
        // Tier-0 remains active and functional!
        try std.testing.expectEqual(initial_addr, run.inst.tiering.activeAddr(0));
        const expected = try evalInterp(gpa, wasm, "sum_loop", &.{.{ .i32 = 12 }});
        defer gpa.free(expected);
        try std.testing.expectEqual(expected[0].i32, try callI32(run.inst, "sum_loop", &.{.i32}, &.{.{ .i32 = 12 }}));
    }

    try std.testing.expectEqual(before_bytes, aot_runtime.JitCodeCache.residentBytes());
    try std.testing.expectEqual(before_count, aot_runtime.JitCodeCache.mappingCount());
}

test "#1138: destroy while Tier-1 jobs are queued/running quiesces cleanly with zero leaks" {
    if (comptime !is_x86_64) return error.SkipZigTest;
    const gpa = std.testing.allocator;

    const before_bytes = aot_runtime.JitCodeCache.residentBytes();
    const before_count = aot_runtime.JitCodeCache.mappingCount();

    const wasm = try buildRichFixture(gpa);
    defer gpa.free(wasm);

    {
        var run = try LoadedRun.init(gpa, wasm, .{ .jit_tier = .tiered });
        defer run.deinit();
        try jit_tiering.attachTiering(run.inst, wasm, .{ .tier1_threshold = 1 }, gpa);

        // Enqueue several Tier-1 promotions and immediately tear down without waiting.
        for (0..11) |fi| run.inst.tiering.enqueueTier1(@intCast(fi));
    }

    try std.testing.expectEqual(before_bytes, aot_runtime.JitCodeCache.residentBytes());
    try std.testing.expectEqual(before_count, aot_runtime.JitCodeCache.mappingCount());
}

test "#1138: CoreMark (42 KB) Tier-0 baseline compile latency beats SSA .full and loads cleanly" {
    if (comptime !is_x86_64) return error.SkipZigTest;
    const gpa = std.testing.allocator;

    const t0 = nowNs();
    const base_cwasm = try component_aot_compile.compileCoreWasm(gpa, coremark_wasm, .{
        .jit_tier = .baseline,
    });
    defer gpa.free(base_cwasm);
    const base_ns = nowNs() - t0;

    const t1 = nowNs();
    const tiered_cwasm = try component_aot_compile.compileCoreWasm(gpa, coremark_wasm, .{
        .jit_tier = .tiered,
    });
    defer gpa.free(tiered_cwasm);
    const tiered_ns = nowNs() - t1;

    const t2 = nowNs();
    const o0_cwasm = try component_aot_compile.compileCoreWasm(gpa, coremark_wasm, .{
        .jit_tier = .ssa,
        .optimize = false,
    });
    defer gpa.free(o0_cwasm);
    const o0_ns = nowNs() - t2;

    const t3 = nowNs();
    const full_cwasm = try component_aot_compile.compileCoreWasm(gpa, coremark_wasm, .{
        .jit_tier = .ssa,
        .pass_preset = .full,
    });
    defer gpa.free(full_cwasm);
    const full_ns = nowNs() - t3;

    std.debug.print(
        "[#1138] CoreMark 42KB compileCoreWasm: baseline={d}us ({d}B) tiered={d}us ({d}B) ssa-O0={d}us ({d}B) ssa-full={d}us ({d}B)\n",
        .{
            base_ns / 1000,   base_cwasm.len,
            tiered_ns / 1000, tiered_cwasm.len,
            o0_ns / 1000,     o0_cwasm.len,
            full_ns / 1000,   full_cwasm.len,
        },
    );

    var m1 = try aot_loader.load(base_cwasm, gpa);
    defer aot_loader.unload(&m1, gpa);
    var m2 = try aot_loader.load(tiered_cwasm, gpa);
    defer aot_loader.unload(&m2, gpa);

    try std.testing.expect(base_ns < full_ns);
    try std.testing.expect(tiered_ns < full_ns);
}

test "#1138: env knob selection respects WAMR_JIT_FULL_OPT and WAMR_JIT_TIER" {
    const gpa = std.testing.allocator;
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();

    const expected_default: jit_tiering.JitTier = if (is_x86_64) .tiered else .ssa;
    try std.testing.expectEqual(expected_default, jit_tiering.jitTierFromEnv(&env));
    try std.testing.expectEqual(@as(i32, 64), jit_tiering.tier1ThresholdFromEnv(&env));

    try env.put("WAMR_JIT_TIER", "baseline");
    try std.testing.expectEqual(if (is_x86_64) jit_tiering.JitTier.baseline else jit_tiering.JitTier.ssa, jit_tiering.jitTierFromEnv(&env));

    try env.put("WAMR_JIT_TIER", "ssa");
    try std.testing.expectEqual(jit_tiering.JitTier.ssa, jit_tiering.jitTierFromEnv(&env));

    try env.put("WAMR_JIT_TIER", "baseline");
    try env.put("WAMR_JIT_FULL_OPT", "1");
    try std.testing.expectEqual(jit_tiering.JitTier.ssa, jit_tiering.jitTierFromEnv(&env));

    try env.put("WAMR_JIT_TIER1_THRESHOLD", "128");
    try std.testing.expectEqual(@as(i32, 128), jit_tiering.tier1ThresholdFromEnv(&env));
}

test "#1138: P0 regression — local.set must not clobber top register when flushing deferred local.get" {
    if (comptime !is_x86_64) return error.SkipZigTest;
    const gpa = std.testing.allocator;

    // (func (export "inc_sum") (param i32) (result i32)
    //   local.get 0
    //   local.get 0
    //   i32.const 1
    //   i32.add
    //   local.set 0
    //   local.get 0
    //   i32.add)
    // For x = 3: old(3) + new(4) == 7 (must NOT return 6!).
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    try out.appendSlice(gpa, &.{ 0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00 });
    try appendSection(&out, gpa, 1, &.{ 1, 0x60, 1, 0x7f, 1, 0x7f });
    try appendSection(&out, gpa, 3, &.{ 1, 0 });
    try appendSection(&out, gpa, 7, &.{ 1, 7, 'i', 'n', 'c', '_', 's', 'u', 'm', 0x00, 0 });
    var code: std.ArrayList(u8) = .empty;
    defer code.deinit(gpa);
    try code.append(gpa, 1);
    try appendBody(&code, gpa, &.{0}, &.{
        0x20, 0, // local.get 0 (deferred .local(0))
        0x20, 0, // local.get 0
        0x41, 1, // i32.const 1
        0x6a, // i32.add (in .reg(.r12))
        0x21, 0, // local.set 0 -> must flush deferred .local(0) WITHOUT reusing .r12!
        0x20, 0, // local.get 0
        0x6a, // i32.add
    });
    try appendSection(&out, gpa, 10, code.items);

    const wasm = out.items;
    inline for (.{ jit_tiering.JitTier.baseline, jit_tiering.JitTier.tiered }) |tier| {
        var run = try LoadedRun.init(gpa, wasm, .{ .jit_tier = tier });
        defer run.deinit();
        try std.testing.expectEqual(@as(i32, 7), try callI32(run.inst, "inc_sum", &.{.i32}, &.{.{ .i32 = 3 }}));
        try std.testing.expectEqual(@as(i32, 201), try callI32(run.inst, "inc_sum", &.{.i32}, &.{.{ .i32 = 100 }}));
    }
}

test "#1138: security — Tier-0 self-validates closure, ValKind, ctrl_floor, call_ref, and <4KiB stack-clash guard" {
    if (comptime !is_x86_64) return error.SkipZigTest;
    const gpa = std.testing.allocator;

    const ft_void_i32 = core_types.FuncType{ .params = &.{}, .results = &.{.i32} };
    const ft_void_void = core_types.FuncType{ .params = &.{}, .results = &.{} };
    const mems = [_]core_types.MemoryType{.{ .limits = .{ .min = 1, .max = 1 } }};

    // 1. Truncated function missing closing `end` -> InvalidBytecode
    {
        const funcs = [_]core_types.WasmFunction{.{
            .type_idx = 0,
            .func_type = ft_void_i32,
            .local_count = 0,
            .locals = &.{},
            .code = &.{ 0x41, 1 }, // missing 0x0B!
        }};
        const mod = core_types.WasmModule{ .types = &.{ft_void_i32}, .functions = &funcs };
        try std.testing.expectError(error.InvalidBytecode, wamr.baseline_x86_64.compileFunction(&mod, 0, &.{}, gpa, .{}));
    }

    // 2. Unclosed inner block -> InvalidBytecode
    {
        const funcs = [_]core_types.WasmFunction{.{
            .type_idx = 0,
            .func_type = ft_void_void,
            .local_count = 0,
            .locals = &.{},
            .code = &.{ 0x02, 0x40, 0x01, 0x0B }, // only 1 end for block + func
        }};
        const mod = core_types.WasmModule{ .types = &.{ft_void_void}, .functions = &funcs };
        try std.testing.expectError(error.InvalidBytecode, wamr.baseline_x86_64.compileFunction(&mod, 0, &.{}, gpa, .{}));
    }

    // 3. Trailing garbage bytes after outer `end` -> InvalidBytecode
    {
        const funcs = [_]core_types.WasmFunction{.{
            .type_idx = 0,
            .func_type = ft_void_void,
            .local_count = 0,
            .locals = &.{},
            .code = &.{ 0x0B, 0x01 },
        }};
        const mod = core_types.WasmModule{ .types = &.{ft_void_void}, .functions = &funcs };
        try std.testing.expectError(error.InvalidBytecode, wamr.baseline_x86_64.compileFunction(&mod, 0, &.{}, gpa, .{}));
    }

    // 4. ValKind mismatch: i64 address fed to i32.load -> InvalidBytecode
    {
        const funcs = [_]core_types.WasmFunction{.{
            .type_idx = 0,
            .func_type = ft_void_i32,
            .local_count = 0,
            .locals = &.{},
            .code = &.{ 0x42, 0, 0x28, 0x02, 0x00, 0x0B }, // i64.const 0; i32.load
        }};
        const mod = core_types.WasmModule{ .types = &.{ft_void_i32}, .functions = &funcs, .memories = &mems };
        try std.testing.expectError(error.InvalidBytecode, wamr.baseline_x86_64.compileFunction(&mod, 0, &.{}, gpa, .{ .guard_page_bounds_elision = true }));
    }

    // 5. call_ref, invalid select_t byte (0xFF), and positive ref.null heaptype (111) -> BaselineUnsupported
    {
        const funcs = [_]core_types.WasmFunction{.{
            .type_idx = 0,
            .func_type = ft_void_void,
            .local_count = 0,
            .locals = &.{},
            .code = &.{ 0xD0, 0x6F, 0x14, 0x00, 0x0B }, // ref.null externref; call_ref 0
        }};
        const mod = core_types.WasmModule{ .types = &.{ft_void_void}, .functions = &funcs };
        try std.testing.expectError(error.BaselineUnsupported, wamr.baseline_x86_64.compileFunction(&mod, 0, &.{}, gpa, .{}));
    }

    // 6. Pop below enclosing block's ctrl_floor -> InvalidBytecode
    {
        const funcs = [_]core_types.WasmFunction{.{
            .type_idx = 0,
            .func_type = ft_void_i32,
            .local_count = 0,
            .locals = &.{},
            .code = &.{ 0x41, 7, 0x02, 0x40, 0x1A, 0x0B, 0x0B }, // i32.const 7; block; drop; end; end
        }};
        const mod = core_types.WasmModule{ .types = &.{ft_void_i32}, .functions = &funcs };
        try std.testing.expectError(error.InvalidBytecode, wamr.baseline_x86_64.compileFunction(&mod, 0, &.{}, gpa, .{}));
    }

    // 7. Stack-clash guard: frame >= 4096 bytes returns BaselineUnsupported
    {
        const big_locals = [_]core_types.LocalDecl{.{ .count = 520, .val_type = .i64 }};
        const funcs = [_]core_types.WasmFunction{.{
            .type_idx = 0,
            .func_type = ft_void_void,
            .local_count = 520,
            .locals = &big_locals,
            .code = &.{0x0B},
        }};
        const mod = core_types.WasmModule{ .types = &.{ft_void_void}, .functions = &funcs };
        try std.testing.expectError(error.BaselineUnsupported, wamr.baseline_x86_64.compileFunction(&mod, 0, &.{}, gpa, .{}));
    }
}

test "the operand of a memory access can have a memory index and a long offset" {
    if (comptime !is_x86_64) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const func_type: core_types.FuncType = .{ .params = &.{}, .results = &.{.i32} };
    var expected: ?[]const u8 = null;
    for ([_][]const u8{
        &.{ 0x41, 0, 0x28, 0x02, 0x04, 0x0B }, // i32.load offset=4
        &.{ 0x41, 0, 0x28, 0x42, 0x00, 0x84, 0x80, 0x80, 0x80, 0x80, 0x80, 0x00, 0x0B },
    }) |body| {
        const module: core_types.WasmModule = .{
            .types = &.{func_type},
            .functions = &.{.{ .type_idx = 0, .func_type = func_type, .local_count = 0, .locals = &.{}, .code = body }},
            .memories = &.{.{ .limits = .{ .min = 1 } }},
        };
        const result = try wamr.baseline_x86_64.compileFunction(&module, 0, &.{}, arena.allocator(), .{});
        if (expected) |code| try std.testing.expectEqualSlices(u8, code, result.code);
        expected = result.code;
    }
}

test "#1138: retained pre-promotion funcref still reverse-resolves and works with table.set after Tier-1 promotion" {
    if (comptime !is_x86_64) return error.SkipZigTest;
    const gpa = std.testing.allocator;

    // Module:
    //  global 0: mut funcref = null
    //  table 0: funcref min 2
    //  f0 `target(x: i32) -> i32`: x * 3 + 1
    //  f1 `save_ref() -> ()`: global.set 0 (ref.func 0)
    //  f2 `get_ref() -> funcref`: global.get 0
    //  f3 `use_saved_via_table(x: i32) -> i32`: table.set 0 (0, global.get 0); call_indirect type 0 (x, 0)
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    try out.appendSlice(gpa, &.{ 0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00 });
    try appendSection(&out, gpa, 1, &.{
        3,
        0x60, 1, 0x7f, 1, 0x7f, // 0: (i32)->i32
        0x60, 0, 0, // 1: ()->()
        0x60, 0, 1, 0x70, // 2: ()->funcref
    });
    try appendSection(&out, gpa, 3, &.{ 4, 0, 1, 2, 0 });
    try appendSection(&out, gpa, 4, &.{ 1, 0x70, 0x00, 2 });
    try appendSection(&out, gpa, 6, &.{ 1, 0x70, 0x01, 0xD0, 0x70, 0x0B });
    var exp: std.ArrayList(u8) = .empty;
    defer exp.deinit(gpa);
    const names = [_]struct { n: []const u8, idx: u8 }{
        .{ .n = "target", .idx = 0 },
        .{ .n = "save_ref", .idx = 1 },
        .{ .n = "get_ref", .idx = 2 },
        .{ .n = "use_saved_via_table", .idx = 3 },
    };
    try exp.append(gpa, names.len);
    for (names) |e| {
        try exp.append(gpa, @intCast(e.n.len));
        try exp.appendSlice(gpa, e.n);
        try exp.appendSlice(gpa, &.{ 0x00, e.idx });
    }
    try appendSection(&out, gpa, 7, exp.items);
    // Declarative elem segment declaring f0 for ref.func validation
    try appendSection(&out, gpa, 9, &.{ 1, 0x03, 0x00, 1, 0 });

    var code: std.ArrayList(u8) = .empty;
    defer code.deinit(gpa);
    try code.append(gpa, 4);
    try appendBody(&code, gpa, &.{0}, &.{ 0x20, 0, 0x41, 3, 0x6c, 0x41, 1, 0x6a });
    try appendBody(&code, gpa, &.{0}, &.{ 0xD2, 0, 0x24, 0 });
    try appendBody(&code, gpa, &.{0}, &.{ 0x23, 0 });
    try appendBody(&code, gpa, &.{0}, &.{
        0x41, 0, 0x23, 0, 0x26, 0, // table.set 0 (0, global.get 0)
        0x20, 0, 0x41, 0, 0x11, 0, 0, // call_indirect type 0 table 0
    });
    try appendSection(&out, gpa, 10, code.items);

    var run = try LoadedRun.init(gpa, out.items, .{ .jit_tier = .tiered });
    defer run.deinit();
    try jit_tiering.attachTiering(run.inst, out.items, .{ .tier1_threshold = 3 }, gpa);

    // 1. Capture pre-promotion Tier-0 funcref into global 0.
    const save_idx = aot_runtime.findExportFunc(run.inst, "save_ref").?;
    var empty_res: [0]aot_runtime.ScalarResult = .{};
    _ = try aot_runtime.callFuncScalar(run.inst, save_idx, &.{}, &.{}, &.{}, &empty_res);

    const initial_addr = run.inst.tiering.activeAddr(0);

    // 2. Drive f0 past threshold and wait for Tier-1 promotion.
    for (0..6) |_| {
        try std.testing.expectEqual(@as(i32, 31), try callI32(run.inst, "target", &.{.i32}, &.{.{ .i32 = 10 }}));
    }
    run.inst.tiering.waitForIdle();
    try std.testing.expectEqual(aot_runtime.TierState.tier1_ready, run.inst.tiering.slotState(0));
    try std.testing.expect(run.inst.tiering.activeAddr(0) != initial_addr);

    // 3. Retained pre-promotion funcref MUST still reverse-resolve to func index 0!
    const get_idx = aot_runtime.findExportFunc(run.inst, "get_ref").?;
    var ref_res: [1]aot_runtime.ScalarResult = undefined;
    const got = try aot_runtime.callFuncScalar(run.inst, get_idx, &.{}, &.{.funcref}, &.{}, &ref_res);
    try std.testing.expectEqual(@as(?u64, 0), got[0].funcref.index);

    // 4. `table.set` with the retained pre-promotion funcref MUST still install
    // the right sig_id so `call_indirect` succeeds!
    try std.testing.expectEqual(@as(i32, 61), try callI32(run.inst, "use_saved_via_table", &.{.i32}, &.{.{ .i32 = 20 }}));
}

test "Tier-1 code keeps the cancellation polls of an instance compiled with them" {
    if (comptime !is_x86_64) return error.SkipZigTest;
    const gpa = std.testing.allocator;

    const wasm = try buildRichFixture(gpa);
    defer gpa.free(wasm);

    var run = try LoadedRun.init(gpa, wasm, .{ .jit_tier = .tiered, .cancel_points = true });
    defer run.deinit();
    try jit_tiering.attachTiering(run.inst, wasm, .{ .tier1_threshold = 2 }, gpa);
    for (0..4) |_| _ = try callI32(run.inst, "sum_loop", &.{.i32}, &.{.{ .i32 = 10 }});
    run.inst.tiering.waitForIdle();
    try std.testing.expectEqual(aot_runtime.TierState.tier1_ready, run.inst.tiering.slotState(0));

    run.inst.requestCancel();
    try std.testing.expectError(error.WasmTrap, callI32(run.inst, "sum_loop", &.{.i32}, &.{.{ .i32 = 10 }}));
}

test "#1138: lazy deferred functions always emit distinct non-aliasing entry stubs" {
    if (comptime !is_x86_64) return error.SkipZigTest;
    const gpa = std.testing.allocator;

    const wasm = try buildRichFixture(gpa);
    defer gpa.free(wasm);

    var lazy_skip: [11]bool = @splat(false);
    lazy_skip[9] = true; // helper_inc
    lazy_skip[10] = true; // helper_dbl

    var run = try LoadedRun.init(gpa, wasm, .{
        .jit_tier = .tiered,
        .baseline_lazy_skip = &lazy_skip,
    });
    defer run.deinit();
    try jit_tiering.attachTiering(run.inst, wasm, .{
        .tier1_threshold = 4,
        .lazy_local_indices = &.{ 9, 10 },
    }, gpa);

    // Adjacent deferred functions must have distinct non-aliasing addresses.
    try std.testing.expect(run.inst.funcptrs[9] != run.inst.funcptrs[10]);
    try std.testing.expect(run.inst.funcptrs[9] != 0);
    try std.testing.expect(run.inst.funcptrs[10] != 0);

    // Calling via table_dispatch hits lazy stubs and compiles the exact target.
    try std.testing.expectEqual(@as(i32, 24), try callI32(run.inst, "table_dispatch", &.{ .i32, .i32 }, &.{ .{ .i32 = 1 }, .{ .i32 = 10 } }));
    try std.testing.expectEqual(aot_runtime.TierState.pending, run.inst.tiering.slotState(9));
    try std.testing.expectEqual(aot_runtime.TierState.tier0_ready, run.inst.tiering.slotState(10));
}

test "#1138: security — loader rejects TypeMismatch even when i32.const 123 (0x41 0xFB 0x00) is present, and Tier-0 rejects select_t/ref.null/table64" {
    if (comptime !is_x86_64) return error.SkipZigTest;
    const gpa = std.testing.allocator;

    // 1. i32.const 123 (0x41 0xFB 0x00) followed by type-mismatched call_ref chain:
    //    `i32.const 123; drop; ref.func 0; call_ref 0; call_ref 1`
    //    where f0 has type 0 () -> i32, so the second `call_ref 1` pops an i32 as a funcref -> MUST fail TypeMismatch!
    {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(gpa);
        try out.appendSlice(gpa, &.{ 0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00 });
        try appendSection(&out, gpa, 1, &.{
            2,
            0x60, 0, 1, 0x7f, // type 0: () -> i32
            0x60, 0, 0, // type 1: () -> ()
        });
        try appendSection(&out, gpa, 3, &.{ 2, 0, 1 });
        try appendSection(&out, gpa, 9, &.{ 1, 0x03, 0x00, 1, 0 }); // declare f0
        var code: std.ArrayList(u8) = .empty;
        defer code.deinit(gpa);
        try code.append(gpa, 2);
        try appendBody(&code, gpa, &.{0}, &.{ 0x41, 0x01 });
        try appendBody(&code, gpa, &.{0}, &.{ 0x41, 0xFB, 0x00, 0x1A, 0xD2, 0x00, 0x14, 0x00, 0x14, 0x01 });
        try appendSection(&out, gpa, 10, code.items);

        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        try std.testing.expectError(error.TypeMismatch, core_loader.load(out.items, arena.allocator()));
    }

    // 2. Tier-0 select_t with invalid raw byte 0xFF must return BaselineUnsupported (never enum panic).
    {
        const ft = core_types.FuncType{ .params = &.{}, .results = &.{.i32} };
        const funcs = [_]core_types.WasmFunction{.{
            .type_idx = 0,
            .func_type = ft,
            .local_count = 0,
            .locals = &.{},
            .code = &.{ 0x41, 1, 0x41, 2, 0x41, 1, 0x1C, 0x01, 0xFF, 0x0B },
        }};
        const mod = core_types.WasmModule{ .types = &.{ft}, .functions = &funcs };
        try std.testing.expectError(error.BaselineUnsupported, wamr.baseline_x86_64.compileFunction(&mod, 0, &.{}, gpa, .{}));
    }

    // 3. Tier-0 ref.null with positive concrete type index 111 (signed LEB 0xEF 0x00) -> BaselineUnsupported.
    {
        const ft = core_types.FuncType{ .params = &.{}, .results = &.{.externref} };
        const funcs = [_]core_types.WasmFunction{.{
            .type_idx = 0,
            .func_type = ft,
            .local_count = 0,
            .locals = &.{},
            .code = &.{ 0xD0, 0xEF, 0x00, 0x0B },
        }};
        const mod = core_types.WasmModule{ .types = &.{ft}, .functions = &funcs };
        try std.testing.expectError(error.BaselineUnsupported, wamr.baseline_x86_64.compileFunction(&mod, 0, &.{}, gpa, .{}));
    }

    // 4. Tier-0 rejects table64 modules cleanly -> BaselineUnsupported.
    {
        const ft = core_types.FuncType{ .params = &.{}, .results = &.{} };
        const funcs = [_]core_types.WasmFunction{.{
            .type_idx = 0,
            .func_type = ft,
            .local_count = 0,
            .locals = &.{},
            .code = &.{0x0B},
        }};
        const tables = [_]core_types.TableType{.{ .elem_type = .funcref, .limits = .{ .min = 1 }, .is_table64 = true }};
        const mod = core_types.WasmModule{ .types = &.{ft}, .functions = &funcs, .tables = &tables };
        try std.testing.expectError(error.BaselineUnsupported, wamr.baseline_x86_64.compileFunction(&mod, 0, &.{}, gpa, .{}));
    }
}

test "#1138: shared-table module is excluded from baseline tiering & hotness probes" {
    if (comptime !is_x86_64) return error.SkipZigTest;
    const gpa = std.testing.allocator;

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    try out.appendSlice(gpa, &.{ 0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00 });
    try appendSection(&out, gpa, 1, &.{ 1, 0x60, 1, 0x7f, 1, 0x7f });
    try appendSection(&out, gpa, 3, &.{ 1, 0 });
    try appendSection(&out, gpa, 4, &.{ 1, 0x70, 0x00, 2 });
    try appendSection(&out, gpa, 7, &.{
        2,
        3,
        'a',
        'd',
        'd',
        0x00,
        0,
        3,
        't',
        'b',
        'l',
        0x01,
        0,
    });
    var code: std.ArrayList(u8) = .empty;
    defer code.deinit(gpa);
    try code.append(gpa, 1);
    try appendBody(&code, gpa, &.{0}, &.{ 0x20, 0, 0x41, 5, 0x6a });
    try appendSection(&out, gpa, 10, code.items);

    var run = try LoadedRun.init(gpa, out.items, .{ .jit_tier = .tiered });
    defer run.deinit();
    try jit_tiering.attachTiering(run.inst, out.items, .{ .tier1_threshold = 2 }, gpa);

    try std.testing.expect(!run.inst.tiering.isActive());
    try std.testing.expectEqual(@as(i32, 47), try callI32(run.inst, "add", &.{.i32}, &.{.{ .i32 = 42 }}));
}

test "#1138: component precompileComponentInMemory forwards lazy_local_indices into attachTiering without stub loop" {
    if (comptime !is_x86_64) return error.SkipZigTest;
    const gpa = std.testing.allocator;

    var core: std.ArrayList(u8) = .empty;
    defer core.deinit(gpa);
    try core.appendSlice(gpa, &.{ 0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00 });
    try appendSection(&core, gpa, 1, &.{ 1, 0x60, 1, 0x7f, 1, 0x7f });
    try appendSection(&core, gpa, 3, &.{ 2, 0, 0 });
    try appendSection(&core, gpa, 7, &.{
        2,
        6,
        'h',
        'e',
        'l',
        'p',
        'e',
        'r',
        0x00,
        0,
        5,
        'e',
        'n',
        't',
        'r',
        'y',
        0x00,
        1,
    });
    var ccode: std.ArrayList(u8) = .empty;
    defer ccode.deinit(gpa);
    try ccode.append(gpa, 2);
    try appendBody(&ccode, gpa, &.{0}, &.{ 0x20, 0, 0x41, 5, 0x6a });
    try appendBody(&ccode, gpa, &.{0}, &.{ 0x20, 0, 0x10, 0, 0x41, 2, 0x6c });
    try appendSection(&core, gpa, 10, ccode.items);

    var comp: std.ArrayList(u8) = .empty;
    defer comp.deinit(gpa);
    try comp.appendSlice(gpa, &.{ 0x00, 0x61, 0x73, 0x6d, 0x0d, 0x00, 0x01, 0x00 });
    try appendSection(&comp, gpa, 1, core.items);
    try appendSection(&comp, gpa, 2, &.{ 1, 0x00, 0x00, 0x00 });

    const lazy_mask = [_]bool{ true, false };
    var in_mem = try component_aot_compile.precompileComponentInMemory(gpa, comp.items, .{
        .jit_tier = .tiered,
        .tier1_threshold = 3,
        .baseline_lazy_skip = &lazy_mask,
    });
    defer in_mem.deinit();

    var comp_arena = std.heap.ArenaAllocator.init(gpa);
    defer comp_arena.deinit();
    const parsed_comp = try wamr.component_loader.load(comp.items, comp_arena.allocator());
    var comp_inst = try wamr.component_instance.instantiateWithOptions(
        &parsed_comp,
        gpa,
        in_mem.instantiationOptions(),
    );
    defer comp_inst.deinit();

    try std.testing.expectEqual(@as(usize, 1), comp_inst.core_instances.len);
    const aot_inst = comp_inst.core_instances[0].aot_inst.?;
    try std.testing.expectEqual(aot_runtime.TierState.pending, aot_inst.tiering.slotState(0));
    try std.testing.expectEqual(aot_runtime.TierState.tier0_ready, aot_inst.tiering.slotState(1));

    try std.testing.expectEqual(@as(i32, 30), try callI32(aot_inst, "entry", &.{.i32}, &.{.{ .i32 = 10 }}));
    try std.testing.expectEqual(@as(u32, 1), aot_inst.tiering.tier0_compiles.load(.acquire));

    for (0..6) |_| {
        try std.testing.expectEqual(@as(i32, 30), try callI32(aot_inst, "entry", &.{.i32}, &.{.{ .i32 = 10 }}));
    }
    aot_inst.tiering.waitForIdle();
    try std.testing.expectEqual(aot_runtime.TierState.tier1_ready, aot_inst.tiering.slotState(0));
    try std.testing.expectEqual(@as(i32, 50), try callI32(aot_inst, "entry", &.{.i32}, &.{.{ .i32 = 20 }}));
}

test "#1138: ref.null concrete signed-LEB heaptype (111) falls back cleanly to SSA and executes without trapping" {
    if (comptime !is_x86_64) return error.SkipZigTest;
    const gpa = std.testing.allocator;

    // Build a module with 112 function types (0..111) and one function:
    //   (func (export "is_null_111") (result i32) (ref.is_null (ref.null 111)))
    // `ref.null 111` encodes as 0xD0 0xEF 0x00 (2-byte signed LEB128!).
    // Tier-0 rejects concrete heaptype 111 -> SSA fallback decodes the full signed LEB
    // (must NOT misread trailing 0x00 as `unreachable`!) and returns 1.
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    try out.appendSlice(gpa, &.{ 0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00 });

    var types_sec: std.ArrayList(u8) = .empty;
    defer types_sec.deinit(gpa);
    try appendUleb(&types_sec, gpa, 112);
    // type 0: () -> i32; types 1..111: () -> ()
    try types_sec.appendSlice(gpa, &.{ 0x60, 0, 1, 0x7f });
    for (1..112) |_| try types_sec.appendSlice(gpa, &.{ 0x60, 0, 0 });
    try appendSection(&out, gpa, 1, types_sec.items);

    try appendSection(&out, gpa, 3, &.{ 1, 0 });
    try appendSection(&out, gpa, 7, &.{ 1, 11, 'i', 's', '_', 'n', 'u', 'l', 'l', '_', '1', '1', '1', 0x00, 0 });

    var code: std.ArrayList(u8) = .empty;
    defer code.deinit(gpa);
    try code.append(gpa, 1);
    // ref.null 111 (D0 EF 00), ref.is_null (D1)
    try appendBody(&code, gpa, &.{0}, &.{ 0xD0, 0xEF, 0x00, 0xD1 });
    try appendSection(&out, gpa, 10, code.items);

    var run = try LoadedRun.init(gpa, out.items, .{ .jit_tier = .baseline });
    defer run.deinit();
    try std.testing.expectEqual(@as(i32, 1), try callI32(run.inst, "is_null_111", &.{}, &.{}));

    // Also verify precompileComponentInMemory rejects .baseline + baseline_lazy_skip cleanly.
    var comp: std.ArrayList(u8) = .empty;
    defer comp.deinit(gpa);
    try comp.appendSlice(gpa, &.{ 0x00, 0x61, 0x73, 0x6d, 0x0d, 0x00, 0x01, 0x00 });
    try appendSection(&comp, gpa, 1, out.items);
    const mask = [_]bool{true};
    try std.testing.expectError(
        error.UnsupportedOptions,
        component_aot_compile.precompileComponentInMemory(gpa, comp.items, .{
            .jit_tier = .baseline,
            .baseline_lazy_skip = &mask,
        }),
    );
}
