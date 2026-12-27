//! End-to-end runtime and CLI integration tests for issue #1145:
//!   * `--fuel`, `--timeout`, `--max-memory`, `--max-table-elements`
//!   * `--invoke <export>[=arg1,arg2,...]` (i32/i64/f32/f64/void/multi-value)
//!   * `--heap-size` rejection and `--stack-size` mode handling
//!   * AOT/JIT fuel metering, unmetered fuel-points safety, component `(start)`
//!     fuel enforcement, HTTP/2 per-request sandboxing, `memory.atomic.wait32`
//!     timeout interruption, `zamrc --fuel-points` / `--cancel-points`, and
//!     fail-closed rejection of uninstrumented `.cwasm`.

const std = @import("std");
const builtin = @import("builtin");
const zamr = @import("zamr");
const zabt = @import("zabt");

const can_exec_aot = switch (builtin.cpu.arch) {
    .x86_64, .aarch64 => true,
    else => false,
};

// ── Minimal self-sizing Wasm binary builder (no manual section-size math) ──

fn appendUleb(list: *std.ArrayListUnmanaged(u8), allocator: std.mem.Allocator, value: u32) !void {
    var v = value;
    while (true) {
        var b: u8 = @truncate(v & 0x7F);
        v >>= 7;
        if (v != 0) b |= 0x80;
        try list.append(allocator, b);
        if (v == 0) break;
    }
}

fn appendSection(wasm: *std.ArrayListUnmanaged(u8), allocator: std.mem.Allocator, id: u8, payload: []const u8) !void {
    try wasm.append(allocator, id);
    try appendUleb(wasm, allocator, @intCast(payload.len));
    try wasm.appendSlice(allocator, payload);
}

fn appendName(list: *std.ArrayListUnmanaged(u8), allocator: std.mem.Allocator, name: []const u8) !void {
    try appendUleb(list, allocator, @intCast(name.len));
    try list.appendSlice(allocator, name);
}

fn appendFuncBody(code: *std.ArrayListUnmanaged(u8), allocator: std.mem.Allocator, locals: []const u8, body: []const u8) !void {
    const total: u32 = @intCast(locals.len + body.len);
    try appendUleb(code, allocator, total);
    try code.appendSlice(allocator, locals);
    try code.appendSlice(allocator, body);
}

/// Build a core wasm module exporting:
///   0: add(i32, i32) -> i32
///   1: add64(i64, i64) -> i64
///   2: addf32(f32, f32) -> f32
///   3: addf64(f64, f64) -> f64
///   4: noop() -> ()
///   5: swap(i32, i64) -> (i64, i32)
///   6: spin() -> ()                  (infinite loop)
///   7: count(i32) -> i32             (loops N times, returns N)
///   8: grow_mem(i32) -> i32          (memory.grow on (memory 1))
///   9: grow_tbl(i32) -> i32          (table.grow on (table 2 funcref))
fn buildTestModule(allocator: std.mem.Allocator) ![]u8 {
    var wasm: std.ArrayListUnmanaged(u8) = .empty;
    errdefer wasm.deinit(allocator);
    try wasm.appendSlice(allocator, &.{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 });

    const type_sec = [_]u8{
        7,
        0x60,
        2,
        0x7F,
        0x7F,
        1,
        0x7F,
        0x60,
        2,
        0x7E,
        0x7E,
        1,
        0x7E,
        0x60,
        2,
        0x7D,
        0x7D,
        1,
        0x7D,
        0x60,
        2,
        0x7C,
        0x7C,
        1,
        0x7C,
        0x60,
        0,
        0,
        0x60,
        2,
        0x7F,
        0x7E,
        2,
        0x7E,
        0x7F,
        0x60,
        1,
        0x7F,
        1,
        0x7F,
    };
    try appendSection(&wasm, allocator, 1, &type_sec);

    const func_sec = [_]u8{ 10, 0, 1, 2, 3, 4, 5, 4, 6, 6, 6 };
    try appendSection(&wasm, allocator, 3, &func_sec);

    const tbl_sec = [_]u8{ 1, 0x70, 0x00, 0x02 };
    try appendSection(&wasm, allocator, 4, &tbl_sec);

    const mem_sec = [_]u8{ 1, 0x00, 0x01 };
    try appendSection(&wasm, allocator, 5, &mem_sec);

    const export_names = [_][]const u8{
        "add",  "add64", "addf32", "addf64",   "noop",
        "swap", "spin",  "count",  "grow_mem", "grow_tbl",
    };
    var exp_sec: std.ArrayListUnmanaged(u8) = .empty;
    defer exp_sec.deinit(allocator);
    try appendUleb(&exp_sec, allocator, export_names.len);
    for (export_names, 0..) |name, idx| {
        try appendUleb(&exp_sec, allocator, @intCast(name.len));
        try exp_sec.appendSlice(allocator, name);
        try exp_sec.append(allocator, 0x00);
        try appendUleb(&exp_sec, allocator, @intCast(idx));
    }
    try appendSection(&wasm, allocator, 7, exp_sec.items);

    var code_sec: std.ArrayListUnmanaged(u8) = .empty;
    defer code_sec.deinit(allocator);
    try appendUleb(&code_sec, allocator, 10);

    try appendFuncBody(&code_sec, allocator, &.{0}, &.{ 0x20, 0, 0x20, 1, 0x6A, 0x0B });
    try appendFuncBody(&code_sec, allocator, &.{0}, &.{ 0x20, 0, 0x20, 1, 0x7C, 0x0B });
    try appendFuncBody(&code_sec, allocator, &.{0}, &.{ 0x20, 0, 0x20, 1, 0x92, 0x0B });
    try appendFuncBody(&code_sec, allocator, &.{0}, &.{ 0x20, 0, 0x20, 1, 0xA0, 0x0B });
    try appendFuncBody(&code_sec, allocator, &.{0}, &.{0x0B});
    try appendFuncBody(&code_sec, allocator, &.{0}, &.{ 0x20, 1, 0x20, 0, 0x0B });
    try appendFuncBody(&code_sec, allocator, &.{0}, &.{ 0x03, 0x40, 0x0C, 0x00, 0x0B, 0x0B });
    try appendFuncBody(
        &code_sec,
        allocator,
        &.{ 1, 1, 0x7F },
        &.{
            0x03, 0x40,
            0x20, 0x01,
            0x20, 0x00,
            0x48, 0x04,
            0x40, 0x20,
            0x01, 0x41,
            0x01, 0x6A,
            0x21, 0x01,
            0x0C, 0x01,
            0x0B, 0x0B,
            0x20, 0x01,
            0x0B,
        },
    );
    try appendFuncBody(&code_sec, allocator, &.{0}, &.{ 0x20, 0, 0x40, 0x00, 0x0B });
    try appendFuncBody(&code_sec, allocator, &.{0}, &.{ 0xD0, 0x70, 0x20, 0, 0xFC, 0x0F, 0x00, 0x0B });

    try appendSection(&wasm, allocator, 10, code_sec.items);
    return wasm.toOwnedSlice(allocator);
}

/// Build a WASI Preview 1 command that writes its NUL-separated environment
/// buffer to stdout.
fn buildEnvironmentModule(allocator: std.mem.Allocator) ![]u8 {
    var wasm: std.ArrayListUnmanaged(u8) = .empty;
    errdefer wasm.deinit(allocator);
    try wasm.appendSlice(allocator, &.{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 });

    try appendSection(&wasm, allocator, 1, &.{
        3,
        0x60,
        2,
        0x7F,
        0x7F,
        1,
        0x7F,
        0x60,
        4,
        0x7F,
        0x7F,
        0x7F,
        0x7F,
        1,
        0x7F,
        0x60,
        0,
        0,
    });

    var imports: std.ArrayListUnmanaged(u8) = .empty;
    defer imports.deinit(allocator);
    try appendUleb(&imports, allocator, 3);
    for ([_]struct { name: []const u8, type_index: u32 }{
        .{ .name = "environ_sizes_get", .type_index = 0 },
        .{ .name = "environ_get", .type_index = 0 },
        .{ .name = "fd_write", .type_index = 1 },
    }) |import| {
        try appendName(&imports, allocator, "wasi_snapshot_preview1");
        try appendName(&imports, allocator, import.name);
        try imports.append(allocator, 0);
        try appendUleb(&imports, allocator, import.type_index);
    }
    try appendSection(&wasm, allocator, 2, imports.items);
    try appendSection(&wasm, allocator, 3, &.{ 1, 2 });
    try appendSection(&wasm, allocator, 5, &.{ 1, 0, 1 });

    var exports: std.ArrayListUnmanaged(u8) = .empty;
    defer exports.deinit(allocator);
    try appendUleb(&exports, allocator, 2);
    try appendName(&exports, allocator, "memory");
    try exports.appendSlice(allocator, &.{ 2, 0 });
    try appendName(&exports, allocator, "_start");
    try exports.appendSlice(allocator, &.{ 0, 3 });
    try appendSection(&wasm, allocator, 7, exports.items);

    var code: std.ArrayListUnmanaged(u8) = .empty;
    defer code.deinit(allocator);
    try appendUleb(&code, allocator, 1);
    try appendFuncBody(&code, allocator, &.{0}, &.{
        0x41, 0,    0x41, 4,    0x10, 0,    0x1A,
        0x41, 0x80, 0x08, 0x41, 0x80, 0x10, 0x10,
        1,    0x1A, 0x41, 8,    0x41, 0x80, 0x10,
        0x36, 2,    0,    0x41, 12,   0x41, 4,
        0x28, 2,    0,    0x36, 2,    0,    0x41,
        1,    0x41, 8,    0x41, 1,    0x41, 16,
        0x10, 2,    0x1A, 0x0B,
    });
    try appendSection(&wasm, allocator, 10, code.items);
    return wasm.toOwnedSlice(allocator);
}

/// Build a module with a v128 parameter export "simd_fn" to test unsupported param rejection.
fn buildV128ParamModule(allocator: std.mem.Allocator) ![]u8 {
    var wasm: std.ArrayListUnmanaged(u8) = .empty;
    errdefer wasm.deinit(allocator);
    try wasm.appendSlice(allocator, &.{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 });
    try appendSection(&wasm, allocator, 1, &.{ 1, 0x60, 1, 0x7B, 0 });
    try appendSection(&wasm, allocator, 3, &.{ 1, 0 });
    try appendSection(&wasm, allocator, 7, &.{ 1, 7, 's', 'i', 'm', 'd', '_', 'f', 'n', 0x00, 0 });
    var code_sec: std.ArrayListUnmanaged(u8) = .empty;
    defer code_sec.deinit(allocator);
    try appendUleb(&code_sec, allocator, 1);
    try appendFuncBody(&code_sec, allocator, &.{0}, &.{0x0B});
    try appendSection(&wasm, allocator, 10, code_sec.items);
    return wasm.toOwnedSlice(allocator);
}

/// Build a module with `(memory 1 1 shared)` and `park() -> i32` executing
/// `memory.atomic.wait32(addr=0, expected=0, timeout=-1)` (blocks indefinitely).
/// Exports `wait32` and `wait64`, which wait at address 8 for at most
/// `param 0 << param 1` nanoseconds. Nobody wakes them.
fn buildAtomicWaitModule(allocator: std.mem.Allocator) ![]u8 {
    var wasm: std.ArrayListUnmanaged(u8) = .empty;
    errdefer wasm.deinit(allocator);
    try wasm.appendSlice(allocator, &.{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 });
    try appendSection(&wasm, allocator, 1, &.{ 1, 0x60, 2, 0x7F, 0x7F, 1, 0x7F }); // (i32, i32) -> i32
    try appendSection(&wasm, allocator, 3, &.{ 2, 0, 0 });
    // Shared memory: flags=0x03 (has_max | is_shared), min=1, max=1
    try appendSection(&wasm, allocator, 5, &.{ 1, 0x03, 0x01, 0x01 });
    try appendSection(&wasm, allocator, 7, &.{ 2, 6, 'w', 'a', 'i', 't', '3', '2', 0x00, 0, 6, 'w', 'a', 'i', 't', '6', '4', 0x00, 1 });
    var code_sec: std.ArrayListUnmanaged(u8) = .empty;
    defer code_sec.deinit(allocator);
    try appendUleb(&code_sec, allocator, 2);
    // local.get 0; i64.extend_i32_s; local.get 1; i64.extend_i32_u; i64.shl
    const limit = [_]u8{ 0x20, 0, 0xAC, 0x20, 1, 0xAD, 0x86 };
    // i32.const 0; i32.const 0; limit; memory.atomic.wait32 align=4 offset=8; end
    try appendFuncBody(&code_sec, allocator, &.{0}, &([_]u8{ 0x41, 0, 0x41, 0 } ++ limit ++ [_]u8{ 0xFE, 0x01, 2, 8, 0x0B }));
    // i32.const 0; i64.const 0; limit; memory.atomic.wait64 align=8 offset=8; end
    try appendFuncBody(&code_sec, allocator, &.{0}, &([_]u8{ 0x41, 0, 0x42, 0 } ++ limit ++ [_]u8{ 0xFE, 0x02, 3, 8, 0x0B }));
    try appendSection(&wasm, allocator, 10, code_sec.items);
    return wasm.toOwnedSlice(allocator);
}

/// Build a module whose `(start)` burns 40 loop iterations and exports `run() -> i32`
/// burning another 40 loop iterations (for verifying shared fuel across start + export).
fn buildStartAndRunModule(allocator: std.mem.Allocator) ![]u8 {
    var wasm: std.ArrayListUnmanaged(u8) = .empty;
    errdefer wasm.deinit(allocator);
    try wasm.appendSlice(allocator, &.{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 });
    try appendSection(&wasm, allocator, 1, &.{
        2,
        0x60, 0, 0, // type 0: () -> ()
        0x60, 0, 1, 0x7F, // type 1: () -> i32
    });
    try appendSection(&wasm, allocator, 3, &.{ 2, 0, 1 });
    try appendSection(&wasm, allocator, 7, &.{ 1, 3, 'r', 'u', 'n', 0x00, 1 });
    try appendSection(&wasm, allocator, 8, &.{0}); // start func = 0
    var code_sec: std.ArrayListUnmanaged(u8) = .empty;
    defer code_sec.deinit(allocator);
    try appendUleb(&code_sec, allocator, 2);
    // func 0 (start): loop 40 times
    try appendFuncBody(&code_sec, allocator, &.{ 1, 1, 0x7F }, &.{
        0x03, 0x40,
        0x20, 0x00,
        0x41, 40,
        0x48, 0x04,
        0x40, 0x20,
        0x00, 0x41,
        0x01, 0x6A,
        0x21, 0x00,
        0x0C, 0x01,
        0x0B, 0x0B,
        0x0B,
    });
    // func 1 (run): loop 40 times, return 42
    try appendFuncBody(&code_sec, allocator, &.{ 1, 1, 0x7F }, &.{
        0x03, 0x40,
        0x20, 0x00,
        0x41, 40,
        0x48, 0x04,
        0x40, 0x20,
        0x00, 0x41,
        0x01, 0x6A,
        0x21, 0x00,
        0x0C, 0x01,
        0x0B, 0x0B,
        0x41, 42,
        0x0B,
    });
    try appendSection(&wasm, allocator, 10, code_sec.items);
    return wasm.toOwnedSlice(allocator);
}

// ── Part A: Programmatic AOT/JIT runtime sandbox tests ──────────────────────

const testing = std.testing;

test "aot sandbox: deterministic fuel exhaustion, callFunc start fuel, and unmetered safety" {
    if (comptime !can_exec_aot) return error.SkipZigTest;
    const wasm = try buildTestModule(testing.allocator);
    defer testing.allocator.free(wasm);

    const cwasm = try zamr.component_aot_compile.compileCoreWasm(testing.allocator, wasm, .{
        .fuel_points = true,
    });
    defer testing.allocator.free(cwasm);

    const aot_mod = try zamr.aot_loader.load(cwasm, testing.allocator);
    defer zamr.aot_loader.unload(&aot_mod, testing.allocator);
    try testing.expect(aot_mod.isFuelMetered());
    try testing.expect(aot_mod.hasCancelPoints());

    const inst = try zamr.aot_runtime.instantiate(&aot_mod, testing.allocator);
    defer zamr.aot_runtime.destroy(inst);
    try zamr.aot_runtime.mapCodeExecutable(inst);

    // 1. Infinite loop exhausts fuel deterministically via callFuncScalar AND callFunc (component start path!)
    inst.setFuel(500);
    const spin_idx = zamr.aot_runtime.findExportFunc(inst, "spin").?;
    var no_res: [0]zamr.aot_runtime.ScalarResult = .{};
    try testing.expectError(
        error.WasmTrap,
        zamr.aot_runtime.callFuncScalar(inst, spin_idx, &.{}, &.{}, &.{}, &no_res),
    );
    try testing.expectEqual(zamr.aot_runtime.TrapReason.fuel_exhausted, zamr.aot_runtime.lastTrapReason(inst));

    inst.setFuel(250);
    try testing.expectError(
        error.WasmTrap,
        zamr.aot_runtime.callFunc(inst, spin_idx, void),
    );
    try testing.expectEqual(zamr.aot_runtime.TrapReason.fuel_exhausted, zamr.aot_runtime.lastTrapReason(inst));

    // 2. Unmetered execution on a fuel-points artifact (setFuel(null)):
    //    zero-safe fuel poll leaves cancel_flag at 0 (no wraparound / false trap).
    inst.setFuel(null);
    const count_idx = zamr.aot_runtime.findExportFunc(inst, "count").?;
    var one_res: [1]zamr.aot_runtime.ScalarResult = undefined;
    const unmetered_ok = try zamr.aot_runtime.callFuncScalar(
        inst,
        count_idx,
        &.{.i32},
        &.{.i32},
        &.{.{ .i32 = 1000 }},
        &one_res,
    );
    try testing.expectEqual(@as(i32, 1000), unmetered_ok[0].i32);
    try testing.expectEqual(@as(u32, 0), @atomicLoad(u32, &inst.vmctx.cancel_flag, .acquire));

    // 3. Finite loop succeeds with enough fuel and fails with too little
    inst.setFuel(500);
    const ok = try zamr.aot_runtime.callFuncScalar(
        inst,
        count_idx,
        &.{.i32},
        &.{.i32},
        &.{.{ .i32 = 50 }},
        &one_res,
    );
    try testing.expectEqual(@as(i32, 50), ok[0].i32);

    inst.setFuel(10);
    try testing.expectError(
        error.WasmTrap,
        zamr.aot_runtime.callFuncScalar(
            inst,
            count_idx,
            &.{.i32},
            &.{.i32},
            &.{.{ .i32 = 100 }},
            &one_res,
        ),
    );
    try testing.expectEqual(zamr.aot_runtime.TrapReason.fuel_exhausted, zamr.aot_runtime.lastTrapReason(inst));
}

test "aot sandbox: cooperative timeout stops infinite loop and does not delay fast exit" {
    if (comptime !can_exec_aot or builtin.single_threaded) return error.SkipZigTest;
    const wasm = try buildTestModule(testing.allocator);
    defer testing.allocator.free(wasm);

    const cwasm = try zamr.component_aot_compile.compileCoreWasm(testing.allocator, wasm, .{
        .cancel_points = true,
    });
    defer testing.allocator.free(cwasm);

    const aot_mod = try zamr.aot_loader.load(cwasm, testing.allocator);
    defer zamr.aot_loader.unload(&aot_mod, testing.allocator);
    try testing.expect(!aot_mod.isFuelMetered());
    try testing.expect(aot_mod.hasCancelPoints());

    const inst = try zamr.aot_runtime.instantiate(&aot_mod, testing.allocator);
    defer zamr.aot_runtime.destroy(inst);
    try zamr.aot_runtime.mapCodeExecutable(inst);

    const io = std.Io.Threaded.global_single_threaded.io();

    // Fast run with huge timeout finishes immediately
    const add_idx = zamr.aot_runtime.findExportFunc(inst, "add").?;
    var one_res: [1]zamr.aot_runtime.ScalarResult = undefined;
    {
        var wd = zamr.timeout_watchdog.Watchdog.init(io);
        const t0 = std.Io.Clock.Timestamp.now(io, .awake);
        try wd.start(30_000, struct {
            fn cb(ctx: ?*anyopaque) void {
                const ai: *zamr.aot_runtime.AotInstance = @ptrCast(@alignCast(ctx.?));
                ai.requestCancel();
            }
        }.cb, @ptrCast(inst), true);
        defer wd.stop();
        const res = try zamr.aot_runtime.callFuncScalar(
            inst,
            add_idx,
            &.{ .i32, .i32 },
            &.{.i32},
            &.{ .{ .i32 = 20 }, .{ .i32 = 22 } },
            &one_res,
        );
        wd.stop();
        const elapsed_ms = t0.durationTo(std.Io.Clock.Timestamp.now(io, .awake)).raw.toMilliseconds();
        try testing.expectEqual(@as(i32, 42), res[0].i32);
        try testing.expect(!wd.didTimeout());
        try testing.expect(elapsed_ms < 2_000);
    }

    // Infinite loop stopped cleanly by 40ms timeout
    const spin_idx = zamr.aot_runtime.findExportFunc(inst, "spin").?;
    var no_res: [0]zamr.aot_runtime.ScalarResult = .{};
    {
        var wd = zamr.timeout_watchdog.Watchdog.init(io);
        try wd.start(40, struct {
            fn cb(ctx: ?*anyopaque) void {
                const ai: *zamr.aot_runtime.AotInstance = @ptrCast(@alignCast(ctx.?));
                ai.requestCancel();
            }
        }.cb, @ptrCast(inst), true);
        defer wd.stop();
        try testing.expectError(
            error.WasmTrap,
            zamr.aot_runtime.callFuncScalar(inst, spin_idx, &.{}, &.{}, &.{}, &no_res),
        );
        wd.stop();
        try testing.expect(wd.didTimeout());
        try testing.expectEqual(zamr.aot_runtime.TrapReason.timed_out, zamr.aot_runtime.lastTrapReason(inst));
    }
}

test "aot sandbox: combined fuel + timeout stops on timeout before huge fuel expires" {
    if (comptime !can_exec_aot or builtin.single_threaded) return error.SkipZigTest;
    const wasm = try buildTestModule(testing.allocator);
    defer testing.allocator.free(wasm);

    const cwasm = try zamr.component_aot_compile.compileCoreWasm(testing.allocator, wasm, .{
        .fuel_points = true,
        .cancel_points = true,
    });
    defer testing.allocator.free(cwasm);

    const aot_mod = try zamr.aot_loader.load(cwasm, testing.allocator);
    defer zamr.aot_loader.unload(&aot_mod, testing.allocator);
    const inst = try zamr.aot_runtime.instantiate(&aot_mod, testing.allocator);
    defer zamr.aot_runtime.destroy(inst);
    try zamr.aot_runtime.mapCodeExecutable(inst);

    inst.setFuel(std.math.maxInt(u32));
    const io = std.Io.Threaded.global_single_threaded.io();
    var wd = zamr.timeout_watchdog.Watchdog.init(io);
    try wd.start(40, struct {
        fn cb(ctx: ?*anyopaque) void {
            const ai: *zamr.aot_runtime.AotInstance = @ptrCast(@alignCast(ctx.?));
            ai.requestCancel();
        }
    }.cb, @ptrCast(inst), true);
    defer wd.stop();

    const spin_idx = zamr.aot_runtime.findExportFunc(inst, "spin").?;
    var no_res: [0]zamr.aot_runtime.ScalarResult = .{};
    try testing.expectError(
        error.WasmTrap,
        zamr.aot_runtime.callFuncScalar(inst, spin_idx, &.{}, &.{}, &.{}, &no_res),
    );
    wd.stop();
    try testing.expect(wd.didTimeout());
    try testing.expectEqual(zamr.aot_runtime.TrapReason.timed_out, zamr.aot_runtime.lastTrapReason(inst));
}

test "sandbox: atomic waits end at their own time limit or at the timeout" {
    if (comptime builtin.single_threaded) return error.SkipZigTest;
    const wasm = try buildAtomicWaitModule(testing.allocator);
    defer testing.allocator.free(wasm);
    const cwasm = if (comptime can_exec_aot) try zamr.component_aot_compile.compileCoreWasm(testing.allocator, wasm, .{
        .cancel_points = true,
    });
    defer if (comptime can_exec_aot) testing.allocator.free(cwasm);

    for ([_][]const u8{ "wait32", "wait64" }) |name| {
        // No limit, limits that need the upper half, and limits that expire first.
        for ([_][2]i32{ .{ -1, 0 }, .{ 1, 33 }, .{ 257, 32 }, .{ 0, 0 }, .{ 1, 0 }, .{ 2_000_000, 0 } }) |args| {
            const expires = args[0] >= 0 and args[1] == 0;
            const timeout: u64 = if (expires) 10_000 else 40;
            errdefer std.debug.print("{s}({d} << {d})\n", .{ name, args[0], args[1] });

            // 1. Interpreter via zamr.SandboxOptions.timeout_ms
            {
                var rt = zamr.zamr.Runtime.init(testing.allocator);
                defer rt.deinit();
                var mod = try rt.loadModule(wasm);
                defer mod.deinit();
                var inst = try mod.instantiateWithSandbox(.{ .timeout_ms = timeout });
                defer inst.deinit();
                const result = inst.callI32(name, &args);
                if (expires) try testing.expectEqual(2, try result) else try testing.expectError(error.ExecutionTimedOut, result);
            }

            // 2. AOT/JIT
            if (comptime can_exec_aot) {
                const aot_mod = try zamr.aot_loader.load(cwasm, testing.allocator);
                defer zamr.aot_loader.unload(&aot_mod, testing.allocator);
                const inst = try zamr.aot_runtime.instantiate(&aot_mod, testing.allocator);
                defer zamr.aot_runtime.destroy(inst);
                try zamr.aot_runtime.mapCodeExecutable(inst);

                const io = std.Io.Threaded.global_single_threaded.io();
                var wd = zamr.timeout_watchdog.Watchdog.init(io);
                try wd.start(timeout, struct {
                    fn cb(ctx: ?*anyopaque) void {
                        const ai: *zamr.aot_runtime.AotInstance = @ptrCast(@alignCast(ctx.?));
                        ai.requestCancel();
                    }
                }.cb, @ptrCast(inst), true);
                defer wd.stop();

                const func = zamr.aot_runtime.findExportFunc(inst, name).?;
                var buffer: [1]zamr.aot_runtime.ScalarResult = undefined;
                const result = zamr.aot_runtime.callFuncScalar(inst, func, &.{ .i32, .i32 }, &.{.i32}, &.{ .{ .i32 = args[0] }, .{ .i32 = args[1] } }, &buffer);
                if (expires) {
                    try testing.expectEqual(2, (try result)[0].i32);
                } else {
                    try testing.expectError(error.WasmTrap, result);
                    wd.stop();
                    try testing.expect(wd.didTimeout());
                    try testing.expectEqual(zamr.aot_runtime.TrapReason.timed_out, zamr.aot_runtime.lastTrapReason(inst));
                }
            }
        }
    }
}

test "aot sandbox: max-memory and max-table-elements enforce initial and grow caps" {
    if (comptime !can_exec_aot) return error.SkipZigTest;
    const wasm = try buildTestModule(testing.allocator);
    defer testing.allocator.free(wasm);

    const cwasm = try zamr.component_aot_compile.compileCoreWasm(testing.allocator, wasm, .{});
    defer testing.allocator.free(cwasm);

    const aot_mod = try zamr.aot_loader.load(cwasm, testing.allocator);
    defer zamr.aot_loader.unload(&aot_mod, testing.allocator);

    try testing.expectError(
        error.MemoryLimitExceeded,
        zamr.aot_runtime.instantiateWithLimits(&aot_mod, testing.allocator, .{ .max_memory_pages = 0 }),
    );
    try testing.expectError(
        error.TableLimitExceeded,
        zamr.aot_runtime.instantiateWithLimits(&aot_mod, testing.allocator, .{ .max_table_elements = 1 }),
    );

    const inst = try zamr.aot_runtime.instantiateWithLimits(&aot_mod, testing.allocator, .{
        .max_memory_pages = 2,
        .max_table_elements = 4,
    });
    defer zamr.aot_runtime.destroy(inst);
    try zamr.aot_runtime.mapCodeExecutable(inst);

    const grow_mem_idx = zamr.aot_runtime.findExportFunc(inst, "grow_mem").?;
    const grow_tbl_idx = zamr.aot_runtime.findExportFunc(inst, "grow_tbl").?;
    var res_buf: [1]zamr.aot_runtime.ScalarResult = undefined;

    const m1 = try zamr.aot_runtime.callFuncScalar(inst, grow_mem_idx, &.{.i32}, &.{.i32}, &.{.{ .i32 = 1 }}, &res_buf);
    try testing.expectEqual(@as(i32, 1), m1[0].i32);
    const m2 = try zamr.aot_runtime.callFuncScalar(inst, grow_mem_idx, &.{.i32}, &.{.i32}, &.{.{ .i32 = 1 }}, &res_buf);
    try testing.expectEqual(@as(i32, -1), m2[0].i32);

    const t1 = try zamr.aot_runtime.callFuncScalar(inst, grow_tbl_idx, &.{.i32}, &.{.i32}, &.{.{ .i32 = 2 }}, &res_buf);
    try testing.expectEqual(@as(i32, 2), t1[0].i32);
    const t2 = try zamr.aot_runtime.callFuncScalar(inst, grow_tbl_idx, &.{.i32}, &.{.i32}, &.{.{ .i32 = 1 }}, &res_buf);
    try testing.expectEqual(@as(i32, -1), t2[0].i32);
}

test "aarch64 codegen: fuel_points and cancel_points emit valid metered cwasm headers" {
    const wasm = try buildTestModule(testing.allocator);
    defer testing.allocator.free(wasm);

    const fuel_cwasm = try zamr.component_aot_compile.compileCoreWasm(testing.allocator, wasm, .{
        .target_arch = .aarch64,
        .fuel_points = true,
    });
    defer testing.allocator.free(fuel_cwasm);
    const fuel_mod = try zamr.aot_loader.load(fuel_cwasm, testing.allocator);
    defer zamr.aot_loader.unload(&fuel_mod, testing.allocator);
    try testing.expect(fuel_mod.isFuelMetered());
    try testing.expect(fuel_mod.hasCancelPoints());

    const cancel_cwasm = try zamr.component_aot_compile.compileCoreWasm(testing.allocator, wasm, .{
        .target_arch = .aarch64,
        .cancel_points = true,
    });
    defer testing.allocator.free(cancel_cwasm);
    const cancel_mod = try zamr.aot_loader.load(cancel_cwasm, testing.allocator);
    defer zamr.aot_loader.unload(&cancel_mod, testing.allocator);
    try testing.expect(!cancel_mod.isFuelMetered());
    try testing.expect(cancel_mod.hasCancelPoints());
}

// ── Part B: End-to-end CLI subprocess tests against built zamr/zamrc ────────

const CliResult = struct {
    exit_code: u8,
    stdout: []u8,
    stderr: []u8,

    fn deinit(self: CliResult, allocator: std.mem.Allocator) void {
        allocator.free(self.stdout);
        allocator.free(self.stderr);
    }
};

fn runBinEnv(
    allocator: std.mem.Allocator,
    io: std.Io,
    bin: []const u8,
    args: []const []const u8,
    environ_map: ?*const std.process.Environ.Map,
) !CliResult {
    var argv: std.ArrayListUnmanaged([]const u8) = .empty;
    defer argv.deinit(allocator);
    try argv.append(allocator, bin);
    try argv.appendSlice(allocator, args);
    const res = try std.process.run(allocator, io, .{
        .argv = argv.items,
        .environ_map = environ_map,
        .stdout_limit = .limited(1024 * 1024),
        .stderr_limit = .limited(1024 * 1024),
    });
    const code: u8 = switch (res.term) {
        .exited => |c| c,
        else => 255,
    };
    return .{ .exit_code = code, .stdout = res.stdout, .stderr = res.stderr };
}

fn runBin(allocator: std.mem.Allocator, io: std.Io, bin: []const u8, args: []const []const u8) !CliResult {
    return runBinEnv(allocator, io, bin, args, null);
}

fn runBinWithInput(
    allocator: std.mem.Allocator,
    io: std.Io,
    bin: []const u8,
    args: []const []const u8,
    input: []const u8,
) !std.process.Child.Term {
    var argv: std.ArrayListUnmanaged([]const u8) = .empty;
    defer argv.deinit(allocator);
    try argv.append(allocator, bin);
    try argv.appendSlice(allocator, args);
    var child = try std.process.spawn(io, .{
        .argv = argv.items,
        .stdin = .pipe,
        .stdout = .ignore,
        .stderr = .ignore,
    });
    errdefer child.kill(io);
    if (child.stdin) |stdin| {
        try stdin.writeStreamingAll(io, input);
        stdin.close(io);
        child.stdin = null;
    }
    return child.wait(io);
}

test "cli e2e: run preserves stream inputs and file diagnostics" {
    const io = testing.io;
    const cwd = std.Io.Dir.cwd();
    var env_map = try testing.environ.createMap(testing.allocator);
    defer env_map.deinit();
    const zamr_bin = env_map.get("ZAMR_BIN") orelse return error.SkipZigTest;
    const zamrc_bin = env_map.get("ZAMRC_BIN") orelse return error.SkipZigTest;
    const wasm_path = "tests/coldstart/noop.wasm";
    try cwd.createDirPath(io, ".zig-cache");
    const cwasm_path = ".zig-cache/cli-stream-input.cwasm";
    defer cwd.deleteFile(io, cwasm_path) catch {};
    const compiled = try runBin(testing.allocator, io, zamrc_bin, &.{ "compile", wasm_path, "-o", cwasm_path });
    defer compiled.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 0), compiled.exit_code);
    const wasm = try cwd.readFileAlloc(io, wasm_path, testing.allocator, .unlimited);
    defer testing.allocator.free(wasm);
    const cwasm = try cwd.readFileAlloc(io, cwasm_path, testing.allocator, .unlimited);
    defer testing.allocator.free(cwasm);
    const can_run_wasm = zamr.config.jit or (zamr.config.interp and !zamr.config.aot);

    // Windows has no path for the standard input.
    if (comptime builtin.os.tag != .windows and builtin.os.tag != .wasi) {
        const inputs: []const []const u8 = if (can_run_wasm) &.{ cwasm, wasm } else &.{cwasm};
        for (inputs) |input| try testing.expectEqual(
            @as(std.process.Child.Term, .{ .exited = 0 }),
            try runBinWithInput(testing.allocator, io, zamr_bin, &.{ "run", "/dev/stdin" }, input),
        );
    }
    if (can_run_wasm) {
        const regular_result = try runBin(testing.allocator, io, zamr_bin, &.{ "run", wasm_path });
        defer regular_result.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), regular_result.exit_code);
    }
    if (builtin.os.tag == .linux) {
        const artifacts: []const []const u8 = if (can_run_wasm) &.{ cwasm_path, wasm_path } else &.{cwasm_path};
        for (artifacts) |artifact| {
            const result = try runBin(testing.allocator, io, "/bin/bash", &.{
                "-c",
                "\"$1\" run <(cat \"$2\")",
                "bash",
                zamr_bin,
                artifact,
            });
            defer result.deinit(testing.allocator);
            try testing.expectEqual(@as(u8, 0), result.exit_code);
        }
    }

    const missing = ".zig-cache/cli-stream-input-missing.wasm";
    const missing_result = try runBin(testing.allocator, io, zamr_bin, &.{ "run", missing });
    defer missing_result.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 1), missing_result.exit_code);
    try testing.expectEqualStrings("Error: '.zig-cache/cli-stream-input-missing.wasm' does not exist\n", missing_result.stderr);

    const directory = ".zig-cache/cli-stream-input-dir";
    cwd.createDirPath(io, directory) catch {};
    defer cwd.deleteTree(io, directory) catch {};
    const directory_result = try runBin(testing.allocator, io, zamr_bin, &.{ "run", directory });
    defer directory_result.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 1), directory_result.exit_code);
    try testing.expect(std.mem.startsWith(u8, directory_result.stderr, "Error: '.zig-cache/cli-stream-input-dir' is a directory"));

    var old = try testing.allocator.dupe(u8, cwasm);
    defer testing.allocator.free(old);
    std.mem.writeInt(u32, old[4..8], 0, .little);
    const old_path = ".zig-cache/cli-stream-input-old.cwasm";
    defer cwd.deleteFile(io, old_path) catch {};
    try cwd.writeFile(io, .{ .sub_path = old_path, .data = old });
    const old_result = try runBin(testing.allocator, io, zamr_bin, &.{ "run", old_path });
    defer old_result.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 1), old_result.exit_code);
    const expected_old = try std.fmt.allocPrint(
        testing.allocator,
        "Error: the .cwasm file has neither version {d} nor {d}; compile it again with this version of zamrc\n",
        .{ zamr.types.aot_version, zamr.types.aot_indexed_memory_version },
    );
    defer testing.allocator.free(expected_old);
    try testing.expectEqualStrings(expected_old, old_result.stderr);

    const large_bad_path = ".zig-cache/cli-stream-input-large-bad.cwasm";
    defer cwd.deleteFile(io, large_bad_path) catch {};
    const large_bad = try testing.allocator.alloc(u8, 1024 * 1024);
    defer testing.allocator.free(large_bad);
    @memset(large_bad, 0);
    @memcpy(large_bad[0..cwasm.len], cwasm);
    std.mem.writeInt(u32, large_bad[60..64], std.math.maxInt(u32), .little);
    try cwd.writeFile(io, .{ .sub_path = large_bad_path, .data = large_bad });
    const large_bad_result = try runBin(testing.allocator, io, zamr_bin, &.{ "run", large_bad_path });
    defer large_bad_result.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 1), large_bad_result.exit_code);
    try testing.expectEqualStrings(
        "Error: failed to load AOT module: error.UnexpectedEnd\n",
        large_bad_result.stderr,
    );

    if (comptime builtin.os.tag != .windows and builtin.os.tag != .wasi) {
        const denied_path = ".zig-cache/cli-stream-input-denied.wasm";
        const denied = try cwd.createFile(io, denied_path, .{ .read = true });
        defer cwd.deleteFile(io, denied_path) catch {};
        defer denied.close(io);
        try denied.writeStreamingAll(io, wasm);
        try denied.setPermissions(io, .fromMode(0));
        defer denied.setPermissions(io, .fromMode(0o600)) catch {};
        const denied_result = try runBin(testing.allocator, io, zamr_bin, &.{ "run", denied_path });
        defer denied_result.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 1), denied_result.exit_code);
        try testing.expectEqualStrings("Error: '.zig-cache/cli-stream-input-denied.wasm' could not be read (permission denied)\n", denied_result.stderr);
    }

    if (comptime zamr.config.aot and can_exec_aot) {
        const component = "tests/regressions/cross-core-trap/http.wasm";
        const output = ".zig-cache/cli-stream-manifest";
        const manifest_path = output ++ "/c.cwasm.json";
        cwd.createDirPath(io, output) catch {};
        defer cwd.deleteTree(io, output) catch {};
        const component_compile = try runBin(testing.allocator, io, zamrc_bin, &.{
            "compile-component",
            component,
            "-o",
            manifest_path,
        });
        defer component_compile.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), component_compile.exit_code);

        const missing_manifest = ".zig-cache/cli-stream-manifest-missing.json";
        const invoke_before_manifest = try runBin(testing.allocator, io, zamr_bin, &.{
            "run",
            "--invoke",
            "foo",
            "--precompiled-manifest",
            missing_manifest,
            component,
        });
        defer invoke_before_manifest.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 2), invoke_before_manifest.exit_code);
        try testing.expectEqualStrings(
            "error: --invoke is only supported for core WebAssembly modules and .cwasm files, not components\n",
            invoke_before_manifest.stderr,
        );

        const fuel_before_manifest = try runBin(testing.allocator, io, zamr_bin, &.{
            "run",
            "--fuel=4294967296",
            "--precompiled-manifest",
            missing_manifest,
            component,
        });
        defer fuel_before_manifest.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 2), fuel_before_manifest.exit_code);
        try testing.expectEqualStrings(
            "error: --fuel value exceeds AOT/JIT u32 fuel limit (4294967295)\n",
            fuel_before_manifest.stderr,
        );

        const missing_config = ".zig-cache/cli-stream-config-missing.json";
        const config_before_manifest = try runBin(testing.allocator, io, zamr_bin, &.{
            "run",
            "--config-store",
            missing_config,
            "--precompiled-manifest",
            missing_manifest,
            component,
        });
        defer config_before_manifest.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 2), config_before_manifest.exit_code);
        try testing.expectEqualStrings(
            "Error: --config-store '.zig-cache/cli-stream-config-missing.json': error.ConfigStoreNotFound\n",
            config_before_manifest.stderr,
        );

        var bad_log_env = try testing.environ.createMap(testing.allocator);
        defer bad_log_env.deinit();
        try bad_log_env.put("ZAMR_LOG_FORMAT", "bad");
        const log_before_manifest = try runBinEnv(testing.allocator, io, zamr_bin, &.{
            "run",
            "--precompiled-manifest",
            missing_manifest,
            component,
        }, &bad_log_env);
        defer log_before_manifest.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 1), log_before_manifest.exit_code);
        try testing.expectEqualStrings(
            "error: ZAMR_LOG_FORMAT='bad' is not one of text|json\n",
            log_before_manifest.stderr,
        );

        const missing_component = ".zig-cache/cli-stream-component-missing.wasm";
        const missing_component_result = try runBin(testing.allocator, io, zamr_bin, &.{
            "run",
            "--precompiled-manifest",
            manifest_path,
            missing_component,
        });
        defer missing_component_result.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 1), missing_component_result.exit_code);
        try testing.expectEqualStrings(
            "Error: '.zig-cache/cli-stream-component-missing.wasm' does not exist\n",
            missing_component_result.stderr,
        );

        const empty_component = ".zig-cache/cli-empty-component.wasm";
        const empty_manifest = ".zig-cache/cli-empty-component.cwasm.json";
        defer cwd.deleteFile(io, empty_component) catch {};
        defer cwd.deleteFile(io, empty_manifest) catch {};
        try cwd.writeFile(io, .{
            .sub_path = empty_component,
            .data = &.{ 0x00, 0x61, 0x73, 0x6d, 0x0d, 0x00, 0x01, 0x00 },
        });
        const empty_compile = try runBin(testing.allocator, io, zamrc_bin, &.{
            "compile-component",
            empty_component,
            "-o",
            empty_manifest,
        });
        defer empty_compile.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), empty_compile.exit_code);
        const empty_result = try runBin(testing.allocator, io, zamr_bin, &.{
            "run",
            empty_component,
        });
        defer empty_result.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 2), empty_result.exit_code);
        try testing.expectEqualStrings(
            "Error: component has no AOT-compiled cores and `zamr run` is AOT-only.\n" ++
                "  See issue #644.\n",
            empty_result.stderr,
        );

        const missing_manifest_result = try runBin(testing.allocator, io, zamr_bin, &.{
            "serve",
            "--precompiled-manifest",
            missing_manifest,
            component,
        });
        defer missing_manifest_result.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 2), missing_manifest_result.exit_code);
        try testing.expectEqualStrings(
            "Error: --precompiled-manifest '.zig-cache/cli-stream-manifest-missing.json': manifest sidecar not found at the given path\n",
            missing_manifest_result.stderr,
        );

        if (comptime builtin.os.tag != .windows and builtin.os.tag != .wasi) {
            const manifest_file = try cwd.openFile(io, manifest_path, .{ .mode = .read_write });
            defer manifest_file.close(io);
            try manifest_file.setPermissions(io, .fromMode(0));
            defer manifest_file.setPermissions(io, .fromMode(0o600)) catch {};
            const denied_manifest_result = try runBin(testing.allocator, io, zamr_bin, &.{
                "serve",
                "--precompiled-manifest",
                manifest_path,
                component,
            });
            defer denied_manifest_result.deinit(testing.allocator);
            try testing.expectEqual(@as(u8, 2), denied_manifest_result.exit_code);
            try testing.expectEqualStrings(
                "Error: --precompiled-manifest '.zig-cache/cli-stream-manifest/c.cwasm.json': manifest sidecar not found at the given path\n",
                denied_manifest_result.stderr,
            );
        }

        var manifest_bytes = try cwd.readFileAlloc(io, manifest_path, testing.allocator, .unlimited);
        defer testing.allocator.free(manifest_bytes);
        var manifest_arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer manifest_arena.deinit();
        const manifest = try std.json.parseFromSliceLeaky(
            zamr.component_aot.Manifest,
            manifest_arena.allocator(),
            manifest_bytes,
            .{ .ignore_unknown_fields = true },
        );
        const module = manifest.modules[0];
        const core_path = try std.fmt.allocPrint(testing.allocator, "{s}/{s}", .{ output, module.path });
        defer testing.allocator.free(core_path);
        const saved_path = try std.fmt.allocPrint(testing.allocator, "{s}.save", .{core_path});
        defer testing.allocator.free(saved_path);
        try cwd.rename(core_path, cwd, saved_path, io);
        const missing_core_result = try runBin(testing.allocator, io, zamr_bin, &.{
            "run",
            "--precompiled-manifest",
            manifest_path,
            component,
        });
        defer missing_core_result.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 2), missing_core_result.exit_code);
        try testing.expectEqualStrings(
            "Error: --precompiled-manifest '.zig-cache/cli-stream-manifest/c.cwasm.json': could not read a .cwasm artifact referenced from the manifest\n",
            missing_core_result.stderr,
        );
        try cwd.rename(saved_path, cwd, core_path, io);

        var old_core = try cwd.readFileAlloc(io, core_path, testing.allocator, .unlimited);
        defer testing.allocator.free(old_core);
        std.mem.writeInt(u32, old_core[4..8], 0, .little);
        try cwd.writeFile(io, .{ .sub_path = core_path, .data = old_core });
        const old_digest = try zamr.component_aot.manifestDigestHex(testing.allocator, old_core);
        const digest_offset = std.mem.indexOf(u8, manifest_bytes, module.digest) orelse return error.TestUnexpectedResult;
        @memcpy(manifest_bytes[digest_offset..][0..old_digest.len], &old_digest);
        const old_sha256 = zamr.component_aot.sha256Hex(old_core);
        const sha256_offset = std.mem.indexOf(u8, manifest_bytes, module.sha256) orelse return error.TestUnexpectedResult;
        @memcpy(manifest_bytes[sha256_offset..][0..old_sha256.len], &old_sha256);
        try cwd.writeFile(io, .{ .sub_path = manifest_path, .data = manifest_bytes });
        const old_core_result = try runBin(testing.allocator, io, zamr_bin, &.{
            "run",
            "--precompiled-manifest",
            manifest_path,
            component,
        });
        defer old_core_result.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 1), old_core_result.exit_code);
        try testing.expect(std.mem.indexOf(
            u8,
            old_core_result.stderr,
            "warning: [aot reject] core module 0 failed AOT load: InvalidVersion\n",
        ) != null);
        try testing.expect(std.mem.endsWith(
            u8,
            old_core_result.stderr,
            "Error: AOT cannot run this component yet. The `zamr` CLI is AOT-only (see [aot reject] log line(s) above for the failing import). Use the library API directly to run on the interpreter (issue #644).\n",
        ));
    }
}

fn expectEnvironment(actual: []const u8, expected: []const []const u8) !void {
    var found: usize = 0;
    var remaining = actual;
    while (remaining.len > 0) {
        const end = std.mem.indexOfScalar(u8, remaining, 0) orelse {
            std.debug.print("environment output lacks a trailing NUL: {any}\n", .{remaining});
            return error.TestUnexpectedResult;
        };
        const entry = remaining[0..end];
        var matches: usize = 0;
        for (expected) |want| {
            if (std.mem.eql(u8, entry, want)) matches += 1;
        }
        try testing.expectEqual(@as(usize, 1), matches);
        found += 1;
        remaining = remaining[end + 1 ..];
    }
    try testing.expectEqual(expected.len, found);
}

test "cli e2e: guest environment is explicit and deduplicated for core modules and components" {
    const io = testing.io;
    const cwd = std.Io.Dir.cwd();
    var parent_env = try testing.environ.createMap(testing.allocator);
    defer parent_env.deinit();
    const zamr_bin = parent_env.get("ZAMR_BIN") orelse return error.SkipZigTest;
    const zamrc_bin = parent_env.get("ZAMRC_BIN") orelse return error.SkipZigTest;
    {
        var f = cwd.openFile(io, zamr_bin, .{}) catch return error.SkipZigTest;
        f.close(io);
    }

    const cache_dir = try cwd.createDirPathOpen(io, ".zig-cache", .{});
    const wasm_name = "cli-guest-env.wasm";
    const cwasm_name = "cli-guest-env.cwasm";
    const zamrc_cwasm_name = "cli-guest-env-zamrc.cwasm";
    const wasm_path = ".zig-cache/" ++ wasm_name;
    const cwasm_path = ".zig-cache/" ++ cwasm_name;
    const zamrc_cwasm_path = ".zig-cache/" ++ zamrc_cwasm_name;
    const wasm = try buildEnvironmentModule(testing.allocator);
    defer testing.allocator.free(wasm);
    try cache_dir.writeFile(io, .{ .sub_path = wasm_name, .data = wasm });
    defer cache_dir.deleteFile(io, wasm_name) catch {};

    const can_run_core_wasm = zamr.config.jit or (zamr.config.interp and !zamr.config.aot);
    const has_aot = zamr.config.aot and can_exec_aot;
    const artifact = if (can_run_core_wasm) wasm_path else if (has_aot) blk: {
        const compile = try runBin(testing.allocator, io, zamrc_bin, &.{ "compile", wasm_path, "-o", cwasm_path });
        defer compile.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), compile.exit_code);
        break :blk cwasm_path;
    } else return error.SkipZigTest;
    defer if (has_aot and !can_run_core_wasm) cache_dir.deleteFile(io, cwasm_name) catch {};

    var child_env = std.process.Environ.Map.init(testing.allocator);
    defer child_env.deinit();
    try child_env.put("A", "host");
    try child_env.put("B", "two");
    try child_env.put("HOST_SET", "from-host");

    {
        const result = try runBinEnv(testing.allocator, io, zamr_bin, &.{ "run", artifact }, &child_env);
        defer result.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), result.exit_code);
        try expectEnvironment(result.stdout, &.{});
    }
    {
        const result = try runBinEnv(testing.allocator, io, zamr_bin, &.{ "run", "--env", "A=1", artifact }, &child_env);
        defer result.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), result.exit_code);
        try expectEnvironment(result.stdout, &.{"A=1"});
    }
    {
        const result = try runBinEnv(testing.allocator, io, zamr_bin, &.{ "run", "--env", "HOST_SET", artifact }, &child_env);
        defer result.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), result.exit_code);
        try expectEnvironment(result.stdout, &.{"HOST_SET=from-host"});
    }
    {
        const result = try runBinEnv(testing.allocator, io, zamr_bin, &.{ "run", "--env", "MISSING", artifact }, &child_env);
        defer result.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), result.exit_code);
        try expectEnvironment(result.stdout, &.{});
    }
    {
        const result = try runBinEnv(testing.allocator, io, zamr_bin, &.{
            "run", "--inherit-env", "--env", "A=1", "--env", "A=2", artifact,
        }, &child_env);
        defer result.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), result.exit_code);
        try expectEnvironment(result.stdout, &.{ "A=2", "B=two", "HOST_SET=from-host" });
    }
    {
        const result = try runBinEnv(testing.allocator, io, zamr_bin, &.{
            "run", "--env", "MISSING=old", "--env", "MISSING", artifact,
        }, &child_env);
        defer result.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), result.exit_code);
        try expectEnvironment(result.stdout, &.{"MISSING=old"});
    }
    {
        const result = try runBinEnv(testing.allocator, io, zamr_bin, &.{ "run", "--env", "", artifact }, &child_env);
        defer result.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), result.exit_code);
        try expectEnvironment(result.stdout, &.{});
    }
    {
        const result = try runBinEnv(testing.allocator, io, zamr_bin, &.{ "run", "--env", "=VALUE", artifact }, &child_env);
        defer result.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), result.exit_code);
        try expectEnvironment(result.stdout, &.{"=VALUE"});
    }

    if (has_aot) {
        defer cache_dir.deleteFile(io, zamrc_cwasm_name) catch {};
        var zamrc_env = std.process.Environ.Map.init(testing.allocator);
        defer zamrc_env.deinit();
        try zamrc_env.put("A", "host");
        try zamrc_env.put("ZAMR_BIN", zamr_bin);
        const result = try runBinEnv(testing.allocator, io, zamrc_bin, &.{
            "run", "--env", "A=1", "-o", zamrc_cwasm_path, wasm_path,
        }, &zamrc_env);
        defer result.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), result.exit_code);
        try expectEnvironment(result.stdout, &.{"A=1"});
    }

    if (has_aot) {
        const component = "tests/wasi-testsuite/tests/rust/testsuite/wasm32-wasip3/cli-env.wasm";
        var component_file = cwd.openFile(io, component, .{}) catch return;
        component_file.close(io);
        const output_dir = ".zig-cache/cli-guest-env-component";
        const manifest = output_dir ++ "/cli-env.cwasm.json";
        cwd.createDirPath(io, output_dir) catch return error.SkipZigTest;
        defer cwd.deleteTree(io, output_dir) catch {};
        const compile = try runBin(testing.allocator, io, zamrc_bin, &.{ "compile-component", "-o", manifest, component });
        defer compile.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), compile.exit_code);

        var component_env = std.process.Environ.Map.init(testing.allocator);
        defer component_env.deinit();
        try component_env.put("foo", "old");
        try component_env.put("baz", "old");
        const result = try runBinEnv(testing.allocator, io, zamr_bin, &.{
            "run",   "--precompiled-manifest", manifest,  "--inherit-env",
            "--env", "foo=ignored",            "--env",   "foo=bar",
            "--env", "baz=42",                 component, "a",
            "b",     "42",
        }, &component_env);
        defer result.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), result.exit_code);
    }
}

test "cli e2e: zamrc serve reports an option without its value" {
    const io = testing.io;
    var parent_env = try testing.environ.createMap(testing.allocator);
    defer parent_env.deinit();
    const zamrc_bin = parent_env.get("ZAMRC_BIN") orelse return error.SkipZigTest;
    for ([_][]const u8{
        "--addr",       "--allow-net",          "--env",
        "--fuel",       "--log-format",         "--log-level",
        "--max-memory", "--max-table-elements", "--precompiled-manifest",
        "--timeout",    "--tls-cert",           "--tls-key",
        "--tls-pem",
    }) |option| {
        errdefer std.debug.print("{s}\n", .{option});
        const result = try runBin(testing.allocator, io, zamrc_bin, &.{ "serve", "app.wasm", option });
        defer result.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 1), result.exit_code);
        try testing.expect(std.mem.indexOf(u8, result.stderr, "requires a value") != null);
    }
}

test "cli e2e: a component opens and drops more files than the host allows at once" {
    if (comptime !(zamr.config.aot and can_exec_aot) or builtin.os.tag == .windows) return error.SkipZigTest;
    const io = testing.io;
    const cwd = std.Io.Dir.cwd();
    var env_map = try testing.environ.createMap(testing.allocator);
    defer env_map.deinit();
    // `zamrc run` starts the `zamr` named by `ZAMR_BIN`.
    const zamr_bin = env_map.get("ZAMR_BIN") orelse return error.SkipZigTest;
    const zamrc_bin = env_map.get("ZAMRC_BIN") orelse return error.SkipZigTest;
    const component = "tests/regressions/resource-release/files.wasm";
    const output = ".zig-cache/cli-resource-release";
    cwd.createDirPath(io, output ++ "/files") catch return error.SkipZigTest;
    defer cwd.deleteTree(io, output) catch {};
    for ([_][]const u8{ "first", "second" }) |name| {
        var path: [64]u8 = undefined;
        try cwd.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&path, output ++ "/files/{s}", .{name}), .data = name });
    }

    const limited = [_][]const u8{ "sh", "-c", "ulimit -n 64 && exec \"$@\"", "sh" };
    const commands = [_][]const []const u8{
        &limited ++ .{ zamrc_bin, "run", "-o", output ++ "/files.cwasm", component, "--map-dir", output ++ "/files::/" },
        &limited ++ .{ zamr_bin, "run", "--map-dir", output ++ "/files::/", component },
    };
    for (commands[0..if (zamr.config.jit) 2 else 1]) |argv| {
        errdefer std.debug.print("{s} {s}\n", .{ argv[4], argv[5] });
        var child = try std.process.spawn(io, .{ .argv = argv, .stdin = .ignore });
        errdefer child.kill(io);
        // The exit code is 0, or the step that went wrong.
        try testing.expectEqual(@as(std.process.Child.Term, .{ .exited = 0 }), try child.wait(io));
    }
}

test "cli e2e: sandbox limits, --invoke, zamrc --fuel-points/--cancel-points, and atomic.wait timeout" {
    const io = testing.io;
    const cwd = std.Io.Dir.cwd();
    var env_map = try testing.environ.createMap(testing.allocator);
    defer env_map.deinit();
    const zamr_bin = env_map.get("ZAMR_BIN") orelse "./zig-out/bin/zamr";
    const zamrc_bin = env_map.get("ZAMRC_BIN") orelse "./zig-out/bin/zamrc";
    {
        var f = cwd.openFile(io, zamr_bin, .{}) catch return error.SkipZigTest;
        f.close(io);
    }

    const cache_dir = try cwd.createDirPathOpen(io, ".zig-cache", .{});
    const wasm_bytes = try buildTestModule(testing.allocator);
    defer testing.allocator.free(wasm_bytes);
    const simd_bytes = try buildV128ParamModule(testing.allocator);
    defer testing.allocator.free(simd_bytes);
    const wait_bytes = try buildAtomicWaitModule(testing.allocator);
    defer testing.allocator.free(wait_bytes);
    const start_bytes = try buildStartAndRunModule(testing.allocator);
    defer testing.allocator.free(start_bytes);

    const wasm_name = "cli-sandbox-1145-test.wasm";
    const simd_name = "cli-sandbox-1145-simd.wasm";
    const wait_name = "cli-sandbox-1145-wait.wasm";
    const start_name = "cli-sandbox-1145-start.wasm";
    const cwasm_unmetered_name = "cli-sandbox-1145-unmetered.cwasm";
    const cwasm_metered_name = "cli-sandbox-1145-metered.cwasm";
    const cwasm_cancel_name = "cli-sandbox-1145-cancel.cwasm";
    const wasm_path = ".zig-cache/" ++ wasm_name;
    const simd_path = ".zig-cache/" ++ simd_name;
    const wait_path = ".zig-cache/" ++ wait_name;
    const start_path = ".zig-cache/" ++ start_name;
    const cwasm_unmetered_path = ".zig-cache/" ++ cwasm_unmetered_name;
    const cwasm_metered_path = ".zig-cache/" ++ cwasm_metered_name;
    const cwasm_cancel_path = ".zig-cache/" ++ cwasm_cancel_name;

    try cache_dir.writeFile(io, .{ .sub_path = wasm_name, .data = wasm_bytes });
    defer cache_dir.deleteFile(io, wasm_name) catch {};
    try cache_dir.writeFile(io, .{ .sub_path = simd_name, .data = simd_bytes });
    defer cache_dir.deleteFile(io, simd_name) catch {};
    try cache_dir.writeFile(io, .{ .sub_path = wait_name, .data = wait_bytes });
    defer cache_dir.deleteFile(io, wait_name) catch {};
    try cache_dir.writeFile(io, .{ .sub_path = start_name, .data = start_bytes });
    defer cache_dir.deleteFile(io, start_name) catch {};

    const has_aot = zamr.config.aot and can_exec_aot;
    const can_run_core_wasm = zamr.config.jit or (zamr.config.interp and !zamr.config.aot);

    if (has_aot) {
        // Produce precompiled artifacts via real `zamrc compile` CLI (testing --fuel-points & --cancel-points!)
        const r_unm = try runBin(testing.allocator, io, zamrc_bin, &.{ "compile", wasm_path, "-o", cwasm_unmetered_path });
        defer r_unm.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), r_unm.exit_code);

        const r_fuel = try runBin(testing.allocator, io, zamrc_bin, &.{ "compile", "--fuel-points", wasm_path, "-o", cwasm_metered_path });
        defer r_fuel.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), r_fuel.exit_code);

        const r_canc = try runBin(testing.allocator, io, zamrc_bin, &.{ "compile", "--cancel-points", wasm_path, "-o", cwasm_cancel_path });
        defer r_canc.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), r_canc.exit_code);
    }
    defer if (has_aot) {
        cache_dir.deleteFile(io, cwasm_unmetered_name) catch {};
        cache_dir.deleteFile(io, cwasm_metered_name) catch {};
        cache_dir.deleteFile(io, cwasm_cancel_name) catch {};
    };

    // 1. Help text includes new flags on both `run` and `serve`
    {
        const r = try runBin(testing.allocator, io, zamr_bin, &.{ "run", "help" });
        defer r.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), r.exit_code);
        try testing.expect(std.mem.indexOf(u8, r.stdout, "--fuel") != null);
        try testing.expect(std.mem.indexOf(u8, r.stdout, "--timeout") != null);
        try testing.expect(std.mem.indexOf(u8, r.stdout, "--max-memory") != null);
        try testing.expect(std.mem.indexOf(u8, r.stdout, "--max-table-elements") != null);
        try testing.expect(std.mem.indexOf(u8, r.stdout, "--invoke") != null);
    }
    {
        const r = try runBin(testing.allocator, io, zamr_bin, &.{ "serve", "help" });
        defer r.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), r.exit_code);
        try testing.expect(std.mem.indexOf(u8, r.stdout, "--fuel") != null);
        try testing.expect(std.mem.indexOf(u8, r.stdout, "--timeout") != null);
        try testing.expect(std.mem.indexOf(u8, r.stdout, "--max-memory") != null);
        try testing.expect(std.mem.indexOf(u8, r.stdout, "--max-table-elements") != null);
    }

    // 2. Legacy --heap-size rejected with exit code 2
    {
        const r = try runBin(testing.allocator, io, zamr_bin, &.{ "run", "--heap-size=65536", wasm_path });
        defer r.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 2), r.exit_code);
        try testing.expect(std.mem.indexOf(u8, r.stderr, "--max-memory") != null);
    }
    {
        const r = try runBin(testing.allocator, io, zamr_bin, &.{ "serve", "--fuel=0", wasm_path });
        defer r.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 2), r.exit_code);
    }

    // 3. Unmetered .cwasm fails closed for BOTH --fuel AND --timeout; zamrc --fuel-points / --cancel-points succeed!
    if (has_aot) {
        const r_no_fuel = try runBin(testing.allocator, io, zamr_bin, &.{ "run", "--fuel", "1000", "--invoke", "spin", cwasm_unmetered_path });
        defer r_no_fuel.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 2), r_no_fuel.exit_code);
        try testing.expect(std.mem.indexOf(u8, r_no_fuel.stderr, "--fuel-points") != null);

        const r_no_to = try runBin(testing.allocator, io, zamr_bin, &.{ "run", "--timeout", "50", "--invoke", "spin", cwasm_unmetered_path });
        defer r_no_to.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 2), r_no_to.exit_code);
        try testing.expect(std.mem.indexOf(u8, r_no_to.stderr, "--cancel-points") != null);

        // Precompiled .cwasm with --invoke works
        const r_inv = try runBin(testing.allocator, io, zamr_bin, &.{ "run", "--invoke=add=19,23", cwasm_unmetered_path });
        defer r_inv.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), r_inv.exit_code);
        try testing.expectEqualStrings("42\n", r_inv.stdout);

        // `zamrc compile --fuel-points` enforces --fuel AND works unmetered without --fuel
        const r_m_fuel = try runBin(testing.allocator, io, zamr_bin, &.{ "run", "--fuel=200", "--invoke", "spin", cwasm_metered_path });
        defer r_m_fuel.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 1), r_m_fuel.exit_code);
        try testing.expect(std.mem.indexOf(u8, r_m_fuel.stderr, "fuel exhausted") != null);

        const r_m_unm = try runBin(testing.allocator, io, zamr_bin, &.{ "run", "--invoke", "count=200", cwasm_metered_path });
        defer r_m_unm.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), r_m_unm.exit_code);
        try testing.expectEqualStrings("200\n", r_m_unm.stdout);

        // `zamrc compile --cancel-points` enforces --timeout
        const r_c_to = try runBin(testing.allocator, io, zamr_bin, &.{ "run", "--timeout=40", "--invoke", "spin", cwasm_cancel_path });
        defer r_c_to.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 1), r_c_to.exit_code);
        try testing.expect(std.mem.indexOf(u8, r_c_to.stderr, "timed out") != null);
    }

    // 4. Full core .wasm test matrix (JIT build or interpreter-only build)
    const target_artifact = if (can_run_core_wasm) wasm_path else if (has_aot) cwasm_metered_path else return;

    // 4a. --invoke: i32, i64, f32, f64, nan/inf, void, multi-value
    {
        const cases = [_]struct { args: []const []const u8, expected: []const u8 }{
            .{ .args = &.{ "run", "--invoke", "add=17,25", target_artifact }, .expected = "42\n" },
            .{ .args = &.{ "run", "--invoke=add=-10,0x20", target_artifact }, .expected = "22\n" },
            .{ .args = &.{ "run", "--invoke", "add64=1000000000000,234567890123", target_artifact }, .expected = "1234567890123\n" },
            .{ .args = &.{ "run", "--invoke", "addf32=1.5,2.25", target_artifact }, .expected = "3.75\n" },
            .{ .args = &.{ "run", "--invoke", "addf64=1.25,2.5", target_artifact }, .expected = "3.75\n" },
            .{ .args = &.{ "run", "--invoke", "addf64=nan,1.0", target_artifact }, .expected = "nan\n" },
            .{ .args = &.{ "run", "--invoke", "addf64=inf,1.0", target_artifact }, .expected = "inf\n" },
            .{ .args = &.{ "run", "--invoke", "noop", target_artifact }, .expected = "" },
            .{ .args = &.{ "run", "--invoke", "swap=10,20", target_artifact }, .expected = "20\n10\n" },
        };
        for (cases) |c| {
            const r = try runBin(testing.allocator, io, zamr_bin, c.args);
            defer r.deinit(testing.allocator);
            try testing.expectEqual(@as(u8, 0), r.exit_code);
            try testing.expectEqualStrings(c.expected, r.stdout);
        }
    }

    // 4b. --invoke validation errors -> exit code 2
    {
        const bad_invokes = [_][]const []const u8{
            &.{ "run", "--invoke", "does_not_exist", target_artifact },
            &.{ "run", "--invoke", "add=1", target_artifact },
            &.{ "run", "--invoke", "add=1,notanint", target_artifact },
        };
        for (bad_invokes) |args| {
            const r = try runBin(testing.allocator, io, zamr_bin, args);
            defer r.deinit(testing.allocator);
            try testing.expectEqual(@as(u8, 2), r.exit_code);
        }
        if (can_run_core_wasm) {
            const r = try runBin(testing.allocator, io, zamr_bin, &.{ "run", "--invoke", "simd_fn=0", simd_path });
            defer r.deinit(testing.allocator);
            try testing.expectEqual(@as(u8, 2), r.exit_code);
        }
    }

    // 4c. --fuel exhaustion on infinite loop, success on bounded loop, shared budget across (start)+export
    {
        const r_fail = try runBin(testing.allocator, io, zamr_bin, &.{ "run", "--fuel", "500", "--invoke", "spin", target_artifact });
        defer r_fail.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 1), r_fail.exit_code);
        try testing.expect(std.mem.indexOf(u8, r_fail.stderr, "fuel exhausted") != null);

        const r_ok = try runBin(testing.allocator, io, zamr_bin, &.{ "run", "--fuel=5000", "--invoke", "count=20", target_artifact });
        defer r_ok.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), r_ok.exit_code);
        try testing.expectEqualStrings("20\n", r_ok.stdout);

        if (can_run_core_wasm) {
            // (start) burns ~40 ticks (AOT) / ~500 ops (interp); run() burns another ~40 / ~500.
            // A budget that fits one half but not both must exhaust fuel!
            const half_budget: []const u8 = if (zamr.config.jit) "60" else "650";
            const full_budget: []const u8 = if (zamr.config.jit) "200" else "5000";
            const r_half = try runBin(testing.allocator, io, zamr_bin, &.{ "run", "--fuel", half_budget, "--invoke", "run", start_path });
            defer r_half.deinit(testing.allocator);
            try testing.expectEqual(@as(u8, 1), r_half.exit_code);
            try testing.expect(std.mem.indexOf(u8, r_half.stderr, "fuel exhausted") != null);

            const r_full = try runBin(testing.allocator, io, zamr_bin, &.{ "run", "--fuel", full_budget, "--invoke", "run", start_path });
            defer r_full.deinit(testing.allocator);
            try testing.expectEqual(@as(u8, 0), r_full.exit_code);
            try testing.expectEqualStrings("42\n", r_full.stdout);
        }
    }

    // 4d. --timeout stops infinite loop and blocking atomic.wait32, and does not delay fast exit
    {
        const t0 = std.Io.Clock.Timestamp.now(io, .awake);
        const r_fast = try runBin(testing.allocator, io, zamr_bin, &.{ "run", "--timeout", "30000", "--invoke", "add=3,4", target_artifact });
        defer r_fast.deinit(testing.allocator);
        const fast_ms = t0.durationTo(std.Io.Clock.Timestamp.now(io, .awake)).raw.toMilliseconds();
        try testing.expectEqual(@as(u8, 0), r_fast.exit_code);
        try testing.expectEqualStrings("7\n", r_fast.stdout);
        try testing.expect(fast_ms < 5_000);

        const r_to = try runBin(testing.allocator, io, zamr_bin, &.{ "run", "--timeout=50", "--invoke", "spin", target_artifact });
        defer r_to.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 1), r_to.exit_code);
        try testing.expect(std.mem.indexOf(u8, r_to.stderr, "timed out") != null);

        if (can_run_core_wasm) {
            const r_wait = try runBin(testing.allocator, io, zamr_bin, &.{ "run", "--timeout=50", "--invoke", "wait32=-1,0", wait_path });
            defer r_wait.deinit(testing.allocator);
            try testing.expectEqual(@as(u8, 1), r_wait.exit_code);
            try testing.expect(std.mem.indexOf(u8, r_wait.stderr, "timed out") != null);
        }
    }

    // 4e. --max-memory caps memory.grow and rejects oversized initial memory
    {
        const r_grow_ok = try runBin(testing.allocator, io, zamr_bin, &.{ "run", "--max-memory", "131072", "--invoke", "grow_mem=1", target_artifact });
        defer r_grow_ok.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), r_grow_ok.exit_code);
        try testing.expectEqualStrings("1\n", r_grow_ok.stdout);

        const r_grow_cap = try runBin(testing.allocator, io, zamr_bin, &.{ "run", "--max-memory=131072", "--invoke", "grow_mem=2", target_artifact });
        defer r_grow_cap.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), r_grow_cap.exit_code);
        try testing.expectEqualStrings("-1\n", r_grow_cap.stdout);

        const r_init_fail = try runBin(testing.allocator, io, zamr_bin, &.{ "run", "--max-memory=32768", "--invoke", "noop", target_artifact });
        defer r_init_fail.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 1), r_init_fail.exit_code);
        try testing.expect(std.mem.indexOf(u8, r_init_fail.stderr, "memory limit exceeded") != null);
    }

    // 4f. --max-table-elements caps table.grow and rejects oversized initial table
    {
        const r_tbl_ok = try runBin(testing.allocator, io, zamr_bin, &.{ "run", "--max-table-elements", "4", "--invoke", "grow_tbl=2", target_artifact });
        defer r_tbl_ok.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), r_tbl_ok.exit_code);
        try testing.expectEqualStrings("2\n", r_tbl_ok.stdout);

        const r_tbl_cap = try runBin(testing.allocator, io, zamr_bin, &.{ "run", "--max-table-elements=4", "--invoke", "grow_tbl=3", target_artifact });
        defer r_tbl_cap.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), r_tbl_cap.exit_code);
        try testing.expectEqualStrings("-1\n", r_tbl_cap.stdout);

        const r_tbl_init = try runBin(testing.allocator, io, zamr_bin, &.{ "run", "--max-table-elements=1", "--invoke", "noop", target_artifact });
        defer r_tbl_init.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 1), r_tbl_init.exit_code);
        try testing.expect(std.mem.indexOf(u8, r_tbl_init.stderr, "table element limit exceeded") != null);
    }

    // 4g. --stack-size works in interpreter-only builds and is rejected in AOT/JIT builds
    {
        const r_stack = try runBin(testing.allocator, io, zamr_bin, &.{ "run", "--stack-size=1024", "--invoke", "add=5,6", target_artifact });
        defer r_stack.deinit(testing.allocator);
        if (comptime zamr.config.interp and !zamr.config.aot) {
            try testing.expectEqual(@as(u8, 0), r_stack.exit_code);
            try testing.expectEqualStrings("11\n", r_stack.stdout);
        } else {
            try testing.expectEqual(@as(u8, 2), r_stack.exit_code);
            try testing.expect(std.mem.indexOf(u8, r_stack.stderr, "--stack-size") != null);
        }
    }
}

test "cli e2e: a component reads stdin to its end" {
    if (comptime !(zamr.config.aot and can_exec_aot)) return error.SkipZigTest;
    const io = testing.io;
    const cwd = std.Io.Dir.cwd();
    var env_map = try testing.environ.createMap(testing.allocator);
    defer env_map.deinit();
    // `zamrc run` starts the `zamr` named by `ZAMR_BIN`.
    const zamr_bin = env_map.get("ZAMR_BIN") orelse return error.SkipZigTest;
    const zamrc_bin = env_map.get("ZAMRC_BIN") orelse return error.SkipZigTest;
    const component = "tests/regressions/stream-end/stdin.wasm";
    const output = ".zig-cache/cli-stream-end";
    cwd.createDirPath(io, output) catch return error.SkipZigTest;
    defer cwd.deleteTree(io, output) catch {};

    const commands = [_][]const []const u8{
        &.{ zamrc_bin, "run", "-o", output ++ "/stdin.cwasm", component },
        &.{ zamr_bin, "run", component },
    };
    for ([_][]const u8{ "", "abcdefgh" }) |input| {
        try cwd.writeFile(io, .{ .sub_path = output ++ "/input", .data = input });
        for (commands[0..if (zamr.config.jit) 2 else 1]) |argv| {
            errdefer std.debug.print("{d} bytes: {s} {s}\n", .{ input.len, argv[0], argv[1] });
            const file = try cwd.openFile(io, output ++ "/input", .{});
            defer file.close(io);
            var child = try std.process.spawn(io, .{ .argv = argv, .stdin = .{ .file = file }, .stdout = .ignore });
            errdefer child.kill(io);
            // The exit code is the number of bytes, or the step that went wrong.
            try testing.expectEqual(@as(std.process.Child.Term, .{ .exited = @intCast(input.len) }), try child.wait(io));
        }
    }
}

test "cli e2e: a module with an import that is not defined does not run" {
    const io = testing.io;
    const cwd = std.Io.Dir.cwd();
    var env_map = try testing.environ.createMap(testing.allocator);
    defer env_map.deinit();
    const zamr_bin = env_map.get("ZAMR_BIN") orelse "./zig-out/bin/zamr";
    const zamrc_bin = env_map.get("ZAMRC_BIN") orelse "./zig-out/bin/zamrc";
    {
        var f = cwd.openFile(io, zamr_bin, .{}) catch return error.SkipZigTest;
        f.close(io);
    }
    const has_aot = zamr.config.aot and can_exec_aot;
    const can_run_core_wasm = zamr.config.jit or (zamr.config.interp and !zamr.config.aot);
    const cache_dir = try cwd.createDirPathOpen(io, ".zig-cache", .{});
    const wasm_name = "cli-unresolved-import.wasm";
    const cwasm_name = "cli-unresolved-import.cwasm";
    defer cache_dir.deleteFile(io, wasm_name) catch {};
    defer cache_dir.deleteFile(io, cwasm_name) catch {};

    const long_name: *const [4096]u8 = &@splat('x');
    const cases = [_]struct { wat: []const u8, wasm: ?[]const u8 = null, message: ?[]const u8 = null }{
        .{
            .wat = "(module (import \"env\" \"missing\" (func $m)) (func (export \"_start\") (call $m)))",
            .message = "import `env::missing` is not defined",
        },
        .{
            .wat = "(module (import \"env\" \"unused\" (func)) (func (export \"_start\")))",
            .message = "import `env::unused` is not defined",
        },
        .{
            .wat = "(module (import \"env\" \"start\" (func $m)) (start $m) (func (export \"_start\")))",
            .message = "import `env::start` is not defined",
        },
        .{
            .wat = "(module (import \"env\" \"missing\" (func)) (memory 1) (data (i32.const 65535) \"ab\") (func (export \"_start\")))",
            .message = "import `env::missing` is not defined",
        },
        .{
            .wat = "(module (memory 1) (data (i32.const 65535) \"ab\") (func (export \"_start\")))",
            .message = "DataSegmentOutOfBounds",
        },
        .{
            .wat = "(module (import \"env\" \"g\" (global $g i32)) (func (export \"_start\") (drop (global.get $g))))",
            .message = "import `env::g` is not defined",
        },
        .{
            .wat = "(module (import \"env\" \"memory\" (memory 1)) (func (export \"_start\")))",
            .message = "import `env::memory` is not defined",
        },
        .{
            .wat = "(module (import \"env\" \"t\" (table 1 funcref)) (func (export \"_start\")))",
            .message = "import `env::t` is not defined",
        },
        .{
            .wat = "(module (import \"env\" \"e\" (tag)) (func (export \"_start\")))",
            .message = "import `env::e` is not defined",
        },
        .{
            .wat = "(module (import \"wasi_snapshot_preview1\" \"no_such_call\" (func)) (func (export \"_start\")))",
            .message = "import `wasi_snapshot_preview1::no_such_call` is not defined",
        },
        .{
            .wat = "(module (import \"wasi_snapshot_preview1\" \"a\\1b[2Jb\\0ac\" (func)) (func (export \"_start\")))",
            .message = "import `wasi_snapshot_preview1::a\\x1b[2Jb\\nc` is not defined",
        },
        .{
            .wat = "(module (import \"env\" \"" ++ long_name ++ "\" (global i32)) (func (export \"_start\")))",
            .message = "import `env::" ++ long_name[0..128] ++ "...` is not defined",
        },
        .{
            .wat = "(module (import \"wasi_snapshot_preview1\" \"fd_close\" (func $c (param i64) (result i32))) (func (export \"_start\") (drop (call $c (i64.const 1)))))",
            .message = "import `wasi_snapshot_preview1::fd_close` has an incompatible type",
        },
        .{
            .wat = "(module (import \"wasi_snapshot_preview1\" \"fd_close\" (func $c (param i32) (result i64))) (func (export \"_start\") (drop (call $c (i32.const 1)))))",
            .message = "import `wasi_snapshot_preview1::fd_close` has an incompatible type",
        },
        .{
            .wat = "(module (import \"spectest\" \"print_i32\" (func $p (param i64))) (func (export \"_start\") (call $p (i64.const 1))))",
            .message = "import `spectest::print_i32` has an incompatible type",
        },
        .{ .wat = "(module (import \"spectest\" \"print_i32\" (func $p (param i32))) (func (export \"_start\") (call $p (i32.const 1))))" },
        .{ .wat = "(module (import \"wasi_unstable\" \"sched_yield\" (func $y (result i32))) (func (export \"_start\") (drop (call $y))))" },
        .{
            // The text parser does not know shared memories.
            .wat = "(module (import \"env\" \"memory\" (memory 1 1 shared)) (import \"wasi\" \"thread-spawn\" (func (param i32) (result i32))) (func (export \"_start\")))",
            .wasm = "\x00asm\x01\x00\x00\x00\x01\x09\x02\x60\x01\x7f\x01\x7f\x60\x00\x00" ++
                "\x02\x24\x02\x03env\x06memory\x02\x03\x01\x01\x04wasi\x0cthread-spawn\x00\x00" ++
                "\x03\x02\x01\x01\x07\x0a\x01\x06_start\x00\x01\x0a\x04\x01\x02\x00\x0b",
        },
    };
    for (cases) |case| {
        errdefer std.debug.print("{s}\n", .{case.wat});
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const wasm = case.wasm orelse blk: {
            var module = try zabt.text.Parser.parseModule(arena.allocator(), case.wat);
            break :blk try zabt.binary.writer.writeModule(arena.allocator(), &module);
        };
        try cache_dir.writeFile(io, .{ .sub_path = wasm_name, .data = wasm });

        var artifacts: [2][]const u8 = undefined;
        var count: usize = 0;
        if (can_run_core_wasm) {
            artifacts[count] = ".zig-cache/" ++ wasm_name;
            count += 1;
        }
        if (has_aot) {
            const compiled = try runBin(testing.allocator, io, zamrc_bin, &.{ "compile", ".zig-cache/" ++ wasm_name, "-o", ".zig-cache/" ++ cwasm_name });
            defer compiled.deinit(testing.allocator);
            try testing.expectEqual(@as(u8, 0), compiled.exit_code);
            artifacts[count] = ".zig-cache/" ++ cwasm_name;
            count += 1;
        }
        for (artifacts[0..count]) |artifact| {
            const r = try runBin(testing.allocator, io, zamr_bin, &.{ "run", artifact });
            defer r.deinit(testing.allocator);
            errdefer std.debug.print("{s}: exit code {d}\n{s}\n", .{ artifact, r.exit_code, r.stderr });
            try testing.expectEqual(@as(u8, if (case.message == null) 0 else 1), r.exit_code);
            if (case.message) |message| {
                try testing.expect(std.mem.indexOf(u8, r.stderr, message) != null);
                // Nothing else shows the name as it is.
                try testing.expect(std.mem.indexOfScalar(u8, r.stderr, 0x1b) == null);
                try testing.expect(std.mem.indexOf(u8, r.stderr, long_name[0..129]) == null);
            }
        }
    }
}

test "cli e2e: an unresolved import in a component traps" {
    if (comptime !(zamr.config.aot and can_exec_aot)) return error.SkipZigTest;
    const io = testing.io;
    const cwd = std.Io.Dir.cwd();
    var env_map = try testing.environ.createMap(testing.allocator);
    defer env_map.deinit();
    // `zamrc run` starts the `zamr` named by `ZAMR_BIN`.
    const zamr_bin = env_map.get("ZAMR_BIN") orelse return error.SkipZigTest;
    const zamrc_bin = env_map.get("ZAMRC_BIN") orelse return error.SkipZigTest;
    const output = "cli-unresolved-component";
    cwd.createDirPath(io, ".zig-cache/" ++ output) catch return error.SkipZigTest;
    defer cwd.deleteTree(io, ".zig-cache/" ++ output) catch {};

    const cases = [_]struct { component: []const u8, import: []const u8 }{
        .{ .component = "tests/regressions/unresolved-import/component.wasm", .import = "wasi_snapshot_preview1.no_such_call" },
        .{ .component = "tests/regressions/unresolved-import/ignored-result.wasm", .import = "env.missing\\x1b[1m" },
        .{ .component = "tests/regressions/unresolved-import/sibling.wasm", .import = "env.missing" },
        .{ .component = "tests/regressions/unresolved-import/shared-table.wasm", .import = "env.missing" },
    };
    for (cases) |case| {
        const runs = [_]struct { bin: []const u8, args: []const []const u8, enabled: bool = true }{
            .{ .bin = zamrc_bin, .args = &.{ "run", "-o", ".zig-cache/" ++ output ++ "/component.cwasm", case.component } },
            .{ .bin = zamr_bin, .args = &.{ "run", case.component }, .enabled = zamr.config.jit },
        };
        for (runs) |run| {
            if (!run.enabled) continue;
            const r = try runBin(testing.allocator, io, run.bin, run.args);
            defer r.deinit(testing.allocator);
            errdefer std.debug.print("{s} {s}: exit code {d}\n{s}\n", .{ run.bin, case.component, r.exit_code, r.stderr });
            try testing.expectEqual(@as(u8, 1), r.exit_code);
            try testing.expect(std.mem.indexOf(u8, r.stderr, "trapped") != null);
            try testing.expect(std.mem.indexOf(u8, r.stderr, case.import) != null);
            try testing.expect(std.mem.indexOfScalar(u8, r.stderr, 0x1b) == null);
            // No false alarm about a damaged stack.
            try testing.expect(std.mem.indexOf(u8, r.stderr, "trap decoder") == null);
        }
    }
}

test "cli e2e: a component owns the error of a failed write" {
    if (comptime !(zamr.config.aot and can_exec_aot) or builtin.os.tag != .linux) return error.SkipZigTest;
    const io = testing.io;
    const cwd = std.Io.Dir.cwd();
    var env_map = try testing.environ.createMap(testing.allocator);
    defer env_map.deinit();
    // `zamrc run` starts the `zamr` named by `ZAMR_BIN`.
    const zamr_bin = env_map.get("ZAMR_BIN") orelse return error.SkipZigTest;
    const zamrc_bin = env_map.get("ZAMRC_BIN") orelse return error.SkipZigTest;
    const component = "tests/regressions/stream-end/failure.wasm";
    const output = ".zig-cache/cli-stream-failure";
    cwd.createDirPath(io, output) catch return error.SkipZigTest;
    defer cwd.deleteTree(io, output) catch {};

    const commands = [_][]const []const u8{
        &.{ zamrc_bin, "run", "-o", output ++ "/failure.cwasm", component },
        &.{ zamr_bin, "run", component },
    };
    const full = try cwd.openFile(io, "/dev/full", .{ .mode = .write_only });
    defer full.close(io);
    // Normal use, use after the drop, and a second drop. The last two trap.
    for ([_][]const u8{ "n", "u", "d" }, [_]u8{ 0, 1, 1 }) |mode, code| {
        try cwd.writeFile(io, .{ .sub_path = output ++ "/input", .data = mode });
        for (commands[0..if (zamr.config.jit) 2 else 1]) |argv| {
            errdefer std.debug.print("{s}: {s} {s}\n", .{ mode, argv[0], argv[1] });
            const file = try cwd.openFile(io, output ++ "/input", .{});
            defer file.close(io);
            var child = try std.process.spawn(io, .{ .argv = argv, .stdin = .{ .file = file }, .stdout = .{ .file = full }, .stderr = .{ .file = full } });
            errdefer child.kill(io);
            try testing.expectEqual(@as(std.process.Child.Term, .{ .exited = code }), try child.wait(io));
        }
    }
}
