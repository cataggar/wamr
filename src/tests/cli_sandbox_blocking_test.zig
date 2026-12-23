//! Regression tests for issue #1145 review follow-ups:
//!   * Interrupting blocking WASI `poll_oneoff` clock waits under `--timeout`
//!   * Interrupting component `wasi:io/poll` `pollable.block` under `--timeout`
//!   * WASI-threads (`-Dlib_wasi_threads=true`): `_start` spawning a spinning
//!     worker and returning normally under `--timeout=100` (watchdog outlives
//!     `endThreadGroup` with no dangling pointer or hang) and rejecting `--fuel`.

const std = @import("std");
const builtin = @import("builtin");
const wamr = @import("wamr");

const testing = std.testing;

const can_exec_aot = switch (builtin.cpu.arch) {
    .x86_64, .aarch64 => true,
    else => false,
};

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

fn appendFuncBody(code: *std.ArrayListUnmanaged(u8), allocator: std.mem.Allocator, locals: []const u8, body: []const u8) !void {
    try appendUleb(code, allocator, @intCast(locals.len + body.len));
    try code.appendSlice(allocator, locals);
    try code.appendSlice(allocator, body);
}

/// Core Wasm module that calls `wasi_snapshot_preview1.poll_oneoff` with a
/// 30-second relative monotonic clock subscription (offset 0) from `_start`.
fn buildPollOneoffSleepModule(allocator: std.mem.Allocator) ![]u8 {
    var wasm: std.ArrayListUnmanaged(u8) = .empty;
    errdefer wasm.deinit(allocator);
    try wasm.appendSlice(allocator, &.{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 });

    // Types: 0 = (i32,i32,i32,i32)->i32, 1 = ()->()
    try appendSection(&wasm, allocator, 1, &.{
        2,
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

    // Import: wasi_snapshot_preview1.poll_oneoff -> func 0 (type 0)
    var imp_sec: std.ArrayListUnmanaged(u8) = .empty;
    defer imp_sec.deinit(allocator);
    try appendUleb(&imp_sec, allocator, 1);
    const mod_name = "wasi_snapshot_preview1";
    const fn_name = "poll_oneoff";
    try appendUleb(&imp_sec, allocator, mod_name.len);
    try imp_sec.appendSlice(allocator, mod_name);
    try appendUleb(&imp_sec, allocator, fn_name.len);
    try imp_sec.appendSlice(allocator, fn_name);
    try imp_sec.appendSlice(allocator, &.{ 0x00, 0x00 });
    try appendSection(&wasm, allocator, 2, imp_sec.items);

    // Local func 1: _start (type 1)
    try appendSection(&wasm, allocator, 3, &.{ 1, 1 });
    // Memory: (memory 1)
    try appendSection(&wasm, allocator, 5, &.{ 1, 0x00, 0x01 });

    // Exports: "memory" (mem 0), "_start" (func 1)
    var exp_sec: std.ArrayListUnmanaged(u8) = .empty;
    defer exp_sec.deinit(allocator);
    try appendUleb(&exp_sec, allocator, 2);
    try exp_sec.appendSlice(allocator, &.{ 6, 'm', 'e', 'm', 'o', 'r', 'y', 0x02, 0 });
    try exp_sec.appendSlice(allocator, &.{ 6, '_', 's', 't', 'a', 'r', 't', 0x00, 1 });
    try appendSection(&wasm, allocator, 7, exp_sec.items);

    // Code: poll_oneoff(in=0, out=64, nsubs=1, ret=128); drop; end
    var code_sec: std.ArrayListUnmanaged(u8) = .empty;
    defer code_sec.deinit(allocator);
    try appendUleb(&code_sec, allocator, 1);
    try appendFuncBody(&code_sec, allocator, &.{0}, &.{
        0x41, 0x00, // in=0
        0x41, 0xC0, 0x00, // out=64 (sleb128)
        0x41, 0x01, // nsubs=1
        0x41, 0x80, 0x01, // ret=128 (sleb128)
        0x10, 0x00, // call poll_oneoff
        0x1A, // drop
        0x0B, // end
    });
    try appendSection(&wasm, allocator, 10, code_sec.items);

    // Data segment: 48-byte WASI clock subscription at offset 0 (CLOCKID_MONOTONIC, 30s relative)
    var sub: [48]u8 = @splat(0);
    sub[8] = 0; // EVENTTYPE_CLOCK
    std.mem.writeInt(u32, sub[16..20], 1, .little); // CLOCKID_MONOTONIC
    std.mem.writeInt(u64, sub[24..32], 30 * std.time.ns_per_s, .little); // 30s
    var data_sec: std.ArrayListUnmanaged(u8) = .empty;
    defer data_sec.deinit(allocator);
    try data_sec.appendSlice(allocator, &.{ 1, 0x00, 0x41, 0x00, 0x0B });
    try appendUleb(&data_sec, allocator, sub.len);
    try data_sec.appendSlice(allocator, &sub);
    try appendSection(&wasm, allocator, 11, data_sec.items);

    return wasm.toOwnedSlice(allocator);
}

/// Core Wasm module importing `wasi.thread-spawn`: `_start` spawns a worker
/// (`wasi_thread_start`) that signals `[0] = 1` and spins forever, while
/// `_start` waits for `[0] >= 1` and then RETURNS NORMALLY.
fn buildSpawnSpinAndReturnModule(allocator: std.mem.Allocator) ![]u8 {
    var wasm: std.ArrayListUnmanaged(u8) = .empty;
    errdefer wasm.deinit(allocator);
    try wasm.appendSlice(allocator, &.{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 });

    // Types: 0 = (i32)->i32, 1 = (i32,i32)->(), 2 = ()->()
    try appendSection(&wasm, allocator, 1, &.{
        3,
        0x60,
        1,
        0x7F,
        1,
        0x7F,
        0x60,
        2,
        0x7F,
        0x7F,
        0,
        0x60,
        0,
        0,
    });

    // Import: wasi.thread-spawn -> func 0 (type 0)
    var imp_sec: std.ArrayListUnmanaged(u8) = .empty;
    defer imp_sec.deinit(allocator);
    try appendUleb(&imp_sec, allocator, 1);
    const mname = "wasi";
    const fname = "thread-spawn";
    try appendUleb(&imp_sec, allocator, mname.len);
    try imp_sec.appendSlice(allocator, mname);
    try appendUleb(&imp_sec, allocator, fname.len);
    try imp_sec.appendSlice(allocator, fname);
    try imp_sec.appendSlice(allocator, &.{ 0x00, 0x00 });
    try appendSection(&wasm, allocator, 2, imp_sec.items);

    // Local funcs: func 1 = wasi_thread_start (type 1), func 2 = _start (type 2)
    try appendSection(&wasm, allocator, 3, &.{ 2, 1, 2 });
    // Shared memory: min=1, max=8, shared (flags=0x03)
    try appendSection(&wasm, allocator, 5, &.{ 1, 0x03, 0x01, 0x08 });
    // Globals: __stack_pointer (mut i32 = 4096), __heap_base (const i32 = 8192)
    try appendSection(&wasm, allocator, 6, &.{
        2,
        0x7F, 0x01, 0x41, 0x80, 0x20, 0x0B, // mut i32 4096
        0x7F, 0x00, 0x41, 0x80, 0xC0, 0x00, 0x0B, // const i32 8192
    });

    // Exports: memory, __stack_pointer, __heap_base, wasi_thread_start, _start
    var exp_sec: std.ArrayListUnmanaged(u8) = .empty;
    defer exp_sec.deinit(allocator);
    try appendUleb(&exp_sec, allocator, 5);
    const exports = [_]struct { name: []const u8, kind: u8, idx: u32 }{
        .{ .name = "memory", .kind = 0x02, .idx = 0 },
        .{ .name = "__stack_pointer", .kind = 0x03, .idx = 0 },
        .{ .name = "__heap_base", .kind = 0x03, .idx = 1 },
        .{ .name = "wasi_thread_start", .kind = 0x00, .idx = 1 },
        .{ .name = "_start", .kind = 0x00, .idx = 2 },
    };
    for (exports) |e| {
        try appendUleb(&exp_sec, allocator, @intCast(e.name.len));
        try exp_sec.appendSlice(allocator, e.name);
        try exp_sec.append(allocator, e.kind);
        try appendUleb(&exp_sec, allocator, e.idx);
    }
    try appendSection(&wasm, allocator, 7, exp_sec.items);

    var code_sec: std.ArrayListUnmanaged(u8) = .empty;
    defer code_sec.deinit(allocator);
    try appendUleb(&code_sec, allocator, 2);

    // func 1 (wasi_thread_start): atomic.rmw.add(0, 1); drop; loop br 0 end; end
    try appendFuncBody(&code_sec, allocator, &.{0}, &.{
        0x41, 0x00,
        0x41, 0x01,
        0xFE, 0x1E, 0x02, 0x00, // i32.atomic.rmw.add align=2 offset=0
        0x1A, // drop
        0x03, 0x40, 0x0C, 0x00, 0x0B, // loop br 0 end
        0x0B,
    });

    // func 2 (_start): spawn(0) > 0; wait until [0] >= 1; return normally!
    try appendFuncBody(&code_sec, allocator, &.{0}, &.{
        0x41, 0x00,
        0x10, 0x00, // call thread-spawn
        0x41, 0x00,
        0x4C, // i32.le_s
        0x04, 0x40, 0x00, 0x0B, // if unreachable end
        0x02, 0x40, // block
        0x03, 0x40, // loop
        0x41, 0x00,
        0xFE, 0x10, 0x02, 0x00, // i32.atomic.load align=2 offset=0
        0x41, 0x01,
        0x4F, // i32.ge_u
        0x0D, 0x01, // br_if 1 (block)
        0x0C, 0x00, // br 0 (loop)
        0x0B, // end loop
        0x0B, // end block
        0x0B, // end _start (returns normally!)
    });
    try appendSection(&wasm, allocator, 10, code_sec.items);
    return wasm.toOwnedSlice(allocator);
}

const CliResult = struct {
    exit_code: u8,
    stdout: []u8,
    stderr: []u8,

    fn deinit(self: CliResult, allocator: std.mem.Allocator) void {
        allocator.free(self.stdout);
        allocator.free(self.stderr);
    }
};

fn runBin(allocator: std.mem.Allocator, io: std.Io, bin: []const u8, args: []const []const u8) !CliResult {
    var argv: std.ArrayListUnmanaged([]const u8) = .empty;
    defer argv.deinit(allocator);
    try argv.append(allocator, bin);
    try argv.appendSlice(allocator, args);
    const res = try std.process.run(allocator, io, .{
        .argv = argv.items,
        .stdout_limit = .limited(1024 * 1024),
        .stderr_limit = .limited(1024 * 1024),
    });
    const code: u8 = switch (res.term) {
        .exited => |c| c,
        else => 255,
    };
    return .{ .exit_code = code, .stdout = res.stdout, .stderr = res.stderr };
}

test "sandbox: --timeout interrupts blocking WASI poll_oneoff clock sleep promptly" {
    if (comptime builtin.single_threaded) return error.SkipZigTest;
    const io = testing.io;
    const cwd = std.Io.Dir.cwd();

    var env_map = try testing.environ.createMap(testing.allocator);
    defer env_map.deinit();
    const wamr_bin = env_map.get("WAMR_BIN") orelse "./zig-out/bin/wamr";
    const wamrc_bin = env_map.get("WAMRC_BIN") orelse "./zig-out/bin/wamrc";
    {
        var f = cwd.openFile(io, wamr_bin, .{}) catch return error.SkipZigTest;
        f.close(io);
    }

    const cache_dir = cwd.openDir(io, ".zig-cache", .{}) catch return error.SkipZigTest;
    const wasm_bytes = try buildPollOneoffSleepModule(testing.allocator);
    defer testing.allocator.free(wasm_bytes);

    const wasm_name = "cli-sandbox-1145-poll-sleep.wasm";
    const cwasm_name = "cli-sandbox-1145-poll-sleep.cwasm";
    const wasm_path = ".zig-cache/" ++ wasm_name;
    const cwasm_path = ".zig-cache/" ++ cwasm_name;
    try cache_dir.writeFile(io, .{ .sub_path = wasm_name, .data = wasm_bytes });
    defer cache_dir.deleteFile(io, wasm_name) catch {};

    const can_run_core_wasm = wamr.config.jit or (wamr.config.interp and !wamr.config.aot);
    const has_aot = wamr.config.aot and can_exec_aot;
    const target_path = if (can_run_core_wasm) wasm_path else if (has_aot) blk: {
        const rc = try runBin(testing.allocator, io, wamrc_bin, &.{ "compile", "--cancel-points", wasm_path, "-o", cwasm_path });
        defer rc.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), rc.exit_code);
        break :blk cwasm_path;
    } else return;
    defer if (!can_run_core_wasm and has_aot) cache_dir.deleteFile(io, cwasm_name) catch {};

    const t0 = std.Io.Clock.Timestamp.now(io, .awake);
    const r = try runBin(testing.allocator, io, wamr_bin, &.{ "run", "--timeout=50", target_path });
    defer r.deinit(testing.allocator);
    const elapsed_ms = t0.durationTo(std.Io.Clock.Timestamp.now(io, .awake)).raw.toMilliseconds();

    try testing.expectEqual(@as(u8, 1), r.exit_code);
    try testing.expect(std.mem.indexOf(u8, r.stderr, "timed out") != null);
    try testing.expect(elapsed_ms < 5_000);
}

test "sandbox: component pollable.block stops promptly when sandbox_cancelled fires" {
    if (comptime builtin.single_threaded) return error.SkipZigTest;
    const ctypes = wamr.component_types;
    var adapter = wamr.wasi_cli_adapter.WasiCliAdapter.init(testing.allocator);
    defer adapter.deinit();

    const imports_decl = [_]ctypes.ImportDecl{
        .{ .name = "wasi:clocks/monotonic-clock@0.2.6", .desc = .{ .instance = 0 } },
        .{ .name = "wasi:io/poll@0.2.6", .desc = .{ .instance = 0 } },
    };
    const comp = ctypes.Component{
        .core_modules = &.{},
        .core_instances = &.{},
        .core_types = &.{},
        .components = &.{},
        .instances = &.{},
        .aliases = &.{},
        .types = &.{},
        .canons = &.{},
        .imports = &imports_decl,
        .exports = &.{},
    };
    const ci = try wamr.component_instance.instantiate(&comp, testing.allocator);
    defer ci.deinit();

    var providers: std.StringHashMapUnmanaged(wamr.component_instance.ImportBinding) = .empty;
    defer providers.deinit(testing.allocator);
    try wamr.wasi_cli_adapter.populateWasiProviders(&adapter, &comp, &providers);

    const clock_inst = providers.get("wasi:clocks/monotonic-clock@0.2.6").?.host_instance;
    const poll_inst = providers.get("wasi:io/poll@0.2.6").?.host_instance;
    const sub_dur = clock_inst.members.get("subscribe-duration").?.func;
    const block_fn = poll_inst.members.get("[method]pollable.block").?.func;

    var sub_res = [_]wamr.component_instance.InterfaceValue{.{ .u32 = 0 }};
    try sub_dur.call.?(sub_dur.context, ci, &.{.{ .u64 = 30 * std.time.ns_per_s }}, &sub_res, testing.allocator);
    const pollable_handle = sub_res[0].handle;

    adapter.sandbox_cancelled.store(false, .release);
    adapter.sandbox_timeout_active.store(true, .release);
    defer {
        adapter.sandbox_timeout_active.store(false, .release);
        adapter.sandbox_cancelled.store(false, .release);
    }

    const io = std.Io.Threaded.global_single_threaded.io();
    var wd = wamr.timeout_watchdog.Watchdog.init(io);
    try wd.start(50, struct {
        fn cb(ctx: ?*anyopaque) void {
            const a: *wamr.wasi_cli_adapter.WasiCliAdapter = @ptrCast(@alignCast(ctx.?));
            a.sandbox_cancelled.store(true, .release);
        }
    }.cb, @ptrCast(&adapter), true);
    defer wd.stop();

    const t0 = std.Io.Clock.Timestamp.now(io, .awake);
    try testing.expectError(
        error.ExecutionTimedOut,
        block_fn.call.?(block_fn.context, ci, &.{.{ .handle = pollable_handle }}, &.{}, testing.allocator),
    );
    wd.stop();
    const elapsed_ms = t0.durationTo(std.Io.Clock.Timestamp.now(io, .awake)).raw.toMilliseconds();
    try testing.expect(wd.didTimeout());
    try testing.expect(elapsed_ms < 2_000);
}

test "wasi-threads sandbox: _start spawns spinning worker and returns under --timeout=100; --fuel rejected" {
    if (comptime !wamr.config.lib_wasi_threads or builtin.single_threaded) return error.SkipZigTest;
    const io = testing.io;
    const cwd = std.Io.Dir.cwd();

    var env_map = try testing.environ.createMap(testing.allocator);
    defer env_map.deinit();
    const wamr_bin = env_map.get("WAMR_BIN") orelse "./zig-out/bin/wamr";
    const wamrc_bin = env_map.get("WAMRC_BIN") orelse "./zig-out/bin/wamrc";
    {
        var f = cwd.openFile(io, wamr_bin, .{}) catch return error.SkipZigTest;
        f.close(io);
    }

    const cache_dir = cwd.openDir(io, ".zig-cache", .{}) catch return error.SkipZigTest;
    const wasm_bytes = try buildSpawnSpinAndReturnModule(testing.allocator);
    defer testing.allocator.free(wasm_bytes);

    const wasm_name = "cli-sandbox-1145-spawn-spin.wasm";
    const cwasm_name = "cli-sandbox-1145-spawn-spin.cwasm";
    const wasm_path = ".zig-cache/" ++ wasm_name;
    const cwasm_path = ".zig-cache/" ++ cwasm_name;
    try cache_dir.writeFile(io, .{ .sub_path = wasm_name, .data = wasm_bytes });
    defer cache_dir.deleteFile(io, wasm_name) catch {};

    const can_run_core_wasm = wamr.config.jit or (wamr.config.interp and !wamr.config.aot);
    const has_aot = wamr.config.aot and can_exec_aot;
    const target_path = if (can_run_core_wasm) wasm_path else if (has_aot) blk: {
        const rc = try runBin(testing.allocator, io, wamrc_bin, &.{ "compile", "--cancel-points", wasm_path, "-o", cwasm_path });
        defer rc.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), rc.exit_code);
        break :blk cwasm_path;
    } else return;
    defer if (!can_run_core_wasm and has_aot) cache_dir.deleteFile(io, cwasm_name) catch {};

    // 1. --timeout=100 stops the orphaned spinning worker cleanly during endThreadGroup
    const t0 = std.Io.Clock.Timestamp.now(io, .awake);
    const r_to = try runBin(testing.allocator, io, wamr_bin, &.{ "run", "--timeout=100", target_path });
    defer r_to.deinit(testing.allocator);
    const elapsed_ms = t0.durationTo(std.Io.Clock.Timestamp.now(io, .awake)).raw.toMilliseconds();
    try testing.expectEqual(@as(u8, 1), r_to.exit_code);
    try testing.expect(std.mem.indexOf(u8, r_to.stderr, "timed out") != null);
    try testing.expect(elapsed_ms < 5_000);

    // 2. --fuel fails closed on wasi:threads modules (exit code 2)
    const r_fuel = try runBin(testing.allocator, io, wamr_bin, &.{ "run", "--fuel=1000", target_path });
    defer r_fuel.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 2), r_fuel.exit_code);
    try testing.expect(std.mem.indexOf(u8, r_fuel.stderr, "--fuel is not supported") != null);
}

/// Core Wasm module calling `wasi_snapshot_preview1.fd_read(0, iovs=0, 1, nread=16)`
/// from `_start`, blocking on an idle stdin pipe until data arrives or timeout fires.
fn buildStdinReadModule(allocator: std.mem.Allocator) ![]u8 {
    var wasm: std.ArrayListUnmanaged(u8) = .empty;
    errdefer wasm.deinit(allocator);
    try wasm.appendSlice(allocator, &.{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 });

    // Types: 0 = (i32,i32,i32,i32)->i32, 1 = ()->()
    try appendSection(&wasm, allocator, 1, &.{
        2,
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

    // Import: wasi_snapshot_preview1.fd_read -> func 0 (type 0)
    var imp_sec: std.ArrayListUnmanaged(u8) = .empty;
    defer imp_sec.deinit(allocator);
    try appendUleb(&imp_sec, allocator, 1);
    const mod_name = "wasi_snapshot_preview1";
    const fn_name = "fd_read";
    try appendUleb(&imp_sec, allocator, mod_name.len);
    try imp_sec.appendSlice(allocator, mod_name);
    try appendUleb(&imp_sec, allocator, fn_name.len);
    try imp_sec.appendSlice(allocator, fn_name);
    try imp_sec.appendSlice(allocator, &.{ 0x00, 0x00 });
    try appendSection(&wasm, allocator, 2, imp_sec.items);

    try appendSection(&wasm, allocator, 3, &.{ 1, 1 });
    try appendSection(&wasm, allocator, 5, &.{ 1, 0x00, 0x01 });

    var exp_sec: std.ArrayListUnmanaged(u8) = .empty;
    defer exp_sec.deinit(allocator);
    try appendUleb(&exp_sec, allocator, 2);
    try exp_sec.appendSlice(allocator, &.{ 6, 'm', 'e', 'm', 'o', 'r', 'y', 0x02, 0 });
    try exp_sec.appendSlice(allocator, &.{ 6, '_', 's', 't', 'a', 'r', 't', 0x00, 1 });
    try appendSection(&wasm, allocator, 7, exp_sec.items);

    var code_sec: std.ArrayListUnmanaged(u8) = .empty;
    defer code_sec.deinit(allocator);
    try appendUleb(&code_sec, allocator, 1);
    try appendFuncBody(&code_sec, allocator, &.{0}, &.{
        0x41, 0x00, // fd=0 (stdin)
        0x41, 0x00, // iovs=0
        0x41, 0x01, // iovs_len=1
        0x41, 0x10, // nread=16
        0x10, 0x00, // call fd_read
        0x1A, // drop
        0x0B, // end
    });
    try appendSection(&wasm, allocator, 10, code_sec.items);

    // iov at offset 0: { buf = 32, len = 64 }
    var iov: [8]u8 = undefined;
    std.mem.writeInt(u32, iov[0..4], 32, .little);
    std.mem.writeInt(u32, iov[4..8], 64, .little);
    var data_sec: std.ArrayListUnmanaged(u8) = .empty;
    defer data_sec.deinit(allocator);
    try data_sec.appendSlice(allocator, &.{ 1, 0x00, 0x41, 0x00, 0x0B });
    try appendUleb(&data_sec, allocator, iov.len);
    try data_sec.appendSlice(allocator, &iov);
    try appendSection(&wasm, allocator, 11, data_sec.items);

    return wasm.toOwnedSlice(allocator);
}

test "sandbox: --timeout interrupts blocking fd_read(0) on idle stdin pipe" {
    if (comptime builtin.single_threaded) return error.SkipZigTest;
    const io = testing.io;
    const cwd = std.Io.Dir.cwd();

    var env_map = try testing.environ.createMap(testing.allocator);
    defer env_map.deinit();
    const wamr_bin = env_map.get("WAMR_BIN") orelse "./zig-out/bin/wamr";
    const wamrc_bin = env_map.get("WAMRC_BIN") orelse "./zig-out/bin/wamrc";
    {
        var f = cwd.openFile(io, wamr_bin, .{}) catch return error.SkipZigTest;
        f.close(io);
    }

    const cache_dir = cwd.openDir(io, ".zig-cache", .{}) catch return error.SkipZigTest;
    const wasm_bytes = try buildStdinReadModule(testing.allocator);
    defer testing.allocator.free(wasm_bytes);

    const wasm_name = "cli-sandbox-1145-stdin-read.wasm";
    const cwasm_name = "cli-sandbox-1145-stdin-read.cwasm";
    const wasm_path = ".zig-cache/" ++ wasm_name;
    const cwasm_path = ".zig-cache/" ++ cwasm_name;
    try cache_dir.writeFile(io, .{ .sub_path = wasm_name, .data = wasm_bytes });
    defer cache_dir.deleteFile(io, wasm_name) catch {};

    const can_run_core_wasm = wamr.config.jit or (wamr.config.interp and !wamr.config.aot);
    const has_aot = wamr.config.aot and can_exec_aot;
    const target_path = if (can_run_core_wasm) wasm_path else if (has_aot) blk: {
        const rc = try runBin(testing.allocator, io, wamrc_bin, &.{ "compile", "--cancel-points", wasm_path, "-o", cwasm_path });
        defer rc.deinit(testing.allocator);
        try testing.expectEqual(@as(u8, 0), rc.exit_code);
        break :blk cwasm_path;
    } else return;
    defer if (!can_run_core_wasm and has_aot) cache_dir.deleteFile(io, cwasm_name) catch {};

    const t0 = std.Io.Clock.Timestamp.now(io, .awake);
    var child = try std.process.spawn(io, .{
        .argv = &.{ wamr_bin, "run", "--timeout=100", target_path },
        .stdin = .pipe,
        .stdout = .pipe,
        .stderr = .pipe,
    });
    // Hold child.stdin open (idle pipe) until child.wait(io) cleans up all pipes!
    errdefer child.kill(io);

    var stderr_buf: std.ArrayListUnmanaged(u8) = .empty;
    defer stderr_buf.deinit(testing.allocator);
    if (child.stderr) |stderr_file| {
        var tmp: [256]u8 = undefined;
        while (true) {
            const n = stderr_file.readStreaming(io, &.{&tmp}) catch break;
            if (n == 0) break;
            try stderr_buf.appendSlice(testing.allocator, tmp[0..n]);
        }
    }
    const term = try child.wait(io);
    const elapsed_ms = t0.durationTo(std.Io.Clock.Timestamp.now(io, .awake)).raw.toMilliseconds();

    const code: u8 = switch (term) {
        .exited => |c| c,
        else => 255,
    };
    try testing.expectEqual(@as(u8, 1), code);
    try testing.expect(std.mem.indexOf(u8, stderr_buf.items, "timed out") != null);
    try testing.expect(elapsed_ms < 5_000);
}

/// Core Wasm module that loops calling `fd_read(0, iovs=0, 1, nread=16)` until EOF
/// (nread == 0), modeling a guest that reads partial stdin data then awaits more.
fn buildStdinLoopReadModule(allocator: std.mem.Allocator) ![]u8 {
    var wasm: std.ArrayListUnmanaged(u8) = .empty;
    errdefer wasm.deinit(allocator);
    try wasm.appendSlice(allocator, &.{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 });

    try appendSection(&wasm, allocator, 1, &.{
        2,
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

    var imp_sec: std.ArrayListUnmanaged(u8) = .empty;
    defer imp_sec.deinit(allocator);
    try appendUleb(&imp_sec, allocator, 1);
    const mod_name = "wasi_snapshot_preview1";
    const fn_name = "fd_read";
    try appendUleb(&imp_sec, allocator, mod_name.len);
    try imp_sec.appendSlice(allocator, mod_name);
    try appendUleb(&imp_sec, allocator, fn_name.len);
    try imp_sec.appendSlice(allocator, fn_name);
    try imp_sec.appendSlice(allocator, &.{ 0x00, 0x00 });
    try appendSection(&wasm, allocator, 2, imp_sec.items);

    try appendSection(&wasm, allocator, 3, &.{ 1, 1 });
    try appendSection(&wasm, allocator, 5, &.{ 1, 0x00, 0x01 });

    var exp_sec: std.ArrayListUnmanaged(u8) = .empty;
    defer exp_sec.deinit(allocator);
    try appendUleb(&exp_sec, allocator, 2);
    try exp_sec.appendSlice(allocator, &.{ 6, 'm', 'e', 'm', 'o', 'r', 'y', 0x02, 0 });
    try exp_sec.appendSlice(allocator, &.{ 6, '_', 's', 't', 'a', 'r', 't', 0x00, 1 });
    try appendSection(&wasm, allocator, 7, exp_sec.items);

    var code_sec: std.ArrayListUnmanaged(u8) = .empty;
    defer code_sec.deinit(allocator);
    try appendUleb(&code_sec, allocator, 1);
    try appendFuncBody(&code_sec, allocator, &.{0}, &.{
        0x03, 0x40, // loop
        0x41, 0x00, // fd=0 (stdin)
        0x41, 0x00, // iovs=0
        0x41, 0x01, // iovs_len=1
        0x41, 0x10, // nread=16
        0x10, 0x00, // call fd_read
        0x45, // i32.eqz (errno == 0)
        0x04, 0x40, // if
        0x41, 0x10, // i32.const 16
        0x28, 0x02, 0x00, // i32.load (nread)
        0x0D, 0x01, // br_if 1 (continue loop while nread > 0)
        0x0B, // end if
        0x0B, // end loop
        0x0B, // end func
    });
    try appendSection(&wasm, allocator, 10, code_sec.items);

    var iov: [8]u8 = undefined;
    std.mem.writeInt(u32, iov[0..4], 32, .little);
    std.mem.writeInt(u32, iov[4..8], 64, .little);
    var data_sec: std.ArrayListUnmanaged(u8) = .empty;
    defer data_sec.deinit(allocator);
    try data_sec.appendSlice(allocator, &.{ 1, 0x00, 0x41, 0x00, 0x0B });
    try appendUleb(&data_sec, allocator, iov.len);
    try data_sec.appendSlice(allocator, &iov);
    try appendSection(&wasm, allocator, 11, data_sec.items);

    return wasm.toOwnedSlice(allocator);
}

test "sandbox: partial stdin bytes return immediately and subsequent read honors --timeout" {
    if (comptime builtin.single_threaded) return error.SkipZigTest;
    const io = testing.io;
    const cwd = std.Io.Dir.cwd();

    var env_map = try testing.environ.createMap(testing.allocator);
    defer env_map.deinit();
    const wamr_bin = env_map.get("WAMR_BIN") orelse "./zig-out/bin/wamr";
    const wamrc_bin = env_map.get("WAMRC_BIN") orelse "./zig-out/bin/wamrc";
    {
        var f = cwd.openFile(io, wamr_bin, .{}) catch return error.SkipZigTest;
        f.close(io);
    }

    const cache_dir = cwd.openDir(io, ".zig-cache", .{}) catch return error.SkipZigTest;
    const can_run_core_wasm = wamr.config.jit or (wamr.config.interp and !wamr.config.aot);
    const has_aot = wamr.config.aot and can_exec_aot;
    if (!can_run_core_wasm and !has_aot) return;

    // 1. Single fd_read(0, len=64) receiving only "hi" on an open pipe must return
    // immediately (exit 0) instead of looping for 64 bytes past --timeout.
    {
        const wasm_bytes = try buildStdinReadModule(testing.allocator);
        defer testing.allocator.free(wasm_bytes);
        const wasm_name = "cli-sandbox-1145-stdin-partial.wasm";
        const cwasm_name = "cli-sandbox-1145-stdin-partial.cwasm";
        const wasm_path = ".zig-cache/" ++ wasm_name;
        const cwasm_path = ".zig-cache/" ++ cwasm_name;
        try cache_dir.writeFile(io, .{ .sub_path = wasm_name, .data = wasm_bytes });
        defer cache_dir.deleteFile(io, wasm_name) catch {};

        const target_path = if (can_run_core_wasm) wasm_path else blk: {
            const rc = try runBin(testing.allocator, io, wamrc_bin, &.{ "compile", "--cancel-points", wasm_path, "-o", cwasm_path });
            defer rc.deinit(testing.allocator);
            try testing.expectEqual(@as(u8, 0), rc.exit_code);
            break :blk cwasm_path;
        };
        defer if (!can_run_core_wasm) cache_dir.deleteFile(io, cwasm_name) catch {};

        const t0 = std.Io.Clock.Timestamp.now(io, .awake);
        var child = try std.process.spawn(io, .{
            .argv = &.{ wamr_bin, "run", "--timeout=200", target_path },
            .stdin = .pipe,
            .stdout = .pipe,
            .stderr = .pipe,
        });
        errdefer child.kill(io);

        // Write partial bytes ("hi" < 64) and leave stdin open!
        if (child.stdin) |stdin_file| {
            try stdin_file.writeStreamingAll(io, "hi");
        }
        const term = try child.wait(io);
        const elapsed_ms = t0.durationTo(std.Io.Clock.Timestamp.now(io, .awake)).raw.toMilliseconds();
        const code: u8 = switch (term) {
            .exited => |c| c,
            else => 255,
        };
        try testing.expectEqual(@as(u8, 0), code);
        try testing.expect(elapsed_ms < 5_000);
    }

    // 2. Looping fd_read(0, len=64) receiving "hi" on an open pipe must read "hi",
    // then interrupt the second blocking read promptly at --timeout.
    {
        const wasm_bytes = try buildStdinLoopReadModule(testing.allocator);
        defer testing.allocator.free(wasm_bytes);
        const wasm_name = "cli-sandbox-1145-stdin-loop.wasm";
        const cwasm_name = "cli-sandbox-1145-stdin-loop.cwasm";
        const wasm_path = ".zig-cache/" ++ wasm_name;
        const cwasm_path = ".zig-cache/" ++ cwasm_name;
        try cache_dir.writeFile(io, .{ .sub_path = wasm_name, .data = wasm_bytes });
        defer cache_dir.deleteFile(io, wasm_name) catch {};

        const target_path = if (can_run_core_wasm) wasm_path else blk: {
            const rc = try runBin(testing.allocator, io, wamrc_bin, &.{ "compile", "--cancel-points", wasm_path, "-o", cwasm_path });
            defer rc.deinit(testing.allocator);
            try testing.expectEqual(@as(u8, 0), rc.exit_code);
            break :blk cwasm_path;
        };
        defer if (!can_run_core_wasm) cache_dir.deleteFile(io, cwasm_name) catch {};

        const t0 = std.Io.Clock.Timestamp.now(io, .awake);
        var child = try std.process.spawn(io, .{
            .argv = &.{ wamr_bin, "run", "--timeout=150", target_path },
            .stdin = .pipe,
            .stdout = .pipe,
            .stderr = .pipe,
        });
        errdefer child.kill(io);

        if (child.stdin) |stdin_file| {
            try stdin_file.writeStreamingAll(io, "hi");
        }
        var stderr_buf: std.ArrayListUnmanaged(u8) = .empty;
        defer stderr_buf.deinit(testing.allocator);
        if (child.stderr) |stderr_file| {
            var tmp: [256]u8 = undefined;
            while (true) {
                const n = stderr_file.readStreaming(io, &.{&tmp}) catch break;
                if (n == 0) break;
                try stderr_buf.appendSlice(testing.allocator, tmp[0..n]);
            }
        }
        const term = try child.wait(io);
        const elapsed_ms = t0.durationTo(std.Io.Clock.Timestamp.now(io, .awake)).raw.toMilliseconds();
        const code: u8 = switch (term) {
            .exited => |c| c,
            else => 255,
        };
        try testing.expectEqual(@as(u8, 1), code);
        try testing.expect(std.mem.indexOf(u8, stderr_buf.items, "timed out") != null);
        try testing.expect(elapsed_ms < 5_000);
    }
}

test "http2 serve: per-request --fuel and --timeout enforced on h2c streams" {
    if (comptime !can_exec_aot or builtin.single_threaded) return error.SkipZigTest;
    const ctypes = wamr.component_types;
    const streams = wamr.wasi_p2_streams;

    // Core wasm module exporting `handle(i32, i32) -> ()` that spins forever.
    const spin_core = [_]u8{
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        0x01, 0x06, 0x01, 0x60, 0x02, 0x7F, 0x7F, 0x00,
        0x03, 0x02, 0x01, 0x00, 0x07, 0x0A, 0x01, 0x06,
        'h',  'a',  'n',  'd',  'l',  'e',  0x00, 0x00,
        0x0A, 0x09, 0x01, 0x07, 0x00, 0x03, 0x40, 0x0C,
        0x00, 0x0B, 0x0B,
    };

    const cwasm = try wamr.component_aot_compile.compileCoreWasm(testing.allocator, &spin_core, .{
        .pass_preset = .fast,
        .fuel_points = true,
        .cancel_points = true,
    });
    defer testing.allocator.free(cwasm);

    const core_modules = [_]ctypes.CoreModule{.{ .data = &spin_core }};
    const res_type_idx: u32 = 100;
    const t0_params = [_]ctypes.NamedValType{
        .{ .name = "request", .type = .{ .own = res_type_idx } },
        .{ .name = "response-out", .type = .{ .own = res_type_idx } },
    };
    const type_defs = [_]ctypes.TypeDef{
        .{ .func = .{ .params = &t0_params, .results = .none } },
    };
    const aliases_decl = [_]ctypes.Alias{
        .{ .instance_export = .{ .sort = .{ .core = .func }, .instance_idx = 0, .name = "handle" } },
    };
    const canons = [_]ctypes.Canon{
        .{ .lift = .{ .core_func_idx = 0, .type_idx = 0, .opts = &.{} } },
    };
    const core_insts = [_]ctypes.CoreInstanceExpr{
        .{ .instantiate = .{ .module_idx = 0, .args = &.{} } },
    };
    const comp_inline_exp = [_]ctypes.InlineExport{
        .{ .name = "handle", .sort_idx = .{ .sort = .func, .idx = 0 } },
    };
    const instances = [_]ctypes.InstanceExpr{
        .{ .exports = &comp_inline_exp },
    };
    const exports_decl = [_]ctypes.ExportDecl{
        .{
            .name = "wasi:http/incoming-handler@0.2.6",
            .desc = .{ .instance = 0 },
            .sort_idx = .{ .sort = .instance, .idx = 0 },
        },
    };
    const component = ctypes.Component{
        .core_modules = &core_modules,
        .core_instances = &core_insts,
        .core_types = &.{},
        .components = &.{},
        .instances = &instances,
        .aliases = &aliases_decl,
        .types = &type_defs,
        .canons = &canons,
        .imports = &.{},
        .exports = &exports_decl,
    };

    const pcs = [_]wamr.component_core_backend.PrecompiledCore{
        .{ .module_idx = 0, .cwasm_bytes = cwasm, .core_wasm = &spin_core },
    };
    const options: wamr.component_instance.Options = .{
        .precompiled_cores = &pcs,
        .aot_only = true,
    };

    // Minimal valid RFC 9113 h2c prior-knowledge client request:
    //   preface + empty SETTINGS + HEADERS(stream=1, END_STREAM|END_HEADERS, GET / http localhost)
    const h2_req = "PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n" ++
        [_]u8{ 0, 0, 0, 0x04, 0x00, 0, 0, 0, 0 } ++
        [_]u8{ 0, 0, 14, 0x01, 0x05, 0, 0, 0, 1 } ++
        [_]u8{ 0x82, 0x84, 0x86, 0x41, 9 } ++ "localhost";

    // Case 1: HTTP/2 per-request fuel exhaustion -> 503 "fuel exhausted\n"
    {
        const inst = try wamr.component_instance.instantiateWithOptions(&component, testing.allocator, options);
        defer inst.deinit();
        var adapter = wamr.wasi_cli_adapter.WasiCliAdapter.init(testing.allocator);
        defer adapter.deinit();
        adapter.http_request_fuel = 300;
        var in_stream = streams.InputStream.fromBuffer(h2_req);
        var out_stream = streams.OutputStream.toBuffer();
        defer out_stream.deinit(testing.allocator);
        adapter.serveOneHttpConnectionStream(inst, "wasi:http/incoming-handler@0.2.6/handle", &in_stream, &out_stream);
        try testing.expect(std.mem.indexOf(u8, out_stream.getBufferContents(), "fuel exhausted\n") != null);
    }

    // Case 2: HTTP/2 per-request timeout -> 504 "request timed out\n"
    {
        const inst = try wamr.component_instance.instantiateWithOptions(&component, testing.allocator, options);
        defer inst.deinit();
        var adapter = wamr.wasi_cli_adapter.WasiCliAdapter.init(testing.allocator);
        defer adapter.deinit();
        adapter.http_request_fuel = null;
        adapter.http_request_timeout_ms = 40;
        var in_stream = streams.InputStream.fromBuffer(h2_req);
        var out_stream = streams.OutputStream.toBuffer();
        defer out_stream.deinit(testing.allocator);
        adapter.serveOneHttpConnectionStream(inst, "wasi:http/incoming-handler@0.2.6/handle", &in_stream, &out_stream);
        try testing.expect(std.mem.indexOf(u8, out_stream.getBufferContents(), "request timed out\n") != null);

        // The timeout is a trap: it ends this instance, but not the process.
        try testing.expect(inst.hasTrapped());
        if (comptime wamr.config.lib_wasi_threads) {
            try testing.expect(!inst.thread_manager.isProcessTerminating());
        }
    }

    // Case 3: the instance that replaces the timed-out one serves the next request.
    {
        const inst = try wamr.component_instance.instantiateWithOptions(&component, testing.allocator, options);
        defer inst.deinit();
        var adapter = wamr.wasi_cli_adapter.WasiCliAdapter.init(testing.allocator);
        defer adapter.deinit();
        adapter.http_request_fuel = 300;
        adapter.http_request_timeout_ms = null;
        var in_stream = streams.InputStream.fromBuffer(h2_req);
        var out_stream = streams.OutputStream.toBuffer();
        defer out_stream.deinit(testing.allocator);
        adapter.serveOneHttpConnectionStream(inst, "wasi:http/incoming-handler@0.2.6/handle", &in_stream, &out_stream);
        try testing.expect(std.mem.indexOf(u8, out_stream.getBufferContents(), "fuel exhausted\n") != null);
    }
}
