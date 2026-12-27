const std = @import("std");
const builtin = @import("builtin");
const zamr = @import("zamr");

const testing = std.testing;
const byte_count = 1024 * 1024;
const chunk_size = 4096;
const fixture_dir = "tests/regressions/pipe-nonblock/";
const transfer_signal = 0x7f;

const can_exec_aot = switch (builtin.cpu.arch) {
    .x86_64, .aarch64 => true,
    else => false,
};

const Direction = enum { read, write };

const Transfer = struct {
    fd: std.posix.fd_t,
    direction: Direction,
    total: usize = 0,
    failed: bool = false,

    fn sleep(ns: isize) void {
        const ts: std.posix.timespec = .{
            .sec = @divTrunc(ns, std.time.ns_per_s),
            .nsec = @mod(ns, std.time.ns_per_s),
        };
        _ = std.posix.system.nanosleep(&ts, null);
    }

    fn run(self: *Transfer) void {
        defer _ = std.os.linux.close(self.fd);
        var buffer: [chunk_size]u8 = @splat('x');
        while (self.total < byte_count) {
            const len = @min(buffer.len, byte_count - self.total);
            const rc = switch (self.direction) {
                .read => std.os.linux.read(self.fd, buffer[0..len].ptr, len),
                .write => std.os.linux.write(self.fd, buffer[0..len].ptr, len),
            };
            switch (std.os.linux.errno(rc)) {
                .SUCCESS => {
                    if (rc == 0) break;
                    self.total += @intCast(rc);
                },
                .INTR => continue,
                else => {
                    self.failed = true;
                    return;
                },
            }
            sleep(std.time.ns_per_ms);
        }
    }
};

const RunResult = struct {
    code: u8,
    stdout: []u8,
    stderr: []u8,

    fn deinit(self: RunResult) void {
        testing.allocator.free(self.stdout);
        testing.allocator.free(self.stderr);
    }
};

fn runBin(io: std.Io, argv: []const []const u8) !RunResult {
    const result = try std.process.run(testing.allocator, io, .{
        .argv = argv,
        .stdout_limit = .limited(1024 * 1024),
        .stderr_limit = .limited(1024 * 1024),
    });
    return .{
        .code = switch (result.term) {
            .exited => |code| code,
            else => 255,
        },
        .stdout = result.stdout,
        .stderr = result.stderr,
    };
}

fn duplicateFd(fd: std.posix.fd_t) !std.posix.fd_t {
    const rc = std.os.linux.dup(fd);
    if (std.os.linux.errno(rc) != .SUCCESS) return error.DuplicateFailed;
    return @intCast(rc);
}

fn waitForTransferSignal(fd: std.posix.fd_t) !void {
    var poll_fds = [_]std.posix.pollfd{.{
        .fd = fd,
        .events = std.posix.POLL.IN,
        .revents = 0,
    }};
    try testing.expectEqual(@as(usize, 1), try std.posix.poll(&poll_fds, 10_000));
    try testing.expect(poll_fds[0].revents & std.posix.POLL.IN != 0);

    var signal: [1]u8 = undefined;
    const rc = std.os.linux.read(fd, &signal, signal.len);
    try testing.expectEqual(std.os.linux.E.SUCCESS, std.os.linux.errno(rc));
    try testing.expectEqual(@as(usize, 1), rc);
    try testing.expectEqual(@as(u8, transfer_signal), signal[0]);
}

fn runTransfer(
    io: std.Io,
    zamr_bin: []const u8,
    target: []const u8,
    direction: Direction,
) !void {
    var child = try std.process.spawn(io, .{
        .argv = &.{ zamr_bin, "run", target },
        .stdin = if (direction == .read) .pipe else .ignore,
        .stdout = .pipe,
        .stderr = if (direction == .write) .pipe else .inherit,
    });
    errdefer child.kill(io);

    const file = if (direction == .read) child.stdin.? else child.stdout.?;
    const signal_file = if (direction == .read) child.stdout.? else child.stderr.?;
    try waitForTransferSignal(signal_file.handle);
    var transfer = Transfer{
        .fd = try duplicateFd(file.handle),
        .direction = if (direction == .read) .write else .read,
    };
    const thread = try std.Thread.spawn(.{}, Transfer.run, .{&transfer});
    const wait_result = child.wait(io);
    thread.join();
    const term = try wait_result;

    try testing.expectEqual(
        @as(std.process.Child.Term, .{ .exited = 0 }),
        term,
    );
    try testing.expect(!transfer.failed);
    try testing.expectEqual(@as(usize, byte_count), transfer.total);
}

fn getFlags(fd: std.posix.fd_t) !usize {
    const rc = std.os.linux.fcntl(fd, std.os.linux.F.GETFL, 0);
    if (std.os.linux.errno(rc) != .SUCCESS) return error.GetFlagsFailed;
    return rc;
}

fn runFlagOutcome(
    io: std.Io,
    zamr_bin: []const u8,
    target: []const u8,
    export_name: ?[]const u8,
    expected_exit: u8,
) !void {
    var input: [2]i32 = undefined;
    var output: [2]i32 = undefined;
    var errors: [2]i32 = undefined;
    if (std.os.linux.errno(std.os.linux.pipe2(&input, .{})) != .SUCCESS or
        std.os.linux.errno(std.os.linux.pipe2(&output, .{})) != .SUCCESS or
        std.os.linux.errno(std.os.linux.pipe2(&errors, .{})) != .SUCCESS)
        return error.SkipZigTest;
    const all_fds = [_]i32{
        input[0], input[1], output[0], output[1], errors[0], errors[1],
    };
    defer {
        for (all_fds) |fd| _ = std.os.linux.close(fd);
    }

    const watched = [_]std.posix.fd_t{ input[0], output[1], errors[1] };
    var before: [watched.len]usize = undefined;
    for (watched, 0..) |fd, i| before[i] = try getFlags(fd);

    const stdin_file: std.Io.File = .{ .handle = input[0], .flags = .{ .nonblocking = false } };
    const stdout_file: std.Io.File = .{ .handle = output[1], .flags = .{ .nonblocking = false } };
    const stderr_file: std.Io.File = .{ .handle = errors[1], .flags = .{ .nonblocking = false } };
    const with_invoke = [_][]const u8{ zamr_bin, "run", "--invoke", export_name orelse "", target };
    const ordinary = [_][]const u8{ zamr_bin, "run", target };
    const argv: []const []const u8 = if (export_name == null) &ordinary else &with_invoke;
    var child = try std.process.spawn(io, .{
        .argv = argv,
        .stdin = .{ .file = stdin_file },
        .stdout = .{ .file = stdout_file },
        .stderr = .{ .file = stderr_file },
    });
    errdefer child.kill(io);
    const term = try child.wait(io);
    try testing.expectEqual(
        @as(std.process.Child.Term, .{ .exited = expected_exit }),
        term,
    );
    for (watched, 0..) |fd, i|
        try testing.expectEqual(before[i], try getFlags(fd));
}

test "nonblocking Preview 1 pipes preserve bytes and host flags" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const io = testing.io;
    var env = try testing.environ.createMap(testing.allocator);
    defer env.deinit();
    const zamr_bin = env.get("ZAMR_BIN") orelse "./zig-out/bin/zamr";
    const zamrc_bin = env.get("ZAMRC_BIN") orelse "./zig-out/bin/zamrc";

    const can_run_core_wasm = zamr.config.jit or (zamr.config.interp and !zamr.config.aot);
    const has_aot = zamr.config.aot and can_exec_aot;
    if (!can_run_core_wasm and !has_aot) return;

    const write_wasm = fixture_dir ++ "write.wasm";
    const read_wasm = fixture_dir ++ "read.wasm";
    const flags_wasm = fixture_dir ++ "flags.wasm";
    try std.Io.Dir.cwd().createDirPath(io, ".zig-cache");
    const write_aot = ".zig-cache/pipe-nonblock-write.cwasm";
    const read_aot = ".zig-cache/pipe-nonblock-read.cwasm";
    const flags_aot = ".zig-cache/pipe-nonblock-flags.cwasm";
    const write_target = if (can_run_core_wasm) write_wasm else write_aot;
    const read_target = if (can_run_core_wasm) read_wasm else read_aot;
    const flags_target = if (can_run_core_wasm) flags_wasm else flags_aot;

    if (!can_run_core_wasm) {
        inline for (.{
            .{ write_wasm, write_aot },
            .{ read_wasm, read_aot },
            .{ flags_wasm, flags_aot },
        }) |paths| {
            const result = try runBin(io, &.{ zamrc_bin, "compile", paths[0], "-o", paths[1] });
            defer result.deinit();
            try testing.expectEqual(@as(u8, 0), result.code);
        }
    }
    defer if (!can_run_core_wasm) {
        std.Io.Dir.cwd().deleteFile(io, write_aot) catch {};
        std.Io.Dir.cwd().deleteFile(io, read_aot) catch {};
        std.Io.Dir.cwd().deleteFile(io, flags_aot) catch {};
    };

    try runTransfer(io, zamr_bin, write_target, .write);
    try runTransfer(io, zamr_bin, read_target, .read);
    try runFlagOutcome(io, zamr_bin, flags_target, null, 0);
    try runFlagOutcome(io, zamr_bin, flags_target, "trap", 1);
    try runFlagOutcome(io, zamr_bin, flags_target, "exit", 7);
}

test "timeout interrupts blocking fd_write on a nonblocking host pipe" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const io = testing.io;
    var env = try testing.environ.createMap(testing.allocator);
    defer env.deinit();
    const zamr_bin = env.get("ZAMR_BIN") orelse "./zig-out/bin/zamr";
    const zamrc_bin = env.get("ZAMRC_BIN") orelse "./zig-out/bin/zamrc";
    const can_run_core_wasm = zamr.config.jit or (zamr.config.interp and !zamr.config.aot);
    const has_aot = zamr.config.aot and can_exec_aot;
    if (!can_run_core_wasm and !has_aot) return;

    const wasm_path = fixture_dir ++ "timeout-write.wasm";
    try std.Io.Dir.cwd().createDirPath(io, ".zig-cache");
    const aot_path = ".zig-cache/pipe-timeout-write.cwasm";
    const target = if (can_run_core_wasm) wasm_path else blk: {
        const result = try runBin(
            io,
            &.{ zamrc_bin, "compile", "--cancel-points", wasm_path, "-o", aot_path },
        );
        defer result.deinit();
        try testing.expectEqual(@as(u8, 0), result.code);
        break :blk aot_path;
    };
    defer if (!can_run_core_wasm) std.Io.Dir.cwd().deleteFile(io, aot_path) catch {};

    var output: [2]i32 = undefined;
    if (std.os.linux.errno(std.os.linux.pipe2(&output, .{ .NONBLOCK = true })) != .SUCCESS)
        return error.SkipZigTest;
    defer _ = std.os.linux.close(output[0]);
    defer _ = std.os.linux.close(output[1]);
    var fill: [4096]u8 = @splat('f');
    while (std.os.linux.errno(
        std.os.linux.write(output[1], &fill, fill.len),
    ) == .SUCCESS) {}

    const stdout_file: std.Io.File = .{
        .handle = output[1],
        .flags = .{ .nonblocking = true },
    };
    const started = std.Io.Clock.Timestamp.now(io, .awake);
    var child = try std.process.spawn(io, .{
        .argv = &.{ zamr_bin, "run", "--timeout=100", target },
        .stdout = .{ .file = stdout_file },
        .stderr = .pipe,
    });
    errdefer child.kill(io);

    var stderr: std.ArrayListUnmanaged(u8) = .empty;
    defer stderr.deinit(testing.allocator);
    if (child.stderr) |stderr_file| {
        var buffer: [256]u8 = undefined;
        while (true) {
            const n = stderr_file.readStreaming(io, &.{&buffer}) catch break;
            if (n == 0) break;
            try stderr.appendSlice(testing.allocator, buffer[0..n]);
        }
    }
    const term = try child.wait(io);
    const elapsed_ms = started.durationTo(
        std.Io.Clock.Timestamp.now(io, .awake),
    ).raw.toMilliseconds();

    try testing.expectEqual(
        @as(std.process.Child.Term, .{ .exited = 1 }),
        term,
    );
    try testing.expect(
        std.mem.indexOf(u8, stderr.items, "execution timed out") != null,
    );
    try testing.expect(elapsed_ms < 5_000);
}

test "WasiCliAdapter: component writes all bytes to slow nonblocking stdout" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;
    const executor = zamr.component_executor;
    const abi_mod = zamr.canonical_abi;
    const linux = std.os.linux;
    const RES_TYPE_IDX: u32 = 100;

    const core_modules = [_]zamr.component_types.CoreModule{
        .{ .data = @embedFile("fixtures/pipe-output.wasm") },
    };
    const write_params = [_]zamr.component_types.NamedValType{
        .{ .name = "this", .type = .{ .borrow = RES_TYPE_IDX } },
        .{ .name = "data", .type = .{ .list = 6 } },
    };
    const check_params = [_]zamr.component_types.NamedValType{
        .{ .name = "this", .type = .{ .borrow = RES_TYPE_IDX } },
    };
    const drop_params = [_]zamr.component_types.NamedValType{
        .{ .name = "this", .type = .{ .own = RES_TYPE_IDX } },
    };
    const stdout_decls = [_]zamr.component_types.Decl{
        .{ .@"export" = .{ .name = "get-stdout", .desc = .{ .func = 0 } } },
    };
    const streams_decls = [_]zamr.component_types.Decl{
        .{ .@"export" = .{ .name = "[method]output-stream.blocking-write-and-flush", .desc = .{ .func = 1 } } },
        .{ .@"export" = .{ .name = "[method]output-stream.check-write", .desc = .{ .func = 2 } } },
        .{ .@"export" = .{ .name = "[method]output-stream.write", .desc = .{ .func = 3 } } },
        .{ .@"export" = .{ .name = "[resource-drop]output-stream", .desc = .{ .func = 4 } } },
    };
    const type_defs = [_]zamr.component_types.TypeDef{
        .{ .func = .{
            .params = &.{},
            .results = .{ .unnamed = .{ .own = RES_TYPE_IDX } },
        } },
        .{ .func = .{
            .params = &write_params,
            .results = .{ .unnamed = .{ .result = 7 } },
        } },
        .{ .func = .{
            .params = &check_params,
            .results = .{ .unnamed = .{ .result = 8 } },
        } },
        .{ .func = .{
            .params = &write_params,
            .results = .{ .unnamed = .{ .result = 7 } },
        } },
        .{ .func = .{ .params = &drop_params, .results = .none } },
        .{ .func = .{
            .params = &.{},
            .results = .{ .unnamed = .{ .result = 7 } },
        } },
        .{ .list = .{ .element = .u8 } },
        .{ .result = .{ .ok = null, .err = null } },
        .{ .result = .{ .ok = .u64, .err = null } },
        .{ .instance = .{ .decls = &stdout_decls } },
        .{ .instance = .{ .decls = &streams_decls } },
    };
    const imports_decl = [_]zamr.component_types.ImportDecl{
        .{ .name = "wasi:cli/stdout", .desc = .{ .instance = 9 } },
        .{ .name = "wasi:io/streams", .desc = .{ .instance = 10 } },
    };
    const aliases_decl = [_]zamr.component_types.Alias{
        .{ .instance_export = .{ .sort = .func, .instance_idx = 0, .name = "get-stdout" } },
        .{ .instance_export = .{ .sort = .func, .instance_idx = 1, .name = "[method]output-stream.blocking-write-and-flush" } },
        .{ .instance_export = .{ .sort = .func, .instance_idx = 1, .name = "[method]output-stream.check-write" } },
        .{ .instance_export = .{ .sort = .func, .instance_idx = 1, .name = "[method]output-stream.write" } },
        .{ .instance_export = .{ .sort = .func, .instance_idx = 1, .name = "[resource-drop]output-stream" } },
        .{ .instance_export = .{ .sort = .{ .core = .func }, .instance_idx = 1, .name = "blocking" } },
        .{ .instance_export = .{ .sort = .{ .core = .func }, .instance_idx = 1, .name = "checked" } },
        .{ .instance_export = .{ .sort = .{ .core = .memory }, .instance_idx = 1, .name = "memory" } },
    };
    const memory_opts = [_]zamr.component_types.CanonOpt{.{ .memory = 0 }};
    const canons = [_]zamr.component_types.Canon{
        .{ .lower = .{ .func_idx = 0, .opts = &.{} } },
        .{ .lower = .{ .func_idx = 1, .opts = &.{} } },
        .{ .lower = .{ .func_idx = 2, .opts = &memory_opts } },
        .{ .lower = .{ .func_idx = 3, .opts = &.{} } },
        .{ .lower = .{ .func_idx = 4, .opts = &.{} } },
        .{ .lift = .{ .core_func_idx = 5, .type_idx = 5, .opts = &.{} } },
        .{ .lift = .{ .core_func_idx = 6, .type_idx = 5, .opts = &.{} } },
    };
    const inline_exports = [_]zamr.component_types.CoreInlineExport{
        .{ .name = "get_stdout", .sort_idx = .{ .sort = .func, .idx = 0 } },
        .{ .name = "blocking_write", .sort_idx = .{ .sort = .func, .idx = 1 } },
        .{ .name = "check_write", .sort_idx = .{ .sort = .func, .idx = 2 } },
        .{ .name = "write", .sort_idx = .{ .sort = .func, .idx = 3 } },
        .{ .name = "drop_stream", .sort_idx = .{ .sort = .func, .idx = 4 } },
    };
    const inst_args = [_]zamr.component_types.CoreInstantiateArg{
        .{ .name = "host", .instance_idx = 0 },
    };
    const core_insts = [_]zamr.component_types.CoreInstanceExpr{
        .{ .exports = &inline_exports },
        .{ .instantiate = .{ .module_idx = 0, .args = &inst_args } },
    };
    const exports_decl = [_]zamr.component_types.ExportDecl{
        .{ .name = "blocking", .desc = .{ .func = 5 }, .sort_idx = .{ .sort = .func, .idx = 5 } },
        .{ .name = "checked", .desc = .{ .func = 6 }, .sort_idx = .{ .sort = .func, .idx = 6 } },
    };
    const component = zamr.component_types.Component{
        .core_modules = &core_modules,
        .core_instances = &core_insts,
        .core_types = &.{},
        .components = &.{},
        .instances = &.{},
        .aliases = &aliases_decl,
        .types = &type_defs,
        .canons = &canons,
        .imports = &imports_decl,
        .exports = &exports_decl,
    };
    const inst = try zamr.component_instance.instantiate(&component, testing.allocator);
    defer inst.deinit();

    var pipe: [2]i32 = undefined;
    if (linux.errno(linux.pipe2(&pipe, .{ .NONBLOCK = true })) != .SUCCESS)
        return error.SkipZigTest;
    defer _ = linux.close(pipe[0]);
    defer _ = linux.close(pipe[1]);

    const Reader = struct {
        fd: i32,
        total: usize = 0,
        wrong_byte: bool = false,
        timed_out: bool = false,

        fn run(self: *@This()) void {
            var idle_ms: usize = 0;
            var buf: [512]u8 = undefined;
            while (self.total < 2 * byte_count and idle_ms < 2000) {
                const rc = linux.read(self.fd, &buf, buf.len);
                switch (linux.errno(rc)) {
                    .SUCCESS => {
                        const n: usize = @intCast(rc);
                        if (n == 0) break;
                        self.total += n;
                        idle_ms = 0;
                        for (buf[0..n]) |byte| {
                            if (byte != 'x') self.wrong_byte = true;
                        }
                    },
                    .INTR => continue,
                    .AGAIN => idle_ms += 1,
                    else => {
                        self.timed_out = true;
                        return;
                    },
                }
                _ = linux.nanosleep(&.{ .sec = 0, .nsec = std.time.ns_per_ms }, null);
            }
            self.timed_out = self.total != 2 * byte_count;
        }
    };
    var reader = Reader{ .fd = pipe[0] };
    const reader_thread = try std.Thread.spawn(.{}, Reader.run, .{&reader});
    var reader_joined = false;
    defer if (!reader_joined) {
        _ = linux.close(pipe[1]);
        reader_thread.join();
    };

    var adapter = zamr.wasi_cli_adapter.WasiCliAdapter.initWithHostStdioFds(
        testing.allocator,
        std.Io.File.stdin().handle,
        pipe[1],
        std.Io.File.stderr().handle,
    );
    defer adapter.deinit();
    var providers: std.StringHashMapUnmanaged(zamr.component_instance.ImportBinding) = .empty;
    defer providers.deinit(testing.allocator);
    try adapter.populateWasiCliRun(&providers, "wasi:cli/stdout", "wasi:io/streams");
    try inst.linkImports(providers);

    for ([_][]const u8{ "blocking", "checked" }) |name| {
        var results: [1]abi_mod.InterfaceValue = undefined;
        try executor.callComponentFunc(inst, name, &.{}, &results, testing.allocator);
        try testing.expect(results[0] == .result_val);
        try testing.expect(results[0].result_val.is_ok);
    }

    reader_thread.join();
    reader_joined = true;
    try testing.expect(!reader.timed_out);
    try testing.expect(!reader.wrong_byte);
    try testing.expectEqual(@as(usize, 2 * byte_count), reader.total);
}
