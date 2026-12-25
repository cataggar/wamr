//! The error arm of `wasi:io/streams@0.2` results.
//!
//! `variant stream-error { last-operation-failed(error), closed }`: an error
//! arm without a payload is stored as zeros, which means case 0, so the end
//! of a stream has to name its case.

const std = @import("std");
const builtin = @import("builtin");
const adapter_resource = @import("../shared/adapter_resource.zig");
const InterfaceValue = @import("canonical_abi.zig").InterfaceValue;
const HttpErrorCode = @import("wasi_cli_adapter.zig").HttpErrorCode;
const streams = @import("../wasi/preview2/streams.zig");

const last_operation_failed: u32 = 0;
const closed: u32 = 1;

/// The `error` resource of `wasi:io/error`: why a stream operation failed.
pub const Failure = struct {
    cause: anyerror,
    origin: streams.ErrorOrigin = .io,
    http: ?HttpErrorCode = null,
};
pub const Table = adapter_resource.ResourceTable(Failure, std.mem.Allocator, destroy, false);

fn destroy(_: std.mem.Allocator, _: *Failure) void {}

/// Stores the error arm in `results[0]` and returns true unless `outcome`, a
/// `StreamResult` or `SpliceResult`, is `ok`. The caller of the host function
/// frees the result, and the guest drops the `error`.
pub fn report(
    errors: *Table,
    allocator: std.mem.Allocator,
    results: []InterfaceValue,
    outcome: anytype,
    cause: anyerror,
    origin: streams.ErrorOrigin,
) !bool {
    if (outcome == .ok) return false;
    if (outcome == .err and outcome.err == .cancelled) return error.ExecutionTimedOut;
    const payload = try allocator.create(InterfaceValue);
    errdefer allocator.destroy(payload);
    if (outcome == .closed) {
        payload.* = .{ .variant_val = .{ .discriminant = closed, .payload = null } };
    } else {
        const handle = try allocator.create(InterfaceValue);
        errdefer allocator.destroy(handle);
        handle.* = .{
            .handle = try errors.publish(.{
                .cause = cause,
                .origin = origin,
            }),
        };
        payload.* = .{ .variant_val = .{ .discriminant = last_operation_failed, .payload = handle } };
    }
    results[0] = .{ .result_val = .{ .is_ok = false, .payload = payload } };
    return true;
}

test "every failure has its case and its own error, and success is left to the caller" {
    const testing = std.testing;
    var errors = Table.init(testing.allocator, testing.allocator);
    defer errors.deinit() catch unreachable;
    var results = [_]InterfaceValue{.{ .u32 = 7 }};
    try testing.expect(!try report(&errors, testing.allocator, &results, streams.StreamResult{ .ok = 3 }, error.InputOutput, .io));
    try testing.expectEqual(@as(u32, 7), results[0].u32);
    try testing.expectError(error.ExecutionTimedOut, report(&errors, testing.allocator, &results, streams.StreamResult{ .err = .cancelled }, error.InputOutput, .io));

    try testing.expect(try report(&errors, testing.allocator, &results, @as(streams.StreamResult, .closed), error.InputOutput, .io));
    try testing.expectEqual(closed, results[0].result_val.payload.?.variant_val.discriminant);
    results[0].deinit(testing.allocator);
    try testing.expectEqual(0, errors.publishedCount());

    var handles: [2]u32 = undefined;
    for (&handles, [_]anyerror{ error.InputOutput, error.NoSpaceLeft }) |*handle, cause| {
        try testing.expect(try report(&errors, testing.allocator, &results, streams.SpliceResult{ .err = .io_error }, cause, .filesystem));
        defer results[0].deinit(testing.allocator);
        const failure = results[0].result_val.payload.?.variant_val;
        try testing.expectEqual(last_operation_failed, failure.discriminant);
        handle.* = failure.payload.?.handle;
    }
    try testing.expect(handles[0] != handles[1]);
    try testing.expectEqual(2, errors.publishedCount());
}

test "a failure is reported once, and then the stream is closed" {
    if (comptime @import("builtin").os.tag != .linux) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const linux = std.os.linux;
    const instance = @import("instance.zig");
    const WasiCliAdapter = @import("wasi_cli_adapter.zig").WasiCliAdapter;

    streams.sigpipe_test_state.mutex.lock();
    defer streams.sigpipe_test_state.mutex.unlock();
    var before: linux.Sigaction = undefined;
    std.posix.sigaction(.PIPE, &.{ .handler = .{ .handler = linux.SIG.IGN }, .mask = std.posix.sigemptyset(), .flags = 0 }, &before);
    defer std.posix.sigaction(.PIPE, &before, null);

    var adapter = WasiCliAdapter.init(gpa);
    defer adapter.deinit();
    var providers: std.StringHashMapUnmanaged(instance.ImportBinding) = .empty;
    defer providers.deinit(gpa);
    try adapter.populateWasiCliRun(&providers, "wasi:cli/stdout@0.2.6", "wasi:io/streams@0.2.6");
    try adapter.populateWasiIoPollError(&providers, "wasi:io/poll@0.2.6", "wasi:io/error@0.2.6");
    try adapter.populateWasiFilesystemTypes(&providers, "wasi:filesystem/types@0.2.6");
    try adapter.populateWasiSocketsNetwork(&providers, "wasi:sockets/network@0.2.6");
    try adapter.populateWasiHttpTypes(&providers, "wasi:http/types@0.2.6");
    var ci: instance.ComponentInstance = undefined;
    try ci.enableTestMem(gpa, 4096);
    defer ci.disableTestMem();

    const Outcome = enum { ok, closed, failed };
    const Guest = struct {
        adapter: *WasiCliAdapter,
        ci: *instance.ComponentInstance,
        out: u32,
        in: u32,
        failure: ?u32 = null,

        fn call(self: *@This(), operation: []const u8) !Outcome {
            var name: [64]u8 = undefined;
            const function = self.adapter.io_streams_iface.members.get(try std.fmt.bufPrint(&name, "[method]output-stream.{s}", .{operation})).?.func;
            const length: InterfaceValue = .{ .u64 = 4 };
            var args: [3]InterfaceValue = .{ .{ .handle = self.out }, length, length };
            if (std.mem.endsWith(u8, operation, "splice")) args[1] = .{ .handle = self.in };
            if (std.mem.eql(u8, operation, "write") or std.mem.eql(u8, operation, "blocking-write-and-flush")) args[1] = .{ .list = .{ .ptr = 8, .len = 4 } };
            var results = [_]InterfaceValue{.{ .u32 = 0 }};
            try function.call.?(function.context, self.ci, &args, &results, gpa);
            defer results[0].deinit(gpa);
            if (results[0].result_val.is_ok) return .ok;
            const variant = results[0].result_val.payload.?.variant_val;
            if (variant.discriminant == closed) return .closed;
            self.failure = variant.payload.?.handle;
            return .failed;
        }

        /// What the host tells about an `error` until the guest drops it.
        fn checkError(self: @This()) !void {
            const members = [_]*const instance.HostFunc{
                &self.adapter.io_error_iface.members.get("[method]error.to-debug-string").?.func,
                &self.adapter.fs_types_iface.members.get("filesystem-error-code").?.func,
                &self.adapter.sockets_network_iface.members.get("network-error-code").?.func,
                &self.adapter.http_types_iface.members.get("http-error-code").?.func,
                &self.adapter.io_error_iface.members.get("[resource-drop]error").?.func,
            };
            const args = [_]InterfaceValue{.{ .handle = self.failure.? }};
            for (members, 0..) |function, i| {
                var results = [_]InterfaceValue{.{ .u32 = 0 }};
                try function.call.?(function.context, self.ci, &args, results[0..if (i == 4) 0 else 1], gpa);
                defer results[0].deinit(gpa);
                switch (i) {
                    0 => try std.testing.expectEqualStrings("NoSpaceLeft", self.ci.readGuestBytes(results[0].string.ptr, results[0].string.len).?),
                    1 => {
                        try std.testing.expect(results[0].option_val.is_some);
                        // `insufficient-space`
                        try std.testing.expectEqual(23, results[0].option_val.payload.?.variant_val.discriminant);
                    },
                    2, 3 => try std.testing.expect(!results[0].option_val.is_some),
                    else => {},
                }
            }
            for (members, 0..) |function, i| {
                var results = [_]InterfaceValue{.{ .u32 = 0 }};
                try std.testing.expectError(error.InvalidHandle, function.call.?(function.context, self.ci, &args, results[0..if (i == 4) 0 else 1], gpa));
            }
        }
    };
    const writes = [_][]const u8{ "write", "blocking-write-and-flush", "write-zeroes", "blocking-write-zeroes-and-flush", "splice", "blocking-splice" };

    for ([_]Outcome{ .closed, .failed }) |failure| for ([_]bool{ false, true }) |from_pipe| for (writes) |first| {
        errdefer std.debug.print("{s}, {s}, source is a pipe: {}\n", .{ @tagName(failure), first, from_pipe });
        var pipe: [2]i32 = undefined;
        try std.testing.expectEqual(.SUCCESS, linux.errno(linux.pipe2(&pipe, .{})));
        defer _ = linux.close(pipe[0]);
        defer _ = linux.close(pipe[1]);
        try std.testing.expectEqual(4, linux.write(pipe[1], "data", 4));
        var sink: [2]i32 = undefined;
        try std.testing.expectEqual(.SUCCESS, linux.errno(linux.pipe2(&sink, .{})));
        _ = linux.close(sink[0]);
        defer _ = linux.close(sink[1]);
        const full = try std.Io.Dir.openFileAbsolute(std.testing.io, "/dev/full", .{ .mode = .write_only });
        defer full.close(std.testing.io);

        var source: streams.InputStream = if (from_pipe) .fromFd(pipe[0]) else .fromBuffer("data");
        var stream = streams.OutputStream.toFd(if (failure == .closed) sink[1] else full.handle);
        var guest = Guest{
            .adapter = &adapter,
            .ci = &ci,
            .out = try adapter.stream_table.publish(.{ .stream = &stream, .owned = false }),
            .in = try adapter.input_stream_table.publish(.{ .stream = &source, .owned = false }),
        };
        defer _ = adapter.stream_table.remove(guest.out);
        defer _ = adapter.input_stream_table.remove(guest.in);
        try std.testing.expectEqual(.ok, try guest.call("check-write"));
        try std.testing.expectEqual(failure, try guest.call(first));
        for ([_][]const u8{ "check-write", "flush", "blocking-flush" } ++ writes) |later| {
            errdefer std.debug.print("then {s}\n", .{later});
            try std.testing.expectEqual(.closed, try guest.call(later));
        }
        if (failure == .failed) try guest.checkError();
        try std.testing.expectEqual(0, adapter.io_error_table.publishedCount());
    };
}

test "standard input accepts length 0 after its end, whatever is behind it" {
    const gpa = std.testing.allocator;
    const instance = @import("instance.zig");
    const WasiCliAdapter = @import("wasi_cli_adapter.zig").WasiCliAdapter;

    var adapter = WasiCliAdapter.init(gpa);
    defer adapter.deinit();
    var buf: [8]u8 = undefined;
    try std.testing.expectEqual(streams.StreamResult.closed, adapter.stdin.read(&buf));
    try std.testing.expectEqual(streams.StreamResult{ .ok = 0 }, adapter.stdin.read(buf[0..0]));
    adapter.setStdinBytes("ab");
    var providers: std.StringHashMapUnmanaged(instance.ImportBinding) = .empty;
    defer providers.deinit(gpa);
    try adapter.populateWasiCliRun(&providers, "wasi:cli/stdout@0.2.6", "wasi:io/streams@0.2.6");
    try adapter.populateWasiCliStdin(&providers, "wasi:cli/stdin@0.2.6");
    var ci: instance.ComponentInstance = undefined;
    try ci.enableTestMem(gpa, 64);
    defer ci.disableTestMem();

    var stdin = [_]InterfaceValue{.{ .u32 = 0 }};
    const get_stdin = adapter.cli_stdin_iface.members.get("get-stdin").?.func;
    try get_stdin.call.?(get_stdin.context, &ci, &.{}, &stdin, gpa);
    var other = streams.InputStream.fromBuffer("ab");
    const handles = [_]u32{ stdin[0].handle, try adapter.input_stream_table.publish(.{ .stream = &other, .owned = false }) };
    defer for (handles) |handle| {
        _ = adapter.input_stream_table.remove(handle);
    };

    const steps = [_]struct { []const u8, u64, bool, bool }{
        .{ "read", 0, true, true },
        .{ "blocking-read", 8, true, true },
        .{ "blocking-skip", 0, true, true },
        .{ "blocking-read", 1, false, false },
        .{ "read", 0, true, false },
        .{ "blocking-read", 0, true, false },
        .{ "skip", 0, true, false },
        .{ "blocking-skip", 0, true, false },
        .{ "skip", 1, false, false },
    };
    for (steps) |step| for (handles, [_]bool{ step[2], step[3] }) |handle, ok| {
        errdefer std.debug.print("{s}({d}) on {s}\n", .{ step[0], step[1], if (handle == handles[0]) "stdin" else "another stream" });
        var name: [40]u8 = undefined;
        const function = adapter.io_streams_iface.members.get(try std.fmt.bufPrint(&name, "[method]input-stream.{s}", .{step[0]})).?.func;
        var results = [_]InterfaceValue{.{ .u32 = 0 }};
        try function.call.?(function.context, &ci, &.{ .{ .handle = handle }, .{ .u64 = step[1] } }, &results, gpa);
        defer results[0].deinit(gpa);
        try std.testing.expectEqual(ok, results[0].result_val.is_ok);
    };
}

test "a source that fails closes the input stream" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const instance = @import("instance.zig");
    const WasiCliAdapter = @import("wasi_cli_adapter.zig").WasiCliAdapter;

    var adapter = WasiCliAdapter.init(gpa);
    defer adapter.deinit();
    var providers: std.StringHashMapUnmanaged(instance.ImportBinding) = .empty;
    defer providers.deinit(gpa);
    try adapter.populateWasiCliRun(&providers, "wasi:cli/stdout@0.2.6", "wasi:io/streams@0.2.6");
    var ci: instance.ComponentInstance = undefined;
    try ci.enableTestMem(gpa, 4096);
    defer ci.disableTestMem();
    var sink = streams.OutputStream.toBuffer();
    defer sink.deinit(gpa);
    const out = try adapter.stream_table.publish(.{ .stream = &sink, .owned = false });
    defer _ = adapter.stream_table.remove(out);

    // Nobody can read a directory like a file.
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const directory: std.Io.File = .{ .handle = tmp.dir.handle, .flags = .{ .nonblocking = false } };

    const Outcome = enum { ok, closed, failed };
    const operations = [_][]const u8{ "input-stream.read", "input-stream.blocking-read", "input-stream.skip", "input-stream.blocking-skip", "output-stream.splice", "output-stream.blocking-splice" };
    const Source = enum { stdin, fd, host_file };
    for (std.enums.values(Source)) |source| for (operations) |first| {
        var stream: streams.InputStream = switch (source) {
            .stdin, .fd => .fromFd(directory.handle),
            .host_file => .fromHostFile(directory, 0),
        };
        stream.is_stdin = source == .stdin;
        const in = try adapter.input_stream_table.publish(.{ .stream = &stream, .owned = false });
        defer _ = adapter.input_stream_table.remove(in);

        for (0..1 + 2 * operations.len) |step| {
            const operation = if (step == 0) first else operations[(step - 1) % operations.len];
            const length: u64 = if (step > operations.len) 0 else 4;
            const splice = std.mem.startsWith(u8, operation, "output-stream");
            const expected: Outcome = if (step == 0)
                .failed
            else if (length == 0 and (source == .stdin or splice))
                .ok
            else
                .closed;
            errdefer std.debug.print("{t}: {s}, then {s}({d})\n", .{ source, first, operation, length });

            var name: [64]u8 = undefined;
            const function = adapter.io_streams_iface.members.get(try std.fmt.bufPrint(&name, "[method]{s}", .{operation})).?.func;
            const args = [_]InterfaceValue{ .{ .handle = if (splice) out else in }, if (splice) .{ .handle = in } else .{ .u64 = length }, .{ .u64 = length } };
            var results = [_]InterfaceValue{.{ .u32 = 0 }};
            try function.call.?(function.context, &ci, args[0..if (splice) 3 else 2], &results, gpa);
            defer results[0].deinit(gpa);
            const outcome: Outcome = if (results[0].result_val.is_ok)
                .ok
            else if (results[0].result_val.payload.?.variant_val.discriminant == closed)
                .closed
            else
                .failed;
            try std.testing.expectEqual(expected, outcome);
            if (outcome != .failed) continue;
            const failure = results[0].result_val.payload.?.variant_val.payload.?.handle;
            var lease = adapter.io_error_table.acquire(failure).?;
            defer lease.release();
            try std.testing.expectEqual(error.IsDir, lease.value().cause);
            try std.testing.expect(adapter.io_error_table.remove(failure));
        }
    };
}
