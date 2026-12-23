//! The error arm of `wasi:io/streams@0.2` results.
//!
//! `variant stream-error { last-operation-failed(error), closed }`: an error
//! arm without a payload is stored as zeros, which means case 0, so the end
//! of a stream has to name its case.

const std = @import("std");
const InterfaceValue = @import("canonical_abi.zig").InterfaceValue;

const last_operation_failed: u32 = 0;
const closed: u32 = 1;

/// The host keeps no details of a failure, so one `error` resource stands for
/// all of them.
const error_handle: u32 = 0;

/// Stores the error arm in `results[0]` and returns true unless `outcome`, a
/// `StreamResult` or `SpliceResult`, is `ok`. The caller of the host function
/// frees the result.
pub fn report(
    allocator: std.mem.Allocator,
    results: []InterfaceValue,
    outcome: anytype,
) error{ OutOfMemory, ExecutionTimedOut }!bool {
    if (outcome == .ok) return false;
    if (outcome == .err and outcome.err == .cancelled) return error.ExecutionTimedOut;
    const payload = try allocator.create(InterfaceValue);
    errdefer allocator.destroy(payload);
    if (outcome == .closed) {
        payload.* = .{ .variant_val = .{ .discriminant = closed, .payload = null } };
    } else {
        const handle = try allocator.create(InterfaceValue);
        handle.* = .{ .handle = error_handle };
        payload.* = .{ .variant_val = .{ .discriminant = last_operation_failed, .payload = handle } };
    }
    results[0] = .{ .result_val = .{ .is_ok = false, .payload = payload } };
    return true;
}

test "every failure has its case, and success is left to the caller" {
    const testing = std.testing;
    const streams = @import("../wasi/preview2/streams.zig");
    var results = [_]InterfaceValue{.{ .u32 = 7 }};
    try testing.expect(!try report(testing.allocator, &results, streams.StreamResult{ .ok = 3 }));
    try testing.expectEqual(@as(u32, 7), results[0].u32);
    try testing.expectError(error.ExecutionTimedOut, report(testing.allocator, &results, streams.StreamResult{ .err = .cancelled }));

    try testing.expect(try report(testing.allocator, &results, @as(streams.StreamResult, .closed)));
    try testing.expectEqual(closed, results[0].result_val.payload.?.variant_val.discriminant);
    results[0].deinit(testing.allocator);
    try testing.expect(try report(testing.allocator, &results, streams.SpliceResult{ .err = .io_error }));
    defer results[0].deinit(testing.allocator);
    const failure = results[0].result_val.payload.?.variant_val;
    try testing.expectEqual(last_operation_failed, failure.discriminant);
    try testing.expectEqual(error_handle, failure.payload.?.handle);
}

test "a failure is reported once, and then the stream is closed" {
    if (comptime @import("builtin").os.tag != .linux) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const linux = std.os.linux;
    const streams = @import("../wasi/preview2/streams.zig");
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
    var ci: instance.ComponentInstance = undefined;
    try ci.enableTestMem(gpa, 64);
    defer ci.disableTestMem();

    const Outcome = enum { ok, closed, failed };
    const Guest = struct {
        adapter: *WasiCliAdapter,
        ci: *instance.ComponentInstance,
        out: u32,
        in: u32,

        fn call(self: @This(), operation: []const u8) !Outcome {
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
            return if (results[0].result_val.payload.?.variant_val.discriminant == closed) .closed else .failed;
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
        const guest = Guest{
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
    };
}

test "standard input accepts length 0 after its end, whatever is behind it" {
    const gpa = std.testing.allocator;
    const instance = @import("instance.zig");
    const streams = @import("../wasi/preview2/streams.zig");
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
