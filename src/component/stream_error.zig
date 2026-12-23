//! The error arm of `wasi:io/streams@0.2` results.
//!
//! `variant stream-error { last-operation-failed(error), closed }`: an error
//! arm without a payload is stored as zeros, which means case 0, so the end
//! of a stream has to name its case.

const std = @import("std");
const InterfaceValue = @import("canonical_abi.zig").InterfaceValue;

/// `result::err(stream-error::closed)`. The caller of the host function frees it.
pub fn closed(allocator: std.mem.Allocator) error{OutOfMemory}!InterfaceValue {
    const payload = try allocator.create(InterfaceValue);
    payload.* = .{ .variant_val = .{ .discriminant = 1, .payload = null } };
    return .{ .result_val = .{ .is_ok = false, .payload = payload } };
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
