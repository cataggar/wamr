//! `zamrc run` and `zamrc serve` run `zamr` in their own place, so that a signal for
//! them reaches `zamr`, and their parent sees `zamr` end.

const std = @import("std");
const builtin = @import("builtin");
const zamr = @import("zamr");

const testing = std.testing;

test "zamrc serve becomes the zamr serve that it starts" {
    const can_exec_aot = builtin.cpu.arch == .x86_64 or builtin.cpu.arch == .aarch64;
    if (comptime builtin.os.tag == .windows or !zamr.config.aot or !can_exec_aot) return error.SkipZigTest;
    const io = testing.io;
    var env = try testing.environ.createMap(testing.allocator);
    defer env.deinit();
    const zamrc_bin = env.get("ZAMRC_BIN") orelse return error.SkipZigTest;
    // `zamrc` starts the `zamr` named by `ZAMR_BIN`.
    if (env.get("ZAMR_BIN") == null) return error.SkipZigTest;
    const dir = ".zig-cache/cli-zamrc-signal";
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, dir);
    defer cwd.deleteTree(io, dir) catch {};
    for ([_]std.posix.SIG{ .TERM, .INT }) |signal| {
        errdefer std.debug.print("signal {t}\n", .{signal});
        var child = try std.process.spawn(io, .{
            .argv = &.{ zamrc_bin, "serve", "-o", dir ++ "/handler.cwasm.json", "--addr=127.0.0.1:0", "tests/regressions/serve-p3/handler.wasm" },
            .stdin = .ignore,
            .stdout = .pipe,
            .stderr = .ignore,
        });
        errdefer child.kill(io);
        // `zamr serve` listens when it says so, and ends cleanly on both signals.
        var buffer: [256]u8 = undefined;
        var reader = child.stdout.?.reader(io, &buffer);
        const line = try reader.interface.takeDelimiterExclusive('\n');
        const prefix = "Listening on ";
        try testing.expect(std.mem.startsWith(u8, line, prefix));
        const address = try std.Io.net.IpAddress.parseLiteral(line[prefix.len..]);
        try std.posix.kill(child.id.?, signal);
        try testing.expectEqual(std.process.Child.Term{ .exited = 0 }, try child.wait(io));
        try testing.expectError(error.ConnectionRefused, address.connect(io, .{ .mode = .stream }));
    }
}
