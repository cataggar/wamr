const std = @import("std");
const builtin = @import("builtin");

/// Whether guest NONBLOCK must probe this inherited standard descriptor
/// before writing. Regular files and non-terminal character devices cannot
/// block; pipes, sockets, terminals and unknown descriptors retain polling.
pub fn needsPoll(io: std.Io, file: std.Io.File) bool {
    const stat = file.stat(io) catch return true;
    return switch (stat.kind) {
        .file => false,
        .character_device => if (comptime builtin.os.tag == .windows or builtin.os.tag == .wasi)
            true
        else blk: {
            _ = std.posix.tcgetattr(file.handle) catch break :blk false;
            break :blk true;
        },
        else => true,
    };
}

test "regular files skip polling while pipes retain it" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(std.testing.io, "file", .{});
    defer file.close(std.testing.io);
    try std.testing.expect(!needsPoll(std.testing.io, file));

    var pipe: [2]i32 = undefined;
    if (std.os.linux.errno(std.os.linux.pipe2(&pipe, .{})) != .SUCCESS)
        return error.SkipZigTest;
    defer _ = std.os.linux.close(pipe[0]);
    defer _ = std.os.linux.close(pipe[1]);
    try std.testing.expect(needsPoll(std.testing.io, .{
        .handle = pipe[1],
        .flags = .{ .nonblocking = false },
    }));
}
