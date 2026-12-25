//! Opens a `wamr run` input once and preserves streaming inputs.

const std = @import("std");
const aot_file_loader = @import("wamr").aot_file_loader;

const max_input_bytes = 256 * 1024 * 1024;
const direct_aot_min_bytes = 1024 * 1024;

pub const Input = union(enum) {
    loaded: aot_file_loader.LoadedModule,
    bytes: []u8,

    pub fn deinit(self: *Input, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .loaded => |*loaded| loaded.deinit(),
            .bytes => |bytes| allocator.free(bytes),
        }
        self.* = undefined;
    }
};

pub fn open(
    io: std.Io,
    dir: std.Io.Dir,
    path: []const u8,
    allocator: std.mem.Allocator,
) !Input {
    const file = try dir.openFile(io, path, .{});
    defer file.close(io);
    const stat: ?std.Io.File.Stat = if (file.stat(io)) |value|
        value
    else |err| switch (err) {
        error.Streaming => null,
        else => return err,
    };
    if (stat) |value| {
        if (value.kind == .directory) return error.IsDir;
    }
    if (stat) |value| {
        if (value.kind == .file) {
            if (value.size >= direct_aot_min_bytes) {
                if (try aot_file_loader.loadOpenFileIfAotWithStat(io, file, value, allocator)) |loaded|
                    return .{ .loaded = loaded };
            }
            var reader = file.reader(io, &.{});
            return .{ .bytes = try reader.interface.allocRemaining(allocator, .limited(max_input_bytes)) };
        }
    }
    var buffer: [64 * 1024]u8 = undefined;
    var reader = file.readerStreaming(io, &buffer);
    return .{ .bytes = try reader.interface.allocRemaining(allocator, .limited(max_input_bytes)) };
}
