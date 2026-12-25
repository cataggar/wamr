const std = @import("std");
const builtin = @import("builtin");
const platform = @import("platform.zig");

pub const huge_size = 2 * 1024 * 1024;

pub const Mapping = struct {
    memory: [*]u8,
    len: usize,
    mapping_len: usize,

    pub fn bytes(self: Mapping) []u8 {
        return self.memory[0..self.len];
    }

    pub fn deinit(self: Mapping) void {
        platform.munmap(self.memory, self.mapping_len);
    }
};

pub fn mapHugeWritable(len: usize) error{OutOfMemory}!?Mapping {
    if (comptime builtin.os.tag != .linux) return null;
    if (len < huge_size) return null;
    const page_len = std.mem.alignForward(usize, len, std.heap.pageSize());
    const total = std.math.add(usize, page_len, huge_size) catch return error.OutOfMemory;
    const mapped = std.posix.mmap(
        null,
        total,
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    ) catch return error.OutOfMemory;
    const base = @intFromPtr(mapped.ptr);
    const aligned = std.mem.alignForward(usize, base, huge_size);
    const prefix = aligned - base;
    if (prefix > 0) platform.munmap(mapped.ptr, prefix);
    const suffix = total - prefix - page_len;
    if (suffix > 0) platform.munmap(mapped.ptr + prefix + page_len, suffix);
    const memory: [*]u8 = @ptrFromInt(aligned);
    std.posix.madvise(@alignCast(memory), page_len, std.posix.MADV.HUGEPAGE) catch {};
    return .{ .memory = memory, .len = len, .mapping_len = page_len };
}
