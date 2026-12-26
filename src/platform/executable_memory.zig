//! One-way writable-to-executable anonymous mappings.
//!
//! The caller fills the mapping while it is writable, then seals it. Except
//! for macOS arm64's MAP_JIT virtual mapping, which uses per-thread write
//! protection, no page is writable and executable at the same time.

const std = @import("std");
const builtin = @import("builtin");
const anonymous_memory = @import("anonymous_memory.zig");
const platform = @import("platform.zig");

pub const Error = error{ OutOfMemory, ProtectionFailed };

pub const Writer = struct {
    memory: [*]u8,
    len: usize,
    mapping_len: usize,
    owned: bool = true,
    sealed: bool = false,
    macos_write_enabled: bool = false,

    pub fn init(len: usize) Error!Writer {
        if (len == 0) return error.OutOfMemory;
        if (comptime platform.macos_jit) {
            const mapped = std.posix.mmap(
                null,
                len,
                .{ .READ = true, .WRITE = true, .EXEC = true },
                .{ .TYPE = .PRIVATE, .ANONYMOUS = true, .JIT = true },
                -1,
                0,
            ) catch return error.OutOfMemory;
            platform.jitWriteProtect(false);
            return .{
                .memory = mapped.ptr,
                .len = len,
                .mapping_len = mapped.len,
                .macos_write_enabled = true,
            };
        }
        if (try anonymous_memory.mapHugeWritable(len)) |mapped| {
            return .{
                .memory = mapped.memory,
                .len = mapped.len,
                .mapping_len = mapped.mapping_len,
            };
        }
        return .{
            .memory = platform.mmap(null, len, .{ .read = true, .write = true }, .{}) orelse
                return error.OutOfMemory,
            .len = len,
            .mapping_len = len,
        };
    }

    pub fn bytes(self: *Writer) []u8 {
        std.debug.assert(self.owned and !self.sealed);
        return self.memory[0..self.len];
    }

    pub fn seal(self: *Writer) Error!void {
        std.debug.assert(self.owned and !self.sealed);
        if (comptime platform.macos_jit) {
            platform.jitWriteProtect(true);
            self.macos_write_enabled = false;
        } else {
            platform.icacheFlush(self.memory, self.len);
            platform.mprotect(self.memory, self.len, .{ .read = true, .exec = true }) catch
                return error.ProtectionFailed;
        }
        if (comptime platform.macos_jit) platform.icacheFlush(self.memory, self.len);
        self.sealed = true;
    }

    pub fn take(self: *Writer) [*]const u8 {
        std.debug.assert(self.owned and self.sealed);
        self.owned = false;
        return self.memory;
    }

    pub fn deinit(self: *Writer) void {
        if (!self.owned) return;
        if (comptime platform.macos_jit) {
            if (self.macos_write_enabled) platform.jitWriteProtect(true);
        }
        platform.munmap(self.memory, self.mapping_len);
        self.owned = false;
    }
};

test "executable writer seals native code" {
    if (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64)
        return error.SkipZigTest;
    const body: []const u8 = switch (builtin.cpu.arch) {
        .x86_64 => &.{ 0xB8, 42, 0, 0, 0, 0xC3 },
        .aarch64 => &.{ 0x40, 0x05, 0x80, 0x52, 0xC0, 0x03, 0x5F, 0xD6 },
        else => unreachable,
    };
    var writer = try Writer.init(body.len);
    defer writer.deinit();
    @memcpy(writer.bytes(), body);
    try writer.seal();
    const code = writer.take();
    defer platform.munmap(@constCast(code), body.len);
    const f: *const fn () callconv(.c) i32 = @ptrCast(@alignCast(code));
    try std.testing.expectEqual(@as(i32, 42), f());
}
