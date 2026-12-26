//! Code pages that are written one at a time while others already run.
//!
//! The whole range is reserved without access. A page is made writable, filled
//! and made executable and read-only before any code on it is used, and it is
//! never written again, so no page is writable and executable at the same time.
//! macOS on arm64 maps the range MAP_JIT instead and writes a page under the
//! calling thread's write protection, as `executable_memory` does.

const std = @import("std");
const platform = @import("../../platform/platform.zig");

pub const Error = error{ OutOfMemory, ProtectionFailed };

pub const Pages = struct {
    memory: []align(std.heap.page_size_min) u8,
    page_len: usize,

    pub fn reserve(page_count: usize) Error!Pages {
        const page_len = std.heap.pageSize();
        const len = std.math.mul(usize, page_count, page_len) catch return error.OutOfMemory;
        if (comptime platform.macos_jit) {
            const mapped = std.posix.mmap(
                null,
                len,
                .{ .READ = true, .WRITE = true, .EXEC = true },
                .{ .TYPE = .PRIVATE, .ANONYMOUS = true, .JIT = true },
                -1,
                0,
            ) catch return error.OutOfMemory;
            return .{ .memory = mapped, .page_len = page_len };
        }
        const base = platform.reserveAddressSpace(len) orelse return error.OutOfMemory;
        return .{ .memory = base[0..len], .page_len = page_len };
    }

    pub fn release(self: *Pages) void {
        if (comptime platform.macos_jit)
            std.posix.munmap(self.memory)
        else
            platform.releaseAddressSpace(self.memory.ptr, self.memory.len);
        self.* = undefined;
    }

    /// Let `fill` write page `index`, then make it executable and read-only.
    /// A page that failed to seal can be sealed again.
    pub fn seal(self: *Pages, index: usize, context: anytype, comptime fill: fn (@TypeOf(context), []u8) void) Error!void {
        const bytes: []align(std.heap.page_size_min) u8 = @alignCast(self.memory[index * self.page_len ..][0..self.page_len]);
        if (comptime platform.macos_jit) {
            platform.jitWriteProtect(false);
            fill(context, bytes);
            platform.jitWriteProtect(true);
            platform.icacheFlush(bytes.ptr, bytes.len);
            return;
        }
        platform.commitPages(bytes.ptr, bytes.len) catch return error.OutOfMemory;
        fill(context, bytes);
        platform.icacheFlush(bytes.ptr, bytes.len);
        platform.mprotect(bytes.ptr, bytes.len, .{ .read = true, .exec = true }) catch return error.ProtectionFailed;
    }
};

test "a sealed page of a reserved range runs" {
    const builtin = @import("builtin");
    const body: []const u8 = switch (builtin.cpu.arch) {
        .x86_64 => &.{ 0xB8, 42, 0, 0, 0, 0xC3 },
        .aarch64 => &.{ 0x40, 0x05, 0x80, 0x52, 0xC0, 0x03, 0x5F, 0xD6 },
        else => return error.SkipZigTest,
    };
    var pages = try Pages.reserve(3);
    defer pages.release();
    const Fill = struct {
        fn write(code: []const u8, bytes: []u8) void {
            @memset(bytes, 0);
            @memcpy(bytes[0..code.len], code);
        }
    };
    try pages.seal(2, body, Fill.write);
    const f: *const fn () callconv(.c) i32 = @ptrCast(@alignCast(pages.memory.ptr + 2 * pages.page_len));
    try std.testing.expectEqual(@as(i32, 42), f());
}
