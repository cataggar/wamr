//! Builds the runtime's one shared-code mapping type in its final memory.

const std = @import("std");
const executable_memory = @import("../../platform/executable_memory.zig");
const tiering = @import("tiering.zig");

pub const Error = tiering.TierCompileError;
pub const Mapping = tiering.SharedCodeMapping;

pub const Builder = struct {
    writer: executable_memory.Writer,
    reserved: bool = true,

    pub fn init(size: usize) Error!Builder {
        tiering.JitCodeCache.reserve(size) catch return error.CodeBudgetExceeded;
        errdefer tiering.JitCodeCache.cancelReservation(size);
        return .{
            .writer = executable_memory.Writer.init(size) catch return error.CodeMappingFailed,
        };
    }

    pub fn bytes(self: *Builder) []u8 {
        return self.writer.bytes();
    }

    pub fn finish(self: *Builder, allocator: std.mem.Allocator) Error!*Mapping {
        self.writer.seal() catch return error.CodeMappingFailed;
        const code: tiering.LazyCompiledFunc = .{
            .addr = self.writer.memory,
            .size = self.writer.len,
        };
        const mapping = tiering.SharedCodeMapping.adopt(allocator, code) catch return error.OutOfMemory;
        _ = self.writer.take();
        self.reserved = false;
        return mapping;
    }

    pub fn deinit(self: *Builder) void {
        self.writer.deinit();
        if (self.reserved) tiering.JitCodeCache.cancelReservation(self.writer.len);
        self.reserved = false;
    }
};

test "shared code mapping releases after the last reference" {
    const builtin = @import("builtin");
    if (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64)
        return error.SkipZigTest;
    const body: []const u8 = switch (builtin.cpu.arch) {
        .x86_64 => &.{0xC3},
        .aarch64 => &.{ 0xC0, 0x03, 0x5F, 0xD6 },
        else => unreachable,
    };
    const before = tiering.JitCodeCache.residentBytes();
    var builder = try Builder.init(body.len);
    defer builder.deinit();
    @memcpy(builder.bytes(), body);
    const mapping = try builder.finish(std.testing.allocator);
    try std.testing.expectEqual(before + body.len, tiering.JitCodeCache.residentBytes());
    mapping.retain();
    try std.testing.expectEqual(@as(usize, 2), mapping.referenceCount());
    mapping.release();
    mapping.release();
    try std.testing.expectEqual(before, tiering.JitCodeCache.residentBytes());
}
