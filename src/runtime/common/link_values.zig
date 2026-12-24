//! Values in a compiled module that are known when it is linked, because they can depend on imported
//! globals.

const std = @import("std");
const types = @import("types.zig");

/// `factor * global + addend` for integers; other values are copied.
pub const GlobalExpression = struct {
    global: u32,
    factor: u64 = 1,
    addend: u64 = 0,

    pub fn evaluate(self: GlobalExpression, globals: []const *types.GlobalInstance) ?types.Value {
        if (self.global >= globals.len) return null;
        const value = globals[self.global].value;
        return switch (value) {
            .i32 => |v| .{ .i32 = @bitCast(@as(u32, @truncate(self.factor *% @as(u32, @bitCast(v)) +% self.addend))) },
            .i64 => |v| .{ .i64 = @bitCast(self.factor *% @as(u64, @bitCast(v)) +% self.addend) },
            else => value,
        };
    }
};

/// Where a data or element segment goes.
pub const SegmentOffset = union(enum) {
    constant: u64,
    global: GlobalExpression,
    passive,

    /// Null for passive segments, and if the global does not exist or is not an integer.
    pub fn resolve(self: SegmentOffset, globals: []const *types.GlobalInstance) ?u64 {
        return switch (self) {
            .constant => |offset| offset,
            .passive => null,
            .global => |expression| switch (expression.evaluate(globals) orelse return null) {
                .i32 => |value| @as(u32, @bitCast(value)),
                .i64 => |value| @bitCast(value),
                else => null,
            },
        };
    }
};
