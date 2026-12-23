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
    constant: u32,
    global: GlobalExpression,
    passive,

    /// Null if the offset is past the end of any memory or table.
    pub fn resolve(self: SegmentOffset, globals: []const *types.GlobalInstance) ?u32 {
        return switch (self) {
            .constant => |offset| offset,
            .passive => null,
            .global => |expression| switch (expression.evaluate(globals) orelse return null) {
                .i32 => |value| @bitCast(value),
                .i64 => |value| std.math.cast(u32, @as(u64, @bitCast(value))),
                else => null,
            },
        };
    }
};
