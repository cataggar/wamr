//! When a frame slot that several values share is taken.

const std = @import("std");

/// Half-open, in the positions of `gpr_split.zig`.
pub const Interval = struct {
    from: u32,
    to: u32,

    pub fn before(_: void, a: Interval, b: Interval) bool {
        return a.from < b.from;
    }
};

pub const SlotUse = struct {
    /// Disjoint, in order.
    taken: std.ArrayList(Interval) = .empty,

    /// Whether a value that lives in `lifetime` can move in.
    pub fn fits(self: *const SlotUse, lifetime: []const Interval) bool {
        for (lifetime) |i| {
            const at = self.firstEndingAfter(i.from);
            if (at < self.taken.items.len and self.taken.items[at].from < i.to) return false;
        }
        return true;
    }

    pub fn add(self: *SlotUse, a: std.mem.Allocator, lifetime: []const Interval) !void {
        std.debug.assert(self.fits(lifetime));
        for (lifetime) |i| {
            const at = self.firstEndingAfter(i.from);
            // A chain of copies leaves no gaps, and so only one interval.
            if (at > 0 and self.taken.items[at - 1].to == i.from) {
                self.taken.items[at - 1].to = i.to;
            } else try self.taken.insert(a, at, i);
        }
    }

    fn firstEndingAfter(self: *const SlotUse, position: u32) usize {
        return std.sort.upperBound(Interval, self.taken.items, position, struct {
            fn cmp(key: u32, i: Interval) std.math.Order {
                return std.math.order(key, i.to);
            }
        }.cmp);
    }
};

test "a slot takes values whose lifetimes do not overlap" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var slot: SlotUse = .{};
    try slot.add(a, &.{ .{ .from = 10, .to = 20 }, .{ .from = 40, .to = 50 } });
    for ([_]Interval{
        .{ .from = 0, .to = 11 },  .{ .from = 19, .to = 25 }, .{ .from = 12, .to = 14 },
        .{ .from = 30, .to = 60 }, .{ .from = 0, .to = 100 },
    }) |i| try std.testing.expect(!slot.fits(&.{i}));
    try std.testing.expect(!slot.fits(&.{ .{ .from = 0, .to = 5 }, .{ .from = 49, .to = 51 } }));
    try slot.add(a, &.{ .{ .from = 0, .to = 10 }, .{ .from = 20, .to = 30 }, .{ .from = 50, .to = 51 } });
    try std.testing.expectEqualSlices(Interval, &.{ .{ .from = 0, .to = 10 }, .{ .from = 10, .to = 30 }, .{ .from = 40, .to = 51 } }, slot.taken.items);
    try std.testing.expect(slot.fits(&.{.{ .from = 30, .to = 40 }}));
}
