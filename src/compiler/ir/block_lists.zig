//! Successor and predecessor lists for every block of a function.

const std = @import("std");
const ir = @import("ir.zig");

const Allocator = std.mem.Allocator;

pub const BlockLists = struct {
    allocator: Allocator,
    lists: std.ArrayList([]const ir.BlockId) = .empty,
    /// Backs the lists laid out at construction.
    storage: []ir.BlockId = &.{},
    /// Lists replaced through `set`.
    replaced: std.ArrayList([]const ir.BlockId) = .empty,

    pub fn deinit(self: *BlockLists) void {
        for (self.replaced.items) |list| self.allocator.free(list);
        self.replaced.deinit(self.allocator);
        self.lists.deinit(self.allocator);
        self.allocator.free(self.storage);
        self.* = undefined;
    }

    pub fn count(self: *const BlockLists) usize {
        return self.lists.items.len;
    }

    pub fn get(self: *const BlockLists, bid: ir.BlockId) ?[]const ir.BlockId {
        return if (bid < self.lists.items.len) self.lists.items[bid] else null;
    }

    /// Replace the list of `bid`, which may be one past the last block, with
    /// a copy of `parts` joined together.
    pub fn set(self: *BlockLists, bid: ir.BlockId, parts: []const []const ir.BlockId) !void {
        try self.replaced.ensureUnusedCapacity(self.allocator, 1);
        try self.lists.ensureUnusedCapacity(self.allocator, 1);
        const list = try std.mem.concat(self.allocator, ir.BlockId, parts);
        self.replaced.appendAssumeCapacity(list);
        if (bid == self.lists.items.len) {
            self.lists.appendAssumeCapacity(list);
        } else {
            self.lists.items[bid] = list;
        }
    }

    pub fn clone(self: *const BlockLists, allocator: Allocator) !BlockLists {
        var total: usize = 0;
        for (self.lists.items) |list| total += list.len;
        var out: BlockLists = .{ .allocator = allocator };
        errdefer out.deinit();
        try out.lists.ensureTotalCapacityPrecise(allocator, self.lists.items.len);
        out.storage = try allocator.alloc(ir.BlockId, total);
        var used: usize = 0;
        for (self.lists.items) |list| {
            const copy = out.storage[used..][0..list.len];
            @memcpy(copy, list);
            out.lists.appendAssumeCapacity(copy);
            used += list.len;
        }
        return out;
    }

    /// Branch targets of each block in instruction order, duplicates included.
    pub fn successors(func: *const ir.IrFunction, allocator: Allocator) !BlockLists {
        const nblocks = func.blocks.items.len;
        var targets: std.ArrayList(ir.BlockId) = .empty;
        defer targets.deinit(allocator);
        const ends = try allocator.alloc(usize, nblocks);
        defer allocator.free(ends);
        for (func.blocks.items, ends) |*block, *end| {
            for (block.instructions.items) |*inst| {
                switch (inst.op) {
                    .br => |target| try targets.append(allocator, target),
                    .br_if => |br| try targets.appendSlice(allocator, &.{ br.then_block, br.else_block }),
                    .br_table => |bt| {
                        try targets.appendSlice(allocator, bt.targets);
                        try targets.append(allocator, bt.default);
                    },
                    else => {},
                }
            }
            end.* = targets.items.len;
        }

        var out: BlockLists = .{ .allocator = allocator };
        errdefer out.deinit();
        try out.lists.ensureTotalCapacityPrecise(allocator, nblocks);
        out.storage = try targets.toOwnedSlice(allocator);
        var start: usize = 0;
        for (ends) |end| {
            out.lists.appendAssumeCapacity(out.storage[start..end]);
            start = end;
        }
        return out;
    }

    /// Distinct predecessors of each block.
    pub fn predecessors(succs: *const BlockLists, allocator: Allocator) !BlockLists {
        const nblocks = succs.count();
        const visit_order = try legacyVisitOrder(nblocks, allocator);
        defer allocator.free(visit_order);

        // `last_pred[b]` is one more than the latest predecessor counted for
        // `b`; edges leave one block at a time, so that spots duplicates.
        const last_pred = try allocator.alloc(u32, nblocks);
        defer allocator.free(last_pred);
        const starts = try allocator.alloc(usize, nblocks + 1);
        defer allocator.free(starts);
        @memset(last_pred, 0);
        @memset(starts, 0);
        for (succs.lists.items, 1..) |list, stamp| {
            for (list) |to| {
                if (last_pred[to] == stamp) continue;
                last_pred[to] = @intCast(stamp);
                starts[to] += 1;
            }
        }
        var total: usize = 0;
        for (starts) |*start| {
            const n = start.*;
            start.* = total;
            total += n;
        }

        var out: BlockLists = .{ .allocator = allocator };
        errdefer out.deinit();
        try out.lists.ensureTotalCapacityPrecise(allocator, nblocks);
        out.storage = try allocator.alloc(ir.BlockId, total);
        for (starts[0..nblocks], starts[1..]) |start, end| out.lists.appendAssumeCapacity(out.storage[start..end]);
        @memset(last_pred, 0);
        for (visit_order) |from| {
            for (succs.lists.items[from]) |to| {
                if (last_pred[to] == from + 1) continue;
                last_pred[to] = from + 1;
                out.storage[starts[to]] = from;
                starts[to] += 1;
            }
        }
        return out;
    }
};

/// The order in which predecessors are listed.
///
/// It decides phi-operand order and through that vreg numbering, so it is part
/// of the compiler's output. It was first defined by iterating a hash map that
/// held blocks `0..nblocks`; replay that map to keep emitting the same code.
fn legacyVisitOrder(nblocks: usize, allocator: Allocator) ![]ir.BlockId {
    const order = try allocator.alloc(ir.BlockId, nblocks);
    errdefer allocator.free(order);
    var map = std.AutoHashMap(ir.BlockId, void).init(allocator);
    defer map.deinit();
    for (0..nblocks) |bid| try map.put(@intCast(bid), {});
    var it = map.keyIterator();
    for (order) |*slot| slot.* = it.next().?.*;
    return order;
}

test "BlockLists orders predecessors like the hash map it replaced" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xb10c);
    const random = prng.random();
    for (0..60) |round| {
        var func = ir.IrFunction.init(allocator, 0, 0, 0);
        defer func.deinit();
        const nblocks: u32 = @intCast(1 + round * 7);
        for (0..nblocks) |_| _ = try func.newBlock();
        for (func.blocks.items) |*block| {
            const a = random.uintLessThan(u32, nblocks);
            const b = random.uintLessThan(u32, nblocks);
            try block.append(.{ .op = if (random.boolean()) .{ .br = a } else .{ .br_if = .{ .cond = 0, .then_block = a, .else_block = b } } });
        }
        var succs = try BlockLists.successors(&func, allocator);
        defer succs.deinit();
        var preds = try BlockLists.predecessors(&succs, allocator);
        defer preds.deinit();
        var copy = try preds.clone(allocator);
        defer copy.deinit();

        var reference = std.AutoHashMap(ir.BlockId, []const ir.BlockId).init(allocator);
        defer reference.deinit();
        for (0..nblocks) |bid| try reference.put(@intCast(bid), succs.get(@intCast(bid)).?);
        for (0..nblocks) |to| {
            var want: std.ArrayList(ir.BlockId) = .empty;
            defer want.deinit(allocator);
            var it = reference.iterator();
            while (it.next()) |entry| {
                if (std.mem.indexOfScalar(ir.BlockId, entry.value_ptr.*, @intCast(to)) != null) try want.append(allocator, entry.key_ptr.*);
            }
            try std.testing.expectEqualSlices(ir.BlockId, want.items, preds.get(@intCast(to)).?);
            try std.testing.expectEqualSlices(ir.BlockId, want.items, copy.get(@intCast(to)).?);
        }
    }
}

test "BlockLists.set replaces and appends lists" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const block = func.getBlock(try func.newBlock());
    try block.append(.{ .op = .{ .br = 0 } });
    var lists = try BlockLists.successors(&func, allocator);
    defer lists.deinit();
    try lists.set(0, &.{ lists.get(0).?, &.{ 4, 5 } });
    try lists.set(1, &.{&.{7}});
    try std.testing.expectEqualSlices(ir.BlockId, &.{ 0, 4, 5 }, lists.get(0).?);
    try std.testing.expectEqualSlices(ir.BlockId, &.{7}, lists.get(1).?);
    try std.testing.expectEqual(null, lists.get(2));
}
