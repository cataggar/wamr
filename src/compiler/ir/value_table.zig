//! Scoped hash table of available pure expressions for value numbering.
//!
//! Entries form a stack that follows the dominator-tree walk: `restore` drops
//! everything recorded since the matching `snapshot`. Since a lookup precedes
//! every insertion, at most one entry matches any instruction, and the result
//! is the same one a front-to-back scan of the stack would find.

const std = @import("std");
const ir = @import("ir.zig");
const passes = @import("passes.zig");

pub const ValueTable = struct {
    const none = std.math.maxInt(u32);
    const min_buckets = 64;
    const Entry = struct { inst: ir.Inst, vreg: ir.VReg, hash: u32, next: u32 };

    allocator: std.mem.Allocator,
    entries: std.ArrayList(Entry) = .empty,
    /// Newest entry of each chain. Chains link newest to oldest, so popping
    /// the entry stack only ever unlinks chain heads.
    buckets: []u32 = &.{},

    pub fn init(allocator: std.mem.Allocator) ValueTable {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *ValueTable) void {
        self.entries.deinit(self.allocator);
        self.allocator.free(self.buckets);
    }

    pub fn snapshot(self: *const ValueTable) usize {
        return self.entries.items.len;
    }

    pub fn restore(self: *ValueTable, len: usize) void {
        while (self.entries.items.len > len) {
            const entry = self.entries.pop().?;
            self.buckets[entry.hash & (self.buckets.len - 1)] = entry.next;
        }
    }

    /// Return the vreg already holding the value of `inst`, or record `vreg`
    /// as holding it and return null.
    pub fn findOrPut(self: *ValueTable, inst: ir.Inst, vreg: ir.VReg) !?ir.VReg {
        const hash = hashInst(inst);
        if (self.buckets.len != 0) {
            var index = self.buckets[hash & (self.buckets.len - 1)];
            while (index != none) {
                const entry = &self.entries.items[index];
                if (entry.hash == hash and entry.inst.type == inst.type and passes.sameOp(entry.inst, inst)) return entry.vreg;
                index = entry.next;
            }
        }
        if (self.entries.items.len >= self.buckets.len) try self.growBuckets();
        const bucket = &self.buckets[hash & (self.buckets.len - 1)];
        try self.entries.append(self.allocator, .{ .inst = inst, .vreg = vreg, .hash = hash, .next = bucket.* });
        bucket.* = @intCast(self.entries.items.len - 1);
        return null;
    }

    fn growBuckets(self: *ValueTable) !void {
        const buckets = try self.allocator.alloc(u32, @max(min_buckets, self.buckets.len * 2));
        self.allocator.free(self.buckets);
        self.buckets = buckets;
        @memset(buckets, none);
        for (self.entries.items, 0..) |*entry, i| {
            const bucket = &buckets[entry.hash & (buckets.len - 1)];
            entry.next = bucket.*;
            bucket.* = @intCast(i);
        }
    }

    /// Covers the opcode, the type, scalar immediates and register operands,
    /// all of which `sameOp` compares. Other immediates only cost collisions.
    fn hashInst(inst: ir.Inst) u32 {
        var h: u64 = @as(u64, @backingInt(std.meta.activeTag(inst.op))) << 8 | @backingInt(inst.type);
        switch (inst.op) {
            .iconst_32 => |v| h = mix(h, @as(u32, @bitCast(v))),
            .iconst_64 => |v| h = mix(h, @bitCast(v)),
            .fconst_32 => |v| h = mix(h, @as(u32, @bitCast(v))),
            .fconst_64 => |v| h = mix(h, @bitCast(v)),
            .v128_const => |v| h = mix(mix(h, @truncate(v)), @truncate(v >> 64)),
            else => {
                const used = passes.getUsedVRegs(inst);
                for (used.slice()) |vreg| h = mix(h, vreg);
            },
        }
        return @truncate(mix(h, 0) >> 32);
    }

    fn mix(h: u64, v: u64) u64 {
        return (std.math.rotl(u64, h, 23) ^ v) *% 0x9E37_79B9_7F4A_7C15;
    }
};

test "ValueTable finds dominating values and forgets popped scopes" {
    var table = ValueTable.init(std.testing.allocator);
    defer table.deinit();

    const base = table.snapshot();
    // Enough entries to grow the bucket array while an outer scope is live.
    for (0..500) |i| {
        const op: ir.Inst.Op = .{ .iconst_32 = @intCast(i) };
        try std.testing.expectEqual(null, try table.findOrPut(.{ .op = op }, @intCast(i)));
    }
    const inner = table.snapshot();
    const add: ir.Inst = .{ .op = .{ .add = .{ .lhs = 1, .rhs = 2 } } };
    try std.testing.expectEqual(null, try table.findOrPut(add, 900));
    try std.testing.expectEqual(900, (try table.findOrPut(add, 901)).?);
    var wide = add;
    wide.type = .i64;
    try std.testing.expectEqual(null, try table.findOrPut(wide, 902));
    try std.testing.expectEqual(null, try table.findOrPut(.{ .op = .{ .add = .{ .lhs = 2, .rhs = 1 } } }, 903));

    table.restore(inner);
    try std.testing.expectEqual(null, try table.findOrPut(add, 904));
    try std.testing.expectEqual(250, (try table.findOrPut(.{ .op = .{ .iconst_32 = 250 } }, 905)).?);
    table.restore(base);
    try std.testing.expectEqual(null, try table.findOrPut(.{ .op = .{ .iconst_32 = 250 } }, 906));
}
