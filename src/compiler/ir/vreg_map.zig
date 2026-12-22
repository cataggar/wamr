//! Dense map keyed by small consecutive ids (virtual registers, local slots).
//!
//! VRegs are allocated sequentially per function, so an array indexed by the
//! id replaces hashing and probing in the optimizer's hottest lookups. The API
//! mirrors the subset of `std.AutoHashMap` the passes use. Iteration is
//! deliberately absent: several passes emit code in hash-iteration order, and
//! those maps must stay hash maps for the output to remain unchanged.

const std = @import("std");
const ir = @import("ir.zig");

pub fn VRegMap(comptime V: type) type {
    return struct {
        const Self = @This();

        allocator: std.mem.Allocator,
        /// `stamps[k] == generation` marks `k` present, so clearing the map is
        /// a counter bump instead of a sweep.
        stamps: []u32 = &.{},
        values: []V = &.{},
        generation: u32 = 1,
        len: u32 = 0,
        /// Key bound to allocate for on first insertion.
        key_hint: u32,

        pub const GetOrPutResult = struct { value_ptr: *V, found_existing: bool };

        pub fn init(allocator: std.mem.Allocator) Self {
            return .initHint(allocator, 0);
        }

        /// `key_hint` is an expected exclusive key bound, usually
        /// `func.next_vreg`. Nothing is allocated until the first insertion,
        /// and larger keys grow the map.
        pub fn initHint(allocator: std.mem.Allocator, key_hint: u32) Self {
            return .{ .allocator = allocator, .key_hint = key_hint };
        }

        pub fn deinit(self: *Self) void {
            self.allocator.free(self.stamps);
            self.allocator.free(self.values);
            self.* = undefined;
        }

        pub fn count(self: *const Self) u32 {
            return self.len;
        }

        pub fn contains(self: *const Self, key: ir.VReg) bool {
            return key < self.stamps.len and self.stamps[key] == self.generation;
        }

        pub fn get(self: *const Self, key: ir.VReg) ?V {
            return if (self.contains(key)) self.values[key] else null;
        }

        pub fn getPtr(self: *const Self, key: ir.VReg) ?*V {
            return if (self.contains(key)) &self.values[key] else null;
        }

        pub fn getOrPut(self: *Self, key: ir.VReg) !GetOrPutResult {
            if (key >= self.stamps.len) try self.grow(key);
            const found = self.stamps[key] == self.generation;
            if (!found) {
                self.stamps[key] = self.generation;
                self.len += 1;
            }
            return .{ .value_ptr = &self.values[key], .found_existing = found };
        }

        pub fn put(self: *Self, key: ir.VReg, value: V) !void {
            const gop = try self.getOrPut(key);
            gop.value_ptr.* = value;
        }

        pub fn remove(self: *Self, key: ir.VReg) bool {
            if (!self.contains(key)) return false;
            self.stamps[key] = 0;
            self.len -= 1;
            return true;
        }

        pub fn clearRetainingCapacity(self: *Self) void {
            self.len = 0;
            if (self.generation == std.math.maxInt(u32)) {
                @memset(self.stamps, 0);
                self.generation = 0;
            }
            self.generation += 1;
        }

        fn grow(self: *Self, key: ir.VReg) !void {
            @branchHint(.cold);
            const old_len = self.stamps.len;
            const wanted: usize = @max(@as(usize, key) + 1, self.key_hint, old_len + old_len / 2, 16);
            // `values` first: a failure in between leaves it merely oversized.
            self.values = if (@sizeOf(V) == 0) @as([*]V, undefined)[0..wanted] else try self.allocator.realloc(self.values, wanted);
            self.stamps = try self.allocator.realloc(self.stamps, wanted);
            @memset(self.stamps[old_len..], 0);
        }
    };
}

test "VRegMap behaves like a hash map across growth, removal and clearing" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x1ee7);
    const random = prng.random();
    var want = std.AutoHashMap(ir.VReg, u64).init(allocator);
    defer want.deinit();
    var got = VRegMap(u64).initHint(allocator, 8);
    defer got.deinit();
    var set = VRegMap(void).init(allocator);
    defer set.deinit();
    for (0..4000) |i| {
        const key = random.uintLessThan(ir.VReg, 1 + @as(u32, @intCast(i / 8)));
        switch (random.uintLessThan(u8, 16)) {
            0 => if (i % 37 == 0) {
                want.clearRetainingCapacity();
                got.clearRetainingCapacity();
                set.clearRetainingCapacity();
            },
            1...4 => {
                const removed = want.remove(key);
                try std.testing.expectEqual(removed, got.remove(key));
                try std.testing.expectEqual(removed, set.remove(key));
            },
            else => {
                try want.put(key, i);
                try got.put(key, i);
                try set.put(key, {});
            },
        }
        const probe = random.int(ir.VReg) % 600;
        try std.testing.expectEqual(want.get(probe), got.get(probe));
        try std.testing.expectEqual(want.contains(probe), set.contains(probe));
        try std.testing.expectEqual(want.count(), got.count());
    }
}

test "VRegMap clearing survives generation wraparound" {
    var map = VRegMap(u32).init(std.testing.allocator);
    defer map.deinit();
    try map.put(3, 30);
    map.generation = std.math.maxInt(u32);
    map.stamps[3] = map.generation;
    map.stamps[4] = 1;
    map.clearRetainingCapacity();
    try std.testing.expectEqual(null, map.get(3));
    try std.testing.expectEqual(null, map.get(4));
}
