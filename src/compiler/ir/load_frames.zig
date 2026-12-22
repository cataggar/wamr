//! Scoped cache of available linear-memory loads for dominator-tree walks.

const std = @import("std");
const ir = @import("ir.zig");
const alias_class = @import("alias_class.zig");

const Allocator = std.mem.Allocator;
const MemKey = alias_class.MemKey;

/// Memory-load table whose entries expire as a group: a store or barrier
/// advances the epoch instead of visiting them.
pub const LoadCache = struct {
    pub const Entry = struct { vreg: ir.VReg, epoch: u64 };

    entries: std.HashMap(MemKey, Entry, KeyContext, std.hash_map.default_max_load_percentage),
    epoch: u64 = 0,

    const KeyContext = struct {
        pub fn hash(_: KeyContext, key: MemKey) u64 {
            const access = @as(u64, key.offset) << 16 | @as(u64, key.size) << 1 | @intFromBool(key.sign_extend);
            const h = (std.math.rotl(u64, access, 17) ^ key.base) *% 0x9E37_79B9_7F4A_7C15;
            return h ^ (h >> 29);
        }
        pub fn eql(_: KeyContext, a: MemKey, b: MemKey) bool {
            return std.meta.eql(a, b);
        }
    };

    pub fn init(allocator: Allocator) LoadCache {
        return .{ .entries = .init(allocator) };
    }

    pub fn deinit(self: *LoadCache) void {
        self.entries.deinit();
    }

    pub fn get(self: *const LoadCache, key: MemKey) ?ir.VReg {
        const entry = self.entries.getPtr(key) orelse return null;
        return if (entry.epoch == self.epoch) entry.vreg else null;
    }

    pub fn put(self: *LoadCache, key: MemKey, vreg: ir.VReg) !void {
        try self.entries.put(key, .{ .vreg = vreg, .epoch = self.epoch });
    }

    /// Expire every entry.
    pub fn invalidate(self: *LoadCache) void {
        self.epoch += 1;
    }
};

/// Load values visible at the current point of a dominator-tree DFS, shared by
/// `commonSubexprElimination`, `globalValueNumbering`, and
/// `forwardRedundantLoadsDominator` (issue #541).
///
/// Entries recorded in a block are visible in the blocks it dominates and
/// disappear when the walk leaves it. A store or barrier expires everything
/// recorded so far, in the current block and in all of its dominators.
///
/// That leaves BARRIERS (and stores) on a sibling branch: a merge block
/// dominated by the branch head IS reachable via the barrier-containing branch
/// on some execution path (issue #719). To expire the head's entries in time,
/// callers walk dom-tree children through `BarrierOrderedDomChildren` so
/// barrier subtrees are visited before their non-barrier siblings.
pub const LoadFrameStack = struct {
    const Undo = struct { key: MemKey, previous: ?LoadCache.Entry };

    cache: LoadCache,
    /// Overwritten entries, newest last.
    undo: std.ArrayList(Undo) = .empty,
    /// Length of `undo` when each active frame was pushed.
    frames: std.ArrayList(usize) = .empty,
    allocator: Allocator,

    pub fn init(allocator: Allocator) LoadFrameStack {
        return .{ .cache = .init(allocator), .allocator = allocator };
    }

    pub fn deinit(self: *LoadFrameStack) void {
        self.cache.deinit();
        self.undo.deinit(self.allocator);
        self.frames.deinit(self.allocator);
    }

    pub fn push(self: *LoadFrameStack) !void {
        try self.frames.append(self.allocator, self.undo.items.len);
    }

    pub fn pop(self: *LoadFrameStack) void {
        const start = self.frames.pop().?;
        while (self.undo.items.len > start) {
            const undo = self.undo.pop().?;
            // Expired entries can stay: nothing older under this key is live.
            const entry = self.cache.entries.getPtr(undo.key).?;
            entry.* = undo.previous orelse .{ .vreg = entry.vreg, .epoch = std.math.maxInt(u64) };
        }
    }

    pub fn lookup(self: *const LoadFrameStack, key: MemKey) ?ir.VReg {
        return self.cache.get(key);
    }

    /// Bind `key` to `vreg` until the current frame is popped.
    pub fn record(self: *LoadFrameStack, key: MemKey, vreg: ir.VReg) !void {
        try self.undo.append(self.allocator, .{ .key = key, .previous = self.cache.entries.get(key) });
        try self.cache.put(key, vreg);
    }

    pub fn invalidate(self: *LoadFrameStack) void {
        self.cache.invalidate();
    }
};

test "LoadFrameStack matches a stack of per-block maps" {
    const allocator = std.testing.allocator;
    const Reference = struct {
        const Map = std.AutoHashMap(MemKey, ir.VReg);
        frames: std.ArrayList(Map) = .empty,

        fn lookup(self: *@This(), key: MemKey) ?ir.VReg {
            var i = self.frames.items.len;
            while (i > 0) {
                i -= 1;
                if (self.frames.items[i].get(key)) |vreg| return vreg;
            }
            return null;
        }
    };
    var prng = std.Random.DefaultPrng.init(0xf4a3);
    const random = prng.random();
    var stack = LoadFrameStack.init(allocator);
    defer stack.deinit();
    var reference: Reference = .{};
    defer {
        for (reference.frames.items) |*frame| frame.deinit();
        reference.frames.deinit(allocator);
    }
    for (0..20_000) |i| {
        const key: MemKey = .{
            .base = random.uintLessThan(u32, 4),
            .offset = random.uintLessThan(u32, 3) * 8,
            .size = if (random.boolean()) 4 else 8,
            .sign_extend = random.boolean(),
            .type = if (random.boolean()) .i32 else .i64,
        };
        switch (random.uintLessThan(u8, 12)) {
            0, 1 => {
                try stack.push();
                try reference.frames.append(allocator, .init(allocator));
            },
            2, 3 => if (reference.frames.items.len > 0) {
                stack.pop();
                var frame = reference.frames.pop().?;
                frame.deinit();
            },
            4 => {
                stack.invalidate();
                for (reference.frames.items) |*frame| frame.clearRetainingCapacity();
            },
            else => if (reference.frames.items.len > 0) {
                try stack.record(key, @intCast(i));
                try reference.frames.items[reference.frames.items.len - 1].put(key, @intCast(i));
            },
        }
        try std.testing.expectEqual(reference.lookup(key), stack.lookup(key));
    }
}
