//! Single-threaded bump arena for the temporary data of one compiler step.
//!
//! Optimizer passes and codegen build dozens of short-lived tables per
//! function. Serving them from a buffer that survives from step to step
//! avoids a page fault per page per table. Unlike `std.heap.ArenaAllocator`
//! there are no atomics, and `reset` converges on one buffer sized for the
//! largest step seen so far.

const std = @import("std");

const Allocator = std.mem.Allocator;
const Alignment = std.mem.Alignment;

pub const ScratchArena = struct {
    const Chunk = struct { memory: []align(chunk_align) u8 };
    const chunk_align = std.atomic.cache_line;
    const min_chunk = 64 * 1024;

    backing: Allocator,
    chunks: std.ArrayList(Chunk) = .empty,
    /// Offset of the first free byte in the newest chunk.
    used: usize = 0,

    pub fn init(backing: Allocator) ScratchArena {
        return .{ .backing = backing };
    }

    pub fn deinit(self: *ScratchArena) void {
        self.release();
        self.chunks.deinit(self.backing);
        self.* = undefined;
    }

    fn release(self: *ScratchArena) void {
        for (self.chunks.items) |chunk| self.backing.free(chunk.memory);
        self.chunks.clearRetainingCapacity();
        self.used = 0;
    }

    /// Forget every allocation but keep the memory for the next step.
    pub fn reset(self: *ScratchArena) void {
        if (self.chunks.items.len > 1) {
            var total: usize = 0;
            for (self.chunks.items) |chunk| total += chunk.memory.len;
            self.release();
            // Failing to preallocate only makes the next step slower.
            self.addChunk(total) catch {};
        }
        self.used = 0;
    }

    fn addChunk(self: *ScratchArena, len: usize) !void {
        try self.chunks.ensureUnusedCapacity(self.backing, 1);
        const memory = try self.backing.alignedAlloc(u8, .fromByteUnits(chunk_align), len);
        self.chunks.appendAssumeCapacity(.{ .memory = memory });
        self.used = 0;
    }

    pub fn allocator(self: *ScratchArena) Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: Alignment, _: usize) ?[*]u8 {
        const self: *ScratchArena = @ptrCast(@alignCast(ctx));
        while (true) {
            if (self.chunks.getLastOrNull()) |chunk| {
                const base = @intFromPtr(chunk.memory.ptr);
                const start = alignment.forward(base + self.used) - base;
                if (start + len <= chunk.memory.len) {
                    self.used = start + len;
                    return chunk.memory.ptr + start;
                }
            }
            const previous = if (self.chunks.getLastOrNull()) |chunk| chunk.memory.len else 0;
            self.addChunk(@max(min_chunk, previous * 2, len + alignment.toByteUnits())) catch return null;
        }
    }

    /// Offset of `memory` if it is the newest allocation.
    fn lastOffset(self: *ScratchArena, memory: []u8) ?usize {
        const chunk = self.chunks.getLastOrNull() orelse return null;
        const base = @intFromPtr(chunk.memory.ptr);
        const start = @intFromPtr(memory.ptr);
        if (start < base or start + memory.len != base + self.used) return null;
        return start - base;
    }

    fn resize(ctx: *anyopaque, memory: []u8, _: Alignment, new_len: usize, _: usize) bool {
        const self: *ScratchArena = @ptrCast(@alignCast(ctx));
        const start = self.lastOffset(memory) orelse return new_len <= memory.len;
        if (start + new_len > self.chunks.getLast().memory.len) return false;
        self.used = start + new_len;
        return true;
    }

    fn remap(ctx: *anyopaque, memory: []u8, alignment: Alignment, new_len: usize, ra: usize) ?[*]u8 {
        return if (resize(ctx, memory, alignment, new_len, ra)) memory.ptr else null;
    }

    fn free(ctx: *anyopaque, memory: []u8, _: Alignment, _: usize) void {
        const self: *ScratchArena = @ptrCast(@alignCast(ctx));
        if (self.lastOffset(memory)) |start| self.used = start;
    }
};

test "ScratchArena keeps allocations disjoint and reuses its buffer" {
    var arena = ScratchArena.init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    for (0..4) |round| {
        var lists: [3]std.ArrayList(u64) = @splat(.empty);
        for (0..20_000) |i| {
            for (&lists, 0..) |*list, k| try list.append(gpa, i * 3 + k);
        }
        for (&lists, 0..) |*list, k| {
            for (list.items, 0..) |value, i| try std.testing.expectEqual(i * 3 + k, value);
        }
        const wide = try gpa.alignedAlloc(u8, .fromByteUnits(4096), 100);
        try std.testing.expect(std.mem.isAligned(@intFromPtr(wide.ptr), 4096));
        if (round >= 2) try std.testing.expectEqual(1, arena.chunks.items.len);
        arena.reset();
    }
}

test "ScratchArena resizes and frees only the newest allocation in place" {
    var arena = ScratchArena.init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    const a = try gpa.alloc(u8, 100);
    const b = try gpa.alloc(u8, 100);
    try std.testing.expect(!gpa.resize(a, 200));
    try std.testing.expect(gpa.resize(b, 200));
    gpa.free(b.ptr[0..200]);
    const c = try gpa.alloc(u8, 50);
    try std.testing.expectEqual(b.ptr, c.ptr);
    try std.testing.expect(!gpa.resize(c, 1 << 20));
}
