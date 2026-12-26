//! Memory for a component instance that runs for a long time: an instance of
//! `wamr serve`, which answers requests until it traps, or the instance of `wamr run`.
//! An arena would keep every allocation until the instance ends, also those that
//! each call or request frees again.

const std = @import("std");

/// Builds with runtime safety check every free, resize and remap against the
/// allocations that are in use, as `std.heap.DebugAllocator` does.
const safe = std.debug.runtime_safety;

/// The memory of one instance. Memory that it frees is used again, so that one
/// instance can answer requests or calls for ever. When it ends, all of it goes back to
/// the system, also what it did not free, so that a server that replaces instances
/// does not grow either.
pub const Memory = struct {
    gpa: std.mem.Allocator,
    slots: Slots,
    pages: Pages,

    pub fn create(gpa: std.mem.Allocator) error{OutOfMemory}!*Memory {
        const self = try gpa.create(Memory);
        self.* = .{ .gpa = gpa, .slots = .{ .pages = &self.pages }, .pages = .{ .gpa = gpa } };
        return self;
    }

    pub fn allocator(self: *Memory) std.mem.Allocator {
        return self.slots.allocator();
    }

    /// The bytes that the instance has taken from the system.
    pub fn held(self: *Memory) usize {
        return self.pages.held();
    }

    pub fn destroy(self: *Memory) void {
        if (safe) self.slots.used.deinit(self.gpa);
        self.pages.deinit();
        self.gpa.destroy(self);
    }
};

/// The small allocations of an instance. Each takes a slot of a power-of-two size, cut
/// from a bucket of `Pages`, and the next allocation of that size uses a freed slot
/// again; a bucket stays with its size until the instance ends. Calls and requests
/// allocate and free the same sizes again and again, which then costs neither a new
/// bucket nor a page of the system. Larger allocations are blocks of `Pages`.
const Slots = struct {
    pages: *Pages,
    mutex: std.Io.Mutex = .init,
    freed: [classes]?*FreeSlot = @splat(null),
    /// What each size has not cut from its last bucket yet.
    rest: [classes][]u8 = @splat(&.{}),
    /// The size class of each slot in use.
    used: if (safe) std.AutoHashMapUnmanaged(usize, u8) else void = if (safe) .empty else {},

    const FreeSlot = struct { next: ?*FreeSlot };
    const min_shift = std.math.log2_int(usize, @sizeOf(FreeSlot));
    const classes = std.math.log2_int(usize, Pages.bucket_size) - min_shift + 1;

    fn allocator(self: *Slots) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }

    /// The size class of an allocation, or null for a block. A slot of `2^n` bytes has
    /// that alignment too, because buckets are aligned to their size.
    fn classOf(len: usize, alignment: std.mem.Alignment) ?usize {
        const size = @max(len, alignment.toByteUnits(), @sizeOf(FreeSlot));
        if (size > Pages.bucket_size) return null;
        return std.math.log2_int_ceil(usize, size) - min_shift;
    }

    fn sameClass(a: ?usize, b: ?usize) bool {
        if (a) |x| return if (b) |y| x == y else false;
        return b == null;
    }

    fn alloc(context: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *Slots = @ptrCast(@alignCast(context));
        const class = classOf(len, alignment) orelse return self.pages.allocator().rawAlloc(len, alignment, ret_addr);
        std.Io.Threaded.mutexLockUncancelable(&self.mutex);
        defer std.Io.Threaded.mutexUnlock(&self.mutex);
        if (safe) self.used.ensureUnusedCapacity(self.pages.gpa, 1) catch return null;
        const slot = self.take(class, ret_addr) orelse return null;
        if (safe) self.used.putAssumeCapacityNoClobber(@intFromPtr(slot), @intCast(class));
        return slot;
    }

    fn take(self: *Slots, class: usize, ret_addr: usize) ?[*]u8 {
        if (self.freed[class]) |slot| {
            self.freed[class] = slot.next;
            return @ptrCast(slot);
        }
        const size = @as(usize, 1) << @intCast(class + min_shift);
        if (self.rest[class].len < size) {
            const bucket = self.pages.allocator().rawAlloc(Pages.bucket_size, Pages.bucket_alignment, ret_addr) orelse return null;
            self.rest[class] = bucket[0..Pages.bucket_size];
        }
        defer self.rest[class] = self.rest[class][size..];
        return self.rest[class].ptr;
    }

    fn misuse(self: *Slots, memory: []u8, class: usize) ?Misuse {
        if (safe) {
            const used = self.used.get(@intFromPtr(memory.ptr)) orelse return .not_in_use;
            if (used != class) return .other_size;
        }
        return null;
    }

    fn check(self: *Slots, memory: []u8, class: usize) void {
        if (safe) {
            std.Io.Threaded.mutexLockUncancelable(&self.mutex);
            defer std.Io.Threaded.mutexUnlock(&self.mutex);
            report(self.misuse(memory, class));
        }
    }

    fn resize(context: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *Slots = @ptrCast(@alignCast(context));
        const class = classOf(memory.len, alignment);
        if (!sameClass(class, classOf(new_len, alignment))) return false;
        if (class) |c| {
            self.check(memory, c);
            return true;
        }
        return self.pages.allocator().rawResize(memory, alignment, new_len, ret_addr);
    }

    fn remap(context: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *Slots = @ptrCast(@alignCast(context));
        const class = classOf(memory.len, alignment);
        if (!sameClass(class, classOf(new_len, alignment))) return null;
        if (class) |c| {
            self.check(memory, c);
            return memory.ptr;
        }
        return self.pages.allocator().rawRemap(memory, alignment, new_len, ret_addr);
    }

    fn free(context: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *Slots = @ptrCast(@alignCast(context));
        const class = classOf(memory.len, alignment) orelse return self.pages.allocator().rawFree(memory, alignment, ret_addr);
        std.Io.Threaded.mutexLockUncancelable(&self.mutex);
        defer std.Io.Threaded.mutexUnlock(&self.mutex);
        report(self.misuse(memory, class));
        if (safe) _ = self.used.remove(@intFromPtr(memory.ptr));
        const slot: *FreeSlot = @ptrCast(@alignCast(memory.ptr));
        slot.* = .{ .next = self.freed[class] };
        self.freed[class] = slot;
    }
};

/// The pages of the system that an instance holds: buckets for the slots, which come
/// from larger chunks, and larger blocks, which come from the system and are recorded.
const Pages = struct {
    gpa: std.mem.Allocator,
    mutex: std.Io.Mutex = .init,
    chunks: std.ArrayListUnmanaged([*]align(bucket_size) u8) = .empty,
    /// The bytes of the last chunk that buckets have.
    carved: usize = chunk_size,
    free_buckets: ?*FreeBucket = null,
    blocks: std.AutoHashMapUnmanaged(usize, Block) = .empty,
    /// Blocks removed since the last rehash. They stay in the way of searches until then.
    removed: usize = 0,
    /// The bytes of `blocks`.
    bytes: usize = 0,

    const Block = struct { len: usize, alignment: std.mem.Alignment };
    const FreeBucket = struct { next: ?*FreeBucket };
    const bucket_size = 16 * 1024;
    const bucket_alignment: std.mem.Alignment = .fromByteUnits(bucket_size);
    const chunk_size = 16 * bucket_size;
    const system = std.heap.page_allocator;

    fn allocator(self: *Pages) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }

    fn isBucket(len: usize, alignment: std.mem.Alignment) bool {
        return len == bucket_size and alignment == bucket_alignment;
    }

    fn held(self: *Pages) usize {
        std.Io.Threaded.mutexLockUncancelable(&self.mutex);
        defer std.Io.Threaded.mutexUnlock(&self.mutex);
        return self.chunks.items.len * chunk_size + self.bytes;
    }

    fn alloc(context: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *Pages = @ptrCast(@alignCast(context));
        std.Io.Threaded.mutexLockUncancelable(&self.mutex);
        defer std.Io.Threaded.mutexUnlock(&self.mutex);
        if (isBucket(len, alignment)) return self.bucket();
        self.blocks.ensureUnusedCapacity(self.gpa, 1) catch return null;
        const ptr = system.rawAlloc(len, alignment, ret_addr) orelse return null;
        self.blocks.putAssumeCapacityNoClobber(@intFromPtr(ptr), .{ .len = len, .alignment = alignment });
        self.bytes += len;
        return ptr;
    }

    fn bucket(self: *Pages) ?[*]u8 {
        if (self.free_buckets) |free_bucket| {
            self.free_buckets = free_bucket.next;
            return @ptrCast(free_bucket);
        }
        if (self.carved == chunk_size) {
            self.chunks.ensureUnusedCapacity(self.gpa, 1) catch return null;
            const chunk = system.rawAlloc(chunk_size, bucket_alignment, @returnAddress()) orelse return null;
            self.chunks.appendAssumeCapacity(@alignCast(chunk));
            self.carved = 0;
        }
        defer self.carved += bucket_size;
        return self.chunks.items[self.chunks.items.len - 1] + self.carved;
    }

    /// A block never takes the shape of a bucket, which `free` would keep.
    fn resize(context: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *Pages = @ptrCast(@alignCast(context));
        if (isBucket(memory.len, alignment) or isBucket(new_len, alignment)) return false;
        std.Io.Threaded.mutexLockUncancelable(&self.mutex);
        defer std.Io.Threaded.mutexUnlock(&self.mutex);
        report(self.misuse(memory, alignment));
        if (!system.rawResize(memory, alignment, new_len, ret_addr)) return false;
        self.blocks.getPtr(@intFromPtr(memory.ptr)).?.len = new_len;
        self.bytes = self.bytes - memory.len + new_len;
        return true;
    }

    fn remap(context: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *Pages = @ptrCast(@alignCast(context));
        if (isBucket(memory.len, alignment) or isBucket(new_len, alignment)) return null;
        std.Io.Threaded.mutexLockUncancelable(&self.mutex);
        defer std.Io.Threaded.mutexUnlock(&self.mutex);
        report(self.misuse(memory, alignment));
        self.blocks.ensureUnusedCapacity(self.gpa, 1) catch return null;
        const ptr = system.rawRemap(memory, alignment, new_len, ret_addr) orelse return null;
        self.remove(memory.ptr);
        self.blocks.putAssumeCapacityNoClobber(@intFromPtr(ptr), .{ .len = new_len, .alignment = alignment });
        self.bytes = self.bytes - memory.len + new_len;
        return ptr;
    }

    fn free(context: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *Pages = @ptrCast(@alignCast(context));
        std.Io.Threaded.mutexLockUncancelable(&self.mutex);
        defer std.Io.Threaded.mutexUnlock(&self.mutex);
        if (isBucket(memory.len, alignment)) {
            const free_bucket: *FreeBucket = @ptrCast(@alignCast(memory.ptr));
            free_bucket.* = .{ .next = self.free_buckets };
            self.free_buckets = free_bucket;
            return;
        }
        report(self.misuse(memory, alignment));
        self.remove(memory.ptr);
        self.bytes -= memory.len;
        system.rawFree(memory, alignment, ret_addr);
    }

    fn misuse(self: *Pages, memory: []u8, alignment: std.mem.Alignment) ?Misuse {
        if (safe) {
            const block = self.blocks.get(@intFromPtr(memory.ptr)) orelse return .not_in_use;
            if (block.len != memory.len or block.alignment != alignment) return .other_size;
        }
        return null;
    }

    fn remove(self: *Pages, ptr: [*]u8) void {
        _ = self.blocks.remove(@intFromPtr(ptr));
        self.removed += 1;
        if (self.removed < self.blocks.capacity() / 2) return;
        self.removed = 0;
        self.blocks.rehash(std.hash_map.AutoContext(usize){});
    }

    /// Give back what is left.
    fn deinit(self: *Pages) void {
        var blocks = self.blocks.iterator();
        while (blocks.next()) |block| {
            const ptr: [*]u8 = @ptrFromInt(block.key_ptr.*);
            system.rawFree(ptr[0..block.value_ptr.len], block.value_ptr.alignment, @returnAddress());
        }
        for (self.chunks.items) |chunk| system.rawFree(chunk[0..chunk_size], bucket_alignment, @returnAddress());
        self.blocks.deinit(self.gpa);
        self.chunks.deinit(self.gpa);
    }
};

/// A free, resize or remap that does not match an allocation in use: a second free,
/// memory of another allocator, or another size or alignment.
const Misuse = enum { not_in_use, other_size };

fn report(misuse: ?Misuse) void {
    switch (misuse orelse return) {
        .not_in_use => @panic("instance memory: the memory is not in use"),
        .other_size => @panic("instance memory: the memory has another size or alignment than its allocation"),
    }
}

test "instance memory: allocations of every size and alignment" {
    const memory = try Memory.create(std.testing.allocator);
    defer memory.destroy();
    try std.heap.testAllocator(memory.allocator());
    try std.heap.testAllocatorAligned(memory.allocator());
    try std.heap.testAllocatorLargeAlignment(memory.allocator());
    try std.heap.testAllocatorAlignedShrink(memory.allocator());
}

test "instance memory: a freed slot is used again" {
    const memory = try Memory.create(std.testing.allocator);
    defer memory.destroy();
    const gpa = memory.allocator();
    const first = try gpa.alloc(u8, 24);
    gpa.free(first);
    for (0..1000) |_| {
        const again = try gpa.alloc(u8, 24);
        try std.testing.expectEqual(first.ptr, again.ptr);
        gpa.free(again);
    }
    // A block of the system goes back to it.
    const held = memory.held();
    gpa.free(try gpa.alloc(u8, 100 * 1024));
    try std.testing.expectEqual(held, memory.held());
}

test "instance memory: builds with runtime safety find a free that does not match an allocation" {
    if (!safe) return error.SkipZigTest;
    const memory = try Memory.create(std.testing.allocator);
    defer memory.destroy();
    const gpa = memory.allocator();
    const slot = try gpa.alloc(u8, 24);
    const class = Slots.classOf(24, .@"1").?;
    try std.testing.expectEqual(null, memory.slots.misuse(slot, class));
    try std.testing.expectEqual(.other_size, memory.slots.misuse(slot, Slots.classOf(100, .@"1").?));
    var foreign: [24]u8 = undefined;
    try std.testing.expectEqual(.not_in_use, memory.slots.misuse(&foreign, class));
    gpa.free(slot);
    try std.testing.expectEqual(.not_in_use, memory.slots.misuse(slot, class));
    const block = try gpa.alloc(u8, 100 * 1024);
    defer gpa.free(block);
    try std.testing.expectEqual(null, memory.pages.misuse(block, .@"1"));
    try std.testing.expectEqual(.other_size, memory.pages.misuse(block[0 .. 90 * 1024], .@"1"));
    try std.testing.expectEqual(.not_in_use, memory.pages.misuse(block[1024..], .@"1"));
}
