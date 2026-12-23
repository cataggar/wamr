//! Thread-safe allocator that keeps freed large blocks for reuse.
//!
//! General-purpose allocators map and unmap every large block separately. The
//! compiler grows and drops thousands of them (instruction lists, liveness
//! rows, scratch arenas), so it would spend much of its time faulting in
//! zeroed pages, and with several threads also waiting for the lock on the
//! address space. Smaller blocks go to the backing allocator unchanged.

const std = @import("std");

const Allocator = std.mem.Allocator;
const Alignment = std.mem.Alignment;

pub const BlockCache = struct {
    /// Blocks above this size are cached. `std.heap.smp_allocator` maps
    /// anything larger on its own.
    const threshold = 32 * 1024;
    const first_class = std.math.log2_int(usize, threshold) + 1;
    /// Classes end at 8 MiB. Moving larger blocks with `mremap` beats copying.
    const class_count = 8;
    const block_align: Alignment = .fromByteUnits(std.heap.page_size_min);
    /// Freed bytes to hold on to. Bounds what caching adds to the peak.
    const max_retained = 16 * 1024 * 1024;

    const FreeBlock = struct { next: ?*FreeBlock };

    backing: Allocator,
    lock: std.atomic.Mutex = .unlocked,
    free_blocks: [class_count]?*FreeBlock = @splat(null),
    retained: usize = 0,

    pub fn init(backing: Allocator) BlockCache {
        return .{ .backing = backing };
    }

    /// Return the retained blocks to the backing allocator.
    pub fn deinit(self: *BlockCache) void {
        for (&self.free_blocks, 0..) |*head, class| {
            while (head.*) |block| {
                head.* = block.next;
                self.backing.rawFree(blockMemory(block, class), block_align, @returnAddress());
            }
        }
        self.* = undefined;
    }

    pub fn allocator(self: *BlockCache) Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }

    /// Size class of a cached block, or null if the backing allocator serves
    /// the request directly. Depends only on the arguments every call repeats.
    fn classOf(len: usize, alignment: Alignment) ?usize {
        if (len <= threshold or alignment.compare(.gt, block_align)) return null;
        const class = std.math.log2_int_ceil(usize, len) - first_class;
        return if (class < class_count) class else null;
    }

    fn classSize(class: usize) usize {
        return @as(usize, 1) << @intCast(class + first_class);
    }

    fn blockMemory(block: *FreeBlock, class: usize) []u8 {
        return @as([*]u8, @ptrCast(block))[0..classSize(class)];
    }

    fn acquire(self: *BlockCache) void {
        // Held for a few instructions, unless its owner is off the CPU.
        while (!self.lock.tryLock()) std.Thread.yield() catch std.atomic.spinLoopHint();
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: Alignment, ret_addr: usize) ?[*]u8 {
        const self: *BlockCache = @ptrCast(@alignCast(ctx));
        const class = classOf(len, alignment) orelse return self.backing.rawAlloc(len, alignment, ret_addr);
        {
            self.acquire();
            defer self.lock.unlock();
            if (self.free_blocks[class]) |block| {
                self.free_blocks[class] = block.next;
                self.retained -= classSize(class);
                return @ptrCast(block);
            }
        }
        return self.backing.rawAlloc(classSize(class), block_align, ret_addr);
    }

    fn resize(ctx: *anyopaque, memory: []u8, alignment: Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *BlockCache = @ptrCast(@alignCast(ctx));
        const class = classOf(memory.len, alignment);
        if (class != classOf(new_len, alignment)) return false;
        return class != null or self.backing.rawResize(memory, alignment, new_len, ret_addr);
    }

    fn remap(ctx: *anyopaque, memory: []u8, alignment: Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *BlockCache = @ptrCast(@alignCast(ctx));
        const class = classOf(memory.len, alignment);
        if (class != classOf(new_len, alignment)) return null;
        return if (class != null) memory.ptr else self.backing.rawRemap(memory, alignment, new_len, ret_addr);
    }

    fn free(ctx: *anyopaque, memory: []u8, alignment: Alignment, ret_addr: usize) void {
        const self: *BlockCache = @ptrCast(@alignCast(ctx));
        const class = classOf(memory.len, alignment) orelse return self.backing.rawFree(memory, alignment, ret_addr);
        const block: *FreeBlock = @ptrCast(@alignCast(memory.ptr));
        {
            self.acquire();
            defer self.lock.unlock();
            if (self.retained + classSize(class) <= max_retained) {
                self.retained += classSize(class);
                block.next = self.free_blocks[class];
                self.free_blocks[class] = block;
                return;
            }
        }
        self.backing.rawFree(blockMemory(block, class), block_align, ret_addr);
    }
};

test "BlockCache reuses large blocks and forwards the rest" {
    var cache: BlockCache = .init(std.testing.allocator);
    defer cache.deinit();
    const allocator = cache.allocator();

    const first = try allocator.alloc(u8, 100_000);
    @memset(first, 0xAA);
    allocator.free(first);
    try std.testing.expectEqual(128 * 1024, cache.retained);
    // Any size of the same class gets the block back.
    const second = try allocator.alloc(u8, 70_000);
    try std.testing.expectEqual(first.ptr, second.ptr);
    try std.testing.expectEqual(0, cache.retained);
    // It may grow in place to the size of its class, but no further, and it
    // must not turn into a block of the backing allocator.
    try std.testing.expect(allocator.resize(second, 128 * 1024));
    try std.testing.expect(!allocator.resize(second.ptr[0 .. 128 * 1024], 128 * 1024 + 1));
    try std.testing.expect(!allocator.resize(second.ptr[0 .. 128 * 1024], 100));
    allocator.free(second.ptr[0 .. 128 * 1024]);

    const small = try allocator.alloc(u8, BlockCache.threshold);
    allocator.free(small);
    const huge = try allocator.alloc(u8, BlockCache.classSize(BlockCache.class_count - 1) + 1);
    allocator.free(huge);
    try std.testing.expectEqual(128 * 1024, cache.retained);
}

test "BlockCache holds on to a bounded amount" {
    var cache: BlockCache = .init(std.testing.allocator);
    defer cache.deinit();
    const allocator = cache.allocator();
    var blocks: [5][]u8 = undefined;
    for (&blocks) |*block| block.* = try allocator.alloc(u8, 4 * 1024 * 1024);
    for (blocks) |block| allocator.free(block);
    try std.testing.expectEqual(BlockCache.max_retained, cache.retained);
}

test "BlockCache never hands a block to two threads" {
    if (@import("builtin").single_threaded) return error.SkipZigTest;
    var cache: BlockCache = .init(std.heap.smp_allocator);
    defer cache.deinit();
    const churn = struct {
        fn churn(allocator: Allocator, seed: u8, clashes: *std.atomic.Value(u32)) void {
            var prng = std.Random.DefaultPrng.init(seed);
            for (0..2000) |_| {
                const block = allocator.alloc(u8, prng.random().intRangeAtMost(usize, 33_000, 130_000)) catch return;
                defer allocator.free(block);
                block[0] = seed;
                block[block.len - 1] = seed;
                std.atomic.spinLoopHint();
                if (block[0] != seed or block[block.len - 1] != seed) _ = clashes.fetchAdd(1, .monotonic);
            }
        }
    }.churn;
    var clashes: std.atomic.Value(u32) = .init(0);
    var threads: [4]std.Thread = undefined;
    for (&threads, 1..) |*thread, seed| thread.* = try std.Thread.spawn(.{}, churn, .{ cache.allocator(), @as(u8, @intCast(seed)), &clashes });
    for (threads) |thread| thread.join();
    try std.testing.expectEqual(0, clashes.load(.monotonic));
}
