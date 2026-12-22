//! Live-interval construction shared by the linear-scan front ends.

const std = @import("std");
const ir = @import("ir.zig");
const analysis = @import("analysis.zig");
const ClobberPoint = @import("regalloc.zig").ClobberPoint;

const Allocator = std.mem.Allocator;

/// Accumulates per-vreg positions while a backend walks its emission order,
/// then turns them into intervals sorted by start.
pub const RangeBuilder = struct {
    const Info = struct {
        /// Zero doubles as "never used": an interval ends no earlier than it
        /// starts anyway.
        last_use: u32 = 0,
        /// Earliest block start at which the vreg is live-in. A value that is
        /// live into a block is live from that block's start, so its range
        /// must begin no later than there, even when its only textual def is
        /// positioned after that point. This is the loop-carried case: a value
        /// defined on a back-edge predecessor (e.g. a `parallel_copy` dst from
        /// #540 phi lowering) is used at the loop header, which precedes the
        /// latch in linear order. Without this the range would collapse to
        /// [latch, latch] and the allocator would reuse the register inside
        /// the loop (#818).
        first_live_in: u32 = std.math.maxInt(u32),
        type: ir.IrType = .i32,
        defined: bool = false,
        access_depth: u8 = 0,
        depth_hits: u8 = 0,
    };

    allocator: Allocator,
    /// Definition positions. Intervals that start together are allocated in
    /// this map's iteration order, so it has to stay a hash map.
    def_pos: std.AutoHashMap(ir.VReg, u32),
    info: std.ArrayList(Info) = .empty,

    pub fn init(allocator: Allocator, nvregs: u32) !RangeBuilder {
        var self: RangeBuilder = .{ .allocator = allocator, .def_pos = .init(allocator) };
        try self.reserve(nvregs);
        return self;
    }

    pub fn deinit(self: *RangeBuilder) void {
        self.def_pos.deinit();
        self.info.deinit(self.allocator);
    }

    fn reserve(self: *RangeBuilder, len: usize) !void {
        if (len <= self.info.items.len) return;
        try self.info.appendNTimes(self.allocator, .{}, len - self.info.items.len);
    }

    fn at(self: *RangeBuilder, vreg: ir.VReg) !*Info {
        if (vreg >= self.info.items.len) try self.reserve(@as(usize, vreg) + 1);
        return &self.info.items[vreg];
    }

    pub fn liveIn(self: *RangeBuilder, vreg: ir.VReg, block_start: u32) !void {
        const info = try self.at(vreg);
        info.last_use = @max(info.last_use, block_start);
        info.first_live_in = @min(info.first_live_in, block_start);
    }

    pub fn liveOut(self: *RangeBuilder, vreg: ir.VReg, block_end: u32) !void {
        const info = try self.at(vreg);
        info.last_use = @max(info.last_use, block_end);
    }

    pub fn define(self: *RangeBuilder, vreg: ir.VReg, ty: ir.IrType, pos: u32, block_depth: u8) !void {
        const info = try self.at(vreg);
        if (!info.defined) {
            info.defined = true;
            info.type = ty;
            try self.def_pos.put(vreg, pos);
        } else {
            info.last_use = @max(info.last_use, pos);
        }
        recordAccess(info, block_depth);
    }

    pub fn use(self: *RangeBuilder, vreg: ir.VReg, pos: u32, block_depth: u8) !void {
        const info = try self.at(vreg);
        info.last_use = pos;
        recordAccess(info, block_depth);
    }

    fn recordAccess(info: *Info, block_depth: u8) void {
        if (block_depth > info.access_depth) {
            info.access_depth = block_depth;
            info.depth_hits = 1;
        } else if (block_depth == info.access_depth) {
            info.depth_hits = @min(31, info.depth_hits + 1);
        }
    }

    /// `block_starts[i]` is the first position of the i-th block in
    /// `block_order`, with one trailing entry for the total length.
    pub fn finish(
        self: *RangeBuilder,
        block_order: []const ir.BlockId,
        block_starts: []const u32,
        depth_by_block: []const u8,
    ) ![]analysis.LiveRange {
        var depths = try SpanDepths.init(self.allocator, block_order, block_starts, depth_by_block);
        defer depths.deinit(self.allocator);

        const ranges = try self.allocator.alloc(analysis.LiveRange, self.def_pos.count());
        defer self.allocator.free(ranges);
        var next: usize = 0;
        var it = self.def_pos.iterator();
        while (it.next()) |entry| : (next += 1) {
            const vreg = entry.key_ptr.*;
            const info = &self.info.items[vreg];
            // For forward values the def dominates every use, so the live-in
            // bound only ever pulls loop-carried starts back.
            const start = @min(entry.value_ptr.*, info.first_live_in);
            const end = @max(start, info.last_use);
            const span_depth = depths.max(start, end);
            const depth: u8 = if (span_depth >= 2)
                @intCast(@min(@as(u16, 255), @as(u16, 2) + (@as(u16, info.access_depth) * 32) + @as(u16, info.depth_hits)))
            else
                span_depth;
            ranges[next] = .{ .vreg = vreg, .start = start, .end = end, .type = info.type, .max_loop_depth = depth };
        }
        return sortByStart(self.allocator, ranges, block_starts[block_starts.len - 1]);
    }
};

/// The clobbers at or after `pos` of a position-ordered list.
pub fn clobbersFrom(clobbers: []const ClobberPoint, pos: u32) []const ClobberPoint {
    const isBefore = struct {
        fn isBefore(limit: u32, clobber: ClobberPoint) bool {
            return clobber.pos < limit;
        }
    }.isBefore;
    return clobbers[std.sort.partitionPoint(ClobberPoint, clobbers, pos, isBefore)..];
}

pub fn areOrdered(clobbers: []const ClobberPoint) bool {
    if (clobbers.len == 0) return true;
    for (clobbers[0 .. clobbers.len - 1], clobbers[1..]) |a, b| if (a.pos > b.pos) return false;
    return true;
}

/// Stable counting sort: ties keep the order of `ranges`.
fn sortByStart(allocator: Allocator, ranges: []const analysis.LiveRange, npositions: u32) ![]analysis.LiveRange {
    const slots = try allocator.alloc(u32, @as(usize, npositions) + 1);
    defer allocator.free(slots);
    @memset(slots, 0);
    for (ranges) |range| slots[range.start] += 1;
    var total: u32 = 0;
    for (slots) |*slot| {
        const n = slot.*;
        slot.* = total;
        total += n;
    }
    const sorted = try allocator.alloc(analysis.LiveRange, ranges.len);
    for (ranges) |range| {
        sorted[slots[range.start]] = range;
        slots[range.start] += 1;
    }
    return sorted;
}

/// Answers "deepest loop nest of any block overlapping these positions" with
/// a sparse table, so long intervals do not rescan the block list.
const SpanDepths = struct {
    block_starts: []const u32,
    nblocks: usize,
    /// Row `k` holds, for each block index, the maximum over the next `2^k`
    /// blocks.
    table: []u8,

    fn init(
        allocator: Allocator,
        block_order: []const ir.BlockId,
        block_starts: []const u32,
        depth_by_block: []const u8,
    ) !SpanDepths {
        const n = block_order.len;
        const levels: usize = if (n == 0) 0 else std.math.log2_int(usize, n) + 1;
        const table = try allocator.alloc(u8, levels * n);
        for (block_order, 0..) |bid, i| table[i] = if (bid < depth_by_block.len) depth_by_block[bid] else 0;
        for (1..@max(levels, 1)) |k| {
            const prev = table[(k - 1) * n ..][0..n];
            const row = table[k * n ..][0..n];
            const half = @as(usize, 1) << @intCast(k - 1);
            for (row, 0..) |*out, i| out.* = if (i + half < n) @max(prev[i], prev[i + half]) else prev[i];
        }
        return .{ .block_starts = block_starts, .nblocks = n, .table = table };
    }

    fn deinit(self: *SpanDepths, allocator: Allocator) void {
        allocator.free(self.table);
    }

    /// `start` and `end` are inclusive positions.
    fn max(self: SpanDepths, start: u32, end: u32) u8 {
        const starts = self.block_starts;
        // First block ending after `start`, and one past the last block
        // beginning at or before `end`.
        const first = std.sort.partitionPoint(u32, starts[1..], start, notAfter);
        const limit = std.sort.partitionPoint(u32, starts[0..self.nblocks], end, notAfter);
        if (first >= limit) return 0;
        const k = std.math.log2_int(usize, limit - first);
        const row = self.table[@as(usize, k) * self.nblocks ..][0..self.nblocks];
        return @max(row[first], row[limit - (@as(usize, 1) << k)]);
    }

    fn notAfter(pos: u32, block_start: u32) bool {
        return block_start <= pos;
    }
};

test "SpanDepths matches a linear scan, including empty blocks" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xdeb7);
    const random = prng.random();
    for (0..50) |_| {
        const n = random.uintLessThan(usize, 40);
        const order = try allocator.alloc(ir.BlockId, n);
        defer allocator.free(order);
        const starts = try allocator.alloc(u32, n + 1);
        defer allocator.free(starts);
        const by_block = try allocator.alloc(u8, n);
        defer allocator.free(by_block);
        for (order, 0..) |*bid, i| bid.* = @intCast(i);
        random.shuffle(ir.BlockId, order);
        var pos: u32 = 0;
        for (starts[0..n], by_block) |*start, *depth| {
            start.* = pos;
            pos += random.uintLessThan(u32, 4);
            depth.* = random.uintLessThan(u8, 5);
        }
        starts[n] = pos;

        var depths = try SpanDepths.init(allocator, order, starts, by_block);
        defer depths.deinit(allocator);
        for (0..60) |_| {
            const start = random.uintAtMost(u32, pos);
            const end = start + random.uintAtMost(u32, pos - start);
            var want: u8 = 0;
            for (order, 0..) |bid, i| {
                if (starts[i + 1] > start and starts[i] <= end) want = @max(want, by_block[bid]);
            }
            try std.testing.expectEqual(want, depths.max(start, end));
        }
    }
}

test "clobbersFrom keeps every clobber at the start position" {
    const at = struct {
        fn at(pos: u32) ClobberPoint {
            return .{ .pos = pos, .regs_clobbered = 1 };
        }
    }.at;
    const clobbers = [_]ClobberPoint{ at(2), at(5), at(5), at(9) };
    try std.testing.expect(areOrdered(&clobbers));
    for ([_][2]usize{ .{ 0, 4 }, .{ 2, 4 }, .{ 3, 3 }, .{ 5, 3 }, .{ 6, 1 }, .{ 9, 1 }, .{ 10, 0 } }) |case| {
        try std.testing.expectEqual(case[1], clobbersFrom(&clobbers, @intCast(case[0])).len);
    }
    try std.testing.expectEqual(0, clobbersFrom(&.{}, 3).len);
}
