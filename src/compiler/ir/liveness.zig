//! Block-level liveness, solved one virtual register at a time.
//!
//! Most vregs never leave their defining block, so the solver only walks
//! registers with an upward-exposed use: from each such use it follows
//! predecessor edges until it meets a definition. Every (vreg, block) pair is
//! visited once, which makes the cost proportional to the size of the answer.
//! Results are flat sorted arrays rather than per-block hash sets.

const std = @import("std");
const ir = @import("ir.zig");
const analysis = @import("analysis.zig");

const Allocator = std.mem.Allocator;

/// Sorted set of ids backed by a slice of the solution.
pub const IdSet = struct {
    items: []const u32,

    pub fn count(self: IdSet) u32 {
        return @intCast(self.items.len);
    }

    pub fn contains(self: IdSet, id: u32) bool {
        const order = struct {
            fn order(key: u32, item: u32) std.math.Order {
                return std.math.order(key, item);
            }
        }.order;
        return std.sort.binarySearch(u32, self.items, id, order) != null;
    }
};

pub const BlockLiveness = struct {
    /// VRegs live at the start of the block.
    live_in: IdSet,
    /// VRegs live at the end of the block.
    live_out: IdSet,
};

/// Compressed rows: `row(k)` is the slice of `items` belonging to key `k`.
const Rows = struct {
    offsets: []u32 = &.{},
    items: []u32 = &.{},

    const Pair = struct { key: u32, item: u32 };

    /// Group `pairs` by key, keeping their relative order within a row.
    fn init(allocator: Allocator, nkeys: usize, pairs: []const Pair) !Rows {
        const offsets = try allocator.alloc(u32, nkeys + 1);
        errdefer allocator.free(offsets);
        const items = try allocator.alloc(u32, pairs.len);
        @memset(offsets, 0);
        for (pairs) |pair| offsets[pair.key] += 1;
        var end: u32 = 0;
        for (offsets) |*offset| {
            end += offset.*;
            offset.* = end;
        }
        // Filling back to front turns each end offset into a start offset.
        var i = pairs.len;
        while (i > 0) {
            i -= 1;
            const slot = &offsets[pairs[i].key];
            slot.* -= 1;
            items[slot.*] = pairs[i].item;
        }
        return .{ .offsets = offsets, .items = items };
    }

    fn deinit(self: *Rows, allocator: Allocator) void {
        allocator.free(self.offsets);
        allocator.free(self.items);
    }

    fn row(self: Rows, key: u32) []const u32 {
        if (key + 1 >= self.offsets.len) return &.{};
        return self.items[self.offsets[key]..self.offsets[key + 1]];
    }

    /// Swap keys and items. Rows come out sorted by the old key.
    fn transpose(self: Rows, allocator: Allocator, nitems: usize) !Rows {
        const offsets = try allocator.alloc(u32, nitems + 1);
        errdefer allocator.free(offsets);
        const items = try allocator.alloc(u32, self.items.len);
        var result: Rows = .{ .offsets = offsets, .items = items };
        result.fillTransposed(self);
        return result;
    }

    /// Overwrite `self` with the transpose of `source`, which must hold the
    /// same number of items.
    fn fillTransposed(self: *Rows, source: Rows) void {
        const offsets = self.offsets;
        @memset(offsets, 0);
        for (source.items) |item| offsets[item] += 1;
        var end: u32 = 0;
        for (offsets) |*offset| {
            end += offset.*;
            offset.* = end;
        }
        var key = source.offsets.len - 1;
        while (key > 0) {
            key -= 1;
            for (source.row(@intCast(key))) |item| {
                offsets[item] -= 1;
                self.items[offsets[item]] = @intCast(key);
            }
        }
    }
};

pub const Liveness = struct {
    allocator: Allocator,
    nblocks: u32,
    /// Exclusive bound of the vregs the function mentions.
    nvregs: u32,
    /// Blocks where a vreg is read before any definition in that block.
    use_blocks: Rows = .{},
    /// Blocks that define a vreg.
    def_blocks: Rows = .{},
    /// Blocks a vreg is live into, and live out of.
    in_blocks: Rows = .{},
    out_blocks: Rows = .{},
    /// The same two relations keyed by block.
    live_in: Rows = .{},
    live_out: Rows = .{},

    pub fn deinit(self: *Liveness) void {
        inline for (.{ "use_blocks", "def_blocks", "in_blocks", "out_blocks", "live_in", "live_out" }) |name| {
            @field(self, name).deinit(self.allocator);
        }
        self.* = undefined;
    }

    pub fn get(self: *const Liveness, bid: ir.BlockId) ?BlockLiveness {
        if (bid >= self.nblocks) return null;
        return .{
            .live_in = .{ .items = self.live_in.row(bid) },
            .live_out = .{ .items = self.live_out.row(bid) },
        };
    }

    /// Whether some block has both vregs live on entry.
    pub fn bothLiveIn(self: *const Liveness, u: ir.VReg, v: ir.VReg) bool {
        const a = self.in_blocks.row(u);
        const b = self.in_blocks.row(v);
        var i: usize = 0;
        var j: usize = 0;
        while (i < a.len and j < b.len) {
            if (a[i] == b[j]) return true;
            if (a[i] < b[j]) i += 1 else j += 1;
        }
        return false;
    }

    /// Blocks in ascending order that read, define or carry out `vreg`. A
    /// block outside this list cannot observe the register at all, because a
    /// live-in register is either used there or also live out.
    const Touched = struct {
        rows: [3][]const u32,

        fn init(self: *const Liveness, vreg: ir.VReg) Touched {
            return .{ .rows = .{ self.use_blocks.row(vreg), self.def_blocks.row(vreg), self.out_blocks.row(vreg) } };
        }

        fn next(self: *Touched) ?ir.BlockId {
            var lowest: u32 = std.math.maxInt(u32);
            for (self.rows) |row| {
                if (row.len != 0) lowest = @min(lowest, row[0]);
            }
            if (lowest == std.math.maxInt(u32)) return null;
            for (&self.rows) |*row| {
                if (row.len != 0 and row.*[0] == lowest) row.* = row.*[1..];
            }
            return lowest;
        }
    };

    pub const SharedBlocks = struct {
        a: Touched,
        b: Touched,

        pub fn next(self: *SharedBlocks) ?ir.BlockId {
            var x = self.a.next() orelse return null;
            var y = self.b.next() orelse return null;
            while (x != y) {
                if (x < y) x = self.a.next() orelse return null else y = self.b.next() orelse return null;
            }
            return x;
        }
    };

    /// Every block, in ascending order, where both vregs are read, defined or
    /// live. Interference between them can only arise in one of these.
    pub fn sharedBlocks(self: *const Liveness, u: ir.VReg, v: ir.VReg) SharedBlocks {
        return .{ .a = .init(self, u), .b = .init(self, v) };
    }
};

pub const PhiUses = enum {
    /// Phi operands are ordinary uses in the join block.
    in_block,
    /// Each phi operand is live out of its predecessor and never enters the
    /// join (#392).
    on_edges,
};

/// Backward liveness for every block, including unreachable ones.
pub fn compute(func: *const ir.IrFunction, allocator: Allocator, phi_uses: PhiUses) !Liveness {
    const nblocks: u32 = @intCast(func.blocks.items.len);
    var scan: Scan = .{ .allocator = allocator };
    defer scan.deinit();
    try scan.run(func, phi_uses);
    const nvregs: u32 = @intCast(scan.last_def.items.len);

    var result: Liveness = .{ .allocator = allocator, .nblocks = nblocks, .nvregs = nvregs };
    errdefer result.deinit();
    result.use_blocks = try .init(allocator, nvregs, scan.uses.items);
    result.def_blocks = try .init(allocator, nvregs, scan.defs.items);
    var edge_uses: Rows = if (scan.edge_uses.items.len == 0) .{} else try .init(allocator, nvregs, scan.edge_uses.items);
    defer edge_uses.deinit(allocator);
    var preds: Rows = try .init(allocator, nblocks, scan.edges.items);
    defer preds.deinit(allocator);

    try solve(&result, preds, edge_uses, allocator);
    // The solver appends blocks in worklist order. Keying the relation by
    // block and back leaves the rows of both directions sorted.
    inline for (.{ .{ "in_blocks", "live_in" }, .{ "out_blocks", "live_out" } }) |names| {
        const by_vreg = &@field(result, names[0]);
        const by_block = &@field(result, names[1]);
        by_block.* = try by_vreg.transpose(allocator, nblocks);
        by_vreg.fillTransposed(by_block.*);
    }
    return result;
}

fn solve(result: *Liveness, preds: Rows, edge_uses: Rows, allocator: Allocator) !void {
    const State = struct {
        in_blocks: std.ArrayList(u32) = .empty,
        out_blocks: std.ArrayList(u32) = .empty,
        /// `stamps[b] == vreg + 1` when the block is in the vreg's set.
        stamps: []Stamps,
        allocator: Allocator,

        const Stamps = struct { def: u32 = 0, in: u32 = 0, out: u32 = 0 };

        fn addIn(self: *@This(), block: u32, stamp: u32) !void {
            if (self.stamps[block].in == stamp) return;
            self.stamps[block].in = stamp;
            try self.in_blocks.append(self.allocator, block);
        }

        fn addOut(self: *@This(), block: u32, stamp: u32) !void {
            const s = &self.stamps[block];
            if (s.out == stamp) return;
            s.out = stamp;
            try self.out_blocks.append(self.allocator, block);
            if (s.def != stamp) try self.addIn(block, stamp);
        }
    };

    var state: State = .{ .stamps = try allocator.alloc(State.Stamps, result.nblocks), .allocator = allocator };
    defer allocator.free(state.stamps);
    defer state.in_blocks.deinit(allocator);
    defer state.out_blocks.deinit(allocator);
    @memset(state.stamps, .{});

    result.in_blocks.offsets = try allocator.alloc(u32, @as(usize, result.nvregs) + 1);
    result.out_blocks.offsets = try allocator.alloc(u32, @as(usize, result.nvregs) + 1);
    for (0..result.nvregs) |i| {
        const vreg: u32 = @intCast(i);
        const stamp = vreg + 1;
        const in_start = state.in_blocks.items.len;
        const out_start = state.out_blocks.items.len;
        result.in_blocks.offsets[i] = @intCast(in_start);
        result.out_blocks.offsets[i] = @intCast(out_start);
        const uses = result.use_blocks.row(vreg);
        const arms = edge_uses.row(vreg);
        if (uses.len == 0 and arms.len == 0) continue;

        for (result.def_blocks.row(vreg)) |block| state.stamps[block].def = stamp;
        for (uses) |block| try state.addIn(block, stamp);
        for (arms) |block| try state.addOut(block, stamp);
        // The live-in list doubles as the worklist.
        var next = in_start;
        while (next < state.in_blocks.items.len) : (next += 1) {
            for (preds.row(state.in_blocks.items[next])) |pred| try state.addOut(pred, stamp);
        }
    }
    result.in_blocks.offsets[result.nvregs] = @intCast(state.in_blocks.items.len);
    result.out_blocks.offsets[result.nvregs] = @intCast(state.out_blocks.items.len);
    result.in_blocks.items = try state.in_blocks.toOwnedSlice(allocator);
    result.out_blocks.items = try state.out_blocks.toOwnedSlice(allocator);
}

/// One forward pass gathering upward-exposed uses, definitions and CFG edges.
const Scan = struct {
    allocator: Allocator,
    uses: std.ArrayList(Rows.Pair) = .empty,
    defs: std.ArrayList(Rows.Pair) = .empty,
    edge_uses: std.ArrayList(Rows.Pair) = .empty,
    /// Keyed by successor, so grouping yields predecessor lists.
    edges: std.ArrayList(Rows.Pair) = .empty,
    /// Block + 1 of the latest use and definition seen of each vreg.
    last_use: std.ArrayList(u32) = .empty,
    last_def: std.ArrayList(u32) = .empty,
    block: u32 = 0,

    fn deinit(self: *Scan) void {
        inline for (.{ "uses", "defs", "edge_uses", "edges", "last_use", "last_def" }) |name| {
            @field(self, name).deinit(self.allocator);
        }
    }

    fn run(self: *Scan, func: *const ir.IrFunction, phi_uses: PhiUses) !void {
        try self.reserveVReg(func.next_vreg);
        for (func.blocks.items, 0..) |*block, i| {
            self.block = @intCast(i);
            for (block.instructions.items) |*inst| {
                if (phi_uses == .on_edges and inst.op == .phi) {
                    for (inst.op.phi) |edge| {
                        try self.reserveVReg(edge.val);
                        if (edge.block < func.blocks.items.len) {
                            try self.edge_uses.append(self.allocator, .{ .key = edge.val, .item = edge.block });
                        }
                    }
                } else {
                    try analysis.addInstUses(self, inst.*);
                }
                if (inst.dest) |dest| try self.define(dest);
                switch (inst.op) {
                    .parallel_copy => |pairs| for (pairs) |pair| try self.define(pair.dst),
                    .br => |target| try self.addEdge(target),
                    .br_if => |br| {
                        try self.addEdge(br.then_block);
                        try self.addEdge(br.else_block);
                    },
                    .br_table => |bt| {
                        for (bt.targets) |target| try self.addEdge(target);
                        try self.addEdge(bt.default);
                    },
                    else => {},
                }
            }
        }
    }

    fn reserveVReg(self: *Scan, vreg: ir.VReg) !void {
        const old_len = self.last_def.items.len;
        if (vreg < old_len) return;
        try self.last_use.resize(self.allocator, @as(usize, vreg) + 1);
        try self.last_def.resize(self.allocator, @as(usize, vreg) + 1);
        @memset(self.last_use.items[old_len..], 0);
        @memset(self.last_def.items[old_len..], 0);
    }

    /// `analysis.addInstUses` reports each operand through this method.
    pub fn put(self: *Scan, vreg: ir.VReg, _: void) !void {
        try self.reserveVReg(vreg);
        const stamp = self.block + 1;
        if (self.last_def.items[vreg] == stamp or self.last_use.items[vreg] == stamp) return;
        self.last_use.items[vreg] = stamp;
        try self.uses.append(self.allocator, .{ .key = vreg, .item = self.block });
    }

    fn define(self: *Scan, vreg: ir.VReg) !void {
        try self.reserveVReg(vreg);
        const stamp = self.block + 1;
        if (self.last_def.items[vreg] == stamp) return;
        self.last_def.items[vreg] = stamp;
        try self.defs.append(self.allocator, .{ .key = vreg, .item = self.block });
    }

    fn addEdge(self: *Scan, target: ir.BlockId) !void {
        try self.edges.append(self.allocator, .{ .key = target, .item = self.block });
    }
};

const ReferenceSets = struct {
    live_in: std.AutoHashMap(ir.VReg, void),
    live_out: std.AutoHashMap(ir.VReg, void),
};

/// Differential oracle for the solver: sweep every block in reverse index order
/// over hash sets until nothing changes.
fn computeRoundRobin(
    func: *const ir.IrFunction,
    allocator: std.mem.Allocator,
) !std.AutoHashMap(ir.BlockId, ReferenceSets) {
    var successors = try analysis.buildSuccessors(func, allocator);
    defer analysis.freeBlockIdMap(&successors, allocator);

    var liveness = std.AutoHashMap(ir.BlockId, ReferenceSets).init(allocator);
    for (0..func.blocks.items.len) |idx| {
        try liveness.put(@intCast(idx), .{
            .live_in = std.AutoHashMap(ir.VReg, void).init(allocator),
            .live_out = std.AutoHashMap(ir.VReg, void).init(allocator),
        });
    }

    var changed = true;
    while (changed) {
        changed = false;
        var block_idx: usize = func.blocks.items.len;
        while (block_idx > 0) {
            block_idx -= 1;
            const bid: ir.BlockId = @intCast(block_idx);
            const block = &func.blocks.items[block_idx];
            const bl = liveness.getPtr(bid).?;

            if (successors.get(bid)) |succs| {
                for (succs) |succ_id| {
                    if (liveness.getPtr(succ_id)) |succ_bl| {
                        var sit = succ_bl.live_in.iterator();
                        while (sit.next()) |entry| {
                            const result = try bl.live_out.getOrPut(entry.key_ptr.*);
                            if (!result.found_existing) {
                                result.value_ptr.* = {};
                                changed = true;
                            }
                        }
                    }
                }
            }

            var live = std.AutoHashMap(ir.VReg, void).init(allocator);
            defer live.deinit();
            var lit = bl.live_out.iterator();
            while (lit.next()) |entry| try live.put(entry.key_ptr.*, {});

            var inst_idx: usize = block.instructions.items.len;
            while (inst_idx > 0) {
                inst_idx -= 1;
                const inst = block.instructions.items[inst_idx];
                if (inst.dest) |dest| _ = live.remove(dest);
                if (inst.op == .parallel_copy) {
                    for (inst.op.parallel_copy) |p| _ = live.remove(p.dst);
                }
                try analysis.addInstUses(&live, inst);
            }

            var wit = live.iterator();
            while (wit.next()) |entry| {
                const result = try bl.live_in.getOrPut(entry.key_ptr.*);
                if (!result.found_existing) {
                    result.value_ptr.* = {};
                    changed = true;
                }
            }
        }
    }

    return liveness;
}

fn expectMatchesReference(func: *const ir.IrFunction) !void {
    const allocator = std.testing.allocator;
    var reference = try computeRoundRobin(func, allocator);
    defer {
        var it = reference.valueIterator();
        while (it.next()) |sets| {
            sets.live_in.deinit();
            sets.live_out.deinit();
        }
        reference.deinit();
    }
    var actual = try compute(func, allocator, .in_block);
    defer actual.deinit();

    for (0..func.blocks.items.len) |i| {
        const want = reference.get(@intCast(i)).?;
        const got = actual.get(@intCast(i)).?;
        try std.testing.expectEqual(want.live_in.count(), got.live_in.count());
        try std.testing.expectEqual(want.live_out.count(), got.live_out.count());
        for (got.live_in.items) |v| try std.testing.expect(want.live_in.contains(v));
        for (got.live_out.items) |v| try std.testing.expect(want.live_out.contains(v));
    }
}

test "liveness matches the round-robin reference across CFG shapes" {
    const allocator = std.testing.allocator;
    const builders = [_]*const fn (std.mem.Allocator) anyerror!ir.IrFunction{
        &buildDiamondLivenessFunc,
        &buildLoopLivenessFunc,
        &buildNestedLoopLivenessFunc,
        &buildChainLivenessFunc,
        &buildUnreachableBlockLivenessFunc,
        &buildUnreachableIntoReachableLivenessFunc,
        &buildMultiExitLivenessFunc,
        &buildSelfLoopLivenessFunc,
    };
    for (builders) |build| {
        var func = try build(allocator);
        defer func.deinit();
        try expectMatchesReference(&func);
    }
}

/// Random blocks over a handful of vregs with several definitions each, as
/// `parallel_copy` lowering produces, wired into an arbitrary CFG.
fn buildRandomFunc(random: std.Random, allocator: std.mem.Allocator) !ir.IrFunction {
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    errdefer func.deinit();
    const nblocks = 1 + random.uintLessThan(u32, 12);
    for (0..nblocks) |_| _ = try func.newBlock();
    func.next_vreg = 1 + random.uintLessThan(u32, 10);
    const nvregs = func.next_vreg;
    for (func.blocks.items) |*block| {
        for (0..random.uintLessThan(usize, 6)) |_| {
            const a = random.uintLessThan(u32, nvregs);
            const b = random.uintLessThan(u32, nvregs);
            const c = random.uintLessThan(u32, nvregs);
            try block.append(switch (random.uintLessThan(u8, 3)) {
                0 => .{ .op = .{ .iconst_32 = 0 }, .dest = a },
                1 => .{ .op = .{ .add = .{ .lhs = b, .rhs = c } }, .dest = a },
                else => .{ .op = .{ .parallel_copy = try allocator.dupe(ir.Inst.ParallelCopy, &.{
                    .{ .dst = a, .src = b, .ty = .i32 },
                    .{ .dst = b, .src = c, .ty = .i32 },
                }) } },
            });
        }
        try block.append(switch (random.uintLessThan(u8, 4)) {
            0 => .{ .op = .{ .ret = random.uintLessThan(u32, nvregs) } },
            1 => .{ .op = .{ .br = random.uintLessThan(u32, nblocks) } },
            else => .{ .op = .{ .br_if = .{
                .cond = random.uintLessThan(u32, nvregs),
                .then_block = random.uintLessThan(u32, nblocks),
                .else_block = random.uintLessThan(u32, nblocks),
            } } },
        });
    }
    return func;
}

test "liveness matches the reference on random multi-definition CFGs" {
    var prng = std.Random.DefaultPrng.init(0x11fe);
    for (0..500) |_| {
        var func = try buildRandomFunc(prng.random(), std.testing.allocator);
        defer func.deinit();
        try expectMatchesReference(&func);
    }
}

test "sharedBlocks covers every block that can see both vregs" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5a5a);
    for (0..200) |_| {
        var func = try buildRandomFunc(prng.random(), allocator);
        defer func.deinit();
        var solution = try compute(&func, allocator, .in_block);
        defer solution.deinit();
        for (0..func.next_vreg) |ui| for (0..func.next_vreg) |vi| {
            const u: ir.VReg = @intCast(ui);
            const v: ir.VReg = @intCast(vi);
            var both_in = false;
            var shared = solution.sharedBlocks(u, v);
            var upcoming = shared.next();
            for (func.blocks.items, 0..) |*block, i| {
                const sets = solution.get(@intCast(i)).?;
                both_in = both_in or (sets.live_in.contains(u) and sets.live_in.contains(v));
                const expected = sees(block, sets, u) and sees(block, sets, v);
                try std.testing.expectEqual(expected, upcoming != null and upcoming.? == i);
                if (expected) upcoming = shared.next();
            }
            try std.testing.expectEqual(null, upcoming);
            try std.testing.expectEqual(both_in, solution.bothLiveIn(u, v));
        };
    }
}

fn sees(block: *const ir.BasicBlock, sets: BlockLiveness, vreg: ir.VReg) bool {
    const Uses = struct {
        vreg: ir.VReg,
        found: bool = false,
        pub fn put(self: *@This(), v: ir.VReg, _: void) !void {
            if (v == self.vreg) self.found = true;
        }
    };
    var uses: Uses = .{ .vreg = vreg };
    for (block.instructions.items) |inst| {
        analysis.addInstUses(&uses, inst) catch unreachable;
        if (inst.dest == vreg) return true;
        if (inst.op == .parallel_copy) {
            for (inst.op.parallel_copy) |pair| if (pair.dst == vreg) return true;
        }
    }
    return uses.found or sets.live_in.contains(vreg) or sets.live_out.contains(vreg);
}

fn buildDiamondLivenessFunc(allocator: std.mem.Allocator) !ir.IrFunction {
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    errdefer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();
    const a = func.newVReg();
    const c = func.newVReg();
    const cond = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = a });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 2 }, .dest = c });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 0 }, .dest = cond });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = b1, .else_block = b2 } } });
    const t1 = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = a, .rhs = c } }, .dest = t1 });
    try func.getBlock(b1).append(.{ .op = .{ .br = b3 } });
    const t2 = func.newVReg();
    try func.getBlock(b2).append(.{ .op = .{ .sub = .{ .lhs = a, .rhs = c } }, .dest = t2 });
    try func.getBlock(b2).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b3).append(.{ .op = .{ .ret = a } });
    return func;
}

fn buildLoopLivenessFunc(allocator: std.mem.Allocator) !ir.IrFunction {
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    errdefer func.deinit();
    const entry = try func.newBlock();
    const header = try func.newBlock();
    const body = try func.newBlock();
    const exit = try func.newBlock();
    const acc = func.newVReg();
    const cond = func.newVReg();
    // acc defined in entry, used in body and exit (live across the loop).
    try func.getBlock(entry).append(.{ .op = .{ .iconst_32 = 10 }, .dest = acc });
    try func.getBlock(entry).append(.{ .op = .{ .br = header } });
    try func.getBlock(header).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond });
    try func.getBlock(header).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = body, .else_block = exit } } });
    const t = func.newVReg();
    try func.getBlock(body).append(.{ .op = .{ .add = .{ .lhs = acc, .rhs = acc } }, .dest = t });
    try func.getBlock(body).append(.{ .op = .{ .br = header } }); // backedge
    try func.getBlock(exit).append(.{ .op = .{ .ret = acc } });
    return func;
}

fn buildNestedLoopLivenessFunc(allocator: std.mem.Allocator) !ir.IrFunction {
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    errdefer func.deinit();
    const entry = try func.newBlock();
    const outer = try func.newBlock();
    const inner = try func.newBlock();
    const inner_body = try func.newBlock();
    const outer_tail = try func.newBlock();
    const exit = try func.newBlock();
    const base = func.newVReg();
    const c1 = func.newVReg();
    const c2 = func.newVReg();
    try func.getBlock(entry).append(.{ .op = .{ .iconst_32 = 7 }, .dest = base });
    try func.getBlock(entry).append(.{ .op = .{ .br = outer } });
    try func.getBlock(outer).append(.{ .op = .{ .iconst_32 = 1 }, .dest = c1 });
    try func.getBlock(outer).append(.{ .op = .{ .br_if = .{ .cond = c1, .then_block = inner, .else_block = exit } } });
    try func.getBlock(inner).append(.{ .op = .{ .iconst_32 = 1 }, .dest = c2 });
    try func.getBlock(inner).append(.{ .op = .{ .br_if = .{ .cond = c2, .then_block = inner_body, .else_block = outer_tail } } });
    const t = func.newVReg();
    try func.getBlock(inner_body).append(.{ .op = .{ .add = .{ .lhs = base, .rhs = base } }, .dest = t });
    try func.getBlock(inner_body).append(.{ .op = .{ .br = inner } }); // inner backedge
    try func.getBlock(outer_tail).append(.{ .op = .{ .br = outer } }); // outer backedge
    try func.getBlock(exit).append(.{ .op = .{ .ret = base } });
    return func;
}

fn buildChainLivenessFunc(allocator: std.mem.Allocator) !ir.IrFunction {
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    errdefer func.deinit();
    const v = func.newVReg();
    var prev = try func.newBlock();
    try func.getBlock(prev).append(.{ .op = .{ .iconst_32 = 3 }, .dest = v });
    // Long chain so the value is live across many blocks — the case where
    // reverse-index round-robin needs several sweeps but the worklist
    // converges directly. Both must agree.
    var i: u32 = 0;
    while (i < 12) : (i += 1) {
        const next = try func.newBlock();
        try func.getBlock(prev).append(.{ .op = .{ .br = next } });
        prev = next;
    }
    try func.getBlock(prev).append(.{ .op = .{ .ret = v } });
    return func;
}

fn buildUnreachableBlockLivenessFunc(allocator: std.mem.Allocator) !ir.IrFunction {
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    errdefer func.deinit();
    const entry = try func.newBlock();
    const exit = try func.newBlock();
    // Unreachable block with no predecessors; both solvers must still
    // compute its liveness from its own instructions.
    const unreachable_block = try func.newBlock();
    const v = func.newVReg();
    try func.getBlock(entry).append(.{ .op = .{ .iconst_32 = 5 }, .dest = v });
    try func.getBlock(entry).append(.{ .op = .{ .br = exit } });
    try func.getBlock(exit).append(.{ .op = .{ .ret = v } });
    const w = func.newVReg();
    const t = func.newVReg();
    try func.getBlock(unreachable_block).append(.{ .op = .{ .iconst_32 = 9 }, .dest = w });
    try func.getBlock(unreachable_block).append(.{ .op = .{ .add = .{ .lhs = w, .rhs = w } }, .dest = t });
    try func.getBlock(unreachable_block).append(.{ .op = .{ .ret = t } });
    return func;
}

fn buildUnreachableIntoReachableLivenessFunc(allocator: std.mem.Allocator) !ir.IrFunction {
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    errdefer func.deinit();
    const entry = try func.newBlock();
    const mid = try func.newBlock();
    // Unreachable block that branches into a reachable block: `mid` lists it
    // as a predecessor, so when `mid.live_in` grows the worklist must
    // re-enqueue the unreachable block to grow its `live_out`.
    const unreachable_block = try func.newBlock();
    const a = func.newVReg();
    try func.getBlock(entry).append(.{ .op = .{ .iconst_32 = 3 }, .dest = a });
    try func.getBlock(entry).append(.{ .op = .{ .br = mid } });
    try func.getBlock(mid).append(.{ .op = .{ .ret = a } });
    const b = func.newVReg();
    try func.getBlock(unreachable_block).append(.{ .op = .{ .iconst_32 = 4 }, .dest = b });
    try func.getBlock(unreachable_block).append(.{ .op = .{ .br = mid } });
    return func;
}

fn buildMultiExitLivenessFunc(allocator: std.mem.Allocator) !ir.IrFunction {
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    errdefer func.deinit();
    const entry = try func.newBlock();
    const e1 = try func.newBlock();
    const e2 = try func.newBlock();
    const x = func.newVReg();
    const cond = func.newVReg();
    // x is live into e1 (ret x) but not e2 — the two exits diverge.
    try func.getBlock(entry).append(.{ .op = .{ .iconst_32 = 8 }, .dest = x });
    try func.getBlock(entry).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond });
    try func.getBlock(entry).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = e1, .else_block = e2 } } });
    try func.getBlock(e1).append(.{ .op = .{ .ret = x } });
    const y = func.newVReg();
    try func.getBlock(e2).append(.{ .op = .{ .iconst_32 = 2 }, .dest = y });
    try func.getBlock(e2).append(.{ .op = .{ .ret = y } });
    return func;
}

fn buildSelfLoopLivenessFunc(allocator: std.mem.Allocator) !ir.IrFunction {
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    errdefer func.deinit();
    const entry = try func.newBlock();
    const loop = try func.newBlock();
    const exit = try func.newBlock();
    const acc = func.newVReg();
    const cond = func.newVReg();
    const t = func.newVReg();
    // `loop` branches to itself; acc is live across the self-edge.
    try func.getBlock(entry).append(.{ .op = .{ .iconst_32 = 6 }, .dest = acc });
    try func.getBlock(entry).append(.{ .op = .{ .br = loop } });
    try func.getBlock(loop).append(.{ .op = .{ .add = .{ .lhs = acc, .rhs = acc } }, .dest = t });
    try func.getBlock(loop).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond });
    try func.getBlock(loop).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = loop, .else_block = exit } } });
    try func.getBlock(exit).append(.{ .op = .{ .ret = acc } });
    return func;
}
