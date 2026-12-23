//! Reads a loop's final values from its loop variables.
//!
//! After phi lowering a rotated loop ends in
//!
//!     s = ...
//!     parallel_copy [d <- s]
//!     br_if header, exit
//!
//! and code after the loop reads `s`. That keeps `s` live out of the block
//! next to `d`, which holds the same value: two locations, and a copy between
//! them, per loop variable and iteration. Where `d` still equals `s`, this
//! pass reads `d` instead, so `s` dies at the copy and can be computed in
//! `d`'s location.

const std = @import("std");
const analysis = @import("analysis.zig");
const BlockLists = @import("block_lists.zig").BlockLists;
const ir = @import("ir.zig");
const passes = @import("passes.zig");
const verifier = @import("verifier.zig");

const none = std.math.maxInt(u32);

const Candidate = struct {
    value: ir.VReg,
    variable: ir.VReg,
    block: ir.BlockId,
};

const Pair = struct {
    vreg: ir.VReg,
    block: ir.BlockId,

    fn before(_: void, a: Pair, b: Pair) bool {
        return if (a.vreg != b.vreg) a.vreg < b.vreg else a.block < b.block;
    }

    /// The entries for `v` in a list sorted by `before`.
    fn of(list: []const Pair, v: ir.VReg) []const Pair {
        const start = std.sort.lowerBound(Pair, list, v, struct {
            fn cmp(key: ir.VReg, p: Pair) std.math.Order {
                return std.math.order(key, p.vreg);
            }
        }.cmp);
        var end = start;
        while (end < list.len and list[end].vreg == v) end += 1;
        return list[start..end];
    }
};

/// Returns whether anything was rewritten.
pub fn readLoopVariablesAtExits(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var candidates = try findCandidates(func, a);
    if (candidates.len == 0) return false;

    // By vreg: index into `candidates`, or `none`.
    const candidate_of = try a.alloc(u32, func.next_vreg);
    @memset(candidate_of, none);
    for (candidates, 0..) |c, i| candidate_of[c.value] = @intCast(i);

    var changed = renameInTerminators(func, candidates);

    const readers = try collectReaders(func, candidates, candidate_of, a);
    const definers = try collectVariableDefs(func, a);
    var region = try Region.init(func, a);
    var accepted: usize = 0;
    for (candidates) |c| {
        const read_in = Pair.of(readers, c.value);
        if (read_in.len == 0 or !try region.variableSurvives(c, read_in, Pair.of(definers, c.variable))) {
            candidate_of[c.value] = none;
            continue;
        }
        candidate_of[c.value] = @intCast(accepted);
        candidates[accepted] = c;
        accepted += 1;
    }
    if (accepted == 0) return changed;
    changed = true;

    for (func.blocks.items, 0..) |*block, b| {
        for (block.instructions.items) |*inst| {
            var found: FirstMatch = .{ .candidates = candidates[0..accepted], .candidate_of = candidate_of, .block = @intCast(b) };
            var previous: ?ir.VReg = null;
            while (true) {
                found.match = null;
                verifier.forEachOperand(inst.*, &found, FirstMatch.visit);
                const c = found.match orelse break;
                // Reading the original value stays correct if some operand
                // cannot be renamed.
                if (previous == c.value) break;
                previous = c.value;
                passes.replaceInInst(inst, c.value, c.variable);
            }
        }
    }
    return changed;
}

/// Values with a single, non-constant definition in the block whose trailing
/// copy hands them to a variable of the same type.
fn findCandidates(func: *const ir.IrFunction, a: std.mem.Allocator) ![]Candidate {
    const Def = struct { block: ir.BlockId = 0, count: u8 = 0, type: ir.IrType = .void, constant: bool = false };
    var list: std.ArrayList(Candidate) = .empty;
    const has_trailing_copy = for (func.blocks.items) |block| {
        if (trailingCopy(&block) != null) break true;
    } else false;
    if (!has_trailing_copy) return list.items;

    const defs = try a.alloc(Def, func.next_vreg);
    @memset(defs, .{});
    for (func.blocks.items, 0..) |block, b| {
        for (block.instructions.items) |inst| {
            if (inst.dest) |d| {
                defs[d] = .{
                    .block = @intCast(b),
                    .count = defs[d].count +| 1,
                    .type = inst.type,
                    .constant = inst.op == .iconst_32 or inst.op == .iconst_64,
                };
            }
            if (inst.op == .parallel_copy) {
                for (inst.op.parallel_copy) |p| defs[p.dst].count +|= 2;
            }
        }
    }
    const taken = try a.alloc(bool, func.next_vreg);
    @memset(taken, false);
    for (func.blocks.items, 0..) |*block, b| {
        const pairs = trailingCopy(block) orelse continue;
        for (pairs) |p| {
            const def = defs[p.src];
            if (def.count != 1 or def.block != b or def.constant or def.type != p.ty) continue;
            if (p.ty == .v128 or taken[p.src]) continue;
            taken[p.src] = true;
            try list.append(a, .{ .value = p.src, .variable = p.dst, .block = @intCast(b) });
        }
    }
    return list.items;
}

/// The parallel copy immediately before the block's branch.
fn trailingCopy(block: *const ir.BasicBlock) ?[]const ir.Inst.ParallelCopy {
    const insts = block.instructions.items;
    if (insts.len < 2 or insts[insts.len - 2].op != .parallel_copy) return null;
    return switch (insts[insts.len - 1].op) {
        .br, .br_if, .br_table => insts[insts.len - 2].op.parallel_copy,
        else => null,
    };
}

/// The branch runs after the copy, so it can always read the variable.
fn renameInTerminators(func: *ir.IrFunction, candidates: []const Candidate) bool {
    var changed = false;
    for (candidates) |c| {
        const insts = func.blocks.items[c.block].instructions.items;
        const term = &insts[insts.len - 1];
        const operand: ?ir.VReg = switch (term.op) {
            .br_if => |t| t.cond,
            .br_table => |t| t.index,
            else => null,
        };
        if (operand != c.value) continue;
        passes.replaceInInst(term, c.value, c.variable);
        changed = true;
    }
    return changed;
}

/// Blocks other than its own that read each candidate value.
fn collectReaders(
    func: *const ir.IrFunction,
    candidates: []const Candidate,
    candidate_of: []const u32,
    a: std.mem.Allocator,
) ![]const Pair {
    const Ctx = struct {
        candidates: []const Candidate,
        candidate_of: []const u32,
        block: ir.BlockId,
        list: std.ArrayList(Pair) = .empty,
        a: std.mem.Allocator,
        failed: bool = false,

        fn visit(ctx: *@This(), v: ir.VReg) void {
            const i = ctx.candidate_of[v];
            if (i == none or ctx.candidates[i].block == ctx.block) return;
            ctx.list.append(ctx.a, .{ .vreg = v, .block = ctx.block }) catch {
                ctx.failed = true;
            };
        }
    };
    var ctx: Ctx = .{ .candidates = candidates, .candidate_of = candidate_of, .block = 0, .a = a };
    for (func.blocks.items, 0..) |block, b| {
        ctx.block = @intCast(b);
        for (block.instructions.items) |inst| verifier.forEachOperand(inst, &ctx, Ctx.visit);
    }
    if (ctx.failed) return error.OutOfMemory;
    std.mem.sort(Pair, ctx.list.items, {}, Pair.before);
    return ctx.list.items;
}

fn collectVariableDefs(func: *const ir.IrFunction, a: std.mem.Allocator) ![]const Pair {
    var list: std.ArrayList(Pair) = .empty;
    for (func.blocks.items, 0..) |block, b| {
        for (block.instructions.items) |inst| {
            if (inst.dest) |d| try list.append(a, .{ .vreg = d, .block = @intCast(b) });
            if (inst.op == .parallel_copy) {
                for (inst.op.parallel_copy) |p| try list.append(a, .{ .vreg = p.dst, .block = @intCast(b) });
            }
        }
    }
    std.mem.sort(Pair, list.items, {}, Pair.before);
    return list.items;
}

const FirstMatch = struct {
    candidates: []const Candidate,
    candidate_of: []const u32,
    block: ir.BlockId,
    match: ?Candidate = null,

    fn visit(self: *FirstMatch, v: ir.VReg) void {
        const i = if (v < self.candidate_of.len) self.candidate_of[v] else none;
        if (i != none and self.candidates[i].block != self.block) self.match = self.candidates[i];
    }
};

/// Walks back from the readers of one value at a time.
const Region = struct {
    a: std.mem.Allocator,
    predecessors: BlockLists,
    /// By block: the candidate value whose region last reached it.
    reached: []u32,
    stack: std.ArrayList(ir.BlockId) = .empty,

    fn init(func: *const ir.IrFunction, a: std.mem.Allocator) !Region {
        const reached = try a.alloc(u32, func.blocks.items.len);
        @memset(reached, none);
        return .{ .a = a, .predecessors = try analysis.buildPredecessors(func, a), .reached = reached };
    }

    /// Whether `c.variable` still equals `c.value` at every reader. The value
    /// is live in exactly the blocks found walking back from its readers to
    /// its definition, and every path from the copy to a reader stays inside
    /// them, so it is enough that none of them redefines the variable.
    fn variableSurvives(self: *Region, c: Candidate, readers: []const Pair, definers: []const Pair) !bool {
        self.stack.clearRetainingCapacity();
        for (readers) |r| try self.reach(r.block, c.value);
        while (self.stack.pop()) |b| {
            // Live into its own block, or into the entry: read before it is
            // defined, so not the shape this pass understands.
            if (b == c.block or b == 0) return false;
            for (definers) |d| if (d.block == b) return false;
            for (self.predecessors.get(b) orelse &.{}) |p| {
                if (p != c.block) try self.reach(p, c.value);
            }
        }
        return true;
    }

    fn reach(self: *Region, b: ir.BlockId, value: ir.VReg) !void {
        if (self.reached[b] == value) return;
        self.reached[b] = value;
        try self.stack.append(self.a, b);
    }
};

const testing = std.testing;

/// entry -> loop -> exit, with `next = i + n` copied into `i` at the latch.
const TestLoop = struct {
    func: ir.IrFunction,
    i: ir.VReg,
    next: ir.VReg,

    fn init(redefine_in_exit: bool) !TestLoop {
        var func = ir.IrFunction.init(testing.allocator, 1, 1, 1);
        errdefer func.deinit();
        const entry = try func.newBlock();
        const loop = try func.newBlock();
        const exit = try func.newBlock();
        const n = func.newVReg();
        const i = func.newVReg();
        const next = func.newVReg();
        const sum = func.newVReg();
        try func.getBlock(entry).append(.{ .op = .{ .local_get = 0 }, .dest = n, .type = .i32 });
        try copy(&func, entry, i, n);
        try func.getBlock(entry).append(.{ .op = .{ .br = loop }, .type = .void });
        try func.getBlock(loop).append(.{ .op = .{ .add = .{ .lhs = i, .rhs = n } }, .dest = next, .type = .i32 });
        try copy(&func, loop, i, next);
        try func.getBlock(loop).append(.{ .op = .{ .br_if = .{ .cond = next, .then_block = loop, .else_block = exit } }, .type = .void });
        if (redefine_in_exit) try copy(&func, exit, i, n);
        try func.getBlock(exit).append(.{ .op = .{ .xor = .{ .lhs = next, .rhs = i } }, .dest = sum, .type = .i32 });
        try func.getBlock(exit).append(.{ .op = .{ .ret = sum }, .type = .i32 });
        return .{ .func = func, .i = i, .next = next };
    }

    fn copy(func: *ir.IrFunction, b: ir.BlockId, dst: ir.VReg, src: ir.VReg) !void {
        const pairs = try testing.allocator.dupe(ir.Inst.ParallelCopy, &.{.{ .dst = dst, .src = src, .ty = .i32 }});
        try func.getBlock(b).append(.{ .op = .{ .parallel_copy = pairs }, .type = .void });
    }

    fn exitRead(self: *const TestLoop, at: usize) ir.VReg {
        return self.func.blocks.items[2].instructions.items[at].op.xor.lhs;
    }
};

test "a loop's final value is read from its loop variable" {
    var t = try TestLoop.init(false);
    defer t.func.deinit();
    try testing.expect(try readLoopVariablesAtExits(&t.func, testing.allocator));
    try testing.expectEqual(t.i, t.exitRead(0));
    // The latch itself still computes and copies the value; its branch, which
    // runs after the copy, reads the variable.
    const latch = t.func.blocks.items[1].instructions.items;
    try testing.expectEqual(t.next, latch[0].dest.?);
    try testing.expectEqual(t.next, latch[1].op.parallel_copy[0].src);
    try testing.expectEqual(t.i, latch[2].op.br_if.cond);
    try testing.expect(!try readLoopVariablesAtExits(&t.func, testing.allocator));
}

test "a value is kept when its loop variable is redefined before the read" {
    var t = try TestLoop.init(true);
    defer t.func.deinit();
    _ = try readLoopVariablesAtExits(&t.func, testing.allocator);
    try testing.expectEqual(t.next, t.exitRead(1));
}
