//! Places the phi copies of a block that ends in `br_table`.
//!
//! The copies for one target of a switch are of no use to the others. Compiled
//! Go is a loop around a `br_table` with a target for every place where a
//! function can resume, and nearly every local is a phi in each of them: made
//! in front of the switch, the copies for all targets run on every dispatch,
//! ten thousand of them in large functions. Here each target gets a block of
//! its own on the edge instead.

const std = @import("std");
const ir = @import("ir.zig");

/// Up to this many copies cost less than the jumps that edge blocks add.
const few_copies = 16;

/// Moves the `local_set`s that carry phi values, for each block that ends in a
/// large `br_table`, to blocks on the edges they are for. `joins[k]` is the
/// block whose phi local `first_local + k` carries, or null to leave it alone.
pub fn splitEdges(func: *ir.IrFunction, first_local: u32, joins: []const ?ir.BlockId, allocator: std.mem.Allocator) !bool {
    var changed = false;
    for (0..func.blocks.items.len) |from| {
        if (try splitSwitch(func, @intCast(from), first_local, joins, allocator)) changed = true;
    }
    return changed;
}

fn splitSwitch(func: *ir.IrFunction, from: ir.BlockId, first_local: u32, joins: []const ?ir.BlockId, allocator: std.mem.Allocator) !bool {
    const last = func.getBlock(from).instructions.getLastOrNull() orelse return false;
    if (last.op != .br_table) return false;
    const table = last.op.br_table;

    const Edge = struct { block: ir.BlockId = 0, taken: bool = false };
    var edges: std.AutoArrayHashMapUnmanaged(ir.BlockId, Edge) = .empty;
    defer edges.deinit(allocator);
    var copies: usize = 0;
    for (func.getBlock(from).instructions.items) |inst| {
        const target = phiBlock(inst, first_local, joins) orelse continue;
        copies += 1;
        _ = try edges.getOrPutValue(allocator, target, .{});
    }
    if (copies <= few_copies) return false;
    // A block that the table does not lead to, an exception handler for
    // instance, has no edge to put copies on.
    for (table.targets) |t| if (edges.getPtr(t)) |e| {
        e.taken = true;
    };
    if (edges.getPtr(table.default)) |e| e.taken = true;
    for (edges.values()) |e| if (!e.taken) return false;

    for (edges.values()) |*e| e.block = try func.newBlock();
    const insts = &func.getBlock(from).instructions;
    var kept: usize = 0;
    for (insts.items) |inst| {
        if (phiBlock(inst, first_local, joins)) |target| {
            try func.getBlock(edges.get(target).?.block).append(inst);
            continue;
        }
        insts.items[kept] = inst;
        kept += 1;
    }
    insts.shrinkRetainingCapacity(kept);
    for (edges.keys(), edges.values()) |target, e| try func.getBlock(e.block).append(.{ .op = .{ .br = target } });

    // Copies of this block may share the list.
    try func.owned_br_table_targets.ensureUnusedCapacity(func.allocator, 1);
    const through = try func.allocator.dupe(ir.BlockId, table.targets);
    func.owned_br_table_targets.appendAssumeCapacity(through);
    for (through) |*t| if (edges.get(t.*)) |e| {
        t.* = e.block;
    };
    insts.items[kept - 1].op.br_table = .{
        .index = table.index,
        .targets = through,
        .default = if (edges.get(table.default)) |e| e.block else table.default,
    };
    return true;
}

/// The block whose phi `inst` sets.
fn phiBlock(inst: ir.Inst, first_local: u32, joins: []const ?ir.BlockId) ?ir.BlockId {
    if (inst.op != .local_set) return null;
    const local = inst.op.local_set.idx;
    return if (local >= first_local and local - first_local < joins.len) joins[local - first_local] else null;
}

const testing = std.testing;
const passes = @import("passes.zig");

/// `loop: v_i += n; switch (n) { case 0, 1: v_i *= n; case 2: v_i ^= n; goto loop; case 3: goto loop; default: return n }`
/// with `count` variables, lowered for `target`. The second case is block 3.
fn testSwitch(count: u32, target: passes.TargetArch) !ir.IrFunction {
    var func = ir.IrFunction.init(testing.allocator, 1, 1, 1 + count);
    errdefer func.deinit();
    for (0..5) |_| _ = try func.newBlock();
    const n = func.newVReg();
    try func.getBlock(0).append(.{ .op = .{ .local_get = 0 }, .dest = n, .type = .i32 });
    try func.getBlock(0).append(.{ .op = .{ .br = 1 } });
    inline for (.{ "add", "mul", "xor" }, 1..) |op, block| {
        for (1..1 + count) |local| {
            const old = func.newVReg();
            const new = func.newVReg();
            try func.getBlock(block).append(.{ .op = .{ .local_get = @intCast(local) }, .dest = old, .type = .i32 });
            try func.getBlock(block).append(.{ .op = @unionInit(ir.Inst.Op, op, .{ .lhs = old, .rhs = n }), .dest = new, .type = .i32 });
            try func.getBlock(block).append(.{ .op = .{ .local_set = .{ .idx = @intCast(local), .val = new } } });
        }
    }
    const table = try testing.allocator.dupe(ir.BlockId, &.{ 2, 2, 3, 1 });
    try func.owned_br_table_targets.append(testing.allocator, table);
    try func.getBlock(1).append(.{ .op = .{ .br_table = .{ .index = n, .targets = table, .default = 4 } } });
    try func.getBlock(2).append(.{ .op = .{ .br = 3 } });
    try func.getBlock(3).append(.{ .op = .{ .br = 1 } });
    try func.getBlock(4).append(.{ .op = .{ .ret = n } });

    _ = try passes.promoteLocalsToSSA(&func, testing.allocator);
    _ = try passes.lowerPhisToLocals(&func, testing.allocator);
    try passes.applyFunctionPostOptCodegenLowering(&func, target, testing.allocator);
    return func;
}

test "a switch only makes the copies for the target it takes" {
    for ([_]passes.TargetArch{ .x86_64, .aarch64 }) |target| {
        var func = try testSwitch(9, target);
        defer func.deinit();
        const insts = func.getBlock(1).instructions.items;
        for (insts) |inst| try testing.expect(inst.op != .parallel_copy and inst.op != .local_set);
        const table = insts[insts.len - 1].op.br_table;
        // Nothing is a phi in the first case and in the default one.
        try testing.expectEqualSlices(ir.BlockId, &.{ 2, 2 }, table.targets[0..2]);
        try testing.expectEqual(4, table.default);
        // Everything is in the other two, one of which is the switch itself.
        for (table.targets[2..], [_]ir.BlockId{ 3, 1 }) |edge, behind| {
            try testing.expect(edge > 4);
            const copies = func.getBlock(edge).instructions.items;
            try testing.expectEqual(2, copies.len);
            try testing.expectEqual(9, copies[0].op.parallel_copy.len);
            try testing.expectEqual(behind, copies[1].op.br);
        }
    }
}

test "a switch with few copies makes them itself" {
    var func = try testSwitch(8, .x86_64);
    defer func.deinit();
    const insts = func.getBlock(1).instructions.items;
    try testing.expectEqualSlices(ir.BlockId, &.{ 2, 2, 3, 1 }, insts[insts.len - 1].op.br_table.targets);
    try testing.expectEqual(few_copies, insts[insts.len - 2].op.parallel_copy.len);
}

test "labels of the same target share an edge block, and other copies stay" {
    var func = ir.IrFunction.init(testing.allocator, 0, 0, few_copies + 2);
    defer func.deinit();
    for (0..4) |_| _ = try func.newBlock();
    for (0..few_copies + 2) |i| try func.getBlock(0).append(.{ .op = .{ .local_set = .{ .idx = @intCast(i), .val = 7 } } });
    var table = [_]ir.BlockId{ 1, 0, 1 };
    try func.getBlock(0).append(.{ .op = .{ .br_table = .{ .index = 0, .targets = &table, .default = 2 } } });

    // The first local carries no phi, and the third one a phi that the switch
    // does not lead to.
    var joins: [few_copies + 1]?ir.BlockId = @splat(1);
    joins[1] = 3;
    try testing.expect(!try splitEdges(&func, 1, &joins, testing.allocator));
    try testing.expectEqual(4, func.blocks.items.len);

    joins[1] = 2;
    try testing.expect(try splitEdges(&func, 1, &joins, testing.allocator));
    try testing.expectEqual(6, func.blocks.items.len);
    const insts = func.getBlock(0).instructions.items;
    try testing.expectEqual(2, insts.len);
    try testing.expectEqual(0, insts[0].op.local_set.idx);
    try testing.expectEqualSlices(ir.BlockId, &.{ 4, 0, 4 }, insts[1].op.br_table.targets);
    try testing.expectEqual(5, insts[1].op.br_table.default);
    try testing.expectEqualSlices(ir.BlockId, &.{ 1, 0, 1 }, &table);
    for ([_]ir.BlockId{ 4, 5 }, [_]usize{ few_copies, 1 }, [_]u32{ 1, 2 }) |edge, copies, first| {
        const moved = func.getBlock(edge).instructions.items;
        try testing.expectEqual(copies + 1, moved.len);
        try testing.expectEqual(first, moved[0].op.local_set.idx);
        try testing.expectEqual(@as(ir.BlockId, if (edge == 4) 1 else 2), moved[copies].op.br);
    }
}

test "a value read behind the loop does not depend on copies made on the way back" {
    // `loop: p = x; x += n; switch (n) { case 0: goto loop; default: return p }`
    // with more variables. The phi of `p` holds the old `x` only once the
    // copies for the loop have run.
    const count = few_copies + 1;
    var func = ir.IrFunction.init(testing.allocator, 1, 1, 1 + count);
    defer func.deinit();
    for (0..3) |_| _ = try func.newBlock();
    const n = func.newVReg();
    try func.getBlock(0).append(.{ .op = .{ .local_get = 0 }, .dest = n, .type = .i32 });
    try func.getBlock(0).append(.{ .op = .{ .br = 1 } });
    const p = func.newVReg();
    const x = func.newVReg();
    try func.getBlock(1).append(.{ .op = .{ .local_get = 1 }, .dest = p, .type = .i32 });
    try func.getBlock(1).append(.{ .op = .{ .store = .{ .base = n, .offset = 0, .size = 4, .val = p } } });
    try func.getBlock(1).append(.{ .op = .{ .local_get = 2 }, .dest = x, .type = .i32 });
    try func.getBlock(1).append(.{ .op = .{ .local_set = .{ .idx = 1, .val = x } } });
    for (2..1 + count) |local| {
        const old = func.newVReg();
        const new = func.newVReg();
        try func.getBlock(1).append(.{ .op = .{ .local_get = @intCast(local) }, .dest = old, .type = .i32 });
        try func.getBlock(1).append(.{ .op = .{ .add = .{ .lhs = old, .rhs = n } }, .dest = new, .type = .i32 });
        try func.getBlock(1).append(.{ .op = .{ .local_set = .{ .idx = @intCast(local), .val = new } } });
    }
    const table = try testing.allocator.dupe(ir.BlockId, &.{1});
    try func.owned_br_table_targets.append(testing.allocator, table);
    try func.getBlock(1).append(.{ .op = .{ .br_table = .{ .index = n, .targets = table, .default = 2 } } });
    const result = func.newVReg();
    try func.getBlock(2).append(.{ .op = .{ .local_get = 1 }, .dest = result, .type = .i32 });
    try func.getBlock(2).append(.{ .op = .{ .ret = result } });

    _ = try passes.promoteLocalsToSSA(&func, testing.allocator);
    const returned = func.getBlock(2).instructions.items;
    const old_x = returned[returned.len - 1].op.ret.?;
    _ = try passes.lowerPhisToLocals(&func, testing.allocator);
    try passes.applyFunctionPostOptCodegenLowering(&func, .x86_64, testing.allocator);
    const after = func.getBlock(2).instructions.items;
    try testing.expectEqual(old_x, after[after.len - 1].op.ret.?);
}
