//! Drops locals that no instruction reads or writes any more.
//!
//! Every local has a slot in the frame. Most are gone once their values are in
//! SSA form, among them the ones that carried phis: a large function can have
//! ten thousand of those.

const std = @import("std");
const ir = @import("ir.zig");

/// Renumbers the remaining locals. Parameters stay: callers pass them all.
pub fn dropUnusedLocals(func: *ir.IrFunction, allocator: std.mem.Allocator) !void {
    if (func.local_count <= func.param_count) return;
    const unused = std.math.maxInt(u32);
    const renumbered = try allocator.alloc(u32, func.local_count);
    defer allocator.free(renumbered);
    @memset(renumbered, unused);
    for (renumbered[0..func.param_count]) |*r| r.* = 0;
    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| switch (inst.op) {
            .local_get => |idx| renumbered[idx] = 0,
            .local_set => |set| renumbered[set.idx] = 0,
            else => {},
        };
    }
    var count: u32 = 0;
    for (renumbered) |*r| {
        if (r.* == unused) continue;
        r.* = count;
        count += 1;
    }
    if (count == func.local_count) return;

    for (func.blocks.items) |block| {
        for (block.instructions.items) |*inst| switch (inst.op) {
            .local_get => |*idx| idx.* = renumbered[idx.*],
            .local_set => |*set| set.idx = renumbered[set.idx],
            else => {},
        };
    }
    if (func.local_types) |old| {
        const types = try func.allocator.alloc(ir.IrType, count);
        @memset(types, .i64);
        for (renumbered[0..@min(renumbered.len, old.len)], 0..) |r, idx| {
            if (r != unused) types[r] = old[idx];
        }
        func.allocator.free(old);
        func.local_types = types;
    }
    func.local_count = count;
    // What is left of the phi locals is ordinary ones.
    func.phi_synth_local_start = null;
    func.phi_synth_local_end = null;
}

const testing = std.testing;
const passes = @import("passes.zig");

test "unused locals go, parameters and the types of the others stay" {
    var func = ir.IrFunction.init(testing.allocator, 2, 1, 6);
    defer func.deinit();
    func.local_types = try testing.allocator.dupe(ir.IrType, &.{ .i32, .f64, .i64, .f32, .v128, .i32 });
    const b = func.getBlock(try func.newBlock());
    const v = func.newVReg();
    const w = func.newVReg();
    try b.append(.{ .op = .{ .local_get = 1 }, .dest = v, .type = .f64 });
    try b.append(.{ .op = .{ .local_set = .{ .idx = 5, .val = v } } });
    try b.append(.{ .op = .{ .local_get = 3 }, .dest = w, .type = .f32 });
    try b.append(.{ .op = .{ .ret = w } });

    try dropUnusedLocals(&func, testing.allocator);
    try testing.expectEqual(4, func.local_count);
    try testing.expectEqualSlices(ir.IrType, &.{ .i32, .f64, .f32, .i32 }, func.local_types.?);
    try testing.expectEqual(1, func.blocks.items[0].instructions.items[0].op.local_get);
    try testing.expectEqual(3, func.blocks.items[0].instructions.items[1].op.local_set.idx);
    try testing.expectEqual(2, func.blocks.items[0].instructions.items[2].op.local_get);
    try dropUnusedLocals(&func, testing.allocator);
    try testing.expectEqual(4, func.local_count);
}

test "no slot is left of locals and phis that became values" {
    for ([_]passes.TargetArch{ .x86_64, .aarch64 }) |target| {
        // `do x += n; while (x); return x;`, with a local that is never used.
        var func = ir.IrFunction.init(testing.allocator, 1, 1, 3);
        defer func.deinit();
        for (0..3) |_| _ = try func.newBlock();
        const n = func.newVReg();
        const x = func.newVReg();
        const sum = func.newVReg();
        try func.getBlock(0).append(.{ .op = .{ .local_get = 0 }, .dest = n, .type = .i32 });
        try func.getBlock(0).append(.{ .op = .{ .br = 1 } });
        try func.getBlock(1).append(.{ .op = .{ .local_get = 2 }, .dest = x, .type = .i32 });
        try func.getBlock(1).append(.{ .op = .{ .add = .{ .lhs = x, .rhs = n } }, .dest = sum, .type = .i32 });
        try func.getBlock(1).append(.{ .op = .{ .local_set = .{ .idx = 2, .val = sum } } });
        try func.getBlock(1).append(.{ .op = .{ .br_if = .{ .cond = sum, .then_block = 1, .else_block = 2 } } });
        try func.getBlock(2).append(.{ .op = .{ .ret = sum } });
        _ = try passes.promoteLocalsToSSA(&func, testing.allocator);
        _ = try passes.lowerPhisToLocals(&func, testing.allocator);
        try testing.expectEqual(4, func.local_count);
        try passes.applyFunctionPostOptCodegenLowering(&func, target, testing.allocator);
        try testing.expectEqual(1, func.local_count);
    }
}
