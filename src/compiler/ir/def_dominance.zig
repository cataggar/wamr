//! Cheap SSA sanity check for release builds: every use of a vreg must be
//! dominated by its definition.
//!
//! The IR verifier checks this too, but it is off in release builds and also
//! rejects metadata, such as predecessor lists, that sound optimized functions
//! leave stale. A tier that has correct code to fall back on can afford this one
//! linear scan before trusting optimized IR, turning an optimizer bug that reads
//! an undefined register or stack slot into a declined compile.

const std = @import("std");
const ir = @import("ir.zig");
const analysis = @import("analysis.zig");
const range_split = @import("range_split.zig");

const Def = struct { block: ir.BlockId, index: u32 };

const Checker = struct {
    defs: []const ?Def,
    dom: *const analysis.DomTree,
    block: ir.BlockId = 0,
    index: u32 = 0,

    fn visit(self: *Checker, vreg: ir.VReg) anyerror!void {
        const def = (if (vreg < self.defs.len) self.defs[vreg] else null) orelse return;
        const dominated = if (def.block == self.block) def.index < self.index else self.dom.dominates(def.block, self.block);
        if (!dominated) return error.UseNotDominated;
    }
};

/// Check `func` before its phis are lowered to multiply-defined copies.
/// Unreachable blocks are ignored, as are phi operands and vregs without a
/// definition, which only name parameters and dead values.
pub fn usesAreDominated(func: *const ir.IrFunction, allocator: std.mem.Allocator) !bool {
    var dom = try analysis.computeDominators(func, allocator);
    defer dom.deinit();
    const defs = try allocator.alloc(?Def, func.next_vreg);
    defer allocator.free(defs);
    @memset(defs, null);
    for (func.blocks.items, 0..) |block, bid| {
        for (block.instructions.items, 0..) |inst, i| {
            if (inst.dest) |d| defs[d] = .{ .block = @intCast(bid), .index = @intCast(i) };
        }
    }

    var checker: Checker = .{ .defs = defs, .dom = &dom };
    for (func.blocks.items, 0..) |block, bid| {
        if (bid != 0 and dom.idom[bid] == null) continue;
        checker.block = @intCast(bid);
        for (block.instructions.items, 0..) |inst, i| {
            if (inst.op == .phi) continue;
            checker.index = @intCast(i);
            range_split.forEachUseInst(inst, &checker, Checker.visit) catch |err| switch (err) {
                error.UseNotDominated => return false,
                else => return err,
            };
        }
    }
    return true;
}

test "usesAreDominated accepts SSA and rejects uses above or beside the definition" {
    const allocator = std.testing.allocator;
    // entry -> (then | else) -> join
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    for (0..4) |_| _ = try func.newBlock();
    const a = func.newVReg();
    const b = func.newVReg();
    const c = func.newVReg();
    try func.getBlock(0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = a });
    try func.getBlock(0).append(.{ .op = .{ .br_if = .{ .cond = a, .then_block = 1, .else_block = 2 } } });
    try func.getBlock(1).append(.{ .op = .{ .eqz = a }, .dest = b });
    try func.getBlock(1).append(.{ .op = .{ .br = 3 } });
    try func.getBlock(2).append(.{ .op = .{ .br = 3 } });
    try func.getBlock(3).append(.{ .op = .{ .eqz = a }, .dest = c });
    try func.getBlock(3).append(.{ .op = .{ .ret = c } });
    try std.testing.expect(try usesAreDominated(&func, allocator));

    // `b` is only defined on one path into the join.
    func.getBlock(3).instructions.items[0].op = .{ .eqz = b };
    try std.testing.expect(!try usesAreDominated(&func, allocator));

    // Defined in the same block, but later.
    func.getBlock(3).instructions.items[0].op = .{ .eqz = a };
    std.mem.swap(ir.Inst, &func.getBlock(1).instructions.items[0], &func.getBlock(1).instructions.items[1]);
    func.getBlock(1).instructions.items[0] = .{ .op = .{ .local_set = .{ .idx = 0, .val = b } } };
    try std.testing.expect(!try usesAreDominated(&func, allocator));
}
