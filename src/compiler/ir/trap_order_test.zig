//! Trap-ordering and bounds-check bookkeeping cases that need hand-built IR.
//! `src/tests/trap_order_test.zig` runs whole wasm programs.

const std = @import("std");
const ir = @import("ir.zig");
const analysis = @import("analysis.zig");
const passes = @import("passes.zig");
const verifier = @import("verifier.zig");
const deadStoreElimination = @import("dead_store_elimination.zig").deadStoreElimination;

/// A function whose entry block starts by reading its parameters into `p` and `q`.
const Fixture = struct {
    func: ir.IrFunction,

    const p: ir.VReg = 0;
    const q: ir.VReg = 1;

    fn init(allocator: std.mem.Allocator, blocks: usize) !Fixture {
        var self = Fixture{ .func = ir.IrFunction.init(allocator, 2, 0, 2) };
        errdefer self.func.deinit();
        for (0..blocks) |_| _ = try self.func.newBlock();
        for (0..2) |idx| {
            try self.func.getBlock(0).append(.{ .op = .{ .local_get = @intCast(idx) }, .dest = self.func.newVReg(), .type = .i32 });
        }
        return self;
    }

    fn add(self: *Fixture, bid: ir.BlockId, op: ir.Inst.Op) !void {
        try self.func.getBlock(bid).append(.{ .op = op });
    }

    fn def(self: *Fixture, bid: ir.BlockId, op: ir.Inst.Op) !ir.VReg {
        const dest = self.func.newVReg();
        try self.func.getBlock(bid).append(.{ .op = op, .dest = dest, .type = .i32 });
        return dest;
    }

    fn load(self: *Fixture, bid: ir.BlockId, offset: u32) !void {
        _ = try self.def(bid, .{ .load = .{ .base = p, .offset = offset, .size = 4 } });
    }

    fn insts(self: *Fixture, bid: ir.BlockId) []ir.Inst {
        return self.func.getBlock(bid).instructions.items;
    }
};

test "elideRedundantBoundsChecks: restores a check whose justification is gone" {
    const allocator = std.testing.allocator;
    var f = try Fixture.init(allocator, 1);
    defer f.func.deinit();
    try f.load(0, 0);
    try f.add(0, .{ .call = .{ .func_idx = 0 } });
    try f.load(0, 4);
    try f.add(0, .{ .ret = null });
    // As if an earlier, wider check had been deleted.
    for (f.insts(0)[2..5]) |*inst| if (inst.op == .load) {
        inst.op.load.bounds_known = true;
    };

    try std.testing.expect(try passes.elideRedundantBoundsChecks(&f.func, allocator));
    try std.testing.expect(!f.insts(0)[2].op.load.bounds_known);
    try std.testing.expect(!f.insts(0)[4].op.load.bounds_known);
    try std.testing.expectEqual(@as(u64, 0), f.insts(0)[2].op.load.checked_end);
    try std.testing.expect(!try passes.elideRedundantBoundsChecks(&f.func, allocator));
}

test "hoistLoopBoundsChecks: guard inherits an access's widened check" {
    const allocator = std.testing.allocator;
    var f = try Fixture.init(allocator, 3);
    defer f.func.deinit();
    try f.add(0, .{ .br = 1 });
    try f.load(1, 0);
    try f.load(1, 12);
    try f.add(1, .{ .br_if = .{ .cond = Fixture.q, .then_block = 1, .else_block = 2 } });
    try f.add(2, .{ .ret = null });

    // The first load now carries the check for both.
    try std.testing.expect(try passes.elideRedundantBoundsChecks(&f.func, allocator));
    try std.testing.expect(try passes.hoistLoopBoundsChecks(&f.func, allocator));
    const guard = f.insts(0)[2].op.load;
    try std.testing.expectEqual(@as(u64, 16), guard.checked_end);
    try std.testing.expect(!guard.bounds_known);
    try std.testing.expect(!try passes.elideRedundantBoundsChecks(&f.func, allocator));
}

test "hoistLoopBoundsChecks: access behind an inner loop is not hoisted" {
    // The inner loop may never finish, so the access behind it may never trap.
    const allocator = std.testing.allocator;
    var f = try Fixture.init(allocator, 5);
    defer f.func.deinit();
    try f.add(0, .{ .br = 1 });
    try f.add(1, .{ .br = 2 });
    try f.add(2, .{ .br_if = .{ .cond = Fixture.q, .then_block = 2, .else_block = 3 } });
    try f.load(3, 0);
    try f.add(3, .{ .br_if = .{ .cond = Fixture.q, .then_block = 1, .else_block = 4 } });
    try f.add(4, .{ .ret = null });
    try std.testing.expect(!try passes.hoistLoopBoundsChecks(&f.func, allocator));
    try std.testing.expect(!try passes.hoistLoopInvariantCode(&f.func, allocator));
}

test "hoistLoopInvariantCode: a plain load stays behind an atomic load" {
    // The loop polls a flag, then reads data that another thread published.
    const allocator = std.testing.allocator;
    var f = try Fixture.init(allocator, 3);
    defer f.func.deinit();
    try f.add(0, .{ .br = 1 });
    const flag = try f.def(1, .{ .atomic_load = .{ .base = Fixture.q, .offset = 0, .size = 4 } });
    try f.load(1, 0);
    try f.add(1, .{ .br_if = .{ .cond = flag, .then_block = 2, .else_block = 1 } });
    try f.add(2, .{ .ret = null });
    try std.testing.expect(!try passes.hoistLoopInvariantCode(&f.func, allocator));
}

test "hoistLoopInvariantCode: nothing leaves an unreachable loop block" {
    // Tail duplication leaves blocks like the last one behind. Its operand is
    // defined after the loop, so hoisting its `add` would use an unset vreg.
    const allocator = std.testing.allocator;
    var f = try Fixture.init(allocator, 5);
    defer f.func.deinit();
    try f.add(0, .{ .br = 1 });
    try f.add(1, .{ .br = 2 });
    try f.add(2, .{ .br_if = .{ .cond = Fixture.q, .then_block = 1, .else_block = 3 } });
    const after = try f.def(3, .{ .iconst_32 = 1 });
    try f.add(3, .{ .ret = null });
    _ = try f.def(4, .{ .add = .{ .lhs = after, .rhs = after } });
    try f.add(4, .{ .br = 2 });
    try std.testing.expect(!try passes.hoistLoopInvariantCode(&f.func, allocator));
}

test "hoistLoopInvariantCode: an inner loop's new preheader is part of the outer loop" {
    // The constant moves from the inner loop (block 4) to a preheader created
    // inside the outer loop. It is still not available before the outer loop,
    // so the `add` in block 5 has to stay.
    const allocator = std.testing.allocator;
    var f = try Fixture.init(allocator, 7);
    defer f.func.deinit();
    try f.add(0, .{ .br = 1 });
    try f.add(1, .{ .br_if = .{ .cond = Fixture.q, .then_block = 2, .else_block = 3 } });
    try f.add(2, .{ .br = 4 });
    try f.add(3, .{ .br = 4 });
    const eight = try f.def(4, .{ .iconst_32 = 8 });
    try f.add(4, .{ .br_if = .{ .cond = Fixture.q, .then_block = 4, .else_block = 5 } });
    const address = try f.def(5, .{ .add = .{ .lhs = Fixture.p, .rhs = eight } });
    try f.add(5, .{ .store = .{ .base = address, .offset = 0, .size = 4, .val = Fixture.q } });
    try f.add(5, .{ .br_if = .{ .cond = Fixture.q, .then_block = 1, .else_block = 6 } });
    try f.add(6, .{ .ret = null });

    try std.testing.expect(try passes.hoistLoopInvariantCode(&f.func, allocator));
    try analysis.refreshBlockPredecessors(&f.func, allocator);
    try verifier.verifyFunction(&f.func, 0, .after_each_pass, allocator);
}

test "load forwarding keeps a load whose check covers later accesses" {
    const allocator = std.testing.allocator;
    var f = try Fixture.init(allocator, 1);
    defer f.func.deinit();
    try f.load(0, 0);
    try f.load(0, 0);
    try f.add(0, .{ .ret = null });
    f.insts(0)[3].op.load.checked_end = 64;
    const forward = @import("forward_redundant_loads.zig").forwardRedundantLoads;
    const forwardDominator = @import("forward_redundant_loads_dominator.zig").forwardRedundantLoadsDominator;
    try std.testing.expect(!try forward(&f.func, allocator));
    try std.testing.expect(!try forwardDominator(&f.func, allocator));
    f.insts(0)[3].op.load.checked_end = 0;
    try std.testing.expect(try forward(&f.func, allocator));
}

test "deadStoreElimination: the surviving store takes over the bounds check" {
    const allocator = std.testing.allocator;
    var f = try Fixture.init(allocator, 1);
    defer f.func.deinit();
    for (0..2) |_| try f.add(0, .{ .store = .{ .base = Fixture.p, .offset = 4, .size = 4, .val = Fixture.q } });
    try f.add(0, .{ .ret = null });
    f.insts(0)[3].op.store.bounds_known = true;
    try std.testing.expect(try deadStoreElimination(&f.func, allocator));
    try std.testing.expectEqual(@as(usize, 4), f.insts(0).len);
    try std.testing.expect(!f.insts(0)[2].op.store.bounds_known);
}

test "unrollSmallFixedLoops: a step computed before the loop is not an induction" {
    // Every iteration stores the same `next`, so the loop never reaches the
    // limit and must not be given a trip count.
    const allocator = std.testing.allocator;
    var f = try Fixture.init(allocator, 3);
    defer f.func.deinit();
    const zero = try f.def(0, .{ .iconst_32 = 0 });
    const one = try f.def(0, .{ .iconst_32 = 1 });
    const limit = try f.def(0, .{ .iconst_32 = 4 });
    try f.add(0, .{ .local_set = .{ .idx = 0, .val = zero } });
    const before = try f.def(0, .{ .local_get = 0 });
    const next = try f.def(0, .{ .add = .{ .lhs = before, .rhs = one } });
    try f.add(0, .{ .br = 1 });
    try f.add(1, .{ .local_set = .{ .idx = 0, .val = next } });
    const cond = try f.def(1, .{ .lt_s = .{ .lhs = next, .rhs = limit } });
    try f.add(1, .{ .br_if = .{ .cond = cond, .then_block = 1, .else_block = 2 } });
    try f.add(2, .{ .ret = null });
    try std.testing.expect(!try passes.unrollSmallFixedLoops(&f.func, allocator));
}
