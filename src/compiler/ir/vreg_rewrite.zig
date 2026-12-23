//! Batched whole-function operand rewrites.
//!
//! Passes that forward many values used to call `passes.replaceVReg` once per
//! forwarded value, rescanning the function each time. `DeferredRewrites`
//! records the calls instead and applies them in a single scan, producing
//! exactly the operands the eager calls would have left behind.

const std = @import("std");
const ir = @import("ir.zig");
const passes = @import("passes.zig");
const VRegMap = @import("vreg_map.zig").VRegMap;

pub const DeferredRewrites = struct {
    links: VRegMap(ir.VReg),

    pub fn init(func: *const ir.IrFunction, allocator: std.mem.Allocator) DeferredRewrites {
        return .{ .links = .initHint(allocator, func.next_vreg) };
    }

    pub fn deinit(self: *DeferredRewrites) void {
        self.links.deinit();
    }

    /// Stands in for `passes.replaceVReg(func, old, new)`. Until `flush`, the
    /// pass must read operands of `func` through `resolve`, and operands it
    /// stores into `func` must be resolved ones.
    pub fn record(self: *DeferredRewrites, func: *ir.IrFunction, old: ir.VReg, new: ir.VReg) !void {
        if (old == new) return;
        // Following a link must lead to rewrites recorded after it, because an
        // eager rewrite never revisits earlier ones. Naming a vreg that has
        // already been rewritten would break that.
        if (self.links.contains(old) or self.links.contains(new)) self.flush(func);
        try self.links.put(old, new);
    }

    /// The value an operand still spelled `vreg` in `func` has after every
    /// recorded rewrite.
    pub fn resolve(self: *const DeferredRewrites, vreg: ir.VReg) ir.VReg {
        var current = vreg;
        while (self.links.get(current)) |new| current = new;
        return current;
    }

    pub fn resolvePair(self: *const DeferredRewrites, operands: ir.Inst.BinOp) ir.Inst.BinOp {
        return .{ .lhs = self.resolve(operands.lhs), .rhs = self.resolve(operands.rhs) };
    }

    /// Apply every recorded rewrite to `func` and forget them.
    pub fn flush(self: *DeferredRewrites, func: *ir.IrFunction) void {
        if (self.links.count() == 0) return;
        for (func.blocks.items) |*block| {
            for (block.instructions.items) |*inst| self.rewriteInst(inst);
        }
        self.links.clearRetainingCapacity();
    }

    fn rewriteInst(self: *const DeferredRewrites, inst: *ir.Inst) void {
        const used = passes.getUsedVRegs(inst.*);
        const old = used.slice();
        var new: [4]ir.VReg = undefined;
        var any = false;
        for (old, 0..) |vreg, i| {
            new[i] = self.resolve(vreg);
            any = any or new[i] != vreg;
        }
        // A resolved vreg has no link, so it is never one of the remaining
        // names to replace.
        if (any) for (old, new[0..old.len]) |o, n| {
            if (o != n) passes.replaceInInst(inst, o, n);
        };

        switch (inst.op) {
            .ret_multi => |vregs| self.rewriteSlice(@constCast(vregs)),
            .call => |cl| self.rewriteSlice(@constCast(cl.args)),
            .call_indirect => |*ci| {
                ci.elem_idx = self.resolve(ci.elem_idx);
                self.rewriteSlice(@constCast(ci.args));
            },
            .call_ref => |*cr| {
                cr.func_ref = self.resolve(cr.func_ref);
                self.rewriteSlice(@constCast(cr.args));
            },
            .phi => |edges| for (@constCast(edges)) |*edge| {
                edge.val = self.resolve(edge.val);
            },
            .parallel_copy => |pairs| for (@constCast(pairs)) |*pair| {
                pair.src = self.resolve(pair.src);
            },
            .throw => |*th| self.rewriteSlice(@constCast(th.args)),
            else => {},
        }
    }

    fn rewriteSlice(self: *const DeferredRewrites, vregs: []ir.VReg) void {
        for (vregs) |*vreg| vreg.* = self.resolve(vreg.*);
    }
};

pub const InstLoc = struct { bid: ir.BlockId, index: usize };

/// Remove the instructions at `locs` in one sweep per block. Locations in the
/// same block must be adjacent in `locs` and in ascending order.
pub fn removeInstructions(func: *ir.IrFunction, locs: []const InstLoc) void {
    var next: usize = 0;
    while (next < locs.len) {
        const bid = locs[next].bid;
        const list = &func.blocks.items[bid].instructions;
        var kept = locs[next].index;
        for (list.items[kept..], kept..) |inst, index| {
            if (next < locs.len and locs[next].bid == bid and locs[next].index == index) {
                next += 1;
                continue;
            }
            list.items[kept] = inst;
            kept += 1;
        }
        list.shrinkRetainingCapacity(kept);
    }
}

fn appendTestInst(func: *ir.IrFunction, op: ir.Inst.Op) !ir.VReg {
    const dest = func.newVReg();
    try func.blocks.items[0].append(.{ .op = op, .dest = dest });
    return dest;
}

test "DeferredRewrites matches eager replaceVReg, including chains and stale targets" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5eed);
    const random = prng.random();
    for (0..200) |_| {
        var eager = ir.IrFunction.init(allocator, 0, 0, 0);
        defer eager.deinit();
        _ = try eager.newBlock();
        for (0..8) |_| _ = try appendTestInst(&eager, .{ .iconst_32 = 1 });
        for (0..12) |_| {
            const a = random.uintLessThan(ir.VReg, eager.next_vreg);
            const b = random.uintLessThan(ir.VReg, eager.next_vreg);
            const c = random.uintLessThan(ir.VReg, eager.next_vreg);
            const op: ir.Inst.Op = switch (random.uintLessThan(u8, 3)) {
                0 => .{ .add = .{ .lhs = a, .rhs = b } },
                1 => .{ .select = .{ .cond = a, .if_true = b, .if_false = c } },
                else => .{ .call = .{ .func_idx = 0, .args = try allocator.dupe(ir.VReg, &.{ a, b, c, a }) } },
            };
            _ = try appendTestInst(&eager, op);
        }
        var deferred = try eager.clone(allocator);
        defer deferred.deinit();

        var rewrites = DeferredRewrites.init(&deferred, allocator);
        defer rewrites.deinit();
        for (0..10) |_| {
            const old = random.uintLessThan(ir.VReg, eager.next_vreg);
            const new = random.uintLessThan(ir.VReg, eager.next_vreg);
            passes.replaceVReg(&eager, old, new);
            try rewrites.record(&deferred, old, new);
        }
        rewrites.flush(&deferred);

        for (eager.blocks.items[0].instructions.items, deferred.blocks.items[0].instructions.items) |want, got| {
            switch (want.op) {
                .call => |cl| try std.testing.expectEqualSlices(ir.VReg, cl.args, got.op.call.args),
                else => try std.testing.expectEqual(want.op, got.op),
            }
        }
    }
}
