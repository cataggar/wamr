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
    /// `seq` orders the recorded calls: a value introduced by call N is only
    /// affected by later calls, just as an eager rewrite would behave.
    const Link = struct { new: ir.VReg, seq: u32 };

    links: VRegMap(Link),
    seq: u32 = 0,

    pub fn init(func: *const ir.IrFunction, allocator: std.mem.Allocator) DeferredRewrites {
        return .{ .links = .initHint(allocator, func.next_vreg) };
    }

    pub fn deinit(self: *DeferredRewrites) void {
        self.links.deinit();
    }

    /// Stands in for `passes.replaceVReg(func, old, new)`. Until `flush`, the
    /// pass must read operands of `func` through `resolve`.
    pub fn record(self: *DeferredRewrites, func: *ir.IrFunction, old: ir.VReg, new: ir.VReg) !void {
        if (old == new) return;
        // One link per vreg cannot express two rewrites of the same name.
        if (self.links.contains(old)) self.flush(func);
        self.seq += 1;
        try self.links.put(old, .{ .new = new, .seq = self.seq });
    }

    /// The value an operand still spelled `vreg` in `func` has after every
    /// recorded rewrite.
    pub fn resolve(self: *const DeferredRewrites, vreg: ir.VReg) ir.VReg {
        var current = vreg;
        var seq: u32 = 0;
        while (self.links.get(current)) |link| {
            if (link.seq <= seq) break;
            seq = link.seq;
            current = link.new;
        }
        return current;
    }

    /// Apply every recorded rewrite to `func` and forget them.
    pub fn flush(self: *DeferredRewrites, func: *ir.IrFunction) void {
        if (self.links.count() == 0) return;
        for (func.blocks.items) |*block| {
            for (block.instructions.items) |*inst| self.rewriteInst(inst);
        }
        self.links.clearRetainingCapacity();
        self.seq = 0;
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
        if (any) replaceOperands(inst, old, new[0..old.len]);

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

    /// Rename `old[i]` to `new[i]` simultaneously. `replaceInInst` renames one
    /// name at a time, so a target that is itself about to be renamed has to
    /// go through a placeholder.
    fn replaceOperands(inst: *ir.Inst, old: []const ir.VReg, new: []const ir.VReg) void {
        const overlap = for (old, new) |o, n| {
            if (o != n and std.mem.indexOfScalar(ir.VReg, old, n) != null) break true;
        } else false;
        if (!overlap) {
            for (old, new) |o, n| {
                if (o != n) passes.replaceInInst(inst, o, n);
            }
            return;
        }
        const placeholder = std.math.maxInt(ir.VReg);
        for (old, 0..) |o, i| passes.replaceInInst(inst, o, placeholder - @as(ir.VReg, @intCast(i)));
        for (new, 0..) |n, i| passes.replaceInInst(inst, placeholder - @as(ir.VReg, @intCast(i)), n);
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
