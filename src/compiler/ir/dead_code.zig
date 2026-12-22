//! Dead-instruction removal driven by use counts instead of repeated scans.

const std = @import("std");
const ir = @import("ir.zig");
const passes = @import("passes.zig");

const Allocator = std.mem.Allocator;

/// Remove instructions whose result is never used, transitively.
///
/// Also sweeps dest-less side-effect-free instructions: passes like
/// `promoteLocalsToSSA`, `foldWrapOfExtend`, `foldSignExtendingLoad`,
/// and the `*Mul*` strength-reducers neutralise an instruction in
/// place by setting `inst.op = .{ .iconst_32 = 0 }` (and sometimes
/// `inst.dest = null`) after rewriting users via `replaceVReg`.
/// Treating `inst.dest == null` + `!hasSideEffect` as unconditionally dead
/// matches the semantics codegen already relies on.
pub fn deadCodeElimination(func: *ir.IrFunction, allocator: Allocator) !bool {
    var cleaner: Cleaner = .{ .func = func, .allocator = allocator };
    defer cleaner.deinit();
    try cleaner.scan();
    const changed = try cleaner.removeDeadValues();
    cleaner.compact();
    return changed;
}

/// Run `deadCodeElimination` and `deadLocalSetElimination` to their
/// **mutual** local fixpoint as a single pipeline slot.
///
/// The two cleanups expose work for each other: DCE drops dead
/// value-producing insts (which can make a `local_set`'s last reader
/// disappear, so the set becomes dead), and deadLocalSetElimination
/// drops dead `local_set`s (whose operand value can then become dead
/// for DCE).
///
/// When each cleanup is its own slot in the outer per-function pass
/// fixpoint (`runPassesWithOptionsScoped`, cap 8), any tiny change here
/// keeps the outer `changed` signal set and re-runs the entire ~25-pass
/// pipeline (GVN, dominators, FRL, …) over the whole function. Folding
/// the mutual fixpoint into one slot lets the outer fixpoint settle in a
/// small, deterministic number of iterations instead of always hitting
/// the cap (issue #813). Neither cleanup mutates the CFG — they only
/// remove instructions — so this slot is not registered in
/// `passMutatesCfg` and does not invalidate the dominator/successor cache.
pub fn deadCodeAndLocalSetCleanup(func: *ir.IrFunction, allocator: Allocator) !bool {
    var cleaner: Cleaner = .{ .func = func, .allocator = allocator };
    defer cleaner.deinit();
    try cleaner.scan();
    var changed = false;
    // Safety net: the mutual fixpoint converges monotonically (each
    // round only removes instructions), so this cap is never reached in
    // practice; it bounds the worst case the way the outer fixpoint does.
    for (0..16) |_| {
        const removed_values = try cleaner.removeDeadValues();
        const removed_sets = try cleaner.removeDeadLocalSets();
        if (!removed_values and !removed_sets) break;
        changed = true;
    }
    cleaner.compact();
    return changed;
}

const Cleaner = struct {
    const Site = struct { block: u32, index: u32 };
    const Value = struct {
        uses: u32 = 0,
        def: Site = undefined,
        defs: enum { none, one, many } = .none,
    };

    func: *ir.IrFunction,
    allocator: Allocator,
    values: std.ArrayList(Value) = .empty,
    /// Number of `local_get`s of each local.
    reads: std.ArrayList(u32) = .empty,
    local_sets: std.ArrayList(Site) = .empty,
    /// Instructions found dead but not yet removed.
    pending: std.ArrayList(Site) = .empty,
    dirty_blocks: std.ArrayList(bool) = .empty,

    fn deinit(self: *Cleaner) void {
        inline for (.{ "values", "reads", "local_sets", "pending", "dirty_blocks" }) |name| {
            @field(self, name).deinit(self.allocator);
        }
    }

    fn slot(self: *Cleaner, comptime T: type, list: *std.ArrayList(T), index: usize, default: T) !*T {
        if (index >= list.items.len) try list.appendNTimes(self.allocator, default, index + 1 - list.items.len);
        return &list.items[index];
    }

    fn scan(self: *Cleaner) !void {
        try self.values.appendNTimes(self.allocator, .{}, self.func.next_vreg);
        try self.reads.appendNTimes(self.allocator, 0, self.func.local_count);
        try self.dirty_blocks.appendNTimes(self.allocator, false, self.func.blocks.items.len);
        for (self.func.blocks.items, 0..) |*block, b| {
            for (block.instructions.items, 0..) |*inst, i| {
                const site: Site = .{ .block = @intCast(b), .index = @intCast(i) };
                if (inst.dest) |dest| {
                    const value = try self.slot(Value, &self.values, dest, .{});
                    value.def = site;
                    value.defs = if (value.defs == .none) .one else .many;
                } else if (!passes.hasSideEffect(inst.*)) {
                    try self.pending.append(self.allocator, site);
                }
                switch (inst.op) {
                    .local_get => |idx| (try self.slot(u32, &self.reads, idx, 0)).* += 1,
                    .local_set => try self.local_sets.append(self.allocator, site),
                    else => {},
                }
                try forEachUse(inst, self, addUse);
            }
        }
        for (self.values.items, 0..) |value, vreg| {
            if (value.uses == 0 and value.defs != .none) try self.queueDefinition(@intCast(vreg));
        }
    }

    fn addUse(self: *Cleaner, vreg: ir.VReg) !void {
        (try self.slot(Value, &self.values, vreg, .{})).uses += 1;
    }

    fn dropUse(self: *Cleaner, vreg: ir.VReg) !void {
        const value = &self.values.items[vreg];
        value.uses -= 1;
        if (value.uses == 0) try self.queueDefinition(vreg);
    }

    fn queueDefinition(self: *Cleaner, vreg: ir.VReg) !void {
        const value = self.values.items[vreg];
        switch (value.defs) {
            .none => {},
            .one => try self.queueIfPure(value.def),
            .many => for (self.func.blocks.items, 0..) |*block, b| {
                for (block.instructions.items, 0..) |*inst, i| {
                    if (inst.dest == vreg) try self.queueIfPure(.{ .block = @intCast(b), .index = @intCast(i) });
                }
            },
        }
    }

    fn at(self: *Cleaner, site: Site) *ir.Inst {
        return &self.func.blocks.items[site.block].instructions.items[site.index];
    }

    fn queueIfPure(self: *Cleaner, site: Site) !void {
        if (!passes.hasSideEffect(self.at(site).*)) try self.pending.append(self.allocator, site);
    }

    fn removeDeadValues(self: *Cleaner) !bool {
        var changed = false;
        while (self.pending.pop()) |site| {
            try self.kill(site);
            changed = true;
        }
        return changed;
    }

    fn removeDeadLocalSets(self: *Cleaner) !bool {
        var kept: usize = 0;
        const count = self.local_sets.items.len;
        for (0..count) |i| {
            const site = self.local_sets.items[i];
            const idx = self.at(site).op.local_set.idx;
            if (idx < self.reads.items.len and self.reads.items[idx] != 0) {
                self.local_sets.items[kept] = site;
                kept += 1;
            } else {
                try self.kill(site);
            }
        }
        self.local_sets.shrinkRetainingCapacity(kept);
        return kept != count;
    }

    /// Neutralise the instruction in place; `compact` drops it later so that
    /// recorded sites stay valid meanwhile.
    fn kill(self: *Cleaner, site: Site) !void {
        const inst = self.at(site);
        const dead = inst.*;
        inst.* = .{ .op = .{ .iconst_32 = 0 } };
        self.dirty_blocks.items[site.block] = true;
        if (dead.op == .local_get) self.reads.items[dead.op.local_get] -= 1;
        try forEachUse(&dead, self, dropUse);
    }

    fn compact(self: *Cleaner) void {
        for (self.func.blocks.items, self.dirty_blocks.items) |*block, dirty| {
            if (!dirty) continue;
            var kept: usize = 0;
            for (block.instructions.items) |inst| {
                if (inst.dest == null and !passes.hasSideEffect(inst)) continue;
                block.instructions.items[kept] = inst;
                kept += 1;
            }
            block.instructions.shrinkRetainingCapacity(kept);
        }
    }
};

/// Visit the operands that keep a value alive, with multiplicity.
fn forEachUse(inst: *const ir.Inst, context: *Cleaner, comptime visit: fn (*Cleaner, ir.VReg) Allocator.Error!void) !void {
    for (passes.getUsedVRegs(inst.*).slice()) |vreg| try visit(context, vreg);
    switch (inst.op) {
        .call => |cl| for (cl.args) |vreg| try visit(context, vreg),
        .call_indirect => |ci| {
            try visit(context, ci.elem_idx);
            for (ci.args) |vreg| try visit(context, vreg);
        },
        .call_ref => |cr| {
            try visit(context, cr.func_ref);
            for (cr.args) |vreg| try visit(context, vreg);
        },
        .ret_multi => |vregs| for (vregs) |vreg| try visit(context, vreg),
        .phi => |edges| for (edges) |edge| try visit(context, edge.val),
        .parallel_copy => |pairs| for (pairs) |pair| try visit(context, pair.src),
        else => {},
    }
}
