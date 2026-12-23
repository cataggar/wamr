//! Decides which passes of a per-function pipeline cannot change the function.
//!
//! Passes are deterministic functions of the IR and report every mutation, so
//! a pass that found nothing to do stays idle until another pass changes the
//! function. A pass that only rewrites certain opcodes is idle whenever the
//! function contains none of them. Skipping such runs leaves the pipeline's
//! output untouched and mostly trims the final round of the fixpoint loop.

const std = @import("std");
const ir = @import("ir.zig");

pub const OpSet = std.EnumSet(std.meta.Tag(ir.Inst.Op));

pub const PassGate = struct {
    const max_passes = 64;

    /// Bumped whenever a pass changes the function.
    version: u32 = 1,
    /// Version at which each pipeline slot last reported no change.
    idle_at: [max_passes]u32 = @splat(0),
    ops: OpSet = .empty,
    /// Version `ops` was collected at.
    ops_version: u32 = 0,

    /// `needs` lists opcode sets the pass requires one member of each from.
    pub fn isIdle(self: *PassGate, func: *const ir.IrFunction, slot: usize, needs: []const OpSet) bool {
        if (slot < max_passes and self.idle_at[slot] == self.version) return true;
        if (needs.len == 0) return false;
        if (self.ops_version != self.version) {
            self.ops = collectOps(func);
            self.ops_version = self.version;
        }
        for (needs) |set| {
            if (set.intersectWith(self.ops).count() == 0) return true;
        }
        return false;
    }

    pub fn record(self: *PassGate, slot: usize, changed: bool) void {
        if (changed) {
            self.version += 1;
        } else if (slot < max_passes) {
            self.idle_at[slot] = self.version;
        }
    }
};

fn collectOps(func: *const ir.IrFunction) OpSet {
    var ops: OpSet = .empty;
    for (func.blocks.items) |*block| {
        for (block.instructions.items) |*inst| ops.insert(inst.op);
    }
    return ops;
}

test "PassGate wakes idle passes after a change and tracks required opcodes" {
    var func = ir.IrFunction.init(std.testing.allocator, 0, 0, 0);
    defer func.deinit();
    const block = func.getBlock(try func.newBlock());
    const v = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 1 }, .dest = v });

    const needs_eqz: []const OpSet = &.{.initMany(&.{.eqz})};
    var gate: PassGate = .{};
    try std.testing.expect(!gate.isIdle(&func, 0, &.{}));
    gate.record(0, false);
    try std.testing.expect(gate.isIdle(&func, 0, &.{}));
    try std.testing.expect(gate.isIdle(&func, 1, needs_eqz));

    try block.append(.{ .op = .{ .eqz = v }, .dest = func.newVReg() });
    gate.record(2, true);
    try std.testing.expect(!gate.isIdle(&func, 0, &.{}));
    try std.testing.expect(!gate.isIdle(&func, 1, needs_eqz));
    // A pass that reports a change has to run again: its output may enable it.
    try std.testing.expect(!gate.isIdle(&func, 2, &.{}));
}
