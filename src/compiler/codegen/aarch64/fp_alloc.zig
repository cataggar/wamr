//! V-register allocation for scalar floats.
//!
//! Runs after the v128 allocation and uses what that leaves: the registers no
//! vector occupies anywhere in the function, and `v8`..`v15`, of which calls
//! preserve the half a scalar needs. The result is merged into the scalar
//! `AllocResult`, so every scalar has exactly one location there:
//!
//!   - `.reg < 32`             general-purpose register
//!   - `.reg = phys_base + n`  `v<n>`
//!   - `.stack`                frame slot

const std = @import("std");
const ir = @import("../../ir/ir.zig");
const analysis = @import("../../ir/analysis.zig");
const regalloc = @import("../../ir/regalloc.zig");
const schedule = @import("schedule.zig");
const FloatVregs = @import("../float_vregs.zig").FloatVregs;

const phys_base: regalloc.PhysReg = 32;

pub fn fromPhys(preg: regalloc.PhysReg) ?u5 {
    return if (preg < phys_base) null else @intCast(preg - phys_base);
}

/// First of the eight registers whose low halves calls preserve.
pub const first_callee_saved: u5 = 8;

/// `func` as the scheduler left it. Shares all storage with its arguments
/// except the block list, which belongs to `arena`.
pub fn scheduledView(func: *const ir.IrFunction, scheduled: *const schedule.FunctionSchedule, arena: std.mem.Allocator) !ir.IrFunction {
    const blocks = try arena.dupe(ir.BasicBlock, func.blocks.items);
    for (blocks, 0..) |*block, id| block.instructions = .fromOwnedSlice(@constCast(scheduled.instructions(@intCast(id))));
    var view = func.*;
    view.blocks = .fromOwnedSlice(blocks);
    return view;
}

pub const Pool = struct {
    regs: [32]regalloc.PhysReg = undefined,
    indices: [32]u8 = undefined,
    len: u8 = 0,
    call_clobbered: u8 = 0,

    pub fn init(has_v128: bool, v128: ?*const regalloc.AllocResult) Pool {
        // v0..v2 are scratch, v28..v31 cache spilled vectors.
        var free: u32 = 0x00FF_00F8;
        free |= if (has_v128) 0x0F00_0000 else 0xFF00_0000;
        if (v128) |result| {
            var it = result.assignments.valueIterator();
            while (it.next()) |loc| if (loc.* == .reg) {
                free &= ~(@as(u32, 1) << @intCast(loc.reg));
            };
        }
        var self: Pool = .{};
        while (free != 0) : (free &= free - 1) self.append(@ctz(free));
        self.call_clobbered = self.len;
        for (0..8) |i| self.append(@intCast(first_callee_saved + i));
        return self;
    }

    fn append(self: *Pool, reg: u8) void {
        self.regs[self.len] = reg;
        self.indices[self.len] = self.len;
        self.len += 1;
    }

    pub fn regSet(self: *const Pool, spill_base: u32) regalloc.RegSet {
        return .{
            .alloc_regs = self.regs[0..self.len],
            .caller_saved_indices = self.indices[0..self.call_clobbered],
            .callee_saved_indices = self.indices[self.call_clobbered..self.len],
            .spill_base = @intCast(spill_base),
            .spill_stride = 8,
        };
    }

    pub fn callClobbers(self: *const Pool) u64 {
        return (@as(u64, 1) << @intCast(self.call_clobbered)) - 1;
    }
};

/// What a spilled constant is rebuilt from.
pub fn rematCandidates(func: *const ir.IrFunction, floats: *const FloatVregs, allocator: std.mem.Allocator) !std.AutoHashMap(ir.VReg, regalloc.RematDef) {
    var result: std.AutoHashMap(ir.VReg, regalloc.RematDef) = .init(allocator);
    errdefer result.deinit();
    for (func.blocks.items) |block| for (block.instructions.items) |inst| {
        const vreg = inst.dest orelse continue;
        if (!floats.isConstant(vreg)) continue;
        try result.put(vreg, .{ .iconst_64 = switch (inst.op) {
            .fconst_32 => |v| @as(u32, @bitCast(v)),
            .fconst_64 => |v| @bitCast(v),
            else => continue,
        } });
    };
    return result;
}

/// Adds the locations of the floats to those of the other scalars. Returns
/// which of `v8`..`v15` the function writes.
pub fn merge(scalar: *regalloc.AllocResult, floats: *const regalloc.AllocResult) !u8 {
    var preserved: u8 = 0;
    var it = floats.assignments.iterator();
    while (it.next()) |entry| {
        var loc = entry.value_ptr.*;
        if (loc == .reg) {
            if (loc.reg >= first_callee_saved and loc.reg < first_callee_saved + 8)
                preserved |= @as(u8, 1) << @intCast(loc.reg - first_callee_saved);
            loc.reg += phys_base;
        }
        try scalar.assignments.put(entry.key_ptr.*, loc);
    }
    var remat = floats.remat.iterator();
    while (remat.next()) |entry| try scalar.remat.put(entry.key_ptr.*, entry.value_ptr.*);
    return preserved;
}
