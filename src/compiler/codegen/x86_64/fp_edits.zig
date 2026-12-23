//! Applies a `gpr_split.Plan` for the XMM bank while the x86-64 backend emits
//! a function: the counterpart of `gpr_edits.zig` for f32, f64 and v128 values.
//!
//! Nothing here changes RFLAGS or a GPR. Only simultaneous copies need
//! temporaries, xmm0 and xmm1; they happen at a `parallel_copy` or just before
//! a terminator, so never between a comparison that leaves a mask in xmm0 and
//! the select that consumes it.

const std = @import("std");
const ir = @import("../../ir/ir.zig");
const emit = @import("emit.zig");
const regalloc = @import("../../ir/regalloc.zig");
const abi = @import("simd_abi.zig");
const gpr_edits = @import("gpr_edits.zig");
const gpr_split = @import("gpr_split.zig");
const fe = @import("fp_emit.zig");
const regs = @import("fp_regs.zig");
const se = @import("simd_emit.zig");

const Xmm = regs.Xmm;

/// Frame slots of this bank. Next to v128 values every slot is 16 bytes.
pub const Slots = struct {
    base: i32,
    size: u8,

    pub fn init(has_v128: bool, scalar_spill_base: i32, scalar_spill_count: u32) Slots {
        return if (has_v128)
            .{ .base = abi.v128SpillBase(scalar_spill_base, scalar_spill_count), .size = 16 }
        else
            .{ .base = scalar_spill_base - @as(i32, @intCast(scalar_spill_count)) * 8, .size = 8 };
    }

    pub fn offset(self: Slots, slot: u32) i32 {
        return self.base - @as(i32, @intCast(slot)) * self.size;
    }
};

pub const Applier = struct {
    plan: *const gpr_split.Plan,
    pool: []const regalloc.PhysReg,
    slots: Slots,
    floats: *const regs.FloatVregs,
    /// Bits of every float constant.
    constants: *const std.AutoHashMap(ir.VReg, i64),
    literals: *fe.LiteralPool,
    /// Where the emitters look up scalar and v128 values.
    scalar: *regalloc.AllocResult,
    v128: *regalloc.AllocResult,
    cursor: usize = 0,

    fn isV128(self: *const Applier, v: ir.VReg) bool {
        return !self.floats.contains(v) and !self.floats.isConstant(v);
    }

    fn setView(self: *const Applier, v: ir.VReg, view: gpr_split.View) !void {
        const v128 = self.isV128(v);
        const result = if (v128) self.v128 else self.scalar;
        switch (view) {
            .unset, .none => _ = result.assignments.remove(v),
            .reg => |r| try result.assignments.put(v, .{
                .reg = self.pool[r] + if (v128) 0 else regs.xmm_base,
            }),
            .slot => |s| try result.assignments.put(v, .{ .stack = self.slots.offset(s) }),
            // Constants are never candidates of this bank.
            .remat => unreachable,
        }
    }

    /// Records the locations in force before the first edit.
    pub fn start(self: *const Applier) !void {
        for (self.plan.initial, 0..) |view, v| {
            if (view != .unset) try self.setView(@intCast(v), view);
        }
    }

    /// Reports every float that ever occupies a slot in that slot, for spill
    /// diagnostics.
    pub fn addSpilledFloats(self: *const Applier, summary: *regalloc.AllocResult) !void {
        for (self.plan.slots, 0..) |slot, v| {
            if (slot == gpr_split.none or self.isV128(@intCast(v))) continue;
            try summary.assignments.put(@intCast(v), .{ .stack = self.slots.offset(slot) });
        }
    }

    /// Applies every edit up to and including `seq`.
    pub fn applyThrough(self: *Applier, code: *emit.CodeBuffer, seq: u32) !void {
        const edits = self.plan.edits;
        while (self.cursor < edits.len and edits[self.cursor].seq <= seq) : (self.cursor += 1) {
            const e = edits[self.cursor];
            switch (e.op) {
                .view => |view| try self.setView(e.vreg, view),
                .load => |l| try self.emitMoves(code, &.{.{ .dst = .{ .reg = l.reg }, .src = .{ .slot = l.slot }, .vreg = e.vreg }}),
                .store => |s| try self.emitMoves(code, &.{.{ .dst = .{ .slot = s.slot }, .src = .{ .reg = s.reg }, .vreg = e.vreg }}),
                .move => |m| try self.emitMoves(code, &.{.{ .dst = .{ .reg = m.dst }, .src = .{ .reg = m.src }, .vreg = e.vreg }}),
                .remat => unreachable,
                .copies => |c| try self.emitMoves(code, self.plan.moves[c.start..][0..c.len]),
            }
        }
    }

    fn emitMoves(self: *const Applier, code: *emit.CodeBuffer, moves: []const gpr_split.Move) !void {
        var inline_buf: [32]Copy = undefined;
        const heap = if (moves.len > inline_buf.len) try code.allocator.alloc(Copy, moves.len) else null;
        defer if (heap) |h| code.allocator.free(h);
        const copies = heap orelse inline_buf[0..moves.len];
        for (moves, copies) |m, *c| c.* = self.copyOf(m);
        try emitParallelCopies(code, self.literals, copies);
    }

    fn copyOf(self: *const Applier, m: gpr_split.Move) Copy {
        return .{ .dst = self.location(m.dst, m.vreg), .src = self.location(m.src, m.vreg), .wide = self.isV128(m.vreg) };
    }

    fn location(self: *const Applier, view: gpr_split.View, v: ir.VReg) Location {
        return switch (view) {
            .reg => |r| .{ .xmm = @fromBackingInt(@intCast(self.pool[r])) },
            .slot => |s| .{ .stack = self.slots.offset(s) },
            .remat => .{ .constant = @bitCast(self.constants.get(v).?) },
            .unset, .none => unreachable,
        };
    }
};

pub const Location = union(enum) {
    xmm: Xmm,
    stack: i32,
    constant: u64,

    pub fn eql(a: Location, b: Location) bool {
        return a != .constant and std.meta.eql(a, b);
    }
};

pub const Copy = struct {
    dst: Location,
    src: Location,
    /// All 128 bits, rather than the low 64.
    wide: bool,
};

/// Performs `copies` as if simultaneously. Destinations must be distinct.
/// The slice is used as scratch storage.
pub fn emitParallelCopies(code: *emit.CodeBuffer, literals: *fe.LiteralPool, copies: []Copy) !void {
    return gpr_edits.sequence(Emitter{ .code = code, .literals = literals }, copies);
}

const Emitter = struct {
    code: *emit.CodeBuffer,
    literals: *fe.LiteralPool,

    pub fn copy(self: Emitter, c: Copy) !void {
        const code = self.code;
        switch (c.dst) {
            .xmm => |dst| switch (c.src) {
                .xmm => |src| try fe.mov(code, dst, src),
                .stack => |off| if (c.wide)
                    try se.movdquLoad(code, dst, .rbp, off)
                else
                    try fe.load(code, .f64, dst, .{ .mem = .{ .base = .rbp, .disp = off } }),
                .constant => |bits| if (bits == 0)
                    try fe.zero(code, dst)
                else
                    try fe.load(code, .f64, dst, .{ .literal = try self.literals.literal(code.allocator, bits) }),
            },
            .stack => |off| switch (c.src) {
                .xmm => |src| if (c.wide)
                    try se.movdquStore(code, .rbp, off, src)
                else
                    try fe.store(code, .f64, .{ .base = .rbp, .disp = off }, src),
                .stack, .constant => {
                    const via: Location = .{ .xmm = regs.scratch1 };
                    try self.copy(.{ .dst = via, .src = c.src, .wide = c.wide });
                    try self.copy(.{ .dst = c.dst, .src = via, .wide = c.wide });
                },
            },
            .constant => unreachable,
        }
    }

    pub fn park(self: Emitter, c: Copy) !Location {
        const spare: Location = .{ .xmm = regs.scratch0 };
        try self.copy(.{ .dst = spare, .src = c.src, .wide = c.wide });
        return spare;
    }
};
