//! Applies a `gpr_split.Plan` while the x86-64 backend emits a function: the
//! plan's stores, reloads and moves become code, and its location changes are
//! written into the `AllocResult` the per-instruction emitters consult.
//!
//! Everything here is a `mov`, so RFLAGS survives between a comparison and
//! the branch or select fused with it. rax and rcx are never allocated and
//! are free between instructions; they are the only temporaries used.

const std = @import("std");
const ir = @import("../../ir/ir.zig");
const emit = @import("emit.zig");
const regalloc = @import("../../ir/regalloc.zig");
const gpr_split = @import("gpr_split.zig");

const RematMap = std.AutoHashMap(ir.VReg, regalloc.RematDef);

pub const Applier = struct {
    plan: *const gpr_split.Plan,
    reg_set: regalloc.RegSet,
    consts: *const RematMap,
    cursor: usize = 0,

    fn physReg(self: *const Applier, r: u8) emit.Reg {
        return @fromBackingInt(@intCast(self.reg_set.alloc_regs[r]));
    }

    fn slotOffset(self: *const Applier, slot: u32) i32 {
        return self.reg_set.spill_base + @as(i32, @intCast(slot)) * self.reg_set.spill_stride;
    }

    fn setView(self: *const Applier, result: *regalloc.AllocResult, v: ir.VReg, view: gpr_split.View) !void {
        if (view != .remat and result.remat.count() != 0) _ = result.remat.remove(v);
        switch (view) {
            .unset, .none => _ = result.assignments.remove(v),
            .reg => |r| try result.assignments.put(v, .{ .reg = self.reg_set.alloc_regs[r] }),
            .slot => |s| try result.assignments.put(v, .{ .stack = self.slotOffset(s) }),
            .remat => {
                _ = result.assignments.remove(v);
                try result.remat.put(v, self.consts.get(v).?);
            },
        }
    }

    /// The allocation in force before the first edit.
    pub fn initialAllocation(self: *const Applier, allocator: std.mem.Allocator) !regalloc.AllocResult {
        var result: regalloc.AllocResult = .{
            .assignments = .init(allocator),
            .remat = .init(allocator),
            .spill_count = self.plan.slot_count,
        };
        errdefer result.deinit();
        var count: u32 = 0;
        for (self.plan.initial) |view| count += @intFromBool(view != .unset and view != .none and view != .remat);
        try result.assignments.ensureTotalCapacity(count);
        for (self.plan.initial, 0..) |view, v| {
            if (view != .unset) try self.setView(&result, @intCast(v), view);
        }
        return result;
    }

    /// Whole-function summary for spill diagnostics: every value that ever
    /// occupies a slot is reported in that slot.
    pub fn diagnosticAllocation(self: *const Applier, allocator: std.mem.Allocator) !regalloc.AllocResult {
        var result = try self.initialAllocation(allocator);
        errdefer result.deinit();
        for (self.plan.slots, 0..) |slot, v| {
            if (slot != gpr_split.none) try self.setView(&result, @intCast(v), .{ .slot = slot });
        }
        return result;
    }

    /// Applies every edit up to and including `seq`.
    pub fn applyThrough(self: *Applier, code: *emit.CodeBuffer, result: *regalloc.AllocResult, seq: u32) !void {
        const edits = self.plan.edits;
        while (self.cursor < edits.len and edits[self.cursor].seq <= seq) : (self.cursor += 1) {
            const e = edits[self.cursor];
            switch (e.op) {
                .view => |view| try self.setView(result, e.vreg, view),
                .load => |l| try code.movRegMem(self.physReg(l.reg), .rbp, self.slotOffset(l.slot)),
                .store => |s| try code.movMemReg(.rbp, self.slotOffset(s.slot), self.physReg(s.reg)),
                .move => |m| try code.movRegReg(self.physReg(m.dst), self.physReg(m.src)),
                .remat => |r| try emitConst(code, self.physReg(r), self.consts.get(e.vreg).?),
                .copies => |c| try self.emitCopies(code, self.plan.moves[c.start..][0..c.len]),
            }
        }
    }

    fn emitCopies(self: *const Applier, code: *emit.CodeBuffer, moves: []const gpr_split.Move) !void {
        var inline_buf: [32]Copy = undefined;
        const heap = if (moves.len > inline_buf.len) try code.allocator.alloc(Copy, moves.len) else null;
        defer if (heap) |h| code.allocator.free(h);
        const copies = heap orelse inline_buf[0..moves.len];
        for (moves, copies) |m, *c| c.* = .{
            .dst = self.location(m.dst, m.vreg),
            .src = self.location(m.src, m.vreg),
        };
        try emitParallelCopies(code, copies);
    }

    fn location(self: *const Applier, view: gpr_split.View, v: ir.VReg) Location {
        return switch (view) {
            .reg => |r| .{ .reg = self.physReg(r) },
            .slot => |s| .{ .stack = self.slotOffset(s) },
            .remat => .{ .constant = self.consts.get(v).? },
            .unset, .none => unreachable,
        };
    }
};

pub const Location = union(enum) {
    reg: emit.Reg,
    stack: i32,
    constant: regalloc.RematDef,

    fn eql(a: Location, b: Location) bool {
        return switch (a) {
            .reg => |r| b == .reg and b.reg == r,
            .stack => |s| b == .stack and b.stack == s,
            .constant => false,
        };
    }
};

pub const Copy = struct { dst: Location, src: Location };

/// Performs `copies` as if simultaneously. Destinations must be distinct.
/// The slice is used as scratch storage.
pub fn emitParallelCopies(code: *emit.CodeBuffer, copies: []Copy) !void {
    return sequence(Emitter{ .code = code }, copies);
}

const Emitter = struct {
    code: *emit.CodeBuffer,

    pub fn copy(self: Emitter, c: Copy) !void {
        try emitCopy(self.code, c.dst, c.src);
    }

    pub fn park(self: Emitter, c: Copy) !Location {
        try emitCopy(self.code, .{ .reg = .rax }, c.src);
        return .{ .reg = .rax };
    }
};

/// Orders simultaneous `copies`, a slice of `struct { dst, src }`, so that no
/// source is overwritten before it is read. `emitter.copy` performs one of
/// them and `emitter.park` moves a source to a free register.
pub fn sequence(emitter: anytype, copies: anytype) !void {
    var pending = copies;
    while (pending.len > 0) {
        var progress = false;
        var i: usize = 0;
        while (i < pending.len) {
            const c = pending[i];
            const blocked = for (pending, 0..) |other, j| {
                if (j != i and c.dst.eql(other.src)) break true;
            } else false;
            if (blocked) {
                i += 1;
                continue;
            }
            if (!c.dst.eql(c.src)) try emitter.copy(c);
            pending[i] = pending[pending.len - 1];
            pending = pending[0 .. pending.len - 1];
            progress = true;
        }
        if (progress or pending.len == 0) continue;
        // Only cycles remain. Parking one source unblocks the copy that
        // overwrites it.
        const parked = pending[0].src;
        const spare = try emitter.park(pending[0]);
        for (pending) |*c| {
            if (c.src.eql(parked)) c.src = spare;
        }
    }
}

fn emitCopy(code: *emit.CodeBuffer, dst: Location, src: Location) !void {
    switch (dst) {
        .reg => |d| switch (src) {
            .reg => |s| try code.movRegReg(d, s),
            .stack => |off| try code.movRegMem(d, .rbp, off),
            .constant => |c| try emitConst(code, d, c),
        },
        .stack => |off| switch (src) {
            .reg => |s| try code.movMemReg(.rbp, off, s),
            .stack, .constant => {
                try emitCopy(code, .{ .reg = .rcx }, src);
                try code.movMemReg(.rbp, off, .rcx);
            },
        },
        .constant => unreachable,
    }
}

/// `mov` only: zeroing with `xor` would clobber RFLAGS.
fn emitConst(code: *emit.CodeBuffer, dst: emit.Reg, def: regalloc.RematDef) !void {
    switch (def) {
        .iconst_32 => |v| try code.movRegImm32_32(dst, @bitCast(v)),
        .iconst_64 => |v| if (v >= 0 and v <= std.math.maxInt(u32))
            try code.movRegImm32_32(dst, @intCast(v))
        else if (v >= std.math.minInt(i32) and v < 0)
            try code.movRegImm32(dst, @intCast(v))
        else
            try code.movRegImm64(dst, @bitCast(v)),
    }
}

const testing = std.testing;

/// Interprets the `mov` forms `emitParallelCopies` produces.
const TestMachine = struct {
    regs: [16]u64,
    slots: [8]u64,

    fn run(self: *TestMachine, code: []const u8) !void {
        var i: usize = 0;
        while (i < code.len) {
            const rex = code[i];
            try testing.expectEqual(@as(u8, 0x48), rex & 0xf8);
            const op = code[i + 1];
            const modrm = code[i + 2];
            const reg = ((modrm >> 3) & 7) | ((rex & 4) << 1);
            const rm = (modrm & 7) | ((rex & 1) << 3);
            i += 3;
            if (modrm >> 6 == 3) {
                switch (op) {
                    0x89 => self.regs[rm] = self.regs[reg],
                    0x8b => self.regs[reg] = self.regs[rm],
                    else => return error.UnexpectedOpcode,
                }
                continue;
            }
            try testing.expectEqual(@as(u8, 1), modrm >> 6);
            try testing.expectEqual(@as(u8, 5), rm);
            const slot: usize = @intCast(@divExact(-@as(i32, @as(i8, @bitCast(code[i]))), 8) - 1);
            i += 1;
            switch (op) {
                0x89 => self.slots[slot] = self.regs[reg],
                0x8b => self.regs[reg] = self.slots[slot],
                else => return error.UnexpectedOpcode,
            }
        }
    }

    fn at(self: *TestMachine, loc: Location) *u64 {
        return switch (loc) {
            .reg => |r| &self.regs[@backingInt(r)],
            .stack => |off| &self.slots[@intCast(@divExact(-off, 8) - 1)],
            .constant => unreachable,
        };
    }
};

test "emitParallelCopies: random permutations with fan-out, slots and cycles act simultaneously" {
    var prng = std.Random.DefaultPrng.init(0x5eed);
    const random = prng.random();
    const places = [_]Location{
        .{ .reg = .rdx }, .{ .reg = .rsi },  .{ .reg = .r8 },   .{ .reg = .r12 },  .{ .reg = .r14 },
        .{ .stack = -8 }, .{ .stack = -16 }, .{ .stack = -24 }, .{ .stack = -32 },
    };
    for (0..500) |_| {
        var dsts = places;
        random.shuffle(Location, &dsts);
        var copies: [places.len]Copy = undefined;
        const n = random.intRangeAtMost(usize, 1, places.len);
        for (copies[0..n], dsts[0..n]) |*c, d| c.* = .{ .dst = d, .src = places[random.uintLessThan(usize, places.len)] };

        var machine: TestMachine = undefined;
        for (&machine.regs, 0..) |*r, i| r.* = 100 + i;
        for (&machine.slots, 0..) |*s, i| s.* = 200 + i;
        var expected = machine;
        const before = machine;
        for (copies[0..n]) |c| expected.at(c.dst).* = @constCast(&before).at(c.src).*;

        var code = emit.CodeBuffer.init(testing.allocator);
        defer code.deinit();
        try emitParallelCopies(&code, copies[0..n]);
        try machine.run(code.getCode());
        for (places) |loc| try testing.expectEqual(expected.at(loc).*, machine.at(loc).*);
    }
}
