//! x86-64 scalar f32/f64 SSE2/SSE4.1 encoders with register and memory operands.
//! Targets the x86-64-v2 baseline (no AVX, no FMA).

const std = @import("std");
const ir = @import("../../ir/ir.zig");
const emit = @import("emit.zig");
const se = @import("simd_emit.zig");

pub const Reg = emit.Reg;
pub const Xmm = se.Xmm;
pub const CodeBuffer = emit.CodeBuffer;

pub const Mem = struct {
    base: Reg,
    index: ?Reg = null,
    disp: i32,
};

pub const Operand = union(enum) {
    xmm: Xmm,
    mem: Mem,
    literal: Literal,
};

pub const Literal = struct {
    pool: *LiteralPool,
    index: u32,
};

/// Float constants addressed RIP-relatively from the end of the function.
/// Entries are 8 bytes; an f32 is stored zero-extended.
pub const LiteralPool = struct {
    entries: std.ArrayList(u64) = .empty,
    patches: std.ArrayList(Patch) = .empty,

    const Patch = struct {
        disp_offset: usize,
        /// Length of the instruction after its displacement field.
        trailing: u8,
        index: u32,
    };

    pub fn deinit(self: *LiteralPool, allocator: std.mem.Allocator) void {
        self.entries.deinit(allocator);
        self.patches.deinit(allocator);
    }

    pub fn literal(self: *LiteralPool, allocator: std.mem.Allocator, bits: u64) !Literal {
        const index = std.mem.indexOfScalar(u64, self.entries.items, bits) orelse blk: {
            try self.entries.append(allocator, bits);
            break :blk self.entries.items.len - 1;
        };
        return .{ .pool = self, .index = @intCast(index) };
    }

    /// Append the pool to the finished function and resolve every reference.
    /// Returns the offset where the data starts.
    pub fn emit(self: *const LiteralPool, code: *CodeBuffer) !usize {
        const start = code.len();
        if (self.entries.items.len == 0) return start;
        while (code.len() % 8 != 0) try code.int3();
        const base = code.len();
        for (self.entries.items) |bits| try code.emitU64(bits);
        for (self.patches.items) |p| {
            const target = base + @as(usize, p.index) * 8;
            code.patchI32(p.disp_offset, @intCast(target - (p.disp_offset + 4 + p.trailing)));
        }
        return start;
    }
};

pub const Width = enum {
    f32,
    f64,

    pub fn of(ty: ir.IrType) Width {
        return switch (ty) {
            .f32 => .f32,
            .f64 => .f64,
            else => unreachable,
        };
    }

    fn scalarPrefix(self: Width) u8 {
        return if (self == .f32) 0xF3 else 0xF2;
    }

    pub fn bytes(self: Width) u8 {
        return if (self == .f32) 4 else 8;
    }
};

/// Second opcode byte of the scalar `F3/F2 0F xx` arithmetic instructions.
pub const Arith = enum(u8) {
    sqrt = 0x51,
    add = 0x58,
    mul = 0x59,
    sub = 0x5C,
    min = 0x5D,
    div = 0x5E,
    max = 0x5F,
};

/// Second opcode byte of the full-width `0F xx` logical instructions.
pub const Logic = enum(u8) {
    @"and" = 0x54,
    andn = 0x55,
    @"or" = 0x56,
    xor = 0x57,
};

pub const Rounding = enum(u8) {
    nearest = 0x08,
    floor = 0x09,
    ceil = 0x0A,
    trunc = 0x0B,
};

/// Encode `prefix opcode reg, operand [imm8]`. `width` and `access` describe a
/// memory operand to the frame trace.
fn emitOp(
    code: *CodeBuffer,
    width: u8,
    access: emit.FrameAccessKind,
    prefix: ?u8,
    opcode: []const u8,
    reg: Xmm,
    operand: Operand,
    imm: ?u8,
) !void {
    const start = code.len();
    if (prefix) |p| try code.emitByte(p);
    switch (operand) {
        .xmm => |x| {
            try se.emitRex(code, false, reg.isExtended(), false, x.isExtended());
            try code.emitSlice(opcode);
            try se.emitModrm(code, 0b11, reg.low3(), x.low3());
        },
        .mem => |m| {
            const index_ext = if (m.index) |i| i.isExtended() else false;
            try se.emitRex(code, false, reg.isExtended(), index_ext, m.base.isExtended());
            try code.emitSlice(opcode);
            if (m.index) |i|
                try se.emitMemSIBDisp(code, reg.low3(), m.base, i, m.disp)
            else
                try se.emitMemDisp(code, reg.low3(), m.base, m.disp);
        },
        .literal => |l| {
            try se.emitRex(code, false, reg.isExtended(), false, false);
            try code.emitSlice(opcode);
            try se.emitModrm(code, 0b00, reg.low3(), 0b101); // [rip + disp32]
            try l.pool.patches.append(code.allocator, .{
                .disp_offset = code.len(),
                .trailing = if (imm == null) 0 else 1,
                .index = l.index,
            });
            try code.emitI32(0);
        },
    }
    if (imm) |byte| try code.emitByte(byte);
    if (operand == .mem and operand.mem.index == null) {
        try code.recordFrameAccess(start, access, operand.mem.base, operand.mem.disp, width);
    }
}

/// MOVAPS: copies all 128 bits.
pub fn mov(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    if (dst == src) return;
    try emitOp(code, 16, .load, null, &.{ 0x0F, 0x28 }, dst, .{ .xmm = src }, null);
}

/// MOVSS/MOVSD load from memory: zeroes every bit above the loaded scalar.
pub fn load(code: *CodeBuffer, w: Width, dst: Xmm, src: Operand) !void {
    std.debug.assert(src != .xmm); // the register form merges instead
    try emitOp(code, w.bytes(), .load, w.scalarPrefix(), &.{ 0x0F, 0x10 }, dst, src, null);
}

/// MOVSS/MOVSD store.
pub fn store(code: *CodeBuffer, w: Width, mem: Mem, src: Xmm) !void {
    try emitOp(code, w.bytes(), .store, w.scalarPrefix(), &.{ 0x0F, 0x11 }, src, .{ .mem = mem }, null);
}

pub fn arith(code: *CodeBuffer, w: Width, op: Arith, dst: Xmm, src: Operand) !void {
    try emitOp(code, w.bytes(), .load, w.scalarPrefix(), &.{ 0x0F, @backingInt(op) }, dst, src, null);
}

/// ANDPS/ANDNPS/ORPS/XORPS. Register-only: the memory forms require 16-byte
/// alignment.
pub fn logic(code: *CodeBuffer, op: Logic, dst: Xmm, src: Xmm) !void {
    try emitOp(code, 16, .load, null, &.{ 0x0F, @backingInt(op) }, dst, .{ .xmm = src }, null);
}

pub fn zero(code: *CodeBuffer, dst: Xmm) !void {
    try logic(code, .xor, dst, dst);
}

/// UCOMISS/UCOMISD: equal ZF; below CF; unordered ZF, PF and CF.
pub fn ucomis(code: *CodeBuffer, w: Width, a: Xmm, b: Operand) !void {
    try emitOp(code, w.bytes(), .load, if (w == .f64) 0x66 else null, &.{ 0x0F, 0x2E }, a, b, null);
}

pub const Predicate = enum(u8) { eq = 0, lt = 1, le = 2, neq = 4 };

/// CMPSS/CMPSD: all-ones or all-zeros in the low scalar. Only `neq` is true for
/// unordered operands.
pub fn cmpMask(code: *CodeBuffer, w: Width, predicate: Predicate, dst: Xmm, src: Operand) !void {
    try emitOp(code, w.bytes(), .load, w.scalarPrefix(), &.{ 0x0F, 0xC2 }, dst, src, @backingInt(predicate));
}

/// ROUNDSS/ROUNDSD with the precision exception suppressed.
pub fn round(code: *CodeBuffer, w: Width, mode: Rounding, dst: Xmm, src: Operand) !void {
    try emitOp(code, w.bytes(), .load, 0x66, &.{ 0x0F, 0x3A, if (w == .f32) 0x0A else 0x0B }, dst, src, @backingInt(mode));
}

/// CVTSS2SD / CVTSD2SS, named by the source width.
pub fn convertWidth(code: *CodeBuffer, from: Width, dst: Xmm, src: Operand) !void {
    try emitOp(code, from.bytes(), .load, from.scalarPrefix(), &.{ 0x0F, 0x5A }, dst, src, null);
}

/// CVTSI2SS / CVTSI2SD from a signed 32- or 64-bit GPR.
pub fn fromInt(code: *CodeBuffer, w: Width, dst: Xmm, src: Reg, src_is64: bool) !void {
    try code.emitByte(w.scalarPrefix());
    try se.emitRex(code, src_is64, dst.isExtended(), false, src.isExtended());
    try code.emitSlice(&.{ 0x0F, 0x2A });
    try se.emitModrm(code, 0b11, dst.low3(), src.low3());
}

/// CVTTSS2SI / CVTTSD2SI: out-of-range and NaN inputs give the minimum integer.
pub fn truncToInt(code: *CodeBuffer, w: Width, dst: Reg, src: Xmm, dst_is64: bool) !void {
    try code.emitByte(w.scalarPrefix());
    try se.emitRex(code, dst_is64, dst.isExtended(), false, src.isExtended());
    try code.emitSlice(&.{ 0x0F, 0x2C });
    try se.emitModrm(code, 0b11, dst.low3(), src.low3());
}

/// MOVD/MOVQ xmm, gpr: zeroes every bit above the moved scalar.
pub fn fromGpr(code: *CodeBuffer, w: Width, dst: Xmm, src: Reg) !void {
    if (w == .f32) try se.movdFromGpr(code, dst, src) else try se.movqFromGpr(code, dst, src);
}

/// MOVD/MOVQ gpr, xmm: MOVD zero-extends to 64 bits.
pub fn toGpr(code: *CodeBuffer, w: Width, dst: Reg, src: Xmm) !void {
    if (w == .f32) try se.movdToGpr(code, dst, src) else try se.movqToGpr(code, dst, src);
}

/// INSERTPS dst[dst_lane] = src[src_lane], then zero the lanes in `zero_mask`.
pub fn insertps(code: *CodeBuffer, dst: Xmm, src: Xmm, src_lane: u2, dst_lane: u2, zero_mask: u4) !void {
    const imm = (@as(u8, src_lane) << 6) | (@as(u8, dst_lane) << 4) | zero_mask;
    try emitOp(code, 4, .load, 0x66, &.{ 0x0F, 0x3A, 0x21 }, dst, .{ .xmm = src }, imm);
}

/// MOVSD xmm, xmm: replaces the low 64 bits and keeps the high 64.
pub fn mergeLow64(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitOp(code, 8, .load, 0xF2, &.{ 0x0F, 0x10 }, dst, .{ .xmm = src }, null);
}

// ── Local forward branches ────────────────────────────────────────────

pub const Cond = enum(u4) {
    no_overflow = 0x1,
    below = 0x2,
    above_equal = 0x3,
    equal = 0x4,
    not_equal = 0x5,
    below_equal = 0x6,
    above = 0x7,
    sign = 0x8,
    not_sign = 0x9,
    parity = 0xA,
    not_parity = 0xB,
};

/// A forward branch inside one lowered instruction. `land` fails rather than
/// truncating if the skipped code outgrows a rel8 displacement.
pub const Label = struct {
    disp_offset: usize,
    wide: bool = false,

    pub fn land(self: Label, code: *CodeBuffer) !void {
        if (self.wide) {
            code.patchI32(self.disp_offset, @intCast(code.len() - (self.disp_offset + 4)));
            return;
        }
        const distance = code.len() - (self.disp_offset + 1);
        code.bytes.items[self.disp_offset] = std.math.cast(u7, distance) orelse
            return error.BranchOutOfRange;
    }
};

fn emitShortJump(code: *CodeBuffer, opcode: u8) !Label {
    try code.emitSlice(&.{ opcode, 0 });
    return .{ .disp_offset = code.len() - 1 };
}

/// Like `jcc`, but with a rel32 displacement.
pub fn jccWide(code: *CodeBuffer, cond: Cond) !Label {
    try code.emitSlice(&.{ 0x0F, 0x80 | @as(u8, @backingInt(cond)) });
    try code.emitI32(0);
    return .{ .disp_offset = code.len() - 4, .wide = true };
}

pub fn jcc(code: *CodeBuffer, cond: Cond) !Label {
    return emitShortJump(code, 0x70 | @as(u8, @backingInt(cond)));
}

pub fn jmp(code: *CodeBuffer) !Label {
    return emitShortJump(code, 0xEB);
}
