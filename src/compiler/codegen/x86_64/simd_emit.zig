//! x86-64 SSE2 / SSSE3 / SSE4.1 / SSE4.2 SIMD-128 instruction encoders (#1143).
//! Targets x86-64-v2 baseline (no AVX/AVX2/FMA3 required).

const std = @import("std");
const emit = @import("emit.zig");

pub const Reg = emit.Reg;
pub const CodeBuffer = emit.CodeBuffer;

pub const Xmm = enum(u4) {
    xmm0 = 0,
    xmm1 = 1,
    xmm2 = 2,
    xmm3 = 3,
    xmm4 = 4,
    xmm5 = 5,
    xmm6 = 6,
    xmm7 = 7,
    xmm8 = 8,
    xmm9 = 9,
    xmm10 = 10,
    xmm11 = 11,
    xmm12 = 12,
    xmm13 = 13,
    xmm14 = 14,
    xmm15 = 15,

    pub inline fn low3(self: Xmm) u3 {
        return @truncate(@backingInt(self));
    }

    pub inline fn isExtended(self: Xmm) bool {
        return @backingInt(self) >= 8;
    }
};

// ── Encoding primitives ───────────────────────────────────────────────

pub inline fn emitRex(code: *CodeBuffer, w: bool, r_ext: bool, x_ext: bool, b_ext: bool) !void {
    if (!w and !r_ext and !x_ext and !b_ext) return;
    const byte: u8 = 0x40 |
        (if (w) @as(u8, 0x08) else 0) |
        (if (r_ext) @as(u8, 0x04) else 0) |
        (if (x_ext) @as(u8, 0x02) else 0) |
        (if (b_ext) @as(u8, 0x01) else 0);
    try code.emitByte(byte);
}

pub inline fn emitModrm(code: *CodeBuffer, mod: u2, reg: u3, rm: u3) !void {
    try code.emitByte((@as(u8, mod) << 6) | (@as(u8, reg) << 3) | rm);
}

pub fn emitMemDisp(code: *CodeBuffer, reg_field: u3, frame_base: Reg, frame_disp: i32) !void {
    const encoded = code.stackOperand(frame_base, frame_disp);
    const base = encoded.base;
    const disp = encoded.disp;
    const base_low = base.low3();
    const needs_sib = (base_low == 4); // rsp or r12
    if (disp == 0 and base_low != 5) { // not rbp or r13
        try emitModrm(code, 0b00, reg_field, base_low);
        if (needs_sib) try code.emitByte(0x24);
    } else if (disp >= -128 and disp <= 127) {
        try emitModrm(code, 0b01, reg_field, base_low);
        if (needs_sib) try code.emitByte(0x24);
        try code.emitByte(@bitCast(@as(i8, @intCast(disp))));
    } else {
        try emitModrm(code, 0b10, reg_field, base_low);
        if (needs_sib) try code.emitByte(0x24);
        try code.emitI32(disp);
    }
}

pub fn emitMemSIBDisp(code: *CodeBuffer, reg_field: u3, base: Reg, index: Reg, disp: i32) !void {
    std.debug.assert(index != .rsp);
    const base_low = base.low3();
    const sib: u8 = (@as(u8, index.low3()) << 3) | base_low;
    if (disp == 0 and base_low != 5) {
        try emitModrm(code, 0b00, reg_field, 0b100);
        try code.emitByte(sib);
    } else if (disp >= -128 and disp <= 127) {
        try emitModrm(code, 0b01, reg_field, 0b100);
        try code.emitByte(sib);
        try code.emitByte(@bitCast(@as(i8, @intCast(disp))));
    } else {
        try emitModrm(code, 0b10, reg_field, 0b100);
        try code.emitByte(sib);
        try code.emitI32(disp);
    }
}

fn emitSse2RR(code: *CodeBuffer, prefix: ?u8, op: u8, dst: Xmm, src: Xmm) !void {
    if (prefix) |p| try code.emitByte(p);
    try emitRex(code, false, dst.isExtended(), false, src.isExtended());
    try code.emitByte(0x0F);
    try code.emitByte(op);
    try emitModrm(code, 0b11, dst.low3(), src.low3());
}

fn emitSse2RRI(code: *CodeBuffer, prefix: ?u8, op: u8, dst: Xmm, src: Xmm, imm: u8) !void {
    try emitSse2RR(code, prefix, op, dst, src);
    try code.emitByte(imm);
}

fn emitSse38RR(code: *CodeBuffer, op: u8, dst: Xmm, src: Xmm) !void {
    try code.emitByte(0x66);
    try emitRex(code, false, dst.isExtended(), false, src.isExtended());
    try code.emitByte(0x0F);
    try code.emitByte(0x38);
    try code.emitByte(op);
    try emitModrm(code, 0b11, dst.low3(), src.low3());
}

fn emitSse38LoadSIB(code: *CodeBuffer, op: u8, dst: Xmm, base: Reg, index: Reg, disp: i32) !void {
    try code.emitByte(0x66);
    try emitRex(code, false, dst.isExtended(), index.isExtended(), base.isExtended());
    try code.emitByte(0x0F);
    try code.emitByte(0x38);
    try code.emitByte(op);
    try emitMemSIBDisp(code, dst.low3(), base, index, disp);
}

fn emitSse38LoadMem(code: *CodeBuffer, op: u8, dst: Xmm, base: Reg, disp: i32) !void {
    try code.emitByte(0x66);
    try emitRex(code, false, dst.isExtended(), false, base.isExtended());
    try code.emitByte(0x0F);
    try code.emitByte(0x38);
    try code.emitByte(op);
    try emitMemDisp(code, dst.low3(), base, disp);
}

fn emitSse3ARRI(code: *CodeBuffer, op: u8, dst: Xmm, src: Xmm, imm: u8) !void {
    try code.emitByte(0x66);
    try emitRex(code, false, dst.isExtended(), false, src.isExtended());
    try code.emitByte(0x0F);
    try code.emitByte(0x3A);
    try code.emitByte(op);
    try emitModrm(code, 0b11, dst.low3(), src.low3());
    try code.emitByte(imm);
}

fn emitShiftImm(code: *CodeBuffer, op: u8, digit: u3, dst: Xmm, imm: u8) !void {
    try code.emitByte(0x66);
    try emitRex(code, false, false, false, dst.isExtended());
    try code.emitByte(0x0F);
    try code.emitByte(op);
    try emitModrm(code, 0b11, digit, dst.low3());
    try code.emitByte(imm);
}

// ── Moves / Loads / Stores ────────────────────────────────────────────

pub fn movdqa(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    if (dst == src) return;
    try emitSse2RR(code, 0x66, 0x6F, dst, src);
}

pub fn movqReg(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0xF3, 0x7E, dst, src);
}

pub fn movdquLoad(code: *CodeBuffer, dst: Xmm, base: Reg, disp: i32) !void {
    try code.emitByte(0xF3);
    try emitRex(code, false, dst.isExtended(), false, base.isExtended());
    try code.emitByte(0x0F);
    try code.emitByte(0x6F);
    try emitMemDisp(code, dst.low3(), base, disp);
}

pub fn movdquStore(code: *CodeBuffer, base: Reg, disp: i32, src: Xmm) !void {
    try code.emitByte(0xF3);
    try emitRex(code, false, src.isExtended(), false, base.isExtended());
    try code.emitByte(0x0F);
    try code.emitByte(0x7F);
    try emitMemDisp(code, src.low3(), base, disp);
}

pub fn movdquLoadSIB(code: *CodeBuffer, dst: Xmm, base: Reg, index: Reg, disp: i32) !void {
    try code.emitByte(0xF3);
    try emitRex(code, false, dst.isExtended(), index.isExtended(), base.isExtended());
    try code.emitByte(0x0F);
    try code.emitByte(0x6F);
    try emitMemSIBDisp(code, dst.low3(), base, index, disp);
}

pub fn movdquStoreSIB(code: *CodeBuffer, base: Reg, index: Reg, disp: i32, src: Xmm) !void {
    try code.emitByte(0xF3);
    try emitRex(code, false, src.isExtended(), index.isExtended(), base.isExtended());
    try code.emitByte(0x0F);
    try code.emitByte(0x7F);
    try emitMemSIBDisp(code, src.low3(), base, index, disp);
}

pub fn movdLoadMem(code: *CodeBuffer, dst: Xmm, base: Reg, disp: i32) !void {
    try code.emitByte(0x66);
    try emitRex(code, false, dst.isExtended(), false, base.isExtended());
    try code.emitByte(0x0F);
    try code.emitByte(0x6E);
    try emitMemDisp(code, dst.low3(), base, disp);
}

pub fn movdLoadSIB(code: *CodeBuffer, dst: Xmm, base: Reg, index: Reg, disp: i32) !void {
    try code.emitByte(0x66);
    try emitRex(code, false, dst.isExtended(), index.isExtended(), base.isExtended());
    try code.emitByte(0x0F);
    try code.emitByte(0x6E);
    try emitMemSIBDisp(code, dst.low3(), base, index, disp);
}

pub fn movqLoadMem(code: *CodeBuffer, dst: Xmm, base: Reg, disp: i32) !void {
    try code.emitByte(0xF3);
    try emitRex(code, false, dst.isExtended(), false, base.isExtended());
    try code.emitByte(0x0F);
    try code.emitByte(0x7E);
    try emitMemDisp(code, dst.low3(), base, disp);
}

pub fn movqLoadSIB(code: *CodeBuffer, dst: Xmm, base: Reg, index: Reg, disp: i32) !void {
    try code.emitByte(0xF3);
    try emitRex(code, false, dst.isExtended(), index.isExtended(), base.isExtended());
    try code.emitByte(0x0F);
    try code.emitByte(0x7E);
    try emitMemSIBDisp(code, dst.low3(), base, index, disp);
}

/// MOVD xmm, r32 (zero-extends to 128 bits).
pub fn movdFromGpr(code: *CodeBuffer, dst: Xmm, src: Reg) !void {
    try code.emitByte(0x66);
    try emitRex(code, false, dst.isExtended(), false, src.isExtended());
    try code.emitByte(0x0F);
    try code.emitByte(0x6E);
    try emitModrm(code, 0b11, dst.low3(), src.low3());
}

/// MOVQ xmm, r64 (zero-extends to 128 bits).
pub fn movqFromGpr(code: *CodeBuffer, dst: Xmm, src: Reg) !void {
    try code.emitByte(0x66);
    try emitRex(code, true, dst.isExtended(), false, src.isExtended());
    try code.emitByte(0x0F);
    try code.emitByte(0x6E);
    try emitModrm(code, 0b11, dst.low3(), src.low3());
}

/// MOVD r32, xmm (zero-extends r32 to r64).
pub fn movdToGpr(code: *CodeBuffer, dst: Reg, src: Xmm) !void {
    try code.emitByte(0x66);
    try emitRex(code, false, src.isExtended(), false, dst.isExtended());
    try code.emitByte(0x0F);
    try code.emitByte(0x7E);
    try emitModrm(code, 0b11, src.low3(), dst.low3());
}

/// MOVQ r64, xmm.
pub fn movqToGpr(code: *CodeBuffer, dst: Reg, src: Xmm) !void {
    try code.emitByte(0x66);
    try emitRex(code, true, src.isExtended(), false, dst.isExtended());
    try code.emitByte(0x0F);
    try code.emitByte(0x7E);
    try emitModrm(code, 0b11, src.low3(), dst.low3());
}

// ── Lane insert / extract ─────────────────────────────────────────────

pub fn pinsrb(code: *CodeBuffer, dst: Xmm, src: Reg, lane: u4) !void {
    try code.emitByte(0x66);
    try emitRex(code, false, dst.isExtended(), false, src.isExtended());
    try code.emitSlice(&.{ 0x0F, 0x3A, 0x20 });
    try emitModrm(code, 0b11, dst.low3(), src.low3());
    try code.emitByte(lane);
}

pub fn pinsrw(code: *CodeBuffer, dst: Xmm, src: Reg, lane: u3) !void {
    try code.emitByte(0x66);
    try emitRex(code, false, dst.isExtended(), false, src.isExtended());
    try code.emitSlice(&.{ 0x0F, 0xC4 });
    try emitModrm(code, 0b11, dst.low3(), src.low3());
    try code.emitByte(lane);
}

pub fn pinsrd(code: *CodeBuffer, dst: Xmm, src: Reg, lane: u2) !void {
    try code.emitByte(0x66);
    try emitRex(code, false, dst.isExtended(), false, src.isExtended());
    try code.emitSlice(&.{ 0x0F, 0x3A, 0x22 });
    try emitModrm(code, 0b11, dst.low3(), src.low3());
    try code.emitByte(lane);
}

pub fn pinsrq(code: *CodeBuffer, dst: Xmm, src: Reg, lane: u1) !void {
    try code.emitByte(0x66);
    try emitRex(code, true, dst.isExtended(), false, src.isExtended());
    try code.emitSlice(&.{ 0x0F, 0x3A, 0x22 });
    try emitModrm(code, 0b11, dst.low3(), src.low3());
    try code.emitByte(lane);
}

pub fn pextrb(code: *CodeBuffer, dst: Reg, src: Xmm, lane: u4) !void {
    try code.emitByte(0x66);
    try emitRex(code, false, src.isExtended(), false, dst.isExtended());
    try code.emitSlice(&.{ 0x0F, 0x3A, 0x14 });
    try emitModrm(code, 0b11, src.low3(), dst.low3());
    try code.emitByte(lane);
}

pub fn pextrw(code: *CodeBuffer, dst: Reg, src: Xmm, lane: u3) !void {
    try code.emitByte(0x66);
    try emitRex(code, false, src.isExtended(), false, dst.isExtended());
    try code.emitSlice(&.{ 0x0F, 0x3A, 0x15 });
    try emitModrm(code, 0b11, src.low3(), dst.low3());
    try code.emitByte(lane);
}

pub fn pextrd(code: *CodeBuffer, dst: Reg, src: Xmm, lane: u2) !void {
    try code.emitByte(0x66);
    try emitRex(code, false, src.isExtended(), false, dst.isExtended());
    try code.emitSlice(&.{ 0x0F, 0x3A, 0x16 });
    try emitModrm(code, 0b11, src.low3(), dst.low3());
    try code.emitByte(lane);
}

pub fn pextrq(code: *CodeBuffer, dst: Reg, src: Xmm, lane: u1) !void {
    try code.emitByte(0x66);
    try emitRex(code, true, src.isExtended(), false, dst.isExtended());
    try code.emitSlice(&.{ 0x0F, 0x3A, 0x16 });
    try emitModrm(code, 0b11, src.low3(), dst.low3());
    try code.emitByte(lane);
}

/// MOVSX r32, r8 (sign-extends low 8 bits to 32 bits, zero-extending upper 32 bits of r64).
/// Always emits REX (0x40 minimum) when `src` is `rsp`/`rbp`/`rsi`/`rdi` so the
/// low byte `spl`/`bpl`/`sil`/`dil` is addressed instead of `ah`/`ch`/`dh`/`bh`.
pub fn movsxByteTo32(code: *CodeBuffer, dst: Reg, src: Reg) !void {
    const needs_rex = dst.isExtended() or src.isExtended() or @backingInt(src) >= 4;
    if (needs_rex) {
        const rex: u8 = 0x40 |
            (if (dst.isExtended()) @as(u8, 0x04) else 0) |
            (if (src.isExtended()) @as(u8, 0x01) else 0);
        try code.emitByte(rex);
    }
    try code.emitSlice(&.{ 0x0F, 0xBE });
    try emitModrm(code, 0b11, dst.low3(), src.low3());
}

/// MOVSX r32, r16 (sign-extends low 16 bits to 32 bits, zero-extending upper 32 bits of r64).
pub fn movsxWordTo32(code: *CodeBuffer, dst: Reg, src: Reg) !void {
    try emitRex(code, false, dst.isExtended(), false, src.isExtended());
    try code.emitSlice(&.{ 0x0F, 0xBF });
    try emitModrm(code, 0b11, dst.low3(), src.low3());
}

// ── Bitwise / test / bitmask / blend ──────────────────────────────────

pub fn pand(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xDB, dst, src);
}
pub fn pandn(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xDF, dst, src);
}
pub fn por(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xEB, dst, src);
}
pub fn pxor(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xEF, dst, src);
}

pub fn ptest(code: *CodeBuffer, a: Xmm, b: Xmm) !void {
    try emitSse38RR(code, 0x17, a, b);
}
pub fn pblendvb(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x10, dst, src);
}
pub fn blendvps(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x14, dst, src);
}
pub fn blendvpd(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x15, dst, src);
}

pub fn pmovmskb(code: *CodeBuffer, dst: Reg, src: Xmm) !void {
    try code.emitByte(0x66);
    try emitRex(code, false, dst.isExtended(), false, src.isExtended());
    try code.emitSlice(&.{ 0x0F, 0xD7 });
    try emitModrm(code, 0b11, dst.low3(), src.low3());
}

pub fn movmskps(code: *CodeBuffer, dst: Reg, src: Xmm) !void {
    try emitRex(code, false, dst.isExtended(), false, src.isExtended());
    try code.emitSlice(&.{ 0x0F, 0x50 });
    try emitModrm(code, 0b11, dst.low3(), src.low3());
}

pub fn movmskpd(code: *CodeBuffer, dst: Reg, src: Xmm) !void {
    try code.emitByte(0x66);
    try emitRex(code, false, dst.isExtended(), false, src.isExtended());
    try code.emitSlice(&.{ 0x0F, 0x50 });
    try emitModrm(code, 0b11, dst.low3(), src.low3());
}

// ── Shuffles / unpacks / packs / extends ──────────────────────────────

pub fn pshufb(code: *CodeBuffer, dst: Xmm, mask: Xmm) !void {
    try emitSse38RR(code, 0x00, dst, mask);
}
pub fn pshufd(code: *CodeBuffer, dst: Xmm, src: Xmm, imm: u8) !void {
    try emitSse2RRI(code, 0x66, 0x70, dst, src, imm);
}
pub fn pshuflw(code: *CodeBuffer, dst: Xmm, src: Xmm, imm: u8) !void {
    try emitSse2RRI(code, 0xF2, 0x70, dst, src, imm);
}
pub fn pshufhw(code: *CodeBuffer, dst: Xmm, src: Xmm, imm: u8) !void {
    try emitSse2RRI(code, 0xF3, 0x70, dst, src, imm);
}
pub fn shufps(code: *CodeBuffer, dst: Xmm, src: Xmm, imm: u8) !void {
    try emitSse2RRI(code, null, 0xC6, dst, src, imm);
}

pub fn punpckldq(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0x62, dst, src);
}
pub fn punpckhdq(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0x6A, dst, src);
}
pub fn punpcklqdq(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0x6C, dst, src);
}
pub fn punpckhqdq(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0x6D, dst, src);
}

pub fn packsswb(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0x63, dst, src);
}
pub fn packuswb(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0x67, dst, src);
}
pub fn packssdw(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0x6B, dst, src);
}
pub fn packusdw(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x2B, dst, src);
}

pub fn pmovsxbw(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x20, dst, src);
}
pub fn pmovsxwd(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x23, dst, src);
}
pub fn pmovsxdq(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x25, dst, src);
}
pub fn pmovzxbw(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x30, dst, src);
}
pub fn pmovzxwd(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x33, dst, src);
}
pub fn pmovzxdq(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x35, dst, src);
}

pub fn pmovExtendLoadSIB(code: *CodeBuffer, op_byte: u8, dst: Xmm, base: Reg, index: Reg, disp: i32) !void {
    try emitSse38LoadSIB(code, op_byte, dst, base, index, disp);
}

pub fn pmovExtendLoadMem(code: *CodeBuffer, op_byte: u8, dst: Xmm, base: Reg, disp: i32) !void {
    try emitSse38LoadMem(code, op_byte, dst, base, disp);
}

// ── Integer vector arithmetic & comparisons ───────────────────────────

pub fn paddb(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xFC, dst, src);
}
pub fn paddw(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xFD, dst, src);
}
pub fn paddd(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xFE, dst, src);
}
pub fn paddq(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xD4, dst, src);
}

pub fn psubb(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xF8, dst, src);
}
pub fn psubw(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xF9, dst, src);
}
pub fn psubd(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xFA, dst, src);
}
pub fn psubq(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xFB, dst, src);
}

pub fn paddsb(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xEC, dst, src);
}
pub fn paddsw(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xED, dst, src);
}
pub fn paddusb(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xDC, dst, src);
}
pub fn paddusw(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xDD, dst, src);
}

pub fn psubsb(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xE8, dst, src);
}
pub fn psubsw(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xE9, dst, src);
}
pub fn psubusb(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xD8, dst, src);
}
pub fn psubusw(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xD9, dst, src);
}

pub fn pmullw(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xD5, dst, src);
}
pub fn pmulld(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x40, dst, src);
}
pub fn pmuldq(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x28, dst, src);
}
pub fn pmuludq(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xF4, dst, src);
}
pub fn pmaddwd(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xF5, dst, src);
}
pub fn pmaddubsw(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x04, dst, src);
}
pub fn pmulhrsw(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x0B, dst, src);
}

pub fn pabsb(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x1C, dst, src);
}
pub fn pabsw(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x1D, dst, src);
}
pub fn pabsd(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x1E, dst, src);
}

pub fn pavgb(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xE0, dst, src);
}
pub fn pavgw(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xE3, dst, src);
}

pub fn pminsb(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x38, dst, src);
}
pub fn pminub(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xDA, dst, src);
}
pub fn pmaxsb(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x3C, dst, src);
}
pub fn pmaxub(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xDE, dst, src);
}

pub fn pminsw(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xEA, dst, src);
}
pub fn pminuw(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x3A, dst, src);
}
pub fn pmaxsw(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xEE, dst, src);
}
pub fn pmaxuw(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x3E, dst, src);
}

pub fn pminsd(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x39, dst, src);
}
pub fn pminud(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x3B, dst, src);
}
pub fn pmaxsd(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x3D, dst, src);
}
pub fn pmaxud(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x3F, dst, src);
}

pub fn pcmpeqb(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0x74, dst, src);
}
pub fn pcmpeqw(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0x75, dst, src);
}
pub fn pcmpeqd(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0x76, dst, src);
}
pub fn pcmpeqq(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x29, dst, src);
}

pub fn pcmpgtb(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0x64, dst, src);
}
pub fn pcmpgtw(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0x65, dst, src);
}
pub fn pcmpgtd(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0x66, dst, src);
}
pub fn pcmpgtq(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse38RR(code, 0x37, dst, src);
}

// ── Shifts (register XMM count and immediate) ─────────────────────────

pub fn psllw(code: *CodeBuffer, dst: Xmm, cnt: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xF1, dst, cnt);
}
pub fn pslld(code: *CodeBuffer, dst: Xmm, cnt: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xF2, dst, cnt);
}
pub fn psllq(code: *CodeBuffer, dst: Xmm, cnt: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xF3, dst, cnt);
}
pub fn psraw(code: *CodeBuffer, dst: Xmm, cnt: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xE1, dst, cnt);
}
pub fn psrad(code: *CodeBuffer, dst: Xmm, cnt: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xE2, dst, cnt);
}
pub fn psrlw(code: *CodeBuffer, dst: Xmm, cnt: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xD1, dst, cnt);
}
pub fn psrld(code: *CodeBuffer, dst: Xmm, cnt: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xD2, dst, cnt);
}
pub fn psrlq(code: *CodeBuffer, dst: Xmm, cnt: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xD3, dst, cnt);
}

pub fn psllwImm(code: *CodeBuffer, dst: Xmm, imm: u8) !void {
    try emitShiftImm(code, 0x71, 6, dst, imm);
}
pub fn psrlwImm(code: *CodeBuffer, dst: Xmm, imm: u8) !void {
    try emitShiftImm(code, 0x71, 2, dst, imm);
}
pub fn psrawImm(code: *CodeBuffer, dst: Xmm, imm: u8) !void {
    try emitShiftImm(code, 0x71, 4, dst, imm);
}
pub fn pslldImm(code: *CodeBuffer, dst: Xmm, imm: u8) !void {
    try emitShiftImm(code, 0x72, 6, dst, imm);
}
pub fn psrldImm(code: *CodeBuffer, dst: Xmm, imm: u8) !void {
    try emitShiftImm(code, 0x72, 2, dst, imm);
}
pub fn psradImm(code: *CodeBuffer, dst: Xmm, imm: u8) !void {
    try emitShiftImm(code, 0x72, 4, dst, imm);
}
pub fn psllqImm(code: *CodeBuffer, dst: Xmm, imm: u8) !void {
    try emitShiftImm(code, 0x73, 6, dst, imm);
}
pub fn psrlqImm(code: *CodeBuffer, dst: Xmm, imm: u8) !void {
    try emitShiftImm(code, 0x73, 2, dst, imm);
}
pub fn pslldqImm(code: *CodeBuffer, dst: Xmm, imm: u8) !void {
    try emitShiftImm(code, 0x73, 7, dst, imm);
}
pub fn psrldqImm(code: *CodeBuffer, dst: Xmm, imm: u8) !void {
    try emitShiftImm(code, 0x73, 3, dst, imm);
}

// ── Packed float ops & conversions ────────────────────────────────────

pub fn sqrtps(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, null, 0x51, dst, src);
}
pub fn sqrtpd(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0x51, dst, src);
}
pub fn addps(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, null, 0x58, dst, src);
}
pub fn addpd(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0x58, dst, src);
}
pub fn mulps(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, null, 0x59, dst, src);
}
pub fn mulpd(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0x59, dst, src);
}
pub fn subps(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, null, 0x5C, dst, src);
}
pub fn subpd(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0x5C, dst, src);
}
pub fn minps(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, null, 0x5D, dst, src);
}
pub fn minpd(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0x5D, dst, src);
}
pub fn divps(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, null, 0x5E, dst, src);
}
pub fn divpd(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0x5E, dst, src);
}
pub fn maxps(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, null, 0x5F, dst, src);
}
pub fn maxpd(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0x5F, dst, src);
}

pub fn cmpps(code: *CodeBuffer, dst: Xmm, src: Xmm, imm: u8) !void {
    try emitSse2RRI(code, null, 0xC2, dst, src, imm);
}
pub fn cmppd(code: *CodeBuffer, dst: Xmm, src: Xmm, imm: u8) !void {
    try emitSse2RRI(code, 0x66, 0xC2, dst, src, imm);
}
pub fn roundps(code: *CodeBuffer, dst: Xmm, src: Xmm, imm: u8) !void {
    try emitSse3ARRI(code, 0x08, dst, src, imm);
}
pub fn roundpd(code: *CodeBuffer, dst: Xmm, src: Xmm, imm: u8) !void {
    try emitSse3ARRI(code, 0x09, dst, src, imm);
}

pub fn cvtps2pd(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, null, 0x5A, dst, src);
}
pub fn cvtpd2ps(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0x5A, dst, src);
}
pub fn cvtdq2ps(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, null, 0x5B, dst, src);
}
pub fn cvttps2dq(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0xF3, 0x5B, dst, src);
}
pub fn cvtdq2pd(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0xF3, 0xE6, dst, src);
}
pub fn cvttpd2dq(code: *CodeBuffer, dst: Xmm, src: Xmm) !void {
    try emitSse2RR(code, 0x66, 0xE6, dst, src);
}

// ── Materialization helpers ───────────────────────────────────────────

/// Load an arbitrary 128-bit immediate into `dst` using GPR scratch `tmp_gpr`.
pub fn emitV128Const(code: *CodeBuffer, dst: Xmm, val: u128, tmp_gpr: Reg) !void {
    if (val == 0) {
        try pxor(code, dst, dst);
        return;
    }
    if (val == ~@as(u128, 0)) {
        try pcmpeqd(code, dst, dst);
        return;
    }
    const lo: u64 = @truncate(val);
    const hi: u64 = @truncate(val >> 64);
    try code.movRegImm64(tmp_gpr, lo);
    try movqFromGpr(code, dst, tmp_gpr);
    if (hi == lo) {
        try punpcklqdq(code, dst, dst);
    } else if (hi != 0) {
        try code.movRegImm64(tmp_gpr, hi);
        try pinsrq(code, dst, tmp_gpr, 1);
    }
}

/// Broadcast a 32-bit immediate into all 4 lanes of `dst`.
pub fn emitSplatU32(code: *CodeBuffer, dst: Xmm, val: u32, tmp_gpr: Reg) !void {
    try code.movRegImm32_32(tmp_gpr, val);
    try movdFromGpr(code, dst, tmp_gpr);
    try pshufd(code, dst, dst, 0x00);
}

/// Broadcast a 64-bit immediate into both lanes of `dst`.
pub fn emitSplatU64(code: *CodeBuffer, dst: Xmm, val: u64, tmp_gpr: Reg) !void {
    try code.movRegImm64(tmp_gpr, val);
    try movqFromGpr(code, dst, tmp_gpr);
    try punpcklqdq(code, dst, dst);
}

test "simd_emit: key SSE2/SSSE3/SSE4.1/SSE4.2 encodings" {
    var code = CodeBuffer.init(std.testing.allocator);
    defer code.deinit();

    try movdquLoad(&code, .xmm8, .rbp, -32);
    try std.testing.expectEqualSlices(u8, &.{ 0xF3, 0x44, 0x0F, 0x6F, 0x45, 0xE0 }, code.bytes.items);

    code.bytes.clearRetainingCapacity();
    code.frame_depth = 48;
    try movdquLoad(&code, .xmm8, .rbp, -32); // [rsp + 16]
    try std.testing.expectEqualSlices(u8, &.{ 0xF3, 0x44, 0x0F, 0x6F, 0x44, 0x24, 0x10 }, code.bytes.items);

    code.bytes.clearRetainingCapacity();
    try pcmpgtq(&code, .xmm13, .xmm14);
    try std.testing.expectEqualSlices(u8, &.{ 0x66, 0x45, 0x0F, 0x38, 0x37, 0xEE }, code.bytes.items);

    code.bytes.clearRetainingCapacity();
    try roundps(&code, .xmm2, .xmm15, 0x09);
    try std.testing.expectEqualSlices(u8, &.{ 0x66, 0x41, 0x0F, 0x3A, 0x08, 0xD7, 0x09 }, code.bytes.items);

    code.bytes.clearRetainingCapacity();
    try pextrd(&code, .r10, .xmm13, 3);
    try std.testing.expectEqualSlices(u8, &.{ 0x66, 0x45, 0x0F, 0x3A, 0x16, 0xEA, 0x03 }, code.bytes.items);

    // Ensure REX=0x40 is emitted when sign-extending low byte of rsi (sil, not dh).
    code.bytes.clearRetainingCapacity();
    try movsxByteTo32(&code, .rax, .rsi);
    try std.testing.expectEqualSlices(u8, &.{ 0x40, 0x0F, 0xBE, 0xC6 }, code.bytes.items);
}
