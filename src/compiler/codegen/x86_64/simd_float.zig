//! x86-64 SIMD-128 floating-point vector ops, float<->int conversions,
//! and all 20 WebAssembly Relaxed-SIMD opcodes (#1143).
//!
//! Targets x86-64-v2 baseline (SSE2 + SSSE3 + SSE4.1 + SSE4.2).

const std = @import("std");
const ir = @import("../../ir/ir.zig");
const regalloc = @import("../../ir/regalloc.zig");
const emit = @import("emit.zig");
const se = @import("simd_emit.zig");
const abi = @import("simd_abi.zig");

const Xmm = se.Xmm;

// ── Float Unary (abs, neg, sqrt, ceil, floor, trunc, nearest) ─────────

pub fn emitF32x4UnOp(code: *emit.CodeBuffer, inst: ir.Inst, un: ir.Inst.F32x4UnOp, v128_alloc: *const regalloc.AllocResult) !void {
    const dest = inst.dest orelse return;
    switch (un.op) {
        .abs => {
            const src_x = try abi.useV128(code, v128_alloc, un.vector, abi.v128_tmp0);
            const dr = abi.destV128(v128_alloc, dest, abi.v128_tmp0);
            try se.emitSplatU32(code, abi.v128_tmp1, 0x7FFF_FFFF, .r10);
            try se.movdqa(code, dr, src_x);
            try se.pand(code, dr, abi.v128_tmp1);
            try abi.writeDefV128(code, v128_alloc, dest, dr);
        },
        .neg => {
            const src_x = try abi.useV128(code, v128_alloc, un.vector, abi.v128_tmp0);
            const dr = abi.destV128(v128_alloc, dest, abi.v128_tmp0);
            try se.emitSplatU32(code, abi.v128_tmp1, 0x8000_0000, .r10);
            try se.movdqa(code, dr, src_x);
            try se.pxor(code, dr, abi.v128_tmp1);
            try abi.writeDefV128(code, v128_alloc, dest, dr);
        },
        .sqrt => try abi.emitUnaryOp(code, v128_alloc, dest, un.vector, se.sqrtps),
        .nearest, .floor, .ceil, .trunc => {
            const imm: u8 = switch (un.op) {
                .nearest => 0x08,
                .floor => 0x09,
                .ceil => 0x0A,
                .trunc => 0x0B,
                else => unreachable,
            };
            const src_x = try abi.useV128(code, v128_alloc, un.vector, abi.v128_tmp0);
            try se.roundps(code, abi.v128_tmp0, src_x, imm);
            try se.movdqa(code, abi.v128_mask, abi.v128_tmp0);
            try se.cmpps(code, abi.v128_mask, abi.v128_tmp0, 3); // UNORD
            try se.emitSplatU32(code, abi.v128_tmp1, 0x7FC0_0000, .r10);
            try se.blendvps(code, abi.v128_tmp0, abi.v128_tmp1);
            try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
        },
    }
}

pub fn emitF64x2UnOp(code: *emit.CodeBuffer, inst: ir.Inst, un: ir.Inst.F64x2UnOp, v128_alloc: *const regalloc.AllocResult) !void {
    const dest = inst.dest orelse return;
    switch (un.op) {
        .abs => {
            const src_x = try abi.useV128(code, v128_alloc, un.vector, abi.v128_tmp0);
            const dr = abi.destV128(v128_alloc, dest, abi.v128_tmp0);
            try se.emitSplatU64(code, abi.v128_tmp1, 0x7FFF_FFFF_FFFF_FFFF, .r10);
            try se.movdqa(code, dr, src_x);
            try se.pand(code, dr, abi.v128_tmp1);
            try abi.writeDefV128(code, v128_alloc, dest, dr);
        },
        .neg => {
            const src_x = try abi.useV128(code, v128_alloc, un.vector, abi.v128_tmp0);
            const dr = abi.destV128(v128_alloc, dest, abi.v128_tmp0);
            try se.emitSplatU64(code, abi.v128_tmp1, 0x8000_0000_0000_0000, .r10);
            try se.movdqa(code, dr, src_x);
            try se.pxor(code, dr, abi.v128_tmp1);
            try abi.writeDefV128(code, v128_alloc, dest, dr);
        },
        .sqrt => try abi.emitUnaryOp(code, v128_alloc, dest, un.vector, se.sqrtpd),
        .nearest, .floor, .ceil, .trunc => {
            const imm: u8 = switch (un.op) {
                .nearest => 0x08,
                .floor => 0x09,
                .ceil => 0x0A,
                .trunc => 0x0B,
                else => unreachable,
            };
            const src_x = try abi.useV128(code, v128_alloc, un.vector, abi.v128_tmp0);
            try se.roundpd(code, abi.v128_tmp0, src_x, imm);
            try se.movdqa(code, abi.v128_mask, abi.v128_tmp0);
            try se.cmppd(code, abi.v128_mask, abi.v128_tmp0, 3); // UNORD
            try se.emitSplatU64(code, abi.v128_tmp1, 0x7FF8_0000_0000_0000, .r10);
            try se.blendvpd(code, abi.v128_tmp0, abi.v128_tmp1);
            try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
        },
    }
}

// ── Float Binary (arith, IEEE min/max, pmin/pmax, comparisons) ────────

fn emitFloatMinMax(
    code: *emit.CodeBuffer,
    v128_alloc: *const regalloc.AllocResult,
    dest: ir.VReg,
    lhs: ir.VReg,
    rhs: ir.VReg,
    is_f64: bool,
    is_max: bool,
) !void {
    const a_x = try abi.useV128(code, v128_alloc, lhs, abi.v128_tmp2);
    const b_x = if (rhs == lhs) a_x else try abi.useV128(code, v128_alloc, rhs, abi.v128_tmp3);

    // Combine min(a,b) and min(b,a) with OR (for min: -0.0 wins over +0.0)
    // or AND (for max: +0.0 wins over -0.0), then blend in add(a,b) on NaN lanes
    // so both signaling and payload NaNs obey Wasm quiet-NaN propagation rules.
    try se.movdqa(code, abi.v128_tmp0, a_x);
    try se.movdqa(code, abi.v128_tmp1, b_x);
    if (is_f64) {
        if (is_max) {
            try se.maxpd(code, abi.v128_tmp0, b_x);
            try se.maxpd(code, abi.v128_tmp1, a_x);
            try se.pand(code, abi.v128_tmp0, abi.v128_tmp1);
        } else {
            try se.minpd(code, abi.v128_tmp0, b_x);
            try se.minpd(code, abi.v128_tmp1, a_x);
            try se.por(code, abi.v128_tmp0, abi.v128_tmp1);
        }
        try se.movdqa(code, abi.v128_mask, a_x);
        try se.cmppd(code, abi.v128_mask, b_x, 3); // UNORD
        try se.emitSplatU64(code, abi.v128_tmp1, 0x7FF8_0000_0000_0000, .r10);
        try se.blendvpd(code, abi.v128_tmp0, abi.v128_tmp1);
    } else {
        if (is_max) {
            try se.maxps(code, abi.v128_tmp0, b_x);
            try se.maxps(code, abi.v128_tmp1, a_x);
            try se.pand(code, abi.v128_tmp0, abi.v128_tmp1);
        } else {
            try se.minps(code, abi.v128_tmp0, b_x);
            try se.minps(code, abi.v128_tmp1, a_x);
            try se.por(code, abi.v128_tmp0, abi.v128_tmp1);
        }
        try se.movdqa(code, abi.v128_mask, a_x);
        try se.cmpps(code, abi.v128_mask, b_x, 3); // UNORD
        try se.emitSplatU32(code, abi.v128_tmp1, 0x7FC0_0000, .r10);
        try se.blendvps(code, abi.v128_tmp0, abi.v128_tmp1);
    }
    try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
}

fn emitFloatCmp(
    code: *emit.CodeBuffer,
    v128_alloc: *const regalloc.AllocResult,
    dest: ir.VReg,
    lhs: ir.VReg,
    rhs: ir.VReg,
    is_f64: bool,
    imm: u8,
) !void {
    const dr = abi.destV128(v128_alloc, dest, abi.v128_tmp0);
    const rhs_home = abi.xmmOf(v128_alloc, rhs);
    if (rhs_home != null and rhs_home.? == dr and lhs != rhs) {
        const lhs_x = try abi.useV128(code, v128_alloc, lhs, abi.v128_tmp0);
        try se.movdqa(code, abi.v128_tmp0, lhs_x);
        if (is_f64) try se.cmppd(code, abi.v128_tmp0, rhs_home.?, imm) else try se.cmpps(code, abi.v128_tmp0, rhs_home.?, imm);
        try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
        return;
    }
    const lhs_x = try abi.useV128(code, v128_alloc, lhs, dr);
    try se.movdqa(code, dr, lhs_x);
    const rhs_x = if (rhs == lhs) dr else try abi.useV128(code, v128_alloc, rhs, abi.v128_tmp1);
    if (is_f64) try se.cmppd(code, dr, rhs_x, imm) else try se.cmpps(code, dr, rhs_x, imm);
    try abi.writeDefV128(code, v128_alloc, dest, dr);
}

pub fn emitF32x4BinOp(code: *emit.CodeBuffer, inst: ir.Inst, bin: ir.Inst.F32x4BinOp, v128_alloc: *const regalloc.AllocResult) !void {
    const dest = inst.dest orelse return;
    switch (bin.op) {
        .add => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.addps),
        .sub => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.subps),
        .mul => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.mulps),
        .div => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.divps),
        .min => try emitFloatMinMax(code, v128_alloc, dest, bin.lhs, bin.rhs, false, false),
        .max => try emitFloatMinMax(code, v128_alloc, dest, bin.lhs, bin.rhs, false, true),
        // Wasm pmin(a,b) = (b < a) ? b : a == x86 MINPS(b, a); pmax(a,b) = (a < b) ? b : a == x86 MAXPS(b, a).
        .pmin => try abi.emitTwoAddrSwapped(code, v128_alloc, dest, bin.lhs, bin.rhs, se.minps),
        .pmax => try abi.emitTwoAddrSwapped(code, v128_alloc, dest, bin.lhs, bin.rhs, se.maxps),
        .eq => try emitFloatCmp(code, v128_alloc, dest, bin.lhs, bin.rhs, false, 0),
        .lt => try emitFloatCmp(code, v128_alloc, dest, bin.lhs, bin.rhs, false, 1),
        .le => try emitFloatCmp(code, v128_alloc, dest, bin.lhs, bin.rhs, false, 2),
        .ne => try emitFloatCmp(code, v128_alloc, dest, bin.lhs, bin.rhs, false, 4),
        .gt => try emitFloatCmp(code, v128_alloc, dest, bin.rhs, bin.lhs, false, 1),
        .ge => try emitFloatCmp(code, v128_alloc, dest, bin.rhs, bin.lhs, false, 2),
    }
}

pub fn emitF64x2BinOp(code: *emit.CodeBuffer, inst: ir.Inst, bin: ir.Inst.F64x2BinOp, v128_alloc: *const regalloc.AllocResult) !void {
    const dest = inst.dest orelse return;
    switch (bin.op) {
        .add => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.addpd),
        .sub => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.subpd),
        .mul => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.mulpd),
        .div => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.divpd),
        .min => try emitFloatMinMax(code, v128_alloc, dest, bin.lhs, bin.rhs, true, false),
        .max => try emitFloatMinMax(code, v128_alloc, dest, bin.lhs, bin.rhs, true, true),
        .pmin => try abi.emitTwoAddrSwapped(code, v128_alloc, dest, bin.lhs, bin.rhs, se.minpd),
        .pmax => try abi.emitTwoAddrSwapped(code, v128_alloc, dest, bin.lhs, bin.rhs, se.maxpd),
        .eq => try emitFloatCmp(code, v128_alloc, dest, bin.lhs, bin.rhs, true, 0),
        .lt => try emitFloatCmp(code, v128_alloc, dest, bin.lhs, bin.rhs, true, 1),
        .le => try emitFloatCmp(code, v128_alloc, dest, bin.lhs, bin.rhs, true, 2),
        .ne => try emitFloatCmp(code, v128_alloc, dest, bin.lhs, bin.rhs, true, 4),
        .gt => try emitFloatCmp(code, v128_alloc, dest, bin.rhs, bin.lhs, true, 1),
        .ge => try emitFloatCmp(code, v128_alloc, dest, bin.rhs, bin.lhs, true, 2),
    }
}

// ── Float <-> Int & Precision Conversions ─────────────────────────────

pub fn emitF32x4ConvertI32x4(
    code: *emit.CodeBuffer,
    inst: ir.Inst,
    op: ir.Inst.SimdIntToFloatConvert,
    v128_alloc: *const regalloc.AllocResult,
) !void {
    const dest = inst.dest orelse return;
    if (op.sign == .signed) {
        try abi.emitUnaryOp(code, v128_alloc, dest, op.vector, se.cvtdq2ps);
        return;
    }
    // u32 -> f32 without double rounding: split into exact 16-bit halves,
    // scale hi_16 by 2^16 (exact), then add lo_16 (single IEEE rounding).
    const src_x = try abi.useV128(code, v128_alloc, op.vector, abi.v128_tmp0);
    try se.movdqa(code, abi.v128_tmp1, src_x);
    try se.psrldImm(code, abi.v128_tmp1, 16);
    try se.emitSplatU32(code, abi.v128_tmp2, 0x0000_FFFF, .r10);
    try se.movdqa(code, abi.v128_tmp0, src_x);
    try se.pand(code, abi.v128_tmp0, abi.v128_tmp2);
    try se.cvtdq2ps(code, abi.v128_tmp1, abi.v128_tmp1);
    try se.emitSplatU32(code, abi.v128_tmp2, 0x4780_0000, .r10); // 65536.0f
    try se.mulps(code, abi.v128_tmp1, abi.v128_tmp2);
    try se.cvtdq2ps(code, abi.v128_tmp0, abi.v128_tmp0);
    try se.addps(code, abi.v128_tmp0, abi.v128_tmp1);
    try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
}

pub fn emitF64x2ConvertLowI32x4(
    code: *emit.CodeBuffer,
    inst: ir.Inst,
    op: ir.Inst.SimdIntToFloatConvert,
    v128_alloc: *const regalloc.AllocResult,
) !void {
    const dest = inst.dest orelse return;
    if (op.sign == .signed) {
        try abi.emitUnaryOp(code, v128_alloc, dest, op.vector, se.cvtdq2pd);
        return;
    }
    // u32 -> f64: build (2^52 + u32) directly in IEEE f64 bits, then subtract 2^52.
    const src_x = try abi.useV128(code, v128_alloc, op.vector, abi.v128_tmp0);
    try se.movdqa(code, abi.v128_tmp0, src_x);
    try se.emitSplatU32(code, abi.v128_tmp1, 0x4330_0000, .r10);
    try se.punpckldq(code, abi.v128_tmp0, abi.v128_tmp1);
    try se.emitSplatU64(code, abi.v128_tmp1, 0x4330_0000_0000_0000, .r10);
    try se.subpd(code, abi.v128_tmp0, abi.v128_tmp1);
    try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
}

pub fn emitF32x4DemoteF64x2Zero(
    code: *emit.CodeBuffer,
    inst: ir.Inst,
    op: ir.Inst.SimdFloatPrecisionConvert,
    v128_alloc: *const regalloc.AllocResult,
) !void {
    const dest = inst.dest orelse return;
    try abi.emitUnaryOp(code, v128_alloc, dest, op.vector, se.cvtpd2ps);
}

pub fn emitF64x2PromoteLowF32x4(
    code: *emit.CodeBuffer,
    inst: ir.Inst,
    op: ir.Inst.SimdFloatPrecisionConvert,
    v128_alloc: *const regalloc.AllocResult,
) !void {
    const dest = inst.dest orelse return;
    try abi.emitUnaryOp(code, v128_alloc, dest, op.vector, se.cvtps2pd);
}

fn emitTruncSatF32x4S(code: *emit.CodeBuffer, dest: ir.VReg, vector: ir.VReg, v128_alloc: *const regalloc.AllocResult) !void {
    const src_x = try abi.useV128(code, v128_alloc, vector, abi.v128_tmp0);
    try se.movdqa(code, abi.v128_tmp1, src_x);
    try se.cmpps(code, abi.v128_tmp1, src_x, 0); // EQ: 0 on NaN, all-1s otherwise
    try se.movdqa(code, abi.v128_tmp0, src_x);
    try se.pand(code, abi.v128_tmp0, abi.v128_tmp1); // NaN -> +0.0

    // Lanes >= 2^31 produce 0x8000_0000 from CVTTPS2DQ; XOR with all-1s flips to 0x7FFF_FFFF.
    try se.emitSplatU32(code, abi.v128_tmp2, 0x4F00_0000, .r10); // 2^31
    try se.cmpps(code, abi.v128_tmp2, abi.v128_tmp0, 2); // LE: 2^31 <= tmp0
    try se.cvttps2dq(code, abi.v128_tmp0, abi.v128_tmp0);
    try se.pxor(code, abi.v128_tmp0, abi.v128_tmp2);
    try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
}

fn emitTruncSatF32x4U(code: *emit.CodeBuffer, dest: ir.VReg, vector: ir.VReg, v128_alloc: *const regalloc.AllocResult) !void {
    const src_x = try abi.useV128(code, v128_alloc, vector, abi.v128_tmp0);
    try se.movdqa(code, abi.v128_tmp0, src_x);
    try se.pxor(code, abi.v128_tmp1, abi.v128_tmp1);
    try se.maxps(code, abi.v128_tmp0, abi.v128_tmp1); // NaN and <= 0.0 -> +0.0

    try se.emitSplatU32(code, abi.v128_tmp1, 0x4F00_0000, .r10); // 2^31
    try se.movdqa(code, abi.v128_tmp2, abi.v128_tmp1);
    try se.cmpps(code, abi.v128_tmp2, abi.v128_tmp0, 2); // 2^31 <= tmp0
    try se.movdqa(code, abi.v128_tmp3, abi.v128_tmp1);
    try se.pand(code, abi.v128_tmp3, abi.v128_tmp2);
    try se.movdqa(code, abi.v128_mask, abi.v128_tmp0); // save clamped x for >= 2^32 test
    try se.subps(code, abi.v128_tmp0, abi.v128_tmp3);
    try se.cvttps2dq(code, abi.v128_tmp0, abi.v128_tmp0);
    try se.emitSplatU32(code, abi.v128_tmp1, 0x8000_0000, .r10);
    try se.pand(code, abi.v128_tmp2, abi.v128_tmp1);
    try se.pxor(code, abi.v128_tmp0, abi.v128_tmp2);
    try se.emitSplatU32(code, abi.v128_tmp1, 0x4F80_0000, .r10); // 2^32
    try se.cmpps(code, abi.v128_tmp1, abi.v128_mask, 2); // 2^32 <= x
    try se.por(code, abi.v128_tmp0, abi.v128_tmp1);
    try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
}

fn emitTruncSatF64x2SZero(code: *emit.CodeBuffer, dest: ir.VReg, vector: ir.VReg, v128_alloc: *const regalloc.AllocResult) !void {
    const src_x = try abi.useV128(code, v128_alloc, vector, abi.v128_tmp0);
    try se.movdqa(code, abi.v128_tmp1, src_x);
    try se.cmppd(code, abi.v128_tmp1, src_x, 0); // 0 on NaN
    try se.movdqa(code, abi.v128_tmp0, src_x);
    try se.pand(code, abi.v128_tmp0, abi.v128_tmp1); // NaN -> +0.0
    // Clamp upper bound to i32.MAX (2147483647.0); CVTTPD2DQ saturates < -2^31 to i32.MIN and zeroes high 64 bits.
    try se.emitSplatU64(code, abi.v128_tmp1, 0x41DF_FFFF_FFC0_0000, .r10);
    try se.minpd(code, abi.v128_tmp0, abi.v128_tmp1);
    try se.cvttpd2dq(code, abi.v128_tmp0, abi.v128_tmp0);
    try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
}

fn emitTruncSatF64x2UZero(code: *emit.CodeBuffer, dest: ir.VReg, vector: ir.VReg, v128_alloc: *const regalloc.AllocResult) !void {
    const src_x = try abi.useV128(code, v128_alloc, vector, abi.v128_tmp0);
    try se.movdqa(code, abi.v128_tmp0, src_x);
    try se.pxor(code, abi.v128_tmp1, abi.v128_tmp1);
    try se.maxpd(code, abi.v128_tmp0, abi.v128_tmp1); // NaN and <= 0.0 -> +0.0
    try se.emitSplatU64(code, abi.v128_tmp1, 0x41EF_FFFF_FFE0_0000, .r10); // 4294967295.0 (u32.MAX)
    try se.minpd(code, abi.v128_tmp0, abi.v128_tmp1);
    try se.roundpd(code, abi.v128_tmp0, abi.v128_tmp0, 0x0B); // trunc toward 0
    try se.emitSplatU64(code, abi.v128_tmp1, 0x4330_0000_0000_0000, .r10); // 2^52
    try se.addpd(code, abi.v128_tmp0, abi.v128_tmp1); // low 32 bits of each f64 lane == exact u32
    try se.pshufd(code, abi.v128_tmp0, abi.v128_tmp0, 0x08); // pack dwords [0, 2] into low 64 bits
    try se.movqReg(code, abi.v128_tmp0, abi.v128_tmp0); // zero high 64 bits
    try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
}

pub fn emitI32x4TruncSat(
    code: *emit.CodeBuffer,
    inst: ir.Inst,
    op: ir.Inst.SimdFloatToIntTruncSat,
    v128_alloc: *const regalloc.AllocResult,
) !void {
    const dest = inst.dest orelse return;
    switch (op.src_width) {
        .f32x4 => if (op.sign == .signed)
            try emitTruncSatF32x4S(code, dest, op.vector, v128_alloc)
        else
            try emitTruncSatF32x4U(code, dest, op.vector, v128_alloc),
        .f64x2 => if (op.sign == .signed)
            try emitTruncSatF64x2SZero(code, dest, op.vector, v128_alloc)
        else
            try emitTruncSatF64x2UZero(code, dest, op.vector, v128_alloc),
    }
}

// ── Relaxed-SIMD (all 20 opcodes: 0x100..0x113) ───────────────────────

pub fn emitSimdRelaxedUnary(
    code: *emit.CodeBuffer,
    inst: ir.Inst,
    op: ir.Inst.SimdRelaxedUnary,
    v128_alloc: *const regalloc.AllocResult,
) !void {
    const dest = inst.dest orelse return;
    switch (op.op) {
        .i32x4_trunc_f32x4_s => try emitTruncSatF32x4S(code, dest, op.vector, v128_alloc),
        .i32x4_trunc_f32x4_u => try emitTruncSatF32x4U(code, dest, op.vector, v128_alloc),
        .i32x4_trunc_f64x2_s_zero => try emitTruncSatF64x2SZero(code, dest, op.vector, v128_alloc),
        .i32x4_trunc_f64x2_u_zero => try emitTruncSatF64x2UZero(code, dest, op.vector, v128_alloc),
    }
}

pub fn emitSimdRelaxedBinary(
    code: *emit.CodeBuffer,
    inst: ir.Inst,
    op: ir.Inst.SimdRelaxedBinary,
    v128_alloc: *const regalloc.AllocResult,
) !void {
    const dest = inst.dest orelse return;
    switch (op.op) {
        .i8x16_swizzle => try abi.emitTwoAddr(code, v128_alloc, dest, op.lhs, op.rhs, se.pshufb),
        .f32x4_min => try abi.emitTwoAddrSwapped(code, v128_alloc, dest, op.lhs, op.rhs, se.minps),
        .f32x4_max => try abi.emitTwoAddrSwapped(code, v128_alloc, dest, op.lhs, op.rhs, se.maxps),
        .f64x2_min => try abi.emitTwoAddrSwapped(code, v128_alloc, dest, op.lhs, op.rhs, se.minpd),
        .f64x2_max => try abi.emitTwoAddrSwapped(code, v128_alloc, dest, op.lhs, op.rhs, se.maxpd),
        .i16x8_q15mulr_s => try abi.emitTwoAddr(code, v128_alloc, dest, op.lhs, op.rhs, se.pmulhrsw),
        // PMADDUBSW(u8_dst, i8_src): rhs is i7x16 (unsigned on x86), lhs is signed i8x16.
        .i16x8_dot_i8x16_i7x16_s => try abi.emitTwoAddrSwapped(code, v128_alloc, dest, op.lhs, op.rhs, se.pmaddubsw),
    }
}

pub fn emitSimdRelaxedTernary(
    code: *emit.CodeBuffer,
    inst: ir.Inst,
    op: ir.Inst.SimdRelaxedTernary,
    v128_alloc: *const regalloc.AllocResult,
) !void {
    const dest = inst.dest orelse return;
    switch (op.op) {
        .f32x4_madd => {
            const a_x = try abi.useV128(code, v128_alloc, op.a, abi.v128_tmp0);
            try se.movdqa(code, abi.v128_tmp0, a_x);
            const b_x = if (op.b == op.a) abi.v128_tmp0 else try abi.useV128(code, v128_alloc, op.b, abi.v128_tmp1);
            try se.mulps(code, abi.v128_tmp0, b_x);
            const c_x = try abi.useV128(code, v128_alloc, op.c, abi.v128_tmp1);
            try se.addps(code, abi.v128_tmp0, c_x);
            try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
        },
        .f32x4_nmadd => {
            const a_x = try abi.useV128(code, v128_alloc, op.a, abi.v128_tmp0);
            try se.movdqa(code, abi.v128_tmp0, a_x);
            const b_x = if (op.b == op.a) abi.v128_tmp0 else try abi.useV128(code, v128_alloc, op.b, abi.v128_tmp1);
            try se.mulps(code, abi.v128_tmp0, b_x);
            const c_x = try abi.useV128(code, v128_alloc, op.c, abi.v128_tmp1);
            try se.movdqa(code, abi.v128_tmp1, c_x);
            try se.subps(code, abi.v128_tmp1, abi.v128_tmp0);
            try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp1);
        },
        .f64x2_madd => {
            const a_x = try abi.useV128(code, v128_alloc, op.a, abi.v128_tmp0);
            try se.movdqa(code, abi.v128_tmp0, a_x);
            const b_x = if (op.b == op.a) abi.v128_tmp0 else try abi.useV128(code, v128_alloc, op.b, abi.v128_tmp1);
            try se.mulpd(code, abi.v128_tmp0, b_x);
            const c_x = try abi.useV128(code, v128_alloc, op.c, abi.v128_tmp1);
            try se.addpd(code, abi.v128_tmp0, c_x);
            try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
        },
        .f64x2_nmadd => {
            const a_x = try abi.useV128(code, v128_alloc, op.a, abi.v128_tmp0);
            try se.movdqa(code, abi.v128_tmp0, a_x);
            const b_x = if (op.b == op.a) abi.v128_tmp0 else try abi.useV128(code, v128_alloc, op.b, abi.v128_tmp1);
            try se.mulpd(code, abi.v128_tmp0, b_x);
            const c_x = try abi.useV128(code, v128_alloc, op.c, abi.v128_tmp1);
            try se.movdqa(code, abi.v128_tmp1, c_x);
            try se.subpd(code, abi.v128_tmp1, abi.v128_tmp0);
            try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp1);
        },
        .i8x16_laneselect => {
            const m_x = try abi.useV128(code, v128_alloc, op.c, abi.v128_mask);
            try se.movdqa(code, abi.v128_mask, m_x);
            const b_x = try abi.useV128(code, v128_alloc, op.b, abi.v128_tmp0);
            try se.movdqa(code, abi.v128_tmp0, b_x);
            const a_x = try abi.useV128(code, v128_alloc, op.a, abi.v128_tmp1);
            try se.pblendvb(code, abi.v128_tmp0, a_x);
            try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
        },
        .i16x8_laneselect => {
            const a_x = try abi.useV128(code, v128_alloc, op.a, abi.v128_tmp0);
            try se.movdqa(code, abi.v128_tmp0, a_x);
            const m_x = try abi.useV128(code, v128_alloc, op.c, abi.v128_tmp2);
            try se.pand(code, abi.v128_tmp0, m_x);
            try se.movdqa(code, abi.v128_tmp1, m_x);
            const b_x = try abi.useV128(code, v128_alloc, op.b, abi.v128_tmp2);
            try se.pandn(code, abi.v128_tmp1, b_x);
            try se.por(code, abi.v128_tmp0, abi.v128_tmp1);
            try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
        },
        .i32x4_laneselect => {
            const m_x = try abi.useV128(code, v128_alloc, op.c, abi.v128_mask);
            try se.movdqa(code, abi.v128_mask, m_x);
            const b_x = try abi.useV128(code, v128_alloc, op.b, abi.v128_tmp0);
            try se.movdqa(code, abi.v128_tmp0, b_x);
            const a_x = try abi.useV128(code, v128_alloc, op.a, abi.v128_tmp1);
            try se.blendvps(code, abi.v128_tmp0, a_x);
            try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
        },
        .i64x2_laneselect => {
            const m_x = try abi.useV128(code, v128_alloc, op.c, abi.v128_mask);
            try se.movdqa(code, abi.v128_mask, m_x);
            const b_x = try abi.useV128(code, v128_alloc, op.b, abi.v128_tmp0);
            try se.movdqa(code, abi.v128_tmp0, b_x);
            const a_x = try abi.useV128(code, v128_alloc, op.a, abi.v128_tmp1);
            try se.blendvpd(code, abi.v128_tmp0, a_x);
            try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
        },
        .i32x4_dot_i8x16_i7x16_add_s => {
            const b_x = try abi.useV128(code, v128_alloc, op.b, abi.v128_tmp0);
            try se.movdqa(code, abi.v128_tmp0, b_x);
            const a_x = if (op.a == op.b) abi.v128_tmp0 else try abi.useV128(code, v128_alloc, op.a, abi.v128_tmp1);
            try se.pmaddubsw(code, abi.v128_tmp0, a_x);
            try se.emitSplatU32(code, abi.v128_tmp1, 0x0001_0001, .r10);
            try se.pmaddwd(code, abi.v128_tmp0, abi.v128_tmp1);
            const c_x = try abi.useV128(code, v128_alloc, op.c, abi.v128_tmp1);
            try se.paddd(code, abi.v128_tmp0, c_x);
            try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
        },
    }
}
