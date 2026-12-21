//! Additional AArch64 NEON SIMD-128 and Relaxed-SIMD emitters (#1143):
//!   - i64x2.mul
//!   - v128 select
//!   - all 20 WebAssembly Relaxed-SIMD opcodes (0x100..0x113)
//!
//! Uses only baseline ARMv8.0-A NEON instructions (no dotprod/i8mm required).
//! Scratch vector registers v0..v2 are reserved non-allocatable temporaries.

const std = @import("std");
const ir = @import("../../ir/ir.zig");
const emit = @import("emit.zig");

pub const v128_tmp0: u5 = 0;
pub const v128_tmp1: u5 = 1;
pub const v128_tmp2: u5 = 2;

/// ADDP Vd.8H, Vn.8H, Vm.8H — pairwise add 16-bit halfwords (baseline ARMv8.0 NEON).
pub fn addp8h(code: *emit.CodeBuffer, vd: u5, vn: u5, vm: u5) !void {
    try code.emit32(0x4E60BC00 |
        (@as(u32, vm) << 16) |
        (@as(u32, vn) << 5) |
        vd);
}

/// Emit `i64x2.mul` into `dest_reg = lhs_reg * rhs_reg` (wrapping 64-bit lanes).
/// Safe when `dest_reg` aliases `lhs_reg` or `rhs_reg`: lane 0 is written after
/// lane 0 is extracted, and lane 1 of `lhs_reg`/`rhs_reg` remains intact until
/// lane 1 is extracted.
pub fn emitI64x2Mul(
    code: *emit.CodeBuffer,
    dest_reg: u5,
    lhs_reg: u5,
    rhs_reg: u5,
    tmp0: emit.Reg,
    tmp1: emit.Reg,
) !void {
    try code.umovXFromD(tmp0, lhs_reg, 0);
    try code.umovXFromD(tmp1, rhs_reg, 0);
    try code.mulRegReg(tmp0, tmp0, tmp1);
    try code.insDFromGp64(v128_tmp0, 0, tmp0);

    try code.umovXFromD(tmp0, lhs_reg, 1);
    try code.umovXFromD(tmp1, rhs_reg, 1);
    try code.mulRegReg(tmp0, tmp0, tmp1);
    try code.insDFromGp64(v128_tmp0, 1, tmp0);

    if (dest_reg != v128_tmp0) {
        try code.bitwise16b(.orr, dest_reg, v128_tmp0, v128_tmp0);
    }
}

/// Stage a 128-bit select mask in `v128_tmp0` from the current NZCV flags.
/// Must be called BEFORE any frame address materialization that could clobber `tmp0`.
pub fn emitV128SelectMask(
    code: *emit.CodeBuffer,
    cond: emit.Cond,
    tmp0: emit.Reg,
) !void {
    try code.cset(tmp0, cond);
    try code.subRegReg(tmp0, .xzr, tmp0);
    try code.dup2dFromGp64(v128_tmp0, tmp0);
}

/// Finish `v128` select using the mask in `v128_tmp0`.
/// Safe for any register aliasing between `dest_reg`, `true_reg`, and `false_reg`.
pub fn emitV128SelectFinish(
    code: *emit.CodeBuffer,
    dest_reg: u5,
    true_reg: u5,
    false_reg: u5,
) !void {
    try code.bsl16b(v128_tmp0, true_reg, false_reg);
    if (dest_reg != v128_tmp0) {
        try code.bitwise16b(.orr, dest_reg, v128_tmp0, v128_tmp0);
    }
}

/// Emit `simd_relaxed_unary` (`0x101..0x104`): saturating float→i32x4 truncations.
pub fn emitSimdRelaxedUnary(
    code: *emit.CodeBuffer,
    op: ir.Inst.SimdRelaxedUnaryOp,
    dest_reg: u5,
    src_reg: u5,
) !void {
    switch (op) {
        .i32x4_trunc_f32x4_s, .i32x4_trunc_f32x4_u => {
            try code.fcmeq4s(v128_tmp0, src_reg, src_reg);
            try code.bitwise16b(.@"and", v128_tmp1, src_reg, v128_tmp0);
            if (op == .i32x4_trunc_f32x4_s) {
                try code.fcvtzs4s(dest_reg, v128_tmp1);
            } else {
                try code.fcvtzu4s(dest_reg, v128_tmp1);
            }
        },
        .i32x4_trunc_f64x2_s_zero, .i32x4_trunc_f64x2_u_zero => {
            try code.fcmeq2d(v128_tmp0, src_reg, src_reg);
            try code.bitwise16b(.@"and", v128_tmp1, src_reg, v128_tmp0);
            if (op == .i32x4_trunc_f64x2_s_zero) {
                try code.fcvtzs2d(v128_tmp1, v128_tmp1);
                try code.movi2dZero(dest_reg);
                try code.sqxtn2s2d(dest_reg, v128_tmp1);
            } else {
                try code.fcvtzu2d(v128_tmp1, v128_tmp1);
                try code.movi2dZero(dest_reg);
                try code.uqxtn2s2d(dest_reg, v128_tmp1);
            }
        },
    }
}

/// Emit `simd_relaxed_binary` (`0x100`, `0x10D..0x112`).
pub fn emitSimdRelaxedBinary(
    code: *emit.CodeBuffer,
    op: ir.Inst.SimdRelaxedBinaryOp,
    dest_reg: u5,
    lhs_reg: u5,
    rhs_reg: u5,
) !void {
    switch (op) {
        .i8x16_swizzle => try code.tbl1_16b(dest_reg, lhs_reg, rhs_reg),
        .f32x4_min => try code.f32x4Op(.min, dest_reg, lhs_reg, rhs_reg),
        .f32x4_max => try code.f32x4Op(.max, dest_reg, lhs_reg, rhs_reg),
        .f64x2_min => try code.f64x2Op(.min, dest_reg, lhs_reg, rhs_reg),
        .f64x2_max => try code.f64x2Op(.max, dest_reg, lhs_reg, rhs_reg),
        .i16x8_q15mulr_s => try code.i16x8Op(.sqrdmulh, dest_reg, lhs_reg, rhs_reg),
        .i16x8_dot_i8x16_i7x16_s => {
            try code.smull8h8b(v128_tmp0, lhs_reg, rhs_reg);
            try code.smull2_8h16b(v128_tmp1, lhs_reg, rhs_reg);
            try addp8h(code, dest_reg, v128_tmp0, v128_tmp1);
        },
    }
}

/// Emit `simd_relaxed_ternary` (`0x105..0x10C`, `0x113`).
/// Stages through `v128_tmp0`/`v128_tmp1` so any aliasing between `dest_reg`
/// and `a_reg`/`b_reg`/`c_reg` is safe.
pub fn emitSimdRelaxedTernary(
    code: *emit.CodeBuffer,
    op: ir.Inst.SimdRelaxedTernaryOp,
    dest_reg: u5,
    a_reg: u5,
    b_reg: u5,
    c_reg: u5,
) !void {
    switch (op) {
        .f32x4_madd => {
            try code.bitwise16b(.orr, v128_tmp0, c_reg, c_reg);
            try code.fmla4s(false, v128_tmp0, a_reg, b_reg);
            if (dest_reg != v128_tmp0) try code.bitwise16b(.orr, dest_reg, v128_tmp0, v128_tmp0);
        },
        .f32x4_nmadd => {
            try code.bitwise16b(.orr, v128_tmp0, c_reg, c_reg);
            try code.fmla4s(true, v128_tmp0, a_reg, b_reg);
            if (dest_reg != v128_tmp0) try code.bitwise16b(.orr, dest_reg, v128_tmp0, v128_tmp0);
        },
        .f64x2_madd => {
            try code.bitwise16b(.orr, v128_tmp0, c_reg, c_reg);
            try code.fmla2d(false, v128_tmp0, a_reg, b_reg);
            if (dest_reg != v128_tmp0) try code.bitwise16b(.orr, dest_reg, v128_tmp0, v128_tmp0);
        },
        .f64x2_nmadd => {
            try code.bitwise16b(.orr, v128_tmp0, c_reg, c_reg);
            try code.fmla2d(true, v128_tmp0, a_reg, b_reg);
            if (dest_reg != v128_tmp0) try code.bitwise16b(.orr, dest_reg, v128_tmp0, v128_tmp0);
        },
        .i8x16_laneselect, .i16x8_laneselect, .i32x4_laneselect, .i64x2_laneselect => {
            try code.bitwise16b(.orr, v128_tmp0, c_reg, c_reg);
            try code.bsl16b(v128_tmp0, a_reg, b_reg);
            if (dest_reg != v128_tmp0) try code.bitwise16b(.orr, dest_reg, v128_tmp0, v128_tmp0);
        },
        .i32x4_dot_i8x16_i7x16_add_s => {
            // Pairwise widen 8-bit products to 32-bit sums before final addp so
            // intermediate sums never overflow 16-bit signed range.
            try code.smull8h8b(v128_tmp0, a_reg, b_reg);
            try code.smull2_8h16b(v128_tmp1, a_reg, b_reg);
            try code.saddlp4s8h(v128_tmp0, v128_tmp0);
            try code.saddlp4s8h(v128_tmp1, v128_tmp1);
            try code.addp4s(v128_tmp0, v128_tmp0, v128_tmp1);
            try code.i32x4Op(.add, dest_reg, v128_tmp0, c_reg);
        },
    }
}

test "aarch64 simd_extra: addp8h encodes ADDP Vd.8H, Vn.8H, Vm.8H" {
    var code = emit.CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try addp8h(&code, 3, 0, 1);
    const word = std.mem.readInt(u32, code.bytes.items[0..4], .little);
    try std.testing.expectEqual(@as(u32, 0x4E61BC03), word);
}

test "aarch64 simd_extra: i64x2.mul and relaxed dot emit valid NEON words" {
    var code = emit.CodeBuffer.init(std.testing.allocator);
    defer code.deinit();
    try emitI64x2Mul(&code, 3, 4, 5, .x16, .x17);
    try std.testing.expectEqual(@as(usize, 9 * 4), code.bytes.items.len);

    code.bytes.clearRetainingCapacity();
    try emitSimdRelaxedTernary(&code, .i32x4_dot_i8x16_i7x16_add_s, 3, 4, 5, 6);
    try std.testing.expectEqual(@as(usize, 6 * 4), code.bytes.items.len);
}
