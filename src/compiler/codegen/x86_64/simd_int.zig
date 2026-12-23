//! x86-64 SIMD-128 integer vector lowering (#1143):
//!   - i8x16 / i16x8 / i32x4 / i64x2 binary arithmetic, saturating ops, min/max, avgr, comparisons
//!   - i8x16 / i16x8 / i32x4 / i64x2 unary (abs, neg, popcnt)
//!   - i8x16 / i16x8 / i32x4 / i64x2 shifts (constant-folded and dynamic)
//!   - extend, extmul, narrow, extadd_pairwise, and i32x4.dot_i16x8_s

const std = @import("std");
const ir = @import("../../ir/ir.zig");
const regalloc = @import("../../ir/regalloc.zig");
const emit = @import("emit.zig");
const se = @import("simd_emit.zig");
const abi = @import("simd_abi.zig");

const Xmm = se.Xmm;

fn emitNotTwoAddr(
    code: *emit.CodeBuffer,
    v128_alloc: *const regalloc.AllocResult,
    dest: ir.VReg,
    lhs: ir.VReg,
    rhs: ir.VReg,
    op_fn: abi.TwoAddrFn,
) !void {
    const lhs_x = try abi.useV128(code, v128_alloc, lhs, abi.v128_tmp0);
    try se.movdqa(code, abi.v128_tmp0, lhs_x);
    const rhs_x = if (rhs == lhs) abi.v128_tmp0 else try abi.useV128(code, v128_alloc, rhs, abi.v128_tmp1);
    try op_fn(code, abi.v128_tmp0, rhs_x);
    try se.pcmpeqd(code, abi.v128_tmp2, abi.v128_tmp2);
    try se.pxor(code, abi.v128_tmp0, abi.v128_tmp2);
    try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
}

/// Emit `eq_fn(mm_fn(lhs, rhs), lhs)` and optionally invert (`negate = true`).
fn emitMinMaxCmpEq(
    code: *emit.CodeBuffer,
    v128_alloc: *const regalloc.AllocResult,
    dest: ir.VReg,
    lhs: ir.VReg,
    rhs: ir.VReg,
    mm_fn: abi.TwoAddrFn,
    eq_fn: abi.TwoAddrFn,
    negate: bool,
) !void {
    const lhs_x = try abi.useV128(code, v128_alloc, lhs, abi.v128_tmp1);
    try se.movdqa(code, abi.v128_tmp0, lhs_x);
    const rhs_x = if (rhs == lhs) lhs_x else try abi.useV128(code, v128_alloc, rhs, abi.v128_tmp2);
    try mm_fn(code, abi.v128_tmp0, rhs_x);
    try eq_fn(code, abi.v128_tmp0, lhs_x);
    if (negate) {
        try se.pcmpeqd(code, abi.v128_tmp2, abi.v128_tmp2);
        try se.pxor(code, abi.v128_tmp0, abi.v128_tmp2);
    }
    try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
}

// ── Binary Arithmetic & Comparisons ───────────────────────────────────

pub fn emitI8x16BinOp(code: *emit.CodeBuffer, inst: ir.Inst, bin: ir.Inst.I8x16BinOp, v128_alloc: *const regalloc.AllocResult) !void {
    const dest = inst.dest orelse return;
    switch (bin.op) {
        .add => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.paddb),
        .sub => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.psubb),
        .add_sat_s => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.paddsb),
        .add_sat_u => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.paddusb),
        .sub_sat_s => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.psubsb),
        .sub_sat_u => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.psubusb),
        .min_s => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pminsb),
        .min_u => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pminub),
        .max_s => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pmaxsb),
        .max_u => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pmaxub),
        .avgr_u => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pavgb),
        .eq => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pcmpeqb),
        .ne => try emitNotTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pcmpeqb),
        .gt_s => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pcmpgtb),
        .lt_s => try abi.emitTwoAddrSwapped(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pcmpgtb),
        .le_s => try emitMinMaxCmpEq(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pminsb, se.pcmpeqb, false),
        .ge_s => try emitMinMaxCmpEq(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pmaxsb, se.pcmpeqb, false),
        .le_u => try emitMinMaxCmpEq(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pminub, se.pcmpeqb, false),
        .ge_u => try emitMinMaxCmpEq(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pmaxub, se.pcmpeqb, false),
        .lt_u => try emitMinMaxCmpEq(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pmaxub, se.pcmpeqb, true),
        .gt_u => try emitMinMaxCmpEq(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pminub, se.pcmpeqb, true),
    }
}

pub fn emitI16x8BinOp(code: *emit.CodeBuffer, inst: ir.Inst, bin: ir.Inst.I16x8BinOp, v128_alloc: *const regalloc.AllocResult) !void {
    const dest = inst.dest orelse return;
    switch (bin.op) {
        .add => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.paddw),
        .sub => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.psubw),
        .add_sat_s => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.paddsw),
        .add_sat_u => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.paddusw),
        .sub_sat_s => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.psubsw),
        .sub_sat_u => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.psubusw),
        .mul => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pmullw),
        .q15mulr_sat_s => {
            // PMULHRSW wraps only on (-32768, -32768) -> 0x8000; saturate 0x8000 -> 0x7FFF.
            const lhs_x = try abi.useV128(code, v128_alloc, bin.lhs, abi.v128_tmp0);
            try se.movdqa(code, abi.v128_tmp0, lhs_x);
            const rhs_x = if (bin.rhs == bin.lhs) abi.v128_tmp0 else try abi.useV128(code, v128_alloc, bin.rhs, abi.v128_tmp1);
            try se.pmulhrsw(code, abi.v128_tmp0, rhs_x);
            try se.emitSplatU32(code, abi.v128_tmp1, 0x8000_8000, .rax);
            try se.pcmpeqw(code, abi.v128_tmp1, abi.v128_tmp0);
            try se.pxor(code, abi.v128_tmp0, abi.v128_tmp1);
            try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
        },
        .min_s => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pminsw),
        .min_u => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pminuw),
        .max_s => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pmaxsw),
        .max_u => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pmaxuw),
        .avgr_u => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pavgw),
        .eq => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pcmpeqw),
        .ne => try emitNotTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pcmpeqw),
        .gt_s => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pcmpgtw),
        .lt_s => try abi.emitTwoAddrSwapped(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pcmpgtw),
        .le_s => try emitMinMaxCmpEq(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pminsw, se.pcmpeqw, false),
        .ge_s => try emitMinMaxCmpEq(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pmaxsw, se.pcmpeqw, false),
        .le_u => try emitMinMaxCmpEq(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pminuw, se.pcmpeqw, false),
        .ge_u => try emitMinMaxCmpEq(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pmaxuw, se.pcmpeqw, false),
        .lt_u => try emitMinMaxCmpEq(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pmaxuw, se.pcmpeqw, true),
        .gt_u => try emitMinMaxCmpEq(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pminuw, se.pcmpeqw, true),
    }
}

pub fn emitI32x4BinOp(code: *emit.CodeBuffer, inst: ir.Inst, bin: ir.Inst.I32x4BinOp, v128_alloc: *const regalloc.AllocResult) !void {
    const dest = inst.dest orelse return;
    switch (bin.op) {
        .add => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.paddd),
        .sub => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.psubd),
        .mul => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pmulld),
        .min_s => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pminsd),
        .min_u => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pminud),
        .max_s => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pmaxsd),
        .max_u => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pmaxud),
        .eq => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pcmpeqd),
        .ne => try emitNotTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pcmpeqd),
        .gt_s => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pcmpgtd),
        .lt_s => try abi.emitTwoAddrSwapped(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pcmpgtd),
        .le_s => try emitMinMaxCmpEq(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pminsd, se.pcmpeqd, false),
        .ge_s => try emitMinMaxCmpEq(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pmaxsd, se.pcmpeqd, false),
        .le_u => try emitMinMaxCmpEq(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pminud, se.pcmpeqd, false),
        .ge_u => try emitMinMaxCmpEq(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pmaxud, se.pcmpeqd, false),
        .lt_u => try emitMinMaxCmpEq(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pmaxud, se.pcmpeqd, true),
        .gt_u => try emitMinMaxCmpEq(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pminud, se.pcmpeqd, true),
    }
}

pub fn emitI64x2BinOp(code: *emit.CodeBuffer, inst: ir.Inst, bin: ir.Inst.I64x2BinOp, v128_alloc: *const regalloc.AllocResult) !void {
    const dest = inst.dest orelse return;
    switch (bin.op) {
        .add => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.paddq),
        .sub => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.psubq),
        .mul => {
            // a*b mod 2^64 = a_lo*b_lo + ((a_hi*b_lo + a_lo*b_hi) << 32)
            const a_x = try abi.useV128(code, v128_alloc, bin.lhs, abi.v128_tmp0);
            const b_x = if (bin.rhs == bin.lhs) a_x else try abi.useV128(code, v128_alloc, bin.rhs, abi.v128_tmp1);
            try se.movdqa(code, abi.v128_tmp2, a_x);
            try se.psrlqImm(code, abi.v128_tmp2, 32);
            try se.pmuludq(code, abi.v128_tmp2, b_x);
            try se.movdqa(code, abi.v128_tmp3, b_x);
            try se.psrlqImm(code, abi.v128_tmp3, 32);
            try se.pmuludq(code, abi.v128_tmp3, a_x);
            try se.paddq(code, abi.v128_tmp2, abi.v128_tmp3);
            try se.psllqImm(code, abi.v128_tmp2, 32);
            try se.movdqa(code, abi.v128_tmp3, a_x);
            try se.pmuludq(code, abi.v128_tmp3, b_x);
            try se.paddq(code, abi.v128_tmp3, abi.v128_tmp2);
            try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp3);
        },
        .eq => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pcmpeqq),
        .ne => try emitNotTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pcmpeqq),
        .gt_s => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pcmpgtq),
        .lt_s => try abi.emitTwoAddrSwapped(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pcmpgtq),
        .le_s => try emitNotTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pcmpgtq),
        .ge_s => try emitNotTwoAddr(code, v128_alloc, dest, bin.rhs, bin.lhs, se.pcmpgtq),
    }
}

// ── Unary (abs, neg, popcnt) ──────────────────────────────────────────

pub fn emitIntUnary(
    code: *emit.CodeBuffer,
    inst: ir.Inst,
    un: ir.Inst.SimdUnary,
    lane_bytes: u8,
    v128_alloc: *const regalloc.AllocResult,
) !void {
    const dest = inst.dest orelse return;
    switch (un.op) {
        .abs => switch (lane_bytes) {
            1 => try abi.emitUnaryOp(code, v128_alloc, dest, un.vector, se.pabsb),
            2 => try abi.emitUnaryOp(code, v128_alloc, dest, un.vector, se.pabsw),
            4 => try abi.emitUnaryOp(code, v128_alloc, dest, un.vector, se.pabsd),
            8 => {
                // Replicate sign bit of each 64-bit lane across all 64 bits, then (x ^ sign) - sign.
                const src_x = try abi.useV128(code, v128_alloc, un.vector, abi.v128_tmp0);
                try se.pshufd(code, abi.v128_tmp1, src_x, 0xF5);
                try se.psradImm(code, abi.v128_tmp1, 31);
                try se.movdqa(code, abi.v128_tmp0, src_x);
                try se.pxor(code, abi.v128_tmp0, abi.v128_tmp1);
                try se.psubq(code, abi.v128_tmp0, abi.v128_tmp1);
                try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
            },
            else => unreachable,
        },
        .neg => {
            const src_x = try abi.useV128(code, v128_alloc, un.vector, abi.v128_tmp1);
            try se.pxor(code, abi.v128_tmp0, abi.v128_tmp0);
            switch (lane_bytes) {
                1 => try se.psubb(code, abi.v128_tmp0, src_x),
                2 => try se.psubw(code, abi.v128_tmp0, src_x),
                4 => try se.psubd(code, abi.v128_tmp0, src_x),
                8 => try se.psubq(code, abi.v128_tmp0, src_x),
                else => unreachable,
            }
            try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
        },
        .popcnt => {
            std.debug.assert(lane_bytes == 1);
            const src_x = try abi.useV128(code, v128_alloc, un.vector, abi.v128_tmp0);
            try se.movdqa(code, abi.v128_tmp0, src_x);
            try se.movdqa(code, abi.v128_tmp1, src_x);
            try se.psrlwImm(code, abi.v128_tmp1, 4);
            try se.emitSplatU32(code, abi.v128_tmp2, 0x0F0F_0F0F, .rax);
            try se.pand(code, abi.v128_tmp0, abi.v128_tmp2);
            try se.pand(code, abi.v128_tmp1, abi.v128_tmp2);
            // Byte i holds popcount(i) for i in 0..15.
            try se.emitV128Const(code, abi.v128_tmp2, 0x0403_0302_0302_0201_0302_0201_0201_0100, .rax);
            try se.movdqa(code, abi.v128_tmp3, abi.v128_tmp2);
            try se.pshufb(code, abi.v128_tmp2, abi.v128_tmp0);
            try se.pshufb(code, abi.v128_tmp3, abi.v128_tmp1);
            try se.paddb(code, abi.v128_tmp2, abi.v128_tmp3);
            try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp2);
        },
    }
}

// ── Shifts ────────────────────────────────────────────────────────────

pub const ShiftKind = enum { shl, shr_s, shr_u };

pub fn emitShift(
    code: *emit.CodeBuffer,
    inst: ir.Inst,
    vector: ir.VReg,
    count: ir.VReg,
    kind: ShiftKind,
    lane_bytes: u8,
    scalar_alloc: *const regalloc.AllocResult,
    v128_alloc: *const regalloc.AllocResult,
    const_vals: *const std.AutoHashMap(ir.VReg, i64),
) !void {
    const dest = inst.dest orelse return;
    const lane_mask: u8 = lane_bytes * 8 - 1;
    const const_shift: ?u8 = if (const_vals.get(count)) |c|
        @as(u8, @truncate(@as(u64, @bitCast(c)))) & lane_mask
    else
        null;

    if (const_shift != null and const_shift.? == 0) {
        const src_x = try abi.useV128(code, v128_alloc, vector, abi.v128_tmp0);
        try abi.writeDefV128(code, v128_alloc, dest, src_x);
        return;
    }

    switch (lane_bytes) {
        1 => {
            if (const_shift == null) {
                const cnt_r = try abi.useScalar(code, scalar_alloc, const_vals, count, .rax);
                try code.movRegReg32(.rax, cnt_r);
                try code.andRegImm32_32(.rax, 7);
                try se.movdFromGpr(code, abi.v128_tmp2, .rax);
            }
            const src_x = try abi.useV128(code, v128_alloc, vector, abi.v128_tmp0);
            try se.movdqa(code, abi.v128_tmp1, src_x);
            try se.punpckhqdq(code, abi.v128_tmp1, abi.v128_tmp1);
            if (kind == .shr_s) {
                try se.pmovsxbw(code, abi.v128_tmp0, src_x);
                try se.pmovsxbw(code, abi.v128_tmp1, abi.v128_tmp1);
            } else {
                try se.pmovzxbw(code, abi.v128_tmp0, src_x);
                try se.pmovzxbw(code, abi.v128_tmp1, abi.v128_tmp1);
            }
            if (const_shift) |k| {
                switch (kind) {
                    .shl => {
                        try se.psllwImm(code, abi.v128_tmp0, k);
                        try se.psllwImm(code, abi.v128_tmp1, k);
                    },
                    .shr_s => {
                        try se.psrawImm(code, abi.v128_tmp0, k);
                        try se.psrawImm(code, abi.v128_tmp1, k);
                    },
                    .shr_u => {
                        try se.psrlwImm(code, abi.v128_tmp0, k);
                        try se.psrlwImm(code, abi.v128_tmp1, k);
                    },
                }
            } else {
                switch (kind) {
                    .shl => {
                        try se.psllw(code, abi.v128_tmp0, abi.v128_tmp2);
                        try se.psllw(code, abi.v128_tmp1, abi.v128_tmp2);
                    },
                    .shr_s => {
                        try se.psraw(code, abi.v128_tmp0, abi.v128_tmp2);
                        try se.psraw(code, abi.v128_tmp1, abi.v128_tmp2);
                    },
                    .shr_u => {
                        try se.psrlw(code, abi.v128_tmp0, abi.v128_tmp2);
                        try se.psrlw(code, abi.v128_tmp1, abi.v128_tmp2);
                    },
                }
            }
            if (kind == .shl) {
                try se.emitSplatU32(code, abi.v128_tmp2, 0x00FF_00FF, .rax);
                try se.pand(code, abi.v128_tmp0, abi.v128_tmp2);
                try se.pand(code, abi.v128_tmp1, abi.v128_tmp2);
            }
            if (kind == .shr_s) {
                try se.packsswb(code, abi.v128_tmp0, abi.v128_tmp1);
            } else {
                try se.packuswb(code, abi.v128_tmp0, abi.v128_tmp1);
            }
            try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
        },
        2, 4 => {
            const dr = abi.destV128(v128_alloc, dest, abi.v128_tmp0);
            const src_x = try abi.useV128(code, v128_alloc, vector, dr);
            try se.movdqa(code, dr, src_x);
            if (const_shift) |k| {
                if (lane_bytes == 2) {
                    switch (kind) {
                        .shl => try se.psllwImm(code, dr, k),
                        .shr_s => try se.psrawImm(code, dr, k),
                        .shr_u => try se.psrlwImm(code, dr, k),
                    }
                } else {
                    switch (kind) {
                        .shl => try se.pslldImm(code, dr, k),
                        .shr_s => try se.psradImm(code, dr, k),
                        .shr_u => try se.psrldImm(code, dr, k),
                    }
                }
            } else {
                const cnt_r = try abi.useScalar(code, scalar_alloc, const_vals, count, .rax);
                try code.movRegReg32(.rax, cnt_r);
                try code.andRegImm32_32(.rax, lane_mask);
                try se.movdFromGpr(code, abi.v128_tmp1, .rax);
                if (lane_bytes == 2) {
                    switch (kind) {
                        .shl => try se.psllw(code, dr, abi.v128_tmp1),
                        .shr_s => try se.psraw(code, dr, abi.v128_tmp1),
                        .shr_u => try se.psrlw(code, dr, abi.v128_tmp1),
                    }
                } else {
                    switch (kind) {
                        .shl => try se.pslld(code, dr, abi.v128_tmp1),
                        .shr_s => try se.psrad(code, dr, abi.v128_tmp1),
                        .shr_u => try se.psrld(code, dr, abi.v128_tmp1),
                    }
                }
            }
            try abi.writeDefV128(code, v128_alloc, dest, dr);
        },
        8 => {
            if (kind == .shr_s) {
                // Arithmetic 64-bit right shift via sign-bias:
                // ((x ^ 2^63) >>u k) - (2^63 >>u k), exact for all k in 0..63.
                const src_x = try abi.useV128(code, v128_alloc, vector, abi.v128_tmp0);
                try se.movdqa(code, abi.v128_tmp0, src_x);
                try se.emitSplatU64(code, abi.v128_tmp2, 0x8000_0000_0000_0000, .rax);
                try se.pxor(code, abi.v128_tmp0, abi.v128_tmp2);
                if (const_shift) |k| {
                    try se.psrlqImm(code, abi.v128_tmp0, k);
                    try se.psrlqImm(code, abi.v128_tmp2, k);
                } else {
                    const cnt_r = try abi.useScalar(code, scalar_alloc, const_vals, count, .rax);
                    try code.movRegReg32(.rax, cnt_r);
                    try code.andRegImm32_32(.rax, 63);
                    try se.movdFromGpr(code, abi.v128_tmp1, .rax);
                    try se.psrlq(code, abi.v128_tmp0, abi.v128_tmp1);
                    try se.psrlq(code, abi.v128_tmp2, abi.v128_tmp1);
                }
                try se.psubq(code, abi.v128_tmp0, abi.v128_tmp2);
                try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
            } else {
                const dr = abi.destV128(v128_alloc, dest, abi.v128_tmp0);
                const src_x = try abi.useV128(code, v128_alloc, vector, dr);
                try se.movdqa(code, dr, src_x);
                if (const_shift) |k| {
                    if (kind == .shl) try se.psllqImm(code, dr, k) else try se.psrlqImm(code, dr, k);
                } else {
                    const cnt_r = try abi.useScalar(code, scalar_alloc, const_vals, count, .rax);
                    try code.movRegReg32(.rax, cnt_r);
                    try code.andRegImm32_32(.rax, 63);
                    try se.movdFromGpr(code, abi.v128_tmp1, .rax);
                    if (kind == .shl) try se.psllq(code, dr, abi.v128_tmp1) else try se.psrlq(code, dr, abi.v128_tmp1);
                }
                try abi.writeDefV128(code, v128_alloc, dest, dr);
            }
        },
        else => unreachable,
    }
}

// ── Extend / ExtMul / Narrow / ExtAddPairwise / Dot ───────────────────

fn emitExtendHalfInto(
    code: *emit.CodeBuffer,
    dst: Xmm,
    src: Xmm,
    src_lane_bytes: u8,
    sign: ir.Inst.SimdExtendSign,
    half: ir.Inst.SimdExtendHalfSelect,
) !void {
    const input = if (half == .high) blk: {
        try se.movdqa(code, dst, src);
        try se.punpckhqdq(code, dst, dst);
        break :blk dst;
    } else src;

    switch (src_lane_bytes) {
        1 => if (sign == .signed) try se.pmovsxbw(code, dst, input) else try se.pmovzxbw(code, dst, input),
        2 => if (sign == .signed) try se.pmovsxwd(code, dst, input) else try se.pmovzxwd(code, dst, input),
        4 => if (sign == .signed) try se.pmovsxdq(code, dst, input) else try se.pmovzxdq(code, dst, input),
        else => unreachable,
    }
}

pub fn emitExtendHalf(
    code: *emit.CodeBuffer,
    inst: ir.Inst,
    op: ir.Inst.SimdExtendHalf,
    src_lane_bytes: u8,
    v128_alloc: *const regalloc.AllocResult,
) !void {
    const dest = inst.dest orelse return;
    const src_x = try abi.useV128(code, v128_alloc, op.vector, abi.v128_tmp0);
    const dr = abi.destV128(v128_alloc, dest, abi.v128_tmp0);
    try emitExtendHalfInto(code, dr, src_x, src_lane_bytes, op.sign, op.half);
    try abi.writeDefV128(code, v128_alloc, dest, dr);
}

pub fn emitExtMul(
    code: *emit.CodeBuffer,
    inst: ir.Inst,
    op: ir.Inst.SimdExtMul,
    src_lane_bytes: u8,
    v128_alloc: *const regalloc.AllocResult,
) !void {
    const dest = inst.dest orelse return;
    const lhs_x = try abi.useV128(code, v128_alloc, op.lhs, abi.v128_tmp0);
    const rhs_x = if (op.rhs == op.lhs) lhs_x else try abi.useV128(code, v128_alloc, op.rhs, abi.v128_tmp1);

    if (src_lane_bytes == 4) {
        // i64x2.extmul_{low,high}_i32x4_{s,u}: place selected 2 dwords in lanes 0 and 2.
        const shuf_imm: u8 = if (op.half == .low) 0x50 else 0xFA;
        try se.pshufd(code, abi.v128_tmp0, lhs_x, shuf_imm);
        if (op.rhs == op.lhs) try se.movdqa(code, abi.v128_tmp1, abi.v128_tmp0) else try se.pshufd(code, abi.v128_tmp1, rhs_x, shuf_imm);
        if (op.sign == .signed) {
            try se.pmuldq(code, abi.v128_tmp0, abi.v128_tmp1);
        } else {
            try se.pmuludq(code, abi.v128_tmp0, abi.v128_tmp1);
        }
        try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
        return;
    }

    try emitExtendHalfInto(code, abi.v128_tmp0, lhs_x, src_lane_bytes, op.sign, op.half);
    if (op.rhs == op.lhs) {
        try se.movdqa(code, abi.v128_tmp1, abi.v128_tmp0);
    } else {
        try emitExtendHalfInto(code, abi.v128_tmp1, rhs_x, src_lane_bytes, op.sign, op.half);
    }
    switch (src_lane_bytes) {
        1 => try se.pmullw(code, abi.v128_tmp0, abi.v128_tmp1),
        2 => try se.pmulld(code, abi.v128_tmp0, abi.v128_tmp1),
        else => unreachable,
    }
    try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
}

pub fn emitNarrow(
    code: *emit.CodeBuffer,
    inst: ir.Inst,
    op: ir.Inst.SimdNarrow,
    dst_lane_bytes: u8,
    v128_alloc: *const regalloc.AllocResult,
) !void {
    const dest = inst.dest orelse return;
    switch (dst_lane_bytes) {
        1 => if (op.sign == .signed)
            try abi.emitTwoAddr(code, v128_alloc, dest, op.lhs, op.rhs, se.packsswb)
        else
            try abi.emitTwoAddr(code, v128_alloc, dest, op.lhs, op.rhs, se.packuswb),
        2 => if (op.sign == .signed)
            try abi.emitTwoAddr(code, v128_alloc, dest, op.lhs, op.rhs, se.packssdw)
        else
            try abi.emitTwoAddr(code, v128_alloc, dest, op.lhs, op.rhs, se.packusdw),
        else => unreachable,
    }
}

pub fn emitExtAddPairwise(
    code: *emit.CodeBuffer,
    inst: ir.Inst,
    op: ir.Inst.SimdExtAddPairwise,
    src_lane_bytes: u8,
    v128_alloc: *const regalloc.AllocResult,
) !void {
    const dest = inst.dest orelse return;
    const src_x = try abi.useV128(code, v128_alloc, op.vector, abi.v128_tmp0);
    switch (src_lane_bytes) {
        1 => {
            // PMADDUBSW(u8_dst, i8_src): unsigned*signed pairwise sum.
            try se.emitSplatU32(code, abi.v128_tmp1, 0x0101_0101, .rax);
            if (op.sign == .unsigned) {
                try se.movdqa(code, abi.v128_tmp0, src_x);
                try se.pmaddubsw(code, abi.v128_tmp0, abi.v128_tmp1);
                try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
            } else {
                try se.pmaddubsw(code, abi.v128_tmp1, src_x);
                try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp1);
            }
        },
        2 => {
            if (op.sign == .signed) {
                try se.movdqa(code, abi.v128_tmp0, src_x);
                try se.emitSplatU32(code, abi.v128_tmp1, 0x0001_0001, .rax);
                try se.pmaddwd(code, abi.v128_tmp0, abi.v128_tmp1);
                try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
            } else {
                try se.movdqa(code, abi.v128_tmp0, src_x);
                try se.movdqa(code, abi.v128_tmp1, src_x);
                try se.emitSplatU32(code, abi.v128_tmp2, 0x0000_FFFF, .rax);
                try se.pand(code, abi.v128_tmp0, abi.v128_tmp2);
                try se.psrldImm(code, abi.v128_tmp1, 16);
                try se.paddd(code, abi.v128_tmp0, abi.v128_tmp1);
                try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
            }
        },
        else => unreachable,
    }
}

pub fn emitI32x4DotI16x8S(
    code: *emit.CodeBuffer,
    inst: ir.Inst,
    bin: ir.Inst.BinOp,
    v128_alloc: *const regalloc.AllocResult,
) !void {
    const dest = inst.dest orelse return;
    try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pmaddwd);
}
