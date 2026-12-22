//! SIMD IR shape and operand unit tests split from ir.zig.

const std = @import("std");
const ir = @import("ir.zig");
const IrType = ir.IrType;
const Inst = ir.Inst;
const VReg = ir.VReg;
const IrModule = ir.IrModule;
const IrFunction = ir.IrFunction;

test "IrType: v128 uses 16 bytes and two spill slots" {
    try std.testing.expectEqual(@as(u8, 16), IrType.v128.byteSize());
    try std.testing.expectEqual(@as(u8, 2), IrType.v128.spillSlots64());
    try std.testing.expectEqual(@as(u8, 2), IrType.v128.spillAlignSlots64());
    try std.testing.expectEqual(@as(u8, 1), IrType.i64.spillSlots64());
}

test "Inst: first v128 op family preserves operand shape" {
    const bitselect = Inst{
        .op = .{ .v128_bitselect = .{ .a = 1, .b = 2, .mask = 3 } },
        .dest = 4,
        .type = .v128,
    };
    try std.testing.expectEqual(.v128_bitselect, std.meta.activeTag(bitselect.op));
    try std.testing.expectEqual(@as(u32, 1), bitselect.op.v128_bitselect.a);
    try std.testing.expectEqual(@as(u32, 2), bitselect.op.v128_bitselect.b);
    try std.testing.expectEqual(@as(u32, 3), bitselect.op.v128_bitselect.mask);

    const any_true = Inst{
        .op = .{ .v128_any_true = 5 },
        .dest = 6,
        .type = .i32,
    };
    try std.testing.expectEqual(@as(VReg, 5), any_true.op.v128_any_true);

    const all_true = Inst{
        .op = .{ .simd_all_true = .{ .width = .i16x8, .vector = 5 } },
        .dest = 7,
        .type = .i32,
    };
    try std.testing.expectEqual(Inst.SimdAllTrueWidth.i16x8, all_true.op.simd_all_true.width);
    try std.testing.expectEqual(@as(VReg, 5), all_true.op.simd_all_true.vector);

    const bitmask = Inst{
        .op = .{ .simd_bitmask = .{ .width = .i16x8, .vector = 7 } },
        .dest = 8,
        .type = .i32,
    };
    try std.testing.expectEqual(Inst.SimdBitmaskWidth.i16x8, bitmask.op.simd_bitmask.width);
    try std.testing.expectEqual(@as(VReg, 7), bitmask.op.simd_bitmask.vector);

    const load_splat = Inst{
        .op = .{ .v128_load_splat = .{
            .width = .i32x4,
            .base = 6,
            .offset = 12,
            .alignment = 2,
        } },
        .dest = 8,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.V128LoadSplatWidth.i32x4, load_splat.op.v128_load_splat.width);
    try std.testing.expectEqual(@as(VReg, 6), load_splat.op.v128_load_splat.base);
    try std.testing.expectEqual(@as(u32, 12), load_splat.op.v128_load_splat.offset);
    try std.testing.expectEqual(@as(u32, 2), load_splat.op.v128_load_splat.alignment);
    try std.testing.expectEqual(@as(u8, 4), load_splat.op.v128_load_splat.accessSize());

    const store_lane = Inst{
        .op = .{ .v128_store_lane = .{
            .width = .i16,
            .base = 9,
            .offset = 14,
            .alignment = 1,
            .vector = 10,
            .lane = 7,
        } },
        .type = .void,
    };
    try std.testing.expectEqual(Inst.V128LaneWidth.i16, store_lane.op.v128_store_lane.width);
    try std.testing.expectEqual(@as(VReg, 9), store_lane.op.v128_store_lane.base);
    try std.testing.expectEqual(@as(VReg, 10), store_lane.op.v128_store_lane.vector);
    try std.testing.expectEqual(@as(u8, 7), store_lane.op.v128_store_lane.lane);
    try std.testing.expectEqual(@as(u8, 2), store_lane.op.v128_store_lane.accessSize());
    try std.testing.expectEqual(@as(u8, 8), Inst.V128LaneWidth.i16.laneCount());

    const load_zero = Inst{
        .op = .{ .v128_load_zero = .{
            .width = .i64,
            .base = 7,
            .offset = 20,
            .alignment = 3,
        } },
        .dest = 9,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.V128LoadZeroWidth.i64, load_zero.op.v128_load_zero.width);
    try std.testing.expectEqual(@as(VReg, 7), load_zero.op.v128_load_zero.base);
    try std.testing.expectEqual(@as(u32, 20), load_zero.op.v128_load_zero.offset);
    try std.testing.expectEqual(@as(u32, 3), load_zero.op.v128_load_zero.alignment);
    try std.testing.expectEqual(@as(u8, 8), load_zero.op.v128_load_zero.accessSize());

    const load_extend = Inst{
        .op = .{ .v128_load_extend = .{
            .src_width = .i16x4,
            .sign = .signed,
            .base = 8,
            .offset = 24,
            .alignment = 3,
        } },
        .dest = 10,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.V128LoadExtendWidth.i16x4, load_extend.op.v128_load_extend.src_width);
    try std.testing.expectEqual(Inst.SimdExtendSign.signed, load_extend.op.v128_load_extend.sign);
    try std.testing.expectEqual(@as(VReg, 8), load_extend.op.v128_load_extend.base);
    try std.testing.expectEqual(@as(u32, 24), load_extend.op.v128_load_extend.offset);
    try std.testing.expectEqual(@as(u32, 3), load_extend.op.v128_load_extend.alignment);
    try std.testing.expectEqual(@as(u8, 8), load_extend.op.v128_load_extend.accessSize());

    const c = Inst{ .op = .{ .v128_const = 0x0011_2233_4455_6677_8899_AABB_CCDD_EEFF }, .dest = 1, .type = .v128 };
    try std.testing.expectEqual(IrType.v128, c.type);
    try std.testing.expectEqual(@as(u128, 0x0011_2233_4455_6677_8899_AABB_CCDD_EEFF), c.op.v128_const);

    const bit = Inst{
        .op = .{ .v128_bitwise = .{ .op = .xor, .lhs = 1, .rhs = 2 } },
        .dest = 3,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.V128BitwiseOp.xor, bit.op.v128_bitwise.op);
    try std.testing.expectEqual(@as(VReg, 1), bit.op.v128_bitwise.lhs);

    const lane = Inst{
        .op = .{ .i32x4_extract_lane = .{ .vector = 3, .lane = 2 } },
        .dest = 4,
        .type = .i32,
    };
    try std.testing.expectEqual(@as(u2, 2), lane.op.i32x4_extract_lane.lane);

    const splat = Inst{
        .op = .{ .i32x4_splat = 5 },
        .dest = 6,
        .type = .v128,
    };
    try std.testing.expectEqual(@as(VReg, 5), splat.op.i32x4_splat);

    const replace = Inst{
        .op = .{ .i32x4_replace_lane = .{ .vector = 6, .val = 7, .lane = 1 } },
        .dest = 8,
        .type = .v128,
    };
    try std.testing.expectEqual(@as(VReg, 6), replace.op.i32x4_replace_lane.vector);
    try std.testing.expectEqual(@as(VReg, 7), replace.op.i32x4_replace_lane.val);
    try std.testing.expectEqual(@as(u2, 1), replace.op.i32x4_replace_lane.lane);

    const f32_splat = Inst{
        .op = .{ .f32x4_splat = 9 },
        .dest = 10,
        .type = .v128,
    };
    try std.testing.expectEqual(@as(VReg, 9), f32_splat.op.f32x4_splat);

    const f32_lane = Inst{
        .op = .{ .f32x4_extract_lane = .{ .vector = 10, .lane = 3 } },
        .dest = 11,
        .type = .f32,
    };
    try std.testing.expectEqual(@as(VReg, 10), f32_lane.op.f32x4_extract_lane.vector);
    try std.testing.expectEqual(@as(u2, 3), f32_lane.op.f32x4_extract_lane.lane);

    const f32_replace = Inst{
        .op = .{ .f32x4_replace_lane = .{ .vector = 10, .val = 11, .lane = 0 } },
        .dest = 12,
        .type = .v128,
    };
    try std.testing.expectEqual(@as(VReg, 10), f32_replace.op.f32x4_replace_lane.vector);
    try std.testing.expectEqual(@as(VReg, 11), f32_replace.op.f32x4_replace_lane.val);
    try std.testing.expectEqual(@as(u2, 0), f32_replace.op.f32x4_replace_lane.lane);

    const shift = Inst{
        .op = .{ .i32x4_shift = .{ .op = .shr_u, .vector = 8, .count = 9 } },
        .dest = 10,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.I32x4ShiftOp.shr_u, shift.op.i32x4_shift.op);
    try std.testing.expectEqual(@as(VReg, 8), shift.op.i32x4_shift.vector);
    try std.testing.expectEqual(@as(VReg, 9), shift.op.i32x4_shift.count);

    const i32_un = Inst{
        .op = .{ .i32x4_unop = .{ .op = .abs, .vector = 10 } },
        .dest = 11,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.SimdUnaryOp.abs, i32_un.op.i32x4_unop.op);
    try std.testing.expectEqual(@as(VReg, 10), i32_un.op.i32x4_unop.vector);

    const i32_extadd = Inst{
        .op = .{ .i32x4_extadd_pairwise_i16x8 = .{ .sign = .unsigned, .vector = 11 } },
        .dest = 12,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.SimdExtAddPairwiseSign.unsigned, i32_extadd.op.i32x4_extadd_pairwise_i16x8.sign);
    try std.testing.expectEqual(@as(VReg, 11), i32_extadd.op.i32x4_extadd_pairwise_i16x8.vector);

    const i32_extend = Inst{
        .op = .{ .i32x4_extend_i16x8 = .{ .sign = .signed, .half = .high, .vector = 13 } },
        .dest = 14,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.SimdExtendSign.signed, i32_extend.op.i32x4_extend_i16x8.sign);
    try std.testing.expectEqual(Inst.SimdExtendHalfSelect.high, i32_extend.op.i32x4_extend_i16x8.half);
    try std.testing.expectEqual(@as(VReg, 13), i32_extend.op.i32x4_extend_i16x8.vector);

    const i8_bin = Inst{
        .op = .{ .i8x16_binop = .{ .op = .sub, .lhs = 11, .rhs = 12 } },
        .dest = 13,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.I8x16Op.sub, i8_bin.op.i8x16_binop.op);
    try std.testing.expectEqual(@as(VReg, 11), i8_bin.op.i8x16_binop.lhs);

    const i8_shuffle = Inst{
        .op = .{ .i8x16_shuffle = .{
            .lhs = 13,
            .rhs = 14,
            .lanes = .{ 0, 1, 2, 3, 4, 5, 6, 7, 31, 30, 29, 28, 27, 26, 25, 24 },
        } },
        .dest = 15,
        .type = .v128,
    };
    try std.testing.expectEqual(@as(VReg, 13), i8_shuffle.op.i8x16_shuffle.lhs);
    try std.testing.expectEqual(@as(VReg, 14), i8_shuffle.op.i8x16_shuffle.rhs);
    try std.testing.expectEqual(@as(u8, 31), i8_shuffle.op.i8x16_shuffle.lanes[8]);

    const i8_swizzle = Inst{
        .op = .{ .i8x16_swizzle = .{ .vector = 13, .indices = 14 } },
        .dest = 15,
        .type = .v128,
    };
    try std.testing.expectEqual(@as(VReg, 13), i8_swizzle.op.i8x16_swizzle.vector);
    try std.testing.expectEqual(@as(VReg, 14), i8_swizzle.op.i8x16_swizzle.indices);

    const i8_shift = Inst{
        .op = .{ .i8x16_shift = .{ .op = .shr_s, .vector = 13, .count = 14 } },
        .dest = 15,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.I8x16ShiftOp.shr_s, i8_shift.op.i8x16_shift.op);
    try std.testing.expectEqual(@as(VReg, 13), i8_shift.op.i8x16_shift.vector);
    try std.testing.expectEqual(@as(VReg, 14), i8_shift.op.i8x16_shift.count);

    const i8_un = Inst{
        .op = .{ .i8x16_unop = .{ .op = .neg, .vector = 15 } },
        .dest = 16,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.SimdUnaryOp.neg, i8_un.op.i8x16_unop.op);
    try std.testing.expectEqual(@as(VReg, 15), i8_un.op.i8x16_unop.vector);

    const i8_extract = Inst{
        .op = .{ .i8x16_extract_lane = .{ .vector = 13, .lane = 15, .sign = .unsigned } },
        .dest = 14,
        .type = .i32,
    };
    try std.testing.expectEqual(@as(u4, 15), i8_extract.op.i8x16_extract_lane.lane);
    try std.testing.expectEqual(Inst.I8x16LaneSign.unsigned, i8_extract.op.i8x16_extract_lane.sign);

    const i8_replace = Inst{
        .op = .{ .i8x16_replace_lane = .{ .vector = 13, .val = 14, .lane = 13 } },
        .dest = 15,
        .type = .v128,
    };
    try std.testing.expectEqual(@as(VReg, 13), i8_replace.op.i8x16_replace_lane.vector);
    try std.testing.expectEqual(@as(VReg, 14), i8_replace.op.i8x16_replace_lane.val);
    try std.testing.expectEqual(@as(u4, 13), i8_replace.op.i8x16_replace_lane.lane);

    const i16_bin = Inst{
        .op = .{ .i16x8_binop = .{ .op = .mul, .lhs = 16, .rhs = 17 } },
        .dest = 18,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.I16x8Op.mul, i16_bin.op.i16x8_binop.op);
    try std.testing.expectEqual(@as(VReg, 16), i16_bin.op.i16x8_binop.lhs);

    const i16_shift = Inst{
        .op = .{ .i16x8_shift = .{ .op = .shr_s, .vector = 18, .count = 19 } },
        .dest = 20,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.I16x8ShiftOp.shr_s, i16_shift.op.i16x8_shift.op);
    try std.testing.expectEqual(@as(VReg, 18), i16_shift.op.i16x8_shift.vector);
    try std.testing.expectEqual(@as(VReg, 19), i16_shift.op.i16x8_shift.count);

    const i16_un = Inst{
        .op = .{ .i16x8_unop = .{ .op = .abs, .vector = 20 } },
        .dest = 21,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.SimdUnaryOp.abs, i16_un.op.i16x8_unop.op);
    try std.testing.expectEqual(@as(VReg, 20), i16_un.op.i16x8_unop.vector);

    const i16_extadd = Inst{
        .op = .{ .i16x8_extadd_pairwise_i8x16 = .{ .sign = .signed, .vector = 21 } },
        .dest = 22,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.SimdExtAddPairwiseSign.signed, i16_extadd.op.i16x8_extadd_pairwise_i8x16.sign);
    try std.testing.expectEqual(@as(VReg, 21), i16_extadd.op.i16x8_extadd_pairwise_i8x16.vector);

    const i16_extend = Inst{
        .op = .{ .i16x8_extend_i8x16 = .{ .sign = .unsigned, .half = .low, .vector = 23 } },
        .dest = 24,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.SimdExtendSign.unsigned, i16_extend.op.i16x8_extend_i8x16.sign);
    try std.testing.expectEqual(Inst.SimdExtendHalfSelect.low, i16_extend.op.i16x8_extend_i8x16.half);
    try std.testing.expectEqual(@as(VReg, 23), i16_extend.op.i16x8_extend_i8x16.vector);

    const i64_extend = Inst{
        .op = .{ .i64x2_extend_i32x4 = .{ .sign = .signed, .half = .low, .vector = 25 } },
        .dest = 26,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.SimdExtendSign.signed, i64_extend.op.i64x2_extend_i32x4.sign);
    try std.testing.expectEqual(Inst.SimdExtendHalfSelect.low, i64_extend.op.i64x2_extend_i32x4.half);
    try std.testing.expectEqual(@as(VReg, 25), i64_extend.op.i64x2_extend_i32x4.vector);

    const f32_convert = Inst{
        .op = .{ .f32x4_convert_i32x4 = .{ .sign = .unsigned, .vector = 26 } },
        .dest = 27,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.SimdIntToFloatSign.unsigned, f32_convert.op.f32x4_convert_i32x4.sign);
    try std.testing.expectEqual(@as(VReg, 26), f32_convert.op.f32x4_convert_i32x4.vector);

    const i32_trunc = Inst{
        .op = .{ .i32x4_trunc_sat = .{ .src_width = .f64x2, .sign = .signed, .vector = 27 } },
        .dest = 28,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.SimdFloatToIntSrcWidth.f64x2, i32_trunc.op.i32x4_trunc_sat.src_width);
    try std.testing.expectEqual(Inst.SimdFloatToIntSign.signed, i32_trunc.op.i32x4_trunc_sat.sign);
    try std.testing.expectEqual(@as(VReg, 27), i32_trunc.op.i32x4_trunc_sat.vector);

    const f32_demote = Inst{
        .op = .{ .f32x4_demote_f64x2_zero = .{ .vector = 26 } },
        .dest = 28,
        .type = .v128,
    };
    try std.testing.expectEqual(@as(VReg, 26), f32_demote.op.f32x4_demote_f64x2_zero.vector);

    const f32_un = Inst{
        .op = .{ .f32x4_unop = .{ .op = .sqrt, .vector = 28 } },
        .dest = 29,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.F32x4UnaryOp.sqrt, f32_un.op.f32x4_unop.op);
    try std.testing.expectEqual(@as(VReg, 28), f32_un.op.f32x4_unop.vector);

    const f32_bin = Inst{
        .op = .{ .f32x4_binop = .{ .op = .pmax, .lhs = 29, .rhs = 30 } },
        .dest = 31,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.F32x4Op.pmax, f32_bin.op.f32x4_binop.op);
    try std.testing.expectEqual(@as(VReg, 29), f32_bin.op.f32x4_binop.lhs);
    try std.testing.expectEqual(@as(VReg, 30), f32_bin.op.f32x4_binop.rhs);

    const i16_extmul = Inst{
        .op = .{ .i16x8_extmul_i8x16 = .{ .sign = .signed, .half = .high, .lhs = 30, .rhs = 31 } },
        .dest = 32,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.SimdExtendSign.signed, i16_extmul.op.i16x8_extmul_i8x16.sign);
    try std.testing.expectEqual(Inst.SimdExtendHalfSelect.high, i16_extmul.op.i16x8_extmul_i8x16.half);
    try std.testing.expectEqual(@as(VReg, 30), i16_extmul.op.i16x8_extmul_i8x16.lhs);
    try std.testing.expectEqual(@as(VReg, 31), i16_extmul.op.i16x8_extmul_i8x16.rhs);

    const i32_extmul = Inst{
        .op = .{ .i32x4_extmul_i16x8 = .{ .sign = .unsigned, .half = .low, .lhs = 30, .rhs = 31 } },
        .dest = 32,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.SimdExtendSign.unsigned, i32_extmul.op.i32x4_extmul_i16x8.sign);
    try std.testing.expectEqual(Inst.SimdExtendHalfSelect.low, i32_extmul.op.i32x4_extmul_i16x8.half);

    const i64_extmul = Inst{
        .op = .{ .i64x2_extmul_i32x4 = .{ .sign = .signed, .half = .high, .lhs = 33, .rhs = 34 } },
        .dest = 35,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.SimdExtendSign.signed, i64_extmul.op.i64x2_extmul_i32x4.sign);
    try std.testing.expectEqual(Inst.SimdExtendHalfSelect.high, i64_extmul.op.i64x2_extmul_i32x4.half);

    const i8_narrow = Inst{
        .op = .{ .i8x16_narrow_i16x8 = .{ .sign = .signed, .lhs = 36, .rhs = 37 } },
        .dest = 38,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.SimdNarrowSign.signed, i8_narrow.op.i8x16_narrow_i16x8.sign);
    try std.testing.expectEqual(@as(VReg, 36), i8_narrow.op.i8x16_narrow_i16x8.lhs);
    try std.testing.expectEqual(@as(VReg, 37), i8_narrow.op.i8x16_narrow_i16x8.rhs);

    const i16_narrow = Inst{
        .op = .{ .i16x8_narrow_i32x4 = .{ .sign = .unsigned, .lhs = 39, .rhs = 40 } },
        .dest = 41,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.SimdNarrowSign.unsigned, i16_narrow.op.i16x8_narrow_i32x4.sign);

    const i16_extract = Inst{
        .op = .{ .i16x8_extract_lane = .{ .vector = 18, .lane = 5, .sign = .signed } },
        .dest = 21,
        .type = .i32,
    };
    try std.testing.expectEqual(@as(u3, 5), i16_extract.op.i16x8_extract_lane.lane);
    try std.testing.expectEqual(Inst.I16x8LaneSign.signed, i16_extract.op.i16x8_extract_lane.sign);

    const i16_replace = Inst{
        .op = .{ .i16x8_replace_lane = .{ .vector = 18, .val = 21, .lane = 7 } },
        .dest = 22,
        .type = .v128,
    };
    try std.testing.expectEqual(@as(VReg, 18), i16_replace.op.i16x8_replace_lane.vector);
    try std.testing.expectEqual(@as(VReg, 21), i16_replace.op.i16x8_replace_lane.val);
    try std.testing.expectEqual(@as(u3, 7), i16_replace.op.i16x8_replace_lane.lane);

    const i64_shift = Inst{
        .op = .{ .i64x2_shift = .{ .op = .shr_u, .vector = 22, .count = 23 } },
        .dest = 24,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.I64x2ShiftOp.shr_u, i64_shift.op.i64x2_shift.op);
    try std.testing.expectEqual(@as(VReg, 22), i64_shift.op.i64x2_shift.vector);
    try std.testing.expectEqual(@as(VReg, 23), i64_shift.op.i64x2_shift.count);

    const i64_un = Inst{
        .op = .{ .i64x2_unop = .{ .op = .neg, .vector = 24 } },
        .dest = 25,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.SimdUnaryOp.neg, i64_un.op.i64x2_unop.op);
    try std.testing.expectEqual(@as(VReg, 24), i64_un.op.i64x2_unop.vector);

    const i64_bin = Inst{
        .op = .{ .i64x2_binop = .{ .op = .gt_s, .lhs = 23, .rhs = 24 } },
        .dest = 25,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.I64x2Op.gt_s, i64_bin.op.i64x2_binop.op);
    try std.testing.expectEqual(@as(VReg, 23), i64_bin.op.i64x2_binop.lhs);

    const f64_un = Inst{
        .op = .{ .f64x2_unop = .{ .op = .sqrt, .vector = 24 } },
        .dest = 26,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.F64x2UnaryOp.sqrt, f64_un.op.f64x2_unop.op);
    try std.testing.expectEqual(@as(VReg, 24), f64_un.op.f64x2_unop.vector);

    const f64_bin = Inst{
        .op = .{ .f64x2_binop = .{ .op = .div, .lhs = 24, .rhs = 25 } },
        .dest = 26,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.F64x2Op.div, f64_bin.op.f64x2_binop.op);
    try std.testing.expectEqual(@as(VReg, 24), f64_bin.op.f64x2_binop.lhs);

    const f64_convert = Inst{
        .op = .{ .f64x2_convert_low_i32x4 = .{ .sign = .signed, .vector = 26 } },
        .dest = 27,
        .type = .v128,
    };
    try std.testing.expectEqual(Inst.SimdIntToFloatSign.signed, f64_convert.op.f64x2_convert_low_i32x4.sign);
    try std.testing.expectEqual(@as(VReg, 26), f64_convert.op.f64x2_convert_low_i32x4.vector);

    const f64_promote = Inst{
        .op = .{ .f64x2_promote_low_f32x4 = .{ .vector = 26 } },
        .dest = 27,
        .type = .v128,
    };
    try std.testing.expectEqual(@as(VReg, 26), f64_promote.op.f64x2_promote_low_f32x4.vector);

    const f64_splat = Inst{
        .op = .{ .f64x2_splat = 28 },
        .dest = 29,
        .type = .v128,
    };
    try std.testing.expectEqual(@as(VReg, 28), f64_splat.op.f64x2_splat);

    const f64_extract = Inst{
        .op = .{ .f64x2_extract_lane = .{ .vector = 29, .lane = 1 } },
        .dest = 30,
        .type = .f64,
    };
    try std.testing.expectEqual(@as(VReg, 29), f64_extract.op.f64x2_extract_lane.vector);
    try std.testing.expectEqual(@as(u1, 1), f64_extract.op.f64x2_extract_lane.lane);

    const f64_replace = Inst{
        .op = .{ .f64x2_replace_lane = .{ .vector = 29, .val = 30, .lane = 0 } },
        .dest = 31,
        .type = .v128,
    };
    try std.testing.expectEqual(@as(VReg, 29), f64_replace.op.f64x2_replace_lane.vector);
    try std.testing.expectEqual(@as(VReg, 30), f64_replace.op.f64x2_replace_lane.val);
    try std.testing.expectEqual(@as(u1, 0), f64_replace.op.f64x2_replace_lane.lane);

    const i64_splat = Inst{
        .op = .{ .i64x2_splat = 26 },
        .dest = 27,
        .type = .v128,
    };
    try std.testing.expectEqual(@as(VReg, 26), i64_splat.op.i64x2_splat);

    const i64_extract = Inst{
        .op = .{ .i64x2_extract_lane = .{ .vector = 27, .lane = 1 } },
        .dest = 28,
        .type = .i64,
    };
    try std.testing.expectEqual(@as(u1, 1), i64_extract.op.i64x2_extract_lane.lane);

    const i64_replace = Inst{
        .op = .{ .i64x2_replace_lane = .{ .vector = 27, .val = 28, .lane = 1 } },
        .dest = 29,
        .type = .v128,
    };
    try std.testing.expectEqual(@as(VReg, 27), i64_replace.op.i64x2_replace_lane.vector);
    try std.testing.expectEqual(@as(VReg, 28), i64_replace.op.i64x2_replace_lane.val);
    try std.testing.expectEqual(@as(u1, 1), i64_replace.op.i64x2_replace_lane.lane);
}

test "IrModule: add multiple functions" {
    const allocator = std.testing.allocator;

    var module = IrModule.init(allocator);
    defer module.deinit();

    var f1 = IrFunction.init(allocator, 0, 1, 0);
    const b1 = try f1.newBlock();
    try f1.getBlock(b1).append(.{ .op = .{ .iconst_32 = 1 }, .dest = f1.newVReg(), .type = .i32 });

    var f2 = IrFunction.init(allocator, 2, 1, 2);
    const b2 = try f2.newBlock();
    try f2.getBlock(b2).append(.{ .op = .{ .iconst_64 = 99 }, .dest = f2.newVReg(), .type = .i64 });

    const idx1 = try module.addFunction(f1);
    const idx2 = try module.addFunction(f2);

    try std.testing.expectEqual(@as(u32, 0), idx1);
    try std.testing.expectEqual(@as(u32, 1), idx2);
    try std.testing.expectEqual(@as(usize, 2), module.functions.items.len);
}

test "IrFunction: deinit frees all blocks" {
    const allocator = std.testing.allocator;

    var func = IrFunction.init(allocator, 0, 0, 0);
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = func.newVReg() });
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 2 }, .dest = func.newVReg() });
    try func.getBlock(b2).append(.{ .op = .{ .ret = null } });

    try func.getBlock(b1).addPredecessor(b0);

    // deinit should free everything without leaks (testing.allocator checks)
    func.deinit();
}

test "IrModule: deinit frees all functions" {
    const allocator = std.testing.allocator;

    var module = IrModule.init(allocator);

    var f1 = IrFunction.init(allocator, 1, 1, 1);
    _ = try f1.newBlock();
    try f1.getBlock(0).append(.{ .op = .{ .iconst_32 = 42 }, .dest = f1.newVReg() });

    var f2 = IrFunction.init(allocator, 0, 0, 0);
    _ = try f2.newBlock();
    try f2.getBlock(0).append(.{ .op = .{ .@"unreachable" = {} } });

    _ = try module.addFunction(f1);
    _ = try module.addFunction(f2);

    // deinit should free everything without leaks
    module.deinit();
}

test "BasicBlock: predecessors tracking" {
    const allocator = std.testing.allocator;

    var func = IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    try func.getBlock(b2).addPredecessor(b0);
    try func.getBlock(b2).addPredecessor(b1);

    try std.testing.expectEqual(@as(usize, 2), func.getBlock(b2).predecessors.items.len);
    try std.testing.expectEqual(b0, func.getBlock(b2).predecessors.items[0]);
    try std.testing.expectEqual(b1, func.getBlock(b2).predecessors.items[1]);
}

test "Inst: i64x2.mul and relaxed-SIMD op shapes" {
    const mul = Inst{ .op = .{ .i64x2_binop = .{ .op = .mul, .lhs = 1, .rhs = 2 } }, .dest = 3, .type = .v128 };
    try std.testing.expectEqual(Inst.I64x2Op.mul, mul.op.i64x2_binop.op);

    const ru = Inst{ .op = .{ .simd_relaxed_unary = .{ .op = .i32x4_trunc_f32x4_s, .vector = 1 } }, .dest = 2, .type = .v128 };
    try std.testing.expectEqual(Inst.SimdRelaxedUnaryOp.i32x4_trunc_f32x4_s, ru.op.simd_relaxed_unary.op);

    const rb = Inst{ .op = .{ .simd_relaxed_binary = .{ .op = .i16x8_dot_i8x16_i7x16_s, .lhs = 1, .rhs = 2 } }, .dest = 3, .type = .v128 };
    try std.testing.expectEqual(Inst.SimdRelaxedBinaryOp.i16x8_dot_i8x16_i7x16_s, rb.op.simd_relaxed_binary.op);

    const rt = Inst{ .op = .{ .simd_relaxed_ternary = .{ .op = .f32x4_madd, .a = 1, .b = 2, .c = 3 } }, .dest = 4, .type = .v128 };
    try std.testing.expectEqual(Inst.SimdRelaxedTernaryOp.f32x4_madd, rt.op.simd_relaxed_ternary.op);
}
