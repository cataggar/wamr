//! The registers an IR instruction reads, exhaustive over every `Inst.Op`
//! variant so that a new op has to say what it reads. Re-exported by
//! `verifier.zig`.

const ir = @import("ir.zig");

/// Invoke `cb(ctx, vreg)` for every `VReg` *read* by `inst` (operands,
/// not the `dest`). Comptime-exhaustive over every `Inst.Op` variant.
pub fn forEachOperand(
    inst: ir.Inst,
    ctx: anytype,
    comptime cb: fn (@TypeOf(ctx), ir.VReg) void,
) void {
    switch (inst.op) {
        // Pure constants / nullary ops — no VReg operands.
        .iconst_32,
        .iconst_64,
        .fconst_32,
        .fconst_64,
        .v128_const,
        .local_get,
        .global_get,
        .br,
        .@"unreachable",
        .atomic_fence,
        .memory_size,
        .table_size,
        .ref_func,
        .data_drop,
        .elem_drop,
        .call_result,
        => {},

        // BinOp shape (lhs, rhs).
        .add,
        .sub,
        .mul,
        .mulhi_s,
        .mulhi_u,
        .div_s,
        .div_u,
        .rem_s,
        .rem_u,
        .@"and",
        .@"or",
        .xor,
        .shl,
        .shr_s,
        .shr_u,
        .rotl,
        .rotr,
        .eq,
        .ne,
        .lt_s,
        .lt_u,
        .gt_s,
        .gt_u,
        .le_s,
        .le_u,
        .ge_s,
        .ge_u,
        .f_min,
        .f_max,
        .f_copysign,
        .f_eq,
        .f_ne,
        .f_lt,
        .f_gt,
        .f_le,
        .f_ge,
        => |bin| {
            cb(ctx, bin.lhs);
            cb(ctx, bin.rhs);
        },
        .add128_hi, .sub128_hi => |w| {
            cb(ctx, w.lhs_lo);
            cb(ctx, w.lhs_hi);
            cb(ctx, w.rhs_lo);
            cb(ctx, w.rhs_hi);
        },

        // SIMD bin/un/lane shapes. Each opcode's payload is a distinct type
        // so we can't combine them in one match arm — list them out instead.
        .v128_bitwise => |bin| {
            cb(ctx, bin.lhs);
            cb(ctx, bin.rhs);
        },
        .v128_bitselect => |sel| {
            cb(ctx, sel.a);
            cb(ctx, sel.b);
            cb(ctx, sel.mask);
        },
        inline .i32x4_binop, .f32x4_binop, .i8x16_binop, .i16x8_binop, .i64x2_binop, .f64x2_binop, .simd_relaxed_binary => |bin| {
            cb(ctx, bin.lhs);
            cb(ctx, bin.rhs);
        },
        .simd_relaxed_unary => |un| cb(ctx, un.vector),
        .simd_relaxed_ternary => |t| {
            cb(ctx, t.a);
            cb(ctx, t.b);
            cb(ctx, t.c);
        },
        .i32x4_unop => |un| cb(ctx, un.vector),
        .f32x4_unop => |un| cb(ctx, un.vector),
        .i8x16_unop => |un| cb(ctx, un.vector),
        .i16x8_unop => |un| cb(ctx, un.vector),
        .i64x2_unop => |un| cb(ctx, un.vector),
        .f64x2_unop => |un| cb(ctx, un.vector),
        .i32x4_extadd_pairwise_i16x8 => |op| cb(ctx, op.vector),
        .i16x8_extadd_pairwise_i8x16 => |op| cb(ctx, op.vector),
        .i32x4_extend_i16x8 => |op| cb(ctx, op.vector),
        .i16x8_extend_i8x16 => |op| cb(ctx, op.vector),
        .i64x2_extend_i32x4 => |op| cb(ctx, op.vector),
        .i32x4_trunc_sat => |op| cb(ctx, op.vector),
        .f32x4_convert_i32x4 => |op| cb(ctx, op.vector),
        .f32x4_demote_f64x2_zero => |op| cb(ctx, op.vector),
        .f64x2_convert_low_i32x4 => |op| cb(ctx, op.vector),
        .f64x2_promote_low_f32x4 => |op| cb(ctx, op.vector),
        .i32x4_dot_i16x8_s => |op| {
            cb(ctx, op.lhs);
            cb(ctx, op.rhs);
        },
        .i32x4_extmul_i16x8 => |op| {
            cb(ctx, op.lhs);
            cb(ctx, op.rhs);
        },
        .i16x8_extmul_i8x16 => |op| {
            cb(ctx, op.lhs);
            cb(ctx, op.rhs);
        },
        .i64x2_extmul_i32x4 => |op| {
            cb(ctx, op.lhs);
            cb(ctx, op.rhs);
        },
        .i8x16_shuffle => |op| {
            cb(ctx, op.lhs);
            cb(ctx, op.rhs);
        },
        .i8x16_narrow_i16x8 => |op| {
            cb(ctx, op.lhs);
            cb(ctx, op.rhs);
        },
        .i16x8_narrow_i32x4 => |op| {
            cb(ctx, op.lhs);
            cb(ctx, op.rhs);
        },
        .i8x16_swizzle => |op| {
            cb(ctx, op.vector);
            cb(ctx, op.indices);
        },
        .i8x16_shift => |shift| {
            cb(ctx, shift.vector);
            cb(ctx, shift.count);
        },
        .i16x8_shift => |shift| {
            cb(ctx, shift.vector);
            cb(ctx, shift.count);
        },
        .i32x4_shift => |shift| {
            cb(ctx, shift.vector);
            cb(ctx, shift.count);
        },
        .i64x2_shift => |shift| {
            cb(ctx, shift.vector);
            cb(ctx, shift.count);
        },
        .simd_all_true => |op| cb(ctx, op.vector),
        .simd_bitmask => |op| cb(ctx, op.vector),
        .i32x4_extract_lane => |lane| cb(ctx, lane.vector),
        .f32x4_extract_lane => |lane| cb(ctx, lane.vector),
        .i8x16_extract_lane => |lane| cb(ctx, lane.vector),
        .i16x8_extract_lane => |lane| cb(ctx, lane.vector),
        .i64x2_extract_lane => |lane| cb(ctx, lane.vector),
        .f64x2_extract_lane => |lane| cb(ctx, lane.vector),
        .i32x4_replace_lane => |lane| {
            cb(ctx, lane.vector);
            cb(ctx, lane.val);
        },
        .f32x4_replace_lane => |lane| {
            cb(ctx, lane.vector);
            cb(ctx, lane.val);
        },
        .i8x16_replace_lane => |lane| {
            cb(ctx, lane.vector);
            cb(ctx, lane.val);
        },
        .i16x8_replace_lane => |lane| {
            cb(ctx, lane.vector);
            cb(ctx, lane.val);
        },
        .i64x2_replace_lane => |lane| {
            cb(ctx, lane.vector);
            cb(ctx, lane.val);
        },
        .f64x2_replace_lane => |lane| {
            cb(ctx, lane.vector);
            cb(ctx, lane.val);
        },

        // Single-operand unary ops (where the variant payload is a bare VReg).
        .clz,
        .ctz,
        .popcnt,
        .eqz,
        .wrap_i64,
        .extend_i32_s,
        .extend_i32_u,
        .extend8_s,
        .extend16_s,
        .extend32_s,
        .f_neg,
        .f_abs,
        .f_sqrt,
        .f_ceil,
        .f_floor,
        .f_trunc,
        .f_nearest,
        .trunc_f32_s,
        .trunc_f32_u,
        .trunc_f64_s,
        .trunc_f64_u,
        .convert_s,
        .convert_u,
        .convert_i32_s,
        .convert_i64_s,
        .convert_i32_u,
        .convert_i64_u,
        .demote_f64,
        .promote_f32,
        .reinterpret,
        .trunc_sat_f32_s,
        .trunc_sat_f32_u,
        .trunc_sat_f64_s,
        .trunc_sat_f64_u,
        .v128_not,
        .v128_any_true,
        .i32x4_splat,
        .f32x4_splat,
        .i8x16_splat,
        .i16x8_splat,
        .i64x2_splat,
        .f64x2_splat,
        => |vreg| cb(ctx, vreg),
        .memory_grow => |memory| cb(ctx, memory.pages),

        .local_set => |ls| cb(ctx, ls.val),
        .global_set => |gs| cb(ctx, gs.val),

        .load => |ld| cb(ctx, ld.base),
        .lea => |l| {
            cb(ctx, l.base);
            cb(ctx, l.index);
        },
        .v128_load => |ld| cb(ctx, ld.base),
        .v128_load_splat => |ld| cb(ctx, ld.base),
        .v128_load_zero => |ld| cb(ctx, ld.base),
        .v128_load_extend => |ld| cb(ctx, ld.base),
        .v128_load_lane => |ld| {
            cb(ctx, ld.base);
            cb(ctx, ld.vector);
        },
        .store => |st| {
            cb(ctx, st.base);
            cb(ctx, st.val);
        },
        .v128_store => |st| {
            cb(ctx, st.base);
            cb(ctx, st.val);
        },
        .v128_store_lane => |st| {
            cb(ctx, st.base);
            cb(ctx, st.vector);
        },

        .br_if => |bi| cb(ctx, bi.cond),
        .br_table => |bt| cb(ctx, bt.index),

        .ret => |maybe| if (maybe) |v| cb(ctx, v),
        .ret_multi => |vregs| {
            for (vregs) |v| cb(ctx, v);
        },

        .call => |cl| {
            for (cl.args) |a| cb(ctx, a);
        },
        .call_indirect => |ci| {
            cb(ctx, ci.elem_idx);
            for (ci.args) |a| cb(ctx, a);
        },
        .call_ref => |cr| {
            cb(ctx, cr.func_ref);
            for (cr.args) |a| cb(ctx, a);
        },
        .select => |sel| {
            cb(ctx, sel.cond);
            cb(ctx, sel.if_true);
            cb(ctx, sel.if_false);
        },

        .atomic_load => |al| cb(ctx, al.base),
        .atomic_store => |ast| {
            cb(ctx, ast.base);
            cb(ctx, ast.val);
        },
        .atomic_rmw => |ar| {
            cb(ctx, ar.base);
            cb(ctx, ar.val);
        },
        .atomic_cmpxchg => |ac| {
            cb(ctx, ac.base);
            cb(ctx, ac.expected);
            cb(ctx, ac.replacement);
        },
        .atomic_notify => |an| {
            cb(ctx, an.base);
            cb(ctx, an.count);
        },
        .atomic_wait => |aw| {
            cb(ctx, aw.base);
            cb(ctx, aw.expected);
            cb(ctx, aw.timeout);
        },

        .memory_copy => |mc| {
            cb(ctx, mc.dst);
            cb(ctx, mc.src);
            cb(ctx, mc.len);
        },
        .memory_fill => |mf| {
            cb(ctx, mf.dst);
            cb(ctx, mf.val);
            cb(ctx, mf.len);
        },
        .memory_init => |mi| {
            cb(ctx, mi.dst);
            cb(ctx, mi.src);
            cb(ctx, mi.len);
        },
        .table_get => |tg| cb(ctx, tg.idx),
        .table_set => |ts| {
            cb(ctx, ts.idx);
            cb(ctx, ts.val);
        },
        .table_grow => |tg| {
            cb(ctx, tg.init);
            cb(ctx, tg.delta);
        },
        .table_fill => |tf| @import("verifier_tables.zig").forEachFillOperand(tf, ctx, cb),
        .table_init => |ti| {
            cb(ctx, ti.dst);
            cb(ctx, ti.src);
            cb(ctx, ti.len);
        },

        .phi => |edges| {
            for (edges) |e| cb(ctx, e.val);
        },
        .parallel_copy => |pairs| {
            for (pairs) |p| cb(ctx, p.src);
        },

        // #672 EH ops.
        .try_table_begin, .try_table_end => {},
        .throw => |th| for (th.args) |a| cb(ctx, a),
        .throw_ref => |v| cb(ctx, v),
    }
}
