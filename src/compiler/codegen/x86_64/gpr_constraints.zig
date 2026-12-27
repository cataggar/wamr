//! Per-instruction register constraints for the x86-64 split allocator.
//!
//! `traits` is the single description of which allocatable registers an
//! emitter in `compile.zig` / `fp_lower.zig` / `simd*.zig` may write besides
//! its destination. It is deliberately deny-by-default: an op that is not
//! listed is assumed to use every shared scratch register while reading its
//! operands and while writing its result. Moving an op into the permissive
//! arms requires reading its emitter for uses of anything other than the
//! destination and the registers that are never allocated: rax, rcx, xmm0,
//! xmm1 and, next to v128 values, xmm13..xmm15.
//!
//! The allocator runs once per register bank, and each run sees only the
//! constraints of its own bank.

const std = @import("std");
const ir = @import("../../ir/ir.zig");
const emit = @import("emit.zig");
const bulk_mem = @import("bulk_mem.zig");
const range_split = @import("../../ir/range_split.zig");

/// Set of registers, one bit per index into the allocatable register list.
pub const RegMask = u32;

pub const max_arg_regs = 5;

pub const Bank = enum {
    gpr,
    /// f32, f64 and v128 values.
    xmm,
};

/// Register-file description plus the lowering options that decide which
/// path an emitter takes.
pub const Env = struct {
    bank: Bank = .gpr,
    /// Allocatable registers by allocator index.
    regs: []const u8,
    /// Registers a call preserves / destroys. A register in neither set is
    /// never allocated.
    callee_saved: RegMask,
    call_clobbered: RegMask,
    /// A value may have its home in a register that calls destroy: it is saved
    /// and restored in the blocks that contain them. Worthwhile where calls
    /// preserve few registers or none.
    split_homes_at_calls: bool = false,
    /// Registers holding wasm call arguments 0.., or null when the ABI
    /// register is not allocatable.
    arg_regs: [max_arg_regs]?u8 = @splat(null),
    /// Loads and stores need no inline bounds check.
    guard_page_bounds_elision: bool,
    /// A `memory.copy` of a constant length up to this is expanded inline.
    max_inline_copy: u32,

    pub fn index(self: *const Env, reg: emit.Reg) ?u8 {
        for (self.regs, 0..) |r, i| if (r == @backingInt(reg)) return @intCast(i);
        return null;
    }

    pub fn mask(self: *const Env, regs: []const emit.Reg) RegMask {
        var m: RegMask = 0;
        for (regs) |r| if (self.index(r)) |i| {
            m |= bit(i);
        };
        return m;
    }
};

pub fn bit(i: u8) RegMask {
    return @as(RegMask, 1) << @intCast(i);
}

pub const Late = enum { none, rhs, all };

pub const Traits = struct {
    /// Written while operands are still being read: neither an operand, nor
    /// the result, nor a value live across the instruction may be there.
    scratch: RegMask = 0,
    /// Written after every operand has been consumed and before the result is
    /// stored (a call): only values live across the instruction must avoid it.
    clobber: RegMask = 0,
    /// Operands still read after the emitter starts writing the destination,
    /// which therefore cannot share its register.
    late: Late = .none,
    /// The emitter is two-address: reusing a dying operand's register for the
    /// result saves a copy.
    reuse: enum { none, lhs, any } = .none,
};

/// The constant length of a `memory.copy` that is expanded inline.
fn inlineCopyLen(env: *const Env, consts: anytype, len: ir.VReg) ?u32 {
    const v = consts.get(len) orelse return null;
    return if (v >= 0 and v <= env.max_inline_copy) @intCast(v) else null;
}

/// `consts.get(vreg) ?i64` must return the value of a constant vreg.
pub fn traits(env: *const Env, consts: anytype, inst: ir.Inst) Traits {
    return switch (env.bank) {
        .gpr => gprTraits(env, consts, inst),
        .xmm => xmmTraits(env, consts, inst),
    };
}

const SimdKind = union(enum) {
    none,
    compute,
    /// Whether the access needs no bounds check.
    memory: bool,
};

/// Vector ops. Their emitters take temporaries only from the registers that
/// are never allocated.
fn simdKind(op: ir.Inst.Op) SimdKind {
    return switch (op) {
        .v128_const,
        .v128_not,
        .v128_bitwise,
        .v128_bitselect,
        .v128_any_true,
        .simd_all_true,
        .simd_bitmask,
        .simd_relaxed_unary,
        .simd_relaxed_binary,
        .simd_relaxed_ternary,
        .i8x16_binop,
        .i8x16_unop,
        .i8x16_shift,
        .i8x16_shuffle,
        .i8x16_swizzle,
        .i8x16_splat,
        .i8x16_extract_lane,
        .i8x16_replace_lane,
        .i8x16_narrow_i16x8,
        .i16x8_binop,
        .i16x8_unop,
        .i16x8_shift,
        .i16x8_splat,
        .i16x8_extract_lane,
        .i16x8_replace_lane,
        .i16x8_narrow_i32x4,
        .i16x8_extend_i8x16,
        .i16x8_extmul_i8x16,
        .i16x8_extadd_pairwise_i8x16,
        .i32x4_binop,
        .i32x4_unop,
        .i32x4_shift,
        .i32x4_splat,
        .i32x4_extract_lane,
        .i32x4_replace_lane,
        .i32x4_extend_i16x8,
        .i32x4_extmul_i16x8,
        .i32x4_extadd_pairwise_i16x8,
        .i32x4_dot_i16x8_s,
        .i32x4_trunc_sat,
        .i64x2_binop,
        .i64x2_unop,
        .i64x2_shift,
        .i64x2_splat,
        .i64x2_extract_lane,
        .i64x2_replace_lane,
        .i64x2_extend_i32x4,
        .i64x2_extmul_i32x4,
        .f32x4_binop,
        .f32x4_unop,
        .f32x4_splat,
        .f32x4_extract_lane,
        .f32x4_replace_lane,
        .f32x4_convert_i32x4,
        .f32x4_demote_f64x2_zero,
        .f64x2_binop,
        .f64x2_unop,
        .f64x2_splat,
        .f64x2_extract_lane,
        .f64x2_replace_lane,
        .f64x2_convert_low_i32x4,
        .f64x2_promote_low_f32x4,
        => .compute,
        inline .v128_load,
        .v128_load_splat,
        .v128_load_zero,
        .v128_load_extend,
        .v128_load_lane,
        .v128_store,
        .v128_store_lane,
        => |m| .{ .memory = m.bounds_known },
        else => .none,
    };
}

fn simdMemoryIndex(op: ir.Inst.Op) u32 {
    return switch (op) {
        inline .v128_load,
        .v128_load_splat,
        .v128_load_zero,
        .v128_load_extend,
        .v128_load_lane,
        .v128_store,
        .v128_store_lane,
        => |memory| memory.memory_idx,
        else => 0,
    };
}

/// Traits of a load or store without an inline bounds check, or null when it
/// has one. Another memory than 0 takes its base from the VmCtx through r10.
fn uncheckedAccess(env: *const Env, memory_idx: u32, bounds_known: bool, offset: u32) ?Traits {
    if (!(bounds_known or (memory_idx == 0 and env.guard_page_bounds_elision))) return null;
    if (offset > std.math.maxInt(i32)) return null;
    return if (memory_idx == 0) .{} else .{ .scratch = env.mask(&.{.r10}) };
}

/// Operands of the vector ops that are computed in place, as
/// `dest = first op second`. A result in the register of the second is correct,
/// but takes an extra copy.
fn vectorPair(op: ir.Inst.Op) ?[2]ir.VReg {
    const swapped = switch (op) {
        .v128_bitwise => |b| b.op == .andnot,
        inline .i8x16_binop, .i16x8_binop, .i32x4_binop, .i64x2_binop => |b| b.op == .lt_s,
        inline .f32x4_binop, .f64x2_binop => |b| switch (b.op) {
            .pmin, .pmax, .gt, .ge => true,
            else => false,
        },
        .simd_relaxed_binary => |b| b.op != .i8x16_swizzle and b.op != .i16x8_q15mulr_s,
        else => false,
    };
    return switch (op) {
        inline .v128_bitwise,
        .i8x16_binop,
        .i16x8_binop,
        .i32x4_binop,
        .i64x2_binop,
        .f32x4_binop,
        .f64x2_binop,
        .i8x16_narrow_i16x8,
        .i16x8_narrow_i32x4,
        .i32x4_dot_i16x8_s,
        .simd_relaxed_binary,
        => |b| if (swapped) .{ b.rhs, b.lhs } else .{ b.lhs, b.rhs },
        else => null,
    };
}

/// The operand that the other two-address vector ops start from.
fn vectorSource(op: ir.Inst.Op) ?ir.VReg {
    return switch (op) {
        .v128_not => |v| v,
        inline .i8x16_shift,
        .i16x8_shift,
        .i32x4_shift,
        .i64x2_shift,
        .f32x4_unop,
        .f64x2_unop,
        .i8x16_replace_lane,
        .i16x8_replace_lane,
        .i32x4_replace_lane,
        .i64x2_replace_lane,
        .f32x4_replace_lane,
        .f64x2_replace_lane,
        .v128_load_lane,
        => |o| o.vector,
        else => null,
    };
}

fn gprTraits(env: *const Env, consts: anytype, inst: ir.Inst) Traits {
    const tmp = env.mask(&.{ .r10, .r11 });
    const float = inst.type == .f32 or inst.type == .f64;
    const opaque_op: Traits = .{ .scratch = tmp, .late = .all };
    switch (simdKind(inst.op)) {
        .none => {},
        .compute => return .{},
        .memory => |bounds_known| return uncheckedAccess(env, simdMemoryIndex(inst.op), bounds_known, 0) orelse opaque_op,
    }
    return switch (inst.op) {
        .iconst_32,
        .iconst_64,
        .fconst_32,
        .fconst_64,
        .br,
        .br_if,
        .parallel_copy,
        .local_get,
        .local_set,
        .ret,
        .memory_size,
        .call_result,
        => .{},

        // Float operands and results rarely are in this bank at all.
        .add, .mul, .@"and", .@"or", .xor => if (float) .{} else .{ .reuse = .any },
        .sub => if (float) .{} else .{ .late = .rhs, .reuse = .lhs },
        .f_neg,
        .f_abs,
        .f_sqrt,
        .f_ceil,
        .f_floor,
        .f_trunc,
        .f_nearest,
        .f_min,
        .f_max,
        .f_copysign,
        .f_eq,
        .f_ne,
        .f_lt,
        .f_gt,
        .f_le,
        .f_ge,
        .demote_f64,
        .promote_f32,
        .convert_i32_s,
        .convert_i32_u,
        .convert_i64_s,
        .convert_i64_u,
        .trunc_f32_s,
        .trunc_f32_u,
        .trunc_f64_s,
        .trunc_f64_u,
        .trunc_sat_f32_s,
        .trunc_sat_f32_u,
        .trunc_sat_f64_s,
        .trunc_sat_f64_u,
        => .{},
        .shl, .shr_s, .shr_u, .rotl, .rotr => |b| .{ .reuse = if (consts.get(b.rhs) != null) .lhs else .none },
        .clz, .ctz, .popcnt => .{},
        .wrap_i64,
        .extend_i32_s,
        .extend_i32_u,
        .extend8_s,
        .extend16_s,
        .extend32_s,
        .reinterpret,
        => .{ .reuse = .any },
        .eqz => .{},
        .eq, .ne, .lt_s, .lt_u, .gt_s, .gt_u, .le_s, .le_u, .ge_s, .ge_u => .{},
        .lea => .{},
        .select => .{ .reuse = .any },
        .global_get, .global_set, .table_size, .ref_func => .{ .scratch = env.mask(&.{.r10}) },

        .load => |ld| uncheckedAccess(env, ld.memory_idx, ld.bounds_known, ld.offset) orelse opaque_op,
        .store => |st| uncheckedAccess(env, st.memory_idx, st.bounds_known, st.offset) orelse opaque_op,

        // rdx:rax is the implicit dividend; r11 stages INT64_MIN.
        .div_s, .div_u, .rem_s, .rem_u => if (float)
            .{}
        else
            .{ .scratch = tmp | env.mask(&.{.rdx}), .late = .all },
        // The product lands in rdx:rax while the right operand is read.
        .mulhi_s, .mulhi_u => .{ .scratch = env.mask(&.{.rdx}) },
        // Two-address on the high halves; r11 stages an operand when the
        // result is in the frame.
        .add128_hi, .sub128_hi => .{ .scratch = env.mask(&.{.r11}), .late = .rhs, .reuse = .lhs },

        .atomic_rmw, .atomic_cmpxchg => .{ .scratch = tmp | env.mask(&.{ .rdx, .r8 }), .late = .all },

        // Arguments are moved by a parallel copy before anything is
        // clobbered, so they may sit in call-clobbered registers.
        .call, .call_indirect, .call_ref => .{ .scratch = tmp, .clobber = env.call_clobbered },
        .memory_copy => |mc| if (mc.dst_memory_idx == 0 and mc.src_memory_idx == 0 and inlineCopyLen(env, consts, mc.len) != null)
            opaque_op
        else
            .{ .scratch = tmp, .clobber = env.call_clobbered },
        .memory_fill => |mf| if (mf.memory_idx == 0)
            opaque_op
        else
            .{ .scratch = tmp | env.call_clobbered, .late = .all },

        // Host helpers that marshal operands one at a time: keep operands out
        // of every register the marshalling sequence may overwrite.
        .memory_grow,
        .table_grow,
        .table_fill,
        .table_set,
        .table_init,
        .elem_drop,
        .memory_init,
        .data_drop,
        .atomic_notify,
        .atomic_wait,
        => .{ .scratch = tmp | env.call_clobbered, .late = .all },

        else => opaque_op,
    };
}

fn xmmTraits(env: *const Env, consts: anytype, inst: ir.Inst) Traits {
    if (vectorPair(inst.op) != null) return .{ .late = .rhs, .reuse = .lhs };
    // The other vector emitters read every operand before they write the result.
    if (simdKind(inst.op) != .none) return .{ .reuse = .lhs };
    return switch (inst.op) {
        // Arguments are moved out before the call destroys anything.
        .call, .call_indirect, .call_ref => .{ .clobber = env.call_clobbered },
        .memory_copy => |mc| if (mc.dst_memory_idx == 0 and mc.src_memory_idx == 0 and inlineCopyLen(env, consts, mc.len) != null) blk: {
            const len = inlineCopyLen(env, consts, mc.len).?;
            var t: Traits = .{ .late = .all };
            for (env.regs, 0..) |r, i| if (bulk_mem.copyUsesXmm(len, r)) {
                t.scratch |= bit(@intCast(i));
            };
            break :blk t;
        } else .{ .clobber = env.call_clobbered },
        .memory_fill => |mf| if (mf.memory_idx != 0) .{ .clobber = env.call_clobbered } else .{},
        // Host helpers without operands in this bank.
        .memory_grow,
        .memory_init,
        .data_drop,
        .table_set,
        .table_grow,
        .table_fill,
        .table_init,
        .elem_drop,
        .atomic_notify,
        .atomic_wait,
        => .{ .clobber = env.call_clobbered },

        // `fp_lower.zig` accepts any overlap, but computing into the register
        // of the right operand takes an extra copy.
        .add, .sub, .mul, .div_s, .f_min, .f_max => .{ .late = .rhs, .reuse = .lhs },
        .f_neg,
        .f_abs,
        .f_sqrt,
        .f_ceil,
        .f_floor,
        .f_trunc,
        .f_nearest,
        .f_copysign,
        .demote_f64,
        .promote_f32,
        => .{ .reuse = .any },
        .select => if (inst.type == .v128) .{} else .{ .reuse = .any },

        .iconst_32,
        .iconst_64,
        .fconst_32,
        .fconst_64,
        .br,
        .br_if,
        .br_table,
        .ret,
        .ret_multi,
        .@"unreachable",
        .parallel_copy,
        .local_get,
        .local_set,
        .global_get,
        .global_set,
        .call_result,
        .load,
        .store,
        .memory_size,
        .lea,
        .mulhi_s,
        .mulhi_u,
        .add128_hi,
        .sub128_hi,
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
        .clz,
        .ctz,
        .popcnt,
        .eqz,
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
        .extend8_s,
        .extend16_s,
        .extend32_s,
        .extend_i32_s,
        .extend_i32_u,
        .wrap_i64,
        .reinterpret,
        .f_eq,
        .f_ne,
        .f_lt,
        .f_gt,
        .f_le,
        .f_ge,
        .convert_i32_s,
        .convert_i32_u,
        .convert_i64_s,
        .convert_i64_u,
        .trunc_f32_s,
        .trunc_f32_u,
        .trunc_f64_s,
        .trunc_f64_u,
        .trunc_sat_f32_s,
        .trunc_sat_f32_u,
        .trunc_sat_f64_s,
        .trunc_sat_f64_u,
        => .{},

        // Anything else might call out while reading its operands.
        else => .{ .scratch = env.call_clobbered, .late = .all },
    };
}

/// Whether `v`'s register is still read after the destination is written.
pub fn isLate(t: Traits, inst: ir.Inst, v: ir.VReg) bool {
    return switch (t.late) {
        .none => false,
        .all => true,
        .rhs => switch (inst.op) {
            .add, .sub, .mul, .div_s, .f_min, .f_max => |b| b.rhs == v,
            .add128_hi, .sub128_hi => |w| w.lhs_hi != v,
            else => if (vectorPair(inst.op)) |pair| pair[1] == v and pair[0] != v else true,
        },
    };
}

/// Whether all operands are read before the first result is written, also when
/// both are in the frame. Emitters promise that only for registers.
pub fn readsBeforeWriting(_: *const Env, inst: ir.Inst) bool {
    return inst.op == .parallel_copy;
}

/// The operand whose register a two-address result may take over.
pub fn reuseCandidates(t: Traits, inst: ir.Inst) [2]?ir.VReg {
    if (t.reuse == .none) return .{ null, null };
    return switch (inst.op) {
        .add, .sub, .mul, .@"and", .@"or", .xor, .shl, .shr_s, .shr_u, .rotl, .rotr => |b| .{
            b.lhs,
            if (t.reuse == .any) b.rhs else null,
        },
        .wrap_i64,
        .extend_i32_s,
        .extend_i32_u,
        .extend8_s,
        .extend16_s,
        .extend32_s,
        .reinterpret,
        .f_neg,
        .f_abs,
        .f_sqrt,
        .f_ceil,
        .f_floor,
        .f_trunc,
        .f_nearest,
        .demote_f64,
        .promote_f32,
        => |v| .{ v, null },
        .div_s, .f_min, .f_max, .f_copysign => |b| .{ b.lhs, null },
        .add128_hi, .sub128_hi => |w| .{ w.lhs_hi, null },
        .select => |s| .{ s.if_true, s.if_false },
        else => .{ if (vectorPair(inst.op)) |pair| pair[0] else vectorSource(inst.op), null },
    };
}

/// Allocator index of the ABI register `v` is passed in by `inst`.
pub fn argHint(env: *const Env, inst: ir.Inst, v: ir.VReg) ?u8 {
    const args = switch (inst.op) {
        .call => |c| c.args,
        .call_indirect => |c| c.args,
        .call_ref => |c| c.args,
        else => return null,
    };
    for (args[0..@min(args.len, max_arg_regs)], 0..) |a, i| {
        if (a == v) return env.arg_regs[i];
    }
    return null;
}

/// True when every use of the constant `v` in `inst` is encoded as an
/// immediate. The allocator does not count such a use, so the emitter must
/// not consult `v`'s location for it: that may be stale. Mirrors the
/// `const_vals` lookups in `compileInstRA`; a false negative only costs a
/// register or a rematerialization.
pub fn foldsConst(env: *const Env, inst: ir.Inst, v: ir.VReg, val: i64) bool {
    // Float constants are literal operands everywhere.
    if (env.bank == .xmm) return true;
    const imm32 = val >= std.math.minInt(i32) and val <= std.math.maxInt(i32);
    const int = inst.type == .i32 or inst.type == .i64;
    switch (inst.op) {
        .add,
        .sub,
        .mul,
        .@"and",
        .@"or",
        .xor,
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
        => |b| return int and imm32 and b.rhs == v and b.lhs != v,
        .shl, .shr_s, .shr_u, .rotl, .rotr => |b| return b.rhs == v and b.lhs != v,
        .memory_copy => |mc| return mc.dst_memory_idx == 0 and mc.src_memory_idx == 0 and mc.len == v and mc.dst != v and mc.src != v and val >= 0 and val <= env.max_inline_copy,
        .memory_fill => |mf| return mf.memory_idx == 0 and mf.dst != v and (mf.len != v or (val >= 0 and val <= std.math.maxInt(u32))),
        .load => |ld| return ld.memory_idx == 0 and (ld.bounds_known or env.guard_page_bounds_elision) and foldsAddress(val, ld.offset),
        .store => |st| return st.memory_idx == 0 and st.val != v and (st.bounds_known or env.guard_page_bounds_elision) and foldsAddress(val, st.offset),
        .parallel_copy => return movImm(val),
        else => return false,
    }
}

fn foldsAddress(base: i64, offset: u32) bool {
    return @as(u64, @as(u32, @truncate(@as(u64, @bitCast(base))))) + offset <= std.math.maxInt(i32);
}

/// Constants a single `mov r, imm32` materializes.
fn movImm(val: i64) bool {
    return val >= std.math.minInt(i32) and val <= std.math.maxInt(u32);
}

/// Calls `visit(ctx, vreg)` for each operand whose location `inst` reads.
pub const forEachUse = range_split.forEachUseInst;

test "copy of a constant length declares every XMM temporary" {
    const regs = [_]u8{ 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const env: Env = .{
        .bank = .xmm,
        .regs = &regs,
        .callee_saved = 0,
        .call_clobbered = 0,
        .guard_page_bounds_elision = false,
        .max_inline_copy = bulk_mem.max_inline_copy,
    };
    var consts = std.AutoHashMap(ir.VReg, i64).init(std.testing.allocator);
    defer consts.deinit();

    for (0..bulk_mem.max_inline_copy + 1) |len| {
        try consts.put(2, @intCast(len));
        const got = traits(&env, &consts, .{
            .op = .{ .memory_copy = .{ .dst = 0, .src = 1, .len = 2 } },
            .type = .void,
        });
        var expected: RegMask = 0;
        for (regs, 0..) |reg, i| {
            if (bulk_mem.copyUsesXmm(@intCast(len), reg)) expected |= bit(@intCast(i));
        }
        try std.testing.expectEqual(expected, got.scratch);
        try std.testing.expectEqual(Late.all, got.late);
    }
}
