//! Unified x86-64 SIMD-128 & Relaxed-SIMD instruction dispatcher and
//! v128-aware local / global / call / return helpers (#1143).

const std = @import("std");
const builtin = @import("builtin");
const ir = @import("../../ir/ir.zig");
const regalloc = @import("../../ir/regalloc.zig");
const emit = @import("emit.zig");
pub const simd_emit = @import("simd_emit.zig");
pub const abi = @import("simd_abi.zig");
pub const mem_lane = @import("simd_mem_lane.zig");
pub const simd_int = @import("simd_int.zig");
pub const simd_float = @import("simd_float.zig");

pub const SimdCtx = struct {
    scalar_alloc: *const regalloc.AllocResult,
    v128_alloc: *const regalloc.AllocResult,
    vreg_types: *const std.AutoHashMap(ir.VReg, ir.IrType),
    const_vals: *const std.AutoHashMap(ir.VReg, i64),
    clean_u32_vregs: *const std.AutoHashMap(ir.VReg, void),
    local_layout: *const abi.LocalFrameLayout,
    call_result_layout: *const abi.CallResultScratchLayout,
    func_types: []const ir.IrFuncType,
    func_type_indices: []const u32,
    win64_used_xmms: [abi.win64_callee_saved_xmms.len]bool,
    win64_xmm_save_off: i32,
    guard_page_bounds_elision: bool,
    emit_bounds_check: mem_lane.BoundsCheckFn,

    pub fn memCtx(self: *const SimdCtx) mem_lane.MemCtx {
        return .{
            .scalar_alloc = self.scalar_alloc,
            .v128_alloc = self.v128_alloc,
            .const_vals = self.const_vals,
            .clean_u32_vregs = self.clean_u32_vregs,
            .guard_page_bounds_elision = self.guard_page_bounds_elision,
            .emit_bounds_check = self.emit_bounds_check,
        };
    }
};

pub const CallPatchOut = struct { patch_offset: usize, target_func_idx: u32 };

pub const TypedCallTarget = union(enum) {
    direct: u32, // local function index (func_idx - import_count)
    indirect_r11,
    import_rax,
};

pub fn emitTypedCall(
    code: *emit.CodeBuffer,
    inst: ir.Inst,
    args: []const ir.VReg,
    declared_params: []const ir.IrType,
    has_hrp: bool,
    tail: bool,
    target: TypedCallTarget,
    sctx: *const SimdCtx,
    callee_saved_regs: []const emit.Reg,
    used_callee_saved: []const bool,
    uses_memory_base: bool,
    vmctx_membase_field: i32,
    call_patch_out: *?CallPatchOut,
) !void {
    call_patch_out.* = null;
    var plan = try abi.buildCallAbiPlan(args, declared_params, sctx.vreg_types, has_hrp, code.allocator);
    defer plan.deinit();

    const shadow: u32 = if (comptime builtin.os.tag == .windows) 32 else 0;
    const hrp_on_stack = if (plan.hrp) |h| h == .stack else false;
    const can_real_tail = tail and plan.stack_size == 0 and !hrp_on_stack and target != .import_rax;
    const stack_adjust: u32 = if (plan.stack_size > 0 or shadow > 0)
        abi.alignForwardU32(shadow + plan.stack_size, 16)
    else
        0;

    if (!can_real_tail and stack_adjust > 0) try code.subRegImm32(.rsp, @intCast(stack_adjust));
    try abi.emitTypedCallStackArgs(code, sctx.scalar_alloc, sctx.v128_alloc, sctx.const_vals, args, &plan, shadow);
    try abi.emitV128CallRegArgMoves(code, sctx.v128_alloc, args, &plan);
    try abi.emitTypedScalarCallRegArgMoves(code, sctx.scalar_alloc, sctx.const_vals, args, &plan);
    try code.movRegReg(abi.param_regs[0], .rbx);
    try abi.emitTypedCallHrp(
        code,
        &plan,
        shadow,
        sctx.call_result_layout.scratch_base_off,
        sctx.local_layout.hrp_save_off,
        tail,
    );

    if (can_real_tail) {
        try abi.emitWin64XmmRestore(code, sctx.win64_xmm_save_off, sctx.win64_used_xmms);
        var ci_t: usize = callee_saved_regs.len;
        while (ci_t > 0) {
            ci_t -= 1;
            if (used_callee_saved[ci_t]) try code.popReg(callee_saved_regs[ci_t]);
        }
        try code.movRegReg(.rsp, .rbp);
        try code.popReg(.rbp);
        switch (target) {
            .direct => |local_idx| {
                try code.emitByte(0xE9); // JMP rel32
                const patch_off = code.len();
                try code.emitI32(0);
                call_patch_out.* = .{ .patch_offset = patch_off, .target_func_idx = local_idx };
            },
            .indirect_r11 => try code.jmpReg(.r11),
            .import_rax => unreachable,
        }
        return;
    }

    switch (target) {
        .direct => |local_idx| {
            try code.emitByte(0xE8); // CALL rel32
            const patch_off = code.len();
            try code.emitI32(0);
            call_patch_out.* = .{ .patch_offset = patch_off, .target_func_idx = local_idx };
        },
        .indirect_r11 => try code.callReg(.r11),
        .import_rax => try code.callReg(.rax),
    }
    if (stack_adjust > 0) try code.addRegImm32(.rsp, @intCast(stack_adjust));

    if (tail) {
        try abi.emitWin64XmmRestore(code, sctx.win64_xmm_save_off, sctx.win64_used_xmms);
        var ci_f: usize = callee_saved_regs.len;
        while (ci_f > 0) {
            ci_f -= 1;
            if (used_callee_saved[ci_f]) try code.popReg(callee_saved_regs[ci_f]);
        }
        try code.emitEpilogue();
        return;
    }

    if (uses_memory_base) {
        try code.movRegMem(.r15, .rbx, vmctx_membase_field);
    }

    if (inst.dest) |dest| {
        if (inst.type == .v128) {
            try abi.writeDefV128(code, sctx.v128_alloc, dest, abi.v128_ret_reg);
        } else if (inst.type == .i32) {
            if (sctx.scalar_alloc.get(dest)) |loc| switch (loc) {
                .reg => |preg| try code.movRegReg32(@fromBackingInt(@intCast(preg)), .rax),
                .stack => |off| {
                    try code.zeroExtend32(.rax);
                    try code.movMemReg(.rbp, off, .rax);
                },
            };
        } else {
            try abi.writeDefScalar(code, sctx.scalar_alloc, dest, .rax);
        }
    }
}

pub fn emitTypedCallResult(code: *emit.CodeBuffer, inst: ir.Inst, idx: u8, sctx: *const SimdCtx) !void {
    const dest = inst.dest orelse return;
    const rel_off = sctx.call_result_layout.offsets.get(dest) orelse (@as(u32, idx) * 8);
    const disp: i32 = sctx.call_result_layout.scratch_base_off + @as(i32, @intCast(rel_off));
    if (inst.type == .v128) {
        const dr = abi.destV128(sctx.v128_alloc, dest, abi.v128_tmp0);
        try simd_emit.movdquLoad(code, dr, .rbp, disp);
        try abi.writeDefV128(code, sctx.v128_alloc, dest, dr);
    } else {
        const dr = abi.destScalar(sctx.scalar_alloc, dest);
        if (inst.type == .i32) {
            try code.movRegMem32(dr, .rbp, disp);
        } else {
            try code.movRegMem(dr, .rbp, disp);
        }
        try abi.writeDefScalar(code, sctx.scalar_alloc, dest, dr);
    }
}

fn shiftKindI8(op: ir.Inst.I8x16ShiftOp) simd_int.ShiftKind {
    return switch (op) {
        .shl => .shl,
        .shr_s => .shr_s,
        .shr_u => .shr_u,
    };
}

fn shiftKindI16(op: ir.Inst.I16x8ShiftOp) simd_int.ShiftKind {
    return switch (op) {
        .shl => .shl,
        .shr_s => .shr_s,
        .shr_u => .shr_u,
    };
}

fn shiftKindI32(op: ir.Inst.I32x4ShiftOp) simd_int.ShiftKind {
    return switch (op) {
        .shl => .shl,
        .shr_s => .shr_s,
        .shr_u => .shr_u,
    };
}

fn shiftKindI64(op: ir.Inst.I64x2ShiftOp) simd_int.ShiftKind {
    return switch (op) {
        .shl => .shl,
        .shr_s => .shr_s,
        .shr_u => .shr_u,
    };
}

/// Dispatch any SIMD-128 or Relaxed-SIMD IR instruction.
/// Returns `true` if handled, `false` if `inst.op` is not a SIMD op.
pub fn dispatchSimdInst(code: *emit.CodeBuffer, inst: ir.Inst, sctx: *const SimdCtx) !bool {
    const mctx = sctx.memCtx();
    switch (inst.op) {
        .v128_const => |val| try mem_lane.emitV128ConstInst(code, inst, val, sctx.v128_alloc),
        .v128_load => |ld| try mem_lane.emitV128Load(code, inst, ld, &mctx),
        .v128_load_splat => |ld| try mem_lane.emitV128LoadSplat(code, inst, ld, &mctx),
        .v128_load_zero => |ld| try mem_lane.emitV128LoadZero(code, inst, ld, &mctx),
        .v128_load_extend => |ld| try mem_lane.emitV128LoadExtend(code, inst, ld, &mctx),
        .v128_load_lane => |ld| try mem_lane.emitV128LoadLane(code, inst, ld, &mctx),
        .v128_store => |st| try mem_lane.emitV128Store(code, st, &mctx),
        .v128_store_lane => |st| try mem_lane.emitV128StoreLane(code, st, &mctx),
        .v128_not => |src| try mem_lane.emitV128Not(code, inst, src, sctx.v128_alloc),
        .v128_bitwise => |bin| try mem_lane.emitV128Bitwise(code, inst, bin, sctx.v128_alloc),
        .v128_bitselect => |sel| try mem_lane.emitV128Bitselect(code, inst, sel, sctx.v128_alloc),
        .v128_any_true => |src| try mem_lane.emitV128AnyTrue(code, inst, src, sctx.scalar_alloc, sctx.v128_alloc),
        .simd_all_true => |op| try mem_lane.emitSimdAllTrue(code, inst, op, sctx.scalar_alloc, sctx.v128_alloc),
        .simd_bitmask => |op| try mem_lane.emitSimdBitmask(code, inst, op, sctx.scalar_alloc, sctx.v128_alloc),

        .i8x16_shuffle => |sh| try mem_lane.emitI8x16Shuffle(code, inst, sh, sctx.v128_alloc),
        .i8x16_swizzle => |sw| try mem_lane.emitI8x16Swizzle(code, inst, sw, sctx.v128_alloc),

        .i8x16_splat => |val| try mem_lane.emitSplat(code, inst, val, 1, &mctx),
        .i16x8_splat => |val| try mem_lane.emitSplat(code, inst, val, 2, &mctx),
        .i32x4_splat, .f32x4_splat => |val| try mem_lane.emitSplat(code, inst, val, 4, &mctx),
        .i64x2_splat, .f64x2_splat => |val| try mem_lane.emitSplat(code, inst, val, 8, &mctx),

        .i8x16_extract_lane => |ex| try mem_lane.emitExtractLane(code, inst, ex.vector, ex.lane, 1, ex.sign == .signed, &mctx),
        .i16x8_extract_lane => |ex| try mem_lane.emitExtractLane(code, inst, ex.vector, ex.lane, 2, ex.sign == .signed, &mctx),
        .i32x4_extract_lane => |ex| try mem_lane.emitExtractLane(code, inst, ex.vector, ex.lane, 4, false, &mctx),
        .f32x4_extract_lane => |ex| try mem_lane.emitExtractLane(code, inst, ex.vector, ex.lane, 4, false, &mctx),
        .i64x2_extract_lane => |ex| try mem_lane.emitExtractLane(code, inst, ex.vector, ex.lane, 8, false, &mctx),
        .f64x2_extract_lane => |ex| try mem_lane.emitExtractLane(code, inst, ex.vector, ex.lane, 8, false, &mctx),

        .i8x16_replace_lane => |rp| try mem_lane.emitReplaceLane(code, inst, rp.vector, rp.val, rp.lane, 1, &mctx),
        .i16x8_replace_lane => |rp| try mem_lane.emitReplaceLane(code, inst, rp.vector, rp.val, rp.lane, 2, &mctx),
        .i32x4_replace_lane => |rp| try mem_lane.emitReplaceLane(code, inst, rp.vector, rp.val, rp.lane, 4, &mctx),
        .f32x4_replace_lane => |rp| try mem_lane.emitReplaceLane(code, inst, rp.vector, rp.val, rp.lane, 4, &mctx),
        .i64x2_replace_lane => |rp| try mem_lane.emitReplaceLane(code, inst, rp.vector, rp.val, rp.lane, 8, &mctx),
        .f64x2_replace_lane => |rp| try mem_lane.emitReplaceLane(code, inst, rp.vector, rp.val, rp.lane, 8, &mctx),

        .i8x16_binop => |bin| try simd_int.emitI8x16BinOp(code, inst, bin, sctx.v128_alloc),
        .i16x8_binop => |bin| try simd_int.emitI16x8BinOp(code, inst, bin, sctx.v128_alloc),
        .i32x4_binop => |bin| try simd_int.emitI32x4BinOp(code, inst, bin, sctx.v128_alloc),
        .i64x2_binop => |bin| try simd_int.emitI64x2BinOp(code, inst, bin, sctx.v128_alloc),

        .i8x16_unop => |un| try simd_int.emitIntUnary(code, inst, un, 1, sctx.v128_alloc),
        .i16x8_unop => |un| try simd_int.emitIntUnary(code, inst, un, 2, sctx.v128_alloc),
        .i32x4_unop => |un| try simd_int.emitIntUnary(code, inst, un, 4, sctx.v128_alloc),
        .i64x2_unop => |un| try simd_int.emitIntUnary(code, inst, un, 8, sctx.v128_alloc),

        .i8x16_shift => |sh| try simd_int.emitShift(code, inst, sh.vector, sh.count, shiftKindI8(sh.op), 1, sctx.scalar_alloc, sctx.v128_alloc, sctx.const_vals),
        .i16x8_shift => |sh| try simd_int.emitShift(code, inst, sh.vector, sh.count, shiftKindI16(sh.op), 2, sctx.scalar_alloc, sctx.v128_alloc, sctx.const_vals),
        .i32x4_shift => |sh| try simd_int.emitShift(code, inst, sh.vector, sh.count, shiftKindI32(sh.op), 4, sctx.scalar_alloc, sctx.v128_alloc, sctx.const_vals),
        .i64x2_shift => |sh| try simd_int.emitShift(code, inst, sh.vector, sh.count, shiftKindI64(sh.op), 8, sctx.scalar_alloc, sctx.v128_alloc, sctx.const_vals),

        .i16x8_extend_i8x16 => |op| try simd_int.emitExtendHalf(code, inst, op, 1, sctx.v128_alloc),
        .i32x4_extend_i16x8 => |op| try simd_int.emitExtendHalf(code, inst, op, 2, sctx.v128_alloc),
        .i64x2_extend_i32x4 => |op| try simd_int.emitExtendHalf(code, inst, op, 4, sctx.v128_alloc),

        .i16x8_extmul_i8x16 => |op| try simd_int.emitExtMul(code, inst, op, 1, sctx.v128_alloc),
        .i32x4_extmul_i16x8 => |op| try simd_int.emitExtMul(code, inst, op, 2, sctx.v128_alloc),
        .i64x2_extmul_i32x4 => |op| try simd_int.emitExtMul(code, inst, op, 4, sctx.v128_alloc),

        .i8x16_narrow_i16x8 => |op| try simd_int.emitNarrow(code, inst, op, 1, sctx.v128_alloc),
        .i16x8_narrow_i32x4 => |op| try simd_int.emitNarrow(code, inst, op, 2, sctx.v128_alloc),

        .i16x8_extadd_pairwise_i8x16 => |op| try simd_int.emitExtAddPairwise(code, inst, op, 1, sctx.v128_alloc),
        .i32x4_extadd_pairwise_i16x8 => |op| try simd_int.emitExtAddPairwise(code, inst, op, 2, sctx.v128_alloc),
        .i32x4_dot_i16x8_s => |bin| try simd_int.emitI32x4DotI16x8S(code, inst, bin, sctx.v128_alloc),

        .f32x4_unop => |un| try simd_float.emitF32x4UnOp(code, inst, un, sctx.v128_alloc),
        .f64x2_unop => |un| try simd_float.emitF64x2UnOp(code, inst, un, sctx.v128_alloc),
        .f32x4_binop => |bin| try simd_float.emitF32x4BinOp(code, inst, bin, sctx.v128_alloc),
        .f64x2_binop => |bin| try simd_float.emitF64x2BinOp(code, inst, bin, sctx.v128_alloc),

        .f32x4_convert_i32x4 => |op| try simd_float.emitF32x4ConvertI32x4(code, inst, op, sctx.v128_alloc),
        .f64x2_convert_low_i32x4 => |op| try simd_float.emitF64x2ConvertLowI32x4(code, inst, op, sctx.v128_alloc),
        .f32x4_demote_f64x2_zero => |op| try simd_float.emitF32x4DemoteF64x2Zero(code, inst, op, sctx.v128_alloc),
        .f64x2_promote_low_f32x4 => |op| try simd_float.emitF64x2PromoteLowF32x4(code, inst, op, sctx.v128_alloc),
        .i32x4_trunc_sat => |op| try simd_float.emitI32x4TruncSat(code, inst, op, sctx.v128_alloc),

        .simd_relaxed_unary => |op| try simd_float.emitSimdRelaxedUnary(code, inst, op, sctx.v128_alloc),
        .simd_relaxed_binary => |op| try simd_float.emitSimdRelaxedBinary(code, inst, op, sctx.v128_alloc),
        .simd_relaxed_ternary => |op| try simd_float.emitSimdRelaxedTernary(code, inst, op, sctx.v128_alloc),

        else => return false,
    }
    return true;
}

test {
    _ = simd_emit;
    _ = abi;
    _ = mem_lane;
    _ = simd_int;
    _ = simd_float;
}
