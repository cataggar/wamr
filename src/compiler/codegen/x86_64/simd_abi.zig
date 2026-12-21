//! x86-64 SIMD-128 register pool, typed frame layout, calling convention,
//! parallel-copy emission, and instruction-lowering helpers (#1143).
//!
//! Register partition:
//!   - Scalar float ops in `x86_64/compile.zig` bounce exclusively through `xmm0`/`xmm1`.
//!   - Allocatable `v128` pool: `xmm2..xmm12` (11 registers) — zero collision with scalar floats!
//!   - Vector scratch registers: `xmm13`, `xmm14`, `xmm15`, plus `xmm0` (implicit mask for
//!     `pblendvb`/`blendvps`/`blendvpd` and primary `v128` return register) and `xmm1`.
//!   - On Win64, `xmm6..xmm15` are callee-saved and preserved in the prologue/epilogue.

const std = @import("std");
const builtin = @import("builtin");
const ir = @import("../../ir/ir.zig");
const regalloc = @import("../../ir/regalloc.zig");
const emit = @import("emit.zig");
const se = @import("simd_emit.zig");

pub const Xmm = se.Xmm;
pub const Reg = emit.Reg;

pub const v128_tmp0: Xmm = .xmm13;
pub const v128_tmp1: Xmm = .xmm14;
pub const v128_tmp2: Xmm = .xmm15;
pub const v128_tmp3: Xmm = .xmm1;
pub const v128_mask: Xmm = .xmm0;
pub const v128_ret_reg: Xmm = .xmm0;

pub const param_regs: []const Reg = if (builtin.os.tag == .windows)
    &.{ .rcx, .rdx, .r8, .r9 }
else
    &.{ .rdi, .rsi, .rdx, .rcx, .r8, .r9 };

pub const scalar_arg_reg_count: u32 = @intCast(param_regs.len - 1);
pub const v128_arg_reg_count: u32 = if (builtin.os.tag == .windows) 6 else 8;

/// Allocatable XMM registers (`xmm2..xmm12`).
pub const v128_alloc_regs = [_]regalloc.PhysReg{ 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };

pub const v128_caller_saved_indices = if (builtin.os.tag == .windows)
    [_]u8{ 0, 1, 2, 3 } // xmm2..xmm5
else
    [_]u8{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }; // xmm2..xmm12

pub const v128_callee_saved_indices = if (builtin.os.tag == .windows)
    [_]u8{ 4, 5, 6, 7, 8, 9, 10 } // xmm6..xmm12
else
    [_]u8{};

pub const v128_call_clobber_mask: u64 = blk: {
    var m: u64 = 0;
    for (v128_caller_saved_indices) |idx| m |= @as(u64, 1) << idx;
    break :blk m;
};

/// Win64 callee-saved XMM registers that may be touched by v128 codegen (`xmm6..xmm15`).
pub const win64_callee_saved_xmms = [_]Xmm{
    .xmm6,  .xmm7,  .xmm8,  .xmm9,  .xmm10,
    .xmm11, .xmm12, .xmm13, .xmm14, .xmm15,
};

pub fn v128RegSet(spill_base: i32) regalloc.RegSet {
    return .{
        .alloc_regs = &v128_alloc_regs,
        .callee_saved_indices = &v128_callee_saved_indices,
        .caller_saved_indices = &v128_caller_saved_indices,
        .spill_base = spill_base,
        .spill_stride = -8,
    };
}

pub fn buildV128Clobbers(
    scalar_clobbers: []const regalloc.ClobberPoint,
    is_full_call: []const bool,
    allocator: std.mem.Allocator,
) !std.ArrayList(regalloc.ClobberPoint) {
    var out: std.ArrayList(regalloc.ClobberPoint) = .empty;
    errdefer out.deinit(allocator);
    for (scalar_clobbers, 0..) |cp, i| {
        if (i < is_full_call.len and !is_full_call[i]) continue;
        try out.append(allocator, .{
            .pos = cp.pos,
            .regs_clobbered = v128_call_clobber_mask,
        });
    }
    return out;
}

/// Returns true if `func` defines, consumes, or stores any `v128` value or SIMD op.
pub fn functionUsesV128(func: *const ir.IrFunction) bool {
    if (func.local_types) |local_types| {
        for (local_types) |ty| if (ty == .v128) return true;
    }
    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            if (inst.type == .v128) return true;
            switch (inst.op) {
                .v128_const,
                .v128_load,
                .v128_load_splat,
                .v128_load_zero,
                .v128_load_extend,
                .v128_load_lane,
                .v128_store,
                .v128_store_lane,
                .v128_not,
                .v128_bitwise,
                .v128_bitselect,
                .v128_any_true,
                .simd_all_true,
                .simd_bitmask,
                .i32x4_binop,
                .i32x4_unop,
                .f32x4_unop,
                .f32x4_binop,
                .f32x4_convert_i32x4,
                .i32x4_trunc_sat,
                .f32x4_demote_f64x2_zero,
                .f32x4_splat,
                .f32x4_extract_lane,
                .f32x4_replace_lane,
                .i32x4_extadd_pairwise_i16x8,
                .i32x4_dot_i16x8_s,
                .i32x4_extend_i16x8,
                .i32x4_extmul_i16x8,
                .i32x4_shift,
                .i32x4_splat,
                .i32x4_extract_lane,
                .i32x4_replace_lane,
                .i8x16_binop,
                .i8x16_shuffle,
                .i8x16_swizzle,
                .i8x16_unop,
                .i8x16_shift,
                .i8x16_splat,
                .i8x16_extract_lane,
                .i8x16_replace_lane,
                .i8x16_narrow_i16x8,
                .i16x8_binop,
                .i16x8_unop,
                .i16x8_extadd_pairwise_i8x16,
                .i16x8_extend_i8x16,
                .i16x8_extmul_i8x16,
                .i16x8_narrow_i32x4,
                .i16x8_shift,
                .i16x8_splat,
                .i16x8_extract_lane,
                .i16x8_replace_lane,
                .i64x2_binop,
                .i64x2_unop,
                .f64x2_convert_low_i32x4,
                .f64x2_promote_low_f32x4,
                .i64x2_extend_i32x4,
                .i64x2_extmul_i32x4,
                .i64x2_shift,
                .i64x2_splat,
                .i64x2_extract_lane,
                .i64x2_replace_lane,
                .f64x2_unop,
                .f64x2_binop,
                .f64x2_splat,
                .f64x2_extract_lane,
                .f64x2_replace_lane,
                .simd_relaxed_unary,
                .simd_relaxed_binary,
                .simd_relaxed_ternary,
                => return true,
                .parallel_copy => |pairs| {
                    for (pairs) |p| if (p.ty == .v128) return true;
                },
                else => {},
            }
        }
    }
    return false;
}

fn sliceHasV128(tys: []const ir.IrType) bool {
    for (tys) |t| if (t == .v128) return true;
    return false;
}

/// Returns true if `func` uses `v128` directly OR calls a callee whose declared
/// signature involves `v128` params/results (even if DCE dropped unused `.call_result`s)
/// or exceeds the legacy 16-slot scalar HRP scratch area.
pub fn functionNeedsTypedAbi(
    func: *const ir.IrFunction,
    func_types: []const ir.IrFuncType,
    func_type_indices: []const u32,
    declared_results: ?[]const ir.IrType,
) bool {
    if (functionUsesV128(func)) return true;
    if (declared_results) |results| {
        if (results.len > 17 or sliceHasV128(results)) return true;
    }
    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            switch (inst.op) {
                .call => |cl| {
                    if (cl.extra_results > 16) return true;
                    const pt = funcParamTypes(func_types, func_type_indices, cl.func_idx);
                    const rt = funcResultTypes(func_types, func_type_indices, cl.func_idx);
                    if (rt.len > 17 or sliceHasV128(pt) or sliceHasV128(rt)) return true;
                },
                .call_indirect => |ci| {
                    if (ci.extra_results > 16) return true;
                    const pt = indexedParamTypes(func_types, ci.type_idx);
                    const rt = indexedResultTypes(func_types, ci.type_idx);
                    if (rt.len > 17 or sliceHasV128(pt) or sliceHasV128(rt)) return true;
                },
                .call_ref => |cr| {
                    if (cr.extra_results > 16) return true;
                    const pt = indexedParamTypes(func_types, cr.type_idx);
                    const rt = indexedResultTypes(func_types, cr.type_idx);
                    if (rt.len > 17 or sliceHasV128(pt) or sliceHasV128(rt)) return true;
                },
                else => {},
            }
        }
    }
    return false;
}

pub fn buildVregTypes(
    func: *const ir.IrFunction,
    allocator: std.mem.Allocator,
) !std.AutoHashMap(ir.VReg, ir.IrType) {
    var map = std.AutoHashMap(ir.VReg, ir.IrType).init(allocator);
    errdefer map.deinit();
    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            if (inst.dest) |d| try map.put(d, inst.type);
            if (inst.op == .parallel_copy) {
                for (inst.op.parallel_copy) |p| try map.put(p.dst, p.ty);
            }
        }
    }
    return map;
}

// ── Alignment & register location helpers ─────────────────────────────

pub inline fn alignForwardU32(value: u32, alignment: u32) u32 {
    return (value + alignment - 1) & ~(alignment - 1);
}

/// Round a negative RBP offset downward (more negative) to a 16-byte multiple.
pub inline fn alignDownNeg16(offset: i32) i32 {
    const abs_val: u32 = @intCast(-offset);
    return -@as(i32, @intCast(alignForwardU32(abs_val, 16)));
}

pub fn xmmOf(v128_alloc: *const regalloc.AllocResult, vreg: ir.VReg) ?Xmm {
    const loc = v128_alloc.get(vreg) orelse return null;
    return switch (loc) {
        .reg => |preg| @fromBackingInt(@intCast(preg)),
        .stack => null,
    };
}

pub fn destV128(v128_alloc: *const regalloc.AllocResult, dest: ir.VReg, fallback: Xmm) Xmm {
    return xmmOf(v128_alloc, dest) orelse fallback;
}

pub fn useV128(
    code: *emit.CodeBuffer,
    v128_alloc: *const regalloc.AllocResult,
    vreg: ir.VReg,
    scratch: Xmm,
) !Xmm {
    const loc = v128_alloc.get(vreg) orelse return error.MissingV128Allocation;
    return switch (loc) {
        .reg => |preg| @fromBackingInt(@intCast(preg)),
        .stack => |off| {
            try se.movdquLoad(code, scratch, .rbp, off);
            return scratch;
        },
    };
}

pub fn writeDefV128(
    code: *emit.CodeBuffer,
    v128_alloc: *const regalloc.AllocResult,
    dest: ir.VReg,
    result_xmm: Xmm,
) !void {
    const loc = v128_alloc.get(dest) orelse return;
    switch (loc) {
        .reg => |preg| {
            const dst: Xmm = @fromBackingInt(@intCast(preg));
            try se.movdqa(code, dst, result_xmm);
        },
        .stack => |off| {
            try se.movdquStore(code, .rbp, off, result_xmm);
        },
    }
}

pub fn emitScalarImm64(code: *emit.CodeBuffer, dst: Reg, val: i64) !void {
    if (val == 0) {
        try code.xorReg32(dst);
    } else if (val >= std.math.minInt(i32) and val <= std.math.maxInt(i32)) {
        try code.movRegImm32(dst, @intCast(val));
    } else if (val > 0 and val <= 0xFFFF_FFFF) {
        try code.movRegImm32_32(dst, @intCast(val));
    } else {
        try code.movRegImm64(dst, @bitCast(val));
    }
}

pub fn emitScalarRemat(code: *emit.CodeBuffer, dst: Reg, rd: regalloc.RematDef) !void {
    switch (rd) {
        .iconst_32 => |v| {
            if (v == 0) {
                try code.xorReg32(dst);
            } else if (v < 0) {
                try code.movRegImm32_32(dst, @bitCast(v));
            } else {
                try code.movRegImm32(dst, v);
            }
        },
        .iconst_64 => |v| try emitScalarImm64(code, dst, v),
    }
}

pub fn useScalar(
    code: *emit.CodeBuffer,
    scalar_alloc: *const regalloc.AllocResult,
    const_vals: *const std.AutoHashMap(ir.VReg, i64),
    vreg: ir.VReg,
    scratch: Reg,
) !Reg {
    if (scalar_alloc.getRemat(vreg)) |rd| {
        try emitScalarRemat(code, scratch, rd);
        return scratch;
    }
    if (scalar_alloc.get(vreg)) |loc| {
        return switch (loc) {
            .reg => |preg| @fromBackingInt(@intCast(preg)),
            .stack => |off| {
                try code.movRegMem(scratch, .rbp, off);
                return scratch;
            },
        };
    }
    if (const_vals.get(vreg)) |cv| {
        try emitScalarImm64(code, scratch, cv);
        return scratch;
    }
    return scratch;
}

pub fn destScalar(scalar_alloc: *const regalloc.AllocResult, dest: ir.VReg) Reg {
    if (scalar_alloc.get(dest)) |loc| {
        return switch (loc) {
            .reg => |preg| @fromBackingInt(@intCast(preg)),
            .stack => .rax,
        };
    }
    return .rax;
}

pub fn writeDefScalar(
    code: *emit.CodeBuffer,
    scalar_alloc: *const regalloc.AllocResult,
    dest: ir.VReg,
    result_reg: Reg,
) !void {
    const loc = scalar_alloc.get(dest) orelse return;
    switch (loc) {
        .reg => |preg| {
            const dst: Reg = @fromBackingInt(@intCast(preg));
            if (dst != result_reg) try code.movRegReg(dst, result_reg);
        },
        .stack => |off| {
            try code.movMemReg(.rbp, off, result_reg);
        },
    }
}

pub const TwoAddrFn = *const fn (*emit.CodeBuffer, Xmm, Xmm) anyerror!void;

/// Alias-safe two-address emission: `dest = op(lhs, rhs)`.
pub fn emitTwoAddr(
    code: *emit.CodeBuffer,
    v128_alloc: *const regalloc.AllocResult,
    dest: ir.VReg,
    lhs: ir.VReg,
    rhs: ir.VReg,
    op_fn: TwoAddrFn,
) !void {
    const dr = destV128(v128_alloc, dest, v128_tmp0);
    const rhs_home = xmmOf(v128_alloc, rhs);
    if (rhs_home != null and rhs_home.? == dr and lhs != rhs) {
        const lhs_x = try useV128(code, v128_alloc, lhs, v128_tmp0);
        try se.movdqa(code, v128_tmp0, lhs_x);
        try op_fn(code, v128_tmp0, rhs_home.?);
        try writeDefV128(code, v128_alloc, dest, v128_tmp0);
        return;
    }
    const lhs_x = try useV128(code, v128_alloc, lhs, dr);
    try se.movdqa(code, dr, lhs_x);
    const rhs_x = if (rhs == lhs) dr else try useV128(code, v128_alloc, rhs, v128_tmp1);
    try op_fn(code, dr, rhs_x);
    try writeDefV128(code, v128_alloc, dest, dr);
}

/// Alias-safe two-address emission with swapped operands: `dest = op(rhs, lhs)`.
pub fn emitTwoAddrSwapped(
    code: *emit.CodeBuffer,
    v128_alloc: *const regalloc.AllocResult,
    dest: ir.VReg,
    lhs: ir.VReg,
    rhs: ir.VReg,
    op_fn: TwoAddrFn,
) !void {
    try emitTwoAddr(code, v128_alloc, dest, rhs, lhs, op_fn);
}

/// Emit `dest = op(src)` where `op_fn(dst, src)` does not require `dst == src`.
pub fn emitUnaryOp(
    code: *emit.CodeBuffer,
    v128_alloc: *const regalloc.AllocResult,
    dest: ir.VReg,
    src: ir.VReg,
    op_fn: TwoAddrFn,
) !void {
    const src_x = try useV128(code, v128_alloc, src, v128_tmp0);
    const dr = destV128(v128_alloc, dest, v128_tmp0);
    try op_fn(code, dr, src_x);
    try writeDefV128(code, v128_alloc, dest, dr);
}

// ── V128 Parallel Copy (RFLAGS-preserving) ────────────────────────────

const V128CopyLoc = union(enum) {
    reg: Xmm,
    stack: i32,
};

fn v128CopyLocEq(a: V128CopyLoc, b: V128CopyLoc) bool {
    return switch (a) {
        .reg => |ra| switch (b) {
            .reg => |rb| ra == rb,
            else => false,
        },
        .stack => |sa| switch (b) {
            .stack => |sb| sa == sb,
            else => false,
        },
    };
}

fn emitV128CopyMove(code: *emit.CodeBuffer, dst: V128CopyLoc, src: V128CopyLoc) !void {
    switch (dst) {
        .reg => |dr| switch (src) {
            .reg => |sr| try se.movdqa(code, dr, sr),
            .stack => |so| try se.movdquLoad(code, dr, .rbp, so),
        },
        .stack => |do| switch (src) {
            .reg => |sr| try se.movdquStore(code, .rbp, do, sr),
            .stack => |so| if (do != so) {
                try se.movdquLoad(code, v128_tmp1, .rbp, so);
                try se.movdquStore(code, .rbp, do, v128_tmp1);
            },
        },
    }
}

/// Emit all `.v128` pairs in a `.parallel_copy` simultaneously (cycle-safe,
/// RFLAGS-preserving — uses only MOVDQA/MOVDQU).
pub fn emitV128ParallelCopy(
    code: *emit.CodeBuffer,
    pairs: []const ir.Inst.ParallelCopy,
    v128_alloc: *const regalloc.AllocResult,
) !void {
    var count: usize = 0;
    for (pairs) |p| if (p.ty == .v128) {
        count += 1;
    };
    if (count == 0) return;

    const Resolved = struct {
        dst: V128CopyLoc,
        src: V128CopyLoc,
        done: bool = false,
    };

    var stack_buf: [32]Resolved = undefined;
    const heap_buf = if (count > stack_buf.len)
        try code.allocator.alloc(Resolved, count)
    else
        null;
    defer if (heap_buf) |hb| code.allocator.free(hb);
    const resolved = if (heap_buf) |hb| hb else stack_buf[0..count];

    var n: usize = 0;
    for (pairs) |p| {
        if (p.ty != .v128) continue;
        const da = v128_alloc.get(p.dst) orelse continue;
        const sa = v128_alloc.get(p.src) orelse continue;
        const dst_loc: V128CopyLoc = switch (da) {
            .reg => |r| .{ .reg = @fromBackingInt(@intCast(r)) },
            .stack => |off| .{ .stack = off },
        };
        const src_loc: V128CopyLoc = switch (sa) {
            .reg => |r| .{ .reg = @fromBackingInt(@intCast(r)) },
            .stack => |off| .{ .stack = off },
        };
        if (v128CopyLocEq(dst_loc, src_loc)) continue;
        resolved[n] = .{ .dst = dst_loc, .src = src_loc, .done = false };
        n += 1;
    }
    const active = resolved[0..n];

    while (true) {
        var progress = false;
        for (active, 0..) |*pair, i| {
            if (pair.done) continue;
            var blocked = false;
            for (active, 0..) |other, j| {
                if (i == j or other.done) continue;
                if (v128CopyLocEq(pair.dst, other.src)) {
                    blocked = true;
                    break;
                }
            }
            if (!blocked) {
                try emitV128CopyMove(code, pair.dst, pair.src);
                pair.done = true;
                progress = true;
            }
        }
        if (!progress) break;
    }

    for (active) |*start_pair| {
        if (start_pair.done) continue;
        const tmp_loc: V128CopyLoc = .{ .reg = v128_tmp0 };
        try emitV128CopyMove(code, tmp_loc, start_pair.src);
        start_pair.done = true;

        var cur_free = start_pair.src;
        while (true) {
            var next_opt: ?usize = null;
            for (active, 0..) |cand, k| {
                if (cand.done) continue;
                if (v128CopyLocEq(cand.dst, cur_free)) {
                    next_opt = k;
                    break;
                }
            }
            if (next_opt) |next_idx| {
                try emitV128CopyMove(code, active[next_idx].dst, active[next_idx].src);
                active[next_idx].done = true;
                cur_free = active[next_idx].src;
            } else break;
        }
        try emitV128CopyMove(code, start_pair.dst, tmp_loc);
    }
}

// ── Typed local & call-result frame layout ────────────────────────────

pub const LocalFrameLayout = struct {
    offsets: []i32,
    hrp_save_off: i32,
    locals_end: i32,
    has_v128_local: bool,

    pub fn deinit(self: *const LocalFrameLayout, allocator: std.mem.Allocator) void {
        allocator.free(self.offsets);
    }

    pub fn offsetOf(self: *const LocalFrameLayout, idx: u32) i32 {
        if (idx < self.offsets.len) return self.offsets[@intCast(idx)];
        return -@as(i32, @intCast((idx + 2) * 8));
    }
};

pub fn localTypeAt(local_types: []const ir.IrType, idx: u32) ir.IrType {
    if (idx < local_types.len) return local_types[@intCast(idx)];
    return .i64;
}

pub fn computeLocalFrameLayout(
    func: *const ir.IrFunction,
    allocator: std.mem.Allocator,
) !LocalFrameLayout {
    const slot_count = @max(func.local_count, func.param_count);
    const offsets = try allocator.alloc(i32, slot_count);
    errdefer allocator.free(offsets);

    const local_types = func.local_types orelse &.{};
    const is_v128_slot = try allocator.alloc(bool, slot_count);
    defer allocator.free(is_v128_slot);
    for (is_v128_slot, 0..) |*b, i| b.* = localTypeAt(local_types, @intCast(i)) == .v128;
    for (func.blocks.items) |blk| {
        for (blk.instructions.items) |inst| {
            if (inst.op == .local_get and inst.type == .v128 and inst.op.local_get < slot_count) {
                is_v128_slot[inst.op.local_get] = true;
            }
        }
    }
    var has_v128 = false;
    var next: i32 = -8; // [rbp - 8] is vmctx slot
    for (offsets, 0..) |*slot, i| {
        if (is_v128_slot[i]) {
            has_v128 = true;
            next = alignDownNeg16(next - 16);
            slot.* = next;
        } else {
            next -= 8;
            slot.* = next;
        }
    }
    const hrp_save_off = next - 8;
    return .{
        .offsets = offsets,
        .hrp_save_off = hrp_save_off,
        .locals_end = next,
        .has_v128_local = has_v128,
    };
}

pub fn resultSlotAlignment(ty: ir.IrType) u32 {
    return if (ty == .v128) 16 else 8;
}

pub fn resultSlotSize(ty: ir.IrType) u32 {
    return switch (ty) {
        .v128 => 16,
        .void => 0,
        else => 8,
    };
}

pub fn extraResultAreaOffset(extra_types: []const ir.IrType, idx: u32) u32 {
    var off: u32 = 0;
    for (extra_types, 0..) |ty, i| {
        off = alignForwardU32(off, resultSlotAlignment(ty));
        if (i == idx) return off;
        off += resultSlotSize(ty);
    }
    return idx * 8;
}

pub fn extraResultAreaSize(extra_types: []const ir.IrType) u32 {
    var off: u32 = 0;
    for (extra_types) |ty| {
        off = alignForwardU32(off, resultSlotAlignment(ty));
        off += resultSlotSize(ty);
    }
    return off;
}

pub fn funcParamTypes(
    func_types: []const ir.IrFuncType,
    func_type_indices: []const u32,
    func_idx: u32,
) []const ir.IrType {
    if (func_idx >= func_type_indices.len) return &.{};
    const ti = func_type_indices[@intCast(func_idx)];
    if (ti >= func_types.len) return &.{};
    return func_types[@intCast(ti)].params;
}

pub fn indexedParamTypes(func_types: []const ir.IrFuncType, type_idx: u32) []const ir.IrType {
    if (type_idx >= func_types.len) return &.{};
    return func_types[@intCast(type_idx)].params;
}

pub fn funcResultTypesOpt(
    func_types: []const ir.IrFuncType,
    func_type_indices: []const u32,
    func_idx: u32,
) ?[]const ir.IrType {
    if (func_idx >= func_type_indices.len) return null;
    const ti = func_type_indices[@intCast(func_idx)];
    if (ti >= func_types.len) return null;
    return func_types[@intCast(ti)].results;
}

pub fn funcResultTypes(
    func_types: []const ir.IrFuncType,
    func_type_indices: []const u32,
    func_idx: u32,
) []const ir.IrType {
    return funcResultTypesOpt(func_types, func_type_indices, func_idx) orelse &.{};
}

pub fn indexedResultTypes(func_types: []const ir.IrFuncType, type_idx: u32) []const ir.IrType {
    if (type_idx >= func_types.len) return &.{};
    return func_types[@intCast(type_idx)].results;
}

pub const CallResultScratchLayout = struct {
    scratch_base_off: i32,
    scratch_end_off: i32,
    offsets: std.AutoHashMap(ir.VReg, u32),

    pub fn deinit(self: *CallResultScratchLayout) void {
        self.offsets.deinit();
    }
};

pub fn collectCallResultOffsets(
    func: *const ir.IrFunction,
    block_order: []const ir.BlockId,
    func_types: []const ir.IrFuncType,
    func_type_indices: []const u32,
    local_layout: *const LocalFrameLayout,
    allocator: std.mem.Allocator,
) !CallResultScratchLayout {
    var offsets = std.AutoHashMap(ir.VReg, u32).init(allocator);
    errdefer offsets.deinit();

    var max_size: u32 = 16 * 8;
    var needs_16 = false;
    var pending_extra: []const ir.IrType = &.{};
    var fallback_idx: u32 = 0;
    var fallback_off: u32 = 0;

    for (block_order) |bid| {
        pending_extra = &.{};
        fallback_idx = 0;
        fallback_off = 0;
        for (func.blocks.items[bid].instructions.items) |inst| {
            switch (inst.op) {
                .call => |cl| {
                    const res = funcResultTypes(func_types, func_type_indices, cl.func_idx);
                    pending_extra = if (res.len > 1) res[1..] else &.{};
                    fallback_idx = 0;
                    fallback_off = 0;
                    if (pending_extra.len > 0) {
                        max_size = @max(max_size, extraResultAreaSize(pending_extra));
                        for (pending_extra) |t| if (t == .v128) {
                            needs_16 = true;
                        };
                    } else if (cl.extra_results > 0) {
                        max_size = @max(max_size, @as(u32, cl.extra_results) * 8);
                    }
                },
                .call_indirect => |ci| {
                    const res = indexedResultTypes(func_types, ci.type_idx);
                    pending_extra = if (res.len > 1) res[1..] else &.{};
                    fallback_idx = 0;
                    fallback_off = 0;
                    if (pending_extra.len > 0) {
                        max_size = @max(max_size, extraResultAreaSize(pending_extra));
                        for (pending_extra) |t| if (t == .v128) {
                            needs_16 = true;
                        };
                    } else if (ci.extra_results > 0) {
                        max_size = @max(max_size, @as(u32, ci.extra_results) * 8);
                    }
                },
                .call_ref => |cr| {
                    const res = indexedResultTypes(func_types, cr.type_idx);
                    pending_extra = if (res.len > 1) res[1..] else &.{};
                    fallback_idx = 0;
                    fallback_off = 0;
                    if (pending_extra.len > 0) {
                        max_size = @max(max_size, extraResultAreaSize(pending_extra));
                        for (pending_extra) |t| if (t == .v128) {
                            needs_16 = true;
                        };
                    } else if (cr.extra_results > 0) {
                        max_size = @max(max_size, @as(u32, cr.extra_results) * 8);
                    }
                },
                .call_result => |idx| {
                    if (inst.type == .v128) needs_16 = true;
                    const slot_off: u32 = if (idx < pending_extra.len)
                        extraResultAreaOffset(pending_extra, idx)
                    else blk: {
                        while (fallback_idx < idx) : (fallback_idx += 1) {
                            fallback_off += 8;
                        }
                        fallback_off = alignForwardU32(fallback_off, resultSlotAlignment(inst.type));
                        const off = fallback_off;
                        fallback_off += resultSlotSize(inst.type);
                        fallback_idx += 1;
                        break :blk off;
                    };
                    max_size = @max(max_size, slot_off + resultSlotSize(inst.type));
                    if (inst.dest) |d| try offsets.put(d, slot_off);
                },
                else => {},
            }
        }
    }

    const raw_base = local_layout.hrp_save_off - @as(i32, @intCast(max_size));
    const scratch_base_off = if (needs_16) alignDownNeg16(raw_base) else raw_base;
    return .{
        .scratch_base_off = scratch_base_off,
        .scratch_end_off = scratch_base_off,
        .offsets = offsets,
    };
}

pub fn scalarSpillBase(local_count: u32, scratch_end_off: i32, has_v128: bool) i32 {
    const legacy: i32 = -@as(i32, @intCast((local_count + 66) * 8));
    if (!has_v128) return legacy;
    return @min(legacy, scratch_end_off - 8);
}

pub fn v128SpillBase(scalar_spill_base: i32, scalar_spill_count: u32) i32 {
    const lowest_scalar_byte: i32 = scalar_spill_base - @as(i32, @intCast(scalar_spill_count)) * 8 + 8;
    return alignDownNeg16(lowest_scalar_byte - 16);
}

/// Lowest RBP-relative byte offset occupied by spills (or `scalar_spill_base + 8` if none).
pub fn lowestSpillByte(
    scalar_spill_base: i32,
    scalar_spill_count: u32,
    v128_spill_base: i32,
    v128_spill_count: u32,
) i32 {
    if (v128_spill_count > 0) {
        return v128_spill_base - @as(i32, @intCast(v128_spill_count)) * 8 + 16;
    }
    return scalar_spill_base - @as(i32, @intCast(scalar_spill_count)) * 8 + 8;
}

// ── Call ABI Plan (independent GPR + XMM banks) ───────────────────────

pub const AbiArgLoc = union(enum) {
    scalar_reg: Reg,
    v128_reg: Xmm,
    stack: struct {
        offset: u32,
        ty: ir.IrType,
    },
};

pub const CallAbiPlan = struct {
    locs: []AbiArgLoc,
    hrp: ?AbiArgLoc = null,
    stack_size: u32 = 0,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *CallAbiPlan) void {
        self.allocator.free(self.locs);
    }
};

pub fn classifyAbiArg(
    ty: ir.IrType,
    scalar_idx: *u32,
    v128_idx: *u32,
    stack_next: *u32,
) AbiArgLoc {
    if (ty == .v128) {
        if (v128_idx.* < v128_arg_reg_count) {
            const reg: Xmm = @fromBackingInt(@intCast(v128_idx.*));
            v128_idx.* += 1;
            return .{ .v128_reg = reg };
        }
        stack_next.* = alignForwardU32(stack_next.*, 16);
        const off = stack_next.*;
        stack_next.* += 16;
        return .{ .stack = .{ .offset = off, .ty = .v128 } };
    }
    if (scalar_idx.* < scalar_arg_reg_count) {
        const reg = param_regs[1 + scalar_idx.*];
        scalar_idx.* += 1;
        return .{ .scalar_reg = reg };
    }
    stack_next.* = alignForwardU32(stack_next.*, 8);
    const off = stack_next.*;
    stack_next.* += 8;
    return .{ .stack = .{ .offset = off, .ty = ty } };
}

pub fn buildEntryAbiPlan(
    func: *const ir.IrFunction,
    allocator: std.mem.Allocator,
) !CallAbiPlan {
    const locs = try allocator.alloc(AbiArgLoc, func.param_count);
    errdefer allocator.free(locs);

    const local_types = func.local_types orelse &.{};
    var scalar_idx: u32 = 0;
    var v128_idx: u32 = 0;
    var stack_next: u32 = 0;
    for (locs, 0..) |*loc, i| {
        loc.* = classifyAbiArg(localTypeAt(local_types, @intCast(i)), &scalar_idx, &v128_idx, &stack_next);
    }
    const hrp: ?AbiArgLoc = if (func.result_count > 1)
        classifyAbiArg(.i64, &scalar_idx, &v128_idx, &stack_next)
    else
        null;

    return .{
        .locs = locs,
        .hrp = hrp,
        .stack_size = alignForwardU32(stack_next, 16),
        .allocator = allocator,
    };
}

pub fn buildCallAbiPlan(
    args: []const ir.VReg,
    declared_params: []const ir.IrType,
    vreg_types: *const std.AutoHashMap(ir.VReg, ir.IrType),
    has_hrp: bool,
    allocator: std.mem.Allocator,
) !CallAbiPlan {
    const locs = try allocator.alloc(AbiArgLoc, args.len);
    errdefer allocator.free(locs);

    var scalar_idx: u32 = 0;
    var v128_idx: u32 = 0;
    var stack_next: u32 = 0;
    for (args, 0..) |arg, i| {
        const ty: ir.IrType = if (i < declared_params.len)
            declared_params[i]
        else
            (vreg_types.get(arg) orelse .i64);
        locs[i] = classifyAbiArg(ty, &scalar_idx, &v128_idx, &stack_next);
    }
    const hrp: ?AbiArgLoc = if (has_hrp)
        classifyAbiArg(.i64, &scalar_idx, &v128_idx, &stack_next)
    else
        null;

    return .{
        .locs = locs,
        .hrp = hrp,
        .stack_size = alignForwardU32(stack_next, 16),
        .allocator = allocator,
    };
}

// ── Prologue / Epilogue helpers ───────────────────────────────────────

pub fn computeWin64UsedXmms(v128_alloc: *const regalloc.AllocResult, has_v128: bool) [win64_callee_saved_xmms.len]bool {
    var used: [win64_callee_saved_xmms.len]bool = @splat(false);
    if (comptime builtin.os.tag != .windows) return used;
    if (!has_v128) return used;
    // Scratch registers xmm13..xmm15 may be touched by any v128 instruction.
    used[7] = true; // xmm13
    used[8] = true; // xmm14
    used[9] = true; // xmm15
    var it = v128_alloc.assignments.iterator();
    while (it.next()) |entry| {
        switch (entry.value_ptr.*) {
            .reg => |preg| {
                if (preg >= 6 and preg <= 15) used[preg - 6] = true;
            },
            .stack => {},
        }
    }
    return used;
}

pub fn countWin64UsedXmms(used: [win64_callee_saved_xmms.len]bool) u32 {
    if (comptime builtin.os.tag != .windows) return 0;
    var n: u32 = 0;
    for (used) |u| if (u) {
        n += 1;
    };
    return n;
}

pub fn emitWin64XmmSaveForced(code: *emit.CodeBuffer, save_base_off: i32, used: [win64_callee_saved_xmms.len]bool) !void {
    var off = save_base_off;
    for (win64_callee_saved_xmms, 0..) |xmm, i| {
        if (!used[i]) continue;
        try se.movdquStore(code, .rbp, off, xmm);
        off += 16;
    }
}

pub fn emitWin64XmmSave(code: *emit.CodeBuffer, save_base_off: i32, used: [win64_callee_saved_xmms.len]bool) !void {
    if (comptime builtin.os.tag != .windows) return;
    try emitWin64XmmSaveForced(code, save_base_off, used);
}

pub fn emitWin64XmmRestore(code: *emit.CodeBuffer, save_base_off: i32, used: [win64_callee_saved_xmms.len]bool) !void {
    if (comptime builtin.os.tag != .windows) return;
    var off = save_base_off;
    for (win64_callee_saved_xmms, 0..) |xmm, i| {
        if (!used[i]) continue;
        try se.movdquLoad(code, xmm, .rbp, off);
        off += 16;
    }
}

pub fn emitV128FunctionPrologue(
    comptime is_windows: bool,
    code: *emit.CodeBuffer,
    func: *const ir.IrFunction,
    local_layout: *const LocalFrameLayout,
    needs_init: []const bool,
    win64_xmm_save_off: i32,
    win64_used_xmms: [win64_callee_saved_xmms.len]bool,
    allocator: std.mem.Allocator,
) !void {
    if (comptime is_windows) {
        try emitWin64XmmSaveForced(code, win64_xmm_save_off, win64_used_xmms);
    }
    try emitTypedPrologueParamsAndLocals(code, func, local_layout, needs_init, allocator);
}

/// Emit prologue parameter spills, non-param local zero-init, and HRP save
/// for any function using `v128` (supports mixed scalar + v128 register & stack params).
pub fn emitTypedPrologueParamsAndLocals(
    code: *emit.CodeBuffer,
    func: *const ir.IrFunction,
    local_layout: *const LocalFrameLayout,
    needs_init: []const bool,
    allocator: std.mem.Allocator,
) !void {
    var entry_abi = try buildEntryAbiPlan(func, allocator);
    defer entry_abi.deinit();

    const stack_arg_base: i32 = if (comptime builtin.os.tag == .windows) 48 else 16;
    for (entry_abi.locs, 0..) |loc, i| {
        const dst_off = local_layout.offsetOf(@intCast(i));
        switch (loc) {
            .scalar_reg => |r| try code.movMemReg(.rbp, dst_off, r),
            .v128_reg => |xmm| try se.movdquStore(code, .rbp, dst_off, xmm),
            .stack => |st| {
                const src_off: i32 = stack_arg_base + @as(i32, @intCast(st.offset));
                if (st.ty == .v128) {
                    try se.movdquLoad(code, v128_tmp0, .rbp, src_off);
                    try se.movdquStore(code, .rbp, dst_off, v128_tmp0);
                } else {
                    try code.movRegMem(.rax, .rbp, src_off);
                    try code.movMemReg(.rbp, dst_off, .rax);
                }
            },
        }
    }

    if (func.local_count > func.param_count) {
        const local_types = func.local_types orelse &.{};
        var zeroed_gpr = false;
        var zeroed_xmm = false;
        for (func.param_count..func.local_count) |i| {
            if (!needs_init[i]) continue;
            const ty = localTypeAt(local_types, @intCast(i));
            const dst_off = local_layout.offsetOf(@intCast(i));
            if (ty == .v128) {
                if (!zeroed_xmm) {
                    try se.pxor(code, v128_tmp0, v128_tmp0);
                    zeroed_xmm = true;
                }
                try se.movdquStore(code, .rbp, dst_off, v128_tmp0);
            } else {
                if (!zeroed_gpr) {
                    try code.xorReg32(.rax);
                    zeroed_gpr = true;
                }
                try code.movMemReg(.rbp, dst_off, .rax);
            }
        }
    }

    if (entry_abi.hrp) |hrp_loc| {
        switch (hrp_loc) {
            .scalar_reg => |r| try code.movMemReg(.rbp, local_layout.hrp_save_off, r),
            .stack => |st| {
                try code.movRegMem(.rax, .rbp, stack_arg_base + @as(i32, @intCast(st.offset)));
                try code.movMemReg(.rbp, local_layout.hrp_save_off, .rax);
            },
            .v128_reg => unreachable,
        }
    }
}

// ── Call-site argument staging (parallel register moves for GPR & XMM) ──

/// Store all stack-passed arguments (both scalar 8-byte and v128 16-byte).
/// Only uses `.r10` and `v128_tmp0` as scratch (never `.rax` or `.r11`).
pub fn emitTypedCallStackArgs(
    code: *emit.CodeBuffer,
    scalar_alloc: *const regalloc.AllocResult,
    v128_alloc: *const regalloc.AllocResult,
    const_vals: *const std.AutoHashMap(ir.VReg, i64),
    args: []const ir.VReg,
    plan: *const CallAbiPlan,
    shadow: u32,
) !void {
    for (args, 0..) |arg, i| {
        switch (plan.locs[i]) {
            .stack => |st| {
                const rsp_off: i32 = @intCast(shadow + st.offset);
                if (st.ty == .v128) {
                    const vx = try useV128(code, v128_alloc, arg, v128_tmp0);
                    try se.movdquStore(code, .rsp, rsp_off, vx);
                } else {
                    const sr = try useScalar(code, scalar_alloc, const_vals, arg, .r10);
                    try code.movMemReg(.rsp, rsp_off, sr);
                }
            },
            else => {},
        }
    }
}

/// Stage scalar register arguments from `plan` with cycle-safe parallel moves.
/// Uses only `.r10` as cycle breaker (never `.rax` or `.r11`).
pub fn emitTypedScalarCallRegArgMoves(
    code: *emit.CodeBuffer,
    scalar_alloc: *const regalloc.AllocResult,
    const_vals: *const std.AutoHashMap(ir.VReg, i64),
    args: []const ir.VReg,
    plan: *const CallAbiPlan,
) !void {
    const ArgInfo = struct {
        source: Reg,
        is_stack: bool,
        stack_off: i32,
        target: Reg,
        remat: ?regalloc.RematDef = null,
        fallback_const: ?i64 = null,
    };
    var infos: [6]ArgInfo = undefined;
    var count: usize = 0;
    for (args, 0..) |arg, i| {
        switch (plan.locs[i]) {
            .scalar_reg => |target| {
                if (scalar_alloc.getRemat(arg)) |rd| {
                    infos[count] = .{ .source = target, .is_stack = false, .stack_off = 0, .target = target, .remat = rd };
                } else if (scalar_alloc.get(arg)) |a| switch (a) {
                    .reg => |preg| infos[count] = .{
                        .source = @fromBackingInt(@intCast(preg)),
                        .is_stack = false,
                        .stack_off = 0,
                        .target = target,
                    },
                    .stack => |off| infos[count] = .{
                        .source = target,
                        .is_stack = true,
                        .stack_off = off,
                        .target = target,
                    },
                } else if (const_vals.get(arg)) |cv| {
                    infos[count] = .{ .source = target, .is_stack = false, .stack_off = 0, .target = target, .fallback_const = cv };
                } else {
                    infos[count] = .{ .source = target, .is_stack = false, .stack_off = 0, .target = target };
                }
                count += 1;
            },
            else => {},
        }
    }
    if (count == 0) return;

    var pending: [6]bool = @splat(false);
    for (0..count) |i| {
        if (infos[i].remat != null or infos[i].fallback_const != null) continue;
        if (!infos[i].is_stack and infos[i].source != infos[i].target) pending[i] = true;
    }
    while (true) {
        var progress = false;
        for (0..count) |k| {
            if (!pending[k]) continue;
            var blocked = false;
            for (0..count) |m| {
                if (m == k or !pending[m]) continue;
                if (infos[m].source == infos[k].target) {
                    blocked = true;
                    break;
                }
            }
            if (!blocked) {
                try code.movRegReg(infos[k].target, infos[k].source);
                pending[k] = false;
                progress = true;
            }
        }
        var any = false;
        for (0..count) |p| if (pending[p]) {
            any = true;
            break;
        };
        if (!any) break;
        if (!progress) {
            var first: usize = 0;
            while (first < count and !pending[first]) : (first += 1) {}
            try code.movRegReg(.r10, infos[first].source);
            const old = infos[first].source;
            for (0..count) |u| {
                if (pending[u] and infos[u].source == old) infos[u].source = .r10;
            }
        }
    }

    for (0..count) |i| {
        if (infos[i].is_stack) {
            try code.movRegMem(infos[i].target, .rbp, infos[i].stack_off);
        }
    }
    for (0..count) |i| {
        if (infos[i].remat) |rd| {
            try emitScalarRemat(code, infos[i].target, rd);
        } else if (infos[i].fallback_const) |cv| {
            try emitScalarImm64(code, infos[i].target, cv);
        }
    }
}

/// Stage `v128` register arguments (`xmm0..xmm7` / `xmm0..xmm5`) with cycle-safe
/// parallel moves using `v128_tmp2` (`xmm15`) as cycle breaker.
pub fn emitV128CallRegArgMoves(
    code: *emit.CodeBuffer,
    v128_alloc: *const regalloc.AllocResult,
    args: []const ir.VReg,
    plan: *const CallAbiPlan,
) !void {
    const VInfo = struct {
        source: Xmm,
        is_stack: bool,
        stack_off: i32,
        target: Xmm,
    };
    var infos: [8]VInfo = undefined;
    var count: usize = 0;
    for (args, 0..) |arg, i| {
        switch (plan.locs[i]) {
            .v128_reg => |target| {
                if (v128_alloc.get(arg)) |loc| switch (loc) {
                    .reg => |preg| infos[count] = .{
                        .source = @fromBackingInt(@intCast(preg)),
                        .is_stack = false,
                        .stack_off = 0,
                        .target = target,
                    },
                    .stack => |off| infos[count] = .{
                        .source = target,
                        .is_stack = true,
                        .stack_off = off,
                        .target = target,
                    },
                } else {
                    infos[count] = .{ .source = target, .is_stack = false, .stack_off = 0, .target = target };
                }
                count += 1;
            },
            else => {},
        }
    }
    if (count == 0) return;

    var pending: [8]bool = @splat(false);
    for (0..count) |i| {
        if (!infos[i].is_stack and infos[i].source != infos[i].target) pending[i] = true;
    }
    while (true) {
        var progress = false;
        for (0..count) |k| {
            if (!pending[k]) continue;
            var blocked = false;
            for (0..count) |m| {
                if (m == k or !pending[m]) continue;
                if (infos[m].source == infos[k].target) {
                    blocked = true;
                    break;
                }
            }
            if (!blocked) {
                try se.movdqa(code, infos[k].target, infos[k].source);
                pending[k] = false;
                progress = true;
            }
        }
        var any = false;
        for (0..count) |p| if (pending[p]) {
            any = true;
            break;
        };
        if (!any) break;
        if (!progress) {
            var first: usize = 0;
            while (first < count and !pending[first]) : (first += 1) {}
            try se.movdqa(code, v128_tmp2, infos[first].source);
            const old = infos[first].source;
            for (0..count) |u| {
                if (pending[u] and infos[u].source == old) infos[u].source = v128_tmp2;
            }
        }
    }

    for (0..count) |i| {
        if (infos[i].is_stack) {
            try se.movdquLoad(code, infos[i].target, .rbp, infos[i].stack_off);
        }
    }
}

/// Emit HRP argument setup (after register arg moves) for a typed call.
pub fn emitTypedCallHrp(
    code: *emit.CodeBuffer,
    plan: *const CallAbiPlan,
    shadow: u32,
    scratch_base_off: i32,
    hrp_save_off: i32,
    pass_through_tail: bool,
) !void {
    const hrp_loc = plan.hrp orelse return;
    switch (hrp_loc) {
        .scalar_reg => |hrp_dst| {
            if (pass_through_tail) {
                try code.movRegMem(hrp_dst, .rbp, hrp_save_off);
            } else {
                try code.movRegReg(hrp_dst, .rbp);
                try code.addRegImm32(hrp_dst, scratch_base_off);
            }
        },
        .stack => |st| {
            if (pass_through_tail) {
                try code.movRegMem(.r10, .rbp, hrp_save_off);
            } else {
                try code.movRegReg(.r10, .rbp);
                try code.addRegImm32(.r10, scratch_base_off);
            }
            try code.movMemReg(.rsp, @intCast(shadow + st.offset), .r10);
        },
        .v128_reg => unreachable,
    }
}

/// Stage primary + extra return values for `.ret_multi` in a v128-capable function.
pub fn emitTypedRetMulti(
    code: *emit.CodeBuffer,
    vregs: []const ir.VReg,
    declared_results: ?[]const ir.IrType,
    scalar_alloc: *const regalloc.AllocResult,
    v128_alloc: *const regalloc.AllocResult,
    vreg_types: *const std.AutoHashMap(ir.VReg, ir.IrType),
    const_vals: *const std.AutoHashMap(ir.VReg, i64),
    hrp_save_off: i32,
) !void {
    if (declared_results) |results| {
        if (results.len != vregs.len) return error.ReturnTypeMismatch;
    }
    if (vregs.len > 0) {
        const ty0 = if (declared_results) |results| blk: {
            const actual = vreg_types.get(vregs[0]) orelse results[0];
            if ((actual == .v128) != (results[0] == .v128))
                return error.ReturnTypeMismatch;
            break :blk results[0];
        } else (vreg_types.get(vregs[0]) orelse .i64);
        if (ty0 == .v128) {
            const vx = try useV128(code, v128_alloc, vregs[0], v128_ret_reg);
            try se.movdqa(code, v128_ret_reg, vx);
        } else {
            const sr = try useScalar(code, scalar_alloc, const_vals, vregs[0], .rax);
            if (sr != .rax) try code.movRegReg(.rax, sr);
        }
    }
    if (vregs.len > 1) {
        try code.movRegMem(.r11, .rbp, hrp_save_off);
        var off: u32 = 0;
        for (vregs[1..], 1..) |vr, idx| {
            const ty = if (declared_results) |results| blk: {
                const actual = vreg_types.get(vr) orelse results[idx];
                if ((actual == .v128) != (results[idx] == .v128))
                    return error.ReturnTypeMismatch;
                break :blk results[idx];
            } else (vreg_types.get(vr) orelse .i64);
            off = alignForwardU32(off, resultSlotAlignment(ty));
            if (ty == .v128) {
                const vx = try useV128(code, v128_alloc, vr, v128_tmp0);
                try se.movdquStore(code, .r11, @intCast(off), vx);
            } else {
                const sr = try useScalar(code, scalar_alloc, const_vals, vr, .rcx);
                try code.movMemReg(.r11, @intCast(off), sr);
            }
            off += resultSlotSize(ty);
        }
    }
}

/// Emit `v128` select: `dest = (cc) ? if_true : if_false` using current RFLAGS.
pub fn emitV128Select(
    code: *emit.CodeBuffer,
    dest: ir.VReg,
    if_true: ir.VReg,
    if_false: ir.VReg,
    cc: u4,
    v128_alloc: *const regalloc.AllocResult,
) !void {
    // Materialize 128-bit mask in xmm0 immediately from RFLAGS before any other op.
    try code.setcc(cc, .r10);
    try code.movzxByte(.r10, .r10);
    try code.negReg(.r10, 8); // 0 -> 0, 1 -> -1 (0xFFFF_FFFF_FFFF_FFFF)
    try se.movqFromGpr(code, v128_mask, .r10);
    try se.punpcklqdq(code, v128_mask, v128_mask);

    const false_xmm = try useV128(code, v128_alloc, if_false, v128_tmp0);
    try se.movdqa(code, v128_tmp0, false_xmm);
    const true_xmm = try useV128(code, v128_alloc, if_true, v128_tmp1);
    try se.pblendvb(code, v128_tmp0, true_xmm); // xmm0 high bits select true_xmm
    try writeDefV128(code, v128_alloc, dest, v128_tmp0);
}

/// Emit lazy-JIT entry stub save/restore of XMM argument registers (`xmm0..xmm7` / `xmm0..xmm5`).
pub fn emitLazyStubSaveXmm(code: *emit.CodeBuffer, base_rsp_off: i32) !void {
    for (0..v128_arg_reg_count) |i| {
        const xmm: Xmm = @fromBackingInt(@intCast(i));
        try se.movdquStore(code, .rsp, base_rsp_off + @as(i32, @intCast(i * 16)), xmm);
    }
}

pub fn emitLazyStubRestoreXmm(code: *emit.CodeBuffer, base_rsp_off: i32) !void {
    for (0..v128_arg_reg_count) |i| {
        const xmm: Xmm = @fromBackingInt(@intCast(i));
        try se.movdquLoad(code, xmm, .rsp, base_rsp_off + @as(i32, @intCast(i * 16)));
    }
}

test "simd_abi: alignDownNeg16 and spill base disjointness" {
    try std.testing.expectEqual(@as(i32, -16), alignDownNeg16(-16));
    try std.testing.expectEqual(@as(i32, -32), alignDownNeg16(-24));
    const sb = scalarSpillBase(2, -160, true);
    const vb = v128SpillBase(sb, 3);
    // Scalar spills occupy [sb - 16, sb + 8); v128 slot 0 occupies [vb, vb + 16).
    try std.testing.expect(vb + 16 <= sb - 16);
    try std.testing.expectEqual(@as(i32, 0), @mod(-vb, 16));
}

test "simd_abi: useV128 rejects missing vector allocation" {
    const allocator = std.testing.allocator;
    var alloc = regalloc.AllocResult{
        .assignments = std.AutoHashMap(ir.VReg, regalloc.Allocation).init(allocator),
        .remat = std.AutoHashMap(ir.VReg, regalloc.RematDef).init(allocator),
        .spill_count = 0,
    };
    defer alloc.deinit();

    var code = emit.CodeBuffer.init(allocator);
    defer code.deinit();
    try std.testing.expectError(error.MissingV128Allocation, useV128(&code, &alloc, 7, v128_tmp0));
}

test "simd_abi: Win64 xmm13 save precedes prologue local zero-init pxor xmm13" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 1);
    defer func.deinit();
    const lt = try allocator.alloc(ir.IrType, 1);
    lt[0] = .v128;
    func.local_types = lt;
    _ = try func.newBlock();

    var local_layout = try computeLocalFrameLayout(&func, allocator);
    defer local_layout.deinit(allocator);
    const needs_init = [_]bool{true};

    var used: [win64_callee_saved_xmms.len]bool = @splat(false);
    used[7] = true; // xmm13

    var code = emit.CodeBuffer.init(allocator);
    defer code.deinit();
    try emitV128FunctionPrologue(true, &code, &func, &local_layout, &needs_init, -64, used, allocator);

    // movdqu [rbp - 64], xmm13 -> F3 44 0F 7F 6D C0
    const save_pat = [_]u8{ 0xF3, 0x44, 0x0F, 0x7F, 0x6D, 0xC0 };
    // pxor xmm13, xmm13 -> 66 45 0F EF ED
    const pxor_pat = [_]u8{ 0x66, 0x45, 0x0F, 0xEF, 0xED };
    const save_pos = std.mem.indexOf(u8, code.bytes.items, &save_pat) orelse return error.TestUnexpectedResult;
    const pxor_pos = std.mem.indexOf(u8, code.bytes.items, &pxor_pat) orelse return error.TestUnexpectedResult;
    try std.testing.expect(save_pos < pxor_pos);
}

test "simd_abi: cyclic v128 parallel_copy across XMM regs and spilled stack slots" {
    const allocator = std.testing.allocator;
    var alloc = regalloc.AllocResult{
        .assignments = std.AutoHashMap(ir.VReg, regalloc.Allocation).init(allocator),
        .remat = std.AutoHashMap(ir.VReg, regalloc.RematDef).init(allocator),
        .spill_count = 4,
    };
    defer alloc.deinit();
    try alloc.assignments.put(0, .{ .reg = 2 }); // xmm2
    try alloc.assignments.put(1, .{ .reg = 3 }); // xmm3
    try alloc.assignments.put(2, .{ .stack = -32 });
    try alloc.assignments.put(3, .{ .stack = -48 });

    const pairs = [_]ir.Inst.ParallelCopy{
        .{ .dst = 0, .src = 1, .ty = .v128 },
        .{ .dst = 1, .src = 2, .ty = .v128 },
        .{ .dst = 2, .src = 3, .ty = .v128 },
        .{ .dst = 3, .src = 0, .ty = .v128 },
    };

    var code = emit.CodeBuffer.init(allocator);
    defer code.deinit();
    try emitV128ParallelCopy(&code, &pairs, &alloc);
    // Must emit cycle-break save into xmm13 and stack-to-stack move via xmm14.
    const save_xmm13 = [_]u8{ 0x66, 0x44, 0x0F, 0x6F, 0xEB }; // movdqa xmm13, xmm3
    const load_xmm14 = [_]u8{ 0xF3, 0x44, 0x0F, 0x6F, 0x75, 0xD0 }; // movdqu xmm14, [rbp - 48]
    try std.testing.expect(std.mem.indexOf(u8, code.bytes.items, &save_xmm13) != null);
    try std.testing.expect(std.mem.indexOf(u8, code.bytes.items, &load_xmm14) != null);
}
