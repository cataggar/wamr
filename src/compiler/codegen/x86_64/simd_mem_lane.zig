//! x86-64 SIMD-128 memory loads/stores, constants, shuffle/swizzle,
//! splat/extract/replace lane, bitwise, any_true, all_true, and bitmask (#1143).

const std = @import("std");
const ir = @import("../../ir/ir.zig");
const regalloc = @import("../../ir/regalloc.zig");
const emit = @import("emit.zig");
const se = @import("simd_emit.zig");
const abi = @import("simd_abi.zig");
const fp_emit = @import("fp_emit.zig");
const fp_regs = @import("fp_regs.zig");

const Xmm = se.Xmm;
const Reg = emit.Reg;

pub const MemCtx = struct {
    scalar: *const abi.ScalarCtx,
    v128_alloc: *const regalloc.AllocResult,
};

pub const MemAddr = union(enum) {
    direct: struct { base: Reg, disp: i32 },
    sib: struct { base: Reg, index: Reg, disp: i32 },
};

pub fn prepareMemAddr(
    code: *emit.CodeBuffer,
    ctx: *const abi.ScalarCtx,
    base: ir.VReg,
    offset: u32,
    access_size: u8,
    bounds_known: bool,
    checked_end: u64,
    memory_idx: u32,
) !MemAddr {
    const elide_bounds = bounds_known or (memory_idx == 0 and ctx.guard_page_bounds_elision);
    if (memory_idx == 0 and elide_bounds) {
        if (ctx.const_vals.get(base)) |c| {
            const addr64: u64 = @as(u64, @as(u32, @truncate(@as(u64, @bitCast(c))))) + @as(u64, offset);
            if (addr64 <= 0x7FFF_FFFF) {
                return .{ .direct = .{ .base = .r15, .disp = @intCast(addr64) } };
            }
        }
    }
    const base_reg = try abi.useScalar(code, ctx.alloc, ctx.const_vals, base, .rax);
    const idx_reg: Reg = if (elide_bounds and offset <= 0x7FFF_FFFF and ctx.clean_u32_vregs.contains(base))
        base_reg
    else blk: {
        try code.movRegReg32(.rax, base_reg);
        break :blk .rax;
    };
    if (!elide_bounds) {
        const end_offset = if (checked_end > 0) checked_end else @as(u64, offset) + @as(u64, access_size);
        if (memory_idx == 0) {
            try ctx.emit_bounds_check(code, end_offset);
        } else {
            try ctx.emit_indexed_bounds_check.?(code, memory_idx, end_offset);
        }
    }
    const memory_base: Reg = if (memory_idx == 0) .r15 else .r10;
    if (memory_idx != 0) try ctx.load_memory_base.?(code, memory_idx, memory_base);
    if (offset <= 0x7FFF_FFFF) {
        return .{ .sib = .{ .base = memory_base, .index = idx_reg, .disp = @intCast(offset) } };
    }
    if (idx_reg != .rax) try code.movRegReg32(.rax, idx_reg);
    try code.movRegImm64(.rcx, @as(u64, offset));
    try code.addRegReg(.rax, .rcx);
    return .{ .sib = .{ .base = memory_base, .index = .rax, .disp = 0 } };
}

fn loadScalarMem(code: *emit.CodeBuffer, dst: Reg, addr: MemAddr, size: u8) !void {
    switch (addr) {
        .direct => |d| try code.movRegMemSized(dst, d.base, d.disp, size),
        .sib => |s| try code.movRegMemSIBSized(dst, s.base, s.index, 0, s.disp, size),
    }
}

fn storeScalarMem(code: *emit.CodeBuffer, addr: MemAddr, src: Reg, size: u8) !void {
    switch (addr) {
        .direct => |d| try code.movMemRegSized(d.base, d.disp, src, size),
        .sib => |s| try code.movMemSIBRegSized(s.base, s.index, 0, s.disp, src, size),
    }
}

// ── Memory Loads & Stores ─────────────────────────────────────────────

pub fn emitV128Load(code: *emit.CodeBuffer, inst: ir.Inst, ld: ir.Inst.V128Mem, ctx: *const MemCtx) !void {
    const dest = inst.dest orelse return;
    const addr = try prepareMemAddr(code, ctx.scalar, ld.base, ld.offset, 16, ld.bounds_known, ld.checked_end, ld.memory_idx);
    const dr = abi.destV128(ctx.v128_alloc, dest, abi.v128_tmp0);
    switch (addr) {
        .direct => |d| try se.movdquLoad(code, dr, d.base, d.disp),
        .sib => |s| try se.movdquLoadSIB(code, dr, s.base, s.index, s.disp),
    }
    try abi.writeDefV128(code, ctx.v128_alloc, dest, dr);
}

pub fn emitV128LoadSplat(code: *emit.CodeBuffer, inst: ir.Inst, ld: ir.Inst.V128LoadSplat, ctx: *const MemCtx) !void {
    const dest = inst.dest orelse return;
    const addr = try prepareMemAddr(code, ctx.scalar, ld.base, ld.offset, ld.accessSize(), ld.bounds_known, ld.checked_end, ld.memory_idx);
    const dr = abi.destV128(ctx.v128_alloc, dest, abi.v128_tmp0);
    switch (ld.width) {
        .i8x16 => {
            try loadScalarMem(code, .rax, addr, 1);
            try se.movdFromGpr(code, dr, .rax);
            try se.pxor(code, abi.v128_tmp1, abi.v128_tmp1);
            try se.pshufb(code, dr, abi.v128_tmp1);
        },
        .i16x8 => {
            try loadScalarMem(code, .rax, addr, 2);
            try se.movdFromGpr(code, dr, .rax);
            try se.pshuflw(code, dr, dr, 0x00);
            try se.pshufd(code, dr, dr, 0x00);
        },
        .i32x4 => {
            switch (addr) {
                .direct => |d| try se.movdLoadMem(code, dr, d.base, d.disp),
                .sib => |s| try se.movdLoadSIB(code, dr, s.base, s.index, s.disp),
            }
            try se.pshufd(code, dr, dr, 0x00);
        },
        .i64x2 => {
            switch (addr) {
                .direct => |d| try se.movqLoadMem(code, dr, d.base, d.disp),
                .sib => |s| try se.movqLoadSIB(code, dr, s.base, s.index, s.disp),
            }
            try se.punpcklqdq(code, dr, dr);
        },
    }
    try abi.writeDefV128(code, ctx.v128_alloc, dest, dr);
}

pub fn emitV128LoadZero(code: *emit.CodeBuffer, inst: ir.Inst, ld: ir.Inst.V128LoadZero, ctx: *const MemCtx) !void {
    const dest = inst.dest orelse return;
    const addr = try prepareMemAddr(code, ctx.scalar, ld.base, ld.offset, ld.accessSize(), ld.bounds_known, ld.checked_end, ld.memory_idx);
    const dr = abi.destV128(ctx.v128_alloc, dest, abi.v128_tmp0);
    switch (ld.width) {
        .i32 => switch (addr) {
            .direct => |d| try se.movdLoadMem(code, dr, d.base, d.disp),
            .sib => |s| try se.movdLoadSIB(code, dr, s.base, s.index, s.disp),
        },
        .i64 => switch (addr) {
            .direct => |d| try se.movqLoadMem(code, dr, d.base, d.disp),
            .sib => |s| try se.movqLoadSIB(code, dr, s.base, s.index, s.disp),
        },
    }
    try abi.writeDefV128(code, ctx.v128_alloc, dest, dr);
}

pub fn emitV128LoadExtend(code: *emit.CodeBuffer, inst: ir.Inst, ld: ir.Inst.V128LoadExtend, ctx: *const MemCtx) !void {
    const dest = inst.dest orelse return;
    const addr = try prepareMemAddr(code, ctx.scalar, ld.base, ld.offset, ld.accessSize(), ld.bounds_known, ld.checked_end, ld.memory_idx);
    const dr = abi.destV128(ctx.v128_alloc, dest, abi.v128_tmp0);
    const op_byte: u8 = switch (ld.src_width) {
        .i8x8 => if (ld.sign == .signed) 0x20 else 0x30,
        .i16x4 => if (ld.sign == .signed) 0x23 else 0x33,
        .i32x2 => if (ld.sign == .signed) 0x25 else 0x35,
    };
    switch (addr) {
        .direct => |d| try se.pmovExtendLoadMem(code, op_byte, dr, d.base, d.disp),
        .sib => |s| try se.pmovExtendLoadSIB(code, op_byte, dr, s.base, s.index, s.disp),
    }
    try abi.writeDefV128(code, ctx.v128_alloc, dest, dr);
}

pub fn emitV128LoadLane(code: *emit.CodeBuffer, inst: ir.Inst, ld: ir.Inst.V128LoadLane, ctx: *const MemCtx) !void {
    const dest = inst.dest orelse return;
    const addr = try prepareMemAddr(code, ctx.scalar, ld.base, ld.offset, ld.accessSize(), ld.bounds_known, ld.checked_end, ld.memory_idx);
    try loadScalarMem(code, .rax, addr, ld.accessSize());
    const vec_x = try abi.useV128(code, ctx.v128_alloc, ld.vector, abi.v128_tmp0);
    const dr = abi.destV128(ctx.v128_alloc, dest, abi.v128_tmp0);
    try se.movdqa(code, dr, vec_x);
    switch (ld.width) {
        .i8 => try se.pinsrb(code, dr, .rax, @intCast(ld.lane)),
        .i16 => try se.pinsrw(code, dr, .rax, @intCast(ld.lane)),
        .i32 => try se.pinsrd(code, dr, .rax, @intCast(ld.lane)),
        .i64 => try se.pinsrq(code, dr, .rax, @intCast(ld.lane)),
    }
    try abi.writeDefV128(code, ctx.v128_alloc, dest, dr);
}

pub fn emitV128Store(code: *emit.CodeBuffer, st: ir.Inst.V128Store, ctx: *const MemCtx) !void {
    const addr = try prepareMemAddr(code, ctx.scalar, st.base, st.offset, 16, st.bounds_known, st.checked_end, st.memory_idx);
    const val_x = try abi.useV128(code, ctx.v128_alloc, st.val, abi.v128_tmp0);
    switch (addr) {
        .direct => |d| try se.movdquStore(code, d.base, d.disp, val_x),
        .sib => |s| try se.movdquStoreSIB(code, s.base, s.index, s.disp, val_x),
    }
}

pub fn emitV128StoreLane(code: *emit.CodeBuffer, st: ir.Inst.V128StoreLane, ctx: *const MemCtx) !void {
    const addr = try prepareMemAddr(code, ctx.scalar, st.base, st.offset, st.accessSize(), st.bounds_known, st.checked_end, st.memory_idx);
    const vec_x = try abi.useV128(code, ctx.v128_alloc, st.vector, abi.v128_tmp0);
    switch (st.width) {
        .i8 => try se.pextrb(code, .rcx, vec_x, @intCast(st.lane)),
        .i16 => try se.pextrw(code, .rcx, vec_x, @intCast(st.lane)),
        .i32 => try se.pextrd(code, .rcx, vec_x, @intCast(st.lane)),
        .i64 => try se.pextrq(code, .rcx, vec_x, @intCast(st.lane)),
    }
    try storeScalarMem(code, addr, .rcx, st.accessSize());
}

// ── Constants, Shuffle, Swizzle ───────────────────────────────────────

pub fn emitV128ConstInst(code: *emit.CodeBuffer, inst: ir.Inst, val: u128, v128_alloc: *const regalloc.AllocResult) !void {
    const dest = inst.dest orelse return;
    const dr = abi.destV128(v128_alloc, dest, abi.v128_tmp0);
    try se.emitV128Const(code, dr, val, .rax);
    try abi.writeDefV128(code, v128_alloc, dest, dr);
}

pub fn emitI8x16Shuffle(code: *emit.CodeBuffer, inst: ir.Inst, sh: ir.Inst.I8x16Shuffle, v128_alloc: *const regalloc.AllocResult) !void {
    const dest = inst.dest orelse return;
    var mask_l_bytes: [16]u8 = @splat(0x80);
    var mask_r_bytes: [16]u8 = @splat(0x80);
    var uses_l = false;
    var uses_r = false;
    for (sh.lanes, 0..) |lane, i| {
        if (lane < 16) {
            mask_l_bytes[i] = lane;
            uses_l = true;
        } else {
            mask_r_bytes[i] = lane - 16;
            uses_r = true;
        }
    }
    const mask_l: u128 = @bitCast(mask_l_bytes);
    const mask_r: u128 = @bitCast(mask_r_bytes);

    if (uses_l and !uses_r) {
        const lhs_x = try abi.useV128(code, v128_alloc, sh.lhs, abi.v128_tmp0);
        try se.movdqa(code, abi.v128_tmp0, lhs_x);
        try se.emitV128Const(code, abi.v128_tmp1, mask_l, .rax);
        try se.pshufb(code, abi.v128_tmp0, abi.v128_tmp1);
        try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
        return;
    }
    if (uses_r and !uses_l) {
        const rhs_x = try abi.useV128(code, v128_alloc, sh.rhs, abi.v128_tmp0);
        try se.movdqa(code, abi.v128_tmp0, rhs_x);
        try se.emitV128Const(code, abi.v128_tmp1, mask_r, .rax);
        try se.pshufb(code, abi.v128_tmp0, abi.v128_tmp1);
        try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
        return;
    }

    const lhs_x = try abi.useV128(code, v128_alloc, sh.lhs, abi.v128_tmp0);
    try se.movdqa(code, abi.v128_tmp0, lhs_x);
    try se.emitV128Const(code, abi.v128_tmp2, mask_l, .rax);
    try se.pshufb(code, abi.v128_tmp0, abi.v128_tmp2);

    const rhs_x = try abi.useV128(code, v128_alloc, sh.rhs, abi.v128_tmp1);
    try se.movdqa(code, abi.v128_tmp1, rhs_x);
    try se.emitV128Const(code, abi.v128_tmp2, mask_r, .rax);
    try se.pshufb(code, abi.v128_tmp1, abi.v128_tmp2);

    try se.por(code, abi.v128_tmp0, abi.v128_tmp1);
    try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
}

pub fn emitI8x16Swizzle(code: *emit.CodeBuffer, inst: ir.Inst, sw: ir.Inst.I8x16Swizzle, v128_alloc: *const regalloc.AllocResult) !void {
    const dest = inst.dest orelse return;
    // Saturate-add 0x70 to each index byte: 0..15 -> 0x70..0x7F (bit 7 = 0, low 4 bits preserved),
    // 16..255 -> 0x80..0xFF (bit 7 = 1, so PSHUFB outputs 0).
    const idx_x = try abi.useV128(code, v128_alloc, sw.indices, abi.v128_tmp1);
    try se.movdqa(code, abi.v128_tmp1, idx_x);
    try se.emitSplatU32(code, abi.v128_tmp2, 0x7070_7070, .rax);
    try se.paddusb(code, abi.v128_tmp1, abi.v128_tmp2);

    const vec_x = try abi.useV128(code, v128_alloc, sw.vector, abi.v128_tmp0);
    try se.movdqa(code, abi.v128_tmp0, vec_x);
    try se.pshufb(code, abi.v128_tmp0, abi.v128_tmp1);
    try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
}

// ── Bitwise, AnyTrue, AllTrue, Bitmask ────────────────────────────────

pub fn emitV128Not(code: *emit.CodeBuffer, inst: ir.Inst, src: ir.VReg, v128_alloc: *const regalloc.AllocResult) !void {
    const dest = inst.dest orelse return;
    const src_x = try abi.useV128(code, v128_alloc, src, abi.v128_tmp0);
    const dr = abi.destV128(v128_alloc, dest, abi.v128_tmp0);
    try se.pcmpeqd(code, abi.v128_tmp1, abi.v128_tmp1);
    try se.movdqa(code, dr, src_x);
    try se.pxor(code, dr, abi.v128_tmp1);
    try abi.writeDefV128(code, v128_alloc, dest, dr);
}

pub fn emitV128Bitwise(code: *emit.CodeBuffer, inst: ir.Inst, bin: ir.Inst.V128Bitwise, v128_alloc: *const regalloc.AllocResult) !void {
    const dest = inst.dest orelse return;
    switch (bin.op) {
        .@"and" => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pand),
        .@"or" => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.por),
        .xor => try abi.emitTwoAddr(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pxor),
        // Wasm andnot(lhs, rhs) = lhs & ~rhs; x86 pandn(dst, src) = (~dst) & src.
        .andnot => try abi.emitTwoAddrSwapped(code, v128_alloc, dest, bin.lhs, bin.rhs, se.pandn),
    }
}

pub fn emitV128Bitselect(code: *emit.CodeBuffer, inst: ir.Inst, sel: ir.Inst.V128Bitselect, v128_alloc: *const regalloc.AllocResult) !void {
    const dest = inst.dest orelse return;
    const a_x = try abi.useV128(code, v128_alloc, sel.a, abi.v128_tmp0);
    try se.movdqa(code, abi.v128_tmp0, a_x);
    const mask_x = try abi.useV128(code, v128_alloc, sel.mask, abi.v128_tmp2);
    try se.pand(code, abi.v128_tmp0, mask_x);

    try se.movdqa(code, abi.v128_tmp1, mask_x);
    const b_x = try abi.useV128(code, v128_alloc, sel.b, abi.v128_tmp2);
    try se.pandn(code, abi.v128_tmp1, b_x);

    try se.por(code, abi.v128_tmp0, abi.v128_tmp1);
    try abi.writeDefV128(code, v128_alloc, dest, abi.v128_tmp0);
}

pub fn emitV128AnyTrue(
    code: *emit.CodeBuffer,
    inst: ir.Inst,
    src: ir.VReg,
    scalar_alloc: *const regalloc.AllocResult,
    v128_alloc: *const regalloc.AllocResult,
) !void {
    const dest = inst.dest orelse return;
    const src_x = try abi.useV128(code, v128_alloc, src, abi.v128_tmp0);
    const dr = abi.destScalar(scalar_alloc, dest);
    try se.ptest(code, src_x, src_x);
    try code.setcc(0x5, dr); // SETNZ
    try code.movzxByte(dr, dr);
    try abi.writeDefScalar(code, scalar_alloc, dest, dr);
}

pub fn emitSimdAllTrue(
    code: *emit.CodeBuffer,
    inst: ir.Inst,
    op: ir.Inst.SimdAllTrue,
    scalar_alloc: *const regalloc.AllocResult,
    v128_alloc: *const regalloc.AllocResult,
) !void {
    const dest = inst.dest orelse return;
    const src_x = try abi.useV128(code, v128_alloc, op.vector, abi.v128_tmp0);
    const dr = abi.destScalar(scalar_alloc, dest);
    try se.pxor(code, abi.v128_tmp1, abi.v128_tmp1);
    switch (op.width) {
        .i8x16 => try se.pcmpeqb(code, abi.v128_tmp1, src_x),
        .i16x8 => try se.pcmpeqw(code, abi.v128_tmp1, src_x),
        .i32x4 => try se.pcmpeqd(code, abi.v128_tmp1, src_x),
        .i64x2 => try se.pcmpeqq(code, abi.v128_tmp1, src_x),
    }
    try se.ptest(code, abi.v128_tmp1, abi.v128_tmp1);
    try code.setcc(0x4, dr); // SETZ: ZF=1 iff zero lanes matched 0
    try code.movzxByte(dr, dr);
    try abi.writeDefScalar(code, scalar_alloc, dest, dr);
}

pub fn emitSimdBitmask(
    code: *emit.CodeBuffer,
    inst: ir.Inst,
    op: ir.Inst.SimdBitmask,
    scalar_alloc: *const regalloc.AllocResult,
    v128_alloc: *const regalloc.AllocResult,
) !void {
    const dest = inst.dest orelse return;
    const src_x = try abi.useV128(code, v128_alloc, op.vector, abi.v128_tmp0);
    const dr = abi.destScalar(scalar_alloc, dest);
    switch (op.width) {
        .i8x16 => try se.pmovmskb(code, dr, src_x),
        .i16x8 => {
            // packsswb preserves the sign bit of every i16 lane (positive -> [0,127], negative -> [-128,-1]).
            try se.movdqa(code, abi.v128_tmp0, src_x);
            try se.packsswb(code, abi.v128_tmp0, abi.v128_tmp0);
            try se.pmovmskb(code, dr, abi.v128_tmp0);
            try code.andRegImm32_32(dr, 0xFF);
        },
        .i32x4 => try se.movmskps(code, dr, src_x),
        .i64x2 => try se.movmskpd(code, dr, src_x),
    }
    try abi.writeDefScalar(code, scalar_alloc, dest, dr);
}

// ── Splat / Extract Lane / Replace Lane ───────────────────────────────

/// The XMM home of a scalar lane operand, for lane widths that can use it directly.
fn floatLaneHome(ctx: *const MemCtx, vreg: ir.VReg, lane_bytes: u8) ?Xmm {
    if (lane_bytes < 4) return null;
    return fp_regs.xmmOf(ctx.scalar.alloc, vreg);
}

pub fn emitSplat(
    code: *emit.CodeBuffer,
    inst: ir.Inst,
    val: ir.VReg,
    lane_bytes: u8,
    ctx: *const MemCtx,
) !void {
    const dest = inst.dest orelse return;
    const dr = abi.destV128(ctx.v128_alloc, dest, abi.v128_tmp0);
    if (floatLaneHome(ctx, val, lane_bytes)) |src_x| {
        try se.pshufd(code, dr, src_x, if (lane_bytes == 4) 0x00 else 0x44);
        return abi.writeDefV128(code, ctx.v128_alloc, dest, dr);
    }
    const src_r = try abi.useScalar(code, ctx.scalar.alloc, ctx.scalar.const_vals, val, .rax);
    switch (lane_bytes) {
        1 => {
            try se.movdFromGpr(code, dr, src_r);
            try se.pxor(code, abi.v128_tmp1, abi.v128_tmp1);
            try se.pshufb(code, dr, abi.v128_tmp1);
        },
        2 => {
            try se.movdFromGpr(code, dr, src_r);
            try se.pshuflw(code, dr, dr, 0x00);
            try se.pshufd(code, dr, dr, 0x00);
        },
        4 => {
            try se.movdFromGpr(code, dr, src_r);
            try se.pshufd(code, dr, dr, 0x00);
        },
        8 => {
            try se.movqFromGpr(code, dr, src_r);
            try se.punpcklqdq(code, dr, dr);
        },
        else => unreachable,
    }
    try abi.writeDefV128(code, ctx.v128_alloc, dest, dr);
}

pub fn emitExtractLane(
    code: *emit.CodeBuffer,
    inst: ir.Inst,
    vec: ir.VReg,
    lane: u8,
    lane_bytes: u8,
    signed: bool,
    ctx: *const MemCtx,
) !void {
    const dest = inst.dest orelse return;
    const vec_x = try abi.useV128(code, ctx.v128_alloc, vec, abi.v128_tmp0);
    if (floatLaneHome(ctx, dest, lane_bytes)) |dst_x| {
        if (lane_bytes == 8) return se.pshufd(code, dst_x, vec_x, if (lane == 0) 0x44 else 0xEE);
        // Zeroes the other lanes: an f32 home is clear above bit 31.
        return fp_emit.insertps(code, dst_x, vec_x, @intCast(lane), 0, 0b1110);
    }
    const dr = abi.destScalar(ctx.scalar.alloc, dest);
    switch (lane_bytes) {
        1 => {
            try se.pextrb(code, dr, vec_x, @intCast(lane));
            if (signed) try se.movsxByteTo32(code, dr, dr);
            try abi.writeDefScalar(code, ctx.scalar.alloc, dest, dr);
        },
        2 => {
            try se.pextrw(code, dr, vec_x, @intCast(lane));
            if (signed) try se.movsxWordTo32(code, dr, dr);
            try abi.writeDefScalar(code, ctx.scalar.alloc, dest, dr);
        },
        4 => {
            if (lane == 0) {
                try se.movdToGpr(code, dr, vec_x);
            } else {
                try se.pextrd(code, dr, vec_x, @intCast(lane));
            }
            try abi.writeDefScalar(code, ctx.scalar.alloc, dest, dr);
        },
        8 => {
            if (lane == 0) {
                try se.movqToGpr(code, dr, vec_x);
            } else {
                try se.pextrq(code, dr, vec_x, @intCast(lane));
            }
            try abi.writeDefScalar(code, ctx.scalar.alloc, dest, dr);
        },
        else => unreachable,
    }
}

pub fn emitReplaceLane(
    code: *emit.CodeBuffer,
    inst: ir.Inst,
    vec: ir.VReg,
    val: ir.VReg,
    lane: u8,
    lane_bytes: u8,
    ctx: *const MemCtx,
) !void {
    const dest = inst.dest orelse return;
    const vec_x = try abi.useV128(code, ctx.v128_alloc, vec, abi.v128_tmp0);
    if (floatLaneHome(ctx, val, lane_bytes)) |val_x| {
        // Built in a scratch so that `dest` may share a register with `val`.
        try se.movdqa(code, abi.v128_tmp0, vec_x);
        if (lane_bytes == 4)
            try fp_emit.insertps(code, abi.v128_tmp0, val_x, 0, @intCast(lane), 0)
        else if (lane == 0)
            try fp_emit.mergeLow64(code, abi.v128_tmp0, val_x)
        else
            try se.punpcklqdq(code, abi.v128_tmp0, val_x);
        return abi.writeDefV128(code, ctx.v128_alloc, dest, abi.v128_tmp0);
    }
    const val_r = try abi.useScalar(code, ctx.scalar.alloc, ctx.scalar.const_vals, val, .rax);
    const dr = abi.destV128(ctx.v128_alloc, dest, abi.v128_tmp0);
    try se.movdqa(code, dr, vec_x);
    switch (lane_bytes) {
        1 => try se.pinsrb(code, dr, val_r, @intCast(lane)),
        2 => try se.pinsrw(code, dr, val_r, @intCast(lane)),
        4 => try se.pinsrd(code, dr, val_r, @intCast(lane)),
        8 => try se.pinsrq(code, dr, val_r, @intCast(lane)),
        else => unreachable,
    }
    try abi.writeDefV128(code, ctx.v128_alloc, dest, dr);
}
