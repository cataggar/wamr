//! x86-64 register class for scalar f32/f64 values.
//!
//! Scalar floats share the XMM bank with `v128` values and are allocated together
//! by `gpr_split.zig`. Their locations are kept in the scalar `AllocResult`, so
//! every scalar vreg has exactly one location at any point:
//!
//!   - `.reg < 16`            general-purpose register
//!   - `.reg = xmm_base + n`  xmm`n`
//!   - `.stack`               frame slot
//!
//! The class is a property of the location, not of the use. Integer lowering
//! treats an XMM register like a spill slot: it moves the value through a
//! scratch GPR. Any operation is therefore correct for any location, and float
//! lowering only has to be the fast path.
//!
//! Value invariant: an f32 location holds the scalar zero-extended to 64 bits, as
//! it always has in GPRs and frame slots. Bits 127:64 of an XMM register are
//! undefined. Every f32 producer must keep bits 63:32 clear.
//!
//! `xmm0` and `xmm1` are never allocated: they are scratch within one lowered
//! instruction. `xmm13..xmm15` are SIMD scratch and are only allocatable in
//! functions without `v128` values.

const std = @import("std");
const builtin = @import("builtin");
const ir = @import("../../ir/ir.zig");
const float_vregs = @import("../float_vregs.zig");
const regalloc = @import("../../ir/regalloc.zig");
const emit = @import("emit.zig");
const bulk_mem = @import("bulk_mem.zig");
const abi = @import("simd_abi.zig");
const constraints = @import("gpr_constraints.zig");
const fe = @import("fp_emit.zig");

pub const Reg = emit.Reg;
pub const Xmm = fe.Xmm;
const Ctx = abi.ScalarCtx;

pub const scratch0: Xmm = .xmm0;
pub const scratch1: Xmm = .xmm1;

/// Offset that separates XMM registers from GPRs in a scalar `AllocResult`.
pub const xmm_base: regalloc.PhysReg = 32;

pub fn xmmFromPhys(preg: regalloc.PhysReg) ?Xmm {
    if (preg < xmm_base) return null;
    return @fromBackingInt(@intCast(preg - xmm_base));
}

pub fn gprFromPhys(preg: regalloc.PhysReg) ?Reg {
    if (preg >= xmm_base) return null;
    return @fromBackingInt(@intCast(preg));
}

/// The XMM register holding scalar `vreg`, if that is its home.
pub fn xmmOf(scalar_alloc: *const regalloc.AllocResult, vreg: ir.VReg) ?Xmm {
    const loc = scalar_alloc.get(vreg) orelse return null;
    return switch (loc) {
        .reg => |preg| xmmFromPhys(preg),
        .stack => null,
    };
}

pub const isFloat = float_vregs.isFloat;
pub const isFloatCompare = float_vregs.isFloatCompare;
pub const definesFloat = float_vregs.definesFloat;
pub const FloatVregs = float_vregs.FloatVregs;

// ── Register pool ─────────────────────────────────────────────────────

/// Pool for functions without v128 values. SIMD functions use the smaller
/// `simd_abi.v128_alloc_regs`, which reserves xmm13..xmm15 as scratch.
const scalar_alloc_regs = [_]regalloc.PhysReg{ 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };

pub fn allocEnv(has_v128: bool) constraints.Env {
    const regs: []const regalloc.PhysReg = if (has_v128) &abi.v128_alloc_regs else &scalar_alloc_regs;
    const all = constraints.bit(@intCast(regs.len)) - 1;
    // The pools start at xmm2, and Win64 preserves xmm6 and up.
    const call_clobbered = if (builtin.os.tag == .windows) constraints.bit(4) - 1 else all;
    return .{
        .bank = .xmm,
        .regs = regs,
        .callee_saved = all & ~call_clobbered,
        .call_clobbered = call_clobbered,
        .split_homes_at_calls = true,
        // Does not matter to this bank.
        .guard_page_bounds_elision = false,
        .max_inline_copy = bulk_mem.max_inline_copy,
    };
}

/// By vreg: whether it lives in this bank.
pub fn candidates(func: *const ir.IrFunction, floats: *const FloatVregs, has_v128: bool, allocator: std.mem.Allocator) ![]bool {
    const result = try allocator.alloc(bool, float_vregs.vregCount(func));
    for (result, 0..) |*r, v| r.* = floats.contains(@intCast(v));
    if (!has_v128) return result;
    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            if (inst.dest) |d| if (inst.type == .v128) {
                result[d] = true;
            };
            if (inst.op == .parallel_copy) {
                for (inst.op.parallel_copy) |p| if (p.ty == .v128) {
                    result[p.dst] = true;
                };
            }
        }
    }
    return result;
}

// ── Scalar value access from float lowering ───────────────────────────

/// `vreg` as an instruction operand: its XMM home, its frame slot, its literal,
/// or `scratch` for zeros and values that live in a GPR. Preserves the flags
/// unless an integer constant has to be rematerialised.
pub fn operand(
    code: *emit.CodeBuffer,
    ctx: *const Ctx,
    w: fe.Width,
    vreg: ir.VReg,
    scratch: Xmm,
) !fe.Operand {
    if (ctx.alloc.getRemat(vreg)) |def| {
        const bits: u64 = switch (def) {
            .iconst_32 => |v| @as(u32, @bitCast(v)),
            .iconst_64 => |v| @bitCast(v),
        };
        if (bits != 0) return .{ .literal = try ctx.literals.literal(code.allocator, bits) };
        try fe.zero(code, scratch);
        return .{ .xmm = scratch };
    }
    if (ctx.alloc.get(vreg)) |loc| switch (loc) {
        .reg => |preg| {
            if (xmmFromPhys(preg)) |x| return .{ .xmm = x };
            try fe.fromGpr(code, w, scratch, gprFromPhys(preg).?);
            return .{ .xmm = scratch };
        },
        .stack => |off| return .{ .mem = .{ .base = .rbp, .disp = off } },
    };
    const r = try abi.useScalar(code, ctx.alloc, ctx.const_vals, vreg, .rax);
    try fe.fromGpr(code, w, scratch, r);
    return .{ .xmm = scratch };
}

/// `vreg` in a register: its XMM home, or loaded into `scratch`.
pub fn use(
    code: *emit.CodeBuffer,
    ctx: *const Ctx,
    w: fe.Width,
    vreg: ir.VReg,
    scratch: Xmm,
) !Xmm {
    switch (try operand(code, ctx, w, vreg, scratch)) {
        .xmm => |x| return x,
        else => |src| {
            try fe.load(code, w, scratch, src);
            return scratch;
        },
    }
}

/// Copy `vreg` into `dst`.
pub fn loadInto(
    code: *emit.CodeBuffer,
    ctx: *const Ctx,
    w: fe.Width,
    dst: Xmm,
    vreg: ir.VReg,
) !void {
    try fe.mov(code, dst, try use(code, ctx, w, vreg, dst));
}

pub fn dest(ctx: *const Ctx, vreg: ir.VReg) Xmm {
    return xmmOf(ctx.alloc, vreg) orelse scratch0;
}

pub fn writeDef(
    code: *emit.CodeBuffer,
    ctx: *const Ctx,
    w: fe.Width,
    vreg: ir.VReg,
    result: Xmm,
) !void {
    const loc = ctx.alloc.get(vreg) orelse return;
    switch (loc) {
        .reg => |preg| if (xmmFromPhys(preg)) |x|
            try fe.mov(code, x, result)
        else
            try fe.toGpr(code, w, gprFromPhys(preg).?, result),
        // All 64 bits, so that a GPR reload of an f32 slot is zero-extended.
        .stack => |off| try fe.store(code, .f64, .{ .base = .rbp, .disp = off }, result),
    }
}
