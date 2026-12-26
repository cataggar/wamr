//! x86-64 lowering of scalar f32/f64 instructions on XMM homes.
//!
//! Every lowering here tolerates any overlap between the destination and its
//! operands: an operand is fully read before, or by, the instruction that first
//! writes the destination. `gpr_constraints.xmmTraits` relies on that.
//!
//! Temporaries are rax, rcx, xmm0 and xmm1, which are never allocated.
//!
//! Operands are never commuted. SSE returns the first operand's NaN when both
//! inputs are NaN, so commuting would change the propagated payload.

const std = @import("std");
const ir = @import("../../ir/ir.zig");
const emit = @import("emit.zig");
const abi = @import("simd_abi.zig");
const mem_lane = @import("simd_mem_lane.zig");
const fe = @import("fp_emit.zig");
const regs = @import("fp_regs.zig");
const se = @import("simd_emit.zig");

const Reg = regs.Reg;
const Xmm = regs.Xmm;
const Width = fe.Width;
const s0 = regs.scratch0;
const s1 = regs.scratch1;

pub const TrapFn = *const fn (*emit.CodeBuffer) anyerror!void;

pub const Ctx = struct {
    scalar: abi.ScalarCtx,
    /// Calls the noreturn invalid-conversion trap helper.
    emit_invalid_conversion_trap: TrapFn,
    /// False when no scalar vreg lives in an XMM register, so that integer code
    /// skips the home lookups.
    has_xmm_homes: bool,
    /// Float comparisons folded into their single `select` user.
    fused_selects: *const std.AutoHashMap(ir.VReg, SelectFusion),
    /// Win64 callee-saved XMM registers this function must preserve.
    win64_used_xmms: [abi.win64_callee_saved_xmms.len]bool,
    win64_xmm_save_off: i32,

    pub fn xmmOf(self: *const Ctx, vreg: ir.VReg) ?Xmm {
        if (!self.has_xmm_homes) return null;
        return regs.xmmOf(self.scalar.alloc, vreg);
    }
};

/// Lower a scalar float instruction: anything that computes on, converts to or
/// converts from f32/f64 values. Memory, variable access and control flow are
/// handled by the `try*` helpers below.
pub fn lower(code: *emit.CodeBuffer, inst: ir.Inst, ctx: *const Ctx) !void {
    const dest = inst.dest orelse return;
    switch (inst.op) {
        .fconst_32 => |v| try constant(code, ctx, dest, .f32, @as(u32, @bitCast(v))),
        .fconst_64 => |v| try constant(code, ctx, dest, .f64, @bitCast(v)),

        .add => |b| try binary(code, ctx, dest, .of(inst.type), .add, b),
        .sub => |b| try binary(code, ctx, dest, .of(inst.type), .sub, b),
        .mul => |b| try binary(code, ctx, dest, .of(inst.type), .mul, b),
        .div_s => |b| try binary(code, ctx, dest, .of(inst.type), .div, b),
        .f_min => |b| try minMax(code, ctx, dest, .of(inst.type), .min, b),
        .f_max => |b| try minMax(code, ctx, dest, .of(inst.type), .max, b),
        .f_copysign => |b| try copysign(code, ctx, dest, .of(inst.type), b),

        .f_neg => |v| try signBit(code, ctx, dest, .of(inst.type), .xor, v),
        .f_abs => |v| try signBit(code, ctx, dest, .of(inst.type), .@"and", v),
        .f_sqrt => |v| try unary(code, ctx, dest, .of(inst.type), .sqrt, v),
        .f_ceil => |v| try unary(code, ctx, dest, .of(inst.type), .{ .round = .ceil }, v),
        .f_floor => |v| try unary(code, ctx, dest, .of(inst.type), .{ .round = .floor }, v),
        .f_trunc => |v| try unary(code, ctx, dest, .of(inst.type), .{ .round = .trunc }, v),
        .f_nearest => |v| try unary(code, ctx, dest, .of(inst.type), .{ .round = .nearest }, v),

        .f_eq, .f_ne, .f_lt, .f_gt, .f_le, .f_ge => try compare(code, ctx, dest, inst),

        .demote_f64 => |v| try demote(code, ctx, dest, v),
        .promote_f32 => |v| try promote(code, ctx, dest, v),
        .reinterpret => |v| try reinterpret(code, ctx, dest, inst.type, v),

        .convert_i32_s => |v| try convert(code, ctx, dest, .of(inst.type), .s32, v),
        .convert_i32_u => |v| try convert(code, ctx, dest, .of(inst.type), .u32, v),
        .convert_i64_s => |v| try convert(code, ctx, dest, .of(inst.type), .s64, v),
        .convert_i64_u => |v| try convertU64(code, ctx, dest, .of(inst.type), v),

        .trunc_f32_s => |v| try truncSigned(code, ctx, dest, .f32, inst.type, .trap, v),
        .trunc_f64_s => |v| try truncSigned(code, ctx, dest, .f64, inst.type, .trap, v),
        .trunc_f32_u => |v| try truncUnsigned(code, ctx, dest, .f32, inst.type, .trap, v),
        .trunc_f64_u => |v| try truncUnsigned(code, ctx, dest, .f64, inst.type, .trap, v),
        .trunc_sat_f32_s => |v| try truncSigned(code, ctx, dest, .f32, inst.type, .saturate, v),
        .trunc_sat_f64_s => |v| try truncSigned(code, ctx, dest, .f64, inst.type, .saturate, v),
        .trunc_sat_f32_u => |v| try truncUnsigned(code, ctx, dest, .f32, inst.type, .saturate, v),
        .trunc_sat_f64_u => |v| try truncUnsigned(code, ctx, dest, .f64, inst.type, .saturate, v),

        else => unreachable,
    }
}

// ── Constants and moves ───────────────────────────────────────────────

/// Only constants of the GPR class are materialised at their definition.
fn constant(code: *emit.CodeBuffer, ctx: *const Ctx, dest: ir.VReg, w: Width, bits: u64) !void {
    if (ctx.scalar.alloc.isRemat(dest)) return;
    const dr = abi.destScalar(ctx.scalar.alloc, dest);
    if (w == .f32)
        try code.movRegImm32_32(dr, @intCast(bits))
    else
        try code.movRegImm64(dr, bits);
    try abi.writeDefScalar(code, ctx.scalar.alloc, dest, dr);
}

fn literal(code: *emit.CodeBuffer, ctx: *const Ctx, bits: u64) !fe.Operand {
    return .{ .literal = try ctx.scalar.literals.literal(code.allocator, bits) };
}

fn reinterpret(code: *emit.CodeBuffer, ctx: *const Ctx, dest: ir.VReg, to: ir.IrType, v: ir.VReg) !void {
    const w: Width = if (to == .f32 or to == .i32) .f32 else .f64;
    if (ctx.xmmOf(dest)) |x| return regs.loadInto(code, &ctx.scalar, w, x, v);
    if (ctx.xmmOf(v)) |x| {
        const dr = abi.destScalar(ctx.scalar.alloc, dest);
        try fe.toGpr(code, w, dr, x);
        return abi.writeDefScalar(code, ctx.scalar.alloc, dest, dr);
    }
    const src = try abi.useScalar(code, ctx.scalar.alloc, ctx.scalar.const_vals, v, .rax);
    try writeInt(code, ctx, dest, src, w == .f32);
}

fn writeInt(code: *emit.CodeBuffer, ctx: *const Ctx, dest: ir.VReg, src: Reg, is32: bool) !void {
    if (!is32) return abi.writeDefScalar(code, ctx.scalar.alloc, dest, src);
    const dr = abi.destScalar(ctx.scalar.alloc, dest);
    try code.movRegReg32(dr, src);
    try abi.writeDefScalar(code, ctx.scalar.alloc, dest, dr);
}

// ── Arithmetic ────────────────────────────────────────────────────────

/// The register to compute `lhs op rhs` in: the destination, unless writing it
/// first would destroy `rhs`.
fn twoAddressTarget(ctx: *const Ctx, dest: ir.VReg, lhs: ir.VReg, rhs: fe.Operand) Xmm {
    const dr = regs.dest(&ctx.scalar, dest);
    if (rhs == .xmm and rhs.xmm == dr and ctx.xmmOf(lhs) != dr) return s0;
    return dr;
}

fn binary(code: *emit.CodeBuffer, ctx: *const Ctx, dest: ir.VReg, w: Width, op: fe.Arith, b: ir.Inst.BinOp) !void {
    const rhs = try regs.operand(code, &ctx.scalar, w, b.rhs, s1);
    const target = twoAddressTarget(ctx, dest, b.lhs, rhs);
    try regs.loadInto(code, &ctx.scalar, w, target, b.lhs);
    try fe.arith(code, w, op, target, rhs);
    try regs.writeDef(code, &ctx.scalar, w, dest, target);
}

const UnaryOp = union(enum) {
    sqrt,
    round: fe.Rounding,
};

fn unary(code: *emit.CodeBuffer, ctx: *const Ctx, dest: ir.VReg, w: Width, op: UnaryOp, v: ir.VReg) !void {
    const src = try regs.operand(code, &ctx.scalar, w, v, s1);
    const dr = regs.dest(&ctx.scalar, dest);
    // These instructions keep the destination's upper bits, which would leave
    // stale f32 high bits and a false dependency.
    if (src != .xmm or src.xmm != dr) try fe.zero(code, dr);
    switch (op) {
        .sqrt => try fe.arith(code, w, .sqrt, dr, src),
        .round => |mode| try fe.round(code, w, mode, dr, src),
    }
    try regs.writeDef(code, &ctx.scalar, w, dest, dr);
}

/// Load `s1` with a mask of every bit except the sign (`.magnitude`) or only
/// the sign bit (`.sign`). The f32 masks are clear above bit 31.
fn signMask(code: *emit.CodeBuffer, w: Width, which: enum { magnitude, sign }) !void {
    try se.pcmpeqd(code, s1, s1);
    switch (which) {
        .magnitude => try se.psrlqImm(code, s1, if (w == .f32) 33 else 1),
        .sign => {
            try se.psllqImm(code, s1, 63);
            if (w == .f32) try se.psrlqImm(code, s1, 32);
        },
    }
}

fn signBit(code: *emit.CodeBuffer, ctx: *const Ctx, dest: ir.VReg, w: Width, op: fe.Logic, v: ir.VReg) !void {
    const dr = regs.dest(&ctx.scalar, dest);
    try regs.loadInto(code, &ctx.scalar, w, dr, v);
    try signMask(code, w, if (op == .xor) .sign else .magnitude);
    try fe.logic(code, op, dr, s1);
    try regs.writeDef(code, &ctx.scalar, w, dest, dr);
}

fn copysign(code: *emit.CodeBuffer, ctx: *const Ctx, dest: ir.VReg, w: Width, b: ir.Inst.BinOp) !void {
    const rhs = ctx.xmmOf(b.rhs) orelse return copysignGpr(code, ctx, dest, w, b);
    try regs.loadInto(code, &ctx.scalar, w, s0, b.lhs);
    try signMask(code, w, .magnitude);
    try fe.logic(code, .@"and", s0, s1);
    try fe.logic(code, .andn, s1, rhs);
    try fe.logic(code, .@"or", s0, s1);
    try regs.writeDef(code, &ctx.scalar, w, dest, s0);
}

fn copysignGpr(code: *emit.CodeBuffer, ctx: *const Ctx, dest: ir.VReg, w: Width, b: ir.Inst.BinOp) !void {
    const lhs = try abi.useScalar(code, ctx.scalar.alloc, ctx.scalar.const_vals, b.lhs, .rax);
    if (lhs != .rax) try code.movRegReg(.rax, lhs);
    const rhs = try abi.useScalar(code, ctx.scalar.alloc, ctx.scalar.const_vals, b.rhs, .rcx);
    if (rhs != .rcx) try code.movRegReg(.rcx, rhs);
    const shl: u3 = 4;
    const shr: u3 = 5;
    const is64 = w == .f64;
    const sign_shift: u8 = if (is64) 63 else 31;
    try code.shiftRegImm8(.rax, shl, 1, is64);
    try code.shiftRegImm8(.rax, shr, 1, is64);
    try code.shiftRegImm8(.rcx, shr, sign_shift, is64);
    try code.shiftRegImm8(.rcx, shl, sign_shift, is64);
    try code.orRegReg(.rax, .rcx);
    try abi.writeDefScalar(code, ctx.scalar.alloc, dest, .rax);
}

/// Wasm min/max: any NaN gives the canonical NaN, and -0 orders below +0.
/// MINSx/MAXSx return the second operand in both cases, so those are split off.
fn minMax(code: *emit.CodeBuffer, ctx: *const Ctx, dest: ir.VReg, w: Width, op: fe.Arith, b: ir.Inst.BinOp) !void {
    const rhs = try regs.use(code, &ctx.scalar, w, b.rhs, s1);
    const target = twoAddressTarget(ctx, dest, b.lhs, .{ .xmm = rhs });
    try regs.loadInto(code, &ctx.scalar, w, target, b.lhs);
    try fe.ucomis(code, w, target, .{ .xmm = rhs });
    const special = try fe.jcc(code, .equal);
    try fe.arith(code, w, op, target, .{ .xmm = rhs });
    const ordered_done = try fe.jmp(code);
    try special.land(code);
    const nan = try fe.jcc(code, .parity);
    // Equal operands differ at most in the sign of zero.
    try fe.logic(code, if (op == .min) .@"or" else .@"and", target, rhs);
    const equal_done = try fe.jmp(code);
    try nan.land(code);
    try fe.load(code, w, target, try literal(code, ctx, if (w == .f32) 0x7FC0_0000 else 0x7FF8_0000_0000_0000));
    try ordered_done.land(code);
    try equal_done.land(code);
    try regs.writeDef(code, &ctx.scalar, w, dest, target);
}

// ── Comparisons ───────────────────────────────────────────────────────

/// The condition after `compareFlags` that holds exactly when the comparison is
/// true, or `null` for `eq`/`ne`, which need both ZF and PF. The inverted
/// condition is then also exact, including for unordered operands.
pub fn compareCond(op: ir.Inst.Op) ?fe.Cond {
    return switch (op) {
        .f_lt, .f_gt => .above,
        .f_le, .f_ge => .above_equal,
        else => null,
    };
}

const Compare = struct {
    w: Width,
    first: ir.VReg,
    second: ir.VReg,
    predicate: enum { eq, ne, gt, ge },

    /// Normalise `lt`/`le` to `gt`/`ge` by swapping: UCOMIS reports unordered
    /// as below, so only the "above" conditions need no parity test.
    fn of(inst: ir.Inst) Compare {
        const w = Width.of(inst.type);
        return switch (inst.op) {
            .f_eq => |b| .{ .w = w, .first = b.lhs, .second = b.rhs, .predicate = .eq },
            .f_ne => |b| .{ .w = w, .first = b.lhs, .second = b.rhs, .predicate = .ne },
            .f_gt => |b| .{ .w = w, .first = b.lhs, .second = b.rhs, .predicate = .gt },
            .f_ge => |b| .{ .w = w, .first = b.lhs, .second = b.rhs, .predicate = .ge },
            .f_lt => |b| .{ .w = w, .first = b.rhs, .second = b.lhs, .predicate = .gt },
            .f_le => |b| .{ .w = w, .first = b.rhs, .second = b.lhs, .predicate = .ge },
            else => unreachable,
        };
    }
};

/// Set the flags for `compareCond`.
pub fn compareFlags(code: *emit.CodeBuffer, inst: ir.Inst, ctx: *const Ctx) !void {
    const c = Compare.of(inst);
    const first = try regs.use(code, &ctx.scalar, c.w, c.first, s0);
    const second = try regs.operand(code, &ctx.scalar, c.w, c.second, s1);
    try fe.ucomis(code, c.w, first, second);
}

fn compare(code: *emit.CodeBuffer, ctx: *const Ctx, dest: ir.VReg, inst: ir.Inst) !void {
    try compareFlags(code, inst, ctx);
    const dr = abi.destScalar(ctx.scalar.alloc, dest);
    if (compareCond(inst.op)) |cc| {
        try code.setcc(@backingInt(cc), dr);
    } else if (inst.op == .f_eq) {
        try code.setcc(@backingInt(fe.Cond.equal), dr);
        try code.setcc(@backingInt(fe.Cond.not_parity), .rcx);
        try code.andRegReg32(dr, .rcx);
    } else {
        try code.setcc(@backingInt(fe.Cond.not_equal), dr);
        try code.setcc(@backingInt(fe.Cond.parity), .rcx);
        try code.orRegReg32(dr, .rcx);
    }
    try code.movzxByte(dr, dr);
    try abi.writeDefScalar(code, ctx.scalar.alloc, dest, dr);
}

// ── Conversions ───────────────────────────────────────────────────────

fn demote(code: *emit.CodeBuffer, ctx: *const Ctx, dest: ir.VReg, v: ir.VReg) !void {
    const src = try regs.operand(code, &ctx.scalar, .f64, v, s1);
    // Converting in place would keep the f64's high half above the f32.
    const dr = regs.dest(&ctx.scalar, dest);
    const target = if (src == .xmm and src.xmm == dr) s0 else dr;
    try fe.zero(code, target);
    try fe.convertWidth(code, .f64, target, src);
    try regs.writeDef(code, &ctx.scalar, .f32, dest, target);
}

fn promote(code: *emit.CodeBuffer, ctx: *const Ctx, dest: ir.VReg, v: ir.VReg) !void {
    const src = try regs.operand(code, &ctx.scalar, .f32, v, s1);
    const dr = regs.dest(&ctx.scalar, dest);
    if (src != .xmm or src.xmm != dr) try fe.zero(code, dr);
    try fe.convertWidth(code, .f32, dr, src);
    try regs.writeDef(code, &ctx.scalar, .f64, dest, dr);
}

const IntSource = enum { s32, u32, s64 };

fn convert(code: *emit.CodeBuffer, ctx: *const Ctx, dest: ir.VReg, w: Width, from: IntSource, v: ir.VReg) !void {
    var src = try abi.useScalar(code, ctx.scalar.alloc, ctx.scalar.const_vals, v, .rax);
    if (from == .u32 and !ctx.scalar.clean_u32_vregs.contains(v)) {
        try code.movRegReg32(.rax, src);
        src = .rax;
    }
    const dr = regs.dest(&ctx.scalar, dest);
    try fe.zero(code, dr);
    try fe.fromInt(code, w, dr, src, from != .s32);
    try regs.writeDef(code, &ctx.scalar, w, dest, dr);
}

fn convertU64(code: *emit.CodeBuffer, ctx: *const Ctx, dest: ir.VReg, w: Width, v: ir.VReg) !void {
    const src = try abi.useScalar(code, ctx.scalar.alloc, ctx.scalar.const_vals, v, .rax);
    const dr = regs.dest(&ctx.scalar, dest);
    try fe.zero(code, dr);
    try code.testRegReg(src, src);
    const large = try fe.jcc(code, .sign);
    try fe.fromInt(code, w, dr, src, true);
    const done = try fe.jmp(code);
    try large.land(code);
    // Halve, keeping the lost bit sticky so that the conversion still rounds
    // correctly, then double.
    try code.movRegReg(.rcx, src);
    if (src != .rax) try code.movRegReg(.rax, src);
    try code.shiftRegImm8(.rax, 5, 1, true);
    try code.andRegImm32(.rcx, 1);
    try code.orRegReg(.rax, .rcx);
    try fe.fromInt(code, w, dr, .rax, true);
    try fe.arith(code, w, .add, dr, .{ .xmm = dr });
    try done.land(code);
    try regs.writeDef(code, &ctx.scalar, w, dest, dr);
}

const OutOfRange = enum { trap, saturate };

const two_pow_63: u64 = 1 << 63;

/// CVTTSx2SI returns the minimum integer for every out-of-range input, so
/// `result - 1` overflows exactly when the input needs a closer look.
fn truncSigned(
    code: *emit.CodeBuffer,
    ctx: *const Ctx,
    dest: ir.VReg,
    w: Width,
    to: ir.IrType,
    mode: OutOfRange,
    v: ir.VReg,
) !void {
    const is64 = to == .i64;
    const src = try regs.use(code, &ctx.scalar, w, v, s0);
    const dr = abi.destScalar(ctx.scalar.alloc, dest);
    try fe.truncToInt(code, w, dr, src, is64);
    if (is64) try code.cmpRegImm32(dr, 1) else try code.cmpReg32Imm32(dr, 1);
    const in_range = try fe.jccWide(code, .no_overflow);
    switch (mode) {
        .trap => {
            try truncRangeCheck(code, ctx, w, to, true, src);
            try in_range.land(code);
        },
        .saturate => {
            try fe.ucomis(code, w, src, .{ .xmm = src });
            const ordered = try fe.jcc(code, .not_parity);
            try code.xorReg32(dr);
            const nan_done = try fe.jmp(code);
            try ordered.land(code);
            try fe.zero(code, s1);
            try fe.ucomis(code, w, src, .{ .xmm = s1 });
            const negative = try fe.jcc(code, .below);
            if (is64)
                try code.movRegImm64(dr, std.math.maxInt(i64))
            else
                try code.movRegImm32(dr, std.math.maxInt(i32));
            try negative.land(code);
            try nan_done.land(code);
            try in_range.land(code);
        },
    }
    try abi.writeDefScalar(code, ctx.scalar.alloc, dest, dr);
}

fn truncUnsigned(
    code: *emit.CodeBuffer,
    ctx: *const Ctx,
    dest: ir.VReg,
    w: Width,
    to: ir.IrType,
    mode: OutOfRange,
    v: ir.VReg,
) !void {
    const is64 = to == .i64;
    const src = try regs.use(code, &ctx.scalar, w, v, s0);
    const dr = abi.destScalar(ctx.scalar.alloc, dest);
    // A signed 64-bit conversion is already the answer when the result fits the
    // unsigned range. Inputs in (-1, 0) truncate to a valid 0.
    try fe.truncToInt(code, w, dr, src, true);
    const in_range = if (is64) blk: {
        try code.testRegReg(dr, dr);
        break :blk try fe.jccWide(code, .not_sign);
    } else blk: {
        try code.movRegReg(.rcx, dr);
        try code.shiftRegImm8(.rcx, 5, 32, true);
        break :blk try fe.jccWide(code, .equal);
    };
    switch (mode) {
        .trap => try truncRangeCheck(code, ctx, w, to, false, src),
        .saturate => {},
    }
    if (mode == .saturate) try code.xorReg32(dr);
    var nonpositive: ?fe.Label = null;
    if (mode == .saturate) {
        // Unordered sets CF and ZF, so NaN also takes this exit with 0.
        try fe.zero(code, s1);
        try fe.ucomis(code, w, src, .{ .xmm = s1 });
        nonpositive = try fe.jcc(code, .below_equal);
    }
    if (is64) {
        // 2^63 <= src here (and src < 2^64 when trapping). The subtraction is
        // exact, and a still-negative result means src >= 2^64.
        try fe.mov(code, s0, src);
        try fe.arith(code, w, .sub, s0, try literal(code, ctx, if (w == .f32) 0x5F00_0000 else 0x43E0_0000_0000_0000));
        try fe.truncToInt(code, w, dr, s0, true);
        try code.movRegImm64(.rcx, two_pow_63);
        if (mode == .saturate) {
            try code.testRegReg(dr, dr);
            const fits = try fe.jcc(code, .not_sign);
            try code.movRegImm64(dr, two_pow_63 - 1);
            try fits.land(code);
        }
        try code.orRegReg(dr, .rcx);
    } else if (mode == .saturate) {
        try code.movRegImm32_32(dr, std.math.maxInt(u32));
    }
    if (nonpositive) |label| try label.land(code);
    try in_range.land(code);
    try abi.writeDefScalar(code, ctx.scalar.alloc, dest, dr);
}

/// Trap unless `src` truncates into the target range. Only reached when the
/// fast conversion could not prove it. Changes no register.
fn truncRangeCheck(
    code: *emit.CodeBuffer,
    ctx: *const Ctx,
    w: Width,
    to: ir.IrType,
    is_signed: bool,
    src: Xmm,
) !void {
    const Bound = struct { bits: u64, ok: fe.Cond };
    const f = w == .f32;
    const min: Bound = if (!is_signed)
        // -1.0, exclusive.
        .{ .bits = if (f) 0xBF80_0000 else 0xBFF0_0000_0000_0000, .ok = .above }
    else if (to == .i32)
        // f64 represents -2^31 - 1, the largest value that truncates out of range.
        (if (f) .{ .bits = 0xCF00_0000, .ok = .above_equal } else .{ .bits = 0xC1E0_0000_0020_0000, .ok = .above })
    else
        .{ .bits = if (f) 0xDF00_0000 else 0xC3E0_0000_0000_0000, .ok = .above_equal };
    // One past the maximum integer, exclusive.
    const max: u64 = if (is_signed)
        (if (to == .i32) (if (f) 0x4F00_0000 else 0x41E0_0000_0000_0000) else (if (f) 0x5F00_0000 else 0x43E0_0000_0000_0000))
    else
        (if (to == .i32) (if (f) 0x4F80_0000 else 0x41F0_0000_0000_0000) else (if (f) 0x5F80_0000 else 0x43F0_0000_0000_0000));

    try fe.ucomis(code, w, src, .{ .xmm = src });
    try trapUnless(code, ctx, .not_parity);
    try fe.ucomis(code, w, src, try literal(code, ctx, min.bits));
    try trapUnless(code, ctx, min.ok);
    try fe.ucomis(code, w, src, try literal(code, ctx, max));
    try trapUnless(code, ctx, .below);
}

fn trapUnless(code: *emit.CodeBuffer, ctx: *const Ctx, ok: fe.Cond) !void {
    const label = try fe.jcc(code, ok);
    try ctx.emit_invalid_conversion_trap(code);
    try label.land(code);
}

// ── Memory, variables and select ──────────────────────────────────────

/// Load straight into an XMM home. Returns false, emitting nothing, when the
/// generic GPR lowering applies.
pub fn tryLoad(code: *emit.CodeBuffer, inst: ir.Inst, ld: anytype, ctx: *const Ctx) !bool {
    const x = ctx.xmmOf(inst.dest orelse return false) orelse return false;
    const w = memWidth(ld.size) orelse return false;
    if (ld.sign_extend) return false;
    const addr = try mem_lane.prepareMemAddr(code, &ctx.scalar, ld.base, ld.offset, ld.size, ld.bounds_known, ld.checked_end, ld.memory_idx);
    try fe.load(code, w, x, .{ .mem = memOperand(addr) });
    return true;
}

pub fn tryStore(code: *emit.CodeBuffer, st: anytype, ctx: *const Ctx) !bool {
    const x = ctx.xmmOf(st.val) orelse return false;
    const w = memWidth(st.size) orelse return false;
    const addr = try mem_lane.prepareMemAddr(code, &ctx.scalar, st.base, st.offset, st.size, st.bounds_known, st.checked_end, st.memory_idx);
    try fe.store(code, w, memOperand(addr), x);
    return true;
}

fn memWidth(size: u8) ?Width {
    return switch (size) {
        4 => .f32,
        8 => .f64,
        else => null,
    };
}

fn memOperand(addr: mem_lane.MemAddr) fe.Mem {
    return switch (addr) {
        .direct => |d| .{ .base = d.base, .disp = d.disp },
        .sib => |s| .{ .base = s.base, .index = s.index, .disp = s.disp },
    };
}

/// Load an XMM-homed `dest` from an 8-byte local, global or result slot.
pub fn tryLoadSlot(code: *emit.CodeBuffer, inst: ir.Inst, base: Reg, disp: i32, ctx: *const Ctx) !bool {
    const x = ctx.xmmOf(inst.dest orelse return false) orelse return false;
    try fe.load(code, if (inst.type == .f32) .f32 else .f64, x, .{ .mem = .{ .base = base, .disp = disp } });
    return true;
}

/// Store an XMM-homed `val` to an 8-byte local or global slot.
pub fn tryStoreSlot(code: *emit.CodeBuffer, val: ir.VReg, base: Reg, disp: i32, ctx: *const Ctx) !bool {
    const x = ctx.xmmOf(val) orelse return false;
    try fe.store(code, .f64, .{ .base = base, .disp = disp }, x);
    return true;
}

// ── Select ────────────────────────────────────────────────────────────

/// How a float comparison folds into the float `select` that consumes it.
pub const SelectFusion = enum {
    /// The comparison leaves a CMPSx mask in `xmm0`, as wide as the select.
    mask_f32,
    mask_f64,
    /// `select(a, b, a < b)` is exactly MINSx a, b, and `a > b` MAXSx: both
    /// return the second operand for NaNs and for zeros of either sign.
    min,
    max,
};

/// Match the float comparison in `preceding` that `sel_inst` can absorb. The
/// caller guarantees that the select is the only user of its condition.
pub fn fuseSelect(preceding: []const ir.Inst, sel_inst: ir.Inst) ?SelectFusion {
    if (sel_inst.op != .select or !regs.isFloat(sel_inst.type)) return null;
    const sel = sel_inst.op.select;
    const nearest = preceding[preceding.len -| 16..];
    var i = nearest.len;
    while (i > 0) {
        i -= 1;
        const inst = nearest[i];
        // A copy may redefine a loop phi that the comparison read.
        if (inst.op == .parallel_copy) return null;
        if (inst.dest != sel.cond) continue;
        if (!regs.isFloatCompare(inst.op)) return null;
        const c = Compare.of(inst);
        if (c.predicate == .gt and inst.type == sel_inst.type) {
            if (sel.if_true == c.first and sel.if_false == c.second) return .max;
            if (sel.if_true == c.second and sel.if_false == c.first) return .min;
        }
        // `xmm0` survives only until the next instruction.
        if (i + 1 != nearest.len) return null;
        return if (sel_inst.type == .f32) .mask_f32 else .mask_f64;
    }
    return null;
}

/// Emit what a fused comparison leaves behind for its `select`.
pub fn compareForSelect(code: *emit.CodeBuffer, inst: ir.Inst, fusion: SelectFusion, ctx: *const Ctx) !void {
    if (fusion == .min or fusion == .max) return;
    const c = Compare.of(inst);
    // first > second is second < first.
    const swap = c.predicate == .gt or c.predicate == .ge;
    const b = try regs.operand(code, &ctx.scalar, c.w, if (swap) c.first else c.second, s1);
    try regs.loadInto(code, &ctx.scalar, c.w, s0, if (swap) c.second else c.first);
    try fe.cmpMask(code, c.w, switch (c.predicate) {
        .eq => .eq,
        .ne => .neq,
        .gt => .lt,
        .ge => .le,
    }, s0, b);
    if (c.w == .f32 and fusion == .mask_f64) try se.pshufd(code, s0, s0, 0x00);
}

/// Lower a select whose comparison was fused. Returns false, with NZ in the
/// flags meaning "true", when it needs the generic cmov lowering.
pub fn selectFused(code: *emit.CodeBuffer, inst: ir.Inst, sel: anytype, fusion: SelectFusion, ctx: *const Ctx) !bool {
    const w = Width.of(inst.type);
    const dest = inst.dest.?;
    switch (fusion) {
        .min => try binary(code, ctx, dest, w, .min, .{ .lhs = sel.if_true, .rhs = sel.if_false }),
        .max => try binary(code, ctx, dest, w, .max, .{ .lhs = sel.if_true, .rhs = sel.if_false }),
        .mask_f32, .mask_f64 => {
            if (!selectsInXmm(inst, sel, ctx)) {
                try fe.toGpr(code, .f32, .rax, s0);
                try code.testRegReg32(.rax, .rax);
                return false;
            }
            try blend(code, ctx, w, dest, sel);
        },
    }
    return true;
}

/// Whether `select` can lower `inst`: it needs a register for the true arm.
pub fn selectsInXmm(inst: ir.Inst, sel: anytype, ctx: *const Ctx) bool {
    return regs.isFloat(inst.type) and (ctx.xmmOf(sel.if_true) != null or ctx.xmmOf(inst.dest.?) != null);
}

/// Branch-free select on the condition `cc` of the current flags.
pub fn select(code: *emit.CodeBuffer, inst: ir.Inst, sel: anytype, cc: u4, ctx: *const Ctx) !void {
    try code.setcc(cc, .rax);
    try code.movzxByte(.rax, .rax);
    try code.negReg(.rax, 8);
    try fe.fromGpr(code, .f64, s0, .rax);
    try blend(code, ctx, Width.of(inst.type), inst.dest.?, sel);
}

/// `dest = xmm0 ? if_true : if_false`, taking the mask from the sign bits.
fn blend(code: *emit.CodeBuffer, ctx: *const Ctx, w: Width, dest: ir.VReg, sel: anytype) !void {
    try regs.loadInto(code, &ctx.scalar, w, s1, sel.if_false);
    // The false arm is saved, so the destination is free to stage the true arm.
    const if_true = ctx.xmmOf(sel.if_true) orelse blk: {
        const dr = ctx.xmmOf(dest).?;
        try regs.loadInto(code, &ctx.scalar, w, dr, sel.if_true);
        break :blk dr;
    };
    if (w == .f32) try se.blendvps(code, s1, if_true) else try se.blendvpd(code, s1, if_true);
    try regs.writeDef(code, &ctx.scalar, w, dest, s1);
}
