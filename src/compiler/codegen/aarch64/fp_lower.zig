//! Lowering of scalar f32/f64 operations on AArch64.
//!
//! A float normally lives in a V register, but every operation accepts any
//! location: the allocator may have put a value into a general-purpose
//! register or a frame slot. Integer lowering treats a V register the same
//! way (`useInto`, `destBegin`), so the location is never a question of
//! correctness.
//!
//! The upper half of an f32 location is undefined, like that of an i32.
//! `v0`..`v2` are scratch within one instruction and never allocated. Of the
//! general-purpose scratch registers only `tmp1` is written, except by the
//! trapping conversions, so a cached memory address survives.

const std = @import("std");
const ir = @import("../../ir/ir.zig");
const emit = @import("emit.zig");
const fe = @import("fp_emit.zig");
const compile = @import("compile.zig");

const CodeBuffer = emit.CodeBuffer;
const RegMap = compile.RegMap;
const FuncCompileCtx = compile.FuncCompileCtx;
const Width = fe.Width;

/// The V register that is `vreg`'s home, if it has one. Binds a result that
/// has no location yet.
pub fn homeOf(reg_map: *RegMap, vreg: ir.VReg) !?u5 {
    const loc = reg_map.get(vreg) orelse try reg_map.assign(vreg);
    return if (loc == .fp) loc.fp else null;
}

/// The frame slot at `offset`, always accessed as 64 bits.
pub fn frameSlot(code: *CodeBuffer, offset: u32, scratch: emit.Reg) !fe.Address {
    if (offset % 8 == 0 and offset / 8 <= 4095) return .{ .scaled = .{ .base = .fp, .disp = @intCast(offset / 8) } };
    try compile.emitMovImm64(code, scratch, offset);
    try code.addRegReg(scratch, scratch, .fp);
    return .{ .scaled = .{ .base = scratch, .disp = 0 } };
}

/// `vreg` in a V register: its home, or brought into `scratch`.
fn use(code: *CodeBuffer, reg_map: *const RegMap, w: Width, vreg: ir.VReg, scratch: u5) !u5 {
    if (reg_map.alloc_result) |ar| if (ar.getRemat(vreg)) |def| {
        const bits: u64 = switch (def) {
            .iconst_32 => |v| @as(u32, @bitCast(v)),
            .iconst_64 => |v| @bitCast(v),
        };
        try fe.constant(code, w, scratch, bits, RegMap.tmp1);
        return scratch;
    };
    switch (reg_map.get(vreg) orelse return error.UnboundVReg) {
        .fp => |v| return v,
        .reg => |r| try fe.fromGpr(code, w, scratch, r),
        .stack => |off| try fe.load(code, .f64, scratch, try frameSlot(code, reg_map.spillOffsetBytes(off), RegMap.tmp1)),
    }
    return scratch;
}

/// Where a result is computed. It may be the register of an operand, so read
/// every operand before writing it.
const Dest = struct {
    v: u5,
    loc: RegMap.Location,

    fn begin(reg_map: *RegMap, vreg: ir.VReg) !Dest {
        const loc = try reg_map.assign(vreg);
        return .{ .v = if (loc == .fp) loc.fp else 0, .loc = loc };
    }

    fn commit(self: Dest, code: *CodeBuffer, reg_map: *const RegMap, w: Width) !void {
        switch (self.loc) {
            .fp => {},
            .reg => |r| try fe.toGpr(code, w, r, self.v),
            .stack => |off| try fe.store(code, .f64, self.v, try frameSlot(code, reg_map.spillOffsetBytes(off), RegMap.tmp1)),
        }
    }
};

/// Condition that holds after `FCMP` iff the comparison is true. All are
/// false for unordered operands except `ne`.
pub fn conditionOf(op: ir.Inst.Op) ?emit.Cond {
    return switch (op) {
        .f_eq => .eq,
        .f_ne => .ne,
        .f_lt => .mi,
        .f_gt => .gt,
        .f_le => .ls,
        .f_ge => .ge,
        else => null,
    };
}

/// Lowers `inst` if it is a scalar float operation that `compile.zig` has no
/// path for.
pub fn lower(code: *CodeBuffer, inst: ir.Inst, reg_map: *RegMap, fctx: *FuncCompileCtx) !bool {
    const float = inst.type == .f32 or inst.type == .f64;
    switch (inst.op) {
        .add, .sub, .mul, .div_s => |b| if (float) try binary(code, inst, b, reg_map) else return false,
        .f_min, .f_max => |b| try binary(code, inst, b, reg_map),
        .f_neg, .f_abs, .f_sqrt, .f_ceil, .f_floor, .f_trunc, .f_nearest => |v| try unary(code, inst, v, reg_map),
        .f_copysign => |b| try copysign(code, inst, b, reg_map),
        .f_eq, .f_ne, .f_lt, .f_gt, .f_le, .f_ge => |b| try compare(code, inst, b, reg_map, fctx),
        .select => |s| if (float) try select(code, inst, s, reg_map, fctx) else return false,
        .convert_i32_s => |v| try fromInt(code, inst, v, reg_map, true, false),
        .convert_i32_u => |v| try fromInt(code, inst, v, reg_map, false, false),
        .convert_i64_s => |v| try fromInt(code, inst, v, reg_map, true, true),
        .convert_i64_u => |v| try fromInt(code, inst, v, reg_map, false, true),
        .demote_f64, .promote_f32 => |v| try resize(code, inst, v, reg_map),
        .trunc_f32_s, .trunc_f32_u, .trunc_f64_s, .trunc_f64_u => |v| try truncTrapping(code, inst, v, reg_map),
        .trunc_sat_f32_s, .trunc_sat_f32_u, .trunc_sat_f64_s, .trunc_sat_f64_u => |v| try truncSat(code, inst, v, reg_map),
        .reinterpret => |v| return reinterpret(code, inst, v, reg_map),
        .fconst_32 => |v| return constant(code, inst, @as(u32, @bitCast(v)), reg_map),
        .fconst_64 => |v| return constant(code, inst, @bitCast(v), reg_map),
        .local_get => |idx| return localGet(code, inst, idx, reg_map, fctx),
        .local_set => |ls| return localSet(code, ls.idx, ls.val, reg_map, fctx),
        else => return false,
    }
    return true;
}

fn binary(code: *CodeBuffer, inst: ir.Inst, bin: ir.Inst.BinOp, reg_map: *RegMap) !void {
    const w: Width = .of(inst.type);
    const lhs = try use(code, reg_map, w, bin.lhs, 0);
    const rhs = if (bin.rhs == bin.lhs) lhs else try use(code, reg_map, w, bin.rhs, 1);
    const d = try Dest.begin(reg_map, inst.dest orelse return);
    const is64 = w == .f64;
    switch (inst.op) {
        .add => try code.faddScalar(is64, d.v, lhs, rhs),
        .sub => try code.fsubScalar(is64, d.v, lhs, rhs),
        .mul => try code.fmulScalar(is64, d.v, lhs, rhs),
        .div_s => try code.fdivScalar(is64, d.v, lhs, rhs),
        // NaN operands propagate and -0 < +0, as wasm requires.
        .f_min => try code.fminScalar(is64, d.v, lhs, rhs),
        .f_max => try code.fmaxScalar(is64, d.v, lhs, rhs),
        else => unreachable,
    }
    try d.commit(code, reg_map, w);
}

fn unary(code: *CodeBuffer, inst: ir.Inst, vreg: ir.VReg, reg_map: *RegMap) !void {
    const w: Width = .of(inst.type);
    const src = try use(code, reg_map, w, vreg, 0);
    const d = try Dest.begin(reg_map, inst.dest orelse return);
    const is64 = w == .f64;
    switch (inst.op) {
        .f_neg => try fe.neg(code, w, d.v, src),
        .f_abs => try fe.abs(code, w, d.v, src),
        .f_sqrt => try code.fsqrtScalar(is64, d.v, src),
        .f_ceil => try code.frintScalar(is64, .ceil, d.v, src),
        .f_floor => try code.frintScalar(is64, .floor, d.v, src),
        .f_trunc => try code.frintScalar(is64, .trunc, d.v, src),
        .f_nearest => try code.frintScalar(is64, .nearest, d.v, src),
        else => unreachable,
    }
    try d.commit(code, reg_map, w);
}

fn copysign(code: *CodeBuffer, inst: ir.Inst, bin: ir.Inst.BinOp, reg_map: *RegMap) !void {
    const w: Width = .of(inst.type);
    const magnitude = try use(code, reg_map, w, bin.lhs, 0);
    const sign = try use(code, reg_map, w, bin.rhs, 1);
    const d = try Dest.begin(reg_map, inst.dest orelse return);
    try fe.constant(code, w, 2, if (w == .f64) 1 << 63 else 1 << 31, RegMap.tmp1);
    const result = if (d.v == sign and sign != magnitude) 0 else d.v;
    try fe.mov(code, result, magnitude);
    try fe.insertMasked(code, result, sign, 2);
    try fe.mov(code, d.v, result);
    try d.commit(code, reg_map, w);
}

fn compare(code: *CodeBuffer, inst: ir.Inst, bin: ir.Inst.BinOp, reg_map: *RegMap, fctx: *const FuncCompileCtx) !void {
    const dest = inst.dest orelse return;
    const w: Width = .of(inst.type);
    const lhs = try use(code, reg_map, w, bin.lhs, 0);
    const rhs = if (bin.rhs == bin.lhs) lhs else try use(code, reg_map, w, bin.rhs, 1);
    try code.fcmpScalar(w == .f64, lhs, rhs);
    if (fctx.fused_cmp_cond) |fused| if (fused.contains(dest)) return code.peepholeBarrier();
    const info = try compile.destBegin(reg_map, dest, RegMap.tmp1);
    try code.cset32(info.reg, conditionOf(inst.op).?);
    try compile.destCommit(code, reg_map, info);
}

/// Loads and moves leave the flags alone, so operands can be fetched between
/// the comparison and `FCSEL`.
fn select(
    code: *CodeBuffer,
    inst: ir.Inst,
    sel: @TypeOf(@as(ir.Inst.Op, undefined).select),
    reg_map: *RegMap,
    fctx: *const FuncCompileCtx,
) !void {
    const w: Width = .of(inst.type);
    const fused = if (fctx.fused_cmp_cond) |m| m.get(sel.cond) else null;
    if (fused == null) try code.cmpImm32(try compile.useInto(code, reg_map, sel.cond, RegMap.tmp1), 0);
    const if_true = try use(code, reg_map, w, sel.if_true, 0);
    const if_false = try use(code, reg_map, w, sel.if_false, 1);
    const d = try Dest.begin(reg_map, inst.dest orelse return);
    try fe.csel(code, w, d.v, if_true, if_false, fused orelse .ne);
    try d.commit(code, reg_map, w);
}

fn fromInt(code: *CodeBuffer, inst: ir.Inst, vreg: ir.VReg, reg_map: *RegMap, signed: bool, from_i64: bool) !void {
    const w: Width = .of(inst.type);
    const src = try compile.useInto(code, reg_map, vreg, RegMap.tmp1);
    const d = try Dest.begin(reg_map, inst.dest orelse return);
    if (signed)
        try code.scvtfFromGp(w == .f64, from_i64, d.v, src)
    else
        try code.ucvtfFromGp(w == .f64, from_i64, d.v, src);
    try d.commit(code, reg_map, w);
}

fn resize(code: *CodeBuffer, inst: ir.Inst, vreg: ir.VReg, reg_map: *RegMap) !void {
    const demote = inst.op == .demote_f64;
    const src = try use(code, reg_map, if (demote) .f64 else .f32, vreg, 0);
    const d = try Dest.begin(reg_map, inst.dest orelse return);
    if (demote) try code.fcvtDemoteDToS(d.v, src) else try code.fcvtPromoteSToD(d.v, src);
    try d.commit(code, reg_map, if (demote) .f32 else .f64);
}

fn truncSource(op: ir.Inst.Op) Width {
    return switch (op) {
        .trunc_f32_s, .trunc_f32_u, .trunc_sat_f32_s, .trunc_sat_f32_u => .f32,
        else => .f64,
    };
}

fn truncSigned(op: ir.Inst.Op) bool {
    return switch (op) {
        .trunc_f32_s, .trunc_f64_s, .trunc_sat_f32_s, .trunc_sat_f64_s => true,
        else => false,
    };
}

/// `FCVTZ[SU]` saturates and turns NaN into 0, exactly like `trunc_sat`.
fn truncSat(code: *CodeBuffer, inst: ir.Inst, vreg: ir.VReg, reg_map: *RegMap) !void {
    const w = truncSource(inst.op);
    const src = try use(code, reg_map, w, vreg, 0);
    try convertToInt(code, inst, w, src, reg_map);
}

fn convertToInt(code: *CodeBuffer, inst: ir.Inst, w: Width, src: u5, reg_map: *RegMap) !void {
    const info = try compile.destBegin(reg_map, inst.dest orelse return, RegMap.tmp1);
    if (truncSigned(inst.op))
        try code.fcvtzsToGp(inst.type == .i64, w == .f64, info.reg, src)
    else
        try code.fcvtzuToGp(inst.type == .i64, w == .f64, info.reg, src);
    try compile.destCommit(code, reg_map, info);
}

/// Traps for NaN and for values whose integer part does not fit.
fn truncTrapping(code: *CodeBuffer, inst: ir.Inst, vreg: ir.VReg, reg_map: *RegMap) !void {
    const w = truncSource(inst.op);
    const signed = truncSigned(inst.op);
    const to_i64 = inst.type == .i64;
    const src = try use(code, reg_map, w, vreg, 0);

    try code.fcmpScalar(w == .f64, src, src);
    try trapUnless(code, .vc);

    // `inclusive`: the bound itself is already out of range.
    const lower_bound: struct { bits: u64, inclusive: bool } = if (!signed)
        .{ .bits = if (w == .f32) 0xBF800000 else 0xBFF0000000000000, .inclusive = true } // -1
    else if (to_i64)
        .{ .bits = if (w == .f32) 0xDF000000 else 0xC3E0000000000000, .inclusive = false } // -2^63
    else if (w == .f32)
        .{ .bits = 0xCF000000, .inclusive = false } // -2^31
    else
        .{ .bits = 0xC1E0000000200000, .inclusive = true }; // -2^31 - 1
    try fe.constant(code, w, 1, lower_bound.bits, RegMap.tmp1);
    try code.fcmpScalar(w == .f64, src, 1);
    try trapUnless(code, if (lower_bound.inclusive) .gt else .pl);

    // 2^63, 2^31, or twice that for unsigned results.
    const power: u64 = if (w == .f32)
        (if (to_i64) 0x5F000000 else 0x4F000000)
    else
        (if (to_i64) 0x43E0000000000000 else 0x41E0000000000000);
    const doubled: u64 = if (w == .f32) 1 << 23 else 1 << 52;
    const upper_bound = power + if (signed) 0 else doubled;
    try fe.constant(code, w, 1, upper_bound, RegMap.tmp1);
    try code.fcmpScalar(w == .f64, src, 1);
    try trapUnless(code, .mi);

    try convertToInt(code, inst, w, src, reg_map);
}

fn trapUnless(code: *CodeBuffer, cond: emit.Cond) !void {
    const skip = code.len();
    try code.bCond(cond, 0);
    try compile.emitTrapHelperCall(code, compile.vmctx_trap_iovf_fn_slot);
    compile.patchBCondHere(code, skip);
}

fn reinterpret(code: *CodeBuffer, inst: ir.Inst, vreg: ir.VReg, reg_map: *RegMap) !bool {
    const dest = inst.dest orelse return true;
    const w: Width = if (inst.type == .i64 or inst.type == .f64) .f64 else .f32;
    if (try homeOf(reg_map, dest)) |v| {
        try fe.mov(code, v, try use(code, reg_map, w, vreg, v));
        return true;
    }
    const loc = reg_map.get(vreg) orelse return false;
    if (loc != .fp) return false;
    const info = try compile.destBegin(reg_map, dest, RegMap.tmp1);
    try fe.toGpr(code, w, info.reg, loc.fp);
    try compile.destCommit(code, reg_map, info);
    return true;
}

fn constant(code: *CodeBuffer, inst: ir.Inst, bits: u64, reg_map: *RegMap) !bool {
    const dest = inst.dest orelse return true;
    if (reg_map.alloc_result) |ar| if (ar.isRemat(dest)) return true;
    const v = try homeOf(reg_map, dest) orelse return false;
    try fe.constant(code, .of(inst.type), v, bits, RegMap.tmp1);
    return true;
}

fn localGet(code: *CodeBuffer, inst: ir.Inst, idx: u32, reg_map: *RegMap, fctx: *const FuncCompileCtx) !bool {
    if (inst.type != .f32 and inst.type != .f64) return false;
    const v = try homeOf(reg_map, inst.dest orelse return true) orelse return false;
    if (idx < fctx.param_direct_reg.len) if (fctx.param_direct_reg[idx]) |param| {
        try fe.fromGpr(code, .of(inst.type), v, param);
        return true;
    };
    try fe.load(code, .f64, v, try frameSlot(code, try compile.localFrameOffset(fctx, idx), RegMap.tmp1));
    return true;
}

fn localSet(code: *CodeBuffer, idx: u32, vreg: ir.VReg, reg_map: *RegMap, fctx: *const FuncCompileCtx) !bool {
    const loc = reg_map.get(vreg) orelse return false;
    if (loc != .fp) return false;
    try fe.store(code, .f64, loc.fp, try frameSlot(code, try compile.localFrameOffset(fctx, idx), RegMap.tmp1));
    return true;
}

fn countWords(code: []const u8, mask: u32, value: u32) usize {
    var n: usize = 0;
    var i: usize = 0;
    while (i + 4 <= code.len) : (i += 4) {
        if (std.mem.readInt(u32, code[i..][0..4], .little) & mask == value) n += 1;
    }
    return n;
}

test "fp_lower: loaded, computed and stored floats never pass through general-purpose registers" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 0, 1);
    defer func.deinit();
    const block = func.getBlock(try func.newBlock());
    const base = func.newVReg();
    const x = func.newVReg();
    const y = func.newVReg();
    const product = func.newVReg();
    const sum = func.newVReg();
    try block.append(.{ .op = .{ .local_get = 0 }, .dest = base, .type = .i32 });
    try block.append(.{ .op = .{ .load = .{ .base = base, .offset = 0, .size = 8 } }, .dest = x, .type = .f64 });
    try block.append(.{ .op = .{ .load = .{ .base = base, .offset = 8, .size = 8 } }, .dest = y, .type = .f64 });
    try block.append(.{ .op = .{ .mul = .{ .lhs = x, .rhs = y } }, .dest = product, .type = .f64 });
    try block.append(.{ .op = .{ .add = .{ .lhs = product, .rhs = x } }, .dest = sum, .type = .f64 });
    try block.append(.{ .op = .{ .store = .{ .base = base, .offset = 16, .size = 8, .val = sum } } });
    try block.append(.{ .op = .{ .ret = null } });

    const code = try compile.compileFunction(&func, allocator);
    defer allocator.free(code);
    try std.testing.expectEqual(1, countWords(code, 0xFFE0_FC00, 0x1E60_0800)); // fmul d, d, d
    try std.testing.expectEqual(1, countWords(code, 0xFFE0_FC00, 0x1E60_2800)); // fadd d, d, d
    try std.testing.expectEqual(0, countWords(code, 0xFFFE_FC00, 0x9E66_0000)); // fmov between x and d
}

test "fp_lower: vector loads and stores take a zero-extended index and a scaled offset" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 0, 1);
    defer func.deinit();
    const block = func.getBlock(try func.newBlock());
    const base = func.newVReg();
    const near = func.newVReg();
    const far = func.newVReg();
    try block.append(.{ .op = .{ .local_get = 0 }, .dest = base, .type = .i32 });
    try block.append(.{ .op = .{ .v128_load = .{ .base = base, .offset = 0, .alignment = 4 } }, .dest = near, .type = .v128 });
    try block.append(.{ .op = .{ .v128_store = .{ .base = base, .offset = 0, .alignment = 4, .val = near } } });
    try block.append(.{ .op = .{ .v128_load = .{ .base = base, .offset = 32, .alignment = 4 } }, .dest = far, .type = .v128 });
    try block.append(.{ .op = .{ .v128_store = .{ .base = base, .offset = 48, .alignment = 4, .val = far } } });
    try block.append(.{ .op = .{ .ret = null } });

    const code = try compile.compileFunctionWithOptions(&func, allocator, .{ .guard_page_bounds_elision = true });
    defer allocator.free(code);
    try std.testing.expectEqual(1, countWords(code, 0xFFE0_FC00, 0x3CE0_4800)); // ldr q, [x, w, uxtw]
    try std.testing.expectEqual(1, countWords(code, 0xFFE0_FC00, 0x3CA0_4800)); // str q, [x, w, uxtw]
    try std.testing.expectEqual(1, countWords(code, 0xFFFF_FC00, 0x3DC0_0800)); // ldr q, [x, #32]
    try std.testing.expectEqual(1, countWords(code, 0xFFFF_FC00, 0x3D80_0C00)); // str q, [x, #48]
}
