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
const range_split = @import("../../ir/range_split.zig");
const regalloc = @import("../../ir/regalloc.zig");
const emit = @import("emit.zig");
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

// ── Classification ────────────────────────────────────────────────────

pub fn isFloat(ty: ir.IrType) bool {
    return ty == .f32 or ty == .f64;
}

/// Float comparisons carry their operand type in `inst.type` but define an i32.
pub fn isFloatCompare(op: ir.Inst.Op) bool {
    return switch (op) {
        .f_eq, .f_ne, .f_lt, .f_gt, .f_le, .f_ge => true,
        else => false,
    };
}

pub fn definesFloat(inst: ir.Inst) bool {
    return inst.dest != null and isFloat(inst.type) and !isFloatCompare(inst.op);
}

/// Vregs whose live range is allocated from the XMM bank. Empty, without
/// allocating, for functions that define no scalar floats.
///
/// A float that is only moved, and that touches an integer register on at least
/// one side (call boundary, return, reinterpret or constant), stays in the GPR
/// class: an XMM home would add a bank crossing and gain nothing.
///
/// XMM-class constants get no home at all. They are recorded as rematerialised:
/// float lowering reads them from the literal pool, and anything else re-emits
/// their bits like an integer constant.
pub const FloatVregs = struct {
    set: std.DynamicBitSetUnmanaged = .{},
    constants: std.DynamicBitSetUnmanaged = .{},

    pub fn collect(func: *const ir.IrFunction, allocator: std.mem.Allocator) !FloatVregs {
        if (!definesAnyFloat(func)) return .{};

        const count = vregCount(func);
        var floats = try std.DynamicBitSetUnmanaged.initEmpty(allocator, count);
        errdefer floats.deinit(allocator);
        var computed = try std.DynamicBitSetUnmanaged.initEmpty(allocator, count);
        defer computed.deinit(allocator);
        var crossing = try std.DynamicBitSetUnmanaged.initEmpty(allocator, count);
        defer crossing.deinit(allocator);

        for (func.blocks.items) |block| {
            for (block.instructions.items) |inst| {
                if (inst.op == .parallel_copy) {
                    for (inst.op.parallel_copy) |p| {
                        if (!isFloat(p.ty)) continue;
                        floats.set(p.dst);
                        computed.set(p.dst);
                        if (p.src < count) computed.set(p.src);
                    }
                    continue;
                }
                if (definesFloat(inst)) {
                    floats.set(inst.dest.?);
                    switch (defAffinity(inst.op)) {
                        .xmm => computed.set(inst.dest.?),
                        .gpr => crossing.set(inst.dest.?),
                        .either => {},
                    }
                }
                const uses: ?*std.DynamicBitSetUnmanaged = switch (useAffinity(inst.op)) {
                    .xmm => &computed,
                    .gpr => &crossing,
                    .either => null,
                };
                if (uses) |set| try range_split.forEachUseInst(inst, set, markUse);
            }
        }
        // floats and (computed or not crossing)
        crossing.toggleAll();
        computed.setUnion(crossing);
        floats.setIntersection(computed);
        while (dropMixedCopies(func, &floats)) {}
        if (floats.count() == 0) {
            floats.deinit(allocator);
            return .{};
        }
        var constants = try std.DynamicBitSetUnmanaged.initEmpty(allocator, count);
        errdefer constants.deinit(allocator);
        for (func.blocks.items) |block| {
            for (block.instructions.items) |inst| {
                if (constantBits(inst.op) == null) continue;
                const vreg = inst.dest orelse continue;
                if (!floats.isSet(vreg)) continue;
                constants.set(vreg);
            }
        }
        // A copy destination is redefined, so it needs a real home.
        for (func.blocks.items) |block| {
            for (block.instructions.items) |inst| {
                if (inst.op != .parallel_copy) continue;
                for (inst.op.parallel_copy) |p| constants.unset(p.dst);
            }
        }
        var it = constants.iterator(.{});
        while (it.next()) |vreg| floats.unset(vreg);
        return .{ .set = floats, .constants = constants };
    }

    pub fn deinit(self: *FloatVregs, allocator: std.mem.Allocator) void {
        self.set.deinit(allocator);
        self.constants.deinit(allocator);
    }

    pub fn any(self: *const FloatVregs) bool {
        return self.set.bit_length != 0;
    }

    pub fn isConstant(self: *const FloatVregs, vreg: ir.VReg) bool {
        return vreg < self.constants.bit_length and self.constants.isSet(vreg);
    }

    /// Records the constants in `scalar_alloc`, for the emitters, and returns
    /// them by vreg.
    pub fn rematerialiseConstants(
        self: *const FloatVregs,
        func: *const ir.IrFunction,
        scalar_alloc: *regalloc.AllocResult,
        allocator: std.mem.Allocator,
    ) !std.AutoHashMap(ir.VReg, i64) {
        var values = std.AutoHashMap(ir.VReg, i64).init(allocator);
        errdefer values.deinit();
        for (func.blocks.items) |block| {
            for (block.instructions.items) |inst| {
                const vreg = inst.dest orelse continue;
                if (!self.isConstant(vreg)) continue;
                const bits = constantBits(inst.op) orelse continue;
                try scalar_alloc.remat.put(vreg, .{ .iconst_64 = @bitCast(bits) });
                try values.put(vreg, @bitCast(bits));
            }
        }
        return values;
    }

    pub fn contains(self: *const FloatVregs, vreg: ir.VReg) bool {
        return vreg < self.set.bit_length and self.set.isSet(vreg);
    }
};

/// The two banks are allocated independently, so a copy must not cross them.
/// Well-typed copies never do; should one, its values stay in GPRs, which every
/// lowering accepts. Returns whether anything changed.
fn dropMixedCopies(func: *const ir.IrFunction, floats: *std.DynamicBitSetUnmanaged) bool {
    var changed = false;
    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            if (inst.op != .parallel_copy) continue;
            for (inst.op.parallel_copy) |p| {
                const src = p.src < floats.bit_length and floats.isSet(p.src);
                if (src == floats.isSet(p.dst)) continue;
                floats.unset(if (src) p.src else p.dst);
                changed = true;
            }
        }
    }
    return changed;
}

fn constantBits(op: ir.Inst.Op) ?u64 {
    return switch (op) {
        .fconst_32 => |v| @as(u32, @bitCast(v)),
        .fconst_64 => |v| @bitCast(v),
        else => null,
    };
}

fn markUse(set: *std.DynamicBitSetUnmanaged, vreg: ir.VReg) anyerror!void {
    if (vreg < set.bit_length) set.set(vreg);
}

fn definesAnyFloat(func: *const ir.IrFunction) bool {
    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            if (definesFloat(inst)) return true;
            if (inst.op == .parallel_copy) {
                for (inst.op.parallel_copy) |p| if (isFloat(p.ty)) return true;
            }
        }
    }
    return false;
}

fn vregCount(func: *const ir.IrFunction) usize {
    var count: usize = func.next_vreg;
    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            if (inst.dest) |d| count = @max(count, @as(usize, d) + 1);
            if (inst.op == .parallel_copy) {
                for (inst.op.parallel_copy) |p| count = @max(count, @as(usize, p.dst) + 1);
            }
        }
    }
    return count;
}

const Affinity = enum { xmm, gpr, either };

fn defAffinity(op: ir.Inst.Op) Affinity {
    return switch (op) {
        .load, .local_get, .global_get => .either,
        .call, .call_indirect, .call_ref, .call_result, .reinterpret, .fconst_32, .fconst_64 => .gpr,
        else => .xmm,
    };
}

fn useAffinity(op: ir.Inst.Op) Affinity {
    return switch (op) {
        .store, .local_set, .global_set => .either,
        .call, .call_indirect, .call_ref, .ret, .ret_multi, .reinterpret, .throw => .gpr,
        else => .xmm,
    };
}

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
        // Neither matters to this bank.
        .guard_page_bounds_elision = false,
        .small_bulk_len = 0,
    };
}

/// By vreg: whether it lives in this bank.
pub fn candidates(func: *const ir.IrFunction, floats: *const FloatVregs, has_v128: bool, allocator: std.mem.Allocator) ![]bool {
    const result = try allocator.alloc(bool, vregCount(func));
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

// ── Tests ─────────────────────────────────────────────────────────────

test "fp_regs: only floats that are computed on, or that stay out of GPRs, get XMM homes" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const block = func.getBlock(b0);
    const base = func.newVReg();
    const copied = func.newVReg();
    const punned = func.newVReg();
    const bits = func.newVReg();
    const added = func.newVReg();
    const sum = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 8 }, .dest = base, .type = .i32 });
    try block.append(.{ .op = .{ .load = .{ .base = base, .offset = 0, .size = 8 } }, .dest = copied, .type = .f64 });
    try block.append(.{ .op = .{ .store = .{ .base = base, .offset = 8, .size = 8, .val = copied } } });
    try block.append(.{ .op = .{ .load = .{ .base = base, .offset = 16, .size = 8 } }, .dest = punned, .type = .f64 });
    try block.append(.{ .op = .{ .reinterpret = punned }, .dest = bits, .type = .i64 });
    try block.append(.{ .op = .{ .load = .{ .base = base, .offset = 24, .size = 8 } }, .dest = added, .type = .f64 });
    try block.append(.{ .op = .{ .add = .{ .lhs = added, .rhs = added } }, .dest = sum, .type = .f64 });
    try block.append(.{ .op = .{ .ret = sum } });

    var floats = try FloatVregs.collect(&func, allocator);
    defer floats.deinit(allocator);
    try std.testing.expect(floats.contains(copied));
    try std.testing.expect(!floats.contains(punned));
    try std.testing.expect(!floats.contains(bits));
    try std.testing.expect(floats.contains(added));
    try std.testing.expect(floats.contains(sum));
}

test "fp_regs: constants need no home unless a copy redefines them; comparisons are integers" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const block = func.getBlock(b0);
    const a = func.newVReg();
    const redefined = func.newVReg();
    const cmp = func.newVReg();
    try block.append(.{ .op = .{ .fconst_64 = 1.5 }, .dest = a, .type = .f64 });
    try block.append(.{ .op = .{ .fconst_64 = 2.5 }, .dest = redefined, .type = .f64 });
    try block.append(.{ .op = .{ .f_lt = .{ .lhs = a, .rhs = redefined } }, .dest = cmp, .type = .f64 });
    const pairs = try allocator.dupe(ir.Inst.ParallelCopy, &.{.{ .dst = redefined, .src = a, .ty = .f64 }});
    try block.append(.{ .op = .{ .parallel_copy = pairs } });
    try block.append(.{ .op = .{ .ret = redefined } });

    var floats = try FloatVregs.collect(&func, allocator);
    defer floats.deinit(allocator);
    try std.testing.expect(floats.any());
    try std.testing.expect(floats.isConstant(a) and !floats.contains(a));
    try std.testing.expect(!floats.isConstant(redefined) and floats.contains(redefined));
    try std.testing.expect(!floats.isConstant(cmp) and !floats.contains(cmp));

    var alloc: regalloc.AllocResult = .{ .assignments = .init(allocator), .remat = .init(allocator), .spill_count = 0 };
    defer alloc.deinit();
    var values = try floats.rematerialiseConstants(&func, &alloc, allocator);
    defer values.deinit();
    const bits: i64 = @bitCast(@as(f64, 1.5));
    try std.testing.expectEqual(bits, alloc.getRemat(a).?.iconst_64);
    try std.testing.expectEqual(bits, values.get(a).?);
    try std.testing.expect(!alloc.isRemat(redefined) and !values.contains(redefined));
}

test "fp_regs: a copy never crosses banks, even if its type is wrong" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 1);
    defer func.deinit();
    const b0 = try func.newBlock();
    const block = func.getBlock(b0);
    const int = func.newVReg();
    const mixed = func.newVReg();
    const next = func.newVReg();
    const clean = func.newVReg();
    try block.append(.{ .op = .{ .local_get = 0 }, .dest = int, .type = .i64 });
    try block.append(.{ .op = .{ .local_get = 0 }, .dest = clean, .type = .f64 });
    const Pair = ir.Inst.ParallelCopy;
    // `next` only shares a copy with `mixed`, not with the integer.
    try block.append(.{ .op = .{ .parallel_copy = try allocator.dupe(Pair, &.{.{ .dst = next, .src = mixed, .ty = .f64 }}) }, .type = .void });
    try block.append(.{ .op = .{ .parallel_copy = try allocator.dupe(Pair, &.{.{ .dst = mixed, .src = int, .ty = .f64 }}) }, .type = .void });
    try block.append(.{ .op = .{ .ret = clean } });

    var floats = try FloatVregs.collect(&func, allocator);
    defer floats.deinit(allocator);
    for ([_]ir.VReg{ int, mixed, next }) |v| try std.testing.expect(!floats.contains(v));
}
