//! Executes every `fp_lower.zig` lowering natively, for every combination of
//! XMM, GPR and frame-slot homes (including shared registers), and checks the
//! exact result bits, the f32 zero-extension invariant, and that no register
//! other than the destination changes: the constraint table tells the register
//! allocator so. The vector emitters are held to that last claim too.
//! Parallel copies between XMM registers and frame slots are checked like the
//! lowerings.

const std = @import("std");
const builtin = @import("builtin");
const ir = @import("../../ir/ir.zig");
const regalloc = @import("../../ir/regalloc.zig");
const platform = @import("../../../platform/platform.zig");
const emit = @import("emit.zig");
const abi = @import("simd_abi.zig");
const se = @import("simd_emit.zig");
const fe = @import("fp_emit.zig");
const regs = @import("fp_regs.zig");
const lower = @import("fp_lower.zig");
const constraints = @import("gpr_constraints.zig");
const edits = @import("fp_edits.zig");
const simd = @import("simd.zig");

const can_execute = builtin.cpu.arch == .x86_64 and builtin.os.tag != .windows and
    builtin.os.tag != .freestanding;

const xmm_first = 2;
const xmm_count = 14;
/// Every allocatable register except rdi, which holds the `State` pointer.
const tracked_gprs = [_]emit.Reg{ .rdx, .rsi, .r8, .r9, .r10, .r11, .r12, .r13, .r14, .rbx };
const slot_count = 3;
const wide_slot_count = 2;

/// Register and frame-slot contents, loaded before and saved after the
/// instruction under test. `rdi` points here throughout.
const State = extern struct {
    xmm: [xmm_count][2]u64,
    gpr: [tracked_gprs.len]u64,
    slot: [slot_count]u64,
    wide_slot: [wide_slot_count][2]u64,
    /// What r15 points to while a vector op runs.
    memory: [4]u64,
    trapped: u64 = 0,

    /// Distinct junk everywhere.
    const junk: State = blk: {
        var s: State = undefined;
        for (&s.xmm, 0..) |*x, i| x.* = .{ 0xDEAD_0000_BEEF_0000 + i, 0xC0DE_0000_F00D_0000 + i };
        for (&s.gpr, 0..) |*g, i| g.* = 0xAAAA_BBBB_CCCC_0000 + i;
        for (&s.slot, 0..) |*x, i| x.* = 0x1234_5678_9ABC_0000 + i;
        for (&s.wide_slot, 0..) |*x, i| x.* = .{ 0x5555_0000_6666_0000 + i, 0x7777_0000_8888_0000 + i };
        s.memory = @splat(0x0123_4567_89AB_CDEF);
        s.trapped = 0;
        break :blk s;
    };
};

/// What the tests write to and the caller of the generated code wants back.
const callee_saved = [_]emit.Reg{ .rbx, .r12, .r13, .r14, .r15 };
const slots_size = 96;
const frame_size = slots_size + 8 * callee_saved.len + 8;

fn slotOffset(i: usize) i32 {
    return -@as(i32, @intCast((i + 2) * 8));
}

fn wideSlotOffset(i: usize) i32 {
    return -@as(i32, @intCast((i + 4) * 16));
}

const Home = union(enum) {
    xmm: u4,
    gpr: emit.Reg,
    slot: u2,
    /// A constant without a home, read from the literal pool.
    literal: u64,

    fn allocation(self: Home) regalloc.Allocation {
        return switch (self) {
            .xmm => |n| .{ .reg = regs.xmm_base + @as(regalloc.PhysReg, n) },
            .gpr => |r| .{ .reg = @backingInt(r) },
            .slot => |i| .{ .stack = slotOffset(i) },
            .literal => unreachable,
        };
    }

    fn eql(a: Home, b: Home) bool {
        return std.meta.eql(a, b);
    }

    fn ptr(self: Home, state: *State) *u64 {
        return switch (self) {
            .xmm => |n| &state.xmm[n - xmm_first][0],
            .gpr => |r| &state.gpr[std.mem.indexOfScalar(emit.Reg, &tracked_gprs, r).?],
            .slot => |i| &state.slot[i],
            .literal => unreachable,
        };
    }
};

fn emitStateTransfer(code: *emit.CodeBuffer, comptime direction: enum { load, save }) !void {
    for (0..slot_count) |i| {
        const off: i32 = @intCast(@offsetOf(State, "slot") + i * 8);
        if (direction == .load) {
            try code.movRegMem(.rax, .rdi, off);
            try code.movMemReg(.rbp, slotOffset(i), .rax);
        } else {
            try code.movRegMem(.rcx, .rbp, slotOffset(i));
            try code.movMemReg(.rdi, off, .rcx);
        }
    }
    for (0..wide_slot_count) |i| {
        const off: i32 = @intCast(@offsetOf(State, "wide_slot") + i * 16);
        if (direction == .load) {
            try se.movdquLoad(code, .xmm0, .rdi, off);
            try se.movdquStore(code, .rbp, wideSlotOffset(i), .xmm0);
        } else {
            try se.movdquLoad(code, .xmm0, .rbp, wideSlotOffset(i));
            try se.movdquStore(code, .rdi, off, .xmm0);
        }
    }
    for (0..xmm_count) |i| {
        const x: fe.Xmm = @fromBackingInt(@intCast(i + xmm_first));
        const off: i32 = @intCast(@offsetOf(State, "xmm") + i * 16);
        if (direction == .load) try se.movdquLoad(code, x, .rdi, off) else try se.movdquStore(code, .rdi, off, x);
    }
    for (tracked_gprs, 0..) |r, i| {
        const off: i32 = @intCast(@offsetOf(State, "gpr") + i * 8);
        if (direction == .load) try code.movRegMem(r, .rdi, off) else try code.movMemReg(.rdi, off, r);
    }
}

fn savedOffset(i: usize) i32 {
    return -@as(i32, @intCast(slots_size + 8 * (i + 1)));
}

fn emitEntry(code: *emit.CodeBuffer) !void {
    try code.emitPrologue(frame_size);
    for (callee_saved, 0..) |r, i| try code.movMemReg(.rbp, savedOffset(i), r);
}

fn emitReturn(code: *emit.CodeBuffer) !void {
    for (callee_saved, 0..) |r, i| try code.movRegMem(r, .rbp, savedOffset(i));
    try code.emitEpilogue();
}

fn emitTestTrap(code: *emit.CodeBuffer) !void {
    try code.movRegImm32(.rax, 1);
    try code.movMemReg(.rdi, @offsetOf(State, "trapped"), .rax);
    try emitReturn(code);
}

fn unusedBoundsCheck(_: *emit.CodeBuffer, _: u64) anyerror!void {
    return error.TestUnexpectedResult;
}

const Compiled = struct {
    page: [*]u8,
    size: usize,

    const HomeOf = struct { ir.VReg, Home };

    fn init(inst: ir.Inst, homes: []const HomeOf) !Compiled {
        return initSequence(&.{inst}, homes);
    }

    /// Compile one instruction, or a float comparison and the select it fuses into.
    fn initSequence(insts: []const ir.Inst, homes: []const HomeOf) !Compiled {
        const allocator = std.testing.allocator;
        const inst = insts[insts.len - 1];
        for (insts) |i| try expectNoOtherRegister(i);
        var alloc: regalloc.AllocResult = .{
            .assignments = .init(allocator),
            .remat = .init(allocator),
            .spill_count = 0,
        };
        defer alloc.deinit();
        for (homes) |h| switch (h[1]) {
            .literal => |bits| try alloc.remat.put(h[0], .{ .iconst_64 = @bitCast(bits) }),
            else => try alloc.assignments.put(h[0], h[1].allocation()),
        };
        var const_vals = std.AutoHashMap(ir.VReg, i64).init(allocator);
        defer const_vals.deinit();
        var clean = std.AutoHashMap(ir.VReg, void).init(allocator);
        defer clean.deinit();
        var fused_selects = std.AutoHashMap(ir.VReg, lower.SelectFusion).init(allocator);
        defer fused_selects.deinit();
        var literals: fe.LiteralPool = .{};
        defer literals.deinit(allocator);
        const ctx: lower.Ctx = .{
            .scalar = .{
                .alloc = &alloc,
                .const_vals = &const_vals,
                .clean_u32_vregs = &clean,
                .guard_page_bounds_elision = true,
                .emit_bounds_check = &unusedBoundsCheck,
                .literals = &literals,
            },
            .emit_invalid_conversion_trap = &emitTestTrap,
            .has_xmm_homes = true,
            .fused_selects = &fused_selects,
            .win64_used_xmms = @splat(false),
            .win64_xmm_save_off = 0,
        };

        var code = emit.CodeBuffer.init(allocator);
        defer code.deinit();
        try emitEntry(&code);
        try emitStateTransfer(&code, .load);
        if (insts.len == 2) {
            const fusion = lower.fuseSelect(insts[0..1], inst).?;
            try lower.compareForSelect(&code, insts[0], fusion, &ctx);
            try std.testing.expect(try lower.selectFused(&code, inst, inst.op.select, fusion, &ctx));
        } else if (inst.op == .select) {
            // The condition is the integer in r9.
            try code.testRegReg32(.r9, .r9);
            try std.testing.expect(lower.selectsInXmm(inst, inst.op.select, &ctx));
            try lower.select(&code, inst, inst.op.select, 0x5, &ctx);
        } else {
            try lower.lower(&code, inst, &ctx);
        }
        try emitStateTransfer(&code, .save);
        try emitReturn(&code);
        _ = try literals.emit(&code);
        return map(&code);
    }

    fn map(code: *const emit.CodeBuffer) !Compiled {
        const size = std.mem.alignForward(usize, code.len(), std.heap.pageSize());
        const page = platform.mmap(null, size, .{ .read = true, .write = true }, .{}) orelse return error.OutOfMemory;
        errdefer platform.munmap(page, size);
        @memcpy(page[0..code.len()], code.getCode());
        try platform.mprotect(page, size, .{ .read = true, .exec = true });
        return .{ .page = page, .size = size };
    }

    fn deinit(self: Compiled) void {
        platform.munmap(self.page, self.size);
    }

    fn call(self: Compiled, state: *State) void {
        const f: *const fn (*State) callconv(.c) void = @ptrCast(@alignCast(self.page));
        f(state);
    }
};

/// The constraint table must promise what these tests observe.
fn expectNoOtherRegister(inst: ir.Inst) !void {
    const gprs = [_]u8{ 2, 6, 7, 8, 9, 10, 11 };
    const gpr: constraints.Env = .{ .regs = &gprs, .callee_saved = 0, .call_clobbered = 0x7F, .guard_page_bounds_elision = true, .max_inline_copy = 0 };
    const no_constants = std.AutoHashMap(ir.VReg, i64).init(std.testing.allocator);
    for ([_]constraints.Env{ gpr, regs.allocEnv(true), regs.allocEnv(false) }) |env| {
        const t = constraints.traits(&env, &no_constants, inst);
        try std.testing.expectEqual(0, t.scratch | t.clobber);
    }
}

const Operand = struct { vreg: ir.VReg, home: Home, value: u64 };

/// Run `compiled` with junk in every tracked location except the operands.
/// `expected == null` means the instruction must trap.
fn check(compiled: Compiled, operands: []const Operand, dest: Home, expected: ?u64) !void {
    var state = State.junk;
    for (operands) |o| if (o.home != .literal) {
        o.home.ptr(&state).* = o.value;
    };

    var want = state;
    compiled.call(&state);
    const bits = expected orelse {
        try std.testing.expectEqual(@as(u64, 1), state.trapped);
        return;
    };
    try std.testing.expectEqual(@as(u64, 0), state.trapped);
    dest.ptr(&want).* = bits;
    // Bits 127:64 of an XMM destination are undefined.
    if (dest == .xmm) want.xmm[dest.xmm - xmm_first][1] = state.xmm[dest.xmm - xmm_first][1];
    try std.testing.expectEqualDeep(want, state);
}

// ── Reference semantics ───────────────────────────────────────────────

fn Bits(comptime F: type) type {
    return @Int(.unsigned, @bitSizeOf(F));
}

fn fromF(x: anytype) u64 {
    return @as(Bits(@TypeOf(x)), @bitCast(x));
}

fn quieted(x: anytype) @TypeOf(x) {
    const F = @TypeOf(x);
    const quiet_bit = @as(Bits(F), 1) << (std.math.floatMantissaBits(F) - 1);
    return @bitCast(@as(Bits(F), @bitCast(x)) | quiet_bit);
}

fn canonicalNan(comptime F: type) F {
    return quieted(std.math.inf(F));
}

/// SSE propagation: the first NaN operand, quieted; otherwise the default NaN,
/// which is negative.
fn sse(comptime F: type, operands: []const F, result: F) F {
    for (operands) |x| if (std.math.isNan(x)) return quieted(x);
    return if (std.math.isNan(result)) -canonicalNan(F) else result;
}

fn roundEven(x: anytype) @TypeOf(x) {
    const away = @round(x);
    const r = if (@abs(x - @trunc(x)) == 0.5) 2 * @round(x / 2) else away;
    return std.math.copysign(r, x);
}

fn refMinMax(comptime F: type, is_min: bool, a: F, b: F) F {
    if (std.math.isNan(a) or std.math.isNan(b)) return canonicalNan(F);
    if (a == b) {
        const x: Bits(F) = @bitCast(a);
        const y: Bits(F) = @bitCast(b);
        return @bitCast(if (is_min) x | y else x & y);
    }
    return if ((a < b) == is_min) a else b;
}

fn refBinary(comptime F: type, op: std.meta.Tag(ir.Inst.Op), a: F, b: F) u64 {
    return switch (op) {
        .add => fromF(sse(F, &.{ a, b }, a + b)),
        .sub => fromF(sse(F, &.{ a, b }, a - b)),
        .mul => fromF(sse(F, &.{ a, b }, a * b)),
        .div_s => fromF(sse(F, &.{ a, b }, a / b)),
        .f_min => fromF(refMinMax(F, true, a, b)),
        .f_max => fromF(refMinMax(F, false, a, b)),
        .f_copysign => fromF(std.math.copysign(a, b)),
        .f_eq => @intFromBool(a == b),
        .f_ne => @intFromBool(a != b),
        .f_lt => @intFromBool(a < b),
        .f_gt => @intFromBool(a > b),
        .f_le => @intFromBool(a <= b),
        .f_ge => @intFromBool(a >= b),
        else => unreachable,
    };
}

fn refUnary(comptime F: type, op: std.meta.Tag(ir.Inst.Op), a: F) u64 {
    const sign = @as(u64, 1) << (@bitSizeOf(F) - 1);
    const bits = fromF(a);
    return switch (op) {
        .f_neg => bits ^ sign,
        .f_abs => bits & ~sign,
        .f_sqrt => fromF(sse(F, &.{a}, @sqrt(a))),
        .f_ceil => fromF(sse(F, &.{a}, @ceil(a))),
        .f_floor => fromF(sse(F, &.{a}, @floor(a))),
        .f_trunc => fromF(sse(F, &.{a}, @trunc(a))),
        .f_nearest => fromF(sse(F, &.{a}, if (std.math.isNan(a)) a else roundEven(a))),
        .reinterpret => bits,
        .demote_f64 => if (std.math.isNan(a))
            (bits >> 63 << 31) | 0x7FC0_0000 | ((bits >> 29) & 0x3F_FFFF)
        else
            fromF(@as(f32, @floatCast(a))),
        .promote_f32 => if (std.math.isNan(a))
            (bits >> 31 << 63) | 0x7FF8_0000_0000_0000 | ((bits & 0x3F_FFFF) << 29)
        else
            fromF(@as(f64, @floatCast(a))),
        else => unreachable,
    };
}

fn refTrunc(comptime F: type, comptime I: type, saturate: bool, a: F) ?u64 {
    const Unsigned = @Int(.unsigned, @bitSizeOf(I));
    const wrap = struct {
        fn f(i: I) u64 {
            return @as(Unsigned, @bitCast(i));
        }
    }.f;
    if (std.math.isNan(a)) return if (saturate) 0 else null;
    const wide: f128 = @trunc(@as(f128, a));
    if (wide < std.math.minInt(I)) return if (saturate) wrap(std.math.minInt(I)) else null;
    if (wide > std.math.maxInt(I)) return if (saturate) wrap(std.math.maxInt(I)) else null;
    return wrap(@intFromFloat(wide));
}

// ── Inputs and homes ──────────────────────────────────────────────────

fn interesting(comptime F: type) []const F {
    const B = Bits(F);
    const snan: F = @bitCast(@as(B, @bitCast(std.math.inf(F))) | 0x1234);
    const static = struct {
        const values = [_]F{
            0.0,                  -0.0,                  1.0,                  -1.0,
            0.5,                  -0.5,                  1.5,                  2.5,
            -2.5,                 0.999,                 -0.999,               3.0e9,
            -3.0e9,               2147483647.0,          2147483648.0,         -2147483648.0,
            -2147483649.0,        4294967295.0,          4294967296.0,         9.2233720368547e18,
            9223372036854775808,  -9223372036854775808,  -9.3e18,              1.0e19,
            18446744073709551616, 1.0e30,                std.math.floatMin(F), std.math.floatTrueMin(F),
            std.math.floatMax(F), -std.math.floatMax(F), std.math.inf(F),      -std.math.inf(F),
            canonicalNan(F),      -canonicalNan(F),      snan,                 -snan,
        };
    };
    return &static.values;
}

const dest_homes = [_]Home{ .{ .xmm = 2 }, .{ .xmm = 12 }, .{ .gpr = .rsi }, .{ .slot = 0 } };
const lhs_homes = [_]Home{ .{ .xmm = 2 }, .{ .xmm = 9 }, .{ .gpr = .rdx }, .{ .slot = 1 } };
const rhs_homes = [_]Home{ .{ .xmm = 2 }, .{ .xmm = 12 }, .{ .xmm = 9 }, .{ .gpr = .r8 }, .{ .slot = 2 } };

fn irType(comptime F: type) ir.IrType {
    return if (F == f32) .f32 else .f64;
}

const v_dest: ir.VReg = 0;
const v_lhs: ir.VReg = 1;
const v_rhs: ir.VReg = 2;

test "fp_lower: binary operations and comparisons for every home and alias" {
    if (!can_execute) return error.SkipZigTest;
    inline for (.{ f32, f64 }) |F| {
        inline for (.{
            .add,  .sub,  .mul,  .div_s, .f_min, .f_max, .f_copysign,
            .f_eq, .f_ne, .f_lt, .f_gt,  .f_le,  .f_ge,
        }) |tag| {
            const op = @unionInit(ir.Inst.Op, @tagName(tag), .{ .lhs = v_lhs, .rhs = v_rhs });
            for (dest_homes) |dest| for (lhs_homes) |lhs| for (rhs_homes) |rhs| {
                const compiled = try Compiled.init(
                    .{ .op = op, .dest = v_dest, .type = irType(F) },
                    &.{ .{ v_dest, dest }, .{ v_lhs, lhs }, .{ v_rhs, rhs } },
                );
                defer compiled.deinit();
                for (interesting(F)) |a| for (interesting(F)) |b| {
                    // Vregs only share a register when they hold the same value.
                    const y = if (lhs.eql(rhs)) a else b;
                    try check(compiled, &.{
                        .{ .vreg = v_lhs, .home = lhs, .value = fromF(a) },
                        .{ .vreg = v_rhs, .home = rhs, .value = fromF(y) },
                    }, dest, refBinary(F, tag, a, y));
                };
            };
        }
    }
}

test "fp_lower: unary operations and float conversions for every home and alias" {
    if (!can_execute) return error.SkipZigTest;
    inline for (.{ f32, f64 }) |F| {
        inline for (.{
            .f_neg,   .f_abs,     .f_sqrt,      .f_ceil,     .f_floor,
            .f_trunc, .f_nearest, .reinterpret, .demote_f64, .promote_f32,
        }) |tag| {
            if ((tag == .demote_f64 and F == f32) or (tag == .promote_f32 and F == f64)) continue;
            const to: ir.IrType = switch (tag) {
                .demote_f64 => .f32,
                .promote_f32 => .f64,
                else => irType(F),
            };
            const op = @unionInit(ir.Inst.Op, @tagName(tag), v_lhs);
            for (dest_homes) |dest| for (lhs_homes) |src| {
                const compiled = try Compiled.init(
                    .{ .op = op, .dest = v_dest, .type = to },
                    &.{ .{ v_dest, dest }, .{ v_lhs, src } },
                );
                defer compiled.deinit();
                for (interesting(F)) |a| {
                    try check(compiled, &.{.{ .vreg = v_lhs, .home = src, .value = fromF(a) }}, dest, refUnary(F, tag, a));
                }
            };
        }
    }
}

test "fp_lower: trapping and saturating truncation at every range boundary" {
    if (!can_execute) return error.SkipZigTest;
    inline for (.{
        .{ .trunc_f32_s, f32, false, .signed },      .{ .trunc_f64_s, f64, false, .signed },
        .{ .trunc_f32_u, f32, false, .unsigned },    .{ .trunc_f64_u, f64, false, .unsigned },
        .{ .trunc_sat_f32_s, f32, true, .signed },   .{ .trunc_sat_f64_s, f64, true, .signed },
        .{ .trunc_sat_f32_u, f32, true, .unsigned }, .{ .trunc_sat_f64_u, f64, true, .unsigned },
    }) |case| {
        const F = case[1];
        inline for (.{ 32, 64 }) |width| {
            const I = @Int(case[3], width);
            const op = @unionInit(ir.Inst.Op, @tagName(case[0]), v_lhs);
            for ([_]Home{ .{ .gpr = .rsi }, .{ .gpr = .r9 }, .{ .slot = 0 }, .{ .xmm = 12 } }) |dest| for (lhs_homes) |src| {
                const compiled = try Compiled.init(
                    .{ .op = op, .dest = v_dest, .type = if (width == 32) .i32 else .i64 },
                    &.{ .{ v_dest, dest }, .{ v_lhs, src } },
                );
                defer compiled.deinit();
                for (interesting(F)) |a| {
                    // The value and both neighbours, to straddle every bound.
                    for ([_]F{ a, std.math.nextAfter(F, a, std.math.inf(F)), std.math.nextAfter(F, a, -std.math.inf(F)) }) |x| {
                        try check(compiled, &.{.{ .vreg = v_lhs, .home = src, .value = fromF(x) }}, dest, refTrunc(F, I, case[2], x));
                    }
                }
            };
        }
    }
}

test "fp_lower: integer to float conversions" {
    if (!can_execute) return error.SkipZigTest;
    const values = [_]u64{
        0,                     1,                     0x7FFF_FFFF,           0x8000_0000,           0xFFFF_FFFF,
        0xFFFF_FFFF_FFFF_FFFF, 0x7FFF_FFFF_FFFF_FFFF, 0x8000_0000_0000_0000, 0x8000_0000_0000_0401, 0x0020_0000_0000_0001,
        0xFFFF_FFFF_FFFF_FC00, 0x8000_0080_0000_0001, 0xFFFF_FF80_0000_0000, 16777217,
    };
    inline for (.{ f32, f64 }) |F| {
        inline for (.{ .{ .convert_i32_s, i32 }, .{ .convert_i32_u, u32 }, .{ .convert_i64_s, i64 }, .{ .convert_i64_u, u64 } }) |case| {
            const I = case[1];
            const op = @unionInit(ir.Inst.Op, @tagName(case[0]), v_lhs);
            for (dest_homes) |dest| for ([_]Home{ .{ .gpr = .rdx }, .{ .gpr = .r8 }, .{ .slot = 1 } }) |src| {
                const compiled = try Compiled.init(
                    .{ .op = op, .dest = v_dest, .type = irType(F) },
                    &.{ .{ v_dest, dest }, .{ v_lhs, src } },
                );
                defer compiled.deinit();
                for (values) |raw| {
                    const int: I = @bitCast(@as(@Int(.unsigned, @bitSizeOf(I)), @truncate(raw)));
                    // i32 homes are zero-extended.
                    const home_bits: u64 = @as(@Int(.unsigned, @bitSizeOf(I)), @bitCast(int));
                    try check(compiled, &.{.{ .vreg = v_lhs, .home = src, .value = home_bits }}, dest, fromF(@as(F, @floatFromInt(int))));
                }
            };
        }
    }
}

test "fp_lower: a comparison only fuses into a select that still sees its operands or its mask" {
    const less: ir.Inst = .{ .op = .{ .f_lt = .{ .lhs = 1, .rhs = 2 } }, .dest = 3, .type = .f64 };
    const pairs = [_]ir.Inst.ParallelCopy{.{ .dst = 1, .src = 4, .ty = .f64 }};
    const copy: ir.Inst = .{ .op = .{ .parallel_copy = &pairs }, .type = .void };
    const sel: ir.Inst = .{ .op = .{ .select = .{ .cond = 3, .if_true = 1, .if_false = 2 } }, .dest = 5, .type = .f64 };
    try std.testing.expectEqual(lower.SelectFusion.min, lower.fuseSelect(&.{less}, sel).?);
    try std.testing.expectEqual(null, lower.fuseSelect(&.{ less, copy }, sel));

    // An equality leaves a mask in xmm0, which any instruction in between may use.
    const equal: ir.Inst = .{ .op = .{ .f_eq = .{ .lhs = 1, .rhs = 2 } }, .dest = 3, .type = .f64 };
    const add: ir.Inst = .{ .op = .{ .add = .{ .lhs = 1, .rhs = 2 } }, .dest = 6, .type = .f64 };
    try std.testing.expectEqual(lower.SelectFusion.mask_f64, lower.fuseSelect(&.{equal}, sel).?);
    try std.testing.expectEqual(null, lower.fuseSelect(&.{ equal, add }, sel));
    try std.testing.expectEqual(lower.SelectFusion.min, lower.fuseSelect(&.{ less, add }, sel).?);
}

test "fp_lower: comparisons fused into selects, including MINSx/MAXSx" {
    if (!can_execute) return error.SkipZigTest;
    const v_true: ir.VReg = 3;
    const v_false: ir.VReg = 4;
    const v_cond: ir.VReg = 5;
    const true_homes = [_]Home{ .{ .xmm = 2 }, .{ .xmm = 5 }, .{ .slot = 2 } };
    const false_homes = [_]Home{ .{ .xmm = 2 }, .{ .xmm = 6 }, .{ .gpr = .r9 } };
    inline for (.{ f32, f64 }) |F| inline for (.{ f32, f64 }) |S| {
        inline for (.{ .f_eq, .f_ne, .f_lt, .f_gt, .f_le, .f_ge }) |tag| {
            const compare: ir.Inst = .{
                .op = @unionInit(ir.Inst.Op, @tagName(tag), .{ .lhs = v_lhs, .rhs = v_rhs }),
                .dest = v_cond,
                .type = irType(F),
            };
            // Arms unrelated to the comparison.
            for ([_]Home{ .{ .xmm = 2 }, .{ .xmm = 6 } }) |dest| for (true_homes) |if_true| for (false_homes) |if_false| {
                const lhs: Home = .{ .xmm = 9 };
                const rhs: Home = .{ .slot = 1 };
                const compiled = try Compiled.initSequence(&.{ compare, .{
                    .op = .{ .select = .{ .cond = v_cond, .if_true = v_true, .if_false = v_false } },
                    .dest = v_dest,
                    .type = irType(S),
                } }, &.{ .{ v_dest, dest }, .{ v_lhs, lhs }, .{ v_rhs, rhs }, .{ v_true, if_true }, .{ v_false, if_false } });
                defer compiled.deinit();
                const t = fromF(@as(S, -1.25));
                const f = if (if_true.eql(if_false)) t else fromF(@as(S, 7.5));
                for (interesting(F)) |a| for (interesting(F)) |b| {
                    try check(compiled, &.{
                        .{ .vreg = v_lhs, .home = lhs, .value = fromF(a) },
                        .{ .vreg = v_rhs, .home = rhs, .value = fromF(b) },
                        .{ .vreg = v_true, .home = if_true, .value = t },
                        .{ .vreg = v_false, .home = if_false, .value = f },
                    }, dest, if (refBinary(F, tag, a, b) != 0) t else f);
                };
            };
            // Arms that are the compared values, in both orders.
            if (F == S) for (dest_homes) |dest| for (lhs_homes) |lhs| for (rhs_homes) |rhs| for ([_]bool{ false, true }) |swapped| {
                // Otherwise the caller falls back to cmov.
                if (dest != .xmm and (if (swapped) rhs else lhs) != .xmm) continue;
                const compiled = try Compiled.initSequence(&.{ compare, .{
                    .op = .{ .select = .{
                        .cond = v_cond,
                        .if_true = if (swapped) v_rhs else v_lhs,
                        .if_false = if (swapped) v_lhs else v_rhs,
                    } },
                    .dest = v_dest,
                    .type = irType(S),
                } }, &.{ .{ v_dest, dest }, .{ v_lhs, lhs }, .{ v_rhs, rhs } });
                defer compiled.deinit();
                for (interesting(F)) |a| for (interesting(F)) |b| {
                    const y = if (lhs.eql(rhs)) a else b;
                    try check(compiled, &.{
                        .{ .vreg = v_lhs, .home = lhs, .value = fromF(a) },
                        .{ .vreg = v_rhs, .home = rhs, .value = fromF(y) },
                    }, dest, fromF(if ((refBinary(F, tag, a, y) != 0) != swapped) a else y));
                };
            };
        }
    };
}

test "fp_lower: literal operands" {
    if (!can_execute) return error.SkipZigTest;
    inline for (.{ f32, f64 }) |F| {
        for ([_]F{ 0.0, -0.0, 1.5, -3.0, std.math.inf(F), std.math.nan(F) }) |c| {
            const literal: Home = .{ .literal = fromF(c) };
            inline for (.{ .add, .sub, .div_s, .f_min, .f_copysign, .f_eq, .f_lt, .f_ge }) |tag| {
                const op = @unionInit(ir.Inst.Op, @tagName(tag), .{ .lhs = v_lhs, .rhs = v_rhs });
                for (dest_homes) |dest| for (lhs_homes) |other| for ([_]bool{ false, true }) |literal_first| {
                    const lhs = if (literal_first) literal else other;
                    const rhs = if (literal_first) other else literal;
                    const compiled = try Compiled.init(
                        .{ .op = op, .dest = v_dest, .type = irType(F) },
                        &.{ .{ v_dest, dest }, .{ v_lhs, lhs }, .{ v_rhs, rhs } },
                    );
                    defer compiled.deinit();
                    for (interesting(F)) |x| {
                        const a = if (literal_first) c else x;
                        const b = if (literal_first) x else c;
                        try check(compiled, &.{
                            .{ .vreg = v_lhs, .home = lhs, .value = fromF(a) },
                            .{ .vreg = v_rhs, .home = rhs, .value = fromF(b) },
                        }, dest, refBinary(F, tag, a, b));
                    }
                };
            }
            // The rounding immediate follows the RIP displacement.
            const op: ir.Inst.Op = .{ .f_nearest = v_lhs };
            const compiled = try Compiled.init(
                .{ .op = op, .dest = v_dest, .type = irType(F) },
                &.{ .{ v_dest, .{ .xmm = 12 } }, .{ v_lhs, literal } },
            );
            defer compiled.deinit();
            try check(compiled, &.{.{ .vreg = v_lhs, .home = literal, .value = fromF(c) }}, .{ .xmm = 12 }, refUnary(F, .f_nearest, c));
        }
    }
}

test "fp_lower: constants and select" {
    if (!can_execute) return error.SkipZigTest;
    inline for (.{ f32, f64 }) |F| {
        for (dest_homes) |dest| for (interesting(F)) |x| {
            const op: ir.Inst.Op = if (F == f32) .{ .fconst_32 = x } else .{ .fconst_64 = x };
            const compiled = try Compiled.init(.{ .op = op, .dest = v_dest, .type = irType(F) }, &.{.{ v_dest, dest }});
            defer compiled.deinit();
            try check(compiled, &.{}, dest, fromF(x));
        };
        const v_cond: ir.VReg = 3;
        const cond_home: Home = .{ .gpr = .r9 };
        for (dest_homes) |dest| for ([_]Home{ .{ .xmm = 2 }, .{ .xmm = 9 } }) |if_true| for ([_]Home{ .{ .xmm = 12 }, .{ .xmm = 2 } }) |if_false| {
            const compiled = try Compiled.init(
                .{ .op = .{ .select = .{ .cond = v_cond, .if_true = v_lhs, .if_false = v_rhs } }, .dest = v_dest, .type = irType(F) },
                &.{ .{ v_dest, dest }, .{ v_lhs, if_true }, .{ v_rhs, if_false }, .{ v_cond, cond_home } },
            );
            defer compiled.deinit();
            for ([_]u64{ 0, 1, 0x8000_0000 }) |cond| {
                const t = fromF(@as(F, 1.25));
                const f = if (if_true.eql(if_false)) t else fromF(@as(F, -0.0));
                try check(compiled, &.{
                    .{ .vreg = v_lhs, .home = if_true, .value = t },
                    .{ .vreg = v_rhs, .home = if_false, .value = f },
                    .{ .vreg = v_cond, .home = cond_home, .value = cond },
                }, dest, if (cond != 0) t else f);
            }
        };
    }
}

// ── Parallel copies ───────────────────────────────────────────────────

test "parallel copy: random permutations across float, v128 and frame homes" {
    if (!can_execute) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    // Registers hold either width, a slot only its own.
    const homes = comptime blk: {
        var out: [xmm_count + slot_count + wide_slot_count]edits.Location = undefined;
        for (0..xmm_count) |i| out[i] = .{ .xmm = @fromBackingInt(@intCast(i + xmm_first)) };
        for (0..slot_count) |i| out[xmm_count + i] = .{ .stack = slotOffset(i) };
        for (0..wide_slot_count) |i| out[xmm_count + slot_count + i] = .{ .stack = wideSlotOffset(i) };
        break :blk out;
    };
    const Words = struct {
        fn of(state: *State, home: usize) []u64 {
            if (home < xmm_count) return &state.xmm[home];
            if (home < xmm_count + slot_count) return state.slot[home - xmm_count ..][0..1];
            return &state.wide_slot[home - xmm_count - slot_count];
        }
        fn holds(home: usize, wide: bool) bool {
            return home < xmm_count or (home >= xmm_count + slot_count) == wide;
        }
    };
    var prng = std.Random.DefaultPrng.init(0x1157);
    const rng = prng.random();
    for (0..3000) |_| {
        var before = State.junk;
        var after = before;
        var undefined_high: [xmm_count]bool = @splat(false);

        var order: [homes.len]usize = undefined;
        for (&order, 0..) |*o, i| o.* = i;
        rng.shuffle(usize, &order);
        var copies: [homes.len]edits.Copy = undefined;
        const count = 1 + rng.uintLessThan(usize, homes.len);
        for (copies[0..count], order[0..count]) |*copy, dst| {
            const wide = if (dst < xmm_count) rng.boolean() else dst >= xmm_count + slot_count;
            copy.* = .{ .dst = homes[dst], .src = undefined, .wide = wide };
            if (dst < xmm_count and !wide) undefined_high[dst] = true;
            if (!wide and rng.uintLessThan(u32, 6) == 0) {
                const bits: u64 = if (rng.boolean()) 0 else 0x4049_0FDB;
                copy.src = .{ .constant = bits };
                Words.of(&after, dst)[0] = bits;
                continue;
            }
            const src = while (true) {
                const src = rng.uintLessThan(usize, homes.len);
                if (Words.holds(src, wide)) break src;
            };
            copy.src = homes[src];
            const n: usize = if (wide) 2 else 1;
            @memcpy(Words.of(&after, dst)[0..n], Words.of(&before, src)[0..n]);
        }

        var literals: fe.LiteralPool = .{};
        defer literals.deinit(allocator);
        var code = emit.CodeBuffer.init(allocator);
        defer code.deinit();
        try emitEntry(&code);
        try emitStateTransfer(&code, .load);
        // A comparison may be fused across the copy: the flags must survive it.
        try code.emitByte(0xF9); // stc
        try edits.emitParallelCopies(&code, &literals, copies[0..count]);
        try code.setcc(@backingInt(fe.Cond.below), .rax);
        try code.movzxByte(.rax, .rax);
        try code.movMemReg(.rdi, @offsetOf(State, "trapped"), .rax);
        try emitStateTransfer(&code, .save);
        try emitReturn(&code);
        _ = try literals.emit(&code);
        const compiled = try Compiled.map(&code);
        defer compiled.deinit();

        var state = before;
        compiled.call(&state);
        after.trapped = 1;
        for (undefined_high, 0..) |any, i| {
            if (any) after.xmm[i][1] = state.xmm[i][1];
        }
        try std.testing.expectEqualDeep(after, state);
    }
}

// ── Vector ops ────────────────────────────────────────────────────────

/// Builds one variant of a vector op: `choice` selects, digit by digit, a value
/// for each enum in the payload. Returns null once the digits run out.
fn vectorOp(comptime name: []const u8, comptime Payload: type, choice: usize) ?ir.Inst.Op {
    var payload: Payload = undefined;
    var digits = choice;
    if (Payload == ir.VReg) {
        payload = v_lhs;
    } else if (Payload == u128) {
        payload = if (choice == 0) 0 else 0x0102_0304_0506_0708_1112_1314_1516_1718;
        digits /= 2;
    } else {
        const info = @typeInfo(Payload).@"struct";
        comptime var next: ir.VReg = v_lhs;
        inline for (info.field_names, info.field_types) |field, T| {
            @field(payload, field) = if (comptime std.mem.eql(u8, field, "base") or std.mem.eql(u8, field, "count"))
                v_gpr
            else if (comptime std.mem.eql(u8, field, "offset"))
                8
            else if (comptime std.mem.eql(u8, field, "lanes"))
                .{ 0, 17, 2, 19, 4, 21, 6, 23, 8, 25, 10, 27, 12, 29, 14, 31 }
            else switch (@typeInfo(T)) {
                .@"enum" => |e| blk: {
                    const tags = std.enums.values(T);
                    const tag = tags[digits % tags.len];
                    digits /= tags.len;
                    _ = e;
                    break :blk tag;
                },
                .bool => false,
                .int => if (T == ir.VReg and !comptime (std.mem.eql(u8, field, "alignment") or std.mem.eql(u8, field, "memory_idx"))) blk: {
                    const v = next;
                    comptime next += 1;
                    break :blk v;
                } else 0,
                else => comptime unreachable,
            };
        }
    }
    return if (digits == 0) @unionInit(ir.Inst.Op, name, payload) else null;
}

const v_gpr: ir.VReg = 9;

/// Whether the op reads or writes a scalar besides an address or shift count.
fn scalarLane(comptime name: []const u8) enum { none, reads, writes } {
    if (std.mem.endsWith(u8, name, "_splat") and !std.mem.startsWith(u8, name, "v128")) return .reads;
    if (std.mem.endsWith(u8, name, "_replace_lane")) return .reads;
    if (std.mem.endsWith(u8, name, "_extract_lane")) return .writes;
    if (std.mem.endsWith(u8, name, "_true") or std.mem.endsWith(u8, name, "_bitmask")) return .writes;
    return .none;
}

test "vector ops change nothing but their result, wherever it lands, and the reserved temporaries" {
    if (!can_execute) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const Op = @typeInfo(ir.Inst.Op).@"union";
    var checked: usize = 0;
    inline for (Op.field_names, Op.field_types) |name, Payload| {
        @setEvalBranchQuota(1_000_000);
        const is_vector = comptime for ([_][]const u8{ "v128_", "simd_", "i8x16_", "i16x8_", "i32x4_", "i64x2_", "f32x4_", "f64x2_" }) |p| {
            if (std.mem.startsWith(u8, name, p)) break true;
        } else false;
        if (is_vector) {
            errdefer std.debug.print("op {s}\n", .{name});
            const lane = comptime scalarLane(name);
            const stores = comptime std.mem.startsWith(u8, name, "v128_store");
            const float_lane = lane != .none and comptime name[0] == 'f';
            var choice: usize = 0;
            while (vectorOp(name, Payload, choice)) |op| : (choice += 1) {
                // Only bytes have a population count.
                if (Payload == ir.Inst.SimdUnary and !comptime std.mem.startsWith(u8, name, "i8x16")) {
                    if (@field(op, name).op == .popcnt) continue;
                }
                for ([_]bool{ false, true }) |in_memory| for ([_]bool{ false, true }) |float_in_xmm| {
                    if (float_in_xmm and !float_lane) continue;
                    // Vector operands in xmm2.. or the wide slots, scalars in
                    // rdx (operand) and rsi (result), or in xmm6.
                    var scalar: regalloc.AllocResult = .{ .assignments = .init(allocator), .remat = .init(allocator), .spill_count = 0 };
                    defer scalar.deinit();
                    var vector: regalloc.AllocResult = .{ .assignments = .init(allocator), .remat = .init(allocator), .spill_count = 0 };
                    defer vector.deinit();
                    for ([_]ir.VReg{ v_lhs, v_rhs, v_rhs + 1 }, 0..) |v, i| try vector.assignments.put(v, if (in_memory and i < wide_slot_count)
                        .{ .stack = wideSlotOffset(i) }
                    else
                        .{ .reg = @intCast(2 + i) });
                    try scalar.assignments.put(v_gpr, .{ .reg = @backingInt(emit.Reg.rdx) });
                    const scalar_xmm: regalloc.Allocation = .{ .reg = regs.xmm_base + 6 };
                    if (lane == .reads) {
                        const v = if (comptime std.mem.endsWith(u8, name, "_splat")) v_lhs else v_rhs;
                        _ = vector.assignments.remove(v);
                        try scalar.assignments.put(v, if (float_in_xmm) scalar_xmm else .{ .reg = @backingInt(emit.Reg.rdx) });
                    }
                    if (lane == .writes)
                        try scalar.assignments.put(v_dest, if (float_in_xmm) scalar_xmm else .{ .reg = @backingInt(emit.Reg.rsi) })
                    else if (!stores)
                        try vector.assignments.put(v_dest, .{ .reg = 5 });

                    const inst: ir.Inst = .{ .op = op, .dest = if (stores) null else v_dest, .type = .v128 };
                    try expectNoOtherRegister(inst);
                    const compiled = try compileVectorOp(inst, &scalar, &vector);
                    defer compiled.deinit();
                    var state = State.junk;
                    state.gpr[0] = 3; // an address, a shift count or a lane
                    var want = state;
                    compiled.call(&state);
                    want.xmm[5 - xmm_first] = state.xmm[5 - xmm_first];
                    if (lane == .writes) {
                        want.gpr[1] = state.gpr[1];
                        want.xmm[6 - xmm_first] = state.xmm[6 - xmm_first];
                    }
                    for (13..16) |x| want.xmm[x - xmm_first] = state.xmm[x - xmm_first];
                    if (stores) want.memory = state.memory;
                    try std.testing.expectEqualDeep(want, state);
                    checked += 1;

                    // An operand that dies here may hand its register to the result.
                    if (stores) continue;
                    const result = if (lane != .writes) &vector else if (float_in_xmm) &scalar else continue;
                    const home: usize = if (lane == .writes) 6 else 5;
                    for ([_]regalloc.PhysReg{ 2, 3, 4, 6 }) |shared| {
                        const bias: regalloc.PhysReg = if (lane == .writes) regs.xmm_base else 0;
                        try result.assignments.put(v_dest, .{ .reg = bias + shared });
                        const aliased = try compileVectorOp(inst, &scalar, &vector);
                        defer aliased.deinit();
                        var other = State.junk;
                        other.gpr[0] = 3;
                        aliased.call(&other);
                        try std.testing.expectEqual(state.xmm[home - xmm_first], other.xmm[shared - xmm_first]);
                    }
                };
            }
        }
    }
    try std.testing.expect(checked > 300);
}

fn compileVectorOp(inst: ir.Inst, scalar: *const regalloc.AllocResult, vector: *const regalloc.AllocResult) !Compiled {
    const allocator = std.testing.allocator;
    const no_constants = std.AutoHashMap(ir.VReg, i64).init(allocator);
    const no_vregs = std.AutoHashMap(ir.VReg, void).init(allocator);
    var literals: fe.LiteralPool = .{};
    defer literals.deinit(allocator);
    const scalar_ctx: abi.ScalarCtx = .{
        .alloc = scalar,
        .const_vals = &no_constants,
        .clean_u32_vregs = &no_vregs,
        .guard_page_bounds_elision = true,
        .emit_bounds_check = &unusedBoundsCheck,
        .literals = &literals,
    };
    // The rest only matters to calls.
    const ctx: simd.SimdCtx = .{
        .scalar = &scalar_ctx,
        .v128_alloc = vector,
        .vreg_types = undefined,
        .local_layout = undefined,
        .call_result_layout = undefined,
        .func_types = &.{},
        .func_type_indices = &.{},
        .win64_used_xmms = @splat(false),
        .win64_xmm_save_off = 0,
    };
    var code = emit.CodeBuffer.init(allocator);
    defer code.deinit();
    try emitEntry(&code);
    try emitStateTransfer(&code, .load);
    try code.movRegReg(.r15, .rdi);
    try code.addRegImm32(.r15, @offsetOf(State, "memory"));
    try std.testing.expect(try simd.dispatchSimdInst(&code, inst, &ctx));
    try emitStateTransfer(&code, .save);
    try emitReturn(&code);
    _ = try literals.emit(&code);
    return Compiled.map(&code);
}
