//! Checks that the optimizer keeps 32- and 64-bit integers apart.
//!
//! Random programs nest width conversions, narrow loads and stores, float bit
//! casts and i64 conditions around constants that overflow 32 bits, then run in
//! the IR interpreter before and after optimization. Every local is written to
//! memory before returning, so nothing the program computes goes unobserved.

const std = @import("std");
const ir = @import("ir.zig");
const analysis = @import("analysis.zig");
const interp = @import("interp.zig");
const passes = @import("passes.zig");
const verifier = @import("verifier.zig");
const property_options = @import("ir_property_options");

const Op = ir.Inst.Op;

const scratch_len = 12;
const memory_len = scratch_len + 8 * local_types.len;
const param_count = 4;
/// Two locals of each type; the parameters come first. The last one counts
/// loop iterations and is never assigned by other statements.
const local_types = [_]ir.IrType{ .i32, .i32, .i64, .i64, .i32, .i64, .f32, .f32, .f64, .f64, .i32 };
const counter = local_types.len - 1;

const boundary_values = [_]i64{
    0,
    1,
    2,
    7,
    10,
    31,
    32,
    33,
    63,
    64,
    0x7f,
    0x80,
    0xff,
    0xffff,
    0x10000,
    std.math.maxInt(i32),
    std.math.minInt(i32),
    std.math.maxInt(u32),
    1 << 31,
    1 << 32,
    (1 << 32) + 1,
    std.math.maxInt(i64),
    std.math.minInt(i64),
};

/// Values whose sums, products and shifts often have only zeros in the low half.
const overflowing_values = [_]i64{ 1, -1, 2, 31, 0x10000, std.math.minInt(i32) };

fn boundaryValue(random: std.Random) i64 {
    const v = boundary_values[random.uintLessThan(usize, boundary_values.len)];
    return switch (random.uintLessThan(u32, 8)) {
        0...4 => v,
        5 => -%v,
        6 => v -% 1,
        7 => random.int(i64),
        else => unreachable,
    };
}

/// Emits code the way the frontend does: stack values are used once, and
/// everything else goes through a wasm local.
const Builder = struct {
    func: ir.IrFunction,
    random: std.Random,
    cur: ir.BlockId = 0,
    in_loop: bool = false,
    /// Draw every leaf from constants, so that whole trees fold.
    constant: bool = false,

    fn emit(self: *Builder, op: Op) !void {
        try self.func.getBlock(self.cur).append(.{ .op = op });
    }

    fn value(self: *Builder, ty: ir.IrType, op: Op) !ir.VReg {
        const dest = self.func.newVReg();
        try self.func.getBlock(self.cur).append(.{ .op = op, .dest = dest, .type = ty });
        return dest;
    }

    fn localOf(self: *Builder, ty: ir.IrType) u32 {
        while (true) {
            const idx = self.random.uintLessThan(u32, counter);
            if (local_types[idx] == ty) return idx;
        }
    }

    fn leaf(self: *Builder, ty: ir.IrType) !ir.VReg {
        if (ty == .f32 or ty == .f64 or !self.constant and self.random.uintLessThan(u32, 3) != 0)
            return self.value(ty, .{ .local_get = self.localOf(ty) });
        const c = if (self.constant and self.random.uintLessThan(u32, 4) != 0)
            overflowing_values[self.random.uintLessThan(usize, overflowing_values.len)]
        else
            boundaryValue(self.random);
        return self.value(ty, if (ty == .i32) .{ .iconst_32 = @truncate(c) } else .{ .iconst_64 = c });
    }

    fn binary(self: *Builder, operand_ty: ir.IrType, depth: u32, tags: []const std.meta.Tag(Op)) !ir.VReg {
        const lhs = try self.expr(operand_ty, depth);
        const rhs = try self.expr(operand_ty, depth);
        const tag = tags[self.random.uintLessThan(usize, tags.len)];
        switch (tag) {
            inline .add, .sub, .mul, .div_s, .div_u, .rem_s, .rem_u, .@"and", .@"or", .xor, .shl, .shr_s, .shr_u, .rotl, .rotr, .eq, .ne, .lt_s, .lt_u, .gt_s, .gt_u, .le_s, .le_u, .ge_s, .ge_u => |t| {
                return self.value(operand_ty, @unionInit(Op, @tagName(t), .{ .lhs = lhs, .rhs = rhs }));
            },
            else => unreachable,
        }
    }

    fn unary(self: *Builder, ty: ir.IrType, comptime tag: std.meta.Tag(Op), operand: ir.VReg) !ir.VReg {
        return self.value(ty, @unionInit(Op, @tagName(tag), operand));
    }

    const arithmetic = [_]std.meta.Tag(Op){ .add, .sub, .mul, .add, .sub, .mul, .div_s, .div_u, .rem_s, .rem_u, .@"and", .@"or", .xor, .@"and", .@"or", .xor, .shl, .shr_s, .shr_u, .rotl, .rotr };
    const comparisons = [_]std.meta.Tag(Op){ .eq, .ne, .lt_s, .lt_u, .gt_s, .gt_u, .le_s, .le_u, .ge_s, .ge_u };

    fn expr(self: *Builder, ty: ir.IrType, depth: u32) anyerror!ir.VReg {
        if (depth == 0) return self.leaf(ty);
        const d = depth - 1;
        // Conversions are not folded, so they would end a constant tree.
        if (self.constant and (ty == .i32 or ty == .i64)) {
            if (ty == .i32 and self.random.boolean()) return self.condition(d);
            return self.binary(ty, d, &arithmetic);
        }
        switch (ty) {
            .i32 => switch (self.random.uintLessThan(u32, 16)) {
                0...3 => return self.binary(.i32, d, &arithmetic),
                4, 5 => return self.unary(.i32, .wrap_i64, try self.expr(.i64, d)),
                6, 7 => {
                    var v = try self.expr(.i32, d);
                    for (0..self.random.intRangeAtMost(u32, 1, 3)) |_| {
                        const wide = if (self.random.boolean()) try self.unary(.i64, .extend_i32_u, v) else try self.unary(.i64, .extend_i32_s, v);
                        v = try self.unary(.i32, .wrap_i64, wide);
                    }
                    return v;
                },
                8 => return self.unary(.i32, .extend8_s, try self.expr(.i32, d)),
                9 => return self.unary(.i32, .extend16_s, try self.expr(.i32, d)),
                10, 11 => return self.condition(d),
                else => {},
            },
            .i64 => switch (self.random.uintLessThan(u32, 16)) {
                0...3 => return self.binary(.i64, d, &arithmetic),
                4, 5 => return self.unary(.i64, .extend_i32_u, try self.expr(.i32, d)),
                6, 7 => return self.unary(.i64, .extend_i32_s, try self.expr(.i32, d)),
                8 => return self.unary(.i64, .extend8_s, try self.expr(.i64, d)),
                9 => return self.unary(.i64, .extend16_s, try self.expr(.i64, d)),
                10, 11 => return self.unary(.i64, .extend32_s, try self.expr(.i64, d)),
                else => {},
            },
            .f32, .f64 => switch (self.random.uintLessThan(u32, 8)) {
                0...2 => return self.unary(ty, .f_neg, try self.expr(ty, d)),
                3...5 => return self.unary(ty, .f_abs, try self.expr(ty, d)),
                6 => return self.unary(ty, .reinterpret, try self.expr(if (ty == .f32) .i32 else .i64, d)),
                else => {},
            },
            else => unreachable,
        }
        switch (self.random.uintLessThan(u32, 6)) {
            0 => {
                const if_true = try self.expr(ty, d);
                const if_false = try self.expr(ty, d);
                const cond = try self.condition(d);
                // The frontend takes the type from the instruction that
                // produced the operand, which for comparisons is not i32.
                const insts = self.func.getBlock(self.cur).instructions.items;
                const select_ty = for (insts) |inst| {
                    if (inst.dest == if_true) break inst.type;
                } else unreachable;
                return self.value(select_ty, .{ .select = .{ .cond = cond, .if_true = if_true, .if_false = if_false } });
            },
            1...3 => {
                const size = self.accessSize(ty);
                const load: Op = .{ .load = .{
                    .base = try self.value(.i32, .{ .iconst_32 = 0 }),
                    .offset = self.scratchOffset(),
                    .size = size,
                    .sign_extend = size < ty.byteSize() and self.random.boolean(),
                } };
                if (ty != .i64 or size == 8) return self.value(ty, load);
                // The same bytes at both widths.
                const narrow = try self.unary(.i64, .extend_i32_u, try self.value(.i32, load));
                return self.value(.i64, .{ .xor = .{ .lhs = narrow, .rhs = try self.value(.i64, load) } });
            },
            4 => if (ty == .i32 or ty == .i64) switch (self.random.uintLessThan(u32, 3)) {
                0 => return self.unary(ty, .clz, try self.expr(ty, d)),
                1 => return self.unary(ty, .ctz, try self.expr(ty, d)),
                2 => return self.unary(ty, .popcnt, try self.expr(ty, d)),
                else => unreachable,
            },
            5 => switch (ty) {
                .i32 => return self.unary(.i32, .reinterpret, try self.expr(.f32, d)),
                .i64 => return self.unary(.i64, .reinterpret, try self.expr(.f64, d)),
                else => {},
            },
            else => unreachable,
        }
        return self.leaf(ty);
    }

    /// An i32 used for its truth value. As in the frontend, the instruction's
    /// type is that of its operands.
    fn condition(self: *Builder, depth: u32) anyerror!ir.VReg {
        const ty: ir.IrType = if (self.random.boolean()) .i32 else .i64;
        return switch (self.random.uintLessThan(u32, 8)) {
            0...3 => blk: {
                var tested = try self.expr(ty, depth);
                // Often nonzero in the upper half only.
                if (ty == .i64 and !self.constant and self.random.boolean()) {
                    const count = try self.value(.i64, .{ .iconst_64 = 32 });
                    tested = try self.value(.i64, .{ .shl = .{ .lhs = tested, .rhs = count } });
                }
                break :blk self.unary(ty, .eqz, tested);
            },
            4...6 => self.binary(ty, depth, &comparisons),
            7 => self.expr(.i32, depth),
            else => unreachable,
        };
    }

    fn accessSize(self: *Builder, ty: ir.IrType) u8 {
        return switch (ty) {
            .i32 => @as(u8, 1) << self.random.uintLessThan(u3, 3),
            .i64 => @as(u8, 1) << self.random.uintLessThan(u3, 4),
            .f32 => 4,
            .f64 => 8,
            else => unreachable,
        };
    }

    /// Few distinct offsets, so that accesses of different widths overlap.
    fn scratchOffset(self: *Builder) u32 {
        return 4 * self.random.uintAtMost(u32, (scratch_len - 8) / 4);
    }

    fn statement(self: *Builder, depth: u32) anyerror!void {
        self.constant = self.random.uintLessThan(u32, 4) == 0;
        defer self.constant = false;
        const idx = self.random.uintLessThan(u32, counter);
        switch (self.random.uintLessThan(u32, if (depth == 0) 6 else 9)) {
            0...4 => {
                const val = try self.expr(local_types[idx], self.random.intRangeAtMost(u32, 1, 4));
                try self.emit(.{ .local_set = .{ .idx = idx, .val = val } });
            },
            5 => {
                const ty = local_types[idx];
                const base = try self.value(.i32, .{ .iconst_32 = 0 });
                const val = try self.expr(ty, 2);
                try self.emit(.{ .store = .{ .base = base, .offset = self.scratchOffset(), .size = self.accessSize(ty), .val = val } });
            },
            6, 7 => try self.conditional(depth - 1),
            8 => if (!self.in_loop) try self.loop(depth - 1),
            else => unreachable,
        }
    }

    fn statements(self: *Builder, depth: u32) !void {
        for (0..self.random.intRangeAtMost(u32, 1, 2)) |_| try self.statement(depth);
    }

    fn conditional(self: *Builder, depth: u32) !void {
        const cond = try self.condition(2);
        const then_block = try self.func.newBlock();
        const else_block = try self.func.newBlock();
        const join = try self.func.newBlock();
        try self.emit(.{ .br_if = .{ .cond = cond, .then_block = then_block, .else_block = else_block } });
        self.cur = then_block;
        try self.statements(depth);
        try self.emit(.{ .br = join });
        self.cur = else_block;
        if (self.random.boolean()) try self.statements(depth);
        try self.emit(.{ .br = join });
        self.cur = join;
    }

    /// Runs one to three times; may also leave early on a random condition.
    fn loop(self: *Builder, depth: u32) !void {
        self.in_loop = true;
        defer self.in_loop = false;
        try self.emit(.{ .local_set = .{ .idx = counter, .val = try self.value(.i32, .{ .iconst_32 = 0 }) } });
        const body = try self.func.newBlock();
        const exit = try self.func.newBlock();
        try self.emit(.{ .br = body });
        self.cur = body;
        try self.statements(depth);
        if (self.random.boolean()) {
            const next = try self.func.newBlock();
            const cond = try self.condition(2);
            try self.emit(.{ .br_if = .{ .cond = cond, .then_block = exit, .else_block = next } });
            self.cur = next;
        }
        const old = try self.value(.i32, .{ .local_get = counter });
        const one = try self.value(.i32, .{ .iconst_32 = 1 });
        try self.emit(.{ .local_set = .{ .idx = counter, .val = try self.value(.i32, .{ .add = .{ .lhs = old, .rhs = one } }) } });
        const count = try self.value(.i32, .{ .local_get = counter });
        const limit = try self.value(.i32, .{ .iconst_32 = self.random.intRangeAtMost(i32, 1, 3) });
        const cond = try self.value(.i32, .{ .lt_s = .{ .lhs = count, .rhs = limit } });
        try self.emit(.{ .br_if = .{ .cond = cond, .then_block = body, .else_block = exit } });
        self.cur = exit;
    }
};

fn generate(allocator: std.mem.Allocator, random: std.Random) !ir.IrFunction {
    var func = ir.IrFunction.init(allocator, param_count, 0, local_types.len);
    errdefer func.deinit();
    func.local_types = try allocator.dupe(ir.IrType, &local_types);

    var b = Builder{ .func = func, .random = random };
    b.cur = try b.func.newBlock();
    for (0..param_count) |_| _ = b.func.newVReg();
    // Passes may treat a local as undefined until it is first written.
    for (local_types[param_count..], param_count..) |ty, idx| {
        const zero: Op = switch (ty) {
            .i32 => .{ .iconst_32 = 0 },
            .i64 => .{ .iconst_64 = 0 },
            else => .{ .reinterpret = try b.value(if (ty == .f32) .i32 else .i64, .{ .local_get = if (ty == .f32) 0 else 2 }) },
        };
        try b.emit(.{ .local_set = .{ .idx = @intCast(idx), .val = try b.value(ty, zero) } });
    }
    for (0..random.intRangeAtMost(u32, 2, 4)) |_| try b.statement(2);
    for (local_types, 0..) |ty, idx| {
        const base = try b.value(.i32, .{ .iconst_32 = scratch_len });
        const val = try b.value(ty, .{ .local_get = @intCast(idx) });
        try b.emit(.{ .store = .{ .base = base, .offset = @intCast(8 * idx), .size = ty.byteSize(), .val = val } });
    }
    try b.emit(.{ .ret = null });
    func = b.func;
    return func;
}

const Observed = struct { trap: ?interp.Trap, memory: [memory_len]u8 };

fn observe(allocator: std.mem.Allocator, func: *const ir.IrFunction, params: []const interp.Value) !Observed {
    var memory: [memory_len]u8 = undefined;
    // Negative at every width.
    for (&memory, 0..) |*byte, i| byte.* = 0xff - @as(u8, @intCast(i));
    var final_memory: [memory_len]u8 = undefined;
    var outcome = try interp.run(allocator, func, .{
        .params = params,
        .memory = &memory,
        .fuel = 20_000,
        .final_memory = &final_memory,
    });
    defer outcome.deinit(allocator);
    return .{
        .trap = switch (outcome) {
            .returned => null,
            .trapped => |trap| trap,
            .unsupported => |op| {
                std.debug.print("unsupported instruction: {s}\n", .{op});
                return error.UnsupportedInstruction;
            },
            .inconclusive => return error.OutOfFuel,
        },
        .memory = final_memory,
    };
}

const Pipeline = struct { name: []const u8, passes: []const passes.PassFn };

const pipelines = [_]Pipeline{
    .{ .name = "x86_64", .passes = passes.passesForPreset(.x86_64, .full) },
    .{ .name = "aarch64", .passes = passes.passesForPreset(.aarch64, .full) },
    .{ .name = "x86_64-fast", .passes = passes.passesForPreset(.x86_64, .fast) },
    .{ .name = "aarch64-fast", .passes = passes.passesForPreset(.aarch64, .fast) },
};

test "property: optimization keeps integer widths apart" {
    // The testing allocator's per-allocation stack traces would dominate.
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    for (0..@as(usize, property_options.iterations) * 40) |case| {
        defer _ = arena.reset(.retain_capacity);
        const seed = 0x3264_0000 + case;
        var prng = std.Random.DefaultPrng.init(seed);
        const random = prng.random();
        var func = try generate(allocator, random);
        defer func.deinit();

        var vectors: [6][param_count]interp.Value = undefined;
        for (&vectors) |*v| v.* = .{
            interp.Value.i32v(@truncate(boundaryValue(random))),
            interp.Value.i32v(@truncate(boundaryValue(random))),
            interp.Value.i64v(boundaryValue(random)),
            interp.Value.i64v(boundaryValue(random)),
        };

        for (pipelines) |pipeline| {
            var optimized = try func.clone(allocator);
            defer optimized.deinit();
            _ = try passes.runFunctionPassesWithOptions(&optimized, 0, 0, pipeline.passes, allocator, .{ .verify_mode = .after_each_pass });
            try analysis.refreshBlockPredecessors(&optimized, allocator);
            try verifier.verifyFunction(&optimized, 0, .after_each_pass, allocator);
            for (&vectors) |*params| {
                const expected = try observe(allocator, &func, params);
                const actual = try observe(allocator, &optimized, params);
                if (std.meta.eql(expected, actual)) continue;
                std.debug.print("integer width mismatch: pipeline={s} seed=0x{x} params={any}\nexpected {any}\nactual   {any}\n", .{
                    pipeline.name, seed, params.*, expected, actual,
                });
                return error.TestUnexpectedResult;
            }
        }
    }
}
