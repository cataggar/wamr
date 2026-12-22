//! Checks that the optimizer keeps everything observable about a trap: which
//! trap is raised, and the memory and globals left behind.
//!
//! Random programs mix out-of-bounds accesses, other traps, effects and loops,
//! then run in the IR interpreter before and after optimization. Optimized code
//! runs under both bounds modes, so a `bounds_known` access that no check
//! covers is reported too.

const std = @import("std");
const ir = @import("ir.zig");
const analysis = @import("analysis.zig");
const interp = @import("interp.zig");
const passes = @import("passes.zig");
const verifier = @import("verifier.zig");
const deadStoreElimination = @import("dead_store_elimination.zig").deadStoreElimination;
const property_options = @import("ir_property_options");

const memory_len = 64;
const param_count = 3;
const local_count = 16;

/// Builds a structured program in the frontend's shape: every value that
/// outlives a statement goes through a wasm local.
const Builder = struct {
    func: ir.IrFunction,
    random: std.Random,
    cur: ir.BlockId = 0,
    next_local: u32 = first_loop_local,

    const p: u32 = 0;
    const q: u32 = 1;
    const n: u32 = 2;
    const acc: u32 = 3;
    const scratch: u32 = 4;
    const first_loop_local: u32 = 5;

    fn emit(self: *Builder, op: ir.Inst.Op) !void {
        try self.func.getBlock(self.cur).append(.{ .op = op });
    }

    fn value(self: *Builder, op: ir.Inst.Op) !ir.VReg {
        const dest = self.func.newVReg();
        try self.func.getBlock(self.cur).append(.{ .op = op, .dest = dest, .type = .i32 });
        return dest;
    }

    fn get(self: *Builder, idx: u32) !ir.VReg {
        return self.value(.{ .local_get = idx });
    }

    fn set(self: *Builder, idx: u32, val: ir.VReg) !void {
        try self.emit(.{ .local_set = .{ .idx = idx, .val = val } });
    }

    fn iconst(self: *Builder, c: i32) !ir.VReg {
        return self.value(.{ .iconst_32 = c });
    }

    fn mix(self: *Builder, val: ir.VReg) !void {
        const old = try self.get(acc);
        try self.set(acc, try self.value(.{ .add = .{ .lhs = old, .rhs = val } }));
    }

    fn address(self: *Builder) !ir.VReg {
        const base = try self.get(if (self.random.boolean()) p else q);
        const kind = self.random.uintLessThan(u32, 6);
        if (kind == 0) return self.value(.{ .add = .{ .lhs = base, .rhs = try self.iconst(4) } });
        if (kind <= 3 and self.next_local > first_loop_local) {
            // Usually the innermost loop's counter, before or after its update.
            const idx = if (self.random.boolean())
                self.next_local - 1 - self.random.uintLessThan(u32, 2)
            else
                self.random.intRangeLessThan(u32, first_loop_local, self.next_local);
            return self.value(.{ .add = .{ .lhs = base, .rhs = try self.get(idx) } });
        }
        return base;
    }

    fn offset(self: *Builder) u32 {
        return 4 * self.random.uintLessThan(u32, 4);
    }

    fn size(self: *Builder) u8 {
        return if (self.random.uintLessThan(u32, 4) == 0) 1 else 4;
    }

    fn statement(self: *Builder, depth: u32) anyerror!void {
        const kinds: u32 = if (depth == 0) 14 else 19;
        switch (self.random.uintLessThan(u32, kinds)) {
            0...4 => try self.mix(try self.value(.{ .load = .{
                .base = try self.address(),
                .offset = self.offset(),
                .size = self.size(),
            } })),
            5...8 => {
                const base = try self.address();
                const val = if (self.random.boolean()) try self.get(acc) else try self.iconst(self.random.int(i8));
                try self.emit(.{ .store = .{ .base = base, .offset = self.offset(), .size = self.size(), .val = val } });
            },
            9 => try self.emit(.{ .global_set = .{ .idx = 0, .val = try self.get(acc) } }),
            10 => {
                const lhs = try self.get(acc);
                const rhs = try self.get(n);
                try self.mix(try self.value(if (self.random.boolean())
                    .{ .div_u = .{ .lhs = lhs, .rhs = rhs } }
                else
                    .{ .rem_s = .{ .lhs = lhs, .rhs = rhs } }));
            },
            11 => try self.emit(.{ .call = .{ .func_idx = 1 } }),
            12 => try self.set(scratch, try self.get(acc)),
            13 => try self.mix(try self.get(scratch)),
            14, 15 => try self.conditional(depth - 1),
            16, 17 => try self.countedLoop(depth - 1),
            18 => try self.whileLoop(depth - 1),
            else => unreachable,
        }
    }

    fn statements(self: *Builder, depth: u32) !void {
        // Short bodies keep some loops small enough to unroll.
        const max: u32 = if (self.random.boolean()) 2 else 5;
        for (0..self.random.intRangeAtMost(u32, 1, max)) |_| try self.statement(depth);
    }

    fn conditional(self: *Builder, depth: u32) !void {
        const bit = try self.iconst(self.random.intRangeAtMost(i32, 1, 2));
        const cond = try self.value(.{ .@"and" = .{ .lhs = try self.get(n), .rhs = bit } });
        const then_block = try self.func.newBlock();
        const else_block = try self.func.newBlock();
        const join = try self.func.newBlock();
        try self.emit(.{ .br_if = .{ .cond = cond, .then_block = then_block, .else_block = else_block } });
        self.cur = then_block;
        try self.statements(depth);
        if (self.random.uintLessThan(u32, 8) == 0) {
            try self.emit(.@"unreachable");
        } else try self.emit(.{ .br = join });
        self.cur = else_block;
        if (self.random.boolean()) try self.statements(depth);
        try self.emit(.{ .br = join });
        self.cur = join;
    }

    fn loopLocal(self: *Builder) !u32 {
        const idx = self.next_local;
        if (idx + 1 >= local_count) return error.TooManyLoops;
        self.next_local += 2;
        return idx;
    }

    /// A bottom-tested loop on a constant limit. The exit test observes the
    /// counter from before or after the update, and may repeat on true or false.
    fn countedLoop(self: *Builder, depth: u32) !void {
        const i = self.loopLocal() catch return;
        const old = i + 1;
        try self.set(i, try self.iconst(if (self.random.boolean()) 0 else self.random.intRangeAtMost(i32, -1, 1)));
        try self.set(old, try self.get(i));
        const body = try self.func.newBlock();
        const exit = try self.func.newBlock();
        try self.emit(.{ .br = body });
        self.cur = body;
        const early_update = self.random.uintLessThan(u32, 3) == 0;
        if (early_update) try self.advance(i, old);
        try self.statements(depth);
        if (!early_update) try self.advance(i, old);
        if (self.random.uintLessThan(u32, 4) == 0) try self.statement(0);
        const tested = try self.get(if (self.random.boolean()) i else old);
        const repeat_on_true = self.random.uintLessThan(u32, 4) != 0;
        // Repeating on false runs the body once, or forever if it starts at the
        // limit; keep the latter rare because it burns all the fuel.
        const limit = try self.iconst(if (repeat_on_true or self.random.uintLessThan(u32, 8) == 0)
            self.random.intRangeAtMost(i32, 0, 4)
        else
            5);
        const cond = try self.value(.{ .lt_s = .{ .lhs = tested, .rhs = limit } });
        try self.emit(.{ .br_if = .{
            .cond = cond,
            .then_block = if (repeat_on_true) body else exit,
            .else_block = if (repeat_on_true) exit else body,
        } });
        self.cur = exit;
        try self.mix(try self.get(i));
        try self.mix(try self.get(old));
    }

    fn advance(self: *Builder, i: u32, old: u32) !void {
        const before = try self.get(i);
        if (self.random.uintLessThan(u32, 3) != 0) try self.set(old, before);
        const step = try self.iconst(self.random.intRangeAtMost(i32, 1, 2));
        try self.set(i, try self.value(.{ .add = .{ .lhs = before, .rhs = step } }));
        if (self.random.uintLessThan(u32, 4) == 0) {
            const again = try self.get(i);
            try self.set(i, try self.value(.{ .add = .{ .lhs = again, .rhs = step } }));
        }
    }

    /// A top-tested loop that runs `n` times, possibly zero.
    fn whileLoop(self: *Builder, depth: u32) !void {
        const i = self.loopLocal() catch return;
        try self.set(i, try self.iconst(0));
        const header = try self.func.newBlock();
        const body = try self.func.newBlock();
        const exit = try self.func.newBlock();
        try self.emit(.{ .br = header });
        self.cur = header;
        if (self.random.uintLessThan(u32, 4) == 0) try self.statement(0);
        const cond = try self.value(.{ .lt_u = .{ .lhs = try self.get(i), .rhs = try self.get(n) } });
        try self.emit(.{ .br_if = .{ .cond = cond, .then_block = body, .else_block = exit } });
        self.cur = body;
        try self.statements(depth);
        const next = try self.value(.{ .add = .{ .lhs = try self.get(i), .rhs = try self.iconst(1) } });
        try self.set(i, next);
        try self.emit(.{ .br = header });
        self.cur = exit;
    }
};

fn generate(allocator: std.mem.Allocator, random: std.Random) !ir.IrFunction {
    var func = ir.IrFunction.init(allocator, param_count, 1, local_count);
    errdefer func.deinit();
    const local_types = try allocator.alloc(ir.IrType, local_count);
    @memset(local_types, .i32);
    func.local_types = local_types;

    var b = Builder{ .func = func, .random = random };
    b.cur = try b.func.newBlock();
    for (0..param_count) |_| _ = b.func.newVReg();
    // Passes may treat a local as undefined until it is first written.
    const zero = try b.iconst(0);
    for (param_count..local_count) |idx| try b.set(@intCast(idx), zero);
    for (0..random.intRangeAtMost(u32, 2, 5)) |_| try b.statement(2);
    try b.emit(.{ .ret = try b.get(Builder.acc) });
    func = b.func;
    return func;
}

const Observed = struct {
    outcome: std.meta.Tag(interp.Outcome),
    trap: ?interp.Trap = null,
    result: u64 = 0,
    memory: [memory_len]u8,
    global: u64,
};

fn observe(allocator: std.mem.Allocator, func: *const ir.IrFunction, params: []const interp.Value, bounds: interp.Bounds) !Observed {
    var memory: [memory_len]u8 = undefined;
    for (&memory, 0..) |*byte, i| byte.* = @truncate(i *% 37 +% 11);
    var final_memory: [memory_len]u8 = undefined;
    var final_globals: [1]interp.Value = undefined;
    var outcome = try interp.run(allocator, func, .{
        .params = params,
        .globals = &.{interp.Value.u32v(0)},
        .memory = &memory,
        .fuel = 60_000,
        .bounds = bounds,
        .final_memory = &final_memory,
        .final_globals = &final_globals,
    });
    defer outcome.deinit(allocator);
    return .{
        .outcome = outcome,
        .trap = if (outcome == .trapped) outcome.trapped else null,
        .result = if (outcome == .returned) outcome.returned.results[0].bits else 0,
        .memory = final_memory,
        .global = final_globals[0].bits,
    };
}

const Pipeline = struct { name: []const u8, passes: []const passes.PassFn };

/// The production pipelines, plus the loop and memory passes on their own: the
/// full pipelines promote locals to SSA first, which hides some input shapes.
const pipelines = [_]Pipeline{
    .{ .name = "x86_64", .passes = passes.defaultPassesForTarget(.x86_64) },
    .{ .name = "aarch64", .passes = passes.defaultPassesForTarget(.aarch64) },
};

const pass_sequences = [_]Pipeline{
    .{ .name = "unroll", .passes = &.{&passes.unrollSmallFixedLoops} },
    .{ .name = "forward+unroll", .passes = &.{ &passes.forwardLocalGet, &passes.unrollSmallFixedLoops } },
    .{ .name = "licm+induction", .passes = &.{ &passes.hoistLoopInvariantCode, &passes.inductionVariableSimplification } },
    .{ .name = "forward+licm+induction", .passes = &.{
        &passes.forwardLocalGet,
        &passes.hoistLoopInvariantCode,
        &passes.inductionVariableSimplification,
    } },
    .{ .name = "licm+dse", .passes = &.{ &passes.forwardLocalGet, &passes.hoistLoopInvariantCode, &deadStoreElimination } },
    .{ .name = "bounds", .passes = &.{
        &passes.hoistLoopInvariantCode,
        &passes.globalValueNumbering,
        &passes.hoistLoopBoundsChecks,
        &passes.elideRedundantBoundsChecks,
        &passes.foldLoadStoreOffset,
    } },
};

fn expectPreserved(
    allocator: std.mem.Allocator,
    name: []const u8,
    seed: u64,
    original: *const ir.IrFunction,
    optimized: *ir.IrFunction,
    vectors: []const [param_count]interp.Value,
) !void {
    try analysis.refreshBlockPredecessors(optimized, allocator);
    try verifier.verifyFunction(optimized, 0, .after_each_pass, allocator);
    for (vectors) |*params| {
        const expected = try observe(allocator, original, params, .guard_page);
        for ([_]interp.Bounds{ .guard_page, .explicit }) |bounds| {
            const actual = try observe(allocator, optimized, params, bounds);
            if (std.meta.eql(expected, actual)) continue;
            // Terminating programs never exhaust the fuel, so this one loops
            // forever and must keep doing so; how far it got does not matter.
            if (expected.outcome == .inconclusive and actual.outcome == .inconclusive) continue;
            std.debug.print("trap order mismatch: pipeline={s} seed=0x{x} bounds={s} params={any}\nexpected {any}\nactual   {any}\n", .{
                name, seed, @tagName(bounds), params.*, expected, actual,
            });
            return error.TestUnexpectedResult;
        }
    }
}

test "property: optimization preserves traps and the state they leave behind" {
    // The testing allocator's per-allocation stack traces would dominate.
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    for (0..@as(usize, property_options.iterations) * 40) |case| {
        defer _ = arena.reset(.retain_capacity);
        const seed = 0x7a90_0000 + case;
        var prng = std.Random.DefaultPrng.init(seed);
        const random = prng.random();
        var func = try generate(allocator, random);
        defer func.deinit();

        // Bases near the end of memory make some accesses in-bounds and others
        // not; `n` reaches zero to cover skipped loops and division traps.
        var vectors: [8][param_count]interp.Value = undefined;
        for (&vectors, 0..) |*v, i| v.* = .{
            interp.Value.u32v(random.intRangeAtMost(u32, 0, memory_len + 4)),
            interp.Value.u32v(memory_len - random.intRangeAtMost(u32, 0, 20)),
            interp.Value.u32v(@intCast(i % 4)),
        };

        for (pipelines) |pipeline| {
            var optimized = try func.clone(allocator);
            defer optimized.deinit();
            _ = try passes.runFunctionPassesWithOptions(&optimized, 0, 0, pipeline.passes, allocator, .{ .verify_mode = .after_each_pass });
            try expectPreserved(allocator, pipeline.name, seed, &func, &optimized, &vectors);
        }
        for (pass_sequences) |sequence| {
            var optimized = try func.clone(allocator);
            defer optimized.deinit();
            for (0..3) |_| {
                for (sequence.passes) |pass| _ = try pass(&optimized, allocator);
            }
            try expectPreserved(allocator, sequence.name, seed, &func, &optimized, &vectors);
        }
    }
}

// ── Cases the random programs rarely reach ─────────────────────────────────

/// A function whose entry block starts by reading its parameters into `p` and `q`.
const Fixture = struct {
    func: ir.IrFunction,

    const p: ir.VReg = 0;
    const q: ir.VReg = 1;

    fn init(allocator: std.mem.Allocator, blocks: usize) !Fixture {
        var self = Fixture{ .func = ir.IrFunction.init(allocator, 2, 0, 2) };
        errdefer self.func.deinit();
        for (0..blocks) |_| _ = try self.func.newBlock();
        for (0..2) |idx| {
            try self.func.getBlock(0).append(.{ .op = .{ .local_get = @intCast(idx) }, .dest = self.func.newVReg(), .type = .i32 });
        }
        return self;
    }

    fn add(self: *Fixture, bid: ir.BlockId, op: ir.Inst.Op) !void {
        try self.func.getBlock(bid).append(.{ .op = op });
    }

    fn def(self: *Fixture, bid: ir.BlockId, op: ir.Inst.Op) !ir.VReg {
        const dest = self.func.newVReg();
        try self.func.getBlock(bid).append(.{ .op = op, .dest = dest, .type = .i32 });
        return dest;
    }

    fn load(self: *Fixture, bid: ir.BlockId, offset: u32) !void {
        _ = try self.def(bid, .{ .load = .{ .base = p, .offset = offset, .size = 4 } });
    }

    fn insts(self: *Fixture, bid: ir.BlockId) []ir.Inst {
        return self.func.getBlock(bid).instructions.items;
    }
};

test "elideRedundantBoundsChecks: restores a check whose justification is gone" {
    const allocator = std.testing.allocator;
    var f = try Fixture.init(allocator, 1);
    defer f.func.deinit();
    try f.load(0, 0);
    try f.add(0, .{ .call = .{ .func_idx = 0 } });
    try f.load(0, 4);
    try f.add(0, .{ .ret = null });
    // As if an earlier, wider check had been deleted.
    for (f.insts(0)[2..5]) |*inst| if (inst.op == .load) {
        inst.op.load.bounds_known = true;
    };

    try std.testing.expect(try passes.elideRedundantBoundsChecks(&f.func, allocator));
    try std.testing.expect(!f.insts(0)[2].op.load.bounds_known);
    try std.testing.expect(!f.insts(0)[4].op.load.bounds_known);
    try std.testing.expectEqual(@as(u64, 0), f.insts(0)[2].op.load.checked_end);
    try std.testing.expect(!try passes.elideRedundantBoundsChecks(&f.func, allocator));
}

test "hoistLoopBoundsChecks: guard inherits an access's widened check" {
    const allocator = std.testing.allocator;
    var f = try Fixture.init(allocator, 3);
    defer f.func.deinit();
    try f.add(0, .{ .br = 1 });
    try f.load(1, 0);
    try f.load(1, 12);
    try f.add(1, .{ .br_if = .{ .cond = Fixture.q, .then_block = 1, .else_block = 2 } });
    try f.add(2, .{ .ret = null });

    // The first load now carries the check for both.
    try std.testing.expect(try passes.elideRedundantBoundsChecks(&f.func, allocator));
    try std.testing.expect(try passes.hoistLoopBoundsChecks(&f.func, allocator));
    const guard = f.insts(0)[2].op.load;
    try std.testing.expectEqual(@as(u64, 16), guard.checked_end);
    try std.testing.expect(!guard.bounds_known);
    try std.testing.expect(!try passes.elideRedundantBoundsChecks(&f.func, allocator));
}

test "hoistLoopBoundsChecks: access behind an inner loop is not hoisted" {
    // The inner loop may never finish, so the access behind it may never trap.
    const allocator = std.testing.allocator;
    var f = try Fixture.init(allocator, 5);
    defer f.func.deinit();
    try f.add(0, .{ .br = 1 });
    try f.add(1, .{ .br = 2 });
    try f.add(2, .{ .br_if = .{ .cond = Fixture.q, .then_block = 2, .else_block = 3 } });
    try f.load(3, 0);
    try f.add(3, .{ .br_if = .{ .cond = Fixture.q, .then_block = 1, .else_block = 4 } });
    try f.add(4, .{ .ret = null });
    try std.testing.expect(!try passes.hoistLoopBoundsChecks(&f.func, allocator));
    try std.testing.expect(!try passes.hoistLoopInvariantCode(&f.func, allocator));
}

test "hoistLoopInvariantCode: a plain load stays behind an atomic load" {
    // The loop polls a flag, then reads data that another thread published.
    const allocator = std.testing.allocator;
    var f = try Fixture.init(allocator, 3);
    defer f.func.deinit();
    try f.add(0, .{ .br = 1 });
    const flag = try f.def(1, .{ .atomic_load = .{ .base = Fixture.q, .offset = 0, .size = 4 } });
    try f.load(1, 0);
    try f.add(1, .{ .br_if = .{ .cond = flag, .then_block = 2, .else_block = 1 } });
    try f.add(2, .{ .ret = null });
    try std.testing.expect(!try passes.hoistLoopInvariantCode(&f.func, allocator));
}

test "hoistLoopInvariantCode: nothing leaves an unreachable loop block" {
    // Tail duplication leaves blocks like the last one behind. Its operand is
    // defined after the loop, so hoisting its `add` would use an unset vreg.
    const allocator = std.testing.allocator;
    var f = try Fixture.init(allocator, 5);
    defer f.func.deinit();
    try f.add(0, .{ .br = 1 });
    try f.add(1, .{ .br = 2 });
    try f.add(2, .{ .br_if = .{ .cond = Fixture.q, .then_block = 1, .else_block = 3 } });
    const after = try f.def(3, .{ .iconst_32 = 1 });
    try f.add(3, .{ .ret = null });
    _ = try f.def(4, .{ .add = .{ .lhs = after, .rhs = after } });
    try f.add(4, .{ .br = 2 });
    try std.testing.expect(!try passes.hoistLoopInvariantCode(&f.func, allocator));
}

test "hoistLoopInvariantCode: an inner loop's new preheader is part of the outer loop" {
    // The constant moves from the inner loop (block 4) to a preheader created
    // inside the outer loop. It is still not available before the outer loop,
    // so the `add` in block 5 has to stay.
    const allocator = std.testing.allocator;
    var f = try Fixture.init(allocator, 7);
    defer f.func.deinit();
    try f.add(0, .{ .br = 1 });
    try f.add(1, .{ .br_if = .{ .cond = Fixture.q, .then_block = 2, .else_block = 3 } });
    try f.add(2, .{ .br = 4 });
    try f.add(3, .{ .br = 4 });
    const eight = try f.def(4, .{ .iconst_32 = 8 });
    try f.add(4, .{ .br_if = .{ .cond = Fixture.q, .then_block = 4, .else_block = 5 } });
    const address = try f.def(5, .{ .add = .{ .lhs = Fixture.p, .rhs = eight } });
    try f.add(5, .{ .store = .{ .base = address, .offset = 0, .size = 4, .val = Fixture.q } });
    try f.add(5, .{ .br_if = .{ .cond = Fixture.q, .then_block = 1, .else_block = 6 } });
    try f.add(6, .{ .ret = null });

    try std.testing.expect(try passes.hoistLoopInvariantCode(&f.func, allocator));
    try analysis.refreshBlockPredecessors(&f.func, allocator);
    try verifier.verifyFunction(&f.func, 0, .after_each_pass, allocator);
}

test "load forwarding keeps a load whose check covers later accesses" {
    const allocator = std.testing.allocator;
    var f = try Fixture.init(allocator, 1);
    defer f.func.deinit();
    try f.load(0, 0);
    try f.load(0, 0);
    try f.add(0, .{ .ret = null });
    f.insts(0)[3].op.load.checked_end = 64;
    const forward = @import("forward_redundant_loads.zig").forwardRedundantLoads;
    const forwardDominator = @import("forward_redundant_loads_dominator.zig").forwardRedundantLoadsDominator;
    try std.testing.expect(!try forward(&f.func, allocator));
    try std.testing.expect(!try forwardDominator(&f.func, allocator));
    f.insts(0)[3].op.load.checked_end = 0;
    try std.testing.expect(try forward(&f.func, allocator));
}

test "deadStoreElimination: the surviving store takes over the bounds check" {
    const allocator = std.testing.allocator;
    var f = try Fixture.init(allocator, 1);
    defer f.func.deinit();
    for (0..2) |_| try f.add(0, .{ .store = .{ .base = Fixture.p, .offset = 4, .size = 4, .val = Fixture.q } });
    try f.add(0, .{ .ret = null });
    f.insts(0)[3].op.store.bounds_known = true;
    try std.testing.expect(try deadStoreElimination(&f.func, allocator));
    try std.testing.expectEqual(@as(usize, 4), f.insts(0).len);
    try std.testing.expect(!f.insts(0)[2].op.store.bounds_known);
}

test "unrollSmallFixedLoops: a step computed before the loop is not an induction" {
    // Every iteration stores the same `next`, so the loop never reaches the
    // limit and must not be given a trip count.
    const allocator = std.testing.allocator;
    var f = try Fixture.init(allocator, 3);
    defer f.func.deinit();
    const zero = try f.def(0, .{ .iconst_32 = 0 });
    const one = try f.def(0, .{ .iconst_32 = 1 });
    const limit = try f.def(0, .{ .iconst_32 = 4 });
    try f.add(0, .{ .local_set = .{ .idx = 0, .val = zero } });
    const before = try f.def(0, .{ .local_get = 0 });
    const next = try f.def(0, .{ .add = .{ .lhs = before, .rhs = one } });
    try f.add(0, .{ .br = 1 });
    try f.add(1, .{ .local_set = .{ .idx = 0, .val = next } });
    const cond = try f.def(1, .{ .lt_s = .{ .lhs = next, .rhs = limit } });
    try f.add(1, .{ .br_if = .{ .cond = cond, .then_block = 1, .else_block = 2 } });
    try f.add(2, .{ .ret = null });
    try std.testing.expect(!try passes.unrollSmallFixedLoops(&f.func, allocator));
}
