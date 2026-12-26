//! Symbolic checker for `gpr_split` plans, plus a randomized test that feeds
//! it generated functions.
//!
//! The checker executes a plan's edits over abstract registers and slots that
//! hold value numbers, and proves for every instruction that each operand is
//! read from a location holding that operand's current value, that nothing it
//! needs sits in a register the instruction may destroy, and that every value
//! live into a successor is where that successor's code expects it. It shares
//! only the constraint table with the allocator: operands (from the verifier's
//! visitor), liveness and value flow are recomputed here.

const std = @import("std");
const ir = @import("../../ir/ir.zig");
const constraints = @import("gpr_constraints.zig");
const gpr_split = @import("gpr_split.zig");
const verifier = @import("../../ir/verifier.zig");

const View = gpr_split.View;
const bit = constraints.bit;

pub const Error = error{
    UnknownRegister,
    ReadOfOmittedConstant,
    OperandNotAtLocation,
    OperandInScratchRegister,
    ResultOverlapsLateOperand,
    ResultInScratchRegister,
    EditReadsStaleValue,
    EditWritesUnownedRegister,
    CodeInMapOnlyPosition,
    LiveOutNotAtSuccessorLocation,
    LiveInsShareLocation,
    EditsOutOfOrder,
};

pub fn check(gpa: std.mem.Allocator, in: gpr_split.Input, p: *const gpr_split.Plan) !void {
    try checkRegisters(in.env, p);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var c = try Checker.init(arena.allocator(), in, p);
    try c.computeLiveIn();
    try c.recordEntryViews();
    // `saved` starts optimistic and only shrinks, so an error on any sweep is
    // an error at the fixpoint too.
    c.saved_shrank = true;
    while (c.saved_shrank) {
        c.saved_shrank = false;
        c.cursor = 0;
        @memcpy(c.view, p.initial);
        for (0..in.block_order.len) |oi| try c.checkBlock(oi);
    }
}

/// Whether the function may use every register that the plan names, also where
/// no code path reaches it: the emitter indexes its tables with all of them.
fn checkRegisters(env: *const constraints.Env, p: *const gpr_split.Plan) Error!void {
    const Known = struct {
        env: *const constraints.Env,

        fn reg(k: @This(), r: u8) Error!void {
            if (r >= k.env.regs.len or (k.env.callee_saved | k.env.call_clobbered) & bit(r) == 0) return error.UnknownRegister;
        }

        fn view(k: @This(), v: View) Error!void {
            if (v == .reg) try k.reg(v.reg);
        }
    };
    const known: Known = .{ .env = env };
    if (p.used_regs & ~(env.callee_saved | env.call_clobbered) != 0) return error.UnknownRegister;
    for (p.initial) |v| try known.view(v);
    for (p.entry_defs) |r| if (r != gpr_split.no_reg) try known.reg(r);
    for (p.moves) |m| {
        try known.view(m.dst);
        try known.view(m.src);
    }
    for (p.edits) |e| switch (e.op) {
        .view => |v| try known.view(v),
        .load => |l| try known.reg(l.reg),
        .store => |st| try known.reg(st.reg),
        .move => |m| {
            try known.reg(m.dst);
            try known.reg(m.src);
        },
        .remat => |r| try known.reg(r),
        .copies => {},
    };
}

const VregSet = std.DynamicBitSetUnmanaged;

const Checker = struct {
    a: std.mem.Allocator,
    in: gpr_split.Input,
    p: *const gpr_split.Plan,
    is_const: []bool,
    inst_start: []u32,
    live_in: []VregSet,
    entry_view: []std.AutoArrayHashMapUnmanaged(ir.VReg, View),
    order_of: []usize,
    /// Live-in values that also hold their current value in their slot on
    /// every path into the block.
    saved: []VregSet,
    saved_shrank: bool = false,

    // Machine state: the value number each location holds.
    regs: [32]u64 = @splat(garbage),
    slots: []u64,
    /// Current value number of each vreg.
    value: []u64,
    view: []View,
    fresh: u64 = 1 << 33,
    cursor: usize = 0,

    const garbage = std.math.maxInt(u64);

    fn init(a: std.mem.Allocator, in: gpr_split.Input, p: *const gpr_split.Plan) !Checker {
        const n = in.block_order.len;
        var self: Checker = .{
            .a = a,
            .in = in,
            .p = p,
            .is_const = try a.alloc(bool, in.candidates.len),
            .inst_start = try a.alloc(u32, n + 1),
            .live_in = try a.alloc(VregSet, n),
            .entry_view = try a.alloc(std.AutoArrayHashMapUnmanaged(ir.VReg, View), n),
            .saved = try a.alloc(VregSet, n),
            .order_of = try a.alloc(usize, in.func.blocks.items.len),
            .slots = try a.alloc(u64, p.slot_count),
            .value = try a.alloc(u64, in.candidates.len),
            .view = try a.dupe(View, p.initial),
        };
        @memset(self.is_const, false);
        @memset(self.order_of, std.math.maxInt(usize));
        const defs = try a.alloc(u32, in.candidates.len);
        @memset(defs, 0);
        var pos: u32 = 0;
        for (in.block_order, 0..) |b, oi| {
            self.order_of[b] = oi;
            self.inst_start[oi] = pos;
            self.live_in[oi] = try VregSet.initEmpty(a, in.candidates.len);
            self.entry_view[oi] = .empty;
            for (self.insts(oi)) |inst| {
                pos += 1;
                if (inst.dest) |d| {
                    defs[d] += 1;
                    if (inst.op == .iconst_32 or inst.op == .iconst_64) self.is_const[d] = true;
                }
                if (inst.op == .parallel_copy) for (inst.op.parallel_copy) |pair| {
                    defs[pair.dst] += 1;
                };
            }
        }
        self.inst_start[n] = pos;
        for (self.is_const, defs) |*c, d| c.* = c.* and d == 1;
        return self;
    }

    fn insts(self: *const Checker, oi: usize) []const ir.Inst {
        return self.in.func.blocks.items[self.in.block_order[oi]].instructions.items;
    }

    const Reads = struct {
        c: *const Checker,
        inst: ir.Inst,
        list: std.ArrayList(ir.VReg) = .empty,
        failed: (std.mem.Allocator.Error || Error)!void = {},

        fn visit(ctx: *Reads, v: ir.VReg) void {
            const in = ctx.c.in;
            const folded = if (in.const_vals.get(v)) |val| constraints.foldsConst(in.env, ctx.inst, v, val) else false;
            if (v >= in.candidates.len or !in.candidates[v]) {
                // A constant is only left out when every use encodes it.
                if (in.const_vals.contains(v) and !folded and ctx.inst.op != .ret) ctx.failed = error.ReadOfOmittedConstant;
                return;
            }
            if (ctx.c.is_const[v] and folded) return;
            ctx.list.append(ctx.c.a, v) catch |err| {
                ctx.failed = err;
            };
        }
    };

    fn reads(self: *const Checker, inst: ir.Inst) ![]const ir.VReg {
        var ctx: Reads = .{ .c = self, .inst = inst };
        verifier.forEachOperand(inst, &ctx, Reads.visit);
        try ctx.failed;
        return ctx.list.items;
    }

    fn successors(self: *const Checker, oi: usize) ![]const usize {
        var list: std.ArrayList(usize) = .empty;
        const block = self.insts(oi);
        if (block.len == 0) return &.{};
        switch (block[block.len - 1].op) {
            .br => |t| try list.append(self.a, self.order_of[t]),
            .br_if => |t| {
                try list.append(self.a, self.order_of[t.then_block]);
                try list.append(self.a, self.order_of[t.else_block]);
            },
            .br_table => |t| {
                for (t.targets) |x| try list.append(self.a, self.order_of[x]);
                try list.append(self.a, self.order_of[t.default]);
            },
            else => {},
        }
        return list.items;
    }

    fn computeLiveIn(self: *Checker) !void {
        const n = self.in.block_order.len;
        const passes_through = try self.a.alloc(VregSet, n);
        for (passes_through, 0..) |*through, oi| {
            // `live_in` starts as the reads not preceded by a definition.
            through.* = try VregSet.initFull(self.a, self.in.candidates.len);
            for (self.insts(oi)) |inst| {
                for (try self.reads(inst)) |v| if (through.isSet(v)) self.live_in[oi].set(v);
                if (inst.dest) |d| through.unset(d);
                if (inst.op == .parallel_copy) for (inst.op.parallel_copy) |pair| through.unset(pair.dst);
            }
        }
        var live = try VregSet.initEmpty(self.a, self.in.candidates.len);
        var changed = true;
        while (changed) {
            changed = false;
            var oi = n;
            while (oi > 0) {
                oi -= 1;
                live.unsetAll();
                for (try self.successors(oi)) |s| if (s < n) live.setUnion(self.live_in[s]);
                live.setIntersection(passes_through[oi]);
                live.setUnion(self.live_in[oi]);
                if (live.eql(self.live_in[oi])) continue;
                std.mem.swap(VregSet, &live, &self.live_in[oi]);
                changed = true;
            }
        }
    }

    /// Runs only the location changes, to learn where each block expects its
    /// live-in values.
    fn recordEntryViews(self: *Checker) !void {
        var k: usize = 0;
        for (0..self.in.block_order.len) |oi| {
            const first_seq = 2 * self.inst_start[oi];
            while (k < self.p.edits.len and self.p.edits[k].seq < first_seq) : (k += 1) {
                if (self.p.edits[k].op == .view) self.view[self.p.edits[k].vreg] = self.p.edits[k].op.view;
            }
            var it = self.live_in[oi].iterator(.{});
            while (it.next()) |v| try self.entry_view[oi].put(self.a, @intCast(v), self.view[v]);
            // Nothing is saved on entry to the function.
            self.saved[oi] = if (oi == 0) try VregSet.initEmpty(self.a, self.in.candidates.len) else try self.live_in[oi].clone(self.a);
        }
    }

    fn holds(self: *const Checker, loc: View) u64 {
        return switch (loc) {
            .reg => |r| self.regs[r],
            .slot => |s| self.slots[s],
            else => garbage,
        };
    }

    fn set(self: *Checker, loc: View, v: u64) Error!void {
        switch (loc) {
            .reg => |r| {
                if (self.p.used_regs & bit(r) == 0) return error.EditWritesUnownedRegister;
                self.regs[r] = v;
            },
            .slot => |s| self.slots[s] = v,
            else => {},
        }
    }

    fn available(self: *const Checker, v: ir.VReg, loc: View) bool {
        if (loc == .remat) return self.is_const[v];
        return self.holds(loc) == self.value[v];
    }

    fn applyThrough(self: *Checker, seq: u32) !void {
        while (self.cursor < self.p.edits.len and self.p.edits[self.cursor].seq <= seq) : (self.cursor += 1) {
            const e = self.p.edits[self.cursor];
            if (self.cursor > 0 and self.p.edits[self.cursor - 1].seq > e.seq) return error.EditsOutOfOrder;
            const v = e.vreg;
            switch (e.op) {
                .view => |new| self.view[v] = new,
                .load => |l| {
                    if (!self.available(v, .{ .slot = l.slot })) return error.EditReadsStaleValue;
                    try self.set(.{ .reg = l.reg }, self.value[v]);
                },
                .store => |s| {
                    if (!self.available(v, .{ .reg = s.reg })) return error.EditReadsStaleValue;
                    try self.set(.{ .slot = s.slot }, self.value[v]);
                },
                .move => |m| {
                    if (!self.available(v, .{ .reg = m.src })) return error.EditReadsStaleValue;
                    try self.set(.{ .reg = m.dst }, self.value[v]);
                },
                .remat => |r| {
                    if (!self.is_const[v]) return error.EditReadsStaleValue;
                    try self.set(.{ .reg = r }, self.value[v]);
                },
                .copies => |c| {
                    const moves = self.p.moves[c.start..][0..c.len];
                    const read = try self.a.alloc(u64, moves.len);
                    for (moves, read) |m, *x| {
                        const known = m.src == .remat and (self.is_const[m.vreg] or self.in.const_vals.contains(m.vreg));
                        if (!known and self.holds(m.src) != self.value[m.vreg]) return error.EditReadsStaleValue;
                        x.* = self.value[m.vreg];
                    }
                    for (moves, read) |m, x| try self.set(m.dst, x);
                },
            }
        }
    }

    fn checkBlock(self: *Checker, oi: usize) !void {
        const lo = self.inst_start[oi];
        if (lo == self.inst_start[oi + 1]) return;
        try self.applyThrough(2 * lo -| 1);

        @memset(&self.regs, garbage);
        @memset(self.slots, garbage);
        // Constants keep their vreg as value number; anything else gets one
        // per definition. An undefined read therefore never matches.
        for (self.value, 0..) |*x, v| x.* = v;
        var it = self.entry_view[oi].iterator();
        while (it.next()) |e| {
            const loc = e.value_ptr.*;
            if (loc == .remat) continue;
            if (self.holds(loc) != garbage) return error.LiveInsShareLocation;
            try self.set(loc, e.key_ptr.*);
        }
        var saved = self.saved[oi].iterator(.{});
        while (saved.next()) |v| {
            const slot = self.p.slots[v];
            if (slot == gpr_split.none or self.entry_view[oi].get(@intCast(v)).? == .slot) continue;
            if (self.slots[slot] != garbage) return error.LiveInsShareLocation;
            self.slots[slot] = v;
        }

        for (self.insts(oi), lo..) |inst, i| {
            const pos: u32 = @intCast(i);
            try self.applyThrough(2 * pos);
            if (inst.op == .parallel_copy) {
                // Its moves were an edit, checked above against the old value
                // numbers; the destinations now name the copied values.
                const pairs = inst.op.parallel_copy;
                const new = try self.a.alloc(u64, pairs.len);
                for (pairs, new) |pair, *x| x.* = if (pair.src < self.value.len) self.value[pair.src] else garbage;
                for (pairs, new) |pair, x| if (self.in.candidates[pair.dst]) {
                    self.value[pair.dst] = x;
                };
            } else try self.checkInst(inst);
            if (pos + 1 != self.inst_start[oi + 1]) try self.applyThrough(2 * pos + 1);
        }

        for (try self.successors(oi)) |s| {
            if (s >= self.entry_view.len) continue;
            var out = self.entry_view[s].iterator();
            while (out.next()) |e| {
                const v = e.key_ptr.*;
                if (!self.available(v, e.value_ptr.*)) return error.LiveOutNotAtSuccessorLocation;
                const slot = self.p.slots[v];
                const intact = slot != gpr_split.none and self.slots[slot] == self.value[v];
                if (!intact and self.saved[s].isSet(v)) {
                    self.saved[s].unset(v);
                    self.saved_shrank = true;
                }
            }
        }
        const end_seq = 2 * self.inst_start[oi + 1] - 1;
        for (self.p.edits[self.cursor..]) |e| {
            if (e.seq > end_seq) break;
            if (e.op != .view) return error.CodeInMapOnlyPosition;
        }
    }

    fn checkInst(self: *Checker, inst: ir.Inst) !void {
        const t = constraints.traits(self.in.env, self.in.const_vals, inst);
        const uses = try self.reads(inst);
        for (uses) |v| {
            const loc = self.view[v];
            if (!self.available(v, loc)) return error.OperandNotAtLocation;
            if (loc == .reg and t.scratch & bit(loc.reg) != 0) return error.OperandInScratchRegister;
        }
        const dest: ?ir.VReg = if (inst.dest) |d| (if (self.in.candidates[d]) d else null) else null;
        if (dest) |d| {
            const loc = self.view[d];
            if (loc == .reg and t.scratch & bit(loc.reg) != 0) return error.ResultInScratchRegister;
            for (uses) |v| {
                if (v != d and constraints.isLate(t, inst, v) and self.view[v].eql(loc)) return error.ResultOverlapsLateOperand;
            }
        }
        var m = t.scratch | t.clobber;
        while (m != 0) : (m &= m - 1) self.regs[@ctz(m)] = garbage;
        if (dest) |d| {
            if (!self.is_const[d]) {
                self.value[d] = self.fresh;
                self.fresh += 1;
            }
            try self.set(self.view[d], self.value[d]);
        }
    }
};

// ── Tests ───────────────────────────────────────────────────────────────

const testing = std.testing;

/// The SysV register file with memory in use.
const test_env: constraints.Env = .{
    .regs = &.{ 2, 6, 7, 8, 9, 10, 11, 12, 13, 14 },
    .callee_saved = 0b11_1000_0000,
    .call_clobbered = 0b00_0111_1111,
    .arg_regs = .{ 1, 0, null, 3, 4 },
    .guard_page_bounds_elision = true,
    .max_inline_copy = 64,
};

/// Everything lives in the frame.
const test_env_without_regs: constraints.Env = .{
    .regs = &.{},
    .callee_saved = 0,
    .call_clobbered = 0,
    .guard_page_bounds_elision = true,
    .max_inline_copy = 64,
};

/// SysV XMM registers: calls preserve none.
const test_xmm_env: constraints.Env = .{
    .bank = .xmm,
    .regs = &.{ 2, 3, 4, 5, 6, 7 },
    .callee_saved = 0,
    .call_clobbered = 0b11_1111,
    .split_homes_at_calls = true,
    .guard_page_bounds_elision = true,
    .max_inline_copy = 0,
};

const TestPlan = struct {
    candidates: []bool,
    const_vals: std.AutoHashMap(ir.VReg, i64),
    order: []ir.BlockId,
    depth: []u8,
    plan: gpr_split.Plan,

    fn init(a: std.mem.Allocator, func: *const ir.IrFunction, env: *const constraints.Env, depth: []const u8) !TestPlan {
        const candidates = try a.alloc(bool, func.next_vreg);
        @memset(candidates, true);
        var const_vals: std.AutoHashMap(ir.VReg, i64) = .init(a);
        const order = try a.alloc(ir.BlockId, func.blocks.items.len);
        for (order, 0..) |*o, i| o.* = @intCast(i);
        for (func.blocks.items) |b| for (b.instructions.items) |inst| switch (inst.op) {
            .iconst_32 => |v| try const_vals.put(inst.dest.?, v),
            .iconst_64 => |v| try const_vals.put(inst.dest.?, v),
            else => {},
        };
        // Constants have no location in the XMM bank.
        if (env.bank == .xmm) {
            var it = const_vals.keyIterator();
            while (it.next()) |v| candidates[v.*] = false;
        }
        const in: gpr_split.Input = .{
            .func = func,
            .block_order = order,
            .env = env,
            .candidates = candidates,
            .const_vals = &const_vals,
            .block_depth = depth,
        };
        var p = try gpr_split.plan(a, in);
        errdefer p.deinit();
        try check(testing.allocator, in, &p);
        return .{ .candidates = candidates, .const_vals = const_vals, .order = order, .depth = &.{}, .plan = p };
    }

    fn count(self: *const TestPlan, tag: std.meta.Tag(@FieldType(gpr_split.Edit, "op"))) usize {
        var n: usize = 0;
        for (self.plan.edits) |e| n += @intFromBool(e.op == tag);
        return n;
    }
};

/// Builds verifier-shaped post-SSA functions: straight-line runs over a pool
/// of live values, joined by branches whose targets take parallel copies.
const Generator = struct {
    a: std.mem.Allocator,
    random: std.Random,
    func: ir.IrFunction,
    /// Values defined on every path to the current point.
    pool: std.ArrayList(ir.VReg) = .empty,
    loop_vars: []ir.VReg = &.{},

    fn emit(self: *Generator, b: ir.BlockId, op: ir.Inst.Op, ty: ir.IrType) !ir.VReg {
        const v = self.func.newVReg();
        try self.func.getBlock(b).append(.{ .op = op, .dest = v, .type = ty });
        try self.pool.append(self.a, v);
        return v;
    }

    fn pick(self: *Generator) ir.VReg {
        const items = self.pool.items;
        // Favor recent values, but keep old ones alive too.
        const window = if (self.random.boolean()) @min(items.len, 6) else items.len;
        return items[items.len - 1 - self.random.uintLessThan(usize, window)];
    }

    fn step(self: *Generator, b: ir.BlockId) !void {
        const bin: ir.Inst.BinOp = .{ .lhs = self.pick(), .rhs = self.pick() };
        switch (self.random.uintLessThan(u8, 20)) {
            0, 1, 2 => _ = try self.emit(b, .{ .add = bin }, .i64),
            3, 4 => _ = try self.emit(b, .{ .sub = bin }, .i64),
            5, 6 => _ = try self.emit(b, .{ .xor = bin }, .i64),
            7 => _ = try self.emit(b, .{ .mul = bin }, .i64),
            8, 9 => _ = try self.emit(b, .{ .rotl = bin }, .i64),
            10 => _ = try self.emit(b, .{ .div_s = bin }, .i64),
            11 => _ = try self.emit(b, .{ .select = .{ .cond = self.pick(), .if_true = bin.lhs, .if_false = bin.rhs } }, .i64),
            12 => _ = try self.emit(b, .{ .iconst_64 = self.random.int(i64) >> self.random.uintLessThan(u6, 63) }, .i64),
            13 => _ = try self.emit(b, .{ .load = .{ .base = bin.lhs, .offset = 0, .size = 8 } }, .i64),
            14 => try self.func.getBlock(b).append(.{ .op = .{ .store = .{ .base = bin.lhs, .offset = 8, .size = 8, .val = bin.rhs } }, .type = .void }),
            15 => {
                const args = try self.func.allocator.alloc(ir.VReg, self.random.intRangeAtMost(usize, 1, 7));
                for (args) |*x| x.* = self.pick();
                _ = try self.emit(b, .{ .call = .{ .func_idx = 0, .args = args } }, .i64);
            },
            16 => _ = try self.emit(b, .{ .lt_s = bin }, .i64),
            17 => _ = try self.emit(b, .{ .global_get = 0 }, .i64),
            18 => _ = try self.emit(b, .{ .memory_grow = .{ .pages = bin.lhs } }, .i32),
            else => {
                // A mid-block copy group with fan-out.
                const pairs = try self.func.allocator.alloc(ir.Inst.ParallelCopy, self.random.intRangeAtMost(usize, 1, 4));
                for (pairs) |*x| x.* = .{ .dst = self.func.newVReg(), .src = self.pick(), .ty = .i64 };
                try self.func.getBlock(b).append(.{ .op = .{ .parallel_copy = pairs }, .type = .void });
                for (pairs) |x| try self.pool.append(self.a, x.dst);
            },
        }
    }

    fn copiesTo(self: *Generator, b: ir.BlockId, dsts: []const ir.VReg) !void {
        if (dsts.len == 0) return;
        const pairs = try self.func.allocator.alloc(ir.Inst.ParallelCopy, dsts.len);
        for (pairs, dsts) |*x, d| x.* = .{ .dst = d, .src = self.pick(), .ty = .i64 };
        try self.func.getBlock(b).append(.{ .op = .{ .parallel_copy = pairs }, .type = .void });
    }

    fn run(self: *Generator, b: ir.BlockId, max: usize) !void {
        for (0..self.random.uintAtMost(usize, max)) |_| try self.step(b);
    }

    /// entry -> header <-> (diamond) -> latch -> exit, all sharing the values
    /// defined in dominating blocks.
    fn build(self: *Generator) !void {
        const entry = try self.func.newBlock();
        const header = try self.func.newBlock();
        const left = try self.func.newBlock();
        const right = try self.func.newBlock();
        const latch = try self.func.newBlock();
        const exit = try self.func.newBlock();

        for (0..4) |i| _ = try self.emit(entry, .{ .local_get = @intCast(i) }, .i64);
        try self.run(entry, 20);
        const vars = try self.a.alloc(ir.VReg, self.random.uintAtMost(usize, 14));
        for (vars) |*v| v.* = self.func.newVReg();
        try self.copiesTo(entry, vars);
        try self.func.getBlock(entry).append(.{ .op = .{ .br = header }, .type = .void });

        try self.pool.appendSlice(self.a, vars);
        try self.run(header, 40);
        const merged = try self.a.alloc(ir.VReg, self.random.uintAtMost(usize, 4));
        for (merged) |*v| v.* = self.func.newVReg();
        const at_header = self.pool.items.len;
        if (self.random.boolean()) {
            try self.func.getBlock(header).append(.{
                .op = .{ .br_if = .{ .cond = self.pick(), .then_block = left, .else_block = right } },
                .type = .void,
            });
        } else {
            const targets = try self.func.allocator.dupe(ir.BlockId, &.{ left, right, left });
            try self.func.owned_br_table_targets.append(self.func.allocator, targets);
            try self.func.getBlock(header).append(.{
                .op = .{ .br_table = .{ .index = self.pick(), .targets = targets, .default = right } },
                .type = .void,
            });
        }

        for ([_]ir.BlockId{ left, right }) |side| {
            self.pool.shrinkRetainingCapacity(at_header);
            try self.run(side, 25);
            try self.copiesTo(side, merged);
            try self.func.getBlock(side).append(.{ .op = .{ .br = latch }, .type = .void });
        }

        self.pool.shrinkRetainingCapacity(at_header);
        try self.pool.appendSlice(self.a, merged);
        try self.run(latch, 40);
        // The branch may test a value the copies just overwrote, or, as in
        // `while (i--)`, a variable's old value that they save for it alone.
        var cond = self.pick();
        if (vars.len > 0 and self.random.boolean()) {
            cond = self.func.newVReg();
            const pairs = try self.func.allocator.alloc(ir.Inst.ParallelCopy, vars.len + 1);
            for (pairs[0..vars.len], vars) |*x, d| x.* = .{ .dst = d, .src = self.pick(), .ty = .i64 };
            pairs[vars.len] = .{ .dst = cond, .src = vars[self.random.uintLessThan(usize, vars.len)], .ty = .i64 };
            try self.func.getBlock(latch).append(.{ .op = .{ .parallel_copy = pairs }, .type = .void });
        } else try self.copiesTo(latch, vars);
        if (self.random.uintLessThan(u8, 4) == 0) {
            const targets = try self.func.allocator.dupe(ir.BlockId, &.{ header, exit });
            try self.func.owned_br_table_targets.append(self.func.allocator, targets);
            try self.func.getBlock(latch).append(.{
                .op = .{ .br_table = .{ .index = cond, .targets = targets, .default = header } },
                .type = .void,
            });
        } else try self.func.getBlock(latch).append(.{
            .op = .{ .br_if = .{ .cond = cond, .then_block = header, .else_block = exit } },
            .type = .void,
        });

        try self.run(exit, 20);
        try self.func.getBlock(exit).append(.{ .op = .{ .ret = self.pick() }, .type = .i64 });
    }
};

test "random functions: every operand is read from a location that holds it" {
    // Fewer registers than SysV leaves available, to force every split path.
    var tight = test_env;
    tight.callee_saved = 0b00_1000_0000;
    tight.call_clobbered = 0b00_0110_0011;
    var win64_xmm = test_xmm_env;
    win64_xmm.callee_saved = 0b11_0000;
    win64_xmm.call_clobbered = 0b00_1111;
    for (0..1500) |seed| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        var prng = std.Random.DefaultPrng.init(seed);
        var g: Generator = .{
            .a = arena.allocator(),
            .random = prng.random(),
            .func = ir.IrFunction.init(arena.allocator(), 4, 1, 4),
        };
        try g.build();
        const depth = [_]u8{ 0, 1, 1, 1, 1, 0 };
        for ([_]*const constraints.Env{ &test_env, &tight, &test_xmm_env, &win64_xmm }) |env| {
            _ = TestPlan.init(arena.allocator(), &g.func, env, &depth) catch |err| {
                std.debug.print("gpr_split check failed: seed={d} err={s}\n", .{ seed, @errorName(err) });
                return err;
            };
        }
    }
}

fn testBinary(func: *ir.IrFunction, b: ir.BlockId, comptime op: []const u8, lhs: ir.VReg, rhs: ir.VReg) !ir.VReg {
    const v = func.newVReg();
    try func.getBlock(b).append(.{ .op = @unionInit(ir.Inst.Op, op, .{ .lhs = lhs, .rhs = rhs }), .dest = v, .type = .i64 });
    return v;
}

fn testLoads(func: *ir.IrFunction, b: ir.BlockId, out: []ir.VReg) !void {
    for (out, 0..) |*v, i| {
        v.* = func.newVReg();
        try func.getBlock(b).append(.{ .op = .{ .local_get = @intCast(i) }, .dest = v.*, .type = .i64 });
    }
}

test "a value used by the next instruction is never spilled for a distant one" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var func = ir.IrFunction.init(arena.allocator(), 0, 1, 16);
    const b = try func.newBlock();
    // More long-lived values than registers, then a run of single-use results.
    var held: [14]ir.VReg = undefined;
    try testLoads(&func, b, &held);
    const first_link = func.next_vreg;
    var x = try testBinary(&func, b, "xor", held[0], held[1]);
    for (0..20) |_| {
        x = try testBinary(&func, b, "add", x, held[0]);
        x = try testBinary(&func, b, "xor", x, held[1]);
    }
    const last_link = func.next_vreg;
    for (held) |h| x = try testBinary(&func, b, "sub", x, h);
    try func.getBlock(b).append(.{ .op = .{ .ret = x }, .type = .i64 });

    const t = try TestPlan.init(arena.allocator(), &func, &test_env, &.{0});
    for (t.plan.slots[first_link..last_link]) |slot| try testing.expectEqual(gpr_split.none, slot);
    // Only the values that do not fit are stored, once each.
    try testing.expect(t.count(.store) <= held.len + 1 - 10);
}

test "a value evicted in a loop is saved once, where it is defined" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var func = ir.IrFunction.init(arena.allocator(), 0, 1, 16);
    const entry = try func.newBlock();
    const loop = try func.newBlock();
    const exit = try func.newBlock();
    // Ten register homes, all needed inside the loop once, so making room for
    // the loop's own values evicts some of them on every iteration.
    var held: [10]ir.VReg = undefined;
    try testLoads(&func, entry, &held);
    try func.getBlock(entry).append(.{ .op = .{ .br = loop }, .type = .void });
    var x = held[0];
    for (held) |h| x = try testBinary(&func, loop, "add", x, h);
    var y = x;
    for (held) |h| y = try testBinary(&func, loop, "mul", y, h);
    x = try testBinary(&func, loop, "xor", x, y);
    try func.getBlock(loop).append(.{ .op = .{ .br_if = .{ .cond = x, .then_block = loop, .else_block = exit } }, .type = .void });
    var sum = held[0];
    for (held[1..]) |h| sum = try testBinary(&func, exit, "add", sum, h);
    try func.getBlock(exit).append(.{ .op = .{ .ret = sum }, .type = .i64 });

    const t = try TestPlan.init(arena.allocator(), &func, &test_env, &.{ 0, 1, 0 });
    const loop_start: u32 = 2 * @as(u32, @intCast(func.blocks.items[entry].instructions.items.len));
    for (t.plan.edits) |e| {
        if (e.op != .store or e.seq < loop_start) continue;
        for (held) |h| try testing.expect(e.vreg != h);
    }
}

test "a loop variable's next value is computed in the variable's location" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var func = ir.IrFunction.init(a, 0, 1, 16);
    const entry = try func.newBlock();
    const loop = try func.newBlock();
    const exit = try func.newBlock();
    // More loop variables than registers: some live in slots.
    var init: [14]ir.VReg = undefined;
    var vars: [14]ir.VReg = undefined;
    try testLoads(&func, entry, &init);
    const enter = try a.alloc(ir.Inst.ParallelCopy, vars.len);
    const back = try a.alloc(ir.Inst.ParallelCopy, vars.len);
    for (&vars, init, enter) |*v, i, *p| {
        v.* = func.newVReg();
        p.* = .{ .dst = v.*, .src = i, .ty = .i64 };
    }
    try func.getBlock(entry).append(.{ .op = .{ .parallel_copy = enter }, .type = .void });
    try func.getBlock(entry).append(.{ .op = .{ .br = loop }, .type = .void });
    for (vars, back) |v, *p| p.* = .{ .dst = v, .src = try testBinary(&func, loop, "add", v, v), .ty = .i64 };
    try func.getBlock(loop).append(.{ .op = .{ .parallel_copy = back }, .type = .void });
    try func.getBlock(loop).append(.{ .op = .{ .br_if = .{ .cond = vars[0], .then_block = loop, .else_block = exit } }, .type = .void });
    try func.getBlock(exit).append(.{ .op = .{ .ret = vars[1] }, .type = .i64 });

    const t = try TestPlan.init(a, &func, &test_env, &.{ 0, 1, 0 });
    const latch = func.blocks.items[entry].instructions.items.len + vars.len;
    for (t.plan.edits) |e| {
        if (e.seq == 2 * latch) try testing.expect(e.op != .copies);
    }
}

fn testCopies(func: *ir.IrFunction, b: ir.BlockId, pairs: []const [2]ir.VReg) !void {
    const copies = try func.allocator.alloc(ir.Inst.ParallelCopy, pairs.len);
    for (copies, pairs) |*c, p| c.* = .{ .dst = p[0], .src = p[1], .ty = .i64 };
    try func.getBlock(b).append(.{ .op = .{ .parallel_copy = copies }, .type = .void });
}

test "values copied into each other share a slot unless both are needed" {
    for ([_]bool{ false, true }) |needed| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        var func = ir.IrFunction.init(arena.allocator(), 0, 1, 16);
        for (0..3) |_| _ = try func.newBlock();
        // Two locals trade places on the way.
        var x: [2]ir.VReg = undefined;
        try testLoads(&func, 0, &x);
        try func.getBlock(0).append(.{ .op = .{ .br = 1 }, .type = .void });
        const y = [_]ir.VReg{ func.newVReg(), func.newVReg() };
        try testCopies(&func, 1, &.{ .{ y[0], x[1] }, .{ y[1], x[0] } });
        try func.getBlock(1).append(.{ .op = .{ .br = 2 }, .type = .void });
        var sum = try testBinary(&func, 2, "sub", y[0], y[1]);
        if (needed) sum = try testBinary(&func, 2, "add", sum, x[0]);
        try func.getBlock(2).append(.{ .op = .{ .ret = sum }, .type = .i64 });

        const t = try TestPlan.init(arena.allocator(), &func, &test_env_without_regs, &.{ 0, 0, 0 });
        const slots = t.plan.slots;
        try testing.expect(slots[x[0]] != slots[x[1]] and slots[y[0]] != slots[y[1]]);
        try testing.expectEqual(slots[x[1]], slots[y[0]]);
        try testing.expectEqual(!needed, slots[x[0]] == slots[y[1]]);
        try testing.expectEqual(@as(usize, if (needed) 1 else 0), t.count(.copies));
    }
}

test "a result does not share the slot of an operand" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var func = ir.IrFunction.init(arena.allocator(), 0, 1, 16);
    for (0..4) |_| _ = try func.newBlock();
    // `y` is a copy of `x` on one path and computed from it on the other.
    var x: [1]ir.VReg = undefined;
    try testLoads(&func, 0, &x);
    try func.getBlock(0).append(.{ .op = .{ .br_if = .{ .cond = x[0], .then_block = 1, .else_block = 2 } }, .type = .void });
    const y = try testBinary(&func, 2, "add", x[0], x[0]);
    try func.getBlock(2).append(.{ .op = .{ .br = 3 }, .type = .void });
    try testCopies(&func, 1, &.{.{ y, x[0] }});
    try func.getBlock(1).append(.{ .op = .{ .br = 3 }, .type = .void });
    try func.getBlock(3).append(.{ .op = .{ .ret = y }, .type = .i64 });

    const t = try TestPlan.init(arena.allocator(), &func, &test_env_without_regs, &.{ 0, 0, 0, 0 });
    try testing.expect(t.plan.slots[x[0]] != t.plan.slots[y]);
}

test "a value does not wait in a slot that is still in use" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var func = ir.IrFunction.init(arena.allocator(), 0, 1, 16);
    for (0..5) |_| _ = try func.newBlock();
    var x: [1]ir.VReg = undefined;
    try testLoads(&func, 0, &x);
    try func.getBlock(0).append(.{ .op = .{ .br_if = .{ .cond = x[0], .then_block = 1, .else_block = 2 } }, .type = .void });
    // `y` gets the slot of `x` here.
    const y = func.newVReg();
    try testCopies(&func, 1, &.{.{ y, x[0] }});
    try func.getBlock(1).append(.{ .op = .{ .br = 3 }, .type = .void });
    try func.getBlock(3).append(.{ .op = .{ .ret = y }, .type = .i64 });
    // Here `x` is in it until `next` is copied to `y`.
    const one = func.newVReg();
    try func.getBlock(2).append(.{ .op = .{ .local_get = 1 }, .dest = one, .type = .i64 });
    const next = try testBinary(&func, 2, "mul", one, one);
    const z = func.newVReg();
    try testCopies(&func, 2, &.{ .{ y, next }, .{ z, x[0] } });
    try func.getBlock(2).append(.{ .op = .{ .br = 4 }, .type = .void });
    const sum = try testBinary(&func, 4, "add", y, z);
    try func.getBlock(4).append(.{ .op = .{ .ret = sum }, .type = .i64 });

    const t = try TestPlan.init(arena.allocator(), &func, &test_env_without_regs, &.{ 0, 0, 0, 0, 0 });
    try testing.expectEqual(t.plan.slots[x[0]], t.plan.slots[y]);
    try testing.expect(t.plan.slots[next] != t.plan.slots[y]);
}

test "parameters do not take each other's registers" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var func = ir.IrFunction.init(a, 2, 1, 2);
    const entry = try func.newBlock();
    var params: [2]ir.VReg = undefined;
    try testLoads(&func, entry, &params);
    // Passed on in the opposite order.
    const args = try a.dupe(ir.VReg, &.{ params[1], params[0] });
    const result = func.newVReg();
    try func.getBlock(entry).append(.{ .op = .{ .call = .{ .func_idx = 0, .args = args } }, .dest = result, .type = .i64 });
    try func.getBlock(entry).append(.{ .op = .{ .ret = result }, .type = .i64 });

    const t = try TestPlan.init(a, &func, &test_env, &.{0});
    for (t.plan.entry_defs[0..2], test_env.arg_regs[0..2]) |r, own| try testing.expectEqual(own.?, r);
}

test "a plan that names a register outside the environment is rejected" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var func = ir.IrFunction.init(a, 0, 1, 16);
    const entry = try func.newBlock();
    var values: [2]ir.VReg = undefined;
    try testLoads(&func, entry, &values);
    const sum = try testBinary(&func, entry, "add", values[0], values[1]);
    try func.getBlock(entry).append(.{ .op = .{ .ret = sum }, .type = .i64 });

    const t = try TestPlan.init(a, &func, &test_env, &.{0});
    const in: gpr_split.Input = .{
        .func = &func,
        .block_order = t.order,
        .env = &test_env,
        .candidates = t.candidates,
        .const_vals = &t.const_vals,
        .block_depth = &.{0},
    };
    // The register file has indices 0 to 9. Pinning the last one leaves its
    // index in range but out of reach.
    var pinned = test_env;
    pinned.callee_saved &= ~bit(9);
    for ([_]u8{ 9, 10, 32, 200 }) |r| {
        const loc: View = .{ .reg = r };
        const used = t.plan.used_regs | if (r < 32) bit(@intCast(r)) else 0;
        const initial = try a.dupe(View, t.plan.initial);
        initial[sum] = loc;
        const entry_defs = try a.dupe(u8, t.plan.entry_defs);
        entry_defs[0] = r;
        const Op = @FieldType(gpr_split.Edit, "op");
        var bad: [10]gpr_split.Plan = @splat(t.plan);
        bad[0].initial = initial;
        bad[1].initial = initial;
        bad[1].used_regs = used;
        bad[2].entry_defs = entry_defs;
        bad[3].moves = &.{.{ .dst = loc, .src = .{ .reg = 0 }, .vreg = sum }};
        bad[4].moves = &.{.{ .dst = .{ .reg = 0 }, .src = loc, .vreg = sum }};
        for (bad[5..], [_]Op{
            .{ .view = loc },
            .{ .load = .{ .reg = r, .slot = 0 } },
            .{ .store = .{ .reg = r, .slot = 0 } },
            .{ .move = .{ .dst = 0, .src = r } },
            .{ .remat = r },
        }) |*p, op| p.edits = try a.dupe(gpr_split.Edit, &.{.{ .seq = 0, .vreg = sum, .op = op }});
        var with_env = in;
        with_env.env = &pinned;
        for (&bad) |*p| try testing.expectError(error.UnknownRegister, check(testing.allocator, with_env, p));
    }
}

test "without preserved registers, a value is saved around the only call it crosses" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var func = ir.IrFunction.init(a, 0, 1, 16);
    const entry = try func.newBlock();
    const loop = try func.newBlock();
    const latch = try func.newBlock();
    const exit = try func.newBlock();
    var init: [1]ir.VReg = undefined;
    try testLoads(&func, entry, &init);
    // An accumulator of a call-free inner loop that lives across an outer call.
    const sum = func.newVReg();
    const enter = try a.dupe(ir.Inst.ParallelCopy, &.{.{ .dst = sum, .src = init[0], .ty = .f64 }});
    try func.getBlock(entry).append(.{ .op = .{ .parallel_copy = enter }, .type = .void });
    try func.getBlock(entry).append(.{ .op = .{ .br = loop }, .type = .void });
    const next = try testBinary(&func, loop, "add", sum, sum);
    const back = try a.dupe(ir.Inst.ParallelCopy, &.{.{ .dst = sum, .src = next, .ty = .f64 }});
    try func.getBlock(loop).append(.{ .op = .{ .parallel_copy = back }, .type = .void });
    try func.getBlock(loop).append(.{ .op = .{ .br_if = .{ .cond = init[0], .then_block = loop, .else_block = latch } }, .type = .void });
    try func.getBlock(latch).append(.{ .op = .{ .memory_grow = .{ .pages = init[0] } }, .dest = func.newVReg(), .type = .i32 });
    try func.getBlock(latch).append(.{ .op = .{ .br_if = .{ .cond = init[0], .then_block = loop, .else_block = exit } }, .type = .void });
    try func.getBlock(exit).append(.{ .op = .{ .ret = sum }, .type = .f64 });

    const t = try TestPlan.init(a, &func, &test_xmm_env, &.{ 0, 2, 1, 0 });
    try testing.expect(t.plan.initial[sum] == .reg);
    const call = func.blocks.items[entry].instructions.items.len + func.blocks.items[loop].instructions.items.len;
    var saved: usize = 0;
    for (t.plan.edits) |e| {
        if (e.vreg != sum or e.op != .store) continue;
        try testing.expectEqual(2 * call, e.seq);
        saved += 1;
    }
    try testing.expectEqual(1, saved);
}
