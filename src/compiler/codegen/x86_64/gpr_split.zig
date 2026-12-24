//! x86-64 register allocation with block-local live-range splitting, run once
//! for the GPRs and once for the XMM registers.
//!
//! x86-64 has fewer allocatable registers than hot integer kernels have live
//! values, so an allocator that gives a value one location for its whole
//! lifetime reloads it at every use once it loses. This allocator gives each
//! value one *home* (a register, a frame slot, or "rematerialize") and lets
//! its location change freely inside a basic block:
//!
//!   * `assignHomes` colors the values that cross block boundaries, most
//!     profitable first, against their exact per-block live segments.
//!   * `assignSlots` gives those left in memory their slots, the same one to
//!     values that are copied into each other where that is possible.
//!   * `walkBlock` then runs each block front to back, handing free registers
//!     to block-local values and to values living in memory, evicting the
//!     value whose next use is furthest away, and recording every store,
//!     reload, move and location change as an `Edit`.
//!
//! The invariant that makes this local: at every block boundary each live
//! value is in its home. No edge ever needs fix-up code, and every decision
//! can be checked by looking at one block (see `gpr_split_check.zig`).
//!
//! Positions: instruction `p` (in `block_order` numbering) owns the slots
//! `4p` (operands read), `4p+1` (call clobbers), `4p+2` (result written) and
//! `4p+3`. Segments are half-open.

const std = @import("std");
const ir = @import("../../ir/ir.zig");
const constraints = @import("gpr_constraints.zig");
const Interval = @import("../slot_use.zig").Interval;
const SlotUse = @import("../slot_use.zig").SlotUse;

const Env = constraints.Env;
const RegMask = constraints.RegMask;
const Traits = constraints.Traits;
const bit = constraints.bit;

pub const none = std.math.maxInt(u32);
pub const no_reg = std.math.maxInt(u8);
/// Next-use positions that are not instructions.
const dead = std.math.maxInt(u32);
/// No further use in the block, but the value is live out of it.
const at_exit = std.math.maxInt(u32) - 1;

/// Where the emitters find a value, by allocator register / slot index.
pub const View = union(enum) {
    /// Not yet defined.
    unset,
    /// The result is never read.
    none,
    reg: u8,
    slot: u32,
    remat,

    pub fn eql(a: View, b: View) bool {
        return std.meta.eql(a, b);
    }
};

pub const Edit = struct {
    /// `2p` applies before instruction `p`, `2p + 1` after it.
    seq: u32,
    vreg: ir.VReg,
    op: union(enum) {
        /// The emitters see `vreg` here from now on. Emits nothing.
        view: View,
        load: struct { reg: u8, slot: u32 },
        store: struct { reg: u8, slot: u32 },
        move: struct { dst: u8, src: u8 },
        remat: u8,
        /// Simultaneous moves `moves[start..][0..len]`.
        copies: struct { start: u32, len: u32 },
    },
};

pub const Move = struct {
    dst: View,
    src: View,
    /// Value being copied; names the constant when `src` is `.remat`.
    vreg: ir.VReg,
};

pub const Input = struct {
    func: *const ir.IrFunction,
    block_order: []const ir.BlockId,
    env: *const Env,
    /// By vreg: whether this allocator places it. Anything beyond the end is
    /// undefined and ignored.
    candidates: []const bool,
    const_vals: *const std.AutoHashMap(ir.VReg, i64),
    /// Loop-nest depth by BlockId.
    block_depth: []const u8,
};

pub const Plan = struct {
    arena: std.heap.ArenaAllocator,
    edits: []const Edit,
    moves: []const Move,
    /// By vreg: the view before the first edit naming it.
    initial: []const View,
    /// By vreg: the one slot it ever occupies, or `none`. Other values can have
    /// the same one.
    slots: []const u32,
    slot_count: u32,
    used_regs: RegMask,
    /// Register each entry-block instruction defines, or `no_reg`.
    entry_defs: []const u8,

    pub fn deinit(self: *Plan) void {
        self.arena.deinit();
    }
};

pub fn plan(gpa: std.mem.Allocator, in: Input) !Plan {
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    var p = try Planner.init(arena.allocator(), in);
    try p.scan();
    try p.computeLiveness();
    try p.assignHomes();
    for (0..in.block_order.len) |oi| try p.walkBlock(@intCast(oi));
    try p.mergeSaves();
    return .{
        .arena = arena,
        .edits = p.edits.items,
        .moves = p.moves.items,
        .initial = p.initial,
        .slots = p.slot_of,
        .slot_count = p.slot_count,
        .used_regs = p.used_regs,
        .entry_defs = p.entry_defs,
    };
}

/// One value's accesses in one block.
const Rec = struct {
    vreg: ir.VReg,
    order: u32,
    /// Older record of the same vreg.
    prev: u32,
    /// Last read before any definition here, or `none`.
    exposed: u32 = none,
    first_def: u32 = none,
    /// Last access at or after `first_def`.
    last: u32 = none,
    accesses: u32 = 0,
    defs: u32 = 0,
    live_out: bool = false,
};

/// Slots within one block in which a value is live.
const Segment = struct { order: u32, from: u32, to: u32 };

/// Consecutive blocks, by block-order index, that a value lives all the way
/// through. Long-lived values span many blocks, but few runs of them.
const Run = struct { first: u32, last: u32 };

/// Part of a block in which a register is spoken for.
const Busy = struct { from: u32, to: u32, owner: u32, next: u32 };

const Global = struct {
    const Slice = struct { start: u32 = 0, end: u32 = 0 };

    vreg: ir.VReg,
    segments: Slice,
    runs: Slice = .{},
    benefit: f32 = 0,
    priority: f32 = 0,
};

const Planner = struct {
    a: std.mem.Allocator,
    in: Input,
    env: *const Env,
    allowed: RegMask,

    // By block-order index.
    inst_start: []u32,
    rec_start: []u32,
    has_succs: []bool,
    order_of: []u32, // by BlockId
    pred_start: []u32 = &.{},
    preds: []u32 = &.{},
    freq: []f32,

    // By instruction position.
    traits: []Traits,
    use_start: []u32,
    def_start: []u32,
    uses: std.ArrayList(ir.VReg) = .empty,
    defs: std.ArrayList(ir.VReg) = .empty,
    use_next: []u32 = &.{},
    def_next: []u32 = &.{},

    recs: std.ArrayList(Rec) = .empty,
    globals: std.ArrayList(Global) = .empty,
    segments: std.ArrayList(Segment) = .empty,
    runs: std.ArrayList(Run) = .empty,

    busy: std.ArrayList(Busy) = .empty,
    busy_head: []u32 = &.{},

    // By vreg.
    is_const: []bool,
    is_global: []bool,
    single_def: []bool,
    rec_of: []u32,
    home: []View,
    slot_of: []u32,
    slot_live: []bool,
    copy_target: []ir.VReg,
    loc: []u8,
    next_use: []u32,
    clean: []bool,
    /// Where a register-homed value with one definition is defined, and
    /// whether that definition also writes its slot.
    save_point: []SavePoint,
    /// Values with a register home that crosses calls in a single block.
    save_late: []bool,
    pinned: []u32,
    view: []View,
    initial: []View,

    // Walk state.
    owner: [32]u32 = @splat(none),
    home_out: [32]u32 = @splat(none),
    cursor: [32]u32 = @splat(none),
    free: RegMask,
    pos: u32 = 0,
    order: u32 = 0,
    block_end: u32 = 0,
    free_slots: std.ArrayList(u32) = .empty,
    /// By slot, for those from `assignSlots`.
    slot_use: std.ArrayList(SlotUse) = .empty,
    displaced: std.ArrayList(ir.VReg) = .empty,
    late: std.ArrayList(ir.VReg) = .empty,
    pending: std.ArrayList(PendingCopy) = .empty,

    edits: std.ArrayList(Edit) = .empty,
    /// Stores that belong earlier in `edits`.
    saves: std.ArrayList(Edit) = .empty,
    moves: std.ArrayList(Move) = .empty,
    slot_count: u32 = 0,
    used_regs: RegMask = 0,
    entry_defs: []u8 = &.{},

    const SavePoint = struct { pos: u32 = none, order: u32 = none, reg: u8 = no_reg, saved: bool = false };
    const PendingCopy = struct { dst: ir.VReg, src_vreg: ir.VReg, src: View, next: u32 };

    fn init(a: std.mem.Allocator, in: Input) !Planner {
        const n_blocks = in.block_order.len;
        const n_vregs = in.candidates.len;
        var n_insts: usize = 0;
        for (in.block_order) |b| n_insts += in.func.blocks.items[b].instructions.items.len;
        const allowed = in.env.callee_saved | in.env.call_clobbered;

        var self: Planner = .{
            .a = a,
            .in = in,
            .env = in.env,
            .allowed = allowed,
            .free = allowed,
            .inst_start = try a.alloc(u32, n_blocks + 1),
            .rec_start = try a.alloc(u32, n_blocks + 1),
            .has_succs = try filled(a, bool, n_blocks, false),
            .order_of = try filled(a, u32, in.func.blocks.items.len, none),
            .freq = try a.alloc(f32, n_blocks),
            .traits = try a.alloc(Traits, n_insts),
            .use_start = try a.alloc(u32, n_insts + 1),
            .def_start = try a.alloc(u32, n_insts + 1),
            .is_const = try filled(a, bool, n_vregs, false),
            .is_global = try filled(a, bool, n_vregs, false),
            .single_def = try filled(a, bool, n_vregs, false),
            .rec_of = try filled(a, u32, n_vregs, none),
            .home = try filled(a, View, n_vregs, .unset),
            .slot_of = try filled(a, u32, n_vregs, none),
            .slot_live = try filled(a, bool, n_vregs, false),
            .copy_target = try filled(a, ir.VReg, n_vregs, none),
            .loc = try filled(a, u8, n_vregs, no_reg),
            .next_use = try filled(a, u32, n_vregs, dead),
            .clean = try filled(a, bool, n_vregs, false),
            .save_point = try filled(a, SavePoint, n_vregs, .{}),
            .save_late = try filled(a, bool, n_vregs, false),
            .pinned = try filled(a, u32, n_vregs, 0),
            .view = try filled(a, View, n_vregs, .unset),
            .initial = try filled(a, View, n_vregs, .unset),
        };
        try self.uses.ensureTotalCapacity(a, n_insts * 2);
        try self.defs.ensureTotalCapacity(a, n_insts);
        try self.recs.ensureTotalCapacity(a, n_insts);
        try self.edits.ensureTotalCapacity(a, n_insts);
        if (n_blocks > 0) {
            const entry = in.func.blocks.items[in.block_order[0]].instructions.items.len;
            self.entry_defs = try filled(a, u8, entry, no_reg);
        }
        return self;
    }

    fn filled(a: std.mem.Allocator, comptime T: type, n: usize, value: T) ![]T {
        const s = try a.alloc(T, n);
        @memset(s, value);
        return s;
    }

    fn isCandidate(self: *const Planner, v: ir.VReg) bool {
        return v < self.in.candidates.len and self.in.candidates[v];
    }

    fn insts(self: *const Planner, oi: u32) []const ir.Inst {
        return self.in.func.blocks.items[self.in.block_order[oi]].instructions.items;
    }

    fn instAt(self: *const Planner, oi: u32, p: u32) ir.Inst {
        return self.insts(oi)[p - self.inst_start[oi]];
    }

    // ── Scan: accesses, constraints, control flow ───────────────────────

    const UseCtx = struct {
        self: *Planner,
        inst: ir.Inst,

        fn visit(ctx: *UseCtx, v: ir.VReg) anyerror!void {
            const s = ctx.self;
            if (!s.isCandidate(v)) return;
            if (s.is_const[v] and constraints.foldsConst(s.env, ctx.inst, v, s.in.const_vals.get(v).?)) return;
            try s.uses.append(s.a, v);
        }
    };

    fn scan(self: *Planner) !void {
        const a = self.a;
        const def_count = try filled(a, u8, self.in.candidates.len, 0);
        for (self.in.block_order, 0..) |b, oi| {
            self.order_of[b] = @intCast(oi);
            for (self.in.func.blocks.items[b].instructions.items) |inst| {
                if (inst.dest) |d| def_count[d] +|= 1;
                switch (inst.op) {
                    .iconst_32, .iconst_64 => if (inst.dest) |d| {
                        self.is_const[d] = self.in.candidates[d];
                    },
                    .parallel_copy => |pairs| for (pairs) |pair| {
                        def_count[pair.dst] +|= 1;
                    },
                    else => {},
                }
            }
        }
        for (self.is_const, self.single_def, def_count) |*c, *s, n| {
            s.* = n == 1;
            c.* = c.* and n == 1;
        }

        var edges: std.ArrayList([2]u32) = .empty;
        var p: u32 = 0;
        for (self.in.block_order, 0..) |b, order| {
            const oi: u32 = @intCast(order);
            self.inst_start[oi] = p;
            self.rec_start[oi] = @intCast(self.recs.items.len);
            // Eight loop levels saturate: beyond that only the order matters.
            self.freq[oi] = std.math.pow(f32, 10, @floatFromInt(@min(self.in.block_depth[b], 8)));
            const block = self.in.func.blocks.items[b].instructions.items;
            for (block, 0..) |inst, i| {
                self.use_start[p] = @intCast(self.uses.items.len);
                self.def_start[p] = @intCast(self.defs.items.len);
                var ctx: UseCtx = .{ .self = self, .inst = inst };
                try constraints.forEachUse(inst, &ctx, UseCtx.visit);
                for (self.uses.items[self.use_start[p]..]) |v| {
                    const r = try self.record(v, oi);
                    r.accesses += 1;
                    if (r.first_def == none) {
                        r.exposed = p;
                        self.is_global[v] = true;
                    } else r.last = p;
                }
                if (inst.dest) |d| try self.recordDef(d, oi, p);
                if (inst.op == .parallel_copy) {
                    for (inst.op.parallel_copy) |pair| try self.recordDef(pair.dst, oi, p);
                }
                self.traits[p] = constraints.traits(self.env, self.in.const_vals, inst);

                const succs_start = edges.items.len;
                switch (inst.op) {
                    .br => |t| try edges.append(a, .{ oi, t }),
                    .br_if => |t| {
                        try edges.append(a, .{ oi, t.then_block });
                        try edges.append(a, .{ oi, t.else_block });
                    },
                    .br_table => |t| {
                        for (t.targets) |target| try edges.append(a, .{ oi, target });
                        try edges.append(a, .{ oi, t.default });
                    },
                    else => {},
                }
                if (edges.items.len != succs_start) {
                    if (i + 1 != block.len) return error.BranchBeforeBlockEnd;
                    self.has_succs[oi] = true;
                }
                p += 1;
            }
        }
        const n_blocks = self.in.block_order.len;
        self.inst_start[n_blocks] = p;
        self.rec_start[n_blocks] = @intCast(self.recs.items.len);
        self.use_start[p] = @intCast(self.uses.items.len);
        self.def_start[p] = @intCast(self.defs.items.len);
        self.use_next = try a.alloc(u32, self.uses.items.len);
        self.def_next = try a.alloc(u32, self.defs.items.len);

        for (def_count, 0..) |n, v| {
            if (n > 1) self.is_global[v] = true;
        }

        self.pred_start = try filled(a, u32, n_blocks + 1, 0);
        for (edges.items) |e| {
            const to = self.order_of[e[1]];
            if (to != none) self.pred_start[to] += 1;
        }
        var total: u32 = 0;
        for (self.pred_start) |*s| {
            total += s.*;
            s.* = total;
        }
        self.preds = try a.alloc(u32, total);
        for (edges.items) |e| {
            const to = self.order_of[e[1]];
            if (to == none) continue;
            self.pred_start[to] -= 1;
            self.preds[self.pred_start[to]] = e[0];
        }
    }

    fn record(self: *Planner, v: ir.VReg, oi: u32) !*Rec {
        const prev = self.rec_of[v];
        if (prev != none) {
            if (self.recs.items[prev].order == oi) return &self.recs.items[prev];
            self.is_global[v] = true;
        }
        self.rec_of[v] = @intCast(self.recs.items.len);
        try self.recs.append(self.a, .{ .vreg = v, .order = oi, .prev = prev });
        return &self.recs.items[self.recs.items.len - 1];
    }

    fn recordDef(self: *Planner, v: ir.VReg, oi: u32, p: u32) !void {
        if (!self.isCandidate(v)) return;
        try self.defs.append(self.a, v);
        const r = try self.record(v, oi);
        r.accesses += 1;
        r.defs += 1;
        if (r.first_def == none) r.first_def = p;
        r.last = p;
    }

    // ── Liveness of values that cross blocks ────────────────────────────

    /// Per-variable backward path exploration: total work is proportional to
    /// the number of (value, block) pairs in which the value is live.
    fn computeLiveness(self: *Planner) !void {
        const a = self.a;
        const n_blocks = self.in.block_order.len;
        // The vreg each block was last seen for, by kind.
        const Marks = struct { in: u32 = none, out: u32 = none, rec: u32 = none, rec_at: u32 = none };
        const marks = try filled(a, Marks, n_blocks, .{});
        var stack: std.ArrayList(u32) = .empty;
        // Set of blocks the current vreg lives all the way through, and the
        // words of it in use.
        const spanned = try filled(a, u64, n_blocks / 64 + 1, 0);

        for (self.is_global, 0..) |g, idx| {
            if (!g) continue;
            const v: ir.VReg = @intCast(idx);
            var g_info: Global = .{ .vreg = v, .segments = .{ .start = @intCast(self.segments.items.len) } };
            var first_word: u32 = none;
            var last_word: u32 = 0;

            var i = self.rec_of[v];
            while (i != none) : (i = self.recs.items[i].prev) {
                const r = self.recs.items[i];
                marks[r.order].rec = v;
                marks[r.order].rec_at = i;
                if (r.exposed != none) {
                    marks[r.order].in = v;
                    try stack.append(a, r.order);
                }
            }
            while (stack.pop()) |b| {
                for (self.preds[self.pred_start[b]..self.pred_start[b + 1]]) |pred| {
                    const mark = &marks[pred];
                    if (mark.out == v) continue;
                    mark.out = v;
                    if (mark.rec == v) {
                        const r = &self.recs.items[mark.rec_at];
                        r.live_out = true;
                        if (r.first_def != none) continue;
                    }
                    // Live out and not defined here, so live in as well.
                    const word = pred / 64;
                    spanned[word] |= @as(u64, 1) << @intCast(pred % 64);
                    first_word = @min(first_word, word);
                    last_word = @max(last_word, word);
                    if (mark.in == v) continue;
                    mark.in = v;
                    try stack.append(a, pred);
                }
            }

            var size: u32 = 8;
            i = self.rec_of[v];
            while (i != none) : (i = self.recs.items[i].prev) {
                const r = self.recs.items[i];
                g_info.benefit += self.freq[r.order] * @as(f32, @floatFromInt(r.accesses));
                const end = 4 * self.inst_start[r.order + 1];
                if (r.exposed != none and (r.first_def != none or !r.live_out)) try self.segments.append(a, .{
                    .order = r.order,
                    .from = 4 * self.inst_start[r.order],
                    .to = self.readEnd(r.order, r.exposed, v),
                });
                if (r.first_def != none) try self.segments.append(a, .{
                    .order = r.order,
                    .from = 4 * r.first_def + 2,
                    .to = if (r.live_out) end else @max(4 * r.first_def + 3, self.readEnd(r.order, r.last, v)),
                });
            }
            for (self.segments.items[g_info.segments.start..]) |s| size += (s.to - s.from) / 4;
            g_info.runs.start = @intCast(self.runs.items.len);
            var word = first_word;
            while (word <= last_word) : (word += 1) {
                var bits = spanned[word];
                spanned[word] = 0;
                while (bits != 0) {
                    const shift: u6 = @intCast(@ctz(bits));
                    const len: u32 = @ctz(~(bits >> shift));
                    // Adding the lowest bit carries through its whole run.
                    bits &= bits +% (@as(u64, 1) << shift);
                    const first = 64 * word + shift;
                    size += self.inst_start[first + len] - self.inst_start[first];
                    const count = self.runs.items.len;
                    if (count > g_info.runs.start and self.runs.items[count - 1].last + 1 == first) {
                        self.runs.items[count - 1].last += len;
                    } else try self.runs.append(a, .{ .first = first, .last = first + len - 1 });
                }
            }
            g_info.runs.end = @intCast(self.runs.items.len);
            // Rematerializing a constant costs one uop and no latency.
            if (self.is_const[v]) g_info.benefit *= 0.4;
            g_info.segments.end = @intCast(self.segments.items.len);
            g_info.priority = g_info.benefit / @as(f32, @floatFromInt(size));
            try self.globals.append(a, g_info);
        }
    }

    fn readEnd(self: *const Planner, oi: u32, p: u32, v: ir.VReg) u32 {
        const late = constraints.isLate(self.traits[p], self.instAt(oi, p), v);
        return 4 * p + @as(u32, if (late) 3 else 1);
    }

    // ── Homes ───────────────────────────────────────────────────────────

    fn headIndex(self: *const Planner, r: u8, oi: u32) usize {
        return @as(usize, r) * self.in.block_order.len + oi;
    }

    const Conflict = struct {
        /// Taken by another value, or destroyed in a bank that does not split
        /// homes at calls.
        blocked: bool = false,
        /// Times an instruction on the way destroys the register, by block, and
        /// the cost of saving and restoring it there.
        crossed: u32 = 0,
        cost: f32 = 0,
    };

    fn conflict(self: *const Planner, r: u8, runs: []const Run, segs: []const Segment) Conflict {
        var result: Conflict = .{};
        for (runs) |run| {
            const heads = self.busy_head[self.headIndex(r, run.first) .. self.headIndex(r, run.last) + 1];
            if (std.mem.allEqual(u32, heads, none)) continue;
            for (heads, run.first..) |head, order| {
                self.addConflict(&result, head, .{ .order = @intCast(order), .from = 0, .to = none });
                if (result.blocked) return result;
            }
        }
        for (segs) |s| {
            self.addConflict(&result, self.busy_head[self.headIndex(r, s.order)], s);
            if (result.blocked) return result;
        }
        return result;
    }

    fn addConflict(self: *const Planner, result: *Conflict, head: u32, s: Segment) void {
        var crossed = false;
        var i = head;
        while (i != none) {
            const b = self.busy.items[i];
            if (b.from >= s.to) break;
            if (b.to > s.from) {
                if (b.owner != none or !self.env.split_homes_at_calls) {
                    result.blocked = true;
                    return;
                }
                crossed = true;
            }
            i = b.next;
        }
        if (!crossed) return;
        result.crossed += 1;
        result.cost += 2 * self.freq[s.order];
    }

    fn occupyHome(self: *Planner, r: u8, oi: u32, from: u32, to: u32, who: u32) !void {
        const idx: u32 = @intCast(self.busy.items.len);
        var link = &self.busy_head[self.headIndex(r, oi)];
        while (link.* != none and self.busy.items[link.*].from <= from) link = &self.busy.items[link.*].next;
        const next = link.*;
        link.* = idx;
        try self.busy.append(self.a, .{ .from = from, .to = to, .owner = who, .next = next });
    }

    fn assignHomes(self: *Planner) !void {
        const a = self.a;
        const n_blocks: u32 = @intCast(self.in.block_order.len);
        const n_regs: u8 = @intCast(self.env.regs.len);
        self.busy_head = try filled(a, u32, @as(usize, n_regs) * n_blocks, none);

        // Registers the instructions themselves destroy. Walk backwards so
        // each insertion lands at the head of its sorted list.
        var oi = n_blocks;
        while (oi > 0) {
            oi -= 1;
            var p = self.inst_start[oi + 1];
            while (p > self.inst_start[oi]) {
                p -= 1;
                const t = self.traits[p];
                var m = t.clobber & self.allowed & ~t.scratch;
                while (m != 0) : (m &= m - 1) try self.occupyHome(@intCast(@ctz(m)), oi, 4 * p + 1, 4 * p + 2, none);
                m = t.scratch & self.allowed;
                while (m != 0) : (m &= m - 1) try self.occupyHome(@intCast(@ctz(m)), oi, 4 * p, 4 * p + 3, none);
            }
        }

        var demand = try self.localDemand();

        std.mem.sort(Global, self.globals.items, {}, struct {
            fn before(_: void, x: Global, y: Global) bool {
                if (x.priority != y.priority) return x.priority > y.priority;
                return x.vreg < y.vreg;
            }
        }.before);

        const affinity = try self.copyAffinities();
        for (self.globals.items) |g| {
            const segs = self.segments.items[g.segments.start..g.segments.end];
            const runs = self.runs.items[g.runs.start..g.runs.end];
            // A register home in a block that has no register to spare is
            // evicted and restored each time the block runs.
            var penalty: f32 = 0;
            for (runs) |run| for (run.first..run.last + 1) |o| {
                if (demand.peak[o] >= demand.capacity[o]) penalty += 2 * self.freq[o];
            };
            if (g.benefit > penalty) {
                if (self.pickHome(g, runs, segs, affinity.of(g.vreg))) |r| {
                    self.home[g.vreg] = .{ .reg = r };
                    self.used_regs |= bit(r);
                    for (segs) |s| {
                        try self.occupyHome(r, s.order, s.from, s.to, g.vreg);
                        demand.add(s.order, s.from / 4, (s.to + 3) / 4);
                    }
                    for (runs) |run| for (run.first..run.last + 1) |order| {
                        const from = self.inst_start[order];
                        const to = self.inst_start[order + 1];
                        if (from == to) continue;
                        try self.occupyHome(r, @intCast(order), 4 * from, 4 * to, g.vreg);
                        demand.add(order, from, to);
                    };
                }
            }
            if (self.home[g.vreg] == .unset) {
                if (self.is_const[g.vreg]) {
                    self.home[g.vreg] = .remat;
                } else {
                    // Which one is up to `assignSlots`.
                    self.home[g.vreg] = .{ .slot = none };
                    self.clean[g.vreg] = true;
                }
            }
            self.view[g.vreg] = self.home[g.vreg];
            self.initial[g.vreg] = self.home[g.vreg];
        }
        try self.assignSlots(affinity);
        for (self.is_const, self.is_global, 0..) |c, g, v| {
            if (!c or g) continue;
            self.home[v] = .remat;
            self.view[v] = .remat;
            self.initial[v] = .remat;
        }
    }

    fn newSlot(self: *Planner) u32 {
        self.slot_count += 1;
        return self.slot_count - 1;
    }

    /// Gives the values that live in memory their slots. Values that are copied
    /// into each other get the same one if they are never needed at the same
    /// time: then nothing is left of the copy. After phi lowering that joins
    /// most of what used to be one local.
    fn assignSlots(self: *Planner, affinity: Affinity) !void {
        const Item = struct {
            global: u32,
            from: u32,

            fn before(_: void, x: @This(), y: @This()) bool {
                return if (x.from != y.from) x.from < y.from else x.global < y.global;
            }
        };
        var items: std.ArrayList(Item) = .empty;
        for (self.globals.items, 0..) |g, i| {
            if (self.home[g.vreg] != .slot) continue;
            var from: u32 = none;
            for (self.segments.items[g.segments.start..g.segments.end]) |s| from = @min(from, s.from);
            try items.append(self.a, .{ .global = @intCast(i), .from = from });
        }
        // In program order, a value meets the ones it is copied from.
        std.mem.sort(Item, items.items, {}, Item.before);

        var lifetime: std.ArrayList(Interval) = .empty;
        for (items.items) |item| {
            const g = self.globals.items[item.global];
            try self.collectLifetime(g, &lifetime);
            const slot = self.relatedSlot(affinity.of(g.vreg), lifetime.items) orelse blk: {
                try self.slot_use.append(self.a, .{});
                break :blk self.newSlot();
            };
            try self.slot_use.items[slot].add(self.a, lifetime.items);
            self.slot_of[g.vreg] = slot;
            self.home[g.vreg] = .{ .slot = slot };
            self.view[g.vreg] = self.home[g.vreg];
            self.initial[g.vreg] = self.home[g.vreg];
        }
    }

    /// When `g` needs a slot of its own, in order.
    fn collectLifetime(self: *Planner, g: Global, out: *std.ArrayList(Interval)) !void {
        out.clearRetainingCapacity();
        for (self.segments.items[g.segments.start..g.segments.end]) |s| {
            // A slot is written while other operands may still be read.
            const read = s.to % 4 == 1 and !constraints.readsBeforeWriting(self.env, self.instAt(s.order, s.to / 4));
            try out.append(self.a, .{ .from = s.from, .to = if (read) s.to + 2 else s.to });
        }
        for (self.runs.items[g.runs.start..g.runs.end]) |r| {
            const i: Interval = .{ .from = 4 * self.inst_start[r.first], .to = 4 * self.inst_start[r.last + 1] };
            if (i.from != i.to) try out.append(self.a, i);
        }
        std.mem.sort(Interval, out.items, {}, Interval.before);
    }

    /// The slot of the related value with the most frequent copy that is free
    /// during `lifetime`.
    fn relatedSlot(self: *const Planner, related: []const Affinity.Edge, lifetime: []const Interval) ?u32 {
        var best: ?u32 = null;
        var best_weight: f32 = 0;
        // Bounds the work for a value with many different partners.
        var refused: [4]u32 = @splat(none);
        var n_refused: usize = 0;
        for (related) |e| {
            const slot = self.slot_of[e.other];
            if (slot == none or e.weight <= best_weight) continue;
            if (std.mem.indexOfScalar(u32, refused[0..n_refused], slot) != null) continue;
            if (self.slot_use.items[slot].fits(lifetime)) {
                best = slot;
                best_weight = e.weight;
            } else {
                if (n_refused == refused.len) break;
                refused[n_refused] = slot;
                n_refused += 1;
            }
        }
        return best;
    }

    fn pickHome(self: *Planner, g: Global, runs: []const Run, segs: []const Segment, related: []const Affinity.Edge) ?u8 {
        var best: ?u8 = null;
        var best_score: f32 = 0;
        // The same among registers destroyed on the way.
        var split: ?u8 = null;
        var split_score: f32 = 0;
        var split_once = false;
        var m = self.allowed;
        while (m != 0) : (m &= m - 1) {
            const r: u8 = @intCast(@ctz(m));
            const callee_saved = self.env.callee_saved & bit(r) != 0;
            const fresh = callee_saved and self.used_regs & bit(r) == 0;
            // The first use of a callee-saved register adds a push and a pop.
            if (fresh and g.benefit <= 2) continue;
            var score: f32 = if (fresh) 1 else if (callee_saved) 1.2 else 1.5;
            for (related) |e| {
                const h = self.home[e.other];
                if (h == .reg and h.reg == r) score += e.weight;
            }
            if (score <= best_score) continue;
            const c = self.conflict(r, runs, segs);
            if (c.blocked) continue;
            if (c.crossed > 0) {
                if (score <= split_score or g.benefit <= c.cost) continue;
                split = r;
                split_score = score;
                split_once = c.crossed == 1;
                continue;
            }
            best = r;
            best_score = score;
        }
        self.save_late[g.vreg] = best == null and split_once;
        return best orelse split;
    }

    const Affinity = struct {
        const Edge = struct { from: ir.VReg, other: ir.VReg, weight: f32 };
        edges: []Edge,

        fn of(self: Affinity, v: ir.VReg) []const Edge {
            const start = std.sort.lowerBound(Edge, self.edges, v, struct {
                fn cmp(key: ir.VReg, e: Edge) std.math.Order {
                    return std.math.order(key, e.from);
                }
            }.cmp);
            var end = start;
            while (end < self.edges.len and self.edges[end].from == v) end += 1;
            return self.edges[start..end];
        }
    };

    /// Pairs of block-crossing values related by a parallel copy.
    fn copyAffinities(self: *Planner) !Affinity {
        var edges: std.ArrayList(Affinity.Edge) = .empty;
        for (0..self.in.block_order.len) |oi| {
            for (self.insts(@intCast(oi))) |inst| {
                if (inst.op != .parallel_copy) continue;
                for (inst.op.parallel_copy) |pair| {
                    if (pair.dst == pair.src) continue;
                    if (!self.isCandidate(pair.src) or !self.is_global[pair.dst] or !self.is_global[pair.src]) continue;
                    const w = self.freq[oi];
                    try edges.append(self.a, .{ .from = pair.dst, .other = pair.src, .weight = w });
                    try edges.append(self.a, .{ .from = pair.src, .other = pair.dst, .weight = w });
                }
            }
        }
        std.mem.sort(Affinity.Edge, edges.items, {}, struct {
            fn before(_: void, x: Affinity.Edge, y: Affinity.Edge) bool {
                return x.from < y.from;
            }
        }.before);
        return .{ .edges = edges.items };
    }

    /// Values wanting a register at each instruction: block-local ones plus
    /// those already given a register home.
    const Demand = struct {
        level: []u32,
        /// By block-order index: the highest `level` in the block.
        peak: []u32,
        /// By block-order index: registers no instruction in the block needs
        /// as scratch. The others cannot hold a value all the way through.
        capacity: []u32,

        /// One more value during instructions `from..to` of block `order`.
        fn add(self: *Demand, order: usize, from: u32, to: u32) void {
            var peak = self.peak[order];
            for (self.level[from..to]) |*l| {
                l.* += 1;
                peak = @max(peak, l.*);
            }
            self.peak[order] = peak;
        }
    };

    fn localDemand(self: *Planner) !Demand {
        const n_blocks = self.in.block_order.len;
        const result: Demand = .{
            .level = try self.a.alloc(u32, self.traits.len),
            .peak = try filled(self.a, u32, n_blocks, 0),
            .capacity = try self.a.alloc(u32, n_blocks),
        };
        const delta = try filled(self.a, i32, self.traits.len + 2, 0);
        // Every rise has a matching fall, possibly at the start of the next
        // block, so the running sum carries across blocks.
        var live: i32 = 0;
        for (0..n_blocks) |oi| {
            for (self.recs.items[self.rec_start[oi]..self.rec_start[oi + 1]]) |r| {
                if (self.is_global[r.vreg] or self.is_const[r.vreg]) continue;
                // A result only fits in the register of an operand it kills
                // if that operand is not read late.
                const end = self.readEnd(@intCast(oi), r.last, r.vreg);
                const early = r.last != r.first_def and end == 4 * r.last + 1;
                delta[r.first_def] += 1;
                delta[if (early) r.last else r.last + 1] -= 1;
            }
            var scratch: RegMask = 0;
            for (self.inst_start[oi]..self.inst_start[oi + 1]) |p| {
                scratch |= self.traits[p].scratch;
                live += delta[p];
                result.level[p] = @intCast(live);
                result.peak[oi] = @max(result.peak[oi], result.level[p]);
            }
            result.capacity[oi] = @popCount(self.allowed & ~scratch);
        }
        return result;
    }

    // ── Block walk ──────────────────────────────────────────────────────

    /// Views are only kept accurate up to a value's last read in the block;
    /// after that they are stale until the next block restores them.
    fn setView(self: *Planner, v: ir.VReg, new: View, seq: u32) !void {
        if (self.view[v].eql(new)) return;
        if (self.view[v] == .unset) {
            self.initial[v] = new;
        } else {
            try self.edits.append(self.a, .{ .seq = seq, .vreg = v, .op = .{ .view = new } });
        }
        self.view[v] = new;
        if (self.is_global[v] and !new.eql(self.home[v])) try self.displaced.append(self.a, v);
    }

    /// Where `v` lives when it is not in a register.
    fn memoryView(self: *const Planner, v: ir.VReg) View {
        return if (self.is_const[v]) .remat else .{ .slot = self.slot_of[v] };
    }

    fn homedInReg(self: *const Planner, v: ir.VReg) bool {
        return self.home[v] == .reg;
    }

    fn occupy(self: *Planner, r: u8, v: ir.VReg) void {
        std.debug.assert(self.free & bit(r) != 0);
        self.free &= ~bit(r);
        self.used_regs |= bit(r);
        self.owner[r] = v;
        self.loc[v] = r;
    }

    fn vacate(self: *Planner, v: ir.VReg) void {
        const r = self.loc[v];
        self.free |= bit(r);
        self.owner[r] = none;
        self.loc[v] = no_reg;
    }

    /// Whether `v`'s register still matters after its latest use.
    fn needsReg(self: *const Planner, v: ir.VReg) bool {
        return switch (self.next_use[v]) {
            dead => false,
            at_exit => self.homedInReg(v) or !(self.clean[v] or self.is_const[v]),
            else => true,
        };
    }

    /// First slot at or after `from` at which register `r` is claimed by a
    /// home other than `v`'s or destroyed by an instruction.
    fn nextBusy(self: *Planner, r: u8, v: ir.VReg, from: u32) u32 {
        while (self.cursor[r] != none and self.busy.items[self.cursor[r]].from < 4 * self.pos) {
            self.cursor[r] = self.busy.items[self.cursor[r]].next;
        }
        var i = self.cursor[r];
        while (i != none) {
            const b = self.busy.items[i];
            if (b.from >= from and b.owner != v) return b.from;
            i = b.next;
        }
        return none;
    }

    /// Slot up to which `v` wants to stay in a register.
    fn wantedUntil(self: *const Planner, v: ir.VReg) u32 {
        const r = self.recs.items[self.rec_of[v]];
        if (r.live_out and self.homedInReg(v)) return 4 * self.block_end;
        const last = if (r.first_def != none and r.first_def <= self.pos) r.last else r.exposed;
        return 4 * last + 1;
    }

    const Choice = struct { avoid: RegMask = 0, hint: ?u8 = null, new_callee_saved: bool = true };

    fn chooseFree(self: *Planner, v: ir.VReg, until: u32, c: Choice) ?u8 {
        var best: ?u8 = null;
        var best_score: i64 = std.math.minInt(i64);
        var m = self.free & ~c.avoid;
        while (m != 0) : (m &= m - 1) {
            const r: u8 = @intCast(@ctz(m));
            const fresh = self.env.callee_saved & bit(r) != 0 and self.used_regs & bit(r) == 0;
            if (fresh and !c.new_callee_saved) continue;
            const free_until = self.nextBusy(r, v, 4 * self.pos + 2);
            var score: i64 = undefined;
            if (free_until >= until) {
                // Tightest fit, so long gaps stay available.
                score = (1 << 20) - @as(i64, @min(free_until - until, 1 << 14));
                if (c.hint == r) score += 1 << 19;
            } else {
                score = @min(free_until - 4 * self.pos, 1 << 16);
            }
            if (fresh) score -= 1 << 17;
            if (score > best_score) {
                best = r;
                best_score = score;
            }
        }
        return best;
    }

    /// Frees the register whose value is needed furthest in the future, if
    /// that is later than `next`.
    fn evictFor(self: *Planner, v: ir.VReg, next: u32, avoid: RegMask) !?u8 {
        const wanted = (if (next >= at_exit) self.block_end else next) - self.pos;
        var best: ?u8 = null;
        var best_score: u32 = 0;
        var m = self.allowed & ~self.free & ~avoid;
        while (m != 0) : (m &= m - 1) {
            const r: u8 = @intCast(@ctz(m));
            const w = self.owner[r];
            if (self.pinned[w] == self.pos + 1) continue;
            if (self.nextBusy(r, v, 4 * self.pos + 2) < 4 * (self.pos + wanted)) continue;
            const distance = (if (self.next_use[w] >= at_exit) self.block_end else self.next_use[w]) - self.pos;
            const score = if (self.is_const[w])
                4 * distance + 4
            else if (distance <= wanted)
                continue
            else if (self.clean[w]) 2 * distance else distance;
            if (score > best_score) {
                best = r;
                best_score = score;
            }
        }
        if (best) |r| try self.evict(self.owner[r]);
        return best;
    }

    /// Moves `v` out of its register into memory before the current
    /// instruction.
    fn evict(self: *Planner, v: ir.VReg) !void {
        const seq = 2 * self.pos;
        if (!self.is_const[v] and !self.clean[v]) {
            self.acquireSlot(v, .before);
            const save = &self.save_point[v];
            const defined = if (save.pos != none) self.freq[save.order] else 0;
            const here = self.freq[self.order];
            // With only one block to save it in, this one may be skipped on
            // paths that reach the definition.
            if (save.pos != none and (defined < here or (defined == here and !self.save_late[v]))) {
                // Saving once where it is defined covers every eviction.
                save.saved = true;
                try self.saves.append(self.a, .{ .seq = 2 * save.pos + 1, .vreg = v, .op = .{
                    .store = .{ .reg = save.reg, .slot = self.slot_of[v] },
                } });
            } else try self.edits.append(self.a, .{ .seq = seq, .vreg = v, .op = .{
                .store = .{ .reg = self.loc[v], .slot = self.slot_of[v] },
            } });
            self.clean[v] = true;
        }
        self.vacate(v);
        try self.setView(v, self.memoryView(v), seq);
    }

    /// `written` says when the slot is first stored to relative to the current
    /// instruction reading its operands.
    fn acquireSlot(self: *Planner, v: ir.VReg, written: enum { before, after }) void {
        if (self.slot_of[v] != none) return;
        if (self.is_global[v]) {
            self.slot_of[v] = self.newSlot();
            return;
        }
        // A value about to be copied into a slot-homed value can wait in that
        // slot, provided nothing needs the slot until the copy.
        const target = self.copy_target[v];
        if (target != none and self.home[target] == .slot) {
            const wait: Interval = .{
                .from = 4 * self.pos + @as(u32, if (written == .after) 3 else 0),
                .to = 4 * (self.block_end - 2) + 2,
            };
            if (self.slot_use.items[self.slot_of[target]].fits(&.{wait})) {
                self.slot_of[v] = self.slot_of[target];
                return;
            }
        }
        self.slot_of[v] = self.free_slots.pop() orelse self.newSlot();
        self.slot_live[v] = true;
    }

    /// Gets `v` out of a register the current instruction destroys.
    fn relocate(self: *Planner, v: ir.VReg, avoid: RegMask) !void {
        const seq = 2 * self.pos;
        const src = self.loc[v];
        const next = self.next_use[v];
        if (!self.is_const[v]) {
            const cheap_reload = self.clean[v];
            const until = if (next == dead) 4 * self.pos + 1 else if (next == at_exit) 4 * self.block_end else 4 * next + 1;
            if (self.chooseFree(v, until, .{ .avoid = avoid, .new_callee_saved = !cheap_reload })) |r| {
                if (self.nextBusy(r, v, 4 * self.pos + 2) >= until) {
                    self.vacate(v);
                    self.occupy(r, v);
                    try self.edits.append(self.a, .{ .seq = seq, .vreg = v, .op = .{ .move = .{ .dst = r, .src = src } } });
                    try self.setView(v, .{ .reg = r }, seq);
                    return;
                }
            }
        }
        try self.evict(v);
    }

    fn walkBlock(self: *Planner, oi: u32) !void {
        const lo = self.inst_start[oi];
        const hi = self.inst_start[oi + 1];
        if (lo == hi) return;
        self.pos = lo;
        self.order = oi;
        self.block_end = hi;

        // Map-only, so it can ride behind the previous block's terminator.
        for (self.displaced.items) |v| try self.setView(v, self.home[v], 2 * lo - 1);
        self.displaced.clearRetainingCapacity();

        const block = self.insts(oi);
        const recs = self.recs.items[self.rec_start[oi]..self.rec_start[oi + 1]];
        for (recs, self.rec_start[oi]..) |r, i| {
            self.rec_of[r.vreg] = @intCast(i);
            self.next_use[r.vreg] = if (r.live_out) at_exit else dead;
        }
        var p = hi;
        while (p > lo) {
            p -= 1;
            for (self.def_start[p]..self.def_start[p + 1]) |k| {
                const v = self.defs.items[k];
                self.def_next[k] = self.next_use[v];
                self.next_use[v] = dead;
            }
            for (self.use_start[p]..self.use_start[p + 1]) |k| self.use_next[k] = self.next_use[self.uses.items[k]];
            for (self.uses.items[self.use_start[p]..self.use_start[p + 1]]) |v| self.next_use[v] = p;
        }

        for (0..self.env.regs.len) |reg| {
            const r: u8 = @intCast(reg);
            self.home_out[r] = none;
            self.cursor[r] = self.busy_head[self.headIndex(r, oi)];
            var i = self.cursor[r];
            while (i != none) : (i = self.busy.items[i].next) {
                const b = self.busy.items[i];
                if (b.owner == none) continue;
                if (b.from == 4 * lo) {
                    self.occupy(r, b.owner);
                    self.clean[b.owner] = self.save_point[b.owner].saved;
                    const rec = self.rec_of[b.owner];
                    if (rec == none or self.recs.items[rec].order != oi) self.next_use[b.owner] = at_exit;
                }
                if (b.to == 4 * hi) self.home_out[r] = b.owner;
            }
        }

        const joins = self.has_succs[oi];
        const final_copy = if (joins and block.len >= 2 and block[block.len - 2].op == .parallel_copy) hi - 2 else none;
        if (final_copy != none) {
            for (block[block.len - 2].op.parallel_copy) |pair| {
                if (!self.isCandidate(pair.src) or !self.isCandidate(pair.dst)) continue;
                if (self.is_global[pair.src] or self.is_const[pair.src]) continue;
                if (self.copy_target[pair.src] == none) self.copy_target[pair.src] = pair.dst;
            }
        }

        for (block, lo..) |inst, i| {
            self.pos = @intCast(i);
            if (joins and self.pos == hi - 1 and final_copy == none) try self.settle(&.{});
            if (inst.op == .parallel_copy) {
                try self.stepCopies(inst.op.parallel_copy, self.pos == final_copy);
            } else {
                try self.step(oi, inst);
            }
        }

        for (&self.owner) |*o| {
            if (o.* != none) self.loc[o.*] = no_reg;
            o.* = none;
        }
        self.free = self.allowed;
        for (recs) |r| if (self.is_global[r.vreg]) {
            self.clean[r.vreg] = self.home[r.vreg] == .slot or self.save_point[r.vreg].saved;
        };
    }

    fn step(self: *Planner, oi: u32, inst: ir.Inst) !void {
        const p = self.pos;
        const t = self.traits[p];
        const uses = self.uses.items[self.use_start[p]..self.use_start[p + 1]];
        for (uses, self.use_start[p]..) |v, k| {
            self.pinned[v] = p + 1;
            self.next_use[v] = self.use_next[k];
        }

        var m = t.scratch & self.allowed & ~self.free;
        while (m != 0) : (m &= m - 1) try self.relocate(self.owner[@ctz(m)], t.scratch | t.clobber);
        m = t.clobber & self.allowed & ~self.free;
        while (m != 0) : (m &= m - 1) {
            const v = self.owner[@ctz(m)];
            if (self.needsReg(v)) try self.relocate(v, t.scratch | t.clobber);
        }

        if (p + 1 != self.block_end) for (uses) |v| {
            if (self.loc[v] != no_reg or self.next_use[v] >= at_exit) continue;
            try self.reload(v, t.scratch | t.clobber);
        };

        for (uses) |v| {
            if (self.loc[v] == no_reg or self.needsReg(v)) continue;
            if (constraints.isLate(t, inst, v)) try self.late.append(self.a, v) else self.vacate(v);
        }

        if (inst.dest) |d| if (self.isCandidate(d)) try self.define(oi, inst, d, t);

        for (self.late.items) |v| if (self.loc[v] != no_reg and v != inst.dest) self.vacate(v);
        self.late.clearRetainingCapacity();
        try self.recycleSlots(uses);
    }

    /// Brings an operand that will be needed again into a register.
    fn reload(self: *Planner, v: ir.VReg, avoid: RegMask) !void {
        const seq = 2 * self.pos;
        const next = self.next_use[v];
        if (self.is_const[v]) {
            const r = self.chooseFree(v, self.wantedUntil(v), .{ .avoid = avoid, .new_callee_saved = false }) orelse return;
            if (self.nextBusy(r, v, 4 * self.pos + 2) < 4 * next) return;
            self.occupy(r, v);
            try self.edits.append(self.a, .{ .seq = seq, .vreg = v, .op = .{ .remat = r } });
            return self.setView(v, .{ .reg = r }, seq);
        }
        const hint = if (self.env.split_homes_at_calls and self.homedInReg(v)) self.home[v].reg else null;
        var choice = self.chooseFree(v, self.wantedUntil(v), .{ .avoid = avoid, .hint = hint, .new_callee_saved = false });
        if (choice) |r| if (self.nextBusy(r, v, 4 * self.pos + 2) < 4 * next) {
            choice = null;
        };
        const r = choice orelse (try self.evictFor(v, next, avoid)) orelse return;
        self.occupy(r, v);
        try self.edits.append(self.a, .{ .seq = seq, .vreg = v, .op = .{ .load = .{ .reg = r, .slot = self.slot_of[v] } } });
        try self.setView(v, .{ .reg = r }, seq);
    }

    fn define(self: *Planner, oi: u32, inst: ir.Inst, d: ir.VReg, t: Traits) !void {
        const p = self.pos;
        const seq = 2 * p;
        if (self.loc[d] != no_reg) self.vacate(d);
        self.next_use[d] = self.def_next[self.def_start[p]];
        const next = self.next_use[d];
        self.clean[d] = false;

        const wants_reg = next < at_exit or (next == at_exit and self.home[d] != .remat);
        if (!wants_reg) return self.setView(d, if (self.is_const[d]) .remat else .none, seq);

        // The emitters look operands and result up in one map, so a value
        // that redefines itself stays where it is.
        if (self.pinned[d] == p + 1) {
            if (self.view[d] == .reg) {
                self.occupy(self.view[d].reg, d);
                if (self.home[d] == .slot) try self.storeHome(d);
            } else self.clean[d] = true;
            return;
        }

        const until = self.wantedUntil(d);
        var choice = self.chooseFree(d, until, .{
            .avoid = t.scratch,
            .hint = self.destHint(oi, inst, d, t),
            .new_callee_saved = !self.is_const[d],
        });
        if (choice) |r| if (self.is_const[d] and self.nextBusy(r, d, 4 * p + 2) < until) {
            choice = null;
        };
        if (choice == null and !self.is_const[d] and (next < at_exit or self.homedInReg(d))) {
            choice = try self.evictFor(d, next, t.scratch);
        }
        const r = choice orelse {
            if (self.is_const[d]) return self.setView(d, .remat, seq);
            self.acquireSlot(d, if (t.late == .none) .after else .before);
            self.clean[d] = true;
            if (self.single_def[d]) self.save_point[d].saved = true;
            return self.setView(d, .{ .slot = self.slot_of[d] }, seq);
        };
        self.occupy(r, d);
        if (oi == 0) self.entry_defs[p] = r;
        try self.setView(d, .{ .reg = r }, seq);
        if (self.home[d] == .slot) try self.storeHome(d);
        if (self.homedInReg(d) and self.single_def[d]) self.save_point[d] = .{ .pos = p, .order = oi, .reg = r };
    }

    /// A slot-homed value is written through, so it is home at the block end
    /// no matter what happens to its register.
    fn storeHome(self: *Planner, d: ir.VReg) !void {
        try self.edits.append(self.a, .{ .seq = 2 * self.pos + 1, .vreg = d, .op = .{
            .store = .{ .reg = self.loc[d], .slot = self.slot_of[d] },
        } });
        self.clean[d] = true;
        if (self.next_use[d] == at_exit) self.vacate(d);
    }

    fn destHint(self: *const Planner, oi: u32, inst: ir.Inst, d: ir.VReg, t: Traits) ?u8 {
        if (self.home[d] == .reg) return self.home[d].reg;
        if (!self.is_global[d] and self.copy_target[d] != none) {
            const h = self.home[self.copy_target[d]];
            if (h == .reg) return h.reg;
        }
        // A parameter in the register of another one, on its way to a call for
        // instance, would send that one through the frame.
        if (oi == 0 and inst.op == .local_get and inst.op.local_get < constraints.max_arg_regs) {
            if (self.env.arg_regs[inst.op.local_get]) |r| return r;
        }
        const next = self.next_use[d];
        if (next < at_exit) {
            if (constraints.argHint(self.env, self.instAt(oi, next), d)) |r| return r;
        }
        for (constraints.reuseCandidates(t, inst)) |c| {
            const v = c orelse continue;
            // `loc` is already cleared for a dying operand; its view is not.
            if (self.isCandidate(v) and self.loc[v] == no_reg and self.view[v] == .reg) return self.view[v].reg;
        }
        return null;
    }

    /// Runs after the result is placed, so a result never shares the slot of
    /// an operand the emitter may still be reading.
    fn recycleSlots(self: *Planner, uses: []const ir.VReg) !void {
        for (uses) |v| {
            if (self.next_use[v] != dead or !self.slot_live[v]) continue;
            self.slot_live[v] = false;
            try self.free_slots.append(self.a, self.slot_of[v]);
        }
    }

    fn stepCopies(self: *Planner, pairs: []const ir.Inst.ParallelCopy, final: bool) !void {
        const p = self.pos;
        const seq = 2 * p;
        const uses = self.uses.items[self.use_start[p]..self.use_start[p + 1]];
        self.pending.clearRetainingCapacity();
        var dk = self.def_start[p];
        for (pairs) |pair| {
            if (!self.isCandidate(pair.dst)) continue;
            const next = self.def_next[dk];
            dk += 1;
            const src: View = if (self.isCandidate(pair.src) and self.loc[pair.src] != no_reg)
                .{ .reg = self.loc[pair.src] }
            else if (self.in.const_vals.contains(pair.src))
                .remat
            else if (self.isCandidate(pair.src))
                .{ .slot = self.slot_of[pair.src] }
            else
                continue;
            if (next != dead) try self.pending.append(self.a, .{ .dst = pair.dst, .src_vreg = pair.src, .src = src, .next = next });
        }

        for (uses, self.use_start[p]..) |v, k| {
            self.pinned[v] = p + 1;
            self.next_use[v] = self.use_next[k];
        }
        for (uses) |v| if (self.loc[v] != no_reg and !self.needsReg(v)) self.vacate(v);

        if (final) {
            try self.settle(self.pending.items);
        } else {
            const start = self.moves.items.len;
            for (self.pending.items) |c| {
                const d = c.dst;
                if (self.loc[d] != no_reg) self.vacate(d);
                self.next_use[d] = c.next;
                self.clean[d] = false;
                const hint = if (self.home[d] == .reg) self.home[d].reg else if (c.src == .reg) c.src.reg else null;
                const dst: View = if (self.chooseFree(d, self.wantedUntil(d), .{ .hint = hint })) |r| blk: {
                    self.occupy(r, d);
                    break :blk .{ .reg = r };
                } else blk: {
                    self.acquireSlot(d, .before);
                    self.clean[d] = true;
                    break :blk .{ .slot = self.slot_of[d] };
                };
                try self.addMove(dst, c.src, c.src_vreg);
            }
            try self.emitMoves(start, seq);
            for (self.pending.items) |c| {
                const d = c.dst;
                try self.setView(d, if (self.loc[d] == no_reg) .{ .slot = self.slot_of[d] } else .{ .reg = self.loc[d] }, seq);
            }
            for (self.pending.items) |c| {
                if (self.loc[c.dst] != no_reg and self.home[c.dst] == .slot) try self.storeHome(c.dst);
            }
        }
        try self.recycleSlots(uses);
    }

    fn addMove(self: *Planner, dst: View, src: View, v: ir.VReg) !void {
        if (dst.eql(src)) return;
        try self.moves.append(self.a, .{ .dst = dst, .src = src, .vreg = v });
    }

    fn emitMoves(self: *Planner, start: usize, seq: u32) !void {
        const len = self.moves.items.len - start;
        if (len == 0) return;
        try self.edits.append(self.a, .{ .seq = seq, .vreg = none, .op = .{
            .copies = .{ .start = @intCast(start), .len = @intCast(len) },
        } });
    }

    /// Puts every live-out value into its home, together with the block's
    /// trailing parallel copy, leaving the terminator's operands readable.
    fn settle(self: *Planner, copies: []const PendingCopy) !void {
        const seq = 2 * self.pos;
        const term = self.block_end - 1;
        const term_uses = self.uses.items[self.use_start[term]..self.use_start[term + 1]];
        const start = self.moves.items.len;
        const stamp = self.pos + 1;

        var reserved: RegMask = 0;
        for (self.home_out[0..self.env.regs.len], 0..) |g, r| {
            if (g != none) reserved |= bit(@intCast(r));
        }
        // Homes written by the trailing copy.
        var written: RegMask = 0;
        for (copies) |c| {
            const h = self.home[c.dst];
            self.clean[c.dst] = false;
            if (self.recs.items[self.rec_of[c.dst]].live_out) {
                try self.addMove(h, c.src, c.src_vreg);
                if (h == .reg) written |= bit(h.reg);
            }
        }
        // Homes whose value was displaced inside this block.
        for (self.home_out[0..self.env.regs.len], 0..) |g, reg| {
            const r: u8 = @intCast(reg);
            if (g == none or written & bit(r) != 0 or self.loc[g] == r) continue;
            const src: View = if (self.loc[g] != no_reg) .{ .reg = self.loc[g] } else self.memoryView(g);
            try self.addMove(.{ .reg = r }, src, g);
        }

        // The branch operand, when it is not itself home at this point.
        std.debug.assert(term_uses.len <= 1);
        const operand: ?ir.VReg = if (term_uses.len == 1) term_uses[0] else null;
        const operand_at: ?View = if (operand) |v| try self.placeBranchOperand(v, copies, reserved, self.traits[term].scratch) else null;
        try self.emitMoves(start, seq);

        for (0..self.env.regs.len) |r| {
            if (self.owner[r] != none) self.vacate(self.owner[r]);
        }
        for (copies) |c| {
            self.pinned[c.dst] = stamp;
            self.next_use[c.dst] = c.next;
            if (self.home[c.dst] == .slot and self.recs.items[self.rec_of[c.dst]].live_out) {
                self.clean[c.dst] = true;
                try self.setView(c.dst, self.home[c.dst], seq);
            }
        }
        for (self.home_out[0..self.env.regs.len], 0..) |g, r| {
            if (g == none) continue;
            self.occupy(@intCast(r), g);
            try self.setView(g, .{ .reg = @intCast(r) }, seq);
        }
        if (operand_at) |at| {
            if (at == .reg) self.occupy(at.reg, operand.?);
            try self.setView(operand.?, at, seq);
        }
    }

    /// Where the terminator will read `v`, or null if that is decided
    /// elsewhere: `v` is live out and settles in its home, or is in memory.
    fn placeBranchOperand(self: *Planner, v: ir.VReg, copies: []const PendingCopy, homes: RegMask, scratch: RegMask) !?View {
        const live_out = self.recs.items[self.rec_of[v]].live_out;
        const copied = for (copies) |c| {
            if (c.dst == v) break c;
        } else null;
        if (copied == null) {
            const r = self.loc[v];
            if (r == no_reg or (live_out and self.homedInReg(v))) return null;
            if (homes & bit(r) == 0) return .{ .reg = r };
            if (self.clean[v] or self.is_const[v]) return self.memoryView(v);
        } else if (live_out) return null;

        const spare = self.allowed & ~homes & ~scratch;
        const at: View = if (spare != 0) .{ .reg = @intCast(@ctz(spare)) } else blk: {
            self.acquireSlot(v, .before);
            self.clean[v] = true;
            break :blk .{ .slot = self.slot_of[v] };
        };
        if (copied) |c| try self.addMove(at, c.src, c.src_vreg) else try self.addMove(at, .{ .reg = self.loc[v] }, v);
        return at;
    }

    fn mergeSaves(self: *Planner) !void {
        const saves = self.saves.items;
        if (saves.len == 0) return;
        const bySeq = struct {
            fn before(_: void, x: Edit, y: Edit) bool {
                return if (x.seq != y.seq) x.seq < y.seq else x.vreg < y.vreg;
            }
        }.before;
        std.mem.sort(Edit, saves, {}, bySeq);
        const old = self.edits.items;
        const merged = try self.a.alloc(Edit, old.len + saves.len);
        var i: usize = 0;
        var j: usize = 0;
        for (merged) |*m| {
            // Ahead of other edits after the same definition, which may
            // already give its register away.
            if (j < saves.len and (i == old.len or saves[j].seq <= old[i].seq)) {
                m.* = saves[j];
                j += 1;
            } else {
                m.* = old[i];
                i += 1;
            }
        }
        self.edits = .fromOwnedSlice(merged);
    }
};
