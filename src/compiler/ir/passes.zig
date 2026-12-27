//! AOT compiler optimization passes.
//!
//! Operates on the SSA-form IR between frontend lowering and codegen.
//! Each pass transforms an IrFunction in-place and returns whether
//! it made any changes (for fixpoint iteration).

const std = @import("std");
const builtin = @import("builtin");
const ir = @import("ir.zig");
const analysis = @import("analysis.zig");
const alias_class = @import("alias_class.zig");
const test_interp = @import("interp.zig");
const deadStoreElimination = @import("dead_store_elimination.zig").deadStoreElimination;
const trap_order = @import("trap_order.zig");
pub const deadCodeElimination = @import("dead_code.zig").deadCodeElimination;
pub const deadCodeAndLocalSetCleanup = @import("dead_code.zig").deadCodeAndLocalSetCleanup;
const VRegMap = @import("vreg_map.zig").VRegMap;
const vreg_rewrite = @import("vreg_rewrite.zig");
const DeferredRewrites = vreg_rewrite.DeferredRewrites;
const ValueTable = @import("value_table.zig").ValueTable;
const PassGate = @import("pass_gate.zig").PassGate;
const OpSet = @import("pass_gate.zig").OpSet;
const ScratchArena = @import("../scratch_arena.zig").ScratchArena;
const verifier = @import("verifier.zig");
const pass_jobs = @import("pass_jobs.zig");
const switch_copies = @import("switch_copies.zig");

pub const LoadFrameStack = @import("load_frames.zig").LoadFrameStack;

/// Returns true iff `op` is a coarse barrier that invalidates every
/// load (memory + local) tracked by the dominator-scoped CSE/GVN.
/// Mirrors the barrier set in `forward_redundant_loads.zig`.
///
/// Load-forwarding regression matrix (barrier position × load reachability):
/// A none / linear chain — control tests
/// B same block before load / direct successor — existing tests
/// C same block after load / later same-block load — #734
/// D dominator-path block / direct — existing tests
/// E sibling block / common-ancestor merge — #719
/// F sibling subtree one level deeper / common-ancestor merge — #734
/// G loop back-edge / dominated loop body — #734
/// H barrier in then + store in else / merge — #734
pub fn opIsLoadBarrier(op: ir.Inst.Op) bool {
    return alias_class.opIsLoadBarrier(op);
}

/// Owns a dominator-tree child adjacency whose ordering preserves the
/// `LoadFrameStack` barrier-soundness invariant. Building the adjacency and
/// applying the barrier-aware sort are deliberately coupled so new dom-DFS
/// load-forwarding passes cannot accidentally walk an unsorted child list.
pub const BarrierOrderedDomChildren = struct {
    children: []std.ArrayList(ir.BlockId),
    allocator: std.mem.Allocator,

    pub fn build(
        func: *const ir.IrFunction,
        dom: anytype,
        allocator: std.mem.Allocator,
    ) !BarrierOrderedDomChildren {
        const nblocks = func.blocks.items.len;
        const children = try allocator.alloc(std.ArrayList(ir.BlockId), nblocks);
        for (children) |*list| list.* = .empty;

        var ordered: BarrierOrderedDomChildren = .{
            .children = children,
            .allocator = allocator,
        };
        errdefer ordered.deinit();

        for (0..nblocks) |i| {
            const bid: ir.BlockId = @intCast(i);
            const idom = dom.idom[bid] orelse continue;
            if (idom == bid) continue;
            try ordered.children[idom].append(allocator, bid);
        }
        try sortDomChildrenBarrierLast(func, dom, ordered.children, allocator);
        return ordered;
    }

    pub fn deinit(self: *BarrierOrderedDomChildren) void {
        for (self.children) |*list| list.deinit(self.allocator);
        self.allocator.free(self.children);
        self.* = undefined;
    }

    pub fn forBlock(self: BarrierOrderedDomChildren, bid: ir.BlockId) []const ir.BlockId {
        return self.children[bid].items;
    }
};

pub const LoadForwardingDomWalkInstructionResult = enum {
    unchanged,
    changed,
    removed,
};

/// #743: returns true when forwarding a load value defined in block `a` to a
/// use in block `d` is UNSOUND — i.e. some block carrying an aliasing memory
/// effect (a `call`/atomic/bulk-mem barrier or any `store`) lies strictly
/// between `a` and `d` on some CFG path, **including paths that traverse loop
/// back-edges**. The dominator-tree DFS that drives load forwarding only
/// invalidates barriers it encounters on the descent, so a barrier in a
/// sibling/merge subtree or a loop body is otherwise missed.
///
/// `fwd_stamp` / `bwd_stamp` are reusable per-block generation markers (length
/// == block count) and `gen` is a value not previously used in either array;
/// `queue` is reusable scratch. The check runs in O(corridor) per call —
/// only the blocks that both descend from `a` and reach `d` are visited.
fn loadForwardCrossesEffect(
    a: ir.BlockId,
    d: ir.BlockId,
    successors: *const analysis.BlockLists,
    predecessors: *const analysis.BlockLists,
    effect: []const bool,
    fwd_stamp: []u32,
    bwd_stamp: []u32,
    gen: u32,
    queue: *std.ArrayList(ir.BlockId),
    allocator: std.mem.Allocator,
) !bool {
    if (a == d) return false;
    if (a >= bwd_stamp.len or d >= bwd_stamp.len) return false;

    // Backward BFS from `d`: mark every block that can reach `d`.
    queue.clearRetainingCapacity();
    bwd_stamp[d] = gen;
    try queue.append(allocator, d);
    var head: usize = 0;
    while (head < queue.items.len) : (head += 1) {
        const x = queue.items[head];
        if (predecessors.get(x)) |preds| {
            for (preds) |p| {
                if (p < bwd_stamp.len and bwd_stamp[p] != gen) {
                    bwd_stamp[p] = gen;
                    try queue.append(allocator, p);
                }
            }
        }
    }
    // `a` dominates `d`, so it reaches `d`; bail defensively otherwise.
    if (bwd_stamp[a] != gen) return false;

    // The use block `d` may carry an aliasing effect (a store/barrier) that
    // runs AFTER the forwarded load within `d`. On a single pass that is
    // harmless (the load is read first), but when `d` lies on a loop — i.e.
    // `d` can reach itself — that effect runs before `d`'s load re-executes
    // on the next iteration, so the dominating value is stale. Detect this by
    // checking whether any successor of `d` can still reach `d`.
    if (d < effect.len and effect[d]) {
        if (successors.get(d)) |succs| {
            for (succs) |s| {
                if (s < bwd_stamp.len and bwd_stamp[s] == gen) return true;
            }
        }
    }

    // Forward BFS from `a`, restricted to the corridor of blocks that reach
    // `d`. Any effecting block strictly inside the corridor (≠ a, ≠ d) makes
    // the forward unsound.
    queue.clearRetainingCapacity();
    fwd_stamp[a] = gen;
    try queue.append(allocator, a);
    head = 0;
    while (head < queue.items.len) : (head += 1) {
        const x = queue.items[head];
        if (successors.get(x)) |succs| {
            for (succs) |s| {
                if (s >= fwd_stamp.len) continue;
                if (bwd_stamp[s] != gen) continue; // not on an a→d path
                if (fwd_stamp[s] == gen) continue; // already visited
                fwd_stamp[s] = gen;
                if (s != d and effect[s]) return true;
                try queue.append(allocator, s);
            }
        }
    }
    return false;
}

/// Generic driver for load-forwarding dominator DFS passes.
/// The driver owns dominator computation, `BarrierOrderedDomChildren`, the
/// DFS stack, `LoadFrameStack` push/pop, load/store/barrier dispatch, and the
/// optional visitor snapshot/restore protocol. The visitor owns any pass-local
/// tables plus `onInstruction`, returning whether it changed or removed the
/// current instruction. Visitors may provide `canonicalizeVReg` and
/// `onForwardedLoad` to batch load-forwarding rewrites themselves. Set
/// `pub const forward_destless_loads = true` only for visitors that
/// intentionally remove redundant dest-less loads.
pub fn LoadForwardingDomWalk(comptime Visitor: type) type {
    return struct {
        const Frame = struct {
            bid: ir.BlockId,
            phase: u1,
            snap_len: usize,
        };

        pub fn run(
            visitor: *Visitor,
            func: *ir.IrFunction,
            allocator: std.mem.Allocator,
        ) !bool {
            if (func.blocks.items.len == 0) return false;

            const cfg_cache = analysis.currentCfgAnalysisCache();
            var owned_dom: ?analysis.DomTree = null;
            defer if (owned_dom) |*dom| dom.deinit();
            const dom: *const analysis.DomTree = if (cfg_cache) |cache|
                try cache.getDominators(func)
            else blk: {
                owned_dom = try analysis.computeDominators(func, allocator);
                break :blk &owned_dom.?;
            };

            var dom_children = try BarrierOrderedDomChildren.build(func, dom, allocator);
            defer dom_children.deinit();

            if (dom.idom[0] == null) return false;

            // #743: per-forward load-availability soundness check. The
            // dominator-tree DFS below only invalidates a barrier (`call` /
            // atomic / bulk-mem) or aliasing `store` when it is *encountered
            // on the descent*. A barrier reachable through a sibling/merge
            // subtree — or through a loop back-edge — is therefore missed,
            // and a load whose value was recorded above it can be unsoundly
            // forwarded (the forward is applied before the barrier is
            // visited). The frame heuristic (clearAll + the #719 barrier
            // ordering) only prunes the easy cases; this exact check closes
            // the gap by verifying, at each forward, that no effecting block
            // lies on any CFG path between the value's defining block and the
            // use block (loop back-edges included).
            var owned_successors: ?analysis.BlockLists = null;
            defer if (owned_successors) |*succs| succs.deinit();
            const successors: *const analysis.BlockLists = if (cfg_cache) |cache|
                try cache.getSuccessors(func)
            else blk: {
                owned_successors = try analysis.buildSuccessors(func, allocator);
                break :blk &owned_successors.?;
            };
            var owned_predecessors: ?analysis.BlockLists = null;
            defer if (owned_predecessors) |*preds| preds.deinit();
            const predecessors: *const analysis.BlockLists = if (cfg_cache) |cache|
                try cache.getPredecessors(func)
            else blk: {
                owned_predecessors = try analysis.buildPredecessors(func, allocator);
                break :blk &owned_predecessors.?;
            };

            const nblk = func.blocks.items.len;
            const effect_blocks = try allocator.alloc(bool, nblk);
            defer allocator.free(effect_blocks);
            for (func.blocks.items, 0..) |bb, bi| {
                var has = false;
                for (bb.instructions.items) |inst| {
                    switch (inst.op) {
                        .store, .v128_store, .v128_store_lane => has = true,
                        else => if (opIsLoadBarrier(inst.op)) {
                            has = true;
                        },
                    }
                    if (has) break;
                }
                effect_blocks[bi] = has;
            }

            // vreg -> defining block, so a forwarded value's source block is
            // known at the use site.
            const invalid_block: ir.BlockId = std.math.maxInt(ir.BlockId);
            const def_block = try allocator.alloc(ir.BlockId, func.next_vreg);
            defer allocator.free(def_block);
            @memset(def_block, invalid_block);
            for (func.blocks.items, 0..) |bb, bi| {
                for (bb.instructions.items) |inst| {
                    if (inst.dest) |dst| {
                        if (dst < def_block.len and def_block[dst] == invalid_block) def_block[dst] = @intCast(bi);
                    }
                    if (inst.op == .parallel_copy) {
                        for (inst.op.parallel_copy) |p| {
                            if (p.dst < def_block.len and def_block[p.dst] == invalid_block) def_block[p.dst] = @intCast(bi);
                        }
                    }
                }
            }

            // Reusable BFS scratch for `loadForwardCrossesEffect`.
            const fwd_stamp = try allocator.alloc(u32, nblk);
            defer allocator.free(fwd_stamp);
            @memset(fwd_stamp, 0);
            const bwd_stamp = try allocator.alloc(u32, nblk);
            defer allocator.free(bwd_stamp);
            @memset(bwd_stamp, 0);
            var bfs_queue: std.ArrayList(ir.BlockId) = .empty;
            defer bfs_queue.deinit(allocator);
            var fwd_gen: u32 = 0;

            var load_frames = LoadFrameStack.init(allocator);
            defer load_frames.deinit();

            var stack: std.ArrayList(Frame) = .empty;
            defer stack.deinit(allocator);
            try stack.append(allocator, .{ .bid = 0, .phase = 0, .snap_len = 0 });

            const forward_destless_loads = comptime if (@hasDecl(Visitor, "forward_destless_loads"))
                Visitor.forward_destless_loads
            else
                false;

            var changed = false;
            while (stack.items.len > 0) {
                const top = &stack.items[stack.items.len - 1];
                if (top.phase == 1) {
                    if (@hasDecl(Visitor, "restore")) visitor.restore(top.snap_len);
                    load_frames.pop();
                    _ = stack.pop();
                    continue;
                }

                const bid = top.bid;
                top.phase = 1;
                top.snap_len = if (@hasDecl(Visitor, "snapshot")) visitor.snapshot() else 0;
                try load_frames.push();

                const block = &func.blocks.items[bid];
                var i: usize = 0;
                while (i < block.instructions.items.len) {
                    const inst = &block.instructions.items[i];
                    switch (inst.op) {
                        .load => |ld| {
                            if (inst.dest != null or forward_destless_loads) {
                                var key_ld = ld;
                                if (comptime @hasDecl(Visitor, "canonicalizeVReg")) {
                                    key_ld.base = visitor.canonicalizeVReg(key_ld.base);
                                }
                                const key = alias_class.memKeyFromLoad(key_ld, inst.type);
                                const held_opt = load_frames.lookup(key);
                                // #743: only forward when no aliasing memory
                                // effect lies on any CFG path between the
                                // value's defining block and this use.
                                const can_forward = blk: {
                                    // A widened check also covers later accesses.
                                    if (ld.checked_end > @as(u64, ld.offset) + ld.size) break :blk false;
                                    const held = held_opt orelse break :blk false;
                                    const a_block = if (held < def_block.len) def_block[held] else invalid_block;
                                    if (a_block == invalid_block) break :blk false;
                                    fwd_gen += 1;
                                    break :blk !(try loadForwardCrossesEffect(
                                        a_block,
                                        bid,
                                        successors,
                                        predecessors,
                                        effect_blocks,
                                        fwd_stamp,
                                        bwd_stamp,
                                        fwd_gen,
                                        &bfs_queue,
                                        allocator,
                                    ));
                                };
                                if (can_forward) {
                                    const held = held_opt.?;
                                    if (comptime @hasDecl(Visitor, "onForwardedLoad")) {
                                        switch (try visitor.onForwardedLoad(func, bid, i, inst, inst.dest, held, &load_frames)) {
                                            .unchanged => {},
                                            .changed => changed = true,
                                            .removed => {
                                                changed = true;
                                                continue;
                                            },
                                        }
                                    } else {
                                        if (inst.dest) |dest| replaceVReg(func, dest, held);
                                        _ = block.instructions.orderedRemove(i);
                                        changed = true;
                                        continue;
                                    }
                                } else if (inst.dest) |dest| {
                                    try load_frames.record(key, dest);
                                }
                            }
                        },
                        .store, .v128_store, .v128_store_lane => load_frames.invalidate(),
                        else => {
                            if (opIsLoadBarrier(inst.op)) load_frames.invalidate();
                        },
                    }

                    switch (try visitor.onInstruction(func, bid, i, &block.instructions.items[i], &load_frames)) {
                        .unchanged => {},
                        .changed => changed = true,
                        .removed => {
                            changed = true;
                            continue;
                        },
                    }
                    i += 1;
                }

                for (dom_children.forBlock(bid)) |child| {
                    try stack.append(allocator, .{ .bid = child, .phase = 0, .snap_len = 0 });
                }
            }

            return changed;
        }
    };
}

/// Reorder dom-tree children lists so subtrees that contain a
/// load barrier (`opIsLoadBarrier`) come **last** in each list
/// — and therefore are popped **first** under the DFS stack's
/// LIFO discipline.
///
/// Why this matters for `LoadFrameStack`-based passes
/// (`commonSubexprElimination`, `globalValueNumbering`,
/// `forwardRedundantLoadsDominator`):
///
///   * A barrier's invalidation only reaches frames that are
///     currently on the DFS stack at the moment the barrier
///     executes.
///   * If we visit a non-barrier sibling subtree BEFORE its
///     barrier-containing sibling, the non-barrier subtree (and
///     its dominated descendants) sees the pre-barrier ancestor
///     cached loads — and on a control-flow path that actually
///     goes through the barrier-containing sibling, those cached
///     values are stale. The subtree may then unsoundly forward a
///     load across what is, on some execution path, a barrier.
///
/// Concretely (issue #719): a wasm function with
///
///     entry:  v_dom = load p[16]
///             br_if cond, sib, tail
///     sib:    call f            ; barrier
///             br tail
///     tail:   v_tail = load p[16]
///             ; ... use v_tail ...
///
/// has `idom(tail) = entry` because tail is reachable from entry
/// without going through sib. Without this reordering, DFS visits
/// `tail` before `sib` (tail has the higher block-id and is pushed
/// later), forwards `v_tail` ← `v_dom`, and only later visits
/// `sib` whose invalidation is now too late. After this reordering
/// we visit `sib` first; its invalidation wipes entry's frame; then
/// when `tail` is visited the cached `v_dom` is gone and `v_tail`
/// is kept.
///
/// Cost: one O(N + E) post-order pass plus a small sort per
/// node. Insertion sort keeps the order deterministic and is fine
/// because individual blocks have very few dom-tree children.
fn sortDomChildrenBarrierLast(
    func: *const ir.IrFunction,
    dom: anytype, // analysis.Dominators
    children: []std.ArrayList(ir.BlockId),
    allocator: std.mem.Allocator,
) !void {
    const nblocks = func.blocks.items.len;
    if (nblocks == 0) return;

    var subtree_has = try allocator.alloc(bool, nblocks);
    defer allocator.free(subtree_has);
    for (0..nblocks) |i| {
        var has = false;
        for (func.blocks.items[i].instructions.items) |inst| {
            if (opIsLoadBarrier(inst.op)) {
                has = true;
                break;
            }
        }
        subtree_has[i] = has;
    }

    const PostFrame = struct { bid: ir.BlockId, phase: u1 };
    var stack: std.ArrayList(PostFrame) = .empty;
    defer stack.deinit(allocator);

    // Post-order walk every dom-tree root (entry plus any
    // unreachable-from-entry blocks that still have `idom == self`).
    for (0..nblocks) |i| {
        const root: ir.BlockId = @intCast(i);
        const idom = dom.idom[root] orelse continue;
        if (idom != root) continue;
        try stack.append(allocator, .{ .bid = root, .phase = 0 });
        while (stack.items.len > 0) {
            const top = &stack.items[stack.items.len - 1];
            if (top.phase == 1) {
                const b = top.bid;
                for (children[b].items) |c| {
                    if (subtree_has[c]) subtree_has[b] = true;
                }
                _ = stack.pop();
                continue;
            }
            top.phase = 1;
            const b = top.bid;
            for (children[b].items) |c| {
                try stack.append(allocator, .{ .bid = c, .phase = 0 });
            }
        }
    }

    // Stable insertion-sort each child list so non-barrier subtrees
    // come first (pushed first → popped last) and barrier subtrees
    // come last (pushed last → popped first).
    const Ctx = struct {
        sh: []const bool,
        fn lt(ctx: @This(), a: ir.BlockId, b: ir.BlockId) bool {
            const ai: u1 = if (ctx.sh[a]) 1 else 0;
            const bi: u1 = if (ctx.sh[b]) 1 else 0;
            return ai < bi;
        }
    };
    for (children) |*list| {
        std.sort.insertion(ir.BlockId, list.items, Ctx{ .sh = subtree_has }, Ctx.lt);
    }
}

pub const TargetArch = enum { x86_64, aarch64 };

pub const CompileOptions = struct {
    /// No effect today: no target's default pipeline runs the pass.
    enable_iv_simplify: bool = true,
    enable_loop_unroll: bool = true,
};

// ── Operand Queries ─────────────────────────────────────────────────────────

/// Extract all VRegs used as operands by an instruction.
pub fn getUsedVRegs(inst: ir.Inst) BoundedVRegList {
    var list = BoundedVRegList{};
    switch (inst.op) {
        .iconst_32, .iconst_64, .fconst_32, .fconst_64, .v128_const => {},
        .local_get, .global_get => {},
        .br, .@"unreachable" => {},

        // Binary ops
        .add,
        .sub,
        .mul,
        .mulhi_s,
        .mulhi_u,
        .div_s,
        .div_u,
        .rem_s,
        .rem_u,
        .@"and",
        .@"or",
        .xor,
        .shl,
        .shr_s,
        .shr_u,
        .rotl,
        .rotr,
        .eq,
        .ne,
        .lt_s,
        .lt_u,
        .gt_s,
        .gt_u,
        .le_s,
        .le_u,
        .ge_s,
        .ge_u,
        .f_min,
        .f_max,
        .f_copysign,
        .f_eq,
        .f_ne,
        .f_lt,
        .f_gt,
        .f_le,
        .f_ge,
        => |bin| {
            list.append(bin.lhs);
            list.append(bin.rhs);
        },
        .add128_hi, .sub128_hi => |w| {
            list.append(w.lhs_lo);
            list.append(w.lhs_hi);
            list.append(w.rhs_lo);
            list.append(w.rhs_hi);
        },

        inline .v128_bitwise, .i32x4_binop, .i32x4_dot_i16x8_s, .simd_relaxed_binary => |bin| {
            list.append(bin.lhs);
            list.append(bin.rhs);
        },
        .v128_bitselect => |sel| {
            list.append(sel.a);
            list.append(sel.b);
            list.append(sel.mask);
        },
        .simd_relaxed_ternary => |t| {
            list.append(t.a);
            list.append(t.b);
            list.append(t.c);
        },
        inline .i32x4_unop, .i32x4_extadd_pairwise_i16x8, .simd_relaxed_unary => |op| list.append(op.vector),
        .i32x4_extend_i16x8 => |op| list.append(op.vector),
        .f32x4_binop => |bin| {
            list.append(bin.lhs);
            list.append(bin.rhs);
        },
        .f32x4_unop => |un| list.append(un.vector),
        .f32x4_convert_i32x4 => |op| list.append(op.vector),
        .i32x4_trunc_sat => |op| list.append(op.vector),
        .f32x4_demote_f64x2_zero => |op| list.append(op.vector),
        .i32x4_extmul_i16x8 => |op| {
            list.append(op.lhs);
            list.append(op.rhs);
        },
        .i8x16_binop => |bin| {
            list.append(bin.lhs);
            list.append(bin.rhs);
        },
        .i8x16_shuffle => |op| {
            list.append(op.lhs);
            list.append(op.rhs);
        },
        .i8x16_swizzle => |op| {
            list.append(op.vector);
            list.append(op.indices);
        },
        .i8x16_narrow_i16x8 => |op| {
            list.append(op.lhs);
            list.append(op.rhs);
        },
        .i8x16_unop => |un| list.append(un.vector),
        .i8x16_shift => |shift| {
            list.append(shift.vector);
            list.append(shift.count);
        },
        .i16x8_binop => |bin| {
            list.append(bin.lhs);
            list.append(bin.rhs);
        },
        .i16x8_unop => |un| list.append(un.vector),
        .i16x8_extadd_pairwise_i8x16 => |op| list.append(op.vector),
        .i16x8_extend_i8x16 => |op| list.append(op.vector),
        .i16x8_extmul_i8x16 => |op| {
            list.append(op.lhs);
            list.append(op.rhs);
        },
        .i16x8_narrow_i32x4 => |op| {
            list.append(op.lhs);
            list.append(op.rhs);
        },
        .i64x2_extend_i32x4 => |op| list.append(op.vector),
        .i64x2_extmul_i32x4 => |op| {
            list.append(op.lhs);
            list.append(op.rhs);
        },
        .i64x2_binop => |bin| {
            list.append(bin.lhs);
            list.append(bin.rhs);
        },
        .f64x2_binop => |bin| {
            list.append(bin.lhs);
            list.append(bin.rhs);
        },
        .f64x2_unop => |un| list.append(un.vector),
        .f64x2_convert_low_i32x4 => |op| list.append(op.vector),
        .f64x2_promote_low_f32x4 => |op| list.append(op.vector),
        .i64x2_unop => |un| list.append(un.vector),
        .i64x2_shift => |shift| {
            list.append(shift.vector);
            list.append(shift.count);
        },
        .i32x4_shift => |shift| {
            list.append(shift.vector);
            list.append(shift.count);
        },
        .i16x8_shift => |shift| {
            list.append(shift.vector);
            list.append(shift.count);
        },

        // Unary ops
        .clz,
        .ctz,
        .popcnt,
        .eqz,
        .wrap_i64,
        .extend_i32_s,
        .extend_i32_u,
        .extend8_s,
        .extend16_s,
        .extend32_s,
        .f_neg,
        .f_abs,
        .f_sqrt,
        .f_ceil,
        .f_floor,
        .f_trunc,
        .f_nearest,
        .trunc_f32_s,
        .trunc_f32_u,
        .trunc_f64_s,
        .trunc_f64_u,
        .convert_s,
        .convert_u,
        .convert_i32_s,
        .convert_i64_s,
        .convert_i32_u,
        .convert_i64_u,
        .demote_f64,
        .promote_f32,
        .reinterpret,
        .trunc_sat_f32_s,
        .trunc_sat_f32_u,
        .trunc_sat_f64_s,
        .trunc_sat_f64_u,
        .v128_not,
        .v128_any_true,
        .i32x4_splat,
        .f32x4_splat,
        .i8x16_splat,
        .i16x8_splat,
        .i64x2_splat,
        .f64x2_splat,
        => |vreg| list.append(vreg),
        .simd_all_true => |op| list.append(op.vector),
        .simd_bitmask => |op| list.append(op.vector),
        .i32x4_extract_lane => |lane| list.append(lane.vector),
        .f32x4_extract_lane => |lane| list.append(lane.vector),
        .i8x16_extract_lane => |lane| list.append(lane.vector),
        .i16x8_extract_lane => |lane| list.append(lane.vector),
        .i64x2_extract_lane => |lane| list.append(lane.vector),
        .f64x2_extract_lane => |lane| list.append(lane.vector),
        .i32x4_replace_lane => |lane| {
            list.append(lane.vector);
            list.append(lane.val);
        },
        .f32x4_replace_lane => |lane| {
            list.append(lane.vector);
            list.append(lane.val);
        },
        .i8x16_replace_lane => |lane| {
            list.append(lane.vector);
            list.append(lane.val);
        },
        .i16x8_replace_lane => |lane| {
            list.append(lane.vector);
            list.append(lane.val);
        },
        .i64x2_replace_lane => |lane| {
            list.append(lane.vector);
            list.append(lane.val);
        },
        .f64x2_replace_lane => |lane| {
            list.append(lane.vector);
            list.append(lane.val);
        },

        .local_set => |ls| list.append(ls.val),
        .global_set => |gs| list.append(gs.val),
        .load => |ld| list.append(ld.base),
        .lea => |l| {
            list.append(l.base);
            list.append(l.index);
        },
        .v128_load => |ld| list.append(ld.base),
        .v128_load_splat => |ld| list.append(ld.base),
        .v128_load_zero => |ld| list.append(ld.base),
        .v128_load_extend => |ld| list.append(ld.base),
        .v128_load_lane => |ld| {
            list.append(ld.base);
            list.append(ld.vector);
        },
        .store => |st| {
            list.append(st.base);
            list.append(st.val);
        },
        .v128_store => |st| {
            list.append(st.base);
            list.append(st.val);
        },
        .v128_store_lane => |st| {
            list.append(st.base);
            list.append(st.vector);
        },
        .br_if => |bi| list.append(bi.cond),
        .br_table => |bt| list.append(bt.index),
        .ret => |maybe_vreg| if (maybe_vreg) |v| list.append(v),
        .ret_multi => {}, // multi-return VRegs handled separately (unbounded)
        .call => {}, // call args handled separately by callers (unbounded)
        .call_indirect => {}, // same
        .call_ref => {}, // same
        .call_result => {},
        .select => |sel| {
            list.append(sel.cond);
            list.append(sel.if_true);
            list.append(sel.if_false);
        },

        // Atomic operations
        .atomic_fence => {},
        .atomic_load => |al| list.append(al.base),
        .atomic_store => |ast| {
            list.append(ast.base);
            list.append(ast.val);
        },
        .atomic_rmw => |ar| {
            list.append(ar.base);
            list.append(ar.val);
        },
        .atomic_cmpxchg => |ac| {
            list.append(ac.base);
            list.append(ac.expected);
            list.append(ac.replacement);
        },
        .atomic_notify => |an| {
            list.append(an.base);
            list.append(an.count);
        },
        .atomic_wait => |aw| {
            list.append(aw.base);
            list.append(aw.expected);
            list.append(aw.timeout);
        },
        .memory_copy => |mc| {
            list.append(mc.dst);
            list.append(mc.src);
            list.append(mc.len);
        },
        .memory_fill => |mf| {
            list.append(mf.dst);
            list.append(mf.val);
            list.append(mf.len);
        },
        .memory_size => {},
        .memory_grow => |memory| {
            list.append(memory.pages);
        },
        .table_size => {},
        .table_get => |tg| list.append(tg.idx),
        .table_set => |ts| {
            list.append(ts.idx);
            list.append(ts.val);
        },
        .table_grow => |tg| {
            list.append(tg.init);
            list.append(tg.delta);
        },
        .table_fill => |tf| {
            list.append(tf.offset);
            list.append(tf.val);
            list.append(tf.len);
        },
        .ref_func => {},
        .memory_init => |mi| {
            list.append(mi.dst);
            list.append(mi.src);
            list.append(mi.len);
        },
        .data_drop => {},
        .table_init => |ti| {
            list.append(ti.dst);
            list.append(ti.src);
            list.append(ti.len);
        },
        .elem_drop => {},
        // Phi operands handled separately (unbounded, like call args).
        .phi => {},
        // Parallel-copy operands handled separately (unbounded slice).
        .parallel_copy => {},

        // #672 EH ops. `throw.args` is unbounded (depends on tag arity),
        // so we handle it the same way as `phi` / `parallel_copy` — the
        // unbounded handling falls to callers that walk the slice
        // explicitly. `throw_ref` has a single exnref use which fits
        // the bounded list.
        .try_table_begin, .try_table_end => {},
        .throw => {},
        .throw_ref => |v| list.append(v),
    }
    return list;
}

const BoundedVRegList = struct {
    items: [4]ir.VReg = undefined,
    len: u8 = 0,

    fn append(self: *BoundedVRegList, v: ir.VReg) void {
        if (self.len < 4) {
            self.items[self.len] = v;
            self.len += 1;
        }
    }

    pub fn slice(self: *const BoundedVRegList) []const ir.VReg {
        return self.items[0..self.len];
    }
};

/// Replace all uses of `old` VReg with `new` VReg in a function.
pub fn replaceVReg(func: *ir.IrFunction, old: ir.VReg, new: ir.VReg) void {
    _ = replaceVRegCount(func, old, new);
}

/// Replace all uses of `old` VReg with `new` VReg in a function.
/// Returns the number of operand slots that were actually rewritten.
pub fn replaceVRegCount(func: *ir.IrFunction, old: ir.VReg, new: ir.VReg) u32 {
    if (old == new) return 0;

    var replacements: u32 = 0;
    for (func.blocks.items) |*block| {
        for (block.instructions.items) |*inst| {
            const inst_replacements = countUsesInInst(inst.*, old);
            if (inst_replacements == 0) continue;
            replaceInInst(inst, old, new);
            replacements += inst_replacements;
        }
    }
    return replacements;
}

pub const VRegAliasMap = VRegMap(ir.VReg);

fn canonicalVReg(aliases: *const VRegAliasMap, vreg: ir.VReg) ir.VReg {
    var cur = vreg;
    var remaining = aliases.count();
    while (remaining > 0) : (remaining -= 1) {
        const next = aliases.get(cur) orelse return cur;
        if (next == cur) return cur;
        cur = next;
    }
    return cur;
}

fn putVRegAlias(aliases: *VRegAliasMap, old: ir.VReg, new: ir.VReg) !void {
    const replacement = canonicalVReg(aliases, new);
    if (old == replacement) {
        _ = aliases.remove(old);
        return;
    }
    try aliases.put(old, replacement);
}

fn aliasedVReg(aliases: *const VRegAliasMap, vreg: ir.VReg) ?ir.VReg {
    const replacement = canonicalVReg(aliases, vreg);
    return if (replacement == vreg) null else replacement;
}

fn replaceAliasedVRegSlot(aliases: *const VRegAliasMap, slot: *ir.VReg) u32 {
    if (aliasedVReg(aliases, slot.*)) |replacement| {
        slot.* = replacement;
        return 1;
    }
    return 0;
}

fn replaceAliasedVRegSlice(aliases: *const VRegAliasMap, vregs: []ir.VReg) u32 {
    var replacements: u32 = 0;
    for (vregs) |*vreg| {
        replacements += replaceAliasedVRegSlot(aliases, vreg);
    }
    return replacements;
}

fn replaceAliasesInInstCount(inst: *ir.Inst, aliases: *const VRegAliasMap) u32 {
    if (aliases.count() == 0) return 0;

    var replacements: u32 = 0;
    const used_vregs = getUsedVRegs(inst.*);
    for (used_vregs.slice()) |used| {
        const replacement = aliasedVReg(aliases, used) orelse continue;
        const inst_replacements = countUsesInInst(inst.*, used);
        if (inst_replacements == 0) continue;
        replaceInInst(inst, used, replacement);
        replacements += inst_replacements;
    }

    switch (inst.op) {
        .ret_multi => |vregs| replacements += replaceAliasedVRegSlice(aliases, @constCast(vregs)),
        .call => |cl| replacements += replaceAliasedVRegSlice(aliases, @constCast(cl.args)),
        .call_indirect => |*ci| {
            replacements += replaceAliasedVRegSlot(aliases, &ci.elem_idx);
            replacements += replaceAliasedVRegSlice(aliases, @constCast(ci.args));
        },
        .call_ref => |*cr| {
            replacements += replaceAliasedVRegSlot(aliases, &cr.func_ref);
            replacements += replaceAliasedVRegSlice(aliases, @constCast(cr.args));
        },
        .phi => |edges| {
            for (@constCast(edges)) |*edge| {
                replacements += replaceAliasedVRegSlot(aliases, &edge.val);
            }
        },
        .parallel_copy => |pairs| {
            for (@constCast(pairs)) |*p| {
                replacements += replaceAliasedVRegSlot(aliases, &p.src);
            }
        },
        .throw => |*th| replacements += replaceAliasedVRegSlice(aliases, @constCast(th.args)),
        else => {},
    }

    return replacements;
}

/// Apply all VReg aliases with a single function scan.
/// Returns the number of operand slots that were actually rewritten.
pub fn replaceVRegsCount(func: *ir.IrFunction, aliases: *const VRegAliasMap) u32 {
    if (aliases.count() == 0) return 0;

    var replacements: u32 = 0;
    for (func.blocks.items) |*block| {
        for (block.instructions.items) |*inst| {
            replacements += replaceAliasesInInstCount(inst, aliases);
        }
    }
    return replacements;
}

/// Count the number of operand slots in `func` that currently reference
/// `vreg`. Cheap O(N) scan; used by passes that need to detect whether
/// a rewrite would actually change anything (for idempotent fixpoint
/// reporting).
pub fn countUsesOfVReg(func: *const ir.IrFunction, vreg: ir.VReg) u32 {
    var count: u32 = 0;
    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            count += countUsesInInst(inst, vreg);
        }
    }
    return count;
}

/// Map of VReg -> number of operand slots referencing it, tallied in a single
/// pass over `func`. Use this when a pass needs the use count of *many* VRegs:
/// one lookup is O(1), whereas calling `countUsesOfVReg` per query rescans the
/// whole function and makes the pass O(queries * insts) — a quadratic blowup on
/// large functions. The tally mirrors `countUsesInInst` exactly, so
/// `useCounts.get(v) orelse 0` equals `countUsesOfVReg(func, v)` for the
/// function in its current (unmutated) state.
pub const VRegUseCounts = VRegMap(u32);

pub fn buildVRegUseCounts(
    func: *const ir.IrFunction,
    allocator: std.mem.Allocator,
) !VRegUseCounts {
    var counts = VRegUseCounts.initHint(allocator, func.next_vreg);
    errdefer counts.deinit();

    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            for (getUsedVRegs(inst).slice()) |u| try addVRegUse(&counts, u);
            switch (inst.op) {
                .ret_multi => |vregs| for (vregs) |v| try addVRegUse(&counts, v),
                .call => |cl| for (cl.args) |a| try addVRegUse(&counts, a),
                .call_indirect => |ci| {
                    try addVRegUse(&counts, ci.elem_idx);
                    for (ci.args) |a| try addVRegUse(&counts, a);
                },
                .call_ref => |cr| {
                    try addVRegUse(&counts, cr.func_ref);
                    for (cr.args) |a| try addVRegUse(&counts, a);
                },
                .phi => |edges| for (edges) |edge| try addVRegUse(&counts, edge.val),
                .parallel_copy => |pairs| for (pairs) |p| try addVRegUse(&counts, p.src),
                .throw => |th| for (th.args) |a| try addVRegUse(&counts, a),
                else => {},
            }
        }
    }

    return counts;
}

fn addVRegUse(counts: *VRegUseCounts, vreg: ir.VReg) !void {
    const gop = try counts.getOrPut(vreg);
    gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
}

fn countVRegSliceUses(vregs: []const ir.VReg, vreg: ir.VReg) u32 {
    var count: u32 = 0;
    for (vregs) |u| {
        if (u == vreg) count += 1;
    }
    return count;
}

fn countUsesInInst(inst: ir.Inst, vreg: ir.VReg) u32 {
    var count: u32 = 0;
    for (getUsedVRegs(inst).slice()) |u| {
        if (u == vreg) count += 1;
    }

    switch (inst.op) {
        .ret_multi => |vregs| count += countVRegSliceUses(vregs, vreg),
        .call => |cl| count += countVRegSliceUses(cl.args, vreg),
        .call_indirect => |ci| {
            if (ci.elem_idx == vreg) count += 1;
            count += countVRegSliceUses(ci.args, vreg);
        },
        .call_ref => |cr| {
            if (cr.func_ref == vreg) count += 1;
            count += countVRegSliceUses(cr.args, vreg);
        },
        .phi => |edges| {
            for (edges) |edge| {
                if (edge.val == vreg) count += 1;
            }
        },
        .parallel_copy => |pairs| {
            for (pairs) |p| {
                if (p.src == vreg) count += 1;
            }
        },
        .throw => |th| count += countVRegSliceUses(th.args, vreg),
        else => {},
    }

    return count;
}

/// Rewrite every operand use of `old` in `inst` to `new`. Does not touch
/// `inst.dest` (defs are not uses). Exposed pub so passes outside this
/// file (e.g. `ir/range_split.zig` — live-range splitting) can rewrite
/// uses in a scheduled instruction stream without re-implementing the
/// op-by-op switch.
pub fn replaceInInst(inst: *ir.Inst, old: ir.VReg, new: ir.VReg) void {
    switch (inst.op) {
        .iconst_32,
        .iconst_64,
        .fconst_32,
        .fconst_64,
        .v128_const,
        .local_get,
        .global_get,
        .br,
        .@"unreachable",
        => {},

        .add,
        .sub,
        .mul,
        .mulhi_s,
        .mulhi_u,
        .div_s,
        .div_u,
        .rem_s,
        .rem_u,
        .@"and",
        .@"or",
        .xor,
        .shl,
        .shr_s,
        .shr_u,
        .rotl,
        .rotr,
        .eq,
        .ne,
        .lt_s,
        .lt_u,
        .gt_s,
        .gt_u,
        .le_s,
        .le_u,
        .ge_s,
        .ge_u,
        .f_min,
        .f_max,
        .f_copysign,
        .f_eq,
        .f_ne,
        .f_lt,
        .f_gt,
        .f_le,
        .f_ge,
        => |*bin| {
            if (bin.lhs == old) bin.lhs = new;
            if (bin.rhs == old) bin.rhs = new;
        },
        .add128_hi, .sub128_hi => |*w| {
            inline for (.{ "lhs_lo", "lhs_hi", "rhs_lo", "rhs_hi" }) |field| {
                if (@field(w, field) == old) @field(w, field) = new;
            }
        },

        inline .v128_bitwise, .i32x4_binop, .i32x4_dot_i16x8_s, .simd_relaxed_binary => |*bin| {
            if (bin.lhs == old) bin.lhs = new;
            if (bin.rhs == old) bin.rhs = new;
        },
        .v128_bitselect => |*sel| {
            if (sel.a == old) sel.a = new;
            if (sel.b == old) sel.b = new;
            if (sel.mask == old) sel.mask = new;
        },
        .simd_relaxed_ternary => |*t| {
            if (t.a == old) t.a = new;
            if (t.b == old) t.b = new;
            if (t.c == old) t.c = new;
        },
        inline .i32x4_unop, .i32x4_extadd_pairwise_i16x8, .simd_relaxed_unary => |*op| if (op.vector == old) {
            op.vector = new;
        },
        .i32x4_extend_i16x8 => |*op| if (op.vector == old) {
            op.vector = new;
        },
        .f32x4_binop => |*bin| {
            if (bin.lhs == old) bin.lhs = new;
            if (bin.rhs == old) bin.rhs = new;
        },
        .f32x4_unop => |*un| if (un.vector == old) {
            un.vector = new;
        },
        .f32x4_convert_i32x4 => |*op| if (op.vector == old) {
            op.vector = new;
        },
        .i32x4_trunc_sat => |*op| if (op.vector == old) {
            op.vector = new;
        },
        .f32x4_demote_f64x2_zero => |*op| if (op.vector == old) {
            op.vector = new;
        },
        .i32x4_extmul_i16x8 => |*op| {
            if (op.lhs == old) op.lhs = new;
            if (op.rhs == old) op.rhs = new;
        },
        .i8x16_binop => |*bin| {
            if (bin.lhs == old) bin.lhs = new;
            if (bin.rhs == old) bin.rhs = new;
        },
        .i8x16_shuffle => |*op| {
            if (op.lhs == old) op.lhs = new;
            if (op.rhs == old) op.rhs = new;
        },
        .i8x16_swizzle => |*op| {
            if (op.vector == old) op.vector = new;
            if (op.indices == old) op.indices = new;
        },
        .i8x16_narrow_i16x8 => |*op| {
            if (op.lhs == old) op.lhs = new;
            if (op.rhs == old) op.rhs = new;
        },
        .i8x16_unop => |*un| if (un.vector == old) {
            un.vector = new;
        },
        .i8x16_shift => |*shift| {
            if (shift.vector == old) shift.vector = new;
            if (shift.count == old) shift.count = new;
        },
        .i16x8_binop => |*bin| {
            if (bin.lhs == old) bin.lhs = new;
            if (bin.rhs == old) bin.rhs = new;
        },
        .i16x8_unop => |*un| if (un.vector == old) {
            un.vector = new;
        },
        .i16x8_extadd_pairwise_i8x16 => |*op| if (op.vector == old) {
            op.vector = new;
        },
        .i16x8_extend_i8x16 => |*op| if (op.vector == old) {
            op.vector = new;
        },
        .i16x8_extmul_i8x16 => |*op| {
            if (op.lhs == old) op.lhs = new;
            if (op.rhs == old) op.rhs = new;
        },
        .i16x8_narrow_i32x4 => |*op| {
            if (op.lhs == old) op.lhs = new;
            if (op.rhs == old) op.rhs = new;
        },
        .i64x2_binop => |*bin| {
            if (bin.lhs == old) bin.lhs = new;
            if (bin.rhs == old) bin.rhs = new;
        },
        .f64x2_binop => |*bin| {
            if (bin.lhs == old) bin.lhs = new;
            if (bin.rhs == old) bin.rhs = new;
        },
        .f64x2_unop => |*un| if (un.vector == old) {
            un.vector = new;
        },
        .f64x2_convert_low_i32x4 => |*op| if (op.vector == old) {
            op.vector = new;
        },
        .f64x2_promote_low_f32x4 => |*op| if (op.vector == old) {
            op.vector = new;
        },
        .i64x2_unop => |*un| if (un.vector == old) {
            un.vector = new;
        },
        .i64x2_extend_i32x4 => |*op| if (op.vector == old) {
            op.vector = new;
        },
        .i64x2_extmul_i32x4 => |*op| {
            if (op.lhs == old) op.lhs = new;
            if (op.rhs == old) op.rhs = new;
        },
        .i64x2_shift => |*shift| {
            if (shift.vector == old) shift.vector = new;
            if (shift.count == old) shift.count = new;
        },
        .i32x4_shift => |*shift| {
            if (shift.vector == old) shift.vector = new;
            if (shift.count == old) shift.count = new;
        },
        .i16x8_shift => |*shift| {
            if (shift.vector == old) shift.vector = new;
            if (shift.count == old) shift.count = new;
        },

        .clz,
        .ctz,
        .popcnt,
        .eqz,
        .wrap_i64,
        .extend_i32_s,
        .extend_i32_u,
        .extend8_s,
        .extend16_s,
        .extend32_s,
        .f_neg,
        .f_abs,
        .f_sqrt,
        .f_ceil,
        .f_floor,
        .f_trunc,
        .f_nearest,
        .trunc_f32_s,
        .trunc_f32_u,
        .trunc_f64_s,
        .trunc_f64_u,
        .convert_s,
        .convert_u,
        .convert_i32_s,
        .convert_i64_s,
        .convert_i32_u,
        .convert_i64_u,
        .demote_f64,
        .promote_f32,
        .reinterpret,
        .trunc_sat_f32_s,
        .trunc_sat_f32_u,
        .trunc_sat_f64_s,
        .trunc_sat_f64_u,
        .v128_not,
        .v128_any_true,
        .i32x4_splat,
        .f32x4_splat,
        .i8x16_splat,
        .i16x8_splat,
        .i64x2_splat,
        .f64x2_splat,
        => |*vreg| if (vreg.* == old) {
            vreg.* = new;
        },
        .simd_all_true => |*op| if (op.vector == old) {
            op.vector = new;
        },
        .simd_bitmask => |*op| if (op.vector == old) {
            op.vector = new;
        },
        .i32x4_extract_lane => |*lane| if (lane.vector == old) {
            lane.vector = new;
        },
        .f32x4_extract_lane => |*lane| if (lane.vector == old) {
            lane.vector = new;
        },
        .i8x16_extract_lane => |*lane| if (lane.vector == old) {
            lane.vector = new;
        },
        .i16x8_extract_lane => |*lane| if (lane.vector == old) {
            lane.vector = new;
        },
        .i64x2_extract_lane => |*lane| if (lane.vector == old) {
            lane.vector = new;
        },
        .f64x2_extract_lane => |*lane| if (lane.vector == old) {
            lane.vector = new;
        },
        .i32x4_replace_lane => |*lane| {
            if (lane.vector == old) lane.vector = new;
            if (lane.val == old) lane.val = new;
        },
        .f32x4_replace_lane => |*lane| {
            if (lane.vector == old) lane.vector = new;
            if (lane.val == old) lane.val = new;
        },
        .i8x16_replace_lane => |*lane| {
            if (lane.vector == old) lane.vector = new;
            if (lane.val == old) lane.val = new;
        },
        .i16x8_replace_lane => |*lane| {
            if (lane.vector == old) lane.vector = new;
            if (lane.val == old) lane.val = new;
        },
        .i64x2_replace_lane => |*lane| {
            if (lane.vector == old) lane.vector = new;
            if (lane.val == old) lane.val = new;
        },
        .f64x2_replace_lane => |*lane| {
            if (lane.vector == old) lane.vector = new;
            if (lane.val == old) lane.val = new;
        },

        .local_set => |*ls| if (ls.val == old) {
            ls.val = new;
        },
        .global_set => |*gs| if (gs.val == old) {
            gs.val = new;
        },
        .load => |*ld| if (ld.base == old) {
            ld.base = new;
        },
        .lea => |*l| {
            if (l.base == old) l.base = new;
            if (l.index == old) l.index = new;
        },
        .v128_load => |*ld| if (ld.base == old) {
            ld.base = new;
        },
        .v128_load_splat => |*ld| if (ld.base == old) {
            ld.base = new;
        },
        .v128_load_zero => |*ld| if (ld.base == old) {
            ld.base = new;
        },
        .v128_load_extend => |*ld| if (ld.base == old) {
            ld.base = new;
        },
        .v128_load_lane => |*ld| {
            if (ld.base == old) ld.base = new;
            if (ld.vector == old) ld.vector = new;
        },
        .store => |*st| {
            if (st.base == old) st.base = new;
            if (st.val == old) st.val = new;
        },
        .v128_store => |*st| {
            if (st.base == old) st.base = new;
            if (st.val == old) st.val = new;
        },
        .v128_store_lane => |*st| {
            if (st.base == old) st.base = new;
            if (st.vector == old) st.vector = new;
        },
        .br_if => |*bi| if (bi.cond == old) {
            bi.cond = new;
        },
        .br_table => |*bt| if (bt.index == old) {
            bt.index = new;
        },
        .ret => |*maybe_vreg| if (maybe_vreg.*) |v| {
            if (v == old) maybe_vreg.* = new;
        },
        .ret_multi => |vregs| {
            for (@constCast(vregs)) |*v| {
                if (v.* == old) v.* = new;
            }
        },
        .call_result => {},
        .call => |cl| {
            for (@constCast(cl.args)) |*arg| {
                if (arg.* == old) arg.* = new;
            }
        },
        .call_indirect => |*ci| {
            if (ci.elem_idx == old) ci.elem_idx = new;
            for (@constCast(ci.args)) |*arg| {
                if (arg.* == old) arg.* = new;
            }
        },
        .call_ref => |*cr| {
            if (cr.func_ref == old) cr.func_ref = new;
            for (@constCast(cr.args)) |*arg| {
                if (arg.* == old) arg.* = new;
            }
        },
        .select => |*sel| {
            if (sel.cond == old) sel.cond = new;
            if (sel.if_true == old) sel.if_true = new;
            if (sel.if_false == old) sel.if_false = new;
        },

        // Atomic operations
        .atomic_fence => {},
        .atomic_load => |*al| if (al.base == old) {
            al.base = new;
        },
        .atomic_store => |*ast| {
            if (ast.base == old) ast.base = new;
            if (ast.val == old) ast.val = new;
        },
        .atomic_rmw => |*ar| {
            if (ar.base == old) ar.base = new;
            if (ar.val == old) ar.val = new;
        },
        .atomic_cmpxchg => |*ac| {
            if (ac.base == old) ac.base = new;
            if (ac.expected == old) ac.expected = new;
            if (ac.replacement == old) ac.replacement = new;
        },
        .atomic_notify => |*an| {
            if (an.base == old) an.base = new;
            if (an.count == old) an.count = new;
        },
        .atomic_wait => |*aw| {
            if (aw.base == old) aw.base = new;
            if (aw.expected == old) aw.expected = new;
            if (aw.timeout == old) aw.timeout = new;
        },
        .memory_copy => |*mc| {
            if (mc.dst == old) mc.dst = new;
            if (mc.src == old) mc.src = new;
            if (mc.len == old) mc.len = new;
        },
        .memory_fill => |*mf| {
            if (mf.dst == old) mf.dst = new;
            if (mf.val == old) mf.val = new;
            if (mf.len == old) mf.len = new;
        },
        .memory_size => {},
        .memory_grow => |*memory| {
            if (memory.pages == old) memory.pages = new;
        },
        .table_size => {},
        .table_get => |*tg| {
            if (tg.idx == old) tg.idx = new;
        },
        .table_set => |*ts| {
            if (ts.idx == old) ts.idx = new;
            if (ts.val == old) ts.val = new;
        },
        .table_grow => |*tg| {
            if (tg.init == old) tg.init = new;
            if (tg.delta == old) tg.delta = new;
        },
        .table_fill => |*tf| {
            if (tf.offset == old) tf.offset = new;
            if (tf.val == old) tf.val = new;
            if (tf.len == old) tf.len = new;
        },
        .ref_func => {},
        .memory_init => |*mi| {
            if (mi.dst == old) mi.dst = new;
            if (mi.src == old) mi.src = new;
            if (mi.len == old) mi.len = new;
        },
        .data_drop => {},
        .table_init => |*ti| {
            if (ti.dst == old) ti.dst = new;
            if (ti.src == old) ti.src = new;
            if (ti.len == old) ti.len = new;
        },
        .elem_drop => {},
        .phi => |edges| {
            for (@constCast(edges)) |*edge| {
                if (edge.val == old) edge.val = new;
            }
        },
        .parallel_copy => |pairs| {
            for (@constCast(pairs)) |*p| {
                if (p.src == old) p.src = new;
            }
        },

        // #672 EH ops.
        .try_table_begin, .try_table_end => {},
        .throw => |*th| {
            for (@constCast(th.args)) |*a| {
                if (a.* == old) a.* = new;
            }
        },
        .throw_ref => |*v| {
            if (v.* == old) v.* = new;
        },
    }
}

// ── Constant Folding ────────────────────────────────────────────────────────

/// Evaluate operations on constant operands at compile time.
pub fn constantFold(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    var changed = false;
    var constants = VRegMap(i64).initHint(allocator, func.next_vreg);
    defer constants.deinit();
    var rewrites = DeferredRewrites.init(func, allocator);
    defer rewrites.deinit();

    for (func.blocks.items) |*block| {
        for (block.instructions.items) |*inst| {
            switch (inst.op) {
                .iconst_32 => |v| if (inst.dest) |d| {
                    try constants.put(d, v);
                },
                .iconst_64 => |v| if (inst.dest) |d| {
                    try constants.put(d, v);
                },
                .add,
                .sub,
                .mul,
                .mulhi_s,
                .mulhi_u,
                .@"and",
                .@"or",
                .xor,
                .shl,
                .shr_s,
                .shr_u,
                .rotl,
                .rotr,
                .eq,
                .ne,
                .lt_s,
                .gt_s,
                .le_s,
                .ge_s,
                .lt_u,
                .gt_u,
                .le_u,
                .ge_u,
                .div_s,
                .div_u,
                .rem_s,
                .rem_u,
                => |bin| {
                    const dest = inst.dest orelse continue;
                    const lhs = rewrites.resolve(bin.lhs);
                    const rhs = rewrites.resolve(bin.rhs);
                    const maybe_lhs = constants.get(lhs);
                    const maybe_rhs = constants.get(rhs);

                    // Try full constant folding first.
                    if (maybe_lhs != null and maybe_rhs != null) {
                        if (evalBinOp(inst.op, maybe_lhs.?, maybe_rhs.?, inst.type)) |result| {
                            inst.type = inst.resultType();
                            if (inst.type == .i64) {
                                inst.op = .{ .iconst_64 = result };
                                try constants.put(dest, result);
                            } else {
                                // Record what the instruction produces, not the
                                // 64-bit intermediate: later folds compare it.
                                const wrapped: i32 = @truncate(result);
                                inst.op = .{ .iconst_32 = wrapped };
                                try constants.put(dest, wrapped);
                            }
                            changed = true;
                            continue;
                        }
                    }

                    // Algebraic identities: reduce to a single-operand copy.
                    if (algebraicIdentity(inst.op, maybe_lhs, maybe_rhs, inst.type, lhs, rhs)) |keep| {
                        try rewrites.record(func, dest, keep);
                        // Turn into a dead iconst; DCE will remove it on the
                        // next pipeline iteration.
                        inst.op = .{ .iconst_32 = 0 };
                        changed = true;
                    }
                },
                .eqz => |vreg| {
                    const val = constants.get(rewrites.resolve(vreg)) orelse continue;
                    const result: i64 = if (val == 0) 1 else 0;
                    if (inst.dest) |d| {
                        try constants.put(d, result);
                        inst.op = .{ .iconst_32 = @truncate(result) };
                        inst.type = .i32;
                        changed = true;
                    }
                },
                .select => |sel| {
                    const dest = inst.dest orelse continue;
                    const cond = constants.get(rewrites.resolve(sel.cond)) orelse continue;
                    const pick = rewrites.resolve(if (cond != 0) sel.if_true else sel.if_false);
                    try rewrites.record(func, dest, pick);
                    inst.op = if (inst.type == .v128) .{ .v128_const = 0 } else .{ .iconst_32 = 0 };
                    changed = true;
                },
                else => {},
            }
        }
    }
    rewrites.flush(func);
    return changed;
}

/// Return the operand to keep if this op simplifies to a copy of that
/// operand (e.g., `v + 0` → `v`, `v * 1` → `v`, `v << 0` → `v`).
fn algebraicIdentity(
    op: ir.Inst.Op,
    maybe_lhs: ?i64,
    maybe_rhs: ?i64,
    ty: ir.IrType,
    lhs_reg: ir.VReg,
    rhs_reg: ir.VReg,
) ?ir.VReg {
    const mask: u64 = if (ty == .i64) 63 else 31;
    const ones: i64 = if (ty == .i64) -1 else @as(i64, @as(i32, -1));
    // RHS-is-constant cases.
    if (maybe_rhs) |r| {
        switch (op) {
            .add, .sub, .@"or", .xor, .shl, .shr_s, .shr_u, .rotl, .rotr => {
                if ((op == .shl or op == .shr_s or op == .shr_u or op == .rotl or op == .rotr)) {
                    if ((@as(u64, @bitCast(r)) & mask) == 0) return lhs_reg;
                } else if (r == 0) return lhs_reg;
            },
            .mul => if (r == 1) return lhs_reg,
            .div_s, .div_u => if (r == 1) return lhs_reg,
            .@"and" => if (r == ones) return lhs_reg,
            else => {},
        }
    }
    // LHS-is-constant cases (for commutative ops).
    if (maybe_lhs) |l| {
        switch (op) {
            .add, .@"or", .xor => if (l == 0) return rhs_reg,
            .mul => if (l == 1) return rhs_reg,
            .@"and" => if (l == ones) return rhs_reg,
            else => {},
        }
    }
    return null;
}

fn evalBinOp(op: ir.Inst.Op, lhs: i64, rhs: i64, ty: ir.IrType) ?i64 {
    const mask: u64 = if (ty == .i64) 63 else 31;
    return switch (op) {
        .add => lhs +% rhs,
        .sub => lhs -% rhs,
        .mul => lhs *% rhs,
        .mulhi_s => if (ty == .i64) ir.mulHigh(.signed, lhs, rhs) else null,
        .mulhi_u => if (ty == .i64) ir.mulHigh(.unsigned, lhs, rhs) else null,
        .@"and" => lhs & rhs,
        .@"or" => lhs | rhs,
        .xor => lhs ^ rhs,
        .shl => blk: {
            const n: u6 = @intCast(@as(u64, @bitCast(rhs)) & mask);
            break :blk @bitCast(@as(u64, @bitCast(lhs)) << n);
        },
        .shr_s => blk: {
            const n: u6 = @intCast(@as(u64, @bitCast(rhs)) & mask);
            if (ty == .i64) break :blk lhs >> n;
            const l32: i32 = @truncate(lhs);
            break :blk @as(i64, l32 >> @as(u5, @intCast(n)));
        },
        .shr_u => blk: {
            const n: u6 = @intCast(@as(u64, @bitCast(rhs)) & mask);
            if (ty == .i64) {
                break :blk @bitCast(@as(u64, @bitCast(lhs)) >> n);
            }
            const l32: u32 = @truncate(@as(u64, @bitCast(lhs)));
            break :blk @as(i64, l32 >> @as(u5, @intCast(n)));
        },
        .rotl => blk: {
            const n: u6 = @intCast(@as(u64, @bitCast(rhs)) & mask);
            if (ty == .i64) {
                break :blk @bitCast(std.math.rotl(u64, @bitCast(lhs), n));
            }
            const l32: u32 = @truncate(@as(u64, @bitCast(lhs)));
            break :blk @as(i64, std.math.rotl(u32, l32, n));
        },
        .rotr => blk: {
            const n: u6 = @intCast(@as(u64, @bitCast(rhs)) & mask);
            if (ty == .i64) {
                break :blk @bitCast(std.math.rotr(u64, @bitCast(lhs), n));
            }
            const l32: u32 = @truncate(@as(u64, @bitCast(lhs)));
            break :blk @as(i64, std.math.rotr(u32, l32, n));
        },
        .eq => @intFromBool(lhs == rhs),
        .ne => @intFromBool(lhs != rhs),
        .lt_s => if (ty == .i64) @intFromBool(lhs < rhs) else @intFromBool(@as(i32, @truncate(lhs)) < @as(i32, @truncate(rhs))),
        .gt_s => if (ty == .i64) @intFromBool(lhs > rhs) else @intFromBool(@as(i32, @truncate(lhs)) > @as(i32, @truncate(rhs))),
        .le_s => if (ty == .i64) @intFromBool(lhs <= rhs) else @intFromBool(@as(i32, @truncate(lhs)) <= @as(i32, @truncate(rhs))),
        .ge_s => if (ty == .i64) @intFromBool(lhs >= rhs) else @intFromBool(@as(i32, @truncate(lhs)) >= @as(i32, @truncate(rhs))),
        .lt_u => if (ty == .i64) @intFromBool(@as(u64, @bitCast(lhs)) < @as(u64, @bitCast(rhs))) else @intFromBool(@as(u32, @truncate(@as(u64, @bitCast(lhs)))) < @as(u32, @truncate(@as(u64, @bitCast(rhs))))),
        .gt_u => if (ty == .i64) @intFromBool(@as(u64, @bitCast(lhs)) > @as(u64, @bitCast(rhs))) else @intFromBool(@as(u32, @truncate(@as(u64, @bitCast(lhs)))) > @as(u32, @truncate(@as(u64, @bitCast(rhs))))),
        .le_u => if (ty == .i64) @intFromBool(@as(u64, @bitCast(lhs)) <= @as(u64, @bitCast(rhs))) else @intFromBool(@as(u32, @truncate(@as(u64, @bitCast(lhs)))) <= @as(u32, @truncate(@as(u64, @bitCast(rhs))))),
        .ge_u => if (ty == .i64) @intFromBool(@as(u64, @bitCast(lhs)) >= @as(u64, @bitCast(rhs))) else @intFromBool(@as(u32, @truncate(@as(u64, @bitCast(lhs)))) >= @as(u32, @truncate(@as(u64, @bitCast(rhs))))),
        .div_s => blk: {
            if (rhs == 0) break :blk null;
            if (ty == .i64) {
                // i64 min / -1 traps; skip to be safe.
                if (lhs == std.math.minInt(i64) and rhs == -1) break :blk null;
                break :blk @divTrunc(lhs, rhs);
            }
            const l32: i32 = @truncate(lhs);
            const r32: i32 = @truncate(rhs);
            if (l32 == std.math.minInt(i32) and r32 == -1) break :blk null;
            break :blk @as(i64, @divTrunc(l32, r32));
        },
        .div_u => blk: {
            if (rhs == 0) break :blk null;
            if (ty == .i64) {
                break :blk @bitCast(@as(u64, @bitCast(lhs)) / @as(u64, @bitCast(rhs)));
            }
            const l32: u32 = @truncate(@as(u64, @bitCast(lhs)));
            const r32: u32 = @truncate(@as(u64, @bitCast(rhs)));
            break :blk @as(i64, l32 / r32);
        },
        .rem_s => blk: {
            if (rhs == 0) break :blk null;
            if (ty == .i64) {
                if (lhs == std.math.minInt(i64) and rhs == -1) break :blk 0;
                break :blk @rem(lhs, rhs);
            }
            const l32: i32 = @truncate(lhs);
            const r32: i32 = @truncate(rhs);
            if (l32 == std.math.minInt(i32) and r32 == -1) break :blk 0;
            break :blk @as(i64, @rem(l32, r32));
        },
        .rem_u => blk: {
            if (rhs == 0) break :blk null;
            if (ty == .i64) {
                break :blk @bitCast(@as(u64, @bitCast(lhs)) % @as(u64, @bitCast(rhs)));
            }
            const l32: u32 = @truncate(@as(u64, @bitCast(lhs)));
            const r32: u32 = @truncate(@as(u64, @bitCast(rhs)));
            break :blk @as(i64, l32 % r32);
        },
        else => null,
    };
}

// ── Strength Reduction ──────────────────────────────────────────────────────

/// Return the shift amount `k` if `c` is a power of two that fits
/// within a legal shift for `ir_type` (i32 → k in [1,31], i64 → k in [1,63]).
/// For i32, `c` is interpreted modulo 2^32 since wasm `i32.mul` is modular,
/// so `c = 0x80000000` (negative as i32) correctly maps to a shift of 31.
/// Returns `null` for `c == 0`, `c == 1`, non-powers-of-two, or shift
/// amounts outside the legal range.
fn powerOfTwoShift(c: i64, ir_type: ir.IrType) ?u6 {
    const u: u64 = switch (ir_type) {
        .i32 => @as(u32, @truncate(@as(u64, @bitCast(c)))),
        .i64 => @bitCast(c),
        else => return null,
    };
    if (u <= 1) return null;
    if (u & (u - 1) != 0) return null; // not a power of two
    const k: u6 = @intCast(@ctz(u));
    const max: u6 = if (ir_type == .i32) 31 else 63;
    if (k == 0 or k > max) return null;
    return k;
}

/// Rewrite `mul(x, 2^k)` → `shl(x, k)`. `imul` has higher latency than
/// `shl` on modern x86-64 (3 vs 1 cycles) and on AArch64, so this is a
/// win for both backends and for code size (no 64-bit immediate needed).
///
/// Matches when either operand of a `.mul` is defined by an `iconst_32`
/// / `iconst_64` whose value is a power of two in `[2, 2^31]` (i32) or
/// `[2, 2^63]` (i64). A new iconst for the shift amount is inserted
/// immediately before the rewritten instruction; the original constant
/// instruction is left untouched (DCE will remove it if it becomes
/// unused).
pub fn strengthReduceMul(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    var changed = false;
    var constants = VRegMap(i64).initHint(allocator, func.next_vreg);
    defer constants.deinit();

    for (func.blocks.items) |*block| {
        // Build constants map for this block (linear SSA within a block is
        // sufficient: all producers of a power-of-two constant we care about
        // are iconst_32 / iconst_64 instructions defined earlier in the same
        // block via the frontend's straight-line lowering of `i32.const`.)
        constants.clearRetainingCapacity();

        var i: usize = 0;
        while (i < block.instructions.items.len) : (i += 1) {
            const inst = block.instructions.items[i];
            switch (inst.op) {
                .iconst_32 => |v| if (inst.dest) |d| {
                    try constants.put(d, v);
                },
                .iconst_64 => |v| if (inst.dest) |d| {
                    try constants.put(d, v);
                },
                .mul => |bin| {
                    const dest = inst.dest orelse continue;
                    // Determine which operand is the constant power of two.
                    const lhs_const = constants.get(bin.lhs);
                    const rhs_const = constants.get(bin.rhs);

                    var non_const_vreg: ir.VReg = undefined;
                    var k: u6 = undefined;
                    if (rhs_const) |c| {
                        if (powerOfTwoShift(c, inst.type)) |s| {
                            non_const_vreg = bin.lhs;
                            k = s;
                        } else if (lhs_const) |lc| {
                            if (powerOfTwoShift(lc, inst.type)) |s| {
                                non_const_vreg = bin.rhs;
                                k = s;
                            } else continue;
                        } else continue;
                    } else if (lhs_const) |c| {
                        if (powerOfTwoShift(c, inst.type)) |s| {
                            non_const_vreg = bin.rhs;
                            k = s;
                        } else continue;
                    } else continue;

                    // Insert a fresh iconst for the shift amount *before* the
                    // mul, then rewrite the mul into a shl.
                    const shift_vreg = func.newVReg();
                    const shift_op: ir.Inst.Op = if (inst.type == .i64)
                        .{ .iconst_64 = @intCast(k) }
                    else
                        .{ .iconst_32 = @intCast(k) };
                    try block.instructions.insert(
                        block.allocator,
                        i,
                        .{ .op = shift_op, .dest = shift_vreg, .type = inst.type },
                    );
                    // After insertion, what was at index i is now at i+1.
                    block.instructions.items[i + 1].op = .{ .shl = .{
                        .lhs = non_const_vreg,
                        .rhs = shift_vreg,
                    } };
                    block.instructions.items[i + 1].dest = dest;
                    // Record the new shift amount constant so downstream muls
                    // in the same block can see it (harmless — value is small).
                    try constants.put(shift_vreg, @intCast(k));
                    changed = true;
                    i += 1; // skip over the newly-inserted iconst
                },
                else => {},
            }
        }
    }
    return changed;
}

/// Classification of a constant multiplier that reduces to a single
/// shift plus an add (or subtract) of the multiplicand.
const ShiftAddKind = struct { k: u6, is_plus: bool };

/// Return `{ k, is_plus }` if `c` is `2^k + 1` (is_plus=true) or
/// `2^k - 1` (is_plus=false) with `k` in the legal shift range for
/// `ir_type`. Used to recognise multipliers that reduce to
/// `(x << k) + x` or `(x << k) - x` rather than a single shift.
///
/// `k == 0` (for the plus form: C == 2) is excluded so this helper
/// does not poach cases already handled by `powerOfTwoShift`
/// (`mul x, 2` → `shl x, 1`). `k == 1` for the minus form (C == 1)
/// is a no-op multiply handled by `constantFold`.
fn shiftPlusMinusOne(c: i64, ir_type: ir.IrType) ?ShiftAddKind {
    const u: u64 = switch (ir_type) {
        .i32 => @as(u32, @truncate(@as(u64, @bitCast(c)))),
        .i64 => @bitCast(c),
        else => return null,
    };
    if (u < 3) return null;
    const max: u6 = if (ir_type == .i32) 31 else 63;

    // 2^k + 1: `u - 1` is a non-zero power of two, k = ctz(u-1), k >= 1.
    const p = u - 1;
    if (p != 0 and (p & (p - 1)) == 0) {
        const k: u6 = @intCast(@ctz(p));
        if (k >= 1 and k <= max) return .{ .k = k, .is_plus = true };
    }

    // 2^k - 1: `u + 1` is a non-zero power of two, k = ctz(u+1), k >= 2.
    // Skip when `u + 1` wraps to 0 in u64 (i.e. u == 2^64 - 1, i64 case).
    const q = u +% 1;
    if (q != 0 and (q & (q -% 1)) == 0) {
        const k: u6 = @intCast(@ctz(q));
        if (k >= 2 and k <= max) return .{ .k = k, .is_plus = false };
    }

    return null;
}

/// Rewrite `mul(x, 2^k + 1)` → `add(shl(x, k), x)` and
/// `mul(x, 2^k - 1)` → `sub(shl(x, k), x)`. This covers the common
/// small-integer multipliers — 3, 5, 7, 9, 15, 17, 31, 33, ... — that
/// turn into a single latency-1 shift + add/sub on AArch64 and x86-64
/// instead of the 3–4 cycle integer multiplier. Array indexing with
/// element sizes like 3, 5, 6 (2*3), 9, 12 is the dominant source in
/// real workloads; the pow2-only `strengthReduceMul` misses these
/// entirely.
///
/// Matches only when the constant operand of `.mul` is defined by an
/// `iconst_32` / `iconst_64` in the same block (matching
/// `strengthReduceMul`'s block-local lowering assumption). Does not
/// fire when the constant is a power of two — those are left to
/// `strengthReduceMul`.
///
/// Cost: replaces 1 mul with 2 arithmetic instructions (plus a shift
/// amount iconst that DCE / backend constant-folding will coalesce).
/// On both target backends `shl` + `add`/`sub` decode to the
/// `add x, x, x, lsl #k` style fused AArch64 instruction or an
/// `lea`/shift-add sequence on x86-64, so the net is usually a strict
/// win vs `imul`.
pub fn strengthReduceMulShiftAdd(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    var changed = false;
    var constants = VRegMap(i64).initHint(allocator, func.next_vreg);
    defer constants.deinit();

    for (func.blocks.items) |*block| {
        constants.clearRetainingCapacity();

        var i: usize = 0;
        while (i < block.instructions.items.len) : (i += 1) {
            const inst = block.instructions.items[i];
            switch (inst.op) {
                .iconst_32 => |v| if (inst.dest) |d| {
                    try constants.put(d, v);
                },
                .iconst_64 => |v| if (inst.dest) |d| {
                    try constants.put(d, v);
                },
                .mul => |bin| {
                    const dest = inst.dest orelse continue;
                    const lhs_const = constants.get(bin.lhs);
                    const rhs_const = constants.get(bin.rhs);

                    // Skip if either operand is already a power of two —
                    // `strengthReduceMul` handles that pattern and will
                    // convert it to a single `shl` which dominates this
                    // two-instruction form.
                    if (rhs_const) |rc| if (powerOfTwoShift(rc, inst.type) != null) continue;
                    if (lhs_const) |lc| if (powerOfTwoShift(lc, inst.type) != null) continue;

                    var x_vreg: ir.VReg = undefined;
                    var info: ShiftAddKind = undefined;
                    if (rhs_const) |c| {
                        if (shiftPlusMinusOne(c, inst.type)) |r| {
                            x_vreg = bin.lhs;
                            info = r;
                        } else if (lhs_const) |lc| {
                            if (shiftPlusMinusOne(lc, inst.type)) |r| {
                                x_vreg = bin.rhs;
                                info = r;
                            } else continue;
                        } else continue;
                    } else if (lhs_const) |c| {
                        if (shiftPlusMinusOne(c, inst.type)) |r| {
                            x_vreg = bin.rhs;
                            info = r;
                        } else continue;
                    } else continue;

                    // Splice in two instructions *before* the mul at index i:
                    //   [i]   iconst shift_vreg = k
                    //   [i+1] shl    shl_vreg   = x << shift_vreg
                    // and rewrite the mul (now at index i+2) to add/sub.
                    const shift_vreg = func.newVReg();
                    const shl_vreg = func.newVReg();
                    const shift_op: ir.Inst.Op = if (inst.type == .i64)
                        .{ .iconst_64 = @intCast(info.k) }
                    else
                        .{ .iconst_32 = @intCast(info.k) };
                    try block.instructions.insert(
                        block.allocator,
                        i,
                        .{ .op = shift_op, .dest = shift_vreg, .type = inst.type },
                    );
                    try block.instructions.insert(
                        block.allocator,
                        i + 1,
                        .{ .op = .{ .shl = .{ .lhs = x_vreg, .rhs = shift_vreg } }, .dest = shl_vreg, .type = inst.type },
                    );
                    if (info.is_plus) {
                        block.instructions.items[i + 2].op = .{ .add = .{ .lhs = shl_vreg, .rhs = x_vreg } };
                    } else {
                        block.instructions.items[i + 2].op = .{ .sub = .{ .lhs = shl_vreg, .rhs = x_vreg } };
                    }
                    block.instructions.items[i + 2].dest = dest;

                    try constants.put(shift_vreg, @intCast(info.k));
                    changed = true;
                    i += 2; // skip over the two newly-inserted instructions
                },
                else => {},
            }
        }
    }
    return changed;
}

// ── Compound-address LEA folding (x86-64) ───────────────────────────────────

const LeaShlInfo = struct { idx: ir.VReg, scale: u8 };

/// If `v` is defined in this block by a single-use `shl(idx, k)` with
/// `k ∈ {1,2,3}` and a non-constant `idx`, return the equivalent LEA
/// index/scale. `k == 0` is rejected: scale-1 with no displacement is a
/// plain `add`, already handled by the backend's #393 base+index fusion,
/// and folding it here would only churn the IR.
fn matchLeaShl(
    block: *ir.BasicBlock,
    defs: *const VRegMap(usize),
    constants: *const VRegMap(i64),
    use_counts: *const VRegUseCounts,
    v: ir.VReg,
) ?LeaShlInfo {
    const di = defs.get(v) orelse return null;
    switch (block.instructions.items[di].op) {
        .shl => |bin| {
            const k = constants.get(bin.rhs) orelse return null;
            if (k < 1 or k > 3) return null;
            if ((use_counts.get(v) orelse 0) != 1) return null;
            if (constants.get(bin.lhs) != null) return null;
            return .{ .idx = bin.lhs, .scale = @as(u8, 1) << @intCast(k) };
        },
        else => return null,
    }
}

fn fitsSignedI32(c: i64) bool {
    return c >= std.math.minInt(i32) and c <= std.math.maxInt(i32);
}

/// Fold compound address computation `base + index*scale + disp` into a
/// single `lea` IR op, mirroring the x86-64 `LEA` addressing mode
/// (`[base + index*scale + disp]`, scale ∈ {1,2,4,8}, disp signed 32-bit).
///
/// Two shapes are matched, per straight-line block:
///
///   Case B (with displacement):
///     add(add(base, shl(idx, k)), C)  →  lea(base, idx, 1<<k, C)
///     add(add(base, S),          C)  →  lea(base, S,   1,    C)
///   Case A (scale only):
///     add(x, shl(idx, k))            →  lea(x, idx, 1<<k, 0)
///
/// with `k ∈ {1,2,3}` (scale 2/4/8) and `C` a constant that fits a
/// signed 32-bit displacement. Case B is matched first so the combined
/// displacement form always wins over folding the inner add on its own.
///
/// Safety:
///   * `LEA` does not set flags, but wasm has no flag-dependent
///     arithmetic sequences (comparisons are explicit value-producing
///     ops), so replacing `add`/`shl` chains with a flag-free `lea`
///     never changes observable semantics.
///   * `add`, `shl` and `lea` all wrap identically mod 2^32 / 2^64, and
///     a 32-bit `lea` zero-extends into the full register — exactly the
///     i32 wasm wrapping semantics (#393). i64 folds still require the
///     displacement to fit signed 32-bit.
///   * base/index are kept as operands of the new `lea`, so the register
///     allocator (which runs after this pass) sees the correct coincident
///     liveness — this is why the fold is done at the IR level rather than
///     opportunistically at codegen time.
///
/// Only fires when the consumed intermediates (`shl`, inner `add`) are
/// single-use so the subsequent dead-code pass can remove them, making
/// every fold a strict instruction-count win. base/index must be
/// non-constant (a `LEA` base/index is a register).
pub fn foldCompoundLea(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    var changed = false;
    var func_constants = VRegMap(i64).initHint(allocator, func.next_vreg);
    defer func_constants.deinit();
    var constants = VRegMap(i64).initHint(allocator, func.next_vreg);
    defer constants.deinit();
    var defs = VRegMap(usize).initHint(allocator, func.next_vreg);
    defer defs.deinit();
    var use_counts = try buildVRegUseCounts(func, allocator);
    defer use_counts.deinit();
    var consumed = VRegMap(void).initHint(allocator, func.next_vreg);
    defer consumed.deinit();

    for (func.blocks.items) |*block| {
        for (block.instructions.items) |inst| {
            if (inst.dest) |d| {
                switch (inst.op) {
                    .iconst_32 => |v| try func_constants.put(d, v),
                    .iconst_64 => |v| try func_constants.put(d, v),
                    else => {},
                }
            }
        }
    }

    for (func.blocks.items) |*block| {
        constants.clearRetainingCapacity();
        defs.clearRetainingCapacity();
        consumed.clearRetainingCapacity();

        // Pass B (with maps built lazily top-down): the inner add and the
        // shl always precede the outer add, so `defs`/`constants` are
        // populated by the time we reach the outer add. Rewrites are done
        // in place (no index shifts, dest unchanged), so the maps stay
        // valid across mutations.
        var i: usize = 0;
        while (i < block.instructions.items.len) : (i += 1) {
            const inst = block.instructions.items[i];
            if (inst.dest) |d| {
                switch (inst.op) {
                    .iconst_32 => |v| try constants.put(d, v),
                    .iconst_64 => |v| try constants.put(d, v),
                    else => {},
                }
                try defs.put(d, i);
            }

            const bin = switch (inst.op) {
                .add => |b| b,
                else => continue,
            };
            const dest = inst.dest orelse continue;
            if (inst.type != .i32 and inst.type != .i64) continue;

            // Reassociate single-use `add(add(x, c1), c2)` -> `add(x, c1 +% c2)`
            // in place so unrolled loop accumulators collapse their constant
            // step chain into one addition.
            const outer_rhs_c = func_constants.get(bin.rhs);
            const outer_lhs_c = func_constants.get(bin.lhs);
            if ((outer_lhs_c != null) != (outer_rhs_c != null)) {
                const c2 = outer_rhs_c orelse outer_lhs_c.?;
                const p_vreg = if (outer_rhs_c != null) bin.lhs else bin.rhs;
                if (func_constants.get(p_vreg) == null and (use_counts.get(p_vreg) orelse 0) == 1) {
                    if (defs.get(p_vreg)) |p_di| {
                        const p_inst = block.instructions.items[p_di];
                        if (p_inst.type == inst.type and p_inst.op == .add) {
                            const p_bin = p_inst.op.add;
                            const inner_rhs_c = func_constants.get(p_bin.rhs);
                            const inner_lhs_c = func_constants.get(p_bin.lhs);
                            if ((inner_lhs_c != null) != (inner_rhs_c != null)) {
                                const c1 = inner_rhs_c orelse inner_lhs_c.?;
                                const x_vreg = if (inner_rhs_c != null) p_bin.lhs else p_bin.rhs;
                                const raw_sum = c1 +% c2;
                                const sum: i64 = if (inst.type == .i64)
                                    raw_sum
                                else
                                    @as(i64, @as(i32, @truncate(raw_sum)));
                                if (fitsSignedI32(sum) and sum != 0) {
                                    block.instructions.items[p_di].op = if (inst.type == .i64)
                                        .{ .iconst_64 = sum }
                                    else
                                        .{ .iconst_32 = @truncate(sum) };
                                    try constants.put(p_vreg, sum);
                                    try func_constants.put(p_vreg, sum);
                                    _ = defs.remove(p_vreg);
                                    block.instructions.items[i].op = .{ .add = .{
                                        .lhs = x_vreg,
                                        .rhs = p_vreg,
                                    } };
                                    block.instructions.items[i].dest = dest;
                                    try defs.put(dest, i);
                                    changed = true;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }

            // Outer add(P, C): identify the constant operand C and the
            // non-constant intermediate P = add(base, S).
            var p_vreg: ir.VReg = undefined;
            var disp: i64 = undefined;
            if (constants.get(bin.rhs)) |c| {
                p_vreg = bin.lhs;
                disp = c;
            } else if (constants.get(bin.lhs)) |c| {
                p_vreg = bin.rhs;
                disp = c;
            } else continue;
            if (!fitsSignedI32(disp)) continue;
            if (constants.get(p_vreg) != null) continue;
            if ((use_counts.get(p_vreg) orelse 0) != 1) continue;

            const p_di = defs.get(p_vreg) orelse continue;
            const p_bin = switch (block.instructions.items[p_di].op) {
                .add => |b| b,
                else => continue,
            };

            // Choose (base, index, scale): prefer a foldable shl on either
            // operand of the inner add; otherwise fall back to scale-1.
            var base: ir.VReg = undefined;
            var index: ir.VReg = undefined;
            var scale: u8 = 1;
            if (matchLeaShl(block, &defs, &constants, &use_counts, p_bin.rhs)) |s| {
                base = p_bin.lhs;
                index = s.idx;
                scale = s.scale;
            } else if (matchLeaShl(block, &defs, &constants, &use_counts, p_bin.lhs)) |s| {
                base = p_bin.rhs;
                index = s.idx;
                scale = s.scale;
            } else {
                base = p_bin.lhs;
                index = p_bin.rhs;
                scale = 1;
            }
            if (constants.get(base) != null or constants.get(index) != null) continue;

            block.instructions.items[i].op = .{ .lea = .{
                .base = base,
                .index = index,
                .scale = scale,
                .disp = @intCast(disp),
            } };
            block.instructions.items[i].dest = dest;
            try consumed.put(p_vreg, {}); // inner add is now dead
            changed = true;
        }

        // Pass A (scale only): fold add(x, shl(idx, k)) that was not already
        // absorbed into a Case B displacement fold. Skip the inner adds
        // consumed above — they are dead and awaiting DCE.
        i = 0;
        while (i < block.instructions.items.len) : (i += 1) {
            const inst = block.instructions.items[i];
            const bin = switch (inst.op) {
                .add => |b| b,
                else => continue,
            };
            const dest = inst.dest orelse continue;
            if (inst.type != .i32 and inst.type != .i64) continue;
            if (consumed.contains(dest)) continue;

            var base: ir.VReg = undefined;
            var info: LeaShlInfo = undefined;
            if (matchLeaShl(block, &defs, &constants, &use_counts, bin.rhs)) |s| {
                base = bin.lhs;
                info = s;
            } else if (matchLeaShl(block, &defs, &constants, &use_counts, bin.lhs)) |s| {
                base = bin.rhs;
                info = s;
            } else continue;
            if (constants.get(base) != null) continue;

            block.instructions.items[i].op = .{ .lea = .{
                .base = base,
                .index = info.idx,
                .scale = info.scale,
                .disp = 0,
            } };
            block.instructions.items[i].dest = dest;
            changed = true;
        }
    }
    return changed;
}

// ── Dead Code Elimination ───────────────────────────────────────────────────

/// Rewrite `div_u(x, 2^k)` → `shr_u(x, k)` and `rem_u(x, 2^k)` → `and(x, 2^k - 1)`.
/// Unsigned integer division and modulo by a power-of-two constant
/// divisor are equivalent to a shift and a mask, which are ~5-10× faster
/// than the hardware divider on both x86-64 and AArch64 and avoid the
/// microarchitectural div-unit pressure.
///
/// Only rewrites when the rhs is produced by an `iconst_32` /
/// `iconst_64` defined earlier in the same block (matches
/// `strengthReduceMul`'s straight-line lowering assumption). Signed
/// `div_s`/`rem_s` are intentionally NOT handled here — they require
/// rounding-toward-zero bias adjustment for negative dividends which is
/// several additional ops; those patterns are better left to a dedicated
/// magic-number pass.
///
/// Safety: `powerOfTwoShift` rejects c == 0, so we never rewrite a
/// division that could trap at runtime; c == 1 is also rejected (the
/// result would be `x` / `0` which the existing `constantFold` handles
/// algebraically if it fires). Float div/rem are unchanged (not
/// integer, `powerOfTwoShift` returns null).
pub fn strengthReduceDivRem(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    var changed = false;
    var constants = VRegMap(i64).initHint(allocator, func.next_vreg);
    defer constants.deinit();

    for (func.blocks.items) |*block| {
        constants.clearRetainingCapacity();

        var i: usize = 0;
        while (i < block.instructions.items.len) : (i += 1) {
            const inst = block.instructions.items[i];
            switch (inst.op) {
                .iconst_32 => |v| if (inst.dest) |d| {
                    try constants.put(d, v);
                },
                .iconst_64 => |v| if (inst.dest) |d| {
                    try constants.put(d, v);
                },
                .div_u => |bin| {
                    const dest = inst.dest orelse continue;
                    if (inst.type != .i32 and inst.type != .i64) continue;
                    const rhs_const = constants.get(bin.rhs) orelse continue;

                    if (powerOfTwoShift(rhs_const, inst.type)) |k| {
                        // Power-of-two: x / 2^k → x >> k
                        const shift_vreg = func.newVReg();
                        const shift_op: ir.Inst.Op = if (inst.type == .i64)
                            .{ .iconst_64 = @intCast(k) }
                        else
                            .{ .iconst_32 = @intCast(k) };
                        try block.instructions.insert(
                            block.allocator,
                            i,
                            .{ .op = shift_op, .dest = shift_vreg, .type = inst.type },
                        );
                        block.instructions.items[i + 1].op = .{ .shr_u = .{
                            .lhs = bin.lhs,
                            .rhs = shift_vreg,
                        } };
                        block.instructions.items[i + 1].dest = dest;
                        try constants.put(shift_vreg, @intCast(k));
                        changed = true;
                        i += 1;
                    } else if (inst.type == .i32 and rhs_const > 1) {
                        // Non-power-of-two i32: reciprocal multiply via i64.
                        //   ext = extend_i32_u(x)
                        //   prod = mul(ext, magic)
                        //   hi = shr_u(prod, 32 + shift)
                        //   result = wrap_i64(hi)
                        const d_u32: u32 = @bitCast(@as(i32, @truncate(rhs_const)));
                        const magic = computeMagicU32(d_u32) orelse continue;

                        const v_ext = func.newVReg();
                        const v_magic = func.newVReg();
                        const v_prod = func.newVReg();
                        const v_shift = func.newVReg();
                        const v_hi = func.newVReg();

                        const shift_amt: i64 = 32 + @as(i64, magic.shift);

                        // Insert 5 instructions before the div_u, then replace it.
                        const insts = [_]ir.Inst{
                            .{ .op = .{ .extend_i32_u = bin.lhs }, .dest = v_ext, .type = .i64 },
                            .{ .op = .{ .iconst_64 = @bitCast(magic.magic) }, .dest = v_magic, .type = .i64 },
                            .{ .op = .{ .mul = .{ .lhs = v_ext, .rhs = v_magic } }, .dest = v_prod, .type = .i64 },
                            .{ .op = .{ .iconst_64 = shift_amt }, .dest = v_shift, .type = .i64 },
                            .{ .op = .{ .shr_u = .{ .lhs = v_prod, .rhs = v_shift } }, .dest = v_hi, .type = .i64 },
                        };
                        for (insts) |new_inst| {
                            try block.instructions.insert(block.allocator, i, new_inst);
                            i += 1;
                        }
                        // Replace div_u with wrap_i64.
                        block.instructions.items[i].op = .{ .wrap_i64 = v_hi };
                        block.instructions.items[i].dest = dest;
                        block.instructions.items[i].type = .i32;
                        changed = true;
                    }
                },
                .rem_u => |bin| {
                    const dest = inst.dest orelse continue;
                    if (inst.type != .i32 and inst.type != .i64) continue;
                    const rhs_const = constants.get(bin.rhs) orelse continue;

                    if (powerOfTwoShift(rhs_const, inst.type)) |k| {
                        // Power-of-two: x % 2^k → x & (2^k - 1)
                        const mask_u: u64 = (@as(u64, 1) << k) - 1;
                        const mask_vreg = func.newVReg();
                        const mask_op: ir.Inst.Op = if (inst.type == .i64)
                            .{ .iconst_64 = @bitCast(mask_u) }
                        else
                            .{ .iconst_32 = @bitCast(@as(u32, @truncate(mask_u))) };
                        try block.instructions.insert(
                            block.allocator,
                            i,
                            .{ .op = mask_op, .dest = mask_vreg, .type = inst.type },
                        );
                        block.instructions.items[i + 1].op = .{ .@"and" = .{
                            .lhs = bin.lhs,
                            .rhs = mask_vreg,
                        } };
                        block.instructions.items[i + 1].dest = dest;
                        try constants.put(mask_vreg, @as(i64, @bitCast(mask_u)));
                        changed = true;
                        i += 1;
                    } else if (inst.type == .i32 and rhs_const > 1) {
                        // Non-power-of-two i32: x % d = x - (x / d) * d
                        const d_u32: u32 = @bitCast(@as(i32, @truncate(rhs_const)));
                        const magic = computeMagicU32(d_u32) orelse continue;

                        const v_ext = func.newVReg();
                        const v_magic = func.newVReg();
                        const v_prod = func.newVReg();
                        const v_shift = func.newVReg();
                        const v_hi = func.newVReg();
                        const v_q = func.newVReg();
                        const v_d = func.newVReg();
                        const v_qd = func.newVReg();

                        const shift_amt: i64 = 32 + @as(i64, magic.shift);

                        const insts = [_]ir.Inst{
                            .{ .op = .{ .extend_i32_u = bin.lhs }, .dest = v_ext, .type = .i64 },
                            .{ .op = .{ .iconst_64 = @bitCast(magic.magic) }, .dest = v_magic, .type = .i64 },
                            .{ .op = .{ .mul = .{ .lhs = v_ext, .rhs = v_magic } }, .dest = v_prod, .type = .i64 },
                            .{ .op = .{ .iconst_64 = shift_amt }, .dest = v_shift, .type = .i64 },
                            .{ .op = .{ .shr_u = .{ .lhs = v_prod, .rhs = v_shift } }, .dest = v_hi, .type = .i64 },
                            .{ .op = .{ .wrap_i64 = v_hi }, .dest = v_q, .type = .i32 },
                            .{ .op = .{ .iconst_32 = @bitCast(d_u32) }, .dest = v_d, .type = .i32 },
                            .{ .op = .{ .mul = .{ .lhs = v_q, .rhs = v_d } }, .dest = v_qd, .type = .i32 },
                        };
                        for (insts) |new_inst| {
                            try block.instructions.insert(block.allocator, i, new_inst);
                            i += 1;
                        }
                        // Replace rem_u with sub(x, q*d).
                        block.instructions.items[i].op = .{ .sub = .{
                            .lhs = bin.lhs,
                            .rhs = v_qd,
                        } };
                        block.instructions.items[i].dest = dest;
                        block.instructions.items[i].type = .i32;
                        changed = true;
                    }
                },
                else => {},
            }
        }
    }
    return changed;
}

/// Magic number for unsigned 32-bit division by constant `d`.
/// Returns (magic_multiplier, post_shift) such that for all 0 ≤ x < 2^32:
///     x / d == (u64(x) * magic) >> (32 + post_shift)
/// Based on "Hacker's Delight" §10-8 (unsigned division).
fn computeMagicU32(d: u32) ?struct { magic: u64, shift: u6 } {
    if (d == 0 or d == 1) return null;
    // Power of two is handled by the shift path.
    if (d & (d - 1) == 0) return null;

    // The lowering uses one wrapping i64 multiply. Divisors requiring a wider
    // product or an add/correction step are left alone.
    var s: u6 = 0;
    while (s < 32) : (s += 1) {
        const shift_amt: u7 = @as(u7, 32) + s;
        const pow: u64 = @as(u64, 1) << @as(u6, @intCast(shift_amt));
        const m = pow / d + @intFromBool(pow % d != 0);
        if (m > std.math.maxInt(u64) / std.math.maxInt(u32)) return null;

        // The ceil reciprocal is exact for all u32 dividends at this shift
        // when 0 < m*d - 2^(32+s) <= 2^s.
        const product = m * @as(u64, d);
        if (product > pow and product - pow <= (@as(u64, 1) << s))
            return .{ .magic = m, .shift = s };
    }
    return null;
}

/// Value-independent algebraic simplifications. Complements
/// `constantFold` (which only fires when a concrete constant operand
/// is visible) by exploiting the fact that `x op x` often reduces to
/// a constant or to `x` itself, regardless of `x`'s value:
///
///   sub x, x        -> 0
///   xor x, x        -> 0
///   and x, x        -> x
///   or  x, x        -> x
///   eq  x, x        -> 1
///   ne  x, x        -> 0
///   lt_s/lt_u x, x  -> 0
///   gt_s/gt_u x, x  -> 0
///   le_s/le_u x, x  -> 1
///   ge_s/ge_u x, x  -> 1
///
/// These patterns appear after `forwardLocalGet` or `commonSubexprElimination`
/// coalesce two vregs into one (e.g. a loop guard that was already
/// proven earlier). They are all sound without value knowledge:
///
/// - None of the integer operations above trap (div/rem are deliberately
///   excluded — `x/x` traps when x == 0).
/// - Float compares are deliberately excluded — `NaN == NaN` is false,
///   so `f_eq x, x` does not reduce to 1.
/// - Operations that reduce to a constant leave the original dest in
///   place (now produced by an `iconst_*`); users see the new value.
/// - Operations that reduce to `x` rewrite uses via `replaceVReg` and
///   leave an `iconst_32 = 0` placeholder for `deadCodeElimination` to
///   sweep, matching the convention used by `constantFold`.
pub fn algebraicSimplify(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    var changed = false;

    const n_vregs: usize = @intCast(func.next_vreg);
    const n_locals: usize = @max(func.param_count, func.local_count);

    const possible_ones = try allocator.alloc(u64, n_vregs);
    defer allocator.free(possible_ones);
    @memset(possible_ones, 0);

    const def_counts = try allocator.alloc(u8, n_vregs);
    defer allocator.free(def_counts);
    @memset(def_counts, 0);

    const known_const = try allocator.alloc(?i64, n_vregs);
    defer allocator.free(known_const);
    @memset(known_const, null);

    const local_possible_ones = try allocator.alloc(u64, n_locals);
    defer allocator.free(local_possible_ones);

    const local_has_set = try allocator.alloc(bool, n_locals);
    defer allocator.free(local_has_set);
    @memset(local_has_set, false);

    for (func.blocks.items) |*block| {
        for (block.instructions.items) |inst| {
            if (inst.dest) |d| {
                if (d < n_vregs) {
                    def_counts[d] +|= 1;
                    switch (inst.op) {
                        .iconst_32 => |c| known_const[d] = c,
                        .iconst_64 => |c| known_const[d] = c,
                        else => {},
                    }
                }
            }
            switch (inst.op) {
                .parallel_copy => |pairs| {
                    for (pairs) |pair| {
                        if (pair.dst < n_vregs) def_counts[pair.dst] = 2;
                    }
                },
                .local_set => |ls| {
                    if (ls.idx < n_locals) local_has_set[ls.idx] = true;
                },
                else => {},
            }
        }
    }

    for (0..n_vregs) |v| {
        if (def_counts[v] != 1) {
            possible_ones[v] = ~@as(u64, 0);
            known_const[v] = null;
        }
    }
    for (0..n_locals) |i| {
        local_possible_ones[i] = if (i < func.param_count or !local_has_set[i]) ~@as(u64, 0) else 0;
    }

    var reached_fixpoint = false;
    var iter: u32 = 0;
    while (iter < 6) : (iter += 1) {
        var iter_changed = false;
        for (func.blocks.items) |*block| {
            for (block.instructions.items) |inst| {
                if (inst.op == .local_set) {
                    const ls = inst.op.local_set;
                    if (ls.idx >= func.param_count and ls.idx < local_possible_ones.len) {
                        const val_ones = if (ls.val < n_vregs) possible_ones[ls.val] else ~@as(u64, 0);
                        if ((local_possible_ones[ls.idx] | val_ones) != local_possible_ones[ls.idx]) {
                            local_possible_ones[ls.idx] |= val_ones;
                            iter_changed = true;
                        }
                    }
                    continue;
                }
                const d = inst.dest orelse continue;
                if (d >= n_vregs or def_counts[d] != 1) continue;
                const type_mask: u64 = if (inst.type == .i32) 0xFFFF_FFFF else ~@as(u64, 0);
                const raw_mask: u64 = switch (inst.op) {
                    .iconst_32 => |c| @as(u32, @bitCast(c)),
                    .iconst_64 => |c| @as(u64, @bitCast(c)),
                    .load => |ld| if (!ld.sign_extend) switch (ld.size) {
                        1 => 0xFF,
                        2 => 0xFFFF,
                        4 => 0xFFFF_FFFF,
                        else => type_mask,
                    } else type_mask,
                    .@"and" => |bin| (if (bin.lhs < n_vregs) possible_ones[bin.lhs] else ~@as(u64, 0)) &
                        (if (bin.rhs < n_vregs) possible_ones[bin.rhs] else ~@as(u64, 0)),
                    .@"or", .xor => |bin| (if (bin.lhs < n_vregs) possible_ones[bin.lhs] else ~@as(u64, 0)) |
                        (if (bin.rhs < n_vregs) possible_ones[bin.rhs] else ~@as(u64, 0)),
                    .shr_u => |bin| blk: {
                        const lhs_ones = (if (bin.lhs < n_vregs) possible_ones[bin.lhs] else ~@as(u64, 0)) & type_mask;
                        if (bin.rhs < n_vregs) {
                            if (known_const[bin.rhs]) |c| {
                                if (inst.type == .i32) {
                                    const sh: u5 = @truncate(@as(u32, @bitCast(@as(i32, @truncate(c)))));
                                    break :blk lhs_ones >> sh;
                                } else if (inst.type == .i64) {
                                    const sh: u6 = @truncate(@as(u64, @bitCast(c)));
                                    break :blk lhs_ones >> sh;
                                }
                            }
                        }
                        break :blk type_mask;
                    },
                    .shl => |bin| blk: {
                        const lhs_ones = if (bin.lhs < n_vregs) possible_ones[bin.lhs] else ~@as(u64, 0);
                        if (bin.rhs < n_vregs) {
                            if (known_const[bin.rhs]) |c| {
                                if (inst.type == .i32) {
                                    const sh: u5 = @truncate(@as(u32, @bitCast(@as(i32, @truncate(c)))));
                                    break :blk (lhs_ones << sh) & type_mask;
                                } else if (inst.type == .i64) {
                                    const sh: u6 = @truncate(@as(u64, @bitCast(c)));
                                    break :blk (lhs_ones << sh) & type_mask;
                                }
                            }
                        }
                        break :blk type_mask;
                    },
                    .extend_i32_u, .wrap_i64 => |src| (if (src < n_vregs) possible_ones[src] else ~@as(u64, 0)) & 0xFFFF_FFFF,
                    .eq, .ne, .lt_s, .lt_u, .gt_s, .gt_u, .le_s, .le_u, .ge_s, .ge_u, .eqz, .f_eq, .f_ne, .f_lt, .f_gt, .f_le, .f_ge => 1,
                    .select => |sel| (if (sel.if_true < n_vregs) possible_ones[sel.if_true] else ~@as(u64, 0)) |
                        (if (sel.if_false < n_vregs) possible_ones[sel.if_false] else ~@as(u64, 0)),
                    .local_get => |idx| if (idx < local_possible_ones.len) local_possible_ones[idx] else type_mask,
                    else => type_mask,
                };
                const new_mask = raw_mask & type_mask;
                if ((possible_ones[d] | new_mask) != possible_ones[d]) {
                    possible_ones[d] |= new_mask;
                    iter_changed = true;
                }
            }
        }
        if (!iter_changed) {
            reached_fixpoint = true;
            break;
        }
    }

    var rewrites = DeferredRewrites.init(func, allocator);
    defer rewrites.deinit();
    for (func.blocks.items) |*block| {
        for (block.instructions.items) |*inst| {
            const dest = inst.dest orelse continue;
            const is_int = inst.type == .i32 or inst.type == .i64;
            if (!is_int) continue;

            switch (inst.op) {
                .sub, .xor => |operands| {
                    const bin = rewrites.resolvePair(operands);
                    if (bin.lhs != bin.rhs) continue;
                    if (inst.type == .i64) {
                        inst.op = .{ .iconst_64 = 0 };
                    } else {
                        inst.op = .{ .iconst_32 = 0 };
                    }
                    changed = true;
                },
                .@"and" => |operands| {
                    const bin = rewrites.resolvePair(operands);
                    if (bin.lhs == bin.rhs) {
                        const keep = bin.lhs;
                        try rewrites.record(func, dest, keep);
                        inst.op = if (inst.type == .i64) .{ .iconst_64 = 0 } else .{ .iconst_32 = 0 };
                        changed = true;
                        continue;
                    }
                    if (reached_fixpoint and bin.lhs < n_vregs and bin.rhs < n_vregs) {
                        const type_mask: u64 = if (inst.type == .i32) 0xFFFF_FFFF else ~@as(u64, 0);
                        if (known_const[bin.rhs]) |c| {
                            const mask: u64 = @as(u64, @bitCast(c)) & type_mask;
                            if ((possible_ones[bin.lhs] & ~mask) == 0) {
                                try rewrites.record(func, dest, bin.lhs);
                                inst.op = if (inst.type == .i64) .{ .iconst_64 = 0 } else .{ .iconst_32 = 0 };
                                changed = true;
                                continue;
                            }
                        }
                        if (known_const[bin.lhs]) |c| {
                            const mask: u64 = @as(u64, @bitCast(c)) & type_mask;
                            if ((possible_ones[bin.rhs] & ~mask) == 0) {
                                try rewrites.record(func, dest, bin.rhs);
                                inst.op = if (inst.type == .i64) .{ .iconst_64 = 0 } else .{ .iconst_32 = 0 };
                                changed = true;
                                continue;
                            }
                        }
                    }
                },
                .@"or" => |operands| {
                    const bin = rewrites.resolvePair(operands);
                    if (bin.lhs != bin.rhs) continue;
                    const keep = bin.lhs;
                    try rewrites.record(func, dest, keep);
                    inst.op = .{ .iconst_32 = 0 };
                    changed = true;
                },
                .eq, .le_s, .le_u, .ge_s, .ge_u => |operands| {
                    const bin = rewrites.resolvePair(operands);
                    if (bin.lhs != bin.rhs) continue;
                    inst.op = .{ .iconst_32 = 1 };
                    inst.type = .i32;
                    changed = true;
                },
                .ne, .lt_s, .lt_u, .gt_s, .gt_u => |operands| {
                    const bin = rewrites.resolvePair(operands);
                    if (bin.lhs != bin.rhs) continue;
                    inst.op = .{ .iconst_32 = 0 };
                    inst.type = .i32;
                    changed = true;
                },
                else => {},
            }
        }
    }

    rewrites.flush(func);
    return changed;
}

pub fn hasSideEffect(inst: ir.Inst) bool {
    return switch (inst.op) {
        .store,
        .v128_store,
        .v128_store_lane,
        .local_set,
        .global_set,
        .call,
        .call_indirect,
        .call_ref,
        .ret,
        .ret_multi,
        .br,
        .br_if,
        .br_table,
        .@"unreachable",
        .atomic_fence,
        .atomic_load,
        .atomic_store,
        .atomic_rmw,
        .atomic_cmpxchg,
        .atomic_notify,
        .atomic_wait,
        .memory_copy,
        .memory_fill,
        .memory_grow,
        .memory_init,
        .data_drop,
        .table_init,
        .elem_drop,
        .table_set,
        .table_grow,
        .table_fill,
        .throw,
        .throw_ref,
        .try_table_begin,
        .try_table_end,
        => true,
        // Trapping ops: must not be removed even if result is unused.
        .load,
        .v128_load,
        .v128_load_splat,
        .v128_load_zero,
        .v128_load_extend,
        .v128_load_lane,
        .table_get,
        .div_u,
        .rem_u,
        .trunc_f32_s,
        .trunc_f32_u,
        .trunc_f64_s,
        .trunc_f64_u,
        => true,
        // div_s/rem_s trap for integers but not floats (float div produces NaN/Inf).
        .div_s, .rem_s => inst.type != .f32 and inst.type != .f64,
        else => false,
    };
}

// ── Common Subexpression Elimination ────────────────────────────────────────

/// Dominator-scoped CSE: deduplicate identical pure, non-trapping
/// instructions across basic blocks using the dominator tree.
///
/// Walks the dominator tree in DFS order, maintaining a scoped
/// expression table. When a dominated block computes an expression
/// already available from a dominator, the redundant def's uses are
/// rewritten to the earlier def via `replaceVReg`. The now-dead
/// instruction is left in place for `deadCodeElimination` to clean up.
///
/// This strictly subsumes block-local CSE: within a single block the
/// table accumulates entries exactly as the old linear scan did, but
/// entries also propagate down to dom-tree children and are restored
/// (snapshot/restore) when backtracking — the same pattern used by
/// `elideRedundantBoundsChecks`.
///
/// Safety (SSA): each VReg has exactly one definition. If block A
/// dominates block B, then A also dominates every use of B's defs
/// (because the def in B dominates its own uses, and A dominates B).
/// Therefore `replaceVReg(func, v_B, v_A)` is globally correct.
///
/// History: a prior cross-block CSE was reverted because codegen
/// iterated blocks in raw id order, not RPO. PR #195 fixed block
/// ordering and emission order, making this safe again.
pub fn commonSubexprElimination(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    // Expression table: flat append-only list with snapshot/restore.
    const ExprEntry = struct { inst: ir.Inst, dest: ir.VReg };

    const Visitor = struct {
        table: std.ArrayList(ExprEntry),
        allocator: std.mem.Allocator,

        pub fn snapshot(self: *@This()) usize {
            return self.table.items.len;
        }

        pub fn restore(self: *@This(), snap_len: usize) void {
            self.table.shrinkRetainingCapacity(snap_len);
        }

        pub fn onInstruction(
            self: *@This(),
            ir_func: *ir.IrFunction,
            _: ir.BlockId,
            _: usize,
            inst: *ir.Inst,
            _: *LoadFrameStack,
        ) !LoadForwardingDomWalkInstructionResult {
            if (inst.dest == null or hasSideEffect(inst.*) or !isPure(inst.*)) return .unchanged;

            // Scan table backwards for nearest dominating match.
            // Later entries are from closer ancestors, so backwards
            // scan picks the nearest def and minimises live-range
            // inflation.
            var k: usize = self.table.items.len;
            while (k > 0) {
                k -= 1;
                const entry = &self.table.items[k];
                if (entry.inst.type == inst.type and sameOp(entry.inst, inst.*)) {
                    replaceVReg(ir_func, inst.dest.?, entry.dest);
                    return .changed;
                }
            }

            try self.table.append(self.allocator, .{ .inst = inst.*, .dest = inst.dest.? });
            return .unchanged;
        }
    };

    var visitor = Visitor{ .table = .empty, .allocator = allocator };
    defer visitor.table.deinit(allocator);
    return try LoadForwardingDomWalk(Visitor).run(&visitor, func, allocator);
}

pub fn isPure(inst: ir.Inst) bool {
    return switch (inst.op) {
        .iconst_32,
        .iconst_64,
        .fconst_32,
        .fconst_64,
        .v128_const,
        .add,
        .sub,
        .mul,
        .mulhi_s,
        .mulhi_u,
        .add128_hi,
        .sub128_hi,
        .div_s,
        .div_u,
        .rem_s,
        .rem_u,
        .@"and",
        .@"or",
        .xor,
        .shl,
        .shr_s,
        .shr_u,
        .rotl,
        .rotr,
        .eq,
        .ne,
        .lt_s,
        .lt_u,
        .gt_s,
        .gt_u,
        .le_s,
        .le_u,
        .ge_s,
        .ge_u,
        .clz,
        .ctz,
        .popcnt,
        .eqz,
        .wrap_i64,
        .extend_i32_s,
        .extend_i32_u,
        .extend8_s,
        .extend16_s,
        .extend32_s,
        .f_neg,
        .f_abs,
        .f_sqrt,
        .f_ceil,
        .f_floor,
        .f_trunc,
        .f_nearest,
        .f_min,
        .f_max,
        .f_copysign,
        .f_eq,
        .f_ne,
        .f_lt,
        .f_gt,
        .f_le,
        .f_ge,
        .trunc_f32_s,
        .trunc_f32_u,
        .trunc_f64_s,
        .trunc_f64_u,
        .convert_s,
        .convert_u,
        .convert_i32_s,
        .convert_i64_s,
        .convert_i32_u,
        .convert_i64_u,
        .demote_f64,
        .promote_f32,
        .reinterpret,
        .trunc_sat_f32_s,
        .trunc_sat_f32_u,
        .trunc_sat_f64_s,
        .trunc_sat_f64_u,
        .v128_not,
        .v128_any_true,
        .simd_all_true,
        .simd_bitmask,
        .v128_bitwise,
        .v128_bitselect,
        .simd_relaxed_unary,
        .simd_relaxed_binary,
        .simd_relaxed_ternary,
        .i32x4_binop,
        .i32x4_unop,
        .i32x4_extadd_pairwise_i16x8,
        .i32x4_dot_i16x8_s,
        .i32x4_extend_i16x8,
        .f32x4_unop,
        .f32x4_binop,
        .f32x4_convert_i32x4,
        .i32x4_trunc_sat,
        .f32x4_demote_f64x2_zero,
        .f32x4_splat,
        .f32x4_extract_lane,
        .f32x4_replace_lane,
        .i32x4_extmul_i16x8,
        .i32x4_shift,
        .i32x4_splat,
        .i32x4_extract_lane,
        .i32x4_replace_lane,
        .i8x16_binop,
        .i8x16_shuffle,
        .i8x16_swizzle,
        .i8x16_unop,
        .i8x16_shift,
        .i8x16_splat,
        .i8x16_extract_lane,
        .i8x16_replace_lane,
        .i8x16_narrow_i16x8,
        .i16x8_binop,
        .i16x8_unop,
        .i16x8_extadd_pairwise_i8x16,
        .i16x8_extend_i8x16,
        .i16x8_extmul_i8x16,
        .i16x8_narrow_i32x4,
        .i16x8_shift,
        .i16x8_splat,
        .i16x8_extract_lane,
        .i16x8_replace_lane,
        .i64x2_binop,
        .f64x2_binop,
        .f64x2_unop,
        .f64x2_convert_low_i32x4,
        .f64x2_promote_low_f32x4,
        .i64x2_unop,
        .i64x2_extend_i32x4,
        .i64x2_extmul_i32x4,
        .i64x2_shift,
        .i64x2_splat,
        .i64x2_extract_lane,
        .i64x2_replace_lane,
        .f64x2_splat,
        .f64x2_extract_lane,
        .f64x2_replace_lane,
        => true,
        else => false,
    };
}

pub fn sameOp(a: ir.Inst, b: ir.Inst) bool {
    const TagType = std.meta.Tag(ir.Inst.Op);
    if (@as(TagType, a.op) != @as(TagType, b.op)) return false;
    return switch (a.op) {
        // Constants
        .iconst_32 => |v| v == b.op.iconst_32,
        .iconst_64 => |v| v == b.op.iconst_64,
        .fconst_32 => |v| @as(u32, @bitCast(v)) == @as(u32, @bitCast(b.op.fconst_32)),
        .fconst_64 => |v| @as(u64, @bitCast(v)) == @as(u64, @bitCast(b.op.fconst_64)),
        .v128_const => |v| v == b.op.v128_const,
        // Binary integer arithmetic / logic / shifts / rotations
        .add => |bin| bin.lhs == b.op.add.lhs and bin.rhs == b.op.add.rhs,
        .sub => |bin| bin.lhs == b.op.sub.lhs and bin.rhs == b.op.sub.rhs,
        .mul => |bin| bin.lhs == b.op.mul.lhs and bin.rhs == b.op.mul.rhs,
        .mulhi_s => |bin| bin.lhs == b.op.mulhi_s.lhs and bin.rhs == b.op.mulhi_s.rhs,
        .mulhi_u => |bin| bin.lhs == b.op.mulhi_u.lhs and bin.rhs == b.op.mulhi_u.rhs,
        .add128_hi => |w| std.meta.eql(w, b.op.add128_hi),
        .sub128_hi => |w| std.meta.eql(w, b.op.sub128_hi),
        .@"and" => |bin| bin.lhs == b.op.@"and".lhs and bin.rhs == b.op.@"and".rhs,
        .@"or" => |bin| bin.lhs == b.op.@"or".lhs and bin.rhs == b.op.@"or".rhs,
        .xor => |bin| bin.lhs == b.op.xor.lhs and bin.rhs == b.op.xor.rhs,
        .shl => |bin| bin.lhs == b.op.shl.lhs and bin.rhs == b.op.shl.rhs,
        .shr_s => |bin| bin.lhs == b.op.shr_s.lhs and bin.rhs == b.op.shr_s.rhs,
        .shr_u => |bin| bin.lhs == b.op.shr_u.lhs and bin.rhs == b.op.shr_u.rhs,
        .rotl => |bin| bin.lhs == b.op.rotl.lhs and bin.rhs == b.op.rotl.rhs,
        .rotr => |bin| bin.lhs == b.op.rotr.lhs and bin.rhs == b.op.rotr.rhs,
        // Integer comparisons
        .eq => |bin| bin.lhs == b.op.eq.lhs and bin.rhs == b.op.eq.rhs,
        .ne => |bin| bin.lhs == b.op.ne.lhs and bin.rhs == b.op.ne.rhs,
        .lt_s => |bin| bin.lhs == b.op.lt_s.lhs and bin.rhs == b.op.lt_s.rhs,
        .lt_u => |bin| bin.lhs == b.op.lt_u.lhs and bin.rhs == b.op.lt_u.rhs,
        .gt_s => |bin| bin.lhs == b.op.gt_s.lhs and bin.rhs == b.op.gt_s.rhs,
        .gt_u => |bin| bin.lhs == b.op.gt_u.lhs and bin.rhs == b.op.gt_u.rhs,
        .le_s => |bin| bin.lhs == b.op.le_s.lhs and bin.rhs == b.op.le_s.rhs,
        .le_u => |bin| bin.lhs == b.op.le_u.lhs and bin.rhs == b.op.le_u.rhs,
        .ge_s => |bin| bin.lhs == b.op.ge_s.lhs and bin.rhs == b.op.ge_s.rhs,
        .ge_u => |bin| bin.lhs == b.op.ge_u.lhs and bin.rhs == b.op.ge_u.rhs,
        // Unary integer
        .eqz => |v| v == b.op.eqz,
        .clz => |v| v == b.op.clz,
        .ctz => |v| v == b.op.ctz,
        .popcnt => |v| v == b.op.popcnt,
        // Sign extensions
        .extend8_s => |v| v == b.op.extend8_s,
        .extend16_s => |v| v == b.op.extend16_s,
        .extend32_s => |v| v == b.op.extend32_s,
        // Float unary
        .f_neg => |v| v == b.op.f_neg,
        .f_abs => |v| v == b.op.f_abs,
        .f_sqrt => |v| v == b.op.f_sqrt,
        .f_ceil => |v| v == b.op.f_ceil,
        .f_floor => |v| v == b.op.f_floor,
        .f_trunc => |v| v == b.op.f_trunc,
        .f_nearest => |v| v == b.op.f_nearest,
        // Float binary
        .f_min => |bin| bin.lhs == b.op.f_min.lhs and bin.rhs == b.op.f_min.rhs,
        .f_max => |bin| bin.lhs == b.op.f_max.lhs and bin.rhs == b.op.f_max.rhs,
        .f_copysign => |bin| bin.lhs == b.op.f_copysign.lhs and bin.rhs == b.op.f_copysign.rhs,
        // Float comparisons
        .f_eq => |bin| bin.lhs == b.op.f_eq.lhs and bin.rhs == b.op.f_eq.rhs,
        .f_ne => |bin| bin.lhs == b.op.f_ne.lhs and bin.rhs == b.op.f_ne.rhs,
        .f_lt => |bin| bin.lhs == b.op.f_lt.lhs and bin.rhs == b.op.f_lt.rhs,
        .f_gt => |bin| bin.lhs == b.op.f_gt.lhs and bin.rhs == b.op.f_gt.rhs,
        .f_le => |bin| bin.lhs == b.op.f_le.lhs and bin.rhs == b.op.f_le.rhs,
        .f_ge => |bin| bin.lhs == b.op.f_ge.lhs and bin.rhs == b.op.f_ge.rhs,
        // Conversions
        .wrap_i64 => |v| v == b.op.wrap_i64,
        .extend_i32_s => |v| v == b.op.extend_i32_s,
        .extend_i32_u => |v| v == b.op.extend_i32_u,
        .trunc_f32_s => |v| v == b.op.trunc_f32_s,
        .trunc_f32_u => |v| v == b.op.trunc_f32_u,
        .trunc_f64_s => |v| v == b.op.trunc_f64_s,
        .trunc_f64_u => |v| v == b.op.trunc_f64_u,
        .convert_s => |v| v == b.op.convert_s,
        .convert_u => |v| v == b.op.convert_u,
        .convert_i32_s => |v| v == b.op.convert_i32_s,
        .convert_i64_s => |v| v == b.op.convert_i64_s,
        .convert_i32_u => |v| v == b.op.convert_i32_u,
        .convert_i64_u => |v| v == b.op.convert_i64_u,
        .demote_f64 => |v| v == b.op.demote_f64,
        .promote_f32 => |v| v == b.op.promote_f32,
        .reinterpret => |v| v == b.op.reinterpret,
        .trunc_sat_f32_s => |v| v == b.op.trunc_sat_f32_s,
        .trunc_sat_f32_u => |v| v == b.op.trunc_sat_f32_u,
        .trunc_sat_f64_s => |v| v == b.op.trunc_sat_f64_s,
        .trunc_sat_f64_u => |v| v == b.op.trunc_sat_f64_u,
        .v128_not => |v| v == b.op.v128_not,
        .v128_any_true => |v| v == b.op.v128_any_true,
        .simd_all_true => |op| op.width == b.op.simd_all_true.width and op.vector == b.op.simd_all_true.vector,
        .simd_bitmask => |op| op.width == b.op.simd_bitmask.width and op.vector == b.op.simd_bitmask.vector,
        .v128_bitwise => |bin| bin.op == b.op.v128_bitwise.op and bin.lhs == b.op.v128_bitwise.lhs and bin.rhs == b.op.v128_bitwise.rhs,
        .v128_bitselect => |sel| sel.a == b.op.v128_bitselect.a and sel.b == b.op.v128_bitselect.b and sel.mask == b.op.v128_bitselect.mask,
        .simd_relaxed_unary => |u| u.op == b.op.simd_relaxed_unary.op and u.vector == b.op.simd_relaxed_unary.vector,
        .simd_relaxed_binary => |bn| bn.op == b.op.simd_relaxed_binary.op and bn.lhs == b.op.simd_relaxed_binary.lhs and bn.rhs == b.op.simd_relaxed_binary.rhs,
        .simd_relaxed_ternary => |t| t.op == b.op.simd_relaxed_ternary.op and t.a == b.op.simd_relaxed_ternary.a and t.b == b.op.simd_relaxed_ternary.b and t.c == b.op.simd_relaxed_ternary.c,
        .i32x4_binop => |bin| bin.op == b.op.i32x4_binop.op and bin.lhs == b.op.i32x4_binop.lhs and bin.rhs == b.op.i32x4_binop.rhs,
        .i32x4_unop => |un| un.op == b.op.i32x4_unop.op and un.vector == b.op.i32x4_unop.vector,
        .i32x4_extadd_pairwise_i16x8 => |op| op.sign == b.op.i32x4_extadd_pairwise_i16x8.sign and op.vector == b.op.i32x4_extadd_pairwise_i16x8.vector,
        .i32x4_dot_i16x8_s => |bin| bin.lhs == b.op.i32x4_dot_i16x8_s.lhs and bin.rhs == b.op.i32x4_dot_i16x8_s.rhs,
        .i32x4_extend_i16x8 => |op| op.sign == b.op.i32x4_extend_i16x8.sign and op.half == b.op.i32x4_extend_i16x8.half and op.vector == b.op.i32x4_extend_i16x8.vector,
        .f32x4_convert_i32x4 => |op| op.sign == b.op.f32x4_convert_i32x4.sign and op.vector == b.op.f32x4_convert_i32x4.vector,
        .i32x4_trunc_sat => |op| op.src_width == b.op.i32x4_trunc_sat.src_width and op.sign == b.op.i32x4_trunc_sat.sign and op.vector == b.op.i32x4_trunc_sat.vector,
        .f32x4_demote_f64x2_zero => |op| op.vector == b.op.f32x4_demote_f64x2_zero.vector,
        .i32x4_extmul_i16x8 => |op| op.sign == b.op.i32x4_extmul_i16x8.sign and op.half == b.op.i32x4_extmul_i16x8.half and op.lhs == b.op.i32x4_extmul_i16x8.lhs and op.rhs == b.op.i32x4_extmul_i16x8.rhs,
        .i32x4_shift => |shift| shift.op == b.op.i32x4_shift.op and shift.vector == b.op.i32x4_shift.vector and shift.count == b.op.i32x4_shift.count,
        .i32x4_splat => |v| v == b.op.i32x4_splat,
        .i32x4_extract_lane => |lane| lane.vector == b.op.i32x4_extract_lane.vector and lane.lane == b.op.i32x4_extract_lane.lane,
        .i32x4_replace_lane => |lane| lane.vector == b.op.i32x4_replace_lane.vector and lane.val == b.op.i32x4_replace_lane.val and lane.lane == b.op.i32x4_replace_lane.lane,
        .f32x4_splat => |v| v == b.op.f32x4_splat,
        .f32x4_extract_lane => |lane| lane.vector == b.op.f32x4_extract_lane.vector and lane.lane == b.op.f32x4_extract_lane.lane,
        .f32x4_replace_lane => |lane| lane.vector == b.op.f32x4_replace_lane.vector and lane.val == b.op.f32x4_replace_lane.val and lane.lane == b.op.f32x4_replace_lane.lane,
        .i8x16_binop => |bin| bin.op == b.op.i8x16_binop.op and bin.lhs == b.op.i8x16_binop.lhs and bin.rhs == b.op.i8x16_binop.rhs,
        .i8x16_shuffle => |op| op.lhs == b.op.i8x16_shuffle.lhs and op.rhs == b.op.i8x16_shuffle.rhs and std.mem.eql(u8, &op.lanes, &b.op.i8x16_shuffle.lanes),
        .i8x16_swizzle => |op| op.vector == b.op.i8x16_swizzle.vector and op.indices == b.op.i8x16_swizzle.indices,
        .i8x16_narrow_i16x8 => |op| op.sign == b.op.i8x16_narrow_i16x8.sign and op.lhs == b.op.i8x16_narrow_i16x8.lhs and op.rhs == b.op.i8x16_narrow_i16x8.rhs,
        .i8x16_unop => |un| un.op == b.op.i8x16_unop.op and un.vector == b.op.i8x16_unop.vector,
        .i8x16_shift => |shift| shift.op == b.op.i8x16_shift.op and shift.vector == b.op.i8x16_shift.vector and shift.count == b.op.i8x16_shift.count,
        .i8x16_splat => |v| v == b.op.i8x16_splat,
        .i8x16_extract_lane => |lane| lane.vector == b.op.i8x16_extract_lane.vector and lane.lane == b.op.i8x16_extract_lane.lane and lane.sign == b.op.i8x16_extract_lane.sign,
        .i8x16_replace_lane => |lane| lane.vector == b.op.i8x16_replace_lane.vector and lane.val == b.op.i8x16_replace_lane.val and lane.lane == b.op.i8x16_replace_lane.lane,
        .i16x8_binop => |bin| bin.op == b.op.i16x8_binop.op and bin.lhs == b.op.i16x8_binop.lhs and bin.rhs == b.op.i16x8_binop.rhs,
        .i16x8_unop => |un| un.op == b.op.i16x8_unop.op and un.vector == b.op.i16x8_unop.vector,
        .i16x8_extadd_pairwise_i8x16 => |op| op.sign == b.op.i16x8_extadd_pairwise_i8x16.sign and op.vector == b.op.i16x8_extadd_pairwise_i8x16.vector,
        .i16x8_extend_i8x16 => |op| op.sign == b.op.i16x8_extend_i8x16.sign and op.half == b.op.i16x8_extend_i8x16.half and op.vector == b.op.i16x8_extend_i8x16.vector,
        .i16x8_extmul_i8x16 => |op| op.sign == b.op.i16x8_extmul_i8x16.sign and op.half == b.op.i16x8_extmul_i8x16.half and op.lhs == b.op.i16x8_extmul_i8x16.lhs and op.rhs == b.op.i16x8_extmul_i8x16.rhs,
        .i16x8_narrow_i32x4 => |op| op.sign == b.op.i16x8_narrow_i32x4.sign and op.lhs == b.op.i16x8_narrow_i32x4.lhs and op.rhs == b.op.i16x8_narrow_i32x4.rhs,
        .i16x8_shift => |shift| shift.op == b.op.i16x8_shift.op and shift.vector == b.op.i16x8_shift.vector and shift.count == b.op.i16x8_shift.count,
        .i16x8_splat => |v| v == b.op.i16x8_splat,
        .i16x8_extract_lane => |lane| lane.vector == b.op.i16x8_extract_lane.vector and lane.lane == b.op.i16x8_extract_lane.lane and lane.sign == b.op.i16x8_extract_lane.sign,
        .i16x8_replace_lane => |lane| lane.vector == b.op.i16x8_replace_lane.vector and lane.val == b.op.i16x8_replace_lane.val and lane.lane == b.op.i16x8_replace_lane.lane,
        .i64x2_binop => |bin| bin.op == b.op.i64x2_binop.op and bin.lhs == b.op.i64x2_binop.lhs and bin.rhs == b.op.i64x2_binop.rhs,
        .f32x4_unop => |un| un.op == b.op.f32x4_unop.op and un.vector == b.op.f32x4_unop.vector,
        .f32x4_binop => |bin| bin.op == b.op.f32x4_binop.op and bin.lhs == b.op.f32x4_binop.lhs and bin.rhs == b.op.f32x4_binop.rhs,
        .f64x2_binop => |bin| bin.op == b.op.f64x2_binop.op and bin.lhs == b.op.f64x2_binop.lhs and bin.rhs == b.op.f64x2_binop.rhs,
        .f64x2_unop => |un| un.op == b.op.f64x2_unop.op and un.vector == b.op.f64x2_unop.vector,
        .f64x2_convert_low_i32x4 => |op| op.sign == b.op.f64x2_convert_low_i32x4.sign and op.vector == b.op.f64x2_convert_low_i32x4.vector,
        .f64x2_promote_low_f32x4 => |op| op.vector == b.op.f64x2_promote_low_f32x4.vector,
        .i64x2_unop => |un| un.op == b.op.i64x2_unop.op and un.vector == b.op.i64x2_unop.vector,
        .i64x2_extend_i32x4 => |op| op.sign == b.op.i64x2_extend_i32x4.sign and op.half == b.op.i64x2_extend_i32x4.half and op.vector == b.op.i64x2_extend_i32x4.vector,
        .i64x2_extmul_i32x4 => |op| op.sign == b.op.i64x2_extmul_i32x4.sign and op.half == b.op.i64x2_extmul_i32x4.half and op.lhs == b.op.i64x2_extmul_i32x4.lhs and op.rhs == b.op.i64x2_extmul_i32x4.rhs,
        .i64x2_shift => |shift| shift.op == b.op.i64x2_shift.op and shift.vector == b.op.i64x2_shift.vector and shift.count == b.op.i64x2_shift.count,
        .i64x2_splat => |v| v == b.op.i64x2_splat,
        .i64x2_extract_lane => |lane| lane.vector == b.op.i64x2_extract_lane.vector and lane.lane == b.op.i64x2_extract_lane.lane,
        .i64x2_replace_lane => |lane| lane.vector == b.op.i64x2_replace_lane.vector and lane.val == b.op.i64x2_replace_lane.val and lane.lane == b.op.i64x2_replace_lane.lane,
        .f64x2_splat => |v| v == b.op.f64x2_splat,
        .f64x2_extract_lane => |lane| lane.vector == b.op.f64x2_extract_lane.vector and lane.lane == b.op.f64x2_extract_lane.lane,
        .f64x2_replace_lane => |lane| lane.vector == b.op.f64x2_replace_lane.vector and lane.val == b.op.f64x2_replace_lane.val and lane.lane == b.op.f64x2_replace_lane.lane,
        // div/rem: covered by isPure+hasSideEffect guard; float variants
        // (side-effect-free) reach here.
        .div_s => |bin| bin.lhs == b.op.div_s.lhs and bin.rhs == b.op.div_s.rhs,
        .div_u => |bin| bin.lhs == b.op.div_u.lhs and bin.rhs == b.op.div_u.rhs,
        .rem_s => |bin| bin.lhs == b.op.rem_s.lhs and bin.rhs == b.op.rem_s.rhs,
        .rem_u => |bin| bin.lhs == b.op.rem_u.lhs and bin.rhs == b.op.rem_u.rhs,
        else => false,
    };
}

// ── Global Value Numbering (cross-block CSE) ────────────────────────────────

/// Dominator-scoped GVN: deduplicate identical pure, non-trapping
/// instructions across basic blocks using the dominator tree.
///
/// Walks the dom tree in DFS pre-order with a scoped expression table.
/// When an instruction in block B matches an entry from a dominator of B,
/// GVN records an alias from B's result to the dominating def. All aliases are
/// applied with one function scan at the end of the pass so huge functions do
/// not get rescanned once per duplicate. `deadCodeElimination` removes the
/// now-unused original.
///
/// Subsumes block-local `commonSubexprElimination`.
pub fn globalValueNumbering(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    const Visitor = struct {
        table: ValueTable,
        aliases: VRegAliasMap,
        forwarded_loads: std.ArrayList(vreg_rewrite.InstLoc),
        allocator: std.mem.Allocator,

        pub fn snapshot(self: *@This()) usize {
            return self.table.snapshot();
        }

        pub fn restore(self: *@This(), snap_len: usize) void {
            self.table.restore(snap_len);
        }

        pub fn canonicalizeVReg(self: *@This(), vreg: ir.VReg) ir.VReg {
            return canonicalVReg(&self.aliases, vreg);
        }

        fn recordAlias(self: *@This(), old: ir.VReg, new: ir.VReg) !void {
            try putVRegAlias(&self.aliases, old, new);
        }

        pub fn onForwardedLoad(
            self: *@This(),
            _: *ir.IrFunction,
            bid: ir.BlockId,
            index: usize,
            _: *ir.Inst,
            maybe_dest: ?ir.VReg,
            held: ir.VReg,
            _: *LoadFrameStack,
        ) !LoadForwardingDomWalkInstructionResult {
            const dest = maybe_dest orelse return .unchanged;
            try self.recordAlias(dest, held);
            try self.forwarded_loads.append(self.allocator, .{ .bid = bid, .index = index });
            return .unchanged;
        }

        pub fn onInstruction(
            self: *@This(),
            _: *ir.IrFunction,
            _: ir.BlockId,
            _: usize,
            inst: *ir.Inst,
            _: *LoadFrameStack,
        ) !LoadForwardingDomWalkInstructionResult {
            switch (inst.op) {
                .local_get, .local_set => {
                    // Cross-block local_get / local_set value-numbering
                    // is unsound after `lowerPhisToLocals`: SSA phis are
                    // lowered into `local_set` at every predecessor and
                    // `local_get` at the merge point, so forwarding a
                    // `.local(idx)` value across a loop back-edge would
                    // erase the iteration update. Single-block local
                    // forwarding is handled by `forwardLocalGet` and
                    // `forwardRedundantLoads`. No .local entries are ever
                    // recorded in `LoadFrameStack`, so invalidation is moot.
                    return .unchanged;
                },
                else => {},
            }

            if (inst.dest == null or hasSideEffect(inst.*) or !isPure(inst.*)) return .unchanged;

            var canonical_inst = inst.*;
            _ = replaceAliasesInInstCount(&canonical_inst, &self.aliases);

            if (try self.table.findOrPut(canonical_inst, inst.dest.?)) |earlier_vreg| {
                try self.recordAlias(inst.dest.?, earlier_vreg);
            }
            return .unchanged;
        }
    };

    var visitor = Visitor{
        .table = .init(allocator),
        .aliases = VRegAliasMap.initHint(allocator, func.next_vreg),
        .forwarded_loads = .empty,
        .allocator = allocator,
    };
    defer visitor.table.deinit();
    defer visitor.aliases.deinit();
    defer visitor.forwarded_loads.deinit(allocator);

    _ = try LoadForwardingDomWalk(Visitor).run(&visitor, func, allocator);
    const replacements = replaceVRegsCount(func, &visitor.aliases);
    if (replacements > 0) {
        vreg_rewrite.removeInstructions(func, visitor.forwarded_loads.items);
    }
    return replacements > 0;
}

// ── Pass Manager ────────────────────────────────────────────────────────────

pub const PassFn = *const fn (*ir.IrFunction, std.mem.Allocator) anyerror!bool;

/// Information passed to a `DumpHook` after a pass executes. Sufficient
/// to identify the pass that just ran and the function it transformed.
pub const DumpInfo = struct {
    /// Canonical pass name (matches `passName(pass)` or one of the
    /// synthetic names `"promoteLocalsToSSA"`, `"lowerPhisToLocals"`,
    /// `"inlineSmallFunctions"`).
    pass_name: []const u8,
    /// The function the pass operated on. For module-level passes
    /// (currently only `inlineSmallFunctions`), the hook is invoked
    /// once per function with that function's post-pass state.
    func: *const ir.IrFunction,
    /// Module-level function index for the function being dumped.
    func_index: u32,
    /// Whether the pass reported a change (`pass()` returned true).
    /// Used by callers to decide whether to re-emit an IR snapshot.
    changed: bool,
    /// 0-based per-function fixpoint iteration counter (matches the
    /// outer `while (iter < 8)` loop in `runPassesWithOptions`).
    iter: u32,
    /// 0-based outer iteration counter (matches the outer
    /// `while (outer_iter < outer_max)` loop).
    outer_iter: u32,
};

/// User-supplied hook fired after each pass invocation by
/// `runPassesWithOptions`. The hook is invoked unconditionally — pass
/// selection (filtering by name or function) is the caller's job. Any
/// error returned from the callback aborts the pipeline.
pub const DumpHook = struct {
    ctx: *anyopaque,
    callback: *const fn (ctx: *anyopaque, info: DumpInfo) anyerror!void,
};

pub const RunOptions = struct {
    control: ?*@import("../control.zig").Control = null,
    /// Optional hook invoked after each per-function pass run, plus
    /// once-per-function after `promoteLocalsToSSA` /
    /// `lowerPhisToLocals` (first outer iteration) and once-per-function
    /// after every successful round of `inlineSmallFunctions`.
    dump_hook: ?DumpHook = null,
    /// Run the IR verifier between passes (#624). Off by default so
    /// release builds pay nothing. Callers in debug / fuzz contexts
    /// should set this to `.after_each_pass`.
    verify_mode: verifier.VerifyMode = .off,
    /// Optional pass/prelude filter used to bisect AOT codegen
    /// miscompiles (#743 / #761). Default `.{}` means "no filtering" —
    /// the full pipeline runs for every function.
    bisect: PassBisectSpec = .{},
    /// Optional LOCAL-function skip mask. When `lazy_skip[fi]` is true,
    /// the module-level `runPassesWithOptions` scheduler defers the
    /// entire per-function pipeline (`promoteLocalsToSSA`,
    /// `lowerPhisToLocals`, the preset-selected fixpoint loop, and
    /// `scrubUnreachableBlocks`) for that function, so callers can run
    /// the same work later via `runFunctionPassesWithOptions`. Empty by
    /// default; the single-function helper ignores this mask and always
    /// runs the pipeline for its target function.
    lazy_skip: []const bool = &.{},
    /// Module index used to narrow `bisect.skip`/`bisect.limit` entries
    /// whose `mod_filter` is non-null. Defaults to 0; single-module
    /// callers (`zamrc compile`) can leave it at the default. The
    /// component AOT driver (`zamrc compile-component`) passes the
    /// per-core index so `:mod=N` filters resolve correctly.
    module_idx: u32 = 0,
    /// Optional stderr timing/progress diagnostics for the optimization
    /// pass loop. Off by default; `zamrc` populates this from
    /// `ZAMR_AOT_PASS_TIMING*` environment variables.
    pass_timing: PassTimingOptions = .{},
    /// Optional stderr timing diagnostics for expensive CFG/dominator
    /// recomputation inside analysis helpers. Off by default; `zamrc`
    /// populates this from `ZAMR_AOT_ANALYSIS_TIMING*` environment
    /// variables.
    analysis_timing: AnalysisTimingOptions = .{},
    /// Compile-time guard for `tailDuplicateSmallJoins`. Defaults keep the
    /// pass enabled for normal functions but skip/cap pathological CFGs.
    tail_duplication: TailDuplicationOptions = .{},
    /// Optional diagnostic invoked once per function while it is still in
    /// **phi form**, just before `lowerPhisToLocals`. Used to measure
    /// SSA-aware vs legacy allocator spill pressure (#392 step 3b-i). Wired
    /// by `zamrc` from `ZAMR_SSA_REGALLOC_MEASURE`; null in normal builds so
    /// release codegen pays nothing.
    phi_spill_measure: ?*const fn (*const ir.IrFunction, std.mem.Allocator) void = null,
    /// Threads that may optimize functions side by side, including the calling
    /// one. More than one requires a thread-safe allocator. Options that report
    /// in function order, and `control`, keep all work on the calling thread.
    jobs: u32 = 1,
};

pub const AnalysisTimingOptions = analysis.TimingOptions;

pub const default_tail_dup_max_blocks: usize = 2048;
pub const default_tail_dup_max_instructions: usize = 32 * 1024;
pub const default_tail_dup_max_work: usize = 8 * 1024 * 1024;

pub const TailDuplicationOptions = struct {
    skip: bool = false,
    max_blocks: usize = default_tail_dup_max_blocks,
    max_instructions: usize = default_tail_dup_max_instructions,
    max_work: usize = default_tail_dup_max_work,
    log: bool = false,
};

threadlocal var tail_duplication_options: TailDuplicationOptions = .{};

pub const TailDuplicationOptionsScope = struct {
    previous: TailDuplicationOptions,

    pub fn deinit(self: *TailDuplicationOptionsScope) void {
        tail_duplication_options = self.previous;
    }
};

pub fn pushTailDuplicationOptions(options: TailDuplicationOptions) TailDuplicationOptionsScope {
    const previous = tail_duplication_options;
    tail_duplication_options = options;
    return .{ .previous = previous };
}

pub const PassTimingOptions = struct {
    enabled: bool = false,
    threshold_ns: u64 = 100 * std.time.ns_per_ms,
    every_n_functions: u32 = 0,
    module_filter: ?u32 = null,
    func_filter: ?u32 = null,
    log_starts: bool = false,

    fn moduleMatches(self: PassTimingOptions, module_idx: u32) bool {
        return self.module_filter == null or self.module_filter.? == module_idx;
    }

    fn functionMatches(self: PassTimingOptions, module_idx: u32, func_idx: u32) bool {
        if (!self.enabled or !self.moduleMatches(module_idx)) return false;
        return self.func_filter == null or self.func_filter.? == func_idx;
    }

    fn shouldLogElapsed(self: PassTimingOptions, elapsed_ns: u64) bool {
        return self.enabled and elapsed_ns >= self.threshold_ns;
    }

    fn shouldLogFunctionProgress(self: PassTimingOptions, func_idx: u32) bool {
        return self.enabled and self.every_n_functions != 0 and func_idx % self.every_n_functions == 0;
    }
};

/// Parse env-gated pass timing diagnostics. `ZAMR_AOT_PASS_TIMING=1`
/// enables logging; `0`, `false`, `no`, `off`, or an empty value keep it
/// disabled. Optional knobs:
///
///   - `ZAMR_AOT_PASS_TIMING_THRESHOLD_MS` (default: 100)
///   - `ZAMR_AOT_PASS_TIMING_EVERY_N_FUNCS` (function progress cadence)
///   - `ZAMR_AOT_PASS_TIMING_MODULE` (component core/module index)
///   - `ZAMR_AOT_PASS_TIMING_FUNC` (local IR function index)
///   - `ZAMR_AOT_PASS_TIMING_LOG_STARTS` (emit pass/verify start lines)
pub fn passTimingOptionsFromEnv(env: *const std.process.Environ.Map) PassTimingOptions {
    const gate = env.get("ZAMR_AOT_PASS_TIMING") orelse return .{};
    if (!envFlagEnabled(gate)) return .{};

    var out = PassTimingOptions{ .enabled = true };
    if (parseEnvU64(env, "ZAMR_AOT_PASS_TIMING_THRESHOLD_MS")) |ms| {
        const max_ms = std.math.maxInt(u64) / std.time.ns_per_ms;
        out.threshold_ns = if (ms > max_ms) std.math.maxInt(u64) else ms * std.time.ns_per_ms;
    }
    if (parseEnvU32(env, "ZAMR_AOT_PASS_TIMING_EVERY_N_FUNCS")) |n| out.every_n_functions = n;
    if (parseEnvU32(env, "ZAMR_AOT_PASS_TIMING_MODULE")) |m| out.module_filter = m;
    if (parseEnvU32(env, "ZAMR_AOT_PASS_TIMING_FUNC")) |f| out.func_filter = f;
    if (env.get("ZAMR_AOT_PASS_TIMING_LOG_STARTS")) |v| out.log_starts = envFlagEnabled(v);
    return out;
}

/// Parse env-gated analysis timing diagnostics. `ZAMR_AOT_ANALYSIS_TIMING=1`
/// enables logging for slow `buildSuccessors` / `computeDominators` calls.
/// Optional knobs:
///
///   - `ZAMR_AOT_ANALYSIS_TIMING_THRESHOLD_MS` (default: 100)
///   - `ZAMR_AOT_ANALYSIS_TIMING_MODULE` (component core/module index)
///   - `ZAMR_AOT_ANALYSIS_TIMING_FUNC` (local IR function index)
pub fn analysisTimingOptionsFromEnv(env: *const std.process.Environ.Map) AnalysisTimingOptions {
    const gate = env.get("ZAMR_AOT_ANALYSIS_TIMING") orelse return .{};
    if (!envFlagEnabled(gate)) return .{};

    var out = AnalysisTimingOptions{ .enabled = true };
    if (parseEnvU64For(env, "ZAMR_AOT_ANALYSIS_TIMING_THRESHOLD_MS", "aot-analysis-timing")) |ms| {
        const max_ms = std.math.maxInt(u64) / std.time.ns_per_ms;
        out.threshold_ns = if (ms > max_ms) std.math.maxInt(u64) else ms * std.time.ns_per_ms;
    }
    if (parseEnvU32For(env, "ZAMR_AOT_ANALYSIS_TIMING_MODULE", "aot-analysis-timing")) |m| out.module_filter = m;
    if (parseEnvU32For(env, "ZAMR_AOT_ANALYSIS_TIMING_FUNC", "aot-analysis-timing")) |f| out.func_filter = f;
    return out;
}

/// Parse tail-duplication compile-time guard knobs. Set any max to `0` to
/// disable that individual cap while validating the pass on large inputs.
///
///   - `ZAMR_AOT_SKIP_TAIL_DUP=1` disables the pass globally.
///   - `ZAMR_AOT_TAIL_DUP_MAX_BLOCKS` (default: 2048)
///   - `ZAMR_AOT_TAIL_DUP_MAX_INSTS` (default: 32768)
///   - `ZAMR_AOT_TAIL_DUP_MAX_WORK` (default: 8388608)
///   - `ZAMR_AOT_TAIL_DUP_LOG=1` logs skip/cap decisions.
pub fn tailDuplicationOptionsFromEnv(env: *const std.process.Environ.Map) TailDuplicationOptions {
    var out = TailDuplicationOptions{};
    if (env.get("ZAMR_AOT_SKIP_TAIL_DUP")) |v| out.skip = envFlagEnabled(v);
    if (parseEnvUsizeFor(env, "ZAMR_AOT_TAIL_DUP_MAX_BLOCKS", "aot-tail-dup")) |n| out.max_blocks = n;
    if (parseEnvUsizeFor(env, "ZAMR_AOT_TAIL_DUP_MAX_INSTS", "aot-tail-dup")) |n| out.max_instructions = n;
    if (parseEnvUsizeFor(env, "ZAMR_AOT_TAIL_DUP_MAX_WORK", "aot-tail-dup")) |n| out.max_work = n;
    if (env.get("ZAMR_AOT_TAIL_DUP_LOG")) |v| out.log = envFlagEnabled(v);
    return out;
}

/// Stderr timing/progress diagnostics for the native-codegen phase
/// (instruction selection / register allocation / emit). Mirrors
/// `PassTimingOptions`; the codegen backends consume it via
/// `src/compiler/codegen/timing.zig`. Off by default; `zamrc` populates
/// it from `ZAMR_AOT_CODEGEN_TIMING*` environment variables (issue #778).
pub const CodegenTimingOptions = struct {
    enabled: bool = false,
    threshold_ns: u64 = 100 * std.time.ns_per_ms,
    every_n_functions: u32 = 0,
    module_filter: ?u32 = null,
    func_filter: ?u32 = null,

    pub fn moduleMatches(self: CodegenTimingOptions, module_idx: u32) bool {
        return self.module_filter == null or self.module_filter.? == module_idx;
    }
};

/// Parse env-gated codegen timing diagnostics. `ZAMR_AOT_CODEGEN_TIMING=1`
/// enables logging; `0`, `false`, `no`, `off`, or an empty value keep it
/// disabled. Optional knobs (mirror `ZAMR_AOT_PASS_TIMING*`):
///
///   - `ZAMR_AOT_CODEGEN_TIMING_THRESHOLD_MS` (default: 100)
///   - `ZAMR_AOT_CODEGEN_TIMING_EVERY_N_FUNCS` (function progress cadence)
///   - `ZAMR_AOT_CODEGEN_TIMING_MODULE` (component core/module index)
///   - `ZAMR_AOT_CODEGEN_TIMING_FUNC` (local IR function index)
pub fn codegenTimingOptionsFromEnv(env: *const std.process.Environ.Map) CodegenTimingOptions {
    const gate = env.get("ZAMR_AOT_CODEGEN_TIMING") orelse return .{};
    if (!envFlagEnabled(gate)) return .{};

    var out = CodegenTimingOptions{ .enabled = true };
    if (parseEnvU64(env, "ZAMR_AOT_CODEGEN_TIMING_THRESHOLD_MS")) |ms| {
        const max_ms = std.math.maxInt(u64) / std.time.ns_per_ms;
        out.threshold_ns = if (ms > max_ms) std.math.maxInt(u64) else ms * std.time.ns_per_ms;
    }
    if (parseEnvU32(env, "ZAMR_AOT_CODEGEN_TIMING_EVERY_N_FUNCS")) |n| out.every_n_functions = n;
    if (parseEnvU32(env, "ZAMR_AOT_CODEGEN_TIMING_MODULE")) |m| out.module_filter = m;
    if (parseEnvU32(env, "ZAMR_AOT_CODEGEN_TIMING_FUNC")) |f| out.func_filter = f;
    return out;
}

/// Stderr per-function spill-cost diagnostics for the native-codegen phase
/// (#808 Lever 1). Off by default; `zamrc` populates it from
/// `ZAMR_AOT_SPILL_METRIC*`. The codegen backends compute the metric via
/// `regalloc.computeSpillMetric` and print it through
/// `src/compiler/codegen/timing.zig`.
pub const SpillMetricOptions = struct {
    enabled: bool = false,
    /// Only emit a line for functions with at least this many spilled
    /// vregs (default 1 — skip the spill-free majority).
    min_spilled_vregs: u32 = 1,
    module_filter: ?u32 = null,
    func_filter: ?u32 = null,

    pub fn moduleMatches(self: SpillMetricOptions, module_idx: u32) bool {
        return self.module_filter == null or self.module_filter.? == module_idx;
    }

    /// Whether to emit a line for a function given its module index, local
    /// function index, and spilled-vreg count.
    pub fn shouldLog(self: SpillMetricOptions, module_idx: u32, func_idx: u32, spilled_vregs: u32) bool {
        if (!self.enabled or !self.moduleMatches(module_idx)) return false;
        if (self.func_filter) |f| return f == func_idx;
        return spilled_vregs >= self.min_spilled_vregs;
    }
};

/// Parse env-gated spill-metric diagnostics. `ZAMR_AOT_SPILL_METRIC=1`
/// enables logging; `0`, `false`, `no`, `off`, or an empty value keep it
/// disabled. Optional knobs:
///
///   - `ZAMR_AOT_SPILL_METRIC_MIN_SPILLS` (default: 1)
///   - `ZAMR_AOT_SPILL_METRIC_MODULE` (component core/module index)
///   - `ZAMR_AOT_SPILL_METRIC_FUNC` (local IR function index)
pub fn spillMetricOptionsFromEnv(env: *const std.process.Environ.Map) SpillMetricOptions {
    const gate = env.get("ZAMR_AOT_SPILL_METRIC") orelse return .{};
    if (!envFlagEnabled(gate)) return .{};

    var out = SpillMetricOptions{ .enabled = true };
    if (parseEnvU32(env, "ZAMR_AOT_SPILL_METRIC_MIN_SPILLS")) |n| out.min_spilled_vregs = n;
    if (parseEnvU32(env, "ZAMR_AOT_SPILL_METRIC_MODULE")) |m| out.module_filter = m;
    if (parseEnvU32(env, "ZAMR_AOT_SPILL_METRIC_FUNC")) |f| out.func_filter = f;
    return out;
}

/// Versioned per-function x86 frame-attribution sidecars. The value of
/// `ZAMR_AOT_FRAME_ATTRIBUTION` is an output prefix; selected functions are
/// written to `<prefix>.mod<M>.func<F>.json`. Keeping the prefix in the
/// explicit diagnostic option (rather than deriving it from the AOT output)
/// also works for component cores, whose final paths are assigned above the
/// codegen layer.
pub const FrameAttributionOptions = struct {
    enabled: bool = false,
    output_prefix: ?[]const u8 = null,
    module_filter: ?u32 = null,
    func_filter: ?u32 = null,
    /// Filled by the AOT driver, which owns the file-format/build identity.
    cwasm_aot_version: u32 = 0,
    compiler_build_id: []const u8 = "",

    pub fn moduleMatches(self: FrameAttributionOptions, module_idx: u32) bool {
        return self.module_filter == null or self.module_filter.? == module_idx;
    }

    pub fn shouldEmit(self: FrameAttributionOptions, module_idx: u32, func_idx: u32) bool {
        if (!self.enabled or self.output_prefix == null or !self.moduleMatches(module_idx)) return false;
        return self.func_filter == null or self.func_filter.? == func_idx;
    }
};

/// Parse the opt-in frame-attribution diagnostic:
///
///   - `ZAMR_AOT_FRAME_ATTRIBUTION=<output-prefix>`
///   - `ZAMR_AOT_FRAME_ATTRIBUTION_MODULE=<component-core-index>`
///   - `ZAMR_AOT_FRAME_ATTRIBUTION_FUNC=<local-function-index>`
///
/// The prefix must be non-empty and must not be one of the normal false-y
/// gate spellings. The compiler never creates parent directories.
pub fn frameAttributionOptionsFromEnv(env: *const std.process.Environ.Map) FrameAttributionOptions {
    const prefix = env.get("ZAMR_AOT_FRAME_ATTRIBUTION") orelse return .{};
    if (!envFlagEnabled(prefix)) return .{};

    var out = FrameAttributionOptions{
        .enabled = true,
        .output_prefix = prefix,
    };
    if (parseEnvU32(env, "ZAMR_AOT_FRAME_ATTRIBUTION_MODULE")) |m| out.module_filter = m;
    if (parseEnvU32(env, "ZAMR_AOT_FRAME_ATTRIBUTION_FUNC")) |f| out.func_filter = f;
    return out;
}

fn envFlagEnabled(value: []const u8) bool {
    return value.len != 0 and
        !std.mem.eql(u8, value, "0") and
        !std.ascii.eqlIgnoreCase(value, "false") and
        !std.ascii.eqlIgnoreCase(value, "no") and
        !std.ascii.eqlIgnoreCase(value, "off");
}

fn parseEnvU64(env: *const std.process.Environ.Map, name: []const u8) ?u64 {
    return parseEnvU64For(env, name, "aot-pass-timing");
}

fn parseEnvU64For(env: *const std.process.Environ.Map, name: []const u8, comptime label: []const u8) ?u64 {
    const value = env.get(name) orelse return null;
    return std.fmt.parseInt(u64, value, 10) catch |err| {
        std.debug.print("[" ++ label ++ "] ignoring {s}={s}: {s}\n", .{ name, value, @errorName(err) });
        return null;
    };
}

fn parseEnvU32(env: *const std.process.Environ.Map, name: []const u8) ?u32 {
    return parseEnvU32For(env, name, "aot-pass-timing");
}

fn parseEnvU32For(env: *const std.process.Environ.Map, name: []const u8, comptime label: []const u8) ?u32 {
    const value = env.get(name) orelse return null;
    return std.fmt.parseInt(u32, value, 10) catch |err| {
        std.debug.print("[" ++ label ++ "] ignoring {s}={s}: {s}\n", .{ name, value, @errorName(err) });
        return null;
    };
}

fn parseEnvUsizeFor(env: *const std.process.Environ.Map, name: []const u8, comptime label: []const u8) ?usize {
    const value = env.get(name) orelse return null;
    return std.fmt.parseInt(usize, value, 10) catch |err| {
        std.debug.print("[" ++ label ++ "] ignoring {s}={s}: {s}\n", .{ name, value, @errorName(err) });
        return null;
    };
}

const PassTimingStats = struct {
    blocks: usize = 0,
    instructions: usize = 0,
};

fn collectPassTimingStats(func: *const ir.IrFunction) PassTimingStats {
    var stats = PassTimingStats{ .blocks = func.blocks.items.len };
    for (func.blocks.items) |*block| stats.instructions += block.instructions.items.len;
    return stats;
}

fn passTimingNowNs() u64 {
    return switch (comptime builtin.os.tag) {
        .linux => blk: {
            const linux = std.os.linux;
            var ts: linux.timespec = undefined;
            const rc = linux.clock_gettime(.MONOTONIC, &ts);
            if (rc != 0) return 0;
            break :blk @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
        },
        .macos, .ios, .tvos, .watchos, .visionos => blk: {
            var ts: std.c.timespec = undefined;
            if (std.c.clock_gettime(.MONOTONIC, &ts) != 0) return 0;
            break :blk @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
        },
        .windows => blk: {
            const ntdll = std.os.windows.ntdll;
            var counter: std.os.windows.LARGE_INTEGER = undefined;
            var freq: std.os.windows.LARGE_INTEGER = undefined;
            _ = ntdll.RtlQueryPerformanceCounter(&counter);
            _ = ntdll.RtlQueryPerformanceFrequency(&freq);
            const ticks: u128 = @intCast(counter);
            const hz: u128 = @intCast(freq);
            break :blk @as(u64, @truncate(ticks * std.time.ns_per_s / hz));
        },
        else => 0,
    };
}

fn elapsedNsSince(start_ns: u64) u64 {
    const now_ns = passTimingNowNs();
    return if (now_ns >= start_ns) now_ns - start_ns else 0;
}

fn printPassTiming(
    phase: []const u8,
    module_import_count: u32,
    module_idx: u32,
    func: *const ir.IrFunction,
    func_idx: u32,
    outer_iter: u32,
    iter: u32,
    pass_idx: ?u32,
    pass_name: []const u8,
    changed: bool,
    elapsed_ns: u64,
    before: PassTimingStats,
    after: PassTimingStats,
) void {
    var pass_idx_buf: [16]u8 = undefined;
    const pass_idx_text = if (pass_idx) |idx|
        std.fmt.bufPrint(&pass_idx_buf, "{d}", .{idx}) catch "?"
    else
        "-";
    const func_name = func.name orelse "-";
    if (comptime @import("../../config.zig").unikraft_jit) return;
    const elapsed_ms = elapsed_ns / std.time.ns_per_ms;
    const elapsed_ms_frac = (elapsed_ns % std.time.ns_per_ms) / std.time.ns_per_us;
    std.debug.print(
        "[aot-pass-timing] phase={s} mod={d} local_func={d} wasm_func={d} func_name={s} outer={d} iter={d} pass={s} pass_name={s} changed={} elapsed_ms={d}.{d:0>3} blocks={d}->{d} insts={d}->{d}\n",
        .{
            phase,
            module_idx,
            func_idx,
            module_import_count + func_idx,
            func_name,
            outer_iter,
            iter,
            pass_idx_text,
            pass_name,
            changed,
            elapsed_ms,
            elapsed_ms_frac,
            before.blocks,
            after.blocks,
            before.instructions,
            after.instructions,
        },
    );
}

fn maybePrintPassTiming(
    timing: PassTimingOptions,
    phase: []const u8,
    module_import_count: u32,
    module_idx: u32,
    func: *const ir.IrFunction,
    func_idx: u32,
    outer_iter: u32,
    iter: u32,
    pass_idx: ?u32,
    pass_name: []const u8,
    changed: bool,
    elapsed_ns: u64,
    before: PassTimingStats,
) void {
    if (!timing.shouldLogElapsed(elapsed_ns)) return;
    printPassTiming(
        phase,
        module_import_count,
        module_idx,
        func,
        func_idx,
        outer_iter,
        iter,
        pass_idx,
        pass_name,
        changed,
        elapsed_ns,
        before,
        collectPassTimingStats(func),
    );
}

fn printPassTimingStart(
    timing: PassTimingOptions,
    phase: []const u8,
    module_import_count: u32,
    module_idx: u32,
    func: *const ir.IrFunction,
    func_idx: u32,
    outer_iter: u32,
    iter: u32,
    pass_idx: ?u32,
    pass_name: []const u8,
) void {
    if (!timing.log_starts) return;
    const stats = collectPassTimingStats(func);
    printPassTiming(phase, module_import_count, module_idx, func, func_idx, outer_iter, iter, pass_idx, pass_name, false, 0, stats, stats);
}

/// Filter that selectively skips IR optimisation passes, caps the
/// pipeline length for specific functions, or skips the prelude passes
/// that run outside the per-function pass slice. Used by `zamrc`
/// bisection knobs (`ZAMR_AOT_SKIP_PASS` / `ZAMR_AOT_PASSES_LIMIT` /
/// `ZAMR_AOT_SKIP_*`) to narrow a suspected codegen miscompile.
///
/// `pass_idx` here refers to the index into the per-function pipeline
/// slice handed to `runPassesWithOptions` (typically the slice
/// returned by `defaultPassesForTarget`). The prelude skip fields below
/// handle `inlineSmallFunctions`, `promoteLocalsToSSA`, and
/// `lowerPhisToLocals`; `scrubUnreachableBlocks` is deliberately not
/// filtered.
///
/// Lifetime: `Skip.func_filter` / `Limit.func_filter` are borrowed
/// slices. Callers (typically `aot_bisect.global`) keep them live for
/// the process lifetime.
pub const PassBisectSpec = struct {
    /// Skip pass-indices in the inclusive range `[pass_idx_lo,
    /// pass_idx_hi]` for the listed functions (or all functions when
    /// `func_filter == null`) within the listed modules (or all
    /// modules when `mod_filter == null`). Multiple entries may
    /// overlap; a pass is skipped if *any* entry matches.
    pub const Skip = struct {
        pass_idx_lo: u32,
        pass_idx_hi: u32,
        func_filter: ?[]const u32 = null,
        mod_filter: ?[]const u32 = null,
    };
    /// Cap the per-function pipeline to the first `n` passes for the
    /// listed functions (or all functions when `func_filter == null`)
    /// within the listed modules (or all modules when
    /// `mod_filter == null`). Only one `Limit` is supported — the
    /// env parser overwrites on repeat.
    pub const Limit = struct {
        n: u32,
        func_filter: ?[]const u32 = null,
        mod_filter: ?[]const u32 = null,
    };
    /// Scope for function-level prelude skips. `null` filters mean "all
    /// functions/modules"; non-null slices narrow to the listed indices.
    pub const PreludeFilter = struct {
        func_filter: ?[]const u32 = null,
        mod_filter: ?[]const u32 = null,
    };

    skip: []const Skip = &.{},
    limit: ?Limit = null,
    /// Module-level prelude skip for `inlineSmallFunctions`. `&.{}`
    /// means disabled, `null` means every module, and a non-empty slice
    /// means only those module indices.
    skip_inline_small: ?[]const u32 = &.{},
    /// Function-level prelude skips. `null` means disabled; `.{}`
    /// means every module/function; non-null fields inside the struct
    /// narrow to the listed module/function indices.
    skip_promote_ssa: ?PreludeFilter = null,
    skip_phis_to_locals: ?PreludeFilter = null,

    /// True when no filtering is configured anywhere.
    pub fn isEmpty(self: PassBisectSpec) bool {
        return self.skip.len == 0 and
            self.limit == null and
            !preludeFilterEnabled(self.skip_inline_small) and
            self.skip_promote_ssa == null and
            self.skip_phis_to_locals == null;
    }

    /// True when this spec may alter any function in `module_idx`.
    /// Used for module-level scheduling decisions: a spec scoped to a
    /// different `:mod=N` must leave this module's optimization loop
    /// byte-for-byte equivalent to the unfiltered path.
    pub fn affectsModule(self: PassBisectSpec, module_idx: u32) bool {
        if (self.skipsInlineSmall(module_idx) or
            preludeFilterMatchesModule(self.skip_promote_ssa, module_idx) or
            preludeFilterMatchesModule(self.skip_phis_to_locals, module_idx))
        {
            return true;
        }
        return self.hasPassPipelineFilterInModule(module_idx);
    }

    /// True when the per-function pass slice is filtered in
    /// `module_idx`. Unlike prelude skips, these filters can affect only
    /// a subset of functions, so the outer inlining loop must be capped
    /// to avoid propagating partial-pipeline effects into callers.
    pub fn hasPassPipelineFilterInModule(self: PassBisectSpec, module_idx: u32) bool {
        if (self.limit) |lim| {
            if (modMatches(lim.mod_filter, module_idx)) return true;
        }
        for (self.skip) |s| {
            if (modMatches(s.mod_filter, module_idx)) return true;
        }
        return false;
    }

    /// True when pass index `pass_idx` should be skipped for function
    /// `func_idx` in module `module_idx` per any `Skip` entry.
    /// `module_idx` of 0 is the default for callers (single-module
    /// `zamrc compile`) that don't track a per-core module index;
    /// `:mod=N` filters in such a context never match unless `N == 0`.
    pub fn shouldSkip(self: PassBisectSpec, module_idx: u32, func_idx: u32, pass_idx: u32) bool {
        for (self.skip) |s| {
            if (pass_idx < s.pass_idx_lo or pass_idx > s.pass_idx_hi) continue;
            if (!modMatches(s.mod_filter, module_idx)) continue;
            if (funcMatches(s.func_filter, func_idx)) return true;
        }
        return false;
    }

    /// The pipeline-length cap for `func_idx` in module `module_idx`,
    /// or `null` when no `Limit` applies (run the full slice).
    pub fn effectiveLimit(self: PassBisectSpec, module_idx: u32, func_idx: u32) ?u32 {
        const lim = self.limit orelse return null;
        if (!modMatches(lim.mod_filter, module_idx)) return null;
        if (!funcMatches(lim.func_filter, func_idx)) return null;
        return lim.n;
    }

    pub fn skipsInlineSmall(self: PassBisectSpec, module_idx: u32) bool {
        return preludeMatches(self.skip_inline_small, module_idx);
    }

    pub fn skipsPromoteSSA(self: PassBisectSpec, module_idx: u32, func_idx: u32) bool {
        return preludeFilterMatchesFunction(self.skip_promote_ssa, module_idx, func_idx) or
            preludeFilterMatchesFunction(self.skip_phis_to_locals, module_idx, func_idx);
    }

    pub fn skipsPhisToLocals(self: PassBisectSpec, module_idx: u32, func_idx: u32) bool {
        return preludeFilterMatchesFunction(self.skip_phis_to_locals, module_idx, func_idx);
    }

    pub fn lowerPhisSkipForcesPromote(self: PassBisectSpec) bool {
        const lower = self.skip_phis_to_locals orelse return false;
        const promote = self.skip_promote_ssa orelse return true;
        return !preludeFilterCovers(promote, lower);
    }

    /// True when this spec narrows behaviour for `func_idx` in
    /// `module_idx` at all. Used to decide per-function verifier
    /// suppression: partial pipelines on a function can leave its IR
    /// in a state later cleanups would normalise, tripping benign
    /// structural checks.
    pub fn affectsFunction(self: PassBisectSpec, module_idx: u32, func_idx: u32) bool {
        if (self.skipsInlineSmall(module_idx) or self.skipsPromoteSSA(module_idx, func_idx)) return true;
        if (self.effectiveLimit(module_idx, func_idx) != null) return true;
        for (self.skip) |s| {
            if (!modMatches(s.mod_filter, module_idx)) continue;
            if (funcMatches(s.func_filter, func_idx)) return true;
        }
        return false;
    }

    fn funcMatches(filter: ?[]const u32, func_idx: u32) bool {
        const list = filter orelse return true;
        for (list) |f| if (f == func_idx) return true;
        return false;
    }

    fn modMatches(filter: ?[]const u32, module_idx: u32) bool {
        const list = filter orelse return true;
        for (list) |m| if (m == module_idx) return true;
        return false;
    }

    fn preludeFilterEnabled(filter: ?[]const u32) bool {
        const list = filter orelse return true;
        return list.len != 0;
    }

    fn preludeMatches(filter: ?[]const u32, module_idx: u32) bool {
        const list = filter orelse return true;
        if (list.len == 0) return false;
        for (list) |m| if (m == module_idx) return true;
        return false;
    }

    fn preludeFilterMatchesModule(filter: ?PreludeFilter, module_idx: u32) bool {
        const f = filter orelse return false;
        return modMatches(f.mod_filter, module_idx);
    }

    fn preludeFilterMatchesFunction(filter: ?PreludeFilter, module_idx: u32, func_idx: u32) bool {
        const f = filter orelse return false;
        return modMatches(f.mod_filter, module_idx) and funcMatches(f.func_filter, func_idx);
    }

    fn preludeFilterCovers(cover: PreludeFilter, covered: PreludeFilter) bool {
        return filterDimensionCovers(cover.mod_filter, covered.mod_filter) and
            filterDimensionCovers(cover.func_filter, covered.func_filter);
    }

    fn filterDimensionCovers(cover: ?[]const u32, covered: ?[]const u32) bool {
        if (cover == null) return true;
        const covered_list = covered orelse return false;
        for (covered_list) |item| {
            var found = false;
            for (cover.?) |cover_item| {
                if (cover_item == item) {
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }
        return true;
    }
};

const PassEntry = struct {
    fn_ptr: PassFn,
    name: []const u8,
    /// Opcode sets the pass needs one member of each from to have any effect.
    needs: []const OpSet = &.{},
};

fn anyOp(comptime ops: []const std.meta.Tag(ir.Inst.Op)) OpSet {
    return comptime .initMany(ops);
}
const scalar_access = anyOp(&.{ .load, .v128_load_extend, .store });

// Registry of every PassFn referenced from the default pipelines
// (`default_passes`, `x86_64_default_passes`, and their `_no_iv` /
// `_no_unroll` variants). `passName` linear-scans this table; the
// pipelines are small enough (~30 entries) that a hash lookup isn't
// worth the maintenance burden. New passes added to a pipeline MUST be
// registered here so dump hooks see a stable name instead of
// `"<unknown>"`.
const pass_registry = [_]PassEntry{
    .{ .fn_ptr = &forwardLocalGet, .name = "forwardLocalGet", .needs = &.{anyOp(&.{.local_get})} },
    .{ .fn_ptr = &constantFold, .name = "constantFold" },
    .{ .fn_ptr = &algebraicSimplify, .name = "algebraicSimplify" },
    .{ .fn_ptr = &strengthReduceMul, .name = "strengthReduceMul", .needs = &.{anyOp(&.{.mul})} },
    .{ .fn_ptr = &strengthReduceMulShiftAdd, .name = "strengthReduceMulShiftAdd", .needs = &.{anyOp(&.{.mul})} },
    .{ .fn_ptr = &foldCompoundLea, .name = "foldCompoundLea", .needs = &.{anyOp(&.{.add})} },
    .{ .fn_ptr = &strengthReduceDivRem, .name = "strengthReduceDivRem", .needs = &.{anyOp(&.{ .div_u, .rem_u })} },
    .{ .fn_ptr = &foldConstantBranches, .name = "foldConstantBranches", .needs = &.{ anyOp(&.{.br_if}), anyOp(&.{.iconst_32}) } },
    .{ .fn_ptr = &foldInverseCompareEqz, .name = "foldInverseCompareEqz", .needs = &.{anyOp(&.{.eqz})} },
    .{ .fn_ptr = &foldBranchOnEqz, .name = "foldBranchOnEqz", .needs = &.{ anyOp(&.{.br_if}), anyOp(&.{ .eqz, .xor }) } },
    .{ .fn_ptr = &threadChainedConditionalBranches, .name = "threadChainedConditionalBranches" },
    .{ .fn_ptr = &tailDuplicateSmallJoins, .name = "tailDuplicateSmallJoins" },
    .{ .fn_ptr = &foldSelectOnEqz, .name = "foldSelectOnEqz", .needs = &.{ anyOp(&.{.select}), anyOp(&.{.eqz}) } },
    .{ .fn_ptr = &foldSignExtendingLoad, .name = "foldSignExtendingLoad", .needs = &.{ anyOp(&.{ .extend8_s, .extend16_s, .extend32_s }), anyOp(&.{.load}) } },
    .{ .fn_ptr = &foldFloatUnaryIdempotents, .name = "foldFloatUnaryIdempotents", .needs = &.{anyOp(&.{ .f_neg, .f_abs })} },
    .{ .fn_ptr = &foldWrapOfExtend, .name = "foldWrapOfExtend", .needs = &.{ anyOp(&.{.wrap_i64}), anyOp(&.{ .extend_i32_s, .extend_i32_u }) } },
    .{ .fn_ptr = &globalValueNumbering, .name = "globalValueNumbering" },
    .{ .fn_ptr = &inductionVariableSimplification, .name = "inductionVariableSimplification", .needs = &.{ anyOp(&.{.local_set}), anyOp(&.{.add}), anyOp(&.{ .load, .store }) } },
    .{ .fn_ptr = &hoistLoopInvariantCode, .name = "hoistLoopInvariantCode" },
    .{ .fn_ptr = &unrollSmallFixedLoops, .name = "unrollSmallFixedLoops", .needs = &.{ anyOp(&.{.local_set}), anyOp(&.{.add}), anyOp(&.{.lt_s}), anyOp(&.{.br_if}) } },
    .{ .fn_ptr = &@import("forward_redundant_loads.zig").forwardRedundantLoads, .name = "forwardRedundantLoads", .needs = &.{anyOp(&.{ .load, .local_get })} },
    .{ .fn_ptr = &@import("forward_redundant_loads_dominator.zig").forwardRedundantLoadsDominator, .name = "forwardRedundantLoadsDominator", .needs = &.{anyOp(&.{.load})} },
    .{ .fn_ptr = &deadStoreElimination, .name = "deadStoreElimination", .needs = &.{anyOp(&.{.store})} },
    .{ .fn_ptr = &deadCodeElimination, .name = "deadCodeElimination" },
    .{ .fn_ptr = &deadLocalSetElimination, .name = "deadLocalSetElimination" },
    .{ .fn_ptr = &deadCodeAndLocalSetCleanup, .name = "deadCodeAndLocalSetCleanup" },
    .{ .fn_ptr = &hoistLoopBoundsChecks, .name = "hoistLoopBoundsChecks", .needs = &.{scalar_access} },
    .{ .fn_ptr = &elideRedundantBoundsChecks, .name = "elideRedundantBoundsChecks", .needs = &.{scalar_access} },
    .{ .fn_ptr = &foldLoadStoreOffset, .name = "foldLoadStoreOffset", .needs = &.{ anyOp(&.{.add}), scalar_access } },
};

/// Map a `PassFn` to its canonical name (used by `DumpHook` callers to
/// match `--dump-ir-after=<name>` selectors). Returns `"<unknown>"` for
/// passes not in the registry — that indicates a missing entry above.
pub fn passName(p: PassFn) []const u8 {
    return passEntry(p).name;
}

fn passEntry(p: PassFn) PassEntry {
    for (pass_registry) |entry| {
        if (p == entry.fn_ptr) return entry;
    }
    return .{ .fn_ptr = p, .name = "<unknown>" };
}

fn passMutatesCfg(p: PassFn) bool {
    return p == &foldConstantBranches or
        p == &foldBranchOnEqz or
        p == &threadChainedConditionalBranches or
        p == &tailDuplicateSmallJoins or
        p == &hoistLoopInvariantCode or
        p == &unrollSmallFixedLoops;
}

// ── Loop-invariant bounds-check hoisting ────────────────────────────────────

/// Hoist loop-invariant bounds checks to the loop preheader.
///
/// For each natural loop, scans the loop's **entry path** (the blocks every
/// entry to the loop executes before it can exit or do anything observable,
/// see `trap_order.loopEntryPath`) for accesses whose base VReg is
/// loop-invariant (defined outside the loop). For each such base, inserts a
/// single guard load in the preheader with `checked_end = max(end)` across the
/// scanned accesses with that base. The guard's bounds check runs once before
/// the loop; all covered loop accesses are marked `bounds_known = true` so
/// codegen skips their inline checks.
///
/// Soundness:
///   - Only accesses that the first iteration reaches unconditionally, with
///     nothing observable before them, are considered. A preheader trap is
///     therefore indistinguishable from the first-iteration trap. In
///     particular a loop that can exit before the access, such as a zero-trip
///     `while` loop, must not trap at all.
///   - The scan includes a store's own check but stops at the store itself,
///     since later traps must not pre-empt its write.
///   - The preheader must be a dedicated single-successor block
///     (`br header`), ensuring the guard runs only on paths entering
///     the loop. PR #490 Stage B synthesises preheaders where the
///     wasm front-end did not produce one.
///   - Wasm memory grows monotonically, so a passing preheader check
///     remains valid for all subsequent iterations (even if memory
///     grows inside the loop body).
///   - Only loop accesses whose end is covered by the guard are marked
///     `bounds_known`.
pub fn hoistLoopBoundsChecks(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    if (func.blocks.items.len == 0) return false;

    const cfg_cache = analysis.currentCfgAnalysisCache();
    var owned_dom: ?analysis.DomTree = null;
    defer if (owned_dom) |*dom| dom.deinit();
    const dom: *const analysis.DomTree = if (cfg_cache) |cache|
        try cache.getDominators(func)
    else blk: {
        owned_dom = try analysis.computeDominators(func, allocator);
        break :blk &owned_dom.?;
    };

    var lf = try analysis.computeLoopsCached(func, dom, allocator, cfg_cache);
    defer lf.deinit();
    if (lf.loops.len == 0) return false;

    var owned_predecessors: ?analysis.BlockLists = null;
    defer if (owned_predecessors) |*preds| preds.deinit();
    const predecessors: *const analysis.BlockLists = if (cfg_cache) |cache|
        try cache.getPredecessors(func)
    else blk: {
        owned_predecessors = try analysis.buildPredecessors(func, allocator);
        break :blk &owned_predecessors.?;
    };

    // Build def-block map: for each VReg, which block defines it?
    var def_block = VRegMap(ir.BlockId).initHint(allocator, func.next_vreg);
    defer def_block.deinit();
    for (func.blocks.items, 0..) |block, idx| {
        for (block.instructions.items) |inst| {
            if (inst.dest) |d| try def_block.put(d, @intCast(idx));
        }
    }

    // Per-base max-end accumulators, reused across loops. Memory 0 keeps a
    // table of its own, so its guards stay in the order they always had.
    var base_max = std.AutoHashMap(ir.VReg, u64).init(allocator);
    defer base_max.deinit();
    var indexed_max = std.AutoHashMap(MemoryBase, u64).init(allocator);
    defer indexed_max.deinit();

    // Reused per-loop entry-path scratch buffer.
    var entry_path: std.ArrayList(ir.BlockId) = .empty;
    defer entry_path.deinit(allocator);

    var changed = false;
    for (lf.loops) |*loop| {
        // ── Find dedicated preheader ──
        // The unique non-loop predecessor of the header whose sole
        // successor is the header (unconditional `br header`).
        const header_preds = predecessors.get(loop.header) orelse continue;
        var preheader: ?ir.BlockId = null;
        for (header_preds) |p| {
            if (!loop.containsBlock(p)) {
                if (preheader != null) {
                    preheader = null;
                    break; // multiple outside predecessors → no unique preheader
                }
                preheader = p;
            }
        }
        const ph = preheader orelse continue;

        // Verify it's a dedicated preheader: sole successor = header.
        const ph_block = &func.blocks.items[ph];
        const ph_insts = ph_block.instructions.items;
        if (ph_insts.len == 0) continue;
        const ph_term = ph_insts[ph_insts.len - 1];
        switch (ph_term.op) {
            .br => |target| {
                if (target != loop.header) continue;
            },
            else => continue, // br_if, br_table, ret, etc. → not dedicated
        }

        // Verify preheader dominates header (sanity).
        if (!dom.dominates(ph, loop.header)) continue;

        // ── Scan the entry path for loop-invariant bases ──
        // Blocks after the first are listed only when everything before them
        // is transparent, so stopping at the first opaque instruction (at the
        // latest, each block's terminator) keeps the scan in order.
        base_max.clearRetainingCapacity();
        indexed_max.clearRetainingCapacity();
        try trap_order.loopEntryPath(func, loop, dom, allocator, &entry_path);
        for (entry_path.items) |bid| {
            for (func.blocks.items[bid].instructions.items) |*inst| {
                if (trap_order.memAccess(inst)) |access| {
                    const db = def_block.get(access.base);
                    if (!access.bounds_known.* and db != null and !loop.containsBlock(db.?)) {
                        const max_end = if (access.memory_idx == 0) blk: {
                            const gop = try base_max.getOrPut(access.base);
                            if (!gop.found_existing) gop.value_ptr.* = 0;
                            break :blk gop.value_ptr;
                        } else blk: {
                            const gop = try indexed_max.getOrPut(.{ .memory_idx = access.memory_idx, .base = access.base });
                            if (!gop.found_existing) gop.value_ptr.* = 0;
                            break :blk gop.value_ptr;
                        };
                        max_end.* = @max(max_end.*, access.end());
                    }
                }
                if (!trap_order.isTransparent(inst.*)) break;
            }
        }

        if (base_max.count() == 0 and indexed_max.count() == 0) continue;

        // ── Insert guard loads in preheader + mark loop accesses ──
        var bit = base_max.iterator();
        while (bit.next()) |kv| try insertBoundsGuard(func, ph_block, 0, kv.key_ptr.*, kv.value_ptr.*);
        var indexed_it = indexed_max.iterator();
        while (indexed_it.next()) |kv|
            try insertBoundsGuard(func, ph_block, kv.key_ptr.memory_idx, kv.key_ptr.base, kv.value_ptr.*);

        // Mark all loop-body accesses that the guards cover.
        for (loop.blocks) |bid| {
            for (func.blocks.items[bid].instructions.items) |*inst| {
                const access = trap_order.memAccess(inst) orelse continue;
                const guarded_end = if (access.memory_idx == 0)
                    base_max.get(access.base) orelse continue
                else
                    indexed_max.get(.{ .memory_idx = access.memory_idx, .base = access.base }) orelse continue;
                if (access.bounds_known.* or access.end() > guarded_end) continue;
                access.bounds_known.* = true;
                changed = true;
            }
        }
    }
    return changed;
}

/// A guest address in one memory.
const MemoryBase = struct { memory_idx: u32, base: ir.VReg };

/// A table keyed by `MemoryBase`. Memory 0, by far the most common, gets a
/// dense map.
fn PerMemory(comptime V: type) type {
    return struct {
        const Self = @This();

        zero: VRegMap(V),
        other: std.AutoHashMap(MemoryBase, V),

        fn init(allocator: std.mem.Allocator, key_hint: u32) Self {
            return .{ .zero = .initHint(allocator, key_hint), .other = .init(allocator) };
        }

        fn deinit(self: *Self) void {
            self.zero.deinit();
            self.other.deinit();
        }

        fn get(self: *const Self, key: MemoryBase) ?V {
            return if (key.memory_idx == 0) self.zero.get(key.base) else self.other.get(key);
        }

        fn put(self: *Self, key: MemoryBase, value: V) !void {
            (try self.getOrPut(key)).value_ptr.* = value;
        }

        fn getOrPut(self: *Self, key: MemoryBase) !VRegMap(V).GetOrPutResult {
            if (key.memory_idx == 0) return self.zero.getOrPut(key.base);
            const gop = try self.other.getOrPut(key);
            return .{ .value_ptr = gop.value_ptr, .found_existing = gop.found_existing };
        }

        fn clearRetainingCapacity(self: *Self) void {
            self.zero.clearRetainingCapacity();
            self.other.clearRetainingCapacity();
        }
    };
}

/// Insert, before the preheader's terminator, a load whose bounds check covers
/// `[base, base + max_end)` in memory `memory_idx`.
fn insertBoundsGuard(func: *ir.IrFunction, ph_block: *ir.BasicBlock, memory_idx: u32, base: ir.VReg, max_end: u64) !void {
    const guard_dest = func.newVReg();
    const guard_pos = ph_block.instructions.items.len - 1;
    try ph_block.instructions.insert(ph_block.allocator, guard_pos, .{
        .op = .{ .load = .{
            .base = base,
            .offset = 0,
            .size = 1,
            .checked_end = max_end,
            .memory_idx = memory_idx,
        } },
        .dest = guard_dest,
        .type = .i32,
    });
}

/// Whether `inst` is a single cheap instruction with one register operand.
/// `consts` holds the integer constants, which codegen folds into their uses.
fn isCheapToRepeat(inst: ir.Inst, consts: *const VRegMap(void)) bool {
    return switch (inst.op) {
        .add, .@"and", .@"or", .xor => |b| consts.contains(b.rhs) or consts.contains(b.lhs),
        .sub, .shl, .shr_s, .shr_u => |b| consts.contains(b.rhs),
        .wrap_i64, .extend_i32_s, .extend_i32_u => true,
        else => false,
    };
}

/// Hoist loop-invariant pure instructions to the loop preheader.
///
/// An instruction is hoistable when `isPure` and `!hasSideEffect` and
/// ALL operand VRegs are defined outside the loop body.  Iterates to
/// a fixed point so cascading works (e.g. hoisting a constant exposes
/// an add that depends on it).
///
/// `local_get` and `global_get` are not in `isPure` (they read external
/// state, not a pure VReg computation) but are still safe to hoist when
/// the corresponding wasm-local / wasm-global is never written inside
/// the loop. For `global_get` we additionally require the loop body to
/// contain no calls — a call can `global_set` through the callee.
/// Wasm locals are function-private, so calls cannot mutate them and
/// `local_get` only needs `local_set` exclusion.
///
/// Trapping wasm loads (`load`, `v128_load*`) are speculatively hoisted
/// when (a) the loop body contains no memory-mutating op, call or atomic, and
/// (b) the load lies on the loop's entry path (`trap_order.loopEntryPath`).
/// Condition (b) guarantees that every loop entry executes the load before
/// the loop can exit or do anything observable, making the hoist
/// trap-equivalent: the hoisted load traps in the preheader at the same
/// input the original would have on iteration 1.
///
/// Blocks that run less often than the loop is entered keep their code. The
/// arms of an interpreter's dispatch switch are the extreme case: each entry
/// would compute the values of every arm and keep them live across the loop.
/// For the same reason a loop with calls keeps values that are as cheap to
/// compute again (`isCheapToRepeat`) as to reload after the call.
///
/// When the loop lacks a dedicated `.br`-terminated preheader (either no
/// preheader at all, or a `br_if` / `br_table` entry, or multiple
/// non-loop predecessors), a preheader is synthesized in-place by
/// retargeting each non-loop predecessor's header edge through a fresh
/// `.br header` block. See `synthesizeLoopPreheader`.
pub fn hoistLoopInvariantCode(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    if (func.blocks.items.len == 0) return false;

    const cfg_cache = analysis.currentCfgAnalysisCache();
    var owned_dom: ?analysis.DomTree = null;
    defer if (owned_dom) |*dom| dom.deinit();
    const dom: *const analysis.DomTree = if (cfg_cache) |cache|
        try cache.getDominators(func)
    else blk: {
        owned_dom = try analysis.computeDominators(func, allocator);
        break :blk &owned_dom.?;
    };

    var lf = try analysis.computeLoopsCached(func, dom, allocator, cfg_cache);
    defer lf.deinit();
    if (lf.loops.len == 0) return false;

    var owned_predecessors: ?analysis.BlockLists = null;
    defer if (owned_predecessors) |*preds| preds.deinit();
    const predecessors: *const analysis.BlockLists = if (cfg_cache) |cache|
        try cache.getPredecessors(func)
    else blk: {
        owned_predecessors = try analysis.buildPredecessors(func, allocator);
        break :blk &owned_predecessors.?;
    };

    var def_block = VRegMap(ir.BlockId).initHint(allocator, func.next_vreg);
    defer def_block.deinit();
    var consts = VRegMap(void).initHint(allocator, func.next_vreg);
    defer consts.deinit();
    for (func.blocks.items, 0..) |block, idx| {
        for (block.instructions.items) |inst| {
            const dest = inst.dest orelse continue;
            try def_block.put(dest, @intCast(idx));
            if (inst.op == .iconst_32 or inst.op == .iconst_64) try consts.put(dest, {});
        }
    }

    const freq = try analysis.computeBlockFrequencies(func, allocator);
    defer allocator.free(freq);

    var changed = false;
    for (lf.loops) |*loop| {
        const entry_freq = freq[loop.header] / analysis.LOOP_TRIP_FACTOR;
        // Defer preheader resolution until we actually hoist something.
        // Synthesizing a preheader for a loop with nothing to hoist
        // needlessly creates an empty `br header` block that
        // `tailDuplicateSmallJoins` immediately absorbs again; the two
        // passes then ping-pong forever (each iteration leaks one dead
        // block) and the per-function fixpoint never converges, making
        // codegen build-layout-sensitive (issue #813). Resolve — and, if
        // necessary, synthesize — the preheader lazily on the first real
        // hoist instead.
        var ph_opt: ?ir.BlockId = null;
        var ph_resolved = false;
        // One-shot scan of the loop body: which wasm-local / wasm-global
        // indices are written, and does the body contain any call or
        // memory-mutating op?
        var set_locals = std.AutoHashMap(u32, void).init(allocator);
        defer set_locals.deinit();
        var set_globals = std.AutoHashMap(u32, void).init(allocator);
        defer set_globals.deinit();
        var sets_imported_global = false;
        var loop_has_call = false;
        var loop_has_memory_write = false;
        for (loop.blocks) |bid| {
            for (func.blocks.items[bid].instructions.items) |inst| {
                switch (inst.op) {
                    .local_set => |ls| try set_locals.put(ls.idx, {}),
                    .global_set => |gs| {
                        try set_globals.put(gs.idx, {});
                        if (gs.idx < func.imported_globals) sets_imported_global = true;
                    },
                    .call, .call_indirect, .call_ref => loop_has_call = true,
                    .store, .v128_store, .v128_store_lane => loop_has_memory_write = true,
                    // Atomics count even when they only read: a plain load
                    // must not move across the synchronization they provide.
                    else => if (opIsLoadBarrier(inst.op)) {
                        loop_has_memory_write = true;
                    },
                }
            }
        }

        // Loads may be hoisted from these blocks only (#494), and only from
        // ahead of the first opaque instruction in the last one.
        var entry_path: std.ArrayList(ir.BlockId) = .empty;
        defer entry_path.deinit(allocator);
        if (!loop_has_call and !loop_has_memory_write) {
            try trap_order.loopEntryPath(func, loop, dom, allocator, &entry_path);
        }

        var any = true;
        hoist_loop: while (any) {
            any = false;
            for (loop.blocks) |bid| {
                // A dead block that still branches into the loop belongs to
                // it, but its operands need not dominate the preheader.
                if (dom.idom[bid] == null) continue;
                if (freq[bid] < entry_freq) continue;
                var block = &func.blocks.items[bid];
                var on_entry_path = std.mem.indexOfScalar(ir.BlockId, entry_path.items, bid) != null;
                var kept: usize = 0;
                for (0..block.instructions.items.len) |i| {
                    const inst = block.instructions.items[i];
                    block.instructions.items[kept] = inst;
                    kept += 1;
                    on_entry_path = on_entry_path and trap_order.isTransparent(inst);

                    // local_get / global_get are not in `isPure` because
                    // they read external state, but are safe to hoist
                    // under the per-loop invariance conditions above.
                    const is_invariant_local_get = switch (inst.op) {
                        .local_get => |idx| !set_locals.contains(idx),
                        else => false,
                    };
                    const is_invariant_global_get = switch (inst.op) {
                        .global_get => |idx| !loop_has_call and !set_globals.contains(idx) and
                            !(sets_imported_global and idx < func.imported_globals),
                        else => false,
                    };
                    // Speculative load hoisting (Stage C, #446, extended
                    // per #494). A trapping load is safe to hoist iff:
                    //  (a) the loop body has no memory-mutating op and
                    //      no call (else the load could observe a
                    //      different value across iterations);
                    //  (b) every loop entry reaches it before the loop can
                    //      exit or do anything observable, so hoisting
                    //      preserves the trap point.
                    const is_speculative_load = on_entry_path and switch (inst.op) {
                        .load,
                        .v128_load,
                        .v128_load_splat,
                        .v128_load_zero,
                        .v128_load_extend,
                        .v128_load_lane,
                        => true,
                        else => false,
                    };
                    const eligible_by_kind = is_invariant_local_get or is_invariant_global_get or is_speculative_load or
                        (inst.dest != null and isPure(inst) and !hasSideEffect(inst));
                    if (!eligible_by_kind or (loop_has_call and isCheapToRepeat(inst, &consts))) continue;
                    const used = getUsedVRegs(inst);
                    var ok = true;
                    for (used.slice()) |v| {
                        if (def_block.get(v)) |db| {
                            if (loop.containsBlock(db)) {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if (!ok) continue;

                    // First hoist for this loop: resolve (and, if needed,
                    // synthesize) the preheader now. A null result means the
                    // header has no predecessor outside the loop, so nothing
                    // here can be hoisted — abandon this loop's hoisting.
                    if (!ph_resolved) {
                        ph_opt = try obtainLoopPreheader(func, loop, predecessors, &owned_predecessors, dom, allocator);
                        ph_resolved = true;
                        if (ph_opt == null) break :hoist_loop;
                        // Synthesis may append a block and reallocate
                        // `func.blocks`, invalidating `block`; re-fetch it.
                        block = &func.blocks.items[bid];
                    }
                    const ph = ph_opt.?;

                    const ph_block = &func.blocks.items[ph];
                    try ph_block.instructions.insert(ph_block.allocator, ph_block.instructions.items.len - 1, inst);
                    kept -= 1;
                    // A synthesized preheader is in no loop's block list, not
                    // even an enclosing one's. Record the header's immediate
                    // dominator: it is in every loop the preheader is in.
                    if (inst.dest) |d| try def_block.put(d, dom.idom[loop.header].?);
                    any = true;
                    changed = true;
                }
                block.instructions.shrinkRetainingCapacity(kept);
            }
        }
    }
    return changed;
}

/// Resolve a dedicated preheader for `loop`: either an existing block
/// whose sole terminator is `.br loop.header` and which dominates the
/// header, or — failing that — a freshly synthesized one. Returns
/// `null` only when the loop header has no non-loop predecessor at all
/// (i.e., the header is unreachable from outside the loop).
fn obtainLoopPreheader(
    func: *ir.IrFunction,
    loop: *const analysis.Loop,
    predecessors: *const analysis.BlockLists,
    owned_predecessors: *?analysis.BlockLists,
    dom: *const analysis.DomTree,
    allocator: std.mem.Allocator,
) !?ir.BlockId {
    const active_preds: *const analysis.BlockLists =
        if (owned_predecessors.*) |*owned| owned else predecessors;
    const header_preds = active_preds.get(loop.header) orelse return null;

    var unique_non_loop_pred: ?ir.BlockId = null;
    var multiple_non_loop = false;
    var any_non_loop = false;
    for (header_preds) |p| {
        if (loop.containsBlock(p)) continue;
        any_non_loop = true;
        if (unique_non_loop_pred != null) {
            multiple_non_loop = true;
        } else {
            unique_non_loop_pred = p;
        }
    }
    if (!any_non_loop) return null;

    if (!multiple_non_loop) {
        if (unique_non_loop_pred) |p| {
            const ph_insts = func.blocks.items[p].instructions.items;
            if (ph_insts.len > 0) {
                const last = ph_insts[ph_insts.len - 1];
                const is_clean_br = switch (last.op) {
                    .br => |t| t == loop.header,
                    else => false,
                };
                if (is_clean_br and dom.dominates(p, loop.header)) {
                    return p;
                }
            }
        }
    }

    if (owned_predecessors.* == null) {
        owned_predecessors.* = try predecessors.clone(allocator);
    }
    const mutable_preds = &owned_predecessors.*.?;
    const mutable_header_preds = mutable_preds.get(loop.header) orelse return null;
    return try synthesizeLoopPreheader(func, loop, mutable_header_preds, mutable_preds, allocator);
}

/// True iff `bid` is an exiting block of `loop`: its terminator has
/// at least one successor outside `loop.blocks`, or it is a function-
/// exit terminator (`ret`/`unreachable`) and therefore leaves the loop
/// implicitly. A block with no instructions is treated as exiting as a
/// fail-safe — such a block is malformed and conservatively blocks any
/// speculative hoist that would rely on dominating it.
pub fn isLoopExitingBlock(func: *const ir.IrFunction, loop: *const analysis.Loop, bid: ir.BlockId) bool {
    const block = func.blocks.items[bid];
    if (block.instructions.items.len == 0) return true;
    const term = block.instructions.items[block.instructions.items.len - 1].op;
    return switch (term) {
        .br => |t| !loop.containsBlock(t),
        .br_if => |bi| !loop.containsBlock(bi.then_block) or !loop.containsBlock(bi.else_block),
        .br_table => |bt| blk: {
            if (!loop.containsBlock(bt.default)) break :blk true;
            for (bt.targets) |t| if (!loop.containsBlock(t)) break :blk true;
            break :blk false;
        },
        else => true,
    };
}

/// Allocate a fresh block, retarget every non-loop predecessor's
/// header-bound edge through it, and emit `.br loop.header` as its
/// sole instruction. The synthesized block trivially dominates the
/// header by construction.
///
/// `predecessors` is updated in-place: the new block's pred list is
/// the set of non-loop preds, and the header's pred list now lists
/// the new block in place of those preds (latches preserved).
fn synthesizeLoopPreheader(
    func: *ir.IrFunction,
    loop: *const analysis.Loop,
    header_preds: []const ir.BlockId,
    predecessors: *analysis.BlockLists,
    allocator: std.mem.Allocator,
) !?ir.BlockId {
    var non_loop_preds: std.ArrayList(ir.BlockId) = .empty;
    defer non_loop_preds.deinit(allocator);
    for (header_preds) |p| {
        if (!loop.containsBlock(p)) try non_loop_preds.append(allocator, p);
    }
    if (non_loop_preds.items.len == 0) return null;

    const ph_new: ir.BlockId = try func.newBlock();
    try func.blocks.items[ph_new].append(.{ .op = .{ .br = loop.header } });

    for (non_loop_preds.items) |p| {
        const pred_block = &func.blocks.items[p];
        const ninsts = pred_block.instructions.items.len;
        if (ninsts == 0) continue;
        const term = &pred_block.instructions.items[ninsts - 1];
        switch (term.op) {
            .br => |t| if (t == loop.header) {
                term.op = .{ .br = ph_new };
            },
            .br_if => |*bi| {
                if (bi.then_block == loop.header) bi.then_block = ph_new;
                if (bi.else_block == loop.header) bi.else_block = ph_new;
            },
            .br_table => |*bt| {
                if (bt.default == loop.header) bt.default = ph_new;
                var has_header_target = false;
                for (bt.targets) |t| {
                    if (t == loop.header) {
                        has_header_target = true;
                        break;
                    }
                }
                if (has_header_target) {
                    const new_targets = try func.allocator.alloc(ir.BlockId, bt.targets.len);
                    for (bt.targets, 0..) |t, idx| {
                        new_targets[idx] = if (t == loop.header) ph_new else t;
                    }
                    try func.owned_br_table_targets.append(func.allocator, new_targets);
                    bt.targets = new_targets;
                }
            },
            else => {},
        }
    }

    try predecessors.set(ph_new, &.{non_loop_preds.items});

    var header_remaining: std.ArrayList(ir.BlockId) = .empty;
    defer header_remaining.deinit(allocator);
    for (header_preds) |p| {
        if (loop.containsBlock(p)) try header_remaining.append(allocator, p);
    }
    try header_remaining.append(allocator, ph_new);
    try predecessors.set(loop.header, &.{header_remaining.items});

    return ph_new;
}

const DefSite = struct { block: ir.BlockId, inst: usize };

fn buildDefSites(func: *const ir.IrFunction, allocator: std.mem.Allocator) !VRegMap(DefSite) {
    var defs = VRegMap(DefSite).initHint(allocator, func.next_vreg);
    errdefer defs.deinit();
    for (func.blocks.items, 0..) |block, bid| {
        for (block.instructions.items, 0..) |inst, ii| {
            if (inst.dest) |d| try defs.put(d, .{ .block = @intCast(bid), .inst = ii });
        }
    }
    return defs;
}

fn defInst(func: *const ir.IrFunction, defs: *const VRegMap(DefSite), v: ir.VReg) ?ir.Inst {
    const site = defs.get(v) orelse return null;
    return func.blocks.items[site.block].instructions.items[site.inst];
}

fn constI32Of(func: *const ir.IrFunction, defs: *const VRegMap(DefSite), v: ir.VReg) ?i32 {
    const inst = defInst(func, defs, v) orelse return null;
    return switch (inst.op) {
        .iconst_32 => |c| c,
        else => null,
    };
}

/// Local read by the `local_get` in `loop` that defines `v`. A read outside
/// the loop is ignored: its value does not follow the loop's updates.
fn loopLocalGetIdxOf(
    func: *const ir.IrFunction,
    loop: *const analysis.Loop,
    defs: *const VRegMap(DefSite),
    v: ir.VReg,
) ?u32 {
    const site = defs.get(v) orelse return null;
    if (!loop.containsBlock(site.block)) return null;
    return switch (func.blocks.items[site.block].instructions.items[site.inst].op) {
        .local_get => |idx| idx,
        else => null,
    };
}

fn dedicatedPreheader(
    func: *const ir.IrFunction,
    loop: *const analysis.Loop,
    predecessors: *const analysis.BlockLists,
    dom: *const analysis.DomTree,
) ?ir.BlockId {
    const header_preds = predecessors.get(loop.header) orelse return null;
    var preheader: ?ir.BlockId = null;
    for (header_preds) |p| {
        if (!loop.containsBlock(p)) {
            if (preheader != null) return null;
            preheader = p;
        }
    }
    const ph = preheader orelse return null;
    const ph_insts = func.blocks.items[ph].instructions.items;
    if (ph_insts.len == 0) return null;
    switch (ph_insts[ph_insts.len - 1].op) {
        .br => |target| if (target != loop.header) return null,
        else => return null,
    }
    if (!dom.dominates(ph, loop.header)) return null;
    return ph;
}

const Induction = struct {
    local_idx: u32,
    init: ?i32 = null,
    step: i32,
    step_vreg: ir.VReg,
    update_val: ir.VReg,
    update_block: ir.BlockId,
    update_index: usize,
};

/// Find `local_set i, i + const` in `loop`, where that is the only write to
/// `i` in the loop: `i` then changes only at the returned position, and always
/// by one step.
fn findPrimaryInduction(
    func: *const ir.IrFunction,
    loop: *const analysis.Loop,
    preheader: ir.BlockId,
    defs: *const VRegMap(DefSite),
) ?Induction {
    for (loop.blocks) |bid| {
        const block = func.blocks.items[bid];
        for (block.instructions.items, 0..) |inst, ii| {
            const ls = switch (inst.op) {
                .local_set => |ls| ls,
                else => continue,
            };
            const add_inst = defInst(func, defs, ls.val) orelse continue;
            const add = switch (add_inst.op) {
                .add => |a| a,
                else => continue,
            };

            var step_vreg: ir.VReg = undefined;
            if (loopLocalGetIdxOf(func, loop, defs, add.lhs) == ls.idx and constI32Of(func, defs, add.rhs) != null) {
                step_vreg = add.rhs;
            } else if (loopLocalGetIdxOf(func, loop, defs, add.rhs) == ls.idx and constI32Of(func, defs, add.lhs) != null) {
                step_vreg = add.lhs;
            } else {
                continue;
            }
            const step = constI32Of(func, defs, step_vreg) orelse continue;
            if (step == 0) continue;
            if (countLocalSets(func, loop, ls.idx) != 1) continue;

            var init: ?i32 = null;
            for (func.blocks.items[preheader].instructions.items) |ph_inst| {
                const ph_ls = switch (ph_inst.op) {
                    .local_set => |set| set,
                    else => continue,
                };
                if (ph_ls.idx != ls.idx) continue;
                init = constI32Of(func, defs, ph_ls.val);
            }

            return .{
                .local_idx = ls.idx,
                .init = init,
                .step = step,
                .step_vreg = step_vreg,
                .update_val = ls.val,
                .update_block = bid,
                .update_index = ii,
            };
        }
    }
    return null;
}

fn countLocalSets(func: *const ir.IrFunction, loop: *const analysis.Loop, idx: u32) usize {
    var n: usize = 0;
    for (loop.blocks) |bid| {
        for (func.blocks.items[bid].instructions.items) |inst| {
            if (inst.op == .local_set and inst.op.local_set.idx == idx) n += 1;
        }
    }
    return n;
}

fn currentInductionUpdateIndex(func: *const ir.IrFunction, ind: Induction) usize {
    const block = func.blocks.items[ind.update_block];
    for (block.instructions.items, 0..) |inst, ii| {
        if (inst.op == .local_set and inst.op.local_set.idx == ind.local_idx and inst.op.local_set.val == ind.update_val) return ii;
    }
    return @min(ind.update_index, block.instructions.items.len);
}

/// Whether `i` still holds at `use` the value that `read`, a `local_get i`
/// dominating it, observed.
fn inductionUnchanged(
    func: *const ir.IrFunction,
    loop: *const analysis.Loop,
    ind: Induction,
    read: DefSite,
    use: DefSite,
) bool {
    const update_in_read_block = ind.update_block == read.block;
    if (read.block == use.block) {
        return !(update_in_read_block and read.inst < ind.update_index and ind.update_index < use.inst);
    }
    if (update_in_read_block) return ind.update_index < read.inst;
    if (ind.update_block == use.block and ind.update_index < use.inst) return false;
    // Otherwise the update can only separate them if it reaches `use` without
    // starting a new iteration, in which `read` would run again.
    const insts = func.blocks.items[ind.update_block].instructions.items;
    return switch (insts[insts.len - 1].op) {
        .br => |target| target == loop.header,
        .br_if => |bi| (bi.then_block == loop.header or !loop.containsBlock(bi.then_block)) and
            (bi.else_block == loop.header or !loop.containsBlock(bi.else_block)),
        else => false,
    };
}

/// If the access at `use` addresses `base + i` for a loop-invariant `base` and
/// the value `i` has at that point, return `base`.
fn invariantAddressBase(
    func: *const ir.IrFunction,
    loop: *const analysis.Loop,
    defs: *const VRegMap(DefSite),
    addr: ir.VReg,
    ind: Induction,
    use: DefSite,
) ?ir.VReg {
    const inst = defInst(func, defs, addr) orelse return null;
    const add = switch (inst.op) {
        .add => |a| a,
        else => return null,
    };
    const lhs_is_iv = loopLocalGetIdxOf(func, loop, defs, add.lhs) == ind.local_idx;
    const rhs_is_iv = loopLocalGetIdxOf(func, loop, defs, add.rhs) == ind.local_idx;
    const base = if (lhs_is_iv and !rhs_is_iv) add.rhs else if (rhs_is_iv and !lhs_is_iv) add.lhs else return null;
    const base_def = defs.get(base) orelse return null;
    if (loop.containsBlock(base_def.block)) return null;
    const iv_read = defs.get(if (lhs_is_iv) add.lhs else add.rhs).?;
    if (!inductionUnchanged(func, loop, ind, iv_read, use)) return null;
    return base;
}

/// Strength-reduce stride-1 induction-addressed memory accesses.
///
/// This first implementation recognizes `local_set i, i + c` and rewrites
/// scalar `load`/`store` bases of the form `base + i` to use a synthetic
/// pointer local `p`, initialized in the preheader and bumped by the same
/// step immediately after the induction update.  Multi-stride (`i * stride`)
/// and preheader range-check collapsing are intentionally left for follow-up:
/// if a per-iteration bounds check on the same address pattern remains, future
/// work can collapse it to a single preheader range check on `[p, p + N*stride]`.
pub fn inductionVariableSimplification(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    if (func.blocks.items.len == 0) return false;

    const cfg_cache = analysis.currentCfgAnalysisCache();
    var owned_dom: ?analysis.DomTree = null;
    defer if (owned_dom) |*dom| dom.deinit();
    const dom: *const analysis.DomTree = if (cfg_cache) |cache|
        try cache.getDominators(func)
    else blk: {
        owned_dom = try analysis.computeDominators(func, allocator);
        break :blk &owned_dom.?;
    };

    var lf = try analysis.computeLoopsCached(func, dom, allocator, cfg_cache);
    defer lf.deinit();
    if (lf.loops.len == 0) return false;

    var owned_predecessors: ?analysis.BlockLists = null;
    defer if (owned_predecessors) |*preds| preds.deinit();
    const predecessors: *const analysis.BlockLists = if (cfg_cache) |cache|
        try cache.getPredecessors(func)
    else blk: {
        owned_predecessors = try analysis.buildPredecessors(func, allocator);
        break :blk &owned_predecessors.?;
    };

    var changed = false;
    for (lf.loops) |*loop| {
        // Restrict to innermost loops. For an outer loop that contains a
        // nested loop, `loop.blocks` includes the nested loop's blocks, so
        // `findPrimaryInduction` may pick the inner loop's `i = i + step`
        // as the outer's primary induction. The transform would then init
        // `p = base` only in the outer preheader, but `i` (and the inner
        // loop's IV) gets reset every outer iteration — leaving `p` stale
        // and producing out-of-bounds memory accesses (observed as a
        // CoreMark AOT trap, see #385).
        var is_innermost = true;
        for (loop.blocks) |bid| {
            if (bid == loop.header) continue;
            if (lf.header_loop.contains(bid)) {
                is_innermost = false;
                break;
            }
        }
        if (!is_innermost) continue;

        var defs = try buildDefSites(func, allocator);
        defer defs.deinit();

        const ph = dedicatedPreheader(func, loop, predecessors, dom) orelse continue;
        const ind = findPrimaryInduction(func, loop, ph, &defs) orelse continue;

        // The preheader initialiser below sets `p = base`, which is only
        // correct when `i` starts at 0. Skip otherwise — handling non-zero
        // init would require emitting a `p = base + init` add in the
        // preheader, deferred to a follow-up.
        const init_val = ind.init orelse continue;
        if (init_val != 0) continue;

        var ptr_locals = std.AutoHashMap(ir.VReg, u32).init(allocator);
        defer ptr_locals.deinit();
        var ptr_order: std.ArrayList(struct { base: ir.VReg, local: u32 }) = .empty;
        defer ptr_order.deinit(allocator);

        // Collect rewrites in a read-only pass before mutating any block's
        // instruction array: `defs` stores instruction indices, so inserting
        // `local_get` mid-scan would shift later indices and cause dependent
        // loads (`table[src[i]]`) to misread an earlier `add` as their base.
        const Rewrite = struct {
            bid: ir.BlockId,
            inst_idx: usize,
            base: ir.VReg,
        };
        var rewrites: std.ArrayList(Rewrite) = .empty;
        defer rewrites.deinit(allocator);

        for (loop.blocks) |bid| {
            const block = &func.blocks.items[bid];
            for (block.instructions.items, 0..) |inst, inst_idx| {
                const maybe_base: ?ir.VReg = switch (inst.op) {
                    inline .load, .store => |m| invariantAddressBase(func, loop, &defs, m.base, ind, .{ .block = bid, .inst = inst_idx }),
                    else => null,
                };
                if (maybe_base) |base| {
                    try rewrites.append(allocator, .{ .bid = bid, .inst_idx = inst_idx, .base = base });
                }
            }
        }

        if (rewrites.items.len == 0) continue;

        var prev_bid: ?ir.BlockId = null;
        var inserted_in_block: usize = 0;
        for (rewrites.items) |rw| {
            if (prev_bid == null or prev_bid.? != rw.bid) {
                prev_bid = rw.bid;
                inserted_in_block = 0;
            }
            const gop = try ptr_locals.getOrPut(rw.base);
            if (!gop.found_existing) {
                gop.value_ptr.* = func.local_count;
                func.local_count += 1;
                try ptr_order.append(allocator, .{ .base = rw.base, .local = gop.value_ptr.* });
            }
            const p_local = gop.value_ptr.*;
            const p_vreg = func.newVReg();
            const insert_pos = rw.inst_idx + inserted_in_block;
            var block = &func.blocks.items[rw.bid];
            try block.instructions.insert(func.allocator, insert_pos, .{
                .op = .{ .local_get = p_local },
                .dest = p_vreg,
                .type = .i32,
            });
            inserted_in_block += 1;
            switch (block.instructions.items[insert_pos + 1].op) {
                .load => |*ld| ld.base = p_vreg,
                .store => |*st| st.base = p_vreg,
                else => unreachable,
            }
            changed = true;
        }

        var ph_block = &func.blocks.items[ph];
        var insert_at = ph_block.instructions.items.len - 1;
        for (ptr_order.items) |entry| {
            try ph_block.instructions.insert(func.allocator, insert_at, .{
                .op = .{ .local_set = .{ .idx = entry.local, .val = entry.base } },
            });
            insert_at += 1;
        }

        var update_block = &func.blocks.items[ind.update_block];
        var update_at = currentInductionUpdateIndex(func, ind) + 1;
        for (ptr_order.items) |entry| {
            const cur = func.newVReg();
            const next = func.newVReg();
            try update_block.instructions.insert(func.allocator, update_at, .{
                .op = .{ .local_get = entry.local },
                .dest = cur,
                .type = .i32,
            });
            update_at += 1;
            try update_block.instructions.insert(func.allocator, update_at, .{
                .op = .{ .add = .{ .lhs = cur, .rhs = ind.step_vreg } },
                .dest = next,
                .type = .i32,
            });
            update_at += 1;
            try update_block.instructions.insert(func.allocator, update_at, .{
                .op = .{ .local_set = .{ .idx = entry.local, .val = next } },
            });
            update_at += 1;
        }
    }
    return changed;
}

fn loopBodySize(func: *const ir.IrFunction, loop: *const analysis.Loop) usize {
    var n: usize = 0;
    for (loop.blocks) |bid| n += func.blocks.items[bid].instructions.items.len;
    return n;
}

fn isLoopTarget(loop: *const analysis.Loop, target: ir.BlockId) bool {
    return loop.containsBlock(target);
}

fn findLoopExit(func: *const ir.IrFunction, loop: *const analysis.Loop) ?struct { exit: ir.BlockId, cond: ir.VReg } {
    const header = func.blocks.items[loop.header];
    if (header.instructions.items.len == 0) return null;
    const term = header.instructions.items[header.instructions.items.len - 1];
    const bi = switch (term.op) {
        .br_if => |bi| bi,
        else => return null,
    };
    // The trip count assumes the loop repeats while the condition holds.
    if (!isLoopTarget(loop, bi.then_block) or isLoopTarget(loop, bi.else_block)) return null;
    return .{ .exit = bi.else_block, .cond = bi.cond };
}

fn inductionValueAt(init: i32, step: i32, iter: u32) ?i32 {
    const value = @as(i64, init) + @as(i64, step) * @as(i64, iter);
    return std.math.cast(i32, value);
}

fn tripCountForLoop(
    func: *const ir.IrFunction,
    loop: *const analysis.Loop,
    defs: *const VRegMap(DefSite),
    ind: Induction,
    cond: ir.VReg,
) ?u32 {
    const init = ind.init orelse return null;
    if (ind.step <= 0) return null;
    const cmp_inst = defInst(func, defs, cond) orelse return null;
    const cmp = switch (cmp_inst.op) {
        .lt_s => |c| c,
        // Unsigned bottom-tested loops require modular wraparound analysis;
        // signed distance is unsound for negative i32 bit patterns.
        else => return null,
    };
    // What counts is the value the compare observes, not how it is spelled: a
    // `local_get` placed after the update reads the updated value.
    const tests_updated = cmp.lhs == ind.update_val or blk: {
        if (loopLocalGetIdxOf(func, loop, defs, cmp.lhs) != ind.local_idx) return null;
        break :blk defs.get(cmp.lhs).?.inst > ind.update_index;
    };
    const limit = constI32Of(func, defs, cmp.rhs) orelse return null;
    // The recognized CFG is bottom-tested: the body executes before the
    // compare. A non-positive distance therefore still executes once, not
    // zero times, so leave that shape untouched.
    if (limit <= init) return null;
    const distance: u64 = @intCast(@as(i64, limit) - @as(i64, init));
    const step: u64 = @intCast(ind.step);
    // Updates needed to reach the limit. The final compare observes that value,
    // right after the last update or one iteration later.
    const crossing: u32 = @intCast((distance + step - 1) / step);
    // A wrapping signed update can make the loop continue after the
    // mathematical crossing. Only accept the non-wrapping progression.
    _ = inductionValueAt(init, ind.step, crossing) orelse return null;
    return if (tests_updated) crossing else crossing +| 1;
}

const VRegRemap = struct { from: ir.VReg, to: ir.VReg };

fn remapCloneVRegs(inst: *ir.Inst, map: []const VRegRemap) void {
    for (map) |m| replaceInInst(inst, m.from, m.to);
}

fn remapLoopLiveOuts(
    func: *ir.IrFunction,
    loop: *const analysis.Loop,
    map: []const VRegRemap,
) void {
    for (func.blocks.items, 0..) |*block, bid| {
        if (loop.containsBlock(@intCast(bid))) continue;
        for (block.instructions.items) |*inst| remapCloneVRegs(inst, map);
    }
}

/// Fully unroll very small counted loops.
///
/// The transform is deliberately conservative: it handles dedicated-preheader
/// single-block natural loops with a single primary `i = i + const_step`, a
/// signed header `i < const_limit` condition, trip count ≤ 8, and ≤ 16 IR
/// instructions in the loop. It clones the loop instructions into the
/// preheader, substitutes each `local_get i` with the iteration constant when
/// possible, repairs values used after the loop to reference the final clone,
/// then redirects the preheader to the loop exit; the old loop block becomes
/// unreachable.
pub fn unrollSmallFixedLoops(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    if (func.blocks.items.len == 0) return false;

    const cfg_cache = analysis.currentCfgAnalysisCache();
    var owned_dom: ?analysis.DomTree = null;
    defer if (owned_dom) |*dom| dom.deinit();
    const dom: *const analysis.DomTree = if (cfg_cache) |cache|
        try cache.getDominators(func)
    else blk: {
        owned_dom = try analysis.computeDominators(func, allocator);
        break :blk &owned_dom.?;
    };

    var lf = try analysis.computeLoopsCached(func, dom, allocator, cfg_cache);
    defer lf.deinit();
    if (lf.loops.len == 0) return false;

    var owned_predecessors: ?analysis.BlockLists = null;
    defer if (owned_predecessors) |*preds| preds.deinit();
    const predecessors: *const analysis.BlockLists = if (cfg_cache) |cache|
        try cache.getPredecessors(func)
    else blk: {
        owned_predecessors = try analysis.buildPredecessors(func, allocator);
        break :blk &owned_predecessors.?;
    };

    for (lf.loops) |*loop| {
        // Flattening multiple CFG blocks into the preheader would erase their
        // internal control flow. Keep the supported class explicit.
        if (loop.blocks.len != 1) continue;
        if (loopBodySize(func, loop) > 16) continue;
        const ph = dedicatedPreheader(func, loop, predecessors, dom) orelse continue;
        var defs = try buildDefSites(func, allocator);
        defer defs.deinit();
        const ind = findPrimaryInduction(func, loop, ph, &defs) orelse continue;
        const exit_info = findLoopExit(func, loop) orelse continue;
        const trips = tripCountForLoop(func, loop, &defs, ind, exit_info.cond) orelse continue;
        if (trips > 8) continue;

        var iteration_values: [8]i32 = undefined;
        var values_representable = true;
        var value_iter: u32 = 0;
        while (value_iter < trips) : (value_iter += 1) {
            iteration_values[@intCast(value_iter)] = inductionValueAt(
                ind.init orelse 0,
                ind.step,
                value_iter,
            ) orelse {
                values_representable = false;
                break;
            };
        }
        if (!values_representable) continue;

        var templates: std.ArrayList(ir.Inst) = .empty;
        defer templates.deinit(allocator);
        var unsupported = false;
        for (loop.blocks) |bid| {
            const block = func.blocks.items[bid];
            for (block.instructions.items, 0..) |inst, ii| {
                if (ii == findTerminatorIndex(&block)) continue;
                switch (inst.op) {
                    .br,
                    .br_if,
                    .br_table,
                    .ret,
                    .ret_multi,
                    .@"unreachable",
                    .call,
                    .call_indirect,
                    .call_ref,
                    // Depend on the predecessor block or own heap slices.
                    .phi,
                    .parallel_copy,
                    .try_table_begin,
                    .try_table_end,
                    .throw,
                    .throw_ref,
                    => {
                        unsupported = true;
                        break;
                    },
                    else => try templates.append(allocator, inst),
                }
            }
            if (unsupported) break;
        }
        if (unsupported) continue;
        if (templates.items.len == 0 and trips != 0) continue;

        var ph_block = &func.blocks.items[ph];
        const original_term = ph_block.instructions.items.len - 1;
        var insert_at = original_term;
        var final_map: std.ArrayList(VRegRemap) = .empty;
        defer final_map.deinit(allocator);
        var iter: u32 = 0;
        while (iter < trips) : (iter += 1) {
            const iter_value = iteration_values[@intCast(iter)];
            final_map.clearRetainingCapacity();

            // Templates keep the loop block's instruction indices.
            for (templates.items, 0..) |tmpl, ii| {
                var cloned = tmpl;
                if (cloned.dest) |old_dest| {
                    const new_dest = func.newVReg();
                    cloned.dest = new_dest;
                    try final_map.append(allocator, .{ .from = old_dest, .to = new_dest });
                }
                remapCloneVRegs(&cloned, final_map.items);
                if (cloned.op == .local_get and cloned.op.local_get == ind.local_idx) {
                    cloned.op = .{ .iconst_32 = if (ii > ind.update_index) iter_value +% ind.step else iter_value };
                }
                try ph_block.instructions.insert(func.allocator, insert_at, cloned);
                insert_at += 1;
            }
        }

        remapLoopLiveOuts(func, loop, final_map.items);
        ph_block.instructions.items[insert_at].op = .{ .br = exit_info.exit };
        var dead_loop_block = &func.blocks.items[loop.blocks[0]];
        dead_loop_block.instructions.clearRetainingCapacity();
        try dead_loop_block.append(.{ .op = .@"unreachable" });
        if (cfg_cache) |cache| cache.invalidate();
        return true;
    }
    return false;
}

/// Redundant bounds-check elimination, dominator-scoped.
///
/// For each access `trap_order.memAccess` understands, codegen emits an inline
/// wasm-memory bounds check that verifies `zext(base) + end <= memory_size`.
/// An access dominated by a check on the same `base` vreg with at least the
/// same end cannot fail, so it is marked `bounds_known = true` and both
/// backends skip its check.
///
/// When a later access needs a larger end than was proven, the previous check
/// on that base is widened to cover it via `checked_end`, but only across
/// transparent instructions (see `trap_order.zig`): a store, a global or table
/// write, or a different trap in between would otherwise be pre-empted.
///
/// Soundness / scope:
/// - Walks the dominator tree in DFS order. Facts established in a dominator
///   block are visible to all its dom-tree descendants, which catches the
///   typical loop where the header or preheader dominates every access.
/// - Wasm memory never shrinks, so a check that passed stays valid across
///   calls, `memory.grow` and every other instruction.
/// - IR is SSA, so a base vreg's value never changes once defined.
/// - `bounds_known` is recomputed for every access rather than only ever set.
///   Earlier passes delete and move accesses, and an access whose check was
///   justified by one of those must get its own check back.
pub fn elideRedundantBoundsChecks(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    if (func.blocks.items.len == 0) return false;

    var owned_dom: ?analysis.DomTree = null;
    defer if (owned_dom) |*dom| dom.deinit();
    const dom: *const analysis.DomTree = if (analysis.currentCfgAnalysisCache()) |cache|
        try cache.getDominators(func)
    else blk: {
        owned_dom = try analysis.computeDominators(func, allocator);
        break :blk &owned_dom.?;
    };

    const nblocks = func.blocks.items.len;
    var children = try allocator.alloc(std.ArrayList(ir.BlockId), nblocks);
    defer {
        for (children) |*list| list.deinit(allocator);
        allocator.free(children);
    }
    for (children) |*list| list.* = .empty;
    for (0..nblocks) |i| {
        const bid: ir.BlockId = @intCast(i);
        const idom = dom.idom[bid] orelse continue;
        if (idom == bid) continue;
        try children[idom].append(allocator, bid);
    }

    // Largest end proven for each base on the current dominator path, and the
    // values to restore when the walk leaves a block (0 = nothing proven).
    var proven = PerMemory(u64).init(allocator, func.next_vreg);
    defer proven.deinit();
    var undo: std.ArrayList(BoundsEntry) = .empty;
    defer undo.deinit(allocator);

    const Frame = struct { bid: ir.BlockId, phase: u1, undo_len: usize };
    var stack: std.ArrayList(Frame) = .empty;
    defer stack.deinit(allocator);

    if (dom.idom[0] == null) return false;
    try stack.append(allocator, .{ .bid = 0, .phase = 0, .undo_len = 0 });

    // The latest check emitted in this block for each base. It may be widened
    // while `epoch`, the count of opaque instructions so far, is unchanged.
    const Check = struct { checked_end: *u64, epoch: usize };
    var checks = PerMemory(Check).init(allocator, func.next_vreg);
    defer checks.deinit();

    var changed = false;
    while (stack.items.len > 0) {
        const top = &stack.items[stack.items.len - 1];
        if (top.phase == 1) {
            while (undo.items.len > top.undo_len) {
                const entry = undo.pop().?;
                try proven.put(.{ .memory_idx = entry.memory_idx, .base = entry.base }, entry.max_end);
            }
            _ = stack.pop();
            continue;
        }
        const bid = top.bid;
        top.phase = 1;
        top.undo_len = undo.items.len;

        checks.clearRetainingCapacity();
        var epoch: usize = 0;
        for (func.blocks.items[bid].instructions.items) |*inst| {
            if (trap_order.memAccess(inst)) |access| {
                const end = access.end();
                const key: MemoryBase = .{ .memory_idx = access.memory_idx, .base = access.base };
                const proven_end = proven.get(key) orelse 0;
                var known = end <= proven_end;
                if (!known) {
                    try undo.append(allocator, .{ .base = access.base, .max_end = proven_end, .memory_idx = access.memory_idx });
                    try proven.put(key, end);
                    const check = try checks.getOrPut(key);
                    if (check.found_existing and check.value_ptr.epoch == epoch) {
                        check.value_ptr.checked_end.* = end;
                        changed = true;
                        known = true;
                    } else {
                        check.value_ptr.* = .{ .checked_end = access.checked_end, .epoch = epoch };
                    }
                }
                if (access.bounds_known.* != known) {
                    access.bounds_known.* = known;
                    changed = true;
                }
            }
            // A store is opaque, so its own check is never widened: the bytes
            // it writes must land even when a later access traps.
            if (!trap_order.isTransparent(inst.*)) epoch += 1;
        }

        for (children[bid].items) |c| {
            try stack.append(allocator, .{ .bid = c, .phase = 0, .undo_len = 0 });
        }
    }

    return changed;
}

/// Dominator-table entry: records that `base` has been checked up to `max_end`.
const BoundsEntry = struct { base: ir.VReg, max_end: u64, memory_idx: u32 = 0 };

/// Look up the maximum checked end for `base` in the visible portion
/// of the dominator table (entries at indices >= valid_start).
fn domMaxEnd(table: []const BoundsEntry, valid_start: usize, base: ir.VReg) u64 {
    var best: u64 = 0;
    for (table[valid_start..]) |e| {
        if (e.base == base and e.max_end > best) best = e.max_end;
    }
    return best;
}

// ── Address-mode folding (load/store offset) ────────────────────────────────

/// Fold `add base, iconst_32 C` feeding into a `load`/`store` by absorbing
/// `C` into the memory immediate offset:
///
///     v_addr = add base, C
///     load  v_addr, offset=N  =>  load  base, offset=N+C
///
/// This is only sound when a dominating bounds check has already proven
/// `base + (N+C) + size <= memory_size`. Without that proof, folding can
/// change wrapping semantics: Wasm `i32.add` wraps, but the load/store
/// effective address uses the zero-extended base plus a non-wrapping offset.
pub fn foldLoadStoreOffset(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    if (func.blocks.items.len == 0) return false;

    var owned_dom: ?analysis.DomTree = null;
    defer if (owned_dom) |*dom| dom.deinit();
    const dom: *const analysis.DomTree = if (analysis.currentCfgAnalysisCache()) |cache|
        try cache.getDominators(func)
    else blk: {
        owned_dom = try analysis.computeDominators(func, allocator);
        break :blk &owned_dom.?;
    };
    if (dom.idom[0] == null) return false;

    const nblocks = func.blocks.items.len;
    var children = try allocator.alloc(std.ArrayList(ir.BlockId), nblocks);
    defer {
        for (children) |*list| list.deinit(allocator);
        allocator.free(children);
    }
    for (children) |*list| list.* = .empty;
    for (0..nblocks) |i| {
        const bid: ir.BlockId = @intCast(i);
        const idom = dom.idom[bid] orelse continue;
        if (idom == bid) continue;
        try children[idom].append(allocator, bid);
    }

    const AddInfo = struct { base: ir.VReg, offset: u32 };

    var table: std.ArrayList(BoundsEntry) = .empty;
    defer table.deinit(allocator);
    var valid_start: usize = 0;

    const Frame = struct { bid: ir.BlockId, phase: u1, snap_len: usize, snap_valid_start: usize };
    var stack: std.ArrayList(Frame) = .empty;
    defer stack.deinit(allocator);
    try stack.append(allocator, .{ .bid = 0, .phase = 0, .snap_len = 0, .snap_valid_start = 0 });

    var iconst32 = VRegMap(i32).initHint(allocator, func.next_vreg);
    defer iconst32.deinit();
    var add_info = VRegMap(AddInfo).initHint(allocator, func.next_vreg);
    defer add_info.deinit();
    var block_checked = std.AutoHashMap(ir.VReg, u64).init(allocator);
    defer block_checked.deinit();

    var changed = false;
    while (stack.items.len > 0) {
        const top = &stack.items[stack.items.len - 1];
        if (top.phase == 1) {
            table.shrinkRetainingCapacity(top.snap_len);
            valid_start = top.snap_valid_start;
            _ = stack.pop();
            continue;
        }

        const bid = top.bid;
        top.phase = 1;
        top.snap_len = table.items.len;
        top.snap_valid_start = valid_start;

        iconst32.clearRetainingCapacity();
        add_info.clearRetainingCapacity();
        block_checked.clearRetainingCapacity();

        const block = &func.blocks.items[bid];
        for (block.instructions.items) |*inst| {
            switch (inst.op) {
                .iconst_32 => |c| {
                    if (inst.dest) |d| try iconst32.put(d, c);
                },
                .add => |bin| {
                    if (inst.type != .i32) continue;
                    const dest = inst.dest orelse continue;
                    if (iconst32.get(bin.rhs)) |c| {
                        if (c >= 0) try add_info.put(dest, .{ .base = bin.lhs, .offset = @intCast(c) });
                    } else if (iconst32.get(bin.lhs)) |c| {
                        if (c >= 0) try add_info.put(dest, .{ .base = bin.rhs, .offset = @intCast(c) });
                    }
                },
                .load => |*ld| {
                    if (add_info.get(ld.base)) |info| {
                        const access_end = if (ld.checked_end > 0) ld.checked_end else @as(u64, ld.offset) + @as(u64, ld.size);
                        const new_end: ?u64 = std.math.add(u64, @as(u64, info.offset), access_end) catch null;
                        const new_offset: ?u64 = std.math.add(u64, @as(u64, info.offset), @as(u64, ld.offset)) catch null;
                        if (new_end) |end| {
                            if (new_offset) |off| {
                                const block_max = block_checked.get(info.base) orelse 0;
                                const dom_max = domMaxEnd(table.items, valid_start, info.base);
                                const proof = @max(block_max, dom_max);
                                if (end <= proof and off <= std.math.maxInt(i32)) {
                                    ld.base = info.base;
                                    ld.offset = @intCast(off);
                                    if (ld.checked_end > 0) ld.checked_end = end;
                                    changed = true;
                                }
                            }
                        }
                    }
                    if (!ld.bounds_known) {
                        const end = if (ld.checked_end > 0) ld.checked_end else @as(u64, ld.offset) + @as(u64, ld.size);
                        const gop = try block_checked.getOrPut(ld.base);
                        if (!gop.found_existing or end > gop.value_ptr.*) gop.value_ptr.* = end;
                    }
                },
                .v128_load_extend => |*ld| {
                    if (add_info.get(ld.base)) |info| {
                        const access_end = if (ld.checked_end > 0) ld.checked_end else @as(u64, ld.offset) + ld.accessSize();
                        const new_end: ?u64 = std.math.add(u64, @as(u64, info.offset), access_end) catch null;
                        const new_offset: ?u64 = std.math.add(u64, @as(u64, info.offset), @as(u64, ld.offset)) catch null;
                        if (new_end) |end| {
                            if (new_offset) |off| {
                                const block_max = block_checked.get(info.base) orelse 0;
                                const dom_max = domMaxEnd(table.items, valid_start, info.base);
                                const proof = @max(block_max, dom_max);
                                if (end <= proof and off <= std.math.maxInt(i32)) {
                                    ld.base = info.base;
                                    ld.offset = @intCast(off);
                                    if (ld.checked_end > 0) ld.checked_end = end;
                                    changed = true;
                                }
                            }
                        }
                    }
                    if (!ld.bounds_known) {
                        const end = if (ld.checked_end > 0) ld.checked_end else @as(u64, ld.offset) + ld.accessSize();
                        const gop = try block_checked.getOrPut(ld.base);
                        if (!gop.found_existing or end > gop.value_ptr.*) gop.value_ptr.* = end;
                    }
                },
                .store => |*st| {
                    if (add_info.get(st.base)) |info| {
                        const access_end = if (st.checked_end > 0) st.checked_end else @as(u64, st.offset) + @as(u64, st.size);
                        const new_end: ?u64 = std.math.add(u64, @as(u64, info.offset), access_end) catch null;
                        const new_offset: ?u64 = std.math.add(u64, @as(u64, info.offset), @as(u64, st.offset)) catch null;
                        if (new_end) |end| {
                            if (new_offset) |off| {
                                const block_max = block_checked.get(info.base) orelse 0;
                                const dom_max = domMaxEnd(table.items, valid_start, info.base);
                                const proof = @max(block_max, dom_max);
                                if (end <= proof and off <= std.math.maxInt(i32)) {
                                    st.base = info.base;
                                    st.offset = @intCast(off);
                                    if (st.checked_end > 0) st.checked_end = end;
                                    changed = true;
                                }
                            }
                        }
                    }
                    if (!st.bounds_known) {
                        const end = if (st.checked_end > 0) st.checked_end else @as(u64, st.offset) + @as(u64, st.size);
                        const gop = try block_checked.getOrPut(st.base);
                        if (!gop.found_existing or end > gop.value_ptr.*) gop.value_ptr.* = end;
                    }
                },
                .memory_grow,
                .call,
                .call_indirect,
                .call_ref,
                .memory_copy,
                .memory_fill,
                .memory_init,
                .table_grow,
                .table_fill,
                .table_init,
                .atomic_notify,
                .atomic_wait,
                => {
                    block_checked.clearRetainingCapacity();
                    valid_start = table.items.len;
                },
                else => {},
            }
        }

        var bit = block_checked.iterator();
        while (bit.next()) |kv| {
            try table.append(allocator, .{ .base = kv.key_ptr.*, .max_end = kv.value_ptr.* });
        }

        for (children[bid].items) |c| {
            try stack.append(allocator, .{ .bid = c, .phase = 0, .snap_len = 0, .snap_valid_start = 0 });
        }
    }

    return changed;
}

/// Forward `local_set K, val` → subsequent `local_get K` within the same
/// block: rewrite consumers of the `local_get`'s dest to use `val` directly,
/// turning the `local_get` into dead code that DCE then removes. This
/// eliminates a STR/LDR round-trip (and an LDR on the initial get) for every
/// such pair — common in induction-variable heavy loops like
/// `i = i + 1; local.set i`.
///
/// Safety: wasm locals are modifiable only by the current function's
/// local.set, so call instructions do not invalidate the map. Control-flow
/// at the block end ends the map's scope. IR is SSA so `val` remains valid
/// everywhere `local_get`'s dest was consumed.
pub fn forwardLocalGet(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    var changed = false;
    var last_set = VRegMap(ir.VReg).initHint(allocator, func.local_count);
    defer last_set.deinit();
    var rewrites = DeferredRewrites.init(func, allocator);
    defer rewrites.deinit();

    for (func.blocks.items) |*block| {
        last_set.clearRetainingCapacity();
        for (block.instructions.items) |inst| {
            switch (inst.op) {
                .local_set => |ls| try last_set.put(ls.idx, rewrites.resolve(ls.val)),
                .local_get => |idx| {
                    const dest = inst.dest orelse continue;
                    if (last_set.get(idx)) |val| {
                        try rewrites.record(func, dest, val);
                        changed = true;
                    } else {
                        // First read of this local in the block — remember
                        // the new dest so subsequent reads of the same local
                        // in this block can coalesce to this same vreg.
                        try last_set.put(idx, dest);
                    }
                },
                else => {},
            }
        }
    }
    rewrites.flush(func);
    return changed;
}

/// Remove `local.set K, v` for any local K that is never read by a
/// `local.get` anywhere in the function. This is intra-procedural and
/// trivially sound: wasm locals are frame-scoped; calls never observe
/// them. In practice this fires heavily after `forwardLocalGet` has
/// rewritten all reads away.
pub fn deadLocalSetElimination(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    var live_locals = VRegMap(void).initHint(allocator, func.local_count);
    defer live_locals.deinit();

    for (func.blocks.items) |*block| {
        for (block.instructions.items) |inst| {
            if (inst.op == .local_get) try live_locals.put(inst.op.local_get, {});
        }
    }

    var changed = false;
    for (func.blocks.items) |*block| {
        var i: usize = 0;
        while (i < block.instructions.items.len) {
            const inst = block.instructions.items[i];
            if (inst.op == .local_set and !live_locals.contains(inst.op.local_set.idx)) {
                _ = block.instructions.orderedRemove(i);
                changed = true;
            } else {
                i += 1;
            }
        }
    }
    return changed;
}

/// Constant-fold `br_if` whose condition is a known `iconst_32`. If the
/// condition is zero, rewrite to `br else_block`; otherwise rewrite to
/// `br then_block`. Uses a per-block iconst_32 map (conditions are
/// always i32 in wasm). Unreachable successors are cleaned up later by
/// DCE / block reordering. The fold opens up further straight-line
/// optimizations.
pub fn foldConstantBranches(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    var changed = false;
    var iconst32 = VRegMap(i32).initHint(allocator, func.next_vreg);
    defer iconst32.deinit();
    for (func.blocks.items) |*block| {
        iconst32.clearRetainingCapacity();

        for (block.instructions.items) |*inst| {
            switch (inst.op) {
                .iconst_32 => |c| {
                    if (inst.dest) |d| try iconst32.put(d, c);
                },
                .br_if => |bi| {
                    if (iconst32.get(bi.cond)) |c| {
                        const target = if (c != 0) bi.then_block else bi.else_block;
                        inst.* = .{ .op = .{ .br = target } };
                        changed = true;
                    }
                },
                else => {},
            }
        }
    }
    return changed;
}

// ── Branch threading ────────────────────────────────────────────────────────

/// Thread `br_if` edges through a one-instruction `br_if` block that tests
/// the same condition. If block A's true edge reaches block B, then at B the
/// same condition is known true, so A can jump directly to B's true target.
/// Similarly, A's false edge can jump directly to B's false target.
pub fn threadChainedConditionalBranches(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    _ = allocator;
    var changed = false;

    for (func.blocks.items) |*block| {
        if (block.instructions.items.len == 0) continue;
        const term = &block.instructions.items[block.instructions.items.len - 1];
        switch (term.op) {
            .br_if => |bi| {
                var threaded = bi;
                var term_changed = false;

                if (threadedBrIfTarget(func, bi.cond, bi.then_block, true)) |target| {
                    if (target != threaded.then_block) {
                        threaded.then_block = target;
                        term_changed = true;
                    }
                }
                if (threadedBrIfTarget(func, bi.cond, bi.else_block, false)) |target| {
                    if (target != threaded.else_block) {
                        threaded.else_block = target;
                        term_changed = true;
                    }
                }

                if (term_changed) {
                    term.op = .{ .br_if = threaded };
                    changed = true;
                }
            },
            else => {},
        }
    }

    return changed;
}

fn threadedBrIfTarget(
    func: *const ir.IrFunction,
    cond: ir.VReg,
    target: ir.BlockId,
    take_then: bool,
) ?ir.BlockId {
    const target_idx: usize = @intCast(target);
    if (target_idx >= func.blocks.items.len) return null;

    const target_block = &func.blocks.items[target_idx];
    if (target_block.instructions.items.len != 1) return null;

    return switch (target_block.instructions.items[0].op) {
        .br_if => |bi| if (bi.cond == cond)
            (if (take_then) bi.then_block else bi.else_block)
        else
            null,
        else => null,
    };
}

// ── Branch-on-Eqz folding ───────────────────────────────────────────────────

/// Collapse `br_if(cond=eqz(x), then=A, else=B)` into
/// `br_if(cond=x, then=B, else=A)`.
///
/// This removes a redundant `eqz` whose only use is the branch and flips
/// the target polarity. On aarch64 this turns `cmp ... ; cbz` into
/// `cbnz`, saving an instruction; on x86-64 the eqz lowers to a
/// `test/sete` + jump that becomes a single `test + jnz`.
///
/// Soundness:
///   - The rewrite is semantics-preserving: `eqz(x) != 0` iff `x == 0`,
///     so swapping the branch targets inverts the condition back.
///   - We only rewrite when the `eqz`'s single use is this br_if (so the
///     eqz becomes dead and DCE reaps it next iteration). If the eqz has
///     other uses we can still flip the branch, but we'd leave the eqz
///     live with no saving — skip to avoid churning `runPasses`.
pub fn foldBranchOnEqz(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    var changed = false;

    // Build a vreg -> defining-instruction index so we can identify
    // producers that may be in a different block from the terminator.
    var def_block = VRegMap(ir.BlockId).initHint(allocator, func.next_vreg);
    defer def_block.deinit();
    var def_idx = VRegMap(u32).initHint(allocator, func.next_vreg);
    defer def_idx.deinit();

    for (func.blocks.items, 0..) |block, bi| {
        for (block.instructions.items, 0..) |inst, ii| {
            if (inst.dest) |d| {
                try def_block.put(d, @intCast(bi));
                try def_idx.put(d, @intCast(ii));
            }
        }
    }

    // Tally uses once. Rewriting a br_if to use the inner value only ever
    // zeroes the (single-use) eqz result it replaces and is sound regardless
    // of use count, so the precomputed tally yields the same decisions as a
    // per-candidate `countUsesOfVReg` scan without the O(br_ifs * insts) cost.
    var use_counts = try buildVRegUseCounts(func, allocator);
    defer use_counts.deinit();

    for (func.blocks.items, 0..) |*block, block_idx| {
        if (block.instructions.items.len == 0) continue;
        const term = &block.instructions.items[block.instructions.items.len - 1];
        switch (term.op) {
            .br_if => |bi| {
                const producer_block = def_block.get(bi.cond) orelse continue;
                const producer_ii = def_idx.get(bi.cond) orelse continue;
                if ((use_counts.get(bi.cond) orelse 0) != 1) continue;
                const producer = &func.blocks.items[producer_block].instructions.items[producer_ii];
                switch (producer.op) {
                    .eqz => |inner| {
                        // Conditions are tested as i32, which would ignore the
                        // upper half of an i64 or reference operand.
                        if (producer.type != .i32) continue;
                        term.op = .{ .br_if = .{
                            .cond = inner,
                            .then_block = bi.else_block,
                            .else_block = bi.then_block,
                        } };
                        changed = true;
                    },
                    .xor => |b| {
                        if ((producer.type == .i32 or producer.type == .i64) and
                            producer_block == @as(ir.BlockId, @intCast(block_idx)))
                        {
                            producer.op = .{ .ne = b };
                            changed = true;
                        }
                    },
                    else => continue,
                }
            },
            else => {},
        }
    }
    return changed;
}

// ── Wrap-of-extend cancellation ────────────────────────────────────────────

/// Eliminate `wrap_i64(extend_i32_s(x))` and `wrap_i64(extend_i32_u(x))`
/// — both compose to the identity on the original i32 value.
///
/// The frontend (and inliner / function-merging passes) sometimes
/// produce these chains when an i32 is briefly widened to i64 to
/// participate in a helper or comparison and then narrowed back.
///
/// Soundness:
///   - `extend_i32_s(x)` places the low 32 bits of the result equal to
///     x's bit pattern (and sign-extends the upper 32 from x's sign
///     bit). `extend_i32_u(x)` places x in the low 32 and zeros the
///     upper. In both cases `wrap_i64` returns the low 32, recovering
///     x exactly.
///
/// We always rewrite when the pattern matches; the inner extend is
/// left in place (it may have other uses) and DCE drops it later if
/// it ends up unused.
pub fn foldWrapOfExtend(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    var changed = false;

    var def_block = VRegMap(ir.BlockId).initHint(allocator, func.next_vreg);
    defer def_block.deinit();
    var def_idx = VRegMap(u32).initHint(allocator, func.next_vreg);
    defer def_idx.deinit();

    for (func.blocks.items, 0..) |block, bi| {
        for (block.instructions.items, 0..) |inst, ii| {
            if (inst.dest) |d| {
                try def_block.put(d, @intCast(bi));
                try def_idx.put(d, @intCast(ii));
            }
        }
    }

    // In a chain, both operands may name values folded a moment ago, so read
    // them through the pending renames.
    var renames = DeferredRewrites.init(func, allocator);
    defer renames.deinit();
    for (func.blocks.items) |block| {
        for (block.instructions.items) |*inst| {
            const wrap_dest = inst.dest orelse continue;
            const wrap_src = switch (inst.op) {
                .wrap_i64 => |v| renames.resolve(v),
                else => continue,
            };
            const pb = def_block.get(wrap_src) orelse continue;
            const pi = def_idx.get(wrap_src) orelse continue;
            const producer = func.blocks.items[pb].instructions.items[pi];
            const inner_src = switch (producer.op) {
                .extend_i32_s, .extend_i32_u => |v| renames.resolve(v),
                else => continue,
            };
            try renames.record(func, wrap_dest, inner_src);
            inst.op = .{ .iconst_32 = 0 };
            changed = true;
        }
    }
    renames.flush(func);
    return changed;
}

// ── Float unary idempotents ────────────────────────────────────────────────

/// Simplify chained unary float operations:
///   f_neg(f_neg(x)) -> x        (involution)
///   f_abs(f_abs(x)) -> f_abs(x) (idempotent)
///   f_abs(f_neg(x)) -> f_abs(x) (|-x| = |x|)
///
/// Soundness on IEEE-754 floats:
///   - f_neg only flips the sign bit and otherwise preserves the bit
///     pattern (including NaN payloads), so f_neg(f_neg(x)) bit-for-bit
///     equals x. -0.0 round-trips back to -0.0.
///   - f_abs clears the sign bit; clearing twice is the same as
///     clearing once, so f_abs is idempotent.
///   - f_abs(f_neg(x)) clears the sign bit no matter what f_neg
///     produced, matching f_abs(x).
///
/// We always rewrite without checking the inner producer's use count:
/// even if the inner f_neg/f_abs has other uses it stays alive, and
/// our rewrite still removes one outer instruction. DCE will drop the
/// inner if it later becomes dead.
pub fn foldFloatUnaryIdempotents(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    var changed = false;

    var def_block = VRegMap(ir.BlockId).initHint(allocator, func.next_vreg);
    defer def_block.deinit();
    var def_idx = VRegMap(u32).initHint(allocator, func.next_vreg);
    defer def_idx.deinit();

    for (func.blocks.items, 0..) |block, bi| {
        for (block.instructions.items, 0..) |inst, ii| {
            if (inst.dest) |d| {
                try def_block.put(d, @intCast(bi));
                try def_idx.put(d, @intCast(ii));
            }
        }
    }

    // Rewrite in place: a producer's operand may be a value replaced earlier.
    for (func.blocks.items) |block| {
        for (block.instructions.items) |*inst| {
            const outer_dest = inst.dest orelse continue;
            const outer_src: ir.VReg = switch (inst.op) {
                .f_neg, .f_abs => |v| v,
                else => continue,
            };
            const pb = def_block.get(outer_src) orelse continue;
            const pi = def_idx.get(outer_src) orelse continue;
            const replacement: ir.VReg = switch (func.blocks.items[pb].instructions.items[pi].op) {
                .f_neg => |x| if (inst.op == .f_neg) x else {
                    // f_abs(f_neg(x)) -> f_abs(x)
                    inst.op = .{ .f_abs = x };
                    changed = true;
                    continue;
                },
                .f_abs => if (inst.op == .f_abs) outer_src else continue,
                else => continue,
            };
            replaceVReg(func, outer_dest, replacement);
            // Neutralise the outer; DCE drops it.
            inst.op = .{ .iconst_32 = 0 };
            changed = true;
        }
    }
    return changed;
}

// ── Sign-extending load fold ────────────────────────────────────────────────

/// Fold `extend{8,16,32}_s(load size=N, sign_extend=false)` into the
/// load itself by setting `sign_extend = true` and dropping the extend.
///
/// This collapses the wasm pattern `i32.load8_u; i32.extend8_s` (and
/// matching i64/16/32 variants) into a single sign-extending load,
/// which is the same machine instruction either way (`ldrsb` /
/// `movsx` etc.) — saving one IR instruction per occurrence.
///
/// Soundness:
///   - `load size=1 sign_extend=false type=i32` produces zero-extended
///     low byte of the loaded value; `extend8_s` re-interprets the low
///     byte as signed and sign-extends. The composition is exactly the
///     semantics of `load size=1 sign_extend=true type=i32`.
///   - We require the load result to have exactly one use (this
///     extend). Otherwise other consumers depend on the zero-extended
///     value and changing the load would corrupt them.
///   - load.type and extend.type must match (we never bridge i32↔i64
///     here; that requires an explicit `extend_i32_s/u`).
///   - extend32_s is only meaningful on i64, matching the wasm
///     `i64.load32_s` pattern.
pub fn foldSignExtendingLoad(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    var changed = false;

    var def_block = VRegMap(ir.BlockId).initHint(allocator, func.next_vreg);
    defer def_block.deinit();
    var def_idx = VRegMap(u32).initHint(allocator, func.next_vreg);
    defer def_idx.deinit();

    for (func.blocks.items, 0..) |block, bi| {
        for (block.instructions.items, 0..) |inst, ii| {
            if (inst.dest) |d| {
                try def_block.put(d, @intCast(bi));
                try def_idx.put(d, @intCast(ii));
            }
        }
    }

    const Rewrite = struct {
        ext_blk: ir.BlockId,
        ext_ii: u32,
        load_blk: ir.BlockId,
        load_ii: u32,
        ext_dest: ir.VReg,
        load_dest: ir.VReg,
    };
    var rewrites = std.ArrayList(Rewrite).empty;
    defer rewrites.deinit(allocator);

    // Tally uses once. Folding requires the load result to have exactly one
    // use (rewriting the load to sign-extend would change the value seen by
    // any other consumer), and candidates are collected from the unmutated
    // function, so the precomputed tally matches a per-candidate
    // `countUsesOfVReg` scan at far lower cost on large functions.
    var use_counts = try buildVRegUseCounts(func, allocator);
    defer use_counts.deinit();

    for (func.blocks.items, 0..) |block, bi| {
        for (block.instructions.items, 0..) |inst, ii| {
            const ext_dest = inst.dest orelse continue;
            const ext_type = inst.type;
            const want_size: u8 = switch (inst.op) {
                .extend8_s => 1,
                .extend16_s => 2,
                .extend32_s => blk: {
                    if (ext_type != .i64) continue;
                    break :blk 4;
                },
                else => continue,
            };
            const src = switch (inst.op) {
                .extend8_s, .extend16_s, .extend32_s => |v| v,
                else => unreachable,
            };
            const pb = def_block.get(src) orelse continue;
            const pi = def_idx.get(src) orelse continue;
            const producer = func.blocks.items[pb].instructions.items[pi];
            const ld = switch (producer.op) {
                .load => |l| l,
                else => continue,
            };
            if (ld.size != want_size) continue;
            if (ld.sign_extend) continue;
            if (producer.type != ext_type) continue;
            if ((use_counts.get(src) orelse 0) != 1) continue;
            const load_dest = producer.dest orelse continue;
            try rewrites.append(allocator, .{
                .ext_blk = @intCast(bi),
                .ext_ii = @intCast(ii),
                .load_blk = pb,
                .load_ii = pi,
                .ext_dest = ext_dest,
                .load_dest = load_dest,
            });
        }
    }

    var renames = DeferredRewrites.init(func, allocator);
    defer renames.deinit();
    for (rewrites.items) |r| {
        // Flip the load to sign-extending.
        const load_inst = &func.blocks.items[r.load_blk].instructions.items[r.load_ii];
        switch (load_inst.op) {
            .load => |*ld| ld.sign_extend = true,
            else => continue,
        }
        // Redirect consumers of the extend's dest to the load's dest.
        try renames.record(func, r.ext_dest, r.load_dest);
        // Neutralise the extend instruction so DCE removes it.
        const ext_inst = &func.blocks.items[r.ext_blk].instructions.items[r.ext_ii];
        ext_inst.op = .{ .iconst_32 = 0 };
        changed = true;
    }
    renames.flush(func);
    return changed;
}

// ── Select-on-Eqz folding ──────────────────────────────────────────────────

/// Collapse `select(cond=eqz(x), if_true=a, if_false=b)` into
/// `select(cond=x, if_true=b, if_false=a)`.
///
/// Mirror of `foldBranchOnEqz` for the non-terminator case. Removes a
/// redundant `eqz` whose only use is the select and swaps the chosen
/// arms. On aarch64 this maps `cmp; cset` style sequences to a single
/// `csel` with the inverse condition.
///
/// Soundness: `eqz(x) != 0 ⇔ x == 0`, so swapping if_true/if_false
/// inverts the condition back. Skipped unless the eqz has exactly this
/// one use (otherwise rewriting would leave the eqz live and waste a
/// `runPasses` iteration on a no-op fixpoint check).
pub fn foldSelectOnEqz(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    var changed = false;

    var def_block = VRegMap(ir.BlockId).initHint(allocator, func.next_vreg);
    defer def_block.deinit();
    var def_idx = VRegMap(u32).initHint(allocator, func.next_vreg);
    defer def_idx.deinit();

    for (func.blocks.items, 0..) |block, bi| {
        for (block.instructions.items, 0..) |inst, ii| {
            if (inst.dest) |d| {
                try def_block.put(d, @intCast(bi));
                try def_idx.put(d, @intCast(ii));
            }
        }
    }

    // Tally uses once. Rewriting a select to use the inner value only zeroes
    // the (single-use) eqz result and is sound regardless of use count, so the
    // precomputed tally matches a per-candidate `countUsesOfVReg` scan without
    // the O(selects * insts) blowup.
    var use_counts = try buildVRegUseCounts(func, allocator);
    defer use_counts.deinit();

    for (func.blocks.items) |*block| {
        for (block.instructions.items) |*inst| {
            const sel = switch (inst.op) {
                .select => |s| s,
                else => continue,
            };
            const pb = def_block.get(sel.cond) orelse continue;
            const pi = def_idx.get(sel.cond) orelse continue;
            const producer = func.blocks.items[pb].instructions.items[pi];
            const inner = switch (producer.op) {
                .eqz => |v| v,
                else => continue,
            };
            // As in `foldBranchOnEqz`, the condition is tested as i32.
            if (producer.type != .i32) continue;
            if ((use_counts.get(sel.cond) orelse 0) != 1) continue;
            inst.op = .{ .select = .{
                .cond = inner,
                .if_true = sel.if_false,
                .if_false = sel.if_true,
            } };
            changed = true;
        }
    }
    return changed;
}

// ── Inverse-compare / eqz fusion ───────────────────────────────────────────

/// Rewrite `eqz(cmp(a, b))` as the inverse comparison on `(a, b)`, where
/// `cmp` is any integer relational op. The original `eqz` instruction is
/// rewritten in place to hold the inverse comparison, preserving its dest
/// VReg. The original comparison may become dead and will be reaped by
/// `deadCodeElimination`.
///
/// Mappings:
///   eqz(eq)   → ne     eqz(ne)   → eq
///   eqz(lt_s) → ge_s   eqz(ge_s) → lt_s
///   eqz(le_s) → gt_s   eqz(gt_s) → le_s
///   eqz(lt_u) → ge_u   eqz(ge_u) → lt_u
///   eqz(le_u) → gt_u   eqz(gt_u) → le_u
///
/// Soundness:
///   - Integer relops produce exactly 0 or 1 (wasm semantics), so their
///     logical negation IS the inverse comparison. eqz(1) = 0 = !(1);
///     eqz(0) = 1 = !(0).
///   - Skipped for float compares: eqz is integer-only and the IR
///     doesn't emit `eqz(f_eq)` etc.
///
/// Why bother with this in addition to `foldBranchOnEqz`:
///   - Covers cases where the eqz result is used by `select`, stored to
///     a local, or used as an operand to another op — not just by a
///     terminator br_if.
///   - Removes a compare + eqz sequence; backend emits a single compare
///     with the inverse condition code.
pub fn foldInverseCompareEqz(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    var changed = false;

    var def_block = VRegMap(ir.BlockId).initHint(allocator, func.next_vreg);
    defer def_block.deinit();
    var def_idx = VRegMap(u32).initHint(allocator, func.next_vreg);
    defer def_idx.deinit();

    for (func.blocks.items, 0..) |block, bi| {
        for (block.instructions.items, 0..) |inst, ii| {
            if (inst.dest) |d| {
                try def_block.put(d, @intCast(bi));
                try def_idx.put(d, @intCast(ii));
            }
        }
    }

    // Rewrites must be applied after the scan so that iteration doesn't
    // see a half-mutated instruction stream.
    const Rewrite = struct {
        blk: ir.BlockId,
        ii: u32,
        new_op: ir.Inst.Op,
        new_type: ir.IrType,
    };
    var rewrites = std.ArrayList(Rewrite).empty;
    defer rewrites.deinit(allocator);

    for (func.blocks.items, 0..) |block, bi| {
        for (block.instructions.items, 0..) |inst, ii| {
            const src = switch (inst.op) {
                .eqz => |v| v,
                else => continue,
            };
            const pb = def_block.get(src) orelse continue;
            const pi = def_idx.get(src) orelse continue;
            const producer = func.blocks.items[pb].instructions.items[pi];
            const new_op: ?ir.Inst.Op = switch (producer.op) {
                .eq => |b| .{ .ne = b },
                .ne => |b| .{ .eq = b },
                .xor => |b| if (producer.type == .i32 or producer.type == .i64) .{ .eq = b } else null,
                .lt_s => |b| .{ .ge_s = b },
                .ge_s => |b| .{ .lt_s = b },
                .le_s => |b| .{ .gt_s = b },
                .gt_s => |b| .{ .le_s = b },
                .lt_u => |b| .{ .ge_u = b },
                .ge_u => |b| .{ .lt_u = b },
                .le_u => |b| .{ .gt_u = b },
                .gt_u => |b| .{ .le_u = b },
                else => null,
            };
            if (new_op) |op| {
                // The eqz being rewritten has `.type == .i32` (its operand is
                // the i32 0/1 result of the comparison). The synthesized
                // inverse comparison instead operates on the *producer's*
                // operands, so it must carry the producer's operand-width
                // `.type` (e.g. `.i64` for an `i64` relop). Keeping the eqz's
                // `.type` made codegen emit a 32-bit compare on 64-bit
                // operands — a miscompile on every `eqz(<i64 relop>)` (#743).
                try rewrites.append(allocator, .{
                    .blk = @intCast(bi),
                    .ii = @intCast(ii),
                    .new_op = op,
                    .new_type = producer.type,
                });
            }
        }
    }

    for (rewrites.items) |r| {
        const target = &func.blocks.items[r.blk].instructions.items[r.ii];
        target.op = r.new_op;
        target.type = r.new_type;
        changed = true;
    }
    return changed;
}

// ── Function Inlining ───────────────────────────────────────────────────────

/// Shift every VReg referenced by `inst` (reads and def) by `+offset`.
/// Mirrors `replaceInInst` but applies a constant shift instead of a
/// single rename.
fn shiftVRegsInInst(inst: *ir.Inst, offset: ir.VReg) void {
    if (inst.dest) |d| inst.dest = d + offset;
    switch (inst.op) {
        .iconst_32,
        .iconst_64,
        .fconst_32,
        .fconst_64,
        .v128_const,
        .local_get,
        .global_get,
        .br,
        .@"unreachable",
        .memory_size,
        .table_size,
        .ref_func,
        .data_drop,
        .elem_drop,
        .atomic_fence,
        .call_result,
        => {},

        .add,
        .sub,
        .mul,
        .mulhi_s,
        .mulhi_u,
        .div_s,
        .div_u,
        .rem_s,
        .rem_u,
        .@"and",
        .@"or",
        .xor,
        .shl,
        .shr_s,
        .shr_u,
        .rotl,
        .rotr,
        .eq,
        .ne,
        .lt_s,
        .lt_u,
        .gt_s,
        .gt_u,
        .le_s,
        .le_u,
        .ge_s,
        .ge_u,
        .f_min,
        .f_max,
        .f_copysign,
        .f_eq,
        .f_ne,
        .f_lt,
        .f_gt,
        .f_le,
        .f_ge,
        => |*bin| {
            bin.lhs += offset;
            bin.rhs += offset;
        },
        .add128_hi, .sub128_hi => |*w| {
            w.lhs_lo += offset;
            w.lhs_hi += offset;
            w.rhs_lo += offset;
            w.rhs_hi += offset;
        },

        inline .v128_bitwise, .i32x4_binop, .i32x4_dot_i16x8_s, .simd_relaxed_binary => |*bin| {
            bin.lhs += offset;
            bin.rhs += offset;
        },
        .v128_bitselect => |*sel| {
            sel.a += offset;
            sel.b += offset;
            sel.mask += offset;
        },
        .simd_relaxed_ternary => |*t| {
            t.a += offset;
            t.b += offset;
            t.c += offset;
        },
        inline .i32x4_unop, .i32x4_extadd_pairwise_i16x8, .simd_relaxed_unary => |*op| op.vector += offset,
        .i32x4_extend_i16x8 => |*op| op.vector += offset,
        .f32x4_unop => |*un| un.vector += offset,
        .f32x4_convert_i32x4 => |*op| op.vector += offset,
        .i32x4_trunc_sat => |*op| op.vector += offset,
        .f32x4_demote_f64x2_zero => |*op| op.vector += offset,
        .i32x4_extmul_i16x8 => |*op| {
            op.lhs += offset;
            op.rhs += offset;
        },
        .i8x16_binop => |*bin| {
            bin.lhs += offset;
            bin.rhs += offset;
        },
        .i8x16_shuffle => |*op| {
            op.lhs += offset;
            op.rhs += offset;
        },
        .i8x16_swizzle => |*op| {
            op.vector += offset;
            op.indices += offset;
        },
        .i8x16_narrow_i16x8 => |*op| {
            op.lhs += offset;
            op.rhs += offset;
        },
        .i8x16_unop => |*un| un.vector += offset,
        .i8x16_shift => |*shift| {
            shift.vector += offset;
            shift.count += offset;
        },
        .i16x8_binop => |*bin| {
            bin.lhs += offset;
            bin.rhs += offset;
        },
        .i16x8_unop => |*un| un.vector += offset,
        .i16x8_extadd_pairwise_i8x16 => |*op| op.vector += offset,
        .i16x8_extend_i8x16 => |*op| op.vector += offset,
        .i16x8_extmul_i8x16 => |*op| {
            op.lhs += offset;
            op.rhs += offset;
        },
        .i16x8_narrow_i32x4 => |*op| {
            op.lhs += offset;
            op.rhs += offset;
        },
        .i64x2_binop => |*bin| {
            bin.lhs += offset;
            bin.rhs += offset;
        },
        .f32x4_binop => |*bin| {
            bin.lhs += offset;
            bin.rhs += offset;
        },
        .f64x2_binop => |*bin| {
            bin.lhs += offset;
            bin.rhs += offset;
        },
        .f64x2_unop => |*un| un.vector += offset,
        .f64x2_convert_low_i32x4 => |*op| op.vector += offset,
        .f64x2_promote_low_f32x4 => |*op| op.vector += offset,
        .i64x2_unop => |*un| un.vector += offset,
        .i64x2_extend_i32x4 => |*op| op.vector += offset,
        .i64x2_extmul_i32x4 => |*op| {
            op.lhs += offset;
            op.rhs += offset;
        },
        .i64x2_shift => |*shift| {
            shift.vector += offset;
            shift.count += offset;
        },
        .i32x4_shift => |*shift| {
            shift.vector += offset;
            shift.count += offset;
        },
        .i16x8_shift => |*shift| {
            shift.vector += offset;
            shift.count += offset;
        },

        .clz,
        .ctz,
        .popcnt,
        .eqz,
        .wrap_i64,
        .extend_i32_s,
        .extend_i32_u,
        .extend8_s,
        .extend16_s,
        .extend32_s,
        .f_neg,
        .f_abs,
        .f_sqrt,
        .f_ceil,
        .f_floor,
        .f_trunc,
        .f_nearest,
        .trunc_f32_s,
        .trunc_f32_u,
        .trunc_f64_s,
        .trunc_f64_u,
        .convert_s,
        .convert_u,
        .convert_i32_s,
        .convert_i64_s,
        .convert_i32_u,
        .convert_i64_u,
        .demote_f64,
        .promote_f32,
        .reinterpret,
        .trunc_sat_f32_s,
        .trunc_sat_f32_u,
        .trunc_sat_f64_s,
        .trunc_sat_f64_u,
        .v128_not,
        .v128_any_true,
        .i32x4_splat,
        .f32x4_splat,
        .i8x16_splat,
        .i16x8_splat,
        .i64x2_splat,
        .f64x2_splat,
        => |*vreg| vreg.* += offset,
        .simd_all_true => |*op| op.vector += offset,
        .simd_bitmask => |*op| op.vector += offset,
        .i32x4_extract_lane => |*lane| lane.vector += offset,
        .f32x4_extract_lane => |*lane| lane.vector += offset,
        .i8x16_extract_lane => |*lane| lane.vector += offset,
        .i16x8_extract_lane => |*lane| lane.vector += offset,
        .i64x2_extract_lane => |*lane| lane.vector += offset,
        .f64x2_extract_lane => |*lane| lane.vector += offset,
        .i32x4_replace_lane => |*lane| {
            lane.vector += offset;
            lane.val += offset;
        },
        .f32x4_replace_lane => |*lane| {
            lane.vector += offset;
            lane.val += offset;
        },
        .i8x16_replace_lane => |*lane| {
            lane.vector += offset;
            lane.val += offset;
        },
        .i16x8_replace_lane => |*lane| {
            lane.vector += offset;
            lane.val += offset;
        },
        .i64x2_replace_lane => |*lane| {
            lane.vector += offset;
            lane.val += offset;
        },
        .f64x2_replace_lane => |*lane| {
            lane.vector += offset;
            lane.val += offset;
        },

        .local_set => |*ls| ls.val += offset,
        .global_set => |*gs| gs.val += offset,
        .load => |*ld| ld.base += offset,
        .lea => |*l| {
            l.base += offset;
            l.index += offset;
        },
        .v128_load => |*ld| ld.base += offset,
        .v128_load_splat => |*ld| ld.base += offset,
        .v128_load_zero => |*ld| ld.base += offset,
        .v128_load_extend => |*ld| ld.base += offset,
        .v128_load_lane => |*ld| {
            ld.base += offset;
            ld.vector += offset;
        },
        .store => |*st| {
            st.base += offset;
            st.val += offset;
        },
        .v128_store => |*st| {
            st.base += offset;
            st.val += offset;
        },
        .v128_store_lane => |*st| {
            st.base += offset;
            st.vector += offset;
        },
        .br_if => |*bi| bi.cond += offset,
        .br_table => |*bt| bt.index += offset,
        .ret => |*maybe_vreg| if (maybe_vreg.*) |v| {
            maybe_vreg.* = v + offset;
        },
        .ret_multi => |vregs| {
            for (@constCast(vregs)) |*v| v.* += offset;
        },
        .call => |cl| {
            for (@constCast(cl.args)) |*arg| arg.* += offset;
        },
        .call_indirect => |*ci| {
            ci.elem_idx += offset;
            for (@constCast(ci.args)) |*arg| arg.* += offset;
        },
        .call_ref => |*cr| {
            cr.func_ref += offset;
            for (@constCast(cr.args)) |*arg| arg.* += offset;
        },
        .select => |*sel| {
            sel.cond += offset;
            sel.if_true += offset;
            sel.if_false += offset;
        },
        .atomic_load => |*al| al.base += offset,
        .atomic_store => |*ast| {
            ast.base += offset;
            ast.val += offset;
        },
        .atomic_rmw => |*ar| {
            ar.base += offset;
            ar.val += offset;
        },
        .atomic_cmpxchg => |*ac| {
            ac.base += offset;
            ac.expected += offset;
            ac.replacement += offset;
        },
        .atomic_notify => |*an| {
            an.base += offset;
            an.count += offset;
        },
        .atomic_wait => |*aw| {
            aw.base += offset;
            aw.expected += offset;
            aw.timeout += offset;
        },
        .memory_copy => |*mc| {
            mc.dst += offset;
            mc.src += offset;
            mc.len += offset;
        },
        .memory_fill => |*mf| {
            mf.dst += offset;
            mf.val += offset;
            mf.len += offset;
        },
        .memory_grow => |*memory| memory.pages += offset,
        .table_get => |*tg| tg.idx += offset,
        .table_set => |*ts| {
            ts.idx += offset;
            ts.val += offset;
        },
        .table_grow => |*tg| {
            tg.init += offset;
            tg.delta += offset;
        },
        .table_fill => |*tf| {
            tf.offset += offset;
            tf.val += offset;
            tf.len += offset;
        },
        .memory_init => |*mi| {
            mi.dst += offset;
            mi.src += offset;
            mi.len += offset;
        },
        .table_init => |*ti| {
            ti.dst += offset;
            ti.src += offset;
            ti.len += offset;
        },
        .phi => |edges| {
            for (@constCast(edges)) |*edge| edge.val += offset;
        },
        .parallel_copy => |pairs| {
            for (@constCast(pairs)) |*p| {
                p.src += offset;
                p.dst += offset;
            }
        },

        // #672 EH ops.
        .try_table_begin, .try_table_end => {},
        .throw => |*th| {
            for (@constCast(th.args)) |*a| a.* += offset;
        },
        .throw_ref => |*v| {
            v.* += offset;
        },
    }
}

const inline_small_max_blocks: u32 = 16;
const inline_small_max_insts: u32 = 64;

fn localTypeOf(func: *const ir.IrFunction, idx: u32) ir.IrType {
    if (func.local_types) |lt| {
        if (idx < lt.len) return lt[idx];
    }
    return .i32;
}

fn hasLocalSet(func: *const ir.IrFunction) bool {
    for (func.blocks.items) |blk| {
        for (blk.instructions.items) |inst| {
            if (inst.op == .local_set) return true;
        }
    }
    return false;
}

fn extendCallerLocalsForInline(caller: *ir.IrFunction, callee: *const ir.IrFunction) !u32 {
    const base = caller.local_count;
    const new_count = base + callee.local_count;
    if (callee.local_count == 0) return base;

    if (caller.local_types != null or callee.local_types != null) {
        const new_types = try caller.allocator.alloc(ir.IrType, new_count);
        errdefer caller.allocator.free(new_types);

        for (0..base) |i| new_types[i] = localTypeOf(caller, @intCast(i));
        for (0..callee.local_count) |i| {
            new_types[base + i] = localTypeOf(callee, @intCast(i));
        }

        if (caller.local_types) |old_types| caller.allocator.free(old_types);
        caller.local_types = new_types;
    }

    caller.local_count = new_count;
    return base;
}

fn zeroOpForType(local_type: ir.IrType) ir.Inst.Op {
    return switch (local_type) {
        .i32 => .{ .iconst_32 = 0 },
        .i64 => .{ .iconst_64 = 0 },
        .f32 => .{ .fconst_32 = 0 },
        .f64 => .{ .fconst_64 = 0 },
        .v128 => .{ .v128_const = 0 },
        .void => .{ .iconst_32 = 0 },
    };
}

/// Is this callee eligible for the inliner?
///   - Non-empty, ≤ `max_blocks` blocks
///   - Total instructions ≤ `max_insts`
///   - No calls (direct/indirect/ref), no call_result
///   - No memory_grow, no atomics, no bulk memory/table ops
///   - No other operand slices, except the targets of `br_table`. The inliner
///     copies instructions by value, so caller and callee would share the slice:
///     renumbering the copy would change the callee, which other threads may be
///     reading, and both functions would free it.
///   - No `ret_multi`
///   - No exception operations
///   - Every `local_get`/`local_set` targets an existing callee local
///   - `result_count` ∈ {0, 1}
///   - If result_count == 1: exactly one `ret` (so the returned value
///     is unambiguous; phi would be required otherwise)
///   - If result_count == 0: ≥ 1 `ret` (so the continuation block is
///     reachable after inlining)
fn isInlinable(callee: *const ir.IrFunction, max_insts: u32, max_blocks: u32) bool {
    if (callee.has_exception_ops) return false;
    const nblocks = callee.blocks.items.len;
    if (nblocks == 0) return false;
    if (nblocks > max_blocks) return false;
    if (callee.result_count > 1) return false;

    var total_insts: u32 = 0;
    var ret_count: u32 = 0;

    for (callee.blocks.items) |blk| {
        if (blk.instructions.items.len == 0) return false;
        total_insts +|= @intCast(blk.instructions.items.len);
        if (total_insts > max_insts) return false;

        for (blk.instructions.items) |inst| {
            switch (inst.op) {
                .call,
                .call_indirect,
                .call_ref,
                .call_result,
                .memory_grow,
                .atomic_fence,
                .atomic_load,
                .atomic_store,
                .atomic_rmw,
                .atomic_cmpxchg,
                .atomic_notify,
                .atomic_wait,
                .memory_copy,
                .memory_fill,
                .memory_init,
                .table_init,
                .table_grow,
                .table_fill,
                .data_drop,
                .elem_drop,
                .ret_multi,
                => return false,
                .local_get => |idx| if (idx >= callee.local_count) return false,
                .local_set => |ls| if (ls.idx >= callee.local_count) return false,
                .ret => ret_count += 1,
                .br_table => {}, // the inliner clones its targets
                else => if (inst.hasSliceOperand()) return false,
            }
        }
    }

    if (callee.result_count == 1) {
        if (ret_count != 1) return false;
    } else {
        if (ret_count == 0) return false;
    }
    return true;
}

/// Shift every inline `BlockId` referenced by `inst` by `+offset`.
/// br_table target slices are deep-cloned by the inliner before append.
fn shiftBlockIdsInInst(inst: *ir.Inst, offset: ir.BlockId) void {
    switch (inst.op) {
        .br => |*t| t.* += offset,
        .br_if => |*bi| {
            bi.then_block += offset;
            bi.else_block += offset;
        },
        .br_table => |*bt| bt.default += offset,
        else => {},
    }
}

/// Module-level pass: replace direct calls to small callees (including
/// multi-block ones) with a clone of the callee's body. Returns whether
/// any call site was inlined.
///
/// Layout at each call site:
///   caller block B  [pre..., call, post..., terminator]
/// becomes:
///   B (unchanged id)     [pre..., br clone_entry]
///   clone_block[0..M]    shifted copy of callee.blocks[0..M] with every
///                        `ret` rewritten to `br B_after`
///   B_after (new id)     [post..., terminator]
///
/// Every VReg in the clone is shifted by `vreg_offset = caller.next_vreg`
/// (then caller.next_vreg += callee.next_vreg). Every BlockId in the
/// clone is shifted by `clone_offset = b_after_id + 1`. `local_get`
/// instructions are dropped and their shifted dests rewired to the
/// corresponding call-site argument vreg. If the callee produces a
/// result, its (single) `ret` value is translated through local renames
/// (to cover the `local.get; ret` identity case) and the call's dest is
/// rewritten to it.
///
/// An eligible callee contains no calls and shares no operands with its copies,
/// so this pass never changes it, and callers can be processed in any order or
/// side by side.
fn inlineSmallFunctionsCount(
    module: *ir.IrModule,
    allocator: std.mem.Allocator,
    inlined_callers: ?*std.DynamicBitSet,
    lazy_skip: []const bool,
    jobs: u32,
) !u32 {
    if (inlined_callers) |dirty| std.debug.assert(dirty.capacity() == module.functions.items.len);

    var eligible = try allocator.alloc(bool, module.functions.items.len);
    defer allocator.free(eligible);
    for (module.functions.items, 0..) |*f, i| {
        eligible[i] = (i >= lazy_skip.len or !lazy_skip[i]) and
            isInlinable(f, inline_small_max_insts, inline_small_max_blocks);
    }

    const counts = try allocator.alloc(u32, module.functions.items.len);
    defer allocator.free(counts);
    try pass_jobs.inlineIntoCallers(module, eligible, lazy_skip, counts, jobs, allocator);
    var inlined_count: u32 = 0;
    for (counts, 0..) |count, caller_idx| {
        if (count == 0) continue;
        inlined_count += count;
        if (inlined_callers) |dirty| dirty.set(caller_idx);
    }
    return inlined_count;
}

/// Inline the calls of one function to `eligible` callees and return how many
/// there were.
pub fn inlineIntoCaller(module: *ir.IrModule, caller_idx: usize, eligible: []const bool, allocator: std.mem.Allocator) !u32 {
    const caller = &module.functions.items[caller_idx];
    if (caller.has_exception_ops) return 0;
    var inlined_count: u32 = 0;
    // Only scan blocks that existed at the start of this pass. Newly
    // created clone blocks can't contain eligible calls (isInlinable
    // excludes all calls), and B_after inherits only post-call IR
    // from the caller which the fixpoint loop will revisit.
    const original_block_count = caller.blocks.items.len;
    // Argument and result renames of every call inlined into this caller.
    var rewrites = DeferredRewrites.init(caller, allocator);
    defer rewrites.deinit();
    var b: usize = 0;
    while (b < original_block_count) : (b += 1) {
        // Find the first inlinable call in this block.
        var call_idx: ?usize = null;
        {
            const block = &caller.blocks.items[b];
            var i: usize = 0;
            while (i < block.instructions.items.len) : (i += 1) {
                const inst = block.instructions.items[i];
                // Stop scanning at the block's terminator. Anything past
                // it is dead code — splitting at a call there would
                // leave the original terminator stranded as a non-final
                // terminator (issue #631 MultipleTerminators).
                if (verifier.isTerminator(inst.op)) break;
                const call = switch (inst.op) {
                    .call => |c| c,
                    else => continue,
                };
                if (call.tail) continue;
                if (call.extra_results != 0) continue;
                if (call.func_idx < module.import_count) continue;
                const c_idx: usize = @intCast(call.func_idx - module.import_count);
                if (c_idx == caller_idx) continue;
                if (c_idx >= module.functions.items.len) continue;
                if (!eligible[c_idx]) continue;
                const callee = &module.functions.items[c_idx];
                if (call.args.len != callee.param_count) continue;
                call_idx = i;
                break;
            }
        }
        if (call_idx == null) continue;

        const ci = call_idx.?;
        const call_inst = caller.blocks.items[b].instructions.items[ci];
        const call = call_inst.op.call;
        const call_dest = call_inst.dest;
        const call_args = call.args;
        for (@constCast(call_args)) |*arg| arg.* = rewrites.resolve(arg.*);
        const callee_ref_idx: usize = @intCast(call.func_idx - module.import_count);
        const callee = &module.functions.items[callee_ref_idx];
        const needs_synthetic_locals = callee.local_count != callee.param_count or hasLocalSet(callee);

        const vreg_offset: ir.VReg = caller.next_vreg;
        caller.next_vreg += callee.next_vreg;

        var local_map: []u32 = &.{};
        defer if (local_map.len != 0) allocator.free(local_map);
        if (needs_synthetic_locals) {
            const local_base = try extendCallerLocalsForInline(caller, callee);
            local_map = try allocator.alloc(u32, callee.local_count);
            for (local_map, 0..) |*mapped, local_idx| {
                mapped.* = local_base + @as(u32, @intCast(local_idx));
            }
        }

        // Allocate clone blocks, then B_after last, so storage order
        // matches execution order (B → clones → B_after). `computeLiveRanges`
        // numbers instructions by storage-order traversal; placing B_after
        // after the clones is essential for cross-block live ranges of the
        // inlined ret value to be computed correctly.
        const clone_offset = try caller.newBlock();
        var kb: usize = 1;
        while (kb < callee.blocks.items.len) : (kb += 1) {
            _ = try caller.newBlock();
        }
        const b_after_id = try caller.newBlock();
        // Caller.blocks may have re-allocated; all block pointers
        // taken before now are invalid. Always index via
        // `caller.blocks.items[...]` from here on.

        // Move post-call instructions into B_after, truncate B,
        // and append `br clone_offset` as B's new terminator.
        //
        // #784: stop moving at (and including) the first terminator in
        // the post-call region. The module-level inliner runs on outer-0
        // before any per-function `scrubUnreachableBlocks`, so the caller
        // block may still carry frontend-emitted dead code after its
        // terminator. Moving that dead tail into B_after would leave
        // B_after with a terminator that is not its last instruction
        // (MultipleTerminators). The clone-block paths already break at
        // the first terminator for the same reason (#631); B_after was
        // the remaining gap.
        {
            const post_start = ci + 1;
            const src_len = caller.blocks.items[b].instructions.items.len;
            try caller.blocks.items[b_after_id].instructions.ensureTotalCapacityPrecise(caller.allocator, src_len - post_start);
            var k = post_start;
            while (k < src_len) : (k += 1) {
                const moved = caller.blocks.items[b].instructions.items[k];
                try caller.blocks.items[b_after_id].instructions.append(caller.allocator, moved);
                if (verifier.isTerminator(moved.op)) {
                    // Free owned slices of any dead instructions that
                    // followed this terminator — they are dropped rather
                    // than moved, so BasicBlock.deinit will never see them.
                    // `Inst.freeOwnedSlices` mirrors deinit and correctly
                    // leaves `br_table` targets alone (function-owned).
                    var d = k + 1;
                    while (d < src_len) : (d += 1) {
                        caller.blocks.items[b].instructions.items[d].freeOwnedSlices(caller.allocator);
                    }
                    break;
                }
            }
            caller.blocks.items[b].instructions.shrinkRetainingCapacity(ci);
            try caller.blocks.items[b].instructions.append(caller.allocator, .{ .op = .{ .br = clone_offset } });
        }

        // Clone callee blocks, shifting vregs and block ids.
        var local_renames = std.ArrayList(struct { from: ir.VReg, to: ir.VReg }).empty;
        defer local_renames.deinit(allocator);
        var ret_val_shifted: ?ir.VReg = null;

        for (callee.blocks.items, 0..) |callee_block, cidx| {
            const clone_id: ir.BlockId = clone_offset + @as(ir.BlockId, @intCast(cidx));
            if (needs_synthetic_locals and cidx == 0) {
                for (0..callee.param_count) |param_idx| {
                    try caller.blocks.items[clone_id].instructions.append(caller.allocator, .{
                        .op = .{ .local_set = .{
                            .idx = local_map[param_idx],
                            .val = call_args[param_idx],
                        } },
                    });
                }
                for (callee.param_count..callee.local_count) |local_idx| {
                    const local_type = localTypeOf(callee, @intCast(local_idx));
                    const zero = caller.newVReg();
                    try caller.blocks.items[clone_id].instructions.append(caller.allocator, .{
                        .op = zeroOpForType(local_type),
                        .dest = zero,
                        .type = local_type,
                    });
                    try caller.blocks.items[clone_id].instructions.append(caller.allocator, .{
                        .op = .{ .local_set = .{
                            .idx = local_map[local_idx],
                            .val = zero,
                        } },
                    });
                }
            }
            for (callee_block.instructions.items) |citem| {
                switch (citem.op) {
                    .local_get => |idx| {
                        if (needs_synthetic_locals) {
                            var cloned = citem;
                            cloned.op = .{ .local_get = local_map[idx] };
                            shiftVRegsInInst(&cloned, vreg_offset);
                            try caller.blocks.items[clone_id].instructions.append(caller.allocator, cloned);
                        } else {
                            const shifted_dest = (citem.dest orelse continue) + vreg_offset;
                            try local_renames.append(allocator, .{
                                .from = shifted_dest,
                                .to = call_args[idx],
                            });
                        }
                    },
                    .ret => |maybe_v| {
                        if (maybe_v) |v| {
                            // Only one ret is allowed when result_count==1,
                            // so this is the single ret value.
                            ret_val_shifted = v + vreg_offset;
                        }
                        try caller.blocks.items[clone_id].instructions.append(
                            caller.allocator,
                            .{ .op = .{ .br = b_after_id } },
                        );
                        // Drop any unreachable code that followed the `ret`
                        // in the callee block. Leaving it would produce a
                        // clone with multiple terminators (or a clone whose
                        // *last* instruction is a non-terminator, which
                        // hides the true successor edge from
                        // `forEachSuccessor` and surfaces later as
                        // `MissingPredecessor` once `promoteLocalsToSSA`
                        // strips the trailing junk). See issue #631.
                        break;
                    },
                    else => {
                        var cloned = citem;
                        if (needs_synthetic_locals and cloned.op == .local_set) {
                            cloned.op.local_set.idx = local_map[cloned.op.local_set.idx];
                        }
                        shiftVRegsInInst(&cloned, vreg_offset);
                        if (cloned.op == .br_table) {
                            const old_targets = cloned.op.br_table.targets;
                            const new_targets = try caller.allocator.alloc(ir.BlockId, old_targets.len);
                            var targets_owned = false;
                            errdefer if (!targets_owned) caller.allocator.free(new_targets);
                            for (old_targets, 0..) |target, target_idx| {
                                new_targets[target_idx] = target + clone_offset;
                            }
                            try caller.owned_br_table_targets.append(caller.allocator, new_targets);
                            targets_owned = true;
                            cloned.op.br_table.targets = new_targets;
                            cloned.op.br_table.default += clone_offset;
                        } else {
                            shiftBlockIdsInInst(&cloned, clone_offset);
                        }
                        const is_terminator = switch (cloned.op) {
                            .br, .br_if, .br_table, .ret_multi, .@"unreachable" => true,
                            else => false,
                        };
                        try caller.blocks.items[clone_id].instructions.append(caller.allocator, cloned);
                        if (is_terminator) {
                            // Same reasoning as the `.ret` arm above: drop
                            // any callee instructions that followed a
                            // terminator so the clone has exactly one
                            // terminator and it is the block's last
                            // instruction. See issue #631.
                            break;
                        }
                    },
                }
            }
        }

        // Apply local_get renames across the whole caller.
        for (local_renames.items) |r| {
            try rewrites.record(caller, r.from, r.to);
        }

        // Translate ret value through local renames: covers the case
        // where the callee's ret references a local_get's dest that
        // was never emitted (`local.get 0; ret`).
        if (ret_val_shifted) |rv| {
            for (local_renames.items) |r| {
                if (rv == r.from) {
                    ret_val_shifted = r.to;
                    break;
                }
            }
        }

        // Rewrite the call's dest (now only present in the copied
        // B_after) to the shifted ret value.
        if (call_dest) |d| {
            if (ret_val_shifted) |rv| {
                try rewrites.record(caller, d, rv);
            }
        }

        // The original call inst was dropped from caller via
        // `shrinkRetainingCapacity(ci)` above, so BasicBlock.deinit
        // can no longer free its args slice; release it here.
        if (call_args.len > 0) caller.allocator.free(call_args);

        inlined_count += 1;
    }
    rewrites.flush(caller);

    // The inliner mutates the CFG (new `br` terminators on caller blocks,
    // cloned callee terminators referencing shifted block ids, post-call
    // IR moved into `b_after_id` whose successors now have `b_after_id`
    // as a predecessor instead of `b`) without updating the on-block
    // `BasicBlock.predecessors` field. Refresh it if the caller changed so
    // the IR verifier (check 6, `MissingPredecessor` / `StalePredecessor`)
    // sees a consistent view. See issue #630.
    if (inlined_count != 0) try analysis.refreshBlockPredecessors(caller, allocator);
    return inlined_count;
}

pub fn inlineSmallFunctions(module: *ir.IrModule, allocator: std.mem.Allocator) !bool {
    return (try inlineSmallFunctionsCount(module, allocator, null, &.{}, 1)) != 0;
}

/// Truncate every block at its first terminator, dropping any trailing
/// instructions. The frontend legitimately emits dead instructions after an
/// unconditional terminator (`br` / `unreachable` / `ret`); leaving them in
/// place makes a block hold a non-final terminator, which the IR verifier
/// rejects as `MultipleTerminators`. Returns true if anything was trimmed.
///
/// Owned operand slices on dropped instructions are freed via
/// `Inst.freeOwnedSlices` (they are removed from the block's list, so
/// `BasicBlock.deinit` would otherwise never see them — #784). `br_table`
/// targets are function-owned and intentionally left for `IrFunction.deinit`.
pub fn stripDeadCodeAfterFirstTerminator(func: *ir.IrFunction) bool {
    var changed = false;
    for (func.blocks.items) |*block| {
        for (block.instructions.items, 0..) |inst, idx| {
            if (!verifier.isTerminator(inst.op)) continue;
            const keep = idx + 1;
            if (keep < block.instructions.items.len) {
                for (block.instructions.items[keep..]) |dead| {
                    dead.freeOwnedSlices(func.allocator);
                }
                block.instructions.shrinkRetainingCapacity(keep);
                changed = true;
            }
            break;
        }
    }
    return changed;
}

// ── SSA Promotion (mem2reg) ─────────────────────────────────────────────

/// Replace every instruction in blocks unreachable from the entry block
/// with a single `.@"unreachable"` op. Owned operand slices on dropped
/// instructions are freed.
///
/// Why this exists: several passes (notably `promoteLocalsToSSA`) walk
/// only the dom tree reachable from block 0. Unreachable blocks are
/// skipped, leaving their original `local_set`/`local_get` ops in place
/// — but those reference vregs whose defining `local_get` *in a
/// reachable block* will be neutralised by the SSA rename pass. The
/// dangling operand reference surfaces at AArch64 codegen as
/// `error.UnboundVReg` (issue #620).
///
/// Wiping unreachable blocks to `.@"unreachable"` is semantics-preserving:
/// no execution path from entry reaches them, so their original body is
/// dead code. Block ids are preserved so later passes that index by id
/// stay valid.
pub fn scrubUnreachableBlocks(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    const nblocks = func.blocks.items.len;
    if (nblocks <= 1) return false;

    var dom = try analysis.computeDominators(func, allocator);
    defer dom.deinit();

    var changed = false;
    for (func.blocks.items, 0..) |*block, idx| {
        const bid: ir.BlockId = @intCast(idx);
        if (bid == 0) continue; // entry is always reachable
        if (dom.post_num[bid] != null) continue;

        // Already scrubbed.
        if (block.instructions.items.len == 1 and
            block.instructions.items[0].op == .@"unreachable")
        {
            continue;
        }

        // Free operand slices on instructions we are about to drop.
        for (block.instructions.items) |inst| {
            inst.freeOwnedSlices(block.allocator);
        }
        block.instructions.clearRetainingCapacity();
        try block.instructions.append(block.allocator, .{ .op = .{ .@"unreachable" = {} } });
        changed = true;
    }
    if (changed) {
        if (analysis.currentCfgAnalysisCache()) |cache| cache.invalidate();
    }
    return changed;
}

/// Promote wasm locals from explicit `local_set`/`local_get` ops to SSA
/// VRegs with phi nodes at CFG join points.
///
/// Algorithm: Cytron et al. "Efficiently Computing Static Single
/// Assignment Form and the Control Dependence Graph" (1991).
///
/// 1. Compute dominance frontiers.
/// 2. For each local, place phis at the iterated dominance frontier of
///    blocks containing a `local.set` for that local.
/// 3. Rename: DFS walk of the dominator tree with a per-local value
///    stack. `local.set` pushes the value; `local.get` reads the top.
///    Phi operands are filled in when processing successor edges.
/// 4. Dead `local.set`/`local.get` ops are left in place for DCE.
///
/// After this pass, phis must be lowered (via `lowerPhisToLocals`)
/// before codegen.
pub fn promoteLocalsToSSA(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    if (func.blocks.items.len == 0) return false;
    if (func.local_count == 0) return false;

    // Unreachable blocks (no path from entry) have their instructions
    // wiped to a single `.@"unreachable"` before the SSA rename walk so
    // they cannot retain stale references to vregs whose defining
    // `local_get` will be neutralised in reachable blocks. Without this
    // scrub, the DFS rename walk visits only dom-tree blocks, leaving
    // unreachable blocks with operand vregs (`local_set idx, val=vN`)
    // whose `val` has lost its definition — surfacing at AArch64 codegen
    // as `error.UnboundVReg` (see issue #620).
    _ = try scrubUnreachableBlocks(func, allocator);

    // Strip dead code after the first terminator in each block.
    _ = stripDeadCodeAfterFirstTerminator(func);

    var dom = try analysis.computeDominators(func, allocator);
    defer dom.deinit();
    if (dom.idom[0] == null) return false;

    const df = try analysis.computeDominanceFrontiers(&dom, func, allocator);
    defer analysis.freeDominanceFrontiers(df, allocator);

    var preds = try analysis.buildPredecessors(func, allocator);
    defer preds.deinit();

    const nblocks = func.blocks.items.len;
    const nlocals = func.local_count;

    // ── Step 1: find which blocks define (local.set) and upward-expose (local.get) each local ──
    var def_blocks = try allocator.alloc(std.ArrayList(ir.BlockId), nlocals);
    defer {
        for (def_blocks) |*l| l.deinit(allocator);
        allocator.free(def_blocks);
    }
    for (def_blocks) |*l| l.* = .empty;

    var uevar_blocks = try allocator.alloc(std.ArrayList(ir.BlockId), nlocals);
    defer {
        for (uevar_blocks) |*l| l.deinit(allocator);
        allocator.free(uevar_blocks);
    }
    for (uevar_blocks) |*l| l.* = .empty;

    const last_def_block = try allocator.alloc(u32, nlocals);
    defer allocator.free(last_def_block);
    @memset(last_def_block, std.math.maxInt(u32));

    const last_ue_block = try allocator.alloc(u32, nlocals);
    defer allocator.free(last_ue_block);
    @memset(last_ue_block, std.math.maxInt(u32));

    for (func.blocks.items, 0..) |block, bid_usize| {
        const bid: ir.BlockId = @intCast(bid_usize);
        for (block.instructions.items) |inst| {
            switch (inst.op) {
                .local_get => |idx| {
                    if (idx < nlocals and last_def_block[idx] != bid and last_ue_block[idx] != bid) {
                        last_ue_block[idx] = bid;
                        try uevar_blocks[idx].append(allocator, bid);
                    }
                },
                .local_set => |ls| {
                    const idx = ls.idx;
                    if (idx < nlocals and last_def_block[idx] != bid) {
                        last_def_block[idx] = bid;
                        try def_blocks[idx].append(allocator, bid);
                    }
                },
                else => {},
            }
        }
    }

    // ── Step 2: place phi nodes at liveness-pruned iterated dominance frontiers ──
    // For each local, compute LiveIn(local) via backward BFS from upward-exposed
    // uses, then intersect IDF(def_blocks) with LiveIn(local) (Pruned SSA).
    // has_phi[local][block] tracks whether a phi was already placed.
    var has_phi = try allocator.alloc(std.AutoHashMap(ir.BlockId, ir.VReg), nlocals);
    defer {
        for (has_phi) |*m| m.deinit();
        allocator.free(has_phi);
    }
    for (has_phi) |*m| m.* = std.AutoHashMap(ir.BlockId, ir.VReg).init(allocator);

    // Reverse index: phi-dest VReg -> the local it was placed for. Phi dests
    // are freshly allocated and unique, so this lets the rename walk map a phi
    // back to its local in O(1) instead of scanning all `nlocals` per phi
    // (which was the dominant O(phis * locals) cost on large functions).
    var phi_local = std.AutoHashMap(ir.VReg, usize).init(allocator);
    defer phi_local.deinit();
    var new_phis: std.ArrayList(NewPhi) = .empty;
    defer new_phis.deinit(allocator);

    // Worklist and generation stamps for per-local LiveIn and IDF.
    var worklist: std.ArrayList(ir.BlockId) = .empty;
    defer worklist.deinit(allocator);
    var in_worklist_stamp = try allocator.alloc(u32, nblocks);
    defer allocator.free(in_worklist_stamp);
    @memset(in_worklist_stamp, 0);
    var kill_stamp = try allocator.alloc(u32, nblocks);
    defer allocator.free(kill_stamp);
    @memset(kill_stamp, 0);
    var live_in_stamp = try allocator.alloc(u32, nblocks);
    defer allocator.free(live_in_stamp);
    @memset(live_in_stamp, 0);

    for (0..nlocals) |local_idx| {
        // Pruned SSA: skip locals that have no defs or no upward-exposed reads.
        if (def_blocks[local_idx].items.len == 0 or uevar_blocks[local_idx].items.len == 0) continue;
        const stamp: u32 = @intCast(local_idx + 1);

        for (def_blocks[local_idx].items) |b| {
            kill_stamp[b] = stamp;
        }

        // Backward BFS from upward-exposed blocks to mark all LiveIn blocks for `local_idx`.
        worklist.clearRetainingCapacity();
        for (uevar_blocks[local_idx].items) |b| {
            live_in_stamp[b] = stamp;
            try worklist.append(allocator, b);
        }
        var lwi: usize = 0;
        while (lwi < worklist.items.len) : (lwi += 1) {
            const b = worklist.items[lwi];
            const pred_list = preds.get(b) orelse continue;
            for (pred_list) |p| {
                if (kill_stamp[p] != stamp and live_in_stamp[p] != stamp) {
                    live_in_stamp[p] = stamp;
                    try worklist.append(allocator, p);
                }
            }
        }

        // Seed IDF worklist with defining blocks.
        worklist.clearRetainingCapacity();
        for (def_blocks[local_idx].items) |b| {
            try worklist.append(allocator, b);
            in_worklist_stamp[b] = stamp;
        }

        var wi: usize = 0;
        while (wi < worklist.items.len) : (wi += 1) {
            const b = worklist.items[wi];
            for (df[b]) |y| {
                if (live_in_stamp[y] != stamp) continue;
                if (!has_phi[local_idx].contains(y)) {
                    const phi_dest = func.newVReg();
                    const local_type = if (func.local_types) |lt|
                        (if (local_idx < lt.len) lt[local_idx] else ir.IrType.i32)
                    else
                        ir.IrType.i32;
                    try new_phis.append(allocator, .{ .block = y, .dest = phi_dest, .ty = local_type });
                    try has_phi[local_idx].put(y, phi_dest);
                    // Phi dests are freshly allocated and globally unique, so
                    // each maps to exactly one local; assert it to catch any
                    // VReg-uniqueness violation early.
                    const gop = try phi_local.getOrPut(phi_dest);
                    std.debug.assert(!gop.found_existing);
                    gop.value_ptr.* = local_idx;
                    if (in_worklist_stamp[y] != stamp) {
                        try worklist.append(allocator, y);
                        in_worklist_stamp[y] = stamp;
                    }
                }
            }
        }
    }
    // The phi placed last comes first in its block.
    std.mem.reverse(NewPhi, new_phis.items);
    try insertByBlock(func, new_phis.items, .start, allocator);
    for (func.blocks.items, 0..) |block, y| {
        const pred_list = preds.get(@intCast(y)) orelse continue;
        for (block.instructions.items) |*inst| {
            if (inst.op != .phi) break;
            const dest = inst.dest orelse continue;
            if (inst.op.phi.len > 0) continue;
            const edges = try func.allocator.alloc(ir.Inst.PhiEdge, pred_list.len);
            // Initialize with sentinel VRegs; rename pass fills them.
            for (edges, pred_list) |*e, pred| e.* = .{ .block = pred, .val = dest };
            inst.op = .{ .phi = edges };
        }
    }

    // ── Step 3: rename ───────────────────────────────────────────────
    // Per-local value stack. Top = current SSA value for this local.
    var stacks = try allocator.alloc(std.ArrayList(ir.VReg), nlocals);
    defer {
        for (stacks) |*s| s.deinit(allocator);
        allocator.free(stacks);
    }
    for (stacks) |*s| s.* = .empty;

    // Seed stacks with initial values.
    // Params: the frontend allocates VRegs 0..param_count-1 for params.
    // Declared locals: start at zero (insert iconst/fconst in entry block).
    for (0..nlocals) |idx| {
        if (idx < func.param_count) {
            // Params live in frame slots; seed with a local_get so the
            // SSA value has an explicit definition the regalloc can track.
            const local_type = if (func.local_types) |lt|
                (if (idx < lt.len) lt[idx] else ir.IrType.i32)
            else
                ir.IrType.i32;
            const param_vreg = func.newVReg();
            try func.getBlock(0).instructions.insert(func.allocator, idx, .{
                .op = .{ .local_get = @intCast(idx) },
                .dest = param_vreg,
                .type = local_type,
            });
            try stacks[idx].append(allocator, param_vreg);
        } else {
            // Declared/synthetic local: seed with typed zero.
            const local_type = if (func.local_types) |lt|
                (if (idx < lt.len) lt[idx] else ir.IrType.i32)
            else
                ir.IrType.i32;
            const zero_vreg = func.newVReg();
            const zero_op: ir.Inst.Op = switch (local_type) {
                .i32 => .{ .iconst_32 = 0 },
                .i64 => .{ .iconst_64 = 0 },
                .f32 => .{ .fconst_32 = 0 },
                .f64 => .{ .fconst_64 = 0 },
                .v128 => .{ .v128_const = 0 },
                .void => .{ .iconst_32 = 0 },
            };
            // Insert at start of entry block (block 0) before phis.
            try func.getBlock(0).instructions.insert(func.allocator, idx, .{
                .op = zero_op,
                .dest = zero_vreg,
                .type = local_type,
            });
            try stacks[idx].append(allocator, zero_vreg);
        }
    }

    // Build dom-tree children list.
    var dom_children = try allocator.alloc(std.ArrayList(ir.BlockId), nblocks);
    defer {
        for (dom_children) |*l| l.deinit(allocator);
        allocator.free(dom_children);
    }
    for (dom_children) |*l| l.* = .empty;
    for (0..nblocks) |i| {
        const bid: ir.BlockId = @intCast(i);
        const idom = dom.idom[bid] orelse continue;
        if (idom == bid) continue;
        try dom_children[idom].append(allocator, bid);
    }

    // Compute successors for filling phi operands in successor blocks.
    var successors = try analysis.buildSuccessors(func, allocator);
    defer successors.deinit();

    // DFS rename walk.
    const RenameFrame = struct {
        bid: ir.BlockId,
        phase: u1,
        stack_heights: []u32, // per-local stack height on entry (for restore)
        rename_snap: u32, // rename_keys length on entry (for restore)
    };
    var rename_stack: std.ArrayList(RenameFrame) = .empty;
    defer {
        for (rename_stack.items) |f| allocator.free(f.stack_heights);
        rename_stack.deinit(allocator);
    }

    // Map from old local_get dest VReg → SSA replacement VReg.
    // Entries are scoped to the dominator subtree: when the DFS backtracks,
    // entries added by the leaving block are removed to prevent stale
    // rewrites in non-dominated sibling blocks.
    var rename_map = VRegMap(ir.VReg).initHint(allocator, func.next_vreg);
    defer rename_map.deinit();

    // Track keys added to rename_map for each DFS level so we can undo them.
    var rename_keys: std.ArrayList(ir.VReg) = .empty;
    defer rename_keys.deinit(allocator);

    const entry_heights = try allocator.alloc(u32, nlocals);
    for (0..nlocals) |i| entry_heights[i] = @intCast(stacks[i].items.len);
    try rename_stack.append(allocator, .{
        .bid = 0,
        .phase = 0,
        .stack_heights = entry_heights,
        .rename_snap = 0,
    });

    var changed = false;
    while (rename_stack.items.len > 0) {
        const top = &rename_stack.items[rename_stack.items.len - 1];

        if (top.phase == 1) {
            // Restore stacks.
            for (0..nlocals) |i| {
                stacks[i].shrinkRetainingCapacity(top.stack_heights[i]);
            }
            // Restore rename_map: remove entries added by this block.
            while (rename_keys.items.len > top.rename_snap) {
                const key = rename_keys.pop().?;
                _ = rename_map.remove(key);
            }
            allocator.free(top.stack_heights);
            _ = rename_stack.pop();
            continue;
        }
        const bid = top.bid;
        top.phase = 1;

        // Process instructions in this block.
        const block = &func.blocks.items[bid];
        for (block.instructions.items) |*inst| {
            // Rewrite operands: any VReg in the rename map gets replaced.
            // This handles uses of local_get dests that were renamed.
            switch (inst.op) {
                .phi, .local_set, .local_get => {},
                else => {
                    const used = getUsedVRegs(inst.*);
                    for (used.slice()) |u| {
                        if (rename_map.get(u)) |replacement| {
                            replaceInInst(inst, u, replacement);
                        }
                    }
                    // Also handle unbounded operand lists.
                    switch (inst.op) {
                        .call => |cl| for (@constCast(cl.args)) |*a| {
                            if (rename_map.get(a.*)) |r| a.* = r;
                        },
                        .call_indirect => |*ci| {
                            if (rename_map.get(ci.elem_idx)) |r| ci.elem_idx = r;
                            for (@constCast(ci.args)) |*a| {
                                if (rename_map.get(a.*)) |r| a.* = r;
                            }
                        },
                        .call_ref => |*cr| {
                            if (rename_map.get(cr.func_ref)) |r| cr.func_ref = r;
                            for (@constCast(cr.args)) |*a| {
                                if (rename_map.get(a.*)) |r| a.* = r;
                            }
                        },
                        .ret_multi => |vregs| for (@constCast(vregs)) |*v| {
                            if (rename_map.get(v.*)) |r| v.* = r;
                        },
                        else => {},
                    }
                },
            }

            switch (inst.op) {
                .phi => {
                    // Push phi dest onto the local's stack.
                    const dest = inst.dest orelse continue;
                    if (phi_local.get(dest)) |local_idx| {
                        try stacks[local_idx].append(allocator, dest);
                    }
                },
                .local_set => |ls| {
                    if (ls.idx < nlocals) {
                        // Rewrite the value operand, chasing rename chains.
                        var val = ls.val;
                        while (rename_map.get(val)) |r| {
                            if (r == val) break;
                            val = r;
                        }
                        try stacks[ls.idx].append(allocator, val);
                        inst.op = .{ .iconst_32 = 0 };
                        inst.dest = null;
                        changed = true;
                    }
                },
                .local_get => |idx| {
                    if (idx < nlocals and stacks[idx].items.len > 0) {
                        const current_val = stacks[idx].items[stacks[idx].items.len - 1];
                        if (inst.dest) |dest| {
                            if (dest == current_val and idx < func.param_count) {
                                // Seeded parameter local_get: this instruction
                                // IS the definition of the SSA VReg for the
                                // parameter value — keep it alive.
                            } else {
                                try rename_map.put(dest, current_val);
                                try rename_keys.append(allocator, dest);
                                inst.op = .{ .iconst_32 = 0 };
                                inst.dest = null;
                                changed = true;
                            }
                        }
                    }
                },
                else => {},
            }
        }

        // Fill phi operands in successor blocks.
        const succs = successors.get(bid) orelse &[_]ir.BlockId{};
        for (succs) |succ| {
            const succ_block = &func.blocks.items[succ];
            for (succ_block.instructions.items) |*succ_inst| {
                if (succ_inst.op != .phi) break; // phis are at top
                const phi_dest = succ_inst.dest orelse continue;
                // Find which local this phi belongs to (O(1) reverse lookup).
                const local_idx = phi_local.get(phi_dest) orelse continue;
                // Fill in this block's edge.
                for (@constCast(succ_inst.op.phi)) |*edge| {
                    if (edge.block == bid) {
                        if (stacks[local_idx].items.len > 0) {
                            edge.val = stacks[local_idx].items[stacks[local_idx].items.len - 1];
                        }
                    }
                }
            }
        }

        // Push dom-tree children.
        for (dom_children[bid].items) |child| {
            const heights = try allocator.alloc(u32, nlocals);
            for (0..nlocals) |i| heights[i] = @intCast(stacks[i].items.len);
            try rename_stack.append(allocator, .{
                .bid = child,
                .phase = 0,
                .stack_heights = heights,
                .rename_snap = @intCast(rename_keys.items.len),
            });
        }
    }

    // The dead-code-after-terminator strip above changed the LAST
    // instruction of any block that had post-terminator junk (e.g.
    // `br loop_header; <orphan ops>` left by an earlier pass or by the
    // frontend before its own dead-code guard). `forEachSuccessor` only
    // looks at the last instruction, so trimming flips the successor
    // set — recorded `BasicBlock.predecessors` of the previously-implied
    // successor become stale, and the actual terminator's targets gain
    // a missing predecessor entry. Rebuild the on-block lists now so
    // the IR verifier's check 6 sees a consistent view. See issue #632.
    try analysis.refreshBlockPredecessors(func, allocator);

    return changed;
}

/// A phi that has no edges yet.
const NewPhi = struct {
    block: ir.BlockId,
    dest: ir.VReg,
    ty: ir.IrType,

    fn inst(self: NewPhi) ir.Inst {
        return .{ .op = .{ .phi = &.{} }, .dest = self.dest, .type = self.ty };
    }
};

/// The value of a phi on the way out of `block`.
const PhiSet = struct {
    block: ir.BlockId,
    local: u32,
    val: ir.VReg,

    fn inst(self: PhiSet) ir.Inst {
        return .{ .op = .{ .local_set = .{ .idx = self.local, .val = self.val } } };
    }
};

/// Gives each of `items` a place in its block, in order: in front of the
/// terminator, or at the start.
fn insertByBlock(func: *ir.IrFunction, items: anytype, where: enum { start, terminator }, allocator: std.mem.Allocator) !void {
    const nblocks = func.blocks.items.len;
    // By block: where the next item goes in `by_block`, and so in the end where
    // the items of the block end.
    const ends = try allocator.alloc(usize, nblocks + 1);
    defer allocator.free(ends);
    @memset(ends, 0);
    for (items) |item| ends[item.block + 1] += 1;
    for (ends[1..], ends[0..nblocks]) |*end, before| end.* += before;
    const by_block = try allocator.alloc(u32, items.len);
    defer allocator.free(by_block);
    for (items, 0..) |item, i| {
        by_block[ends[item.block]] = @intCast(i);
        ends[item.block] += 1;
    }
    var start: usize = 0;
    for (func.blocks.items, ends[0..nblocks]) |*block, end| {
        defer start = end;
        if (start == end) continue;
        const at = if (where == .start) 0 else findTerminatorIndex(block);
        // Most blocks do not grow after this.
        try block.instructions.ensureTotalCapacityPrecise(func.allocator, block.instructions.items.len + end - start);
        const room = block.instructions.addManyAtAssumeCapacity(at, end - start);
        for (room, by_block[start..end]) |*inst, i| inst.* = items[i].inst();
    }
}

/// Lower phi nodes to parallel copies through synthetic locals.
///
/// For each phi `dest = phi [(B0, v0), (B1, v1), ...]`:
///   - Allocate a synthetic local index L.
///   - In each predecessor Bi, insert `local_set L, vi` before the
///     terminator.
///   - Replace the phi with `local_get L → dest`.
///
/// Parallel-copy correctness: when multiple phis exist in the same block
/// (phi-of-phi, common in loops), all reads (the `vi` operands) must be
/// captured before any writes (local_set). We achieve this by allocating
/// distinct synthetic locals per phi — each phi gets its own slot, so
/// writes to one don't clobber reads of another.
pub fn lowerPhisToLocals(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    var changed = false;
    const original_local_count = func.local_count;
    var next_synth_local = func.local_count;
    var synth_types: std.ArrayList(ir.IrType) = .empty;
    defer synth_types.deinit(allocator);
    var sets: std.ArrayList(PhiSet) = .empty;
    defer sets.deinit(allocator);

    for (func.blocks.items) |*block| {
        for (block.instructions.items) |*inst| {
            if (inst.op != .phi) continue;
            const dest = inst.dest orelse continue;
            const edges = inst.op.phi;
            for (edges) |edge| try sets.append(allocator, .{ .block = edge.block, .local = next_synth_local, .val = edge.val });
            func.allocator.free(edges);
            try synth_types.append(allocator, inst.type);
            inst.* = .{ .op = .{ .local_get = next_synth_local }, .dest = dest, .type = inst.type };
            next_synth_local += 1;
            changed = true;
        }
    }
    try insertByBlock(func, sets.items, .terminator, allocator);

    if (next_synth_local > func.local_count) {
        if (func.local_types) |old_lt| {
            const new_lt = try func.allocator.alloc(ir.IrType, next_synth_local);
            @memset(new_lt, .i64);
            const copy_len = @min(old_lt.len, new_lt.len);
            @memcpy(new_lt[0..copy_len], old_lt[0..copy_len]);
            for (synth_types.items, 0..) |st, si| new_lt[original_local_count + si] = st;
            func.allocator.free(old_lt);
            func.local_types = new_lt;
        }
        func.local_count = next_synth_local;
        if (func.phi_synth_local_start == null) func.phi_synth_local_start = original_local_count;
        func.phi_synth_local_end = next_synth_local;
    }

    return changed;
}

/// Find the index of the terminator instruction in a block.
/// Terminators are br, br_if, br_table, ret, ret_multi, unreachable.
fn findTerminatorIndex(block: *const ir.BasicBlock) usize {
    for (block.instructions.items, 0..) |inst, idx| {
        switch (inst.op) {
            .br, .br_if, .br_table, .ret, .ret_multi, .@"unreachable" => return idx,
            else => {},
        }
    }
    return block.instructions.items.len;
}

/// Lost-copy hazard check for `coalescePhiLocalsToParallelCopy` (#820).
///
/// Coalescing replaces the join's `local_get → dest` with `parallel_copy
/// dest ← src` at each predecessor terminator. For a back-edge predecessor
/// (the loop latch) this copy writes `dest` at the end of the loop body. In
/// the original (memory-slot) form the join *reloads* `dest` on every header
/// visit, so a use of `dest` reached after the loop sees the value that was
/// loaded on the exit iteration — independent of the latch store. After
/// coalescing there is no reload: the latch copy's value persists past the
/// loop. If `dest` is read outside the loop the read observes the wrong
/// (incremented / next-iteration) value — the classic lost-copy problem
/// (CoreMark `core_list_mergesort` hung this way: a loop-counter phi's
/// `br_if cond=v533` read the clobbered value and never terminated).
///
/// Return `true` when coalescing a synthesized phi local (`dest` defined in
/// `join_block`) would hit the Briggs/Cooper "lost-copy" hazard: a back-edge
/// predecessor `P` (`dom.dominates(join_block, P)`) executes its `.parallel_copy`
/// immediately before `P`'s terminator, and control can leave `P` along a
/// non-`join_block` successor and reach a use of `dest` without passing through
/// `join_block`.
///
/// Phis of one block share the walk from it, so ask for them one after another.
const LostCopies = struct {
    func: *const ir.IrFunction,
    dom: *const analysis.DomTree,
    preds: *const analysis.BlockLists,
    /// The last block asked for, and how many walks there have been.
    join_block: ?ir.BlockId = null,
    walk: u32 = 0,
    /// By block: the last walk that came through.
    visited: []u32,
    /// By vreg: the last walk that found it read.
    read: []u32,
    worklist: std.ArrayListUnmanaged(ir.BlockId) = .empty,
    allocator: std.mem.Allocator,

    fn init(
        func: *const ir.IrFunction,
        dom: *const analysis.DomTree,
        preds: *const analysis.BlockLists,
        allocator: std.mem.Allocator,
    ) !LostCopies {
        const visited = try allocator.alloc(u32, func.blocks.items.len);
        errdefer allocator.free(visited);
        const read = try allocator.alloc(u32, func.next_vreg);
        @memset(visited, 0);
        @memset(read, 0);
        return .{ .func = func, .dom = dom, .preds = preds, .visited = visited, .read = read, .allocator = allocator };
    }

    fn deinit(self: *LostCopies) void {
        self.worklist.deinit(self.allocator);
        self.allocator.free(self.read);
        self.allocator.free(self.visited);
    }

    fn unsafe(self: *LostCopies, join_block: ir.BlockId, dest: ir.VReg) !bool {
        if (self.join_block != join_block) try self.findReads(join_block);
        return self.read[dest] == self.walk;
    }

    /// Follows control from the loop latches of `join_block` to everywhere
    /// but `join_block`.
    fn findReads(self: *LostCopies, join_block: ir.BlockId) !void {
        self.join_block = join_block;
        self.walk += 1;
        self.worklist.clearRetainingCapacity();
        for (self.preds.get(join_block) orelse return) |p| {
            if (self.dom.dominates(join_block, p)) try self.enqueueSuccessors(p);
        }
        var next: usize = 0;
        while (next < self.worklist.items.len) : (next += 1) {
            const b = self.worklist.items[next];
            for (self.func.blocks.items[b].instructions.items) |inst| verifier.forEachOperand(inst, self, noteRead);
            try self.enqueueSuccessors(b);
        }
    }

    fn noteRead(self: *LostCopies, v: ir.VReg) void {
        self.read[v] = self.walk;
    }

    fn enqueueSuccessors(self: *LostCopies, b: ir.BlockId) !void {
        const block = &self.func.blocks.items[b];
        const term_idx = findTerminatorIndex(block);
        if (term_idx >= block.instructions.items.len) return;
        switch (block.instructions.items[term_idx].op) {
            .br => |target| try self.enqueue(target),
            .br_if => |bi| {
                try self.enqueue(bi.then_block);
                try self.enqueue(bi.else_block);
            },
            .br_table => |bt| {
                for (bt.targets) |t| try self.enqueue(t);
                try self.enqueue(bt.default);
            },
            else => {},
        }
    }

    fn enqueue(self: *LostCopies, target: ir.BlockId) !void {
        const join_block = self.join_block.?;
        if (target == join_block or target >= self.visited.len or !self.dom.dominates(join_block, target)) return;
        if (self.visited[target] == self.walk) return;
        self.visited[target] = self.walk;
        try self.worklist.append(self.allocator, target);
    }
};

/// #540/#1144: Apply post-optimization codegen lowering to a single function.
/// Routes scalar phi-resolution through register MOVs instead of frame
/// round-trips on both `.aarch64` and `.x86_64` via
/// `coalescePhiLocalsToParallelCopy`. Shared by
/// `applyPostOptCodegenLoweringWithSkip` and lazy-JIT per-function
/// compilation (`LazyCompileDriver.compileFunctionBytes`).
pub fn applyFunctionPostOptCodegenLowering(
    func: *ir.IrFunction,
    target: TargetArch,
    allocator: std.mem.Allocator,
) !void {
    if (target != .aarch64 and target != .x86_64) return;
    _ = try coalescePhiLocalsToParallelCopy(func, target, allocator);
    try @import("unused_locals.zig").dropUnusedLocals(func, allocator);
    if (target == .x86_64) _ = try @import("loop_exit_values.zig").readLoopVariablesAtExits(func, allocator);
}

/// #540/#1144: Apply post-optimization codegen lowering to every function in
/// `module` not marked skipped in `lazy_skip`.
pub fn applyPostOptCodegenLoweringWithSkip(
    module: *ir.IrModule,
    target: TargetArch,
    lazy_skip: []const bool,
    allocator: std.mem.Allocator,
) !void {
    return pass_jobs.applyPostOptCodegenLowering(module, target, lazy_skip, 1, allocator);
}

/// #540/#1144: Apply post-optimization codegen lowering to every function in
/// `module` not marked skipped in `lazy_skip`, enforcing cooperative
/// compilation limits when `ctrl` is provided.
/// Without `ctrl` the work may use up to `jobs` threads.
pub fn applyPostOptCodegenLoweringWithSkipControlled(
    module: *ir.IrModule,
    target: TargetArch,
    lazy_skip: []const bool,
    ctrl: ?*@import("../control.zig").Control,
    jobs: u32,
    allocator: std.mem.Allocator,
) !void {
    const c = ctrl orelse return pass_jobs.applyPostOptCodegenLowering(module, target, lazy_skip, jobs, allocator);
    if (target != .aarch64 and target != .x86_64) return;
    for (module.functions.items, 0..) |*f, fi| {
        if (fi < lazy_skip.len and lazy_skip[fi]) continue;
        try c.function(f);
        try applyFunctionPostOptCodegenLowering(f, target, allocator);
        try c.function(f);
    }
}

/// #540/#1144: Route phi-resolution through register MOVs instead of
/// frame round-trips on both `.aarch64` and `.x86_64` by applying
/// `coalescePhiLocalsToParallelCopy` to every function in `module`. Shared
/// by the standalone `zamrc` driver (`main.zig`), the component / JIT
/// compile pipeline (`aot_compile.zig`), and the in-process AOT harness
/// (`aot_harness.compileToAot`) so all codegen paths stay aligned (#808).
pub fn applyPostOptCodegenLowering(
    module: *ir.IrModule,
    target: TargetArch,
    allocator: std.mem.Allocator,
) !void {
    return applyPostOptCodegenLoweringWithSkip(module, target, &.{}, allocator);
}

/// Phi-resolution: route through register MOV instead of frame round-trip
/// (#540 / #386 follow-up, enabled on x86_64 in #798 / #1112). Coalesces the
/// (`local_set` in each predecessor + `local_get` at the join) pair that
/// `lowerPhisToLocals` emits per synthetic phi local into a single
/// `parallel_copy` IR op at each predecessor's terminator. Every contributing
/// `local_get` is removed and the join's phi-destination vreg is defined
/// directly by the predecessors' parallel_copy, eliminating the per-arm
/// `frameStore`/`frameLoad` round-trip on the aarch64 and x86_64 emit paths.
///
/// Cycle correctness (e.g. swap `a→b, b→a`) is the backend emitter's
/// responsibility — this pass produces an unordered batch and each codegen
/// runs a parallel-copy resolver over the physreg-assigned pairs.
///
/// Scope: scalar phis (i32/i64/f32/f64), and v128 on x86_64. On aarch64 v128
/// synth locals stay on the memory path.
///
/// Idempotent: a second call observes no `local_get` for synth locals and
/// returns false.
const SynthPhiSlotInfo = struct {
    join_block: ir.BlockId,
    get_inst_idx: usize,
    dest: ir.VReg,
    ty: ir.IrType,
    seen_count: u8,
    eligible: bool,
};

fn tryRescueLostCopyViaSibling(
    func: *ir.IrFunction,
    dom: *const analysis.DomTree,
    preds: *const analysis.BlockLists,
    info: []const SynthPhiSlotInfo,
    synth_start: u32,
    k_a: usize,
    allocator: std.mem.Allocator,
) !bool {
    const slot_a = info[k_a];
    const join_block = slot_a.join_block;
    const d_a = slot_a.dest;
    const join_preds = preds.get(join_block) orelse return false;

    var maybe_back_p: ?ir.BlockId = null;
    for (join_preds) |p| {
        if (dom.dominates(join_block, p)) {
            if (maybe_back_p != null) return false;
            maybe_back_p = p;
        }
    }
    const back_p = maybe_back_p orelse return false;

    for (func.blocks.items, 0..) |*b, bid| {
        for (b.instructions.items, 0..) |inst, idx| {
            if (bid == join_block and idx == slot_a.get_inst_idx) continue;
            if (inst.dest == d_a) return false;
            if (inst.op == .parallel_copy) {
                for (inst.op.parallel_copy) |pair| {
                    if (pair.dst == d_a) return false;
                }
            }
        }
    }

    const nblocks = func.blocks.items.len;
    const visited = try allocator.alloc(bool, nblocks);
    defer allocator.free(visited);
    @memset(visited, false);

    var worklist: std.ArrayListUnmanaged(ir.BlockId) = .empty;
    defer worklist.deinit(allocator);

    const enqueueIfNotJoin = struct {
        fn call(
            target: ir.BlockId,
            join: ir.BlockId,
            dom_tree: *const analysis.DomTree,
            vis: []bool,
            wl: *std.ArrayListUnmanaged(ir.BlockId),
            alloc: std.mem.Allocator,
        ) !void {
            if (target == join or target >= vis.len or !dom_tree.dominates(join, target)) return;
            if (!vis[target]) {
                vis[target] = true;
                try wl.append(alloc, target);
            }
        }
    }.call;

    const back_term_idx = findTerminatorIndex(&func.blocks.items[back_p]);
    if (back_term_idx >= func.blocks.items[back_p].instructions.items.len) return false;
    const back_term = func.blocks.items[back_p].instructions.items[back_term_idx];
    switch (back_term.op) {
        .br => |target| try enqueueIfNotJoin(target, join_block, dom, visited, &worklist, allocator),
        .br_if => |bi| {
            try enqueueIfNotJoin(bi.then_block, join_block, dom, visited, &worklist, allocator);
            try enqueueIfNotJoin(bi.else_block, join_block, dom, visited, &worklist, allocator);
        },
        .br_table => |bt| {
            for (bt.targets) |t| try enqueueIfNotJoin(t, join_block, dom, visited, &worklist, allocator);
            try enqueueIfNotJoin(bt.default, join_block, dom, visited, &worklist, allocator);
        },
        else => {},
    }
    if (worklist.items.len == 0) return false;

    while (worklist.pop()) |b| {
        const term_idx = findTerminatorIndex(&func.blocks.items[b]);
        if (term_idx >= func.blocks.items[b].instructions.items.len) continue;
        const term = func.blocks.items[b].instructions.items[term_idx];
        switch (term.op) {
            .br => |target| try enqueueIfNotJoin(target, join_block, dom, visited, &worklist, allocator),
            .br_if => |bi| {
                try enqueueIfNotJoin(bi.then_block, join_block, dom, visited, &worklist, allocator);
                try enqueueIfNotJoin(bi.else_block, join_block, dom, visited, &worklist, allocator);
            },
            .br_table => |bt| {
                for (bt.targets) |t| try enqueueIfNotJoin(t, join_block, dom, visited, &worklist, allocator);
                try enqueueIfNotJoin(bt.default, join_block, dom, visited, &worklist, allocator);
            },
            else => {},
        }
    }

    if (visited[back_p]) return false;

    const Probe = struct {
        target: ir.VReg,
        found: *bool,
        fn check(self: @This(), v: ir.VReg) void {
            if (v == self.target) self.found.* = true;
        }
    };

    var any_visited_use = false;
    for (func.blocks.items, 0..) |*block, bid| {
        if (!visited[bid]) continue;
        var block_uses = false;
        for (block.instructions.items) |inst| {
            verifier.forEachOperand(inst, Probe{ .target = d_a, .found = &block_uses }, Probe.check);
            if (block_uses) break;
        }
        if (block_uses) {
            any_visited_use = true;
            if (!dom.dominates(back_p, @intCast(bid))) return false;
        }
    }
    if (!any_visited_use) return false;

    const back_insts = func.blocks.items[back_p].instructions.items;
    outer: for (info, 0..) |slot_b, k_b| {
        if (k_b == k_a or !slot_b.eligible) continue;
        if (slot_b.join_block != join_block or slot_b.ty != slot_a.ty) continue;

        const synth_b: u32 = synth_start + @as(u32, @intCast(k_b));
        const d_b = slot_b.dest;

        for (join_preds) |p| {
            var has_set = false;
            for (func.blocks.items[p].instructions.items) |inst| {
                if (inst.op == .local_set and inst.op.local_set.idx == synth_b) {
                    has_set = true;
                    break;
                }
            }
            if (!has_set) continue :outer;
        }

        var last_set_val: ?ir.VReg = null;
        for (back_insts) |inst| {
            if (inst.op == .local_set and inst.op.local_set.idx == synth_b) {
                last_set_val = inst.op.local_set.val;
            }
        }
        if (last_set_val == null or last_set_val.? != d_a) continue;

        for (func.blocks.items, 0..) |*block, bid| {
            if (!visited[bid]) continue;
            for (block.instructions.items) |inst| {
                var used_b = false;
                verifier.forEachOperand(inst, Probe{ .target = d_b, .found = &used_b }, Probe.check);
                if (used_b) continue :outer;
                if (inst.dest == d_b) continue :outer;
                switch (inst.op) {
                    .local_get => |lg| if (lg == synth_b) continue :outer,
                    .local_set => |ls| if (ls.idx == synth_b) continue :outer,
                    .parallel_copy => |pairs| {
                        for (pairs) |pair| {
                            if (pair.dst == d_b) continue :outer;
                        }
                    },
                    else => {},
                }
            }
        }

        for (func.blocks.items, 0..) |*block, bid| {
            if (!visited[bid]) continue;
            for (block.instructions.items) |*inst| {
                replaceInInst(inst, d_a, d_b);
            }
        }
        return true;
    }

    return false;
}

/// By block: whether each predecessor sets all of its eligible phi locals.
fn blocksWithAllPhisSet(
    func: *const ir.IrFunction,
    preds: *const analysis.BlockLists,
    info: []const SynthPhiSlotInfo,
    synth_start: u32,
    allocator: std.mem.Allocator,
) ![]bool {
    var successors = try analysis.buildSuccessors(func, allocator);
    defer successors.deinit();
    const nblocks = func.blocks.items.len;
    // Blocks count from one here. By block: the last one found to lead to it.
    const reached_from = try allocator.alloc(usize, nblocks);
    defer allocator.free(reached_from);
    @memset(reached_from, 0);
    // By phi local: how many predecessors set it, and the last of them.
    const Setters = struct { count: usize = 0, last: usize = 0 };
    const setters = try allocator.alloc(Setters, info.len);
    defer allocator.free(setters);
    @memset(setters, .{});
    for (func.blocks.items, 1..) |block, b| {
        for (successors.get(@intCast(b - 1)) orelse &.{}) |s| {
            if (s < nblocks) reached_from[s] = b;
        }
        for (block.instructions.items) |inst| {
            if (inst.op != .local_set or inst.op.local_set.idx < synth_start) continue;
            const k = inst.op.local_set.idx - synth_start;
            if (k >= info.len or setters[k].last == b or reached_from[info[k].join_block] != b) continue;
            setters[k] = .{ .count = setters[k].count + 1, .last = b };
        }
    }
    const result = try allocator.alloc(bool, nblocks);
    for (result, 0..) |*r, b| r.* = if (preds.get(@intCast(b))) |p| p.len > 0 else false;
    for (info, setters) |slot, s| {
        if (!slot.eligible) continue;
        const block_preds = preds.get(slot.join_block) orelse continue;
        if (s.count != block_preds.len) result[slot.join_block] = false;
    }
    return result;
}

/// `pairs` are copied right before `term`. When `term` reads a phi that they
/// overwrite, as in `while (i--)`, it needs the value from before the copy:
/// save that in the same simultaneous copy and read it from there.
fn saveTerminatorOperands(
    func: *ir.IrFunction,
    term: *ir.Inst,
    pairs: *std.ArrayListUnmanaged(ir.Inst.ParallelCopy),
    allocator: std.mem.Allocator,
) !void {
    const Probe = struct {
        target: ir.VReg,
        found: *bool,
        fn check(self: @This(), v: ir.VReg) void {
            if (v == self.target) self.found.* = true;
        }
    };
    for (0..pairs.items.len) |i| {
        const pair = pairs.items[i];
        var read = false;
        verifier.forEachOperand(term.*, Probe{ .target = pair.dst, .found = &read }, Probe.check);
        if (!read or pair.src == pair.dst) continue;
        const saved = func.newVReg();
        try pairs.append(allocator, .{ .dst = saved, .src = pair.dst, .ty = pair.ty });
        replaceInInst(term, pair.dst, saved);
    }
}

pub fn coalescePhiLocalsToParallelCopy(func: *ir.IrFunction, target: TargetArch, allocator: std.mem.Allocator) !bool {
    const synth_start = func.phi_synth_local_start orelse return false;
    const synth_end = func.phi_synth_local_end orelse return false;
    if (synth_start >= synth_end) return false;

    const synth_count = synth_end - synth_start;

    // For each synth idx, find the single `local_get` (at the join) and
    // record its dest vreg + type + home block. After
    // `lowerPhisToLocals` these are unique per synth; we conservatively
    // bail on synths that no longer match the canonical fingerprint
    // (e.g. a downstream pass duplicated or eliminated the local_get).
    var info = try allocator.alloc(SynthPhiSlotInfo, synth_count);
    defer allocator.free(info);
    for (info) |*it| it.* = .{
        .join_block = 0,
        .get_inst_idx = 0,
        .dest = 0,
        .ty = .void,
        .seen_count = 0,
        .eligible = false,
    };

    for (func.blocks.items, 0..) |*block, bid_us| {
        for (block.instructions.items, 0..) |inst, ii| {
            if (inst.op != .local_get) continue;
            const idx = inst.op.local_get;
            if (idx < synth_start or idx >= synth_end) continue;
            const slot = &info[idx - synth_start];
            slot.seen_count +|= 1;
            if (slot.seen_count > 1) {
                slot.eligible = false;
                continue;
            }
            const dest = inst.dest orelse continue;
            switch (inst.type) {
                .i32, .i64, .f32, .f64 => {},
                // The AArch64 backend has no parallel copy of vectors.
                .v128 => if (target != .x86_64) continue,
                else => continue,
            }
            slot.join_block = @intCast(bid_us);
            slot.get_inst_idx = ii;
            slot.dest = dest;
            slot.ty = inst.type;
            slot.eligible = true;
        }
    }

    // Before anything looks at the control flow: what the copies of a switch
    // can overwrite depends on whether they are on its edges.
    const joins = try allocator.alloc(?ir.BlockId, synth_count);
    defer allocator.free(joins);
    for (joins, info) |*join, it| join.* = if (it.eligible) it.join_block else null;
    var changed = try switch_copies.splitEdges(func, synth_start, joins, allocator);

    // #820 lost-copy guard: drop any synth whose phi-destination is read
    // outside the loop whose latch would receive a back-edge parallel_copy.
    // Coalescing such a synth makes the latch copy clobber a value the
    // out-of-loop use still needs (CoreMark mergesort infinite loop).
    var have_eligible = false;
    for (info) |it| {
        if (it.eligible) {
            have_eligible = true;
            break;
        }
    }

    if (have_eligible) {
        var dom = try analysis.computeDominators(func, allocator);
        defer dom.deinit();
        var preds = try analysis.buildPredecessors(func, allocator);
        defer preds.deinit();
        const lost_copy_failed = try allocator.alloc(bool, synth_count);
        defer allocator.free(lost_copy_failed);
        @memset(lost_copy_failed, false);

        var lost_copies = try LostCopies.init(func, &dom, &preds, allocator);
        defer lost_copies.deinit();
        for (info, 0..) |*it, k| {
            if (!it.eligible) continue;
            if (try lost_copies.unsafe(it.join_block, it.dest)) {
                it.eligible = false;
                lost_copy_failed[k] = true;
            }
        }
        for (info, 0..) |*it, k| {
            if (!lost_copy_failed[k]) continue;
            if (try tryRescueLostCopyViaSibling(func, &dom, &preds, info, synth_start, k, allocator)) {
                it.eligible = true;
                changed = true;
            }
        }

        var still_eligible = false;
        for (info) |it| {
            if (it.eligible) {
                still_eligible = true;
                break;
            }
        }
        if (still_eligible) {
            const loop_depths = try analysis.loopDepthByBlockForFunc(func, allocator);
            defer allocator.free(loop_depths);
            const orig_nblocks = func.blocks.items.len;
            const valid_split_target = try blocksWithAllPhisSet(func, &preds, info, synth_start, allocator);
            defer allocator.free(valid_split_target);
            for (0..orig_nblocks) |pred_bid_us| {
                const pred_bid: ir.BlockId = @intCast(pred_bid_us);
                const term_idx = findTerminatorIndex(&func.blocks.items[pred_bid]);
                if (term_idx >= func.blocks.items[pred_bid].instructions.items.len) continue;
                const term = func.blocks.items[pred_bid].instructions.items[term_idx];
                const bi = switch (term.op) {
                    .br_if => |b| b,
                    else => continue,
                };
                if (bi.then_block == bi.else_block) continue;

                var maybe_target_bid: ?ir.BlockId = null;
                var all_same_target = true;
                for (func.blocks.items[pred_bid].instructions.items[0..term_idx]) |inst| {
                    if (inst.op == .local_set) {
                        const ls = inst.op.local_set;
                        if (ls.idx >= synth_start and ls.idx < synth_end) {
                            const slot = info[ls.idx - synth_start];
                            if (slot.eligible) {
                                if (maybe_target_bid) |t| {
                                    if (t != slot.join_block) {
                                        all_same_target = false;
                                        break;
                                    }
                                } else {
                                    maybe_target_bid = slot.join_block;
                                }
                            }
                        }
                    }
                }
                if (!all_same_target) continue;
                const target_bid = maybe_target_bid orelse continue;
                if (target_bid != bi.then_block and target_bid != bi.else_block) continue;
                const other_bid = if (target_bid == bi.then_block) bi.else_block else bi.then_block;
                if (target_bid >= orig_nblocks or other_bid >= orig_nblocks) continue;

                if (valid_split_target[target_bid] and
                    loop_depths[pred_bid] > loop_depths[target_bid] and
                    !dom.dominates(target_bid, pred_bid) and
                    loop_depths[other_bid] >= loop_depths[pred_bid])
                {
                    const tramp_bid = try func.newBlock();
                    const insts = &func.blocks.items[pred_bid].instructions;
                    var kept: usize = 0;
                    for (insts.items) |inst| {
                        if (inst.op == .local_set) {
                            const ls = inst.op.local_set;
                            if (ls.idx >= synth_start and ls.idx < synth_end and info[ls.idx - synth_start].eligible) {
                                try func.blocks.items[tramp_bid].append(inst);
                                continue;
                            }
                        }
                        insts.items[kept] = inst;
                        kept += 1;
                    }
                    insts.shrinkRetainingCapacity(kept);
                    try func.blocks.items[tramp_bid].append(.{ .op = .{ .br = target_bid } });
                    const new_term_idx = findTerminatorIndex(&func.blocks.items[pred_bid]);
                    switch (func.blocks.items[pred_bid].instructions.items[new_term_idx].op) {
                        .br_if => |*br_if_ptr| {
                            if (target_bid == bi.then_block) {
                                br_if_ptr.then_block = tramp_bid;
                            } else {
                                br_if_ptr.else_block = tramp_bid;
                            }
                        },
                        else => unreachable,
                    }
                    changed = true;
                }
            }
        }
    }

    // Walk every block; for each, gather (dst, src, ty) tuples from
    // `local_set <synth>, val` instructions whose synth is eligible.
    // Remove those local_sets and insert one `parallel_copy` before the
    // terminator. Also remove the join-side local_get for eligible synths.

    var pair_buf: std.ArrayListUnmanaged(ir.Inst.ParallelCopy) = .empty;
    defer pair_buf.deinit(allocator);

    for (func.blocks.items) |*block| {
        pair_buf.clearRetainingCapacity();

        var kept: usize = 0;
        for (block.instructions.items) |inst| {
            const idx = switch (inst.op) {
                .local_set => |ls| ls.idx,
                .local_get => |idx| idx,
                else => synth_end,
            };
            if (idx >= synth_start and idx < synth_end and info[idx - synth_start].eligible) {
                const slot = &info[idx - synth_start];
                if (inst.op == .local_set) try pair_buf.append(allocator, .{
                    .dst = slot.dest,
                    .src = inst.op.local_set.val,
                    .ty = slot.ty,
                });
                changed = true;
                continue;
            }
            block.instructions.items[kept] = inst;
            kept += 1;
        }
        block.instructions.shrinkRetainingCapacity(kept);

        if (pair_buf.items.len > 0) {
            const term_idx = findTerminatorIndex(block);
            if (term_idx < block.instructions.items.len)
                try saveTerminatorOperands(func, &block.instructions.items[term_idx], &pair_buf, allocator);
            const owned = try func.allocator.dupe(ir.Inst.ParallelCopy, pair_buf.items);
            try block.instructions.insert(func.allocator, term_idx, .{
                .op = .{ .parallel_copy = owned },
            });
        }
    }

    if (changed) {
        try sinkSingleUseAluToParallelCopy(func, allocator);
    }

    return changed;
}

fn isSinkablePureAlu(op: ir.Inst.Op) bool {
    return switch (op) {
        .add,
        .sub,
        .@"and",
        .@"or",
        .xor,
        .shl,
        .shr_s,
        .shr_u,
        .rotl,
        .rotr,
        .eq,
        .ne,
        .lt_s,
        .lt_u,
        .gt_s,
        .gt_u,
        .le_s,
        .le_u,
        .ge_s,
        .ge_u,
        .eqz,
        => true,
        else => false,
    };
}

fn instDefinesVReg(inst: ir.Inst, v: ir.VReg) bool {
    if (inst.dest) |d| {
        if (d == v) return true;
    }
    if (inst.op == .parallel_copy) {
        for (inst.op.parallel_copy) |p| {
            if (p.dst == v) return true;
        }
    }
    return false;
}

/// Sink single-use pure scalar ALU instructions whose sole consumer in the
/// function is a `.parallel_copy` pair `p.dst <- p.src` to immediately precede
/// that `.parallel_copy` (both intra-block and from a single CFG predecessor
/// block `A` into `B`). Placing `p.src`'s definition after earlier reads of
/// `p.dst` in `B` allows `p.dst` and `p.src` to coalesce without overlapping.
fn sinkSingleUseAluToParallelCopy(func: *ir.IrFunction, allocator: std.mem.Allocator) !void {
    const nb = func.blocks.items.len;
    if (nb == 0) return;

    var use_counts = try buildVRegUseCounts(func, allocator);
    defer use_counts.deinit();

    const pred_count = try allocator.alloc(u32, nb);
    defer allocator.free(pred_count);
    @memset(pred_count, 0);
    const single_pred = try allocator.alloc(ir.BlockId, nb);
    defer allocator.free(single_pred);
    @memset(single_pred, 0);

    const noteEdge = struct {
        fn f(pc: []u32, sp: []ir.BlockId, from: ir.BlockId, to: ir.BlockId) void {
            if (to >= pc.len) return;
            if (pc[to] == 0) {
                pc[to] = 1;
                sp[to] = from;
            } else if (sp[to] != from) {
                pc[to] += 1;
            }
        }
    }.f;

    for (func.blocks.items, 0..) |blk, bi| {
        const from: ir.BlockId = @intCast(bi);
        for (blk.instructions.items) |inst| {
            switch (inst.op) {
                .br => |t| noteEdge(pred_count, single_pred, from, t),
                .br_if => |br| {
                    noteEdge(pred_count, single_pred, from, br.then_block);
                    noteEdge(pred_count, single_pred, from, br.else_block);
                },
                .br_table => |bt| {
                    for (bt.targets) |t| noteEdge(pred_count, single_pred, from, t);
                    noteEdge(pred_count, single_pred, from, bt.default);
                },
                .try_table_begin => |tt| {
                    for (tt.clauses) |c| noteEdge(pred_count, single_pred, from, c.handler);
                },
                else => {},
            }
        }
    }

    var const_vals = VRegMap(i64).initHint(allocator, func.next_vreg);
    defer const_vals.deinit();
    for (func.blocks.items) |blk| {
        for (blk.instructions.items) |inst| {
            if (inst.dest) |d| {
                switch (inst.op) {
                    .iconst_32 => |v| try const_vals.put(d, v),
                    .iconst_64 => |v| try const_vals.put(d, v),
                    else => {},
                }
            }
        }
    }

    var liveness_opt: ?analysis.Liveness = null;
    defer if (liveness_opt) |*lv| lv.deinit();

    for (0..nb) |b_idx| {
        var copy_idx_opt: ?usize = null;
        for (func.blocks.items[b_idx].instructions.items, 0..) |inst, ii| {
            if (inst.op == .parallel_copy) {
                copy_idx_opt = ii;
                break;
            }
        }
        var copy_idx = copy_idx_opt orelse continue;
        const pairs = func.blocks.items[b_idx].instructions.items[copy_idx].op.parallel_copy;

        for (pairs) |p| {
            if (p.dst == p.src) continue;
            var p_src_uses = use_counts.get(p.src) orelse 0;
            if (p_src_uses == 2 and b_idx != 0 and pred_count[b_idx] == 1) blk_comp: {
                const a_idx: usize = @intCast(single_pred[b_idx]);
                if (a_idx == b_idx) break :blk_comp;
                const a_insts = func.blocks.items[a_idx].instructions.items;
                if (a_insts.len == 0) break :blk_comp;
                const a_term = a_insts[a_insts.len - 1];
                const a_bi = switch (a_term.op) {
                    .br_if => |bi| bi,
                    else => break :blk_comp,
                };
                const j_bid: ir.BlockId = if (a_bi.then_block == @as(ir.BlockId, @intCast(b_idx)))
                    a_bi.else_block
                else if (a_bi.else_block == @as(ir.BlockId, @intCast(b_idx)))
                    a_bi.then_block
                else
                    break :blk_comp;

                const b_insts = func.blocks.items[b_idx].instructions.items;
                if (b_insts.len == 0) break :blk_comp;
                const b_term = b_insts[b_insts.len - 1];
                const b_bi = switch (b_term.op) {
                    .br_if => |bi| bi,
                    else => break :blk_comp,
                };
                var maybe_s_bid: ?ir.BlockId = null;
                for ([_]ir.BlockId{ b_bi.then_block, b_bi.else_block }) |cand_s| {
                    if (cand_s < nb and pred_count[cand_s] == 1 and single_pred[cand_s] == @as(ir.BlockId, @intCast(b_idx))) {
                        const s_insts = func.blocks.items[cand_s].instructions.items;
                        if (s_insts.len == 1 and s_insts[0].op == .br and s_insts[0].op.br == j_bid) {
                            maybe_s_bid = cand_s;
                            break;
                        }
                    }
                }
                const s_bid = maybe_s_bid orelse break :blk_comp;
                if (pred_count[j_bid] != 2) break :blk_comp;
                const j_insts = func.blocks.items[j_bid].instructions.items;
                const e_bid: ir.BlockId = if (j_insts.len == 1 and j_insts[0].op == .br and pred_count[j_insts[0].op.br] == 1 and single_pred[j_insts[0].op.br] == j_bid)
                    j_insts[0].op.br
                else
                    j_bid;

                var pred_def_opt: ?usize = null;
                for (a_insts, 0..) |inst, ii| {
                    if (inst.dest == p.src) {
                        pred_def_opt = ii;
                        break;
                    }
                }
                const def_idx = pred_def_opt orelse break :blk_comp;
                const def_inst = a_insts[def_idx];
                if (def_inst.type != .i32 and def_inst.type != .i64) break :blk_comp;
                const delta1: i64 = switch (def_inst.op) {
                    .add => |bin| if (bin.lhs == p.dst) (const_vals.get(bin.rhs) orelse break :blk_comp) else break :blk_comp,
                    .sub => |bin| if (bin.lhs == p.dst) (0 -% (const_vals.get(bin.rhs) orelse break :blk_comp)) else break :blk_comp,
                    else => break :blk_comp,
                };

                const e_insts = func.blocks.items[e_bid].instructions.items;
                var u_idx_opt: ?usize = null;
                var e_copy_idx_opt: ?usize = null;
                for (e_insts, 0..) |inst, ii| {
                    if (inst.op == .parallel_copy) e_copy_idx_opt = ii;
                    switch (inst.op) {
                        .add => |bin| if (bin.lhs == p.src) {
                            u_idx_opt = ii;
                        },
                        .sub => |bin| if (bin.lhs == p.src) {
                            u_idx_opt = ii;
                        },
                        else => {},
                    }
                }
                const u_idx = u_idx_opt orelse break :blk_comp;
                const e_copy_idx = e_copy_idx_opt orelse break :blk_comp;
                if (u_idx >= e_copy_idx) break :blk_comp;
                const u_inst = e_insts[u_idx];
                const u_dest = u_inst.dest orelse break :blk_comp;
                if (u_inst.type != def_inst.type or (use_counts.get(u_dest) orelse 0) != 1) break :blk_comp;
                const u_rhs = switch (u_inst.op) {
                    .add => |bin| bin.rhs,
                    .sub => |bin| bin.rhs,
                    else => unreachable,
                };
                const c2 = const_vals.get(u_rhs) orelse break :blk_comp;
                const delta2: i64 = if (u_inst.op == .add) c2 else 0 -% c2;
                const type_mask: u64 = if (def_inst.type == .i32) 0xFFFF_FFFF else ~@as(u64, 0);
                if (((@as(u64, @bitCast(delta1)) +% @as(u64, @bitCast(delta2))) & type_mask) != 0) break :blk_comp;

                var u_in_e_copy = false;
                for (e_insts[e_copy_idx].op.parallel_copy) |ep| {
                    if (ep.src == u_dest) u_in_e_copy = true;
                    if (ep.dst == p.dst or ep.src == p.dst) {
                        u_in_e_copy = false;
                        break;
                    }
                }
                if (!u_in_e_copy) break :blk_comp;

                if (liveness_opt == null) {
                    liveness_opt = try analysis.computeLiveness(func, allocator);
                }
                const lv = &liveness_opt.?;
                if (lv.get(s_bid).?.live_in.contains(p.dst) or
                    lv.get(j_bid).?.live_in.contains(p.dst) or
                    lv.get(e_bid).?.live_in.contains(p.dst) or
                    lv.get(e_bid).?.live_out.contains(p.dst))
                {
                    break :blk_comp;
                }

                const def_ops = getUsedVRegs(def_inst);
                for (a_insts[(def_idx + 1)..]) |later_a| {
                    for (def_ops.slice()) |op_v| {
                        if (instDefinesVReg(later_a, op_v)) break :blk_comp;
                    }
                }
                for (b_insts[0..copy_idx]) |early_b| {
                    if (early_b.dest == p.src) break :blk_comp;
                    for (def_ops.slice()) |op_v| {
                        if (instDefinesVReg(early_b, op_v)) break :blk_comp;
                    }
                }
                var src_count_in_b_copy: usize = 0;
                for (pairs) |bp| {
                    if (bp.dst == p.src) break :blk_comp;
                    if (bp.src == p.src) src_count_in_b_copy += 1;
                }
                if (src_count_in_b_copy != 1) break :blk_comp;

                var const_in_e_opt: ?usize = null;
                for (e_insts[0..u_idx], 0..) |inst, ii| {
                    if (inst.dest == u_rhs) {
                        const_in_e_opt = ii;
                        break;
                    }
                }
                if (const_in_e_opt) |ci| {
                    if ((use_counts.get(u_rhs) orelse 0) != 1) break :blk_comp;
                    const c_inst = func.blocks.items[e_bid].instructions.orderedRemove(ci);
                    try func.blocks.items[s_bid].instructions.insert(
                        func.allocator,
                        func.blocks.items[s_bid].instructions.items.len - 1,
                        c_inst,
                    );
                } else {
                    break :blk_comp;
                }

                // Re-locate `u_idx` and `e_copy_idx` after removing `const_in_e_opt`.
                const adj_u_idx = u_idx - 1;
                const adj_e_copy_idx = e_copy_idx - 1;
                var moved_u = func.blocks.items[e_bid].instructions.orderedRemove(adj_u_idx);
                switch (moved_u.op) {
                    .add => |*bin| bin.lhs = p.dst,
                    .sub => |*bin| bin.lhs = p.dst,
                    else => unreachable,
                }
                const s_term_pos = func.blocks.items[s_bid].instructions.items.len - 1;
                try func.blocks.items[s_bid].instructions.insert(func.allocator, s_term_pos, moved_u);
                const s_pc = try func.allocator.alloc(ir.Inst.ParallelCopy, 1);
                s_pc[0] = .{ .dst = p.dst, .src = u_dest, .ty = p.ty };
                try func.blocks.items[s_bid].instructions.insert(func.allocator, s_term_pos + 1, .{
                    .op = .{ .parallel_copy = s_pc },
                });

                const old_e_pc = func.blocks.items[e_bid].instructions.items[adj_e_copy_idx - 1].op.parallel_copy;
                const new_e_pc = try func.allocator.dupe(ir.Inst.ParallelCopy, old_e_pc);
                for (new_e_pc) |*ep| {
                    if (ep.src == u_dest) ep.src = p.dst;
                }
                func.allocator.free(old_e_pc);
                func.blocks.items[e_bid].instructions.items[adj_e_copy_idx - 1].op = .{ .parallel_copy = new_e_pc };
                try use_counts.put(p.src, 1);
                p_src_uses = 1;
                if (liveness_opt) |*lv_stale| {
                    lv_stale.deinit();
                    liveness_opt = null;
                }
            }
            if (p_src_uses != 1) continue;

            // 1. Check intra-block definition of `p.src` in `b_idx` before `copy_idx`.
            var same_def_opt: ?usize = null;
            for (func.blocks.items[b_idx].instructions.items[0..copy_idx], 0..) |inst, ii| {
                if (inst.dest == p.src) {
                    same_def_opt = ii;
                    break;
                }
            }
            if (same_def_opt) |def_idx| {
                const def_inst = func.blocks.items[b_idx].instructions.items[def_idx];
                const insert_idx = findSinkInsertIdxBeforeParallelCopy(
                    func.blocks.items[b_idx].instructions.items,
                    copy_idx,
                    def_inst,
                );
                if (isSinkablePureAlu(def_inst.op) and def_idx + 1 < insert_idx) {
                    const ops = getUsedVRegs(def_inst);
                    var operand_redefined = false;
                    for (func.blocks.items[b_idx].instructions.items[(def_idx + 1)..insert_idx]) |later_inst| {
                        for (ops.slice()) |op_v| {
                            if (instDefinesVReg(later_inst, op_v)) {
                                operand_redefined = true;
                                break;
                            }
                        }
                        if (operand_redefined) break;
                    }
                    if (!operand_redefined) {
                        const moved = func.blocks.items[b_idx].instructions.orderedRemove(def_idx);
                        try func.blocks.items[b_idx].instructions.insert(func.allocator, insert_idx - 1, moved);
                    }
                }
                continue;
            }

            // 2. Check cross-block definition of `p.src` in single predecessor `a_idx`.
            if (b_idx == 0 or pred_count[b_idx] != 1) continue;
            const a_idx: usize = @intCast(single_pred[b_idx]);
            if (a_idx == b_idx) continue;

            var pred_def_opt: ?usize = null;
            for (func.blocks.items[a_idx].instructions.items, 0..) |inst, ii| {
                if (inst.dest == p.src) {
                    pred_def_opt = ii;
                    break;
                }
            }
            const def_idx = pred_def_opt orelse continue;
            const def_inst = func.blocks.items[a_idx].instructions.items[def_idx];
            if (!isSinkablePureAlu(def_inst.op)) continue;

            const insert_idx = findSinkInsertIdxBeforeParallelCopy(
                func.blocks.items[b_idx].instructions.items,
                copy_idx,
                def_inst,
            );
            const ops = getUsedVRegs(def_inst);
            var operand_redefined = false;
            for (func.blocks.items[a_idx].instructions.items[(def_idx + 1)..]) |later_a| {
                for (ops.slice()) |op_v| {
                    if (instDefinesVReg(later_a, op_v)) {
                        operand_redefined = true;
                        break;
                    }
                }
                if (operand_redefined) break;
            }
            if (!operand_redefined) {
                for (func.blocks.items[b_idx].instructions.items[0..insert_idx]) |early_b| {
                    for (ops.slice()) |op_v| {
                        if (instDefinesVReg(early_b, op_v)) {
                            operand_redefined = true;
                            break;
                        }
                    }
                    if (operand_redefined) break;
                }
            }
            if (!operand_redefined) {
                const moved = func.blocks.items[a_idx].instructions.orderedRemove(def_idx);
                try func.blocks.items[b_idx].instructions.insert(func.allocator, insert_idx, moved);
                copy_idx += 1;
            }
        }
    }
}

fn isBrIfFusableCmpOp(op: ir.Inst.Op) bool {
    return switch (op) {
        .eq,
        .ne,
        .lt_s,
        .lt_u,
        .gt_s,
        .gt_u,
        .le_s,
        .le_u,
        .ge_s,
        .ge_u,
        .eqz,
        .f_eq,
        .f_ne,
        .f_lt,
        .f_gt,
        .f_le,
        .f_ge,
        .@"and",
        => true,
        else => false,
    };
}

fn findSinkInsertIdxBeforeParallelCopy(b_insts: []const ir.Inst, copy_idx: usize, moved: ir.Inst) usize {
    if (b_insts.len == 0 or copy_idx == 0) return copy_idx;
    const term = b_insts[b_insts.len - 1];
    const br_cond = switch (term.op) {
        .br_if => |bi| bi.cond,
        else => return copy_idx,
    };

    var k: usize = copy_idx;
    var cmp_idx_opt: ?usize = null;
    while (k > 0) {
        k -= 1;
        const cand = b_insts[k];
        if (cand.dest == br_cond) {
            if (isBrIfFusableCmpOp(cand.op)) {
                cmp_idx_opt = k;
            }
            break;
        }
        switch (cand.op) {
            .iconst_32, .iconst_64 => continue,
            else => break,
        }
    }
    var insert_idx = cmp_idx_opt orelse return copy_idx;

    const cmp_ops = getUsedVRegs(b_insts[insert_idx]);
    while (insert_idx > 0) {
        const prev = b_insts[insert_idx - 1];
        switch (prev.op) {
            .iconst_32, .iconst_64 => {
                const pd = prev.dest orelse break;
                var feeds_cmp = false;
                for (cmp_ops.slice()) |v| {
                    if (v == pd) {
                        feeds_cmp = true;
                        break;
                    }
                }
                if (feeds_cmp) {
                    insert_idx -= 1;
                } else {
                    break;
                }
            },
            else => break,
        }
    }

    const moved_ops = getUsedVRegs(moved);
    for (b_insts[insert_idx..copy_idx]) |tail_inst| {
        for (moved_ops.slice()) |mv| {
            if (instDefinesVReg(tail_inst, mv)) return copy_idx;
        }
        if (moved.dest) |md| {
            const tail_ops = getUsedVRegs(tail_inst);
            for (tail_ops.slice()) |tv| {
                if (tv == md) return copy_idx;
            }
        }
    }
    return insert_idx;
}

// ── Tail Duplication of Small Joins ────────────────────────────────────────

/// Tail-duplicate small "join" blocks into each predecessor, eliminating an
/// extra unconditional branch on every taken edge and exposing
/// per-predecessor specialisation opportunities to downstream passes.
///
/// A candidate join block B satisfies all of:
///   - B is not the entry block (id != 0).
///   - B has >= 2 predecessors.
///   - B has <= 4 non-terminator instructions plus a terminator that is
///     `br`, `br_if`, or `ret` (multi-result returns, `br_table`, and
///     `@"unreachable"` are excluded to keep duplication bounded and avoid
///     owned-slice cloning issues).
///   - Every predecessor P ends with `br B` (we only duplicate along
///     simple unconditional edges so we don't have to rewrite a `br_if`
///     operand).
///   - B has no `phi` and no `call`/`call_indirect`/`call_ref`/
///     `call_result` instructions in its body.
///   - No VReg defined in B is used outside B. After tail duplication the
///     original B is unreachable and its defs vanish; if any successor of
///     B referenced one of B's defs, the rewrite would break SSA. In
///     practice `lowerPhisToLocals` runs first, so cross-block dataflow
///     lives in `local_get`/`local_set` and the typical CoreMark join
///     blocks satisfy this guard.
///
/// When B qualifies, each predecessor's `br B` is replaced in place by a
/// fresh copy of B's body (with renamed dests) followed by B's terminator.
/// The original B is left in the function and becomes unreachable;
/// `reorderBlocks` skips unreachable blocks during RPO, so codegen never
/// emits them. The outer `runPasses` fixpoint loop (cap 8) bounds how
/// many times this pass can re-run — in practice 1-2 invocations suffice.
pub fn tailDuplicateSmallJoins(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    return tailDuplicateSmallJoinsWithOptions(func, allocator, tail_duplication_options);
}

fn tailDuplicateSmallJoinsWithOptions(
    func: *ir.IrFunction,
    allocator: std.mem.Allocator,
    options: TailDuplicationOptions,
) !bool {
    if (func.blocks.items.len < 2) return false;

    const stats = collectPassTimingStats(func);
    if (options.skip) {
        logTailDupSkip(func, "env-skip", options, stats, null);
        return false;
    }
    if (tailDupCapExceeded(options.max_blocks, stats.blocks)) {
        logTailDupSkip(func, "max-blocks", options, stats, null);
        return false;
    }
    if (tailDupCapExceeded(options.max_instructions, stats.instructions)) {
        logTailDupSkip(func, "max-insts", options, stats, null);
        return false;
    }

    var predecessors = try analysis.buildPredecessors(func, allocator);
    defer predecessors.deinit();

    const estimate = estimateTailDuplicationWork(func, &predecessors, stats);
    if (estimate.candidate_joins == 0) return false;
    if (tailDupCapExceeded(options.max_work, estimate.total)) {
        logTailDupSkip(func, "max-work", options, stats, estimate);
        return false;
    }

    var changed = false;

    var b_id: ir.BlockId = 1;
    while (b_id < func.blocks.items.len) : (b_id += 1) {
        if (try tryAbsorbJoin(func, b_id, &predecessors, allocator)) {
            changed = true;
            // The CFG changed, so any cached successors/predecessors/dominators
            // a later pass might read are now stale. Invalidate before the
            // incremental update below so an allocation failure there cannot
            // leave a stale cache behind.
            if (analysis.currentCfgAnalysisCache()) |cache| cache.invalidate();

            // Patch the predecessor map in place rather than rebuilding the
            // entire map (an O(blocks+edges) operation, plus a full successor
            // rebuild) after every absorption. The per-absorption rebuild made
            // this pass O(joins * (blocks+edges)) and the dominant AOT
            // compile-time cost on large functions.
            try applyTailDupToPredecessors(func, b_id, &predecessors);
        }
    }

    return changed;
}

/// Incrementally update `predecessors` after `tryAbsorbJoin` duplicated join
/// `b_id` into each of its predecessors, reproducing exactly what a fresh
/// `analysis.buildPredecessors` would yield — without the O(blocks+edges)
/// rebuild that previously ran after every absorption.
///
/// Absorbing join `B` (whose predecessors all end in a plain `br B`) rewrites
/// each predecessor's terminator into a clone of `B`'s terminator. The only
/// predecessor-set changes are therefore:
///   - each distinct successor of `B` gains every former predecessor of `B`,
///     and
///   - `B` loses all of its predecessors.
///
/// `B` keeps its own (unchanged) outgoing edges and stays in `func.blocks`
/// until a later `scrubUnreachableBlocks`, so it remains a predecessor of its
/// successors — matching a fresh rebuild. Because the IR verifier guarantees a
/// single terminator at the end of every block, each former predecessor's only
/// out-edge was `br B`, so appending it to a successor's list never duplicates
/// an existing entry.
fn applyTailDupToPredecessors(
    func: *const ir.IrFunction,
    b_id: ir.BlockId,
    predecessors: *analysis.BlockLists,
) !void {
    const cloned_preds = predecessors.get(b_id) orelse return;
    if (cloned_preds.len == 0) return;

    const b = &func.blocks.items[b_id];
    const term = b.instructions.items[b.instructions.items.len - 1];

    // An absorbable join always ends in a single br / br_if / ret terminator,
    // so it has at most two distinct successors to fix up.
    var succ_buf: [2]ir.BlockId = undefined;
    var succ_len: usize = 0;
    switch (term.op) {
        .br => |tgt| {
            succ_buf[0] = tgt;
            succ_len = 1;
        },
        .br_if => |bi| {
            succ_buf[0] = bi.then_block;
            succ_len = 1;
            if (bi.else_block != bi.then_block) {
                succ_buf[1] = bi.else_block;
                succ_len = 2;
            }
        },
        else => {}, // ret: no successors
    }

    // `B` is never its own successor (self-loop joins are rejected by
    // `tryAbsorbJoin`), so `cloned_preds` stays valid throughout.
    for (succ_buf[0..succ_len]) |s_id| {
        const old = predecessors.get(s_id) orelse continue;
        try predecessors.set(s_id, &.{ old, cloned_preds });
    }
    try predecessors.set(b_id, &.{});
}

const TailDupWorkEstimate = struct {
    candidate_joins: usize = 0,
    predecessor_edges: usize = 0,
    external_use_scans: usize = 0,
    cloned_instructions: usize = 0,
    cfg_rebuild_work: usize = 0,
    total: usize = 0,

    fn addWork(self: *TailDupWorkEstimate, amount: usize) void {
        self.total = saturatingAddUsize(self.total, amount);
    }
};

fn tailDupCapExceeded(limit: usize, value: usize) bool {
    return limit != 0 and value > limit;
}

fn saturatingAddUsize(a: usize, b: usize) usize {
    const max = std.math.maxInt(usize);
    return if (max - a < b) max else a + b;
}

fn saturatingMulUsize(a: usize, b: usize) usize {
    if (a == 0 or b == 0) return 0;
    const max = std.math.maxInt(usize);
    return if (a > max / b) max else a * b;
}

fn logTailDupSkip(
    func: *const ir.IrFunction,
    reason: []const u8,
    options: TailDuplicationOptions,
    stats: PassTimingStats,
    estimate: ?TailDupWorkEstimate,
) void {
    if (@import("../../config.zig").unikraft_jit or !options.log) return;
    const func_name = func.name orelse "-";
    if (estimate) |e| {
        std.debug.print(
            "[aot-tail-dup] skip reason={s} func_name={s} blocks={d} insts={d} max_blocks={d} max_insts={d} max_work={d} candidates={d} pred_edges={d} ext_scans={d} cloned_insts={d} rebuild_work={d} work={d}\n",
            .{
                reason,
                func_name,
                stats.blocks,
                stats.instructions,
                options.max_blocks,
                options.max_instructions,
                options.max_work,
                e.candidate_joins,
                e.predecessor_edges,
                e.external_use_scans,
                e.cloned_instructions,
                e.cfg_rebuild_work,
                e.total,
            },
        );
    } else {
        std.debug.print(
            "[aot-tail-dup] skip reason={s} func_name={s} blocks={d} insts={d} max_blocks={d} max_insts={d} max_work={d}\n",
            .{
                reason,
                func_name,
                stats.blocks,
                stats.instructions,
                options.max_blocks,
                options.max_instructions,
                options.max_work,
            },
        );
    }
}

fn estimateTailDuplicationWork(
    func: *const ir.IrFunction,
    predecessors: *const analysis.BlockLists,
    stats: PassTimingStats,
) TailDupWorkEstimate {
    var out = TailDupWorkEstimate{};

    var b_id: ir.BlockId = 1;
    while (b_id < func.blocks.items.len) : (b_id += 1) {
        const candidate = estimateTailDupCandidate(func, b_id, predecessors) orelse continue;
        out.candidate_joins = saturatingAddUsize(out.candidate_joins, 1);
        out.predecessor_edges = saturatingAddUsize(out.predecessor_edges, candidate.pred_count);
        out.external_use_scans = saturatingAddUsize(out.external_use_scans, candidate.def_count);
        const cloned = saturatingMulUsize(candidate.pred_count, candidate.inst_count);
        out.cloned_instructions = saturatingAddUsize(out.cloned_instructions, cloned);
        const rebuild = saturatingAddUsize(stats.blocks, stats.instructions);
        out.cfg_rebuild_work = saturatingAddUsize(out.cfg_rebuild_work, rebuild);

        out.addWork(candidate.pred_count);
        out.addWork(saturatingMulUsize(candidate.def_count, stats.instructions));
        out.addWork(cloned);
        out.addWork(rebuild);
    }

    return out;
}

const TailDupCandidateEstimate = struct {
    pred_count: usize,
    inst_count: usize,
    def_count: usize,
};

fn estimateTailDupCandidate(
    func: *const ir.IrFunction,
    b_id: ir.BlockId,
    predecessors: *const analysis.BlockLists,
) ?TailDupCandidateEstimate {
    const b = &func.blocks.items[b_id];
    if (b.instructions.items.len == 0) return null;

    const term_idx = findTerminatorIndex(b);
    if (term_idx == b.instructions.items.len) return null;
    if (term_idx != b.instructions.items.len - 1) return null;

    const body_len = term_idx;
    if (body_len > 4) return null;

    switch (b.instructions.items[term_idx].op) {
        .br, .br_if, .ret => {},
        else => return null,
    }

    var def_count: usize = 0;
    for (b.instructions.items[0..body_len]) |inst| {
        if (inst.dest != null) def_count += 1;
        switch (inst.op) {
            .phi,
            .call,
            .call_indirect,
            .call_ref,
            .call_result,
            .br,
            .br_if,
            .br_table,
            .ret,
            .ret_multi,
            .@"unreachable",
            => return null,
            else => {},
        }
    }
    if (b.instructions.items[term_idx].dest != null) def_count += 1;

    const preds = predecessors.get(b_id) orelse return null;
    if (preds.len < 2) return null;

    for (preds) |p| {
        if (p == b_id) return null;
        if (p >= func.blocks.items.len) return null;
        const pb = &func.blocks.items[p];
        if (pb.instructions.items.len == 0) return null;
        const pterm = pb.instructions.items[pb.instructions.items.len - 1];
        switch (pterm.op) {
            .br => |tgt| if (tgt != b_id) return null,
            else => return null,
        }
    }

    return .{
        .pred_count = preds.len,
        .inst_count = b.instructions.items.len,
        .def_count = def_count,
    };
}

/// Attempt to tail-duplicate block `b_id` into each of its predecessors.
/// Returns true iff the duplication was applied.
fn tryAbsorbJoin(
    func: *ir.IrFunction,
    b_id: ir.BlockId,
    predecessors: *const analysis.BlockLists,
    allocator: std.mem.Allocator,
) !bool {
    const b = &func.blocks.items[b_id];
    if (b.instructions.items.len == 0) return false;

    const term_idx = findTerminatorIndex(b);
    if (term_idx == b.instructions.items.len) return false;
    if (term_idx != b.instructions.items.len - 1) return false;

    const body_len = term_idx;
    if (body_len > 4) return false;

    switch (b.instructions.items[term_idx].op) {
        .br, .br_if, .ret => {},
        else => return false,
    }

    for (b.instructions.items[0..body_len]) |inst| {
        switch (inst.op) {
            .phi,
            .call,
            .call_indirect,
            .call_ref,
            .call_result,
            .br,
            .br_if,
            .br_table,
            .ret,
            .ret_multi,
            .@"unreachable",
            => return false,
            else => {},
        }
    }

    const preds = predecessors.get(b_id) orelse return false;
    if (preds.len < 2) return false;

    for (preds) |p| {
        if (p == b_id) return false;
        if (p >= func.blocks.items.len) return false;
        const pb = &func.blocks.items[p];
        if (pb.instructions.items.len == 0) return false;
        const pterm = pb.instructions.items[pb.instructions.items.len - 1];
        switch (pterm.op) {
            .br => |tgt| if (tgt != b_id) return false,
            else => return false,
        }
    }

    for (b.instructions.items) |inst| {
        const dest = inst.dest orelse continue;
        if (vregHasExternalUse(func, b_id, dest)) return false;
    }

    for (preds) |p| {
        try cloneJoinIntoPred(func, p, b_id, allocator);
    }
    return true;
}

/// Is `vreg` used by any instruction in a block other than `home_block`?
fn vregHasExternalUse(
    func: *const ir.IrFunction,
    home_block: ir.BlockId,
    vreg: ir.VReg,
) bool {
    for (func.blocks.items, 0..) |block, idx| {
        if (idx == home_block) continue;
        for (block.instructions.items) |inst| {
            for (getUsedVRegs(inst).slice()) |u| {
                if (u == vreg) return true;
            }
            switch (inst.op) {
                .call => |cl| for (cl.args) |a| {
                    if (a == vreg) return true;
                },
                .call_indirect => |ci| {
                    if (ci.elem_idx == vreg) return true;
                    for (ci.args) |a| {
                        if (a == vreg) return true;
                    }
                },
                .call_ref => |cr| {
                    if (cr.func_ref == vreg) return true;
                    for (cr.args) |a| {
                        if (a == vreg) return true;
                    }
                },
                .ret_multi => |vregs| for (vregs) |v| {
                    if (v == vreg) return true;
                },
                .phi => |edges| for (edges) |e| {
                    if (e.val == vreg) return true;
                },
                .parallel_copy => |pairs| for (pairs) |pp| {
                    if (pp.src == vreg) return true;
                },
                else => {},
            }
        }
    }
    return false;
}

/// Clone block `b_id`'s body and terminator into predecessor `p_id`,
/// replacing P's tail `br b_id` with the duplicated content. Every dest
/// VReg defined in B is renamed to a fresh VReg for this copy so each
/// duplicate is independent.
fn cloneJoinIntoPred(
    func: *ir.IrFunction,
    p_id: ir.BlockId,
    b_id: ir.BlockId,
    allocator: std.mem.Allocator,
) !void {
    const b_inst_count = func.blocks.items[b_id].instructions.items.len;

    var rename = std.AutoHashMap(ir.VReg, ir.VReg).init(allocator);
    defer rename.deinit();

    var i: usize = 0;
    while (i < b_inst_count) : (i += 1) {
        const src = func.blocks.items[b_id].instructions.items[i];
        if (src.dest) |old_dest| {
            const fresh = func.newVReg();
            try rename.put(old_dest, fresh);
        }
    }

    // Drop P's terminator (`br b_id`).
    _ = func.blocks.items[p_id].instructions.pop();

    i = 0;
    while (i < b_inst_count) : (i += 1) {
        var cloned = func.blocks.items[b_id].instructions.items[i];
        var rit = rename.iterator();
        while (rit.next()) |entry| {
            replaceInInst(&cloned, entry.key_ptr.*, entry.value_ptr.*);
        }
        if (cloned.dest) |old_dest| {
            if (rename.get(old_dest)) |fresh| cloned.dest = fresh;
        }
        try func.blocks.items[p_id].instructions.append(func.allocator, cloned);
    }
}

pub fn runPasses(module: *ir.IrModule, passes: []const PassFn, allocator: std.mem.Allocator) !u32 {
    return runPassesWithOptions(module, passes, allocator, .{});
}

/// Same as `runPasses`, but accepts a `RunOptions` carrying an optional
/// `dump_hook`. The hook fires once per pass per affected function:
///
///   - After each pass in the `passes` array (per per-function fixpoint
///     iteration; `info.changed` reports whether the pass mutated the
///     function).
///   - After `promoteLocalsToSSA` and `lowerPhisToLocals` on the first
///     outer iteration (only if promote actually fired; the hook for
///     `lowerPhisToLocals` only fires when `promoteLocalsToSSA` did).
///   - Once per local function after every successful round of the
///     module-level `inlineSmallFunctions` pass. `info.func_index` is
///     the module-local index of each function dumped.
///
/// Hook errors propagate and abort the pipeline.
pub fn runPassesWithOptions(
    module: *ir.IrModule,
    passes: []const PassFn,
    allocator: std.mem.Allocator,
    opts: RunOptions,
) !u32 {
    return runPassesWithOptionsScoped(module, passes, allocator, opts, true);
}

fn verifyFunctionAfterPass(
    mode: verifier.VerifyMode,
    pass_label: []const u8,
    module_idx: u32,
    func: *ir.IrFunction,
    func_idx: u32,
    allocator: std.mem.Allocator,
) verifier.VerifyError!void {
    if (mode == .off) return;
    var timing_context = analysis.pushTimingContext(.{
        .module_idx = module_idx,
        .func_idx = func_idx,
        .phase = "verify",
        .pass_name = pass_label,
    });
    defer timing_context.deinit();
    try analysis.refreshBlockPredecessors(func, allocator);
    verifier.verifyFunction(func, func_idx, mode, allocator) catch |err| {
        verifier.last_failure.pass_name = pass_label;
        return err;
    };
}

/// Run the same per-function pipeline `runPassesWithOptions` applies on its
/// first outer iteration, but restricted to a single function. This skips the
/// module-level `inlineSmallFunctions` step entirely, making it suitable for
/// lazy/on-demand compilation of functions whose eligibility analysis has
/// already proven they cannot participate in inlining-sensitive work.
pub fn runFunctionPassesWithOptions(
    func: *ir.IrFunction,
    func_idx: u32,
    module_import_count: u32,
    passes: []const PassFn,
    allocator: std.mem.Allocator,
    opts: RunOptions,
) !u32 {
    const previous_analysis_timing = analysis.setTimingOptions(opts.analysis_timing);
    defer _ = analysis.setTimingOptions(previous_analysis_timing);
    var tail_dup_scope = pushTailDuplicationOptions(opts.tail_duplication);
    defer tail_dup_scope.deinit();

    _ = stripDeadCodeAfterFirstTerminator(func);
    var scratch = ScratchArena.init(allocator);
    defer scratch.deinit();
    return runFunctionPassPipeline(func, func_idx, module_import_count, passes, allocator, &scratch, opts, 0);
}

/// `scratch` holds each pass's temporary tables; memory owned by `func` always
/// comes from `func.allocator`.
pub fn runFunctionPassPipeline(
    func: *ir.IrFunction,
    func_idx: u32,
    module_import_count: u32,
    passes: []const PassFn,
    allocator: std.mem.Allocator,
    scratch: *ScratchArena,
    opts: RunOptions,
    outer_iter: u32,
) !u32 {
    if (opts.control) |c| try c.function(func);
    if (func.has_exception_ops) return 0;
    var total_changes: u32 = 0;
    const timing = opts.pass_timing;
    const timing_for_func = timing.functionMatches(opts.module_idx, func_idx);
    const function_start_ns = if (timing_for_func) passTimingNowNs() else 0;
    const function_start_stats = if (timing_for_func) collectPassTimingStats(func) else PassTimingStats{};
    if (timing_for_func and timing.shouldLogFunctionProgress(func_idx)) {
        printPassTiming(
            "function-start",
            module_import_count,
            opts.module_idx,
            func,
            func_idx,
            outer_iter,
            0,
            null,
            "function",
            false,
            0,
            function_start_stats,
            function_start_stats,
        );
    }

    // #761: per-function verifier suppression — skipping a pass (or capping
    // the pipeline) on a function can leave IR in a state later cleanups
    // would normalise, tripping benign structural checks. Unaffected
    // functions still verify normally so most of the module retains
    // soundness coverage during a bisect.
    const effective_verify_mode: verifier.VerifyMode =
        if (opts.bisect.affectsFunction(opts.module_idx, func_idx)) .off else opts.verify_mode;

    var cfg_cache = analysis.CfgAnalysisCache.init(allocator);
    defer cfg_cache.deinit();
    var cfg_cache_scope = analysis.pushCfgAnalysisCache(&cfg_cache);
    defer cfg_cache_scope.deinit();

    // SSA promotion: only meaningful on the first outer round. On later
    // rounds the function is already past mem2reg and any new local_set/get
    // inserted by inlining is handled by `forwardLocalGet` +
    // `deadLocalSetElimination`.
    if (outer_iter == 0 and !opts.bisect.skipsPromoteSSA(opts.module_idx, func_idx)) {
        const pass_start_ns = if (timing_for_func) passTimingNowNs() else 0;
        const pass_start_stats = if (timing_for_func) collectPassTimingStats(func) else PassTimingStats{};
        if (timing_for_func) {
            printPassTimingStart(timing, "pass-start", module_import_count, opts.module_idx, func, func_idx, outer_iter, 0, null, "promoteLocalsToSSA");
        }
        const promote_changed = blk: {
            var timing_context = analysis.pushTimingContext(.{
                .module_idx = opts.module_idx,
                .func_idx = func_idx,
                .phase = "pass",
                .pass_name = "promoteLocalsToSSA",
            });
            defer timing_context.deinit();
            break :blk try promoteLocalsToSSA(func, scratch.allocator());
        };
        scratch.reset();
        if (promote_changed) cfg_cache.invalidate();
        if (timing_for_func) {
            maybePrintPassTiming(
                timing,
                "pass",
                module_import_count,
                opts.module_idx,
                func,
                func_idx,
                outer_iter,
                0,
                null,
                "promoteLocalsToSSA",
                promote_changed,
                elapsedNsSince(pass_start_ns),
                pass_start_stats,
            );
        }
        if (promote_changed) {
            total_changes += 1;
            const verify_start_ns = if (timing_for_func) passTimingNowNs() else 0;
            const verify_start_stats = if (timing_for_func) collectPassTimingStats(func) else PassTimingStats{};
            if (timing_for_func) {
                printPassTimingStart(timing, "verify-start", module_import_count, opts.module_idx, func, func_idx, outer_iter, 0, null, "promoteLocalsToSSA");
            }
            try verifyFunctionAfterPass(effective_verify_mode, "promoteLocalsToSSA", opts.module_idx, func, func_idx, allocator);
            if (timing_for_func) {
                maybePrintPassTiming(
                    timing,
                    "verify",
                    module_import_count,
                    opts.module_idx,
                    func,
                    func_idx,
                    outer_iter,
                    0,
                    null,
                    "promoteLocalsToSSA",
                    false,
                    elapsedNsSince(verify_start_ns),
                    verify_start_stats,
                );
            }
            if (opts.dump_hook) |hook| {
                try hook.callback(hook.ctx, .{
                    .pass_name = "promoteLocalsToSSA",
                    .func = func,
                    .func_index = func_idx,
                    .changed = true,
                    .iter = 0,
                    .outer_iter = outer_iter,
                });
            }
            if (opts.phi_spill_measure) |measure| measure(func, allocator);
            if (!opts.bisect.skipsPhisToLocals(opts.module_idx, func_idx)) {
                const lower_start_ns = if (timing_for_func) passTimingNowNs() else 0;
                const lower_start_stats = if (timing_for_func) collectPassTimingStats(func) else PassTimingStats{};
                if (timing_for_func) {
                    printPassTimingStart(timing, "pass-start", module_import_count, opts.module_idx, func, func_idx, outer_iter, 0, null, "lowerPhisToLocals");
                }
                const lower_changed = blk: {
                    var timing_context = analysis.pushTimingContext(.{
                        .module_idx = opts.module_idx,
                        .func_idx = func_idx,
                        .phase = "pass",
                        .pass_name = "lowerPhisToLocals",
                    });
                    defer timing_context.deinit();
                    break :blk try lowerPhisToLocals(func, scratch.allocator());
                };
                if (timing_for_func) {
                    maybePrintPassTiming(
                        timing,
                        "pass",
                        module_import_count,
                        opts.module_idx,
                        func,
                        func_idx,
                        outer_iter,
                        0,
                        null,
                        "lowerPhisToLocals",
                        lower_changed,
                        elapsedNsSince(lower_start_ns),
                        lower_start_stats,
                    );
                }
                if (lower_changed) {
                    total_changes += 1;
                    const lower_verify_start_ns = if (timing_for_func) passTimingNowNs() else 0;
                    const lower_verify_start_stats = if (timing_for_func) collectPassTimingStats(func) else PassTimingStats{};
                    if (timing_for_func) {
                        printPassTimingStart(timing, "verify-start", module_import_count, opts.module_idx, func, func_idx, outer_iter, 0, null, "lowerPhisToLocals");
                    }
                    try verifyFunctionAfterPass(effective_verify_mode, "lowerPhisToLocals", opts.module_idx, func, func_idx, allocator);
                    if (timing_for_func) {
                        maybePrintPassTiming(
                            timing,
                            "verify",
                            module_import_count,
                            opts.module_idx,
                            func,
                            func_idx,
                            outer_iter,
                            0,
                            null,
                            "lowerPhisToLocals",
                            false,
                            elapsedNsSince(lower_verify_start_ns),
                            lower_verify_start_stats,
                        );
                    }
                    if (opts.dump_hook) |hook| {
                        try hook.callback(hook.ctx, .{
                            .pass_name = "lowerPhisToLocals",
                            .func = func,
                            .func_index = func_idx,
                            .changed = true,
                            .iter = 0,
                            .outer_iter = outer_iter,
                        });
                    }
                }
            }
        }
    }

    // Iterate the pipeline until fixpoint so that passes can re-expose
    // opportunities for each other (e.g. constantFold → CSE → DCE → more
    // constantFold). Cap iterations as a safety net.
    const effective_passes_len: usize = blk: {
        const cap = opts.bisect.effectiveLimit(opts.module_idx, func_idx) orelse break :blk passes.len;
        break :blk @min(@as(usize, cap), passes.len);
    };
    var gate: PassGate = .{};
    var iter: u32 = 0;
    while (iter < 8) : (iter += 1) {
        var any_changed = false;
        for (passes[0..effective_passes_len], 0..) |pass, pass_idx_usize| {
            if (opts.control) |c| try c.function(func);
            const pass_idx: u32 = @intCast(pass_idx_usize);
            if (opts.bisect.shouldSkip(opts.module_idx, func_idx, pass_idx)) continue;
            const entry = passEntry(pass);
            const pass_label = entry.name;
            const pass_start_ns = if (timing_for_func) passTimingNowNs() else 0;
            const pass_start_stats = if (timing_for_func) collectPassTimingStats(func) else PassTimingStats{};
            if (timing_for_func) {
                printPassTimingStart(timing, "pass-start", module_import_count, opts.module_idx, func, func_idx, outer_iter, iter, pass_idx, pass_label);
            }
            const changed = if (gate.isIdle(func, pass_idx, entry.needs)) false else blk: {
                var timing_context = analysis.pushTimingContext(.{
                    .module_idx = opts.module_idx,
                    .func_idx = func_idx,
                    .phase = "pass",
                    .pass_idx = pass_idx,
                    .pass_name = pass_label,
                });
                defer timing_context.deinit();
                break :blk try pass(func, scratch.allocator());
            };
            gate.record(pass_idx, changed);
            scratch.reset();
            if (changed and passMutatesCfg(pass)) cfg_cache.invalidate();
            if (opts.control) |c| try c.function(func);
            if (timing_for_func) {
                maybePrintPassTiming(
                    timing,
                    "pass",
                    module_import_count,
                    opts.module_idx,
                    func,
                    func_idx,
                    outer_iter,
                    iter,
                    pass_idx,
                    pass_label,
                    changed,
                    elapsedNsSince(pass_start_ns),
                    pass_start_stats,
                );
            }
            if (changed) {
                any_changed = true;
                total_changes += 1;
            }
            if (changed) {
                const verify_start_ns = if (timing_for_func) passTimingNowNs() else 0;
                const verify_start_stats = if (timing_for_func) collectPassTimingStats(func) else PassTimingStats{};
                if (timing_for_func) {
                    printPassTimingStart(timing, "verify-start", module_import_count, opts.module_idx, func, func_idx, outer_iter, iter, pass_idx, pass_label);
                }
                try verifyFunctionAfterPass(effective_verify_mode, pass_label, opts.module_idx, func, func_idx, allocator);
                if (timing_for_func) {
                    maybePrintPassTiming(
                        timing,
                        "verify",
                        module_import_count,
                        opts.module_idx,
                        func,
                        func_idx,
                        outer_iter,
                        iter,
                        pass_idx,
                        pass_label,
                        false,
                        elapsedNsSince(verify_start_ns),
                        verify_start_stats,
                    );
                }
            }
            if (opts.dump_hook) |hook| {
                try hook.callback(hook.ctx, .{
                    .pass_name = pass_label,
                    .func = func,
                    .func_index = func_idx,
                    .changed = changed,
                    .iter = iter,
                    .outer_iter = outer_iter,
                });
            }
        }
        if (!any_changed) break;
    }

    // Final cleanup: drop the body of any block that is unreachable from
    // entry, replacing it with a single `.@"unreachable"` op. Late passes
    // can strand blocks whose original `local_set`/`local_get` ops were
    // never neutralised by `promoteLocalsToSSA`'s dom-tree DFS.
    const scrub_start_ns = if (timing_for_func) passTimingNowNs() else 0;
    const scrub_start_stats = if (timing_for_func) collectPassTimingStats(func) else PassTimingStats{};
    if (timing_for_func) {
        printPassTimingStart(timing, "pass-start", module_import_count, opts.module_idx, func, func_idx, outer_iter, 0, null, "scrubUnreachableBlocks");
    }
    const scrub_changed = blk: {
        var timing_context = analysis.pushTimingContext(.{
            .module_idx = opts.module_idx,
            .func_idx = func_idx,
            .phase = "pass",
            .pass_name = "scrubUnreachableBlocks",
        });
        defer timing_context.deinit();
        break :blk try scrubUnreachableBlocks(func, scratch.allocator());
    };
    if (scrub_changed) cfg_cache.invalidate();
    if (timing_for_func) {
        maybePrintPassTiming(
            timing,
            "pass",
            module_import_count,
            opts.module_idx,
            func,
            func_idx,
            outer_iter,
            0,
            null,
            "scrubUnreachableBlocks",
            scrub_changed,
            elapsedNsSince(scrub_start_ns),
            scrub_start_stats,
        );
    }
    if (scrub_changed) {
        total_changes += 1;
        const scrub_verify_start_ns = if (timing_for_func) passTimingNowNs() else 0;
        const scrub_verify_start_stats = if (timing_for_func) collectPassTimingStats(func) else PassTimingStats{};
        if (timing_for_func) {
            printPassTimingStart(timing, "verify-start", module_import_count, opts.module_idx, func, func_idx, outer_iter, 0, null, "scrubUnreachableBlocks");
        }
        try verifyFunctionAfterPass(effective_verify_mode, "scrubUnreachableBlocks", opts.module_idx, func, func_idx, allocator);
        if (timing_for_func) {
            maybePrintPassTiming(
                timing,
                "verify",
                module_import_count,
                opts.module_idx,
                func,
                func_idx,
                outer_iter,
                0,
                null,
                "scrubUnreachableBlocks",
                false,
                elapsedNsSince(scrub_verify_start_ns),
                scrub_verify_start_stats,
            );
        }
    }
    if (timing_for_func) {
        const elapsed_ns = elapsedNsSince(function_start_ns);
        if (timing.shouldLogElapsed(elapsed_ns) or timing.shouldLogFunctionProgress(func_idx)) {
            printPassTiming(
                "function",
                module_import_count,
                opts.module_idx,
                func,
                func_idx,
                outer_iter,
                0,
                null,
                "function",
                false,
                elapsed_ns,
                function_start_stats,
                collectPassTimingStats(func),
            );
        }
    }
    return total_changes;
}

fn runPassesWithOptionsScoped(
    module: *ir.IrModule,
    passes: []const PassFn,
    allocator: std.mem.Allocator,
    opts: RunOptions,
    scope_outer_after_inlining: bool,
) !u32 {
    var total_changes: u32 = 0;
    const previous_analysis_timing = analysis.setTimingOptions(opts.analysis_timing);
    defer _ = analysis.setTimingOptions(previous_analysis_timing);
    var tail_dup_scope = pushTailDuplicationOptions(opts.tail_duplication);
    defer tail_dup_scope.deinit();

    // Outer loop: alternate between module-level inlining and per-function
    // fixpoint passes. The first per-function round constant-folds
    // arguments at call sites (e.g. via `forwardLocalGet` + `constantFold`),
    // which can make previously-borderline callees newly inlinable, or
    // exposes brand-new inline opportunities in callers whose body was
    // simplified. Re-running module-level inlining lets the second
    // per-function round specialise those freshly inlined bodies.
    //
    // Cap the outer iterations at 2 — sufficient for the
    // constant-argument-specialisation cases that motivate this loop,
    // without exploding compile time.
    //
    // #761: when the current module has a per-function pass-pipeline
    // bisect filter, force a single outer iteration. The second
    // iteration re-runs module-level `inlineSmallFunctions` on IR that
    // the first per-function pass round has already filtered, which
    // would leak the partial pipeline's effects into otherwise-
    // unaffected callers/callees and defeat the per-function isolation
    // promise. Prelude skips are module-wide, so they keep the normal
    // two-round schedule.
    const outer_max: u32 = if (opts.bisect.hasPassPipelineFilterInModule(opts.module_idx)) 1 else 2;
    const timing = opts.pass_timing;
    if (!@import("../../config.zig").unikraft_jit and timing.enabled and timing.moduleMatches(opts.module_idx)) {
        std.debug.print(
            "[aot-pass-timing] begin mod={d} funcs={d} passes={d} threshold_ms={d} every_n_funcs={d}\n",
            .{
                opts.module_idx,
                module.functions.items.len,
                passes.len,
                timing.threshold_ns / std.time.ns_per_ms,
                timing.every_n_functions,
            },
        );
    }
    var inlined_callers = try std.DynamicBitSet.initEmpty(allocator, module.functions.items.len);
    defer inlined_callers.deinit();
    var scratch = ScratchArena.init(allocator);
    defer scratch.deinit();

    // #784: normalize every function before the outer loop. The frontend
    // emits dead instructions after a block's terminator; that trailing junk
    // is otherwise only trimmed inside `promoteLocalsToSSA`, which runs in the
    // per-function loop *after* the module-level `inlineSmallFunctions` and
    // its verifier check. Without this hoist, the post-inline verify trips
    // `MultipleTerminators` on raw frontend IR (e.g. codegen-cli core 4
    // func #10300 block #2028). Stripping up front also means the inliner
    // never sees dead-code-after-terminator, so its `B_after` construction
    // stays well-formed.
    for (module.functions.items) |*func| {
        _ = stripDeadCodeAfterFirstTerminator(func);
    }

    var outer_iter: u32 = 0;
    while (outer_iter < outer_max) : (outer_iter += 1) {
        inlined_callers.setRangeValue(.{ .start = 0, .end = module.functions.items.len }, false);

        // Module-level: inline small leaf callees. Iterate to fixpoint so
        // callers of callers also benefit within a single outer round.
        var inline_iter: u32 = 0;
        var inlined_count: u32 = 0;
        if (!opts.bisect.skipsInlineSmall(opts.module_idx)) {
            while (inline_iter < 4) : (inline_iter += 1) {
                if (opts.control) |c| {
                    for (module.functions.items) |*func| try c.function(func);
                }
                const iter_inlined = blk: {
                    var timing_context = analysis.pushTimingContext(.{
                        .module_idx = opts.module_idx,
                        .phase = "pass",
                        .pass_name = "inlineSmallFunctions",
                    });
                    defer timing_context.deinit();
                    break :blk try inlineSmallFunctionsCount(module, allocator, &inlined_callers, opts.lazy_skip, pass_jobs.jobsFor(opts));
                };
                if (iter_inlined == 0) break;
                inlined_count += iter_inlined;
                total_changes += 1;

                if (opts.verify_mode != .off) {
                    for (module.functions.items, 0..) |*f, fi| {
                        const fi32: u32 = @intCast(fi);
                        // #761: suppress verifier on bisect-affected funcs.
                        const vm: verifier.VerifyMode =
                            if (opts.bisect.affectsFunction(opts.module_idx, fi32)) .off else opts.verify_mode;
                        try verifyFunctionAfterPass(vm, "inlineSmallFunctions", opts.module_idx, f, fi32, allocator);
                    }
                }

                if (opts.dump_hook) |hook| {
                    for (module.functions.items, 0..) |*f, fi| {
                        try hook.callback(hook.ctx, .{
                            .pass_name = "inlineSmallFunctions",
                            .func = f,
                            .func_index = @intCast(fi),
                            .changed = true,
                            .iter = inline_iter,
                            .outer_iter = outer_iter,
                        });
                    }
                }
            }
        }
        if (inlined_count != 0) {
            if (!@import("../../config.zig").unikraft_jit) std.log.debug(
                "inlineSmallFunctions (outer {d}): inlined {d} call(s) over {d} iteration(s)",
                .{ outer_iter, inlined_count, inline_iter },
            );
        } else if (outer_iter != 0) {
            // No additional inlining opportunities surfaced after the first
            // per-function fixpoint, so a second per-function round would
            // be redundant. Stop here.
            break;
        }

        // The outer >0 per-function round exists only to clean up IR exposed by
        // inlining in this same outer round. Inlining mutates caller bodies
        // only; callees used as inline sources and unrelated functions have no
        // new per-function opportunities to settle.
        const only = if (scope_outer_after_inlining and outer_iter >= 1) &inlined_callers else null;
        // #892 lazy-JIT: functions in `lazy_skip` run the exact same
        // promote/lower/fixpoint/scrub sequence later, on first call, through
        // `runFunctionPassesWithOptions` with the same `RunOptions` snapshot.
        total_changes += try pass_jobs.runFunctionPipelines(module, passes, allocator, &scratch, opts, outer_iter, only);
    }
    return total_changes;
}

/// Target-independent optimization pipeline. Omits
/// `inductionVariableSimplification`: its pointer local is created after
/// `promoteLocalsToSSA`, so it stays in a frame slot and costs a load and a
/// store per iteration.
pub const default_passes: []const PassFn = &.{
    &forwardLocalGet,
    &constantFold,
    &algebraicSimplify,
    &strengthReduceMul,
    &strengthReduceMulShiftAdd,
    &strengthReduceDivRem,
    &foldConstantBranches,
    &foldInverseCompareEqz,
    &threadChainedConditionalBranches,
    &tailDuplicateSmallJoins,
    &foldSelectOnEqz,
    &foldBranchOnEqz,
    &foldSignExtendingLoad,
    &foldFloatUnaryIdempotents,
    &foldWrapOfExtend,
    &globalValueNumbering,
    &hoistLoopInvariantCode,
    &unrollSmallFixedLoops,
    &@import("forward_redundant_loads.zig").forwardRedundantLoads,
    &@import("forward_redundant_loads_dominator.zig").forwardRedundantLoadsDominator,
    &deadStoreElimination,
    &deadCodeAndLocalSetCleanup,
    &hoistLoopBoundsChecks,
    &elideRedundantBoundsChecks,
    &foldLoadStoreOffset,
};

/// Default optimization pipeline for x86-64.
///
/// `inductionVariableSimplification` remains omitted: the #393 follow-up
/// found that it changes only runtime-cold CoreMark functions on x86-64 and
/// regresses its focused stride-1 store loop. `unrollSmallFixedLoops` is
/// enabled for the conservative single-block class after repairing forwarded
/// exit compares and loop live-outs; `tests/benchmarks/loop-passes` keeps that
/// class under a focused throughput and correctness gate. Issue #385 is
/// closed; #393 records the current quantified decision.
const x86_64_default_passes: []const PassFn = &.{
    &forwardLocalGet,
    &constantFold,
    &algebraicSimplify,
    &strengthReduceMul,
    &strengthReduceMulShiftAdd,
    &strengthReduceDivRem,
    &foldConstantBranches,
    &foldInverseCompareEqz,
    &foldBranchOnEqz,
    &threadChainedConditionalBranches,
    &tailDuplicateSmallJoins,
    &foldSelectOnEqz,
    &foldSignExtendingLoad,
    &foldFloatUnaryIdempotents,
    &foldWrapOfExtend,
    &globalValueNumbering,
    &hoistLoopInvariantCode,
    &unrollSmallFixedLoops,
    &@import("forward_redundant_loads.zig").forwardRedundantLoads,
    &@import("forward_redundant_loads_dominator.zig").forwardRedundantLoadsDominator,
    &deadStoreElimination,
    &foldCompoundLea,
    &deadCodeAndLocalSetCleanup,
    &hoistLoopBoundsChecks,
    &elideRedundantBoundsChecks,
    &foldLoadStoreOffset,
};

const default_passes_no_iv: []const PassFn = &.{
    &forwardLocalGet,
    &constantFold,
    &algebraicSimplify,
    &strengthReduceMul,
    &strengthReduceMulShiftAdd,
    &strengthReduceDivRem,
    &foldConstantBranches,
    &foldInverseCompareEqz,
    &threadChainedConditionalBranches,
    &tailDuplicateSmallJoins,
    &foldSelectOnEqz,
    &foldBranchOnEqz,
    &foldSignExtendingLoad,
    &foldFloatUnaryIdempotents,
    &foldWrapOfExtend,
    &globalValueNumbering,
    &hoistLoopInvariantCode,
    &unrollSmallFixedLoops,
    &@import("forward_redundant_loads.zig").forwardRedundantLoads,
    &@import("forward_redundant_loads_dominator.zig").forwardRedundantLoadsDominator,
    &deadStoreElimination,
    &deadCodeAndLocalSetCleanup,
    &hoistLoopBoundsChecks,
    &elideRedundantBoundsChecks,
    &foldLoadStoreOffset,
};

const default_passes_no_unroll: []const PassFn = &.{
    &forwardLocalGet,
    &constantFold,
    &algebraicSimplify,
    &strengthReduceMul,
    &strengthReduceMulShiftAdd,
    &strengthReduceDivRem,
    &foldConstantBranches,
    &foldInverseCompareEqz,
    &threadChainedConditionalBranches,
    &tailDuplicateSmallJoins,
    &foldSelectOnEqz,
    &foldBranchOnEqz,
    &foldSignExtendingLoad,
    &foldFloatUnaryIdempotents,
    &foldWrapOfExtend,
    &globalValueNumbering,
    &hoistLoopInvariantCode,
    &@import("forward_redundant_loads.zig").forwardRedundantLoads,
    &@import("forward_redundant_loads_dominator.zig").forwardRedundantLoadsDominator,
    &deadStoreElimination,
    &deadCodeAndLocalSetCleanup,
    &hoistLoopBoundsChecks,
    &elideRedundantBoundsChecks,
    &foldLoadStoreOffset,
};

const default_passes_no_iv_no_unroll: []const PassFn = &.{
    &forwardLocalGet,
    &constantFold,
    &algebraicSimplify,
    &strengthReduceMul,
    &strengthReduceMulShiftAdd,
    &strengthReduceDivRem,
    &foldConstantBranches,
    &foldInverseCompareEqz,
    &threadChainedConditionalBranches,
    &tailDuplicateSmallJoins,
    &foldSelectOnEqz,
    &foldBranchOnEqz,
    &foldSignExtendingLoad,
    &foldFloatUnaryIdempotents,
    &foldWrapOfExtend,
    &globalValueNumbering,
    &hoistLoopInvariantCode,
    &@import("forward_redundant_loads.zig").forwardRedundantLoads,
    &@import("forward_redundant_loads_dominator.zig").forwardRedundantLoadsDominator,
    &deadStoreElimination,
    &deadCodeAndLocalSetCleanup,
    &hoistLoopBoundsChecks,
    &elideRedundantBoundsChecks,
    &foldLoadStoreOffset,
};

const x86_64_default_passes_no_iv: []const PassFn = &.{
    &forwardLocalGet,
    &constantFold,
    &algebraicSimplify,
    &strengthReduceMul,
    &strengthReduceMulShiftAdd,
    &strengthReduceDivRem,
    &foldConstantBranches,
    &foldInverseCompareEqz,
    &foldBranchOnEqz,
    &threadChainedConditionalBranches,
    &tailDuplicateSmallJoins,
    &foldSelectOnEqz,
    &foldSignExtendingLoad,
    &foldFloatUnaryIdempotents,
    &foldWrapOfExtend,
    &globalValueNumbering,
    &hoistLoopInvariantCode,
    &unrollSmallFixedLoops,
    &@import("forward_redundant_loads.zig").forwardRedundantLoads,
    &@import("forward_redundant_loads_dominator.zig").forwardRedundantLoadsDominator,
    &deadStoreElimination,
    &foldCompoundLea,
    &deadCodeAndLocalSetCleanup,
    &hoistLoopBoundsChecks,
    &elideRedundantBoundsChecks,
    &foldLoadStoreOffset,
};

const x86_64_default_passes_no_unroll: []const PassFn = &.{
    &forwardLocalGet,
    &constantFold,
    &algebraicSimplify,
    &strengthReduceMul,
    &strengthReduceMulShiftAdd,
    &strengthReduceDivRem,
    &foldConstantBranches,
    &foldInverseCompareEqz,
    &foldBranchOnEqz,
    &threadChainedConditionalBranches,
    &tailDuplicateSmallJoins,
    &foldSelectOnEqz,
    &foldSignExtendingLoad,
    &foldFloatUnaryIdempotents,
    &foldWrapOfExtend,
    &globalValueNumbering,
    &hoistLoopInvariantCode,
    &@import("forward_redundant_loads.zig").forwardRedundantLoads,
    &@import("forward_redundant_loads_dominator.zig").forwardRedundantLoadsDominator,
    &deadStoreElimination,
    &foldCompoundLea,
    &deadCodeAndLocalSetCleanup,
    &hoistLoopBoundsChecks,
    &elideRedundantBoundsChecks,
    &foldLoadStoreOffset,
};

const x86_64_default_passes_no_iv_no_unroll: []const PassFn = &.{
    &forwardLocalGet,
    &constantFold,
    &algebraicSimplify,
    &strengthReduceMul,
    &strengthReduceMulShiftAdd,
    &strengthReduceDivRem,
    &foldConstantBranches,
    &foldInverseCompareEqz,
    &foldBranchOnEqz,
    &threadChainedConditionalBranches,
    &tailDuplicateSmallJoins,
    &foldSelectOnEqz,
    &foldSignExtendingLoad,
    &foldFloatUnaryIdempotents,
    &foldWrapOfExtend,
    &globalValueNumbering,
    &hoistLoopInvariantCode,
    &@import("forward_redundant_loads.zig").forwardRedundantLoads,
    &@import("forward_redundant_loads_dominator.zig").forwardRedundantLoadsDominator,
    &deadStoreElimination,
    &foldCompoundLea,
    &deadCodeAndLocalSetCleanup,
    &hoistLoopBoundsChecks,
    &elideRedundantBoundsChecks,
    &foldLoadStoreOffset,
};

pub fn defaultPassesForTarget(target: TargetArch) []const PassFn {
    return defaultPassesForTargetWithOptions(target, .{});
}

pub fn defaultPassesForTargetWithOptions(target: TargetArch, options: CompileOptions) []const PassFn {
    return switch (target) {
        .x86_64 => if (options.enable_iv_simplify)
            (if (options.enable_loop_unroll) x86_64_default_passes else x86_64_default_passes_no_unroll)
        else
            (if (options.enable_loop_unroll) x86_64_default_passes_no_iv else x86_64_default_passes_no_iv_no_unroll),
        .aarch64 => if (options.enable_iv_simplify)
            (if (options.enable_loop_unroll) default_passes else default_passes_no_unroll)
        else
            (if (options.enable_loop_unroll) default_passes_no_iv else default_passes_no_iv_no_unroll),
    };
}

/// #860: selects which pass pipeline `compileCoreWasm`/`precompileComponent`
/// runs. `zamrc`, `zamr run`, `zamr serve` and the C API use `.full`. Callers of
/// the freestanding JIT (`src/api/jit.zig`), whose compile budgets are tight,
/// may choose `.fast` (see `jit_fast_passes` / `x86_64_jit_fast_passes` below).
pub const PassPreset = enum { full, fast };

/// #860 fast/baseline JIT preset: keeps only the cheap, purely-local
/// peephole passes (no dominator-tree or loop-analysis construction) plus
/// the final dead-code cleanup. Empirically, on a CoreMark compile,
/// `globalValueNumbering`, `forwardRedundantLoadsDominator` and
/// `hoistLoopInvariantCode` alone account for the majority of optimizer
/// time (dominator-tree / loop-analysis construction that mainly pays off
/// over many iterations of a long-running module) — see the PR
/// description for the measured breakdown. `tailDuplicateSmallJoins`,
/// `threadChainedConditionalBranches`, `unrollSmallFixedLoops` /
/// `inductionVariableSimplification`, the redundant-load-forwarding pair,
/// `deadStoreElimination`, and the loop-bounds-check passes are all
/// dropped for the same reason: they either restructure the CFG/duplicate
/// code (raising codegen input size) or require a loop/dominator
/// analysis pass to be (re)computed. Skipping any subset of these is
/// always semantically safe — `PrecompileOptions.optimize = false`
/// (skipping *all* passes) is itself a supported, tested configuration
/// (see aot_bisect), so any smaller subset is as well.
const jit_fast_passes: []const PassFn = &.{
    &forwardLocalGet,
    &constantFold,
    &algebraicSimplify,
    &strengthReduceMul,
    &strengthReduceMulShiftAdd,
    &strengthReduceDivRem,
    &foldConstantBranches,
    &foldInverseCompareEqz,
    &foldSelectOnEqz,
    &foldSignExtendingLoad,
    &foldFloatUnaryIdempotents,
    &foldWrapOfExtend,
    &deadCodeAndLocalSetCleanup,
    &foldLoadStoreOffset,
};

/// x86-64 variant of `jit_fast_passes`: adds `foldBranchOnEqz`, which
/// mirrors `x86_64_default_passes` including that same cheap peephole
/// fold (it's x86_64-only for the same reason noted on
/// `x86_64_default_passes` above).
const x86_64_jit_fast_passes: []const PassFn = &.{
    &forwardLocalGet,
    &constantFold,
    &algebraicSimplify,
    &strengthReduceMul,
    &strengthReduceMulShiftAdd,
    &strengthReduceDivRem,
    &foldConstantBranches,
    &foldInverseCompareEqz,
    &foldBranchOnEqz,
    &foldSelectOnEqz,
    &foldSignExtendingLoad,
    &foldFloatUnaryIdempotents,
    &foldWrapOfExtend,
    &foldCompoundLea,
    &deadCodeAndLocalSetCleanup,
    &foldLoadStoreOffset,
};

/// Resolve `preset` to the concrete pass list for `target`. `.full`
/// delegates to `defaultPassesForTarget` (identical to today's
/// behavior); `.fast` returns the #860 baseline JIT preset above.
pub fn passesForPreset(target: TargetArch, preset: PassPreset) []const PassFn {
    return switch (preset) {
        .full => defaultPassesForTarget(target),
        .fast => switch (target) {
            .x86_64 => x86_64_jit_fast_passes,
            .aarch64 => jit_fast_passes,
        },
    };
}

// ── Block Reordering ────────────────────────────────────────────────────────

const DfsEntry = struct { block: ir.BlockId, child_idx: usize };

/// Compute a block emission order using Reverse Postorder (RPO) with
/// frequency-biased sibling order and cold-block sinking. Places hot
/// blocks contiguously for i-cache locality and maximises fall-through
/// opportunities for the C3 peephole.
///
/// Internally:
///   * Static block frequencies are estimated via
///     `analysis.computeBlockFrequencies` (push-flow + loop-depth heuristic).
///   * Successor lists are sorted ascending by callee frequency before the
///     DFS, which causes the hottest successor to land directly after its
///     parent in the reversed post-order.
///   * "Cold" blocks — those containing `.@"unreachable"` — are moved
///     to the end of the layout, preserving relative RPO order within
///     each hot/cold group.
///
/// The original PR #443 also sank blocks whose estimated frequency fell
/// below 10% of the entry's, but that broke the def-precedes-use flat
/// order invariant on which `computeLiveRangesWithOrder` relies whenever
/// a "cold" block contained an SSA def feeding a hot successor — surfaced
/// as an x86_64 CoreMark AOT trap. See issue #393 PR #443 follow-up.
///
/// Returns a permutation of all BlockIds (caller owns the slice).
/// Block 0 (entry) is always first. Unreachable blocks are appended at the
/// end. The entry block is never classified as cold.
pub fn reorderBlocks(func: *const ir.IrFunction, allocator: std.mem.Allocator) ![]ir.BlockId {
    const n: u32 = @intCast(func.blocks.items.len);
    if (n <= 1) {
        const order = try allocator.alloc(ir.BlockId, n);
        for (order, 0..) |*o, i| o.* = @intCast(i);
        return order;
    }

    // Build CFG + loop forest so natural-loop bodies stay contiguous in RPO
    var dom = try analysis.computeDominators(func, allocator);
    defer dom.deinit();
    var forest = try analysis.computeLoops(func, &dom, allocator);
    defer forest.deinit();

    var successors = try analysis.buildSuccessors(func, allocator);
    defer successors.deinit();

    // Estimate static block frequencies. Used to (a) bias the DFS visit
    // order so the hottest sibling ends up adjacent to its parent in the
    // resulting RPO, and (b) sink rarely-executed blocks (≤10% of entry)
    // to the end of the layout alongside any block containing
    // `.@"unreachable"`.
    const freq = try analysis.computeBlockFrequencies(func, allocator);
    defer allocator.free(freq);

    // Build a writable per-block visit-order array indexed by BlockId.
    // Each entry is the block's successor list sorted ascending by
    // estimated frequency, with original index as the stable tie-breaker.
    // If `bid` is a natural-loop header, out-of-loop exit targets of loops
    // headed by `bid` are prepended first so the iterative DFS explores
    // post-loop subgraphs before the loop body (giving post-loop blocks
    // smaller post-order numbers → later RPO positions after the entire
    // loop body).
    //
    // The iterative DFS visits successors in order: the *first* child
    // is fully explored and popped before the next sibling, so it gets
    // the lowest post-order number → appears *latest* in RPO. Iterating
    // siblings in ascending-frequency order therefore places the hottest
    // successor closest to its parent in the final RPO — the fall-through
    // slot the C3 peephole later collapses into a no-op branch.
    const visit_succs = try allocator.alloc([]ir.BlockId, n);
    defer {
        for (visit_succs) |s| allocator.free(s);
        allocator.free(visit_succs);
    }
    // By block: one more than the block whose list it was last added to.
    const listed = try allocator.alloc(u32, n);
    defer allocator.free(listed);
    @memset(listed, 0);
    for (visit_succs, 0..) |*slot, idx| {
        const bid: ir.BlockId = @intCast(idx);
        var list: std.ArrayList(ir.BlockId) = .empty;
        errdefer list.deinit(allocator);
        const addNew = struct {
            fn f(gpa: std.mem.Allocator, to: *std.ArrayList(ir.BlockId), marks: []u32, owner: ir.BlockId, v: ir.BlockId) !void {
                if (v >= marks.len or marks[v] == owner + 1) return;
                marks[v] = owner + 1;
                try to.append(gpa, v);
            }
        }.f;
        const colder = struct {
            fn f(freqs: []const f32, a: ir.BlockId, b: ir.BlockId) bool {
                return freqs[a] < freqs[b];
            }
        }.f;
        if (forest.header_loop.get(bid)) |loop_idx| {
            const loop = &forest.loops[loop_idx];
            for (loop.blocks) |ub| {
                for (successors.get(ub) orelse &.{}) |v| {
                    if (!loop.containsBlock(v)) try addNew(allocator, &list, listed, bid, v);
                }
            }
        }
        const exits = list.items.len;
        std.mem.sort(ir.BlockId, list.items, @as([]const f32, freq), colder);
        for (successors.get(bid) orelse &.{}) |v| try addNew(allocator, &list, listed, bid, v);
        std.mem.sort(ir.BlockId, list.items[exits..], @as([]const f32, freq), colder);
        slot.* = try list.toOwnedSlice(allocator);
    }

    // Iterative DFS → post-order
    const visited = try allocator.alloc(bool, n);
    defer allocator.free(visited);
    @memset(visited, false);

    var post_order: std.ArrayList(ir.BlockId) = .empty;
    defer post_order.deinit(allocator);

    var stack: std.ArrayList(DfsEntry) = .empty;
    defer stack.deinit(allocator);

    visited[0] = true;
    try stack.append(allocator, .{ .block = 0, .child_idx = 0 });

    while (stack.items.len > 0) {
        const top = &stack.items[stack.items.len - 1];
        const succs = visit_succs[top.block];
        if (top.child_idx < succs.len) {
            const child = succs[top.child_idx];
            top.child_idx += 1;
            if (child < n and !visited[child]) {
                visited[child] = true;
                try stack.append(allocator, .{ .block = child, .child_idx = 0 });
            }
        } else {
            try post_order.append(allocator, top.block);
            _ = stack.pop();
        }
    }

    // Reverse → RPO
    std.mem.reverse(ir.BlockId, post_order.items);

    // Detect cold blocks: blocks containing `.@"unreachable"` — dead-end
    // traps that should never execute on a hot path. The freq-based
    // threshold from the original PR #443 was reverted because it could
    // sink blocks containing SSA defs used by hot successors, breaking
    // the def-precedes-use flat-order invariant `computeLiveRangesWithOrder`
    // relies on (issue #393, supervisor note on PR #443).
    const is_cold = try allocator.alloc(bool, n);
    defer allocator.free(is_cold);
    @memset(is_cold, false);

    for (func.blocks.items, 0..) |block, idx| {
        // `.@"unreachable"` always sinks.
        for (block.instructions.items) |inst| {
            if (inst.op == .@"unreachable") {
                is_cold[idx] = true;
                break;
            }
        }
    }
    // Entry block is never treated as cold.
    is_cold[0] = false;

    // Partition RPO: hot first, cold second (preserving RPO within each group).
    // `buildSuccessors` visits br_if then_block before else_block, so AArch64
    // keeps the original branch polarity/layout bias unless target-aware passes
    // deliberately rewrite the terminator first.
    var order = try allocator.alloc(ir.BlockId, n);
    var hot_i: usize = 0;

    for (post_order.items) |bid| {
        if (!is_cold[bid]) {
            order[hot_i] = bid;
            hot_i += 1;
        }
    }
    var cold_i: usize = hot_i;
    for (post_order.items) |bid| {
        if (is_cold[bid]) {
            order[cold_i] = bid;
            cold_i += 1;
        }
    }

    // Append any unreachable blocks (not visited by DFS)
    for (0..n) |idx| {
        if (!visited[idx]) {
            order[cold_i] = @intCast(idx);
            cold_i += 1;
        }
    }

    std.debug.assert(cold_i == n);
    std.debug.assert(order[0] == 0); // Entry block must be first
    return order;
}

// ── Tests ───────────────────────────────────────────────────────────────────

fn appendDomWalkMarker(func: *ir.IrFunction, block_id: ir.BlockId, value: i32) !ir.VReg {
    const dest = func.newVReg();
    try func.getBlock(block_id).append(.{ .op = .{ .iconst_32 = value }, .dest = dest, .type = .i32 });
    return dest;
}

fn appendDomWalkBr(func: *ir.IrFunction, from: ir.BlockId, target: ir.BlockId) !void {
    try func.getBlock(from).append(.{ .op = .{ .br = target } });
}

fn appendDomWalkRet(func: *ir.IrFunction, block_id: ir.BlockId) !void {
    try func.getBlock(block_id).append(.{ .op = .{ .ret = null } });
}

fn buildDomWalkLinearFixture(allocator: std.mem.Allocator) !ir.IrFunction {
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    errdefer func.deinit();

    const entry = try func.newBlock();
    const child = try func.newBlock();
    const grandchild = try func.newBlock();

    _ = try appendDomWalkMarker(&func, entry, 10);
    try appendDomWalkBr(&func, entry, child);
    _ = try appendDomWalkMarker(&func, child, 20);
    try appendDomWalkBr(&func, child, grandchild);
    _ = try appendDomWalkMarker(&func, grandchild, 30);
    try appendDomWalkRet(&func, grandchild);

    return func;
}

fn buildDomWalkTwoChildFixture(allocator: std.mem.Allocator) !ir.IrFunction {
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    errdefer func.deinit();

    const entry = try func.newBlock();
    const left = try func.newBlock();
    const right = try func.newBlock();

    const cond = try appendDomWalkMarker(&func, entry, 10);
    try func.getBlock(entry).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = left, .else_block = right } } });
    _ = try appendDomWalkMarker(&func, left, 20);
    try appendDomWalkRet(&func, left);
    _ = try appendDomWalkMarker(&func, right, 30);
    try appendDomWalkRet(&func, right);

    return func;
}

fn buildDomWalkRemovingFixture(allocator: std.mem.Allocator) !ir.IrFunction {
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    errdefer func.deinit();

    const entry = try func.newBlock();
    _ = try appendDomWalkMarker(&func, entry, 10);
    _ = try appendDomWalkMarker(&func, entry, 20);
    try appendDomWalkRet(&func, entry);

    return func;
}

const DomWalkRecordingVisitor = struct {
    allocator: std.mem.Allocator,
    state: std.ArrayList(ir.BlockId) = .empty,
    snapshots: std.ArrayList(usize) = .empty,
    restores: std.ArrayList(usize) = .empty,
    visit_counts: []u8,

    fn init(allocator: std.mem.Allocator, block_count: usize) !@This() {
        const visit_counts = try allocator.alloc(u8, block_count);
        @memset(visit_counts, 0);
        return .{ .allocator = allocator, .visit_counts = visit_counts };
    }

    fn deinit(self: *@This()) void {
        self.state.deinit(self.allocator);
        self.snapshots.deinit(self.allocator);
        self.restores.deinit(self.allocator);
        self.allocator.free(self.visit_counts);
    }

    pub fn snapshot(self: *@This()) usize {
        const len = self.state.items.len;
        self.snapshots.append(self.allocator, len) catch @panic("OOM recording DomWalk snapshot");
        return len;
    }

    pub fn restore(self: *@This(), snap_len: usize) void {
        self.restores.append(self.allocator, snap_len) catch @panic("OOM recording DomWalk restore");
        std.debug.assert(snap_len <= self.state.items.len);
        self.state.shrinkRetainingCapacity(snap_len);
    }

    pub fn onInstruction(
        self: *@This(),
        _: *ir.IrFunction,
        bid: ir.BlockId,
        _: usize,
        inst: *ir.Inst,
        _: *LoadFrameStack,
    ) !LoadForwardingDomWalkInstructionResult {
        if (inst.op == .iconst_32) {
            self.visit_counts[bid] += 1;
            try self.state.append(self.allocator, bid);
        }
        return .unchanged;
    }
};

const DomWalkRestoreOnlyVisitor = struct {
    allocator: std.mem.Allocator,
    restores: std.ArrayList(usize) = .empty,

    fn deinit(self: *@This()) void {
        self.restores.deinit(self.allocator);
    }

    pub fn restore(self: *@This(), snap_len: usize) void {
        self.restores.append(self.allocator, snap_len) catch @panic("OOM recording DomWalk restore");
        std.debug.assert(snap_len == 0);
    }

    pub fn onInstruction(
        _: *@This(),
        _: *ir.IrFunction,
        _: ir.BlockId,
        _: usize,
        _: *ir.Inst,
        _: *LoadFrameStack,
    ) !LoadForwardingDomWalkInstructionResult {
        return .unchanged;
    }
};

const DomWalkRemovingVisitor = struct {
    removed_count: usize = 0,

    pub fn onInstruction(
        self: *@This(),
        func: *ir.IrFunction,
        bid: ir.BlockId,
        i: usize,
        inst: *ir.Inst,
        _: *LoadFrameStack,
    ) !LoadForwardingDomWalkInstructionResult {
        if (inst.op == .iconst_32) {
            _ = func.getBlock(bid).instructions.orderedRemove(i);
            self.removed_count += 1;
            return .removed;
        }
        return .unchanged;
    }
};

test "DomWalk restore-only visitor restores zero without snapshot" {
    const allocator = std.testing.allocator;
    var func = try buildDomWalkLinearFixture(allocator);
    defer func.deinit();

    var visitor = DomWalkRestoreOnlyVisitor{ .allocator = allocator };
    defer visitor.deinit();

    const changed = try LoadForwardingDomWalk(DomWalkRestoreOnlyVisitor).run(&visitor, &func, allocator);
    try std.testing.expect(!changed);
    try std.testing.expectEqual(@as(usize, 3), visitor.restores.items.len);
    for (visitor.restores.items) |snap_len| {
        try std.testing.expectEqual(@as(usize, 0), snap_len);
    }
}

test "DomWalk snapshot/restore follows dominator stack order" {
    const allocator = std.testing.allocator;
    var func = try buildDomWalkLinearFixture(allocator);
    defer func.deinit();

    var visitor = try DomWalkRecordingVisitor.init(allocator, func.blocks.items.len);
    defer visitor.deinit();

    const changed = try LoadForwardingDomWalk(DomWalkRecordingVisitor).run(&visitor, &func, allocator);
    try std.testing.expect(!changed);
    try std.testing.expectEqualSlices(usize, &.{ 0, 1, 2 }, visitor.snapshots.items);
    try std.testing.expectEqualSlices(usize, &.{ 2, 1, 0 }, visitor.restores.items);
    try std.testing.expectEqualSlices(u8, &.{ 1, 1, 1 }, visitor.visit_counts);
    try std.testing.expectEqual(@as(usize, 0), visitor.state.items.len);
}

test "DomWalk phase-pop continue does not reprocess popped frames" {
    const allocator = std.testing.allocator;
    var func = try buildDomWalkTwoChildFixture(allocator);
    defer func.deinit();

    var visitor = try DomWalkRecordingVisitor.init(allocator, func.blocks.items.len);
    defer visitor.deinit();

    const changed = try LoadForwardingDomWalk(DomWalkRecordingVisitor).run(&visitor, &func, allocator);
    try std.testing.expect(!changed);
    try std.testing.expectEqualSlices(u8, &.{ 1, 1, 1 }, visitor.visit_counts);
    try std.testing.expectEqual(@as(usize, 3), visitor.snapshots.items.len);
    try std.testing.expectEqual(@as(usize, 3), visitor.restores.items.len);
    try std.testing.expectEqual(@as(usize, 1), visitor.restores.items[0]);
    try std.testing.expectEqual(@as(usize, 1), visitor.restores.items[1]);
    try std.testing.expectEqual(@as(usize, 0), visitor.restores.items[2]);
    try std.testing.expectEqual(@as(usize, 0), visitor.state.items.len);
}

test "DomWalk removed instruction rechecks shifted instruction" {
    const allocator = std.testing.allocator;
    var func = try buildDomWalkRemovingFixture(allocator);
    defer func.deinit();

    var visitor = DomWalkRemovingVisitor{};
    const changed = try LoadForwardingDomWalk(DomWalkRemovingVisitor).run(&visitor, &func, allocator);

    try std.testing.expect(changed);
    try std.testing.expectEqual(@as(usize, 2), visitor.removed_count);
    try std.testing.expectEqual(@as(usize, 1), func.getBlock(0).instructions.items.len);
    try std.testing.expectEqual(ir.Inst.Op{ .ret = null }, func.getBlock(0).instructions.items[0].op);
}

test "constantFold: iconst + iconst + add → iconst" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 3 }, .dest = v0 });
    try block.append(.{ .op = .{ .iconst_32 = 4 }, .dest = v1 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v2 });
    try block.append(.{ .op = .{ .ret = v2 } });

    const changed = try constantFold(&func, allocator);
    try std.testing.expect(changed);

    // The add should now be iconst_32(7)
    try std.testing.expectEqual(ir.Inst.Op{ .iconst_32 = 7 }, block.instructions.items[2].op);
}

// ── #761 bisect-filter integration tests ────────────────────────────────────
//
// These exercise `runPassesWithOptions`'s consumption of the
// `PassBisectSpec` filter. The pure-Spec unit tests live in
// `src/compiler/aot_bisect.zig`; here we assert that the per-function
// loop actually honours `shouldSkip` and `effectiveLimit`.

fn bisectTestBuildAddModule(allocator: std.mem.Allocator) !ir.IrModule {
    // Two functions, each just `iconst 3; iconst 4; v2 = add v0 v1; ret v2`.
    // `constantFold` should rewrite the `add` to `iconst_32 7` when it
    // runs; the filter test asserts whether that happened per function.
    var module = ir.IrModule.init(allocator);
    errdefer module.deinit();

    inline for (0..2) |_| {
        var func = ir.IrFunction.init(allocator, 0, 1, 0);
        errdefer func.deinit();
        const block_id = try func.newBlock();
        var block = &func.blocks.items[block_id];
        const v0 = func.newVReg();
        const v1 = func.newVReg();
        const v2 = func.newVReg();
        try block.append(.{ .op = .{ .iconst_32 = 3 }, .dest = v0 });
        try block.append(.{ .op = .{ .iconst_32 = 4 }, .dest = v1 });
        try block.append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v2 });
        try block.append(.{ .op = .{ .ret = v2 } });
        _ = try module.addFunction(func);
    }
    return module;
}

fn bisectTestBuildInlineModule(allocator: std.mem.Allocator) !ir.IrModule {
    var module = ir.IrModule.init(allocator);
    errdefer module.deinit();

    try module.functions.append(allocator, ir.IrFunction.init(allocator, 1, 1, 1));
    {
        const callee = &module.functions.items[0];
        const cb = try callee.newBlock();
        _ = callee.newVReg();
        const v_get = callee.newVReg();
        try callee.getBlock(cb).append(.{ .op = .{ .local_get = 0 }, .dest = v_get, .type = .i32 });
        try callee.getBlock(cb).append(.{ .op = .{ .ret = v_get } });
    }

    try module.functions.append(allocator, ir.IrFunction.init(allocator, 0, 1, 0));
    const args = try allocator.alloc(ir.VReg, 1);
    {
        const caller = &module.functions.items[1];
        const mb = try caller.newBlock();
        const v_arg = caller.newVReg();
        const v_ret = caller.newVReg();
        try caller.getBlock(mb).append(.{ .op = .{ .iconst_32 = 42 }, .dest = v_arg, .type = .i32 });
        args[0] = v_arg;
        try caller.getBlock(mb).append(.{ .op = .{ .call = .{ .func_idx = 0, .args = args } }, .dest = v_ret, .type = .i32 });
        try caller.getBlock(mb).append(.{ .op = .{ .ret = v_ret } });
    }

    return module;
}

fn bisectTestBuildLoopModule(allocator: std.mem.Allocator) !ir.IrModule {
    var module = ir.IrModule.init(allocator);
    errdefer module.deinit();

    try module.functions.append(allocator, ir.IrFunction.init(allocator, 0, 1, 1));
    const func = &module.functions.items[0];
    const lt = try allocator.alloc(ir.IrType, 1);
    lt[0] = .i32;
    func.local_types = lt;

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();

    const v_three = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 3 }, .dest = v_three });
    try func.getBlock(b0).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_three } } });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    const v_ctr = func.newVReg();
    const v_eqz = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_ctr, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .eqz = v_ctr }, .dest = v_eqz });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v_eqz, .then_block = b2, .else_block = b3 } } });

    const v_one = func.newVReg();
    const v_dec = func.newVReg();
    try func.getBlock(b3).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_one });
    try func.getBlock(b3).append(.{ .op = .{ .sub = .{ .lhs = v_ctr, .rhs = v_one } }, .dest = v_dec });
    try func.getBlock(b3).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_dec } } });
    try func.getBlock(b3).append(.{ .op = .{ .br = b1 } });

    const v_result = func.newVReg();
    try func.getBlock(b2).append(.{ .op = .{ .local_get = 0 }, .dest = v_result, .type = .i32 });
    try func.getBlock(b2).append(.{ .op = .{ .ret = v_result } });

    return module;
}

fn bisectTestModuleHasPhi(module: *const ir.IrModule) bool {
    for (module.functions.items) |func| {
        for (func.blocks.items) |block| {
            for (block.instructions.items) |inst| {
                if (inst.op == .phi) return true;
            }
        }
    }
    return false;
}

fn bisectTestAddOpAt(module: *const ir.IrModule, func_idx: usize) ir.Inst.Op {
    return module.functions.items[func_idx].blocks.items[0].instructions.items[2].op;
}

test "PassBisectSpec: skip filter honours per-function func_filter" {
    const allocator = std.testing.allocator;
    var module = try bisectTestBuildAddModule(allocator);
    defer module.deinit();

    const fn0_only = [_]u32{0};
    const single_pass: []const PassFn = &.{&constantFold};
    const spec: PassBisectSpec = .{
        .skip = &.{.{ .pass_idx_lo = 0, .pass_idx_hi = 0, .func_filter = &fn0_only }},
    };
    _ = try runPassesWithOptions(&module, single_pass, allocator, .{ .bisect = spec });

    // func[0]: constantFold was skipped — add still present.
    switch (bisectTestAddOpAt(&module, 0)) {
        .add => {},
        else => |op| {
            std.debug.print("expected .add for func[0], got {s}\n", .{@tagName(op)});
            return error.TestUnexpectedResult;
        },
    }
    // func[1]: constantFold ran — add was folded to iconst_32 7.
    try std.testing.expectEqual(ir.Inst.Op{ .iconst_32 = 7 }, bisectTestAddOpAt(&module, 1));
}

test "PassBisectSpec: skip filter applies to all funcs when func_filter is null" {
    const allocator = std.testing.allocator;
    var module = try bisectTestBuildAddModule(allocator);
    defer module.deinit();

    const single_pass: []const PassFn = &.{&constantFold};
    const spec: PassBisectSpec = .{
        .skip = &.{.{ .pass_idx_lo = 0, .pass_idx_hi = 0, .func_filter = null }},
    };
    _ = try runPassesWithOptions(&module, single_pass, allocator, .{ .bisect = spec });

    for (0..2) |fi| {
        switch (bisectTestAddOpAt(&module, fi)) {
            .add => {},
            else => |op| {
                std.debug.print("expected .add for func[{d}], got {s}\n", .{ fi, @tagName(op) });
                return error.TestUnexpectedResult;
            },
        }
    }
}

test "PassBisectSpec: effectiveLimit truncates pipeline per function" {
    const allocator = std.testing.allocator;
    var module = try bisectTestBuildAddModule(allocator);
    defer module.deinit();

    // Pipeline of [forwardLocalGet, constantFold]. With limit=1 on
    // func[0], only forwardLocalGet runs there (no-op on this input);
    // func[1] runs the full pipeline so the add folds to iconst.
    const two_pass: []const PassFn = &.{ &forwardLocalGet, &constantFold };
    const fn0_only = [_]u32{0};
    const spec: PassBisectSpec = .{
        .limit = .{ .n = 1, .func_filter = &fn0_only },
    };
    _ = try runPassesWithOptions(&module, two_pass, allocator, .{ .bisect = spec });

    switch (bisectTestAddOpAt(&module, 0)) {
        .add => {},
        else => |op| {
            std.debug.print("expected .add for func[0], got {s}\n", .{@tagName(op)});
            return error.TestUnexpectedResult;
        },
    }
    try std.testing.expectEqual(ir.Inst.Op{ .iconst_32 = 7 }, bisectTestAddOpAt(&module, 1));
}

test "PassBisectSpec: empty spec runs full pipeline (default no-op)" {
    const allocator = std.testing.allocator;
    var module = try bisectTestBuildAddModule(allocator);
    defer module.deinit();

    const single_pass: []const PassFn = &.{&constantFold};
    _ = try runPassesWithOptions(&module, single_pass, allocator, .{});

    for (0..2) |fi| {
        try std.testing.expectEqual(ir.Inst.Op{ .iconst_32 = 7 }, bisectTestAddOpAt(&module, fi));
    }
}

test "PassBisectSpec: skip honours mod_filter — only matching module skips" {
    const allocator = std.testing.allocator;
    var module = try bisectTestBuildAddModule(allocator);
    defer module.deinit();

    // Skip the only pass for ALL funcs (`func_filter == null`) but only
    // when running against module index 4. We invoke the pipeline with
    // module_idx = 0, so the skip should NOT match and the fold should run.
    const mod_4_only = [_]u32{4};
    const single_pass: []const PassFn = &.{&constantFold};
    const spec: PassBisectSpec = .{
        .skip = &.{.{ .pass_idx_lo = 0, .pass_idx_hi = 0, .mod_filter = &mod_4_only }},
    };
    _ = try runPassesWithOptions(&module, single_pass, allocator, .{ .bisect = spec, .module_idx = 0 });

    // module_idx = 0 ≠ 4: skip didn't match, both funcs got folded.
    for (0..2) |fi| {
        try std.testing.expectEqual(ir.Inst.Op{ .iconst_32 = 7 }, bisectTestAddOpAt(&module, fi));
    }
}

test "PassBisectSpec: skip honours mod_filter — matching module skips" {
    const allocator = std.testing.allocator;
    var module = try bisectTestBuildAddModule(allocator);
    defer module.deinit();

    // Same as above but module_idx == 4: skip matches, no fold runs.
    const mod_4_only = [_]u32{4};
    const single_pass: []const PassFn = &.{&constantFold};
    const spec: PassBisectSpec = .{
        .skip = &.{.{ .pass_idx_lo = 0, .pass_idx_hi = 0, .mod_filter = &mod_4_only }},
    };
    _ = try runPassesWithOptions(&module, single_pass, allocator, .{ .bisect = spec, .module_idx = 4 });

    for (0..2) |fi| {
        switch (bisectTestAddOpAt(&module, fi)) {
            .add => {},
            else => |op| {
                std.debug.print("expected .add for func[{d}], got {s}\n", .{ fi, @tagName(op) });
                return error.TestUnexpectedResult;
            },
        }
    }
}

test "PassBisectSpec: skip_inline_small gates module prelude" {
    const allocator = std.testing.allocator;
    const no_passes: []const PassFn = &.{};

    {
        var module = try bisectTestBuildInlineModule(allocator);
        defer module.deinit();

        const mod4 = [_]u32{4};
        const spec: PassBisectSpec = .{ .skip_inline_small = &mod4 };
        _ = try runPassesWithOptions(&module, no_passes, allocator, .{ .bisect = spec, .module_idx = 0 });

        try std.testing.expect(module.functions.items[1].blocks.items.len > 1);
    }
    {
        var module = try bisectTestBuildInlineModule(allocator);
        defer module.deinit();

        const spec: PassBisectSpec = .{ .skip_inline_small = null };
        _ = try runPassesWithOptions(&module, no_passes, allocator, .{ .bisect = spec, .module_idx = 0 });

        try std.testing.expectEqual(@as(usize, 1), module.functions.items[1].blocks.items.len);
        try std.testing.expect(module.functions.items[1].blocks.items[0].instructions.items[1].op == .call);
    }
}

test "PassBisectSpec: skip_promote_ssa gates SSA prelude" {
    const allocator = std.testing.allocator;
    const no_passes: []const PassFn = &.{};

    {
        var module = try bisectTestBuildLoopModule(allocator);
        defer module.deinit();

        _ = try runPassesWithOptions(&module, no_passes, allocator, .{});

        try std.testing.expect(module.functions.items[0].local_count > 1);
        try std.testing.expect(!bisectTestModuleHasPhi(&module));
    }
    {
        var module = try bisectTestBuildLoopModule(allocator);
        defer module.deinit();

        const spec: PassBisectSpec = .{ .skip_promote_ssa = .{} };
        _ = try runPassesWithOptions(&module, no_passes, allocator, .{ .bisect = spec });

        try std.testing.expectEqual(@as(u32, 1), module.functions.items[0].local_count);
        try std.testing.expect(!bisectTestModuleHasPhi(&module));
    }
}

test "PassBisectSpec: skip_promote_ssa func_filter only gates matching funcs" {
    const allocator = std.testing.allocator;
    const no_passes: []const PassFn = &.{};
    var module = try bisectTestBuildLoopModule(allocator);
    defer module.deinit();

    var second = try bisectTestBuildLoopModule(allocator);
    defer second.deinit();
    var second_func = second.functions.pop().?;
    errdefer second_func.deinit();
    try module.functions.append(allocator, second_func);

    const fn1 = [_]u32{1};
    const spec: PassBisectSpec = .{ .skip_promote_ssa = .{ .func_filter = &fn1 } };
    _ = try runPassesWithOptions(&module, no_passes, allocator, .{ .bisect = spec });

    try std.testing.expect(module.functions.items[0].local_count > 1);
    try std.testing.expectEqual(@as(u32, 1), module.functions.items[1].local_count);
}

test "PassBisectSpec: skip_phis_to_locals forces promote skip in run loop" {
    const allocator = std.testing.allocator;
    const no_passes: []const PassFn = &.{};
    var module = try bisectTestBuildLoopModule(allocator);
    defer module.deinit();

    const spec: PassBisectSpec = .{ .skip_phis_to_locals = .{} };
    _ = try runPassesWithOptions(&module, no_passes, allocator, .{ .bisect = spec });

    try std.testing.expectEqual(@as(u32, 1), module.functions.items[0].local_count);
    try std.testing.expect(!bisectTestModuleHasPhi(&module));
}

test "constantFold: eqz on constant" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v0 = func.newVReg();
    const v1 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = v0 });
    try block.append(.{ .op = .{ .eqz = v0 }, .dest = v1 });

    const changed = try constantFold(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expectEqual(ir.Inst.Op{ .iconst_32 = 1 }, block.instructions.items[1].op);
}

test "DCE: removes unused iconst" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v0 = func.newVReg();
    const v1 = func.newVReg(); // unused
    try block.append(.{ .op = .{ .iconst_32 = 42 }, .dest = v0 });
    try block.append(.{ .op = .{ .iconst_32 = 99 }, .dest = v1 });
    try block.append(.{ .op = .{ .ret = v0 } });

    try std.testing.expectEqual(@as(usize, 3), block.instructions.items.len);
    const changed = try deadCodeElimination(&func, allocator);
    try std.testing.expect(changed);
    // v1 (iconst 99) should be removed
    try std.testing.expectEqual(@as(usize, 2), block.instructions.items.len);
}

test "DCE: removes dest-less placeholder iconsts (#469)" {
    // Passes like `promoteLocalsToSSA` neutralise an instruction in
    // place by setting `inst.op = .{ .iconst_32 = 0 }` and
    // `inst.dest = null`. With the legacy "dest required" guard these
    // placeholders survived every subsequent pipeline iteration and
    // cluttered IR dumps for CoreMark's hot functions
    // (`core_state_transition` etc.). DCE must drop them.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v0 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 42 }, .dest = v0 });
    // Three dest-less placeholders sandwiched between live ops.
    try block.append(.{ .op = .{ .iconst_32 = 0 } });
    try block.append(.{ .op = .{ .iconst_32 = 0 } });
    try block.append(.{ .op = .{ .iconst_32 = 0 } });
    try block.append(.{ .op = .{ .ret = v0 } });

    try std.testing.expectEqual(@as(usize, 5), block.instructions.items.len);
    const changed = try deadCodeElimination(&func, allocator);
    try std.testing.expect(changed);
    // Only `iconst_32 42` and `ret v0` survive — the three placeholders
    // are gone.
    try std.testing.expectEqual(@as(usize, 2), block.instructions.items.len);
    try std.testing.expectEqual(ir.Inst.Op{ .iconst_32 = 42 }, block.instructions.items[0].op);
    try std.testing.expect(block.instructions.items[0].dest != null);
}

test "DCE: cascades after foldLoadStoreOffset-style rewrites (#469)" {
    // After a load/store-offset fold, the original `add v_a, v_base, vK`
    // becomes dead (v_a has zero uses because the load consumes v_base
    // directly with a baked-in offset). DCE must remove the add on its
    // first pass, then on the same call's fixpoint iteration also drop
    // the iconst_32 that defined vK — otherwise the asm leaks dead
    // `mov xN, #K` stomps documented in issue #469.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v_k = func.newVReg(); // iconst 16
    const v_base = func.newVReg();
    const v_addr = func.newVReg(); // = v_base + v_k, now dead
    const v_val = func.newVReg();

    try block.append(.{ .op = .{ .iconst_32 = 16 }, .dest = v_k, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_base, .type = .i32 });
    try block.append(.{
        .op = .{ .add = .{ .lhs = v_base, .rhs = v_k } },
        .dest = v_addr,
        .type = .i32,
    });
    // Mimic foldLoadStoreOffset's output: the load consumes v_base
    // directly, not v_addr. v_addr becomes dead.
    try block.append(.{
        .op = .{ .load = .{ .base = v_base, .offset = 16, .size = 4 } },
        .dest = v_val,
        .type = .i32,
    });
    try block.append(.{ .op = .{ .ret = v_val } });

    try std.testing.expectEqual(@as(usize, 5), block.instructions.items.len);
    const changed = try deadCodeElimination(&func, allocator);
    try std.testing.expect(changed);
    // Both the iconst_32 16 (v_k) AND the add (v_addr) must be gone.
    // What remains: v_base iconst, load, ret.
    try std.testing.expectEqual(@as(usize, 3), block.instructions.items.len);
    for (block.instructions.items) |inst| {
        try std.testing.expect(inst.op != .add);
        // The only surviving iconst_32 is v_base = 0.
        if (inst.dest) |d| {
            if (inst.op == .iconst_32) try std.testing.expectEqual(v_base, d);
        }
    }
}

test "DCE: preserves side-effect instructions" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v0 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 5 }, .dest = v0 });
    try block.append(.{ .op = .{ .global_set = .{ .idx = 0, .val = v0 } } }); // side effect
    try block.append(.{ .op = .{ .ret = null } });

    const changed = try deadCodeElimination(&func, allocator);
    try std.testing.expect(!changed); // nothing should be removed
    try std.testing.expectEqual(@as(usize, 3), block.instructions.items.len);
}

test "DCE: preserves call argument VRegs" {
    // Regression test: DCE must not remove instructions whose results
    // are passed as arguments to a call (unbounded VReg list).
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const arg0 = func.newVReg();
    const arg1 = func.newVReg();
    const args = try allocator.dupe(ir.VReg, &[_]ir.VReg{ arg0, arg1 });
    try block.append(.{ .op = .{ .iconst_32 = 10 }, .dest = arg0 });
    try block.append(.{ .op = .{ .iconst_32 = 20 }, .dest = arg1 });
    try block.append(.{ .op = .{ .call = .{ .func_idx = 0, .args = args } } });
    try block.append(.{ .op = .{ .ret = null } });

    const changed = try deadCodeElimination(&func, allocator);
    try std.testing.expect(!changed); // arg0 and arg1 are used by the call
    try std.testing.expectEqual(@as(usize, 4), block.instructions.items.len);
}

test "DCE: preserves call_indirect elem_idx and arg VRegs" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const elem = func.newVReg();
    const arg = func.newVReg();
    const call_args = try allocator.dupe(ir.VReg, &[_]ir.VReg{arg});
    try block.append(.{ .op = .{ .iconst_32 = 3 }, .dest = elem });
    try block.append(.{ .op = .{ .iconst_32 = 7 }, .dest = arg });
    try block.append(.{ .op = .{ .call_indirect = .{ .type_idx = 0, .elem_idx = elem, .args = call_args } } });
    try block.append(.{ .op = .{ .ret = null } });

    const changed = try deadCodeElimination(&func, allocator);
    try std.testing.expect(!changed); // elem and arg are both used
    try std.testing.expectEqual(@as(usize, 4), block.instructions.items.len);
}

test "DCE: preserves call_ref func_ref and arg VRegs" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const fref = func.newVReg();
    const arg = func.newVReg();
    const call_args = try allocator.dupe(ir.VReg, &[_]ir.VReg{arg});
    try block.append(.{ .op = .{ .iconst_32 = 5 }, .dest = fref });
    try block.append(.{ .op = .{ .iconst_32 = 9 }, .dest = arg });
    try block.append(.{ .op = .{ .call_ref = .{ .type_idx = 0, .func_ref = fref, .args = call_args } } });
    try block.append(.{ .op = .{ .ret = null } });

    const changed = try deadCodeElimination(&func, allocator);
    try std.testing.expect(!changed); // fref and arg are both used
    try std.testing.expectEqual(@as(usize, 4), block.instructions.items.len);
}

test "DCE: preserves ret_multi VRegs" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const ret_vals = try allocator.dupe(ir.VReg, &[_]ir.VReg{ v0, v1 });
    try block.append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0 });
    try block.append(.{ .op = .{ .iconst_32 = 2 }, .dest = v1 });
    try block.append(.{ .op = .{ .ret_multi = ret_vals } });

    const changed = try deadCodeElimination(&func, allocator);
    try std.testing.expect(!changed); // v0 and v1 are used by ret_multi
    try std.testing.expectEqual(@as(usize, 3), block.instructions.items.len);
}

test "CSE: deduplicates identical add" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg(); // add(v0, v1)
    const v3 = func.newVReg(); // add(v0, v1) — duplicate
    try block.append(.{ .op = .{ .iconst_32 = 10 }, .dest = v0 });
    try block.append(.{ .op = .{ .iconst_32 = 20 }, .dest = v1 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v2 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v3 });
    try block.append(.{ .op = .{ .ret = v3 } });

    const changed = try commonSubexprElimination(&func, allocator);
    try std.testing.expect(changed);

    // The ret should now reference v2 instead of v3
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v2 }, block.instructions.items[4].op);
}

test "CSE: cross-block CSE via dominator tree" {
    // b0 defines add(v0, v1) = v2; b0 branches to b1; b1 recomputes the
    // same add into v3. Since b0 dominates b1, the dominator-scoped CSE
    // rewrites v3's uses to v2.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    const v3 = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 10 }, .dest = v0 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 20 }, .dest = v1 });
    try func.getBlock(b0).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v2 });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v3 });
    try func.getBlock(b1).append(.{ .op = .{ .ret = v3 } });

    const changed = try commonSubexprElimination(&func, allocator);
    try std.testing.expect(changed);

    // b1's ret should now reference v2 (the dominator's def).
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v2 }, func.getBlock(b1).instructions.items[1].op);
}

test "CSE: sibling defs do not match at merge" {
    // b0 → {b1, b2} → b3. b1 and b2 each compute add(v0, v1) independently;
    // b3 recomputes it. Neither b1 nor b2 dominates b3 (b0 does), so neither
    // sibling def is visible when b3 is processed — b3's add must remain a
    // new def, NOT rewritten to a sibling's VReg.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const cond = func.newVReg();
    const v_b1 = func.newVReg();
    const v_b2 = func.newVReg();
    const v_b3 = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 10 }, .dest = v0 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 20 }, .dest = v1 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v_b1 });
    try func.getBlock(b1).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b2).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v_b2 });
    try func.getBlock(b2).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b3).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v_b3 });
    try func.getBlock(b3).append(.{ .op = .{ .ret = v_b3 } });

    _ = try commonSubexprElimination(&func, allocator);

    // b3's add must still produce v_b3 (not have been rewritten away), and
    // the ret must still reference v_b3.
    try std.testing.expectEqual(
        @as(?ir.VReg, v_b3),
        func.getBlock(b3).instructions.items[0].dest,
    );
    try std.testing.expectEqual(
        ir.Inst.Op{ .ret = v_b3 },
        func.getBlock(b3).instructions.items[1].op,
    );
    // Neither sibling should have been rewritten by the other.
    try std.testing.expectEqual(@as(?ir.VReg, v_b1), func.getBlock(b1).instructions.items[0].dest);
    try std.testing.expectEqual(@as(?ir.VReg, v_b2), func.getBlock(b2).instructions.items[0].dest);
}

test "CSE: type-sensitive — convert_i32_s to f32 vs f64 do not merge" {
    // Two `convert_i32_s` insts with the same source VReg but different
    // inst.type must NOT be CSE'd, because the frontend lowers
    // f32.convert_i32_s and f64.convert_i32_s to the same IR tag with
    // different types.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const src = func.newVReg();
    const v_f32 = func.newVReg();
    const v_f64 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 7 }, .dest = src });
    try block.append(.{ .op = .{ .convert_i32_s = src }, .dest = v_f32, .type = .f32 });
    try block.append(.{ .op = .{ .convert_i32_s = src }, .dest = v_f64, .type = .f64 });
    try block.append(.{ .op = .{ .ret = v_f64 } });

    _ = try commonSubexprElimination(&func, allocator);

    // v_f64 must not have been rewritten to v_f32.
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_f64 }, block.instructions.items[3].op);
    try std.testing.expectEqual(@as(?ir.VReg, v_f64), block.instructions.items[2].dest);
}

test "CSE: trapping int div_s is not deduplicated" {
    // Two identical i32 div_s must NOT be CSE'd because div_s traps on
    // zero divisor (hasSideEffect returns true for integer div_s). Both
    // defs must remain so both traps happen.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    const v3 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 10 }, .dest = v0 });
    try block.append(.{ .op = .{ .iconst_32 = 2 }, .dest = v1 });
    try block.append(.{ .op = .{ .div_s = .{ .lhs = v0, .rhs = v1 } }, .dest = v2, .type = .i32 });
    try block.append(.{ .op = .{ .div_s = .{ .lhs = v0, .rhs = v1 } }, .dest = v3, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v3 } });

    _ = try commonSubexprElimination(&func, allocator);

    // v3 must remain — ret still points to v3 and v3's def is still div_s.
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v3 }, block.instructions.items[4].op);
    try std.testing.expectEqual(@as(?ir.VReg, v3), block.instructions.items[3].dest);
}

test "CSE: loop header def rewritten in body (dom-scoped)" {
    // The loop header dominates the body, so the body's redundant add IS
    // rewritten to the header's def.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 1);
    defer func.deinit();

    const b0 = try func.newBlock();
    const h = try func.newBlock();
    const body = try func.newBlock();
    const exit = try func.newBlock();
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v_h = func.newVReg();
    const cond = func.newVReg();
    const v_body = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 10 }, .dest = v0 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 20 }, .dest = v1 });
    try func.getBlock(b0).append(.{ .op = .{ .br = h } });

    try func.getBlock(h).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v_h });
    try func.getBlock(h).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond });
    try func.getBlock(h).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = body, .else_block = exit } } });

    try func.getBlock(body).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v_body });
    try func.getBlock(body).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_body } } });
    try func.getBlock(body).append(.{ .op = .{ .br = h } });

    try func.getBlock(exit).append(.{ .op = .{ .ret = v_h } });

    const changed = try commonSubexprElimination(&func, allocator);
    try std.testing.expect(changed);

    // local_set now references v_h (the header's dominating def).
    try std.testing.expectEqual(
        ir.Inst.Op{ .local_set = .{ .idx = 0, .val = v_h } },
        func.getBlock(body).instructions.items[1].op,
    );
}

test "CSE: unreachable block is skipped" {
    // b0 → ret; b1 is unreachable and has an add that matches nothing.
    // Running CSE must not crash and must not touch b1.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .ret = null } });
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 10 }, .dest = v0 });
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 20 }, .dest = v1 });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v2 });
    try func.getBlock(b1).append(.{ .op = .{ .ret = v2 } });

    const changed = try commonSubexprElimination(&func, allocator);
    try std.testing.expect(!changed);

    // b1's add is untouched.
    try std.testing.expectEqual(@as(?ir.VReg, v2), func.getBlock(b1).instructions.items[2].dest);
}

test "CSE: diamond — dominator's def reaches both arms" {
    // b0 computes add(v0,v1)=v2, then branches to b1 and b2.
    // Both b1 and b2 recompute the same add. b0 dominates both,
    // so both should be rewritten to v2.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg(); // add in b0
    const cond = func.newVReg();
    const v_b1 = func.newVReg(); // redundant add in b1
    const v_b2 = func.newVReg(); // redundant add in b2

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 10 }, .dest = v0 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 20 }, .dest = v1 });
    try func.getBlock(b0).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v2 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v_b1 });
    try func.getBlock(b1).append(.{ .op = .{ .ret = v_b1 } });
    try func.getBlock(b2).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v_b2 });
    try func.getBlock(b2).append(.{ .op = .{ .ret = v_b2 } });
    try func.getBlock(b3).append(.{ .op = .{ .ret = null } }); // unused merge point

    const changed = try commonSubexprElimination(&func, allocator);
    try std.testing.expect(changed);

    // Both arms' rets should reference v2 from b0.
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v2 }, func.getBlock(b1).instructions.items[1].op);
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v2 }, func.getBlock(b2).instructions.items[1].op);
}

test "CSE: chain — grandparent dominates grandchild" {
    // b0 → b1 → b2. b0 computes add, b2 recomputes it.
    // b0 dominates b1, b1 dominates b2, so b0's def should reach b2.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v_b0 = func.newVReg();
    const v_b2 = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 5 }, .dest = v0 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 7 }, .dest = v1 });
    try func.getBlock(b0).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v_b0 });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });
    try func.getBlock(b1).append(.{ .op = .{ .br = b2 } });
    try func.getBlock(b2).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v_b2 });
    try func.getBlock(b2).append(.{ .op = .{ .ret = v_b2 } });

    const changed = try commonSubexprElimination(&func, allocator);
    try std.testing.expect(changed);

    // b2's ret should reference v_b0 from b0.
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_b0 }, func.getBlock(b2).instructions.items[1].op);
}

test "CSE: iconst_32 dedup across blocks" {
    // b0 defines iconst_32 42 = v0; b1 redefines iconst_32 42 = v1.
    // Since b0 dominates b1, v1's uses should be rewritten to v0.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const v0 = func.newVReg();
    const v1 = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 42 }, .dest = v0 });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 42 }, .dest = v1 });
    try func.getBlock(b1).append(.{ .op = .{ .ret = v1 } });

    const changed = try commonSubexprElimination(&func, allocator);
    try std.testing.expect(changed);

    // b1's ret should reference v0 from b0.
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v0 }, func.getBlock(b1).instructions.items[1].op);
}

test "combined pipeline: fold + DCE" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    const v3 = func.newVReg(); // unused
    try block.append(.{ .op = .{ .iconst_32 = 3 }, .dest = v0 });
    try block.append(.{ .op = .{ .iconst_32 = 4 }, .dest = v1 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v2 });
    try block.append(.{ .op = .{ .iconst_32 = 999 }, .dest = v3 }); // dead
    try block.append(.{ .op = .{ .ret = v2 } });

    // Fold: add(3,4) → 7
    _ = try constantFold(&func, allocator);
    // DCE: remove unused v0, v1, v3
    _ = try deadCodeElimination(&func, allocator);

    // Should have: iconst_32(7); ret v2
    try std.testing.expectEqual(@as(usize, 2), block.instructions.items.len);
    try std.testing.expectEqual(ir.Inst.Op{ .iconst_32 = 7 }, block.instructions.items[0].op);
}

test "replaceVReg: updates all uses" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0 });
    try block.append(.{ .op = .{ .iconst_32 = 2 }, .dest = v1 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v2 });
    try block.append(.{ .op = .{ .ret = v2 } });

    replaceVReg(&func, v0, v1); // replace v0 with v1

    const add = block.instructions.items[2].op.add;
    try std.testing.expectEqual(v1, add.lhs); // was v0, now v1
    try std.testing.expectEqual(v1, add.rhs); // was already v1
}

test "replaceVRegCount: reports only actual rewritten uses" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0 });
    try block.append(.{ .op = .{ .iconst_32 = 2 }, .dest = v1 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v2 });
    try block.append(.{ .op = .{ .ret = v2 } });

    try std.testing.expectEqual(@as(u32, 1), replaceVRegCount(&func, v0, v1));
    try std.testing.expectEqual(@as(u32, 0), replaceVRegCount(&func, v0, v1));
}

test "replaceVRegsCount: batches multiple aliases in one function scan" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    const v3 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0 });
    try block.append(.{ .op = .{ .iconst_32 = 2 }, .dest = v1 });
    try block.append(.{ .op = .{ .iconst_32 = 3 }, .dest = v2 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v2 } }, .dest = v3 });
    try block.append(.{ .op = .{ .ret = v0 } });

    var aliases = VRegAliasMap.init(allocator);
    defer aliases.deinit();
    try putVRegAlias(&aliases, v0, v1);
    try putVRegAlias(&aliases, v2, v1);

    try std.testing.expectEqual(@as(u32, 3), replaceVRegsCount(&func, &aliases));
    try std.testing.expectEqual(ir.Inst.Op{ .add = .{ .lhs = v1, .rhs = v1 } }, block.instructions.items[3].op);
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v1 }, block.instructions.items[4].op);
    try std.testing.expectEqual(@as(u32, 0), replaceVRegsCount(&func, &aliases));
}

// ── Block Reordering Tests ─────────────────────────────────────────────────

test "reorderBlocks: single block → identity" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    _ = try func.newBlock(); // block 0

    const order = try reorderBlocks(&func, allocator);
    defer allocator.free(order);
    try std.testing.expectEqual(@as(usize, 1), order.len);
    try std.testing.expectEqual(@as(ir.BlockId, 0), order[0]);
}

test "reorderBlocks: diamond CFG preserves RPO" {
    // CFG: 0 → {1,2}, 1 → 3, 2 → 3
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();

    const cond = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b1).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b2).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b3).append(.{ .op = .{ .ret = null } });

    const order = try reorderBlocks(&func, allocator);
    defer allocator.free(order);
    try std.testing.expectEqual(@as(usize, 4), order.len);
    // Block 0 must be first (entry)
    try std.testing.expectEqual(@as(ir.BlockId, 0), order[0]);
    // All 4 blocks present
    var seen = @as([4]bool, @splat(false));
    for (order) |bid| seen[bid] = true;
    for (seen) |s| try std.testing.expect(s);
    // Block 3 (merge) must come after both 1 and 2
    var pos: [4]usize = undefined;
    for (order, 0..) |bid, i| pos[bid] = i;
    try std.testing.expect(pos[3] > pos[1]);
    try std.testing.expect(pos[3] > pos[2]);
}

test "reorderBlocks: cold block sunk to end" {
    // CFG: 0 → {1(cold), 2}, 2 → ret
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock(); // cold (unreachable)
    const b2 = try func.newBlock(); // hot

    const cond = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b1).append(.{ .op = .{ .@"unreachable" = {} } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = null } });

    const order = try reorderBlocks(&func, allocator);
    defer allocator.free(order);
    try std.testing.expectEqual(@as(usize, 3), order.len);
    // Block 0 first
    try std.testing.expectEqual(@as(ir.BlockId, 0), order[0]);
    // Cold block 1 should be last
    try std.testing.expectEqual(@as(ir.BlockId, 1), order[order.len - 1]);
    // Hot block 2 should be second (right after entry)
    try std.testing.expectEqual(@as(ir.BlockId, 2), order[1]);
}

test "reorderBlocks: unreachable block appended at end" {
    // CFG: 0 → 1, block 2 is unreachable
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    _ = try func.newBlock(); // b2: unreachable, no edges to it

    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });
    try func.getBlock(b1).append(.{ .op = .{ .ret = null } });

    const order = try reorderBlocks(&func, allocator);
    defer allocator.free(order);
    try std.testing.expectEqual(@as(usize, 3), order.len);
    try std.testing.expectEqual(@as(ir.BlockId, 0), order[0]);
    try std.testing.expectEqual(@as(ir.BlockId, 1), order[1]);
    // Unreachable block 2 at end
    try std.testing.expectEqual(@as(ir.BlockId, 2), order[2]);
}

test "reorderBlocks: hot loop laid out before cold throw (issue #388)" {
    // Sketches a typical "checked arithmetic in a loop" pattern:
    //   b0 (entry) → b1 (loop header)
    //   b1 → b2 (loop body, back-edges to b1) | b3 (loop exit)
    //   b3 → b4 (normal return) | b5 (overflow → unreachable)
    //
    // Expected layout invariants after `reorderBlocks`:
    //   * Entry comes first.
    //   * The hot loop {b1, b2} is laid out contiguously, with b2 (the
    //     back-edge body) placed directly after b1 so the back-edge
    //     becomes a fall-through-like short branch.
    //   * The cold/trap block b5 lands after every hot block.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock(); // loop header
    const b2 = try func.newBlock(); // loop body
    const b3 = try func.newBlock(); // loop exit
    const b4 = try func.newBlock(); // normal return
    const b5 = try func.newBlock(); // overflow → unreachable

    const c0 = func.newVReg();
    const c1 = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 1 }, .dest = c0 });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = c0, .then_block = b2, .else_block = b3 } } });
    try func.getBlock(b2).append(.{ .op = .{ .br = b1 } });
    try func.getBlock(b3).append(.{ .op = .{ .iconst_32 = 1 }, .dest = c1 });
    try func.getBlock(b3).append(.{ .op = .{ .br_if = .{ .cond = c1, .then_block = b4, .else_block = b5 } } });
    try func.getBlock(b4).append(.{ .op = .{ .ret = null } });
    try func.getBlock(b5).append(.{ .op = .{ .@"unreachable" = {} } });

    const order = try reorderBlocks(&func, allocator);
    defer allocator.free(order);
    try std.testing.expectEqual(@as(usize, 6), order.len);

    var pos: [6]usize = undefined;
    for (order, 0..) |bid, i| pos[bid] = i;

    // Entry is first.
    try std.testing.expectEqual(@as(ir.BlockId, 0), order[0]);
    // Loop header and body are adjacent, with body right after header.
    try std.testing.expectEqual(pos[b1] + 1, pos[b2]);
    // Hot path (everything except b5) precedes the cold trap.
    try std.testing.expect(pos[b5] > pos[b0]);
    try std.testing.expect(pos[b5] > pos[b1]);
    try std.testing.expect(pos[b5] > pos[b2]);
    try std.testing.expect(pos[b5] > pos[b3]);
    try std.testing.expect(pos[b5] > pos[b4]);
    // b5 (containing .@"unreachable") is the very last block.
    try std.testing.expectEqual(@as(ir.BlockId, b5), order[order.len - 1]);
}

test "reorderBlocks: loop body stays contiguous when inner branch exits loop" {
    // CFG:
    //   b0 (entry) -> b1 (loop header)
    //   b1 -> b2 (in-loop check) | b3 (in-loop alt)
    //   b2 -> b5 (loop exit) | b4 (loop latch)
    //   b3 -> b4 (loop latch)
    //   b4 -> b1 (backedge)
    //   b5 -> ret
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();
    const b4 = try func.newBlock();
    const b5 = try func.newBlock();

    const c1 = func.newVReg();
    const c2 = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 1 }, .dest = c1 });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = c1, .then_block = b2, .else_block = b3 } } });
    try func.getBlock(b2).append(.{ .op = .{ .iconst_32 = 0 }, .dest = c2 });
    try func.getBlock(b2).append(.{ .op = .{ .br_if = .{ .cond = c2, .then_block = b5, .else_block = b4 } } });
    try func.getBlock(b3).append(.{ .op = .{ .br = b4 } });
    try func.getBlock(b4).append(.{ .op = .{ .br = b1 } });
    try func.getBlock(b5).append(.{ .op = .{ .ret = null } });

    const order = try reorderBlocks(&func, allocator);
    defer allocator.free(order);
    try std.testing.expectEqual(@as(usize, 6), order.len);

    var pos: [6]usize = undefined;
    for (order, 0..) |bid, i| pos[bid] = i;

    // Loop exit b5 must come strictly after ALL loop blocks {b1, b2, b3, b4}.
    try std.testing.expect(pos[b5] > pos[b1]);
    try std.testing.expect(pos[b5] > pos[b2]);
    try std.testing.expect(pos[b5] > pos[b3]);
    try std.testing.expect(pos[b5] > pos[b4]);
}

test "strengthReduceMul: mul(x, 8) → shl(x, 3)" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v_x = func.newVReg(); // param (fake)
    const v_c = func.newVReg();
    const v_r = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 8 }, .dest = v_c });
    try block.append(.{ .op = .{ .mul = .{ .lhs = v_x, .rhs = v_c } }, .dest = v_r });
    try block.append(.{ .op = .{ .ret = v_r } });

    const changed = try strengthReduceMul(&func, allocator);
    try std.testing.expect(changed);

    // Block should now be: iconst_32=8, iconst_32=3, shl(v_x, new_vreg), ret
    try std.testing.expectEqual(@as(usize, 4), block.instructions.items.len);
    try std.testing.expectEqual(ir.Inst.Op{ .iconst_32 = 3 }, block.instructions.items[1].op);
    const shl = block.instructions.items[2];
    switch (shl.op) {
        .shl => |bin| {
            try std.testing.expectEqual(v_x, bin.lhs);
            try std.testing.expectEqual(block.instructions.items[1].dest.?, bin.rhs);
        },
        else => try std.testing.expect(false),
    }
    try std.testing.expectEqual(v_r, shl.dest.?);
}

test "strengthReduceMul: commutative mul(C, x)" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v_x = func.newVReg();
    const v_c = func.newVReg();
    const v_r = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 16 }, .dest = v_c });
    try block.append(.{ .op = .{ .mul = .{ .lhs = v_c, .rhs = v_x } }, .dest = v_r });
    try block.append(.{ .op = .{ .ret = v_r } });

    const changed = try strengthReduceMul(&func, allocator);
    try std.testing.expect(changed);
    const shl = block.instructions.items[2];
    switch (shl.op) {
        .shl => |bin| try std.testing.expectEqual(v_x, bin.lhs),
        else => try std.testing.expect(false),
    }
    try std.testing.expectEqual(ir.Inst.Op{ .iconst_32 = 4 }, block.instructions.items[1].op);
}

test "strengthReduceMul: i64 mul by power of two" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v_x = func.newVReg();
    const v_c = func.newVReg();
    const v_r = func.newVReg();
    try block.append(.{ .op = .{ .iconst_64 = 1 << 40 }, .dest = v_c, .type = .i64 });
    try block.append(.{
        .op = .{ .mul = .{ .lhs = v_x, .rhs = v_c } },
        .dest = v_r,
        .type = .i64,
    });
    try block.append(.{ .op = .{ .ret = v_r } });

    const changed = try strengthReduceMul(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expectEqual(ir.Inst.Op{ .iconst_64 = 40 }, block.instructions.items[1].op);
    try std.testing.expectEqual(ir.IrType.i64, block.instructions.items[1].type);
    try std.testing.expectEqual(ir.IrType.i64, block.instructions.items[2].type);
}

test "strengthReduceMul: does not rewrite mul by non-power-of-two" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v_x = func.newVReg();
    const v_c = func.newVReg();
    const v_r = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 3 }, .dest = v_c });
    try block.append(.{ .op = .{ .mul = .{ .lhs = v_x, .rhs = v_c } }, .dest = v_r });
    try block.append(.{ .op = .{ .ret = v_r } });

    const changed = try strengthReduceMul(&func, allocator);
    try std.testing.expect(!changed);
    try std.testing.expectEqual(@as(usize, 3), block.instructions.items.len);
    switch (block.instructions.items[1].op) {
        .mul => {},
        else => try std.testing.expect(false),
    }
}

test "strengthReduceMul: skips C=1 and C=0 and negatives" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v_x = func.newVReg();
    const v_c0 = func.newVReg();
    const v_c1 = func.newVReg();
    const v_cneg = func.newVReg();
    const v_r0 = func.newVReg();
    const v_r1 = func.newVReg();
    const v_rn = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_c0 });
    try block.append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_c1 });
    try block.append(.{ .op = .{ .iconst_32 = -4 }, .dest = v_cneg });
    try block.append(.{ .op = .{ .mul = .{ .lhs = v_x, .rhs = v_c0 } }, .dest = v_r0 });
    try block.append(.{ .op = .{ .mul = .{ .lhs = v_x, .rhs = v_c1 } }, .dest = v_r1 });
    try block.append(.{ .op = .{ .mul = .{ .lhs = v_x, .rhs = v_cneg } }, .dest = v_rn });
    try block.append(.{ .op = .{ .ret = v_r0 } });

    const changed = try strengthReduceMul(&func, allocator);
    try std.testing.expect(!changed);
}

test "strengthReduceMul: i32 does not rewrite shift >= 32" {
    // 2^32 fits in i64 but is illegal as an i32 shift amount.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v_x = func.newVReg();
    const v_c = func.newVReg();
    const v_r = func.newVReg();
    // i32 iconst; value 1<<31 = -2147483648 as i32 → still a power of two,
    // and 31 is a legal shift amount, so this should rewrite.
    try block.append(.{ .op = .{ .iconst_32 = @bitCast(@as(u32, 1) << 31) }, .dest = v_c });
    try block.append(.{ .op = .{ .mul = .{ .lhs = v_x, .rhs = v_c } }, .dest = v_r });
    try block.append(.{ .op = .{ .ret = v_r } });

    const changed = try strengthReduceMul(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expectEqual(ir.Inst.Op{ .iconst_32 = 31 }, block.instructions.items[1].op);
}

test "hoistLoopBoundsChecks: header load hoisted to preheader" {
    // b0 (preheader) → b1 (header) → b2 (body) → b1 or b3 (exit).
    // Header has a load with loop-invariant base, body (which every
    // entry to the loop reaches before it can exit) has another.
    // The pass should scan both entry-path blocks, derive max_end=8,
    // insert a guard load in b0, and mark both loads bounds_known.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();

    const v_base = func.newVReg();
    const cond = func.newVReg();
    const v_hdr = func.newVReg();
    const v_body = func.newVReg();

    // b0 (preheader): define base, unconditional br to header.
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 100 }, .dest = v_base });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    // b1 (header): load base+0 size=4.
    try func.getBlock(b1).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_hdr, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .br = b2 } });

    // b2 (body): load base+4 size=4, then loop or exit. b2 dominates
    // the latch and the exit (itself), so it is on the entry path and
    // contributes to the invariant-base scan.
    try func.getBlock(b2).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 4, .size = 4 } }, .dest = v_body, .type = .i32 });
    try func.getBlock(b2).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond });
    try func.getBlock(b2).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = b1, .else_block = b3 } } });

    // b3 (exit).
    try func.getBlock(b3).append(.{ .op = .{ .ret = v_hdr } });

    const changed = try hoistLoopBoundsChecks(&func, allocator);
    try std.testing.expect(changed);

    // Preheader should now have 3 instructions: iconst, guard load, br.
    try std.testing.expectEqual(@as(usize, 3), func.getBlock(b0).instructions.items.len);
    // Guard load checked_end = max(header end=4, body end=8) = 8.
    const guard = func.getBlock(b0).instructions.items[1];
    try std.testing.expectEqual(@as(u64, 8), guard.op.load.checked_end);
    try std.testing.expectEqual(v_base, guard.op.load.base);
    // Both accesses are on the entry path → both marked bounds_known.
    try std.testing.expect(func.getBlock(b1).instructions.items[0].op.load.bounds_known);
    try std.testing.expect(func.getBlock(b2).instructions.items[0].op.load.bounds_known);
}

test "hoistLoopBoundsChecks: each memory gets a guard of its own" {
    // b0 (preheader) → b1 (header, loop) → b2 (exit). The header reads one
    // base in memory 1, then in memory 0, so each needs its own guard.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const v_base = func.newVReg();
    const v_one = func.newVReg();
    const v_zero = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 100 }, .dest = v_base });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });
    try func.getBlock(b1).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 64, .size = 8, .memory_idx = 1 } }, .dest = v_one, .type = .i64 });
    try func.getBlock(b1).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_zero, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v_zero, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = v_zero } });

    try std.testing.expect(try hoistLoopBoundsChecks(&func, allocator));
    const ph = func.getBlock(b0).instructions.items;
    try std.testing.expectEqual(@as(usize, 4), ph.len);
    try std.testing.expectEqual(@as(u32, 0), ph[1].op.load.memory_idx);
    try std.testing.expectEqual(@as(u64, 4), ph[1].op.load.checked_end);
    try std.testing.expectEqual(@as(u32, 1), ph[2].op.load.memory_idx);
    try std.testing.expectEqual(@as(u64, 72), ph[2].op.load.checked_end);
}

test "elideRedundantBoundsChecks: a check of one memory proves nothing about another" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const block = func.getBlock(b0);
    const v_base = func.newVReg();
    const v_a = func.newVReg();
    const v_b = func.newVReg();
    const v_c = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_base, .type = .i32 });
    try block.append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 8, .memory_idx = 1 } }, .dest = v_a, .type = .i64 });
    try block.append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_b, .type = .i32 });
    try block.append(.{ .op = .{ .load = .{ .base = v_base, .offset = 4, .size = 4, .memory_idx = 1 } }, .dest = v_c, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_b } });

    _ = try elideRedundantBoundsChecks(&func, allocator);
    const insts = block.instructions.items;
    try std.testing.expect(!insts[2].op.load.bounds_known);
    try std.testing.expectEqual(@as(u64, 0), insts[2].op.load.checked_end);
    try std.testing.expect(insts[3].op.load.bounds_known);
}

test "hoistLoopBoundsChecks: widens to cover multiple header accesses" {
    // Header has two loads: base+0/4 and base+4/4. Guard should have
    // checked_end = 8, covering both. Body load at base+2/2 (end=4 ≤ 8)
    // should also be marked bounds_known.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();

    const v_base = func.newVReg();
    const cond = func.newVReg();
    const v_a = func.newVReg();
    const v_b = func.newVReg();
    const v_c = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 100 }, .dest = v_base });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    try func.getBlock(b1).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_a, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 4, .size = 4 } }, .dest = v_b, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = b2, .else_block = b3 } } });

    try func.getBlock(b2).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 2, .size = 2 } }, .dest = v_c, .type = .i32 });
    try func.getBlock(b2).append(.{ .op = .{ .br = b1 } });

    try func.getBlock(b3).append(.{ .op = .{ .ret = v_a } });

    const changed = try hoistLoopBoundsChecks(&func, allocator);
    try std.testing.expect(changed);

    // Guard's checked_end should be max(0+4, 4+4) = 8.
    const guard = func.getBlock(b0).instructions.items[1];
    try std.testing.expectEqual(@as(u64, 8), guard.op.load.checked_end);
    // Both header loads should be bounds_known.
    try std.testing.expect(func.getBlock(b1).instructions.items[0].op.load.bounds_known);
    try std.testing.expect(func.getBlock(b1).instructions.items[1].op.load.bounds_known);
    // Body load end=4 ≤ 8, should be bounds_known.
    try std.testing.expect(func.getBlock(b2).instructions.items[0].op.load.bounds_known);
}

test "hoistLoopBoundsChecks: non-invariant base skipped" {
    // Header load's base is defined inside the loop → not loop-invariant.
    // The pass should not hoist.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const v_base = func.newVReg();
    const cond = func.newVReg();
    const v_ld = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    // Base defined in header (inside loop).
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 100 }, .dest = v_base });
    try func.getBlock(b1).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_ld, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = b1, .else_block = b2 } } });

    try func.getBlock(b2).append(.{ .op = .{ .ret = v_ld } });

    const changed = try hoistLoopBoundsChecks(&func, allocator);
    try std.testing.expect(!changed);
    // Preheader unchanged (just the br).
    try std.testing.expectEqual(@as(usize, 1), func.getBlock(b0).instructions.items.len);
}

test "hoistLoopBoundsChecks: call before load stops scan" {
    // Header has a call before the load → fence stops scan.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const v_base = func.newVReg();
    const cond = func.newVReg();
    const v_ld = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 100 }, .dest = v_base });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    // Header: call first, then load.
    try func.getBlock(b1).append(.{ .op = .{ .call = .{ .func_idx = 0 } } });
    try func.getBlock(b1).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_ld, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = b1, .else_block = b2 } } });

    try func.getBlock(b2).append(.{ .op = .{ .ret = v_ld } });

    const changed = try hoistLoopBoundsChecks(&func, allocator);
    try std.testing.expect(!changed);
}

test "hoistLoopBoundsChecks: non-dedicated preheader skipped" {
    // Preheader has br_if (two successors) → not dedicated → skip.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();

    const v_base = func.newVReg();
    const cond = func.newVReg();
    const cond2 = func.newVReg();
    const v_ld = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 100 }, .dest = v_base });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond });
    // br_if → header or skip: not a dedicated preheader.
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = b1, .else_block = b3 } } });

    try func.getBlock(b1).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_ld, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond2 });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = cond2, .then_block = b1, .else_block = b2 } } });

    try func.getBlock(b2).append(.{ .op = .{ .ret = v_ld } });
    try func.getBlock(b3).append(.{ .op = .{ .ret = null } });

    const changed = try hoistLoopBoundsChecks(&func, allocator);
    try std.testing.expect(!changed);
}

test "hoistLoopBoundsChecks: H5 body-only invariant base on the loop entry path" {
    // The header has no memory access; the body block every entry reaches
    // before it can exit has a load with a loop-invariant base. The pre-#470
    // header-only scan would skip this loop. The entry-path scan picks up
    // the body's invariant access and marks it.
    //
    // CFG: b0 (preheader) → b1 (header, br b2) → b2 (body, load + br_if
    // to b1/b3); b3 (exit). b2 qualifies since it dominates the only
    // latch and the only exiting block (itself).
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();

    const v_base = func.newVReg();
    const cond = func.newVReg();
    const v_body = func.newVReg();

    // b0 (preheader): define invariant base, br to header.
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 100 }, .dest = v_base });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    // b1 (header): no memory access.
    try func.getBlock(b1).append(.{ .op = .{ .br = b2 } });

    // b2 (body): load on the invariant base, then loop or exit.
    try func.getBlock(b2).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_body, .type = .i32 });
    try func.getBlock(b2).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond });
    try func.getBlock(b2).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = b1, .else_block = b3 } } });

    try func.getBlock(b3).append(.{ .op = .{ .ret = null } });

    const changed = try hoistLoopBoundsChecks(&func, allocator);
    try std.testing.expect(changed);
    // Guard inserted in preheader.
    try std.testing.expectEqual(@as(usize, 3), func.getBlock(b0).instructions.items.len);
    try std.testing.expectEqual(@as(u64, 4), func.getBlock(b0).instructions.items[1].op.load.checked_end);
    // Body load marked bounds_known.
    try std.testing.expect(func.getBlock(b2).instructions.items[0].op.load.bounds_known);
}

test "hoistLoopBoundsChecks: H4 loop-variant base in body not hoisted" {
    // Body's load uses a base that is redefined inside the loop (the
    // CoreMark linked-list `p = p->next` pattern reduced). The base
    // VReg is defined in the body, not outside, so the pass correctly
    // refuses to hoist — no preheader guard, no bounds_known mark.
    //
    // CFG: b0 (preheader, br b1) → b1 (header, br b2) → b2
    // (body: define new base via load, then load via it, br_if b1/b3).
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();

    const v_init = func.newVReg();
    const cond = func.newVReg();
    const v_next = func.newVReg();
    const v_val = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 100 }, .dest = v_init });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    try func.getBlock(b1).append(.{ .op = .{ .br = b2 } });

    // Body redefines the base (linked-list `p = p->next`): the v_next
    // VReg is defined inside the loop, then used as base for v_val.
    try func.getBlock(b2).append(.{ .op = .{ .load = .{ .base = v_init, .offset = 0, .size = 4 } }, .dest = v_next, .type = .i32 });
    try func.getBlock(b2).append(.{ .op = .{ .load = .{ .base = v_next, .offset = 8, .size = 4 } }, .dest = v_val, .type = .i32 });
    try func.getBlock(b2).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond });
    try func.getBlock(b2).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = b1, .else_block = b3 } } });

    try func.getBlock(b3).append(.{ .op = .{ .ret = null } });

    const changed = try hoistLoopBoundsChecks(&func, allocator);
    // v_init IS invariant and used in body — the entry-path scan
    // picks it up and marks the first body load (offset+size=4 ≤ 4).
    try std.testing.expect(changed);
    try std.testing.expect(func.getBlock(b2).instructions.items[0].op.load.bounds_known);
    // The second body load uses v_next (loop-variant): MUST NOT be
    // marked. This is the H4 / linked-list pattern the pass correctly
    // cannot help with.
    try std.testing.expect(!func.getBlock(b2).instructions.items[1].op.load.bounds_known);
}

test "hoistLoopBoundsChecks: H3 synthesized preheader is recognised" {
    // PR #490 Stage B synthesises a preheader when the wasm front-end
    // produced a `br_if` directly into the loop header. Since LICM
    // (`hoistLoopInvariantCode`) runs before `hoistLoopBoundsChecks`
    // in the pipeline, by the time this pass runs the synthesised
    // preheader exists and looks like any other dedicated preheader.
    // This test exercises the integration: an entry that's a `br_if`
    // into the header gets a preheader synthesised by LICM, and the
    // bounds-check pass then operates on it.
    //
    // The loop body includes a store so LICM Stage C does NOT also
    // hoist the load (we want the load to survive into the body so
    // hoistLoopBoundsChecks has something to mark bounds_known).
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock(); // entry; br_if into b1 or b3
    const b1 = try func.newBlock(); // loop header
    const b2 = try func.newBlock(); // loop body / latch
    const b3 = try func.newBlock(); // exit

    const v_base = func.newVReg();
    const v_other = func.newVReg();
    const cond_entry = func.newVReg();
    const cond_loop = func.newVReg();
    const v_load = func.newVReg();
    const v_zero = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 100 }, .dest = v_base });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 200 }, .dest = v_other });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond_entry });
    // br_if directly into loop header — no dedicated preheader yet.
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = cond_entry, .then_block = b1, .else_block = b3 } } });

    try func.getBlock(b1).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_load, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond_loop });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = cond_loop, .then_block = b2, .else_block = b3 } } });

    // Store in the body disqualifies the header load from LICM Stage C
    // speculative hoist (presence of any store/memory-mutating op in
    // the loop blocks).
    try func.getBlock(b2).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_zero });
    try func.getBlock(b2).append(.{ .op = .{ .store = .{ .base = v_other, .offset = 0, .size = 4, .val = v_zero } } });
    try func.getBlock(b2).append(.{ .op = .{ .br = b1 } });
    try func.getBlock(b3).append(.{ .op = .{ .ret = null } });

    // Step 1: LICM runs, synthesising a preheader before the header.
    _ = try hoistLoopInvariantCode(&func, allocator);

    // Step 2: bounds-check pass should now see the synthesised
    // preheader and fire on the header load.
    const changed = try hoistLoopBoundsChecks(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expect(func.getBlock(b1).instructions.items[0].op.load.bounds_known);
}

test "hoistLoopBoundsChecks: H2 fence in body must-execute block halts scan" {
    // Must-execute body contains a call before its load. The call is a
    // fence: scan halts globally. Header's invariant load (before the
    // fence) still gets hoisted; the post-fence body load does not.
    //
    // CFG: b0 (preheader) → b1 (header, load+br_if) → b2 (body, call,
    // load, br b1) → b1; b3 exit.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();

    const v_base = func.newVReg();
    const cond = func.newVReg();
    const v_hdr = func.newVReg();
    const v_body = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 100 }, .dest = v_base });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    try func.getBlock(b1).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_hdr, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = b2, .else_block = b3 } } });

    try func.getBlock(b2).append(.{ .op = .{ .call = .{ .func_idx = 0 } } });
    try func.getBlock(b2).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 16, .size = 4 } }, .dest = v_body, .type = .i32 });
    try func.getBlock(b2).append(.{ .op = .{ .br = b1 } });

    try func.getBlock(b3).append(.{ .op = .{ .ret = v_hdr } });

    const changed = try hoistLoopBoundsChecks(&func, allocator);
    try std.testing.expect(changed);
    // Header load (before the body's fence) was scanned and is marked.
    try std.testing.expect(func.getBlock(b1).instructions.items[0].op.load.bounds_known);
    // Body load (after the call fence) — its end=20 was NOT added to
    // base_max, and since the existing body-marking step caps at
    // header's max_end=4, end=20 > 4 → not marked.
    try std.testing.expect(!func.getBlock(b2).instructions.items[1].op.load.bounds_known);
}

test "hoistLoopBoundsChecks: H5 body access in conditional (non-must-execute) block NOT hoisted" {
    // Body block is conditional (only entered through a br_if from the
    // header), so the access in it is NOT trap-equivalent to a
    // preheader check — that block does not dominate the latch.
    // Pass must skip; otherwise iter 1 would trap even when the
    // conditional block is never entered.
    //
    // CFG: b0 (ph) → b1 (header, br_if to b2 or b4) → b2 (conditional,
    // load, br b4) → b4 (latch, br b1); b3 exit. b2 has invariant base
    // access but does NOT dominate the latch b4 (b4 is reachable from
    // b1 directly via the else branch).
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();
    const b4 = try func.newBlock();

    const v_base = func.newVReg();
    const cond_in = func.newVReg();
    const cond_branch = func.newVReg();
    const cond_exit = func.newVReg();
    const v_load = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 100 }, .dest = v_base });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond_branch });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = cond_branch, .then_block = b2, .else_block = b4 } } });

    // Conditional block: load only happens when branch taken.
    try func.getBlock(b2).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_load, .type = .i32 });
    try func.getBlock(b2).append(.{ .op = .{ .br = b4 } });

    // Latch: loop-back conditional.
    try func.getBlock(b4).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond_in });
    try func.getBlock(b4).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond_exit });
    try func.getBlock(b4).append(.{ .op = .{ .br_if = .{ .cond = cond_exit, .then_block = b1, .else_block = b3 } } });

    try func.getBlock(b3).append(.{ .op = .{ .ret = null } });

    const changed = try hoistLoopBoundsChecks(&func, allocator);
    // No must-execute block has memory access (b2 is conditional, b4
    // has no load, b1 has no load) — pass must NOT fire.
    try std.testing.expect(!changed);
    try std.testing.expect(!func.getBlock(b2).instructions.items[0].op.load.bounds_known);
}

test "bounds passes wait for exactly the accesses they understand" {
    inline for (@typeInfo(ir.Inst.Op).@"union".field_names, @typeInfo(ir.Inst.Op).@"union".field_types) |name, Payload| {
        var inst: ir.Inst = .{ .op = @unionInit(ir.Inst.Op, name, std.mem.zeroes(Payload)) };
        try std.testing.expectEqual(trap_order.memAccess(&inst) != null, scalar_access.contains(inst.op));
    }
}

test "elideRedundantBoundsChecks: back-to-back loads on same base" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v_base = func.newVReg();
    const v_a = func.newVReg();
    const v_b = func.newVReg();
    const v_c = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_base });
    try block.append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_a, .type = .i32 });
    try block.append(.{ .op = .{ .load = .{ .base = v_base, .offset = 4, .size = 4 } }, .dest = v_b, .type = .i32 });
    try block.append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 8 } }, .dest = v_c, .type = .i64 });
    try block.append(.{ .op = .{ .ret = v_c } });

    const changed = try elideRedundantBoundsChecks(&func, allocator);
    try std.testing.expect(changed);
    // With widening: first load (end=4) is widened to checked_end=8 covering
    // all three. Second (end=8) and third (end=8) are both elided.
    try std.testing.expect(!block.instructions.items[1].op.load.bounds_known);
    try std.testing.expectEqual(@as(u64, 8), block.instructions.items[1].op.load.checked_end);
    try std.testing.expect(block.instructions.items[2].op.load.bounds_known);
    try std.testing.expect(block.instructions.items[3].op.load.bounds_known);

    const changed_again = try elideRedundantBoundsChecks(&func, allocator);
    try std.testing.expect(!changed_again);
}

test "hoistLoopInvariantCode: pure add with invariant operands hoisted" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const v0 = func.newVReg();
    const v1 = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 10 }, .dest = v0, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 20 }, .dest = v1, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    const v2 = func.newVReg();
    const v3 = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v2, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .eqz = v2 }, .dest = v3 });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v3, .then_block = b2, .else_block = b1 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = v2 } });

    const changed = try hoistLoopInvariantCode(&func, allocator);
    try std.testing.expect(changed);
    var found_add = false;
    for (func.getBlock(b0).instructions.items) |inst| {
        if (inst.op == .add) {
            found_add = true;
            break;
        }
    }
    try std.testing.expect(found_add);
    var hdr_has_add = false;
    for (func.getBlock(b1).instructions.items) |inst| {
        if (inst.op == .add) {
            hdr_has_add = true;
            break;
        }
    }
    try std.testing.expect(!hdr_has_add);
}

test "hoistLoopInvariantCode: cascading hoist" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const v0 = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    const v1 = func.newVReg();
    const v2 = func.newVReg();
    const v3 = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 2 }, .dest = v1, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v2, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .eqz = v2 }, .dest = v3 });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v3, .then_block = b2, .else_block = b1 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = v2 } });

    const changed = try hoistLoopInvariantCode(&func, allocator);
    try std.testing.expect(changed);
    var ph_has_add = false;
    for (func.getBlock(b0).instructions.items) |inst| {
        if (inst.op == .add) {
            ph_has_add = true;
            break;
        }
    }
    try std.testing.expect(ph_has_add);
}

test "hoistLoopInvariantCode: a rarely taken switch arm keeps its code" {
    const allocator = std.testing.allocator;
    // The arms of the wide switch run less often than the loop is entered,
    // those of the narrow one more often.
    for ([_]usize{ 2, 40 }, [_]bool{ true, false }) |arms, hoists_arm| {
        var func = ir.IrFunction.init(allocator, 0, 1, 0);
        defer func.deinit();
        const entry = try func.newBlock();
        const header = try func.newBlock();
        const latch = try func.newBlock();
        const exit = try func.newBlock();
        const x = func.newVReg();
        try func.getBlock(entry).append(.{ .op = .{ .iconst_32 = 10 }, .dest = x, .type = .i32 });
        try func.getBlock(entry).append(.{ .op = .{ .br = header } });

        const in_header = func.newVReg();
        const selector = func.newVReg();
        const targets = try allocator.alloc(ir.BlockId, arms);
        try func.owned_br_table_targets.append(allocator, targets);
        for (targets) |*t| t.* = try func.newBlock();
        try func.getBlock(header).append(.{ .op = .{ .add = .{ .lhs = x, .rhs = x } }, .dest = in_header, .type = .i32 });
        try func.getBlock(header).append(.{ .op = .{ .local_get = 0 }, .dest = selector, .type = .i32 });
        const arm = targets[0];
        const other = targets[1];
        try func.getBlock(header).append(.{ .op = .{ .br_table = .{ .index = selector, .targets = targets, .default = other } } });
        const in_arm = func.newVReg();
        try func.getBlock(arm).append(.{ .op = .{ .mul = .{ .lhs = x, .rhs = x } }, .dest = in_arm, .type = .i32 });
        try func.getBlock(arm).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = in_arm } } });
        try func.getBlock(arm).append(.{ .op = .{ .br = latch } });
        for (targets[1..]) |t| try func.getBlock(t).append(.{ .op = .{ .br = latch } });
        try func.getBlock(latch).append(.{ .op = .{ .br_if = .{ .cond = in_header, .then_block = header, .else_block = exit } } });
        try func.getBlock(exit).append(.{ .op = .{ .ret = in_header } });

        try std.testing.expect(try hoistLoopInvariantCode(&func, allocator));
        const inEntry = struct {
            fn find(f: *ir.IrFunction, v: ir.VReg) bool {
                for (f.getBlock(0).instructions.items) |inst| if (inst.dest == v) return true;
                return false;
            }
        }.find;
        try std.testing.expect(inEntry(&func, in_header));
        try std.testing.expectEqual(hoists_arm, inEntry(&func, in_arm));
    }
}

test "hoistLoopInvariantCode: a loop with a call keeps values cheaper to repeat than to reload" {
    const allocator = std.testing.allocator;
    for ([_]bool{ false, true }) |has_call| {
        var func = ir.IrFunction.init(allocator, 0, 1, 0);
        defer func.deinit();
        const entry = try func.newBlock();
        const loop = try func.newBlock();
        const exit = try func.newBlock();
        const x = func.newVReg();
        const eight = func.newVReg();
        const cheap = func.newVReg();
        const product = func.newVReg();
        try func.getBlock(entry).append(.{ .op = .{ .local_get = 0 }, .dest = x, .type = .i32 });
        try func.getBlock(entry).append(.{ .op = .{ .iconst_32 = 8 }, .dest = eight, .type = .i32 });
        try func.getBlock(entry).append(.{ .op = .{ .br = loop } });
        try func.getBlock(loop).append(.{ .op = .{ .add = .{ .lhs = x, .rhs = eight } }, .dest = cheap, .type = .i32 });
        try func.getBlock(loop).append(.{ .op = .{ .mul = .{ .lhs = cheap, .rhs = x } }, .dest = product, .type = .i32 });
        if (has_call) try func.getBlock(loop).append(.{ .op = .{ .call = .{ .func_idx = 0 } } });
        try func.getBlock(loop).append(.{ .op = .{ .br_if = .{ .cond = product, .then_block = loop, .else_block = exit } } });
        try func.getBlock(exit).append(.{ .op = .{ .ret = cheap } });

        try std.testing.expectEqual(!has_call, try hoistLoopInvariantCode(&func, allocator));
        try std.testing.expectEqual(cheap, func.getBlock(if (has_call) loop else entry).instructions.items[if (has_call) 0 else 2].dest);
    }
}

test "hoistLoopInvariantCode: trapping op not hoisted" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const v0 = func.newVReg();
    const v1 = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 10 }, .dest = v0, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v1, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    const v2 = func.newVReg();
    const v3 = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .div_u = .{ .lhs = v0, .rhs = v1 } }, .dest = v2, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .eqz = v2 }, .dest = v3 });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v3, .then_block = b2, .else_block = b1 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = v2 } });

    const changed = try hoistLoopInvariantCode(&func, allocator);
    try std.testing.expect(!changed);
    try std.testing.expect(func.getBlock(b1).instructions.items[0].op == .div_u);
}

test "hoistLoopInvariantCode: local_get hoisted when idx never set in loop" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 1);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    // preheader: br loop_header
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    // loop body reads local 0 (never written in loop) and branches back.
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v0, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .eqz = v0 }, .dest = v1 });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v1, .then_block = b2, .else_block = b1 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = v0 } });

    const changed = try hoistLoopInvariantCode(&func, allocator);
    try std.testing.expect(changed);

    var ph_has_local_get = false;
    for (func.getBlock(b0).instructions.items) |inst| {
        if (inst.op == .local_get) {
            ph_has_local_get = true;
            break;
        }
    }
    try std.testing.expect(ph_has_local_get);

    var body_has_local_get = false;
    for (func.getBlock(b1).instructions.items) |inst| {
        if (inst.op == .local_get) {
            body_has_local_get = true;
            break;
        }
    }
    try std.testing.expect(!body_has_local_get);
}

test "hoistLoopInvariantCode: local_get NOT hoisted when idx is local_set in loop" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 1);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    // loop body reads AND writes local 0, so local_get is not invariant.
    const v0 = func.newVReg();
    const v_one = func.newVReg();
    const v_next = func.newVReg();
    const v_cond = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v0, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_one, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v_one } }, .dest = v_next, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_next } } });
    try func.getBlock(b1).append(.{ .op = .{ .eqz = v_next }, .dest = v_cond });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b2, .else_block = b1 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = v_next } });

    _ = try hoistLoopInvariantCode(&func, allocator);

    // local_get must remain inside the loop body; add+iconst are also not
    // invariant (add depends on the loop-modified local).
    var body_has_local_get = false;
    for (func.getBlock(b1).instructions.items) |inst| {
        if (inst.op == .local_get) {
            body_has_local_get = true;
            break;
        }
    }
    try std.testing.expect(body_has_local_get);

    var ph_has_local_get = false;
    for (func.getBlock(b0).instructions.items) |inst| {
        if (inst.op == .local_get) {
            ph_has_local_get = true;
            break;
        }
    }
    try std.testing.expect(!ph_has_local_get);
}

test "hoistLoopInvariantCode: global_get hoisted when idx never set in loop and no calls" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    const v0 = func.newVReg();
    const v1 = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .global_get = 3 }, .dest = v0, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .eqz = v0 }, .dest = v1 });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v1, .then_block = b2, .else_block = b1 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = v0 } });

    const changed = try hoistLoopInvariantCode(&func, allocator);
    try std.testing.expect(changed);

    var ph_has_global_get = false;
    for (func.getBlock(b0).instructions.items) |inst| {
        if (inst.op == .global_get) {
            ph_has_global_get = true;
            break;
        }
    }
    try std.testing.expect(ph_has_global_get);

    var body_has_global_get = false;
    for (func.getBlock(b1).instructions.items) |inst| {
        if (inst.op == .global_get) {
            body_has_global_get = true;
            break;
        }
    }
    try std.testing.expect(!body_has_global_get);
}

test "hoistLoopInvariantCode: global_get NOT hoisted when idx is global_set in loop" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    const v0 = func.newVReg();
    const v_one = func.newVReg();
    const v_next = func.newVReg();
    const v_cond = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .global_get = 7 }, .dest = v0, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_one, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v_one } }, .dest = v_next, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .global_set = .{ .idx = 7, .val = v_next } } });
    try func.getBlock(b1).append(.{ .op = .{ .eqz = v_next }, .dest = v_cond });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b2, .else_block = b1 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = v_next } });

    _ = try hoistLoopInvariantCode(&func, allocator);

    var body_has_global_get = false;
    for (func.getBlock(b1).instructions.items) |inst| {
        if (inst.op == .global_get) {
            body_has_global_get = true;
            break;
        }
    }
    try std.testing.expect(body_has_global_get);
}

test "hoistLoopInvariantCode: global_get NOT hoisted when loop contains a call" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    const v0 = func.newVReg();
    const v1 = func.newVReg();
    // The call has no args and no result captured here; its presence alone
    // is what blocks hoisting global_get (the callee may global_set).
    try func.getBlock(b1).append(.{ .op = .{ .global_get = 2 }, .dest = v0, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .call = .{ .func_idx = 0 } } });
    try func.getBlock(b1).append(.{ .op = .{ .eqz = v0 }, .dest = v1 });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v1, .then_block = b2, .else_block = b1 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = v0 } });

    _ = try hoistLoopInvariantCode(&func, allocator);

    var body_has_global_get = false;
    for (func.getBlock(b1).instructions.items) |inst| {
        if (inst.op == .global_get) {
            body_has_global_get = true;
            break;
        }
    }
    try std.testing.expect(body_has_global_get);
}

test "hoistLoopInvariantCode: cascading via hoisted local_get exposes invariant add" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 1);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const v_k = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 42 }, .dest = v_k, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    // local_get of an untouched local + add with an external constant.
    // After local_get hoists, the add becomes loop-invariant and cascades.
    const v_lg = func.newVReg();
    const v_sum = func.newVReg();
    const v_cond = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_lg, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v_lg, .rhs = v_k } }, .dest = v_sum, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .eqz = v_sum }, .dest = v_cond });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b2, .else_block = b1 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = v_sum } });

    const changed = try hoistLoopInvariantCode(&func, allocator);
    try std.testing.expect(changed);

    var ph_has_add = false;
    for (func.getBlock(b0).instructions.items) |inst| {
        if (inst.op == .add) {
            ph_has_add = true;
            break;
        }
    }
    try std.testing.expect(ph_has_add);
}

test "hoistLoopInvariantCode: preheader synthesized when entry is br_if" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b_entry = try func.newBlock();
    const b_header = try func.newBlock();
    const b_exit = try func.newBlock();

    // Entry block conditionally enters the loop via br_if — no dedicated
    // preheader exists, so Stage A would skip this loop entirely.
    const v_gate = func.newVReg();
    const v_a = func.newVReg();
    const v_b = func.newVReg();
    try func.getBlock(b_entry).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_gate, .type = .i32 });
    try func.getBlock(b_entry).append(.{ .op = .{ .iconst_32 = 10 }, .dest = v_a, .type = .i32 });
    try func.getBlock(b_entry).append(.{ .op = .{ .iconst_32 = 20 }, .dest = v_b, .type = .i32 });
    try func.getBlock(b_entry).append(.{ .op = .{ .br_if = .{ .cond = v_gate, .then_block = b_header, .else_block = b_exit } } });

    // Loop body computes an invariant add and a self-edge back to header.
    const v_sum = func.newVReg();
    const v_cond = func.newVReg();
    try func.getBlock(b_header).append(.{ .op = .{ .add = .{ .lhs = v_a, .rhs = v_b } }, .dest = v_sum, .type = .i32 });
    try func.getBlock(b_header).append(.{ .op = .{ .eqz = v_sum }, .dest = v_cond });
    try func.getBlock(b_header).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b_exit, .else_block = b_header } } });
    try func.getBlock(b_exit).append(.{ .op = .{ .ret = v_a } });

    const blocks_before = func.blocks.items.len;
    const changed = try hoistLoopInvariantCode(&func, allocator);
    try std.testing.expect(changed);
    // A fresh preheader block must have been synthesized.
    try std.testing.expect(func.blocks.items.len == blocks_before + 1);

    // The entry's br_if must no longer point directly at the header on
    // its then-branch; instead, it routes through the synthesized
    // preheader. The else-branch (going to b_exit) must be untouched.
    const entry_term = func.getBlock(b_entry).instructions.items[func.getBlock(b_entry).instructions.items.len - 1];
    try std.testing.expect(entry_term.op == .br_if);
    try std.testing.expect(entry_term.op.br_if.then_block != b_header);
    try std.testing.expect(entry_term.op.br_if.else_block == b_exit);
    const ph_new = entry_term.op.br_if.then_block;

    // The synthesized preheader has `add` (hoisted) followed by `.br header`.
    const ph_block = func.getBlock(ph_new);
    var ph_has_add = false;
    var ph_last_is_br_header = false;
    for (ph_block.instructions.items, 0..) |inst, idx| {
        if (inst.op == .add) ph_has_add = true;
        if (idx == ph_block.instructions.items.len - 1) {
            ph_last_is_br_header = (inst.op == .br and inst.op.br == b_header);
        }
    }
    try std.testing.expect(ph_has_add);
    try std.testing.expect(ph_last_is_br_header);

    // Body must no longer contain the hoisted add.
    var body_has_add = false;
    for (func.getBlock(b_header).instructions.items) |inst| {
        if (inst.op == .add) {
            body_has_add = true;
            break;
        }
    }
    try std.testing.expect(!body_has_add);
}

test "hoistLoopInvariantCode: preheader synthesized when loop has two non-loop entries" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b_split = try func.newBlock();
    const b_left = try func.newBlock();
    const b_right = try func.newBlock();
    const b_header = try func.newBlock();
    const b_exit = try func.newBlock();

    // Split into two paths that both `.br` directly into the header.
    const v_gate = func.newVReg();
    const v_a = func.newVReg();
    const v_b = func.newVReg();
    try func.getBlock(b_split).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_gate, .type = .i32 });
    try func.getBlock(b_split).append(.{ .op = .{ .iconst_32 = 10 }, .dest = v_a, .type = .i32 });
    try func.getBlock(b_split).append(.{ .op = .{ .iconst_32 = 20 }, .dest = v_b, .type = .i32 });
    try func.getBlock(b_split).append(.{ .op = .{ .br_if = .{ .cond = v_gate, .then_block = b_left, .else_block = b_right } } });
    try func.getBlock(b_left).append(.{ .op = .{ .br = b_header } });
    try func.getBlock(b_right).append(.{ .op = .{ .br = b_header } });

    const v_sum = func.newVReg();
    const v_cond = func.newVReg();
    try func.getBlock(b_header).append(.{ .op = .{ .add = .{ .lhs = v_a, .rhs = v_b } }, .dest = v_sum, .type = .i32 });
    try func.getBlock(b_header).append(.{ .op = .{ .eqz = v_sum }, .dest = v_cond });
    try func.getBlock(b_header).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b_exit, .else_block = b_header } } });
    try func.getBlock(b_exit).append(.{ .op = .{ .ret = v_a } });

    const blocks_before = func.blocks.items.len;
    const changed = try hoistLoopInvariantCode(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expect(func.blocks.items.len == blocks_before + 1);

    // Both predecessor branches must now route through the new preheader,
    // not directly to b_header.
    const left_term = func.getBlock(b_left).instructions.items[0];
    const right_term = func.getBlock(b_right).instructions.items[0];
    try std.testing.expect(left_term.op == .br);
    try std.testing.expect(right_term.op == .br);
    try std.testing.expect(left_term.op.br != b_header);
    try std.testing.expect(right_term.op.br != b_header);
    try std.testing.expect(left_term.op.br == right_term.op.br); // same preheader

    // Hoisted add lives in the synthesized preheader; loop body free of it.
    const ph_new = left_term.op.br;
    var ph_has_add = false;
    for (func.getBlock(ph_new).instructions.items) |inst| {
        if (inst.op == .add) {
            ph_has_add = true;
            break;
        }
    }
    try std.testing.expect(ph_has_add);

    var body_has_add = false;
    for (func.getBlock(b_header).instructions.items) |inst| {
        if (inst.op == .add) {
            body_has_add = true;
            break;
        }
    }
    try std.testing.expect(!body_has_add);
}

test "hoistLoopInvariantCode: preheader synthesized when entry is br_table" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b_entry = try func.newBlock();
    const b_other = try func.newBlock();
    const b_header = try func.newBlock();
    const b_exit = try func.newBlock();

    const v_idx = func.newVReg();
    const v_a = func.newVReg();
    const v_b = func.newVReg();
    try func.getBlock(b_entry).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_idx, .type = .i32 });
    try func.getBlock(b_entry).append(.{ .op = .{ .iconst_32 = 10 }, .dest = v_a, .type = .i32 });
    try func.getBlock(b_entry).append(.{ .op = .{ .iconst_32 = 20 }, .dest = v_b, .type = .i32 });

    // br_table with header appearing both in `targets` and as `default`.
    const targets = try allocator.alloc(ir.BlockId, 2);
    targets[0] = b_header;
    targets[1] = b_other;
    try func.owned_br_table_targets.append(allocator, targets);
    try func.getBlock(b_entry).append(.{ .op = .{ .br_table = .{ .index = v_idx, .targets = targets, .default = b_header } } });

    try func.getBlock(b_other).append(.{ .op = .{ .br = b_exit } });

    const v_sum = func.newVReg();
    const v_cond = func.newVReg();
    try func.getBlock(b_header).append(.{ .op = .{ .add = .{ .lhs = v_a, .rhs = v_b } }, .dest = v_sum, .type = .i32 });
    try func.getBlock(b_header).append(.{ .op = .{ .eqz = v_sum }, .dest = v_cond });
    try func.getBlock(b_header).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b_exit, .else_block = b_header } } });
    try func.getBlock(b_exit).append(.{ .op = .{ .ret = v_a } });

    const blocks_before = func.blocks.items.len;
    const changed = try hoistLoopInvariantCode(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expect(func.blocks.items.len == blocks_before + 1);

    // br_table default and matching target are rewritten away from header.
    const entry_term = func.getBlock(b_entry).instructions.items[func.getBlock(b_entry).instructions.items.len - 1];
    try std.testing.expect(entry_term.op == .br_table);
    try std.testing.expect(entry_term.op.br_table.default != b_header);
    try std.testing.expect(entry_term.op.br_table.targets[0] != b_header);
    try std.testing.expect(entry_term.op.br_table.targets[1] == b_other);
    try std.testing.expect(entry_term.op.br_table.default == entry_term.op.br_table.targets[0]);

    const ph_new = entry_term.op.br_table.default;
    var ph_has_add = false;
    for (func.getBlock(ph_new).instructions.items) |inst| {
        if (inst.op == .add) {
            ph_has_add = true;
            break;
        }
    }
    try std.testing.expect(ph_has_add);
}

test "hoistLoopInvariantCode: existing dedicated preheader not duplicated" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const v0 = func.newVReg();
    const v1 = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 10 }, .dest = v0, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 20 }, .dest = v1, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    const v2 = func.newVReg();
    const v3 = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v2, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .eqz = v2 }, .dest = v3 });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v3, .then_block = b2, .else_block = b1 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = v2 } });

    const blocks_before = func.blocks.items.len;
    const changed = try hoistLoopInvariantCode(&func, allocator);
    try std.testing.expect(changed);
    // No new block needed when an existing clean preheader is present.
    try std.testing.expect(func.blocks.items.len == blocks_before);
}

test "hoistLoopInvariantCode: load in header hoisted when no memory writes or calls in loop" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const v_base = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 256 }, .dest = v_base, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    // Header has a load whose base is loop-invariant; no memory writes
    // and no calls in the loop body.
    const v_loaded = func.newVReg();
    const v_cond = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_loaded, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .eqz = v_loaded }, .dest = v_cond });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b2, .else_block = b1 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = v_loaded } });

    const changed = try hoistLoopInvariantCode(&func, allocator);
    try std.testing.expect(changed);

    var ph_has_load = false;
    for (func.getBlock(b0).instructions.items) |inst| {
        if (inst.op == .load) {
            ph_has_load = true;
            break;
        }
    }
    try std.testing.expect(ph_has_load);

    var body_has_load = false;
    for (func.getBlock(b1).instructions.items) |inst| {
        if (inst.op == .load) {
            body_has_load = true;
            break;
        }
    }
    try std.testing.expect(!body_has_load);
}

test "hoistLoopInvariantCode: load NOT hoisted when loop contains a store" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const v_base = func.newVReg();
    const v_zero = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 256 }, .dest = v_base, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_zero, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    const v_loaded = func.newVReg();
    const v_cond = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_loaded, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .store = .{ .base = v_base, .offset = 0, .size = 4, .val = v_zero } } });
    try func.getBlock(b1).append(.{ .op = .{ .eqz = v_loaded }, .dest = v_cond });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b2, .else_block = b1 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = v_loaded } });

    _ = try hoistLoopInvariantCode(&func, allocator);

    var body_has_load = false;
    for (func.getBlock(b1).instructions.items) |inst| {
        if (inst.op == .load) {
            body_has_load = true;
            break;
        }
    }
    try std.testing.expect(body_has_load);
}

test "hoistLoopInvariantCode: load NOT hoisted when loop contains a call" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const v_base = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 256 }, .dest = v_base, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    const v_loaded = func.newVReg();
    const v_cond = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_loaded, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .call = .{ .func_idx = 0 } } });
    try func.getBlock(b1).append(.{ .op = .{ .eqz = v_loaded }, .dest = v_cond });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b2, .else_block = b1 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = v_loaded } });

    _ = try hoistLoopInvariantCode(&func, allocator);

    var body_has_load = false;
    for (func.getBlock(b1).instructions.items) |inst| {
        if (inst.op == .load) {
            body_has_load = true;
            break;
        }
    }
    try std.testing.expect(body_has_load);
}

test "hoistLoopInvariantCode: load NOT hoisted when load lives outside the loop header" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b_pre = try func.newBlock();
    const b_header = try func.newBlock();
    const b_body = try func.newBlock();
    const b_exit = try func.newBlock();

    const v_base = func.newVReg();
    try func.getBlock(b_pre).append(.{ .op = .{ .iconst_32 = 256 }, .dest = v_base, .type = .i32 });
    try func.getBlock(b_pre).append(.{ .op = .{ .br = b_header } });

    // Header branches conditionally to body or exit. The load lives in
    // body, NOT in the header — so on a 0-iter exit the load would not
    // run. Stage C must keep the load in body to preserve trap point.
    const v_gate = func.newVReg();
    try func.getBlock(b_header).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_gate, .type = .i32 });
    try func.getBlock(b_header).append(.{ .op = .{ .br_if = .{ .cond = v_gate, .then_block = b_body, .else_block = b_exit } } });

    const v_loaded = func.newVReg();
    try func.getBlock(b_body).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_loaded, .type = .i32 });
    try func.getBlock(b_body).append(.{ .op = .{ .br = b_header } });
    try func.getBlock(b_exit).append(.{ .op = .{ .ret = v_base } });

    _ = try hoistLoopInvariantCode(&func, allocator);

    var body_has_load = false;
    for (func.getBlock(b_body).instructions.items) |inst| {
        if (inst.op == .load) {
            body_has_load = true;
            break;
        }
    }
    try std.testing.expect(body_has_load);

    var ph_has_load = false;
    for (func.getBlock(b_pre).instructions.items) |inst| {
        if (inst.op == .load) {
            ph_has_load = true;
            break;
        }
    }
    try std.testing.expect(!ph_has_load);
}

test "hoistLoopInvariantCode: load NOT hoisted when base operand is loop-variant" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 1);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    // Base is local_get of an idx that IS updated in the loop, so the
    // base VReg is loop-variant.
    const v_base = func.newVReg();
    const v_loaded = func.newVReg();
    const v_one = func.newVReg();
    const v_next = func.newVReg();
    const v_cond = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_base, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_loaded, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_one, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v_base, .rhs = v_one } }, .dest = v_next, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_next } } });
    try func.getBlock(b1).append(.{ .op = .{ .eqz = v_loaded }, .dest = v_cond });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b2, .else_block = b1 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = v_loaded } });

    _ = try hoistLoopInvariantCode(&func, allocator);

    var body_has_load = false;
    for (func.getBlock(b1).instructions.items) |inst| {
        if (inst.op == .load) {
            body_has_load = true;
            break;
        }
    }
    try std.testing.expect(body_has_load);
}

test "hoistLoopInvariantCode: load in non-header block hoisted when block dominates all anchors" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    // b_pre → b_header → b_body. b_header is a pass-through; b_body
    // holds the load and is both the sole latch (br header) and the
    // sole exit (br_if header/exit). b_body dominates itself and is
    // therefore a safe speculation site under the relaxed rule (#494).
    const b_pre = try func.newBlock();
    const b_header = try func.newBlock();
    const b_body = try func.newBlock();
    const b_exit = try func.newBlock();

    const v_base = func.newVReg();
    try func.getBlock(b_pre).append(.{ .op = .{ .iconst_32 = 256 }, .dest = v_base, .type = .i32 });
    try func.getBlock(b_pre).append(.{ .op = .{ .br = b_header } });

    try func.getBlock(b_header).append(.{ .op = .{ .br = b_body } });

    const v_loaded = func.newVReg();
    const v_cond = func.newVReg();
    try func.getBlock(b_body).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_loaded, .type = .i32 });
    try func.getBlock(b_body).append(.{ .op = .{ .eqz = v_loaded }, .dest = v_cond });
    try func.getBlock(b_body).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b_exit, .else_block = b_header } } });
    try func.getBlock(b_exit).append(.{ .op = .{ .ret = v_loaded } });

    const changed = try hoistLoopInvariantCode(&func, allocator);
    try std.testing.expect(changed);

    var body_has_load = false;
    for (func.getBlock(b_body).instructions.items) |inst| {
        if (inst.op == .load) {
            body_has_load = true;
            break;
        }
    }
    try std.testing.expect(!body_has_load);
}

test "hoistLoopInvariantCode: load NOT hoisted when on one diamond branch only" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    // Diamond inside the loop:
    //   pre → header → {then(load), else} → join → header | exit
    // The load lives in `then`. `then` does not dominate `join` (the
    // sole latch + exit anchor) because the else-side reaches `join`
    // independently. Stage C extension must not hoist.
    const b_pre = try func.newBlock();
    const b_header = try func.newBlock();
    const b_then = try func.newBlock();
    const b_else = try func.newBlock();
    const b_join = try func.newBlock();
    const b_exit = try func.newBlock();

    const v_base = func.newVReg();
    const v_gate = func.newVReg();
    try func.getBlock(b_pre).append(.{ .op = .{ .iconst_32 = 256 }, .dest = v_base, .type = .i32 });
    try func.getBlock(b_pre).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_gate, .type = .i32 });
    try func.getBlock(b_pre).append(.{ .op = .{ .br = b_header } });

    try func.getBlock(b_header).append(.{ .op = .{ .br_if = .{ .cond = v_gate, .then_block = b_then, .else_block = b_else } } });

    const v_loaded = func.newVReg();
    try func.getBlock(b_then).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_loaded, .type = .i32 });
    try func.getBlock(b_then).append(.{ .op = .{ .br = b_join } });

    try func.getBlock(b_else).append(.{ .op = .{ .br = b_join } });

    const v_cond = func.newVReg();
    try func.getBlock(b_join).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_cond, .type = .i32 });
    try func.getBlock(b_join).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b_exit, .else_block = b_header } } });
    try func.getBlock(b_exit).append(.{ .op = .{ .ret = v_base } });

    _ = try hoistLoopInvariantCode(&func, allocator);

    var then_has_load = false;
    for (func.getBlock(b_then).instructions.items) |inst| {
        if (inst.op == .load) {
            then_has_load = true;
            break;
        }
    }
    try std.testing.expect(then_has_load);

    var pre_has_load = false;
    for (func.getBlock(b_pre).instructions.items) |inst| {
        if (inst.op == .load) {
            pre_has_load = true;
            break;
        }
    }
    try std.testing.expect(!pre_has_load);
}

test "hoistLoopInvariantCode: load NOT hoisted when one of multiple latches is not dominated" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    // Two latches, both back-edge to header:
    //   pre → header → {path_a(load, latch+exit), path_b(latch)}
    // path_a holds the load and is one latch; path_b is the other
    // latch. path_a does not dominate path_b (path_b is reached from
    // header directly, not via path_a). Stage C extension must not
    // hoist.
    const b_pre = try func.newBlock();
    const b_header = try func.newBlock();
    const b_path_a = try func.newBlock();
    const b_path_b = try func.newBlock();
    const b_exit = try func.newBlock();

    const v_base = func.newVReg();
    const v_gate = func.newVReg();
    try func.getBlock(b_pre).append(.{ .op = .{ .iconst_32 = 256 }, .dest = v_base, .type = .i32 });
    try func.getBlock(b_pre).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_gate, .type = .i32 });
    try func.getBlock(b_pre).append(.{ .op = .{ .br = b_header } });

    try func.getBlock(b_header).append(.{ .op = .{ .br_if = .{ .cond = v_gate, .then_block = b_path_a, .else_block = b_path_b } } });

    const v_loaded = func.newVReg();
    const v_cond = func.newVReg();
    try func.getBlock(b_path_a).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_loaded, .type = .i32 });
    try func.getBlock(b_path_a).append(.{ .op = .{ .eqz = v_loaded }, .dest = v_cond });
    try func.getBlock(b_path_a).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b_exit, .else_block = b_header } } });

    try func.getBlock(b_path_b).append(.{ .op = .{ .br = b_header } });
    try func.getBlock(b_exit).append(.{ .op = .{ .ret = v_loaded } });

    _ = try hoistLoopInvariantCode(&func, allocator);

    var path_a_has_load = false;
    for (func.getBlock(b_path_a).instructions.items) |inst| {
        if (inst.op == .load) {
            path_a_has_load = true;
            break;
        }
    }
    try std.testing.expect(path_a_has_load);

    var pre_has_load = false;
    for (func.getBlock(b_pre).instructions.items) |inst| {
        if (inst.op == .load) {
            pre_has_load = true;
            break;
        }
    }
    try std.testing.expect(!pre_has_load);
}

test "inductionVariableSimplification: single induction address is strength reduced" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 1);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const v_base = func.newVReg();
    const v_zero = func.newVReg();
    const v_step = func.newVReg();
    const v_limit = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 100 }, .dest = v_base });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_zero });
    try func.getBlock(b0).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_zero } } });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_step });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 4 }, .dest = v_limit });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    const v_i_addr = func.newVReg();
    const v_addr = func.newVReg();
    const v_val = func.newVReg();
    const v_i_up = func.newVReg();
    const v_next = func.newVReg();
    const v_i_cmp = func.newVReg();
    const v_cond = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_i_addr });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v_base, .rhs = v_i_addr } }, .dest = v_addr });
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 7 }, .dest = v_val });
    try func.getBlock(b1).append(.{ .op = .{ .store = .{ .base = v_addr, .offset = 0, .size = 4, .val = v_val } } });
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_i_up });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v_i_up, .rhs = v_step } }, .dest = v_next });
    try func.getBlock(b1).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_next } } });
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_i_cmp });
    try func.getBlock(b1).append(.{ .op = .{ .lt_s = .{ .lhs = v_i_cmp, .rhs = v_limit } }, .dest = v_cond });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = null } });

    const changed = try inductionVariableSimplification(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expectEqual(@as(u32, 2), func.local_count);

    var rewritten = false;
    for (func.getBlock(b1).instructions.items) |inst| {
        if (inst.op == .store) {
            try std.testing.expect(inst.op.store.base != v_addr);
            rewritten = true;
        }
    }
    try std.testing.expect(rewritten);
}

test "inductionVariableSimplification: multiple inductions leave secondary alone" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 2);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const v_base = func.newVReg();
    const v_zero = func.newVReg();
    const v_step = func.newVReg();
    const v_limit = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 100 }, .dest = v_base });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_zero });
    try func.getBlock(b0).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_zero } } });
    try func.getBlock(b0).append(.{ .op = .{ .local_set = .{ .idx = 1, .val = v_zero } } });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_step });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 4 }, .dest = v_limit });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    const v_i = func.newVReg();
    const v_addr = func.newVReg();
    const v_load = func.newVReg();
    const v_i_up = func.newVReg();
    const v_next = func.newVReg();
    const v_j = func.newVReg();
    const v_j_next = func.newVReg();
    const v_i_cmp = func.newVReg();
    const v_cond = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_i });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v_base, .rhs = v_i } }, .dest = v_addr });
    try func.getBlock(b1).append(.{ .op = .{ .load = .{ .base = v_addr, .offset = 0, .size = 4 } }, .dest = v_load });
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_i_up });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v_i_up, .rhs = v_step } }, .dest = v_next });
    try func.getBlock(b1).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_next } } });
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 1 }, .dest = v_j });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v_j, .rhs = v_step } }, .dest = v_j_next });
    try func.getBlock(b1).append(.{ .op = .{ .local_set = .{ .idx = 1, .val = v_j_next } } });
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_i_cmp });
    try func.getBlock(b1).append(.{ .op = .{ .lt_s = .{ .lhs = v_i_cmp, .rhs = v_limit } }, .dest = v_cond });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = null } });

    try std.testing.expect(try inductionVariableSimplification(&func, allocator));
    var saw_secondary = false;
    for (func.getBlock(b1).instructions.items) |inst| {
        if (inst.op == .local_set and inst.op.local_set.idx == 1) saw_secondary = true;
    }
    try std.testing.expect(saw_secondary);
}

test "inductionVariableSimplification: aliased base pointers share synthetic local" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 1);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const v_base = func.newVReg();
    const v_zero = func.newVReg();
    const v_step = func.newVReg();
    const v_limit = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 100 }, .dest = v_base });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_zero });
    try func.getBlock(b0).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_zero } } });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_step });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 4 }, .dest = v_limit });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    const v_i = func.newVReg();
    const v_addr = func.newVReg();
    const v_a = func.newVReg();
    const v_b = func.newVReg();
    const v_i_up = func.newVReg();
    const v_next = func.newVReg();
    const v_i_cmp = func.newVReg();
    const v_cond = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_i });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v_base, .rhs = v_i } }, .dest = v_addr });
    try func.getBlock(b1).append(.{ .op = .{ .load = .{ .base = v_addr, .offset = 0, .size = 4 } }, .dest = v_a });
    try func.getBlock(b1).append(.{ .op = .{ .load = .{ .base = v_addr, .offset = 4, .size = 4 } }, .dest = v_b });
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_i_up });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v_i_up, .rhs = v_step } }, .dest = v_next });
    try func.getBlock(b1).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_next } } });
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_i_cmp });
    try func.getBlock(b1).append(.{ .op = .{ .lt_s = .{ .lhs = v_i_cmp, .rhs = v_limit } }, .dest = v_cond });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = null } });

    try std.testing.expect(try inductionVariableSimplification(&func, allocator));
    try std.testing.expectEqual(@as(u32, 2), func.local_count);
}

test "inductionVariableSimplification: dependent lookup load is not rewritten via stale DefSite" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 1);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const v_base = func.newVReg();
    const v_zero = func.newVReg();
    const v_step = func.newVReg();
    const v_limit = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 100 }, .dest = v_base });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_zero });
    try func.getBlock(b0).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_zero } } });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_step });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 4 }, .dest = v_limit });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    const v_i = func.newVReg();
    const v_addr1 = func.newVReg();
    const v_byte1 = func.newVReg();
    const v_addr2 = func.newVReg();
    const v_byte2 = func.newVReg();
    const v_lut = func.newVReg();
    const v_i_up = func.newVReg();
    const v_next = func.newVReg();
    const v_i_cmp = func.newVReg();
    const v_cond = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_i });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v_base, .rhs = v_i } }, .dest = v_addr1 });
    try func.getBlock(b1).append(.{ .op = .{ .load = .{ .base = v_addr1, .offset = 0, .size = 1 } }, .dest = v_byte1 });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v_base, .rhs = v_i } }, .dest = v_addr2 });
    try func.getBlock(b1).append(.{ .op = .{ .load = .{ .base = v_addr2, .offset = 1, .size = 1 } }, .dest = v_byte2 });
    // Dependent table lookup indexed by the loaded byte `v_byte2`, NOT by `base + i`.
    try func.getBlock(b1).append(.{ .op = .{ .load = .{ .base = v_byte2, .offset = 4096, .size = 1 } }, .dest = v_lut });
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_i_up });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v_i_up, .rhs = v_step } }, .dest = v_next });
    try func.getBlock(b1).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_next } } });
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_i_cmp });
    try func.getBlock(b1).append(.{ .op = .{ .lt_s = .{ .lhs = v_i_cmp, .rhs = v_limit } }, .dest = v_cond });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = null } });

    try std.testing.expect(try inductionVariableSimplification(&func, allocator));
    // Locate the lookup-table load (`dest == v_lut`) and ensure its base is still `v_byte2`.
    var found_lut = false;
    for (func.getBlock(b1).instructions.items) |inst| {
        if (inst.dest == v_lut) {
            try std.testing.expectEqual(v_byte2, inst.op.load.base);
            found_lut = true;
        }
    }
    try std.testing.expect(found_lut);
}

test "sinkSingleUseAluToParallelCopy: preserves icmp + br_if adjacency across parallel_copy" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();

    const v_acc = func.newVReg();
    const v_step = func.newVReg();
    const v_next = func.newVReg();
    const v_limit = func.newVReg();
    const v_cond = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_acc, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 2 }, .dest = v_step, .type = .i32 });
    // Single-use ALU early in the block that feeds parallel_copy
    try func.getBlock(b0).append(.{ .op = .{ .add = .{ .lhs = v_acc, .rhs = v_step } }, .dest = v_next, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 10 }, .dest = v_limit, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .ne = .{ .lhs = v_acc, .rhs = v_limit } }, .dest = v_cond, .type = .i32 });
    const pairs = try allocator.alloc(ir.Inst.ParallelCopy, 1);
    pairs[0] = .{ .dst = v_acc, .src = v_next, .ty = .i32 };
    try func.getBlock(b0).append(.{ .op = .{ .parallel_copy = pairs } });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b0, .else_block = b1 } } });
    try func.getBlock(b1).append(.{ .op = .{ .ret = v_acc } });

    try sinkSingleUseAluToParallelCopy(&func, allocator);

    const insts = func.getBlock(b0).instructions.items;
    // Expected order at tail of b0: add (v_next), iconst_32 (v_limit), ne (v_cond), parallel_copy, br_if
    try std.testing.expect(insts[insts.len - 1].op == .br_if);
    try std.testing.expect(insts[insts.len - 2].op == .parallel_copy);
    try std.testing.expect(insts[insts.len - 3].op == .ne);
}

test "elideRedundantBoundsChecks: preserves widened checked_end on dominating guard load" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 1);
    defer func.deinit();
    const b0 = try func.newBlock();

    const v_base = func.newVReg();
    const v_guard = func.newVReg();
    const v_ld = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .local_get = 0 }, .dest = v_base, .type = .i32 });
    // Preheader-style guard load with size=1 but widened checked_end=16
    try func.getBlock(b0).append(.{
        .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 1, .checked_end = 16 } },
        .dest = v_guard,
        .type = .i32,
    });
    // Subsequent load within [0..16] should be elided because checked_end=16 is preserved
    try func.getBlock(b0).append(.{
        .op = .{ .load = .{ .base = v_base, .offset = 8, .size = 4 } },
        .dest = v_ld,
        .type = .i32,
    });
    try func.getBlock(b0).append(.{ .op = .{ .ret = v_ld } });

    try std.testing.expect(try elideRedundantBoundsChecks(&func, allocator));
    const insts = func.getBlock(b0).instructions.items;
    try std.testing.expectEqual(@as(u64, 16), insts[1].op.load.checked_end);
    try std.testing.expect(insts[2].op.load.bounds_known);
}

test "inductionVariableSimplification: nested loops only transform innermost" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 2);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();
    const b4 = try func.newBlock();

    const v_base = func.newVReg();
    const v_zero = func.newVReg();
    const v_one = func.newVReg();
    const v_limit = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 100 }, .dest = v_base });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_zero });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_one });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 4 }, .dest = v_limit });
    try func.getBlock(b0).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_zero } } });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    try func.getBlock(b1).append(.{ .op = .{ .local_set = .{ .idx = 1, .val = v_zero } } });
    try func.getBlock(b1).append(.{ .op = .{ .br = b2 } });

    const v_j = func.newVReg();
    const v_addr = func.newVReg();
    const v_load = func.newVReg();
    const v_j_up = func.newVReg();
    const v_j_next = func.newVReg();
    const v_j_cmp = func.newVReg();
    const v_jcond = func.newVReg();
    try func.getBlock(b2).append(.{ .op = .{ .local_get = 1 }, .dest = v_j });
    try func.getBlock(b2).append(.{ .op = .{ .add = .{ .lhs = v_base, .rhs = v_j } }, .dest = v_addr });
    try func.getBlock(b2).append(.{ .op = .{ .load = .{ .base = v_addr, .offset = 0, .size = 4 } }, .dest = v_load });
    try func.getBlock(b2).append(.{ .op = .{ .local_get = 1 }, .dest = v_j_up });
    try func.getBlock(b2).append(.{ .op = .{ .add = .{ .lhs = v_j_up, .rhs = v_one } }, .dest = v_j_next });
    try func.getBlock(b2).append(.{ .op = .{ .local_set = .{ .idx = 1, .val = v_j_next } } });
    try func.getBlock(b2).append(.{ .op = .{ .local_get = 1 }, .dest = v_j_cmp });
    try func.getBlock(b2).append(.{ .op = .{ .lt_s = .{ .lhs = v_j_cmp, .rhs = v_limit } }, .dest = v_jcond });
    try func.getBlock(b2).append(.{ .op = .{ .br_if = .{ .cond = v_jcond, .then_block = b2, .else_block = b3 } } });

    const v_i_up = func.newVReg();
    const v_i_next = func.newVReg();
    const v_i_cmp = func.newVReg();
    const v_icond = func.newVReg();
    try func.getBlock(b3).append(.{ .op = .{ .local_get = 0 }, .dest = v_i_up });
    try func.getBlock(b3).append(.{ .op = .{ .add = .{ .lhs = v_i_up, .rhs = v_one } }, .dest = v_i_next });
    try func.getBlock(b3).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_i_next } } });
    try func.getBlock(b3).append(.{ .op = .{ .local_get = 0 }, .dest = v_i_cmp });
    try func.getBlock(b3).append(.{ .op = .{ .lt_s = .{ .lhs = v_i_cmp, .rhs = v_limit } }, .dest = v_icond });
    try func.getBlock(b3).append(.{ .op = .{ .br_if = .{ .cond = v_icond, .then_block = b1, .else_block = b4 } } });

    try func.getBlock(b4).append(.{ .op = .{ .ret = null } });

    try std.testing.expect(try inductionVariableSimplification(&func, allocator));
    try std.testing.expectEqual(@as(u32, 3), func.local_count);

    var rewritten = false;
    for (func.getBlock(b2).instructions.items) |inst| {
        if (inst.op == .load) {
            try std.testing.expect(inst.op.load.base != v_addr);
            rewritten = true;
        }
    }
    try std.testing.expect(rewritten);
}

test "inductionVariableSimplification: non-zero init is skipped" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 1);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const v_base = func.newVReg();
    const v_init = func.newVReg();
    const v_step = func.newVReg();
    const v_limit = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 100 }, .dest = v_base });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 5 }, .dest = v_init });
    try func.getBlock(b0).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_init } } });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_step });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 9 }, .dest = v_limit });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    const v_i = func.newVReg();
    const v_addr = func.newVReg();
    const v_val = func.newVReg();
    const v_i_up = func.newVReg();
    const v_next = func.newVReg();
    const v_i_cmp = func.newVReg();
    const v_cond = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_i });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v_base, .rhs = v_i } }, .dest = v_addr });
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 7 }, .dest = v_val });
    try func.getBlock(b1).append(.{ .op = .{ .store = .{ .base = v_addr, .offset = 0, .size = 4, .val = v_val } } });
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_i_up });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v_i_up, .rhs = v_step } }, .dest = v_next });
    try func.getBlock(b1).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_next } } });
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_i_cmp });
    try func.getBlock(b1).append(.{ .op = .{ .lt_s = .{ .lhs = v_i_cmp, .rhs = v_limit } }, .dest = v_cond });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = null } });

    const changed = try inductionVariableSimplification(&func, allocator);
    try std.testing.expect(!changed);
    try std.testing.expectEqual(@as(u32, 1), func.local_count);
}

const UnrollTestCompare = enum { lt_s, lt_u };

const UnrollStoreLoopTest = struct {
    func: ir.IrFunction,
    preheader: ir.BlockId,
    loop: ir.BlockId,
    exit: ir.BlockId,
    original_term: usize,
    template_count: usize,
};

fn makeUnrollStoreLoopTest(
    allocator: std.mem.Allocator,
    init: i32,
    step: i32,
    limit: i32,
    compare: UnrollTestCompare,
) !UnrollStoreLoopTest {
    var func = ir.IrFunction.init(allocator, 0, 1, 1);
    errdefer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const v_init = func.newVReg();
    const v_step = func.newVReg();
    const v_limit = func.newVReg();
    const v_base = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = init }, .dest = v_init, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_init } } });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = step }, .dest = v_step, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = limit }, .dest = v_limit, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_base, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    const v_i = func.newVReg();
    const v_next = func.newVReg();
    const v_cond = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_i, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .store = .{ .base = v_base, .offset = 0, .size = 4, .val = v_i } } });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v_i, .rhs = v_step } }, .dest = v_next, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_next } } });
    const compare_op: ir.Inst.Op = switch (compare) {
        .lt_s => .{ .lt_s = .{ .lhs = v_next, .rhs = v_limit } },
        .lt_u => .{ .lt_u = .{ .lhs = v_next, .rhs = v_limit } },
    };
    try func.getBlock(b1).append(.{ .op = compare_op, .dest = v_cond, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = v_i } });

    return .{
        .func = func,
        .preheader = b0,
        .loop = b1,
        .exit = b2,
        .original_term = func.getBlock(b0).instructions.items.len - 1,
        .template_count = func.getBlock(b1).instructions.items.len - 1,
    };
}

fn expectUnrollStoreLoopOutcome(outcome: test_interp.Outcome, expected: i32) !void {
    switch (outcome) {
        .returned => |returned| {
            try std.testing.expectEqual(@as(usize, 1), returned.results.len);
            try std.testing.expectEqual(ir.IrType.i32, returned.results[0].ty);
            const expected_bits: u32 = @bitCast(expected);
            try std.testing.expectEqual(@as(u64, expected_bits), returned.results[0].bits);
            try std.testing.expectEqual(@as(usize, 4), returned.memory.len);
            const memory_bits =
                @as(u32, returned.memory[0]) |
                (@as(u32, returned.memory[1]) << 8) |
                (@as(u32, returned.memory[2]) << 16) |
                (@as(u32, returned.memory[3]) << 24);
            try std.testing.expectEqual(expected_bits, memory_bits);
        },
        else => try std.testing.expect(false),
    }
}

test "unrollSmallFixedLoops: trip count four fully unrolled" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 1);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const v_zero = func.newVReg();
    const v_step = func.newVReg();
    const v_limit = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_zero });
    try func.getBlock(b0).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_zero } } });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_step });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 4 }, .dest = v_limit });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    const v_i = func.newVReg();
    const v_next = func.newVReg();
    const v_i_cmp = func.newVReg();
    const v_cond = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_i });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v_i, .rhs = v_step } }, .dest = v_next });
    try func.getBlock(b1).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_next } } });
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_i_cmp });
    try func.getBlock(b1).append(.{ .op = .{ .lt_s = .{ .lhs = v_i_cmp, .rhs = v_limit } }, .dest = v_cond });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = null } });

    try std.testing.expect(try unrollSmallFixedLoops(&func, allocator));
    try std.testing.expectEqual(ir.Inst.Op{ .br = b2 }, func.getBlock(b0).instructions.items[func.getBlock(b0).instructions.items.len - 1].op);
    try std.testing.expectEqual(@as(usize, 1), func.getBlock(b1).instructions.items.len);
    try std.testing.expectEqual(ir.Inst.Op.@"unreachable", func.getBlock(b1).instructions.items[0].op);
    var dom = try analysis.computeDominators(&func, allocator);
    defer dom.deinit();
    var lf = try analysis.computeLoops(&func, &dom, allocator);
    defer lf.deinit();
    try std.testing.expectEqual(@as(usize, 0), lf.loops.len);
}

test "unrollSmallFixedLoops: unsigned negative init preserves one-trip memory and live-out" {
    const allocator = std.testing.allocator;
    var case = try makeUnrollStoreLoopTest(allocator, -5, 3, 5, .lt_u);
    defer case.func.deinit();
    var optimized = try case.func.clone(allocator);
    defer optimized.deinit();
    const initial_memory = @as([4]u8, @splat(0));

    var expected = try test_interp.run(allocator, &case.func, .{ .memory = &initial_memory });
    defer expected.deinit(allocator);

    try std.testing.expect(!try unrollSmallFixedLoops(&optimized, allocator));
    try std.testing.expectEqual(
        ir.Inst.Op{ .br = case.loop },
        optimized.getBlock(case.preheader).instructions.items[case.original_term].op,
    );
    try analysis.refreshBlockPredecessors(&optimized, allocator);
    try verifier.verifyFunction(&optimized, 0, .after_each_pass, allocator);

    var observed = try test_interp.run(allocator, &optimized, .{ .memory = &initial_memory });
    defer observed.deinit(allocator);
    try expectUnrollStoreLoopOutcome(expected, -5);
    try expectUnrollStoreLoopOutcome(observed, -5);
}

test "unrollSmallFixedLoops: widened eight-trip values unroll through i32 max boundary" {
    const allocator = std.testing.allocator;
    const init: i32 = -1_852_516_353;
    const step: i32 = 500_000_000;
    const limit = std.math.maxInt(i32);
    const iteration_values = [_]i32{
        -1_852_516_353,
        -1_352_516_353,
        -852_516_353,
        -352_516_353,
        147_483_647,
        647_483_647,
        1_147_483_647,
        1_647_483_647,
    };
    var case = try makeUnrollStoreLoopTest(allocator, init, step, limit, .lt_s);
    defer case.func.deinit();
    var optimized = try case.func.clone(allocator);
    defer optimized.deinit();
    const initial_memory = @as([4]u8, @splat(0));

    var expected = try test_interp.run(allocator, &case.func, .{ .memory = &initial_memory });
    defer expected.deinit(allocator);

    try std.testing.expect(try unrollSmallFixedLoops(&optimized, allocator));
    const preheader = optimized.getBlock(case.preheader);
    for (iteration_values, 0..) |expected_value, iter| {
        const inst = preheader.instructions.items[case.original_term + iter * case.template_count];
        try std.testing.expect(inst.op == .iconst_32);
        try std.testing.expectEqual(expected_value, inst.op.iconst_32);
    }
    try std.testing.expectEqual(
        ir.Inst.Op{ .br = case.exit },
        preheader.instructions.items[case.original_term + iteration_values.len * case.template_count].op,
    );
    try analysis.refreshBlockPredecessors(&optimized, allocator);
    try verifier.verifyFunction(&optimized, 0, .after_each_pass, allocator);

    var observed = try test_interp.run(allocator, &optimized, .{ .memory = &initial_memory });
    defer observed.deinit(allocator);
    try expectUnrollStoreLoopOutcome(expected, iteration_values[iteration_values.len - 1]);
    try expectUnrollStoreLoopOutcome(observed, iteration_values[iteration_values.len - 1]);
}

test "unrollSmallFixedLoops: signed terminating update overflow is skipped" {
    const allocator = std.testing.allocator;
    var case = try makeUnrollStoreLoopTest(
        allocator,
        1_500_000_000,
        1_500_000_000,
        1_600_000_000,
        .lt_s,
    );
    defer case.func.deinit();
    var optimized = try case.func.clone(allocator);
    defer optimized.deinit();
    const initial_memory = @as([4]u8, @splat(0));

    var expected = try test_interp.run(allocator, &case.func, .{ .memory = &initial_memory });
    defer expected.deinit(allocator);

    try std.testing.expect(!try unrollSmallFixedLoops(&optimized, allocator));
    try std.testing.expectEqual(
        ir.Inst.Op{ .br = case.loop },
        optimized.getBlock(case.preheader).instructions.items[case.original_term].op,
    );
    try analysis.refreshBlockPredecessors(&optimized, allocator);
    try verifier.verifyFunction(&optimized, 0, .after_each_pass, allocator);

    var observed = try test_interp.run(allocator, &optimized, .{ .memory = &initial_memory });
    defer observed.deinit(allocator);
    try expectUnrollStoreLoopOutcome(expected, 205_032_704);
    try expectUnrollStoreLoopOutcome(observed, 205_032_704);
}

test "unrollSmallFixedLoops: forwarded exit compare repairs loop live-out" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 1);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const v_zero = func.newVReg();
    const v_step = func.newVReg();
    const v_limit = func.newVReg();
    const v_seed = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_zero, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_zero } } });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_step, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 4 }, .dest = v_limit, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 10 }, .dest = v_seed, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    const v_i_body = func.newVReg();
    const v_live_out = func.newVReg();
    const v_i_up = func.newVReg();
    const v_next = func.newVReg();
    const v_cond = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_i_body, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v_seed, .rhs = v_i_body } }, .dest = v_live_out, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_i_up, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v_i_up, .rhs = v_step } }, .dest = v_next, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_next } } });
    // `forwardLocalGet` commonly rewrites the post-update local_get in the
    // loop condition to the update value itself.
    try func.getBlock(b1).append(.{ .op = .{ .lt_s = .{ .lhs = v_next, .rhs = v_limit } }, .dest = v_cond, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = v_live_out } });

    try std.testing.expect(try unrollSmallFixedLoops(&func, allocator));

    const ret = func.getBlock(b2).instructions.items[0];
    try std.testing.expect(ret.op == .ret);
    const remapped_live_out = ret.op.ret.?;
    try std.testing.expect(remapped_live_out != v_live_out);

    var defs = try buildDefSites(&func, allocator);
    defer defs.deinit();
    try std.testing.expectEqual(b0, defs.get(remapped_live_out).?.block);
}

test "unrollSmallFixedLoops: bottom-tested non-positive distance is skipped" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 1);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const v_init = func.newVReg();
    const v_step = func.newVReg();
    const v_limit = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 4 }, .dest = v_init, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_init } } });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_step, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 4 }, .dest = v_limit, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    const v_i = func.newVReg();
    const v_next = func.newVReg();
    const v_cond = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_i, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v_i, .rhs = v_step } }, .dest = v_next, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_next } } });
    try func.getBlock(b1).append(.{ .op = .{ .lt_s = .{ .lhs = v_next, .rhs = v_limit } }, .dest = v_cond, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = null } });

    try std.testing.expect(!try unrollSmallFixedLoops(&func, allocator));
}

test "unrollSmallFixedLoops: trip count too large is skipped" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 1);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const v_zero = func.newVReg();
    const v_step = func.newVReg();
    const v_limit = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_zero });
    try func.getBlock(b0).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_zero } } });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_step });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 16 }, .dest = v_limit });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });
    const v_i = func.newVReg();
    const v_next = func.newVReg();
    const v_i_cmp = func.newVReg();
    const v_cond = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_i });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v_i, .rhs = v_step } }, .dest = v_next });
    try func.getBlock(b1).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_next } } });
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_i_cmp });
    try func.getBlock(b1).append(.{ .op = .{ .lt_s = .{ .lhs = v_i_cmp, .rhs = v_limit } }, .dest = v_cond });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = null } });
    try std.testing.expect(!try unrollSmallFixedLoops(&func, allocator));
}

test "unrollSmallFixedLoops: body too large is skipped" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 1);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const v_zero = func.newVReg();
    const v_step = func.newVReg();
    const v_limit = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_zero });
    try func.getBlock(b0).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_zero } } });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_step });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 4 }, .dest = v_limit });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });
    var last = v_zero;
    for (0..17) |_| {
        const v = func.newVReg();
        try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = last, .rhs = v_step } }, .dest = v });
        last = v;
    }
    const v_i = func.newVReg();
    const v_next = func.newVReg();
    const v_i_cmp = func.newVReg();
    const v_cond = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_i });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v_i, .rhs = v_step } }, .dest = v_next });
    try func.getBlock(b1).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_next } } });
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_i_cmp });
    try func.getBlock(b1).append(.{ .op = .{ .lt_s = .{ .lhs = v_i_cmp, .rhs = v_limit } }, .dest = v_cond });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = null } });
    try std.testing.expect(!try unrollSmallFixedLoops(&func, allocator));
}

test "elideRedundantBoundsChecks: call keeps earlier check valid" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v_base = func.newVReg();
    const v_a = func.newVReg();
    const v_b = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_base });
    try block.append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 8 } }, .dest = v_a, .type = .i64 });
    try block.append(.{ .op = .{ .call = .{ .func_idx = 0 } } });
    try block.append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_b, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_b } });

    _ = try elideRedundantBoundsChecks(&func, allocator);
    // The callee may grow memory but can never shrink it.
    try std.testing.expect(block.instructions.items[3].op.load.bounds_known);
}

test "forwardLocalGet: set then get within block forwards vreg" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 1); // 1 local
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v_c = func.newVReg();
    const v_g = func.newVReg();
    const v_r = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 42 }, .dest = v_c, .type = .i32 });
    try block.append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_c } } });
    try block.append(.{ .op = .{ .local_get = 0 }, .dest = v_g, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v_g, .rhs = v_c } }, .dest = v_r, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_r } });

    const changed = try forwardLocalGet(&func, allocator);
    try std.testing.expect(changed);
    // The add should now use v_c (the forwarded val) on both sides.
    try std.testing.expectEqual(v_c, block.instructions.items[3].op.add.lhs);
    try std.testing.expectEqual(v_c, block.instructions.items[3].op.add.rhs);
}

test "forwardLocalGet: repeated gets without set share the first dest" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 1);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v_a = func.newVReg();
    const v_b = func.newVReg();
    const v_r = func.newVReg();
    try block.append(.{ .op = .{ .local_get = 0 }, .dest = v_a, .type = .i32 });
    try block.append(.{ .op = .{ .local_get = 0 }, .dest = v_b, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v_a, .rhs = v_b } }, .dest = v_r, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_r } });

    const changed = try forwardLocalGet(&func, allocator);
    try std.testing.expect(changed);
    // Both adds' operands should coalesce to v_a (the first get's dest).
    try std.testing.expectEqual(v_a, block.instructions.items[2].op.add.lhs);
    try std.testing.expectEqual(v_a, block.instructions.items[2].op.add.rhs);
}

test "deadLocalSetElimination: removes set of never-read local" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 2); // 2 locals
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v_c = func.newVReg();
    const v_g = func.newVReg();
    // local 0 is set but never read; local 1 is set and read.
    try block.append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_c, .type = .i32 });
    try block.append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_c } } });
    try block.append(.{ .op = .{ .local_set = .{ .idx = 1, .val = v_c } } });
    try block.append(.{ .op = .{ .local_get = 1 }, .dest = v_g, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_g } });

    const changed = try deadLocalSetElimination(&func, allocator);
    try std.testing.expect(changed);
    // Only the set for local 0 should be removed.
    try std.testing.expectEqual(@as(usize, 4), block.instructions.items.len);
    // Verify the remaining set is for local 1.
    try std.testing.expectEqual(@as(u32, 1), block.instructions.items[1].op.local_set.idx);
}

test "deadLocalSetElimination: keeps set when local is read" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 1);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v_c = func.newVReg();
    const v_g = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 7 }, .dest = v_c, .type = .i32 });
    try block.append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_c } } });
    try block.append(.{ .op = .{ .local_get = 0 }, .dest = v_g, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_g } });

    const changed = try deadLocalSetElimination(&func, allocator);
    try std.testing.expect(!changed);
    try std.testing.expectEqual(@as(usize, 4), block.instructions.items.len);
}

test "i64 comparisons fold to i32 constants" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 1);
    defer func.deinit();
    const block = func.getBlock(try func.newBlock());

    const x = func.newVReg();
    const one = func.newVReg();
    try block.append(.{ .op = .{ .local_get = 0 }, .dest = x, .type = .i64 });
    try block.append(.{ .op = .{ .iconst_64 = 1 }, .dest = one, .type = .i64 });
    const comparisons = [_]ir.Inst.Op{
        .{ .eq = .{ .lhs = one, .rhs = one } },
        .{ .eqz = one },
        .{ .le_u = .{ .lhs = x, .rhs = x } },
        .{ .lt_s = .{ .lhs = x, .rhs = x } },
    };
    var sum = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = sum });
    for (comparisons) |op| {
        const flag = func.newVReg();
        const next = func.newVReg();
        try block.append(.{ .op = op, .dest = flag, .type = .i64 });
        try block.append(.{ .op = .{ .shl = .{ .lhs = sum, .rhs = flag } }, .dest = next });
        sum = next;
    }
    try block.append(.{ .op = .{ .ret = sum } });

    try std.testing.expect(try constantFold(&func, allocator));
    try std.testing.expect(try algebraicSimplify(&func, allocator));
    for ([_]i32{ 1, 0, 1, 0 }, 0..) |value, i| {
        const inst = func.blocks.items[0].instructions.items[3 + 2 * i];
        try std.testing.expectEqual(ir.IrType.i32, inst.type);
        try std.testing.expectEqual(value, inst.op.iconst_32);
    }
    try verifier.verifyFunction(&func, 0, .paranoid, allocator);
}

test "constantFold: shl of constants" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b = try func.newBlock();
    var block = &func.blocks.items[b];
    const va = func.newVReg();
    const vb = func.newVReg();
    const vr = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 5 }, .dest = va, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 3 }, .dest = vb, .type = .i32 });
    try block.append(.{ .op = .{ .shl = .{ .lhs = va, .rhs = vb } }, .dest = vr, .type = .i32 });
    try block.append(.{ .op = .{ .ret = vr } });

    const changed = try constantFold(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expectEqual(@as(i64, 40), block.instructions.items[2].op.iconst_32);
}

test "constantFold: unsigned compare lt_u" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b = try func.newBlock();
    var block = &func.blocks.items[b];
    const va = func.newVReg();
    const vb = func.newVReg();
    const vr = func.newVReg();
    // -1 as i32 (0xFFFFFFFF) < 1 unsigned? No: 0xFFFFFFFF > 1.
    try block.append(.{ .op = .{ .iconst_32 = -1 }, .dest = va, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 1 }, .dest = vb, .type = .i32 });
    try block.append(.{ .op = .{ .lt_u = .{ .lhs = va, .rhs = vb } }, .dest = vr, .type = .i32 });
    try block.append(.{ .op = .{ .ret = vr } });

    const changed = try constantFold(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expectEqual(@as(i64, 0), block.instructions.items[2].op.iconst_32);
}

test "constantFold: algebraic identity add zero" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b = try func.newBlock();
    var block = &func.blocks.items[b];
    const v_param = func.newVReg(); // vreg 0, param
    const v_zero = func.newVReg();
    const v_r = func.newVReg();
    const v_ret = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_zero, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v_param, .rhs = v_zero } }, .dest = v_r, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v_r, .rhs = v_r } }, .dest = v_ret, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_ret } });

    const changed = try constantFold(&func, allocator);
    try std.testing.expect(changed);
    // After identity rewrite, the second add should use v_param directly on both sides.
    try std.testing.expectEqual(v_param, block.instructions.items[2].op.add.lhs);
    try std.testing.expectEqual(v_param, block.instructions.items[2].op.add.rhs);
}

test "constantFold: select with constant cond picks branch" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 2, 1, 0);
    defer func.deinit();
    const b = try func.newBlock();
    var block = &func.blocks.items[b];
    const v_a = func.newVReg(); // param 0
    const v_b = func.newVReg(); // param 1
    const v_cond = func.newVReg();
    const v_sel = func.newVReg();
    const v_ret = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_cond, .type = .i32 });
    try block.append(.{ .op = .{ .select = .{ .cond = v_cond, .if_true = v_a, .if_false = v_b } }, .dest = v_sel, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v_sel, .rhs = v_sel } }, .dest = v_ret, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_ret } });

    const changed = try constantFold(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expectEqual(v_a, block.instructions.items[2].op.add.lhs);
    try std.testing.expectEqual(v_a, block.instructions.items[2].op.add.rhs);
}

test "inlineSmallFunctions: leaf with param-return is inlined" {
    const allocator = std.testing.allocator;
    var module = ir.IrModule.init(allocator);
    defer module.deinit();

    // Callee: fn id(x) -> x   { local.get 0; return }
    try module.functions.append(allocator, ir.IrFunction.init(allocator, 1, 1, 1));
    {
        const callee = &module.functions.items[0];
        const cb = try callee.newBlock();
        _ = callee.newVReg(); // param 0 placeholder
        const v_get = callee.newVReg();
        try callee.getBlock(cb).append(.{ .op = .{ .local_get = 0 }, .dest = v_get, .type = .i32 });
        try callee.getBlock(cb).append(.{ .op = .{ .ret = v_get } });
    }

    // Caller: fn main() -> i32   { i32.const 42; call 0; return }
    try module.functions.append(allocator, ir.IrFunction.init(allocator, 0, 1, 0));
    const args = try allocator.alloc(ir.VReg, 1);
    {
        const caller = &module.functions.items[1];
        const mb = try caller.newBlock();
        const v_arg = caller.newVReg();
        const v_ret = caller.newVReg();
        try caller.getBlock(mb).append(.{ .op = .{ .iconst_32 = 42 }, .dest = v_arg, .type = .i32 });
        args[0] = v_arg;
        try caller.getBlock(mb).append(.{ .op = .{ .call = .{ .func_idx = 0, .args = args } }, .dest = v_ret, .type = .i32 });
        try caller.getBlock(mb).append(.{ .op = .{ .ret = v_ret } });
    }

    const inlined = try inlineSmallFunctions(&module, allocator);
    try std.testing.expect(inlined);

    const caller = &module.functions.items[1];
    // V2 layout: B0 keeps [iconst_32, br clone_entry]; B1 = clone_entry [br B_after];
    // B2 = B_after [ret].
    try std.testing.expectEqual(@as(usize, 3), caller.blocks.items.len);
    const b0 = caller.blocks.items[0].instructions.items;
    try std.testing.expect(b0[0].op == .iconst_32);
    try std.testing.expect(b0[1].op == .br);
    try std.testing.expectEqual(@as(ir.BlockId, 1), b0[1].op.br);
    const clone_entry = caller.blocks.items[1].instructions.items;
    try std.testing.expect(clone_entry[0].op == .br);
    try std.testing.expectEqual(@as(ir.BlockId, 2), clone_entry[0].op.br);
    const b_after = caller.blocks.items[2].instructions.items;
    try std.testing.expect(b_after[0].op == .ret);
    // After local rename, the ret value should be the caller's iconst dest.
    try std.testing.expectEqual(b0[0].dest.?, b_after[0].op.ret.?);
}

test "stripDeadCodeAfterFirstTerminator: trims trailing dead code and frees owned slices (#784)" {
    // The frontend emits dead instructions after a block's terminator. They
    // must be trimmed before the module-level inliner's verifier check —
    // otherwise the block holds a non-final terminator (MultipleTerminators,
    // codegen-cli core 4 func #10300). The helper also frees owned operand
    // slices of dropped instructions; the testing allocator flags any leak
    // or double-free. Regression test for #784.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 1);
    defer func.deinit();

    const entry = try func.newBlock();
    const target = try func.newBlock();
    const v0 = func.newVReg();
    const v_dead = func.newVReg();
    try func.getBlock(entry).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .br = target } });
    // Dead tail after the terminator, including a `call` whose `args` slice is
    // heap-owned — the strip must free it (BasicBlock.deinit never sees it).
    const dead_args = try allocator.alloc(ir.VReg, 1);
    dead_args[0] = v0;
    try func.getBlock(entry).append(.{ .op = .{ .call = .{ .func_idx = 0, .args = dead_args } }, .dest = v_dead, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .br = target } });
    try func.getBlock(target).append(.{ .op = .{ .ret = v0 } });

    const changed = stripDeadCodeAfterFirstTerminator(&func);
    try std.testing.expect(changed);

    // entry is now exactly [iconst, br target]; every block ends at its sole
    // terminator and the function passes the verifier.
    const insts = func.getBlock(entry).instructions.items;
    try std.testing.expectEqual(@as(usize, 2), insts.len);
    try std.testing.expect(insts[1].op == .br);
    for (func.blocks.items) |block| {
        for (block.instructions.items, 0..) |inst, i| {
            try std.testing.expectEqual(i == block.instructions.items.len - 1, verifier.isTerminator(inst.op));
        }
    }
    try analysis.refreshBlockPredecessors(&func, allocator);
    try verifier.verifyFunction(&func, 0, .after_each_pass, allocator);

    // Idempotent: a second strip changes nothing.
    try std.testing.expect(!stripDeadCodeAfterFirstTerminator(&func));
}

test "inlineSmallFunctions: dead code after caller terminator does not leak into B_after (#784)" {
    // The frontend may emit dead instructions after a block's terminator
    // (trimmed by promoteLocalsToSSA, which runs *after* the module-level
    // inliner on outer-0; runPassesWithOptions hoists the strip before the
    // outer loop). This test exercises the inliner's own defense: when a
    // non-tail call precedes such a terminator, the post-call tail moved into
    // B_after must stop at the terminator — otherwise B_after ends up with a
    // terminator that is not its last instruction (MultipleTerminators).
    const allocator = std.testing.allocator;
    var module = ir.IrModule.init(allocator);
    defer module.deinit();

    // Callee: fn id(x) -> x   { local.get 0; return }
    try module.functions.append(allocator, ir.IrFunction.init(allocator, 1, 1, 1));
    {
        const callee = &module.functions.items[0];
        const cb = try callee.newBlock();
        _ = callee.newVReg(); // param 0 placeholder
        const v_get = callee.newVReg();
        try callee.getBlock(cb).append(.{ .op = .{ .local_get = 0 }, .dest = v_get, .type = .i32 });
        try callee.getBlock(cb).append(.{ .op = .{ .ret = v_get } });
    }

    // Caller:
    //   entry: iconst 42; call 0 -> v_ret; br cont; <DEAD iconst 7>
    //   cont:  ret v_ret
    // The trailing `iconst 7` sits after `br cont` (frontend-style dead code).
    try module.functions.append(allocator, ir.IrFunction.init(allocator, 0, 1, 0));
    const args = try allocator.alloc(ir.VReg, 1);
    {
        const caller = &module.functions.items[1];
        const entry = try caller.newBlock();
        const cont = try caller.newBlock();
        const v_arg = caller.newVReg();
        const v_ret = caller.newVReg();
        const v_dead = caller.newVReg();
        try caller.getBlock(entry).append(.{ .op = .{ .iconst_32 = 42 }, .dest = v_arg, .type = .i32 });
        args[0] = v_arg;
        try caller.getBlock(entry).append(.{ .op = .{ .call = .{ .func_idx = 0, .args = args } }, .dest = v_ret, .type = .i32 });
        try caller.getBlock(entry).append(.{ .op = .{ .br = cont } });
        // Dead code after the terminator — must not survive into B_after.
        try caller.getBlock(entry).append(.{ .op = .{ .iconst_32 = 7 }, .dest = v_dead, .type = .i32 });
        try caller.getBlock(cont).append(.{ .op = .{ .ret = v_ret } });
    }

    const inlined = try inlineSmallFunctions(&module, allocator);
    try std.testing.expect(inlined);

    // Every block must have exactly one terminator, and it must be last.
    const caller = &module.functions.items[1];
    for (caller.blocks.items) |block| {
        const insts = block.instructions.items;
        try std.testing.expect(insts.len > 0);
        for (insts, 0..) |inst, i| {
            const is_last = (i == insts.len - 1);
            try std.testing.expectEqual(is_last, verifier.isTerminator(inst.op));
        }
    }

    // And the function passes the IR verifier (the check the inliner pipeline
    // runs after every inlining round).
    try verifier.verifyFunction(caller, 1, .after_each_pass, allocator);
}

test "inlineSmallFunctions: multi-block if/else callee is inlined" {
    const allocator = std.testing.allocator;
    var module = ir.IrModule.init(allocator);
    defer module.deinit();

    // Callee: fn cond(p, a, b) -> i32   { if p then a else b }
    //   entry: local_get 0; br_if t, e
    //   t:     local_get 1; ret
    //   e:     local_get 2; ret
    try module.functions.append(allocator, ir.IrFunction.init(allocator, 3, 1, 3));
    {
        const callee = &module.functions.items[0];
        const c_entry = try callee.newBlock();
        const c_then = try callee.newBlock();
        const c_else = try callee.newBlock();
        _ = callee.newVReg(); // param 0 placeholder
        _ = callee.newVReg(); // param 1 placeholder
        _ = callee.newVReg(); // param 2 placeholder
        const v_p = callee.newVReg();
        const v_a = callee.newVReg();
        const v_b = callee.newVReg();
        try callee.getBlock(c_entry).append(.{ .op = .{ .local_get = 0 }, .dest = v_p, .type = .i32 });
        try callee.getBlock(c_entry).append(.{ .op = .{ .br_if = .{ .cond = v_p, .then_block = c_then, .else_block = c_else } } });
        try callee.getBlock(c_then).append(.{ .op = .{ .local_get = 1 }, .dest = v_a, .type = .i32 });
        try callee.getBlock(c_then).append(.{ .op = .{ .ret = v_a } });
        try callee.getBlock(c_else).append(.{ .op = .{ .local_get = 2 }, .dest = v_b, .type = .i32 });
        try callee.getBlock(c_else).append(.{ .op = .{ .ret = v_b } });
    }
    // Test only hits the "result_count=1 requires exactly 1 ret" branch:
    // two rets means this callee is ineligible. Confirm that path, then
    // rewrite with a single-ret variant.
    try std.testing.expect(!isInlinable(&module.functions.items[0], 32, 8));

    // Now build a single-ret if/else: merge via br to a common tail.
    module.functions.items[0].deinit();
    module.functions.items[0] = ir.IrFunction.init(allocator, 3, 1, 3);
    {
        const callee = &module.functions.items[0];
        const c_entry = try callee.newBlock();
        const c_then = try callee.newBlock();
        const c_else = try callee.newBlock();
        const c_tail = try callee.newBlock();
        _ = callee.newVReg();
        _ = callee.newVReg();
        _ = callee.newVReg();
        const v_p = callee.newVReg();
        const v_a = callee.newVReg();
        const v_b = callee.newVReg();
        const v_x = callee.newVReg();
        // Not truly phi-safe (both branches def different vregs for v_x,
        // real IR would use a local_set), but this module-level inliner
        // just clones blocks verbatim. For test we just check that
        // multi-block callees with a single ret get inlined structurally.
        try callee.getBlock(c_entry).append(.{ .op = .{ .local_get = 0 }, .dest = v_p, .type = .i32 });
        try callee.getBlock(c_entry).append(.{ .op = .{ .br_if = .{ .cond = v_p, .then_block = c_then, .else_block = c_else } } });
        try callee.getBlock(c_then).append(.{ .op = .{ .local_get = 1 }, .dest = v_a, .type = .i32 });
        try callee.getBlock(c_then).append(.{ .op = .{ .br = c_tail } });
        try callee.getBlock(c_else).append(.{ .op = .{ .local_get = 2 }, .dest = v_b, .type = .i32 });
        try callee.getBlock(c_else).append(.{ .op = .{ .br = c_tail } });
        try callee.getBlock(c_tail).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_x, .type = .i32 });
        try callee.getBlock(c_tail).append(.{ .op = .{ .ret = v_x } });
    }
    try std.testing.expect(isInlinable(&module.functions.items[0], 32, 8));

    // Caller: fn main(p, a, b) -> i32  { call 0(p, a, b); return }
    try module.functions.append(allocator, ir.IrFunction.init(allocator, 3, 1, 3));
    const args = try allocator.alloc(ir.VReg, 3);
    {
        const caller = &module.functions.items[1];
        const mb = try caller.newBlock();
        _ = caller.newVReg();
        _ = caller.newVReg();
        _ = caller.newVReg();
        const v_p = caller.newVReg();
        const v_a = caller.newVReg();
        const v_b = caller.newVReg();
        const v_r = caller.newVReg();
        try caller.getBlock(mb).append(.{ .op = .{ .local_get = 0 }, .dest = v_p, .type = .i32 });
        try caller.getBlock(mb).append(.{ .op = .{ .local_get = 1 }, .dest = v_a, .type = .i32 });
        try caller.getBlock(mb).append(.{ .op = .{ .local_get = 2 }, .dest = v_b, .type = .i32 });
        args[0] = v_p;
        args[1] = v_a;
        args[2] = v_b;
        try caller.getBlock(mb).append(.{ .op = .{ .call = .{ .func_idx = 0, .args = args } }, .dest = v_r, .type = .i32 });
        try caller.getBlock(mb).append(.{ .op = .{ .ret = v_r } });
    }

    const inlined = try inlineSmallFunctions(&module, allocator);
    try std.testing.expect(inlined);

    const caller = &module.functions.items[1];
    // Before inlining: 1 block. After: 1 (B) + 1 (B_after) + 4 (clones) = 6.
    try std.testing.expectEqual(@as(usize, 6), caller.blocks.items.len);
    // B ends with `br clone_entry`.
    const b0 = caller.blocks.items[0].instructions.items;
    try std.testing.expect(b0[b0.len - 1].op == .br);
    // No remaining `.call` instructions anywhere.
    for (caller.blocks.items) |blk| {
        for (blk.instructions.items) |inst| try std.testing.expect(inst.op != .call);
    }
}

test "inlineSmallFunctions: local_set callee gets inlined with synthetic local renumbering" {
    const allocator = std.testing.allocator;
    var module = ir.IrModule.init(allocator);
    defer module.deinit();

    // Callee: fn set_param(x) -> i32 { local.set 0, 7; local.get 0; return }
    try module.functions.append(allocator, ir.IrFunction.init(allocator, 1, 1, 1));
    {
        const callee = &module.functions.items[0];
        const cb = try callee.newBlock();
        _ = callee.newVReg(); // param 0 placeholder
        const v_new = callee.newVReg();
        const v_get = callee.newVReg();
        try callee.getBlock(cb).append(.{ .op = .{ .iconst_32 = 7 }, .dest = v_new, .type = .i32 });
        try callee.getBlock(cb).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_new } } });
        try callee.getBlock(cb).append(.{ .op = .{ .local_get = 0 }, .dest = v_get, .type = .i32 });
        try callee.getBlock(cb).append(.{ .op = .{ .ret = v_get } });
    }

    // Caller has one original local; the inlined callee must not reuse local 0.
    try module.functions.append(allocator, ir.IrFunction.init(allocator, 1, 1, 1));
    const args = try allocator.alloc(ir.VReg, 1);
    const caller_original_locals = module.functions.items[1].local_count;
    {
        const caller = &module.functions.items[1];
        const mb = try caller.newBlock();
        _ = caller.newVReg(); // param 0 placeholder
        const v_arg = caller.newVReg();
        const v_ret = caller.newVReg();
        try caller.getBlock(mb).append(.{ .op = .{ .local_get = 0 }, .dest = v_arg, .type = .i32 });
        args[0] = v_arg;
        try caller.getBlock(mb).append(.{ .op = .{ .call = .{ .func_idx = 0, .args = args } }, .dest = v_ret, .type = .i32 });
        try caller.getBlock(mb).append(.{ .op = .{ .ret = v_ret } });
    }

    const inlined = try inlineSmallFunctions(&module, allocator);
    try std.testing.expect(inlined);

    const caller = &module.functions.items[1];
    try std.testing.expectEqual(caller_original_locals + 1, caller.local_count);
    const clone_entry = caller.blocks.items[1].instructions.items;
    var saw_local_set = false;
    var saw_local_get = false;
    for (clone_entry) |inst| {
        switch (inst.op) {
            .local_set => |ls| {
                try std.testing.expect(ls.idx >= caller_original_locals);
                saw_local_set = true;
            },
            .local_get => |idx| {
                try std.testing.expect(idx >= caller_original_locals);
                saw_local_get = true;
            },
            else => {},
        }
    }
    try std.testing.expect(saw_local_set);
    try std.testing.expect(saw_local_get);
}

test "inlineSmallFunctions: multi-block callee with declared locals zero-inits synthetic local" {
    const allocator = std.testing.allocator;
    var module = ir.IrModule.init(allocator);
    defer module.deinit();

    // Callee: fn read_declared(x) -> i32 { local.get 1; br tail; tail: ret }
    try module.functions.append(allocator, ir.IrFunction.init(allocator, 1, 1, 2));
    {
        const callee = &module.functions.items[0];
        const c_entry = try callee.newBlock();
        const c_tail = try callee.newBlock();
        _ = callee.newVReg(); // param 0 placeholder
        const v_local = callee.newVReg();
        try callee.getBlock(c_entry).append(.{ .op = .{ .local_get = 1 }, .dest = v_local, .type = .i32 });
        try callee.getBlock(c_entry).append(.{ .op = .{ .br = c_tail } });
        try callee.getBlock(c_tail).append(.{ .op = .{ .ret = v_local } });
    }

    try module.functions.append(allocator, ir.IrFunction.init(allocator, 1, 1, 1));
    const args = try allocator.alloc(ir.VReg, 1);
    const caller_original_locals = module.functions.items[1].local_count;
    {
        const caller = &module.functions.items[1];
        const mb = try caller.newBlock();
        _ = caller.newVReg(); // param 0 placeholder
        const v_arg = caller.newVReg();
        const v_ret = caller.newVReg();
        try caller.getBlock(mb).append(.{ .op = .{ .local_get = 0 }, .dest = v_arg, .type = .i32 });
        args[0] = v_arg;
        try caller.getBlock(mb).append(.{ .op = .{ .call = .{ .func_idx = 0, .args = args } }, .dest = v_ret, .type = .i32 });
        try caller.getBlock(mb).append(.{ .op = .{ .ret = v_ret } });
    }

    const inlined = try inlineSmallFunctions(&module, allocator);
    try std.testing.expect(inlined);

    const caller = &module.functions.items[1];
    try std.testing.expectEqual(caller_original_locals + 2, caller.local_count);
    const clone_entry = caller.blocks.items[1].instructions.items;
    try std.testing.expect(clone_entry[0].op == .local_set);
    try std.testing.expectEqual(caller_original_locals, clone_entry[0].op.local_set.idx);
    try std.testing.expect(clone_entry[1].op == .iconst_32);
    try std.testing.expectEqual(@as(i32, 0), clone_entry[1].op.iconst_32);
    try std.testing.expect(clone_entry[2].op == .local_set);
    try std.testing.expectEqual(caller_original_locals + 1, clone_entry[2].op.local_set.idx);
    try std.testing.expectEqual(clone_entry[1].dest.?, clone_entry[2].op.local_set.val);
    try std.testing.expect(clone_entry[3].op == .local_get);
    try std.testing.expectEqual(caller_original_locals + 1, clone_entry[3].op.local_get);
}

test "inlineSmallFunctions: br_table callee gets inlined with remapped targets" {
    const allocator = std.testing.allocator;
    var module = ir.IrModule.init(allocator);
    defer module.deinit();

    const callee_targets = try allocator.alloc(ir.BlockId, 2);
    defer allocator.free(callee_targets);

    // Callee: br_table over two branch blocks plus a default tail, with one ret.
    try module.functions.append(allocator, ir.IrFunction.init(allocator, 1, 1, 1));
    {
        const callee = &module.functions.items[0];
        const c_entry = try callee.newBlock();
        const c_t0 = try callee.newBlock();
        const c_t1 = try callee.newBlock();
        const c_tail = try callee.newBlock();
        callee_targets[0] = c_t0;
        callee_targets[1] = c_t1;
        _ = callee.newVReg(); // param 0 placeholder
        const v_idx = callee.newVReg();
        const v_ret = callee.newVReg();
        try callee.getBlock(c_entry).append(.{ .op = .{ .local_get = 0 }, .dest = v_idx, .type = .i32 });
        try callee.getBlock(c_entry).append(.{ .op = .{ .br_table = .{
            .index = v_idx,
            .targets = callee_targets,
            .default = c_tail,
        } } });
        try callee.getBlock(c_t0).append(.{ .op = .{ .br = c_tail } });
        try callee.getBlock(c_t1).append(.{ .op = .{ .br = c_tail } });
        try callee.getBlock(c_tail).append(.{ .op = .{ .iconst_32 = 11 }, .dest = v_ret, .type = .i32 });
        try callee.getBlock(c_tail).append(.{ .op = .{ .ret = v_ret } });
    }

    try module.functions.append(allocator, ir.IrFunction.init(allocator, 1, 1, 1));
    const args = try allocator.alloc(ir.VReg, 1);
    {
        const caller = &module.functions.items[1];
        const mb = try caller.newBlock();
        _ = caller.newVReg(); // param 0 placeholder
        const v_arg = caller.newVReg();
        const v_ret = caller.newVReg();
        try caller.getBlock(mb).append(.{ .op = .{ .local_get = 0 }, .dest = v_arg, .type = .i32 });
        args[0] = v_arg;
        try caller.getBlock(mb).append(.{ .op = .{ .call = .{ .func_idx = 0, .args = args } }, .dest = v_ret, .type = .i32 });
        try caller.getBlock(mb).append(.{ .op = .{ .ret = v_ret } });
    }

    const inlined = try inlineSmallFunctions(&module, allocator);
    try std.testing.expect(inlined);

    const caller = &module.functions.items[1];
    const clone_offset: ir.BlockId = 1;
    const br_table_inst = caller.blocks.items[clone_offset].instructions.items[0];
    try std.testing.expect(br_table_inst.op == .br_table);
    const bt = br_table_inst.op.br_table;
    try std.testing.expectEqual(clone_offset + 1, bt.targets[0]);
    try std.testing.expectEqual(clone_offset + 2, bt.targets[1]);
    try std.testing.expectEqual(clone_offset + 3, bt.default);
    try std.testing.expectEqual(module.functions.items[1].blocks.items[0].instructions.items[0].dest.?, bt.index);
}

test "isInlinable rejects ops whose operand slices a copy would share" {
    const allocator = std.testing.allocator;
    const Op = ir.Inst.Op;
    const sharing = [_]Op{
        .{ .call = .{ .func_idx = 0 } },
        .{ .call_indirect = .{ .type_idx = 0, .elem_idx = 0 } },
        .{ .call_ref = .{ .type_idx = 0, .func_ref = 0 } },
        .{ .ret_multi = &.{} },
        .{ .phi = &.{} },
        .{ .parallel_copy = &.{} },
        .{ .try_table_begin = .{ .result_arity = 0, .clauses = &.{} } },
        .{ .throw = .{ .tag_idx = 0, .args = &.{} } },
    };
    const cloned_by_inliner: Op = .{ .br_table = .{ .index = 0, .targets = &.{}, .default = 0 } };
    for (sharing ++ .{cloned_by_inliner}, 0..) |op, i| {
        try std.testing.expect((ir.Inst{ .op = op }).hasSliceOperand());
        var func = ir.IrFunction.init(allocator, 1, 0, 1);
        defer func.deinit();
        const block = func.getBlock(try func.newBlock());
        try block.append(.{ .op = op });
        try block.append(.{ .op = .{ .ret = null } });
        try std.testing.expectEqual(i == sharing.len, isInlinable(&func, 64, 16));
    }
    try std.testing.expect(!(ir.Inst{ .op = .{ .iconst_32 = 0 } }).hasSliceOperand());
    try std.testing.expect(!(ir.Inst{ .op = .{ .ret = 1 } }).hasSliceOperand());
}

test "inlining on several threads leaves callees with exception operands alone" {
    const allocator = std.testing.allocator;
    const CatchClause = ir.Inst.CatchClause;
    for ([_]u32{ 1, 8 }) |jobs| {
        var module = ir.IrModule.init(allocator);
        defer module.deinit();
        {
            // (func (param i32) (if (local.get 0) (then (throw 0 (local.get 0)))))
            var thrower = ir.IrFunction.init(allocator, 1, 0, 1);
            errdefer thrower.deinit();
            _ = thrower.newVReg();
            for (0..3) |_| _ = try thrower.newBlock();
            const cond = thrower.newVReg();
            try thrower.getBlock(0).append(.{ .op = .{ .local_get = 0 }, .dest = cond });
            try thrower.getBlock(0).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = 1, .else_block = 2 } } });
            const payload = thrower.newVReg();
            try thrower.getBlock(1).append(.{ .op = .{ .local_get = 0 }, .dest = payload });
            try thrower.getBlock(1).append(.{ .op = .{ .throw = .{ .tag_idx = 0, .args = try allocator.dupe(ir.VReg, &.{payload}) } } });
            try thrower.getBlock(2).append(.{ .op = .{ .ret = null } });
            _ = try module.addFunction(thrower);

            // (func (param i32) (try_table (catch_all 0)))
            var catcher = ir.IrFunction.init(allocator, 1, 0, 1);
            errdefer catcher.deinit();
            _ = catcher.newVReg();
            for (0..2) |_| _ = try catcher.newBlock();
            try catcher.getBlock(0).append(.{ .op = .{ .try_table_begin = .{
                .result_arity = 0,
                .clauses = try allocator.dupe(CatchClause, &.{.{ .kind = 2, .handler = 1 }}),
            } } });
            try catcher.getBlock(0).append(.{ .op = .try_table_end });
            try catcher.getBlock(0).append(.{ .op = .{ .br = 1 } });
            try catcher.getBlock(1).append(.{ .op = .{ .ret = null } });
            _ = try module.addFunction(catcher);
        }
        const caller_count = 80;
        for (0..caller_count) |i| {
            var caller = ir.IrFunction.init(allocator, 0, 0, 0);
            errdefer caller.deinit();
            const block = caller.getBlock(try caller.newBlock());
            const arg = caller.newVReg();
            try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = arg });
            for (0..1700 + 2 * i) |k| try block.append(.{ .op = .{ .iconst_32 = @intCast(k) }, .dest = caller.newVReg() });
            for (0..2) |callee| try block.append(.{ .op = .{ .call = .{ .func_idx = @intCast(callee), .args = try allocator.dupe(ir.VReg, &.{arg}) } } });
            try block.append(.{ .op = .{ .ret = null } });
            _ = try module.addFunction(caller);
        }
        var weights: [caller_count + 2]u32 = undefined;
        for (module.functions.items, &weights) |*func, *weight| weight.* = pass_jobs.inlineWeightOf(func);
        const parallel = @import("../parallel.zig");
        if (parallel.supported) try std.testing.expectEqual(jobs, parallel.workerCount(&weights, jobs));

        _ = try inlineSmallFunctionsCount(&module, allocator, null, &.{}, jobs);

        try std.testing.expectEqualSlices(ir.VReg, &.{2}, module.functions.items[0].blocks.items[1].instructions.items[1].op.throw.args);
        try std.testing.expectEqual(1, module.functions.items[1].blocks.items[0].instructions.items[0].op.try_table_begin.clauses[0].handler);
        var owners = std.AutoHashMap(usize, void).init(allocator);
        defer owners.deinit();
        for (module.functions.items) |*func| for (func.blocks.items) |*block| for (block.instructions.items) |inst| {
            const address = switch (inst.op) {
                .throw => |th| @intFromPtr(th.args.ptr),
                .try_table_begin => |tt| @intFromPtr(tt.clauses.ptr),
                else => continue,
            };
            try std.testing.expect(!(try owners.getOrPut(address)).found_existing);
        };
    }
}

test "runPasses: non-matching mod filter preserves second inlining round" {
    // Scenario: a caller invokes a small leaf callee with an argument that
    // is itself the result of a small chain (local.get → constant fold).
    // After the first per-function fixpoint round the call survives, but
    // it now has a constant-folded argument, which still satisfies the
    // existing inliner's eligibility. The second outer round must inline
    // it. We use two levels of indirection so that the first round only
    // inlines the innermost callee, and the second round inlines what
    // becomes the new leaf after that.
    const allocator = std.testing.allocator;
    var module = ir.IrModule.init(allocator);
    defer module.deinit();

    // f0 (innermost leaf): fn id(x) -> x.
    try module.functions.append(allocator, ir.IrFunction.init(allocator, 1, 1, 1));
    {
        const f = &module.functions.items[0];
        const cb = try f.newBlock();
        _ = f.newVReg();
        const v_get = f.newVReg();
        try f.getBlock(cb).append(.{ .op = .{ .local_get = 0 }, .dest = v_get, .type = .i32 });
        try f.getBlock(cb).append(.{ .op = .{ .ret = v_get } });
    }

    // f1 (middle): fn middle(x) -> x. Calls f0(x). On the first outer
    // round f1 is not eligible (it contains a `call`), so its body is
    // simplified but f2's call to it survives. After the first
    // per-function fixpoint, f0 has been inlined into f1, making f1 a
    // pass-through that becomes eligible. The second outer round then
    // inlines f1 into f2.
    try module.functions.append(allocator, ir.IrFunction.init(allocator, 1, 1, 1));
    const f1_args = try allocator.alloc(ir.VReg, 1);
    {
        const f = &module.functions.items[1];
        const cb = try f.newBlock();
        _ = f.newVReg();
        const v_arg = f.newVReg();
        const v_ret = f.newVReg();
        try f.getBlock(cb).append(.{ .op = .{ .local_get = 0 }, .dest = v_arg, .type = .i32 });
        f1_args[0] = v_arg;
        try f.getBlock(cb).append(.{ .op = .{ .call = .{ .func_idx = 0, .args = f1_args } }, .dest = v_ret, .type = .i32 });
        try f.getBlock(cb).append(.{ .op = .{ .ret = v_ret } });
    }

    // f2 (caller): fn main() -> i32 { call middle(42); ret }.
    try module.functions.append(allocator, ir.IrFunction.init(allocator, 0, 1, 0));
    const f2_args = try allocator.alloc(ir.VReg, 1);
    {
        const f = &module.functions.items[2];
        const cb = try f.newBlock();
        const v_arg = f.newVReg();
        const v_ret = f.newVReg();
        try f.getBlock(cb).append(.{ .op = .{ .iconst_32 = 42 }, .dest = v_arg, .type = .i32 });
        f2_args[0] = v_arg;
        try f.getBlock(cb).append(.{ .op = .{ .call = .{ .func_idx = 1, .args = f2_args } }, .dest = v_ret, .type = .i32 });
        try f.getBlock(cb).append(.{ .op = .{ .ret = v_ret } });
    }

    // Use a minimal pass list to keep the test focused. forwardLocalGet
    // and constantFold are what the issue's motivating example relies on.
    const test_passes = [_]PassFn{
        &forwardLocalGet,
        &constantFold,
        &deadCodeElimination,
    };
    const mod4_only = [_]u32{4};
    const spec: PassBisectSpec = .{ .skip_inline_small = &mod4_only };
    _ = try runPassesWithOptions(&module, &test_passes, allocator, .{ .bisect = spec, .module_idx = 0 });

    // After two outer rounds, f2 must contain no `.call` instructions:
    // f0 was inlined into f1 during the first outer round, and the now
    // pass-through f1 was inlined into f2 during the second outer round.
    const caller = &module.functions.items[2];
    for (caller.blocks.items) |blk| {
        for (blk.instructions.items) |inst| {
            try std.testing.expect(inst.op != .call);
        }
    }
}

fn outerScopeBuildDelayedInlineModule(allocator: std.mem.Allocator) !ir.IrModule {
    var module = ir.IrModule.init(allocator);
    errdefer module.deinit();

    // f0 starts too large (and with two returns) to inline. The first
    // per-function round folds its constant branch and scrubs the now-dead
    // large block, making f0 eligible for the second outer inlining round.
    try module.functions.append(allocator, ir.IrFunction.init(allocator, 0, 1, 0));
    {
        const f = &module.functions.items[0];
        const entry = try f.newBlock();
        const dead = try f.newBlock();
        const done = try f.newBlock();

        const v_cond = f.newVReg();
        try f.getBlock(entry).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_cond, .type = .i32 });
        try f.getBlock(entry).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = dead, .else_block = done } } });

        var i: u32 = 0;
        while (i < inline_small_max_insts) : (i += 1) {
            const v_pad = f.newVReg();
            try f.getBlock(dead).append(.{ .op = .{ .iconst_32 = @intCast(i) }, .dest = v_pad, .type = .i32 });
        }
        const v_dead = f.newVReg();
        try f.getBlock(dead).append(.{ .op = .{ .iconst_32 = 99 }, .dest = v_dead, .type = .i32 });
        try f.getBlock(dead).append(.{ .op = .{ .ret = v_dead } });

        const v_ret = f.newVReg();
        try f.getBlock(done).append(.{ .op = .{ .iconst_32 = 7 }, .dest = v_ret, .type = .i32 });
        try f.getBlock(done).append(.{ .op = .{ .ret = v_ret } });
    }

    // f1 is the only caller changed by the second outer round.
    try module.functions.append(allocator, ir.IrFunction.init(allocator, 0, 1, 0));
    {
        const f = &module.functions.items[1];
        const entry = try f.newBlock();
        const v_call = f.newVReg();
        try f.getBlock(entry).append(.{ .op = .{ .call = .{ .func_idx = 0 } }, .dest = v_call, .type = .i32 });
        try f.getBlock(entry).append(.{ .op = .{ .ret = v_call } });
    }

    // f2 is independent and should not be revisited in outer_iter == 1.
    try module.functions.append(allocator, ir.IrFunction.init(allocator, 0, 1, 0));
    {
        const f = &module.functions.items[2];
        const entry = try f.newBlock();
        const v_ret = f.newVReg();
        try f.getBlock(entry).append(.{ .op = .{ .iconst_32 = 11 }, .dest = v_ret, .type = .i32 });
        try f.getBlock(entry).append(.{ .op = .{ .ret = v_ret } });
    }

    return module;
}

fn outerScopeFunctionHasCall(func: *const ir.IrFunction) bool {
    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            if (inst.op == .call) return true;
        }
    }
    return false;
}

fn outerScopeExpectSameIr(expected: *const ir.IrModule, actual: *const ir.IrModule) !void {
    try std.testing.expectEqual(expected.functions.items.len, actual.functions.items.len);
    for (expected.functions.items, actual.functions.items) |expected_func, actual_func| {
        try std.testing.expectEqual(expected_func.param_count, actual_func.param_count);
        try std.testing.expectEqual(expected_func.result_count, actual_func.result_count);
        try std.testing.expectEqual(expected_func.local_count, actual_func.local_count);
        try std.testing.expectEqual(expected_func.next_vreg, actual_func.next_vreg);
        try std.testing.expectEqual(expected_func.blocks.items.len, actual_func.blocks.items.len);
        for (expected_func.blocks.items, actual_func.blocks.items) |expected_block, actual_block| {
            try std.testing.expectEqual(expected_block.id, actual_block.id);
            try std.testing.expectEqual(expected_block.instructions.items.len, actual_block.instructions.items.len);
            for (expected_block.instructions.items, actual_block.instructions.items) |expected_inst, actual_inst| {
                try std.testing.expectEqualDeep(expected_inst, actual_inst);
            }
        }
    }
}

const OuterScopeDumpStats = struct {
    outer1_fold_constant_branches: [3]u32 = .{ 0, 0, 0 },

    fn callback(ctx: *anyopaque, info: DumpInfo) anyerror!void {
        const stats: *OuterScopeDumpStats = @ptrCast(@alignCast(ctx));
        if (info.outer_iter == 1 and std.mem.eql(u8, info.pass_name, "foldConstantBranches")) {
            stats.outer1_fold_constant_branches[@intCast(info.func_index)] += 1;
        }
    }
};

test "runPasses: second outer round only revisits callers changed by inlining" {
    const allocator = std.testing.allocator;
    var scoped = try outerScopeBuildDelayedInlineModule(allocator);
    defer scoped.deinit();
    var full = try outerScopeBuildDelayedInlineModule(allocator);
    defer full.deinit();

    const test_passes = [_]PassFn{&foldConstantBranches};
    var stats = OuterScopeDumpStats{};
    _ = try runPassesWithOptionsScoped(&scoped, &test_passes, allocator, .{
        .dump_hook = .{ .ctx = &stats, .callback = OuterScopeDumpStats.callback },
    }, true);
    _ = try runPassesWithOptionsScoped(&full, &test_passes, allocator, .{}, false);

    try outerScopeExpectSameIr(&full, &scoped);
    try std.testing.expect(!outerScopeFunctionHasCall(&scoped.functions.items[1]));
    try std.testing.expectEqual(@as(u32, 0), stats.outer1_fold_constant_branches[0]);
    try std.testing.expect(stats.outer1_fold_constant_branches[1] > 0);
    try std.testing.expectEqual(@as(u32, 0), stats.outer1_fold_constant_branches[2]);
}

test "foldConstantBranches: zero cond picks else block" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const v_c = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_c, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = v_c, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b1).append(.{ .op = .{ .ret = null } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = null } });

    const changed = try foldConstantBranches(&func, allocator);
    try std.testing.expect(changed);
    const last = func.getBlock(b0).instructions.items[1];
    try std.testing.expect(last.op == .br);
    try std.testing.expectEqual(b2, last.op.br);
}

test "foldConstantBranches: nonzero cond picks then block" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const v_c = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 42 }, .dest = v_c, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = v_c, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b1).append(.{ .op = .{ .ret = null } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = null } });

    const changed = try foldConstantBranches(&func, allocator);
    try std.testing.expect(changed);
    const last = func.getBlock(b0).instructions.items[1];
    try std.testing.expect(last.op == .br);
    try std.testing.expectEqual(b1, last.op.br);
}

test "strengthReduceDivRem: div_u(x, 8) → shr_u(x, 3)" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v_x = func.newVReg();
    const v_c = func.newVReg();
    const v_r = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 8 }, .dest = v_c });
    try block.append(.{ .op = .{ .div_u = .{ .lhs = v_x, .rhs = v_c } }, .dest = v_r });
    try block.append(.{ .op = .{ .ret = v_r } });

    const changed = try strengthReduceDivRem(&func, allocator);
    try std.testing.expect(changed);

    // Block: iconst_32=8, iconst_32=3, shr_u(v_x, shift_vreg), ret.
    try std.testing.expectEqual(@as(usize, 4), block.instructions.items.len);
    try std.testing.expectEqual(ir.Inst.Op{ .iconst_32 = 3 }, block.instructions.items[1].op);
    switch (block.instructions.items[2].op) {
        .shr_u => |bin| {
            try std.testing.expectEqual(v_x, bin.lhs);
            try std.testing.expectEqual(block.instructions.items[1].dest.?, bin.rhs);
        },
        else => try std.testing.expect(false),
    }
    try std.testing.expectEqual(v_r, block.instructions.items[2].dest.?);
}

test "strengthReduceDivRem: rem_u(x, 16) → and(x, 15)" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v_x = func.newVReg();
    const v_c = func.newVReg();
    const v_r = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 16 }, .dest = v_c });
    try block.append(.{ .op = .{ .rem_u = .{ .lhs = v_x, .rhs = v_c } }, .dest = v_r });
    try block.append(.{ .op = .{ .ret = v_r } });

    const changed = try strengthReduceDivRem(&func, allocator);
    try std.testing.expect(changed);

    // Block: iconst_32=16, iconst_32=15, and(v_x, mask_vreg), ret.
    try std.testing.expectEqual(@as(usize, 4), block.instructions.items.len);
    try std.testing.expectEqual(ir.Inst.Op{ .iconst_32 = 15 }, block.instructions.items[1].op);
    switch (block.instructions.items[2].op) {
        .@"and" => |bin| {
            try std.testing.expectEqual(v_x, bin.lhs);
            try std.testing.expectEqual(block.instructions.items[1].dest.?, bin.rhs);
        },
        else => try std.testing.expect(false),
    }
    try std.testing.expectEqual(v_r, block.instructions.items[2].dest.?);
}

test "strengthReduceDivRem: i64 div_u by 2^32" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v_x = func.newVReg();
    const v_c = func.newVReg();
    const v_r = func.newVReg();
    try block.append(.{ .op = .{ .iconst_64 = 1 << 32 }, .dest = v_c, .type = .i64 });
    try block.append(.{ .op = .{ .div_u = .{ .lhs = v_x, .rhs = v_c } }, .dest = v_r, .type = .i64 });
    try block.append(.{ .op = .{ .ret = v_r } });

    const changed = try strengthReduceDivRem(&func, allocator);
    try std.testing.expect(changed);

    try std.testing.expectEqual(ir.Inst.Op{ .iconst_64 = 32 }, block.instructions.items[1].op);
    try std.testing.expectEqual(ir.IrType.i64, block.instructions.items[1].type);
    switch (block.instructions.items[2].op) {
        .shr_u => |bin| {
            try std.testing.expectEqual(v_x, bin.lhs);
        },
        else => try std.testing.expect(false),
    }
}

test "strengthReduceDivRem: rem_u i64 by 2^63 uses full mask" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v_x = func.newVReg();
    const v_c = func.newVReg();
    const v_r = func.newVReg();
    const divisor: i64 = @bitCast(@as(u64, 1) << 63); // interpreted as 2^63 unsigned
    try block.append(.{ .op = .{ .iconst_64 = divisor }, .dest = v_c, .type = .i64 });
    try block.append(.{ .op = .{ .rem_u = .{ .lhs = v_x, .rhs = v_c } }, .dest = v_r, .type = .i64 });
    try block.append(.{ .op = .{ .ret = v_r } });

    const changed = try strengthReduceDivRem(&func, allocator);
    try std.testing.expect(changed);

    // Mask for rem_u by 2^63 is 2^63 - 1 == 0x7FFF_FFFF_FFFF_FFFF.
    const expected_mask: i64 = @bitCast((@as(u64, 1) << 63) - 1);
    try std.testing.expectEqual(ir.Inst.Op{ .iconst_64 = expected_mask }, block.instructions.items[1].op);
}

test "strengthReduceDivRem: rewrites non-power-of-two divisor via reciprocal multiply" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v_x = func.newVReg();
    const v_c = func.newVReg();
    const v_r = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 10 }, .dest = v_c, .type = .i32 });
    try block.append(.{ .op = .{ .div_u = .{ .lhs = v_x, .rhs = v_c } }, .dest = v_r, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_r } });

    const changed = try strengthReduceDivRem(&func, allocator);
    try std.testing.expect(changed);
    // div_u should be replaced with reciprocal multiply sequence.
    var has_div = false;
    var has_wrap = false;
    var has_magic = false;
    var has_shift = false;
    for (block.instructions.items) |inst| {
        if (inst.op == .div_u) has_div = true;
        if (inst.op == .wrap_i64) has_wrap = true;
        if (inst.op == .iconst_64 and inst.op.iconst_64 == 3_435_973_837) has_magic = true;
        if (inst.op == .iconst_64 and inst.op.iconst_64 == 35) has_shift = true;
    }
    try std.testing.expect(!has_div);
    try std.testing.expect(has_wrap);
    try std.testing.expect(has_magic);
    try std.testing.expect(has_shift);
}

test "strengthReduceDivRem: leaves divisors needing correction unchanged" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v_x = func.newVReg();
    const v_c = func.newVReg();
    const v_q = func.newVReg();
    const v_r = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 7 }, .dest = v_c, .type = .i32 });
    try block.append(.{ .op = .{ .div_u = .{ .lhs = v_x, .rhs = v_c } }, .dest = v_q, .type = .i32 });
    try block.append(.{ .op = .{ .rem_u = .{ .lhs = v_x, .rhs = v_c } }, .dest = v_r, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_r } });

    try std.testing.expect(!try strengthReduceDivRem(&func, allocator));
    try std.testing.expect(block.instructions.items[1].op == .div_u);
    try std.testing.expect(block.instructions.items[2].op == .rem_u);
}

test "strengthReduceDivRem: does not rewrite div_s / rem_s (signed left alone)" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v_x = func.newVReg();
    const v_c = func.newVReg();
    const v_r = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 8 }, .dest = v_c });
    try block.append(.{ .op = .{ .div_s = .{ .lhs = v_x, .rhs = v_c } }, .dest = v_r });
    try block.append(.{ .op = .{ .ret = v_r } });

    const changed = try strengthReduceDivRem(&func, allocator);
    try std.testing.expect(!changed);
    try std.testing.expect(block.instructions.items[1].op == .div_s);
}

test "strengthReduceDivRem: does not rewrite div_u by 1" {
    // c == 1 is rejected by powerOfTwoShift (shift amount 0 disallowed).
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v_x = func.newVReg();
    const v_c = func.newVReg();
    const v_r = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_c });
    try block.append(.{ .op = .{ .div_u = .{ .lhs = v_x, .rhs = v_c } }, .dest = v_r });
    try block.append(.{ .op = .{ .ret = v_r } });

    const changed = try strengthReduceDivRem(&func, allocator);
    try std.testing.expect(!changed);
    try std.testing.expect(block.instructions.items[1].op == .div_u);
}

test "elideRedundantBoundsChecks: cross-block via dominator" {
    // b0: load base+0 size=8 (establishes end=8).
    // b0 -> b1: load base+0 size=4 (end=4 <= 8, should be elided).
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();

    const v_base = func.newVReg();
    const v_a = func.newVReg();
    const v_b = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_base });
    try func.getBlock(b0).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 8 } }, .dest = v_a, .type = .i64 });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });
    try func.getBlock(b1).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_b, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .ret = v_b } });

    const changed = try elideRedundantBoundsChecks(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expect(func.getBlock(b1).instructions.items[0].op.load.bounds_known);
}

test "elideRedundantBoundsChecks: sibling does not dominate" {
    // b0 -> {b1, b2} -> b3. b1 establishes a bounds check. b2 does NOT,
    // because b1 does not dominate b2. b3 is dominated only by b0, so it
    // also gets NO free bounds_known from either sibling.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();

    const v_base = func.newVReg();
    const cond = func.newVReg();
    const v_1 = func.newVReg();
    const v_2 = func.newVReg();
    const v_3 = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_base });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b1).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_1, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b2).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_2, .type = .i32 });
    try func.getBlock(b2).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b3).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_3, .type = .i32 });
    try func.getBlock(b3).append(.{ .op = .{ .ret = v_3 } });

    _ = try elideRedundantBoundsChecks(&func, allocator);
    // Neither b1's nor b2's load is dominated by the other, so neither
    // can elide; b3 is not dominated by either of them either.
    try std.testing.expect(!func.getBlock(b1).instructions.items[0].op.load.bounds_known);
    try std.testing.expect(!func.getBlock(b2).instructions.items[0].op.load.bounds_known);
    try std.testing.expect(!func.getBlock(b3).instructions.items[0].op.load.bounds_known);
}

test "elideRedundantBoundsChecks: loop body inherits from preheader" {
    // preheader(b0) dominates header(b1) dominates body(b2). preheader does
    // a wide load establishing max_end=8; body does a narrower load, must
    // be elided.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();

    const v_base = func.newVReg();
    const cond = func.newVReg();
    const v_a = func.newVReg();
    const v_b = func.newVReg();
    // b0 (preheader): establishes bounds for base [0,8).
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_base });
    try func.getBlock(b0).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 8 } }, .dest = v_a, .type = .i64 });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });
    // b1 (header): branches to body or exit.
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = b2, .else_block = b3 } } });
    // b2 (body): load base+4 size=4.
    try func.getBlock(b2).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 4, .size = 4 } }, .dest = v_b, .type = .i32 });
    try func.getBlock(b2).append(.{ .op = .{ .br = b1 } });
    try func.getBlock(b3).append(.{ .op = .{ .ret = v_a } });

    const changed = try elideRedundantBoundsChecks(&func, allocator);
    try std.testing.expect(changed);
    // Body load must inherit bounds_known from preheader via dom.
    try std.testing.expect(func.getBlock(b2).instructions.items[0].op.load.bounds_known);
}

test "elideRedundantBoundsChecks: call in dominator keeps earlier check valid" {
    // b0 loads base+0 size=8; b0 then calls and branches to b1. Memory never
    // shrinks, so b0's check still covers b1's load.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();

    const v_base = func.newVReg();
    const v_a = func.newVReg();
    const v_b = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_base });
    try func.getBlock(b0).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 8 } }, .dest = v_a, .type = .i64 });
    try func.getBlock(b0).append(.{ .op = .{ .call = .{ .func_idx = 0 } } });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });
    try func.getBlock(b1).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_b, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .ret = v_b } });

    _ = try elideRedundantBoundsChecks(&func, allocator);
    try std.testing.expect(func.getBlock(b1).instructions.items[0].op.load.bounds_known);
}

test "elideRedundantBoundsChecks: widening three consecutive loads" {
    // Three loads from the same base with increasing offsets: base+0 (4B),
    // base+4 (4B), base+8 (4B). Only the first should emit a bounds check,
    // widened to checked_end=12 to cover all three.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v_base = func.newVReg();
    const v_a = func.newVReg();
    const v_b = func.newVReg();
    const v_c = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0x1000 }, .dest = v_base });
    try block.append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_a, .type = .i32 });
    try block.append(.{ .op = .{ .load = .{ .base = v_base, .offset = 4, .size = 4 } }, .dest = v_b, .type = .i32 });
    try block.append(.{ .op = .{ .load = .{ .base = v_base, .offset = 8, .size = 4 } }, .dest = v_c, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_c } });

    const changed = try elideRedundantBoundsChecks(&func, allocator);
    try std.testing.expect(changed);
    // First load: not bounds_known, but checked_end widened to 12.
    try std.testing.expect(!block.instructions.items[1].op.load.bounds_known);
    try std.testing.expectEqual(@as(u64, 12), block.instructions.items[1].op.load.checked_end);
    // Second and third loads: bounds_known = true (covered by widened first).
    try std.testing.expect(block.instructions.items[2].op.load.bounds_known);
    try std.testing.expect(block.instructions.items[3].op.load.bounds_known);
}

test "elideRedundantBoundsChecks: no widening across call fence" {
    // load, call (fence), load — the second load must NOT be covered by
    // the first load's widening because a trap must not pre-empt the call.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v_base = func.newVReg();
    const v_a = func.newVReg();
    const v_b = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_base });
    try block.append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_a, .type = .i32 });
    try block.append(.{ .op = .{ .call = .{ .func_idx = 0 } } });
    try block.append(.{ .op = .{ .load = .{ .base = v_base, .offset = 4, .size = 4 } }, .dest = v_b, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_b } });

    _ = try elideRedundantBoundsChecks(&func, allocator);
    // First load: no widening (no subsequent same-base access in segment).
    try std.testing.expectEqual(@as(u64, 0), block.instructions.items[1].op.load.checked_end);
    // Post-call load: fresh segment, not elided.
    try std.testing.expect(!block.instructions.items[3].op.load.bounds_known);
    try std.testing.expectEqual(@as(u64, 0), block.instructions.items[3].op.load.checked_end);
}

test "elideRedundantBoundsChecks: mixed load and store same base" {
    // load base+0 (4B), store base+8 (4B) → first load widened to
    // checked_end=12, store elided.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const block_id = try func.newBlock();
    var block = &func.blocks.items[block_id];

    const v_base = func.newVReg();
    const v_loaded = func.newVReg();
    const v_val = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0x2000 }, .dest = v_base });
    try block.append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_loaded, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 42 }, .dest = v_val });
    try block.append(.{ .op = .{ .store = .{ .base = v_base, .offset = 8, .size = 4, .val = v_val } } });
    try block.append(.{ .op = .{ .ret = v_loaded } });

    const changed = try elideRedundantBoundsChecks(&func, allocator);
    try std.testing.expect(changed);
    // Load widened to checked_end=12.
    try std.testing.expect(!block.instructions.items[1].op.load.bounds_known);
    try std.testing.expectEqual(@as(u64, 12), block.instructions.items[1].op.load.checked_end);
    // Store elided.
    try std.testing.expect(block.instructions.items[3].op.store.bounds_known);
}

test "algebraicSimplify: sub x, x -> iconst 0" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const v_x = func.newVReg();
    const v_r = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 42 }, .dest = v_x });
    try func.getBlock(b0).append(.{ .op = .{ .sub = .{ .lhs = v_x, .rhs = v_x } }, .dest = v_r });
    try func.getBlock(b0).append(.{ .op = .{ .ret = v_r } });

    const changed = try algebraicSimplify(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expectEqual(ir.Inst.Op{ .iconst_32 = 0 }, func.getBlock(b0).instructions.items[1].op);
    try std.testing.expectEqual(@as(?ir.VReg, v_r), func.getBlock(b0).instructions.items[1].dest);
}

test "algebraicSimplify: sub x, x i64 -> iconst_64 0" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const v_x = func.newVReg();
    const v_r = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_64 = 42 }, .dest = v_x, .type = .i64 });
    try func.getBlock(b0).append(.{ .op = .{ .sub = .{ .lhs = v_x, .rhs = v_x } }, .dest = v_r, .type = .i64 });
    try func.getBlock(b0).append(.{ .op = .{ .ret = v_r } });

    const changed = try algebraicSimplify(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expectEqual(ir.Inst.Op{ .iconst_64 = 0 }, func.getBlock(b0).instructions.items[1].op);
}

test "algebraicSimplify: xor x, x -> iconst 0" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const v_x = func.newVReg();
    const v_r = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 7 }, .dest = v_x });
    try func.getBlock(b0).append(.{ .op = .{ .xor = .{ .lhs = v_x, .rhs = v_x } }, .dest = v_r });
    try func.getBlock(b0).append(.{ .op = .{ .ret = v_r } });

    const changed = try algebraicSimplify(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expectEqual(ir.Inst.Op{ .iconst_32 = 0 }, func.getBlock(b0).instructions.items[1].op);
}

test "algebraicSimplify: and x, x -> x (users rewritten)" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const v_x = func.newVReg();
    const v_r = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 5 }, .dest = v_x });
    try func.getBlock(b0).append(.{ .op = .{ .@"and" = .{ .lhs = v_x, .rhs = v_x } }, .dest = v_r });
    try func.getBlock(b0).append(.{ .op = .{ .ret = v_r } });

    const changed = try algebraicSimplify(&func, allocator);
    try std.testing.expect(changed);
    // ret must now reference v_x directly.
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_x }, func.getBlock(b0).instructions.items[2].op);
}

test "algebraicSimplify: or x, x -> x" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const v_x = func.newVReg();
    const v_r = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 5 }, .dest = v_x });
    try func.getBlock(b0).append(.{ .op = .{ .@"or" = .{ .lhs = v_x, .rhs = v_x } }, .dest = v_r });
    try func.getBlock(b0).append(.{ .op = .{ .ret = v_r } });

    const changed = try algebraicSimplify(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_x }, func.getBlock(b0).instructions.items[2].op);
}

test "algebraicSimplify: eq x, x -> iconst 1" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const v_x = func.newVReg();
    const v_r = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 99 }, .dest = v_x });
    try func.getBlock(b0).append(.{ .op = .{ .eq = .{ .lhs = v_x, .rhs = v_x } }, .dest = v_r });
    try func.getBlock(b0).append(.{ .op = .{ .ret = v_r } });

    const changed = try algebraicSimplify(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expectEqual(ir.Inst.Op{ .iconst_32 = 1 }, func.getBlock(b0).instructions.items[1].op);
}

test "algebraicSimplify: ne x, x -> iconst 0" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const v_x = func.newVReg();
    const v_r = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_x });
    try func.getBlock(b0).append(.{ .op = .{ .ne = .{ .lhs = v_x, .rhs = v_x } }, .dest = v_r });
    try func.getBlock(b0).append(.{ .op = .{ .ret = v_r } });

    const changed = try algebraicSimplify(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expectEqual(ir.Inst.Op{ .iconst_32 = 0 }, func.getBlock(b0).instructions.items[1].op);
}

test "algebraicSimplify: le_u x, x -> 1; lt_u x, x -> 0" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 2, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const v_x = func.newVReg();
    const v_le = func.newVReg();
    const v_lt = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 3 }, .dest = v_x });
    try func.getBlock(b0).append(.{ .op = .{ .le_u = .{ .lhs = v_x, .rhs = v_x } }, .dest = v_le });
    try func.getBlock(b0).append(.{ .op = .{ .lt_u = .{ .lhs = v_x, .rhs = v_x } }, .dest = v_lt });
    try func.getBlock(b0).append(.{ .op = .{ .ret = v_le } });

    _ = try algebraicSimplify(&func, allocator);
    try std.testing.expectEqual(ir.Inst.Op{ .iconst_32 = 1 }, func.getBlock(b0).instructions.items[1].op);
    try std.testing.expectEqual(ir.Inst.Op{ .iconst_32 = 0 }, func.getBlock(b0).instructions.items[2].op);
}

test "algebraicSimplify: sub with distinct operands is unchanged" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const v_a = func.newVReg();
    const v_b = func.newVReg();
    const v_r = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_a });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 2 }, .dest = v_b });
    try func.getBlock(b0).append(.{ .op = .{ .sub = .{ .lhs = v_a, .rhs = v_b } }, .dest = v_r });
    try func.getBlock(b0).append(.{ .op = .{ .ret = v_r } });

    const changed = try algebraicSimplify(&func, allocator);
    try std.testing.expect(!changed);
    try std.testing.expect(func.getBlock(b0).instructions.items[2].op == .sub);
}

test "algebraicSimplify: is idempotent (no spin after first fire)" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const v_x = func.newVReg();
    const v_r = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 42 }, .dest = v_x });
    try func.getBlock(b0).append(.{ .op = .{ .xor = .{ .lhs = v_x, .rhs = v_x } }, .dest = v_r });
    try func.getBlock(b0).append(.{ .op = .{ .ret = v_r } });

    const first = try algebraicSimplify(&func, allocator);
    try std.testing.expect(first);
    const second = try algebraicSimplify(&func, allocator);
    try std.testing.expect(!second);
}

test "strengthReduceMulShiftAdd: mul(x, 3) -> (x << 1) + x" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_x = func.newVReg();
    const v_c = func.newVReg();
    const v_r = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 3 }, .dest = v_c });
    try block.append(.{ .op = .{ .mul = .{ .lhs = v_x, .rhs = v_c } }, .dest = v_r });
    try block.append(.{ .op = .{ .ret = v_r } });

    const changed = try strengthReduceMulShiftAdd(&func, allocator);
    try std.testing.expect(changed);

    // Expected block: iconst=3, iconst=1, shl(v_x, shift), add(shl_res, v_x), ret.
    try std.testing.expectEqual(@as(usize, 5), block.instructions.items.len);
    try std.testing.expectEqual(ir.Inst.Op{ .iconst_32 = 1 }, block.instructions.items[1].op);
    switch (block.instructions.items[2].op) {
        .shl => |bin| {
            try std.testing.expectEqual(v_x, bin.lhs);
            try std.testing.expectEqual(block.instructions.items[1].dest.?, bin.rhs);
        },
        else => try std.testing.expect(false),
    }
    switch (block.instructions.items[3].op) {
        .add => |bin| {
            try std.testing.expectEqual(block.instructions.items[2].dest.?, bin.lhs);
            try std.testing.expectEqual(v_x, bin.rhs);
        },
        else => try std.testing.expect(false),
    }
    try std.testing.expectEqual(v_r, block.instructions.items[3].dest.?);
}

test "strengthReduceMulShiftAdd: mul(x, 7) -> (x << 3) - x" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_x = func.newVReg();
    const v_c = func.newVReg();
    const v_r = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 7 }, .dest = v_c });
    try block.append(.{ .op = .{ .mul = .{ .lhs = v_x, .rhs = v_c } }, .dest = v_r });
    try block.append(.{ .op = .{ .ret = v_r } });

    const changed = try strengthReduceMulShiftAdd(&func, allocator);
    try std.testing.expect(changed);

    try std.testing.expectEqual(ir.Inst.Op{ .iconst_32 = 3 }, block.instructions.items[1].op);
    try std.testing.expect(block.instructions.items[2].op == .shl);
    switch (block.instructions.items[3].op) {
        .sub => |bin| {
            try std.testing.expectEqual(block.instructions.items[2].dest.?, bin.lhs);
            try std.testing.expectEqual(v_x, bin.rhs);
        },
        else => try std.testing.expect(false),
    }
}

test "strengthReduceMulShiftAdd: mul(x, 5) commutative" {
    // Constant on the LHS; x on the RHS.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_x = func.newVReg();
    const v_c = func.newVReg();
    const v_r = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 5 }, .dest = v_c });
    try block.append(.{ .op = .{ .mul = .{ .lhs = v_c, .rhs = v_x } }, .dest = v_r });
    try block.append(.{ .op = .{ .ret = v_r } });

    const changed = try strengthReduceMulShiftAdd(&func, allocator);
    try std.testing.expect(changed);

    // shift amount = 2, op = add, the non-constant multiplicand is v_x.
    try std.testing.expectEqual(ir.Inst.Op{ .iconst_32 = 2 }, block.instructions.items[1].op);
    switch (block.instructions.items[2].op) {
        .shl => |bin| try std.testing.expectEqual(v_x, bin.lhs),
        else => try std.testing.expect(false),
    }
    switch (block.instructions.items[3].op) {
        .add => |bin| try std.testing.expectEqual(v_x, bin.rhs),
        else => try std.testing.expect(false),
    }
}

test "strengthReduceMulShiftAdd: i64 mul by 9 -> (x << 3) + x" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_x = func.newVReg();
    const v_c = func.newVReg();
    const v_r = func.newVReg();
    try block.append(.{ .op = .{ .iconst_64 = 9 }, .dest = v_c, .type = .i64 });
    try block.append(.{ .op = .{ .mul = .{ .lhs = v_x, .rhs = v_c } }, .dest = v_r, .type = .i64 });
    try block.append(.{ .op = .{ .ret = v_r } });

    const changed = try strengthReduceMulShiftAdd(&func, allocator);
    try std.testing.expect(changed);

    try std.testing.expectEqual(ir.Inst.Op{ .iconst_64 = 3 }, block.instructions.items[1].op);
    try std.testing.expectEqual(ir.IrType.i64, block.instructions.items[1].type);
    try std.testing.expect(block.instructions.items[2].op == .shl);
    try std.testing.expectEqual(ir.IrType.i64, block.instructions.items[2].type);
    try std.testing.expect(block.instructions.items[3].op == .add);
}

test "strengthReduceMulShiftAdd: does not touch power-of-two multiplier" {
    // mul by 8 is pow2 — `strengthReduceMul` handles it; this pass must skip.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_x = func.newVReg();
    const v_c = func.newVReg();
    const v_r = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 8 }, .dest = v_c });
    try block.append(.{ .op = .{ .mul = .{ .lhs = v_x, .rhs = v_c } }, .dest = v_r });
    try block.append(.{ .op = .{ .ret = v_r } });

    const changed = try strengthReduceMulShiftAdd(&func, allocator);
    try std.testing.expect(!changed);
    try std.testing.expect(block.instructions.items[1].op == .mul);
}

test "strengthReduceMulShiftAdd: does not touch mul by 10 (neither 2^k+/-1)" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_x = func.newVReg();
    const v_c = func.newVReg();
    const v_r = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 10 }, .dest = v_c });
    try block.append(.{ .op = .{ .mul = .{ .lhs = v_x, .rhs = v_c } }, .dest = v_r });
    try block.append(.{ .op = .{ .ret = v_r } });

    const changed = try strengthReduceMulShiftAdd(&func, allocator);
    try std.testing.expect(!changed);
    try std.testing.expect(block.instructions.items[1].op == .mul);
}

test "strengthReduceMulShiftAdd: pipeline composition with strengthReduceMul" {
    // Feed both multipliers into the default pipeline order and verify each
    // selects the appropriate pass.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 2, 2, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_x = func.newVReg();
    const v_c8 = func.newVReg();
    const v_c3 = func.newVReg();
    const v_r1 = func.newVReg();
    const v_r2 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 8 }, .dest = v_c8 });
    try block.append(.{ .op = .{ .iconst_32 = 3 }, .dest = v_c3 });
    try block.append(.{ .op = .{ .mul = .{ .lhs = v_x, .rhs = v_c8 } }, .dest = v_r1 });
    try block.append(.{ .op = .{ .mul = .{ .lhs = v_x, .rhs = v_c3 } }, .dest = v_r2 });
    try block.append(.{ .op = .{ .ret = v_r2 } });

    _ = try strengthReduceMul(&func, allocator);
    _ = try strengthReduceMulShiftAdd(&func, allocator);

    // Expect: no remaining `.mul` instructions.
    for (block.instructions.items) |inst| {
        try std.testing.expect(inst.op != .mul);
    }
}

// ── foldCompoundLea (#543) ──────────────────────────────────────────────────

/// Helper: find the single `.lea` instruction in a block, or null.
fn findLea(block: *const ir.BasicBlock) ?ir.Inst.Lea {
    for (block.instructions.items) |inst| {
        if (inst.op == .lea) return inst.op.lea;
    }
    return null;
}

test "foldCompoundLea: add(add(base, shl(idx,2)), 16) -> lea(base, idx, 4, 16)" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 2, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    // base/idx are non-constant (unwritten params) so the fold's
    // "operand must be a register" precondition holds.
    const base = func.newVReg();
    const idx = func.newVReg();
    const two = func.newVReg();
    const shifted = func.newVReg();
    const inner = func.newVReg();
    const c16 = func.newVReg();
    const result = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 2 }, .dest = two, .type = .i32 });
    try block.append(.{ .op = .{ .shl = .{ .lhs = idx, .rhs = two } }, .dest = shifted, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = base, .rhs = shifted } }, .dest = inner, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 16 }, .dest = c16, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = inner, .rhs = c16 } }, .dest = result, .type = .i32 });
    try block.append(.{ .op = .{ .ret = result } });

    const changed = try foldCompoundLea(&func, allocator);
    try std.testing.expect(changed);
    const lea = findLea(block) orelse return error.NoLea;
    try std.testing.expectEqual(base, lea.base);
    try std.testing.expectEqual(idx, lea.index);
    try std.testing.expectEqual(@as(u8, 4), lea.scale);
    try std.testing.expectEqual(@as(i32, 16), lea.disp);
    // The rewrite keeps dest/type of the outer add.
    try std.testing.expectEqual(result, block.instructions.items[4].dest.?);
}

test "foldCompoundLea: add(x, shl(idx,3)) -> lea(x, idx, 8, 0) (scale only)" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 2, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const x = func.newVReg();
    const idx = func.newVReg();
    const three = func.newVReg();
    const shifted = func.newVReg();
    const result = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 3 }, .dest = three, .type = .i32 });
    try block.append(.{ .op = .{ .shl = .{ .lhs = idx, .rhs = three } }, .dest = shifted, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = x, .rhs = shifted } }, .dest = result, .type = .i32 });
    try block.append(.{ .op = .{ .ret = result } });

    const changed = try foldCompoundLea(&func, allocator);
    try std.testing.expect(changed);
    const lea = findLea(block) orelse return error.NoLea;
    try std.testing.expectEqual(x, lea.base);
    try std.testing.expectEqual(idx, lea.index);
    try std.testing.expectEqual(@as(u8, 8), lea.scale);
    try std.testing.expectEqual(@as(i32, 0), lea.disp);
}

test "foldCompoundLea: add(add(base, other), 8) -> lea(base, other, 1, 8) (scale 1)" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 2, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const base = func.newVReg();
    const other = func.newVReg();
    const inner = func.newVReg();
    const c8 = func.newVReg();
    const result = func.newVReg();
    try block.append(.{ .op = .{ .add = .{ .lhs = base, .rhs = other } }, .dest = inner, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 8 }, .dest = c8, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = inner, .rhs = c8 } }, .dest = result, .type = .i32 });
    try block.append(.{ .op = .{ .ret = result } });

    const changed = try foldCompoundLea(&func, allocator);
    try std.testing.expect(changed);
    const lea = findLea(block) orelse return error.NoLea;
    try std.testing.expectEqual(base, lea.base);
    try std.testing.expectEqual(other, lea.index);
    try std.testing.expectEqual(@as(u8, 1), lea.scale);
    try std.testing.expectEqual(@as(i32, 8), lea.disp);
}

test "foldCompoundLea: illegal scale (shl by 4) is NOT folded" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 2, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const x = func.newVReg();
    const idx = func.newVReg();
    const four = func.newVReg();
    const shifted = func.newVReg();
    const result = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 4 }, .dest = four, .type = .i32 });
    try block.append(.{ .op = .{ .shl = .{ .lhs = idx, .rhs = four } }, .dest = shifted, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = x, .rhs = shifted } }, .dest = result, .type = .i32 });
    try block.append(.{ .op = .{ .ret = result } });

    const changed = try foldCompoundLea(&func, allocator);
    try std.testing.expect(!changed);
    try std.testing.expect(findLea(block) == null);
}

test "foldCompoundLea: oversized i64 displacement is NOT folded" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 2, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    // Inner add has no shl so Case A can't fold it either; the only
    // candidate fold is the outer disp, which must be rejected because
    // 2^32 does not fit a signed 32-bit displacement.
    const base = func.newVReg();
    const other = func.newVReg();
    const inner = func.newVReg();
    const cbig = func.newVReg();
    const result = func.newVReg();
    try block.append(.{ .op = .{ .add = .{ .lhs = base, .rhs = other } }, .dest = inner, .type = .i64 });
    try block.append(.{ .op = .{ .iconst_64 = 0x1_0000_0000 }, .dest = cbig, .type = .i64 });
    try block.append(.{ .op = .{ .add = .{ .lhs = inner, .rhs = cbig } }, .dest = result, .type = .i64 });
    try block.append(.{ .op = .{ .ret = result } });

    const changed = try foldCompoundLea(&func, allocator);
    try std.testing.expect(!changed);
    try std.testing.expect(findLea(block) == null);
}

test "foldCompoundLea: multi-use inner add blocks the displacement fold" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 2, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    // `inner` is consumed by both the outer add and a second add, so the
    // outer disp fold is unsafe (it would leave `inner` alive). No shl is
    // present, so no scale-only fold applies either → nothing folds.
    const base = func.newVReg();
    const other = func.newVReg();
    const inner = func.newVReg();
    const c16 = func.newVReg();
    const result = func.newVReg();
    const other_use = func.newVReg();
    try block.append(.{ .op = .{ .add = .{ .lhs = base, .rhs = other } }, .dest = inner, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 16 }, .dest = c16, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = inner, .rhs = c16 } }, .dest = result, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = inner, .rhs = base } }, .dest = other_use, .type = .i32 });
    try block.append(.{ .op = .{ .ret = result } });

    const changed = try foldCompoundLea(&func, allocator);
    try std.testing.expect(!changed);
    try std.testing.expect(findLea(block) == null);
}

test "foldCompoundLea: end-to-end via pipeline removes dead shl/add" {
    // Build base/idx from opaque loads so constantFold cannot collapse the
    // expression, then run the full x86-64 pass pipeline and confirm the
    // chain is folded to a single lea with the intermediates DCE'd.
    const allocator = std.testing.allocator;
    var module = ir.IrModule.init(allocator);
    defer module.deinit();
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const mem = func.newVReg();
    const base = func.newVReg();
    const idx = func.newVReg();
    const two = func.newVReg();
    const shifted = func.newVReg();
    const inner = func.newVReg();
    const c16 = func.newVReg();
    const result = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0x1000 }, .dest = mem, .type = .i32 });
    try block.append(.{ .op = .{ .load = .{ .base = mem, .offset = 0, .size = 4 } }, .dest = base, .type = .i32 });
    try block.append(.{ .op = .{ .load = .{ .base = mem, .offset = 4, .size = 4 } }, .dest = idx, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 2 }, .dest = two, .type = .i32 });
    try block.append(.{ .op = .{ .shl = .{ .lhs = idx, .rhs = two } }, .dest = shifted, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = base, .rhs = shifted } }, .dest = inner, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 16 }, .dest = c16, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = inner, .rhs = c16 } }, .dest = result, .type = .i32 });
    try block.append(.{ .op = .{ .ret = result } });

    _ = try module.addFunction(func);
    _ = try runPasses(&module, defaultPassesForTarget(.x86_64), allocator);

    var lea_count: usize = 0;
    var shl_count: usize = 0;
    var found: ?ir.Inst.Lea = null;
    for (module.functions.items[0].blocks.items) |*bl| {
        for (bl.instructions.items) |inst| {
            switch (inst.op) {
                .lea => {
                    lea_count += 1;
                    found = inst.op.lea;
                },
                .shl => shl_count += 1,
                else => {},
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 1), lea_count);
    try std.testing.expectEqual(@as(usize, 0), shl_count); // dead shl removed
    const lea = found orelse return error.NoLea;
    try std.testing.expectEqual(@as(u8, 4), lea.scale);
    try std.testing.expectEqual(@as(i32, 16), lea.disp);
}

test "foldCompoundLea: reassociates single-use constant add chain in place" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const base = func.newVReg();
    const c1 = func.newVReg();
    const c2 = func.newVReg();
    const c3 = func.newVReg();
    const a1 = func.newVReg();
    const a2 = func.newVReg();
    const result = func.newVReg();
    try block.append(.{ .op = .{ .local_get = 0 }, .dest = base, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 1 }, .dest = c1, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = base, .rhs = c1 } }, .dest = a1, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 2 }, .dest = c2, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = a1, .rhs = c2 } }, .dest = a2, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 3 }, .dest = c3, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = a2, .rhs = c3 } }, .dest = result, .type = .i32 });
    try block.append(.{ .op = .{ .ret = result } });

    try std.testing.expect(try foldCompoundLea(&func, allocator));
    _ = try deadCodeElimination(&func, allocator);

    var add_count: usize = 0;
    var final_const: ?i32 = null;
    for (block.instructions.items) |inst| {
        switch (inst.op) {
            .iconst_32 => |v| final_const = v,
            .add => add_count += 1,
            else => {},
        }
    }
    try std.testing.expectEqual(@as(usize, 1), add_count);
    try std.testing.expectEqual(@as(?i32, 6), final_const);
}

test "strengthReduceDivRem: div_u by 5 uses reciprocal multiply" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const bid = try func.newBlock();
    var block = &func.blocks.items[bid];

    const v0 = func.newVReg(); // dividend
    const v1 = func.newVReg(); // divisor constant = 5
    const v2 = func.newVReg(); // result
    try block.append(.{ .op = .{ .iconst_32 = 100 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 5 }, .dest = v1, .type = .i32 });
    try block.append(.{ .op = .{ .div_u = .{ .lhs = v0, .rhs = v1 } }, .dest = v2, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v2 } });

    const changed = try strengthReduceDivRem(&func, allocator);
    try std.testing.expect(changed);
    // div_u should be replaced with extend+mul+shift+wrap sequence.
    // The block should no longer contain a div_u.
    var has_div = false;
    var has_extend = false;
    var has_wrap = false;
    for (block.instructions.items) |inst| {
        if (inst.op == .div_u) has_div = true;
        if (inst.op == .extend_i32_u) has_extend = true;
        if (inst.op == .wrap_i64) has_wrap = true;
    }
    try std.testing.expect(!has_div);
    try std.testing.expect(has_extend);
    try std.testing.expect(has_wrap);
}

test "strengthReduceDivRem: rem_u by 3 uses reciprocal multiply + sub" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const bid = try func.newBlock();
    var block = &func.blocks.items[bid];

    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 100 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 3 }, .dest = v1, .type = .i32 });
    try block.append(.{ .op = .{ .rem_u = .{ .lhs = v0, .rhs = v1 } }, .dest = v2, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v2 } });

    const changed = try strengthReduceDivRem(&func, allocator);
    try std.testing.expect(changed);
    var has_rem = false;
    var has_sub = false;
    for (block.instructions.items) |inst| {
        if (inst.op == .rem_u) has_rem = true;
        if (inst.op == .sub) has_sub = true;
    }
    try std.testing.expect(!has_rem);
    try std.testing.expect(has_sub); // x - (x/d)*d
}

test "strengthReduceDivRem: div_u by 1 unchanged" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();
    const bid = try func.newBlock();
    var block = &func.blocks.items[bid];

    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 42 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 1 }, .dest = v1, .type = .i32 });
    try block.append(.{ .op = .{ .div_u = .{ .lhs = v0, .rhs = v1 } }, .dest = v2, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v2 } });

    const changed = try strengthReduceDivRem(&func, allocator);
    try std.testing.expect(!changed); // d=1 skipped
}

test "computeMagicU32: known divisors" {
    const test_cases = [_]u32{ 3, 5, 6, 9, 10, 11, 13, 17, 100, 255, 1000 };
    for (test_cases) |d| {
        const m = computeMagicU32(d) orelse {
            try std.testing.expect(false);
            continue;
        };
        const vals = [_]u32{ 0, 1, d - 1, d, d + 1, 2 * d, 0xFFFF, 0xFFFFFFFF };
        for (vals) |x| {
            const expected = x / d;
            const prod = @as(u64, x) * @as(u64, m.magic);
            const result: u32 = @intCast(prod >> (@as(u6, 32) + m.shift));
            try std.testing.expectEqual(expected, result);
            try std.testing.expectEqual(x % d, x - result * d);
        }
    }
}

test "computeMagicU32: enforces reciprocal bound and multiply width" {
    const div10 = computeMagicU32(10).?;
    try std.testing.expectEqual(@as(u64, 3_435_973_837), div10.magic);
    try std.testing.expectEqual(@as(u6, 3), div10.shift);
    try std.testing.expect(computeMagicU32(7) == null);

    const divisors = [_]u32{
        3,           5,           6,      7,      9,           10,
        11,          13,          14,     19,     31,          33,
        63,          65,          127,    129,    255,         257,
        1023,        1025,        65_535, 65_537, 0x7fff_ffff, 0x8000_0001,
        0xffff_fffb, 0xffff_ffff,
    };
    const adversarial = [_]u32{
        0,             1,             2,             9,             10,
        11,            1_300_000_009, 1_385_676_899, 2_147_483_647, 2_147_483_648,
        3_000_000_008, 0xffff_fffe,   0xffff_ffff,
    };

    for (divisors) |d| {
        const magic = computeMagicU32(d) orelse continue;
        const pow = @as(u64, 1) << @as(u6, @intCast(32 + magic.shift));
        const excess = @as(u64, magic.magic) * d - pow;
        try std.testing.expect(excess <= (@as(u64, 1) << magic.shift));

        for (adversarial) |x| {
            const q: u32 = @intCast(
                (@as(u64, x) * magic.magic) >> (@as(u6, 32) + magic.shift),
            );
            try std.testing.expectEqual(x / d, q);
            try std.testing.expectEqual(x % d, x - q * d);
        }

        const max_q = std.math.maxInt(u32) / d;
        const quotients = [_]u32{ 0, 1, 2, 3, max_q / 2, max_q -| 1, max_q };
        for (quotients) |q0| {
            const transition = @as(u64, q0) * d;
            var delta: i8 = -2;
            while (delta <= 2) : (delta += 1) {
                const candidate = @as(i64, @intCast(transition)) + delta;
                if (candidate < 0 or candidate > std.math.maxInt(u32)) continue;
                const x: u32 = @intCast(candidate);
                const q: u32 = @intCast(
                    (@as(u64, x) * magic.magic) >> (@as(u6, 32) + magic.shift),
                );
                try std.testing.expectEqual(x / d, q);
                try std.testing.expectEqual(x % d, x - q * d);
            }
        }
    }
}

test "computeMagicU32: deterministic broad quotient and remainder coverage" {
    var state: u64 = 0xd1b5_4a32_d192_ed03;
    var i: usize = 0;
    while (i < 100_000) : (i += 1) {
        state = state *% 6_364_136_223_846_793_005 +% 1_442_695_040_888_963_407;
        const d: u32 = @truncate(state >> 16);
        if (d < 3) continue;
        const magic = computeMagicU32(d) orelse continue;
        state = state *% 6_364_136_223_846_793_005 +% 1_442_695_040_888_963_407;
        const x: u32 = @truncate(state >> 32);
        const q: u32 = @intCast(
            (@as(u64, x) * magic.magic) >> (@as(u6, 32) + magic.shift),
        );
        try std.testing.expectEqual(x / d, q);
        try std.testing.expectEqual(x % d, x - q * d);
    }
}

test "buildVRegUseCounts matches countUsesOfVReg across op kinds" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const b0 = try func.newBlock();

    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();

    // getUsedVRegs path: binary op, eqz, select (cover br_if.cond too).
    try func.getBlock(b0).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = func.newVReg(), .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .eqz = v0 }, .dest = func.newVReg(), .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .select = .{ .cond = v2, .if_true = v0, .if_false = v1 } }, .dest = func.newVReg(), .type = .i32 });

    // Variadic switch paths mirrored by buildVRegUseCounts/countUsesInInst.
    const cl_args = try allocator.alloc(ir.VReg, 2);
    cl_args[0] = v0;
    cl_args[1] = v0;
    try func.getBlock(b0).append(.{ .op = .{ .call = .{ .func_idx = 0, .args = cl_args } }, .dest = func.newVReg(), .type = .i32 });

    const ci_args = try allocator.alloc(ir.VReg, 1);
    ci_args[0] = v1;
    try func.getBlock(b0).append(.{ .op = .{ .call_indirect = .{ .type_idx = 0, .elem_idx = v2, .args = ci_args } }, .dest = func.newVReg(), .type = .i32 });

    const cr_args = try allocator.alloc(ir.VReg, 1);
    cr_args[0] = v0;
    try func.getBlock(b0).append(.{ .op = .{ .call_ref = .{ .type_idx = 0, .func_ref = v1, .args = cr_args } }, .dest = func.newVReg(), .type = .i32 });

    const phi_edges = try allocator.alloc(ir.Inst.PhiEdge, 2);
    phi_edges[0] = .{ .block = b0, .val = v0 };
    phi_edges[1] = .{ .block = b0, .val = v2 };
    try func.getBlock(b0).append(.{ .op = .{ .phi = phi_edges }, .dest = func.newVReg(), .type = .i32 });

    const pc_pairs = try allocator.alloc(ir.Inst.ParallelCopy, 1);
    pc_pairs[0] = .{ .dst = func.newVReg(), .src = v1, .ty = .i32 };
    try func.getBlock(b0).append(.{ .op = .{ .parallel_copy = pc_pairs } });

    const rm_vals = try allocator.alloc(ir.VReg, 2);
    rm_vals[0] = v0;
    rm_vals[1] = v1;
    try func.getBlock(b0).append(.{ .op = .{ .ret_multi = rm_vals } });

    var counts = try buildVRegUseCounts(&func, allocator);
    defer counts.deinit();

    // The precomputed tally must equal a per-vreg countUsesOfVReg scan for
    // every vreg (defs included, which should report zero uses unless used).
    var v: ir.VReg = 0;
    while (v < func.next_vreg) : (v += 1) {
        try std.testing.expectEqual(countUsesOfVReg(&func, v), counts.get(v) orelse 0);
    }
}

test "foldBranchOnEqz: swaps targets and drops eqz use" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const v_x = func.newVReg();
    const v_c = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .eqz = v_x }, .dest = v_c });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = v_c, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b1).append(.{ .op = .{ .ret = null } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = null } });

    const changed = try foldBranchOnEqz(&func, allocator);
    try std.testing.expect(changed);

    const term = func.getBlock(b0).instructions.items[1];
    switch (term.op) {
        .br_if => |bi| {
            try std.testing.expectEqual(v_x, bi.cond);
            try std.testing.expectEqual(b2, bi.then_block);
            try std.testing.expectEqual(b1, bi.else_block);
        },
        else => try std.testing.expect(false),
    }
}

test "foldBranchOnEqz: skips when eqz has multiple uses" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const v_x = func.newVReg();
    const v_c = func.newVReg();
    const v_r = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .eqz = v_x }, .dest = v_c });
    // second use of v_c
    try func.getBlock(b0).append(.{ .op = .{ .add = .{ .lhs = v_c, .rhs = v_c } }, .dest = v_r });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = v_c, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b1).append(.{ .op = .{ .ret = null } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = null } });

    const changed = try foldBranchOnEqz(&func, allocator);
    try std.testing.expect(!changed);

    const term = func.getBlock(b0).instructions.items[2];
    switch (term.op) {
        .br_if => |bi| {
            try std.testing.expectEqual(v_c, bi.cond);
            try std.testing.expectEqual(b1, bi.then_block);
            try std.testing.expectEqual(b2, bi.else_block);
        },
        else => try std.testing.expect(false),
    }
}

test "foldBranchOnEqz: no-op when br_if cond is not eqz" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 2, 2, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const v_a = func.newVReg();
    const v_b = func.newVReg();
    const v_c = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 3 }, .dest = v_a });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 4 }, .dest = v_b });
    try func.getBlock(b0).append(.{ .op = .{ .eq = .{ .lhs = v_a, .rhs = v_b } }, .dest = v_c });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = v_c, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b1).append(.{ .op = .{ .ret = null } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = null } });

    const changed = try foldBranchOnEqz(&func, allocator);
    try std.testing.expect(!changed);
}

test "foldBranchOnEqz: cross-block eqz producer" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const entry = try func.newBlock();
    const mid = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const v_x = func.newVReg();
    const v_c = func.newVReg();
    try func.getBlock(entry).append(.{ .op = .{ .eqz = v_x }, .dest = v_c });
    try func.getBlock(entry).append(.{ .op = .{ .br = mid } });
    try func.getBlock(mid).append(.{ .op = .{ .br_if = .{ .cond = v_c, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b1).append(.{ .op = .{ .ret = null } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = null } });

    const changed = try foldBranchOnEqz(&func, allocator);
    try std.testing.expect(changed);
    const term = func.getBlock(mid).instructions.items[0];
    switch (term.op) {
        .br_if => |bi| {
            try std.testing.expectEqual(v_x, bi.cond);
            try std.testing.expectEqual(b2, bi.then_block);
            try std.testing.expectEqual(b1, bi.else_block);
        },
        else => try std.testing.expect(false),
    }
}

test "foldBranchOnEqz: pipeline drops dead eqz after DCE" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const v_x = func.newVReg();
    const v_c = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .eqz = v_x }, .dest = v_c });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = v_c, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b1).append(.{ .op = .{ .ret = null } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = null } });

    _ = try foldBranchOnEqz(&func, allocator);
    _ = try deadCodeElimination(&func, allocator);

    // eqz should be gone; only the br_if remains.
    try std.testing.expectEqual(@as(usize, 1), func.getBlock(b0).instructions.items.len);
    try std.testing.expect(func.getBlock(b0).instructions.items[0].op == .br_if);
}

fn pipelineContains(pass_list: []const PassFn, needle: PassFn) bool {
    for (pass_list) |pass| {
        if (pass == needle) return true;
    }
    return false;
}

test "default pipeline enables foldBranchOnEqz for x86_64 and aarch64" {
    try std.testing.expect(pipelineContains(defaultPassesForTarget(.x86_64), &foldBranchOnEqz));
    try std.testing.expect(pipelineContains(defaultPassesForTarget(.aarch64), &foldBranchOnEqz));
}

test "default pipelines enable bounded unroll but keep IV simplify off" {
    for ([_]TargetArch{ .x86_64, .aarch64 }) |target| {
        const pipeline = defaultPassesForTarget(target);
        try std.testing.expect(pipelineContains(pipeline, &unrollSmallFixedLoops));
        try std.testing.expect(!pipelineContains(pipeline, &inductionVariableSimplification));
    }
}

test "every default pipeline keeps DCE enabled (#116/#834)" {
    // `deadCodeElimination` was historically disabled from the default
    // pipeline because use counting ignored call-arg / ret_multi
    // operands. Now that it counts every unbounded VReg use (and
    // `hasSideEffect` guards trapping ops), DCE must stay wired into
    // every target/option variant via `deadCodeAndLocalSetCleanup`.
    // This guard fails fast if a future pipeline edit silently drops it.
    const targets = [_]TargetArch{ .x86_64, .aarch64 };
    const option_variants = [_]CompileOptions{
        .{ .enable_iv_simplify = true, .enable_loop_unroll = true },
        .{ .enable_iv_simplify = true, .enable_loop_unroll = false },
        .{ .enable_iv_simplify = false, .enable_loop_unroll = true },
        .{ .enable_iv_simplify = false, .enable_loop_unroll = false },
    };
    for (targets) |target| {
        for (option_variants) |options| {
            const pipeline = defaultPassesForTargetWithOptions(target, options);
            try std.testing.expect(pipelineContains(pipeline, &deadCodeAndLocalSetCleanup));
        }
    }
}

test "defaultPassesForTargetWithOptions: option toggles only remove intended passes and preserve load-forwarding/DSE" {
    const fwd_loads: PassFn = &@import("forward_redundant_loads.zig").forwardRedundantLoads;
    const fwd_loads_dom: PassFn = &@import("forward_redundant_loads_dominator.zig").forwardRedundantLoadsDominator;
    const targets = [_]TargetArch{ .x86_64, .aarch64 };
    const option_variants = [_]CompileOptions{
        .{ .enable_iv_simplify = true, .enable_loop_unroll = true },
        .{ .enable_iv_simplify = true, .enable_loop_unroll = false },
        .{ .enable_iv_simplify = false, .enable_loop_unroll = true },
        .{ .enable_iv_simplify = false, .enable_loop_unroll = false },
    };
    for (targets) |target| {
        const base = defaultPassesForTarget(target);
        for (option_variants) |options| {
            const pipeline = defaultPassesForTargetWithOptions(target, options);
            try std.testing.expect(pipelineContains(pipeline, fwd_loads));
            try std.testing.expect(pipelineContains(pipeline, fwd_loads_dom));
            try std.testing.expect(pipelineContains(pipeline, &deadStoreElimination));

            // No duplicate pass registrations in any pipeline variant.
            for (pipeline, 0..) |pass_a, i| {
                for (pipeline[i + 1 ..]) |pass_b| {
                    try std.testing.expect(pass_a != pass_b);
                }
            }

            // Pipeline must match `defaultPassesForTarget(target)` minus
            // disabled loop passes in exact order.
            var expected_idx: usize = 0;
            for (base) |base_pass| {
                if (!options.enable_iv_simplify and base_pass == &inductionVariableSimplification) continue;
                if (!options.enable_loop_unroll and base_pass == &unrollSmallFixedLoops) continue;
                try std.testing.expect(expected_idx < pipeline.len);
                try std.testing.expectEqual(base_pass, pipeline[expected_idx]);
                expected_idx += 1;
            }
            try std.testing.expectEqual(expected_idx, pipeline.len);
        }
    }
}

test "loop passes reuse CfgAnalysisCache without dirtying on no-op" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const v_c = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_c, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v_c, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = null } });

    var cfg_cache = analysis.CfgAnalysisCache.init(allocator);
    defer cfg_cache.deinit();
    var scope = analysis.pushCfgAnalysisCache(&cfg_cache);
    defer scope.deinit();

    const dom_before = try cfg_cache.getDominators(&func);
    const preds_before = try cfg_cache.getPredecessors(&func);
    try std.testing.expect(!cfg_cache.dirty);

    try std.testing.expect(!(try inductionVariableSimplification(&func, allocator)));
    try std.testing.expect(!(try unrollSmallFixedLoops(&func, allocator)));
    try std.testing.expect(!(try scrubUnreachableBlocks(&func, allocator)));
    try std.testing.expect(!cfg_cache.dirty);
    try std.testing.expectEqual(dom_before, try cfg_cache.getDominators(&func));
    try std.testing.expectEqual(preds_before, try cfg_cache.getPredecessors(&func));
}

test "threadChainedConditionalBranches: true edge jumps to inner true target" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const entry = try func.newBlock();
    const mid = try func.newBlock();
    const source_else = try func.newBlock();
    const inner_true = try func.newBlock();
    const inner_false = try func.newBlock();

    const v_c = func.newVReg();
    try func.getBlock(entry).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_c, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .br_if = .{ .cond = v_c, .then_block = mid, .else_block = source_else } } });
    try func.getBlock(mid).append(.{ .op = .{ .br_if = .{ .cond = v_c, .then_block = inner_true, .else_block = inner_false } } });
    try func.getBlock(source_else).append(.{ .op = .{ .ret = null } });
    try func.getBlock(inner_true).append(.{ .op = .{ .ret = null } });
    try func.getBlock(inner_false).append(.{ .op = .{ .ret = null } });

    const changed = try threadChainedConditionalBranches(&func, allocator);
    try std.testing.expect(changed);

    const term = func.getBlock(entry).instructions.items[1];
    switch (term.op) {
        .br_if => |bi| {
            try std.testing.expectEqual(v_c, bi.cond);
            try std.testing.expectEqual(inner_true, bi.then_block);
            try std.testing.expectEqual(source_else, bi.else_block);
        },
        else => try std.testing.expect(false),
    }
}

test "threadChainedConditionalBranches: false edge jumps to inner false target" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const entry = try func.newBlock();
    const source_then = try func.newBlock();
    const mid = try func.newBlock();
    const inner_true = try func.newBlock();
    const inner_false = try func.newBlock();

    const v_c = func.newVReg();
    try func.getBlock(entry).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_c, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .br_if = .{ .cond = v_c, .then_block = source_then, .else_block = mid } } });
    try func.getBlock(source_then).append(.{ .op = .{ .ret = null } });
    try func.getBlock(mid).append(.{ .op = .{ .br_if = .{ .cond = v_c, .then_block = inner_true, .else_block = inner_false } } });
    try func.getBlock(inner_true).append(.{ .op = .{ .ret = null } });
    try func.getBlock(inner_false).append(.{ .op = .{ .ret = null } });

    const changed = try threadChainedConditionalBranches(&func, allocator);
    try std.testing.expect(changed);

    const term = func.getBlock(entry).instructions.items[1];
    switch (term.op) {
        .br_if => |bi| {
            try std.testing.expectEqual(v_c, bi.cond);
            try std.testing.expectEqual(source_then, bi.then_block);
            try std.testing.expectEqual(inner_false, bi.else_block);
        },
        else => try std.testing.expect(false),
    }
}

test "threadChainedConditionalBranches: skips mismatched inner condition" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const entry = try func.newBlock();
    const mid = try func.newBlock();
    const source_else = try func.newBlock();
    const inner_true = try func.newBlock();
    const inner_false = try func.newBlock();

    const v_c = func.newVReg();
    const v_other = func.newVReg();
    try func.getBlock(entry).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_c, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_other, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .br_if = .{ .cond = v_c, .then_block = mid, .else_block = source_else } } });
    try func.getBlock(mid).append(.{ .op = .{ .br_if = .{ .cond = v_other, .then_block = inner_true, .else_block = inner_false } } });
    try func.getBlock(source_else).append(.{ .op = .{ .ret = null } });
    try func.getBlock(inner_true).append(.{ .op = .{ .ret = null } });
    try func.getBlock(inner_false).append(.{ .op = .{ .ret = null } });

    const changed = try threadChainedConditionalBranches(&func, allocator);
    try std.testing.expect(!changed);

    const term = func.getBlock(entry).instructions.items[2];
    switch (term.op) {
        .br_if => |bi| {
            try std.testing.expectEqual(mid, bi.then_block);
            try std.testing.expectEqual(source_else, bi.else_block);
        },
        else => try std.testing.expect(false),
    }
}

test "threadChainedConditionalBranches: skips non-empty intermediate block" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const entry = try func.newBlock();
    const mid = try func.newBlock();
    const source_else = try func.newBlock();
    const inner_true = try func.newBlock();
    const inner_false = try func.newBlock();

    const v_c = func.newVReg();
    const v_dead = func.newVReg();
    try func.getBlock(entry).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_c, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .br_if = .{ .cond = v_c, .then_block = mid, .else_block = source_else } } });
    try func.getBlock(mid).append(.{ .op = .{ .iconst_32 = 7 }, .dest = v_dead, .type = .i32 });
    try func.getBlock(mid).append(.{ .op = .{ .br_if = .{ .cond = v_c, .then_block = inner_true, .else_block = inner_false } } });
    try func.getBlock(source_else).append(.{ .op = .{ .ret = null } });
    try func.getBlock(inner_true).append(.{ .op = .{ .ret = null } });
    try func.getBlock(inner_false).append(.{ .op = .{ .ret = null } });

    const changed = try threadChainedConditionalBranches(&func, allocator);
    try std.testing.expect(!changed);

    const term = func.getBlock(entry).instructions.items[1];
    switch (term.op) {
        .br_if => |bi| {
            try std.testing.expectEqual(mid, bi.then_block);
            try std.testing.expectEqual(source_else, bi.else_block);
        },
        else => try std.testing.expect(false),
    }
}

test "foldInverseCompareEqz: eqz(eq) becomes ne" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 2, 2, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v_cmp = func.newVReg();
    const v_neg = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 3 }, .dest = v0 });
    try block.append(.{ .op = .{ .iconst_32 = 4 }, .dest = v1 });
    try block.append(.{ .op = .{ .eq = .{ .lhs = v0, .rhs = v1 } }, .dest = v_cmp });
    try block.append(.{ .op = .{ .eqz = v_cmp }, .dest = v_neg });
    try block.append(.{ .op = .{ .ret = v_neg } });

    const changed = try foldInverseCompareEqz(&func, allocator);
    try std.testing.expect(changed);

    // The eqz instruction (index 3) should now be .ne on v0, v1.
    switch (block.instructions.items[3].op) {
        .ne => |b| {
            try std.testing.expectEqual(v0, b.lhs);
            try std.testing.expectEqual(v1, b.rhs);
        },
        else => try std.testing.expect(false),
    }
    // dest preserved.
    try std.testing.expectEqual(@as(?ir.VReg, v_neg), block.instructions.items[3].dest);
}

test "foldInverseCompareEqz: carries i64 operand width into rewritten compare (#743)" {
    // Regression for #743. `i64.eq` yields an i32 0/1 but records its
    // *operand* width (`.i64`) in `Inst.type`; the following `i32.eqz` has
    // `.type == .i32`. When the pass rewrites the eqz in place to the inverse
    // comparison (`ne`) it must adopt the producer's i64 operand width — not
    // keep the eqz's i32 type — or codegen emits a 32-bit compare on 64-bit
    // operands, silently comparing only the low halves.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 2, 2, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v_cmp = func.newVReg();
    const v_neg = func.newVReg();
    try block.append(.{ .op = .{ .iconst_64 = 0x1_0000_0000 }, .dest = v0, .type = .i64 });
    try block.append(.{ .op = .{ .iconst_64 = 0 }, .dest = v1, .type = .i64 });
    try block.append(.{ .op = .{ .eq = .{ .lhs = v0, .rhs = v1 } }, .dest = v_cmp, .type = .i64 });
    try block.append(.{ .op = .{ .eqz = v_cmp }, .dest = v_neg, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_neg } });

    try std.testing.expect(try foldInverseCompareEqz(&func, allocator));

    const rewritten = block.instructions.items[3];
    switch (rewritten.op) {
        .ne => |b| {
            try std.testing.expectEqual(v0, b.lhs);
            try std.testing.expectEqual(v1, b.rhs);
        },
        else => try std.testing.expect(false),
    }
    // The crux: the rewritten compare must carry the i64 operand width.
    try std.testing.expectEqual(ir.IrType.i64, rewritten.type);
    try std.testing.expectEqual(@as(?ir.VReg, v_neg), rewritten.dest);
}

test "foldInverseCompareEqz: all 10 mappings" {
    const allocator = std.testing.allocator;
    const cases = [_]struct {
        src: ir.Inst.Op,
        expect_tag: std.meta.Tag(ir.Inst.Op),
    }{
        .{ .src = .{ .eq = .{ .lhs = 0, .rhs = 0 } }, .expect_tag = .ne },
        .{ .src = .{ .ne = .{ .lhs = 0, .rhs = 0 } }, .expect_tag = .eq },
        .{ .src = .{ .lt_s = .{ .lhs = 0, .rhs = 0 } }, .expect_tag = .ge_s },
        .{ .src = .{ .ge_s = .{ .lhs = 0, .rhs = 0 } }, .expect_tag = .lt_s },
        .{ .src = .{ .le_s = .{ .lhs = 0, .rhs = 0 } }, .expect_tag = .gt_s },
        .{ .src = .{ .gt_s = .{ .lhs = 0, .rhs = 0 } }, .expect_tag = .le_s },
        .{ .src = .{ .lt_u = .{ .lhs = 0, .rhs = 0 } }, .expect_tag = .ge_u },
        .{ .src = .{ .ge_u = .{ .lhs = 0, .rhs = 0 } }, .expect_tag = .lt_u },
        .{ .src = .{ .le_u = .{ .lhs = 0, .rhs = 0 } }, .expect_tag = .gt_u },
        .{ .src = .{ .gt_u = .{ .lhs = 0, .rhs = 0 } }, .expect_tag = .le_u },
    };
    for (cases) |c| {
        var func = ir.IrFunction.init(allocator, 2, 2, 0);
        defer func.deinit();
        const b0 = try func.newBlock();
        var block = &func.blocks.items[b0];
        const v0 = func.newVReg();
        const v1 = func.newVReg();
        const v_cmp = func.newVReg();
        const v_neg = func.newVReg();
        var src = c.src;
        switch (src) {
            .eq,
            .ne,
            .lt_s,
            .ge_s,
            .le_s,
            .gt_s,
            .lt_u,
            .ge_u,
            .le_u,
            .gt_u,
            => |*b| {
                b.lhs = v0;
                b.rhs = v1;
            },
            else => unreachable,
        }
        try block.append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0 });
        try block.append(.{ .op = .{ .iconst_32 = 2 }, .dest = v1 });
        try block.append(.{ .op = src, .dest = v_cmp });
        try block.append(.{ .op = .{ .eqz = v_cmp }, .dest = v_neg });
        try block.append(.{ .op = .{ .ret = v_neg } });

        _ = try foldInverseCompareEqz(&func, allocator);
        try std.testing.expectEqual(c.expect_tag, std.meta.activeTag(block.instructions.items[3].op));
    }
}

test "foldInverseCompareEqz: non-compare producer is skipped" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v0 = func.newVReg();
    const v_neg = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 5 }, .dest = v0 });
    try block.append(.{ .op = .{ .eqz = v0 }, .dest = v_neg });
    try block.append(.{ .op = .{ .ret = v_neg } });

    const changed = try foldInverseCompareEqz(&func, allocator);
    try std.testing.expect(!changed);
    try std.testing.expect(block.instructions.items[1].op == .eqz);
}

test "foldInverseCompareEqz: cross-block producer" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 2, 2, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();

    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v_cmp = func.newVReg();
    const v_neg = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 3 }, .dest = v0 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 4 }, .dest = v1 });
    try func.getBlock(b0).append(.{ .op = .{ .lt_s = .{ .lhs = v0, .rhs = v1 } }, .dest = v_cmp });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });
    try func.getBlock(b1).append(.{ .op = .{ .eqz = v_cmp }, .dest = v_neg });
    try func.getBlock(b1).append(.{ .op = .{ .ret = v_neg } });

    const changed = try foldInverseCompareEqz(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expectEqual(std.meta.Tag(ir.Inst.Op).ge_s, std.meta.activeTag(func.getBlock(b1).instructions.items[0].op));
}

test "foldInverseCompareEqz: composes with DCE to drop dead compare" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 2, 2, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v_cmp = func.newVReg();
    const v_neg = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 3 }, .dest = v0 });
    try block.append(.{ .op = .{ .iconst_32 = 4 }, .dest = v1 });
    try block.append(.{ .op = .{ .eq = .{ .lhs = v0, .rhs = v1 } }, .dest = v_cmp });
    try block.append(.{ .op = .{ .eqz = v_cmp }, .dest = v_neg });
    try block.append(.{ .op = .{ .ret = v_neg } });

    _ = try foldInverseCompareEqz(&func, allocator);
    _ = try deadCodeElimination(&func, allocator);

    // The original eq producing v_cmp is now unused and should be gone.
    for (block.instructions.items) |inst| {
        try std.testing.expect(inst.op != .eq);
    }
}

test "foldSelectOnEqz: swaps if_true/if_false and drops eqz use" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 3, 3, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_x = func.newVReg();
    const v_a = func.newVReg();
    const v_b = func.newVReg();
    const v_c = func.newVReg();
    const v_r = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 5 }, .dest = v_x });
    try block.append(.{ .op = .{ .iconst_32 = 100 }, .dest = v_a });
    try block.append(.{ .op = .{ .iconst_32 = 200 }, .dest = v_b });
    try block.append(.{ .op = .{ .eqz = v_x }, .dest = v_c });
    try block.append(.{ .op = .{ .select = .{ .cond = v_c, .if_true = v_a, .if_false = v_b } }, .dest = v_r });
    try block.append(.{ .op = .{ .ret = v_r } });

    const changed = try foldSelectOnEqz(&func, allocator);
    try std.testing.expect(changed);

    switch (block.instructions.items[4].op) {
        .select => |s| {
            try std.testing.expectEqual(v_x, s.cond);
            try std.testing.expectEqual(v_b, s.if_true);
            try std.testing.expectEqual(v_a, s.if_false);
        },
        else => try std.testing.expect(false),
    }
}

test "foldSelectOnEqz: skip when eqz has multiple uses" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 3, 3, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_x = func.newVReg();
    const v_a = func.newVReg();
    const v_b = func.newVReg();
    const v_c = func.newVReg();
    const v_r = func.newVReg();
    const v_q = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 5 }, .dest = v_x });
    try block.append(.{ .op = .{ .iconst_32 = 100 }, .dest = v_a });
    try block.append(.{ .op = .{ .iconst_32 = 200 }, .dest = v_b });
    try block.append(.{ .op = .{ .eqz = v_x }, .dest = v_c });
    try block.append(.{ .op = .{ .add = .{ .lhs = v_c, .rhs = v_c } }, .dest = v_q });
    try block.append(.{ .op = .{ .select = .{ .cond = v_c, .if_true = v_a, .if_false = v_b } }, .dest = v_r });
    try block.append(.{ .op = .{ .ret = v_r } });

    const changed = try foldSelectOnEqz(&func, allocator);
    try std.testing.expect(!changed);
}

test "foldSelectOnEqz: composes with DCE to drop dead eqz" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 3, 3, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_x = func.newVReg();
    const v_a = func.newVReg();
    const v_b = func.newVReg();
    const v_c = func.newVReg();
    const v_r = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 5 }, .dest = v_x });
    try block.append(.{ .op = .{ .iconst_32 = 100 }, .dest = v_a });
    try block.append(.{ .op = .{ .iconst_32 = 200 }, .dest = v_b });
    try block.append(.{ .op = .{ .eqz = v_x }, .dest = v_c });
    try block.append(.{ .op = .{ .select = .{ .cond = v_c, .if_true = v_a, .if_false = v_b } }, .dest = v_r });
    try block.append(.{ .op = .{ .ret = v_r } });

    _ = try foldSelectOnEqz(&func, allocator);
    _ = try deadCodeElimination(&func, allocator);

    for (block.instructions.items) |inst| {
        try std.testing.expect(inst.op != .eqz);
    }
}

test "foldSignExtendingLoad: extend8_s of i32 load size=1 sign_extend=false" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_addr = func.newVReg();
    const v_byte = func.newVReg();
    const v_ext = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_addr });
    try block.append(.{
        .op = .{ .load = .{ .base = v_addr, .offset = 0, .size = 1, .sign_extend = false } },
        .dest = v_byte,
        .type = .i32,
    });
    try block.append(.{ .op = .{ .extend8_s = v_byte }, .dest = v_ext, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_ext } });

    const changed = try foldSignExtendingLoad(&func, allocator);
    try std.testing.expect(changed);

    // Load should now be sign-extending.
    switch (block.instructions.items[1].op) {
        .load => |ld| try std.testing.expect(ld.sign_extend),
        else => try std.testing.expect(false),
    }
    // ret should now reference v_byte (load's dest), not v_ext.
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_byte }, block.instructions.items[3].op);
}

test "foldSignExtendingLoad: extend16_s + size=2 i64 load" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_addr = func.newVReg();
    const v_half = func.newVReg();
    const v_ext = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_addr });
    try block.append(.{
        .op = .{ .load = .{ .base = v_addr, .offset = 0, .size = 2, .sign_extend = false } },
        .dest = v_half,
        .type = .i64,
    });
    try block.append(.{ .op = .{ .extend16_s = v_half }, .dest = v_ext, .type = .i64 });
    try block.append(.{ .op = .{ .ret = v_ext } });

    const changed = try foldSignExtendingLoad(&func, allocator);
    try std.testing.expect(changed);
    switch (block.instructions.items[1].op) {
        .load => |ld| try std.testing.expect(ld.sign_extend),
        else => try std.testing.expect(false),
    }
}

test "foldSignExtendingLoad: extend32_s + size=4 i64 load" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_addr = func.newVReg();
    const v_word = func.newVReg();
    const v_ext = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_addr });
    try block.append(.{
        .op = .{ .load = .{ .base = v_addr, .offset = 0, .size = 4, .sign_extend = false } },
        .dest = v_word,
        .type = .i64,
    });
    try block.append(.{ .op = .{ .extend32_s = v_word }, .dest = v_ext, .type = .i64 });
    try block.append(.{ .op = .{ .ret = v_ext } });

    const changed = try foldSignExtendingLoad(&func, allocator);
    try std.testing.expect(changed);
    switch (block.instructions.items[1].op) {
        .load => |ld| try std.testing.expect(ld.sign_extend),
        else => try std.testing.expect(false),
    }
}

test "foldSignExtendingLoad: skip when load already sign-extends" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_addr = func.newVReg();
    const v_byte = func.newVReg();
    const v_ext = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_addr });
    try block.append(.{
        .op = .{ .load = .{ .base = v_addr, .offset = 0, .size = 1, .sign_extend = true } },
        .dest = v_byte,
        .type = .i32,
    });
    try block.append(.{ .op = .{ .extend8_s = v_byte }, .dest = v_ext, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_ext } });

    const changed = try foldSignExtendingLoad(&func, allocator);
    try std.testing.expect(!changed);
}

test "foldSignExtendingLoad: skip when load size mismatches extend width" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_addr = func.newVReg();
    const v_word = func.newVReg();
    const v_ext = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_addr });
    // size=2 load with extend8_s (mismatched)
    try block.append(.{
        .op = .{ .load = .{ .base = v_addr, .offset = 0, .size = 2, .sign_extend = false } },
        .dest = v_word,
        .type = .i32,
    });
    try block.append(.{ .op = .{ .extend8_s = v_word }, .dest = v_ext, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_ext } });

    const changed = try foldSignExtendingLoad(&func, allocator);
    try std.testing.expect(!changed);
}

test "foldSignExtendingLoad: skip when load result has multiple uses" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_addr = func.newVReg();
    const v_byte = func.newVReg();
    const v_ext = func.newVReg();
    const v_sum = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_addr });
    try block.append(.{
        .op = .{ .load = .{ .base = v_addr, .offset = 0, .size = 1, .sign_extend = false } },
        .dest = v_byte,
        .type = .i32,
    });
    // Second use of v_byte (zero-extended consumer).
    try block.append(.{ .op = .{ .add = .{ .lhs = v_byte, .rhs = v_byte } }, .dest = v_sum });
    try block.append(.{ .op = .{ .extend8_s = v_byte }, .dest = v_ext, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_ext } });

    const changed = try foldSignExtendingLoad(&func, allocator);
    try std.testing.expect(!changed);
}

test "foldSignExtendingLoad: composes with DCE to drop the extend" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_addr = func.newVReg();
    const v_byte = func.newVReg();
    const v_ext = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_addr });
    try block.append(.{
        .op = .{ .load = .{ .base = v_addr, .offset = 0, .size = 1, .sign_extend = false } },
        .dest = v_byte,
        .type = .i32,
    });
    try block.append(.{ .op = .{ .extend8_s = v_byte }, .dest = v_ext, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_ext } });

    _ = try foldSignExtendingLoad(&func, allocator);
    _ = try deadCodeElimination(&func, allocator);

    // No remaining extend8_s instruction.
    for (block.instructions.items) |inst| {
        try std.testing.expect(inst.op != .extend8_s);
    }
}

test "foldFloatUnaryIdempotents: f_neg(f_neg(x)) becomes x" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_x = func.newVReg();
    const v_n1 = func.newVReg();
    const v_n2 = func.newVReg();
    try block.append(.{ .op = .{ .fconst_32 = 1.5 }, .dest = v_x, .type = .f32 });
    try block.append(.{ .op = .{ .f_neg = v_x }, .dest = v_n1, .type = .f32 });
    try block.append(.{ .op = .{ .f_neg = v_n1 }, .dest = v_n2, .type = .f32 });
    try block.append(.{ .op = .{ .ret = v_n2 } });

    const changed = try foldFloatUnaryIdempotents(&func, allocator);
    try std.testing.expect(changed);

    // ret should now reference v_x directly.
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_x }, block.instructions.items[3].op);
}

test "foldFloatUnaryIdempotents: f_abs(f_abs(x)) becomes f_abs(x)" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_x = func.newVReg();
    const v_a1 = func.newVReg();
    const v_a2 = func.newVReg();
    try block.append(.{ .op = .{ .fconst_32 = -1.5 }, .dest = v_x, .type = .f32 });
    try block.append(.{ .op = .{ .f_abs = v_x }, .dest = v_a1, .type = .f32 });
    try block.append(.{ .op = .{ .f_abs = v_a1 }, .dest = v_a2, .type = .f32 });
    try block.append(.{ .op = .{ .ret = v_a2 } });

    const changed = try foldFloatUnaryIdempotents(&func, allocator);
    try std.testing.expect(changed);

    // ret should now reference v_a1 (inner f_abs's dest).
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_a1 }, block.instructions.items[3].op);
}

test "foldFloatUnaryIdempotents: f_abs(f_neg(x)) becomes f_abs(x)" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_x = func.newVReg();
    const v_n = func.newVReg();
    const v_a = func.newVReg();
    try block.append(.{ .op = .{ .fconst_64 = 1.5 }, .dest = v_x, .type = .f64 });
    try block.append(.{ .op = .{ .f_neg = v_x }, .dest = v_n, .type = .f64 });
    try block.append(.{ .op = .{ .f_abs = v_n }, .dest = v_a, .type = .f64 });
    try block.append(.{ .op = .{ .ret = v_a } });

    const changed = try foldFloatUnaryIdempotents(&func, allocator);
    try std.testing.expect(changed);

    // The f_abs at index 2 should now read v_x directly.
    switch (block.instructions.items[2].op) {
        .f_abs => |v| try std.testing.expectEqual(v_x, v),
        else => try std.testing.expect(false),
    }
}

test "foldFloatUnaryIdempotents: no-op on unrelated unary (e.g., f_sqrt)" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_x = func.newVReg();
    const v_s = func.newVReg();
    try block.append(.{ .op = .{ .fconst_32 = 4.0 }, .dest = v_x, .type = .f32 });
    try block.append(.{ .op = .{ .f_sqrt = v_x }, .dest = v_s, .type = .f32 });
    try block.append(.{ .op = .{ .ret = v_s } });

    const changed = try foldFloatUnaryIdempotents(&func, allocator);
    try std.testing.expect(!changed);
}

test "foldFloatUnaryIdempotents: composes with DCE" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_x = func.newVReg();
    const v_n1 = func.newVReg();
    const v_n2 = func.newVReg();
    try block.append(.{ .op = .{ .fconst_32 = 7.0 }, .dest = v_x, .type = .f32 });
    try block.append(.{ .op = .{ .f_neg = v_x }, .dest = v_n1, .type = .f32 });
    try block.append(.{ .op = .{ .f_neg = v_n1 }, .dest = v_n2, .type = .f32 });
    try block.append(.{ .op = .{ .ret = v_n2 } });

    _ = try foldFloatUnaryIdempotents(&func, allocator);
    _ = try deadCodeElimination(&func, allocator);

    // Both f_negs should now be gone.
    for (block.instructions.items) |inst| {
        try std.testing.expect(inst.op != .f_neg);
    }
}

test "foldWrapOfExtend: wrap_i64(extend_i32_s(x)) reduces to x" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_x = func.newVReg();
    const v_ext = func.newVReg();
    const v_wr = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 42 }, .dest = v_x, .type = .i32 });
    try block.append(.{ .op = .{ .extend_i32_s = v_x }, .dest = v_ext, .type = .i64 });
    try block.append(.{ .op = .{ .wrap_i64 = v_ext }, .dest = v_wr, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_wr } });

    const changed = try foldWrapOfExtend(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_x }, block.instructions.items[3].op);
}

test "foldWrapOfExtend: wrap_i64(extend_i32_u(x)) reduces to x" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_x = func.newVReg();
    const v_ext = func.newVReg();
    const v_wr = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 7 }, .dest = v_x, .type = .i32 });
    try block.append(.{ .op = .{ .extend_i32_u = v_x }, .dest = v_ext, .type = .i64 });
    try block.append(.{ .op = .{ .wrap_i64 = v_ext }, .dest = v_wr, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_wr } });

    const changed = try foldWrapOfExtend(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_x }, block.instructions.items[3].op);
}

test "foldWrapOfExtend: skip when wrap source is not an extend" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_y = func.newVReg();
    const v_wr = func.newVReg();
    try block.append(.{ .op = .{ .iconst_64 = 0xDEADBEEFCAFE }, .dest = v_y, .type = .i64 });
    try block.append(.{ .op = .{ .wrap_i64 = v_y }, .dest = v_wr, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_wr } });

    const changed = try foldWrapOfExtend(&func, allocator);
    try std.testing.expect(!changed);
}

test "foldWrapOfExtend: composes with DCE to drop the extend" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_x = func.newVReg();
    const v_ext = func.newVReg();
    const v_wr = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 99 }, .dest = v_x, .type = .i32 });
    try block.append(.{ .op = .{ .extend_i32_s = v_x }, .dest = v_ext, .type = .i64 });
    try block.append(.{ .op = .{ .wrap_i64 = v_ext }, .dest = v_wr, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_wr } });

    _ = try foldWrapOfExtend(&func, allocator);
    _ = try deadCodeElimination(&func, allocator);

    for (block.instructions.items) |inst| {
        try std.testing.expect(inst.op != .extend_i32_s);
        try std.testing.expect(inst.op != .wrap_i64);
    }
}

test "foldLoadStoreOffset: folds add base, const into load offset when prior check proves range" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_base = func.newVReg();
    const v_guard = func.newVReg();
    const v_c = func.newVReg();
    const v_addr = func.newVReg();
    const v_load = func.newVReg();
    try block.append(.{ .op = .{ .local_get = 0 }, .dest = v_base, .type = .i32 });
    try block.append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4, .checked_end = 32 } }, .dest = v_guard, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 12 }, .dest = v_c, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v_base, .rhs = v_c } }, .dest = v_addr, .type = .i32 });
    try block.append(.{ .op = .{ .load = .{ .base = v_addr, .offset = 4, .size = 4 } }, .dest = v_load, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_load } });

    const changed = try foldLoadStoreOffset(&func, allocator);
    try std.testing.expect(changed);
    const ld = block.instructions.items[4].op.load;
    try std.testing.expectEqual(v_base, ld.base);
    try std.testing.expectEqual(@as(u32, 16), ld.offset);
    try std.testing.expectEqual(@as(u64, 0), ld.checked_end);
}

test "foldLoadStoreOffset: folds commuted add into store offset" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_base = func.newVReg();
    const v_guard = func.newVReg();
    const v_c = func.newVReg();
    const v_addr = func.newVReg();
    const v_val = func.newVReg();
    try block.append(.{ .op = .{ .local_get = 0 }, .dest = v_base, .type = .i32 });
    try block.append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4, .checked_end = 16 } }, .dest = v_guard, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 8 }, .dest = v_c, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v_c, .rhs = v_base } }, .dest = v_addr, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 99 }, .dest = v_val, .type = .i32 });
    try block.append(.{ .op = .{ .store = .{ .base = v_addr, .offset = 0, .size = 4, .val = v_val } } });
    try block.append(.{ .op = .{ .ret = null } });

    const changed = try foldLoadStoreOffset(&func, allocator);
    try std.testing.expect(changed);
    const st = block.instructions.items[5].op.store;
    try std.testing.expectEqual(v_base, st.base);
    try std.testing.expectEqual(@as(u32, 8), st.offset);
}

test "foldLoadStoreOffset: skips unproven add to preserve wrapping semantics" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_base = func.newVReg();
    const v_c = func.newVReg();
    const v_addr = func.newVReg();
    const v_load = func.newVReg();
    try block.append(.{ .op = .{ .local_get = 0 }, .dest = v_base, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 12 }, .dest = v_c, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v_base, .rhs = v_c } }, .dest = v_addr, .type = .i32 });
    try block.append(.{ .op = .{ .load = .{ .base = v_addr, .offset = 4, .size = 4 } }, .dest = v_load, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_load } });

    const changed = try foldLoadStoreOffset(&func, allocator);
    try std.testing.expect(!changed);
    try std.testing.expectEqual(v_addr, block.instructions.items[3].op.load.base);
}

test "foldLoadStoreOffset: skips negative constants" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_base = func.newVReg();
    const v_guard = func.newVReg();
    const v_c = func.newVReg();
    const v_addr = func.newVReg();
    const v_load = func.newVReg();
    try block.append(.{ .op = .{ .local_get = 0 }, .dest = v_base, .type = .i32 });
    try block.append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4, .checked_end = 32 } }, .dest = v_guard, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = -4 }, .dest = v_c, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v_base, .rhs = v_c } }, .dest = v_addr, .type = .i32 });
    try block.append(.{ .op = .{ .load = .{ .base = v_addr, .offset = 8, .size = 4 } }, .dest = v_load, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_load } });

    const changed = try foldLoadStoreOffset(&func, allocator);
    try std.testing.expect(!changed);
    try std.testing.expectEqual(v_addr, block.instructions.items[4].op.load.base);
}

test "foldLoadStoreOffset: skips i64 adds" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_base = func.newVReg();
    const v_guard = func.newVReg();
    const v_c = func.newVReg();
    const v_addr = func.newVReg();
    const v_load = func.newVReg();
    try block.append(.{ .op = .{ .local_get = 0 }, .dest = v_base, .type = .i32 });
    try block.append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4, .checked_end = 32 } }, .dest = v_guard, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_64 = 8 }, .dest = v_c, .type = .i64 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v_base, .rhs = v_c } }, .dest = v_addr, .type = .i64 });
    try block.append(.{ .op = .{ .load = .{ .base = v_addr, .offset = 0, .size = 4 } }, .dest = v_load, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_load } });

    const changed = try foldLoadStoreOffset(&func, allocator);
    try std.testing.expect(!changed);
    try std.testing.expectEqual(v_addr, block.instructions.items[4].op.load.base);
}

test "foldLoadStoreOffset: adjusts checked_end when folding a widened access" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    var block = &func.blocks.items[b0];

    const v_base = func.newVReg();
    const v_guard = func.newVReg();
    const v_c = func.newVReg();
    const v_addr = func.newVReg();
    const v_load = func.newVReg();
    try block.append(.{ .op = .{ .local_get = 0 }, .dest = v_base, .type = .i32 });
    try block.append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4, .checked_end = 64 } }, .dest = v_guard, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 12 }, .dest = v_c, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v_base, .rhs = v_c } }, .dest = v_addr, .type = .i32 });
    try block.append(.{ .op = .{ .load = .{ .base = v_addr, .offset = 4, .size = 4, .checked_end = 20 } }, .dest = v_load, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_load } });

    const changed = try foldLoadStoreOffset(&func, allocator);
    try std.testing.expect(changed);
    const ld = block.instructions.items[4].op.load;
    try std.testing.expectEqual(v_base, ld.base);
    try std.testing.expectEqual(@as(u32, 16), ld.offset);
    try std.testing.expectEqual(@as(u64, 32), ld.checked_end);
}

test "replaceInInst rewrites call_indirect.elem_idx" {
    // Regression for #617: `.call_indirect => |ci|` captured the payload
    // by value, so `@constCast(&ci.elem_idx).* = new` wrote into a stack
    // copy and left the IR field unchanged. The same bug fired in
    // `promoteLocalsToSSA`'s rename pass, leaving `elem_idx` referencing
    // a vreg whose defining `local_get` had been rewritten away — which
    // surfaced at codegen as `error.UnboundVReg`.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const v_old = func.newVReg();
    const v_new = func.newVReg();
    const args = try allocator.alloc(ir.VReg, 1);
    args[0] = v_old;
    try func.getBlock(b0).append(.{
        .op = .{ .call_indirect = .{ .type_idx = 0, .elem_idx = v_old, .args = args } },
        .dest = func.newVReg(),
        .type = .i32,
    });

    replaceVReg(&func, v_old, v_new);

    const ci = func.getBlock(b0).instructions.items[0].op.call_indirect;
    try std.testing.expectEqual(v_new, ci.elem_idx);
    try std.testing.expectEqual(v_new, ci.args[0]);
}

test "replaceInInst rewrites call_ref.func_ref" {
    // Mirror of the call_indirect regression for `call_ref`.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const v_old = func.newVReg();
    const v_new = func.newVReg();
    const args = try allocator.alloc(ir.VReg, 1);
    args[0] = v_old;
    try func.getBlock(b0).append(.{
        .op = .{ .call_ref = .{ .type_idx = 0, .func_ref = v_old, .args = args } },
        .dest = func.newVReg(),
        .type = .i32,
    });

    replaceVReg(&func, v_old, v_new);

    const cr = func.getBlock(b0).instructions.items[0].op.call_ref;
    try std.testing.expectEqual(v_new, cr.func_ref);
    try std.testing.expectEqual(v_new, cr.args[0]);
}

test "scrubUnreachableBlocks: wipes block with no path from entry" {
    // Regression for #620. Unreachable blocks can retain `local_set`
    // operands that reference vregs whose defining `local_get` is
    // neutralised by `promoteLocalsToSSA`'s dom-tree-restricted DFS,
    // because the DFS never visits unreachable blocks. The scrub
    // replaces such blocks with a single `.@"unreachable"` op so no
    // dangling vreg refs survive into codegen.
    //
    //   block 0 (entry): ret
    //   block 1 (unreachable, never branched to): local_set 0, vX; br 0
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 1);
    defer func.deinit();
    const lt = try allocator.alloc(ir.IrType, 1);
    lt[0] = .i32;
    func.local_types = lt;

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();

    try func.getBlock(b0).append(.{ .op = .{ .ret = null } });

    const v_x = func.newVReg(); // never defined
    try func.getBlock(b1).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_x } } });
    try func.getBlock(b1).append(.{ .op = .{ .br = b0 } });

    const changed = try scrubUnreachableBlocks(&func, allocator);
    try std.testing.expect(changed);

    // b0 unchanged.
    try std.testing.expectEqual(@as(usize, 1), func.getBlock(b0).instructions.items.len);
    try std.testing.expect(func.getBlock(b0).instructions.items[0].op == .ret);

    // b1 is now a single `.@"unreachable"` op.
    try std.testing.expectEqual(@as(usize, 1), func.getBlock(b1).instructions.items.len);
    try std.testing.expect(func.getBlock(b1).instructions.items[0].op == .@"unreachable");

    // Idempotent: a second call observes nothing to change.
    const changed2 = try scrubUnreachableBlocks(&func, allocator);
    try std.testing.expect(!changed2);
}

test "scrubUnreachableBlocks: frees owned operand slices on dropped insts" {
    // Drop a block containing `call_indirect`, `call_ref`, `call`,
    // `ret_multi`, `phi`, `parallel_copy` — each owns a heap slice
    // that `BasicBlock.deinit` would otherwise free. The scrub must
    // also free those slices when it clears the block.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    try func.getBlock(b0).append(.{ .op = .{ .ret = null } });

    const v0 = func.newVReg();
    const v1 = func.newVReg();

    const ci_args = try allocator.alloc(ir.VReg, 2);
    ci_args[0] = v0;
    ci_args[1] = v1;
    try func.getBlock(b1).append(.{
        .op = .{ .call_indirect = .{ .type_idx = 0, .elem_idx = v0, .args = ci_args } },
        .dest = func.newVReg(),
        .type = .i32,
    });
    const cr_args = try allocator.alloc(ir.VReg, 1);
    cr_args[0] = v1;
    try func.getBlock(b1).append(.{
        .op = .{ .call_ref = .{ .type_idx = 0, .func_ref = v0, .args = cr_args } },
        .dest = func.newVReg(),
        .type = .i32,
    });
    const cl_args = try allocator.alloc(ir.VReg, 1);
    cl_args[0] = v0;
    try func.getBlock(b1).append(.{
        .op = .{ .call = .{ .func_idx = 0, .args = cl_args } },
        .dest = func.newVReg(),
        .type = .i32,
    });
    const rm_vals = try allocator.alloc(ir.VReg, 2);
    rm_vals[0] = v0;
    rm_vals[1] = v1;
    try func.getBlock(b1).append(.{ .op = .{ .ret_multi = rm_vals } });
    const phi_edges = try allocator.alloc(ir.Inst.PhiEdge, 1);
    phi_edges[0] = .{ .block = b0, .val = v0 };
    try func.getBlock(b1).append(.{
        .op = .{ .phi = phi_edges },
        .dest = func.newVReg(),
        .type = .i32,
    });
    const pc_pairs = try allocator.alloc(ir.Inst.ParallelCopy, 1);
    pc_pairs[0] = .{ .dst = func.newVReg(), .src = v0, .ty = .i32 };
    try func.getBlock(b1).append(.{ .op = .{ .parallel_copy = pc_pairs } });

    const changed = try scrubUnreachableBlocks(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expectEqual(@as(usize, 1), func.getBlock(b1).instructions.items.len);
    try std.testing.expect(func.getBlock(b1).instructions.items[0].op == .@"unreachable");
    // `func.deinit()` at scope exit would catch any leaked slices via the
    // testing allocator's leak detector.
}

test "promoteLocalsToSSA: simple countdown loop" {
    // Build a simple loop: local 0 starts at 3, counts down by 1 each
    // iteration until 0. Tests phi placement + rename on a loop.
    //
    //   block 0 (entry):
    //     local_set 0, 3
    //     br block 1
    //   block 1 (loop header):
    //     v_ctr = local_get 0
    //     v_eqz = eqz v_ctr
    //     br_if v_eqz → block 2 (exit), else block 3 (body)
    //   block 3 (body):
    //     v_one = iconst_32 1
    //     v_dec = sub v_ctr, v_one
    //     local_set 0, v_dec
    //     br block 1
    //   block 2 (exit):
    //     v_result = local_get 0
    //     ret v_result
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 1);
    defer func.deinit();

    // Set local_types for the single local (i32).
    const lt = try allocator.alloc(ir.IrType, 1);
    lt[0] = .i32;
    func.local_types = lt;

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();

    const v_three = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 3 }, .dest = v_three });
    try func.getBlock(b0).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_three } } });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    const v_ctr = func.newVReg();
    const v_eqz = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_ctr });
    try func.getBlock(b1).append(.{ .op = .{ .eqz = v_ctr }, .dest = v_eqz });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v_eqz, .then_block = b2, .else_block = b3 } } });

    const v_one = func.newVReg();
    const v_dec = func.newVReg();
    try func.getBlock(b3).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_one });
    try func.getBlock(b3).append(.{ .op = .{ .sub = .{ .lhs = v_ctr, .rhs = v_one } }, .dest = v_dec });
    try func.getBlock(b3).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_dec } } });
    try func.getBlock(b3).append(.{ .op = .{ .br = b1 } });

    const v_result = func.newVReg();
    try func.getBlock(b2).append(.{ .op = .{ .local_get = 0 }, .dest = v_result });
    try func.getBlock(b2).append(.{ .op = .{ .ret = v_result } });

    // Run mem2reg.
    const changed = try promoteLocalsToSSA(&func, allocator);
    try std.testing.expect(changed);

    // Block 1 should have a phi at the top.
    const header = func.getBlock(b1);
    try std.testing.expect(header.instructions.items[0].op == .phi);
    const phi_dest = header.instructions.items[0].dest.?;
    const phi_edges = header.instructions.items[0].op.phi;
    try std.testing.expectEqual(@as(usize, 2), phi_edges.len);

    // Phi should have edges from block 0 (initial value) and block 3 (decremented).
    var has_b0_edge = false;
    var has_b3_edge = false;
    for (phi_edges) |edge| {
        if (edge.block == b0) has_b0_edge = true;
        if (edge.block == b3) has_b3_edge = true;
    }
    try std.testing.expect(has_b0_edge);
    try std.testing.expect(has_b3_edge);

    // Now lower phis and verify the result is runnable.
    _ = try lowerPhisToLocals(&func, allocator);

    // After lowering, no phi should remain.
    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            try std.testing.expect(inst.op != .phi);
        }
    }

    // The phi dest should still be used in block 1's eqz (or its replacement).
    // Check that the block 1 still has an eqz of the phi dest or its forwarded value.
    _ = phi_dest;
}

test "promoteLocalsToSSA + lowerPhis: two-local sum loop" {
    // sum = 0; i = 3; while (i != 0) { sum += i; i--; } ret sum
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 2);
    defer func.deinit();

    const lt = try allocator.alloc(ir.IrType, 2);
    lt[0] = .i32;
    lt[1] = .i32;
    func.local_types = lt;

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();

    // Block 0: sum=0, i=3, br 1
    const v_zero_init = func.newVReg();
    const v_three_init = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_zero_init });
    try func.getBlock(b0).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_zero_init } } });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 3 }, .dest = v_three_init });
    try func.getBlock(b0).append(.{ .op = .{ .local_set = .{ .idx = 1, .val = v_three_init } } });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    // Block 1: i = local_get 1; if (i==0) goto exit else goto body
    const v_i = func.newVReg();
    const v_eqz = func.newVReg();
    try func.getBlock(b1).append(.{ .op = .{ .local_get = 1 }, .dest = v_i, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .eqz = v_i }, .dest = v_eqz });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v_eqz, .then_block = b2, .else_block = b3 } } });

    // Block 3: sum += i; i--; br 1
    const v_sum = func.newVReg();
    const v_new_sum = func.newVReg();
    const v_one = func.newVReg();
    const v_dec = func.newVReg();
    try func.getBlock(b3).append(.{ .op = .{ .local_get = 0 }, .dest = v_sum, .type = .i32 });
    try func.getBlock(b3).append(.{ .op = .{ .add = .{ .lhs = v_sum, .rhs = v_i } }, .dest = v_new_sum });
    try func.getBlock(b3).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_new_sum } } });
    try func.getBlock(b3).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_one });
    try func.getBlock(b3).append(.{ .op = .{ .sub = .{ .lhs = v_i, .rhs = v_one } }, .dest = v_dec });
    try func.getBlock(b3).append(.{ .op = .{ .local_set = .{ .idx = 1, .val = v_dec } } });
    try func.getBlock(b3).append(.{ .op = .{ .br = b1 } });

    // Block 2: ret local_get 0
    const v_result = func.newVReg();
    try func.getBlock(b2).append(.{ .op = .{ .local_get = 0 }, .dest = v_result, .type = .i32 });
    try func.getBlock(b2).append(.{ .op = .{ .ret = v_result } });

    // Run mem2reg + phi lowering.
    const changed = try promoteLocalsToSSA(&func, allocator);
    try std.testing.expect(changed);
    _ = try lowerPhisToLocals(&func, allocator);

    // After lowering, no phi should remain.
    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            try std.testing.expect(inst.op != .phi);
        }
    }
    // Both predecessors of the loop set the two phis right before they branch,
    // the one of the last local first.
    for ([_]ir.BlockId{ b0, b3 }, [_][2]ir.VReg{ .{ v_three_init, v_zero_init }, .{ v_dec, v_new_sum } }) |b, vals| {
        const insts = func.getBlock(b).instructions.items;
        for (insts[insts.len - 3 ..][0..2], vals) |inst, val| try std.testing.expectEqual(val, inst.op.local_set.val);
        try std.testing.expect(insts[insts.len - 1].op == .br);
    }
}

test "tailDuplicateSmallJoins: 4-block diamond — join inlined into both arms" {
    // b0 (cond br) → b1 → b3, b2 → b3
    // b3 is a small join: add v0+v1 → ret.
    // After tailDuplicateSmallJoins, b3's body should be cloned into both
    // b1 and b2 (each ending in its own copy of the join's ret), and b3
    // should be unreachable (no predecessors).
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const cond = func.newVReg();
    const v_join_add = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 10 }, .dest = v0 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 20 }, .dest = v1 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b1).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b2).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b3).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v_join_add });
    try func.getBlock(b3).append(.{ .op = .{ .ret = v_join_add } });

    const changed = try tailDuplicateSmallJoins(&func, allocator);
    try std.testing.expect(changed);

    // b1 and b2 should each now hold a copy of b3's body (the `add`) plus
    // the cloned terminator (`ret`).
    try std.testing.expectEqual(@as(usize, 2), func.getBlock(b1).instructions.items.len);
    try std.testing.expectEqual(@as(usize, 2), func.getBlock(b2).instructions.items.len);

    // The first instruction in each arm should be the duplicated add.
    try std.testing.expect(func.getBlock(b1).instructions.items[0].op == .add);
    try std.testing.expect(func.getBlock(b2).instructions.items[0].op == .add);

    // The cloned add dests must be fresh (≠ v_join_add): both arms got
    // independent renamed defs.
    const b1_add_dest = func.getBlock(b1).instructions.items[0].dest.?;
    const b2_add_dest = func.getBlock(b2).instructions.items[0].dest.?;
    try std.testing.expect(b1_add_dest != v_join_add);
    try std.testing.expect(b2_add_dest != v_join_add);
    try std.testing.expect(b1_add_dest != b2_add_dest);

    // Cloned add operands still reference the originals (v0, v1) defined
    // in the dominating b0 — those vregs are not local to b3.
    const b1_add_op = func.getBlock(b1).instructions.items[0].op.add;
    try std.testing.expectEqual(v0, b1_add_op.lhs);
    try std.testing.expectEqual(v1, b1_add_op.rhs);

    // The cloned terminators reference the cloned (renamed) add dest.
    try std.testing.expectEqual(ir.Inst.Op{ .ret = b1_add_dest }, func.getBlock(b1).instructions.items[1].op);
    try std.testing.expectEqual(ir.Inst.Op{ .ret = b2_add_dest }, func.getBlock(b2).instructions.items[1].op);

    // b3 must now be unreachable: its predecessor set is empty.
    var preds = try analysis.buildPredecessors(&func, allocator);
    defer preds.deinit();
    if (preds.get(b3)) |p| {
        try std.testing.expectEqual(@as(usize, 0), p.len);
    }
}

test "tailDuplicateSmallJoins: block cap skips eligible diamond without changes" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const cond = func.newVReg();
    const v_join_add = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 10 }, .dest = v0 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 20 }, .dest = v1 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b1).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b2).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b3).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v_join_add });
    try func.getBlock(b3).append(.{ .op = .{ .ret = v_join_add } });

    const changed = try tailDuplicateSmallJoinsWithOptions(&func, allocator, .{
        .max_blocks = 3,
        .max_instructions = 0,
        .max_work = 0,
    });
    try std.testing.expect(!changed);
    try std.testing.expectEqual(ir.Inst.Op{ .br = b3 }, func.getBlock(b1).instructions.items[0].op);
    try std.testing.expectEqual(ir.Inst.Op{ .br = b3 }, func.getBlock(b2).instructions.items[0].op);
}

test "tailDuplicateSmallJoins: work cap skips before mutating" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const cond = func.newVReg();
    const v_join_add = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 10 }, .dest = v0 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 20 }, .dest = v1 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b1).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b2).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b3).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v_join_add });
    try func.getBlock(b3).append(.{ .op = .{ .ret = v_join_add } });

    const changed = try tailDuplicateSmallJoinsWithOptions(&func, allocator, .{
        .max_blocks = 0,
        .max_instructions = 0,
        .max_work = 1,
    });
    try std.testing.expect(!changed);
    try std.testing.expectEqual(ir.Inst.Op{ .br = b3 }, func.getBlock(b1).instructions.items[0].op);
    try std.testing.expectEqual(ir.Inst.Op{ .br = b3 }, func.getBlock(b2).instructions.items[0].op);
}

test "tailDuplicationOptionsFromEnv parses skip caps and logging" {
    const allocator = std.testing.allocator;
    var env = std.process.Environ.Map.init(allocator);
    defer env.deinit();

    try env.put("ZAMR_AOT_SKIP_TAIL_DUP", "1");
    try env.put("ZAMR_AOT_TAIL_DUP_MAX_BLOCKS", "123");
    try env.put("ZAMR_AOT_TAIL_DUP_MAX_INSTS", "456");
    try env.put("ZAMR_AOT_TAIL_DUP_MAX_WORK", "789");
    try env.put("ZAMR_AOT_TAIL_DUP_LOG", "yes");

    const opts = tailDuplicationOptionsFromEnv(&env);
    try std.testing.expect(opts.skip);
    try std.testing.expect(opts.log);
    try std.testing.expectEqual(@as(usize, 123), opts.max_blocks);
    try std.testing.expectEqual(@as(usize, 456), opts.max_instructions);
    try std.testing.expectEqual(@as(usize, 789), opts.max_work);
}

test "codegenTimingOptionsFromEnv: disabled unless gate set" {
    const allocator = std.testing.allocator;
    var env = std.process.Environ.Map.init(allocator);
    defer env.deinit();

    // No gate → disabled, even with knobs present.
    try env.put("ZAMR_AOT_CODEGEN_TIMING_THRESHOLD_MS", "5");
    try std.testing.expect(!codegenTimingOptionsFromEnv(&env).enabled);

    // Falsey gate values keep it disabled.
    try env.put("ZAMR_AOT_CODEGEN_TIMING", "off");
    try std.testing.expect(!codegenTimingOptionsFromEnv(&env).enabled);
}

test "codegenTimingOptionsFromEnv: parses gate, threshold, cadence, and filters" {
    const allocator = std.testing.allocator;
    var env = std.process.Environ.Map.init(allocator);
    defer env.deinit();

    try env.put("ZAMR_AOT_CODEGEN_TIMING", "1");
    try env.put("ZAMR_AOT_CODEGEN_TIMING_THRESHOLD_MS", "250");
    try env.put("ZAMR_AOT_CODEGEN_TIMING_EVERY_N_FUNCS", "64");
    try env.put("ZAMR_AOT_CODEGEN_TIMING_MODULE", "4");
    try env.put("ZAMR_AOT_CODEGEN_TIMING_FUNC", "11396");

    const opts = codegenTimingOptionsFromEnv(&env);
    try std.testing.expect(opts.enabled);
    try std.testing.expectEqual(@as(u64, 250 * std.time.ns_per_ms), opts.threshold_ns);
    try std.testing.expectEqual(@as(u32, 64), opts.every_n_functions);
    try std.testing.expectEqual(@as(?u32, 4), opts.module_filter);
    try std.testing.expectEqual(@as(?u32, 11396), opts.func_filter);

    // Module filter matching.
    try std.testing.expect(opts.moduleMatches(4));
    try std.testing.expect(!opts.moduleMatches(0));
}

test "spillMetricOptionsFromEnv: disabled unless gate set" {
    const allocator = std.testing.allocator;
    var env = std.process.Environ.Map.init(allocator);
    defer env.deinit();

    try env.put("ZAMR_AOT_SPILL_METRIC_MIN_SPILLS", "5");
    try std.testing.expect(!spillMetricOptionsFromEnv(&env).enabled);

    try env.put("ZAMR_AOT_SPILL_METRIC", "off");
    try std.testing.expect(!spillMetricOptionsFromEnv(&env).enabled);
}

test "spillMetricOptionsFromEnv: parses gate, threshold, and filters" {
    const allocator = std.testing.allocator;
    var env = std.process.Environ.Map.init(allocator);
    defer env.deinit();

    try env.put("ZAMR_AOT_SPILL_METRIC", "1");
    try env.put("ZAMR_AOT_SPILL_METRIC_MIN_SPILLS", "32");
    try env.put("ZAMR_AOT_SPILL_METRIC_MODULE", "4");
    try env.put("ZAMR_AOT_SPILL_METRIC_FUNC", "11396");

    const opts = spillMetricOptionsFromEnv(&env);
    try std.testing.expect(opts.enabled);
    try std.testing.expectEqual(@as(u32, 32), opts.min_spilled_vregs);
    try std.testing.expectEqual(@as(?u32, 4), opts.module_filter);
    try std.testing.expectEqual(@as(?u32, 11396), opts.func_filter);

    // A func filter logs that exact function regardless of spill count, and
    // suppresses all others; module filter still gates.
    try std.testing.expect(opts.shouldLog(4, 11396, 0));
    try std.testing.expect(!opts.shouldLog(4, 11397, 9999));
    try std.testing.expect(!opts.shouldLog(0, 11396, 9999));
}

test "SpillMetricOptions.shouldLog: min-spill threshold without a func filter" {
    const opts = SpillMetricOptions{ .enabled = true, .min_spilled_vregs = 10 };
    try std.testing.expect(opts.shouldLog(0, 3, 10));
    try std.testing.expect(opts.shouldLog(0, 3, 11));
    try std.testing.expect(!opts.shouldLog(0, 3, 9));
    // Disabled options never log.
    const off = SpillMetricOptions{ .enabled = false, .min_spilled_vregs = 1 };
    try std.testing.expect(!off.shouldLog(0, 0, 1000));
}

test "frameAttributionOptionsFromEnv: parses output prefix and exact filters" {
    const allocator = std.testing.allocator;
    var env = std.process.Environ.Map.init(allocator);
    defer env.deinit();

    try env.put("ZAMR_AOT_FRAME_ATTRIBUTION", "artifacts/frame");
    try env.put("ZAMR_AOT_FRAME_ATTRIBUTION_MODULE", "4");
    try env.put("ZAMR_AOT_FRAME_ATTRIBUTION_FUNC", "6145");

    const opts = frameAttributionOptionsFromEnv(&env);
    try std.testing.expect(opts.enabled);
    try std.testing.expectEqualStrings("artifacts/frame", opts.output_prefix.?);
    try std.testing.expectEqual(@as(?u32, 4), opts.module_filter);
    try std.testing.expectEqual(@as(?u32, 6145), opts.func_filter);
    try std.testing.expect(opts.shouldEmit(4, 6145));
    try std.testing.expect(!opts.shouldEmit(4, 6146));
    try std.testing.expect(!opts.shouldEmit(3, 6145));
}

test "frameAttributionOptionsFromEnv: false-y or missing prefix disables output" {
    const allocator = std.testing.allocator;
    var env = std.process.Environ.Map.init(allocator);
    defer env.deinit();

    try env.put("ZAMR_AOT_FRAME_ATTRIBUTION_FUNC", "7");
    try std.testing.expect(!frameAttributionOptionsFromEnv(&env).enabled);

    try env.put("ZAMR_AOT_FRAME_ATTRIBUTION", "off");
    try std.testing.expect(!frameAttributionOptionsFromEnv(&env).enabled);
}

test "tailDuplicateSmallJoins: triple predecessor with br terminator — all three duplicated" {
    // b0,b1,b2 each unconditionally br to b3 (sub + br_if to b4 or b5).
    // After duplication, all three predecessors should each contain the
    // sub + br_if; b3 should be unreachable.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b_entry = try func.newBlock();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();
    const b4 = try func.newBlock();
    const b5 = try func.newBlock();
    const v_a = func.newVReg();
    const v_b = func.newVReg();
    const v_cond = func.newVReg();
    const v_join_sub = func.newVReg();

    // Entry sets up the operands and dispatches via br_table-like sequence:
    // we use three different small heads each branching to b3 for simplicity.
    try func.getBlock(b_entry).append(.{ .op = .{ .iconst_32 = 7 }, .dest = v_a });
    try func.getBlock(b_entry).append(.{ .op = .{ .iconst_32 = 3 }, .dest = v_b });
    try func.getBlock(b_entry).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_cond });
    try func.getBlock(b_entry).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b0, .else_block = b1 } } });

    // b0 and b1 both directly br to b3. Also need a third predecessor b2.
    // To keep this realistic we fall through b0 → b3 via br, then add b2
    // as an additional br b3 path from b_entry's else… but br_if can only
    // pick one of two targets. Instead, give b1 a br_if into either b2 or
    // b3, and let b2 also br b3 — so b3 has three predecessors {b0, b1, b2}.
    // Then change b1's terminator to br b3 to satisfy the pass's
    // "all preds are unconditional br" precondition.
    //
    // Simpler structure: route b1 via b2 -> b3 to gather three predecessors.
    // We achieve this by making b1's terminator a `br b2` and b2's a
    // `br b3`, but that yields only one predecessor pointing at b3 from
    // b2. So we re-route: b0 → b3, b1 → b3, and inject a separate br
    // chain that joins via b2 → b3.
    try func.getBlock(b0).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b1).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b2).append(.{ .op = .{ .br = b3 } });

    // Body of b3: small sub + conditional branch to b4/b5.
    try func.getBlock(b3).append(.{ .op = .{ .sub = .{ .lhs = v_a, .rhs = v_b } }, .dest = v_join_sub });
    try func.getBlock(b3).append(.{ .op = .{ .br_if = .{ .cond = v_join_sub, .then_block = b4, .else_block = b5 } } });

    try func.getBlock(b4).append(.{ .op = .{ .ret = v_a } });
    try func.getBlock(b5).append(.{ .op = .{ .ret = v_b } });

    // b2 has no predecessor from the entry CFG in this synthetic test —
    // tailDuplicateSmallJoins works on the predecessor set without
    // requiring full reachability, which mirrors how passes operate over
    // raw IR blocks. The pass should still duplicate b3 into b0, b1, b2.

    const changed = try tailDuplicateSmallJoins(&func, allocator);
    try std.testing.expect(changed);

    // Each of b0, b1, b2 should now end in a cloned sub + br_if (2 insts).
    inline for (.{ b0, b1, b2 }) |pid| {
        const pb = func.getBlock(pid);
        try std.testing.expectEqual(@as(usize, 2), pb.instructions.items.len);
        try std.testing.expect(pb.instructions.items[0].op == .sub);
        try std.testing.expect(pb.instructions.items[1].op == .br_if);
    }

    // The three cloned sub-dests must be pairwise distinct fresh vregs.
    const d0 = func.getBlock(b0).instructions.items[0].dest.?;
    const d1 = func.getBlock(b1).instructions.items[0].dest.?;
    const d2 = func.getBlock(b2).instructions.items[0].dest.?;
    try std.testing.expect(d0 != d1);
    try std.testing.expect(d0 != d2);
    try std.testing.expect(d1 != d2);
    try std.testing.expect(d0 != v_join_sub);

    // b3 is unreachable: zero predecessors in the rebuilt map.
    var preds = try analysis.buildPredecessors(&func, allocator);
    defer preds.deinit();
    if (preds.get(b3)) |p| {
        try std.testing.expectEqual(@as(usize, 0), p.len);
    }
}

test "tailDuplicateSmallJoins: join with `ret` terminator is duplicated" {
    // Two predecessors both br to a small join whose terminator is a
    // single-value ret.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();
    const v_x = func.newVReg();
    const v_y = func.newVReg();
    const v_cond = func.newVReg();
    const v_join = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 100 }, .dest = v_x });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_y });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_cond });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b1).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b2).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b3).append(.{ .op = .{ .add = .{ .lhs = v_x, .rhs = v_y } }, .dest = v_join });
    try func.getBlock(b3).append(.{ .op = .{ .ret = v_join } });

    const changed = try tailDuplicateSmallJoins(&func, allocator);
    try std.testing.expect(changed);

    // Both arms must hold an add + ret of the renamed add dest.
    inline for (.{ b1, b2 }) |pid| {
        const pb = func.getBlock(pid);
        try std.testing.expectEqual(@as(usize, 2), pb.instructions.items.len);
        try std.testing.expect(pb.instructions.items[0].op == .add);
        const fresh = pb.instructions.items[0].dest.?;
        try std.testing.expect(fresh != v_join);
        try std.testing.expectEqual(ir.Inst.Op{ .ret = fresh }, pb.instructions.items[1].op);
    }
}

test "tailDuplicateSmallJoins: oversized join (>4 body inst) is NOT duplicated" {
    // Join block has 5 non-terminator instructions — exceeds the cap.
    // The pass must leave the CFG unchanged.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const cond = func.newVReg();
    const v_a = func.newVReg();
    const v_b = func.newVReg();
    const v_c = func.newVReg();
    const v_d = func.newVReg();
    const v_e = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 10 }, .dest = v0 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 20 }, .dest = v1 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b1).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b2).append(.{ .op = .{ .br = b3 } });
    // 5 instructions before terminator → oversized.
    try func.getBlock(b3).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v_a });
    try func.getBlock(b3).append(.{ .op = .{ .sub = .{ .lhs = v_a, .rhs = v0 } }, .dest = v_b });
    try func.getBlock(b3).append(.{ .op = .{ .add = .{ .lhs = v_b, .rhs = v1 } }, .dest = v_c });
    try func.getBlock(b3).append(.{ .op = .{ .sub = .{ .lhs = v_c, .rhs = v0 } }, .dest = v_d });
    try func.getBlock(b3).append(.{ .op = .{ .add = .{ .lhs = v_d, .rhs = v1 } }, .dest = v_e });
    try func.getBlock(b3).append(.{ .op = .{ .ret = v_e } });

    const before_b1_len = func.getBlock(b1).instructions.items.len;
    const before_b2_len = func.getBlock(b2).instructions.items.len;
    const before_b3_len = func.getBlock(b3).instructions.items.len;

    const changed = try tailDuplicateSmallJoins(&func, allocator);
    try std.testing.expect(!changed);

    try std.testing.expectEqual(before_b1_len, func.getBlock(b1).instructions.items.len);
    try std.testing.expectEqual(before_b2_len, func.getBlock(b2).instructions.items.len);
    try std.testing.expectEqual(before_b3_len, func.getBlock(b3).instructions.items.len);
}

test "tailDuplicateSmallJoins: pred ending in br_if (not br) is NOT duplicated" {
    // b1's terminator is br_if (conditional). The pass requires all preds
    // to end in an unconditional `br B`, so it must refuse the rewrite.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock(); // join
    const b4 = try func.newBlock(); // other br_if target
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const cond1 = func.newVReg();
    const cond2 = func.newVReg();
    const v_join = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 5 }, .dest = v0 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 6 }, .dest = v1 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond1 });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = cond1, .then_block = b1, .else_block = b2 } } });
    // b1 ends in br_if → b3 or b4 (conditional, not unconditional br).
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 0 }, .dest = cond2 });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = cond2, .then_block = b3, .else_block = b4 } } });
    try func.getBlock(b2).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b3).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v_join });
    try func.getBlock(b3).append(.{ .op = .{ .ret = v_join } });
    try func.getBlock(b4).append(.{ .op = .{ .ret = v0 } });

    const before_b1_len = func.getBlock(b1).instructions.items.len;
    const before_b3_len = func.getBlock(b3).instructions.items.len;

    const changed = try tailDuplicateSmallJoins(&func, allocator);
    try std.testing.expect(!changed);
    try std.testing.expectEqual(before_b1_len, func.getBlock(b1).instructions.items.len);
    try std.testing.expectEqual(before_b3_len, func.getBlock(b3).instructions.items.len);
}

test "tailDuplicateSmallJoins: join def with external use is NOT duplicated" {
    // Join b3 defines v_join via add; b4 (successor of b3) reads v_join.
    // After hypothetical duplication, b3 would be unreachable and v_join
    // would have no def for b4's read — SSA violation. The pass must
    // refuse.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();
    const b4 = try func.newBlock();
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const cond = func.newVReg();
    const v_join = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 10 }, .dest = v0 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 20 }, .dest = v1 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b1).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b2).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b3).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v_join });
    try func.getBlock(b3).append(.{ .op = .{ .br = b4 } });
    // b4 reads v_join — an external use of a vreg defined in b3.
    try func.getBlock(b4).append(.{ .op = .{ .ret = v_join } });

    const changed = try tailDuplicateSmallJoins(&func, allocator);
    try std.testing.expect(!changed);
}

// ── #541: Load-aware dominator GVN / CSE tests ──────────────────────────────

test "GVN: cross-block load forwarded from dominator (#541)" {
    // entry: load v_base[0] -> v_dom; br tail
    // tail:  load v_base[0] -> v_tail; ret v_tail
    // GVN must rewrite uses of v_tail to v_dom.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const entry = try func.newBlock();
    const tail = try func.newBlock();
    const v_base = func.newVReg();
    const v_dom = func.newVReg();
    const v_tail = func.newVReg();

    try func.getBlock(entry).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_dom, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .br = tail } });
    try func.getBlock(tail).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_tail, .type = .i32 });
    try func.getBlock(tail).append(.{ .op = .{ .ret = v_tail } });

    const changed = try globalValueNumbering(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expectEqual(@as(usize, 1), func.getBlock(tail).instructions.items.len);
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_dom }, func.getBlock(tail).instructions.items[0].op);
}

test "GVN: unused duplicate does not report changed" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    var block = func.getBlock(block_id);
    const v_dom = func.newVReg();
    const v_unused = func.newVReg();

    try block.append(.{ .op = .{ .iconst_32 = 7 }, .dest = v_dom, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 7 }, .dest = v_unused, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_dom } });

    const changed = try globalValueNumbering(&func, allocator);
    try std.testing.expect(!changed);
    try std.testing.expectEqual(ir.Inst.Op{ .iconst_32 = 7 }, block.instructions.items[1].op);
}

test "GVN: batched aliases canonicalize later expressions" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const block_id = try func.newBlock();
    var block = func.getBlock(block_id);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v_add_a = func.newVReg();
    const v_add_b = func.newVReg();

    try block.append(.{ .op = .{ .iconst_32 = 7 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 7 }, .dest = v1, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v1, .rhs = v1 } }, .dest = v_add_a, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v0 } }, .dest = v_add_b, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v_add_b } });

    const changed = try globalValueNumbering(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expectEqual(ir.Inst.Op{ .add = .{ .lhs = v0, .rhs = v0 } }, block.instructions.items[2].op);
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_add_a }, block.instructions.items[4].op);
}

test "GVN load: unused forwarded load alias does not report changed" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const entry = try func.newBlock();
    const tail = try func.newBlock();
    const v_base = func.newVReg();
    const v_dom = func.newVReg();
    const v_unused = func.newVReg();

    try func.getBlock(entry).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_dom, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .br = tail } });
    try func.getBlock(tail).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_unused, .type = .i32 });
    try func.getBlock(tail).append(.{ .op = .{ .ret = v_dom } });

    const changed = try globalValueNumbering(&func, allocator);
    try std.testing.expect(!changed);
    try std.testing.expectEqual(@as(usize, 2), func.getBlock(tail).instructions.items.len);
    try std.testing.expect(func.getBlock(tail).instructions.items[0].op == .load);
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_dom }, func.getBlock(tail).instructions.items[1].op);
}

test "CSE: diamond — add v0,v1 in both arms hoisted to dominator (#541)" {
    // b0: iconst, iconst, add v0,v1 -> v_dom; br_if cond, b1, b2
    // b1: add v0,v1 -> v_l; br b3
    // b2: add v0,v1 -> v_r; br b3
    // b3: ret v_l  (use of b1's def — should rewrite to v_dom)
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const cond = func.newVReg();
    const v_dom = func.newVReg();
    const v_l = func.newVReg();
    const v_r = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 7 }, .dest = v0 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 11 }, .dest = v1 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond });
    try func.getBlock(b0).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v_dom });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v_l });
    try func.getBlock(b1).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b2).append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v_r });
    try func.getBlock(b2).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b3).append(.{ .op = .{ .ret = v_l } });

    const changed = try commonSubexprElimination(&func, allocator);
    try std.testing.expect(changed);
    // b3's ret must reference v_dom (the dominator's def), NOT v_l/v_r.
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_dom }, func.getBlock(b3).instructions.items[0].op);
}

test "GVN load: sibling-block store does NOT poison dominator-cached load (#541)" {
    // entry: load v_base[0] -> v_dom; br_if cond, left, right
    // left:  store v_base[0]                       (aliasing store in sibling)
    //        ret
    // right: load v_base[0] -> v_right             (must be rewritten to v_dom)
    //        ret v_right
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const entry = try func.newBlock();
    const left = try func.newBlock();
    const right = try func.newBlock();
    const v_base = func.newVReg();
    const cond = func.newVReg();
    const v_dom = func.newVReg();
    const v_store_val = func.newVReg();
    const v_right = func.newVReg();

    try func.getBlock(entry).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_dom, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = left, .else_block = right } } });

    try func.getBlock(left).append(.{ .op = .{ .store = .{ .base = v_base, .offset = 0, .size = 4, .val = v_store_val } }, .type = .i32 });
    try func.getBlock(left).append(.{ .op = .{ .ret = null } });

    try func.getBlock(right).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_right, .type = .i32 });
    try func.getBlock(right).append(.{ .op = .{ .ret = v_right } });

    const changed = try globalValueNumbering(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expectEqual(@as(usize, 1), func.getBlock(right).instructions.items.len);
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_dom }, func.getBlock(right).instructions.items[0].op);
}

test "GVN load: aliasing store on dominator path DOES invalidate (#541)" {
    // entry: load v_base[0] -> v_dom; store v_base[0]; br tail
    // tail:  load v_base[0] -> v_tail; ret v_tail
    // After the dominator-path store, the tail load must NOT be rewritten
    // to v_dom — the store invalidated the cached value.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const entry = try func.newBlock();
    const tail = try func.newBlock();
    const v_base = func.newVReg();
    const v_dom = func.newVReg();
    const v_store_val = func.newVReg();
    const v_tail = func.newVReg();

    try func.getBlock(entry).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_dom, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .store = .{ .base = v_base, .offset = 0, .size = 4, .val = v_store_val } }, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .br = tail } });
    try func.getBlock(tail).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_tail, .type = .i32 });
    try func.getBlock(tail).append(.{ .op = .{ .ret = v_tail } });

    const changed = try globalValueNumbering(&func, allocator);
    try std.testing.expect(!changed);
    // tail's ret still references its own load result, unchanged.
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_tail }, func.getBlock(tail).instructions.items[1].op);
}

test "GVN load: local_set/local_get cross-block forwarding is deliberately suppressed (#541)" {
    // After `lowerPhisToLocals` an SSA phi is encoded as `local_set` at
    // each predecessor and `local_get` at the merge. Forwarding the
    // dominator's slot value across a loop back-edge would erase the
    // iteration update — see GVN's `.local_get, .local_set` branch.
    // This test pins that conservative behaviour: even on a strictly
    // linear chain (no loop), we do NOT rewrite the tail's `local_get`,
    // because the pass cannot cheaply distinguish loop vs non-loop
    // contexts at this point and prefers correctness over cleverness.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const entry = try func.newBlock();
    const tail = try func.newBlock();
    const v_dom = func.newVReg();
    const v_new = func.newVReg();
    const v_tail = func.newVReg();

    try func.getBlock(entry).append(.{ .op = .{ .local_get = 3 }, .dest = v_dom, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .iconst_32 = 99 }, .dest = v_new, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .local_set = .{ .idx = 3, .val = v_new } } });
    try func.getBlock(entry).append(.{ .op = .{ .br = tail } });
    try func.getBlock(tail).append(.{ .op = .{ .local_get = 3 }, .dest = v_tail, .type = .i32 });
    try func.getBlock(tail).append(.{ .op = .{ .ret = v_tail } });

    _ = try globalValueNumbering(&func, allocator);
    // tail's local_get must remain — no rewrite, no removal.
    try std.testing.expect(func.getBlock(tail).instructions.items[0].op == .local_get);
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_tail }, func.getBlock(tail).instructions.items[1].op);
}

test "GVN load: call between dominator-load and dominated-load invalidates (#541)" {
    // entry: load v_base[0] -> v_dom; call f -> v_c; br tail
    // tail:  load v_base[0] -> v_tail; ret v_tail
    // The call is a coarse barrier — tail's load must not be rewritten.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const entry = try func.newBlock();
    const tail = try func.newBlock();
    const v_base = func.newVReg();
    const v_dom = func.newVReg();
    const v_c = func.newVReg();
    const v_tail = func.newVReg();

    try func.getBlock(entry).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_dom, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .call = .{ .func_idx = 0 } }, .dest = v_c, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .br = tail } });
    try func.getBlock(tail).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_tail, .type = .i32 });
    try func.getBlock(tail).append(.{ .op = .{ .ret = v_tail } });

    const changed = try globalValueNumbering(&func, allocator);
    try std.testing.expect(!changed);
}

test "GVN load: call in sibling block invalidates dominator-cached load on merge (#719)" {
    // entry: load v_base[0] -> v_dom; br_if cond, sib, tail
    // sib:   call f -> v_c; br tail
    // tail:  load v_base[0] -> v_tail; ret v_tail
    //
    // `tail` has two predecessors: `entry` (br_if's else) and `sib` (br).
    // idom(tail) = entry. The execution path entry → sib → tail crosses
    // a barrier (call), so tail's load must NOT be rewritten to v_dom.
    //
    // Regression test for the dominator-DFS soundness bug found via
    // #719's keyvault tcgc trap: GVN visits dominator-tree children in
    // block-id order via a stack, so the higher-id child (`tail`) was
    // popped and processed BEFORE its lower-id sibling (`sib`) with the
    // barrier had a chance to call `clearAll`. Result: tail unsoundly
    // forwarded the pre-barrier value v_dom.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const entry = try func.newBlock();
    const sib = try func.newBlock();
    const tail = try func.newBlock();
    try func.getBlock(sib).addPredecessor(entry);
    try func.getBlock(tail).addPredecessor(entry);
    try func.getBlock(tail).addPredecessor(sib);

    const v_base = func.newVReg();
    const cond = func.newVReg();
    const v_dom = func.newVReg();
    const v_c = func.newVReg();
    const v_tail = func.newVReg();

    try func.getBlock(entry).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_base, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .iconst_32 = 1 }, .dest = cond, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_dom, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = sib, .else_block = tail } } });

    try func.getBlock(sib).append(.{ .op = .{ .call = .{ .func_idx = 0 } }, .dest = v_c, .type = .i32 });
    try func.getBlock(sib).append(.{ .op = .{ .br = tail } });

    try func.getBlock(tail).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_tail, .type = .i32 });
    try func.getBlock(tail).append(.{ .op = .{ .ret = v_tail } });

    _ = try globalValueNumbering(&func, allocator);
    try verifier.verifyFunction(&func, 0, .paranoid, allocator);
    // tail's ret must still reference v_tail — the load must survive.
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_tail }, func.getBlock(tail).instructions.items[1].op);
    // tail's first instruction must still be the load itself.
    try std.testing.expect(func.getBlock(tail).instructions.items[0].op == .load);
}

test "CSE load: call in sibling block invalidates dominator-cached load on merge (#719)" {
    // Same shape as the GVN counterpart above — also covers
    // `commonSubexprElimination` since CSE uses the same
    // `LoadFrameStack` + dom-DFS structure.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const entry = try func.newBlock();
    const sib = try func.newBlock();
    const tail = try func.newBlock();
    const v_base = func.newVReg();
    const cond = func.newVReg();
    const v_dom = func.newVReg();
    const v_c = func.newVReg();
    const v_tail = func.newVReg();

    try func.getBlock(entry).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_dom, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = sib, .else_block = tail } } });

    try func.getBlock(sib).append(.{ .op = .{ .call = .{ .func_idx = 0 } }, .dest = v_c, .type = .i32 });
    try func.getBlock(sib).append(.{ .op = .{ .br = tail } });

    try func.getBlock(tail).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_tail, .type = .i32 });
    try func.getBlock(tail).append(.{ .op = .{ .ret = v_tail } });

    _ = try commonSubexprElimination(&func, allocator);
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_tail }, func.getBlock(tail).instructions.items[1].op);
    try std.testing.expect(func.getBlock(tail).instructions.items[0].op == .load);
}

test "GVN load (cell C): call AFTER load in same block prevents fusion of later load (#734)" {
    // entry: load p[0]; call barrier; load p[0]; ret second load.
    // The pre-barrier load survives, and the post-barrier load is not fused.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const entry = try func.newBlock();
    const v_base = func.newVReg();
    const v_first = func.newVReg();
    const v_call = func.newVReg();
    const v_second = func.newVReg();

    try func.getBlock(entry).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_first, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .call = .{ .func_idx = 0 } }, .dest = v_call, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_second, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .ret = v_second } });

    const changed = try globalValueNumbering(&func, allocator);
    try std.testing.expect(!changed);
    const block = func.getBlock(entry);
    try std.testing.expectEqual(@as(usize, 4), block.instructions.items.len);
    try std.testing.expect(block.instructions.items[0].op == .load);
    try std.testing.expect(block.instructions.items[2].op == .load);
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_second }, block.instructions.items[3].op);
}

test "GVN load (cell F): call in sibling SUBTREE invalidates merge forwarding (#719,#734)" {
    // entry branches directly to tail or to a sibling subtree containing a call.
    // The merge load is reachable through that deeper barrier subtree.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const entry = try func.newBlock();
    const sib_top = try func.newBlock();
    const sib_call = try func.newBlock();
    const tail = try func.newBlock();
    const v_base = func.newVReg();
    const cond = func.newVReg();
    const v_dom = func.newVReg();
    const v_call = func.newVReg();
    const v_tail = func.newVReg();

    try func.getBlock(entry).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_dom, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = sib_top, .else_block = tail } } });
    try func.getBlock(sib_top).append(.{ .op = .{ .br = sib_call } });
    try func.getBlock(sib_call).append(.{ .op = .{ .call = .{ .func_idx = 0 } }, .dest = v_call, .type = .i32 });
    try func.getBlock(sib_call).append(.{ .op = .{ .br = tail } });
    try func.getBlock(tail).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_tail, .type = .i32 });
    try func.getBlock(tail).append(.{ .op = .{ .ret = v_tail } });

    _ = try globalValueNumbering(&func, allocator);
    try std.testing.expectEqual(@as(usize, 2), func.getBlock(tail).instructions.items.len);
    try std.testing.expect(func.getBlock(tail).instructions.items[0].op == .load);
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_tail }, func.getBlock(tail).instructions.items[1].op);
}

test "GVN load (cell G): call on loop back-edge invalidates dominated body forwarding (#734)" {
    // entry loads, header may take a call-bearing latch back-edge, then body loads.
    // The body load is reachable after the back-edge barrier and must survive.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const entry = try func.newBlock();
    const header = try func.newBlock();
    const latch = try func.newBlock();
    const body = try func.newBlock();
    const v_base = func.newVReg();
    const cond = func.newVReg();
    const v_dom = func.newVReg();
    const v_call = func.newVReg();
    const v_body = func.newVReg();

    try func.getBlock(entry).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_dom, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .br = header } });
    try func.getBlock(header).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = latch, .else_block = body } } });
    try func.getBlock(latch).append(.{ .op = .{ .call = .{ .func_idx = 0 } }, .dest = v_call, .type = .i32 });
    try func.getBlock(latch).append(.{ .op = .{ .br = header } });
    try func.getBlock(body).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_body, .type = .i32 });
    try func.getBlock(body).append(.{ .op = .{ .ret = v_body } });

    _ = try globalValueNumbering(&func, allocator);
    try std.testing.expectEqual(@as(usize, 2), func.getBlock(body).instructions.items.len);
    try std.testing.expect(func.getBlock(body).instructions.items[0].op == .load);
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_body }, func.getBlock(body).instructions.items[1].op);
}

test "GVN load (cell H): barrier in then and store in else leave merge load unfused (#734)" {
    // entry branches to a call in then or an aliasing store in else, then merges.
    // The merge load is reachable through the barrier branch and must survive.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const entry = try func.newBlock();
    const then_blk = try func.newBlock();
    const else_blk = try func.newBlock();
    const merge = try func.newBlock();
    const v_base = func.newVReg();
    const cond = func.newVReg();
    const v_dom = func.newVReg();
    const v_call = func.newVReg();
    const v_store_val = func.newVReg();
    const v_merge = func.newVReg();

    try func.getBlock(entry).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_dom, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = then_blk, .else_block = else_blk } } });
    try func.getBlock(then_blk).append(.{ .op = .{ .call = .{ .func_idx = 0 } }, .dest = v_call, .type = .i32 });
    try func.getBlock(then_blk).append(.{ .op = .{ .br = merge } });
    try func.getBlock(else_blk).append(.{ .op = .{ .store = .{ .base = v_base, .offset = 0, .size = 4, .val = v_store_val } }, .type = .i32 });
    try func.getBlock(else_blk).append(.{ .op = .{ .br = merge } });
    try func.getBlock(merge).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_merge, .type = .i32 });
    try func.getBlock(merge).append(.{ .op = .{ .ret = v_merge } });

    _ = try globalValueNumbering(&func, allocator);
    try std.testing.expectEqual(@as(usize, 2), func.getBlock(merge).instructions.items.len);
    try std.testing.expect(func.getBlock(merge).instructions.items[0].op == .load);
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_merge }, func.getBlock(merge).instructions.items[1].op);
}

test "CSE load (cell C): call AFTER load in same block prevents fusion of later load (#734)" {
    // entry: load p[0]; call barrier; load p[0]; ret second load.
    // The pre-barrier load survives, and the post-barrier load is not fused.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const entry = try func.newBlock();
    const v_base = func.newVReg();
    const v_first = func.newVReg();
    const v_call = func.newVReg();
    const v_second = func.newVReg();

    try func.getBlock(entry).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_first, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .call = .{ .func_idx = 0 } }, .dest = v_call, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_second, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .ret = v_second } });

    const changed = try commonSubexprElimination(&func, allocator);
    try std.testing.expect(!changed);
    const block = func.getBlock(entry);
    try std.testing.expectEqual(@as(usize, 4), block.instructions.items.len);
    try std.testing.expect(block.instructions.items[0].op == .load);
    try std.testing.expect(block.instructions.items[2].op == .load);
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_second }, block.instructions.items[3].op);
}

test "CSE load (cell F): call in sibling SUBTREE invalidates merge forwarding (#719,#734)" {
    // entry branches directly to tail or to a sibling subtree containing a call.
    // The merge load is reachable through that deeper barrier subtree.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const entry = try func.newBlock();
    const sib_top = try func.newBlock();
    const sib_call = try func.newBlock();
    const tail = try func.newBlock();
    const v_base = func.newVReg();
    const cond = func.newVReg();
    const v_dom = func.newVReg();
    const v_call = func.newVReg();
    const v_tail = func.newVReg();

    try func.getBlock(entry).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_dom, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = sib_top, .else_block = tail } } });
    try func.getBlock(sib_top).append(.{ .op = .{ .br = sib_call } });
    try func.getBlock(sib_call).append(.{ .op = .{ .call = .{ .func_idx = 0 } }, .dest = v_call, .type = .i32 });
    try func.getBlock(sib_call).append(.{ .op = .{ .br = tail } });
    try func.getBlock(tail).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_tail, .type = .i32 });
    try func.getBlock(tail).append(.{ .op = .{ .ret = v_tail } });

    _ = try commonSubexprElimination(&func, allocator);
    try std.testing.expectEqual(@as(usize, 2), func.getBlock(tail).instructions.items.len);
    try std.testing.expect(func.getBlock(tail).instructions.items[0].op == .load);
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_tail }, func.getBlock(tail).instructions.items[1].op);
}

test "CSE load (cell G): call on loop back-edge invalidates dominated body forwarding (#734)" {
    // entry loads, header may take a call-bearing latch back-edge, then body loads.
    // The body load is reachable after the back-edge barrier and must survive.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const entry = try func.newBlock();
    const header = try func.newBlock();
    const latch = try func.newBlock();
    const body = try func.newBlock();
    const v_base = func.newVReg();
    const cond = func.newVReg();
    const v_dom = func.newVReg();
    const v_call = func.newVReg();
    const v_body = func.newVReg();

    try func.getBlock(entry).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_dom, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .br = header } });
    try func.getBlock(header).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = latch, .else_block = body } } });
    try func.getBlock(latch).append(.{ .op = .{ .call = .{ .func_idx = 0 } }, .dest = v_call, .type = .i32 });
    try func.getBlock(latch).append(.{ .op = .{ .br = header } });
    try func.getBlock(body).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_body, .type = .i32 });
    try func.getBlock(body).append(.{ .op = .{ .ret = v_body } });

    _ = try commonSubexprElimination(&func, allocator);
    try std.testing.expectEqual(@as(usize, 2), func.getBlock(body).instructions.items.len);
    try std.testing.expect(func.getBlock(body).instructions.items[0].op == .load);
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_body }, func.getBlock(body).instructions.items[1].op);
}

test "CSE load (cell H): barrier in then and store in else leave merge load unfused (#734)" {
    // entry branches to a call in then or an aliasing store in else, then merges.
    // The merge load is reachable through the barrier branch and must survive.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const entry = try func.newBlock();
    const then_blk = try func.newBlock();
    const else_blk = try func.newBlock();
    const merge = try func.newBlock();
    const v_base = func.newVReg();
    const cond = func.newVReg();
    const v_dom = func.newVReg();
    const v_call = func.newVReg();
    const v_store_val = func.newVReg();
    const v_merge = func.newVReg();

    try func.getBlock(entry).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_dom, .type = .i32 });
    try func.getBlock(entry).append(.{ .op = .{ .br_if = .{ .cond = cond, .then_block = then_blk, .else_block = else_blk } } });
    try func.getBlock(then_blk).append(.{ .op = .{ .call = .{ .func_idx = 0 } }, .dest = v_call, .type = .i32 });
    try func.getBlock(then_blk).append(.{ .op = .{ .br = merge } });
    try func.getBlock(else_blk).append(.{ .op = .{ .store = .{ .base = v_base, .offset = 0, .size = 4, .val = v_store_val } }, .type = .i32 });
    try func.getBlock(else_blk).append(.{ .op = .{ .br = merge } });
    try func.getBlock(merge).append(.{ .op = .{ .load = .{ .base = v_base, .offset = 0, .size = 4 } }, .dest = v_merge, .type = .i32 });
    try func.getBlock(merge).append(.{ .op = .{ .ret = v_merge } });

    _ = try commonSubexprElimination(&func, allocator);
    try std.testing.expectEqual(@as(usize, 2), func.getBlock(merge).instructions.items.len);
    try std.testing.expect(func.getBlock(merge).instructions.items[0].op == .load);
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_merge }, func.getBlock(merge).instructions.items[1].op);
}

test "coalescePhiLocalsToParallelCopy: rescues lost-copy hazard via sibling phi forwarding" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 1, 1, 2);
    defer func.deinit();
    func.phi_synth_local_start = 0;
    func.phi_synth_local_end = 2;

    const b_entry = try func.newBlock();
    const b_loop = try func.newBlock();
    const b_exit = try func.newBlock();

    const v_init = func.newVReg();
    const v_zero = func.newVReg();
    const v_list = func.newVReg();
    const v_prev = func.newVReg();
    const v_next = func.newVReg();

    try func.getBlock(b_entry).append(.{ .op = .{ .iconst_32 = 16 }, .dest = v_init, .type = .i32 });
    try func.getBlock(b_entry).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_zero, .type = .i32 });
    try func.getBlock(b_entry).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_init } } });
    try func.getBlock(b_entry).append(.{ .op = .{ .local_set = .{ .idx = 1, .val = v_zero } } });
    try func.getBlock(b_entry).append(.{ .op = .{ .br = b_loop } });

    try func.getBlock(b_loop).append(.{ .op = .{ .local_get = 0 }, .dest = v_list, .type = .i32 });
    try func.getBlock(b_loop).append(.{ .op = .{ .local_get = 1 }, .dest = v_prev, .type = .i32 });
    try func.getBlock(b_loop).append(.{ .op = .{ .load = .{ .base = v_list, .offset = 0, .size = 4 } }, .dest = v_next, .type = .i32 });
    try func.getBlock(b_loop).append(.{ .op = .{ .store = .{ .base = v_list, .val = v_prev, .offset = 0, .size = 4 } } });
    try func.getBlock(b_loop).append(.{ .op = .{ .local_set = .{ .idx = 1, .val = v_list } } });
    try func.getBlock(b_loop).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_next } } });
    try func.getBlock(b_loop).append(.{ .op = .{ .br_if = .{ .cond = v_next, .then_block = b_loop, .else_block = b_exit } } });

    try func.getBlock(b_exit).append(.{ .op = .{ .ret = v_list } });

    try std.testing.expect(try coalescePhiLocalsToParallelCopy(&func, .x86_64, allocator));
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_prev }, func.getBlock(b_exit).instructions.items[0].op);

    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            try std.testing.expect(inst.op != .local_get);
            try std.testing.expect(inst.op != .local_set);
        }
    }
}

test "blocksWithAllPhisSet: every predecessor sets every eligible phi" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 2);
    defer func.deinit();
    for (0..4) |_| _ = try func.newBlock();
    try func.getBlock(0).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = 0 } } });
    try func.getBlock(0).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = 0 } } });
    try func.getBlock(0).append(.{ .op = .{ .br_if = .{ .cond = 0, .then_block = 1, .else_block = 2 } } });
    try func.getBlock(1).append(.{ .op = .{ .local_set = .{ .idx = 1, .val = 0 } } });
    try func.getBlock(1).append(.{ .op = .{ .br = 2 } });
    try func.getBlock(2).append(.{ .op = .{ .ret = null } });
    // A block that does not lead to 2.
    try func.getBlock(3).append(.{ .op = .{ .local_set = .{ .idx = 1, .val = 0 } } });
    try func.getBlock(3).append(.{ .op = .{ .ret = null } });
    var preds = try analysis.buildPredecessors(&func, allocator);
    defer preds.deinit();
    const phi: SynthPhiSlotInfo = .{ .join_block = 2, .get_inst_idx = 0, .dest = 0, .ty = .i32, .seen_count = 1, .eligible = true };
    var info: [2]SynthPhiSlotInfo = @splat(phi);

    const some_missing = try blocksWithAllPhisSet(&func, &preds, &info, 0, allocator);
    defer allocator.free(some_missing);
    try std.testing.expectEqualSlices(bool, &.{ false, true, false, false }, some_missing);

    try func.getBlock(1).instructions.insert(allocator, 0, .{ .op = .{ .local_set = .{ .idx = 0, .val = 0 } } });
    info[1].eligible = false;
    const all_set = try blocksWithAllPhisSet(&func, &preds, &info, 0, allocator);
    defer allocator.free(all_set);
    try std.testing.expectEqualSlices(bool, &.{ false, true, true, false }, all_set);
}

test "coalescePhiLocalsToParallelCopy: splits loop-exit critical edge for exit parallel_copy" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 2);
    defer func.deinit();
    func.phi_synth_local_start = 0;
    func.phi_synth_local_end = 2;

    const b_entry = try func.newBlock();
    const b_header = try func.newBlock();
    const b_latch = try func.newBlock();
    const b_exit = try func.newBlock();

    const v_head = func.newVReg();
    const v_target = func.newVReg();
    const v_zero = func.newVReg();
    const v_curr = func.newVReg();
    const v_found = func.newVReg();
    const v_next = func.newVReg();
    const v_res = func.newVReg();

    try func.getBlock(b_entry).append(.{ .op = .{ .iconst_32 = 32 }, .dest = v_head, .type = .i32 });
    try func.getBlock(b_entry).append(.{ .op = .{ .iconst_32 = 64 }, .dest = v_target, .type = .i32 });
    try func.getBlock(b_entry).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_zero, .type = .i32 });
    try func.getBlock(b_entry).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_head } } });
    try func.getBlock(b_entry).append(.{ .op = .{ .br = b_header } });

    try func.getBlock(b_header).append(.{ .op = .{ .local_get = 0 }, .dest = v_curr, .type = .i32 });
    try func.getBlock(b_header).append(.{ .op = .{ .eq = .{ .lhs = v_curr, .rhs = v_target } }, .dest = v_found, .type = .i32 });
    try func.getBlock(b_header).append(.{ .op = .{ .local_set = .{ .idx = 1, .val = v_curr } } });
    try func.getBlock(b_header).append(.{ .op = .{ .br_if = .{ .cond = v_found, .then_block = b_exit, .else_block = b_latch } } });

    try func.getBlock(b_latch).append(.{ .op = .{ .load = .{ .base = v_curr, .offset = 0, .size = 4 } }, .dest = v_next, .type = .i32 });
    try func.getBlock(b_latch).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_next } } });
    try func.getBlock(b_latch).append(.{ .op = .{ .local_set = .{ .idx = 1, .val = v_zero } } });
    try func.getBlock(b_latch).append(.{ .op = .{ .br_if = .{ .cond = v_next, .then_block = b_header, .else_block = b_exit } } });

    try func.getBlock(b_exit).append(.{ .op = .{ .local_get = 1 }, .dest = v_res, .type = .i32 });
    try func.getBlock(b_exit).append(.{ .op = .{ .ret = v_res } });

    try std.testing.expect(try coalescePhiLocalsToParallelCopy(&func, .x86_64, allocator));

    for (func.getBlock(b_header).instructions.items) |inst| {
        try std.testing.expect(inst.op != .parallel_copy);
    }
    const header_term = func.getBlock(b_header).instructions.items[func.getBlock(b_header).instructions.items.len - 1];
    try std.testing.expect(header_term.op == .br_if);
    const tramp_bid = header_term.op.br_if.then_block;
    try std.testing.expect(tramp_bid != b_exit);
    try std.testing.expectEqual(@as(usize, 2), func.getBlock(tramp_bid).instructions.items.len);
    try std.testing.expect(func.getBlock(tramp_bid).instructions.items[0].op == .parallel_copy);
    try std.testing.expectEqual(ir.Inst.Op{ .br = b_exit }, func.getBlock(tramp_bid).instructions.items[1].op);
}

test "coalescePhiLocalsToParallelCopy: rescues nested inner-loop lost-copy hazard via dominance bound" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 2);
    defer func.deinit();
    func.phi_synth_local_start = 0;
    func.phi_synth_local_end = 2;

    const b_entry = try func.newBlock();
    const b_outer_hdr = try func.newBlock();
    const b_pre_inner = try func.newBlock();
    const b_inner_loop = try func.newBlock();
    const b_after_inner = try func.newBlock();
    const b_inner_exit = try func.newBlock();
    const b_ret = try func.newBlock();

    const v_init = func.newVReg();
    const v_zero = func.newVReg();
    const v_list = func.newVReg();
    const v_prev = func.newVReg();
    const v_next = func.newVReg();

    try func.getBlock(b_entry).append(.{ .op = .{ .iconst_32 = 16 }, .dest = v_init, .type = .i32 });
    try func.getBlock(b_entry).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_zero, .type = .i32 });
    try func.getBlock(b_entry).append(.{ .op = .{ .br = b_outer_hdr } });

    try func.getBlock(b_outer_hdr).append(.{ .op = .{ .br_if = .{ .cond = v_init, .then_block = b_pre_inner, .else_block = b_after_inner } } });

    try func.getBlock(b_pre_inner).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_init } } });
    try func.getBlock(b_pre_inner).append(.{ .op = .{ .local_set = .{ .idx = 1, .val = v_zero } } });
    try func.getBlock(b_pre_inner).append(.{ .op = .{ .br = b_inner_loop } });

    try func.getBlock(b_inner_loop).append(.{ .op = .{ .local_get = 0 }, .dest = v_list, .type = .i32 });
    try func.getBlock(b_inner_loop).append(.{ .op = .{ .local_get = 1 }, .dest = v_prev, .type = .i32 });
    try func.getBlock(b_inner_loop).append(.{ .op = .{ .load = .{ .base = v_list, .offset = 0, .size = 4 } }, .dest = v_next, .type = .i32 });
    try func.getBlock(b_inner_loop).append(.{ .op = .{ .store = .{ .base = v_list, .val = v_prev, .offset = 0, .size = 4 } } });
    try func.getBlock(b_inner_loop).append(.{ .op = .{ .local_set = .{ .idx = 1, .val = v_list } } });
    try func.getBlock(b_inner_loop).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_next } } });
    try func.getBlock(b_inner_loop).append(.{ .op = .{ .br_if = .{ .cond = v_next, .then_block = b_inner_loop, .else_block = b_inner_exit } } });

    try func.getBlock(b_inner_exit).append(.{ .op = .{ .store = .{ .base = v_zero, .val = v_list, .offset = 0, .size = 4 } } });
    try func.getBlock(b_inner_exit).append(.{ .op = .{ .br = b_after_inner } });

    try func.getBlock(b_after_inner).append(.{ .op = .{ .br_if = .{ .cond = v_zero, .then_block = b_outer_hdr, .else_block = b_ret } } });

    try func.getBlock(b_ret).append(.{ .op = .{ .ret = v_zero } });

    try std.testing.expect(try coalescePhiLocalsToParallelCopy(&func, .x86_64, allocator));
    try std.testing.expectEqual(v_prev, func.getBlock(b_inner_exit).instructions.items[0].op.store.val);

    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            try std.testing.expect(inst.op != .local_get);
            try std.testing.expect(inst.op != .local_set);
        }
    }
}

test "coalescePhiLocalsToParallelCopy: v128 loop variables leave the frame on x86_64 only" {
    const allocator = std.testing.allocator;
    for ([_]TargetArch{ .x86_64, .aarch64 }) |target| {
        var func = ir.IrFunction.init(allocator, 0, 1, 1);
        defer func.deinit();
        func.phi_synth_local_start = 0;
        func.phi_synth_local_end = 1;
        const entry = try func.newBlock();
        const loop = try func.newBlock();
        const exit = try func.newBlock();
        const init = func.newVReg();
        const phi = func.newVReg();
        const next = func.newVReg();
        const more = func.newVReg();
        try func.getBlock(entry).append(.{ .op = .{ .v128_const = 1 }, .dest = init, .type = .v128 });
        try func.getBlock(entry).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = init } } });
        try func.getBlock(entry).append(.{ .op = .{ .br = loop } });
        try func.getBlock(loop).append(.{ .op = .{ .local_get = 0 }, .dest = phi, .type = .v128 });
        try func.getBlock(loop).append(.{ .op = .{ .i32x4_binop = .{ .op = .add, .lhs = phi, .rhs = phi } }, .dest = next, .type = .v128 });
        try func.getBlock(loop).append(.{ .op = .{ .v128_any_true = next }, .dest = more, .type = .i32 });
        try func.getBlock(loop).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = next } } });
        try func.getBlock(loop).append(.{ .op = .{ .br_if = .{ .cond = more, .then_block = loop, .else_block = exit } } });
        try func.getBlock(exit).append(.{ .op = .{ .ret = next }, .type = .v128 });

        try applyFunctionPostOptCodegenLowering(&func, target, allocator);
        const insts = func.getBlock(loop).instructions.items;
        const before_branch = insts[insts.len - 2].op;
        if (target == .aarch64) {
            try std.testing.expectEqual(next, before_branch.local_set.val);
            continue;
        }
        try std.testing.expectEqualSlices(ir.Inst.ParallelCopy, &.{.{ .dst = phi, .src = next, .ty = .v128 }}, before_branch.parallel_copy);
        // The exit reads the variable, so that `next` dies at the copy.
        try std.testing.expectEqual(ir.Inst.Op{ .ret = phi }, func.getBlock(exit).instructions.items[0].op);
    }
}

test "algebraicSimplify: eliminates redundant bitwise-and over phi local of load8_u" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 1);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();

    const v_addr = func.newVReg();
    const v_ld = func.newVReg();
    const v_get = func.newVReg();
    const v_mask = func.newVReg();
    const v_and = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 0 }, .dest = v_addr, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .load = .{ .base = v_addr, .offset = 0, .size = 1, .sign_extend = false } }, .dest = v_ld, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_ld } } });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });

    try func.getBlock(b1).append(.{ .op = .{ .local_get = 0 }, .dest = v_get, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 0xFF }, .dest = v_mask, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .@"and" = .{ .lhs = v_get, .rhs = v_mask } }, .dest = v_and, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .ret = v_and } });

    try std.testing.expect(try algebraicSimplify(&func, allocator));
    try std.testing.expectEqual(ir.Inst.Op{ .ret = v_get }, func.getBlock(b1).instructions.items[3].op);
}

test "foldInverseCompareEqz and foldBranchOnEqz: xor folds to eq/ne" {
    const allocator = std.testing.allocator;
    {
        var func = ir.IrFunction.init(allocator, 0, 1, 0);
        defer func.deinit();
        const b0 = try func.newBlock();
        const v0 = func.newVReg();
        const v1 = func.newVReg();
        const v_xor = func.newVReg();
        const v_eqz = func.newVReg();
        try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0, .type = .i32 });
        try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 2 }, .dest = v1, .type = .i32 });
        try func.getBlock(b0).append(.{ .op = .{ .xor = .{ .lhs = v0, .rhs = v1 } }, .dest = v_xor, .type = .i32 });
        try func.getBlock(b0).append(.{ .op = .{ .eqz = v_eqz }, .dest = v_eqz, .type = .i32 });
        func.getBlock(b0).instructions.items[3].op = .{ .eqz = v_xor };
        try func.getBlock(b0).append(.{ .op = .{ .ret = v_eqz } });

        try std.testing.expect(try foldInverseCompareEqz(&func, allocator));
        try std.testing.expect(func.getBlock(b0).instructions.items[3].op == .eq);
    }
    {
        var func = ir.IrFunction.init(allocator, 0, 0, 0);
        defer func.deinit();
        const b0 = try func.newBlock();
        const b1 = try func.newBlock();
        const b2 = try func.newBlock();
        const v0 = func.newVReg();
        const v1 = func.newVReg();
        const v_xor = func.newVReg();
        try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0, .type = .i32 });
        try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 2 }, .dest = v1, .type = .i32 });
        try func.getBlock(b0).append(.{ .op = .{ .xor = .{ .lhs = v0, .rhs = v1 } }, .dest = v_xor, .type = .i32 });
        try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = v_xor, .then_block = b1, .else_block = b2 } } });
        try func.getBlock(b1).append(.{ .op = .{ .ret = null } });
        try func.getBlock(b2).append(.{ .op = .{ .ret = null } });

        try std.testing.expect(try foldBranchOnEqz(&func, allocator));
        try std.testing.expect(func.getBlock(b0).instructions.items[2].op == .ne);
    }
}

test "promoteLocalsToSSA: pruned SSA omits phis at join blocks where local is not live-in" {
    const allocator = std.testing.allocator;
    const local_types = try allocator.dupe(ir.IrType, &.{ .i32, .i32 });
    var func = ir.IrFunction.init(allocator, 0, 1, 2);
    func.local_types = local_types;
    defer func.deinit();

    // Diamond CFG: b0 -> b1 | b2 -> b3.
    // Local 0 is set in b1 and read in b3 (live-in at b3 -> gets a phi).
    // Local 1 is set in b1 and NEVER read in b3 (dead at b3 -> pruned, no phi).
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();

    const v_cond = func.newVReg();
    const v_val0 = func.newVReg();
    const v_val1 = func.newVReg();
    const v_ret = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_cond, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b1, .else_block = b2 } } });

    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 42 }, .dest = v_val0, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_val0 } } });
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 99 }, .dest = v_val1, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .local_set = .{ .idx = 1, .val = v_val1 } } });
    try func.getBlock(b1).append(.{ .op = .{ .br = b3 } });

    try func.getBlock(b2).append(.{ .op = .{ .br = b3 } });

    try func.getBlock(b3).append(.{ .op = .{ .local_get = 0 }, .dest = v_ret, .type = .i32 });
    try func.getBlock(b3).append(.{ .op = .{ .ret = v_ret } });

    try std.testing.expect(try promoteLocalsToSSA(&func, allocator));

    var phi_count: usize = 0;
    for (func.getBlock(b3).instructions.items) |inst| {
        if (inst.op == .phi) phi_count += 1;
    }
    try std.testing.expectEqual(@as(usize, 1), phi_count);
}

test "promoteLocalsToSSA: inserts entry local_get in ascending local index order" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 2, 1, 2);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const v_p0 = func.newVReg();
    const v_p1 = func.newVReg();
    const v_sum = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .local_get = 0 }, .dest = v_p0, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = v_p0, .then_block = b1, .else_block = b2 } } });

    try func.getBlock(b1).append(.{ .op = .{ .local_get = 1 }, .dest = v_p1, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v_p1 } } });
    try func.getBlock(b1).append(.{ .op = .{ .br = b2 } });

    try func.getBlock(b2).append(.{ .op = .{ .local_get = 0 }, .dest = v_sum, .type = .i32 });
    try func.getBlock(b2).append(.{ .op = .{ .ret = v_sum } });

    try std.testing.expect(try promoteLocalsToSSA(&func, allocator));
    try std.testing.expectEqual(ir.Inst.Op{ .local_get = 0 }, func.getBlock(b0).instructions.items[0].op);
    try std.testing.expectEqual(ir.Inst.Op{ .local_get = 1 }, func.getBlock(b0).instructions.items[1].op);
}

test "sinkSingleUseAluToParallelCopy: sinks single-use pure ALU producer into single-pred block" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const b_entry = try func.newBlock();
    const b_pred = try func.newBlock();
    const b_latch = try func.newBlock();
    const b_exit = try func.newBlock();

    const v_ptr = func.newVReg();
    const v_one = func.newVReg();
    const v_next = func.newVReg();
    const v_val = func.newVReg();

    try func.getBlock(b_entry).append(.{ .op = .{ .iconst_32 = 100 }, .dest = v_ptr, .type = .i32 });
    try func.getBlock(b_entry).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_one, .type = .i32 });
    try func.getBlock(b_entry).append(.{ .op = .{ .br = b_pred } });

    try func.getBlock(b_pred).append(.{ .op = .{ .add = .{ .lhs = v_ptr, .rhs = v_one } }, .dest = v_next, .type = .i32 });
    try func.getBlock(b_pred).append(.{ .op = .{ .br_if = .{ .cond = v_ptr, .then_block = b_latch, .else_block = b_exit } } });

    const pairs = try allocator.alloc(ir.Inst.ParallelCopy, 1);
    pairs[0] = .{ .dst = v_ptr, .src = v_next, .ty = .i32 };
    try func.getBlock(b_latch).append(.{ .op = .{ .load = .{ .base = v_ptr, .offset = 0, .size = 1 } }, .dest = v_val, .type = .i32 });
    try func.getBlock(b_latch).append(.{ .op = .{ .parallel_copy = pairs } });
    try func.getBlock(b_latch).append(.{ .op = .{ .br = b_pred } });

    try func.getBlock(b_exit).append(.{ .op = .{ .ret = v_ptr } });

    try sinkSingleUseAluToParallelCopy(&func, allocator);
    // v_next = add(v_ptr, v_one) should be removed from b_pred and sunk into b_latch right before parallel_copy (after load).
    try std.testing.expectEqual(@as(usize, 1), func.getBlock(b_pred).instructions.items.len);
    try std.testing.expect(func.getBlock(b_latch).instructions.items[0].op == .load);
    try std.testing.expect(func.getBlock(b_latch).instructions.items[1].op == .add);
    try std.testing.expectEqual(@as(?ir.VReg, v_next), func.getBlock(b_latch).instructions.items[1].dest);
    try std.testing.expect(func.getBlock(b_latch).instructions.items[2].op == .parallel_copy);
}

fn buildSynthPhiTestFunc(allocator: std.mem.Allocator) !ir.IrFunction {
    var func = ir.IrFunction.init(allocator, 0, 1, 1);
    errdefer func.deinit();
    func.local_count = 2;
    func.phi_synth_local_start = 1;
    func.phi_synth_local_end = 2;

    const b_entry = try func.newBlock();
    const b_then = try func.newBlock();
    const b_else = try func.newBlock();
    const b_join = try func.newBlock();

    const v_cond = func.newVReg();
    const v_a = func.newVReg();
    const v_b = func.newVReg();
    const v_phi = func.newVReg();

    try func.getBlock(b_entry).append(.{ .op = .{ .local_get = 0 }, .dest = v_cond, .type = .i32 });
    try func.getBlock(b_entry).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b_then, .else_block = b_else } } });

    try func.getBlock(b_then).append(.{ .op = .{ .iconst_32 = 11 }, .dest = v_a, .type = .i32 });
    try func.getBlock(b_then).append(.{ .op = .{ .local_set = .{ .idx = 1, .val = v_a } } });
    try func.getBlock(b_then).append(.{ .op = .{ .br = b_join } });

    try func.getBlock(b_else).append(.{ .op = .{ .iconst_32 = 22 }, .dest = v_b, .type = .i32 });
    try func.getBlock(b_else).append(.{ .op = .{ .local_set = .{ .idx = 1, .val = v_b } } });
    try func.getBlock(b_else).append(.{ .op = .{ .br = b_join } });

    try func.getBlock(b_join).append(.{ .op = .{ .local_get = 1 }, .dest = v_phi, .type = .i32 });
    try func.getBlock(b_join).append(.{ .op = .{ .ret = v_phi } });
    return func;
}

fn testFuncHasParallelCopy(func: *const ir.IrFunction) bool {
    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            if (inst.op == .parallel_copy) return true;
        }
    }
    return false;
}

test "#1144: applyPostOptCodegenLoweringWithSkip and applyFunctionPostOptCodegenLowering on x86_64 and aarch64" {
    const allocator = std.testing.allocator;
    const control_mod = @import("../control.zig");

    for ([_]TargetArch{ .x86_64, .aarch64 }) |target| {
        var module = ir.IrModule.init(allocator);
        defer module.deinit();
        _ = try module.addFunction(try buildSynthPhiTestFunc(allocator));
        _ = try module.addFunction(try buildSynthPhiTestFunc(allocator));

        const skip_mask = [_]bool{ false, true };
        try applyPostOptCodegenLoweringWithSkip(&module, target, &skip_mask, allocator);
        try std.testing.expect(testFuncHasParallelCopy(&module.functions.items[0]));
        try std.testing.expect(!testFuncHasParallelCopy(&module.functions.items[1]));

        // Cooperative limit enforcement before lowering the remaining function.
        var exhausted: control_mod.Control = .{ .remaining_polls = 0 };
        try std.testing.expectError(
            error.CompileLimitExceeded,
            applyPostOptCodegenLoweringWithSkipControlled(&module, target, &.{ true, false }, &exhausted, 1, allocator),
        );
        try std.testing.expect(!testFuncHasParallelCopy(&module.functions.items[1]));

        // Deferred per-function lowering materializes parallel_copy on demand.
        try applyFunctionPostOptCodegenLowering(&module.functions.items[1], target, allocator);
        try std.testing.expect(testFuncHasParallelCopy(&module.functions.items[1]));
    }
}
