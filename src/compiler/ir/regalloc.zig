//! Linear Scan Register Allocator
//!
//! Assigns physical registers to VRegs based on live range intervals.
//! Uses the Poletto & Sarkar algorithm: sort intervals by start, walk in order,
//! assign from free pool, spill the longest-remaining interval when exhausted.
//!
//! Clobber-aware: instructions that destroy register contents (calls,
//! memory_copy, etc.) are modeled as ClobberPoints. The allocator ensures
//! no VReg assigned to a clobbered register has its live range span the
//! clobber, eliminating the need for push/pop at those sites.
//!
//! Architecture-agnostic: the caller passes a `RegSet` describing the
//! allocatable registers, their caller/callee-saved partition, and the
//! spill-slot layout. x86-64 and aarch64 share this implementation.

const std = @import("std");
const ir = @import("ir.zig");
const analysis = @import("analysis.zig");
const range_split = @import("range_split.zig");
const passes = @import("passes.zig");
const live_ranges = @import("live_ranges.zig");

/// Physical register identifier. Widest architecture we target is aarch64
/// with 0..30 (v0..v31 is separate). `u8` leaves headroom.
pub const PhysReg = u8;

/// Maximum number of allocatable registers supported by the bitmasks below.
/// aarch64's allocatable GPR pool is 25; x86-64's is 10. 64 is ample.
pub const max_alloc_regs: usize = 64;

/// Physical register or stack slot assignment.
pub const Allocation = union(enum) {
    reg: PhysReg,
    /// Byte offset of the first spill byte from the frame pointer. Sign and
    /// stride come from `RegSet.spill_base`/`spill_stride`.
    stack: i32,
};

/// Describes the architecture's register file and spill-slot layout.
/// Caller constructs this per-function (spill_base may depend on the
/// locals area size, for example).
pub const RegSet = struct {
    /// Allocatable physical register numbers, in preference order within
    /// the caller- and callee-saved partitions. Length must be ≤
    /// `max_alloc_regs`.
    alloc_regs: []const PhysReg,
    /// Indices into `alloc_regs` of registers that survive a call
    /// without save/restore. Prefer these for live ranges that span a
    /// clobber point.
    callee_saved_indices: []const u8,
    /// Indices into `alloc_regs` of registers that do NOT survive a
    /// call. Prefer these for short-lived values to avoid the cost of
    /// preserving callee-saved regs in the prologue.
    caller_saved_indices: []const u8,
    /// Byte offset (from the frame pointer) of the first spill slot.
    spill_base: i32,
    /// Byte stride from one spill slot to the next. Negative on
    /// downward-growing frames (x86-64: -8), positive on upward
    /// (aarch64: +8).
    spill_stride: i32,
};

/// A vreg's def is "rematerialisable" if it can be cheaply re-emitted at
/// each use site instead of spill+reload. Currently supports the integer
/// constant ops, which are pure (no operands) and survive call clobbers
/// trivially because the re-emission happens AFTER the call.
///
/// See issue #542. The codegen consults `AllocResult.remat` at use sites
/// (`useInto` / `useVReg` / call-arg staging) — if the vreg is in the
/// map it emits `mov rd, #imm` into the consumer's scratch register
/// instead of loading from a spill slot. Defs whose vreg is in the map
/// emit nothing at all (the canonical def site is skipped).
pub const RematDef = union(enum) {
    iconst_32: i32,
    iconst_64: i64,
};

/// Result of register allocation for one function.
pub const AllocResult = struct {
    /// VReg → physical location mapping. Rematerialisable defs (see
    /// `remat` below) do NOT have an entry here: they are not assigned
    /// to a register and consume no spill slot.
    assignments: std.AutoHashMap(ir.VReg, Allocation),
    /// Number of 8-byte spill slots used. v128 values consume two slots and
    /// are aligned to a 16-byte FP-relative offset.
    spill_count: u32,
    /// VRegs whose def is rematerialisable (#542): instead of spilling
    /// to a frame slot, the def is dropped and each use re-emits the
    /// original IR op. Codegen consults this BEFORE consulting
    /// `assignments`. Empty when the function has no spill pressure or
    /// no rematerialisable candidates.
    remat: std.AutoHashMap(ir.VReg, RematDef),

    pub fn deinit(self: *AllocResult) void {
        self.assignments.deinit();
        self.remat.deinit();
    }

    pub fn get(self: *const AllocResult, vreg: ir.VReg) ?Allocation {
        return self.assignments.get(vreg);
    }

    /// `true` iff the vreg's def has been chosen for rematerialisation
    /// in this allocation result. When `true`, callers must NOT consult
    /// `assignments`; instead re-emit the original def via `remat.get`.
    pub fn isRemat(self: *const AllocResult, vreg: ir.VReg) bool {
        return self.remat.contains(vreg);
    }

    pub fn getRemat(self: *const AllocResult, vreg: ir.VReg) ?RematDef {
        return self.remat.get(vreg);
    }
};

/// A point in the instruction stream where specific registers are destroyed.
/// Used to model calls (clobber caller-saved), memory_copy (clobber rsi+rdi), etc.
///
/// `regs_clobbered` is a bitmask over the caller's `RegSet.alloc_regs`:
/// bit i set means `alloc_regs[i]` is destroyed at this position.
pub const ClobberPoint = struct {
    pos: u32,
    regs_clobbered: u64,
    /// Optional exact set of VRegs live across this clobber point (immediately
    /// after the clobber instruction executes). When non-null, a register is
    /// only considered clobbered for `vreg` at `pos` if `live_vregs.isSet(vreg)`.
    /// When null, falls back to the conservative `start < pos < end` interval
    /// overlap check.
    live_vregs: ?std.DynamicBitSetUnmanaged = null,

    pub fn affectsVReg(self: ClobberPoint, vreg: ir.VReg, start: u32, end: u32) bool {
        if (self.pos <= start or self.pos >= end) return false;
        if (self.live_vregs) |bs| {
            return if (vreg < bs.bit_length) bs.isSet(vreg) else false;
        }
        return true;
    }

    pub fn spansVReg(self: ClobberPoint, vreg: ir.VReg, start: u32, end: u32) bool {
        if (self.pos < start or self.pos >= end) return false;
        if (self.live_vregs) |bs| {
            return if (vreg < bs.bit_length) bs.isSet(vreg) else false;
        }
        return true;
    }
};

/// Hint that `vreg` should be allocated to a particular index in
/// `RegSet.alloc_regs` if at all possible. Hints are advisory: if the
/// hinted register is busy or unsafe (clobbered inside the range), the
/// allocator silently falls back to the normal caller/callee-saved
/// preference order.
///
/// Hints exist primarily to satisfy ABI constraints — e.g. an x86-64
/// vreg used as `args[i]` of a call site that is then placed into
/// `param_regs[i + 1]` benefits if the allocator put it there directly,
/// avoiding a `mov` at the call site.
pub const Hint = struct {
    vreg: ir.VReg,
    /// Index into `RegSet.alloc_regs` of the preferred register.
    reg_idx: u8,
};

/// Opt-in, read-only linear-scan snapshots for a small set of investigated
/// values. Masks index RegSet.alloc_regs, not architectural register numbers.
pub const AllocationTrace = struct {
    events: std.ArrayList(Event) = .empty,
    competitors: std.ArrayList(Competitor) = .empty,

    pub const Event = struct {
        incoming: ir.VReg,
        start: u32,
        end: u32,
        depth: u8,
        hint: ?u8,
        spans_clobber: bool,
        clobber_count: u32,
        clobbered_regs: u64,
        free_regs: u64,
        safe_regs: u64,
        chosen_reg: ?PhysReg,
        evicted: ?ir.VReg,
        spill_vreg: ?ir.VReg,
        spill_offset: ?i32,
        competitor_start: usize,
        competitor_len: usize,
    };

    pub const Competitor = struct {
        vreg: ir.VReg,
        end: u32,
        depth: u8,
        reg: PhysReg,
        safe_for_incoming: bool,
        eviction_eligible: bool,
    };

    pub fn deinit(self: *AllocationTrace, allocator: std.mem.Allocator) void {
        self.events.deinit(allocator);
        self.competitors.deinit(allocator);
    }

    pub fn print(self: *const AllocationTrace, module_idx: u32, func_idx: u32) void {
        for (self.events.items) |event| {
            std.debug.print(
                "[alloc-trace] mod={d} local_func={d} incoming={d} range={d}..{d} depth={d} hint_idx={?d} spans_clobber={} clobbers={d} clobbered_idx=0x{x} free_idx=0x{x} safe_idx=0x{x} chosen_reg={?d} evicted={?d} spilled={?d} fp_offset={?d}\n",
                .{ module_idx, func_idx, event.incoming, event.start, event.end, event.depth, event.hint, event.spans_clobber, event.clobber_count, event.clobbered_regs, event.free_regs, event.safe_regs, event.chosen_reg, event.evicted, event.spill_vreg, event.spill_offset },
            );
            for (self.competitors.items[event.competitor_start..][0..event.competitor_len]) |c| {
                std.debug.print(
                    "[alloc-trace] competitor={d} end={d} depth={d} reg={d} safe={} eviction_eligible={}\n",
                    .{ c.vreg, c.end, c.depth, c.reg, c.safe_for_incoming, c.eviction_eligible },
                );
            }
        }
    }
};

/// A copy-like IR instruction whose emitted `mov rD, rS` becomes a NOP
/// when the allocator places `dest` and `src` in the same physical
/// register. Reported to `coalesceMoves` so it can retarget one
/// endpoint at the other's physreg post-allocation.
///
/// Currently produced for:
///   * `.reinterpret` (i64↔f64, i32↔f32 bit-identical copies) — emitted
///     as a guarded `MOV Xd, Xn`.
///   * `.wrap_i64`     (i64 → i32 low-32 truncation) — emitted as
///     `UXTW Xd, Wn`. When `src == dest` we can skip the UXTW entirely
///     because the i32 result is only ever read in W-form, which
///     naturally truncates (see `local_get` for the contract).
///
/// The aarch64 emit sites at `emitReinterpret` and `emitWrap` already
/// guard with `if (src != dest) <op>`, so after successful coalescing
/// the instruction literally disappears from the code stream without
/// any further codegen changes.
pub const CopyHint = struct {
    dest: ir.VReg,
    src: ir.VReg,
    allow_dest_overlap: bool = false,
};

/// Run linear scan register allocation on a function.
/// `clobbers` lists positions where specific registers are destroyed.
pub fn allocate(
    func: *const ir.IrFunction,
    allocator: std.mem.Allocator,
    reg_set: RegSet,
    clobbers: []const ClobberPoint,
) !AllocResult {
    const ranges = try analysis.computeLiveRanges(func, allocator);
    defer allocator.free(ranges);

    // Classify rematerialisable defs (#542). This is a single linear
    // scan of the function body. Skip the scan entirely on functions
    // small enough that no spill is plausible (next_vreg ≤ alloc_regs)
    // to keep coldstart in check on tiny wrappers like `noop.cwasm`
    // — the original closer of PR #530.
    if (func.next_vreg <= reg_set.alloc_regs.len) {
        return allocateFromRangesWithHints(allocator, reg_set, clobbers, ranges, &.{});
    }

    var candidates = try classifyRematCandidates(allocator, func);
    defer candidates.deinit();
    if (candidates.count() == 0) {
        return allocateFromRangesWithHints(allocator, reg_set, clobbers, ranges, &.{});
    }
    return allocateFromRangesWithHintsRemat(allocator, reg_set, clobbers, ranges, &.{}, &candidates);
}

/// SSA-form twin of `allocate` (#392 step 2). Runs the same linear scan,
/// remat classification, and spill logic, but over **SSA** live ranges
/// (`analysis.computeSsaLiveRanges`): each phi dest and each phi-arm is a
/// distinct interval, and an arm ends at its predecessor's terminator
/// instead of bleeding into the join block. Because the two arms of a phi
/// live in different predecessors they no longer falsely overlap, so the
/// allocator sees lower register pressure around joins and spills less.
///
/// `func` must still be in phi form (before `lowerPhisToLocals`). The
/// result is a VReg→location map that is consistent within each SSA value's
/// single interval; reconciling a phi dest with arms that landed in
/// different locations is the edge parallel-copy step (#392 step 3), which
/// will consume this map.
pub fn allocateSsa(
    func: *const ir.IrFunction,
    allocator: std.mem.Allocator,
    reg_set: RegSet,
    clobbers: []const ClobberPoint,
) !AllocResult {
    const ranges = try analysis.computeSsaLiveRanges(func, null, allocator);
    defer allocator.free(ranges);

    if (func.next_vreg <= reg_set.alloc_regs.len) {
        return allocateFromRangesWithHints(allocator, reg_set, clobbers, ranges, &.{});
    }

    var candidates = try classifyRematCandidates(allocator, func);
    defer candidates.deinit();
    if (candidates.count() == 0) {
        return allocateFromRangesWithHints(allocator, reg_set, clobbers, ranges, &.{});
    }
    return allocateFromRangesWithHintsRemat(allocator, reg_set, clobbers, ranges, &.{}, &candidates);
}

/// One physical move needed on a CFG edge to satisfy a phi: the value
/// arriving from the predecessor (`src`) must be placed where the phi dest
/// lives (`dst`). All moves for one edge happen "in parallel" (every `src`
/// is read before any `dst` is written), so a later parallel-copy emitter
/// can sequence them with a 4-phase algorithm that breaks cycles via a
/// scratch register.
pub const PhiMove = struct {
    dst: Allocation,
    src: Allocation,
    ty: ir.IrType,
};

/// The parallel copy that resolves all phis of `succ` on the edge from
/// `pred`. `needs_split` is set when `pred` has more than one successor:
/// the moves cannot be emitted unconditionally at `pred`'s terminator (they
/// would also run on the other out-edges), so the critical edge must be
/// split before the moves are placed. Splitting is deferred to the codegen
/// wiring step (#392 step 3b); this function only reports the requirement.
pub const EdgeResolution = struct {
    pred: ir.BlockId,
    succ: ir.BlockId,
    needs_split: bool,
    moves: []const PhiMove,

    pub fn deinit(self: *const EdgeResolution, allocator: std.mem.Allocator) void {
        allocator.free(self.moves);
    }
};

/// Result of `resolvePhiEdges`: one `EdgeResolution` per (predecessor →
/// phi-carrying successor) edge. Free with `deinit`.
pub const PhiResolution = struct {
    edges: []const EdgeResolution,

    pub fn deinit(self: *const PhiResolution, allocator: std.mem.Allocator) void {
        for (self.edges) |e| e.deinit(allocator);
        allocator.free(self.edges);
    }
};

/// Compute the edge parallel-copies that resolve every phi in `func` given
/// an SSA allocation (`alloc`, as produced by `allocateSsa`) — #392 step 3.
///
/// For each phi `d = phi[..., (B, v), ...]` in a join block `S`, the value
/// `v` arriving on edge `B→S` must end up in `d`'s location, so the edge
/// gets a move `loc(d) ← loc(v)`. Moves where source and destination are
/// the same location are elided (the allocator already coalesced them).
/// Edges out of a predecessor with multiple successors are flagged
/// `needs_split`.
///
/// `func` must still be in phi form. A phi arm or dest with no entry in
/// `alloc` (e.g. a rematerialised constant) is currently unsupported and
/// yields `error.UnallocatedPhiOperand`; the codegen wiring step will
/// extend this to re-materialise such arms on the edge.
pub fn resolvePhiEdges(
    func: *const ir.IrFunction,
    alloc: *const AllocResult,
    allocator: std.mem.Allocator,
) !PhiResolution {
    var successors = try analysis.buildSuccessors(func, allocator);
    defer successors.deinit();

    var edges: std.ArrayListUnmanaged(EdgeResolution) = .empty;
    errdefer {
        for (edges.items) |e| e.deinit(allocator);
        edges.deinit(allocator);
    }

    for (func.blocks.items, 0..) |succ_block, succ_idx| {
        const succ: ir.BlockId = @intCast(succ_idx);

        // Collect the distinct predecessor blocks named by this block's phis.
        var preds: std.ArrayListUnmanaged(ir.BlockId) = .empty;
        defer preds.deinit(allocator);
        for (succ_block.instructions.items) |inst| {
            if (inst.op != .phi) continue;
            for (inst.op.phi) |edge| {
                if (std.mem.indexOfScalar(ir.BlockId, preds.items, edge.block) == null) {
                    try preds.append(allocator, edge.block);
                }
            }
        }
        if (preds.items.len == 0) continue;

        for (preds.items) |pred| {
            var moves: std.ArrayListUnmanaged(PhiMove) = .empty;
            errdefer moves.deinit(allocator);

            for (succ_block.instructions.items) |inst| {
                if (inst.op != .phi) continue;
                const dest = inst.dest orelse continue;
                const arm = armFor(inst.op.phi, pred) orelse continue;
                const src = alloc.get(arm) orelse return error.UnallocatedPhiOperand;
                const dst = alloc.get(dest) orelse return error.UnallocatedPhiOperand;
                if (allocationEql(src, dst)) continue; // already coalesced
                try moves.append(allocator, .{ .dst = dst, .src = src, .ty = inst.type });
            }

            const needs_split = if (successors.get(pred)) |s| s.len > 1 else false;

            try edges.append(allocator, .{
                .pred = pred,
                .succ = succ,
                .needs_split = needs_split,
                .moves = try moves.toOwnedSlice(allocator),
            });
        }
    }

    return .{ .edges = try edges.toOwnedSlice(allocator) };
}

fn armFor(phi_edges: []const ir.Inst.PhiEdge, pred: ir.BlockId) ?ir.VReg {
    for (phi_edges) |e| if (e.block == pred) return e.val;
    return null;
}

fn allocationEql(a: Allocation, b: Allocation) bool {
    return switch (a) {
        .reg => |ra| b == .reg and b.reg == ra,
        .stack => |sa| b == .stack and b.stack == sa,
    };
}

/// Representative aarch64 integer register file used purely to *measure*
/// the spill impact of SSA-aware allocation (#392 step 3b-i): 23 allocatable
/// GPRs (x0–x14 + x21–x28), no clobber points. The exact register numbers
/// are irrelevant to the spill *count*; only the pool size and interval
/// overlap matter, so this isolates the effect of phi interval handling.
const measure_reg_set: RegSet = .{
    .alloc_regs = &.{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 21, 22, 23, 24, 25, 26, 27, 28 },
    .callee_saved_indices = &.{ 15, 16, 17, 18, 19, 20, 21, 22 },
    .caller_saved_indices = &.{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14 },
    .spill_base = 0,
    .spill_stride = 8,
};

pub const PhiSpillDelta = struct {
    /// Number of phi instructions in the function.
    phis: u32,
    /// Number of call instructions (clobber points) in the function.
    calls: u32,
    /// Spill slots, no clobber model (isolates the phi-interval effect).
    ssa_spills: u32,
    naive_spills: u32,
    /// Spill slots when calls are modelled as clobber points (values live
    /// across a call may only use callee-saved registers) — closer to the
    /// pressure real codegen sees.
    ssa_spills_xcall: u32,
    naive_spills_xcall: u32,
    /// Spill slots of the **actual status-quo lowering**: phis lowered to
    /// `local_set`(at each predecessor)/`local_get`(at the join) exactly as
    /// `lowerPhisToLocals` does in production, then allocated. This is the
    /// honest baseline — `lowerPhisToLocals` already ends each arm at its
    /// predecessor, so it is *not* the naive in-block model. (Excludes #540
    /// parallel-copy coalescing / FMA / hints, so it is an approximation.)
    lowered_spills: u32,
    lowered_spills_xcall: u32,
};

/// Clobber points at every call in `func`, in the same global instruction
/// numbering `computeLiveRanges`/`computeSsaLiveRanges` use with the default
/// (sequential block) order: each call clobbers all caller-saved registers.
/// Caller frees the slice.
fn buildCallClobbers(
    func: *const ir.IrFunction,
    reg_set: RegSet,
    allocator: std.mem.Allocator,
) ![]ClobberPoint {
    var mask: u64 = 0;
    for (reg_set.caller_saved_indices) |idx| mask |= (@as(u64, 1) << @intCast(idx));

    var list: std.ArrayListUnmanaged(ClobberPoint) = .empty;
    errdefer list.deinit(allocator);
    var global_idx: u32 = 0;
    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            switch (inst.op) {
                .call, .call_indirect, .call_ref => try list.append(allocator, .{ .pos = global_idx, .regs_clobbered = mask }),
                else => {},
            }
            global_idx += 1;
        }
    }
    return list.toOwnedSlice(allocator);
}

/// Measure how SSA-aware allocation changes spill pressure versus the
/// status-quo interval model, on a function still in **phi form**
/// (#392 step 3b). Returns `null` for functions with no phis (nothing to
/// compare). Both allocations use the same representative register file, so
/// the only variable is phi interval handling:
///   - `ssa_spills`   = `allocateSsa`  (phi-arm ranges end at the predecessor)
///   - `naive_spills` = `allocate`     (phi arms treated as join-block uses)
///
/// Each is measured twice: without clobbers (isolates the interval effect)
/// and with calls modelled as caller-saved clobbers (`*_xcall`, closer to the
/// register pressure real codegen sees, since values live across a call can
/// only use callee-saved registers).
///
/// Pure measurement — it mutates nothing.
pub fn measurePhiSpillDelta(
    func: *const ir.IrFunction,
    allocator: std.mem.Allocator,
) !?PhiSpillDelta {
    var phis: u32 = 0;
    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            if (inst.op == .phi) phis += 1;
        }
    }
    if (phis == 0) return null;

    const clobbers = try buildCallClobbers(func, measure_reg_set, allocator);
    defer allocator.free(clobbers);

    var ssa = try allocateSsa(func, allocator, measure_reg_set, &.{});
    defer ssa.deinit();
    var naive = try allocate(func, allocator, measure_reg_set, &.{});
    defer naive.deinit();
    var ssa_x = try allocateSsa(func, allocator, measure_reg_set, clobbers);
    defer ssa_x.deinit();
    var naive_x = try allocate(func, allocator, measure_reg_set, clobbers);
    defer naive_x.deinit();

    // Honest status-quo baseline: lower phis exactly as production does, then
    // allocate. `lowerPhisToLocals` ends each arm at its predecessor's
    // `local_set`, so this is SSA-like for arms (not the naive in-block model).
    var clone = try func.clone(allocator);
    defer clone.deinit();
    _ = try passes.lowerPhisToLocals(&clone, allocator);
    const clone_clobbers = try buildCallClobbers(&clone, measure_reg_set, allocator);
    defer allocator.free(clone_clobbers);
    var lowered = try allocate(&clone, allocator, measure_reg_set, &.{});
    defer lowered.deinit();
    var lowered_x = try allocate(&clone, allocator, measure_reg_set, clone_clobbers);
    defer lowered_x.deinit();

    return .{
        .phis = phis,
        .calls = @intCast(clobbers.len),
        .ssa_spills = ssa.spill_count,
        .naive_spills = naive.spill_count,
        .ssa_spills_xcall = ssa_x.spill_count,
        .naive_spills_xcall = naive_x.spill_count,
        .lowered_spills = lowered.spill_count,
        .lowered_spills_xcall = lowered_x.spill_count,
    };
}

/// Classify every vreg in `func` whose def is a "cheap" pure op
/// (currently only `iconst_32` / `iconst_64`) into a map of
/// rematerialisation values. Callers pass this to
/// `allocateFromRangesWithHintsRemat` so the allocator can choose
/// re-emission over spill+reload.
///
/// Address-of-local-style frame-relative remat is out of scope until
/// the IR exposes a discrete op for it (issue #542 OOS bullet 1).
pub fn classifyRematCandidates(
    allocator: std.mem.Allocator,
    func: *const ir.IrFunction,
) !std.AutoHashMap(ir.VReg, RematDef) {
    var map = std.AutoHashMap(ir.VReg, RematDef).init(allocator);
    errdefer map.deinit();
    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            const dest = inst.dest orelse continue;
            switch (inst.op) {
                .iconst_32 => |v| try map.put(dest, .{ .iconst_32 = v }),
                .iconst_64 => |v| try map.put(dest, .{ .iconst_64 = v }),
                else => {},
            }
        }
    }
    return map;
}

/// Enriched per-function spill cost, derived purely from a finished
/// `AllocResult` plus the function's IR and live ranges (#808 Lever 1).
///
/// `AllocResult.spill_count` alone reports only the number of 8-byte spill
/// *slots* — that conflates a slot-reuse win (which cuts frame size but not
/// memory traffic) with a real reduction in load/store work. This metric
/// separates the two so the #798 profile can be correlated against actual
/// codegen traffic, not just slot accounting:
///   - distinct spilled vregs (scalar vs v128),
///   - 8-byte slots consumed by each class,
///   - pre-emission spill *reload/store* estimates (one per IR use/def);
///     x86 diagnostics refine these to exact emitter-traced traffic,
///   - rematerialised vregs (#542), which avoid both slot and traffic,
///   - distinct callee-saved registers used (each a prologue push +
///     epilogue pop — the only register save/restore traffic in WAMR's
///     clobber-aware model, since values live across a call are forced
///     onto callee-saved regs rather than push/pop'd around the call).
pub const SpillMetric = struct {
    /// Distinct vregs assigned to a stack slot.
    spilled_vregs: u32 = 0,
    spilled_vregs_scalar: u32 = 0,
    spilled_vregs_v128: u32 = 0,
    /// 8-byte slots consumed by scalar / v128 spills (v128 = 2 each). The
    /// sum can be below `AllocResult.spill_count` because inter-class
    /// alignment padding is attributed to neither bucket.
    slots_scalar: u32 = 0,
    slots_v128: u32 = 0,
    /// Pre-emission spill-reload estimate: one per IR operand reference to a
    /// spilled vreg. The x86 diagnostic path replaces this with the exact
    /// emitter-traced count so immediate folding/suppressed constants are not
    /// mislabeled as reloads; architecture-neutral callers retain the IR
    /// estimate.
    spill_loads: u32 = 0,
    /// Pre-emission store estimate: one per IR def of a spilled vreg. See
    /// `spill_loads` for the x86 exact-emission refinement.
    spill_stores: u32 = 0,
    /// Vregs rematerialised (#542) instead of spilled — no slot, no
    /// reload (the def is re-emitted at each use instead).
    remat_vregs: u32 = 0,
    /// Distinct callee-saved physical registers used by the allocation.
    /// Excludes ABI-pinned regs (vmctx / memory_base) that are not in the
    /// allocatable pool.
    callee_saved_used: u32 = 0,

    /// Sum two metrics field-wise. Used on aarch64 to combine the separate
    /// scalar (X-reg) and v128 (V-reg) allocations into one report; their
    /// vreg sets are disjoint and their register files distinct, so the
    /// per-field sums are exact.
    pub fn add(self: SpillMetric, other: SpillMetric) SpillMetric {
        return .{
            .spilled_vregs = self.spilled_vregs + other.spilled_vregs,
            .spilled_vregs_scalar = self.spilled_vregs_scalar + other.spilled_vregs_scalar,
            .spilled_vregs_v128 = self.spilled_vregs_v128 + other.spilled_vregs_v128,
            .slots_scalar = self.slots_scalar + other.slots_scalar,
            .slots_v128 = self.slots_v128 + other.slots_v128,
            .spill_loads = self.spill_loads + other.spill_loads,
            .spill_stores = self.spill_stores + other.spill_stores,
            .remat_vregs = self.remat_vregs + other.remat_vregs,
            .callee_saved_used = self.callee_saved_used + other.callee_saved_used,
        };
    }
};

const SpillUseCounter = struct {
    spilled: *const std.AutoHashMap(ir.VReg, void),
    count: u32 = 0,

    fn visit(self: *SpillUseCounter, v: ir.VReg) anyerror!void {
        if (self.spilled.contains(v)) self.count += 1;
    }
};

/// Compute the #808 Lever 1 spill metric for one function. Pure: mutates
/// nothing, allocates only scratch freed before returning. `ranges` is the
/// same slice passed to `allocateFromRanges*` (used to classify each
/// spilled vreg's type); `alloc_result` is its output.
pub fn computeSpillMetric(
    allocator: std.mem.Allocator,
    func: *const ir.IrFunction,
    reg_set: RegSet,
    ranges: []const analysis.LiveRange,
    alloc_result: *const AllocResult,
) !SpillMetric {
    var metric: SpillMetric = .{ .remat_vregs = alloc_result.remat.count() };

    // vreg → type, sourced from the live ranges that drove allocation.
    var type_of = std.AutoHashMap(ir.VReg, ir.IrType).init(allocator);
    defer type_of.deinit();
    for (ranges) |r| try type_of.put(r.vreg, r.type);

    // Distinct spilled vregs + per-class slot accounting.
    var spilled = std.AutoHashMap(ir.VReg, void).init(allocator);
    defer spilled.deinit();
    {
        var it = alloc_result.assignments.iterator();
        while (it.next()) |e| {
            if (e.value_ptr.* != .stack) continue;
            try spilled.put(e.key_ptr.*, {});
            metric.spilled_vregs += 1;
            const ty = type_of.get(e.key_ptr.*) orelse ir.IrType.i64;
            if (ty == .v128) {
                metric.spilled_vregs_v128 += 1;
                metric.slots_v128 += ty.spillSlots64();
            } else {
                metric.spilled_vregs_scalar += 1;
                metric.slots_scalar += ty.spillSlots64();
            }
        }
    }

    // Emitted spill traffic: one store per def of a spilled vreg, one
    // reload per operand reference to a spilled vreg.
    var uc = SpillUseCounter{ .spilled = &spilled };
    for (func.blocks.items) |block| {
        for (block.instructions.items) |inst| {
            if (inst.dest) |d| {
                if (spilled.contains(d)) metric.spill_stores += 1;
            }
            try range_split.forEachUseInst(inst, &uc, SpillUseCounter.visit);
        }
    }
    metric.spill_loads = uc.count;

    // Distinct callee-saved physical registers used (prologue/epilogue
    // save/restore traffic). Physreg values fit in u8 and are < 64 on
    // every target, so a u64 bitmask keyed by physreg value suffices.
    var callee_saved_set: u64 = 0;
    for (reg_set.callee_saved_indices) |idx| {
        const phys = reg_set.alloc_regs[idx];
        if (phys < 64) callee_saved_set |= (@as(u64, 1) << @intCast(phys));
    }
    var callee_used: u64 = 0;
    {
        var it = alloc_result.assignments.iterator();
        while (it.next()) |e| {
            if (e.value_ptr.* != .reg) continue;
            const phys = e.value_ptr.reg;
            if (phys < 64 and (callee_saved_set & (@as(u64, 1) << @intCast(phys))) != 0) {
                callee_used |= (@as(u64, 1) << @intCast(phys));
            }
        }
    }
    metric.callee_saved_used = @popCount(callee_used);

    return metric;
}

/// Variant of `allocate` that takes pre-computed live ranges. Used by
/// aarch64 to inject FMA-fusion awareness: the codegen's MADD/MSUB pre-pass
/// reads a fused mul's sources at the following add instruction, so those
/// vregs' live ranges must be extended past the mul before allocation.
/// `ranges` must be sorted by `.start` (as returned by `computeLiveRanges`).
pub fn allocateFromRanges(
    allocator: std.mem.Allocator,
    reg_set: RegSet,
    clobbers: []const ClobberPoint,
    ranges: []const analysis.LiveRange,
) !AllocResult {
    return allocateFromRangesWithHints(allocator, reg_set, clobbers, ranges, &.{});
}

/// Variant of `allocateFromRanges` that additionally accepts a list of
/// per-vreg register hints. See `Hint` for semantics.
///
/// Multiple hints for the same vreg are allowed; the first one wins.
/// Subsequent hints have no effect (they're not consulted as fallback).
pub fn allocateFromRangesWithHints(
    allocator: std.mem.Allocator,
    reg_set: RegSet,
    clobbers: []const ClobberPoint,
    ranges: []const analysis.LiveRange,
    hints: []const Hint,
) !AllocResult {
    return allocateFromRangesWithHintsRemat(allocator, reg_set, clobbers, ranges, hints, null);
}

/// Variant of `allocateFromRangesWithHints` that additionally consults
/// a map of `RematDef` values for vregs whose def can be cheaply
/// re-emitted at use sites (#542). When the allocator would otherwise
/// spill such a vreg, it instead records the def in `AllocResult.remat`
/// and does not allocate a frame slot. Codegen short-circuits the
/// resulting use sites to re-emit the const.
pub fn allocateFromRangesWithHintsRemat(
    allocator: std.mem.Allocator,
    reg_set: RegSet,
    clobbers: []const ClobberPoint,
    ranges: []const analysis.LiveRange,
    hints: []const Hint,
    remat_candidates: ?*const std.AutoHashMap(ir.VReg, RematDef),
) !AllocResult {
    return allocateFromRangesWithHintsRematTraced(allocator, reg_set, clobbers, ranges, hints, remat_candidates, null);
}

pub fn allocateFromRangesWithHintsTraced(
    allocator: std.mem.Allocator,
    reg_set: RegSet,
    clobbers: []const ClobberPoint,
    ranges: []const analysis.LiveRange,
    hints: []const Hint,
    trace: *AllocationTrace,
) !AllocResult {
    return allocateFromRangesWithHintsRematTraced(allocator, reg_set, clobbers, ranges, hints, null, trace);
}

pub fn allocateFromRangesWithHintsRematTraced(
    allocator: std.mem.Allocator,
    reg_set: RegSet,
    clobbers: []const ClobberPoint,
    ranges: []const analysis.LiveRange,
    hints: []const Hint,
    remat_candidates: ?*const std.AutoHashMap(ir.VReg, RematDef),
    trace: ?*AllocationTrace,
) !AllocResult {
    std.debug.assert(reg_set.alloc_regs.len <= max_alloc_regs);
    if (std.debug.runtime_safety) std.debug.assert(live_ranges.areOrdered(clobbers));

    var assignments = std.AutoHashMap(ir.VReg, Allocation).init(allocator);
    var remat = std.AutoHashMap(ir.VReg, RematDef).init(allocator);

    // Build a map of vreg → hinted alloc-regs index. First hint wins on
    // duplicates; subsequent ones are ignored.
    var hint_map = std.AutoHashMap(ir.VReg, u8).init(allocator);
    defer hint_map.deinit();
    try hint_map.ensureTotalCapacity(@intCast(hints.len));
    for (hints) |h| {
        const gop = hint_map.getOrPutAssumeCapacity(h.vreg);
        if (!gop.found_existing) gop.value_ptr.* = h.reg_idx;
    }

    // Track which register indices are free (bit i ↔ alloc_regs[i]).
    // Start with the low `alloc_regs.len` bits set.
    var reg_free: u64 = if (reg_set.alloc_regs.len == 64)
        std.math.maxInt(u64)
    else
        (@as(u64, 1) << @intCast(reg_set.alloc_regs.len)) - 1;

    // Active intervals (currently assigned to a register), sorted by end position
    var active: std.ArrayList(ActiveInterval) = .empty;
    defer active.deinit(allocator);

    var spill_slots_used: u32 = 0;

    for (ranges) |range| {
        // Expire old intervals that ended before this one starts
        expireOldIntervals(&active, range.start, &reg_free);

        const hint_idx: ?u8 = hint_map.get(range.vreg);

        // Try to find a free register that is safe (not clobbered during this range)
        if (findSafeReg(reg_set, reg_free, range.vreg, range.start, range.end, clobbers, hint_idx)) |reg_idx| {
            if (trace) |t| {
                if (isTracedVreg(range.vreg)) {
                    try snapshotTrace(t, allocator, reg_set, clobbers, range, hint_idx, reg_free, active.items, remat_candidates, reg_idx, null, null);
                }
            }
            reg_free &= ~(@as(u64, 1) << @intCast(reg_idx));
            try assignments.put(range.vreg, .{ .reg = reg_set.alloc_regs[reg_idx] });
            try insertActive(&active, allocator, .{
                .vreg = range.vreg,
                .end = range.end,
                .reg_idx = reg_idx,
                .type = range.type,
                .max_loop_depth = range.max_loop_depth,
            });
        } else {
            // No safe free register — try to evict an active interval
            // whose register IS safe for this range. Eviction strategy
            // depends on whether the new range is itself inside a
            // genuinely hot inner loop (`max_loop_depth >= HOT_LOOP_THRESHOLD`):
            //
            //   * **Hot newcomer** (depth ≥ HOT_LOOP_THRESHOLD): the
            //     value we're trying to keep pays an iteration-level
            //     load/store per spill, so prefer evicting the
            //     **coldest** safe candidate (smallest
            //     `max_loop_depth`); tie-break by largest end. Also
            //     refuse to spill any candidate hotter than the
            //     newcomer — doing so just shifts iteration-paid spill
            //     cost rather than removing it.
            //
            //   * **Shallow newcomer** (depth < HOT_LOOP_THRESHOLD):
            //     fall back to the original Poletto–Sarkar "largest
            //     end" rule. The depth-aware defense above was
            //     measurably worse on tight register files (notably
            //     x86_64 with 15 alloc regs vs aarch64's 16) because
            //     it forced spills of short-lived shallow newcomers
            //     to protect actives that don't actually pay
            //     iteration-paid spill cost. See PR #440 supervisor
            //     note on issue #393.
            //
            // If no safe eviction candidate exists in either branch
            // we fall through to spilling the incoming range itself.
            const HOT_LOOP_THRESHOLD: u8 = 2;
            const range_in_hot_loop = range.max_loop_depth >= HOT_LOOP_THRESHOLD;
            const range_is_remat = if (remat_candidates) |rc| rc.contains(range.vreg) else false;
            var best_evict: ?usize = null;
            var best_evict_is_remat = false;
            for (active.items, 0..) |ai, idx| {
                const ai_is_remat = if (remat_candidates) |rc| rc.contains(ai.vreg) else false;
                // A rematerialisable newcomer must never evict a real
                // (non-rematerialisable) active interval to a stack slot.
                if (range_is_remat and !ai_is_remat) continue;
                // A non-rematerialisable newcomer may evict a rematerialisable
                // active interval even if `ai.end <= range.end` (e.g. both end
                // at the same loop latch), because rematerialising a constant
                // costs no stack slot or memory traffic whereas spilling
                // `range` would. Otherwise require `ai.end > range.end`.
                if (!(ai_is_remat and !range_is_remat) and ai.end <= range.end) continue;
                if (!regSafeForRange(ai.reg_idx, range.vreg, range.start, range.end, clobbers)) continue;
                if (!ai_is_remat and range_in_hot_loop and ai.max_loop_depth > range.max_loop_depth) continue;
                if (best_evict) |bi| {
                    if (best_evict_is_remat and !ai_is_remat) continue;
                    if (!best_evict_is_remat and ai_is_remat) {
                        best_evict = idx;
                        best_evict_is_remat = true;
                        continue;
                    }
                    const cur = active.items[bi];
                    if (ai_is_remat) {
                        if (ai.end >= cur.end) {
                            best_evict = idx;
                        }
                    } else if (range_in_hot_loop) {
                        if (ai.max_loop_depth < cur.max_loop_depth or
                            (ai.max_loop_depth == cur.max_loop_depth and ai.end > cur.end))
                        {
                            best_evict = idx;
                        }
                    } else {
                        if (ai.end > cur.end) {
                            best_evict = idx;
                        }
                    }
                } else {
                    best_evict = idx;
                    best_evict_is_remat = ai_is_remat;
                }
            }

            if (best_evict) |evict_idx| {
                if (trace) |t| {
                    if (isTracedVreg(range.vreg) or isTracedVreg(active.items[evict_idx].vreg)) {
                        const trace_slot: ?u32 = if (best_evict_is_remat) null else spill_slots_used;
                        try snapshotTrace(t, allocator, reg_set, clobbers, range, hint_idx, reg_free, active.items, remat_candidates, active.items[evict_idx].reg_idx, active.items[evict_idx].vreg, trace_slot);
                    }
                }
                const evicted = active.orderedRemove(evict_idx);
                const stolen_reg = evicted.reg_idx;
                // #542: if the evicted vreg's def is rematerialisable,
                // drop its current `.reg` assignment and record it in
                // the remat map instead of allocating a spill slot.
                if (remat_candidates) |rc| {
                    if (rc.get(evicted.vreg)) |rd| {
                        _ = assignments.remove(evicted.vreg);
                        try remat.put(evicted.vreg, rd);
                        try assignments.put(range.vreg, .{ .reg = reg_set.alloc_regs[stolen_reg] });
                        try insertActive(&active, allocator, .{
                            .vreg = range.vreg,
                            .end = range.end,
                            .reg_idx = stolen_reg,
                            .type = range.type,
                            .max_loop_depth = range.max_loop_depth,
                        });
                        continue;
                    }
                }
                const spill_offset = allocateSpill(&spill_slots_used, reg_set, evicted.type);
                try assignments.put(evicted.vreg, .{ .stack = spill_offset });
                try assignments.put(range.vreg, .{ .reg = reg_set.alloc_regs[stolen_reg] });
                try insertActive(&active, allocator, .{
                    .vreg = range.vreg,
                    .end = range.end,
                    .reg_idx = stolen_reg,
                    .type = range.type,
                    .max_loop_depth = range.max_loop_depth,
                });
            } else {
                if (trace) |t| {
                    if (isTracedVreg(range.vreg)) {
                        const trace_slot: ?u32 = if (range_is_remat) null else spill_slots_used;
                        try snapshotTrace(t, allocator, reg_set, clobbers, range, hint_idx, reg_free, active.items, remat_candidates, null, null, trace_slot);
                    }
                }
                // #542: rematerialise the new interval rather than
                // spilling it, when its def is cheap to re-emit.
                if (remat_candidates) |rc| {
                    if (rc.get(range.vreg)) |rd| {
                        try remat.put(range.vreg, rd);
                        continue;
                    }
                }
                // No safe eviction candidate — spill the new interval
                const spill_offset = allocateSpill(&spill_slots_used, reg_set, range.type);
                try assignments.put(range.vreg, .{ .stack = spill_offset });
            }
        }
    }

    return .{
        .assignments = assignments,
        .spill_count = spill_slots_used,
        .remat = remat,
    };
}

fn isTracedVreg(vreg: ir.VReg) bool {
    return vreg == 200 or vreg == 190;
}

fn snapshotTrace(
    trace: *AllocationTrace,
    allocator: std.mem.Allocator,
    reg_set: RegSet,
    clobbers: []const ClobberPoint,
    range: analysis.LiveRange,
    hint: ?u8,
    free: u64,
    active: []const ActiveInterval,
    remat_candidates: ?*const std.AutoHashMap(ir.VReg, RematDef),
    chosen: ?u8,
    evicted: ?ir.VReg,
    next_slot: ?u32,
) !void {
    var clobbered: u64 = 0;
    var clobber_count: u32 = 0;
    for (clobbers) |cp| {
        if (cp.affectsVReg(range.vreg, range.start, range.end)) {
            clobber_count += 1;
            clobbered |= cp.regs_clobbered;
        }
    }
    const range_is_remat = if (remat_candidates) |rc| rc.contains(range.vreg) else false;
    const start = trace.competitors.items.len;
    for (active) |ai| {
        const safe = regSafeForRange(ai.reg_idx, range.vreg, range.start, range.end, clobbers);
        const ai_is_remat = if (remat_candidates) |rc| rc.contains(ai.vreg) else false;
        const can_evict = !(range_is_remat and !ai_is_remat) and
            ((ai_is_remat and !range_is_remat) or ai.end > range.end) and
            safe and
            (ai_is_remat or range.max_loop_depth < 2 or ai.max_loop_depth <= range.max_loop_depth);
        try trace.competitors.append(allocator, .{
            .vreg = ai.vreg,
            .end = ai.end,
            .depth = ai.max_loop_depth,
            .reg = reg_set.alloc_regs[ai.reg_idx],
            .safe_for_incoming = safe,
            .eviction_eligible = can_evict,
        });
    }
    var safe_regs: u64 = 0;
    for (reg_set.alloc_regs, 0..) |_, i| {
        if (regSafeForRange(@intCast(i), range.vreg, range.start, range.end, clobbers)) {
            safe_regs |= @as(u64, 1) << @intCast(i);
        }
    }
    // This trace is used without rematerialisation. Scalar slots need no
    // alignment padding; report the exact FP offset about to be allocated.
    const spill_vreg: ?ir.VReg = if (next_slot != null) evicted orelse range.vreg else null;
    try trace.events.append(allocator, .{
        .incoming = range.vreg,
        .start = range.start,
        .end = range.end,
        .depth = range.max_loop_depth,
        .hint = hint,
        .spans_clobber = spansClobber(range.vreg, range.start, range.end, clobbers),
        .clobber_count = clobber_count,
        .clobbered_regs = clobbered,
        .free_regs = free,
        .safe_regs = safe_regs,
        .chosen_reg = if (chosen) |idx| reg_set.alloc_regs[idx] else null,
        .evicted = evicted,
        .spill_vreg = spill_vreg,
        .spill_offset = if (next_slot) |slot| reg_set.spill_base + @as(i32, @intCast(slot)) * reg_set.spill_stride else null,
        .competitor_start = start,
        .competitor_len = trace.competitors.items.len - start,
    });
}

/// Post-allocation move coalescing (issue #386).
///
/// For each `CopyHint{ dest, src }` representing a copy-like IR
/// instruction (e.g. `.reinterpret`), retarget `dest`'s physreg to
/// equal `src`'s physreg when doing so introduces no live-range
/// conflict on that physreg. The aarch64 codegen guards reg→reg moves
/// with `if (src != dest)`, so after this rewrite the move is elided
/// entirely at emit time — no codegen changes needed.
///
/// Algorithm: standard biased coalescing on linear-scan output.
///   1. Build PhysReg → list of (vreg, live_range) intervals from
///      `assignments` + `ranges`.
///   2. For each copy hint, in order, try to move `dest` from its
///      current physreg `R_d` to `src`'s physreg `R_s` iff:
///        - both endpoints are register-allocated (not spilled),
///        - `R_s != R_d` (else nothing to do),
///        - no other interval already on `R_s` overlaps `dest`'s live
///          range,
///        - no clobber point inside `dest`'s live range destroys
///          `R_s` (regs-clobbered bitmask, same semantics as
///          `regSafeForRange`).
///   3. Iterate the hint list once (single pass): each successful
///      retarget makes future hints touching the same source easier,
///      and chained copies (a → b → c) collapse left-to-right.
///
/// `ranges` must match the slice originally passed to
/// `allocateFromRangesWithHints` (same vreg numbering, sorted by
/// start). `clobbers` likewise mirrors the allocator's input.
///
/// Returns the number of moves coalesced (rewrites applied). The
/// AllocResult is mutated in place. Safe to call with empty
/// `copy_hints` — does nothing and returns 0.
pub const InterfereHook = struct {
    ctx: *const anyopaque,
    checkFn: *const fn (ctx: *const anyopaque, u: ir.VReg, v: ir.VReg) anyerror!bool,
};

pub fn coalesceMoves(
    allocator: std.mem.Allocator,
    result: *AllocResult,
    reg_set: RegSet,
    clobbers: []const ClobberPoint,
    ranges: []const analysis.LiveRange,
    copy_hints: []const CopyHint,
) !u32 {
    return coalesceMovesWithInterfere(allocator, result, reg_set, clobbers, ranges, copy_hints, null);
}

pub fn coalesceMovesWithInterfere(
    allocator: std.mem.Allocator,
    result: *AllocResult,
    reg_set: RegSet,
    clobbers: []const ClobberPoint,
    ranges: []const analysis.LiveRange,
    copy_hints: []const CopyHint,
    interfere_hook: ?InterfereHook,
) !u32 {
    if (copy_hints.len == 0) return 0;

    // Build a vreg → range index for O(1) range lookup.
    var range_idx = std.AutoHashMap(ir.VReg, usize).init(allocator);
    defer range_idx.deinit();
    try range_idx.ensureTotalCapacity(@intCast(ranges.len));
    for (ranges, 0..) |r, i| range_idx.putAssumeCapacity(r.vreg, i);

    // Build PhysReg → list of intervals currently on that physreg.
    // Each entry is `(start, end)` from the originating live range.
    const Interval = struct {
        vreg: ir.VReg,
        start: u32,
        end: u32,
    };
    var per_reg = std.AutoHashMap(PhysReg, std.ArrayList(Interval)).init(allocator);
    defer {
        var it = per_reg.iterator();
        while (it.next()) |entry| entry.value_ptr.deinit(allocator);
        per_reg.deinit();
    }
    {
        var it = result.assignments.iterator();
        while (it.next()) |entry| {
            const vreg = entry.key_ptr.*;
            const alloc = entry.value_ptr.*;
            switch (alloc) {
                .reg => |r| {
                    const ridx = range_idx.get(vreg) orelse continue;
                    const range = ranges[ridx];
                    const gop = try per_reg.getOrPut(r);
                    if (!gop.found_existing) gop.value_ptr.* = .empty;
                    try gop.value_ptr.append(allocator, .{
                        .vreg = vreg,
                        .start = range.start,
                        .end = range.end,
                    });
                },
                .stack => {},
            }
        }
    }

    var pinned = std.AutoHashMap(ir.VReg, void).init(allocator);
    defer pinned.deinit();

    const tryRetarget = struct {
        fn call(
            alloc: std.mem.Allocator,
            res: *AllocResult,
            rset: RegSet,
            clobs: []const ClobberPoint,
            rngs: []const analysis.LiveRange,
            ridx_map: *const std.AutoHashMap(ir.VReg, usize),
            preg: *std.AutoHashMap(PhysReg, std.ArrayList(Interval)),
            moving_vreg: ir.VReg,
            partner_vreg: ir.VReg,
            from_reg: PhysReg,
            to_reg: PhysReg,
            allow_partner_overlap: bool,
            hook_opt: ?InterfereHook,
        ) !bool {
            const moving_ridx = ridx_map.get(moving_vreg) orelse return false;
            const moving_range = rngs[moving_ridx];

            const to_alloc_idx: u8 = for (rset.alloc_regs, 0..) |p, i| {
                if (p == to_reg) break @intCast(i);
            } else return false;

            if (!regSafeForRange(to_alloc_idx, moving_vreg, moving_range.start, moving_range.end, clobs)) return false;

            const to_list_ptr = preg.getPtr(to_reg) orelse return false;
            for (to_list_ptr.items) |iv| {
                if (iv.vreg == moving_vreg) continue;
                if (allow_partner_overlap and iv.vreg == partner_vreg) continue;
                // Values defined together conflict even if one is never read:
                // a parallel copy still writes it, in either order.
                const defined_together = iv.start == moving_range.start;
                if (defined_together or (iv.start < moving_range.end and moving_range.start < iv.end)) {
                    if (allow_partner_overlap) {
                        if (hook_opt) |hook| {
                            if (!try hook.checkFn(hook.ctx, moving_vreg, iv.vreg)) continue;
                        }
                    }
                    return false;
                }
            }

            try res.assignments.put(moving_vreg, .{ .reg = to_reg });
            if (preg.getPtr(from_reg)) |old_list| {
                var i: usize = 0;
                while (i < old_list.items.len) : (i += 1) {
                    if (old_list.items[i].vreg == moving_vreg) {
                        _ = old_list.swapRemove(i);
                        break;
                    }
                }
            }
            try to_list_ptr.append(alloc, .{
                .vreg = moving_vreg,
                .start = moving_range.start,
                .end = moving_range.end,
            });
            return true;
        }
    }.call;

    var coalesced: u32 = 0;
    for (copy_hints) |ch| {
        const dest_alloc = result.assignments.get(ch.dest) orelse continue;
        const src_alloc = result.assignments.get(ch.src) orelse continue;
        if (dest_alloc != .reg or src_alloc != .reg) continue;
        const r_d = dest_alloc.reg;
        const r_s = src_alloc.reg;
        if (r_d == r_s) {
            try pinned.put(ch.dest, {});
            try pinned.put(ch.src, {});
            continue; // already coalesced — no-op
        }

        const dest_pinned = pinned.contains(ch.dest);
        const src_pinned = pinned.contains(ch.src);

        var did_coalesce = false;
        if (ch.allow_dest_overlap) {
            const dest_span = if (range_idx.get(ch.dest)) |di| ranges[di].end -| ranges[di].start else 0;
            const src_span = if (range_idx.get(ch.src)) |si| ranges[si].end -| ranges[si].start else 0;
            if (dest_span >= src_span) {
                if (!src_pinned) {
                    did_coalesce = try tryRetarget(
                        allocator,
                        result,
                        reg_set,
                        clobbers,
                        ranges,
                        &range_idx,
                        &per_reg,
                        ch.src,
                        ch.dest,
                        r_s,
                        r_d,
                        true,
                        interfere_hook,
                    );
                }
                if (!did_coalesce and !dest_pinned) {
                    did_coalesce = try tryRetarget(
                        allocator,
                        result,
                        reg_set,
                        clobbers,
                        ranges,
                        &range_idx,
                        &per_reg,
                        ch.dest,
                        ch.src,
                        r_d,
                        r_s,
                        true,
                        interfere_hook,
                    );
                }
            } else {
                if (!dest_pinned) {
                    did_coalesce = try tryRetarget(
                        allocator,
                        result,
                        reg_set,
                        clobbers,
                        ranges,
                        &range_idx,
                        &per_reg,
                        ch.dest,
                        ch.src,
                        r_d,
                        r_s,
                        true,
                        interfere_hook,
                    );
                }
                if (!did_coalesce and !src_pinned) {
                    did_coalesce = try tryRetarget(
                        allocator,
                        result,
                        reg_set,
                        clobbers,
                        ranges,
                        &range_idx,
                        &per_reg,
                        ch.src,
                        ch.dest,
                        r_s,
                        r_d,
                        true,
                        interfere_hook,
                    );
                }
            }
        } else {
            if (!dest_pinned) {
                did_coalesce = try tryRetarget(
                    allocator,
                    result,
                    reg_set,
                    clobbers,
                    ranges,
                    &range_idx,
                    &per_reg,
                    ch.dest,
                    ch.src,
                    r_d,
                    r_s,
                    false,
                    null,
                );
            }
            if (!did_coalesce and !src_pinned) {
                did_coalesce = try tryRetarget(
                    allocator,
                    result,
                    reg_set,
                    clobbers,
                    ranges,
                    &range_idx,
                    &per_reg,
                    ch.src,
                    ch.dest,
                    r_s,
                    r_d,
                    false,
                    null,
                );
            }
        }
        if (did_coalesce) {
            try pinned.put(ch.dest, {});
            try pinned.put(ch.src, {});
            coalesced += 1;
        }
    }

    return coalesced;
}

fn allocateSpill(spill_slots_used: *u32, reg_set: RegSet, ty: ir.IrType) i32 {
    const align_slots = @as(u32, ty.spillAlignSlots64());
    const needed_slots = @as(u32, ty.spillSlots64());
    while (!spillSlotAligned(reg_set, spill_slots_used.*, align_slots)) {
        spill_slots_used.* += 1;
    }
    const offset = reg_set.spill_base +
        @as(i32, @intCast(spill_slots_used.*)) * reg_set.spill_stride;
    spill_slots_used.* += needed_slots;
    return offset;
}

fn spillSlotAligned(reg_set: RegSet, slot_index: u32, align_slots: u32) bool {
    if (align_slots <= 1) return true;
    const offset = reg_set.spill_base +
        @as(i32, @intCast(slot_index)) * reg_set.spill_stride;
    const align_bytes = @as(i32, @intCast(align_slots * 8));
    const abs_offset = if (offset < 0) -offset else offset;
    return @mod(abs_offset, align_bytes) == 0;
}

const ActiveInterval = struct {
    vreg: ir.VReg,
    end: u32,
    reg_idx: u8,
    type: ir.IrType,
    /// Max loop-nest depth of the originating live range. The eviction
    /// heuristic prefers to spill the active interval with the smallest
    /// `max_loop_depth` (i.e. the coldest), which keeps loop-invariant
    /// pointers in registers across iterations on hot wasm loops like
    /// CoreMark's `core_state_transition`.
    max_loop_depth: u8,
};

/// Remove intervals from `active` whose end position is <= `pos`.
fn expireOldIntervals(
    active: *std.ArrayList(ActiveInterval),
    pos: u32,
    reg_free: *u64,
) void {
    // Active is sorted by end position; remove from front
    while (active.items.len > 0 and active.items[0].end < pos) {
        const expired = active.orderedRemove(0);
        reg_free.* |= (@as(u64, 1) << @intCast(expired.reg_idx));
    }
}

/// Check if register at `reg_idx` is safe for a live range [start, end].
/// A register is unsafe if it's clobbered at any point strictly inside the range
/// where `vreg` is live across the clobber.
fn regSafeForRange(reg_idx: u8, vreg: ir.VReg, start: u32, end: u32, clobbers: []const ClobberPoint) bool {
    const bit = @as(u64, 1) << @intCast(reg_idx);
    for (live_ranges.clobbersFrom(clobbers, start)) |cp| {
        if (cp.pos >= end) break;
        if (cp.affectsVReg(vreg, start, end) and (cp.regs_clobbered & bit) != 0) return false;
    }
    return true;
}

/// Whether a vreg's live range spans any clobber point (e.g., a call).
/// If so, callee-saved registers are preferred to avoid save/restore.
fn spansClobber(vreg: ir.VReg, start: u32, end: u32, clobbers: []const ClobberPoint) bool {
    for (live_ranges.clobbersFrom(clobbers, start)) |cp| {
        if (cp.spansVReg(vreg, start, end)) return true;
        if (cp.pos >= end) break; // clobbers are position-ordered
    }
    return false;
}

/// Find a free register, preferring callee-saved for long-lived values
/// (those spanning calls) and caller-saved for short-lived values.
///
/// If `hint_idx` is set and that register is free and safe for this
/// range, it is returned without consulting the preference lists. This
/// lets callers steer ABI-constrained vregs (e.g. call-arg vregs) into
/// the right register at allocation time. Hints are advisory: when the
/// hinted register is unavailable we silently fall back to the normal
/// caller/callee-saved scan.
fn findSafeReg(
    reg_set: RegSet,
    reg_free: u64,
    vreg: ir.VReg,
    start: u32,
    end: u32,
    clobbers: []const ClobberPoint,
    hint_idx: ?u8,
) ?u8 {
    if (hint_idx) |i| {
        if (i < reg_set.alloc_regs.len) {
            const bit = @as(u64, 1) << @intCast(i);
            if ((reg_free & bit) != 0 and regSafeForRange(i, vreg, start, end, clobbers)) return i;
        }
    }
    const prefer_callee = spansClobber(vreg, start, end, clobbers);
    const first: []const u8 = if (prefer_callee) reg_set.callee_saved_indices else reg_set.caller_saved_indices;
    const second: []const u8 = if (prefer_callee) reg_set.caller_saved_indices else reg_set.callee_saved_indices;
    for (first) |i| {
        const bit = @as(u64, 1) << @intCast(i);
        if ((reg_free & bit) != 0 and regSafeForRange(i, vreg, start, end, clobbers)) return i;
    }
    for (second) |i| {
        const bit = @as(u64, 1) << @intCast(i);
        if ((reg_free & bit) != 0 and regSafeForRange(i, vreg, start, end, clobbers)) return i;
    }
    return null;
}

/// Insert into active list maintaining sorted order by end position.
fn insertActive(
    active: *std.ArrayList(ActiveInterval),
    allocator: std.mem.Allocator,
    interval: ActiveInterval,
) !void {
    // Find insertion point (keep sorted by end)
    var pos: usize = 0;
    while (pos < active.items.len and active.items[pos].end <= interval.end) {
        pos += 1;
    }
    try active.insert(allocator, pos, interval);
}

// ── Tests ───────────────────────────────────────────────────────────────

/// Register set used by the in-file tests. Mirrors the legacy x86-64
/// layout so the test expectations remain meaningful: 10 allocatable
/// GPRs, rbx+r12..r15 callee-saved, rdx+rsi+rdi+r8+r9 caller-saved,
/// spill area below rbp with 64-slot operand stack.
const test_reg_set: RegSet = .{
    .alloc_regs = &.{ 2, 3, 6, 7, 8, 9, 12, 13, 14, 15 },
    .callee_saved_indices = &.{ 1, 6, 7, 8, 9 },
    .caller_saved_indices = &.{ 0, 2, 3, 4, 5 },
    // func.local_count==1 for all tests: spill_base = -(1 + 66) * 8 = -536.
    .spill_base = -536,
    .spill_stride = -8,
};

test "allocation trace records call-constrained competition and exact spill slot" {
    const allocator = std.testing.allocator;
    const reg_set: RegSet = .{
        .alloc_regs = &.{ 19, 0 },
        .callee_saved_indices = &.{0},
        .caller_saved_indices = &.{1},
        .spill_base = 248,
        .spill_stride = 8,
    };
    const ranges = [_]analysis.LiveRange{
        .{ .vreg = 200, .start = 0, .end = 10, .type = .i64, .max_loop_depth = 2 },
        .{ .vreg = 190, .start = 1, .end = 8, .type = .i64, .max_loop_depth = 2 },
    };
    const clobbers = [_]ClobberPoint{.{ .pos = 5, .regs_clobbered = 0b10 }};
    for (0..2) |_| {
        var trace: AllocationTrace = .{};
        defer trace.deinit(allocator);
        var result = try allocateFromRangesWithHintsTraced(
            allocator,
            reg_set,
            &clobbers,
            &ranges,
            &.{.{ .vreg = 190, .reg_idx = 1 }},
            &trace,
        );
        defer result.deinit();
        try std.testing.expectEqualDeep(Allocation{ .stack = 248 }, result.get(200).?);
        try std.testing.expectEqualDeep(Allocation{ .reg = 19 }, result.get(190).?);
        try std.testing.expectEqual(@as(usize, 2), trace.events.items.len);
        const event = trace.events.items[1];
        try std.testing.expectEqual(@as(ir.VReg, 190), event.incoming);
        try std.testing.expectEqual(@as(?u8, 1), event.hint);
        try std.testing.expectEqual(@as(u64, 0b01), event.safe_regs);
        try std.testing.expectEqual(@as(u64, 0b10), event.clobbered_regs);
        try std.testing.expectEqual(@as(u32, 1), event.clobber_count);
        try std.testing.expectEqual(@as(?ir.VReg, 200), event.evicted);
        try std.testing.expectEqual(@as(?i32, 248), event.spill_offset);
        try std.testing.expectEqual(@as(usize, 1), event.competitor_len);
        try std.testing.expect(trace.competitors.items[event.competitor_start].eviction_eligible);
    }
}

test "allocation trace preserves equal-end no-eviction decision" {
    const allocator = std.testing.allocator;
    const reg_set: RegSet = .{
        .alloc_regs = &.{19},
        .callee_saved_indices = &.{0},
        .caller_saved_indices = &.{},
        .spill_base = 248,
        .spill_stride = 8,
    };
    const ranges = [_]analysis.LiveRange{
        .{ .vreg = 200, .start = 0, .end = 10, .type = .i64, .max_loop_depth = 1 },
        .{ .vreg = 190, .start = 1, .end = 10, .type = .i64, .max_loop_depth = 1 },
    };
    var trace: AllocationTrace = .{};
    defer trace.deinit(allocator);
    var result = try allocateFromRangesWithHintsTraced(allocator, reg_set, &.{}, &ranges, &.{}, &trace);
    defer result.deinit();
    try std.testing.expectEqualDeep(Allocation{ .stack = 248 }, result.get(190).?);
    const event = trace.events.items[1];
    try std.testing.expectEqual(@as(?ir.VReg, 190), event.spill_vreg);
    try std.testing.expectEqual(@as(?ir.VReg, null), event.evicted);
    try std.testing.expectEqual(@as(u64, 0), event.free_regs);
    try std.testing.expectEqual(@as(u64, 1), event.safe_regs);
    try std.testing.expect(!trace.competitors.items[event.competitor_start].eviction_eligible);
}

test "allocate: simple function gets registers" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const block0 = func.getBlock(b0);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    try block0.append(.{ .op = .{ .iconst_32 = 10 }, .dest = v0 });
    try block0.append(.{ .op = .{ .iconst_32 = 20 }, .dest = v1 });
    try block0.append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v2 });
    try block0.append(.{ .op = .{ .ret = v2 } });

    var result = try allocate(&func, allocator, test_reg_set, &.{});
    defer result.deinit();

    // All 3 VRegs should get registers (only 3 needed, 9 available)
    try std.testing.expect(result.get(v0) != null);
    try std.testing.expect(result.get(v1) != null);
    try std.testing.expect(result.get(v2) != null);
    try std.testing.expectEqual(@as(u32, 0), result.spill_count);

    // All should be in registers
    try std.testing.expect(result.get(v0).? == .reg);
    try std.testing.expect(result.get(v1).? == .reg);
    try std.testing.expect(result.get(v2).? == .reg);
}

test "allocateFromRanges: non-overlapping intervals reuse a register" {
    const allocator = std.testing.allocator;
    const one_reg_set: RegSet = .{
        .alloc_regs = &.{7},
        .callee_saved_indices = &.{},
        .caller_saved_indices = &.{0},
        .spill_base = 64,
        .spill_stride = 8,
    };
    const ranges = [_]analysis.LiveRange{
        .{ .vreg = 0, .start = 0, .end = 1, .type = .i64 },
        .{ .vreg = 1, .start = 2, .end = 3, .type = .i64 },
    };

    var result = try allocateFromRanges(allocator, one_reg_set, &.{}, &ranges);
    defer result.deinit();

    try std.testing.expectEqual(@as(u32, 0), result.spill_count);
    try std.testing.expectEqual(Allocation{ .reg = 7 }, result.get(0).?);
    try std.testing.expectEqual(Allocation{ .reg = 7 }, result.get(1).?);
}

/// Build a 4-block diamond whose only live values are the two phi arms
/// (each defined in one branch) and the merged phi:
///   b0: v_cond=1; br_if -> b1, b2
///   b1: v_x=20; br b3      b2: v_y=30; br b3
///   b3: v_p = phi[(b1,v_x),(b2,v_y)]; ret v_p
fn buildArmDiamond(func: *ir.IrFunction, allocator: std.mem.Allocator) !struct {
    v_cond: ir.VReg,
    v_x: ir.VReg,
    v_y: ir.VReg,
    v_p: ir.VReg,
} {
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();

    const v_cond = func.newVReg();
    const v_x = func.newVReg();
    const v_y = func.newVReg();
    const v_p = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_cond, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b1, .else_block = b2 } }, .type = .void });
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 20 }, .dest = v_x, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .br = b3 }, .type = .void });
    try func.getBlock(b2).append(.{ .op = .{ .iconst_32 = 30 }, .dest = v_y, .type = .i32 });
    try func.getBlock(b2).append(.{ .op = .{ .br = b3 }, .type = .void });

    const edges = try allocator.dupe(ir.Inst.PhiEdge, &.{
        .{ .block = b1, .val = v_x },
        .{ .block = b2, .val = v_y },
    });
    try func.getBlock(b3).append(.{ .op = .{ .phi = edges }, .dest = v_p, .type = .i32 });
    try func.getBlock(b3).append(.{ .op = .{ .ret = v_p }, .type = .void });

    return .{ .v_cond = v_cond, .v_x = v_x, .v_y = v_y, .v_p = v_p };
}

test "allocateSsa: diamond phi assigns every SSA value a register" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const d = try buildArmDiamond(&func, allocator);

    var result = try allocateSsa(&func, allocator, test_reg_set, &.{});
    defer result.deinit();

    try std.testing.expectEqual(@as(u32, 0), result.spill_count);
    try std.testing.expect(result.get(d.v_cond) != null);
    try std.testing.expect(result.get(d.v_x) != null);
    try std.testing.expect(result.get(d.v_y) != null);
    try std.testing.expect(result.get(d.v_p) != null);
}

test "allocateSsa: SSA phi intervals avoid the join-block spill that naive ranges force" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    _ = try buildArmDiamond(&func, allocator);

    // A single allocatable register: a value must spill exactly when two
    // ranges are simultaneously live.
    const one_reg_set: RegSet = .{
        .alloc_regs = &.{7},
        .callee_saved_indices = &.{},
        .caller_saved_indices = &.{0},
        .spill_base = 64,
        .spill_stride = 8,
    };

    const ssa_ranges = try analysis.computeSsaLiveRanges(&func, null, allocator);
    defer allocator.free(ssa_ranges);
    const naive_ranges = try analysis.computeLiveRanges(&func, allocator);
    defer allocator.free(naive_ranges);

    var ssa_res = try allocateFromRanges(allocator, one_reg_set, &.{}, ssa_ranges);
    defer ssa_res.deinit();
    var naive_res = try allocateFromRanges(allocator, one_reg_set, &.{}, naive_ranges);
    defer naive_res.deinit();

    // SSA: the two arms live in disjoint predecessors, so no two ranges
    // overlap and everything reuses the one register — zero spills.
    try std.testing.expectEqual(@as(u32, 0), ssa_res.spill_count);
    // Naive: both arms are (wrongly) live together in the join, forcing a
    // spill the SSA form avoids.
    try std.testing.expect(naive_res.spill_count > 0);
    try std.testing.expect(ssa_res.spill_count < naive_res.spill_count);
}

test "resolvePhiEdges: arm diamond maps each phi arm into the phi dest location" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const d = try buildArmDiamond(&func, allocator);

    var alloc = try allocateSsa(&func, allocator, test_reg_set, &.{});
    defer alloc.deinit();

    var res = try resolvePhiEdges(&func, &alloc, allocator);
    defer res.deinit(allocator);

    const loc_p = alloc.get(d.v_p).?;
    const loc_x = alloc.get(d.v_x).?;
    const loc_y = alloc.get(d.v_y).?;

    // One resolution per phi predecessor edge: b1->b3 and b2->b3 (blocks are
    // numbered 0..3 in creation order). Neither predecessor has a second
    // successor, so neither edge needs splitting.
    try std.testing.expectEqual(@as(usize, 2), res.edges.len);
    for (res.edges) |e| {
        try std.testing.expectEqual(@as(ir.BlockId, 3), e.succ);
        try std.testing.expect(!e.needs_split);
        try std.testing.expect(e.pred == 1 or e.pred == 2);
        const arm_loc = if (e.pred == 1) loc_x else loc_y;
        if (allocationEql(arm_loc, loc_p)) {
            // Arm already lives in the phi dest's location → no move emitted.
            try std.testing.expectEqual(@as(usize, 0), e.moves.len);
        } else {
            try std.testing.expectEqual(@as(usize, 1), e.moves.len);
            try std.testing.expect(allocationEql(e.moves[0].dst, loc_p));
            try std.testing.expect(allocationEql(e.moves[0].src, arm_loc));
        }
    }
}

test "resolvePhiEdges: flags a critical edge (predecessor with multiple successors)" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    // b0 branches to b1 AND directly to the join b2, so the b0->b2 edge is
    // critical (b0 has two successors). b1->b2 is an ordinary edge.
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();

    const v_cond = func.newVReg();
    const v_x = func.newVReg();
    const v_y = func.newVReg();
    const v_p = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_cond, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 20 }, .dest = v_x, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b1, .else_block = b2 } }, .type = .void });
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 30 }, .dest = v_y, .type = .i32 });
    try func.getBlock(b1).append(.{ .op = .{ .br = b2 }, .type = .void });

    const edges = try allocator.dupe(ir.Inst.PhiEdge, &.{
        .{ .block = b0, .val = v_x },
        .{ .block = b1, .val = v_y },
    });
    try func.getBlock(b2).append(.{ .op = .{ .phi = edges }, .dest = v_p, .type = .i32 });
    try func.getBlock(b2).append(.{ .op = .{ .ret = v_p }, .type = .void });

    var alloc = try allocateSsa(&func, allocator, test_reg_set, &.{});
    defer alloc.deinit();
    var res = try resolvePhiEdges(&func, &alloc, allocator);
    defer res.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 2), res.edges.len);
    for (res.edges) |e| {
        try std.testing.expectEqual(@as(ir.BlockId, 2), e.succ);
        if (e.pred == 0) {
            try std.testing.expect(e.needs_split); // b0 has two successors
        } else {
            try std.testing.expectEqual(@as(ir.BlockId, 1), e.pred);
            try std.testing.expect(!e.needs_split);
        }
    }
}

test "measurePhiSpillDelta: null without phis; SSA never spills more than naive" {
    const allocator = std.testing.allocator;

    // A phi-free function yields no measurement.
    {
        var func = ir.IrFunction.init(allocator, 0, 0, 0);
        defer func.deinit();
        const b0 = try func.newBlock();
        const v0 = func.newVReg();
        try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0, .type = .i32 });
        try func.getBlock(b0).append(.{ .op = .{ .ret = v0 }, .type = .void });
        try std.testing.expect((try measurePhiSpillDelta(&func, allocator)) == null);
    }

    // The arm diamond has one phi; SSA intervals are a subset of the naive
    // ones, so SSA can never spill more.
    {
        var func = ir.IrFunction.init(allocator, 0, 0, 0);
        defer func.deinit();
        _ = try buildArmDiamond(&func, allocator);
        const d = (try measurePhiSpillDelta(&func, allocator)).?;
        try std.testing.expectEqual(@as(u32, 1), d.phis);
        try std.testing.expect(d.ssa_spills <= d.naive_spills);
        // SSA intervals are a subset under the call-clobber model too.
        try std.testing.expect(d.ssa_spills_xcall <= d.naive_spills_xcall);
    }
}

test "computeSpillMetric: counts spilled vregs, slots, traffic, and callee-saved use" {
    const allocator = std.testing.allocator;
    const reg_set: RegSet = .{
        .alloc_regs = &.{ 10, 11, 12 },
        .callee_saved_indices = &.{2}, // physreg 12 is callee-saved
        .caller_saved_indices = &.{ 0, 1 }, // physregs 10, 11 are caller-saved
        .spill_base = 0,
        .spill_stride = 8,
    };

    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const block = func.getBlock(b0);

    const v0 = func.newVReg(); // spilled scalar: 1 def + 2 uses
    const v1 = func.newVReg(); // caller-saved reg
    const v2 = func.newVReg(); // spilled v128: 1 def + 1 use
    const v3 = func.newVReg(); // callee-saved reg
    const v4 = func.newVReg();
    const v5 = func.newVReg();

    try block.append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 2 }, .dest = v1, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v3, .type = .i32 });
    try block.append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v3 } }, .dest = v4, .type = .i32 });
    try block.append(.{ .op = .{ .v128_const = 0 }, .dest = v2, .type = .v128 });
    try block.append(.{ .op = .{ .v128_not = v2 }, .dest = v5, .type = .v128 });
    try block.append(.{ .op = .{ .ret = v4 }, .type = .void });

    // Ranges only supply per-vreg types for the scalar/v128 split.
    const ranges = [_]analysis.LiveRange{
        .{ .vreg = v0, .start = 0, .end = 4, .type = .i32 },
        .{ .vreg = v2, .start = 4, .end = 5, .type = .v128 },
    };

    // Hand-built allocation: deterministic placement independent of the
    // linear-scan decisions, so the metric's accounting is isolated.
    var result: AllocResult = .{
        .assignments = std.AutoHashMap(ir.VReg, Allocation).init(allocator),
        .spill_count = 3,
        .remat = std.AutoHashMap(ir.VReg, RematDef).init(allocator),
    };
    defer result.deinit();
    try result.assignments.put(v0, .{ .stack = 0 });
    try result.assignments.put(v1, .{ .reg = 10 });
    try result.assignments.put(v2, .{ .stack = 8 });
    try result.assignments.put(v3, .{ .reg = 12 }); // callee-saved
    try result.assignments.put(v4, .{ .reg = 11 });
    try result.assignments.put(v5, .{ .reg = 11 });

    const m = try computeSpillMetric(allocator, &func, reg_set, &ranges, &result);
    try std.testing.expectEqual(@as(u32, 2), m.spilled_vregs);
    try std.testing.expectEqual(@as(u32, 1), m.spilled_vregs_scalar);
    try std.testing.expectEqual(@as(u32, 1), m.spilled_vregs_v128);
    try std.testing.expectEqual(@as(u32, 1), m.slots_scalar);
    try std.testing.expectEqual(@as(u32, 2), m.slots_v128);
    try std.testing.expectEqual(@as(u32, 3), m.spill_loads); // v0 ×2 + v2 ×1
    try std.testing.expectEqual(@as(u32, 2), m.spill_stores); // v0 + v2 defs
    try std.testing.expectEqual(@as(u32, 0), m.remat_vregs);
    try std.testing.expectEqual(@as(u32, 1), m.callee_saved_used); // physreg 12
}

test "SpillMetric.add: merges scalar and v128 sub-metrics field-wise" {
    const a = SpillMetric{
        .spilled_vregs = 3,
        .spilled_vregs_scalar = 3,
        .slots_scalar = 3,
        .spill_loads = 9,
        .spill_stores = 3,
        .remat_vregs = 1,
        .callee_saved_used = 4,
    };
    const b = SpillMetric{
        .spilled_vregs = 2,
        .spilled_vregs_v128 = 2,
        .slots_v128 = 4,
        .spill_loads = 5,
        .spill_stores = 2,
        .callee_saved_used = 1,
    };
    const m = a.add(b);
    try std.testing.expectEqual(@as(u32, 5), m.spilled_vregs);
    try std.testing.expectEqual(@as(u32, 3), m.spilled_vregs_scalar);
    try std.testing.expectEqual(@as(u32, 2), m.spilled_vregs_v128);
    try std.testing.expectEqual(@as(u32, 3), m.slots_scalar);
    try std.testing.expectEqual(@as(u32, 4), m.slots_v128);
    try std.testing.expectEqual(@as(u32, 14), m.spill_loads);
    try std.testing.expectEqual(@as(u32, 5), m.spill_stores);
    try std.testing.expectEqual(@as(u32, 1), m.remat_vregs);
    try std.testing.expectEqual(@as(u32, 5), m.callee_saved_used);
    // Adding a zero metric is the identity.
    const m2 = m.add(.{});
    try std.testing.expectEqual(m.spilled_vregs, m2.spilled_vregs);
    try std.testing.expectEqual(m.spill_loads, m2.spill_loads);
    try std.testing.expectEqual(m.callee_saved_used, m2.callee_saved_used);
}

test "computeSpillMetric: no spills yields an all-zero metric" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const block = func.getBlock(b0);
    const v0 = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 7 }, .dest = v0, .type = .i32 });
    try block.append(.{ .op = .{ .ret = v0 }, .type = .void });

    const ranges = [_]analysis.LiveRange{
        .{ .vreg = v0, .start = 0, .end = 1, .type = .i32 },
    };
    var result = try allocateFromRanges(allocator, test_reg_set, &.{}, &ranges);
    defer result.deinit();

    const m = try computeSpillMetric(allocator, &func, test_reg_set, &ranges, &result);
    try std.testing.expectEqual(@as(u32, 0), m.spilled_vregs);
    try std.testing.expectEqual(@as(u32, 0), m.spill_loads);
    try std.testing.expectEqual(@as(u32, 0), m.spill_stores);
    try std.testing.expectEqual(@as(u32, 0), m.callee_saved_used);
}

test "allocate: no spills with few live values" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const block0 = func.getBlock(b0);

    // Create a chain of operations: each value used once then dead
    var prev = func.newVReg();
    try block0.append(.{ .op = .{ .iconst_32 = 1 }, .dest = prev });
    for (0..8) |_| {
        const next_val = func.newVReg();
        const imm = func.newVReg();
        try block0.append(.{ .op = .{ .iconst_32 = 1 }, .dest = imm });
        try block0.append(.{ .op = .{ .add = .{ .lhs = prev, .rhs = imm } }, .dest = next_val });
        prev = next_val;
    }
    try block0.append(.{ .op = .{ .ret = prev } });

    var result = try allocate(&func, allocator, test_reg_set, &.{});
    defer result.deinit();

    // Low register pressure — no spills expected
    try std.testing.expectEqual(@as(u32, 0), result.spill_count);
}

test "allocate: spills when pressure exceeds registers" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const block0 = func.getBlock(b0);

    // Create 15 values all live simultaneously (more than 9 allocatable regs)
    var vregs: [15]ir.VReg = undefined;
    for (0..15) |i| {
        vregs[i] = func.newVReg();
        try block0.append(.{ .op = .{ .iconst_32 = @intCast(i) }, .dest = vregs[i] });
    }
    // Use all of them in pairs to keep them live
    var sum = vregs[0];
    for (1..15) |i| {
        const next = func.newVReg();
        try block0.append(.{ .op = .{ .add = .{ .lhs = sum, .rhs = vregs[i] } }, .dest = next });
        sum = next;
    }
    try block0.append(.{ .op = .{ .ret = sum } });

    var result = try allocate(&func, allocator, test_reg_set, &.{});
    defer result.deinit();

    // Should have some spills OR remats (15 values alive > 9 registers).
    // With #542, iconst_32 defs that would otherwise spill are
    // rematerialised at use sites instead, so spill_count drops to 0
    // and the pressure shows up in `remat.count()` instead.
    try std.testing.expect(result.spill_count > 0 or result.remat.count() > 0);

    // All VRegs should still have an allocation (reg, stack, or remat)
    for (vregs) |v| {
        try std.testing.expect(result.get(v) != null or result.isRemat(v));
    }
}

test "allocateFromRanges: call-spanning intervals avoid caller-saved registers" {
    const allocator = std.testing.allocator;
    const mixed_reg_set: RegSet = .{
        .alloc_regs = &.{ 0, 19 },
        .callee_saved_indices = &.{1},
        .caller_saved_indices = &.{0},
        .spill_base = 128,
        .spill_stride = 8,
    };
    const ranges = [_]analysis.LiveRange{
        .{ .vreg = 0, .start = 0, .end = 4, .type = .i64 },
        .{ .vreg = 1, .start = 1, .end = 2, .type = .i64 },
    };
    const clobbers = [_]ClobberPoint{
        .{ .pos = 3, .regs_clobbered = 0b01 },
    };

    var result = try allocateFromRanges(allocator, mixed_reg_set, &clobbers, &ranges);
    defer result.deinit();

    try std.testing.expectEqual(Allocation{ .reg = 19 }, result.get(0).?);
    try std.testing.expectEqual(Allocation{ .reg = 0 }, result.get(1).?);
    try std.testing.expectEqual(@as(u32, 0), result.spill_count);
}

test "allocateFromRanges: v128 spills consume two aligned slots" {
    const allocator = std.testing.allocator;
    const one_reg_set: RegSet = .{
        .alloc_regs = &.{0},
        .callee_saved_indices = &.{},
        .caller_saved_indices = &.{0},
        .spill_base = 8,
        .spill_stride = 8,
    };
    const ranges = [_]analysis.LiveRange{
        .{ .vreg = 0, .start = 0, .end = 10, .type = .v128 },
        .{ .vreg = 1, .start = 1, .end = 9, .type = .i64 },
        .{ .vreg = 2, .start = 2, .end = 8, .type = .v128 },
    };

    var result = try allocateFromRanges(allocator, one_reg_set, &.{}, &ranges);
    defer result.deinit();

    try std.testing.expectEqual(@as(u32, 4), result.spill_count);
    try std.testing.expectEqual(Allocation{ .stack = 16 }, result.get(0).?);
    try std.testing.expectEqual(Allocation{ .stack = 32 }, result.get(1).?);
    try std.testing.expectEqual(Allocation{ .reg = 0 }, result.get(2).?);
}

test "allocateFromRanges: 24-register v128 pool holds 12 live vectors without spills" {
    const allocator = std.testing.allocator;
    const regs = [_]PhysReg{
        0,  1,  2,  3,  4,  5,  6,  7,
        16, 17, 18, 19, 20, 21, 22, 23,
        24, 25, 26, 27, 28, 29, 30, 31,
    };
    const indices = [_]u8{
        0,  1,  2,  3,  4,  5,  6,  7,
        8,  9,  10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23,
    };
    const vreg_set: RegSet = .{
        .alloc_regs = &regs,
        .callee_saved_indices = &.{},
        .caller_saved_indices = &indices,
        .spill_base = 128,
        .spill_stride = 8,
    };
    var ranges: [12]analysis.LiveRange = undefined;
    for (&ranges, 0..) |*range, i| {
        range.* = .{
            .vreg = @intCast(i),
            .start = @intCast(i),
            .end = 100,
            .type = .v128,
        };
    }

    var result = try allocateFromRanges(allocator, vreg_set, &.{}, &ranges);
    defer result.deinit();

    try std.testing.expectEqual(@as(u32, 0), result.spill_count);
    for (0..12) |i| {
        try std.testing.expect(result.get(@intCast(i)).? == .reg);
    }
}

test "allocateFromRangesWithHints: hint honored when target reg is free" {
    const allocator = std.testing.allocator;
    const ranges = [_]analysis.LiveRange{
        .{ .vreg = 0, .start = 0, .end = 1, .type = .i64 },
    };
    // Without a hint, the first caller-saved index (0 → physreg 2 = rdx)
    // would be picked. Hint to index 4 (physreg 8 = r8) instead.
    const hints = [_]Hint{.{ .vreg = 0, .reg_idx = 4 }};

    var result = try allocateFromRangesWithHints(
        allocator,
        test_reg_set,
        &.{},
        &ranges,
        &hints,
    );
    defer result.deinit();

    try std.testing.expectEqual(Allocation{ .reg = 8 }, result.get(0).?);
}

test "allocateFromRangesWithHints: hint silently ignored when target reg is busy" {
    const allocator = std.testing.allocator;
    // vreg 0 is allocated first into physreg 8 (idx 4) via a hint.
    // vreg 1 is then hinted to the same idx 4, but it's still in use,
    // so the allocator must fall back without erroring.
    const ranges = [_]analysis.LiveRange{
        .{ .vreg = 0, .start = 0, .end = 5, .type = .i64 },
        .{ .vreg = 1, .start = 1, .end = 3, .type = .i64 },
    };
    const hints = [_]Hint{
        .{ .vreg = 0, .reg_idx = 4 },
        .{ .vreg = 1, .reg_idx = 4 },
    };

    var result = try allocateFromRangesWithHints(
        allocator,
        test_reg_set,
        &.{},
        &ranges,
        &hints,
    );
    defer result.deinit();

    try std.testing.expectEqual(Allocation{ .reg = 8 }, result.get(0).?);
    // vreg 1 must have landed somewhere else (not idx 4 → physreg 8).
    const a1 = result.get(1).?;
    try std.testing.expect(a1 == .reg);
    try std.testing.expect(a1.reg != 8);
    try std.testing.expectEqual(@as(u32, 0), result.spill_count);
}

test "allocateFromRangesWithHints: hint ignored when target is clobbered inside range" {
    const allocator = std.testing.allocator;
    // Range [0, 4] spans a clobber at pos 2 that destroys idx 0
    // (caller-saved). The hint targets idx 0; it must be rejected and
    // the allocator must fall back to a callee-saved register.
    const ranges = [_]analysis.LiveRange{
        .{ .vreg = 0, .start = 0, .end = 4, .type = .i64 },
    };
    const clobbers = [_]ClobberPoint{
        .{ .pos = 2, .regs_clobbered = 0b1 }, // clobbers idx 0
    };
    const hints = [_]Hint{.{ .vreg = 0, .reg_idx = 0 }};

    var result = try allocateFromRangesWithHints(
        allocator,
        test_reg_set,
        &clobbers,
        &ranges,
        &hints,
    );
    defer result.deinit();

    const a = result.get(0).?;
    try std.testing.expect(a == .reg);
    // Hint (idx 0 → physreg 2 = rdx) was unsafe; allocator must have
    // chosen a callee-saved physreg. Callee-saved phys regs in
    // test_reg_set are alloc_regs[1, 6, 7, 8, 9] = {3, 12, 13, 14, 15}.
    try std.testing.expect(a.reg != 2);
}

test "allocateFromRangesWithHints: duplicate hints — first wins" {
    const allocator = std.testing.allocator;
    const ranges = [_]analysis.LiveRange{
        .{ .vreg = 0, .start = 0, .end = 1, .type = .i64 },
    };
    // Both hints target free safe registers; the first should be honored.
    const hints = [_]Hint{
        .{ .vreg = 0, .reg_idx = 4 }, // physreg 8 = r8
        .{ .vreg = 0, .reg_idx = 5 }, // physreg 9 = r9
    };

    var result = try allocateFromRangesWithHints(
        allocator,
        test_reg_set,
        &.{},
        &ranges,
        &hints,
    );
    defer result.deinit();

    try std.testing.expectEqual(Allocation{ .reg = 8 }, result.get(0).?);
}

test "allocateFromRangesWithHints: empty hint list behaves like allocateFromRanges" {
    const allocator = std.testing.allocator;
    const ranges = [_]analysis.LiveRange{
        .{ .vreg = 0, .start = 0, .end = 1, .type = .i64 },
        .{ .vreg = 1, .start = 0, .end = 1, .type = .i64 },
    };

    var result_a = try allocateFromRangesWithHints(
        allocator,
        test_reg_set,
        &.{},
        &ranges,
        &.{},
    );
    defer result_a.deinit();
    var result_b = try allocateFromRanges(allocator, test_reg_set, &.{}, &ranges);
    defer result_b.deinit();

    try std.testing.expectEqual(result_a.get(0).?, result_b.get(0).?);
    try std.testing.expectEqual(result_a.get(1).?, result_b.get(1).?);
}

// ── Loop-depth-weighted eviction (issue #382) ───────────────────────────

test "allocateFromRanges: cold vreg evicted over hot vreg under pressure" {
    // Two-register pool with one free-reg conflict. Both candidates are
    // longer than the incoming range, so the old end-only heuristic
    // would pick whichever has the larger `.end`. Here we set the
    // *cold* candidate to have the larger end and the *hot* candidate
    // (max_loop_depth > 0) to have the smaller end. The new heuristic
    // must still evict the cold one because it is at depth 0.
    const allocator = std.testing.allocator;
    const two_reg_set: RegSet = .{
        .alloc_regs = &.{ 7, 8 },
        .callee_saved_indices = &.{},
        .caller_saved_indices = &.{ 0, 1 },
        .spill_base = 64,
        .spill_stride = 8,
    };
    // vreg 0: cold (depth 0), end=100 → would be the legacy eviction
    // pick because it has the largest end.
    // vreg 1: hot (depth 2), end=60 → legacy heuristic would *keep* it
    // (smaller end) but it's already what we want; flipped end values
    // below ensure we're really testing the depth signal, not a happy
    // accident.
    // vreg 2: incoming, start=2, end=10 → forces eviction because both
    // registers are taken at this point.
    const ranges = [_]analysis.LiveRange{
        .{ .vreg = 0, .start = 0, .end = 100, .type = .i64, .max_loop_depth = 0 },
        .{ .vreg = 1, .start = 1, .end = 60, .type = .i64, .max_loop_depth = 2 },
        .{ .vreg = 2, .start = 2, .end = 10, .type = .i64, .max_loop_depth = 0 },
    };

    var result = try allocateFromRanges(allocator, two_reg_set, &.{}, &ranges);
    defer result.deinit();

    // The hot vreg (1) must remain in a register; the cold vreg (0)
    // must have been spilled.
    try std.testing.expect(result.get(1).? == .reg);
    try std.testing.expect(result.get(0).? == .stack);
    // And vreg 2 (the one that triggered eviction) must have taken
    // vreg 0's slot.
    try std.testing.expect(result.get(2).? == .reg);
    try std.testing.expectEqual(@as(u32, 1), result.spill_count);
}

test "allocateFromRanges: tie on loop depth falls back to longest end" {
    // When all active intervals share the same loop depth, the
    // heuristic must reproduce the original Poletto–Sarkar rule
    // (evict the longest-remaining).
    const allocator = std.testing.allocator;
    const two_reg_set: RegSet = .{
        .alloc_regs = &.{ 7, 8 },
        .callee_saved_indices = &.{},
        .caller_saved_indices = &.{ 0, 1 },
        .spill_base = 64,
        .spill_stride = 8,
    };
    const ranges = [_]analysis.LiveRange{
        .{ .vreg = 0, .start = 0, .end = 50, .type = .i64, .max_loop_depth = 1 },
        .{ .vreg = 1, .start = 1, .end = 100, .type = .i64, .max_loop_depth = 1 },
        .{ .vreg = 2, .start = 2, .end = 10, .type = .i64, .max_loop_depth = 1 },
    };

    var result = try allocateFromRanges(allocator, two_reg_set, &.{}, &ranges);
    defer result.deinit();

    // Both candidates share depth 1; the longer one (vreg 1, end=100)
    // must be evicted, matching the pre-change behavior.
    try std.testing.expect(result.get(0).? == .reg);
    try std.testing.expect(result.get(1).? == .stack);
    try std.testing.expect(result.get(2).? == .reg);
    try std.testing.expectEqual(@as(u32, 1), result.spill_count);
}

test "allocateFromRanges: hot incoming range (depth >= 2) respects hot actives" {
    // The incoming range is itself inside a deep inner loop (depth 2),
    // so the hot-loop protection kicks in: refuse to evict any active
    // hotter than the newcomer. With both actives at depth 3 and 2
    // (both ≥ newcomer's depth 2), neither is a valid eviction
    // candidate — the newcomer spills itself.
    //
    // Mirrors the supervisor-gated rule from PR #440 follow-up: the
    // depth-aware defense only fires for genuinely deep inner-loop
    // newcomers (`max_loop_depth >= 2`).
    const allocator = std.testing.allocator;
    const two_reg_set: RegSet = .{
        .alloc_regs = &.{ 7, 8 },
        .callee_saved_indices = &.{},
        .caller_saved_indices = &.{ 0, 1 },
        .spill_base = 64,
        .spill_stride = 8,
    };
    const ranges = [_]analysis.LiveRange{
        .{ .vreg = 0, .start = 0, .end = 100, .type = .i64, .max_loop_depth = 3 },
        .{ .vreg = 1, .start = 1, .end = 80, .type = .i64, .max_loop_depth = 2 },
        // Incoming range at depth 2 — same depth as vreg 1 but strictly
        // colder than vreg 0. The filter `ai.depth > range.depth` skips
        // vreg 0 (hotter) but keeps vreg 1 (same depth). vreg 1 has
        // larger end than the newcomer (80 > 50) so it's a valid
        // candidate — wait, vreg 1's depth = newcomer's depth, so
        // priority falls back to "largest end" within the same depth.
        // Both eligible candidates (only vreg 1 here) keep the
        // newcomer in a register.
        .{ .vreg = 2, .start = 2, .end = 50, .type = .i64, .max_loop_depth = 2 },
    };

    var result = try allocateFromRanges(allocator, two_reg_set, &.{}, &ranges);
    defer result.deinit();

    // vreg 0 (depth 3) is protected from the depth-2 newcomer.
    // vreg 1 (depth 2, end=80) is the only eligible candidate; it gets
    // evicted to make room for the newcomer.
    try std.testing.expect(result.get(0).? == .reg);
    try std.testing.expect(result.get(1).? == .stack);
    try std.testing.expect(result.get(2).? == .reg);
    try std.testing.expectEqual(@as(u32, 1), result.spill_count);
}

test "allocateFromRanges: shallow incoming range (depth < 2) falls back to largest-end rule" {
    // The incoming range is *not* inside a deep loop (depth 0), so the
    // hot-loop protection is bypassed and the pre-change
    // Poletto–Sarkar "largest remaining" rule applies. This restores
    // the eviction behavior PR #440 originally regressed on x86_64.
    const allocator = std.testing.allocator;
    const two_reg_set: RegSet = .{
        .alloc_regs = &.{ 7, 8 },
        .callee_saved_indices = &.{},
        .caller_saved_indices = &.{ 0, 1 },
        .spill_base = 64,
        .spill_stride = 8,
    };
    const ranges = [_]analysis.LiveRange{
        // vreg 0 is hot (depth 3) with largest end (100). Under the
        // shallow-newcomer rule it MUST still be evicted: x86_64
        // CoreMark regressed precisely because shallow merge-block
        // vregs were being spilled to protect actives like this one
        // that don't actually pay per-iteration spill cost.
        .{ .vreg = 0, .start = 0, .end = 100, .type = .i64, .max_loop_depth = 3 },
        .{ .vreg = 1, .start = 1, .end = 80, .type = .i64, .max_loop_depth = 2 },
        // Shallow incoming (depth 0) — gate triggers pre-change rule.
        .{ .vreg = 2, .start = 2, .end = 50, .type = .i64, .max_loop_depth = 0 },
    };

    var result = try allocateFromRanges(allocator, two_reg_set, &.{}, &ranges);
    defer result.deinit();

    // Largest-end active (vreg 0, end=100) is evicted; the shallow
    // newcomer takes its register.
    try std.testing.expect(result.get(0).? == .stack);
    try std.testing.expect(result.get(1).? == .reg);
    try std.testing.expect(result.get(2).? == .reg);
    try std.testing.expectEqual(@as(u32, 1), result.spill_count);
}

// ── coalesceMoves tests (issue #386) ────────────────────────────────────

test "coalesceMoves: empty hint list is a no-op" {
    const allocator = std.testing.allocator;
    const ranges = [_]analysis.LiveRange{
        .{ .vreg = 0, .start = 0, .end = 2, .type = .i64 },
        .{ .vreg = 1, .start = 3, .end = 5, .type = .i64 },
    };
    var result = try allocateFromRanges(allocator, test_reg_set, &.{}, &ranges);
    defer result.deinit();
    const before0 = result.get(0).?;
    const before1 = result.get(1).?;

    const n = try coalesceMoves(allocator, &result, test_reg_set, &.{}, &ranges, &.{});
    try std.testing.expectEqual(@as(u32, 0), n);
    try std.testing.expectEqual(before0, result.get(0).?);
    try std.testing.expectEqual(before1, result.get(1).?);
}

test "coalesceMoves: dest retargeted to src's physreg when ranges don't conflict" {
    const allocator = std.testing.allocator;
    // vreg 0 is defined at pos 0 and dies at pos 2 (the reinterpret).
    // vreg 1 (the reinterpret dest) is defined at pos 2 and lives to 5.
    // Their live ranges abut but do not overlap → coalescable.
    const ranges = [_]analysis.LiveRange{
        .{ .vreg = 0, .start = 0, .end = 2, .type = .i64 },
        .{ .vreg = 1, .start = 2, .end = 5, .type = .i64 },
    };
    var result = try allocateFromRanges(allocator, test_reg_set, &.{}, &ranges);
    defer result.deinit();

    // Sanity: linear-scan picked different physregs (overlap at pos 2 in
    // its expire-vs-assign rule keeps them apart by default).
    const r0_before = result.get(0).?.reg;
    const r1_before = result.get(1).?.reg;
    try std.testing.expect(r0_before != r1_before);

    const copy_hints = [_]CopyHint{.{ .dest = 1, .src = 0 }};
    const n = try coalesceMoves(allocator, &result, test_reg_set, &.{}, &ranges, &copy_hints);
    try std.testing.expectEqual(@as(u32, 1), n);
    // vreg 1 now lives on vreg 0's physreg.
    try std.testing.expectEqual(r0_before, result.get(1).?.reg);
    // vreg 0's assignment is unchanged.
    try std.testing.expectEqual(r0_before, result.get(0).?.reg);
}

test "coalesceMoves: refuses to coalesce when ranges overlap on src's reg" {
    const allocator = std.testing.allocator;
    // Three vregs all live simultaneously [0..10]: linear scan gives
    // each a distinct physreg. Adding a copy hint (dest=2, src=0) must
    // be rejected — vreg 2 is alive while vreg 0 still holds its reg.
    const ranges = [_]analysis.LiveRange{
        .{ .vreg = 0, .start = 0, .end = 10, .type = .i64 },
        .{ .vreg = 1, .start = 1, .end = 9, .type = .i64 },
        .{ .vreg = 2, .start = 2, .end = 8, .type = .i64 },
    };
    var result = try allocateFromRanges(allocator, test_reg_set, &.{}, &ranges);
    defer result.deinit();
    const r2_before = result.get(2).?;

    const copy_hints = [_]CopyHint{.{ .dest = 2, .src = 0 }};
    const n = try coalesceMoves(allocator, &result, test_reg_set, &.{}, &ranges, &copy_hints);
    try std.testing.expectEqual(@as(u32, 0), n);
    try std.testing.expectEqual(r2_before, result.get(2).?);
}

test "coalesceMoves: already-equal physregs counted as no-op" {
    const allocator = std.testing.allocator;
    // One-register set forces vreg 0 and vreg 1 onto the same physreg
    // (non-overlapping ranges reuse via linear-scan expiration).
    const one_reg_set: RegSet = .{
        .alloc_regs = &.{7},
        .callee_saved_indices = &.{},
        .caller_saved_indices = &.{0},
        .spill_base = 64,
        .spill_stride = 8,
    };
    const ranges = [_]analysis.LiveRange{
        .{ .vreg = 0, .start = 0, .end = 1, .type = .i64 },
        .{ .vreg = 1, .start = 2, .end = 3, .type = .i64 },
    };
    var result = try allocateFromRanges(allocator, one_reg_set, &.{}, &ranges);
    defer result.deinit();
    try std.testing.expectEqual(Allocation{ .reg = 7 }, result.get(0).?);
    try std.testing.expectEqual(Allocation{ .reg = 7 }, result.get(1).?);

    const copy_hints = [_]CopyHint{.{ .dest = 1, .src = 0 }};
    const n = try coalesceMoves(allocator, &result, one_reg_set, &.{}, &ranges, &copy_hints);
    try std.testing.expectEqual(@as(u32, 0), n);
}

test "coalesceMoves: refuses when src's reg is clobbered inside dest's range" {
    const allocator = std.testing.allocator;
    // vreg 0 in physreg 2 (alloc index 0, caller-saved) [0..1]; vreg 1
    // dest [1..4] spans a clobber at pos 2 that destroys index 0. A
    // hint (dest=1, src=0) would put vreg 1 on physreg 2 — but the
    // clobber would corrupt it mid-range, so coalesce must refuse.
    const ranges = [_]analysis.LiveRange{
        .{ .vreg = 0, .start = 0, .end = 2, .type = .i64 },
        .{ .vreg = 1, .start = 2, .end = 5, .type = .i64 },
    };
    // Hand-build assignments to control placement deterministically.
    var result: AllocResult = .{
        .assignments = std.AutoHashMap(ir.VReg, Allocation).init(allocator),
        .spill_count = 0,
        .remat = std.AutoHashMap(ir.VReg, RematDef).init(allocator),
    };
    defer result.deinit();
    try result.assignments.put(0, .{ .reg = 2 });
    try result.assignments.put(1, .{ .reg = 3 });

    const clobbers = [_]ClobberPoint{
        .{ .pos = 1, .regs_clobbered = 0b10 }, // clobbers idx 1 = physreg 3 inside src's range [0..2]
        .{ .pos = 3, .regs_clobbered = 0b1 }, // clobbers idx 0 = physreg 2 inside dest's range [2..5]
    };
    const copy_hints = [_]CopyHint{.{ .dest = 1, .src = 0 }};
    const n = try coalesceMoves(allocator, &result, test_reg_set, &clobbers, &ranges, &copy_hints);
    try std.testing.expectEqual(@as(u32, 0), n);
    try std.testing.expectEqual(Allocation{ .reg = 3 }, result.get(1).?);
}

test "coalesceMoves: bidirectional fallback retargets src to dest's reg and supports allow_dest_overlap" {
    const allocator = std.testing.allocator;
    const ranges = [_]analysis.LiveRange{
        .{ .vreg = 0, .start = 2, .end = 3, .type = .i64 },
        .{ .vreg = 1, .start = 0, .end = 4, .type = .i64 },
    };
    var result: AllocResult = .{
        .assignments = std.AutoHashMap(ir.VReg, Allocation).init(allocator),
        .spill_count = 0,
        .remat = std.AutoHashMap(ir.VReg, RematDef).init(allocator),
    };
    defer result.deinit();
    try result.assignments.put(0, .{ .reg = 2 });
    try result.assignments.put(1, .{ .reg = 3 });

    const clobbers = [_]ClobberPoint{
        .{ .pos = 1, .regs_clobbered = 0b1 }, // clobbers physreg 2 inside dest's range [0..4], outside src's [2..3]
    };
    const copy_hints = [_]CopyHint{.{ .dest = 1, .src = 0, .allow_dest_overlap = true }};
    const n = try coalesceMoves(allocator, &result, test_reg_set, &clobbers, &ranges, &copy_hints);
    try std.testing.expectEqual(@as(u32, 1), n);
    try std.testing.expectEqual(Allocation{ .reg = 3 }, result.get(0).?);
    try std.testing.expectEqual(Allocation{ .reg = 3 }, result.get(1).?);
}

test "coalesceMoves: spilled endpoints are skipped" {
    const allocator = std.testing.allocator;
    const one_reg_set: RegSet = .{
        .alloc_regs = &.{7},
        .callee_saved_indices = &.{},
        .caller_saved_indices = &.{0},
        .spill_base = 64,
        .spill_stride = 8,
    };
    // Two overlapping ranges, only one physreg → one must spill.
    const ranges = [_]analysis.LiveRange{
        .{ .vreg = 0, .start = 0, .end = 5, .type = .i64 },
        .{ .vreg = 1, .start = 1, .end = 4, .type = .i64 },
    };
    var result = try allocateFromRanges(allocator, one_reg_set, &.{}, &ranges);
    defer result.deinit();
    const before0 = result.get(0).?;
    const before1 = result.get(1).?;

    const copy_hints = [_]CopyHint{.{ .dest = 1, .src = 0 }};
    const n = try coalesceMoves(allocator, &result, one_reg_set, &.{}, &ranges, &copy_hints);
    try std.testing.expectEqual(@as(u32, 0), n);
    try std.testing.expectEqual(before0, result.get(0).?);
    try std.testing.expectEqual(before1, result.get(1).?);
}

test "coalesceMoves: two-step chain coalesces both hints" {
    const allocator = std.testing.allocator;
    // Use a one-reg pool variant: with multiple physregs available the
    // strict-< expiration in linear-scan tends to put non-overlapping
    // intervals on distinct fresh regs, which makes setting up a
    // "chained coalesce" scenario depend on subtle ordering. Instead,
    // build the AllocResult by hand to model exactly the scenario we
    // want: vreg 0 on physreg 2, vreg 1 on physreg 3, vreg 2 on
    // physreg 8, all non-overlapping lifetimes that each abut.
    const ranges = [_]analysis.LiveRange{
        .{ .vreg = 0, .start = 0, .end = 4, .type = .i64 },
        .{ .vreg = 1, .start = 5, .end = 8, .type = .i64 },
        .{ .vreg = 2, .start = 9, .end = 12, .type = .i64 },
    };
    var result: AllocResult = .{
        .assignments = std.AutoHashMap(ir.VReg, Allocation).init(allocator),
        .spill_count = 0,
        .remat = std.AutoHashMap(ir.VReg, RematDef).init(allocator),
    };
    defer result.deinit();
    try result.assignments.put(0, .{ .reg = 2 });
    try result.assignments.put(1, .{ .reg = 3 });
    try result.assignments.put(2, .{ .reg = 8 });

    const copy_hints = [_]CopyHint{
        .{ .dest = 1, .src = 0 },
        .{ .dest = 2, .src = 1 },
    };
    const n = try coalesceMoves(allocator, &result, test_reg_set, &.{}, &ranges, &copy_hints);
    // After hint 1, vreg 1 moves to physreg 2 (vreg 0's reg). After
    // hint 2, vreg 2 — whose range [9..12] doesn't overlap either
    // vreg 0 [0..4] or vreg 1 [5..8] — moves to physreg 2 as well.
    try std.testing.expectEqual(@as(u32, 2), n);
    try std.testing.expectEqual(Allocation{ .reg = 2 }, result.get(0).?);
    try std.testing.expectEqual(Allocation{ .reg = 2 }, result.get(1).?);
    try std.testing.expectEqual(Allocation{ .reg = 2 }, result.get(2).?);
}

// ── #542: rematerialisation of cheap defs ────────────────────────────

test "remat: iconst_32 def is classified" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const b = try func.newBlock();
    const v0 = func.newVReg();
    try func.getBlock(b).append(.{ .op = .{ .iconst_32 = 42 }, .dest = v0, .type = .i32 });
    var c = try classifyRematCandidates(allocator, &func);
    defer c.deinit();
    try std.testing.expect(c.contains(v0));
    try std.testing.expectEqual(RematDef{ .iconst_32 = 42 }, c.get(v0).?);
}

test "remat: spilled iconst becomes remat (not stack)" {
    const allocator = std.testing.allocator;
    // Tiny reg pool — pressure forces spill.
    const tiny: RegSet = .{
        .alloc_regs = &.{ 0, 1 },
        .callee_saved_indices = &.{},
        .caller_saved_indices = &.{ 0, 1 },
        .spill_base = 64,
        .spill_stride = 8,
    };
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const b = try func.newBlock();
    const block = func.getBlock(b);
    // Three iconst defs all live simultaneously; need to spill 1.
    const a = func.newVReg();
    const c = func.newVReg();
    const d = func.newVReg();
    try block.append(.{ .op = .{ .iconst_32 = 1 }, .dest = a, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 2 }, .dest = c, .type = .i32 });
    try block.append(.{ .op = .{ .iconst_32 = 3 }, .dest = d, .type = .i32 });
    // Keep all three live to the end.
    const s1 = func.newVReg();
    try block.append(.{ .op = .{ .add = .{ .lhs = a, .rhs = c } }, .dest = s1, .type = .i32 });
    const s2 = func.newVReg();
    try block.append(.{ .op = .{ .add = .{ .lhs = s1, .rhs = d } }, .dest = s2, .type = .i32 });
    try block.append(.{ .op = .{ .ret = s2 } });

    var result = try allocate(&func, allocator, tiny, &.{});
    defer result.deinit();
    // At least one iconst should have been rematerialised, NOT spilled.
    try std.testing.expect(result.remat.count() > 0);
    // The iconst inputs must not occupy spill slots.
    for ([_]ir.VReg{ a, c, d }) |v| {
        try std.testing.expect(!result.isRemat(v) or result.get(v) == null);
    }
    // Each rematerialised vreg has no `.stack`/`.reg` assignment.
    var it = result.remat.iterator();
    while (it.next()) |entry| {
        try std.testing.expect(result.get(entry.key_ptr.*) == null);
    }
}

test "remat: tiny functions skip classification (coldstart guard)" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const b = try func.newBlock();
    const v0 = func.newVReg();
    try func.getBlock(b).append(.{ .op = .{ .iconst_32 = 7 }, .dest = v0, .type = .i32 });
    try func.getBlock(b).append(.{ .op = .{ .ret = v0 } });
    var result = try allocate(&func, allocator, test_reg_set, &.{});
    defer result.deinit();
    // next_vreg (1) ≤ alloc_regs.len (9): classification is skipped,
    // and the iconst gets a register, not remat.
    try std.testing.expectEqual(@as(u32, 0), result.remat.count());
}

test "remat: non-remat incoming evicts equal-end remat active instead of spilling (#985)" {
    const allocator = std.testing.allocator;
    const one_reg: RegSet = .{
        .alloc_regs = &.{19},
        .callee_saved_indices = &.{0},
        .caller_saved_indices = &.{},
        .spill_base = 248,
        .spill_stride = 8,
    };
    const ranges = [_]analysis.LiveRange{
        .{ .vreg = 9, .start = 8, .end = 152, .type = .i32, .max_loop_depth = 1 },
        .{ .vreg = 200, .start = 33, .end = 152, .type = .i32, .max_loop_depth = 1 },
    };
    var remats = std.AutoHashMap(ir.VReg, RematDef).init(allocator);
    defer remats.deinit();
    try remats.put(9, .{ .iconst_32 = 48 });

    var trace: AllocationTrace = .{};
    defer trace.deinit(allocator);
    var result = try allocateFromRangesWithHintsRematTraced(
        allocator,
        one_reg,
        &.{},
        &ranges,
        &.{},
        &remats,
        &trace,
    );
    defer result.deinit();

    try std.testing.expectEqual(Allocation{ .reg = 19 }, result.get(200).?);
    try std.testing.expect(result.get(9) == null);
    try std.testing.expect(result.isRemat(9));
    try std.testing.expectEqual(@as(u32, 0), result.spill_count);
    try std.testing.expectEqual(@as(usize, 1), trace.events.items.len);
    const event = trace.events.items[0];
    try std.testing.expectEqual(@as(?ir.VReg, 9), event.evicted);
    try std.testing.expectEqual(@as(?i32, null), event.spill_offset);
    try std.testing.expect(trace.competitors.items[event.competitor_start].eviction_eligible);
}

test "remat: remat incoming never evicts non-remat active (#985)" {
    const allocator = std.testing.allocator;
    const one_reg: RegSet = .{
        .alloc_regs = &.{19},
        .callee_saved_indices = &.{0},
        .caller_saved_indices = &.{},
        .spill_base = 248,
        .spill_stride = 8,
    };
    const ranges = [_]analysis.LiveRange{
        .{ .vreg = 200, .start = 0, .end = 100, .type = .i32, .max_loop_depth = 0 },
        .{ .vreg = 9, .start = 10, .end = 20, .type = .i32, .max_loop_depth = 2 },
    };
    var remats = std.AutoHashMap(ir.VReg, RematDef).init(allocator);
    defer remats.deinit();
    try remats.put(9, .{ .iconst_32 = 48 });

    var result = try allocateFromRangesWithHintsRemat(
        allocator,
        one_reg,
        &.{},
        &ranges,
        &.{},
        &remats,
    );
    defer result.deinit();

    try std.testing.expectEqual(Allocation{ .reg = 19 }, result.get(200).?);
    try std.testing.expect(result.get(9) == null);
    try std.testing.expect(result.isRemat(9));
    try std.testing.expectEqual(@as(u32, 0), result.spill_count);
}

test "coalesceMovesWithInterfere: multi-hop web coalesces non-interfering overlapping linear ranges" {
    const allocator = std.testing.allocator;
    // vreg 0 [0..20] and vreg 1 [4..18] have already been coalesced onto physreg 2.
    // vreg 2 [10..15] has hint partner vreg 1 with allow_dest_overlap=true, and its
    // linear bounding box overlaps vreg 0 [0..20], but CFG liveness says vreg 2 and
    // vreg 0 do not interfere.
    const ranges = [_]analysis.LiveRange{
        .{ .vreg = 0, .start = 0, .end = 20, .type = .i32 },
        .{ .vreg = 1, .start = 4, .end = 18, .type = .i32 },
        .{ .vreg = 2, .start = 10, .end = 15, .type = .i32 },
    };
    var result: AllocResult = .{
        .assignments = std.AutoHashMap(ir.VReg, Allocation).init(allocator),
        .spill_count = 0,
        .remat = std.AutoHashMap(ir.VReg, RematDef).init(allocator),
    };
    defer result.deinit();
    try result.assignments.put(0, .{ .reg = 2 });
    try result.assignments.put(1, .{ .reg = 2 });
    try result.assignments.put(2, .{ .reg = 3 });

    const copy_hints = [_]CopyHint{
        .{ .dest = 1, .src = 0, .allow_dest_overlap = true },
        .{ .dest = 1, .src = 2, .allow_dest_overlap = true },
    };

    const NoInterfere = struct {
        fn check(_: *const anyopaque, _: ir.VReg, _: ir.VReg) anyerror!bool {
            return false;
        }
    };
    const dummy: u8 = 0;
    const n = try coalesceMovesWithInterfere(
        allocator,
        &result,
        test_reg_set,
        &.{},
        &ranges,
        &copy_hints,
        .{ .ctx = &dummy, .checkFn = NoInterfere.check },
    );
    try std.testing.expectEqual(@as(u32, 1), n);
    try std.testing.expectEqual(Allocation{ .reg = 2 }, result.get(2).?);
}
