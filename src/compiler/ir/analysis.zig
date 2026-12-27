//! IR analysis passes for register allocation.
//!
//! Provides CFG construction, liveness analysis, and live range computation
//! needed by the linear scan register allocator.

const std = @import("std");
const ir = @import("ir.zig");
const RangeBuilder = @import("live_ranges.zig").RangeBuilder;
pub const BlockLists = @import("block_lists.zig").BlockLists;

pub const TimingOptions = struct {
    enabled: bool = false,
    threshold_ns: u64 = 100 * std.time.ns_per_ms,
    module_filter: ?u32 = null,
    func_filter: ?u32 = null,

    fn contextMatches(self: TimingOptions, ctx: TimingContext) bool {
        if (!self.enabled) return false;
        if (self.module_filter) |want| {
            if (ctx.module_idx == null or ctx.module_idx.? != want) return false;
        }
        if (self.func_filter) |want| {
            if (ctx.func_idx == null or ctx.func_idx.? != want) return false;
        }
        return true;
    }
};

pub const TimingContext = struct {
    module_idx: ?u32 = null,
    func_idx: ?u32 = null,
    phase: []const u8 = "-",
    pass_idx: ?u32 = null,
    pass_name: []const u8 = "-",
};

const TimingState = struct {
    options: TimingOptions = .{},
    context: TimingContext = .{},
    build_successors_calls: u64 = 0,
    compute_dominators_calls: u64 = 0,
};

threadlocal var timing_state: TimingState = .{};

pub fn setTimingOptions(options: TimingOptions) TimingOptions {
    const previous = timing_state.options;
    timing_state.options = options;
    if (!options.enabled) timing_state.context = .{};
    return previous;
}

pub const TimingContextScope = struct {
    previous: TimingContext,

    pub fn deinit(self: *TimingContextScope) void {
        timing_state.context = self.previous;
    }
};

pub fn pushTimingContext(context: TimingContext) TimingContextScope {
    const previous = timing_state.context;
    timing_state.context = context;
    return .{ .previous = previous };
}

const TimingKind = enum {
    build_successors,
    compute_dominators,

    fn label(self: TimingKind) []const u8 {
        return switch (self) {
            .build_successors => "buildSuccessors",
            .compute_dominators => "computeDominators",
        };
    }
};

const TimingSample = struct {
    kind: TimingKind,
    enabled: bool = false,
    call_index: u64 = 0,
    start_ns: u64 = 0,

    fn finish(self: TimingSample, func: *const ir.IrFunction) void {
        if (!self.enabled) return;
        const elapsed_ns = elapsedTimingNsSince(self.start_ns);
        if (elapsed_ns < timing_state.options.threshold_ns) return;
        printAnalysisTiming(self.kind, self.call_index, func, elapsed_ns);
    }
};

fn beginTiming(kind: TimingKind) TimingSample {
    const options = timing_state.options;
    if (!options.contextMatches(timing_state.context)) {
        return .{ .kind = kind };
    }
    const call_index = switch (kind) {
        .build_successors => blk: {
            timing_state.build_successors_calls += 1;
            break :blk timing_state.build_successors_calls;
        },
        .compute_dominators => blk: {
            timing_state.compute_dominators_calls += 1;
            break :blk timing_state.compute_dominators_calls;
        },
    };
    return .{
        .kind = kind,
        .enabled = true,
        .call_index = call_index,
        .start_ns = timingNowNs(),
    };
}

fn timingNowNs() u64 {
    return switch (comptime @import("builtin").os.tag) {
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

fn elapsedTimingNsSince(start_ns: u64) u64 {
    const now_ns = timingNowNs();
    return if (now_ns >= start_ns) now_ns - start_ns else 0;
}

pub fn countInstructions(func: *const ir.IrFunction) usize {
    var total: usize = 0;
    for (func.blocks.items) |*block| total += block.instructions.items.len;
    return total;
}

fn printAnalysisTiming(
    kind: TimingKind,
    call_index: u64,
    func: *const ir.IrFunction,
    elapsed_ns: u64,
) void {
    const ctx = timing_state.context;
    var module_buf: [16]u8 = undefined;
    const module_text = if (ctx.module_idx) |idx|
        std.fmt.bufPrint(&module_buf, "{d}", .{idx}) catch "?"
    else
        "-";
    var func_buf: [16]u8 = undefined;
    const func_text = if (ctx.func_idx) |idx|
        std.fmt.bufPrint(&func_buf, "{d}", .{idx}) catch "?"
    else
        "-";
    var pass_idx_buf: [16]u8 = undefined;
    const pass_idx_text = if (ctx.pass_idx) |idx|
        std.fmt.bufPrint(&pass_idx_buf, "{d}", .{idx}) catch "?"
    else
        "-";
    const func_name = func.name orelse "-";
    if (comptime @import("../../config.zig").unikraft_jit) return;
    const elapsed_ms = elapsed_ns / std.time.ns_per_ms;
    const elapsed_ms_frac = (elapsed_ns % std.time.ns_per_ms) / std.time.ns_per_us;
    std.debug.print(
        "[aot-analysis-timing] analysis={s} call={d} mod={s} local_func={s} phase={s} pass={s} pass_name={s} func_name={s} elapsed_ms={d}.{d:0>3} blocks={d} insts={d}\n",
        .{
            kind.label(),
            call_index,
            module_text,
            func_text,
            ctx.phase,
            pass_idx_text,
            ctx.pass_name,
            func_name,
            elapsed_ms,
            elapsed_ms_frac,
            func.blocks.items.len,
            countInstructions(func),
        },
    );
}

// ── CFG: Successor computation ──────────────────────────────────────────

/// Compute successor block IDs for each block by scanning branch instructions.
pub fn buildSuccessors(
    func: *const ir.IrFunction,
    allocator: std.mem.Allocator,
) !BlockLists {
    if (currentCfgAnalysisCache()) |cache| {
        return (try cache.getSuccessors(func)).clone(allocator);
    }
    return buildSuccessorsFresh(func, allocator);
}

fn buildSuccessorsFresh(
    func: *const ir.IrFunction,
    allocator: std.mem.Allocator,
) !BlockLists {
    const timing = beginTiming(.build_successors);
    defer timing.finish(func);

    return BlockLists.successors(func, allocator);
}

fn consumeCachedSuccessor(cached: []const ir.BlockId, index: *usize, target: ir.BlockId) bool {
    if (index.* >= cached.len or cached[index.*] != target) return false;
    index.* += 1;
    return true;
}

fn cachedBlockSuccessorsMatch(block: *const ir.BasicBlock, cached: []const ir.BlockId) bool {
    var index: usize = 0;
    for (block.instructions.items) |inst| {
        switch (inst.op) {
            .br => |target| {
                if (!consumeCachedSuccessor(cached, &index, target)) return false;
            },
            .br_if => |bi| {
                if (!consumeCachedSuccessor(cached, &index, bi.then_block)) return false;
                if (!consumeCachedSuccessor(cached, &index, bi.else_block)) return false;
            },
            .br_table => |bt| {
                for (bt.targets) |target| {
                    if (!consumeCachedSuccessor(cached, &index, target)) return false;
                }
                if (!consumeCachedSuccessor(cached, &index, bt.default)) return false;
            },
            else => {},
        }
    }
    return index == cached.len;
}

fn cachedSuccessorsStillMatch(
    func: *const ir.IrFunction,
    successors: *const BlockLists,
) bool {
    if (successors.count() != func.blocks.items.len) return false;
    for (0..func.blocks.items.len) |idx| {
        const bid: ir.BlockId = @intCast(idx);
        const cached = successors.get(bid) orelse return false;
        if (!cachedBlockSuccessorsMatch(&func.blocks.items[idx], cached)) return false;
    }
    return true;
}

// ── Liveness analysis ───────────────────────────────────────────────────

const liveness_solver = @import("liveness.zig");
pub const Liveness = liveness_solver.Liveness;
pub const BlockLiveness = liveness_solver.BlockLiveness;

/// Compute liveness information for all blocks.
///
/// Treats a `phi` instruction's edge values as plain in-block uses (the
/// legacy handling). This is correct for the post-`lowerPhisToLocals` IR
/// the register allocator consumes (no phis present); use
/// `computeSsaLiveness` when analysing phi-form IR.
pub fn computeLiveness(func: *const ir.IrFunction, allocator: std.mem.Allocator) !Liveness {
    return liveness_solver.compute(func, allocator, .in_block);
}

/// SSA-aware liveness (#392 step 1). A `phi` contributes no in-block uses;
/// instead each phi-arm `val` is live-out of its specific predecessor
/// `edge.block` — the value travels on that CFG edge to the join. The phi
/// dest is killed at the top of the join block. Use this on phi-form IR
/// (before `lowerPhisToLocals`).
pub fn computeSsaLiveness(func: *const ir.IrFunction, allocator: std.mem.Allocator) !Liveness {
    return liveness_solver.compute(func, allocator, .on_edges);
}

/// Add all VReg uses of an instruction to a live set.
pub fn addInstUses(live: anytype, inst: ir.Inst) !void {
    switch (inst.op) {
        .iconst_32, .iconst_64, .fconst_32, .fconst_64, .v128_const => {},
        .local_get, .global_get => {},
        .br, .@"unreachable", .atomic_fence => {},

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
            try live.put(bin.lhs, {});
            try live.put(bin.rhs, {});
        },
        .add128_hi, .sub128_hi => |w| {
            try live.put(w.lhs_lo, {});
            try live.put(w.lhs_hi, {});
            try live.put(w.rhs_lo, {});
            try live.put(w.rhs_hi, {});
        },

        .lea => |l| {
            try live.put(l.base, {});
            try live.put(l.index, {});
        },

        inline .v128_bitwise, .i32x4_binop, .i32x4_dot_i16x8_s => |bin| {
            try live.put(bin.lhs, {});
            try live.put(bin.rhs, {});
        },
        .simd_relaxed_binary => |bin| {
            try live.put(bin.lhs, {});
            try live.put(bin.rhs, {});
        },
        .v128_bitselect => |sel| {
            try live.put(sel.a, {});
            try live.put(sel.b, {});
            try live.put(sel.mask, {});
        },
        .simd_relaxed_ternary => |t| {
            try live.put(t.a, {});
            try live.put(t.b, {});
            try live.put(t.c, {});
        },
        inline .i32x4_unop, .i32x4_extadd_pairwise_i16x8 => |op| try live.put(op.vector, {}),
        .simd_relaxed_unary => |op| try live.put(op.vector, {}),
        .i32x4_extend_i16x8 => |op| try live.put(op.vector, {}),
        .f32x4_binop => |bin| {
            try live.put(bin.lhs, {});
            try live.put(bin.rhs, {});
        },
        .f32x4_unop => |un| try live.put(un.vector, {}),
        .f32x4_convert_i32x4 => |op| try live.put(op.vector, {}),
        .i32x4_trunc_sat => |op| try live.put(op.vector, {}),
        .f32x4_demote_f64x2_zero => |op| try live.put(op.vector, {}),
        .i32x4_extmul_i16x8 => |op| {
            try live.put(op.lhs, {});
            try live.put(op.rhs, {});
        },
        .i8x16_binop => |bin| {
            try live.put(bin.lhs, {});
            try live.put(bin.rhs, {});
        },
        .i8x16_shuffle => |op| {
            try live.put(op.lhs, {});
            try live.put(op.rhs, {});
        },
        .i8x16_swizzle => |op| {
            try live.put(op.vector, {});
            try live.put(op.indices, {});
        },
        .i8x16_narrow_i16x8 => |op| {
            try live.put(op.lhs, {});
            try live.put(op.rhs, {});
        },
        .i8x16_unop => |un| try live.put(un.vector, {}),
        .i8x16_shift => |shift| {
            try live.put(shift.vector, {});
            try live.put(shift.count, {});
        },
        .i16x8_binop => |bin| {
            try live.put(bin.lhs, {});
            try live.put(bin.rhs, {});
        },
        .i16x8_unop => |un| try live.put(un.vector, {}),
        .i16x8_extadd_pairwise_i8x16 => |op| try live.put(op.vector, {}),
        .i16x8_extend_i8x16 => |op| try live.put(op.vector, {}),
        .i16x8_extmul_i8x16 => |op| {
            try live.put(op.lhs, {});
            try live.put(op.rhs, {});
        },
        .i16x8_narrow_i32x4 => |op| {
            try live.put(op.lhs, {});
            try live.put(op.rhs, {});
        },
        .i64x2_binop => |bin| {
            try live.put(bin.lhs, {});
            try live.put(bin.rhs, {});
        },
        .f64x2_binop => |bin| {
            try live.put(bin.lhs, {});
            try live.put(bin.rhs, {});
        },
        .f64x2_unop => |un| try live.put(un.vector, {}),
        .f64x2_convert_low_i32x4 => |op| try live.put(op.vector, {}),
        .f64x2_promote_low_f32x4 => |op| try live.put(op.vector, {}),
        .i64x2_unop => |un| try live.put(un.vector, {}),
        .i64x2_extend_i32x4 => |op| try live.put(op.vector, {}),
        .i64x2_extmul_i32x4 => |op| {
            try live.put(op.lhs, {});
            try live.put(op.rhs, {});
        },
        .i64x2_shift => |shift| {
            try live.put(shift.vector, {});
            try live.put(shift.count, {});
        },
        .i32x4_shift => |shift| {
            try live.put(shift.vector, {});
            try live.put(shift.count, {});
        },
        .i16x8_shift => |shift| {
            try live.put(shift.vector, {});
            try live.put(shift.count, {});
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
        => |vreg| try live.put(vreg, {}),
        .simd_all_true => |op| try live.put(op.vector, {}),
        .simd_bitmask => |op| try live.put(op.vector, {}),
        .i32x4_extract_lane => |lane| try live.put(lane.vector, {}),
        .f32x4_extract_lane => |lane| try live.put(lane.vector, {}),
        .i8x16_extract_lane => |lane| try live.put(lane.vector, {}),
        .i16x8_extract_lane => |lane| try live.put(lane.vector, {}),
        .i64x2_extract_lane => |lane| try live.put(lane.vector, {}),
        .f64x2_extract_lane => |lane| try live.put(lane.vector, {}),
        .i32x4_replace_lane => |lane| {
            try live.put(lane.vector, {});
            try live.put(lane.val, {});
        },
        .f32x4_replace_lane => |lane| {
            try live.put(lane.vector, {});
            try live.put(lane.val, {});
        },
        .i8x16_replace_lane => |lane| {
            try live.put(lane.vector, {});
            try live.put(lane.val, {});
        },
        .i16x8_replace_lane => |lane| {
            try live.put(lane.vector, {});
            try live.put(lane.val, {});
        },
        .i64x2_replace_lane => |lane| {
            try live.put(lane.vector, {});
            try live.put(lane.val, {});
        },
        .f64x2_replace_lane => |lane| {
            try live.put(lane.vector, {});
            try live.put(lane.val, {});
        },

        .local_set => |ls| try live.put(ls.val, {}),
        .global_set => |gs| try live.put(gs.val, {}),
        .load => |ld| try live.put(ld.base, {}),
        .v128_load => |ld| try live.put(ld.base, {}),
        .v128_load_splat => |ld| try live.put(ld.base, {}),
        .v128_load_zero => |ld| try live.put(ld.base, {}),
        .v128_load_extend => |ld| try live.put(ld.base, {}),
        .v128_load_lane => |ld| {
            try live.put(ld.base, {});
            try live.put(ld.vector, {});
        },
        .store => |st| {
            try live.put(st.base, {});
            try live.put(st.val, {});
        },
        .v128_store => |st| {
            try live.put(st.base, {});
            try live.put(st.val, {});
        },
        .v128_store_lane => |st| {
            try live.put(st.base, {});
            try live.put(st.vector, {});
        },
        .br_if => |bi| try live.put(bi.cond, {}),
        .br_table => |bt| try live.put(bt.index, {}),
        .ret => |maybe_vreg| if (maybe_vreg) |v| try live.put(v, {}),
        .ret_multi => |vregs| {
            for (vregs) |v| try live.put(v, {});
        },
        .call_result => {},
        .call => |cl| {
            for (cl.args) |arg| try live.put(arg, {});
        },
        .call_indirect => |ci| {
            try live.put(ci.elem_idx, {});
            for (ci.args) |arg| try live.put(arg, {});
        },
        .call_ref => |cr| {
            try live.put(cr.func_ref, {});
            for (cr.args) |arg| try live.put(arg, {});
        },
        .select => |sel| {
            try live.put(sel.cond, {});
            try live.put(sel.if_true, {});
            try live.put(sel.if_false, {});
        },

        .atomic_load => |al| try live.put(al.base, {}),
        .atomic_store => |ast| {
            try live.put(ast.base, {});
            try live.put(ast.val, {});
        },
        .atomic_rmw => |ar| {
            try live.put(ar.base, {});
            try live.put(ar.val, {});
        },
        .atomic_cmpxchg => |ac| {
            try live.put(ac.base, {});
            try live.put(ac.expected, {});
            try live.put(ac.replacement, {});
        },
        .atomic_notify => |an| {
            try live.put(an.base, {});
            try live.put(an.count, {});
        },
        .atomic_wait => |aw| {
            try live.put(aw.base, {});
            try live.put(aw.expected, {});
            try live.put(aw.timeout, {});
        },
        .memory_copy => |mc| {
            try live.put(mc.dst, {});
            try live.put(mc.src, {});
            try live.put(mc.len, {});
        },
        .memory_fill => |mf| {
            try live.put(mf.dst, {});
            try live.put(mf.val, {});
            try live.put(mf.len, {});
        },
        .memory_size => {},
        .memory_grow => |memory| {
            try live.put(memory.pages, {});
        },
        .table_size => {},
        .table_get => |tg| {
            try live.put(tg.idx, {});
        },
        .table_set => |ts| {
            try live.put(ts.idx, {});
            try live.put(ts.val, {});
        },
        .table_grow => |tg| {
            try live.put(tg.init, {});
            try live.put(tg.delta, {});
        },
        .table_fill => |tf| {
            try live.put(tf.offset, {});
            try live.put(tf.val, {});
            try live.put(tf.len, {});
        },
        .ref_func => {},
        .memory_init => |mi| {
            try live.put(mi.dst, {});
            try live.put(mi.src, {});
            try live.put(mi.len, {});
        },
        .data_drop => {},
        .table_init => |ti| {
            try live.put(ti.dst, {});
            try live.put(ti.src, {});
            try live.put(ti.len, {});
        },
        .elem_drop => {},
        .phi => |edges| {
            for (edges) |edge| try live.put(edge.val, {});
        },
        .parallel_copy => |pairs| {
            for (pairs) |p| try live.put(p.src, {});
        },

        // #672 EH ops. `throw`'s args are the live uses; `throw_ref`'s
        // exnref is a single live use. `try_table_*` carry no vregs.
        .try_table_begin, .try_table_end => {},
        .throw => |th| for (th.args) |a| try live.put(a, {}),
        .throw_ref => |v| try live.put(v, {}),
    }
}

/// A live range interval for a VReg.
///
/// `max_loop_depth` is the loop-nest depth of the hottest block the range
/// overlaps. The register allocator uses it to bias eviction toward the
/// coldest active interval — a long-living, loop-invariant value carrying
/// `max_loop_depth = N` is preferred over a short-lived noise vreg at
/// depth `0` when the spill cost would otherwise be paid once per
/// iteration. See `computeLoopDepthByBlock` for how the value is derived.
pub const LiveRange = struct {
    vreg: ir.VReg,
    start: u32, // global instruction index of definition
    end: u32, // global instruction index of last use
    type: ir.IrType,
    /// Maximum loop-nest depth of any block the range overlaps. `0` means
    /// the range is never inside a loop (cheap to spill). Higher values
    /// indicate hotter code — every iteration of the enclosing loop pays
    /// the load/store cost of a spill, so the allocator should prefer to
    /// evict ranges with smaller `max_loop_depth`.
    max_loop_depth: u8 = 0,
};

/// Compute live ranges for all VRegs in a function.
/// Uses global instruction numbering across all blocks.
pub fn computeLiveRanges(
    func: *const ir.IrFunction,
    allocator: std.mem.Allocator,
) ![]LiveRange {
    return computeLiveRangesWithOrder(func, null, allocator);
}

/// Compute live ranges with instruction numbering following `block_order`.
/// When provided, this MUST match the codegen emission order so that the
/// register allocator's interval arithmetic is consistent with actual
/// code layout.
pub fn computeLiveRangesWithOrder(
    func: *const ir.IrFunction,
    block_order: ?[]const ir.BlockId,
    allocator: std.mem.Allocator,
) ![]LiveRange {
    return computeLiveRangesImpl(func, block_order, allocator, false);
}

/// SSA-aware live ranges (#392 step 1). Computes intervals on phi-form IR:
/// each phi dest's range starts at the phi instruction; each phi-arm's
/// range ends at the terminator of its specific predecessor block (the arm
/// is live-out of that predecessor, never into the join). Built on
/// `computeSsaLiveness`. Intended to feed the future SSA-aware allocator
/// (step 2); the legacy `computeLiveRanges*` remain the input to today's
/// post-lowering linear scan.
pub fn computeSsaLiveRanges(
    func: *const ir.IrFunction,
    block_order: ?[]const ir.BlockId,
    allocator: std.mem.Allocator,
) ![]LiveRange {
    return computeLiveRangesImpl(func, block_order, allocator, true);
}

fn computeLiveRangesImpl(
    func: *const ir.IrFunction,
    block_order: ?[]const ir.BlockId,
    allocator: std.mem.Allocator,
    ssa: bool,
) ![]LiveRange {
    var liveness = if (ssa)
        try computeSsaLiveness(func, allocator)
    else
        try computeLiveness(func, allocator);
    defer liveness.deinit();
    return liveRangesFromLiveness(func, &liveness, block_order, allocator, ssa);
}

/// `computeLiveRangesWithOrder` for callers that already hold the liveness
/// solution of `func`.
pub fn computeLiveRangesFrom(
    func: *const ir.IrFunction,
    liveness: *const Liveness,
    block_order: []const ir.BlockId,
    allocator: std.mem.Allocator,
) ![]LiveRange {
    return liveRangesFromLiveness(func, liveness, block_order, allocator, false);
}

fn liveRangesFromLiveness(
    func: *const ir.IrFunction,
    liveness: *const Liveness,
    block_order: ?[]const ir.BlockId,
    allocator: std.mem.Allocator,
    ssa: bool,
) ![]LiveRange {
    // Build default sequential order if none provided.
    const nblocks = func.blocks.items.len;
    var owns_order = false;
    const effective_order: []const ir.BlockId = if (block_order) |bo| bo else blk: {
        const raw = try allocator.alloc(ir.BlockId, nblocks);
        for (raw, 0..) |*r, i| r.* = @intCast(i);
        owns_order = true;
        break :blk raw;
    };
    defer if (owns_order) allocator.free(effective_order);

    // Per-block loop-nest depth, computed once and reused for every
    // range. On functions without back-edges this stays all-zeros and
    // the eviction heuristic degrades to the pre-change "longest end"
    // rule. Failures here are propagated rather than silently masked —
    // dominator/loop computation is bounded by CFG size and very rarely
    // OOMs in practice.
    const loop_depth_by_block: []u8 = try computeLoopDepthByBlockForFunc(func, allocator);
    defer allocator.free(loop_depth_by_block);

    // Per-order-position flat-index span: block at order position `i`
    // covers [block_starts[i], block_starts[i+1]).
    const block_starts = try allocator.alloc(u32, effective_order.len + 1);
    defer allocator.free(block_starts);

    var builder = try RangeBuilder.init(allocator, liveness.nvregs);
    defer builder.deinit();

    // Global instruction numbering — follows block_order if provided.
    var global_idx: u32 = 0;
    for (effective_order, 0..) |bid, oi| {
        block_starts[oi] = global_idx;
        const block = &func.blocks.items[bid];
        const block_depth: u8 = if (bid < loop_depth_by_block.len) loop_depth_by_block[bid] else 0;
        const bl = liveness.get(bid).?;

        for (bl.live_in.items) |vreg| try builder.liveIn(vreg, global_idx);
        for (block.instructions.items) |*inst| {
            if (inst.dest) |dest| try builder.define(dest, inst.type, global_idx, block_depth);
            if (inst.op == .parallel_copy) {
                for (inst.op.parallel_copy) |p| try builder.define(p.dst, p.ty, global_idx, block_depth);
            }
            // In SSA mode a phi contributes no in-block use; each arm's last
            // use is the terminator of its predecessor, applied via the
            // live_out extension below.
            if (!(ssa and inst.op == .phi)) {
                try updateLastUse(LastUseRecorder{ .builder = &builder, .block_depth = block_depth }, inst.*, global_idx);
            }
            global_idx += 1;
        }
        for (bl.live_out.items) |vreg| try builder.liveOut(vreg, global_idx -| 1);
    }
    block_starts[effective_order.len] = global_idx;

    return builder.finish(effective_order, block_starts, loop_depth_by_block);
}

/// Build the dominator tree and loop forest for `func` and return the
/// per-block loop-nest depth (slice of length `func.blocks.items.len`).
/// All zeros if the function has no natural loops or no blocks.
///
/// Exposed under both names so the aarch64 scheduler-aware live-range
/// path can call into the same helper as `computeLiveRangesWithOrder`,
/// keeping the eviction-priority signal byte-identical between
/// backends.
pub fn loopDepthByBlockForFunc(
    func: *const ir.IrFunction,
    allocator: std.mem.Allocator,
) ![]u8 {
    return computeLoopDepthByBlockForFunc(func, allocator);
}

fn computeLoopDepthByBlockForFunc(
    func: *const ir.IrFunction,
    allocator: std.mem.Allocator,
) ![]u8 {
    const nblocks = func.blocks.items.len;
    if (nblocks == 0) return try allocator.alloc(u8, 0);

    if (currentCfgAnalysisCache()) |cache| return computeLoopDepthByBlock(func, try cache.getLoops(func), allocator);
    var dom = try computeDominators(func, allocator);
    defer dom.deinit();
    var forest = try computeLoops(func, &dom, allocator);
    defer forest.deinit();
    return try computeLoopDepthByBlock(func, &forest, allocator);
}

const LastUseRecorder = struct {
    builder: *RangeBuilder,
    block_depth: u8,

    pub fn put(self: LastUseRecorder, v: ir.VReg, pos: u32) !void {
        try self.builder.use(v, pos, self.block_depth);
    }
};

const BitSetUseRecorder = struct {
    bs: *std.DynamicBitSetUnmanaged,

    pub fn put(self: BitSetUseRecorder, v: ir.VReg, _: u32) !void {
        if (v < self.bs.bit_length) self.bs.set(v);
    }
};

/// Populate exact per-clobber live-VReg bitsets (`cp.live_vregs`) by
/// walking backward from `live_out[bid]` in `block_order` so linear-scan
/// `regSafeForRange` only disqualifies caller-saved registers when a VReg
/// is genuinely live across the clobber instruction (not inside a linear
/// RPO hole).
pub fn populateClobberLiveVregs(
    func: *const ir.IrFunction,
    block_order: []const ir.BlockId,
    clobbers: anytype,
    allocator: std.mem.Allocator,
) !void {
    if (clobbers.len == 0 or block_order.len == 0) return;
    var liveness = try computeLiveness(func, allocator);
    defer liveness.deinit();
    return populateClobberLiveVregsFrom(func, &liveness, block_order, clobbers, allocator);
}

/// `populateClobberLiveVregs` for callers that already hold the liveness
/// solution of `func`.
pub fn populateClobberLiveVregsFrom(
    func: *const ir.IrFunction,
    liveness: *const Liveness,
    block_order: []const ir.BlockId,
    clobbers: anytype,
    allocator: std.mem.Allocator,
) !void {
    const Context = struct {
        clobbers: @TypeOf(clobbers),
        allocator: std.mem.Allocator,
        fn store(self: @This(), index: usize, live: std.DynamicBitSetUnmanaged) !void {
            self.clobbers[index].live_vregs = try live.clone(self.allocator);
        }
    };
    const context: Context = .{ .clobbers = clobbers, .allocator = allocator };
    return visitClobberLiveSets(func, liveness, block_order, clobbers, allocator, context, Context.store);
}

/// Pass the vregs live across each clobber to `visit(context, index, live)`.
/// `clobbers` must be sorted by position.
pub fn visitClobberLiveSets(
    func: *const ir.IrFunction,
    liveness: *const Liveness,
    block_order: []const ir.BlockId,
    clobbers: anytype,
    allocator: std.mem.Allocator,
    context: anytype,
    comptime visit: fn (@TypeOf(context), usize, std.DynamicBitSetUnmanaged) std.mem.Allocator.Error!void,
) !void {
    if (clobbers.len == 0 or block_order.len == 0 or liveness.nvregs == 0) return;

    const block_starts = try allocator.alloc(u32, block_order.len + 1);
    defer allocator.free(block_starts);
    var global_idx: u32 = 0;
    for (block_order, 0..) |bid, oi| {
        block_starts[oi] = global_idx;
        global_idx += @intCast(func.blocks.items[bid].instructions.items.len);
    }
    block_starts[block_order.len] = global_idx;

    var live_bs = try std.DynamicBitSetUnmanaged.initEmpty(allocator, liveness.nvregs);
    defer live_bs.deinit(allocator);
    const bit_recorder = BitSetUseRecorder{ .bs = &live_bs };

    var cp_idx: usize = 0;
    for (block_order, 0..) |bid, oi| {
        const b_start = block_starts[oi];
        const b_end = block_starts[oi + 1];
        while (cp_idx < clobbers.len and clobbers[cp_idx].pos < b_start) : (cp_idx += 1) {}
        if (cp_idx >= clobbers.len or clobbers[cp_idx].pos >= b_end) continue;

        var block_cp_end = cp_idx;
        while (block_cp_end < clobbers.len and clobbers[block_cp_end].pos < b_end) : (block_cp_end += 1) {}

        live_bs.unsetAll();
        for (liveness.get(bid).?.live_out.items) |v| live_bs.set(v);

        const insts = func.blocks.items[bid].instructions.items;
        var cur_cp: usize = block_cp_end;
        var i: usize = insts.len;
        while (i > 0) {
            i -= 1;
            const inst = insts[i];
            const pos: u32 = b_start + @as(u32, @intCast(i));
            if (inst.dest) |d| {
                if (d < live_bs.bit_length) live_bs.unset(d);
            }
            if (inst.op == .parallel_copy) {
                for (inst.op.parallel_copy) |p| {
                    if (p.dst < live_bs.bit_length) live_bs.unset(p.dst);
                }
            }
            while (cur_cp > cp_idx and clobbers[cur_cp - 1].pos == pos) {
                cur_cp -= 1;
                try visit(context, cur_cp, live_bs);
            }
            if (inst.op != .phi) {
                try updateLastUse(bit_recorder, inst, pos);
            }
        }
        cp_idx = block_cp_end;
    }
}

fn updateLastUse(last_use: anytype, inst: ir.Inst, pos: u32) !void {
    switch (inst.op) {
        .iconst_32, .iconst_64, .fconst_32, .fconst_64, .v128_const => {},
        .local_get, .global_get => {},
        .br, .@"unreachable", .atomic_fence => {},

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
            try last_use.put(bin.lhs, pos);
            try last_use.put(bin.rhs, pos);
        },
        .add128_hi, .sub128_hi => |w| {
            try last_use.put(w.lhs_lo, pos);
            try last_use.put(w.lhs_hi, pos);
            try last_use.put(w.rhs_lo, pos);
            try last_use.put(w.rhs_hi, pos);
        },

        .lea => |l| {
            try last_use.put(l.base, pos);
            try last_use.put(l.index, pos);
        },

        inline .v128_bitwise, .i32x4_binop, .i32x4_dot_i16x8_s => |bin| {
            try last_use.put(bin.lhs, pos);
            try last_use.put(bin.rhs, pos);
        },
        .simd_relaxed_binary => |bin| {
            try last_use.put(bin.lhs, pos);
            try last_use.put(bin.rhs, pos);
        },
        .v128_bitselect => |sel| {
            try last_use.put(sel.a, pos);
            try last_use.put(sel.b, pos);
            try last_use.put(sel.mask, pos);
        },
        .simd_relaxed_ternary => |t| {
            try last_use.put(t.a, pos);
            try last_use.put(t.b, pos);
            try last_use.put(t.c, pos);
        },
        inline .i32x4_unop, .i32x4_extadd_pairwise_i16x8 => |op| try last_use.put(op.vector, pos),
        .simd_relaxed_unary => |op| try last_use.put(op.vector, pos),
        .i32x4_extend_i16x8 => |op| try last_use.put(op.vector, pos),
        .f32x4_binop => |bin| {
            try last_use.put(bin.lhs, pos);
            try last_use.put(bin.rhs, pos);
        },
        .f32x4_unop => |un| try last_use.put(un.vector, pos),
        .f32x4_convert_i32x4 => |op| try last_use.put(op.vector, pos),
        .i32x4_trunc_sat => |op| try last_use.put(op.vector, pos),
        .f32x4_demote_f64x2_zero => |op| try last_use.put(op.vector, pos),
        .i32x4_extmul_i16x8 => |op| {
            try last_use.put(op.lhs, pos);
            try last_use.put(op.rhs, pos);
        },
        .i8x16_binop => |bin| {
            try last_use.put(bin.lhs, pos);
            try last_use.put(bin.rhs, pos);
        },
        .i8x16_shuffle => |op| {
            try last_use.put(op.lhs, pos);
            try last_use.put(op.rhs, pos);
        },
        .i8x16_swizzle => |op| {
            try last_use.put(op.vector, pos);
            try last_use.put(op.indices, pos);
        },
        .i8x16_narrow_i16x8 => |op| {
            try last_use.put(op.lhs, pos);
            try last_use.put(op.rhs, pos);
        },
        .i8x16_unop => |un| try last_use.put(un.vector, pos),
        .i8x16_shift => |shift| {
            try last_use.put(shift.vector, pos);
            try last_use.put(shift.count, pos);
        },
        .i16x8_binop => |bin| {
            try last_use.put(bin.lhs, pos);
            try last_use.put(bin.rhs, pos);
        },
        .i16x8_unop => |un| try last_use.put(un.vector, pos),
        .i16x8_extadd_pairwise_i8x16 => |op| try last_use.put(op.vector, pos),
        .i16x8_extend_i8x16 => |op| try last_use.put(op.vector, pos),
        .i16x8_extmul_i8x16 => |op| {
            try last_use.put(op.lhs, pos);
            try last_use.put(op.rhs, pos);
        },
        .i16x8_narrow_i32x4 => |op| {
            try last_use.put(op.lhs, pos);
            try last_use.put(op.rhs, pos);
        },
        .i64x2_binop => |bin| {
            try last_use.put(bin.lhs, pos);
            try last_use.put(bin.rhs, pos);
        },
        .f64x2_binop => |bin| {
            try last_use.put(bin.lhs, pos);
            try last_use.put(bin.rhs, pos);
        },
        .f64x2_unop => |un| try last_use.put(un.vector, pos),
        .f64x2_convert_low_i32x4 => |op| try last_use.put(op.vector, pos),
        .f64x2_promote_low_f32x4 => |op| try last_use.put(op.vector, pos),
        .i64x2_unop => |un| try last_use.put(un.vector, pos),
        .i64x2_extend_i32x4 => |op| try last_use.put(op.vector, pos),
        .i64x2_extmul_i32x4 => |op| {
            try last_use.put(op.lhs, pos);
            try last_use.put(op.rhs, pos);
        },
        .i64x2_shift => |shift| {
            try last_use.put(shift.vector, pos);
            try last_use.put(shift.count, pos);
        },
        .i32x4_shift => |shift| {
            try last_use.put(shift.vector, pos);
            try last_use.put(shift.count, pos);
        },
        .i16x8_shift => |shift| {
            try last_use.put(shift.vector, pos);
            try last_use.put(shift.count, pos);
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
        => |vreg| try last_use.put(vreg, pos),
        .simd_all_true => |op| try last_use.put(op.vector, pos),
        .simd_bitmask => |op| try last_use.put(op.vector, pos),
        .i32x4_extract_lane => |lane| try last_use.put(lane.vector, pos),
        .f32x4_extract_lane => |lane| try last_use.put(lane.vector, pos),
        .i8x16_extract_lane => |lane| try last_use.put(lane.vector, pos),
        .i16x8_extract_lane => |lane| try last_use.put(lane.vector, pos),
        .i64x2_extract_lane => |lane| try last_use.put(lane.vector, pos),
        .f64x2_extract_lane => |lane| try last_use.put(lane.vector, pos),
        .i32x4_replace_lane => |lane| {
            try last_use.put(lane.vector, pos);
            try last_use.put(lane.val, pos);
        },
        .f32x4_replace_lane => |lane| {
            try last_use.put(lane.vector, pos);
            try last_use.put(lane.val, pos);
        },
        .i8x16_replace_lane => |lane| {
            try last_use.put(lane.vector, pos);
            try last_use.put(lane.val, pos);
        },
        .i16x8_replace_lane => |lane| {
            try last_use.put(lane.vector, pos);
            try last_use.put(lane.val, pos);
        },
        .i64x2_replace_lane => |lane| {
            try last_use.put(lane.vector, pos);
            try last_use.put(lane.val, pos);
        },
        .f64x2_replace_lane => |lane| {
            try last_use.put(lane.vector, pos);
            try last_use.put(lane.val, pos);
        },

        .local_set => |ls| try last_use.put(ls.val, pos),
        .global_set => |gs| try last_use.put(gs.val, pos),
        .load => |ld| try last_use.put(ld.base, pos),
        .v128_load => |ld| try last_use.put(ld.base, pos),
        .v128_load_splat => |ld| try last_use.put(ld.base, pos),
        .v128_load_zero => |ld| try last_use.put(ld.base, pos),
        .v128_load_extend => |ld| try last_use.put(ld.base, pos),
        .v128_load_lane => |ld| {
            try last_use.put(ld.base, pos);
            try last_use.put(ld.vector, pos);
        },
        .store => |st| {
            try last_use.put(st.base, pos);
            try last_use.put(st.val, pos);
        },
        .v128_store => |st| {
            try last_use.put(st.base, pos);
            try last_use.put(st.val, pos);
        },
        .v128_store_lane => |st| {
            try last_use.put(st.base, pos);
            try last_use.put(st.vector, pos);
        },
        .br_if => |bi| try last_use.put(bi.cond, pos),
        .br_table => |bt| try last_use.put(bt.index, pos),
        .ret => |maybe_vreg| if (maybe_vreg) |v| try last_use.put(v, pos),
        .ret_multi => |vregs| {
            for (vregs) |v| try last_use.put(v, pos);
        },
        .call_result => {},
        .call => |cl| {
            for (cl.args) |arg| try last_use.put(arg, pos);
        },
        .call_indirect => |ci| {
            try last_use.put(ci.elem_idx, pos);
            for (ci.args) |arg| try last_use.put(arg, pos);
        },
        .call_ref => |cr| {
            try last_use.put(cr.func_ref, pos);
            for (cr.args) |arg| try last_use.put(arg, pos);
        },
        .select => |sel| {
            try last_use.put(sel.cond, pos);
            try last_use.put(sel.if_true, pos);
            try last_use.put(sel.if_false, pos);
        },

        .atomic_load => |al| try last_use.put(al.base, pos),
        .atomic_store => |ast| {
            try last_use.put(ast.base, pos);
            try last_use.put(ast.val, pos);
        },
        .atomic_rmw => |ar| {
            try last_use.put(ar.base, pos);
            try last_use.put(ar.val, pos);
        },
        .atomic_cmpxchg => |ac| {
            try last_use.put(ac.base, pos);
            try last_use.put(ac.expected, pos);
            try last_use.put(ac.replacement, pos);
        },
        .atomic_notify => |an| {
            try last_use.put(an.base, pos);
            try last_use.put(an.count, pos);
        },
        .atomic_wait => |aw| {
            try last_use.put(aw.base, pos);
            try last_use.put(aw.expected, pos);
            try last_use.put(aw.timeout, pos);
        },
        .memory_copy => |mc| {
            try last_use.put(mc.dst, pos);
            try last_use.put(mc.src, pos);
            try last_use.put(mc.len, pos);
        },
        .memory_fill => |mf| {
            try last_use.put(mf.dst, pos);
            try last_use.put(mf.val, pos);
            try last_use.put(mf.len, pos);
        },
        .memory_size => {},
        .memory_grow => |memory| {
            try last_use.put(memory.pages, pos);
        },
        .table_size => {},
        .table_get => |tg| {
            try last_use.put(tg.idx, pos);
        },
        .table_set => |ts| {
            try last_use.put(ts.idx, pos);
            try last_use.put(ts.val, pos);
        },
        .table_grow => |tg| {
            try last_use.put(tg.init, pos);
            try last_use.put(tg.delta, pos);
        },
        .table_fill => |tf| {
            try last_use.put(tf.offset, pos);
            try last_use.put(tf.val, pos);
            try last_use.put(tf.len, pos);
        },
        .ref_func => {},
        .memory_init => |mi| {
            try last_use.put(mi.dst, pos);
            try last_use.put(mi.src, pos);
            try last_use.put(mi.len, pos);
        },
        .data_drop => {},
        .table_init => |ti| {
            try last_use.put(ti.dst, pos);
            try last_use.put(ti.src, pos);
            try last_use.put(ti.len, pos);
        },
        .elem_drop => {},
        .phi => |edges| {
            for (edges) |edge| try last_use.put(edge.val, pos);
        },
        .parallel_copy => |pairs| {
            for (pairs) |p| try last_use.put(p.src, pos);
        },

        // #672 EH ops.
        .try_table_begin, .try_table_end => {},
        .throw => |th| for (th.args) |a| try last_use.put(a, pos),
        .throw_ref => |v| try last_use.put(v, pos),
    }
}

// ── Dominator tree (Cooper-Harvey-Kennedy) ──────────────────────────────

/// Immediate-dominator tree for the function's CFG, rooted at the entry
/// block (block 0). Owns no block-ID storage — `idom`/`post_order` are
/// sized to `func.blocks.items.len`.
///
/// - `idom[b]` is the immediate dominator of block `b`. The entry block
///   dominates only itself, so `idom[entry] == entry`. Unreachable blocks
///   (not visited from entry) have `idom[b] == null`.
/// - `post_order` lists reachable blocks in DFS post-order from the entry.
///   Reverse post-order (RPO) is the natural iteration order for forward
///   dataflow and is used internally by this pass.
///
/// Algorithm: "A Simple, Fast Dominance Algorithm" — Cooper, Harvey,
/// Kennedy (2001). O(N²) worst-case on pathological CFGs, near-linear in
/// practice on structured wasm CFGs.
pub const DomTree = struct {
    idom: []?ir.BlockId,
    /// Post-order numbering for each block, or `null` if unreachable.
    /// Higher number ⇒ later in post-order ⇒ earlier in reverse post-order.
    post_num: []?u32,
    /// Reachable blocks in DFS post-order from entry (length ≤ nblocks).
    post_order: []ir.BlockId,
    /// Preorder interval each reachable block's subtree occupies in this tree.
    subtrees: []Subtree,
    allocator: std.mem.Allocator,

    pub const Subtree = struct { first: u32 = 0, len: u32 = 0 };

    pub fn deinit(self: *DomTree) void {
        self.allocator.free(self.idom);
        self.allocator.free(self.post_num);
        self.allocator.free(self.post_order);
        self.allocator.free(self.subtrees);
    }

    /// Returns true if `a` dominates `b` (reflexive: every block dominates
    /// itself). Unreachable blocks are dominated only by themselves.
    pub fn dominates(self: *const DomTree, a: ir.BlockId, b: ir.BlockId) bool {
        if (a == b) return true;
        if (self.idom[b] == null) return false;
        // Blocks added after this tree was built dominate nothing in it, and an
        // unreachable `a` has an empty interval.
        if (a >= self.subtrees.len) return false;
        return self.subtrees[b].first -% self.subtrees[a].first < self.subtrees[a].len;
    }
};

pub fn cloneDomTree(source: *const DomTree, allocator: std.mem.Allocator) !DomTree {
    const idom = try allocator.dupe(?ir.BlockId, source.idom);
    errdefer allocator.free(idom);
    const post_num = try allocator.dupe(?u32, source.post_num);
    errdefer allocator.free(post_num);
    const post_order = try allocator.dupe(ir.BlockId, source.post_order);
    errdefer allocator.free(post_order);
    const subtrees = try allocator.dupe(DomTree.Subtree, source.subtrees);
    errdefer allocator.free(subtrees);
    return .{
        .idom = idom,
        .post_num = post_num,
        .post_order = post_order,
        .subtrees = subtrees,
        .allocator = allocator,
    };
}

pub const CfgAnalysisCache = struct {
    allocator: std.mem.Allocator,
    cached_func: ?*const ir.IrFunction = null,
    dirty: bool = false,
    successors: ?BlockLists = null,
    predecessors: ?BlockLists = null,
    dominators: ?DomTree = null,
    loops: ?LoopForest = null,

    pub fn init(allocator: std.mem.Allocator) CfgAnalysisCache {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *CfgAnalysisCache) void {
        self.clear();
    }

    fn clear(self: *CfgAnalysisCache) void {
        if (self.loops) |*loops| {
            loops.deinit();
            self.loops = null;
        }
        if (self.dominators) |*dom| {
            dom.deinit();
            self.dominators = null;
        }
        if (self.predecessors) |*preds| {
            preds.deinit();
            self.predecessors = null;
        }
        if (self.successors) |*succs| {
            succs.deinit();
            self.successors = null;
        }
        self.cached_func = null;
        self.dirty = false;
    }

    /// Mark cached CFG analyses as potentially stale. The next lookup compares
    /// the cached successor lists to the current function and reuses the
    /// analyses only when the block set and branch edges are unchanged.
    pub fn invalidate(self: *CfgAnalysisCache) void {
        if (self.successors != null or self.predecessors != null or self.dominators != null) {
            self.dirty = true;
        }
    }

    fn ensureFresh(self: *CfgAnalysisCache, func: *const ir.IrFunction) void {
        if (self.cached_func) |cached| {
            if (cached != func) {
                self.clear();
                return;
            }
        }
        if (!self.dirty) return;
        if (self.successors) |*succs| {
            if (cachedSuccessorsStillMatch(func, succs)) {
                self.dirty = false;
                return;
            }
        }
        self.clear();
    }

    pub fn getSuccessors(
        self: *CfgAnalysisCache,
        func: *const ir.IrFunction,
    ) !*const BlockLists {
        self.ensureFresh(func);
        if (self.successors == null) {
            self.successors = try buildSuccessorsFresh(func, self.allocator);
            self.cached_func = func;
            self.dirty = false;
        }
        return &self.successors.?;
    }

    pub fn getPredecessors(
        self: *CfgAnalysisCache,
        func: *const ir.IrFunction,
    ) !*const BlockLists {
        self.ensureFresh(func);
        if (self.predecessors == null) {
            const successors = try self.getSuccessors(func);
            self.predecessors = try BlockLists.predecessors(successors, self.allocator);
        }
        return &self.predecessors.?;
    }

    pub fn getDominators(
        self: *CfgAnalysisCache,
        func: *const ir.IrFunction,
    ) !*const DomTree {
        self.ensureFresh(func);
        if (self.dominators == null) {
            const timing = beginTiming(.compute_dominators);
            defer timing.finish(func);
            const successors = try self.getSuccessors(func);
            const predecessors = try self.getPredecessors(func);
            self.dominators = try computeDominatorsFromCfg(func, self.allocator, successors, predecessors);
        }
        return &self.dominators.?;
    }

    pub fn getLoops(self: *CfgAnalysisCache, func: *const ir.IrFunction) !*const LoopForest {
        self.ensureFresh(func);
        if (self.loops == null) {
            const dominators = try self.getDominators(func);
            const successors = try self.getSuccessors(func);
            const predecessors = try self.getPredecessors(func);
            self.loops = try computeLoopsFromCfg(func, dominators, self.allocator, successors, predecessors);
        }
        return &self.loops.?;
    }
};

threadlocal var scoped_cfg_cache: ?*CfgAnalysisCache = null;

pub const CfgAnalysisCacheScope = struct {
    previous: ?*CfgAnalysisCache,

    pub fn deinit(self: *CfgAnalysisCacheScope) void {
        scoped_cfg_cache = self.previous;
    }
};

pub fn pushCfgAnalysisCache(cache: *CfgAnalysisCache) CfgAnalysisCacheScope {
    const previous = scoped_cfg_cache;
    scoped_cfg_cache = cache;
    return .{ .previous = previous };
}

pub fn currentCfgAnalysisCache() ?*CfgAnalysisCache {
    return scoped_cfg_cache;
}

/// Compute predecessors for each block from `buildSuccessors`. The
/// `BasicBlock.predecessors` field is not guaranteed to be populated by
/// all IR producers, so passes that need predecessors should use this.
pub fn buildPredecessors(
    func: *const ir.IrFunction,
    allocator: std.mem.Allocator,
) !BlockLists {
    if (currentCfgAnalysisCache()) |cache| {
        return (try cache.getPredecessors(func)).clone(allocator);
    }
    var successors = try buildSuccessorsFresh(func, allocator);
    defer successors.deinit();

    return BlockLists.predecessors(&successors, allocator);
}

/// Recompute each block's on-block `predecessors` field from the
/// canonical pred set derived from terminators.
///
/// Most analysis passes use `buildPredecessors` (which returns a fresh
/// map) and never touch `BasicBlock.predecessors`. The on-block field is
/// only consumed by the IR pretty-printer and the IR verifier
/// (check 6, `MissingPredecessor` / `StalePredecessor`). Passes that
/// mutate the CFG without rebuilding the on-block field will trip the
/// verifier; call this helper after such a pass to restore the
/// invariant.
///
/// Deduplicates within each pred list, matching `buildPredecessors`'
/// semantics for `br_table` targets that list the same block twice.
pub fn refreshBlockPredecessors(
    func: *ir.IrFunction,
    allocator: std.mem.Allocator,
) !void {
    var successors = try buildSuccessorsFresh(func, allocator);
    defer successors.deinit();
    var preds = try BlockLists.predecessors(&successors, allocator);
    defer preds.deinit();

    for (func.blocks.items, 0..) |*block, idx| {
        block.predecessors.clearRetainingCapacity();
        const list = preds.get(@intCast(idx)) orelse continue;
        try block.predecessors.appendSlice(block.allocator, list);
    }
}

/// Compute the dominator tree for `func` rooted at block 0.
pub fn computeDominators(
    func: *const ir.IrFunction,
    allocator: std.mem.Allocator,
) !DomTree {
    if (currentCfgAnalysisCache()) |cache| {
        return cloneDomTree(try cache.getDominators(func), allocator);
    }

    const timing = beginTiming(.compute_dominators);
    defer timing.finish(func);

    var successors = try buildSuccessorsFresh(func, allocator);
    defer successors.deinit();
    var predecessors = try BlockLists.predecessors(&successors, allocator);
    defer predecessors.deinit();

    return computeDominatorsFromCfg(func, allocator, &successors, &predecessors);
}

fn computeDominatorsFromCfg(
    func: *const ir.IrFunction,
    allocator: std.mem.Allocator,
    successors: *const BlockLists,
    predecessors: *const BlockLists,
) !DomTree {
    const nblocks = func.blocks.items.len;

    // ── Iterative DFS to produce post-order from entry (block 0) ──
    var post_order: std.ArrayList(ir.BlockId) = .empty;
    errdefer post_order.deinit(allocator);

    const post_num = try allocator.alloc(?u32, nblocks);
    errdefer allocator.free(post_num);
    @memset(post_num, null);

    if (nblocks > 0) {
        const StackEntry = struct { bid: ir.BlockId, next_succ: usize };
        var visited = try allocator.alloc(bool, nblocks);
        defer allocator.free(visited);
        @memset(visited, false);

        var stack: std.ArrayList(StackEntry) = .empty;
        defer stack.deinit(allocator);

        const entry: ir.BlockId = 0;
        visited[entry] = true;
        try stack.append(allocator, .{ .bid = entry, .next_succ = 0 });

        while (stack.items.len > 0) {
            const top = &stack.items[stack.items.len - 1];
            const succs = successors.get(top.bid) orelse &[_]ir.BlockId{};
            if (top.next_succ < succs.len) {
                const s = succs[top.next_succ];
                top.next_succ += 1;
                if (!visited[s]) {
                    visited[s] = true;
                    try stack.append(allocator, .{ .bid = s, .next_succ = 0 });
                }
            } else {
                const bid = top.bid;
                post_num[bid] = @intCast(post_order.items.len);
                try post_order.append(allocator, bid);
                _ = stack.pop();
            }
        }
    }

    // ── Cooper-Harvey-Kennedy iterative idom computation ──
    const idom = try allocator.alloc(?ir.BlockId, nblocks);
    errdefer allocator.free(idom);
    @memset(idom, null);

    if (nblocks > 0 and post_num[0] != null) {
        // Entry dominates itself.
        idom[0] = 0;

        // Reverse post-order excluding entry.
        const Intersect = struct {
            fn call(idom_slice: []const ?ir.BlockId, post: []const ?u32, b1_in: ir.BlockId, b2_in: ir.BlockId) ir.BlockId {
                var b1 = b1_in;
                var b2 = b2_in;
                while (b1 != b2) {
                    while (post[b1].? < post[b2].?) b1 = idom_slice[b1].?;
                    while (post[b2].? < post[b1].?) b2 = idom_slice[b2].?;
                }
                return b1;
            }
        };

        var changed = true;
        while (changed) {
            changed = false;
            // Iterate reverse post-order, skipping the entry node (last in post_order).
            var i: usize = post_order.items.len;
            while (i > 0) {
                i -= 1;
                const b = post_order.items[i];
                if (b == 0) continue;

                const preds = predecessors.get(b) orelse &[_]ir.BlockId{};
                // Pick first processed predecessor as the running idom.
                var new_idom_opt: ?ir.BlockId = null;
                var other_start: usize = 0;
                for (preds, 0..) |p, pi| {
                    if (idom[p] != null) {
                        new_idom_opt = p;
                        other_start = pi + 1;
                        break;
                    }
                }
                const new_idom_first = new_idom_opt orelse continue;
                var new_idom = new_idom_first;
                for (preds[other_start..]) |p| {
                    if (idom[p] != null) {
                        new_idom = Intersect.call(idom, post_num, p, new_idom);
                    }
                }
                if (idom[b] == null or idom[b].? != new_idom) {
                    idom[b] = new_idom;
                    changed = true;
                }
            }
        }
    }

    // Number the tree in preorder. An immediate dominator comes later in
    // post-order than the blocks it dominates, so one sweep each way sizes the
    // subtrees and then places them.
    const subtrees = try allocator.alloc(DomTree.Subtree, nblocks);
    errdefer allocator.free(subtrees);
    @memset(subtrees, .{});
    const next_child = try allocator.alloc(u32, nblocks);
    defer allocator.free(next_child);
    for (post_order.items) |b| {
        subtrees[b].len += 1;
        const parent = idom[b].?;
        if (parent != b) subtrees[parent].len += subtrees[b].len;
    }
    var order_i = post_order.items.len;
    while (order_i > 0) {
        order_i -= 1;
        const b = post_order.items[order_i];
        const parent = idom[b].?;
        if (parent != b) {
            subtrees[b].first = next_child[parent];
            next_child[parent] += subtrees[b].len;
        }
        next_child[b] = subtrees[b].first + 1;
    }

    return .{
        .idom = idom,
        .post_num = post_num,
        .post_order = try post_order.toOwnedSlice(allocator),
        .subtrees = subtrees,
        .allocator = allocator,
    };
}

// ── Dominance frontiers ─────────────────────────────────────────────────

/// Compute the dominance frontier for every block in `func`.
///
/// DF(b) = { y | ∃ pred of y that b dominates, but b does not strictly
///             dominate y }. Uses the efficient "bottom-up" algorithm
/// from Cooper, Harvey & Kennedy (2001), §4.2.
///
/// Caller owns the returned slices; call `freeDominanceFrontiers` to release.
pub fn computeDominanceFrontiers(
    dom: *const DomTree,
    func: *const ir.IrFunction,
    allocator: std.mem.Allocator,
) ![][]const ir.BlockId {
    const nblocks = func.blocks.items.len;

    var preds = try buildPredecessors(func, allocator);
    defer preds.deinit();

    // Accumulate DF sets as ArrayLists, then convert to owned slices.
    var df_lists = try allocator.alloc(std.ArrayList(ir.BlockId), nblocks);
    defer allocator.free(df_lists);
    for (df_lists) |*l| l.* = .empty;

    for (0..nblocks) |idx| {
        const b: ir.BlockId = @intCast(idx);
        const pred_list = preds.get(b) orelse continue;
        if (pred_list.len < 2) continue; // join point iff ≥2 preds

        for (pred_list) |p| {
            var runner = p;
            while (runner != (dom.idom[b] orelse break)) {
                // Add b to DF(runner) if not already present.
                var dup = false;
                for (df_lists[runner].items) |existing| {
                    if (existing == b) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) try df_lists[runner].append(allocator, b);
                const next = dom.idom[runner] orelse break;
                if (next == runner) break;
                runner = next;
            }
        }
    }

    // Convert to owned slices.
    const result = try allocator.alloc([]const ir.BlockId, nblocks);
    errdefer allocator.free(result);
    for (df_lists, 0..) |*l, i| {
        result[i] = try l.toOwnedSlice(allocator);
    }
    return result;
}

/// Free the slices returned by `computeDominanceFrontiers`.
pub fn freeDominanceFrontiers(df: [][]const ir.BlockId, allocator: std.mem.Allocator) void {
    for (df) |s| allocator.free(s);
    allocator.free(df);
}

// ── Natural-loop detection ──────────────────────────────────────────────

/// A natural loop identified by a single header and one or more latches
/// (blocks with back-edges to the header). Multiple back-edges to the
/// same header are merged into one loop, matching the standard
/// "natural loops of a flow graph" definition.
///
/// Invariants:
///   - `header ∈ blocks` and every `latch ∈ blocks`.
///   - `header` dominates every block in `blocks`.
///   - `blocks` and `latches` are sorted ascending, no duplicates.
pub const Loop = struct {
    header: ir.BlockId,
    latches: []ir.BlockId,
    blocks: []ir.BlockId,

    /// O(log N) membership test (blocks is sorted).
    pub fn containsBlock(self: *const Loop, bid: ir.BlockId) bool {
        var lo: usize = 0;
        var hi: usize = self.blocks.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const v = self.blocks[mid];
            if (v == bid) return true;
            if (v < bid) lo = mid + 1 else hi = mid;
        }
        return false;
    }
};

/// A forest of natural loops for a function. Each loop is identified by
/// its index in `loops`. `header_loop` maps a header block ID back to
/// its loop index, so callers can answer "is this block a loop header?"
/// and "what loop does this header start?" in O(1).
pub const LoopForest = struct {
    loops: []Loop,
    header_loop: std.AutoHashMap(ir.BlockId, u32),
    allocator: std.mem.Allocator,

    pub fn deinit(self: *LoopForest) void {
        for (self.loops) |*loop| {
            self.allocator.free(loop.latches);
            self.allocator.free(loop.blocks);
        }
        self.allocator.free(self.loops);
        self.header_loop.deinit();
    }

    pub fn clone(self: *const LoopForest, allocator: std.mem.Allocator) !LoopForest {
        var out: LoopForest = .{
            .loops = try allocator.alloc(Loop, self.loops.len),
            .header_loop = .init(allocator),
            .allocator = allocator,
        };
        for (out.loops) |*loop| loop.* = .{ .header = 0, .latches = &.{}, .blocks = &.{} };
        errdefer out.deinit();
        for (self.loops, out.loops, 0..) |*from, *to, i| {
            to.header = from.header;
            to.latches = try allocator.dupe(ir.BlockId, from.latches);
            to.blocks = try allocator.dupe(ir.BlockId, from.blocks);
            try out.header_loop.put(from.header, @intCast(i));
        }
        return out;
    }

    /// Returns true if `bid` is the header of some loop in this forest.
    pub fn isHeader(self: *const LoopForest, bid: ir.BlockId) bool {
        return self.header_loop.contains(bid);
    }
};

/// Compute the natural-loop forest for `func` using the supplied
/// dominator tree. Only reachable back-edges contribute to loops;
/// unreachable subgraphs (null idom) are ignored.
pub fn computeLoops(
    func: *const ir.IrFunction,
    dom: *const DomTree,
    allocator: std.mem.Allocator,
) !LoopForest {
    if (currentCfgAnalysisCache()) |cache| {
        return computeLoopsCached(func, dom, allocator, cache);
    }

    return computeLoopsFresh(func, dom, allocator);
}

fn computeLoopsFresh(
    func: *const ir.IrFunction,
    dom: *const DomTree,
    allocator: std.mem.Allocator,
) !LoopForest {
    var successors = try buildSuccessorsFresh(func, allocator);
    defer successors.deinit();
    var predecessors = try BlockLists.predecessors(&successors, allocator);
    defer predecessors.deinit();

    return computeLoopsFromCfg(func, dom, allocator, &successors, &predecessors);
}

pub fn computeLoopsCached(
    func: *const ir.IrFunction,
    dom: *const DomTree,
    allocator: std.mem.Allocator,
    cache: ?*CfgAnalysisCache,
) !LoopForest {
    if (cache) |c| return (try c.getLoops(func)).clone(allocator);
    return computeLoopsFresh(func, dom, allocator);
}

fn computeLoopsFromCfg(
    func: *const ir.IrFunction,
    dom: *const DomTree,
    allocator: std.mem.Allocator,
    successors: *const BlockLists,
    predecessors: *const BlockLists,
) !LoopForest {
    const nblocks = func.blocks.items.len;

    // ── Collect back-edges per header ──
    // A back-edge is t → h where h dominates t. Both ends must be
    // reachable (have a non-null idom).
    var latches_by_header = std.AutoHashMap(ir.BlockId, std.ArrayList(ir.BlockId)).init(allocator);
    defer {
        var it = latches_by_header.iterator();
        while (it.next()) |entry| entry.value_ptr.deinit(allocator);
        latches_by_header.deinit();
    }

    var from_idx: usize = 0;
    while (from_idx < nblocks) : (from_idx += 1) {
        const from: ir.BlockId = @intCast(from_idx);
        if (dom.idom[from] == null) continue;
        const succs = successors.get(from) orelse continue;
        for (succs) |to| {
            if (dom.idom[to] == null) continue;
            if (!dom.dominates(to, from)) continue;
            const gop = try latches_by_header.getOrPut(to);
            if (!gop.found_existing) gop.value_ptr.* = .empty;
            // br_table / br_if may produce duplicate (from → to) edges.
            var dup = false;
            for (gop.value_ptr.items) |l| {
                if (l == from) {
                    dup = true;
                    break;
                }
            }
            if (!dup) try gop.value_ptr.append(allocator, from);
        }
    }

    // ── Materialize one Loop per header ──
    var loops: std.ArrayList(Loop) = .empty;
    errdefer {
        for (loops.items) |*loop| {
            allocator.free(loop.latches);
            allocator.free(loop.blocks);
        }
        loops.deinit(allocator);
    }

    var header_loop = std.AutoHashMap(ir.BlockId, u32).init(allocator);
    errdefer header_loop.deinit();

    // Scratch buffers reused across headers. `member_of[b]` is one more than
    // the index of the latest loop found to contain `b`.
    const member_of = try allocator.alloc(u32, nblocks);
    defer allocator.free(member_of);
    @memset(member_of, 0);
    var body: std.ArrayList(ir.BlockId) = .empty;
    defer body.deinit(allocator);

    var hit = latches_by_header.iterator();
    while (hit.next()) |entry| {
        const header = entry.key_ptr.*;
        const latch_list = entry.value_ptr.*;

        // Standard natural-loop body computation: start from header, add
        // each latch, then walk predecessors but never past the header. The
        // body list doubles as the worklist.
        const stamp: u32 = @intCast(loops.items.len + 1);
        body.clearRetainingCapacity();
        try body.append(allocator, header);
        member_of[header] = stamp;
        for (latch_list.items) |latch| {
            if (member_of[latch] == stamp) continue;
            member_of[latch] = stamp;
            try body.append(allocator, latch);
        }
        var next: usize = 1;
        while (next < body.items.len) : (next += 1) {
            const preds = predecessors.get(body.items[next]) orelse continue;
            for (preds) |p| {
                if (member_of[p] == stamp) continue;
                member_of[p] = stamp;
                try body.append(allocator, p);
            }
        }
        const blocks_slice = try allocator.dupe(ir.BlockId, body.items);
        errdefer allocator.free(blocks_slice);
        std.sort.pdq(ir.BlockId, blocks_slice, {}, std.sort.asc(ir.BlockId));

        // Sort latches ascending, no duplicates (duplicates already filtered above).
        const latches_slice = try allocator.dupe(ir.BlockId, latch_list.items);
        std.mem.sort(ir.BlockId, latches_slice, {}, std.sort.asc(ir.BlockId));

        try header_loop.put(header, @intCast(loops.items.len));
        try loops.append(allocator, .{
            .header = header,
            .latches = latches_slice,
            .blocks = blocks_slice,
        });
    }

    return .{
        .loops = try loops.toOwnedSlice(allocator),
        .header_loop = header_loop,
        .allocator = allocator,
    };
}

/// Compute per-block loop-nest depth: for each block `b`, the number of
/// natural loops (from `forest`) that contain `b`. Outer loops contribute
/// to the depth of every block they cover, so a block inside two nested
/// loops gets depth 2. Unreachable blocks and blocks outside any loop
/// have depth 0.
///
/// Saturates at `std.math.maxInt(u8)` — pathological CFGs with hundreds
/// of nesting levels would otherwise wrap.
///
/// Caller owns the returned slice (length `func.blocks.items.len`).
pub fn computeLoopDepthByBlock(
    func: *const ir.IrFunction,
    forest: *const LoopForest,
    allocator: std.mem.Allocator,
) ![]u8 {
    const nblocks = func.blocks.items.len;
    const depths = try allocator.alloc(u8, nblocks);
    @memset(depths, 0);
    for (forest.loops) |loop| {
        for (loop.blocks) |bid| {
            if (bid >= nblocks) continue;
            depths[bid] = std.math.add(u8, depths[bid], 1) catch std.math.maxInt(u8);
        }
    }
    return depths;
}

// ── Block frequency estimation ──────────────────────────────────────────

/// Maximum loop-depth amplification factor exponent. A block nested inside
/// `k` natural loops gets its base frequency multiplied by `10^min(k, MAX_LOOP_DEPTH_EXP)`.
/// Capped to keep the result well within `f32` range even for deeply
/// nested loops (10^6 still fits comfortably).
const MAX_LOOP_DEPTH_EXP: u8 = 6;

/// Per-loop trip count assumed by the heuristic. Mirrors what LLVM's
/// BlockFrequencyInfo uses as a default when no profile data is available.
pub const LOOP_TRIP_FACTOR: f32 = 10.0;

/// Estimate static execution frequency for every block of `func`,
/// relative to the entry block (which has frequency `1.0`).
///
/// The heuristic is a single-pass push-flow model:
///
///   1. Walk reachable blocks in reverse post-order from the entry.
///      Each block `b` distributes its frequency uniformly across its
///      forward-edge successors (`share = freq[b] / out_degree`).
///      Back-edges (those whose target dominates the source — i.e. the
///      back-edges of natural loops) are skipped so the flow is acyclic;
///      loop amplification is added in a second step.
///
///   2. For every natural loop, multiply `freq[b]` by `LOOP_TRIP_FACTOR`
///      for each loop that contains `b`. Loop depth is saturated at
///      `MAX_LOOP_DEPTH_EXP` to keep the values bounded.
///
/// Unreachable blocks (those with no incoming flow from the entry) keep
/// frequency `0.0`. The returned slice is indexed by `BlockId` and the
/// caller owns it.
///
/// This is a deliberately simple static heuristic — no edge profiling,
/// no branch-bias hints, no irreducible-cycle handling. It is intended
/// only as input to layout/cold-sinking passes; correctness of generated
/// code never depends on these numbers.
pub fn computeBlockFrequencies(
    func: *const ir.IrFunction,
    allocator: std.mem.Allocator,
) ![]f32 {
    const nblocks = func.blocks.items.len;
    const freq = try allocator.alloc(f32, nblocks);
    errdefer allocator.free(freq);
    @memset(freq, 0.0);
    if (nblocks == 0) return freq;

    // Successors are required to push flow.
    var successors = try buildSuccessors(func, allocator);
    defer successors.deinit();

    // Dominators identify back-edges (target dominates source).
    var dom = try computeDominators(func, allocator);
    defer dom.deinit();

    // Walk reachable blocks in reverse post-order. `dom.post_order` is
    // in DFS post-order (lowest index = first popped), so iterating it
    // back-to-front yields RPO with the entry first.
    freq[0] = 1.0;
    var i: usize = dom.post_order.len;
    while (i > 0) {
        i -= 1;
        const b = dom.post_order[i];
        const f = freq[b];
        if (f == 0.0) continue; // no flow to distribute

        const succs = successors.get(b) orelse continue;
        if (succs.len == 0) continue;

        // Count forward (non-back-edge) successors. A back-edge is one
        // whose target dominates the source.
        var forward_count: u32 = 0;
        for (succs) |s| {
            if (s >= nblocks) continue;
            if (dom.dominates(s, b)) continue; // back-edge
            forward_count += 1;
        }
        if (forward_count == 0) continue;

        const share = f / @as(f32, @floatFromInt(forward_count));
        for (succs) |s| {
            if (s >= nblocks) continue;
            if (dom.dominates(s, b)) continue; // back-edge
            freq[s] += share;
        }
    }

    // Apply loop-depth amplification. Each natural loop containing a
    // block multiplies its frequency by `LOOP_TRIP_FACTOR` (saturated
    // at `MAX_LOOP_DEPTH_EXP`).
    var lf = try computeLoops(func, &dom, allocator);
    defer lf.deinit();
    if (lf.loops.len > 0) {
        const depth = try allocator.alloc(u8, nblocks);
        defer allocator.free(depth);
        @memset(depth, 0);
        for (lf.loops) |*loop| {
            for (loop.blocks) |bid| {
                if (depth[bid] < MAX_LOOP_DEPTH_EXP) depth[bid] += 1;
            }
        }
        for (freq, 0..) |*f, idx| {
            if (f.* == 0.0) continue;
            var k: u8 = 0;
            while (k < depth[idx]) : (k += 1) f.* *= LOOP_TRIP_FACTOR;
        }
    }

    return freq;
}

// ── Tests ───────────────────────────────────────────────────────────────

test "buildSuccessors: linear block" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const block0 = func.getBlock(b0);
    try block0.append(.{ .op = .{ .ret = null } });

    var succs = try buildSuccessors(&func, allocator);
    defer succs.deinit();

    try std.testing.expectEqual(@as(usize, 0), succs.get(b0).?.len);
}

test "buildSuccessors: branch block" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const block0 = func.getBlock(b0);
    const v0 = func.newVReg();
    try block0.append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0 });
    try block0.append(.{ .op = .{ .br_if = .{ .cond = v0, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b1).append(.{ .op = .{ .ret = null } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = null } });

    var succs = try buildSuccessors(&func, allocator);
    defer succs.deinit();

    try std.testing.expectEqual(@as(usize, 2), succs.get(b0).?.len);
    try std.testing.expectEqual(@as(usize, 0), succs.get(b1).?.len);
}

test "computeLiveness: simple def-use in one block" {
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

    var liveness = try computeLiveness(&func, allocator);
    defer liveness.deinit();

    // Nothing should be live_in at the entry block
    try std.testing.expectEqual(@as(u32, 0), liveness.get(b0).?.live_in.count());
    // Nothing should be live_out (ret terminates)
    try std.testing.expectEqual(@as(u32, 0), liveness.get(b0).?.live_out.count());
}

test "computeLiveRanges: basic ranges" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const block0 = func.getBlock(b0);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    try block0.append(.{ .op = .{ .iconst_32 = 10 }, .dest = v0 }); // pos 0
    try block0.append(.{ .op = .{ .iconst_32 = 20 }, .dest = v1 }); // pos 1
    try block0.append(.{ .op = .{ .add = .{ .lhs = v0, .rhs = v1 } }, .dest = v2 }); // pos 2
    try block0.append(.{ .op = .{ .ret = v2 } }); // pos 3

    const ranges = try computeLiveRanges(&func, allocator);
    defer allocator.free(ranges);

    // Should have 3 live ranges (v0, v1, v2)
    try std.testing.expectEqual(@as(usize, 3), ranges.len);
    // Sorted by start: v0 at 0, v1 at 1, v2 at 2
    try std.testing.expectEqual(@as(u32, 0), ranges[0].start);
    try std.testing.expectEqual(@as(u32, 2), ranges[0].end); // v0 used at pos 2 (add)
    try std.testing.expectEqual(@as(u32, 1), ranges[1].start);
    try std.testing.expectEqual(@as(u32, 2), ranges[1].end); // v1 used at pos 2 (add)
    try std.testing.expectEqual(@as(u32, 2), ranges[2].start);
    try std.testing.expectEqual(@as(u32, 3), ranges[2].end); // v2 used at pos 3 (ret)
}

test "relaxed SIMD liveness propagates allocation failures" {
    const FailingRecorder = struct {
        pub fn put(_: @This(), _: ir.VReg, _: u32) !void {
            return error.OutOfMemory;
        }
    };
    const cases = [_]ir.Inst{
        .{ .op = .{ .simd_relaxed_unary = .{
            .op = .i32x4_trunc_f32x4_s,
            .vector = 1,
        } } },
        .{ .op = .{ .simd_relaxed_binary = .{
            .op = .i16x8_dot_i8x16_i7x16_s,
            .lhs = 1,
            .rhs = 2,
        } } },
        .{ .op = .{ .simd_relaxed_ternary = .{
            .op = .f32x4_madd,
            .a = 1,
            .b = 2,
            .c = 3,
        } } },
    };

    for (cases) |inst| {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
        var live = std.AutoHashMap(ir.VReg, void).init(failing.allocator());
        defer live.deinit();
        try std.testing.expectError(error.OutOfMemory, addInstUses(&live, inst));
        try std.testing.expectError(error.OutOfMemory, updateLastUse(FailingRecorder{}, inst, 0));
    }
}

test "computeLiveRanges: v128 ranges retain type" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const block0 = func.getBlock(b0);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    try block0.append(.{ .op = .{ .v128_const = 0xFFFF }, .dest = v0, .type = .v128 });
    try block0.append(.{ .op = .{ .v128_not = v0 }, .dest = v1, .type = .v128 });
    try block0.append(.{ .op = .{ .i32x4_extract_lane = .{ .vector = v1, .lane = 0 } }, .dest = v2, .type = .i32 });
    try block0.append(.{ .op = .{ .ret = v2 } });

    const ranges = try computeLiveRanges(&func, allocator);
    defer allocator.free(ranges);

    try std.testing.expectEqual(@as(usize, 3), ranges.len);
    try std.testing.expectEqual(ir.IrType.v128, ranges[0].type);
    try std.testing.expectEqual(ir.IrType.v128, ranges[1].type);
    try std.testing.expectEqual(ir.IrType.i32, ranges[2].type);
    try std.testing.expectEqual(@as(u32, 1), ranges[0].end);
    try std.testing.expectEqual(@as(u32, 2), ranges[1].end);
}

test "computeLiveRanges: call with explicit args" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const block0 = func.getBlock(b0);
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    const args = try allocator.alloc(ir.VReg, 2);
    args[0] = v0;
    args[1] = v1;
    try block0.append(.{ .op = .{ .iconst_32 = 10 }, .dest = v0 }); // pos 0
    try block0.append(.{ .op = .{ .iconst_32 = 20 }, .dest = v1 }); // pos 1
    try block0.append(.{ .op = .{ .call = .{ .func_idx = 0, .args = args } }, .dest = v2 }); // pos 2
    try block0.append(.{ .op = .{ .ret = v2 } }); // pos 3

    const ranges = try computeLiveRanges(&func, allocator);
    defer allocator.free(ranges);

    try std.testing.expectEqual(@as(usize, 3), ranges.len);
    // v0: defined at 0, used at 2 (call arg)
    try std.testing.expectEqual(@as(u32, 0), ranges[0].start);
    try std.testing.expectEqual(@as(u32, 2), ranges[0].end);
    // v1: defined at 1, used at 2 (call arg)
    try std.testing.expectEqual(@as(u32, 1), ranges[1].start);
    try std.testing.expectEqual(@as(u32, 2), ranges[1].end);
}

test "computeLiveness: cross-block value is live" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 1, 1);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const block0 = func.getBlock(b0);
    const block1 = func.getBlock(b1);

    const v0 = func.newVReg();
    try block0.append(.{ .op = .{ .iconst_32 = 42 }, .dest = v0 });
    try block0.append(.{ .op = .{ .local_set = .{ .idx = 0, .val = v0 } } });
    try block0.append(.{ .op = .{ .br = b1 } });

    const v1 = func.newVReg();
    try block1.append(.{ .op = .{ .local_get = 0 }, .dest = v1 });
    try block1.append(.{ .op = .{ .ret = v1 } });

    var liveness = try computeLiveness(&func, allocator);
    defer liveness.deinit();

    // Block 0 should have nothing live_in (entry block)
    try std.testing.expectEqual(@as(u32, 0), liveness.get(b0).?.live_in.count());
}

const DiamondPhi = struct {
    b0: ir.BlockId,
    b1: ir.BlockId,
    b2: ir.BlockId,
    b3: ir.BlockId,
    b4: ir.BlockId,
    v_a: ir.VReg,
    v_cond: ir.VReg,
    v_b: ir.VReg,
    v_c: ir.VReg,
    v_phi: ir.VReg,
    v_res: ir.VReg,
};

/// 5-block diamond with a join phi:
///   b0: v_a=10; v_cond=1; br b1
///   b1: br_if v_cond -> b2, b3
///   b2: v_b=20; br b4
///   b3: v_c=30; br b4
///   b4: v_phi = phi[(b2,v_b),(b3,v_c)]; v_res = v_phi + v_a; ret v_res
fn buildDiamondPhi(func: *ir.IrFunction, allocator: std.mem.Allocator) !DiamondPhi {
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();
    const b4 = try func.newBlock();

    const v_a = func.newVReg();
    const v_cond = func.newVReg();
    const v_b = func.newVReg();
    const v_c = func.newVReg();
    const v_phi = func.newVReg();
    const v_res = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 10 }, .dest = v_a, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_cond, .type = .i32 });
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 }, .type = .void });

    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b2, .else_block = b3 } }, .type = .void });

    try func.getBlock(b2).append(.{ .op = .{ .iconst_32 = 20 }, .dest = v_b, .type = .i32 });
    try func.getBlock(b2).append(.{ .op = .{ .br = b4 }, .type = .void });

    try func.getBlock(b3).append(.{ .op = .{ .iconst_32 = 30 }, .dest = v_c, .type = .i32 });
    try func.getBlock(b3).append(.{ .op = .{ .br = b4 }, .type = .void });

    const edges = try allocator.dupe(ir.Inst.PhiEdge, &.{
        .{ .block = b2, .val = v_b },
        .{ .block = b3, .val = v_c },
    });
    try func.getBlock(b4).append(.{ .op = .{ .phi = edges }, .dest = v_phi, .type = .i32 });
    try func.getBlock(b4).append(.{ .op = .{ .add = .{ .lhs = v_phi, .rhs = v_a } }, .dest = v_res, .type = .i32 });
    try func.getBlock(b4).append(.{ .op = .{ .ret = v_res }, .type = .void });

    return .{ .b0 = b0, .b1 = b1, .b2 = b2, .b3 = b3, .b4 = b4, .v_a = v_a, .v_cond = v_cond, .v_b = v_b, .v_c = v_c, .v_phi = v_phi, .v_res = v_res };
}

fn findRange(ranges: []const LiveRange, vreg: ir.VReg) ?LiveRange {
    for (ranges) |r| if (r.vreg == vreg) return r;
    return null;
}

test "computeSsaLiveness: diamond phi — arms live only out of their own predecessor" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const d = try buildDiamondPhi(&func, allocator);

    var liveness = try computeSsaLiveness(&func, allocator);
    defer liveness.deinit();

    const lo_b2 = liveness.get(d.b2).?.live_out;
    const lo_b3 = liveness.get(d.b3).?.live_out;
    const li_b4 = liveness.get(d.b4).?.live_in;

    // Each arm is live-out of ITS predecessor only — the other branch's
    // value must NOT bleed in (the bug the legacy in-block handling has).
    try std.testing.expect(lo_b2.contains(d.v_b));
    try std.testing.expect(!lo_b2.contains(d.v_c));
    try std.testing.expect(lo_b3.contains(d.v_c));
    try std.testing.expect(!lo_b3.contains(d.v_b));

    // The join's live_in excludes both arms and the phi dest; only the
    // cross-diamond value v_a is live in.
    try std.testing.expect(li_b4.contains(d.v_a));
    try std.testing.expect(!li_b4.contains(d.v_b));
    try std.testing.expect(!li_b4.contains(d.v_c));
    try std.testing.expect(!li_b4.contains(d.v_phi));

    // The phi dest never leaks back into a predecessor's live_out.
    try std.testing.expect(!lo_b2.contains(d.v_phi));
    try std.testing.expect(!lo_b3.contains(d.v_phi));

    // v_a is live across the whole diamond.
    try std.testing.expect(liveness.get(d.b0).?.live_out.contains(d.v_a));
    try std.testing.expect(lo_b2.contains(d.v_a));
    try std.testing.expect(lo_b3.contains(d.v_a));
}

test "computeSsaLiveRanges: diamond phi reference ranges (#392 step 1)" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const d = try buildDiamondPhi(&func, allocator);

    const ranges = try computeSsaLiveRanges(&func, null, allocator);
    defer allocator.free(ranges);

    // One interval per SSA value, each with a def.
    try std.testing.expectEqual(@as(usize, 6), ranges.len);

    // Global indices (sequential block order b0..b4):
    //   0 v_a=const   1 v_cond=const   2 br
    //   3 br_if
    //   4 v_b=const   5 br
    //   6 v_c=const   7 br
    //   8 v_phi=phi   9 v_res=add      10 ret
    const ra = findRange(ranges, d.v_a).?;
    try std.testing.expectEqual(@as(u32, 0), ra.start);
    try std.testing.expectEqual(@as(u32, 9), ra.end); // last use at the add

    const rcond = findRange(ranges, d.v_cond).?;
    try std.testing.expectEqual(@as(u32, 1), rcond.start);
    try std.testing.expectEqual(@as(u32, 3), rcond.end); // br_if

    // The crux: each phi arm ends at ITS predecessor's terminator, NOT at
    // the phi (index 8). v_b: def 4, live-out of b2 → b2 terminator = 5.
    const rb = findRange(ranges, d.v_b).?;
    try std.testing.expectEqual(@as(u32, 4), rb.start);
    try std.testing.expectEqual(@as(u32, 5), rb.end);

    const rc = findRange(ranges, d.v_c).?;
    try std.testing.expectEqual(@as(u32, 6), rc.start);
    try std.testing.expectEqual(@as(u32, 7), rc.end);

    const rphi = findRange(ranges, d.v_phi).?;
    try std.testing.expectEqual(@as(u32, 8), rphi.start);
    try std.testing.expectEqual(@as(u32, 9), rphi.end);

    const rres = findRange(ranges, d.v_res).?;
    try std.testing.expectEqual(@as(u32, 9), rres.start);
    try std.testing.expectEqual(@as(u32, 10), rres.end);
}

test "computeSsaLiveRanges vs legacy: phi arm not extended into the join block" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const d = try buildDiamondPhi(&func, allocator);

    const ssa = try computeSsaLiveRanges(&func, null, allocator);
    defer allocator.free(ssa);
    const legacy = try computeLiveRanges(&func, allocator);
    defer allocator.free(legacy);

    // Legacy counts the phi arm as an in-block use at the phi (index 8),
    // over-extending v_b's range into the join; SSA ends it at b2's
    // terminator (index 5).
    const ssa_b = findRange(ssa, d.v_b).?;
    const legacy_b = findRange(legacy, d.v_b).?;
    try std.testing.expectEqual(@as(u32, 5), ssa_b.end);
    try std.testing.expect(legacy_b.end > ssa_b.end);
}

test "computeLiveRanges: loop-carried parallel_copy dst spans the back-edge (#818)" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    // CFG with a loop whose carried value `v_loop` is the dst of a
    // `parallel_copy` placed on the back-edge (latch) — i.e. defined LATE
    // in linear order — but used at the loop header (early). This mirrors
    // the post-#540 lowered shape where `coalescePhiLocalsToParallelCopy`
    // routes phi resolution through a register `parallel_copy` instead of a
    // frame round-trip.
    //
    //   b0 (entry):  br b1
    //   b1 (header): use v_loop ; br_if -> b2 (latch) | b3 (exit)
    //   b2 (latch):  parallel_copy (v_loop <- v_src) ; br b1   (back-edge)
    //   b3 (exit):   ret
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();

    const v_loop = func.newVReg();
    const v_cond = func.newVReg();
    const v_use = func.newVReg();
    const v_src = func.newVReg();

    // b0: pos0 br
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });
    // b1 (header): pos1 cond, pos2 use(v_loop), pos3 br_if
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_cond });
    try func.getBlock(b1).append(.{ .op = .{ .add = .{ .lhs = v_loop, .rhs = v_loop } }, .dest = v_use });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b2, .else_block = b3 } } });
    // b2 (latch): pos4 v_src, pos5 parallel_copy(v_loop<-v_src), pos6 br
    try func.getBlock(b2).append(.{ .op = .{ .iconst_32 = 7 }, .dest = v_src });
    const copies = try allocator.dupe(ir.Inst.ParallelCopy, &.{.{ .dst = v_loop, .src = v_src, .ty = .i32 }});
    try func.getBlock(b2).append(.{ .op = .{ .parallel_copy = copies } });
    try func.getBlock(b2).append(.{ .op = .{ .br = b1 } });
    // b3 (exit): ret
    try func.getBlock(b3).append(.{ .op = .{ .ret = v_use } });

    const ranges = try computeLiveRanges(&func, allocator);
    defer allocator.free(ranges);

    const r_loop = findRange(ranges, v_loop).?;
    const header_use_pos: u32 = 2; // the `add` reading v_loop
    const latch_def_pos: u32 = 5; // the parallel_copy defining v_loop

    // Pre-#818 the builder set start = def_pos = latch (5) and only
    // extended `end`, collapsing the interval to ≈[5,6] and MISSING the
    // header use at pos 2 — the allocator would then reuse v_loop's
    // register inside the loop and clobber the loop-carried value. The fix
    // pulls `start` back to the earliest live-in, so the range must span
    // from at-or-before the header use through at-or-after the latch def.
    try std.testing.expect(r_loop.start <= header_use_pos);
    try std.testing.expect(r_loop.end >= latch_def_pos);
}

test "computeLiveRanges: multi-def parallel_copy dst extends end to all def sites" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    // Diamond where v_phi is defined by parallel_copy in both b1 and b2
    // and never used in b3: its live range must still cover the later
    // parallel_copy definition in b2 so regalloc does not assign v_phi's
    // register to another value live across b2's parallel_copy.
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();

    const v_cond = func.newVReg();
    const v_s1 = func.newVReg();
    const v_s2 = func.newVReg();
    const v_phi = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_cond });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b1, .else_block = b2 } } });

    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 10 }, .dest = v_s1 });
    const c1 = try allocator.dupe(ir.Inst.ParallelCopy, &.{.{ .dst = v_phi, .src = v_s1, .ty = .i32 }});
    try func.getBlock(b1).append(.{ .op = .{ .parallel_copy = c1 } });
    try func.getBlock(b1).append(.{ .op = .{ .br = b3 } });

    try func.getBlock(b2).append(.{ .op = .{ .iconst_32 = 20 }, .dest = v_s2 });
    const c2 = try allocator.dupe(ir.Inst.ParallelCopy, &.{.{ .dst = v_phi, .src = v_s2, .ty = .i32 }});
    try func.getBlock(b2).append(.{ .op = .{ .parallel_copy = c2 } });
    try func.getBlock(b2).append(.{ .op = .{ .br = b3 } });

    try func.getBlock(b3).append(.{ .op = .{ .ret = null } });

    const ranges = try computeLiveRanges(&func, allocator);
    defer allocator.free(ranges);

    const r_phi = findRange(ranges, v_phi).?;
    // b0: 0,1; b1: 2,3(def1),4; b2: 5,6(def2),7; b3: 8
    try std.testing.expectEqual(@as(u32, 3), r_phi.start);
    try std.testing.expect(r_phi.end >= 6);
}

test "buildSuccessors: loop backedge" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const block0 = func.getBlock(b0);
    const block1 = func.getBlock(b1);

    try block0.append(.{ .op = .{ .br = b1 } });
    const v0 = func.newVReg();
    try block1.append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0 });
    try block1.append(.{ .op = .{ .br_if = .{ .cond = v0, .then_block = b0, .else_block = b1 } } });

    var succs = try buildSuccessors(&func, allocator);
    defer succs.deinit();

    // Block 0 has successor b1
    try std.testing.expectEqual(@as(usize, 1), succs.get(b0).?.len);
    // Block 1 has successors b0 and b1 (loop)
    try std.testing.expectEqual(@as(usize, 2), succs.get(b1).?.len);
}

test "buildPredecessors: diamond" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    // entry → {b1, b2} → b3
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();
    const v0 = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0 });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = v0, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b1).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b2).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b3).append(.{ .op = .{ .ret = null } });

    var preds = try buildPredecessors(&func, allocator);
    defer preds.deinit();

    try std.testing.expectEqual(@as(usize, 0), preds.get(b0).?.len);
    try std.testing.expectEqual(@as(usize, 1), preds.get(b1).?.len);
    try std.testing.expectEqual(@as(usize, 1), preds.get(b2).?.len);
    try std.testing.expectEqual(@as(usize, 2), preds.get(b3).?.len);
}

test "DomTree.dominates agrees with walking immediate dominators" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xd0d0);
    const random = prng.random();
    for (0..200) |_| {
        var func = ir.IrFunction.init(allocator, 0, 0, 0);
        defer func.deinit();
        const n = 1 + random.uintLessThan(u32, 14);
        for (0..n) |_| _ = try func.newBlock();
        for (func.blocks.items) |*block| {
            const a = random.uintLessThan(u32, n);
            const b = random.uintLessThan(u32, n);
            try block.append(.{ .op = switch (random.uintLessThan(u8, 5)) {
                0 => .{ .ret = null },
                1 => .{ .br = a },
                else => .{ .br_if = .{ .cond = 0, .then_block = a, .else_block = b } },
            } });
        }
        var dom = try computeDominators(&func, allocator);
        defer dom.deinit();
        for (0..n) |bi| {
            const b: ir.BlockId = @intCast(bi);
            for (0..n + 2) |ai| {
                const a: ir.BlockId = @intCast(ai);
                var want = a == b;
                var cur = b;
                while (!want) {
                    const parent = dom.idom[cur] orelse break;
                    if (parent == cur) break;
                    want = parent == a;
                    cur = parent;
                }
                try std.testing.expectEqual(want, dom.dominates(a, b));
            }
        }
    }
}

fn expectDomTreeEqual(expected: *const DomTree, actual: *const DomTree) !void {
    try std.testing.expectEqual(expected.idom.len, actual.idom.len);
    for (expected.idom, actual.idom) |e, a| try std.testing.expectEqual(e, a);
    try std.testing.expectEqual(expected.post_num.len, actual.post_num.len);
    for (expected.post_num, actual.post_num) |e, a| try std.testing.expectEqual(e, a);
    try std.testing.expectEqual(expected.post_order.len, actual.post_order.len);
    for (expected.post_order, actual.post_order) |e, a| try std.testing.expectEqual(e, a);
}

test "CfgAnalysisCache: predecessor cache deduplicates repeated br_table targets" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const idx = func.newVReg();
    const targets = try allocator.dupe(ir.BlockId, &.{ b1, b1 });
    try func.owned_br_table_targets.append(allocator, targets);
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 0 }, .dest = idx });
    try func.getBlock(b0).append(.{ .op = .{ .br_table = .{ .index = idx, .targets = targets, .default = b1 } } });
    try func.getBlock(b1).append(.{ .op = .{ .ret = null } });

    var cache = CfgAnalysisCache.init(allocator);
    defer cache.deinit();

    const preds = try cache.getPredecessors(&func);
    try std.testing.expectEqual(@as(usize, 1), preds.get(b1).?.len);
    try std.testing.expectEqual(b0, preds.get(b1).?[0]);
}

test "CfgAnalysisCache: invalidate keeps dominators after non-CFG edit" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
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

    var cache = CfgAnalysisCache.init(allocator);
    defer cache.deinit();

    const dom_before = try cache.getDominators(&func);
    const idom_ptr = dom_before.idom.ptr;
    const post_num_ptr = dom_before.post_num.ptr;
    const post_order_ptr = dom_before.post_order.ptr;

    func.getBlock(b0).instructions.items[0].op = .{ .iconst_32 = 7 };
    cache.invalidate();
    try std.testing.expect(cache.dirty);

    const dom_after = try cache.getDominators(&func);
    try std.testing.expect(!cache.dirty);
    try std.testing.expect(idom_ptr == dom_after.idom.ptr);
    try std.testing.expect(post_num_ptr == dom_after.post_num.ptr);
    try std.testing.expect(post_order_ptr == dom_after.post_order.ptr);

    var fresh = try computeDominators(&func, allocator);
    defer fresh.deinit();
    try expectDomTreeEqual(&fresh, dom_after);
}

test "CfgAnalysisCache: invalidate refreshes dominators after branch retarget" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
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

    var cache = CfgAnalysisCache.init(allocator);
    defer cache.deinit();

    const dom_before = try cache.getDominators(&func);
    try std.testing.expectEqual(@as(?ir.BlockId, b0), dom_before.idom[b3]);

    func.getBlock(b0).instructions.items[1].op.br_if.else_block = b1;
    cache.invalidate();
    try std.testing.expect(cache.dirty);

    const dom_after = try cache.getDominators(&func);
    try std.testing.expect(!cache.dirty);
    try std.testing.expectEqual(@as(?ir.BlockId, b1), dom_after.idom[b3]);

    var fresh = try computeDominators(&func, allocator);
    defer fresh.deinit();
    try expectDomTreeEqual(&fresh, dom_after);
}

test "computeDominators: linear chain" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });
    try func.getBlock(b1).append(.{ .op = .{ .br = b2 } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = null } });

    var dom = try computeDominators(&func, allocator);
    defer dom.deinit();

    try std.testing.expectEqual(@as(?ir.BlockId, b0), dom.idom[b0]);
    try std.testing.expectEqual(@as(?ir.BlockId, b0), dom.idom[b1]);
    try std.testing.expectEqual(@as(?ir.BlockId, b1), dom.idom[b2]);
    try std.testing.expect(dom.dominates(b0, b2));
    try std.testing.expect(dom.dominates(b1, b2));
    try std.testing.expect(!dom.dominates(b2, b0));
}

test "computeDominators: diamond idom is entry for merge" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();
    const v0 = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0 });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = v0, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b1).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b2).append(.{ .op = .{ .br = b3 } });
    try func.getBlock(b3).append(.{ .op = .{ .ret = null } });

    var dom = try computeDominators(&func, allocator);
    defer dom.deinit();

    // Entry dominates itself.
    try std.testing.expectEqual(@as(?ir.BlockId, b0), dom.idom[b0]);
    // Sides' idom is entry.
    try std.testing.expectEqual(@as(?ir.BlockId, b0), dom.idom[b1]);
    try std.testing.expectEqual(@as(?ir.BlockId, b0), dom.idom[b2]);
    // Merge's idom is entry (neither side dominates the merge).
    try std.testing.expectEqual(@as(?ir.BlockId, b0), dom.idom[b3]);

    try std.testing.expect(dom.dominates(b0, b3));
    try std.testing.expect(!dom.dominates(b1, b3));
    try std.testing.expect(!dom.dominates(b2, b3));
}

test "computeDominators: simple loop" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    // b0 → b1 → (self-loop or to b2)
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const v0 = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0 });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v0, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = null } });

    var dom = try computeDominators(&func, allocator);
    defer dom.deinit();

    try std.testing.expectEqual(@as(?ir.BlockId, b0), dom.idom[b0]);
    try std.testing.expectEqual(@as(?ir.BlockId, b0), dom.idom[b1]);
    // b1 is the only predecessor of b2 that is reachable; b1 dominates b2.
    try std.testing.expectEqual(@as(?ir.BlockId, b1), dom.idom[b2]);
    try std.testing.expect(dom.dominates(b0, b2));
    try std.testing.expect(dom.dominates(b1, b2));
}

test "computeDominators: unreachable block has null idom" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock(); // unreachable
    try func.getBlock(b0).append(.{ .op = .{ .ret = null } });
    try func.getBlock(b1).append(.{ .op = .{ .ret = null } });

    var dom = try computeDominators(&func, allocator);
    defer dom.deinit();

    try std.testing.expectEqual(@as(?ir.BlockId, b0), dom.idom[b0]);
    try std.testing.expectEqual(@as(?ir.BlockId, null), dom.idom[b1]);
    try std.testing.expect(!dom.dominates(b0, b1));
}

test "computeLoops: no loops in DAG" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });
    try func.getBlock(b1).append(.{ .op = .{ .ret = null } });

    var dom = try computeDominators(&func, allocator);
    defer dom.deinit();
    var lf = try computeLoops(&func, &dom, allocator);
    defer lf.deinit();

    try std.testing.expectEqual(@as(usize, 0), lf.loops.len);
    try std.testing.expect(!lf.isHeader(b0));
    try std.testing.expect(!lf.isHeader(b1));
}

test "computeLoops: self-loop" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const b1 = try func.newBlock(); // self-loop
    const b2 = try func.newBlock();
    const v0 = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0 });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v0, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = null } });

    var dom = try computeDominators(&func, allocator);
    defer dom.deinit();
    var lf = try computeLoops(&func, &dom, allocator);
    defer lf.deinit();

    try std.testing.expectEqual(@as(usize, 1), lf.loops.len);
    const loop = &lf.loops[0];
    try std.testing.expectEqual(b1, loop.header);
    try std.testing.expectEqual(@as(usize, 1), loop.latches.len);
    try std.testing.expectEqual(b1, loop.latches[0]);
    try std.testing.expect(loop.containsBlock(b1));
    try std.testing.expect(!loop.containsBlock(b0));
    try std.testing.expect(!loop.containsBlock(b2));
    try std.testing.expect(lf.isHeader(b1));
}

test "computeLoops: while-loop body" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    // b0 → b1(header) → b2(body) → b1 (back-edge) | b3(exit)
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();
    const v0 = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0 });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v0, .then_block = b2, .else_block = b3 } } });
    try func.getBlock(b2).append(.{ .op = .{ .br = b1 } });
    try func.getBlock(b3).append(.{ .op = .{ .ret = null } });

    var dom = try computeDominators(&func, allocator);
    defer dom.deinit();
    var lf = try computeLoops(&func, &dom, allocator);
    defer lf.deinit();

    try std.testing.expectEqual(@as(usize, 1), lf.loops.len);
    const loop = &lf.loops[0];
    try std.testing.expectEqual(b1, loop.header);
    try std.testing.expectEqual(@as(usize, 2), loop.blocks.len);
    try std.testing.expect(loop.containsBlock(b1));
    try std.testing.expect(loop.containsBlock(b2));
    try std.testing.expect(!loop.containsBlock(b0));
    try std.testing.expect(!loop.containsBlock(b3));
    try std.testing.expectEqual(@as(usize, 1), loop.latches.len);
    try std.testing.expectEqual(b2, loop.latches[0]);
}

test "computeLoops: multiple latches share header" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    // b0 → h; h branches to b2 or b3; both jump back to h; h has exit b4.
    const b0 = try func.newBlock();
    const h = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();
    const b4 = try func.newBlock();
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .br = h } });
    try func.getBlock(h).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0 });
    try func.getBlock(h).append(.{ .op = .{ .br_if = .{ .cond = v0, .then_block = b2, .else_block = b3 } } });
    try func.getBlock(b2).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v1 });
    try func.getBlock(b2).append(.{ .op = .{ .br_if = .{ .cond = v1, .then_block = h, .else_block = b4 } } });
    try func.getBlock(b3).append(.{ .op = .{ .br = h } });
    try func.getBlock(b4).append(.{ .op = .{ .ret = null } });

    var dom = try computeDominators(&func, allocator);
    defer dom.deinit();
    var lf = try computeLoops(&func, &dom, allocator);
    defer lf.deinit();

    try std.testing.expectEqual(@as(usize, 1), lf.loops.len);
    const loop = &lf.loops[0];
    try std.testing.expectEqual(h, loop.header);
    try std.testing.expectEqual(@as(usize, 2), loop.latches.len);
    // Sorted ascending.
    try std.testing.expectEqual(b2, loop.latches[0]);
    try std.testing.expectEqual(b3, loop.latches[1]);
    try std.testing.expect(loop.containsBlock(h));
    try std.testing.expect(loop.containsBlock(b2));
    try std.testing.expect(loop.containsBlock(b3));
    try std.testing.expect(!loop.containsBlock(b0));
    try std.testing.expect(!loop.containsBlock(b4));
}

test "computeLoops: nested loops" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    // outer: h_o → h_i → body → h_i (inner back-edge) | exit_i → h_o (outer back-edge) | exit_o
    const b0 = try func.newBlock();
    const h_o = try func.newBlock();
    const h_i = try func.newBlock();
    const body = try func.newBlock();
    const exit_i = try func.newBlock();
    const exit_o = try func.newBlock();
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .br = h_o } });
    try func.getBlock(h_o).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0 });
    try func.getBlock(h_o).append(.{ .op = .{ .br_if = .{ .cond = v0, .then_block = h_i, .else_block = exit_o } } });
    try func.getBlock(h_i).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v1 });
    try func.getBlock(h_i).append(.{ .op = .{ .br_if = .{ .cond = v1, .then_block = body, .else_block = exit_i } } });
    try func.getBlock(body).append(.{ .op = .{ .br = h_i } });
    try func.getBlock(exit_i).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v2 });
    try func.getBlock(exit_i).append(.{ .op = .{ .br_if = .{ .cond = v2, .then_block = h_o, .else_block = exit_o } } });
    try func.getBlock(exit_o).append(.{ .op = .{ .ret = null } });

    var dom = try computeDominators(&func, allocator);
    defer dom.deinit();
    var lf = try computeLoops(&func, &dom, allocator);
    defer lf.deinit();

    try std.testing.expectEqual(@as(usize, 2), lf.loops.len);
    try std.testing.expect(lf.isHeader(h_o));
    try std.testing.expect(lf.isHeader(h_i));

    const outer = &lf.loops[lf.header_loop.get(h_o).?];
    const inner = &lf.loops[lf.header_loop.get(h_i).?];

    // Inner loop: h_i and body only.
    try std.testing.expectEqual(@as(usize, 2), inner.blocks.len);
    try std.testing.expect(inner.containsBlock(h_i));
    try std.testing.expect(inner.containsBlock(body));

    // Outer loop contains all inner blocks plus h_o and exit_i.
    try std.testing.expect(outer.containsBlock(h_o));
    try std.testing.expect(outer.containsBlock(h_i));
    try std.testing.expect(outer.containsBlock(body));
    try std.testing.expect(outer.containsBlock(exit_i));
    try std.testing.expect(!outer.containsBlock(exit_o));
    try std.testing.expect(!outer.containsBlock(b0));
}

test "computeLoops: irreducible-ish (no back-edge without dominator) produces no loops" {
    // Ensure we don't spuriously report a loop when CFG has a cycle but
    // no edge target dominates its source (dominator-based natural-loop
    // detection ignores irreducible cycles by design).
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    // b0 → {b1, b2}; b1 → b2; b2 → b1. Neither b1 nor b2 dominates
    // the other because both are entered directly from b0.
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0 });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = v0, .then_block = b1, .else_block = b2 } } });
    try func.getBlock(b1).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v1 });
    try func.getBlock(b1).append(.{ .op = .{ .br_if = .{ .cond = v1, .then_block = b2, .else_block = b0 } } });
    try func.getBlock(b2).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v2 });
    try func.getBlock(b2).append(.{ .op = .{ .br_if = .{ .cond = v2, .then_block = b1, .else_block = b0 } } });

    var dom = try computeDominators(&func, allocator);
    defer dom.deinit();
    var lf = try computeLoops(&func, &dom, allocator);
    defer lf.deinit();

    // Only b0 dominates b1 and b2. There's an edge b1→b0 and b2→b0
    // (b0 dominates both), so those are back-edges ⇒ one natural loop
    // headed at b0. The cycle b1↔b2 is irreducible and not reported.
    try std.testing.expectEqual(@as(usize, 1), lf.loops.len);
    try std.testing.expectEqual(b0, lf.loops[0].header);
    try std.testing.expectEqual(@as(usize, 3), lf.loops[0].blocks.len);
}

// ── Loop-depth annotation on live ranges (issue #382) ──────────────────

test "computeLoopDepthByBlock: nested loop yields depth 2 in body" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    // outer header → inner header → body → inner header → outer header.
    const b0 = try func.newBlock();
    const h_o = try func.newBlock();
    const h_i = try func.newBlock();
    const body = try func.newBlock();
    const exit_i = try func.newBlock();
    const exit_o = try func.newBlock();
    const c_o = func.newVReg();
    const c_i = func.newVReg();
    const c_e = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .br = h_o } });
    try func.getBlock(h_o).append(.{ .op = .{ .iconst_32 = 1 }, .dest = c_o });
    try func.getBlock(h_o).append(.{ .op = .{ .br_if = .{ .cond = c_o, .then_block = h_i, .else_block = exit_o } } });
    try func.getBlock(h_i).append(.{ .op = .{ .iconst_32 = 1 }, .dest = c_i });
    try func.getBlock(h_i).append(.{ .op = .{ .br_if = .{ .cond = c_i, .then_block = body, .else_block = exit_i } } });
    try func.getBlock(body).append(.{ .op = .{ .br = h_i } });
    try func.getBlock(exit_i).append(.{ .op = .{ .iconst_32 = 1 }, .dest = c_e });
    try func.getBlock(exit_i).append(.{ .op = .{ .br_if = .{ .cond = c_e, .then_block = h_o, .else_block = exit_o } } });
    try func.getBlock(exit_o).append(.{ .op = .{ .ret = null } });

    var dom = try computeDominators(&func, allocator);
    defer dom.deinit();
    var forest = try computeLoops(&func, &dom, allocator);
    defer forest.deinit();
    const depths = try computeLoopDepthByBlock(&func, &forest, allocator);
    defer allocator.free(depths);

    try std.testing.expectEqual(@as(u8, 0), depths[b0]);
    try std.testing.expectEqual(@as(u8, 1), depths[h_o]);
    try std.testing.expectEqual(@as(u8, 2), depths[h_i]);
    try std.testing.expectEqual(@as(u8, 2), depths[body]);
    try std.testing.expectEqual(@as(u8, 1), depths[exit_i]);
    try std.testing.expectEqual(@as(u8, 0), depths[exit_o]);
}

test "computeLiveRanges: max_loop_depth annotated for loop body vreg" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    // Single-block self-loop: vreg defined inside the loop must end up
    // with depth 1. A vreg defined before the loop and dead after it
    // would not get depth — we only need to confirm the inside-loop
    // case here.
    const b0 = try func.newBlock();
    const b_hdr = try func.newBlock();
    const b_exit = try func.newBlock();
    const v_cond = func.newVReg();
    const v_loop = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .br = b_hdr } });
    try func.getBlock(b_hdr).append(.{ .op = .{ .iconst_32 = 7 }, .dest = v_loop });
    try func.getBlock(b_hdr).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_cond });
    try func.getBlock(b_hdr).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b_hdr, .else_block = b_exit } } });
    try func.getBlock(b_exit).append(.{ .op = .{ .ret = null } });

    const ranges = try computeLiveRanges(&func, allocator);
    defer allocator.free(ranges);

    // Find vreg defined inside the loop. The header is at depth 1 in
    // its own natural loop.
    var seen = false;
    for (ranges) |r| {
        if (r.vreg == v_loop) {
            try std.testing.expectEqual(@as(u8, 1), r.max_loop_depth);
            seen = true;
        }
    }
    try std.testing.expect(seen);
}

test "computeLiveRanges: max_loop_depth is 0 for ranges outside any loop" {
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

    const ranges = try computeLiveRanges(&func, allocator);
    defer allocator.free(ranges);

    for (ranges) |r| {
        try std.testing.expectEqual(@as(u8, 0), r.max_loop_depth);
    }
}

test "computeBlockFrequencies: single block has frequency 1.0" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    try func.getBlock(b0).append(.{ .op = .{ .ret = null } });

    const freq = try computeBlockFrequencies(&func, allocator);
    defer allocator.free(freq);

    try std.testing.expectEqual(@as(usize, 1), freq.len);
    try std.testing.expectEqual(@as(f32, 1.0), freq[0]);
}

test "computeBlockFrequencies: linear chain preserves frequency" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });
    try func.getBlock(b1).append(.{ .op = .{ .br = b2 } });
    try func.getBlock(b2).append(.{ .op = .{ .ret = null } });

    const freq = try computeBlockFrequencies(&func, allocator);
    defer allocator.free(freq);

    try std.testing.expectEqual(@as(f32, 1.0), freq[0]);
    try std.testing.expectEqual(@as(f32, 1.0), freq[1]);
    try std.testing.expectEqual(@as(f32, 1.0), freq[2]);
}

test "computeBlockFrequencies: diamond splits flow then rejoins" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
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

    const freq = try computeBlockFrequencies(&func, allocator);
    defer allocator.free(freq);

    try std.testing.expectEqual(@as(f32, 1.0), freq[0]);
    try std.testing.expectEqual(@as(f32, 0.5), freq[1]);
    try std.testing.expectEqual(@as(f32, 0.5), freq[2]);
    try std.testing.expectEqual(@as(f32, 1.0), freq[3]);
}

test "computeBlockFrequencies: while-loop body is hotter than entry" {
    // b0 → h; h ⇄ body; h → exit.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const h = try func.newBlock();
    const body = try func.newBlock();
    const exit_b = try func.newBlock();
    const v0 = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .br = h } });
    try func.getBlock(h).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0 });
    try func.getBlock(h).append(.{ .op = .{ .br_if = .{ .cond = v0, .then_block = body, .else_block = exit_b } } });
    try func.getBlock(body).append(.{ .op = .{ .br = h } });
    try func.getBlock(exit_b).append(.{ .op = .{ .ret = null } });

    const freq = try computeBlockFrequencies(&func, allocator);
    defer allocator.free(freq);

    try std.testing.expectEqual(@as(f32, 1.0), freq[b0]);
    // Header gets full inflow from b0; loop factor 10 applied once.
    try std.testing.expectEqual(@as(f32, 10.0), freq[h]);
    // Body receives half of header's pre-loop-factor flow (0.5), then ×10.
    try std.testing.expectEqual(@as(f32, 5.0), freq[body]);
    // Exit is cold (no loop nesting).
    try std.testing.expectEqual(@as(f32, 0.5), freq[exit_b]);
    // Entry < header.
    try std.testing.expect(freq[b0] < freq[h]);
    // Body hotter than entry.
    try std.testing.expect(freq[body] > freq[b0]);
}

test "computeBlockFrequencies: nested loops multiply" {
    // Outer header h_o; inner header h_i nested inside; body inside inner.
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const h_o = try func.newBlock();
    const h_i = try func.newBlock();
    const body = try func.newBlock();
    const exit_i = try func.newBlock();
    const exit_o = try func.newBlock();
    const v0 = func.newVReg();
    const v1 = func.newVReg();
    const v2 = func.newVReg();
    try func.getBlock(b0).append(.{ .op = .{ .br = h_o } });
    try func.getBlock(h_o).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v0 });
    try func.getBlock(h_o).append(.{ .op = .{ .br_if = .{ .cond = v0, .then_block = h_i, .else_block = exit_o } } });
    try func.getBlock(h_i).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v1 });
    try func.getBlock(h_i).append(.{ .op = .{ .br_if = .{ .cond = v1, .then_block = body, .else_block = exit_i } } });
    try func.getBlock(body).append(.{ .op = .{ .br = h_i } });
    try func.getBlock(exit_i).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v2 });
    try func.getBlock(exit_i).append(.{ .op = .{ .br_if = .{ .cond = v2, .then_block = h_o, .else_block = exit_o } } });
    try func.getBlock(exit_o).append(.{ .op = .{ .ret = null } });

    const freq = try computeBlockFrequencies(&func, allocator);
    defer allocator.free(freq);

    // body lies inside both loops ⇒ 100× amplification applied to its
    // pre-amplification inflow (≈0.25), while h_o sees only 10×. The
    // resulting ratio is dominated by the depth difference.
    try std.testing.expect(freq[body] > freq[h_o] * 2.0);
    // h_i lies inside the outer loop and is itself a header ⇒ depth 2,
    // hotter than h_o (depth 1).
    try std.testing.expect(freq[h_i] > freq[h_o] * 2.0);
    // h_o is hotter than its preheader b0.
    try std.testing.expect(freq[h_o] > freq[0]);
    // exit_o is cold (outside every loop) and stays close to entry.
    try std.testing.expect(freq[exit_o] < freq[h_o]);
    try std.testing.expect(freq[exit_o] < 2.0);
}

test "computeBlockFrequencies: unreachable block stays at 0" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    _ = try func.newBlock(); // b2: unreachable, no edges to it
    try func.getBlock(b0).append(.{ .op = .{ .br = b1 } });
    try func.getBlock(b1).append(.{ .op = .{ .ret = null } });

    const freq = try computeBlockFrequencies(&func, allocator);
    defer allocator.free(freq);

    try std.testing.expectEqual(@as(f32, 1.0), freq[0]);
    try std.testing.expectEqual(@as(f32, 1.0), freq[1]);
    try std.testing.expectEqual(@as(f32, 0.0), freq[2]);
}

test "computeLiveRanges: nested loop max_loop_depth weights access depth and hit count" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    const b0 = try func.newBlock();
    const h_o = try func.newBlock();
    const h_i = try func.newBlock();
    const exit_o = try func.newBlock();

    const v_outer_only = func.newVReg();
    const v_inner_hot = func.newVReg();
    const v_inner_tmp = func.newVReg();
    const v_cond_i = func.newVReg();
    const v_cond_o = func.newVReg();

    // v_outer_only is defined in b0 and used in exit_o (spans nested loop, accessed at depth 0).
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 10 }, .dest = v_outer_only });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 20 }, .dest = v_inner_hot });
    try func.getBlock(b0).append(.{ .op = .{ .br = h_o } });

    try func.getBlock(h_o).append(.{ .op = .{ .br = h_i } });

    // Inside inner loop (depth 2), v_inner_hot is used twice.
    try func.getBlock(h_i).append(.{ .op = .{ .add = .{ .lhs = v_inner_hot, .rhs = v_inner_hot } }, .dest = v_inner_tmp });
    try func.getBlock(h_i).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_cond_i });
    try func.getBlock(h_i).append(.{ .op = .{ .br_if = .{ .cond = v_cond_i, .then_block = h_i, .else_block = exit_o } } });

    try func.getBlock(exit_o).append(.{ .op = .{ .add = .{ .lhs = v_outer_only, .rhs = v_inner_tmp } }, .dest = v_cond_o });
    try func.getBlock(exit_o).append(.{ .op = .{ .br_if = .{ .cond = v_cond_o, .then_block = h_o, .else_block = b0 } } });

    const ranges = try computeLiveRanges(&func, allocator);
    defer allocator.free(ranges);

    var depth_outer: ?u8 = null;
    var depth_inner_hot: ?u8 = null;
    var depth_inner_tmp: ?u8 = null;
    for (ranges) |r| {
        if (r.vreg == v_outer_only) depth_outer = r.max_loop_depth;
        if (r.vreg == v_inner_hot) depth_inner_hot = r.max_loop_depth;
        if (r.vreg == v_inner_tmp) depth_inner_tmp = r.max_loop_depth;
    }

    try std.testing.expect(depth_outer != null and depth_inner_hot != null and depth_inner_tmp != null);
    // v_inner_hot is accessed at depth 2 with 2 uses -> higher priority than v_inner_tmp (1 def at depth 2)
    // and much higher than v_outer_only (accessed only at depth 0/1).
    try std.testing.expect(depth_inner_hot.? > depth_inner_tmp.?);
    try std.testing.expect(depth_inner_tmp.? > depth_outer.?);
}

test "populateClobberLiveVregs: marks only vregs live across clobber and excludes RPO hole vregs" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();

    // Diamond CFG: b0 -> {b1, b2}, b1 -> b3, b2 -> b3.
    // v_hole is defined in b0 and used ONLY in b2 (not live in b1).
    // v_live is defined in b0 and used in b3 (live across the call in b1).
    const b0 = try func.newBlock();
    const b1 = try func.newBlock();
    const b2 = try func.newBlock();
    const b3 = try func.newBlock();

    const v_cond = func.newVReg();
    const v_hole = func.newVReg();
    const v_live = func.newVReg();
    const v_call = func.newVReg();
    const v_use2 = func.newVReg();

    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 1 }, .dest = v_cond });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 11 }, .dest = v_hole });
    try func.getBlock(b0).append(.{ .op = .{ .iconst_32 = 22 }, .dest = v_live });
    try func.getBlock(b0).append(.{ .op = .{ .br_if = .{ .cond = v_cond, .then_block = b1, .else_block = b2 } } });

    // b1 has a call at global pos 4 (b0 has 4 insts: 0..3).
    try func.getBlock(b1).append(.{ .op = .{ .call = .{ .func_idx = 0, .args = &.{} } }, .dest = v_call });
    try func.getBlock(b1).append(.{ .op = .{ .br = b3 } });

    try func.getBlock(b2).append(.{ .op = .{ .add = .{ .lhs = v_hole, .rhs = v_hole } }, .dest = v_use2 });
    try func.getBlock(b2).append(.{ .op = .{ .br = b3 } });

    try func.getBlock(b3).append(.{ .op = .{ .ret = v_live } });

    const order = [_]ir.BlockId{ b0, b1, b2, b3 };
    const MockClobber = struct {
        pos: u32,
        live_vregs: ?std.DynamicBitSetUnmanaged = null,
    };
    var clobbers = [_]MockClobber{.{ .pos = 4 }};
    defer for (&clobbers) |*cp| if (cp.live_vregs) |*bs| bs.deinit(allocator);

    try populateClobberLiveVregs(&func, &order, &clobbers, allocator);

    try std.testing.expect(clobbers[0].live_vregs != null);
    const bs = clobbers[0].live_vregs.?;
    try std.testing.expect(bs.isSet(v_live));
    try std.testing.expect(!bs.isSet(v_hole));
}
