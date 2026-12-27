//! Trap ordering for passes that merge or move linear-memory accesses.
//!
//! A wasm trap ends the call, not the instance: memory, globals, tables and
//! dropped segments stay observable afterwards, and so does which trap was
//! raised. A pass may therefore raise an access's out-of-bounds trap earlier
//! only across *transparent* instructions, and only on paths that are certain
//! to reach the access.

const std = @import("std");
const ir = @import("ir.zig");
const analysis = @import("analysis.zig");
const passes = @import("passes.zig");

/// True when an out-of-bounds memory trap raised just before `inst` cannot be
/// told apart from the same trap raised just after it: `inst` changes nothing
/// that outlives the call and cannot trap differently. Linear-memory loads
/// qualify because the trap they can raise is that same trap. Anything not
/// known to be harmless is opaque, so a new opcode defaults to blocking motion.
pub fn isTransparent(inst: ir.Inst) bool {
    return switch (inst.op) {
        .load,
        .v128_load,
        .v128_load_splat,
        .v128_load_zero,
        .v128_load_extend,
        .v128_load_lane,
        .local_get,
        .local_set,
        .global_get,
        .memory_size,
        .table_size,
        .ref_func,
        .select,
        .lea,
        .phi,
        .parallel_copy,
        => true,
        else => passes.isPure(inst) and !passes.hasSideEffect(inst),
    };
}

/// The bounds-check state of a memory access the bounds passes understand.
/// The pointers alias the instruction and are invalidated by list edits.
pub const MemAccess = struct {
    memory_idx: u32,
    base: ir.VReg,
    bounds_known: *bool,
    checked_end: *u64,
    own_end: u64,

    /// End of the range that the access's bounds check proves when emitted.
    pub fn end(self: MemAccess) u64 {
        return @max(self.checked_end.*, self.own_end);
    }
};

pub fn memAccess(inst: *ir.Inst) ?MemAccess {
    return switch (inst.op) {
        inline .load, .store => |*m| .{
            .memory_idx = m.memory_idx,
            .base = m.base,
            .bounds_known = &m.bounds_known,
            .checked_end = &m.checked_end,
            .own_end = @as(u64, m.offset) + m.size,
        },
        .v128_load_extend => |*m| .{
            .memory_idx = m.memory_idx,
            .base = m.base,
            .bounds_known = &m.bounds_known,
            .checked_end = &m.checked_end,
            .own_end = @as(u64, m.offset) + m.accessSize(),
        },
        else => null,
    };
}

/// Fill `out` with the blocks that every entry to `loop` executes, in order,
/// before the loop can exit, repeat, or do anything observable. A trap raised
/// by an access on this path can be raised in the preheader instead. The last
/// block is only certain to be *reached*, so callers must stop scanning at its
/// first non-transparent instruction.
pub fn loopEntryPath(
    func: *const ir.IrFunction,
    loop: *const analysis.Loop,
    dom: *const analysis.DomTree,
    allocator: std.mem.Allocator,
    out: *std.ArrayList(ir.BlockId),
) !void {
    out.clearRetainingCapacity();

    // Blocks that dominate every latch and every exit run once per entered
    // iteration. They form the dominator-tree chain from the header down to
    // the nearest common dominator of those blocks.
    var last = loop.latches[0];
    for (loop.latches[1..]) |latch| last = commonDominator(dom, last, latch);
    for (loop.blocks) |bid| {
        if (last == loop.header) break;
        if (dom.idom[bid] == null) continue; // unreachable, so never exits
        if (passes.isLoopExitingBlock(func, loop, bid)) last = commonDominator(dom, last, bid);
    }
    while (last != loop.header) : (last = dom.idom[last].?) try out.append(allocator, last);
    try out.append(allocator, loop.header);
    std.mem.reverse(ir.BlockId, out.items);

    for (1..out.items.len) |i| {
        const from = out.items[i - 1];
        if (!blockIsTransparent(func, from) or
            !try pathsAreTransparent(func, loop, from, out.items[i], allocator))
        {
            out.shrinkRetainingCapacity(i);
            return;
        }
    }
}

fn commonDominator(dom: *const analysis.DomTree, a: ir.BlockId, b: ir.BlockId) ir.BlockId {
    var x = a;
    var y = b;
    while (x != y) {
        if (dom.post_num[x].? < dom.post_num[y].?) x = dom.idom[x].? else y = dom.idom[y].?;
    }
    return x;
}

fn blockIsTransparent(func: *const ir.IrFunction, bid: ir.BlockId) bool {
    const insts = func.blocks.items[bid].instructions.items;
    if (insts.len == 0) return false;
    for (insts[0 .. insts.len - 1]) |inst| if (!isTransparent(inst)) return false;
    return true;
}

/// Whether every path from the end of `from` to `to` is transparent and finite.
/// A cycle is rejected because the trap would otherwise pre-empt a loop that
/// might never terminate.
fn pathsAreTransparent(
    func: *const ir.IrFunction,
    loop: *const analysis.Loop,
    from: ir.BlockId,
    to: ir.BlockId,
    allocator: std.mem.Allocator,
) !bool {
    const State = enum { open, done };
    var state = std.AutoHashMap(ir.BlockId, State).init(allocator);
    defer state.deinit();
    var stack: std.ArrayList(struct { bid: ir.BlockId, next: usize }) = .empty;
    defer stack.deinit(allocator);

    try state.put(from, .open);
    try stack.append(allocator, .{ .bid = from, .next = 0 });
    while (stack.items.len > 0) {
        const top = &stack.items[stack.items.len - 1];
        const succ = successorAt(func, top.bid, top.next) orelse {
            try state.put(top.bid, .done);
            _ = stack.pop();
            continue;
        };
        top.next += 1;
        if (succ == to) continue;
        if (state.get(succ)) |seen| {
            if (seen == .open) return false;
            continue;
        }
        if (!loop.containsBlock(succ) or !blockIsTransparent(func, succ)) return false;
        try state.put(succ, .open);
        try stack.append(allocator, .{ .bid = succ, .next = 0 });
    }
    return true;
}

fn successorAt(func: *const ir.IrFunction, bid: ir.BlockId, n: usize) ?ir.BlockId {
    const insts = func.blocks.items[bid].instructions.items;
    return switch (insts[insts.len - 1].op) {
        .br => |target| if (n == 0) target else null,
        .br_if => |bi| switch (n) {
            0 => bi.then_block,
            1 => bi.else_block,
            else => null,
        },
        .br_table => |bt| if (n < bt.targets.len) bt.targets[n] else if (n == bt.targets.len) bt.default else null,
        else => null,
    };
}
