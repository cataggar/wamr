const std = @import("std");
const ir = @import("ir.zig");
const passes = @import("passes.zig");
const alias_class = @import("alias_class.zig");
const vreg_rewrite = @import("vreg_rewrite.zig");
const LoadCache = @import("load_frames.zig").LoadCache;
const VRegMap = @import("vreg_map.zig").VRegMap;

/// Forward redundant loads within a basic block.
///
/// Two disjoint alias classes are tracked in split caches:
///
///   * `mem` — wasm linear-memory loads keyed by
///     `(base, offset, size, sign_extend, type)`. A redundant load at
///     the same key is rewritten to use the earlier load's dest vreg and
///     deleted. Removal is safe because the prior load already
///     performed (and either succeeded at, or trapped during) the
///     bounds check; if we reach the redundant load at run-time the
///     same access would be in-bounds again. No intervening op
///     modifies linear memory at the stored location, so the value is
///     unchanged.
///
///   * `local` — wasm locals keyed by `local_idx`. A `local_set i, v`
///     caches `local: i → v`; a later `local_get i` is rewritten to
///     use `v` and deleted. A first `local_get i` caches its own dest
///     so subsequent `local_get i`s in the same block coalesce.
///     `local_set j` (j ≠ i) does NOT invalidate `local: i` — wasm
///     locals are not aliased across distinct indices.
///
/// Cross-class invalidation rules:
///   * `store` / SIMD stores bump the memory epoch, making all older `.mem`
///     entries stale in O(1), and never invalidate `.local` entries.
///   * Calls and other barriers (atomic ops, `memory_*` bulk ops)
///     clear both caches. Wasm semantics technically allow
///     preserving `.local` entries across calls (a callee cannot
///     mutate the caller's locals), but we stay conservative here
///     until inter-procedural escape analysis lands. `forwardLocalGet`
///     runs earlier in the pipeline and already handles the call-safe
///     local-forwarding case; this pass picks up local-forwarding
///     opportunities exposed *after* later passes (GVN, LICM, IV
///     simplification, etc.) reshape the IR.
///
/// Single-block scope only — cross-block forwarding is handled by
/// `forward_redundant_loads_dominator.zig` (#391).
pub fn forwardRedundantLoads(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    var mem_cache = LoadCache.init(allocator);
    defer mem_cache.deinit();

    var local_cache = VRegMap(ir.VReg).initHint(allocator, func.local_count);
    defer local_cache.deinit();

    var rewrites = vreg_rewrite.DeferredRewrites.init(func, allocator);
    defer rewrites.deinit();
    var removed: std.ArrayList(vreg_rewrite.InstLoc) = .empty;
    defer removed.deinit(allocator);

    for (func.blocks.items, 0..) |*block, bid| {
        mem_cache.invalidate();
        local_cache.clearRetainingCapacity();

        for (block.instructions.items, 0..) |*inst, i| {
            switch (inst.op) {
                .load => |ld| {
                    var key = alias_class.memKeyFromLoad(ld, inst.type);
                    key.base = rewrites.resolve(key.base);
                    // A widened check also covers later accesses, so keep it.
                    const widened = ld.checked_end > @as(u64, ld.offset) + ld.size;
                    if (!widened) if (mem_cache.get(key)) |held_vreg| {
                        if (inst.dest) |dest| {
                            try rewrites.record(func, dest, held_vreg);
                        }
                        try removed.append(allocator, .{ .bid = @intCast(bid), .index = i });
                        continue;
                    };
                    if (inst.dest) |dest| {
                        try mem_cache.put(key, dest);
                    }
                },
                .store,
                .v128_store,
                .v128_store_lane,
                => mem_cache.invalidate(),
                .local_set => |ls| {
                    // Replace only this exact slot; wasm locals are not
                    // aliased across distinct indices.
                    try local_cache.put(ls.idx, rewrites.resolve(ls.val));
                },
                .local_get => |idx| {
                    if (local_cache.get(idx)) |held_vreg| {
                        if (inst.dest) |dest| {
                            try rewrites.record(func, dest, held_vreg);
                        }
                        try removed.append(allocator, .{ .bid = @intCast(bid), .index = i });
                        continue;
                    }
                    if (inst.dest) |dest| {
                        try local_cache.put(idx, dest);
                    }
                },
                else => {
                    if (passes.opIsLoadBarrier(inst.op)) {
                        mem_cache.invalidate();
                        local_cache.clearRetainingCapacity();
                    }
                },
            }
        }
    }
    rewrites.flush(func);
    vreg_rewrite.removeInstructions(func, removed.items);
    return removed.items.len != 0;
}

// ── Tests ───────────────────────────────────────────────────────────────────

test "forwardRedundantLoads: one address in two memories is two locations" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const b = try func.newBlock();
    const blk = &func.blocks.items[b];

    const base = func.newVReg();
    const first = func.newVReg();
    const second = func.newVReg();
    const sum = func.newVReg();
    try blk.append(.{ .op = .{ .load = .{ .base = base, .offset = 8, .size = 4 } }, .dest = first, .type = .i32 });
    try blk.append(.{ .op = .{ .load = .{ .base = base, .offset = 8, .size = 4, .memory_idx = 1 } }, .dest = second, .type = .i32 });
    try blk.append(.{ .op = .{ .add = .{ .lhs = first, .rhs = second } }, .dest = sum, .type = .i32 });

    try std.testing.expect(!try forwardRedundantLoads(&func, allocator));
    try std.testing.expectEqual(second, blk.instructions.items[2].op.add.rhs);
}

test "forwardRedundantLoads: local_set then local_get rewrites use to set's val" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const b = try func.newBlock();
    const blk = &func.blocks.items[b];

    const v = func.newVReg();
    const g = func.newVReg();
    const r = func.newVReg();

    try blk.append(.{ .op = .{ .local_set = .{ .idx = 7, .val = v } } });
    try blk.append(.{ .op = .{ .local_get = 7 }, .dest = g, .type = .i32 });
    try blk.append(.{ .op = .{ .add = .{ .lhs = g, .rhs = g } }, .dest = r, .type = .i32 });

    const changed = try forwardRedundantLoads(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expectEqual(@as(usize, 2), blk.instructions.items.len);
    try std.testing.expect(blk.instructions.items[0].op == .local_set);
    try std.testing.expect(blk.instructions.items[1].op == .add);
    try std.testing.expectEqual(v, blk.instructions.items[1].op.add.lhs);
    try std.testing.expectEqual(v, blk.instructions.items[1].op.add.rhs);
}

test "forwardRedundantLoads: local_set, unrelated op, local_get still rewrites" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const b = try func.newBlock();
    const blk = &func.blocks.items[b];

    const v = func.newVReg();
    const tmp = func.newVReg();
    const g = func.newVReg();
    const r = func.newVReg();

    try blk.append(.{ .op = .{ .local_set = .{ .idx = 3, .val = v } } });
    try blk.append(.{ .op = .{ .add = .{ .lhs = v, .rhs = v } }, .dest = tmp, .type = .i32 });
    try blk.append(.{ .op = .{ .local_get = 3 }, .dest = g, .type = .i32 });
    try blk.append(.{ .op = .{ .add = .{ .lhs = g, .rhs = tmp } }, .dest = r, .type = .i32 });

    const changed = try forwardRedundantLoads(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expectEqual(@as(usize, 3), blk.instructions.items.len);
    try std.testing.expectEqual(v, blk.instructions.items[2].op.add.lhs);
}

test "forwardRedundantLoads: local_set j (j != i) does not invalidate local i" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const b = try func.newBlock();
    const blk = &func.blocks.items[b];

    const v = func.newVReg();
    const w = func.newVReg();
    const g = func.newVReg();
    const r = func.newVReg();

    try blk.append(.{ .op = .{ .local_set = .{ .idx = 1, .val = v } } });
    try blk.append(.{ .op = .{ .local_set = .{ .idx = 2, .val = w } } });
    try blk.append(.{ .op = .{ .local_get = 1 }, .dest = g, .type = .i32 });
    try blk.append(.{ .op = .{ .add = .{ .lhs = g, .rhs = w } }, .dest = r, .type = .i32 });

    const changed = try forwardRedundantLoads(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expectEqual(@as(usize, 3), blk.instructions.items.len);
    try std.testing.expectEqual(v, blk.instructions.items[2].op.add.lhs);
}

test "forwardRedundantLoads: call invalidates local table" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const b = try func.newBlock();
    const blk = &func.blocks.items[b];

    const v = func.newVReg();
    const g = func.newVReg();
    const r = func.newVReg();

    try blk.append(.{ .op = .{ .local_set = .{ .idx = 4, .val = v } } });
    try blk.append(.{ .op = .{ .call = .{ .func_idx = 0 } } });
    try blk.append(.{ .op = .{ .local_get = 4 }, .dest = g, .type = .i32 });
    try blk.append(.{ .op = .{ .add = .{ .lhs = g, .rhs = g } }, .dest = r, .type = .i32 });

    const before_len = blk.instructions.items.len;
    const changed = try forwardRedundantLoads(&func, allocator);
    try std.testing.expect(!changed);
    try std.testing.expectEqual(before_len, blk.instructions.items.len);
    try std.testing.expectEqual(g, blk.instructions.items[3].op.add.lhs);
}

test "forwardRedundantLoads: memory store does not invalidate local entries" {
    const allocator = std.testing.allocator;
    var func = ir.IrFunction.init(allocator, 0, 0, 0);
    defer func.deinit();
    const b = try func.newBlock();
    const blk = &func.blocks.items[b];

    const v = func.newVReg();
    const base = func.newVReg();
    const sv = func.newVReg();
    const g = func.newVReg();
    const r = func.newVReg();

    try blk.append(.{ .op = .{ .local_set = .{ .idx = 5, .val = v } } });
    try blk.append(.{ .op = .{ .store = .{ .base = base, .offset = 0, .size = 4, .val = sv } }, .type = .i32 });
    try blk.append(.{ .op = .{ .local_get = 5 }, .dest = g, .type = .i32 });
    try blk.append(.{ .op = .{ .add = .{ .lhs = g, .rhs = g } }, .dest = r, .type = .i32 });

    const changed = try forwardRedundantLoads(&func, allocator);
    try std.testing.expect(changed);
    try std.testing.expectEqual(v, blk.instructions.items[2].op.add.lhs);
}
