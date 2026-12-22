const std = @import("std");
const ir = @import("ir.zig");
const trap_order = @import("trap_order.zig");

test {
    _ = @import("passes_dead_store_elim_test.zig");
}

/// Dead Store Elimination — block-local.
///
/// Removes a store iff a later store within the same basic block writes the
/// same `(base, offset, size)` location and everything in between neither
/// reads linear memory nor is observable (see `trap_order.isTransparent`).
///
/// Loads end the search because, without alias info, any load may read the
/// location. Opaque instructions end it even when they cannot read memory:
///
///   * an instruction that can trap, including a store to another address,
///     would expose the earlier value once the instance outlives the trap;
///   * any other effect would happen before the later store's bounds trap,
///     whereas the removed store would have trapped before it.
///
/// SSA gives free aliasing for stores that share the same base VReg: the
/// VReg holds a single value, so identical `(base, offset, size)` keys
/// always denote the same address.
///
/// The store at the end of a block is preserved, since successor blocks may
/// read it.
pub fn deadStoreElimination(func: *ir.IrFunction, allocator: std.mem.Allocator) !bool {
    _ = allocator;
    var changed = false;

    for (func.blocks.items) |*block| {
        // The store that shadows the current position, if any. A single entry
        // suffices: a store is itself opaque, so it ends the search for others.
        var shadow: ?usize = null;

        var i: usize = block.instructions.items.len;
        while (i > 0) {
            i -= 1;
            const inst = &block.instructions.items[i];
            switch (inst.op) {
                .store => |st| {
                    if (shadow) |later_index| {
                        const later = &block.instructions.items[later_index].op.store;
                        if (later.base == st.base and later.offset == st.offset and later.size == st.size) {
                            // `later` now raises the trap for both stores.
                            later.bounds_known = later.bounds_known and st.bounds_known;
                            later.checked_end = @max(later.checked_end, st.checked_end);
                            _ = block.instructions.orderedRemove(i);
                            shadow = later_index - 1;
                            changed = true;
                            continue;
                        }
                    }
                    shadow = i;
                },
                .load,
                .v128_load,
                .v128_load_splat,
                .v128_load_zero,
                .v128_load_extend,
                .v128_load_lane,
                => shadow = null,
                else => if (!trap_order.isTransparent(inst.*)) {
                    shadow = null;
                },
            }
        }
    }
    return changed;
}
