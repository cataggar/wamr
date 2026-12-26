//! Alias-class keys for value-tracking IR passes.
//!
//! Centralised here so single-block (`forward_redundant_loads.zig`) and
//! dominator-aware (`forward_redundant_loads_dominator.zig`) load forwarders
//! share one definition. `LoadKey` is a tagged union covering both
//! wasm-memory loads (`.mem`) and wasm-local slots (`.local`, #467).

const ir = @import("ir.zig");

/// Identifies a linear-memory load location for redundant-load tracking.
/// Two loads with equal `MemKey`s and no intervening aliasing store, call,
/// or barrier yield the same value.
pub const MemKey = struct {
    base: ir.VReg,
    offset: u32,
    size: u8,
    sign_extend: bool,
    /// A sign-extending load fills 32 or 64 bits depending on its type.
    type: ir.IrType,
    memory_idx: u32 = 0,
};

/// Build a `MemKey` from an `Op.load` payload and its result type.
pub fn memKeyFromLoad(ld: anytype, ty: ir.IrType) MemKey {
    return .{
        .base = ld.base,
        .offset = ld.offset,
        .size = ld.size,
        .sign_extend = ld.sign_extend,
        .type = ty,
        .memory_idx = ld.memory_idx,
    };
}

/// Identifies the byte range written by a linear-memory store.
pub const StoreRange = struct {
    base: ir.VReg,
    offset: u32,
    size: u8,
    memory_idx: u32 = 0,
};

/// Build a store range for a full 128-bit SIMD store.
pub fn storeRangeFromV128Store(st: anytype) StoreRange {
    return .{
        .base = st.base,
        .offset = st.offset,
        .size = 16,
        .memory_idx = st.memory_idx,
    };
}

/// Build a store range for a SIMD lane store.
pub fn storeRangeFromV128StoreLane(st: anytype) StoreRange {
    return .{
        .base = st.base,
        .offset = st.offset,
        .size = st.accessSize(),
        .memory_idx = st.memory_idx,
    };
}

/// True iff a store at `(st.base, st.offset, st.size)` may overlap a load
/// keyed at `key`. Precise helper for same base registers and byte ranges.
pub fn storeAliases(key: MemKey, st: anytype) bool {
    if (key.base != st.base) return false;
    const key_end: u64 = @as(u64, key.offset) + @as(u64, key.size);
    const st_end: u64 = @as(u64, st.offset) + @as(u64, st.size);
    return !(key_end <= st.offset or st_end <= key.offset);
}

/// Tagged alias-class key for value-tracking passes that handle both
/// wasm linear-memory loads and wasm-local-slot reads in one table.
///
/// `mem` and `local` are disjoint alias classes:
///   * A linear-memory `store` never invalidates `.local`.
///   * For `.mem`, stores with the same base VReg and memory use precise
///     byte-range overlap; other stores invalidate conservatively because
///     distinct guest-address VRegs can still evaluate to the same address
///     and two memory indices can import the same memory.
///   * A `local_set i, v` invalidates only `.local = i` — never `.mem`,
///     and never `.local = j` for `j != i` (wasm locals are not aliased
///     across distinct indices).
///   * Calls and other coarse barriers clear the entire table at the
///     pass level (conservative; wasm semantics technically allow
///     preserving `.local` across calls since callees cannot mutate
///     the caller's locals, but inter-procedural escape analysis
///     hasn't landed yet — see #467 PR for the trade-off).
pub const LoadKey = union(enum) {
    mem: MemKey,
    local: u32,
};

/// True iff a memory store may invalidate a value held under `key`.
/// `.local` entries are never invalidated by memory stores.
/// `.mem` entries use precise byte-range overlap for the same base VReg and
/// memory, and conservative invalidation otherwise.
pub fn storeAliasesLoad(key: LoadKey, st: anytype) bool {
    return switch (key) {
        .local => false,
        .mem => |m| if (m.base == st.base and m.memory_idx == st.memory_idx) storeAliases(m, st) else true,
    };
}

/// Returns true iff `op` is a coarse barrier that invalidates every tracked
/// load-forwarding value (memory + local).
pub fn opIsLoadBarrier(op: ir.Inst.Op) bool {
    return switch (op) {
        .call,
        .call_indirect,
        .call_ref,
        .atomic_load,
        .atomic_store,
        .atomic_rmw,
        .atomic_cmpxchg,
        .atomic_fence,
        .atomic_notify,
        .atomic_wait,
        .memory_copy,
        .memory_fill,
        .memory_init,
        .memory_grow,
        => true,
        else => false,
    };
}
