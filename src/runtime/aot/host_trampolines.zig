//! AOT host-import trampoline pool.
//!
//! Each slot contains a tiny arch-specific shim that bakes in the slot index
//! and forwards the flat core ABI arguments to `genericDispatcher`.

const std = @import("std");
const builtin = @import("builtin");
const platform = @import("../../platform/platform.zig");
const core_types = @import("../common/types.zig");

const is_windows = builtin.os.tag == .windows;
const page_size = std.heap.page_size_min;
// Regular stubs forward up to 10 lowered C-ABI args (a0..a9) into
// `genericDispatcher`, so normal dispatcher kinds carry up to 9 wasm-level
// params after dropping the importer's vmctx. `cross_instance_wide` uses a
// dedicated 16-arg relay for real sibling exports such as socket bind, whose
// lowered record parameters exceed that regular envelope.
const x86_64_stub_bytes: usize = 63;
const x86_64_wide_stub_bytes: usize = 99;
const aarch64_stub_bytes: usize = 88;
const aarch64_wide_stub_bytes: usize = 144;
// Windows x86-64 uses the Win64 ABI (rcx, rdx, r8, r9 + stack with a 32-byte
// shadow space), which needs a different — and larger — arg-shifting shim
// than the SysV encoder. See `encodeWin64Stub`.
const windows_x86_64_stub_bytes: usize = 118;
const windows_x86_64_wide_stub_bytes: usize = 205;

pub const STUB_BYTES: usize = switch (builtin.cpu.arch) {
    .x86_64 => if (builtin.os.tag == .windows) windows_x86_64_wide_stub_bytes else x86_64_wide_stub_bytes,
    .aarch64 => aarch64_wide_stub_bytes,
    else => 1,
};
/// Default per-`TrampolinePool` slot count. The pool memory cost is
/// `cap * (@sizeOf(Slot) + STUB_BYTES) + (MAX_SLOTS_HARD / 8)` for
/// the warn-once bit set — at the default `@sizeOf(Slot) = 64` and
/// `STUB_BYTES = 99` (x86_64) / `140` (aarch64):
///
///   | cap   | x86_64 (~163 B/slot) | aarch64 (~204 B/slot) |
///   |------:|----------------------:|-----------------------:|
///   |  256  |                ~41 KB |                 ~51 KB |
///   | 2048  |               ~326 KB |                ~408 KB |
///   | 4096  |               ~652 KB |                ~816 KB |
///   | 8192  |              ~1304 KB |               ~1632 KB |
///
/// Real-world measurements (instrumented `pool.next_slot` at the end
/// of `instantiateWithOptions`):
///
///   * Standalone `componentize-js` (the #754 minimal repro,
///     `tests/regressions/754-slice/`):              432 slots
///   * Composed codegen-cli + TCGC (#752 motivating
///     workload, per-instance):                    130 + 168 slots
///
/// `4096` gives ~9× headroom over the observed worst case at a
/// resident cost of <600 KB on either arch. Override at runtime
/// via `WAMR_MAX_TRAMPOLINE_SLOTS=<N>` or `wamr run
/// --max-trampoline-slots <N>` — `MAX_SLOTS_HARD` is the comptime
/// ceiling that prevents accidental DoS via huge tuning values.
///
/// History:
///   * Pre-PR #755: `256` — exhausted by any standalone
///     componentize-js wasm; surfaced as `OutOfTrampolineSlots`
///     warnings buried among `SignatureTooWide` rejects, then a
///     segfault. The #754 bisection's first hard prerequisite.
///   * PR #755 (interim): `2048` — unblocked #754 but had only
///     ~5× headroom over the measured worst case.
///   * This commit (#756): `4096` runtime-tunable.
pub const DEFAULT_MAX_SLOTS: u32 = 4096;

/// Comptime hard ceiling on per-pool slot count. Used to size the
/// `g_dispatch_warn_once` fixed-bit-set (whose width must be
/// comptime-known) and to guard against `--max-trampoline-slots
/// 4000000000` accidents. Increase only when a real workload needs
/// more than 64 K imports per component instance. The bit set
/// itself is 8 KB at this size.
pub const MAX_SLOTS_HARD: u32 = 65536;

/// Process-wide runtime cap, mutable so embedders / `wamr run`'s
/// `WAMR_MAX_TRAMPOLINE_SLOTS` knob can adjust it before any
/// `TrampolinePool.init()` runs. New pools created after the change
/// pick up the new cap; existing pools keep their original size.
/// Clamped to `MAX_SLOTS_HARD` by `TrampolinePool.init`.
pub var current_max_slots: u32 = DEFAULT_MAX_SLOTS;

/// Legacy alias. New code should use `MAX_SLOTS_HARD` (the
/// comptime ceiling) for fixed-bit-set sizing and
/// `TrampolinePool.cap` for per-pool bounds. Existing call sites
/// that bounds-check against `MAX_SLOTS` keep working — they're
/// now checking against the wider ceiling, with the tighter
/// per-pool check happening in `allocSlot*`.
pub const MAX_SLOTS: u32 = MAX_SLOTS_HARD;

const StubFn = *const fn () callconv(.c) void;

pub const LoweredSig = struct {
    param_types: []const core_types.ValType,
    result_types: []const core_types.ValType,
    has_retptr: bool = false,
    slot: u32 = 0,
};

pub const DispatchResult = extern struct {
    status: u32,
    value: u64,
    /// On `status != 0`, optional pointer to a `@errorName()` C string set
    /// by the wrapper before returning. `genericDispatcher` surfaces it in
    /// the one-shot per-slot warning so the underlying lift/lower failure
    /// is visible in release builds without needing `WAMR_AOT_DEBUG=1`.
    /// Issue #707.
    err_name: ?[*:0]const u8 = null,
};

/// Sentinel u64 returned to the guest by `genericDispatcher` when a
/// dispatcher arm reports `status != 0` (or when the slot-lookup
/// state machine has hit an invariant violation). Chosen to be
/// non-zero, non-aligned, and outside every plausible canon-ABI
/// "small integer" range (handles, lengths, discriminants) so that
/// the *first* downstream use in guest code trips a wit-bindgen
/// `unreachable`, producing a stack trace pointing at the failing
/// import. Returning `0` instead — which we did until #708 — looks
/// like a legitimate empty handle / zero-length buffer / first
/// discriminant arm, so the guest happily threads the failure
/// through several more operations before crashing somewhere
/// unrelated. Pair-with the per-slot warn-once line emitted by
/// `genericDispatcher` for the operator-side context.
pub const DISPATCH_FAILURE_SENTINEL: u64 = 0xDEAD_DEAD_DEAD_DEAD;

extern fn wamrAotDispatchComponentTrampoline(
    ctx_opaque: *anyopaque,
    lowered_sig: *const LoweredSig,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    a8: u64,
    a9: u64,
) callconv(.c) DispatchResult;

/// AOT-codegen-flavoured wrapper around `wamrAotDispatchComponentTrampoline`
/// for canon.lower imports of an AOT core module. AOT-emitted host-import
/// call sites pass the importer's vmctx as the first arg, so `a0` here is
/// vmctx (which the host trampoline ignores) and `a1..a8` are the lowered
/// wasm args. (#687, widened in #689.)
extern fn wamrAotDispatchComponentTrampolineAot(
    ctx_opaque: *anyopaque,
    lowered_sig: *const LoweredSig,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    a8: u64,
    a9: u64,
) callconv(.c) DispatchResult;

/// Wide AOT canon-lower dispatcher for lowered record/variant signatures
/// whose explicit params plus retptr exceed the normal nine-slot relay.
extern fn wamrAotDispatchComponentTrampolineAotWide(
    ctx_opaque: *anyopaque,
    lowered_sig: *const LoweredSig,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    a8: u64,
    a9: u64,
    a10: u64,
    a11: u64,
    a12: u64,
    a13: u64,
    a14: u64,
    a15: u64,
) callconv(.c) DispatchResult;

/// Cross-instance core-to-core fn-import dispatcher (#662). Implemented in
/// `src/component/executor.zig`. The first slot (`a0`) is the importer's
/// vmctx, which the dispatcher ignores; `a1..a9` are the lowered wasm args
/// per the AOT codegen calling convention.
extern fn wamrAotDispatchCrossInstance(
    ctx_opaque: *anyopaque,
    lowered_sig: *const LoweredSig,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    a8: u64,
    a9: u64,
) callconv(.c) DispatchResult;

/// Wide sibling-core dispatcher for scalar imports with 10–15 wasm params.
/// This has its own native relay because the regular dispatcher only carries
/// nine wasm args after the importer's vmctx.
extern fn wamrAotDispatchCrossInstanceWide(
    ctx_opaque: *anyopaque,
    lowered_sig: *const LoweredSig,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    a8: u64,
    a9: u64,
    a10: u64,
    a11: u64,
    a12: u64,
    a13: u64,
    a14: u64,
    a15: u64,
) callconv(.c) DispatchResult;

/// Canon-builtin dispatcher for AOT-compiled core modules whose imports
/// resolve through a sibling inline-export to a `canon.resource.{drop,new,rep}`
/// (or other canon-builtin) contributor. Same vmctx-as-first-arg convention
/// as the other `*Aot` dispatchers — `a0` is the importer's vmctx (ignored),
/// `a1` is the wasm-level handle / rep. Implemented in
/// `src/component/executor.zig`. (#701, follow-up to #687.)
extern fn wamrAotDispatchCanonBuiltin(
    ctx_opaque: *anyopaque,
    lowered_sig: *const LoweredSig,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    a8: u64,
    a9: u64,
) callconv(.c) DispatchResult;

/// Lazy local-function dispatcher for plain `AotInstance`s (#888). Like the
/// other AOT-flavoured dispatchers, `a0` is the caller's vmctx and `a1..a9`
/// are the lowered wasm args; `local_func_idx` names the deferred LOCAL
/// function whose stable trampoline slot this stub belongs to.
extern fn wamrAotDispatchLazyLocalAot(
    ctx_opaque: *anyopaque,
    lowered_sig: *const LoweredSig,
    local_func_idx: u32,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    a8: u64,
    a9: u64,
) callconv(.c) DispatchResult;

/// Trap-on-call stub for non-WASI function imports that have no AOT-side
/// wiring yet (e.g. adapter-core canon.lower imports left over after #662
/// Phase C). Returns a failing `DispatchResult` so the caller traps with
/// a clean status rather than jumping through a null host slot.
extern fn wamrAotDispatchTrapStub(
    ctx_opaque: *anyopaque,
    lowered_sig: *const LoweredSig,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    a8: u64,
    a9: u64,
) callconv(.c) DispatchResult;

/// Direct callback invoked by `.direct_callback` slots (no extern symbol
/// coupling; used by the standard `wasm-c-api` layer to bridge AOT/JIT
/// imports to dynamic C host callbacks).
pub const DirectCallback = *const fn (
    ctx_opaque: *anyopaque,
    lowered_sig: *const LoweredSig,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    a8: u64,
    a9: u64,
) callconv(.c) DispatchResult;

/// Wide direct callback carrying 10–15 wasm arguments after vmctx (`a0`).
pub const DirectCallbackWide = *const fn (
    ctx_opaque: *anyopaque,
    lowered_sig: *const LoweredSig,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    a8: u64,
    a9: u64,
    a10: u64,
    a11: u64,
    a12: u64,
    a13: u64,
    a14: u64,
    a15: u64,
) callconv(.c) DispatchResult;

pub const DispatchKind = enum(u8) {
    canon_lower,
    canon_lower_aot,
    canon_lower_aot_wide,
    cross_instance,
    cross_instance_wide,
    canon_builtin_aot,
    lazy_local_aot,
    trap_stub,
    direct_callback,
    direct_callback_wide,
};

pub const Slot = struct {
    component_inst: *anyopaque,
    canon_lower_idx: u32,
    local_func_idx: u32 = 0,
    ctx: ?*anyopaque = null,
    lowered_sig: LoweredSig = .{
        .param_types = &.{},
        .result_types = &.{},
        .has_retptr = false,
    },
    dispatch_kind: DispatchKind = .canon_lower,
    direct_fn: ?DirectCallback = null,
    direct_wide_fn: ?DirectCallbackWide = null,
};

threadlocal var g_active_pool: ?*TrampolinePool = null;

pub fn setActivePool(pool: ?*TrampolinePool) void {
    g_active_pool = pool;
}

pub fn getActivePool() ?*TrampolinePool {
    return g_active_pool;
}

// One-shot per-slot "silent zero" warning. The trampoline pool collapses
// any non-zero dispatcher status into `return 0` to the guest so we don't
// corrupt the caller's wasm return-slot stack (we have no way to raise a
// trap from this calling convention). That mask is what historically hid
// every `UnsupportedSignature` regression — see issues #687, #689, #691,
// #707 — because the guest sees the dispatch as a successful zero-return
// rather than a trap. To surface the failure without spamming stderr on
// hot paths, warn at most once per `(slot)` site via a 256-bit set
// (one bit per `MAX_SLOTS` entry). Released-build visible.
// `ArrayBitSet` (not `IntegerBitSet`) because `MAX_SLOTS_HARD` is
// 65536 bits = 8 KB — too wide for the single-integer backing
// `IntegerBitSet` uses. The bit set is reset only at process start,
// so the 8 KB resident cost is negligible.
var g_dispatch_warn_once: std.bit_set.ArrayBitSet(usize, MAX_SLOTS) = .empty;

pub fn genericDispatcher(slot: u32, a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64, a7: u64, a8: u64, a9: u64) callconv(.c) u64 {
    const pool = g_active_pool orelse {
        std.log.warn(
            "[aot dispatch] called with no active TrampolinePool (slot={d}); returning sentinel 0x{x:0>16}",
            .{ slot, DISPATCH_FAILURE_SENTINEL },
        );
        return DISPATCH_FAILURE_SENTINEL;
    };
    if (slot >= pool.next_slot) {
        std.log.warn(
            "[aot dispatch] slot={d} out of range (next_slot={d}); returning sentinel 0x{x:0>16}",
            .{ slot, pool.next_slot, DISPATCH_FAILURE_SENTINEL },
        );
        return DISPATCH_FAILURE_SENTINEL;
    }

    const entry = pool.slots[slot];
    const ctx = entry.ctx orelse {
        std.log.warn(
            "[aot dispatch] slot={d} has null ctx (kind={s}); returning sentinel 0x{x:0>16}",
            .{ slot, @tagName(entry.dispatch_kind), DISPATCH_FAILURE_SENTINEL },
        );
        return DISPATCH_FAILURE_SENTINEL;
    };
    const dispatched = switch (entry.dispatch_kind) {
        .canon_lower => wamrAotDispatchComponentTrampoline(ctx, &entry.lowered_sig, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9),
        .canon_lower_aot => wamrAotDispatchComponentTrampolineAot(ctx, &entry.lowered_sig, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9),
        .canon_lower_aot_wide => DispatchResult{ .status = 1, .value = 0, .err_name = "wide dispatcher routed through regular stub".ptr },
        .cross_instance => wamrAotDispatchCrossInstance(ctx, &entry.lowered_sig, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9),
        .cross_instance_wide => DispatchResult{ .status = 1, .value = 0, .err_name = "wide dispatcher routed through regular stub".ptr },
        .canon_builtin_aot => wamrAotDispatchCanonBuiltin(ctx, &entry.lowered_sig, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9),
        .lazy_local_aot => wamrAotDispatchLazyLocalAot(ctx, &entry.lowered_sig, entry.local_func_idx, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9),
        .trap_stub => wamrAotDispatchTrapStub(ctx, &entry.lowered_sig, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9),
        .direct_callback => if (entry.direct_fn) |cb|
            cb(ctx, &entry.lowered_sig, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9)
        else
            DispatchResult{ .status = 1, .value = 0, .err_name = "null direct_callback".ptr },
        .direct_callback_wide => DispatchResult{ .status = 1, .value = 0, .err_name = "wide dispatcher routed through regular stub".ptr },
    };
    if (dispatched.status != 0) {
        // Surface the failure once per slot. The `trap_stub` kind is an
        // explicit, expected trap path — it has already printed its own
        // diagnostic and the slot pre-emptively means "this import is
        // known-unbound", so no extra warning helps.
        if (entry.dispatch_kind != .trap_stub and slot < MAX_SLOTS and !g_dispatch_warn_once.isSet(slot)) {
            g_dispatch_warn_once.set(slot);
            const err_str: []const u8 = if (dispatched.err_name) |p|
                std.mem.span(p)
            else
                "(unknown — wrapper did not populate err_name)";
            std.log.warn(
                "[aot dispatch] slot={d} kind={s} status={d} err={s}: returning sentinel 0x{x:0>16} to guest (likely UnsupportedSignature in canon-lower/aot lift/lower path); set WAMR_AOT_DEBUG=1 for the underlying error.",
                .{ slot, @tagName(entry.dispatch_kind), dispatched.status, err_str, DISPATCH_FAILURE_SENTINEL },
            );
        }
        return DISPATCH_FAILURE_SENTINEL;
    }
    return dispatched.value;
}

/// Wide relay used only for cross-instance scalar calls that exceed the
/// regular nine-wasm-argument trampoline envelope. Keeping it separate
/// avoids changing the ABI or code size of ordinary canon / lazy slots.
pub fn genericDispatcherWide(
    slot: u32,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    a8: u64,
    a9: u64,
    a10: u64,
    a11: u64,
    a12: u64,
    a13: u64,
    a14: u64,
    a15: u64,
) callconv(.c) u64 {
    const pool = g_active_pool orelse {
        std.log.warn(
            "[aot dispatch] wide call with no active TrampolinePool (slot={d}); returning sentinel 0x{x:0>16}",
            .{ slot, DISPATCH_FAILURE_SENTINEL },
        );
        return DISPATCH_FAILURE_SENTINEL;
    };
    if (slot >= pool.next_slot) {
        std.log.warn(
            "[aot dispatch] wide slot={d} out of range (next_slot={d}); returning sentinel 0x{x:0>16}",
            .{ slot, pool.next_slot, DISPATCH_FAILURE_SENTINEL },
        );
        return DISPATCH_FAILURE_SENTINEL;
    }

    const entry = pool.slots[slot];
    const ctx = entry.ctx orelse {
        std.log.warn(
            "[aot dispatch] wide slot={d} has null ctx (kind={s}); returning sentinel 0x{x:0>16}",
            .{ slot, @tagName(entry.dispatch_kind), DISPATCH_FAILURE_SENTINEL },
        );
        return DISPATCH_FAILURE_SENTINEL;
    };
    if (entry.dispatch_kind != .cross_instance_wide and
        entry.dispatch_kind != .canon_lower_aot_wide and
        entry.dispatch_kind != .direct_callback_wide)
    {
        std.log.warn(
            "[aot dispatch] wide slot={d} has non-wide kind={s}; returning sentinel 0x{x:0>16}",
            .{ slot, @tagName(entry.dispatch_kind), DISPATCH_FAILURE_SENTINEL },
        );
        return DISPATCH_FAILURE_SENTINEL;
    }

    const dispatched = switch (entry.dispatch_kind) {
        .cross_instance_wide => wamrAotDispatchCrossInstanceWide(
            ctx,
            &entry.lowered_sig,
            a0,
            a1,
            a2,
            a3,
            a4,
            a5,
            a6,
            a7,
            a8,
            a9,
            a10,
            a11,
            a12,
            a13,
            a14,
            a15,
        ),
        .canon_lower_aot_wide => wamrAotDispatchComponentTrampolineAotWide(
            ctx,
            &entry.lowered_sig,
            a0,
            a1,
            a2,
            a3,
            a4,
            a5,
            a6,
            a7,
            a8,
            a9,
            a10,
            a11,
            a12,
            a13,
            a14,
            a15,
        ),
        .direct_callback_wide => if (entry.direct_wide_fn) |cb|
            cb(
                ctx,
                &entry.lowered_sig,
                a0,
                a1,
                a2,
                a3,
                a4,
                a5,
                a6,
                a7,
                a8,
                a9,
                a10,
                a11,
                a12,
                a13,
                a14,
                a15,
            )
        else
            DispatchResult{ .status = 1, .value = 0, .err_name = "null direct_callback_wide".ptr },
        else => unreachable,
    };
    if (dispatched.status != 0) {
        if (slot < MAX_SLOTS and !g_dispatch_warn_once.isSet(slot)) {
            g_dispatch_warn_once.set(slot);
            const err_str: []const u8 = if (dispatched.err_name) |p|
                std.mem.span(p)
            else
                "(unknown — wrapper did not populate err_name)";
            std.log.warn(
                "[aot dispatch] wide slot={d} status={d} err={s}: returning sentinel 0x{x:0>16}",
                .{ slot, dispatched.status, err_str, DISPATCH_FAILURE_SENTINEL },
            );
        }
        return DISPATCH_FAILURE_SENTINEL;
    }
    return dispatched.value;
}

/// Lock-free pool lookup table for `.direct_callback` / `.direct_callback_wide`
/// stubs. Each direct stub encodes `(pool_id << 16) | slot_idx` in its 32-bit
/// immediate so dispatch never depends on `g_active_pool` (safe across nested
/// stores and concurrent OS threads).
const MAX_DIRECT_POOLS: usize = 4096;
var g_direct_pools: [MAX_DIRECT_POOLS]std.atomic.Value(?*TrampolinePool) =
    @splat(std.atomic.Value(?*TrampolinePool).init(null));
var g_direct_pools_mutex: platform.Mutex = .init;

pub const DirectSlot = struct {
    stub: StubFn,
    slot: u32,
};

/// Standalone dispatcher for `.direct_callback` slots. Deliberately avoids
/// referencing component-model `extern fn wamrAotDispatch*` symbols and never
/// reads `g_active_pool`.
pub fn directDispatcher(
    packed_id: u32,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    a8: u64,
    a9: u64,
) callconv(.c) u64 {
    const pool_id: usize = packed_id >> 16;
    const slot: u32 = packed_id & 0xFFFF;
    if (pool_id == 0 or pool_id > MAX_DIRECT_POOLS) return DISPATCH_FAILURE_SENTINEL;
    const pool = g_direct_pools[pool_id - 1].load(.acquire) orelse return DISPATCH_FAILURE_SENTINEL;
    if (slot >= pool.cap) return DISPATCH_FAILURE_SENTINEL;
    const entry = pool.slots[slot];
    const ctx = entry.ctx orelse return DISPATCH_FAILURE_SENTINEL;
    const cb = entry.direct_fn orelse return DISPATCH_FAILURE_SENTINEL;
    const dispatched = cb(ctx, &entry.lowered_sig, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9);
    if (dispatched.status != 0) return DISPATCH_FAILURE_SENTINEL;
    return dispatched.value;
}

/// Wide counterpart of `directDispatcher` for 10–15 wasm arguments.
pub fn directDispatcherWide(
    packed_id: u32,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    a8: u64,
    a9: u64,
    a10: u64,
    a11: u64,
    a12: u64,
    a13: u64,
    a14: u64,
    a15: u64,
) callconv(.c) u64 {
    const pool_id: usize = packed_id >> 16;
    const slot: u32 = packed_id & 0xFFFF;
    if (pool_id == 0 or pool_id > MAX_DIRECT_POOLS) return DISPATCH_FAILURE_SENTINEL;
    const pool = g_direct_pools[pool_id - 1].load(.acquire) orelse return DISPATCH_FAILURE_SENTINEL;
    if (slot >= pool.cap) return DISPATCH_FAILURE_SENTINEL;
    const entry = pool.slots[slot];
    const ctx = entry.ctx orelse return DISPATCH_FAILURE_SENTINEL;
    const cb = entry.direct_wide_fn orelse return DISPATCH_FAILURE_SENTINEL;
    const dispatched = cb(
        ctx,
        &entry.lowered_sig,
        a0,
        a1,
        a2,
        a3,
        a4,
        a5,
        a6,
        a7,
        a8,
        a9,
        a10,
        a11,
        a12,
        a13,
        a14,
        a15,
    );
    if (dispatched.status != 0) return DISPATCH_FAILURE_SENTINEL;
    return dispatched.value;
}

pub const TrampolinePool = struct {
    memory: []align(page_size) u8,
    slots: []Slot,
    /// Per-pool slot cap. Snapshot of `current_max_slots` at `init`
    /// time, clamped to `MAX_SLOTS_HARD`. Used by `allocSlot*`
    /// instead of the legacy comptime `MAX_SLOTS` so embedders can
    /// tune via `WAMR_MAX_TRAMPOLINE_SLOTS` without rebuilding.
    cap: u32,
    next_slot: u32 = 0,
    /// Set once the pool first refuses an allocation. Suppresses
    /// duplicate `OutOfTrampolineSlots` log spam (the failure mode
    /// pre-#756 was 30+ identical warnings followed by a
    /// segfault) and signals to `populate*Imports` that
    /// instantiation should fail cleanly rather than installing
    /// trap stubs that themselves OOM the pool.
    exhausted: bool = false,
    /// Last import name refused after exhaustion. Borrowed from the
    /// caller; assumed to outlive the pool. Used by the structured
    /// error log so the user knows which import tripped the cap.
    last_refused_module: []const u8 = "",
    last_refused_field: []const u8 = "",
    /// Set by `setNextImportContext` before each `allocSlot*` call
    /// so the exhaustion error can name the import that caused it.
    /// `""` means "unknown" (test fixtures, hand-rolled callers).
    next_import_module: []const u8 = "",
    next_import_field: []const u8 = "",
    /// 1-based index in `g_direct_pools` (0 until first direct callback slot).
    direct_pool_id: u16 = 0,
    /// Serializes direct-callback slot allocation on this pool.
    direct_mutex: platform.Mutex = .init,

    // Whether RWX trampoline pages are supported on the build target.
    // Gated at comptime so the `std.posix.mmap` call below is not analysed
    // on Windows / unsupported arches — that previously forced an explicit
    // `linkLibC` on every binary reachable from `TrampolinePool.init`
    // (broke `wamr.exe` Windows build under #662 Phase C, where the lazy
    // pool ctor became reachable from the CLI).
    //
    // macOS aarch64 (Apple Silicon) IS supported: it forbids a plain RWX
    // `mmap`, but the region can be mapped `MAP_JIT` and written under
    // per-thread `pthread_jit_write_protect_np` toggling (see
    // `platform.jitWriteProtect`). Required so cross-instance / canon-lower
    // thunks resolve on Apple Silicon instead of trap-stubbing and then
    // segfaulting (the wasi:http component path).
    //
    // Windows x86-64 IS supported (#831 follow-up): `std.posix.mmap` is
    // POSIX-only, so the pool routes its RWX page allocation through the
    // platform layer's NT-API `platform.mmap` (PAGE_EXECUTE_READWRITE)
    // instead — see `initWithCap`. The stub uses the Win64 ABI encoder
    // (`encodeWin64Stub`). aarch64-windows is not wired yet.
    const supports_pool: bool = blk: {
        if (builtin.os.tag == .windows) break :blk builtin.cpu.arch == .x86_64;
        if (builtin.cpu.arch != .x86_64 and builtin.cpu.arch != .aarch64) break :blk false;
        break :blk true;
    };

    pub fn init(allocator: std.mem.Allocator) !TrampolinePool {
        return initWithCap(allocator, current_max_slots);
    }

    /// Explicit-cap variant for callers that want to override the
    /// process-wide `current_max_slots` (tests, embedders sizing for
    /// known workloads). `cap` is clamped to `[1, MAX_SLOTS_HARD]`.
    pub fn initWithCap(allocator: std.mem.Allocator, cap_req: u32) !TrampolinePool {
        if (comptime !supports_pool) return error.UnsupportedPlatform;

        const cap: u32 = @min(@max(cap_req, 1), MAX_SLOTS_HARD);
        const slots = try allocator.alloc(Slot, cap);
        errdefer allocator.free(slots);

        const map_len = std.mem.alignForward(usize, @as(usize, cap) * STUB_BYTES, page_size);
        const memory: []align(page_size) u8 = if (comptime is_windows) win: {
            // Windows: `std.posix.mmap` is POSIX-only (and pulls in libc),
            // so allocate the RWX region through the platform layer's
            // NT-API mapping, which commits PAGE_EXECUTE_READWRITE pages.
            const ptr = platform.mmap(
                null,
                map_len,
                .{ .read = true, .write = true, .exec = true },
                .{},
            ) orelse return error.OutOfMemory;
            // NtAllocateVirtualMemory hands back page-aligned memory.
            break :win @as([*]align(page_size) u8, @alignCast(ptr))[0..map_len];
        } else posix: {
            // macOS aarch64 needs MAP_JIT; the field only exists on darwin so
            // build the flags via a comptime branch to stay portable.
            const map_flags: std.posix.MAP = if (comptime platform.macos_jit)
                .{ .TYPE = .PRIVATE, .ANONYMOUS = true, .JIT = true }
            else
                .{ .TYPE = .PRIVATE, .ANONYMOUS = true };
            break :posix try std.posix.mmap(
                null,
                map_len,
                .{ .READ = true, .WRITE = true, .EXEC = true },
                map_flags,
                -1,
                0,
            );
        };
        // Under MAP_JIT the region starts execute-protected for this
        // thread; flip it writable to zero-fill, then back to executable.
        platform.jitWriteProtect(false);
        @memset(memory, 0);
        platform.jitWriteProtect(true);

        return .{
            .memory = memory,
            .slots = slots,
            .cap = cap,
        };
    }

    /// Common bounds check + exhaustion tracking for every
    /// `allocSlot*` path (#756). On first refusal, snapshots the
    /// failing import's name (from `next_import_module` /
    /// `next_import_field`, set by the caller via
    /// `setNextImportContext`) and emits ONE structured error log
    /// with a `bump MAX_SLOTS or compose against a host adapter`
    /// hint. Subsequent calls return `OutOfTrampolineSlots`
    /// silently so the warning storm pre-#756 (~30+ identical
    /// `[aot reject] ... installing trap-on-call stub` lines
    /// followed by a segfault) no longer happens. Callers that
    /// loop over imports SHOULD additionally short-circuit on
    /// `pool.exhausted` so their own per-import diagnostics don't
    /// fire post-exhaustion.
    fn reserveSlot(self: *TrampolinePool) error{OutOfTrampolineSlots}!u32 {
        const slot = self.next_slot;
        if (slot < self.cap) return slot;
        if (!self.exhausted) {
            self.exhausted = true;
            self.last_refused_module = self.next_import_module;
            self.last_refused_field = self.next_import_field;
            std.log.err(
                "[aot trampoline-pool] exhausted at {d}/{d} slots; first refused import: '{s}.{s}'.\n" ++
                    "  hint: set WAMR_MAX_TRAMPOLINE_SLOTS=<N> (or compile a build with a larger\n" ++
                    "        host_trampolines.DEFAULT_MAX_SLOTS); or compose this component against\n" ++
                    "        a host adapter so wasi:* imports route through the canon-lower-aot fast\n" ++
                    "        path (which does not consume a trampoline slot).",
                .{ self.cap, self.cap, self.last_refused_module, self.last_refused_field },
            );
        }
        return error.OutOfTrampolineSlots;
    }

    /// Compatibility shim: `allocSlot*` paths used to call
    /// `reserveSlotAnon()` before `setNextImportContext` existed.
    /// Equivalent to `reserveSlot` now that the context is read off
    /// the pool's own fields. Kept as a separate name so search
    /// tools (and reviewers) can find the call sites.
    fn reserveSlotAnon(self: *TrampolinePool) error{OutOfTrampolineSlots}!u32 {
        return self.reserveSlot();
    }

    /// Record the import that the NEXT `allocSlot*` call is for, so
    /// the exhaustion error in `reserveSlot` can name it. Callers
    /// in `component/instance.zig`'s `populate*Imports` walk should
    /// call this right before each `pool.allocX(...)`. Borrowed —
    /// the caller must keep `module_name` and `field_name` alive
    /// until the alloc returns (always trivially true: WASI import
    /// names are static string literals or borrowed from
    /// component-level metadata that outlives the pool).
    pub fn setNextImportContext(
        self: *TrampolinePool,
        module_name: []const u8,
        field_name: []const u8,
    ) void {
        self.next_import_module = module_name;
        self.next_import_field = field_name;
    }

    pub fn allocSlotWithCtx(self: *TrampolinePool, ctx: *anyopaque, lowered_sig: LoweredSig) !StubFn {
        const slot = try self.reserveSlotAnon();

        self.slots[slot] = .{
            .component_inst = ctx,
            .canon_lower_idx = 0,
            .ctx = ctx,
            .lowered_sig = lowered_sig,
        };
        self.slots[slot].lowered_sig.slot = slot;
        self.next_slot += 1;
        self.installStub(slot);
        g_active_pool = self;

        return @ptrFromInt(@intFromPtr(self.stubPtr(slot)));
    }

    pub fn allocSlot(self: *TrampolinePool, component_inst: *anyopaque, canon_lower_idx: u32) !StubFn {
        const slot = try self.reserveSlotAnon();

        self.slots[slot] = .{
            .component_inst = component_inst,
            .canon_lower_idx = canon_lower_idx,
        };
        self.next_slot += 1;
        self.installStub(slot);
        g_active_pool = self;

        return @ptrFromInt(@intFromPtr(self.stubPtr(slot)));
    }

    /// Allocate a slot for a canon-lower-backed cross-instance thunk where
    /// the *importer* is an AOT-compiled core module. Same shape as
    /// `allocSlotWithCtx` but routes through `wamrAotDispatchComponentTrampolineAot`
    /// so the dispatcher skips the AOT codegen's leading vmctx argument
    /// before treating the remaining registers as lowered wasm args. Wide
    /// canon-lower signatures use the 15-slot relay. (#687.)
    pub fn allocCanonLowerAotSlot(self: *TrampolinePool, ctx: *anyopaque, lowered_sig: LoweredSig) !StubFn {
        const slot = try self.reserveSlotAnon();

        self.slots[slot] = .{
            .component_inst = ctx,
            .canon_lower_idx = 0,
            .ctx = ctx,
            .lowered_sig = lowered_sig,
            .dispatch_kind = if (lowered_sig.param_types.len + @intFromBool(lowered_sig.has_retptr) > 9)
                .canon_lower_aot_wide
            else
                .canon_lower_aot,
        };
        self.slots[slot].lowered_sig.slot = slot;
        self.next_slot += 1;
        self.installStub(slot);
        g_active_pool = self;

        return @ptrFromInt(@intFromPtr(self.stubPtr(slot)));
    }

    /// Allocate a slot for a cross-instance core-to-core fn-import thunk
    /// (#662). The regular relay covers up to nine wasm args; a dedicated
    /// wide relay carries 10–15 scalar args without dropping the caller's
    /// stack arguments before re-issuing into the sibling AotInstance.
    pub fn allocCrossInstanceSlot(self: *TrampolinePool, ctx: *anyopaque, lowered_sig: LoweredSig) !StubFn {
        const slot = try self.reserveSlotAnon();

        self.slots[slot] = .{
            .component_inst = ctx,
            .canon_lower_idx = 0,
            .ctx = ctx,
            .lowered_sig = lowered_sig,
            .dispatch_kind = if (lowered_sig.param_types.len > 9)
                .cross_instance_wide
            else
                .cross_instance,
        };
        self.slots[slot].lowered_sig.slot = slot;
        self.next_slot += 1;
        self.installStub(slot);
        g_active_pool = self;

        return @ptrFromInt(@intFromPtr(self.stubPtr(slot)));
    }

    /// Allocate a slot for a canon-builtin (`resource.{drop,new,rep}`, etc.)
    /// imported by an AOT-compiled core module. Routes through
    /// `wamrAotDispatchCanonBuiltin`, which switches on the `CanonBuiltinTrampolineCtx`
    /// to invoke the right pure helper against the component's resource
    /// table. (#701, follow-up to #687.)
    pub fn allocCanonBuiltinAotSlot(self: *TrampolinePool, ctx: *anyopaque, lowered_sig: LoweredSig) !StubFn {
        const slot = try self.reserveSlotAnon();

        self.slots[slot] = .{
            .component_inst = ctx,
            .canon_lower_idx = 0,
            .ctx = ctx,
            .lowered_sig = lowered_sig,
            .dispatch_kind = .canon_builtin_aot,
        };
        self.slots[slot].lowered_sig.slot = slot;
        self.next_slot += 1;
        self.installStub(slot);
        g_active_pool = self;

        return @ptrFromInt(@intFromPtr(self.stubPtr(slot)));
    }

    /// Allocate a stable native stub for a deferred LOCAL function of a plain
    /// `AotInstance` (#888). The slot metadata carries the local index so the
    /// shared dispatcher can compile-on-first-call and then forward through
    /// the resolved native code while keeping the trampoline address stable in
    /// `funcptrs` / tables for the lifetime of the instance.
    pub fn allocLazyAotSlot(self: *TrampolinePool, ctx: *anyopaque, local_func_idx: u32, lowered_sig: LoweredSig) !StubFn {
        const slot = try self.reserveSlotAnon();

        self.slots[slot] = .{
            .component_inst = ctx,
            .canon_lower_idx = 0,
            .local_func_idx = local_func_idx,
            .ctx = ctx,
            .lowered_sig = lowered_sig,
            .dispatch_kind = .lazy_local_aot,
        };
        self.slots[slot].lowered_sig.slot = slot;
        self.next_slot += 1;
        self.installStub(slot);
        g_active_pool = self;

        return @ptrFromInt(@intFromPtr(self.stubPtr(slot)));
    }

    /// Allocate a slot for a "trap on call" stub. The instantiation flow
    /// installs these for non-WASI fn imports that have no AOT-side wiring
    /// (canon.lower / canon-builtin) yet — instantiation succeeds, but any
    /// actual call traps with a clean status (#662 follow-up).
    pub fn allocTrapSlot(self: *TrampolinePool, ctx: *anyopaque) !StubFn {
        const slot = try self.reserveSlotAnon();

        self.slots[slot] = .{
            .component_inst = ctx,
            .canon_lower_idx = 0,
            .ctx = ctx,
            .dispatch_kind = .trap_stub,
        };
        self.next_slot += 1;
        self.installStub(slot);
        g_active_pool = self;

        return @ptrFromInt(@intFromPtr(self.stubPtr(slot)));
    }

    fn ensureDirectPoolIdLocked(self: *TrampolinePool) error{OutOfTrampolineSlots}!u16 {
        if (self.direct_pool_id != 0) return self.direct_pool_id;
        g_direct_pools_mutex.lock();
        defer g_direct_pools_mutex.unlock();
        for (&g_direct_pools, 0..) |*slot_atom, i| {
            if (slot_atom.load(.monotonic) == null) {
                slot_atom.store(self, .release);
                self.direct_pool_id = @intCast(i + 1);
                return self.direct_pool_id;
            }
        }
        return error.OutOfTrampolineSlots;
    }

    /// Allocate a slot that dispatches directly to a caller-supplied callback
    /// pointer with per-slot context. Slots remain immutable for the lifetime
    /// of the pool (store-scoped) so table entries and fetched funcrefs never
    /// alias a recycled slot. Embeds `(pool_id << 16) | slot` in the stub so
    /// dispatch never touches `g_active_pool`.
    pub fn allocDirectCallbackSlot(
        self: *TrampolinePool,
        ctx: *anyopaque,
        lowered_sig: LoweredSig,
        direct_fn: DirectCallback,
        wide_fn: DirectCallbackWide,
    ) error{ OutOfTrampolineSlots, SignatureTooWide }!DirectSlot {
        const effective_args = lowered_sig.param_types.len + @intFromBool(lowered_sig.has_retptr);
        if (effective_args > 15 or lowered_sig.result_types.len > 16) {
            return error.SignatureTooWide;
        }
        self.direct_mutex.lock();
        defer self.direct_mutex.unlock();

        const pool_id = try self.ensureDirectPoolIdLocked();
        const slot = try self.reserveSlotAnon();
        if (slot > 0xFFFF) return error.OutOfTrampolineSlots;
        self.next_slot += 1;
        const needs_wide = effective_args > 9;
        self.slots[slot] = .{
            .component_inst = ctx,
            .canon_lower_idx = 0,
            .ctx = ctx,
            .lowered_sig = lowered_sig,
            .dispatch_kind = if (needs_wide) .direct_callback_wide else .direct_callback,
            .direct_fn = direct_fn,
            .direct_wide_fn = wide_fn,
        };
        self.slots[slot].lowered_sig.slot = slot;
        const packed_id: u32 = (@as(u32, pool_id) << 16) | slot;
        self.installDirectStub(slot, packed_id, needs_wide);
        return .{
            .stub = @ptrFromInt(@intFromPtr(self.stubPtr(slot))),
            .slot = slot,
        };
    }

    pub fn deinit(self: *TrampolinePool, allocator: std.mem.Allocator) void {
        if (self.direct_pool_id != 0) {
            g_direct_pools_mutex.lock();
            g_direct_pools[self.direct_pool_id - 1].store(null, .release);
            self.direct_pool_id = 0;
            g_direct_pools_mutex.unlock();
        }
        if (comptime !supports_pool) {
            allocator.free(self.slots);
            self.* = undefined;
            return;
        }
        if (g_active_pool == self) g_active_pool = null;
        if (comptime is_windows) {
            platform.munmap(self.memory.ptr, self.memory.len);
        } else {
            std.posix.munmap(self.memory);
        }
        allocator.free(self.slots);
        self.* = undefined;
    }

    fn stubPtr(self: *TrampolinePool, slot: u32) [*]u8 {
        return self.memory.ptr + (@as(usize, slot) * STUB_BYTES);
    }

    fn stubBytes(self: *TrampolinePool, slot: u32) []u8 {
        const start = @as(usize, slot) * STUB_BYTES;
        return self.memory[start .. start + STUB_BYTES];
    }

    /// Write the arch-specific shim for `slot` into the pool's
    /// executable memory and flush the icache. On macOS aarch64 the
    /// MAP_JIT region is flipped writable for the write and back to
    /// executable afterward (`platform.jitWriteProtect`); a no-op
    /// elsewhere.
    fn installDirectStub(self: *TrampolinePool, slot: u32, packed_id: u32, is_wide: bool) void {
        platform.jitWriteProtect(false);
        const dispatcher = if (is_wide)
            @intFromPtr(&directDispatcherWide)
        else
            @intFromPtr(&directDispatcher);
        writeStub(self.stubBytes(slot), packed_id, is_wide, dispatcher);
        platform.jitWriteProtect(true);
        platform.icacheFlush(self.stubPtr(slot), STUB_BYTES);
    }

    fn installStub(self: *TrampolinePool, slot: u32) void {
        platform.jitWriteProtect(false);
        const is_wide = switch (self.slots[slot].dispatch_kind) {
            .cross_instance_wide, .canon_lower_aot_wide => true,
            else => false,
        };
        const dispatcher = if (is_wide)
            wideDispatcherAddr()
        else
            dispatcherAddr();
        writeStub(self.stubBytes(slot), slot, is_wide, dispatcher);
        platform.jitWriteProtect(true);
        platform.icacheFlush(self.stubPtr(slot), STUB_BYTES);
    }
};

fn writeStub(bytes: []u8, slot: u32, wide: bool, dispatcher: usize) void {
    @memset(bytes, 0);
    switch (builtin.cpu.arch) {
        .x86_64 => if (comptime is_windows) {
            if (wide)
                encodeWin64WideStub(bytes, slot, dispatcher)
            else
                encodeWin64Stub(bytes, slot, dispatcher);
        } else {
            if (wide)
                encodeX8664WideStub(bytes, slot, dispatcher)
            else
                encodeX8664Stub(bytes, slot, dispatcher);
        },
        .aarch64 => if (wide)
            encodeAarch64WideStub(bytes, slot, dispatcher)
        else
            encodeAarch64Stub(bytes, slot, dispatcher),
        else => unreachable,
    }
}

fn dispatcherAddr() usize {
    return @intFromPtr(&genericDispatcher);
}

fn wideDispatcherAddr() usize {
    return @intFromPtr(&genericDispatcherWide);
}

fn encodeX8664Stub(bytes: []u8, slot: u32, dispatcher: usize) void {
    std.debug.assert(bytes.len >= x86_64_stub_bytes);

    // Caller passes up to 10 args (a0..a9): a0..a5 in regs (rdi, rsi, rdx,
    // rcx, r8, r9), a6/a7/a8/a9 on stack at [rsp+8/+16/+24/+32]. We inject
    // `slot` as the new first arg and forward a0..a9, so the dispatcher
    // receives 11 args (slot + a0..a9): rdi=slot, rsi/rdx/rcx/r8/r9=a0..a4,
    // and a5..a9 on stack at [rsp+8..+40] after `call rax` pushes the return
    // address. We pre-push caller_a9/_a8/_a7/_a6 (read out of the caller's
    // outgoing stack-arg region) and r9 (caller_a5) to land them at the
    // right offsets.
    //
    // SysV alignment (#691, #700): at stub entry rsp%16==8 (caller's pre-call
    // rsp was 16-aligned, `call` pushed 8). The 5 pushes below shift rsp
    // by -40 → rsp%16==0 before `call rax`, which pushes another 8 → the
    // dispatcher enters with rsp%16==8, satisfying SysV's
    // `(rsp+8)%16==0` invariant. No extra align pad needed — the previous
    // 4-push (a6..a8) layout in #689 did need a `sub rsp, 8` pad; widening
    // to 5 pushes (a6..a9) in #700 naturally re-aligns.
    //
    // Prologue (26 bytes): read caller stack args into our frame, then
    // push r9. Reads always come from [rsp+0x20] because each push shifts
    // the remaining caller args up by 8 (caller_a9 was at [rsp+32]; after
    // pushing it, caller_a8 is at [rsp+32]; and so on).
    const prologue_stack = [_]u8{
        0x48, 0x8B, 0x44, 0x24, 0x20, // mov rax, [rsp+32]  (caller_a9)
        0x50, // push rax
        0x48, 0x8B, 0x44, 0x24, 0x20, // mov rax, [rsp+32]  (caller_a8, shifted)
        0x50, // push rax
        0x48, 0x8B, 0x44, 0x24, 0x20, // mov rax, [rsp+32]  (caller_a7, shifted)
        0x50, // push rax
        0x48, 0x8B, 0x44, 0x24, 0x20, // mov rax, [rsp+32]  (caller_a6, shifted)
        0x50, // push rax
        0x41, 0x51, // push r9             (caller_a5)
    };
    // Register-shift + slot-inject (20 bytes), unchanged from the 6-arg
    // version: r9..rsi each receive their lower neighbour, edi loads slot.
    const shift = [_]u8{
        0x4D, 0x89, 0xC1, // mov r9, r8
        0x49, 0x89, 0xC8, // mov r8, rcx
        0x48, 0x89, 0xD1, // mov rcx, rdx
        0x48, 0x89, 0xF2, // mov rdx, rsi
        0x48, 0x89, 0xFE, // mov rsi, rdi
        0xBF, // mov edi, imm32 (slot)
    };
    const movabs = [_]u8{ 0x48, 0xB8 };
    // Epilogue (7 bytes): call dispatcher, drop our 40-byte spill, return.
    const epilogue = [_]u8{
        0xFF, 0xD0, // call rax
        0x48, 0x83, 0xC4, 0x28, // add rsp, 40
        0xC3, // ret
    };

    var cursor: usize = 0;
    @memcpy(bytes[cursor .. cursor + prologue_stack.len], &prologue_stack);
    cursor += prologue_stack.len;
    @memcpy(bytes[cursor .. cursor + shift.len], &shift);
    cursor += shift.len;
    writeIntLittle(u32, bytes[cursor .. cursor + 4], slot);
    cursor += 4;
    @memcpy(bytes[cursor .. cursor + movabs.len], &movabs);
    cursor += movabs.len;
    writeIntLittle(u64, bytes[cursor .. cursor + 8], @intCast(dispatcher));
    cursor += 8;
    @memcpy(bytes[cursor .. cursor + epilogue.len], &epilogue);
    cursor += epilogue.len;

    std.debug.assert(cursor == x86_64_stub_bytes);
}

fn encodeX8664WideStub(bytes: []u8, slot: u32, dispatcher: usize) void {
    std.debug.assert(bytes.len >= x86_64_wide_stub_bytes);

    // Incoming a0..a5 are in registers and a6..a15 are at
    // [rsp+8..+80]. Injecting `slot` shifts a0..a4 into registers and
    // spills a5..a15 for `genericDispatcherWide`. Push a15 down through
    // a6 from a stable [rsp+80] location (each push shifts the next source
    // up by eight), then push a5 from r9. Eleven pushes also preserve the
    // SysV call-site alignment rule.
    const load_and_push = [_]u8{
        0x48, 0x8B, 0x44, 0x24, 0x50, // mov rax, [rsp+80]
        0x50, // push rax
    };
    const shift = [_]u8{
        0x4D, 0x89, 0xC1, // mov r9, r8
        0x49, 0x89, 0xC8, // mov r8, rcx
        0x48, 0x89, 0xD1, // mov rcx, rdx
        0x48, 0x89, 0xF2, // mov rdx, rsi
        0x48, 0x89, 0xFE, // mov rsi, rdi
        0xBF, // mov edi, imm32 (slot)
    };
    const push_r9 = [_]u8{ 0x41, 0x51 };
    const movabs = [_]u8{ 0x48, 0xB8 };
    const epilogue = [_]u8{
        0xFF, 0xD0, // call rax
        0x48, 0x83, 0xC4, 0x58, // add rsp, 88
        0xC3, // ret
    };

    var cursor: usize = 0;
    for (0..10) |_| {
        @memcpy(bytes[cursor .. cursor + load_and_push.len], &load_and_push);
        cursor += load_and_push.len;
    }
    @memcpy(bytes[cursor .. cursor + push_r9.len], &push_r9); // push r9 (a5)
    cursor += push_r9.len;
    @memcpy(bytes[cursor .. cursor + shift.len], &shift);
    cursor += shift.len;
    writeIntLittle(u32, bytes[cursor .. cursor + 4], slot);
    cursor += 4;
    @memcpy(bytes[cursor .. cursor + movabs.len], &movabs);
    cursor += movabs.len;
    writeIntLittle(u64, bytes[cursor .. cursor + 8], @intCast(dispatcher));
    cursor += 8;
    @memcpy(bytes[cursor .. cursor + epilogue.len], &epilogue);
    cursor += epilogue.len;

    std.debug.assert(cursor == x86_64_wide_stub_bytes);
}

fn encodeWin64Stub(bytes: []u8, slot: u32, dispatcher: usize) void {
    std.debug.assert(bytes.len >= windows_x86_64_stub_bytes);

    // Win64 ABI. Incoming (the AOT/JIT host-call site): a0..a3 in rcx, rdx,
    // r8, r9; a4..a9 on the stack above the caller's 32-byte shadow space,
    // so at [rsp+0x28], [rsp+0x30], … [rsp+0x50] once `call` has pushed the
    // return address. We inject `slot` as the new first arg and forward
    // a0..a9, so `genericDispatcher` receives 11 args (slot + a0..a9):
    // rcx=slot, rdx=a0, r8=a1, r9=a2, then a3..a9 in the outgoing stack-arg
    // area above OUR freshly allocated shadow space at [rsp+0x20..+0x50].
    //
    // We reserve a 0x58-byte outgoing frame: 0x20 shadow + 7 stack args
    // (a3..a9) * 8 = 0x38. Alignment: at stub entry rsp%16==8 (caller's
    // pre-call rsp was 16-aligned, `call` pushed 8). `sub rsp, 0x58`
    // (0x58 % 16 == 8) → rsp%16==0 before `call rax`, which pushes 8 → the
    // dispatcher enters with rsp%16==8, satisfying Win64's alignment rule.
    //
    // After `sub rsp, 0x58`, the caller's incoming stack args have shifted
    // up by 0x58: incoming a4 (was at [rsp+0x28]) is now at [rsp+0x80],
    // a5 at [rsp+0x88], … a9 at [rsp+0xA8].

    // Prologue (19 bytes): allocate frame, spill a3 to the outgoing
    // stack-arg slot, shift the register args up by one, inject slot.
    const prologue = [_]u8{
        0x48, 0x83, 0xEC, 0x58, // sub rsp, 0x58
        0x4C, 0x89, 0x4C, 0x24, 0x20, // mov [rsp+0x20], r9   (a3 -> dispatcher stack arg)
        0x4D, 0x89, 0xC1, // mov r9, r8           (a2)
        0x49, 0x89, 0xD0, // mov r8, rdx          (a1)
        0x48, 0x89, 0xCA, // mov rdx, rcx         (a0)
        0xB9, // mov ecx, imm32 (slot)
    };
    // Stack-arg relay (78 bytes): copy incoming a4..a9 from the shifted
    // caller frame ([rsp+0x80..+0xA8]) down into the outgoing stack-arg
    // slots ([rsp+0x28..+0x50]) via rax. Loads use disp32 (offsets > 0x7F);
    // stores use disp8.
    const stack_copies = [_]u8{
        0x48, 0x8B, 0x84, 0x24, 0x80, 0x00, 0x00, 0x00, 0x48, 0x89, 0x44, 0x24, 0x28, // a4
        0x48, 0x8B, 0x84, 0x24, 0x88, 0x00, 0x00, 0x00, 0x48, 0x89, 0x44, 0x24, 0x30, // a5
        0x48, 0x8B, 0x84, 0x24, 0x90, 0x00, 0x00, 0x00, 0x48, 0x89, 0x44, 0x24, 0x38, // a6
        0x48, 0x8B, 0x84, 0x24, 0x98, 0x00, 0x00, 0x00, 0x48, 0x89, 0x44, 0x24, 0x40, // a7
        0x48, 0x8B, 0x84, 0x24, 0xA0, 0x00, 0x00, 0x00, 0x48, 0x89, 0x44, 0x24, 0x48, // a8
        0x48, 0x8B, 0x84, 0x24, 0xA8, 0x00, 0x00, 0x00, 0x48, 0x89, 0x44, 0x24, 0x50, // a9
    };
    const movabs = [_]u8{ 0x48, 0xB8 }; // movabs rax, imm64
    // Epilogue (7 bytes): call dispatcher, drop the 0x58 frame, return.
    const epilogue = [_]u8{
        0xFF, 0xD0, // call rax
        0x48, 0x83, 0xC4, 0x58, // add rsp, 0x58
        0xC3, // ret
    };

    var cursor: usize = 0;
    @memcpy(bytes[cursor .. cursor + prologue.len], &prologue);
    cursor += prologue.len;
    writeIntLittle(u32, bytes[cursor .. cursor + 4], slot);
    cursor += 4;
    @memcpy(bytes[cursor .. cursor + stack_copies.len], &stack_copies);
    cursor += stack_copies.len;
    @memcpy(bytes[cursor .. cursor + movabs.len], &movabs);
    cursor += movabs.len;
    writeIntLittle(u64, bytes[cursor .. cursor + 8], @intCast(dispatcher));
    cursor += 8;
    @memcpy(bytes[cursor .. cursor + epilogue.len], &epilogue);
    cursor += epilogue.len;

    std.debug.assert(cursor == windows_x86_64_stub_bytes);
}

fn encodeWin64WideStub(bytes: []u8, slot: u32, dispatcher: usize) void {
    std.debug.assert(bytes.len >= windows_x86_64_wide_stub_bytes);

    // Incoming a0..a3 use rcx/rdx/r8/r9; a4..a15 are above the caller's
    // 32-byte shadow space. The wide dispatcher receives slot, a0..a15:
    // rcx=slot, rdx=a0, r8=a1, r9=a2, then a3..a15 in its stack area.
    // Reserve 32 bytes of shadow space + 13 stack args, rounded to preserve
    // Win64's 16-byte alignment before the nested call.
    const prologue = [_]u8{
        0x48, 0x81, 0xEC, 0x88, 0x00, 0x00, 0x00, // sub rsp, 0x88
        0x4C, 0x89, 0x4C, 0x24, 0x20, // mov [rsp+0x20], r9 (a3)
        0x4D, 0x89, 0xC1, // mov r9, r8 (a2)
        0x49, 0x89, 0xD0, // mov r8, rdx (a1)
        0x48, 0x89, 0xCA, // mov rdx, rcx (a0)
        0xB9, // mov ecx, imm32 (slot)
    };
    const movabs = [_]u8{ 0x48, 0xB8 };
    const epilogue = [_]u8{
        0xFF, 0xD0, // call rax
        0x48, 0x81, 0xC4, 0x88, 0x00, 0x00, 0x00, // add rsp, 0x88
        0xC3, // ret
    };

    var cursor: usize = 0;
    @memcpy(bytes[cursor .. cursor + prologue.len], &prologue);
    cursor += prologue.len;
    writeIntLittle(u32, bytes[cursor .. cursor + 4], slot);
    cursor += 4;

    // Copy a4..a15. After the 0x88 allocation their incoming slots are
    // [rsp+0xb0..+0x108]; outgoing a4..a15 occupy [rsp+0x28..+0x80].
    for (0..12) |i| {
        const src: u32 = @intCast(0xB0 + i * 8);
        const dst: u32 = @intCast(0x28 + i * 8);
        const load = [_]u8{ 0x48, 0x8B, 0x84, 0x24 }; // mov rax,[rsp+disp32]
        @memcpy(bytes[cursor .. cursor + load.len], &load);
        cursor += load.len;
        writeIntLittle(u32, bytes[cursor .. cursor + 4], src);
        cursor += 4;
        if (dst <= 0x7f) {
            const store = [_]u8{ 0x48, 0x89, 0x44, 0x24 }; // mov [rsp+disp8],rax
            @memcpy(bytes[cursor .. cursor + store.len], &store);
            cursor += store.len;
            bytes[cursor] = @intCast(dst);
            cursor += 1;
        } else {
            const store = [_]u8{ 0x48, 0x89, 0x84, 0x24 }; // mov [rsp+disp32],rax
            @memcpy(bytes[cursor .. cursor + store.len], &store);
            cursor += store.len;
            writeIntLittle(u32, bytes[cursor .. cursor + 4], dst);
            cursor += 4;
        }
    }

    @memcpy(bytes[cursor .. cursor + movabs.len], &movabs);
    cursor += movabs.len;
    writeIntLittle(u64, bytes[cursor .. cursor + 8], @intCast(dispatcher));
    cursor += 8;
    @memcpy(bytes[cursor .. cursor + epilogue.len], &epilogue);
    cursor += epilogue.len;

    std.debug.assert(cursor == windows_x86_64_wide_stub_bytes);
}

fn encodeAarch64Stub(bytes: []u8, slot: u32, dispatcher: usize) void {
    std.debug.assert(bytes.len >= aarch64_stub_bytes);

    // AAPCS64: a0..a7 in x0..x7, a8 on stack at [sp+0], a9 at [sp+8]. We
    // inject `slot` as x0 and forward a0..a9 to the dispatcher, so
    // dispatcher sees (slot, a0..a9) = 11 args: x0=slot, x1..x7=a0..a6,
    // [sp+0]=a7, [sp+8]=a8, [sp+16]=a9.
    //
    // Unlike the 6-arg version we can no longer tail-call: we own a stack
    // frame for the dispatcher's stack args + a saved LR. So we use
    // `blr x16` and restore LR/SP on return.
    var cursor: usize = 0;

    // str x30, [sp, #-16]!  -- save LR, sp -= 16. Keeps sp 16-byte aligned.
    emitAarch64(bytes, &cursor, 0xF81F0FFE);
    // ldr x9,  [sp, #16]    -- x9  = caller_a8 (was at [sp+0] pre-push).
    emitAarch64(bytes, &cursor, 0xF9400BE9);
    // ldr x10, [sp, #24]    -- x10 = caller_a9 (was at [sp+8] pre-push).
    emitAarch64(bytes, &cursor, 0xF9400FEA);
    // str x10, [sp, #-16]!  -- push caller_a9; sp -= 16, [sp+0]=a9.
    // (The upper 8 bytes are padding; the dispatcher won't read them.)
    emitAarch64(bytes, &cursor, 0xF81F0FEA);
    // stp x7, x9, [sp, #-16]!  -- push caller_a7 + caller_a8; sp -= 16.
    // After this: [sp+0]=a7, [sp+8]=a8, [sp+16]=a9 (the dispatcher's stack
    // args).
    emitAarch64(bytes, &cursor, 0xA9BF27E7);

    // Shift x0..x7 right by one register (x7=x6, x6=x5, ..., x1=x0).
    inline for ([_]struct { dst: u5, src: u5 }{
        .{ .dst = 7, .src = 6 },
        .{ .dst = 6, .src = 5 },
        .{ .dst = 5, .src = 4 },
        .{ .dst = 4, .src = 3 },
        .{ .dst = 3, .src = 2 },
        .{ .dst = 2, .src = 1 },
        .{ .dst = 1, .src = 0 },
    }) |move| {
        emitAarch64(bytes, &cursor, 0xAA0003E0 | (@as(u32, move.src) << 16) | move.dst);
    }

    // movz/movk w0 = full 32-bit slot / packed (pool_id << 16) | slot_idx.
    // Writing w0 zero-extends to x0 per AAPCS64.
    emitAarch64(bytes, &cursor, movz32(0, @truncate(slot), 0));
    emitAarch64(bytes, &cursor, movk32(0, @truncate(slot >> 16), 1));

    // movz/movk x16 = dispatcher address.
    const addr = @as(u64, @intCast(dispatcher));
    emitAarch64(bytes, &cursor, movz64(16, @truncate(addr), 0));
    emitAarch64(bytes, &cursor, movk64(16, @truncate(addr >> 16), 1));
    emitAarch64(bytes, &cursor, movk64(16, @truncate(addr >> 32), 2));
    emitAarch64(bytes, &cursor, movk64(16, @truncate(addr >> 48), 3));

    // blr x16                 -- call dispatcher.
    emitAarch64(bytes, &cursor, 0xD63F0200);
    // add sp, sp, #32         -- pop the two 16-byte pushes (a7+a8 + a9+pad).
    emitAarch64(bytes, &cursor, 0x910083FF);
    // ldr x30, [sp], #16      -- restore LR with post-increment.
    emitAarch64(bytes, &cursor, 0xF84107FE);
    // ret                     -- branch to LR.
    emitAarch64(bytes, &cursor, 0xD65F03C0);

    std.debug.assert(cursor == aarch64_stub_bytes);
}

fn encodeAarch64WideStub(bytes: []u8, slot: u32, dispatcher: usize) void {
    std.debug.assert(bytes.len >= aarch64_wide_stub_bytes);

    // AAPCS64 incoming a0..a7 are x0..x7 and a8..a15 are at the old
    // stack pointer. Reserve 96 bytes: the wide dispatcher needs a7..a15
    // as nine outgoing stack args at [sp+0..+64], and x30 lives at +80.
    // x9 is caller-saved scratch for relaying the incoming stack args.
    var cursor: usize = 0;
    emitAarch64(bytes, &cursor, 0xD10183FF); // sub sp, sp, #96
    emitAarch64(bytes, &cursor, 0xF9002BFE); // str x30, [sp, #80]
    emitAarch64(bytes, &cursor, 0xF90003E7); // str x7, [sp]

    for (0..8) |i| {
        const src_units: u32 = @intCast(12 + i); // old sp + i*8
        const dst_units: u32 = @intCast(1 + i); // outgoing a8..a15
        const ldr_x9 = 0xF9400000 | (src_units << 10) | (@as(u32, 31) << 5) | 9;
        const str_x9 = 0xF9000000 | (dst_units << 10) | (@as(u32, 31) << 5) | 9;
        emitAarch64(bytes, &cursor, ldr_x9);
        emitAarch64(bytes, &cursor, str_x9);
    }

    inline for ([_]struct { dst: u5, src: u5 }{
        .{ .dst = 7, .src = 6 },
        .{ .dst = 6, .src = 5 },
        .{ .dst = 5, .src = 4 },
        .{ .dst = 4, .src = 3 },
        .{ .dst = 3, .src = 2 },
        .{ .dst = 2, .src = 1 },
        .{ .dst = 1, .src = 0 },
    }) |move| {
        emitAarch64(bytes, &cursor, 0xAA0003E0 | (@as(u32, move.src) << 16) | move.dst);
    }

    emitAarch64(bytes, &cursor, movz32(0, @truncate(slot), 0));
    emitAarch64(bytes, &cursor, movk32(0, @truncate(slot >> 16), 1));
    const addr = @as(u64, @intCast(dispatcher));
    emitAarch64(bytes, &cursor, movz64(16, @truncate(addr), 0));
    emitAarch64(bytes, &cursor, movk64(16, @truncate(addr >> 16), 1));
    emitAarch64(bytes, &cursor, movk64(16, @truncate(addr >> 32), 2));
    emitAarch64(bytes, &cursor, movk64(16, @truncate(addr >> 48), 3));
    emitAarch64(bytes, &cursor, 0xD63F0200); // blr x16
    emitAarch64(bytes, &cursor, 0xF9402BFE); // ldr x30, [sp, #80]
    emitAarch64(bytes, &cursor, 0x910183FF); // add sp, sp, #96
    emitAarch64(bytes, &cursor, 0xD65F03C0); // ret

    std.debug.assert(cursor == aarch64_wide_stub_bytes);
}

fn emitAarch64(bytes: []u8, cursor: *usize, word: u32) void {
    writeIntLittle(u32, bytes[cursor.* .. cursor.* + 4], word);
    cursor.* += 4;
}

fn movz32(rd: u5, imm16: u16, shift: u2) u32 {
    return 0x52800000 | (@as(u32, shift) << 21) | (@as(u32, imm16) << 5) | rd;
}

fn movk32(rd: u5, imm16: u16, shift: u2) u32 {
    return 0x72800000 | (@as(u32, shift) << 21) | (@as(u32, imm16) << 5) | rd;
}

fn movz64(rd: u5, imm16: u16, shift: u2) u32 {
    return 0xD2800000 | (@as(u32, shift) << 21) | (@as(u32, imm16) << 5) | rd;
}

fn movk64(rd: u5, imm16: u16, shift: u2) u32 {
    return 0xF2800000 | (@as(u32, shift) << 21) | (@as(u32, imm16) << 5) | rd;
}

fn writeIntLittle(comptime T: type, bytes: []u8, value: T) void {
    std.mem.writeInt(T, bytes[0..@sizeOf(T)], value, .little);
}

test "#648 phase 2: x86_64 trampoline encoder emits slot and dispatcher immediates" {
    var bytes: [aarch64_stub_bytes]u8 = undefined;
    @memset(&bytes, 0);

    encodeX8664Stub(&bytes, 0x11223344, 0x1122334455667788);

    // Stub layout (#700): pre-spill caller_a9/_a8/_a7/_a6 from [rsp+32],
    // then push r9 (caller_a5); shift rdi..r9; mov edi, slot;
    // movabs rax, dispatcher; call rax; add rsp, 40; ret. The 5 pushes
    // self-align SysV (8 - 40 ≡ 0 mod 16) so no `sub rsp, 8` pad is needed.
    const expected = [_]u8{
        0x48, 0x8B, 0x44, 0x24, 0x20, 0x50,
        0x48, 0x8B, 0x44, 0x24, 0x20, 0x50,
        0x48, 0x8B, 0x44, 0x24, 0x20, 0x50,
        0x48, 0x8B, 0x44, 0x24, 0x20, 0x50,
        0x41, 0x51, 0x4D, 0x89, 0xC1, 0x49,
        0x89, 0xC8, 0x48, 0x89, 0xD1, 0x48,
        0x89, 0xF2, 0x48, 0x89, 0xFE, 0xBF,
        0x44, 0x33, 0x22, 0x11, 0x48, 0xB8,
        0x88, 0x77, 0x66, 0x55, 0x44, 0x33,
        0x22, 0x11, 0xFF, 0xD0, 0x48, 0x83,
        0xC4, 0x28, 0xC3,
    };

    try std.testing.expectEqual(@as(usize, x86_64_stub_bytes), expected.len);
    try std.testing.expectEqualSlices(u8, &expected, bytes[0..expected.len]);
    for (bytes[expected.len..]) |byte| {
        try std.testing.expectEqual(@as(u8, 0), byte);
    }
}

test "win64 trampoline encoder emits slot and dispatcher immediates" {
    var bytes: [windows_x86_64_stub_bytes]u8 = undefined;
    @memset(&bytes, 0);

    encodeWin64Stub(&bytes, 0x11223344, 0x1122334455667788);

    // Win64 layout: sub rsp,0x58; spill r9 (a3) to [rsp+0x20]; shift
    // r9<-r8, r8<-rdx, rdx<-rcx; mov ecx, slot; relay incoming a4..a9 from
    // [rsp+0x80..+0xA8] to [rsp+0x28..+0x50]; movabs rax, dispatcher;
    // call rax; add rsp,0x58; ret.
    const expected = [_]u8{
        // prologue
        0x48, 0x83, 0xEC, 0x58, // sub rsp, 0x58
        0x4C, 0x89, 0x4C, 0x24, 0x20, // mov [rsp+0x20], r9
        0x4D, 0x89, 0xC1, // mov r9, r8
        0x49, 0x89, 0xD0, // mov r8, rdx
        0x48, 0x89, 0xCA, // mov rdx, rcx
        0xB9, 0x44, 0x33, 0x22, 0x11, // mov ecx, 0x11223344
        // stack relay a4..a9
        0x48, 0x8B, 0x84, 0x24, 0x80,
        0x00, 0x00, 0x00, 0x48, 0x89,
        0x44, 0x24, 0x28, 0x48, 0x8B,
        0x84, 0x24, 0x88, 0x00, 0x00,
        0x00, 0x48, 0x89, 0x44, 0x24,
        0x30, 0x48, 0x8B, 0x84, 0x24,
        0x90, 0x00, 0x00, 0x00, 0x48,
        0x89, 0x44, 0x24, 0x38, 0x48,
        0x8B, 0x84, 0x24, 0x98, 0x00,
        0x00, 0x00, 0x48, 0x89, 0x44,
        0x24, 0x40, 0x48, 0x8B, 0x84,
        0x24, 0xA0, 0x00, 0x00, 0x00,
        0x48, 0x89, 0x44, 0x24, 0x48,
        0x48, 0x8B, 0x84, 0x24, 0xA8,
        0x00, 0x00, 0x00, 0x48, 0x89,
        0x44, 0x24, 0x50,
        // movabs rax, dispatcher
        0x48, 0xB8,
        0x88, 0x77, 0x66, 0x55, 0x44,
        0x33, 0x22, 0x11,
        // epilogue
        0xFF, 0xD0, // call rax
        0x48, 0x83, 0xC4, 0x58, // add rsp, 0x58
        0xC3, // ret
    };

    try std.testing.expectEqual(@as(usize, windows_x86_64_stub_bytes), expected.len);
    try std.testing.expectEqualSlices(u8, &expected, bytes[0..expected.len]);
}

test "#648 phase 2: aarch64 trampoline encoder emits slot and dispatcher immediates" {
    var bytes: [aarch64_stub_bytes]u8 = undefined;
    @memset(&bytes, 0);

    encodeAarch64Stub(&bytes, 0x11223344, 0x1122334455667788);

    // Stub layout (#700): save LR, read caller_a8/a9 into x9/x10, push
    // caller_a9 (with pad), push x7+caller_a8; shift x0..x7;
    // movz/movk w0,slot; movz/movk x16,dispatcher; blr x16; pop the two 16-byte
    // pushes (add sp, sp, #32); restore LR; ret.
    const expected = [_]u32{
        0xF81F0FFE, // str x30, [sp, #-16]!
        0xF9400BE9, // ldr x9,  [sp, #16]
        0xF9400FEA, // ldr x10, [sp, #24]
        0xF81F0FEA, // str x10, [sp, #-16]!
        0xA9BF27E7, // stp x7, x9, [sp, #-16]!
        0xAA0603E7, // mov x7, x6
        0xAA0503E6, // mov x6, x5
        0xAA0403E5, // mov x5, x4
        0xAA0303E4, // mov x4, x3
        0xAA0203E3, // mov x3, x2
        0xAA0103E2, // mov x2, x1
        0xAA0003E1, // mov x1, x0
        0x52866880, // movz w0, #0x3344
        0x72A22440, // movk w0, #0x1122, lsl 16
        0xD28EF110, // movz x16, #0x7788
        0xF2AAACD0, // movk x16, #0x5566, lsl 16
        0xF2C66890, // movk x16, #0x3344, lsl 32
        0xF2E22450, // movk x16, #0x1122, lsl 48
        0xD63F0200, // blr x16
        0x910083FF, // add sp, sp, #32
        0xF84107FE, // ldr x30, [sp], #16
        0xD65F03C0, // ret
    };

    try std.testing.expectEqual(@as(usize, aarch64_stub_bytes), expected.len * @sizeOf(u32));
    for (expected, 0..) |word, idx| {
        const start = idx * @sizeOf(u32);
        try std.testing.expectEqual(word, std.mem.readInt(u32, bytes[start..][0..4], .little));
    }
}

test "aarch64 wide trampoline encoder emits full 32-bit slot and dispatcher immediates" {
    var bytes: [aarch64_wide_stub_bytes]u8 = undefined;
    @memset(&bytes, 0);

    encodeAarch64WideStub(&bytes, 0x11223344, 0x1122334455667788);

    // Prologue (3) + 8*(ldr+str) (16) + 7 reg shifts (7) = 26 instructions before w0 load.
    const tail_expected = [_]u32{
        0x52866880, // movz w0, #0x3344
        0x72A22440, // movk w0, #0x1122, lsl 16
        0xD28EF110, // movz x16, #0x7788
        0xF2AAACD0, // movk x16, #0x5566, lsl 16
        0xF2C66890, // movk x16, #0x3344, lsl 32
        0xF2E22450, // movk x16, #0x1122, lsl 48
        0xD63F0200, // blr x16
        0xF9402BFE, // ldr x30, [sp, #80]
        0x910183FF, // add sp, sp, #96
        0xD65F03C0, // ret
    };
    try std.testing.expectEqual(@as(usize, aarch64_wide_stub_bytes), (26 + tail_expected.len) * @sizeOf(u32));
    for (tail_expected, 0..) |word, idx| {
        const start = (26 + idx) * @sizeOf(u32);
        try std.testing.expectEqual(word, std.mem.readInt(u32, bytes[start..][0..4], .little));
    }
}

// Test scaffolding for the #691 SysV alignment regression test (below). A
// naked recorder lets us capture rsp at dispatcher entry with zero prologue,
// so the assertion checks the actual call-site alignment rather than
// whatever offset Zig's prologue might introduce.
var alignment_captured_rsp: usize = 0;

fn alignmentRecorder() callconv(.naked) void {
    asm volatile (
        \\ movq %%rsp, %[dst]
        \\ xorl %%eax, %%eax
        \\ retq
        : [dst] "=m" (alignment_captured_rsp),
    );
}

test "#691: x86_64 stub keeps SysV 16-byte stack alignment at dispatcher entry" {
    if (builtin.cpu.arch != .x86_64) return error.SkipZigTest;
    if (builtin.os.tag == .windows or builtin.os.tag == .macos) return error.SkipZigTest;

    // Allocate one RWX page for a hand-written stub that targets
    // `alignmentRecorder` (instead of `genericDispatcher`). The recorder
    // captures rsp at entry and returns; we then assert SysV's
    // `(rsp+8) % 16 == 0` invariant — equivalent to `rsp % 16 == 8` —
    // holds at dispatcher entry. Before #691 the four-push prologue
    // introduced by #690 left rsp at 0 mod 16 at the dispatcher, which
    // faulted the first 16-aligned op inside `callFuncScalar` (e.g.
    // `SmpAllocator.alloc` via vtable) on cross-instance calls.
    const memory = try std.posix.mmap(
        null,
        page_size,
        .{ .READ = true, .WRITE = true, .EXEC = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    defer std.posix.munmap(memory);
    @memset(memory, 0);

    encodeX8664Stub(memory[0..STUB_BYTES], 0, @intFromPtr(&alignmentRecorder));

    alignment_captured_rsp = 0;
    const Stub = *const fn (u64, u64, u64, u64, u64, u64, u64, u64, u64) callconv(.c) u64;
    const stub: Stub = @ptrCast(memory.ptr);
    _ = stub(1, 2, 3, 4, 5, 6, 7, 8, 9);

    try std.testing.expect(alignment_captured_rsp != 0);
    try std.testing.expectEqual(@as(usize, 8), alignment_captured_rsp & 0xF);
}
