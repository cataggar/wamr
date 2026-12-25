//! Compiler-free JIT code-cache accounting, lazy-JIT slot management, and
//! two-tier (Tier-0 baseline -> Tier-1 background SSA) runtime state.
//!
//! Lives in `Layer.runtime_aot`: communicates with compiler drivers strictly
//! through type-erased function pointers so AOT-only binaries link zero
//! compiler code.

const std = @import("std");
const builtin = @import("builtin");
const platform = @import("../../platform/platform.zig");
const types = @import("../common/types.zig");
const host_trampolines = @import("host_trampolines.zig");
const config = @import("../../config.zig");
pub const osr = @import("osr.zig");

pub const TierCompileError = error{
    OutOfMemory,
    CodeMappingFailed,
    CodeBudgetExceeded,
};

pub const LazyCompiledFunc = struct {
    addr: [*]const u8,
    size: usize,
    /// Native stack an OSR variant takes below the baseline frame it leaves.
    stack_bytes: u32 = 0,

    pub fn contains(self: LazyCompiledFunc, addr: usize) bool {
        return addr -% @intFromPtr(self.addr) < self.size;
    }
};

/// Epoch-based blocking condition variable that sleeps at 0% CPU on Linux
/// (`futex`), macOS (`__ulock_wait`), and Windows (`RtlWaitOnAddress`) with
/// zero lost wakeups and no `std.Io` plumbing.
pub const EventCond = struct {
    seq: std.atomic.Value(u32) = .init(0),

    pub fn wait(self: *EventCond, mutex: *platform.Mutex) void {
        const seen = self.seq.load(.acquire);
        mutex.unlock();
        if (comptime !builtin.single_threaded and builtin.os.tag == .linux) {
            _ = std.os.linux.futex_4arg(
                &self.seq.raw,
                .{ .cmd = .WAIT, .private = true },
                seen,
                null,
            );
        } else if (comptime !builtin.single_threaded and builtin.os.tag == .macos) {
            const flags: std.c.UL = .{ .op = .COMPARE_AND_WAIT, .NO_ERRNO = true };
            _ = std.c.__ulock_wait(flags, &self.seq.raw, seen, 0);
        } else if (comptime !builtin.single_threaded and builtin.os.tag == .windows) {
            var expected = seen;
            _ = std.os.windows.ntdll.RtlWaitOnAddress(&self.seq.raw, &expected, @sizeOf(u32), null);
        } else {
            while (self.seq.load(.acquire) == seen) {
                std.Thread.yield() catch std.atomic.spinLoopHint();
            }
        }
        mutex.lock();
    }

    pub fn wakeOne(self: *EventCond) void {
        _ = self.seq.fetchAdd(1, .release);
        if (comptime !builtin.single_threaded and builtin.os.tag == .linux) {
            _ = std.os.linux.futex_3arg(
                &self.seq.raw,
                .{ .cmd = .WAKE, .private = true },
                1,
            );
        } else if (comptime !builtin.single_threaded and builtin.os.tag == .macos) {
            const flags: std.c.UL = .{ .op = .COMPARE_AND_WAIT, .NO_ERRNO = true, .WAKE_ALL = false };
            _ = std.c.__ulock_wake(flags, &self.seq.raw, 0);
        } else if (comptime !builtin.single_threaded and builtin.os.tag == .windows) {
            std.os.windows.ntdll.RtlWakeAddressSingle(&self.seq.raw);
        }
    }

    pub fn wakeAll(self: *EventCond) void {
        _ = self.seq.fetchAdd(1, .release);
        if (comptime !builtin.single_threaded and builtin.os.tag == .linux) {
            _ = std.os.linux.futex_3arg(
                &self.seq.raw,
                .{ .cmd = .WAKE, .private = true },
                std.math.maxInt(i32),
            );
        } else if (comptime !builtin.single_threaded and builtin.os.tag == .macos) {
            const flags: std.c.UL = .{ .op = .COMPARE_AND_WAIT, .NO_ERRNO = true, .WAKE_ALL = true };
            _ = std.c.__ulock_wake(flags, &self.seq.raw, 0);
        } else if (comptime !builtin.single_threaded and builtin.os.tag == .windows) {
            std.os.windows.ntdll.RtlWakeAddressAll(&self.seq.raw);
        }
    }
};

// ── Thread-Safe Process-Wide Code Cache Accounting ──────────────────────────

pub const JitCodeCache = struct {
    pub var budget_bytes: usize = 0;

    var mutex: platform.Mutex = .init;
    var resident_bytes: usize = 0;
    var mapping_count: usize = 0;

    pub fn residentBytes() usize {
        mutex.lock();
        defer mutex.unlock();
        return resident_bytes;
    }

    pub fn mappingCount() usize {
        mutex.lock();
        defer mutex.unlock();
        return mapping_count;
    }

    pub fn reserve(size: usize) error{CodeBudgetExceeded}!void {
        mutex.lock();
        defer mutex.unlock();
        const budget = @atomicLoad(usize, &budget_bytes, .monotonic);
        if (budget != 0 and resident_bytes +| size > budget) {
            return error.CodeBudgetExceeded;
        }
        resident_bytes +|= size;
        mapping_count += 1;
    }

    pub fn cancelReservation(size: usize) void {
        mutex.lock();
        defer mutex.unlock();
        resident_bytes -|= size;
        if (mapping_count > 0) mapping_count -= 1;
    }

    pub fn register(size: usize) void {
        mutex.lock();
        defer mutex.unlock();
        resident_bytes +|= size;
        mapping_count += 1;
    }

    pub fn unregister(size: usize) void {
        mutex.lock();
        defer mutex.unlock();
        resident_bytes -|= size;
        if (mapping_count > 0) mapping_count -= 1;
    }

    pub fn checkBudget(additional_bytes: usize) error{CodeBudgetExceeded}!void {
        mutex.lock();
        defer mutex.unlock();
        const budget = @atomicLoad(usize, &budget_bytes, .monotonic);
        if (budget == 0) return;
        if (resident_bytes +| additional_bytes > budget) return error.CodeBudgetExceeded;
    }
};

pub fn mapTrackedExecutableCode(code: []const u8) TierCompileError!LazyCompiledFunc {
    try JitCodeCache.reserve(code.len);
    errdefer JitCodeCache.cancelReservation(code.len);

    const mapped = platform.mapExecutableCode(code) orelse return error.CodeMappingFailed;
    return .{ .addr = mapped, .size = code.len };
}

pub fn unmapTracked(code: LazyCompiledFunc) void {
    platform.munmap(@constCast(code.addr), code.size);
    JitCodeCache.unregister(code.size);
}

/// Immutable code shared by thread clones and by separate instances of one
/// loaded core. A code address therefore identifies code, not an instance.
/// The last owner to release the mapping unmaps it.
pub const SharedCodeMapping = struct {
    code: LazyCompiledFunc,
    allocator: std.mem.Allocator,
    references: std.atomic.Value(usize) = std.atomic.Value(usize).init(1),

    pub fn create(allocator: std.mem.Allocator, code: []const u8) TierCompileError!*SharedCodeMapping {
        const mapped = try mapTrackedExecutableCode(code);
        errdefer unmapTracked(mapped);
        return adopt(allocator, mapped);
    }

    pub fn adopt(allocator: std.mem.Allocator, code: LazyCompiledFunc) error{OutOfMemory}!*SharedCodeMapping {
        const self = try allocator.create(SharedCodeMapping);
        self.* = .{ .code = code, .allocator = allocator };
        return self;
    }

    pub fn retain(self: *SharedCodeMapping) void {
        _ = self.references.fetchAdd(1, .acq_rel);
    }

    pub fn release(self: *SharedCodeMapping) void {
        const previous = self.references.fetchSub(1, .acq_rel);
        std.debug.assert(previous > 0);
        if (previous != 1) return;
        unmapTracked(self.code);
        self.allocator.destroy(self);
    }

    pub fn referenceCount(self: *const SharedCodeMapping) usize {
        return self.references.load(.acquire);
    }
};

// ── Legacy Lazy-JIT Spike State (#862/#887/#888/#894) ───────────────────────

const LazySlotStateAtomic = std.atomic.Value(u8);

pub fn LazyJitStateType(comptime RuntimeErr: type) type {
    return struct {
        const Self = @This();

        pub const SlotState = enum(u8) {
            inactive = 0,
            pending = 1,
            compiling = 2,
            ready = 3,
        };

        slot_states: []LazySlotStateAtomic = &.{},
        compiled: []?LazyCompiledFunc = &.{},
        trampoline_pool: ?*host_trampolines.TrampolinePool = null,
        trampolines: []const usize = &.{},
        compile_ctx: ?*anyopaque = null,
        compile_fn: ?*const fn (ctx: *anyopaque, local_idx: u32) RuntimeErr!LazyCompiledFunc = null,

        pub fn slotState(self: *const Self, local_idx: usize) SlotState {
            if (local_idx >= self.slot_states.len) return .inactive;
            return @fromBackingInt(@intCast(self.slot_states[local_idx].load(.acquire)));
        }

        pub fn resolveLocalAddr(self: *Self, local_idx: usize) RuntimeErr!?[*]const u8 {
            if (local_idx >= self.slot_states.len) return null;

            const slot = &self.slot_states[local_idx];
            var spins: u32 = 0;
            while (true) {
                const state: SlotState = @fromBackingInt(@intCast(slot.load(.acquire)));
                switch (state) {
                    .inactive => return null,
                    .ready => {
                        const compiled = self.compiled[local_idx] orelse return error.CodeMappingFailed;
                        return compiled.addr;
                    },
                    .pending => {
                        if (slot.cmpxchgWeak(
                            @backingInt(SlotState.pending),
                            @backingInt(SlotState.compiling),
                            .acquire,
                            .acquire,
                        ) != null) continue;

                        const compile_ctx = self.compile_ctx orelse {
                            slot.store(@backingInt(SlotState.pending), .release);
                            return error.CodeMappingFailed;
                        };
                        const compile_fn = self.compile_fn orelse {
                            slot.store(@backingInt(SlotState.pending), .release);
                            return error.CodeMappingFailed;
                        };
                        const compiled = compile_fn(compile_ctx, @intCast(local_idx)) catch |err| {
                            slot.store(@backingInt(SlotState.pending), .release);
                            return err;
                        };
                        self.compiled[local_idx] = compiled;
                        slot.store(@backingInt(SlotState.ready), .release);
                        return compiled.addr;
                    },
                    .compiling => {
                        if (spins < 1024) {
                            spins += 1;
                            std.atomic.spinLoopHint();
                        } else {
                            spins = 0;
                            std.Thread.yield() catch {};
                        }
                    },
                }
            }
        }

        pub fn free(self: *Self, allocator: std.mem.Allocator) void {
            for (self.compiled) |maybe| {
                if (maybe) |c| {
                    platform.munmap(@constCast(c.addr), c.size);
                    JitCodeCache.unregister(c.size);
                }
            }
            if (self.trampoline_pool) |pool| {
                pool.deinit(allocator);
                allocator.destroy(pool);
            }
            if (self.slot_states.len > 0) allocator.free(self.slot_states);
            if (self.compiled.len > 0) allocator.free(self.compiled);
            if (self.trampolines.len > 0) allocator.free(self.trampolines);
            self.* = .{};
        }
    };
}

// ── Production Two-Tier JIT State Machine (Tier 0 -> Tier 1) ────────────────

pub const TierState = enum(u8) {
    inactive = 0,
    pending = 1,
    tier0_compiling = 2,
    tier0_ready = 3,
    tier1_queued = 4,
    tier1_running = 5,
    tier1_ready = 6,
    failed = 7,
    tier1_failed = 8,
};

pub const TierSlot = struct {
    mutex: platform.Mutex = .init,
    cond: EventCond = .{},
    state: TierState = .inactive,
    /// Lock-free hot-path published entry address (0 while uncompiled/inactive).
    active_addr: std.atomic.Value(usize) = .init(0),
    /// Initial address published in `code_base` (eager Tier-0 or lazy entry stub).
    /// Retained lock-free so pre-promotion `funcref` values always reverse-resolve.
    initial_addr: std.atomic.Value(usize) = .init(0),
    /// Lazily-compiled Tier-0 address, retained lock-free after Tier-1 promotion.
    baseline_addr: std.atomic.Value(usize) = .init(0),
    /// Per-function Tier-0 mapping if compiled lazily outside the main module blob.
    baseline: ?LazyCompiledFunc = null,
    /// Per-function Tier-1 mapping published by the background worker.
    optimized: ?LazyCompiledFunc = null,
    /// Superseded mappings kept mapped until `AotInstance.destroy()`.
    retired: std.ArrayListUnmanaged(LazyCompiledFunc) = .empty,
};

pub const default_tier1_threshold: i32 = 64;

pub const TieringState = struct {
    slots: []TierSlot = &.{},
    hot_counters: []i32 = &.{},
    tier1_threshold: i32 = default_tier1_threshold,
    allocator: ?std.mem.Allocator = null,

    compile_ctx: ?*anyopaque = null,
    compile_tier0_fn: ?*const fn (ctx: *anyopaque, local_idx: u32) TierCompileError!LazyCompiledFunc = null,
    compile_tier1_fn: ?*const fn (ctx: *anyopaque, local_idx: u32) TierCompileError!LazyCompiledFunc = null,
    destroy_ctx_fn: ?*const fn (ctx: *anyopaque) void = null,

    publish_ctx: ?*anyopaque = null,
    publish_fn: ?*const fn (ctx: *anyopaque, local_idx: u32, new_addr: usize) void = null,

    queue_mutex: platform.Mutex = .init,
    queue_cond: EventCond = .{},
    idle_cond: EventCond = .{},
    queue: std.ArrayListUnmanaged(u32) = .empty,
    queue_head: usize = 0,
    in_flight: usize = 0,
    worker_thread: ?std.Thread = null,
    shutting_down: std.atomic.Value(bool) = .init(false),
    osr: osr.State = .{},

    tier0_compiles: std.atomic.Value(u32) = .init(0),
    promotions_completed: std.atomic.Value(u32) = .init(0),
    promotions_failed: std.atomic.Value(u32) = .init(0),

    pub inline fn isActive(self: *const TieringState) bool {
        return self.slots.len > 0;
    }

    pub fn slotState(self: *TieringState, local_idx: usize) TierState {
        if (local_idx >= self.slots.len) return .inactive;
        const slot = &self.slots[local_idx];
        slot.mutex.lock();
        defer slot.mutex.unlock();
        return slot.state;
    }

    pub fn activeAddr(self: *const TieringState, local_idx: usize) usize {
        if (local_idx >= self.slots.len) return 0;
        return self.slots[local_idx].active_addr.load(.acquire);
    }

    /// Lock-free reverse lookup from any native address belonging to a local
    /// function (current active address, initial eager/stub address, or
    /// retired Tier-0 address) back to its `local_idx`.
    /// Acquires NO mutexes, keeping lock order strictly `slot.mutex -> tbl.lock()`.
    pub fn findLocalByAddr(self: *const TieringState, addr: usize) ?u32 {
        if (addr == 0) return null;
        for (self.slots, 0..) |*slot, i| {
            if (slot.active_addr.load(.acquire) == addr or
                slot.baseline_addr.load(.acquire) == addr or
                slot.initial_addr.load(.acquire) == addr)
            {
                return @intCast(i);
            }
        }
        return null;
    }

    pub fn resolveLocalAddr(self: *TieringState, local_idx: usize) TierCompileError!?[*]const u8 {
        if (local_idx >= self.slots.len) return null;
        const slot = &self.slots[local_idx];

        const fast = slot.active_addr.load(.acquire);
        if (fast != 0) return @ptrFromInt(fast);

        slot.mutex.lock();
        while (true) {
            const cur = slot.active_addr.load(.acquire);
            if (cur != 0) {
                slot.mutex.unlock();
                return @ptrFromInt(cur);
            }
            switch (slot.state) {
                .inactive => {
                    slot.mutex.unlock();
                    return null;
                },
                .pending, .failed => {
                    slot.state = .tier0_compiling;
                    slot.mutex.unlock();

                    const ctx = self.compile_ctx orelse {
                        slot.mutex.lock();
                        slot.state = .failed;
                        slot.cond.wakeAll();
                        slot.mutex.unlock();
                        return error.CodeMappingFailed;
                    };
                    const compile_fn = self.compile_tier0_fn orelse {
                        slot.mutex.lock();
                        slot.state = .failed;
                        slot.cond.wakeAll();
                        slot.mutex.unlock();
                        return error.CodeMappingFailed;
                    };

                    const mapped = compile_fn(ctx, @intCast(local_idx)) catch |err| {
                        slot.mutex.lock();
                        slot.state = .pending;
                        slot.cond.wakeAll();
                        slot.mutex.unlock();
                        return err;
                    };

                    const new_addr = @intFromPtr(mapped.addr);
                    // Hold `slot.mutex` across `publish_fn` so a delayed Tier-0
                    // publication can never race or overwrite a Tier-1 publication.
                    slot.mutex.lock();
                    slot.baseline = mapped;
                    slot.baseline_addr.store(new_addr, .release);
                    slot.active_addr.store(new_addr, .release);
                    slot.state = .tier0_ready;
                    if (self.publish_fn) |pfn| {
                        if (self.publish_ctx) |pctx| pfn(pctx, @intCast(local_idx), new_addr);
                    }
                    slot.cond.wakeAll();
                    slot.mutex.unlock();

                    _ = self.tier0_compiles.fetchAdd(1, .monotonic);
                    return mapped.addr;
                },
                .tier0_compiling => {
                    slot.cond.wait(&slot.mutex);
                },
                .tier0_ready, .tier1_queued, .tier1_running, .tier1_ready, .tier1_failed => {
                    const addr = slot.active_addr.load(.acquire);
                    slot.mutex.unlock();
                    if (addr == 0) return error.CodeMappingFailed;
                    return @ptrFromInt(addr);
                },
            }
        }
    }

    pub fn enqueueTier1(self: *TieringState, local_idx: u32) void {
        if (comptime config.unikraft_jit or !types.table_mutex_enabled) return;
        if (local_idx >= self.slots.len) return;
        if (self.compile_tier1_fn == null or self.compile_ctx == null) return;
        if (self.osr.mode == .force) return;
        if (self.shutting_down.load(.acquire)) return;

        if (local_idx < self.hot_counters.len) {
            @atomicStore(i32, &self.hot_counters[local_idx], std.math.maxInt(i32), .monotonic);
        }

        const slot = &self.slots[local_idx];
        slot.mutex.lock();
        if (slot.state != .tier0_ready) {
            slot.mutex.unlock();
            return;
        }
        slot.state = .tier1_queued;
        slot.mutex.unlock();

        const alloc = self.allocator orelse {
            slot.mutex.lock();
            if (slot.state == .tier1_queued) slot.state = .tier1_failed;
            slot.mutex.unlock();
            return;
        };

        self.queue_mutex.lock();
        if (self.shutting_down.load(.acquire)) {
            self.queue_mutex.unlock();
            slot.mutex.lock();
            if (slot.state == .tier1_queued) slot.state = .tier0_ready;
            slot.mutex.unlock();
            return;
        }

        self.queue.append(alloc, local_idx) catch {
            self.queue_mutex.unlock();
            slot.mutex.lock();
            if (slot.state == .tier1_queued) slot.state = .tier1_failed;
            slot.mutex.unlock();
            return;
        };

        if (!self.wakeWorkerLocked()) {
            _ = self.queue.pop();
            self.queue_mutex.unlock();
            slot.mutex.lock();
            if (slot.state == .tier1_queued) slot.state = .tier1_failed;
            slot.mutex.unlock();
            return;
        }
        self.queue_mutex.unlock();
    }

    /// Wake the worker, spawning it for the first job. `queue_mutex` is held.
    pub fn wakeWorkerLocked(self: *TieringState) bool {
        if (self.worker_thread == null) {
            self.worker_thread = std.Thread.spawn(.{}, workerMain, .{self}) catch return false;
        }
        self.queue_cond.wakeOne();
        return true;
    }

    /// Record that an activation of `local_idx` looped past the hotness
    /// threshold: the next call requests Tier-1. Whole-function code cannot help
    /// the current activation, so a function that is never called again is never
    /// compiled as a whole.
    pub fn noteHotLoop(self: *TieringState, local_idx: u32) TierState {
        const slot = &self.slots[local_idx];
        slot.mutex.lock();
        defer slot.mutex.unlock();
        if (slot.state == .tier0_ready) @atomicStore(i32, &self.hot_counters[local_idx], 0, .monotonic);
        return slot.state;
    }

    /// Whether `addr` lies in a baseline mapping of `local_idx` compiled for
    /// this instance outside the module's main code blob.
    pub fn ownsLazyBaseline(self: *TieringState, local_idx: u32, addr: usize) bool {
        const slot = &self.slots[local_idx];
        slot.mutex.lock();
        defer slot.mutex.unlock();
        if (slot.baseline) |code| if (code.contains(addr)) return true;
        for (slot.retired.items) |code| if (code.contains(addr)) return true;
        return false;
    }

    /// Function whose separately mapped lazy, Tier-1 or OSR code holds `addr`.
    pub fn locateCode(self: *TieringState, addr: usize) ?struct { local_idx: u32, offset: usize } {
        for (self.slots, 0..) |*slot, i| {
            slot.mutex.lock();
            defer slot.mutex.unlock();
            for ([_]?LazyCompiledFunc{ slot.optimized, slot.baseline }) |mapping| {
                const code = mapping orelse continue;
                if (code.contains(addr)) return .{ .local_idx = @intCast(i), .offset = addr - @intFromPtr(code.addr) };
            }
            for (slot.retired.items) |code| {
                if (code.contains(addr)) return .{ .local_idx = @intCast(i), .offset = addr - @intFromPtr(code.addr) };
            }
        }
        self.queue_mutex.lock();
        defer self.queue_mutex.unlock();
        var it = self.osr.functions.iterator();
        while (it.next()) |entry| for (entry.value_ptr.list.items) |variant| {
            const code = variant.code orelse continue;
            if (code.contains(addr)) return .{ .local_idx = entry.key_ptr.*, .offset = addr - @intFromPtr(code.addr) };
        };
        return null;
    }

    fn hasQueuedWorkLocked(self: *const TieringState) bool {
        return self.queue_head < self.queue.items.len or self.osr.queue.items.len > 0;
    }

    pub fn waitForIdle(self: *TieringState) void {
        self.queue_mutex.lock();
        defer self.queue_mutex.unlock();
        while (self.hasQueuedWorkLocked() or self.in_flight > 0) {
            if (self.shutting_down.load(.acquire) or self.worker_thread == null) break;
            self.idle_cond.wait(&self.queue_mutex);
        }
    }

    fn workerMain(self: *TieringState) void {
        while (true) {
            self.queue_mutex.lock();
            while (!self.hasQueuedWorkLocked() and !self.shutting_down.load(.acquire)) {
                self.queue_cond.wait(&self.queue_mutex);
            }
            if (self.shutting_down.load(.acquire)) {
                self.idle_cond.wakeAll();
                self.queue_mutex.unlock();
                return;
            }
            self.in_flight += 1;
            // OSR first: an activation is spinning in baseline code right now.
            if (self.osr.queue.items.len > 0) {
                const job = self.osr.queue.orderedRemove(0);
                self.queue_mutex.unlock();
                osr.runJob(self, job);
            } else {
                const local_idx = self.queue.items[self.queue_head];
                self.queue_head += 1;
                if (self.queue_head == self.queue.items.len) {
                    self.queue.items.len = 0;
                    self.queue_head = 0;
                }
                self.queue_mutex.unlock();
                self.runOneTier1Job(local_idx);
            }

            self.queue_mutex.lock();
            self.in_flight -= 1;
            if (self.in_flight == 0 and !self.hasQueuedWorkLocked()) {
                self.idle_cond.wakeAll();
            }
            self.queue_mutex.unlock();
        }
    }

    fn runOneTier1Job(self: *TieringState, local_idx: u32) void {
        if (local_idx >= self.slots.len) return;
        const slot = &self.slots[local_idx];

        slot.mutex.lock();
        if (slot.state != .tier1_queued or self.shutting_down.load(.acquire)) {
            slot.mutex.unlock();
            return;
        }
        slot.state = .tier1_running;
        slot.mutex.unlock();

        const ctx = self.compile_ctx orelse {
            slot.mutex.lock();
            slot.state = .tier1_failed;
            slot.mutex.unlock();
            _ = self.promotions_failed.fetchAdd(1, .monotonic);
            return;
        };
        const compile_fn = self.compile_tier1_fn orelse {
            slot.mutex.lock();
            slot.state = .tier1_failed;
            slot.mutex.unlock();
            _ = self.promotions_failed.fetchAdd(1, .monotonic);
            return;
        };

        const mapped = compile_fn(ctx, local_idx) catch {
            slot.mutex.lock();
            slot.state = .tier1_failed;
            slot.mutex.unlock();
            _ = self.promotions_failed.fetchAdd(1, .monotonic);
            return;
        };

        const new_addr = @intFromPtr(mapped.addr);
        // Hold `slot.mutex` across publication so Tier-0/Tier-1 publications
        // are strictly serialized per function slot.
        slot.mutex.lock();
        if (self.shutting_down.load(.acquire)) {
            slot.mutex.unlock();
            platform.munmap(@constCast(mapped.addr), mapped.size);
            JitCodeCache.unregister(mapped.size);
            return;
        }

        if (slot.baseline) |old_base| {
            if (self.allocator) |alloc| {
                if (slot.retired.append(alloc, old_base)) |_| {
                    slot.baseline = null;
                } else |_| {}
            }
        }
        slot.optimized = mapped;
        slot.active_addr.store(new_addr, .release);
        slot.state = .tier1_ready;
        if (self.publish_fn) |pfn| {
            if (self.publish_ctx) |pctx| pfn(pctx, local_idx, new_addr);
        }
        slot.mutex.unlock();

        _ = self.promotions_completed.fetchAdd(1, .monotonic);
    }

    pub fn deinit(self: *TieringState, fallback_allocator: std.mem.Allocator) void {
        const alloc = self.allocator orelse fallback_allocator;

        self.shutting_down.store(true, .release);
        self.queue_mutex.lock();
        self.queue_cond.wakeAll();
        self.idle_cond.wakeAll();
        self.osr.settled.wakeAll();
        const worker = self.worker_thread;
        self.worker_thread = null;
        self.queue_mutex.unlock();

        if (worker) |t| t.join();

        for (self.slots) |*slot| {
            if (slot.baseline) |c| {
                platform.munmap(@constCast(c.addr), c.size);
                JitCodeCache.unregister(c.size);
            }
            if (slot.optimized) |c| {
                platform.munmap(@constCast(c.addr), c.size);
                JitCodeCache.unregister(c.size);
            }
            for (slot.retired.items) |c| {
                platform.munmap(@constCast(c.addr), c.size);
                JitCodeCache.unregister(c.size);
            }
            slot.retired.deinit(alloc);
        }

        self.osr.deinit(alloc);

        if (self.destroy_ctx_fn) |dfn| {
            if (self.compile_ctx) |ctx| dfn(ctx);
        }

        self.queue.deinit(alloc);
        if (self.slots.len > 0) alloc.free(self.slots);
        if (self.hot_counters.len > 0) alloc.free(self.hot_counters);
        self.* = .{};
    }
};
