//! On-stack replacement (OSR) policy and variant table for the two-tier JIT.
//!
//! Baseline loop headers count down in their own frame and call `poll` when the
//! countdown expires. `poll` decides whether that activation is hot enough to
//! deserve an OSR variant (optimized code entered at that loop header), queues
//! one on the tiering worker, and once it is mapped returns its entry address.
//! Baseline code is never patched and never needs to be told about publication:
//! an activation only learns an OSR address from its own `poll`.
//!
//! Variants are keyed by (function, bytecode offset of the `loop` opcode), live
//! until `TieringState.deinit`, and are guarded by `TieringState.queue_mutex`.

const std = @import("std");
const platform = @import("../../platform/platform.zig");
const tiering = @import("tiering.zig");

const TieringState = tiering.TieringState;
const LazyCompiledFunc = tiering.LazyCompiledFunc;

pub const Mode = enum {
    off,
    on,
    /// Testing aid: block the first poll of every loop header until its variant
    /// is compiled, and never promote whole functions, so each activation takes
    /// the transfer deterministically unless it is too deep (`stackAllows`).
    force,
};

/// Per-activation slot in the baseline frame.
pub const Activation = extern struct {
    /// Set by `poll`: loop headers to pass before the next one. Generated code
    /// reloads its countdown register from here.
    countdown: i32,
    /// Polls made by this activation so far.
    polls: u32,
};

pub const never: i32 = std.math.maxInt(i32);

/// Loop headers between polls. Prime, so sampling does not lock onto one level
/// of a loop nest with a regular iteration count.
const poll_interval: i32 = 1021;
/// The same once `max_variants` is reached and only luck, or a phase change,
/// brings the activation back to a covered header.
const exhausted_poll_interval: i32 = 16 * poll_interval;
/// Polls before a variant is requested. The first poll fires at the hotness
/// threshold, so an activation must loop well past it to be worth a compile.
const request_after_polls: u32 = 1;
/// The same once the whole function is queued or promoted: later calls already
/// get optimized code, so only a genuinely long activation benefits.
const request_after_polls_promoted: u32 = 32;
/// Polls at uncovered headers tolerated before compiling another variant; the
/// activation usually returns to the covered header first.
const max_misses: u32 = 8;
const max_variants: usize = 4;

/// Share of the remaining native stack that transfers may use, as a divisor.
const stack_share = 8;

/// The stack this thread last polled on, and the shallowest address it did so at.
threadlocal var stack: platform.StackBounds = .{ .low = 0, .high = 0 };
threadlocal var stack_top: usize = 0;

/// Whether a transfer may take `bytes` of native stack below `sp`.
///
/// A transfer keeps the baseline frame, so it always costs more stack than
/// staying in baseline code. Checking just that this one fits would let the
/// outer activations of a deep recursion use up what the inner ones need for
/// their baseline frames. Instead, confine transfers to the top
/// `1 / stack_share` of the stack below the shallowest poll. A live activation
/// is shallower than anything polled after it transferred, so all live
/// transfers share one such window and together add at most that much. The rest
/// of the stack is below any continuation, whose prologue does not probe it.
fn stackAllows(sp: usize, bytes: usize) bool {
    if (sp < stack.low or sp >= stack.high) {
        stack = platform.threadGetStackBounds() orelse return false;
        stack_top = 0;
        if (sp < stack.low or sp >= stack.high) return false;
    }
    stack_top = @max(stack_top, sp);
    return stack_top - sp + bytes <= (stack_top - stack.low) / stack_share;
}

pub const CompileFn = *const fn (ctx: *anyopaque, local_idx: u32, loop_offset: u32) tiering.TierCompileError!LazyCompiledFunc;

const Variant = struct {
    loop_offset: u32,
    status: enum { queued, ready, failed } = .queued,
    code: ?LazyCompiledFunc = null,
};

const Variants = struct {
    list: std.ArrayListUnmanaged(Variant) = .empty,
    misses: u32 = 0,

    fn find(self: *const Variants, loop_offset: u32) ?*Variant {
        for (self.list.items) |*variant| {
            if (variant.loop_offset == loop_offset) return variant;
        }
        return null;
    }

    fn compiling(self: *const Variants) bool {
        for (self.list.items) |variant| {
            if (variant.status == .queued) return true;
        }
        return false;
    }

    /// Another header's compile keeps this one from being requested.
    fn blocks(self: *const Variants, loop_offset: u32) bool {
        return self.find(loop_offset) == null and self.compiling();
    }
};

pub const Job = struct { local_idx: u32, loop_offset: u32 };

pub const State = struct {
    mode: Mode = .off,
    compile_fn: ?CompileFn = null,
    functions: std.AutoHashMapUnmanaged(u32, Variants) = .empty,
    queue: std.ArrayListUnmanaged(Job) = .empty,
    /// Signalled whenever a variant leaves the `queued` state.
    settled: tiering.EventCond = .{},

    compiled: std.atomic.Value(u32) = .init(0),
    failed: std.atomic.Value(u32) = .init(0),
    transfers: std.atomic.Value(u32) = .init(0),

    pub fn deinit(self: *State, allocator: std.mem.Allocator) void {
        var it = self.functions.valueIterator();
        while (it.next()) |variants| {
            for (variants.list.items) |variant| if (variant.code) |code| tiering.unmapTracked(code);
            variants.list.deinit(allocator);
        }
        self.functions.deinit(allocator);
        self.queue.deinit(allocator);
        self.* = .{};
    }
};

/// Called by baseline code of `local_idx` whose countdown expired at
/// `loop_offset`. Returns the OSR entry to jump to, or 0 to keep running
/// baseline code until `activation.countdown` expires again. `sp` is an address
/// just below the baseline frame.
pub fn poll(ts: *TieringState, local_idx: u32, loop_offset: u32, activation: *Activation, sp: usize) usize {
    const polls = activation.polls;
    activation.* = .{ .countdown = never, .polls = polls +| 1 };

    if (ts.osr.mode == .off) {
        ts.enqueueTier1(local_idx);
        return 0;
    }
    const allocator = ts.allocator orelse return 0;
    const slot_state = ts.noteHotLoop(local_idx);
    const force = ts.osr.mode == .force;
    const request_after: u32 = if (force) 0 else switch (slot_state) {
        .tier1_queued, .tier1_running, .tier1_ready => request_after_polls_promoted,
        else => request_after_polls,
    };

    ts.queue_mutex.lock();
    defer ts.queue_mutex.unlock();
    _ = ts.osr.functions.getOrPutValue(allocator, local_idx, .{}) catch return 0;
    if (force) {
        while (ts.osr.functions.getPtr(local_idx).?.blocks(loop_offset) and !ts.shutting_down.load(.acquire)) {
            ts.osr.settled.wait(&ts.queue_mutex);
        }
    }
    const variants = ts.osr.functions.getPtr(local_idx).?;

    if (variants.find(loop_offset) == null) {
        activation.countdown = poll_interval;
        if (polls < request_after or variants.compiling()) return 0;
        if (!force) {
            if (variants.list.items.len >= max_variants) {
                activation.countdown = exhausted_poll_interval;
                return 0;
            }
            if (variants.list.items.len > 0) {
                variants.misses += 1;
                if (variants.misses < max_misses) return 0;
                variants.misses = 0;
            }
        }
        activation.countdown = never;
        // The frame does not move, so an activation that is too deep stays so.
        if (!stackAllows(sp, 0)) return 0;
        if (!requestLocked(ts, allocator, variants, .{ .local_idx = local_idx, .loop_offset = loop_offset })) return 0;
    }

    while (force and variantStatus(ts, local_idx, loop_offset) == .queued and !ts.shutting_down.load(.acquire)) {
        ts.osr.settled.wait(&ts.queue_mutex);
    }
    // Re-resolve: other functions may have grown the map while unlocked.
    const variant = ts.osr.functions.getPtr(local_idx).?.find(loop_offset).?;
    switch (variant.status) {
        .queued => {
            activation.countdown = poll_interval;
            return 0;
        },
        .failed => return 0,
        .ready => {
            const code = variant.code.?;
            if (!stackAllows(sp, code.stack_bytes)) return 0;
            _ = ts.osr.transfers.fetchAdd(1, .monotonic);
            return @intFromPtr(code.addr);
        },
    }
}

fn variantStatus(ts: *TieringState, local_idx: u32, loop_offset: u32) @FieldType(Variant, "status") {
    return ts.osr.functions.getPtr(local_idx).?.find(loop_offset).?.status;
}

fn requestLocked(ts: *TieringState, allocator: std.mem.Allocator, variants: *Variants, job: Job) bool {
    if (ts.shutting_down.load(.acquire)) return false;
    variants.list.ensureUnusedCapacity(allocator, 1) catch return false;
    ts.osr.queue.append(allocator, job) catch return false;
    if (!ts.wakeWorkerLocked()) {
        _ = ts.osr.queue.pop();
        return false;
    }
    variants.list.appendAssumeCapacity(.{ .loop_offset = job.loop_offset });
    return true;
}

/// Compile one queued variant on the worker thread, without holding any lock.
pub fn runJob(ts: *TieringState, job: Job) void {
    const code: ?LazyCompiledFunc = blk: {
        const ctx = ts.compile_ctx orelse break :blk null;
        const compile = ts.osr.compile_fn orelse break :blk null;
        break :blk compile(ctx, job.local_idx, job.loop_offset) catch null;
    };

    ts.queue_mutex.lock();
    defer ts.queue_mutex.unlock();
    const variant = ts.osr.functions.getPtr(job.local_idx).?.find(job.loop_offset).?;
    variant.code = code;
    variant.status = if (code != null) .ready else .failed;
    _ = (if (code != null) &ts.osr.compiled else &ts.osr.failed).fetchAdd(1, .monotonic);
    ts.osr.settled.wakeAll();
}
