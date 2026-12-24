//! Backend-neutral parking for WebAssembly atomic wait/notify.
//!
//! Waiters are keyed by the guest address. The value comparison and queue
//! insertion happen while holding the same bucket lock, which closes the
//! notify-before-enqueue race. Each waiter has a private OS wait word so an
//! exact number of matching waiters can be selected and woken.

const std = @import("std");
const builtin = @import("builtin");
const platform = @import("platform.zig");
const config = @import("config");

const is_linux = builtin.os.tag == .linux;
const is_macos = builtin.os.tag == .macos;
const is_windows = builtin.os.tag == .windows;
const parking_supported = !builtin.single_threaded and (is_linux or is_macos or is_windows);

pub const WaitResult = enum(u32) {
    notified = 0,
    not_equal = 1,
    timed_out = 2,
    cancelled = 3,
    closed = 4,
};

pub const BackendError = error{
    InvalidAddress,
    InvalidArgument,
    Unsupported,
    SystemFailure,
};

const OsWaitResult = enum {
    awakened,
    timed_out,
    spurious,
};

const SpinMutex = struct {
    state: std.atomic.Value(u8) = .init(0),

    fn lock(self: *SpinMutex) void {
        while (self.state.cmpxchgWeak(0, 1, .acquire, .monotonic) != null)
            std.atomic.spinLoopHint();
    }

    fn unlock(self: *SpinMutex) void {
        self.state.store(0, .release);
    }
};

const Outcome = enum(u32) {
    waiting,
    notified,
    cancelled,
    closed,
};

var next_park_slot: std.atomic.Value(u32) = .init(0);
threadlocal var tls_park_slot: u32 = 0;

fn currentParkSlot() usize {
    var slot = tls_park_slot;
    if (slot == 0) {
        slot = next_park_slot.fetchAdd(1, .monotonic) +% 1;
        if (slot == 0) slot = 1;
        tls_park_slot = slot;
    }
    return (slot - 1) & (ParkingLot.park_word_count - 1);
}

/// Stop a thread at the points where another one can overtake it.
const test_hooks = struct {
    var before_drain_sleep: ?*const fn (*ParkingLot) void = null;
    var after_leave: ?*const fn () void = null;
};

const Waiter = struct {
    next: ?*Waiter = null,
    key: usize,
    cancellation: if (config.lib_wasi_threads) ?CancellationEpoch.Ticket else void =
        if (config.lib_wasi_threads) null else {},
    outcome: std.atomic.Value(u32) = .init(@backingInt(Outcome.waiting)),
    park_word: *std.atomic.Value(u32) = undefined,
    park_seq: u32 = 0,
};

const Bucket = struct {
    mutex: SpinMutex = .{},
    head: ?*Waiter = null,
};

/// A reusable, monotonically advancing cancellation source.
///
/// A caller takes a `Ticket` when a task/thread group starts. Cancelling that
/// ticket advances `generation` before the parking-lot sweep. Waiters compare
/// the generation they entered with against the acquire-loaded current value,
/// so a waiter that passed an external guard but reaches the bucket after the
/// sweep still returns `.cancelled`.
///
/// There is deliberately no clear/reset operation. A later task starts from
/// the newly published generation via `begin`. The owner must not reuse the
/// source until every holder of the previous ticket is quiescent. Generation
/// wrap is not permitted: owners discard an exhausted source rather than
/// aliasing a live/stale ticket after 2^32 epochs.
pub const CancellationEpoch = struct {
    generation: std.atomic.Value(u32) = .init(0),

    pub const Ticket = struct {
        source: *CancellationEpoch,
        generation: u32,

        pub fn isCancelled(self: Ticket) bool {
            return self.source.generation.load(.acquire) != self.generation;
        }

        fn eql(a: Ticket, b: Ticket) bool {
            return a.source == b.source and a.generation == b.generation;
        }
    };

    /// Start an epoch. `null` means this source has exhausted its 32-bit
    /// generation space and must be replaced after quiescence.
    pub fn begin(self: *CancellationEpoch) ?Ticket {
        const generation = self.generation.load(.acquire);
        if (generation == std.math.maxInt(u32)) return null;
        return .{ .source = self, .generation = generation };
    }

    /// Publish cancellation for exactly `ticket`. Returns true only for the
    /// first caller that advances this epoch; repeated cancellation is a
    /// no-op. The acq_rel CAS is the release edge observed by waiters'
    /// acquire loads under their bucket lock.
    pub fn publish(ticket: Ticket) bool {
        if (ticket.generation == std.math.maxInt(u32)) return false;
        return ticket.source.generation.cmpxchgStrong(
            ticket.generation,
            ticket.generation + 1,
            .acq_rel,
            .acquire,
        ) == null;
    }
};

/// A keyed parking lot with explicit cancellation and quiescent shutdown.
///
/// `deinit` first prevents new waits, then wakes every queued waiter and
/// waits until all active `wait32`/`wait64` calls have returned. The object
/// may therefore be embedded in another refcounted control block.
///
/// Group cancellation (`cancelAll`) is *level*-triggered: it latches a sticky
/// flag before sweeping the buckets, and every later attempt to park reports
/// `.cancelled` instead of blocking. Waking only the queued waiters would be
/// a check-then-act race — a thread that passes its caller-side "is the group
/// terminating?" guard, then loses the CPU until after the sweep, would
/// enqueue behind it and (with an infinite timeout) never be woken again,
/// because nothing sweeps a second time once every sibling has stopped.
pub const ParkingLot = struct {
    const bucket_count = 64;
    const park_word_count = 256;
    const closing_bit: u32 = 1 << 31;
    const active_mask: u32 = closing_bit - 1;

    buckets: [bucket_count]Bucket = @splat(.{}),
    park_words: [park_word_count]std.atomic.Value(u32) = @splat(.init(0)),
    lifecycle: std.atomic.Value(u32) = .init(0),
    /// Latched by `cancelAll`. Kept out of `lifecycle` so the active-count
    /// and closing protocol `enter`/`leave`/`deinit` rely on is untouched.
    cancelled: std.atomic.Value(u32) = .init(0),

    pub fn init() ParkingLot {
        return .{};
    }

    pub fn wait32(
        self: *ParkingLot,
        address: *align(@alignOf(u32)) const u32,
        expected: u32,
        timeout_ns: i64,
    ) BackendError!WaitResult {
        if (comptime parking_supported) {
            return self.waitValue(u32, address, expected, timeout_ns, null);
        } else {
            return error.Unsupported;
        }
    }

    pub fn wait32Cancellable(
        self: *ParkingLot,
        address: *align(@alignOf(u32)) const u32,
        expected: u32,
        timeout_ns: i64,
        cancellation: ?CancellationEpoch.Ticket,
    ) BackendError!WaitResult {
        if (comptime parking_supported and config.lib_wasi_threads) {
            return self.waitValue(u32, address, expected, timeout_ns, cancellation);
        } else {
            return self.wait32(address, expected, timeout_ns);
        }
    }

    pub fn wait64(
        self: *ParkingLot,
        address: *align(@alignOf(u64)) const u64,
        expected: u64,
        timeout_ns: i64,
    ) BackendError!WaitResult {
        if (comptime parking_supported and @bitSizeOf(usize) >= 64) {
            return self.waitValue(u64, address, expected, timeout_ns, null);
        } else {
            return error.Unsupported;
        }
    }

    pub fn wait64Cancellable(
        self: *ParkingLot,
        address: *align(@alignOf(u64)) const u64,
        expected: u64,
        timeout_ns: i64,
        cancellation: ?CancellationEpoch.Ticket,
    ) BackendError!WaitResult {
        if (comptime parking_supported and
            @bitSizeOf(usize) >= 64 and
            config.lib_wasi_threads)
        {
            return self.waitValue(u64, address, expected, timeout_ns, cancellation);
        } else {
            return self.wait64(address, expected, timeout_ns);
        }
    }

    fn waitValue(
        self: *ParkingLot,
        comptime T: type,
        address: *align(@alignOf(T)) const T,
        expected: T,
        timeout_ns: i64,
        cancellation: ?CancellationEpoch.Ticket,
    ) BackendError!WaitResult {
        if (!self.enter()) return .closed;
        defer self.leave();

        const key = @intFromPtr(address);
        const bucket = self.bucketFor(key);
        var waiter = if (comptime config.lib_wasi_threads)
            Waiter{ .key = key, .cancellation = cancellation }
        else
            Waiter{ .key = key };

        bucket.mutex.lock();
        if (self.lifecycle.load(.acquire) & closing_bit != 0) {
            bucket.mutex.unlock();
            return .closed;
        }
        if (@atomicLoad(T, address, .seq_cst) != expected) {
            bucket.mutex.unlock();
            return .not_equal;
        }
        if (timeout_ns == 0) {
            bucket.mutex.unlock();
            return .timed_out;
        }
        // Checked under the same bucket lock the sweep takes, and only on the
        // path that would actually block: whichever of the two acquires the
        // lock first, the waiter is either seen by the sweep or observes the
        // latch here. Non-blocking outcomes above are unaffected.
        if (self.cancelled.load(.acquire) != 0) {
            bucket.mutex.unlock();
            return .cancelled;
        }
        if (comptime config.lib_wasi_threads) {
            if (cancellation != null and cancellation.?.isCancelled()) {
                bucket.mutex.unlock();
                return .cancelled;
            }
        }
        const pw = &self.park_words[currentParkSlot()];
        const seq = pw.fetchAdd(1, .acq_rel) +% 1;
        waiter.park_word = pw;
        waiter.park_seq = seq;
        waiter.next = bucket.head;
        bucket.head = &waiter;
        bucket.mutex.unlock();

        var deadline_ns: ?u64 = null;
        while (true) {
            const cur_seq = pw.load(.acquire);
            const pre_outcome: Outcome = @fromBackingInt(@intCast(waiter.outcome.load(.acquire)));
            if (pre_outcome != .waiting) {
                return outcomeToResult(pre_outcome);
            }

            const remaining_ns: ?u64 = if (timeout_ns < 0)
                null
            else if (deadline_ns) |deadline| remaining: {
                const now = monotonicNowNs();
                if (now >= deadline) {
                    return self.finishTimedOut(bucket, &waiter);
                }
                break :remaining deadline - now;
            } else @intCast(timeout_ns);

            const os_result = osWait(
                &pw.raw,
                cur_seq,
                remaining_ns,
            ) catch |err| {
                bucket.mutex.lock();
                const final_outcome: Outcome = @fromBackingInt(@intCast(waiter.outcome.load(.acquire)));
                if (final_outcome != .waiting) {
                    bucket.mutex.unlock();
                    return outcomeToResult(final_outcome);
                }
                self.removeLocked(bucket, &waiter);
                waiter.outcome.store(@backingInt(Outcome.cancelled), .release);
                bucket.mutex.unlock();
                return err;
            };
            const outcome: Outcome = @fromBackingInt(@intCast(waiter.outcome.load(.acquire)));
            if (outcome != .waiting) {
                if (comptime builtin.cpu.arch == .aarch64) {
                    if (outcome == .notified and next_park_slot.load(.monotonic) <= 2) {
                        var pause: u32 = 0;
                        while (pause < 24) : (pause += 1) {
                            asm volatile ("isb" ::: .{ .memory = true });
                        }
                    }
                }
                return outcomeToResult(outcome);
            }
            switch (os_result) {
                .awakened, .spurious => {
                    if (timeout_ns > 0 and deadline_ns == null) {
                        deadline_ns = std.math.add(u64, monotonicNowNs(), @intCast(timeout_ns)) catch
                            std.math.maxInt(u64);
                    }
                    continue;
                },
                .timed_out => {
                    if (deadline_ns) |deadline| {
                        if (monotonicNowNs() < deadline) continue;
                    }
                    return self.finishTimedOut(bucket, &waiter);
                },
            }
        }
    }

    fn finishTimedOut(self: *ParkingLot, bucket: *Bucket, waiter: *Waiter) WaitResult {
        bucket.mutex.lock();
        const outcome: Outcome = @fromBackingInt(@intCast(waiter.outcome.load(.acquire)));
        if (outcome != .waiting) {
            bucket.mutex.unlock();
            return outcomeToResult(outcome);
        }

        self.removeLocked(bucket, waiter);
        waiter.outcome.store(@backingInt(Outcome.cancelled), .release);
        bucket.mutex.unlock();
        return .timed_out;
    }

    fn removeLocked(self: *ParkingLot, bucket: *Bucket, waiter: *Waiter) void {
        _ = self;
        var link = &bucket.head;
        while (link.*) |candidate| {
            if (candidate == waiter) {
                link.* = candidate.next;
                return;
            }
            link = &candidate.next;
        }
    }

    /// Wake up to `count` waiters at exactly `address`.
    pub fn notify(self: *ParkingLot, address: *const anyopaque, count: u32) BackendError!u32 {
        if (comptime parking_supported) {
            if (count == 0) return 0;
            return self.wakeKey(@intFromPtr(address), count, .notified);
        } else {
            return error.Unsupported;
        }
    }

    /// Cancel every waiter at exactly `address`.
    pub fn cancel(self: *ParkingLot, address: *const anyopaque) BackendError!u32 {
        if (comptime parking_supported) {
            return self.wakeKey(@intFromPtr(address), std.math.maxInt(u32), .cancelled);
        } else {
            return error.Unsupported;
        }
    }

    /// Cancel all waiters and latch the lot as cancelled. This is the
    /// group-cancellation primitive: after it returns, no thread can park
    /// here again, so callers need not re-sweep to catch late arrivals.
    ///
    /// The latch is published *before* the sweep. A parking thread reads it
    /// while holding the bucket lock, so it either enqueued before this
    /// bucket was swept (and is woken below) or observes the latch and
    /// refuses to park.
    pub fn cancelAll(self: *ParkingLot) BackendError!u32 {
        if (comptime !parking_supported) {
            return error.Unsupported;
        }
        self.cancelled.store(1, .release);
        var total: u32 = 0;
        for (0..bucket_count) |i| {
            const bucket = &self.buckets[i];
            while (true) {
                var wake_words: [64]*std.atomic.Value(u32) = undefined;
                var batch_len: usize = 0;
                bucket.mutex.lock();
                while (bucket.head) |w| {
                    if (batch_len == wake_words.len) break;
                    const next_w = w.next;
                    const pw = w.park_word;
                    bucket.head = next_w;
                    w.next = null;
                    w.outcome.store(@backingInt(Outcome.cancelled), .release);
                    _ = pw.fetchAdd(1, .acq_rel);
                    wake_words[batch_len] = pw;
                    batch_len += 1;
                    total +|= 1;
                }
                const more = bucket.head != null;
                bucket.mutex.unlock();
                try wakeParkWords(wake_words[0..batch_len]);
                if (!more) break;
            }
        }
        return total;
    }

    /// Clear the sticky `cancelled` flag after an interrupted run finishes so a
    /// long-lived host instance (e.g. `wamr serve`) can serve subsequent requests.
    pub fn resetCancel(self: *ParkingLot) void {
        self.cancelled.store(0, .release);
    }

    /// Cancel waiters that entered under exactly `ticket`.
    ///
    /// Publication precedes the sweep. Under each bucket lock a waiter either
    /// queued before that bucket was swept and is removed below, or queued
    /// later and observes the advanced generation in `waitValue`. Waiters
    /// belonging to other task groups are left untouched.
    pub fn cancelEpoch(
        self: *ParkingLot,
        ticket: CancellationEpoch.Ticket,
    ) BackendError!u32 {
        if (comptime !parking_supported or !config.lib_wasi_threads) {
            return error.Unsupported;
        } else {
            _ = CancellationEpoch.publish(ticket);
            var total: u32 = 0;
            for (0..bucket_count) |i| {
                const bucket = &self.buckets[i];
                while (true) {
                    var wake_words: [64]*std.atomic.Value(u32) = undefined;
                    var batch_len: usize = 0;
                    bucket.mutex.lock();
                    var link = &bucket.head;
                    while (link.*) |waiter| {
                        if (batch_len == wake_words.len) break;
                        const matches = if (waiter.cancellation) |candidate|
                            CancellationEpoch.Ticket.eql(candidate, ticket)
                        else
                            false;
                        if (!matches) {
                            link = &waiter.next;
                            continue;
                        }
                        const next_w = waiter.next;
                        const pw = waiter.park_word;
                        link.* = next_w;
                        waiter.next = null;
                        waiter.outcome.store(@backingInt(Outcome.cancelled), .release);
                        _ = pw.fetchAdd(1, .acq_rel);
                        wake_words[batch_len] = pw;
                        batch_len += 1;
                        total +|= 1;
                    }
                    const more = batch_len == wake_words.len;
                    bucket.mutex.unlock();
                    try wakeParkWords(wake_words[0..batch_len]);
                    if (!more) break;
                }
            }
            return total;
        }
    }

    fn wakeKey(self: *ParkingLot, key: usize, count: u32, outcome: Outcome) BackendError!u32 {
        const bucket = self.bucketFor(key);
        var woken: u32 = 0;

        while (woken < count) {
            var wake_words: [64]*std.atomic.Value(u32) = undefined;
            var batch_len: usize = 0;
            bucket.mutex.lock();
            var link = &bucket.head;
            while (link.*) |waiter| {
                if (woken >= count or batch_len == wake_words.len) break;
                if (waiter.key != key) {
                    link = &waiter.next;
                    continue;
                }
                const next_w = waiter.next;
                const pw = waiter.park_word;
                link.* = next_w;
                waiter.next = null;
                waiter.outcome.store(@backingInt(outcome), .release);
                _ = pw.fetchAdd(1, .acq_rel);
                wake_words[batch_len] = pw;
                batch_len += 1;
                woken += 1;
            }
            const more = woken < count and batch_len == wake_words.len;
            bucket.mutex.unlock();

            try wakeParkWords(wake_words[0..batch_len]);
            if (!more) break;
        }
        return woken;
    }

    /// True once `cancelAll` has latched this lot. Diagnostics and tests.
    pub fn isCancelled(self: *const ParkingLot) bool {
        return self.cancelled.load(.acquire) != 0;
    }

    /// Number of currently queued waiters for a key. Intended for
    /// diagnostics and deterministic native tests.
    pub fn waiterCount(self: *ParkingLot, address: *const anyopaque) u32 {
        if (comptime !parking_supported) {
            return 0;
        }
        const key = @intFromPtr(address);
        const bucket = self.bucketFor(key);
        bucket.mutex.lock();
        defer bucket.mutex.unlock();

        var count: u32 = 0;
        var waiter = bucket.head;
        while (waiter) |w| : (waiter = w.next) {
            if (w.key == key) count += 1;
        }
        return count;
    }

    /// Wake all waiters and wait for their stack-allocated queue nodes to
    /// leave the parking lot.
    pub fn deinit(self: *ParkingLot) void {
        if (comptime !parking_supported) {
            return;
        }
        _ = self.lifecycle.fetchOr(closing_bit, .acq_rel);
        self.closeAll();

        while (true) {
            // One read for the test and for the sleep: the last waiter wakes
            // the word once, so a newer value must not be slept on unchecked.
            const observed = self.lifecycle.load(.acquire);
            if (observed & active_mask == 0) break;
            if (comptime builtin.is_test) if (test_hooks.before_drain_sleep) |hook| hook(self);
            _ = osWait(&self.lifecycle.raw, observed, null) catch |err| switch (err) {
                error.InvalidAddress,
                error.InvalidArgument,
                error.Unsupported,
                error.SystemFailure,
                => platform.usleep(100),
            };
        }
    }

    fn closeAll(self: *ParkingLot) void {
        for (0..bucket_count) |i| {
            const bucket = &self.buckets[i];
            while (true) {
                var wake_words: [64]*std.atomic.Value(u32) = undefined;
                var batch_len: usize = 0;
                bucket.mutex.lock();
                while (bucket.head) |w| {
                    if (batch_len == wake_words.len) break;
                    const next_w = w.next;
                    const pw = w.park_word;
                    bucket.head = next_w;
                    w.next = null;
                    w.outcome.store(@backingInt(Outcome.closed), .release);
                    _ = pw.fetchAdd(1, .acq_rel);
                    wake_words[batch_len] = pw;
                    batch_len += 1;
                }
                const more = bucket.head != null;
                bucket.mutex.unlock();
                wakeParkWords(wake_words[0..batch_len]) catch |err| switch (err) {
                    error.InvalidAddress,
                    error.InvalidArgument,
                    error.Unsupported,
                    error.SystemFailure,
                    => {},
                };
                if (!more) break;
            }
        }
    }

    fn enter(self: *ParkingLot) bool {
        var state = self.lifecycle.load(.acquire);
        while (true) {
            if (state & closing_bit != 0) return false;
            if (state & active_mask == active_mask) return false;
            state = self.lifecycle.cmpxchgWeak(
                state,
                state + 1,
                .acquire,
                .monotonic,
            ) orelse return true;
        }
    }

    /// Once the count is given up, `deinit` may return and the owner may free
    /// the lot. The wake only names its address, which every OS accepts for
    /// memory that is gone.
    fn leave(self: *ParkingLot) void {
        const old = self.lifecycle.fetchSub(1, .release);
        if (comptime builtin.is_test) if (test_hooks.after_leave) |hook| hook();
        if (old == closing_bit | 1) {
            osWakeAll(&self.lifecycle.raw) catch |err| switch (err) {
                error.InvalidAddress,
                error.InvalidArgument,
                error.Unsupported,
                error.SystemFailure,
                => {},
            };
        }
    }

    fn bucketFor(self: *ParkingLot, key: usize) *Bucket {
        const multiplier: usize = @truncate(0x9E3779B97F4A7C15);
        const hash = key *% multiplier;
        const shift = @bitSizeOf(usize) - @ctz(@as(usize, bucket_count));
        return &self.buckets[hash >> shift];
    }
};

fn outcomeToResult(outcome: Outcome) WaitResult {
    return switch (outcome) {
        .waiting => unreachable,
        .notified => .notified,
        .cancelled => .cancelled,
        .closed => .closed,
    };
}

fn monotonicNowNs() u64 {
    return std.math.mul(u64, platform.timeGetBootUs(), std.time.ns_per_us) catch
        std.math.maxInt(u64);
}

/// Threads share a word once more than `park_word_count` of them have waited.
/// Waking a single sleeper could then pick one that was not notified.
fn wakeParkWords(words: []const *std.atomic.Value(u32)) BackendError!void {
    var first_err: ?BackendError = null;
    for (words) |pw| {
        osWakeAll(&pw.raw) catch |err| {
            if (first_err == null) first_err = err;
        };
    }
    if (first_err) |err| return err;
}

fn osWait(word: *const u32, expected: u32, timeout_ns: ?u64) BackendError!OsWaitResult {
    if (comptime is_linux) return linuxWait(word, expected, timeout_ns);
    if (comptime is_macos) return macosWait(word, expected, timeout_ns);
    if (comptime is_windows) return windowsWait(word, expected, timeout_ns);
    return error.Unsupported;
}

fn osWakeAll(word: *const u32) BackendError!void {
    if (comptime is_linux) return linuxWakeAll(word);
    if (comptime is_macos) return macosWakeAll(word);
    if (comptime is_windows) {
        std.os.windows.ntdll.RtlWakeAddressAll(word);
        return;
    }
    return error.Unsupported;
}

fn linuxWait(word: *const u32, expected: u32, timeout_ns: ?u64) BackendError!OsWaitResult {
    if (!is_linux) unreachable;
    const linux = std.os.linux;
    var ts_buffer: linux.timespec = undefined;
    const ts: ?*linux.timespec = if (timeout_ns) |ns| ts: {
        if (ns == 0) return .timed_out;
        ts_buffer = .{
            .sec = @intCast(ns / std.time.ns_per_s),
            .nsec = @intCast(ns % std.time.ns_per_s),
        };
        break :ts &ts_buffer;
    } else null;
    const rc = linux.futex_4arg(word, .{ .cmd = .WAIT, .private = true }, expected, ts);
    return mapLinuxWaitErrno(linux.errno(rc));
}

fn mapLinuxWaitErrno(err: std.os.linux.E) BackendError!OsWaitResult {
    return switch (err) {
        .SUCCESS => .awakened,
        .AGAIN, .INTR => .spurious,
        .TIMEDOUT => .timed_out,
        .FAULT => error.InvalidAddress,
        .INVAL => error.InvalidArgument,
        .NOSYS => error.Unsupported,
        else => error.SystemFailure,
    };
}

fn linuxWakeAll(word: *const u32) BackendError!void {
    if (!is_linux) unreachable;
    const linux = std.os.linux;
    const rc = linux.futex_3arg(word, .{ .cmd = .WAKE, .private = true }, std.math.maxInt(i32));
    switch (linux.errno(rc)) {
        .SUCCESS => {},
        .FAULT => return error.InvalidAddress,
        .INVAL => return error.InvalidArgument,
        .NOSYS => return error.Unsupported,
        else => return error.SystemFailure,
    }
}

fn macosWait(word: *const u32, expected: u32, timeout_ns: ?u64) BackendError!OsWaitResult {
    if (!is_macos) unreachable;
    const flags: std.c.UL = .{ .op = .COMPARE_AND_WAIT, .NO_ERRNO = true };
    const timeout_us: u32 = if (timeout_ns) |ns|
        @intCast(@min(
            @max(@as(u64, 1), (ns +| (std.time.ns_per_us - 1)) / std.time.ns_per_us),
            std.math.maxInt(u32),
        ))
    else
        0;
    const status = std.c.__ulock_wait(flags, word, expected, timeout_us);
    if (status >= 0) return .awakened;
    return mapDarwinWaitErrno(@fromBackingInt(@intCast(-status)));
}

fn mapDarwinWaitErrno(err: std.c.E) BackendError!OsWaitResult {
    return switch (err) {
        .INTR, .CANCELED, .FAULT => .spurious,
        .TIMEDOUT => .timed_out,
        .INVAL => error.InvalidArgument,
        .NOSYS => error.Unsupported,
        else => error.SystemFailure,
    };
}

fn macosWakeAll(word: *const u32) BackendError!void {
    if (!is_macos) unreachable;
    const flags: std.c.UL = .{
        .op = .COMPARE_AND_WAIT,
        .NO_ERRNO = true,
        .WAKE_ALL = true,
    };
    while (true) {
        const status = std.c.__ulock_wake(flags, word, 0);
        if (status >= 0) return;
        switch (@as(std.c.E, @fromBackingInt(@intCast(-status)))) {
            .INTR, .CANCELED => continue,
            .NOENT => return,
            .FAULT => return error.InvalidAddress,
            .INVAL => return error.InvalidArgument,
            .NOSYS => return error.Unsupported,
            else => return error.SystemFailure,
        }
    }
}

fn windowsWait(word: *const u32, expected: u32, timeout_ns: ?u64) BackendError!OsWaitResult {
    if (!is_windows) unreachable;
    const windows = std.os.windows;
    var expected_copy = expected;
    var timeout: windows.LARGE_INTEGER = undefined;
    const timeout_ptr: ?*const windows.LARGE_INTEGER = if (timeout_ns) |ns| timeout: {
        if (ns == 0) return .timed_out;
        const ticks = @min(
            (ns +| 99) / 100,
            @as(u64, @intCast(std.math.maxInt(i64))),
        );
        timeout = -@as(i64, @intCast(@max(ticks, 1)));
        break :timeout &timeout;
    } else null;
    const status = windows.ntdll.RtlWaitOnAddress(
        word,
        &expected_copy,
        @sizeOf(u32),
        timeout_ptr,
    );
    return mapWindowsWaitStatus(status);
}

fn mapWindowsWaitStatus(status: std.os.windows.NTSTATUS) BackendError!OsWaitResult {
    return switch (status) {
        .SUCCESS => .awakened,
        .TIMEOUT => .timed_out,
        .ALERTED, .USER_APC => .spurious,
        .ACCESS_VIOLATION => error.InvalidAddress,
        .INVALID_PARAMETER => error.InvalidArgument,
        .NOT_IMPLEMENTED => error.Unsupported,
        else => error.SystemFailure,
    };
}

const WaitThreadCtx = struct {
    lot: *ParkingLot,
    word32: ?*align(4) u32 = null,
    word64: ?*align(8) u64 = null,
    expected32: u32 = 7,
    expected64: u64 = 11,
    result: *WaitResult,
};

fn waitThread(ctx: WaitThreadCtx) void {
    ctx.result.* = if (ctx.word32) |word|
        ctx.lot.wait32(word, ctx.expected32, -1) catch |err| switch (err) {
            error.InvalidAddress,
            error.InvalidArgument,
            error.Unsupported,
            error.SystemFailure,
            => .closed,
        }
    else
        ctx.lot.wait64(ctx.word64.?, ctx.expected64, -1) catch |err| switch (err) {
            error.InvalidAddress,
            error.InvalidArgument,
            error.Unsupported,
            error.SystemFailure,
            => .closed,
        };
}

fn waitUntilQueued(lot: *ParkingLot, address: *const anyopaque, count: u32) !void {
    const deadline = monotonicNowNs() +| (2 * std.time.ns_per_s);
    while (lot.waiterCount(address) != count) {
        if (monotonicNowNs() >= deadline) return error.TestExpectedEqual;
        platform.usleep(50);
    }
}

/// Drives one `wait32(-1)` on its own thread and reports when it returned.
/// The infinite timeout is the point of these tests: only cancellation can
/// end the wait, so a regression would block forever. `awaitFinished` gives
/// the harness a bounded escape hatch that turns that into a test failure
/// instead of a hung CI job.
const LateWaiterCtx = struct {
    lot: *ParkingLot,
    word: *align(4) u32,
    expected: u32 = 7,
    /// Set once this thread has read its (still negative) guard.
    guard_passed: std.atomic.Value(bool) = .init(false),
    /// Released by the harness once the sweep it must lose to is done.
    release: *std.atomic.Value(bool),
    guard_was_clear: bool = false,
    result: WaitResult = .not_equal,
    finished: std.atomic.Value(bool) = .init(false),

    fn run(self: *LateWaiterCtx) void {
        // Stand in for the caller-side "is the group terminating?" guard in
        // the interpreter and AOT `memory.atomic.wait` paths: read here,
        // before the harness cancels, so this thread commits to parking on
        // a stale answer.
        self.guard_was_clear = !self.lot.isCancelled();
        self.guard_passed.store(true, .release);
        while (!self.release.load(.acquire)) std.atomic.spinLoopHint();
        self.result = self.lot.wait32(self.word, self.expected, -1) catch .closed;
        self.finished.store(true, .release);
    }

    fn awaitGuard(self: *LateWaiterCtx) void {
        while (!self.guard_passed.load(.acquire)) std.atomic.spinLoopHint();
    }

    fn awaitFinished(self: *LateWaiterCtx, timeout_ns: u64) bool {
        const deadline = monotonicNowNs() +| timeout_ns;
        while (!self.finished.load(.acquire)) {
            if (monotonicNowNs() >= deadline) return false;
            platform.usleep(200);
        }
        return true;
    }
};

test "ParkingLot: a wait that loses the race with cancelAll is still cancelled" {
    if (comptime !parking_supported) return error.SkipZigTest;
    var lot = ParkingLot.init();
    defer lot.deinit();
    var word: u32 align(4) = 7;
    var release = std.atomic.Value(bool).init(false);
    var ctx = LateWaiterCtx{ .lot = &lot, .word = &word, .release = &release };

    const thread = try std.Thread.spawn(.{}, LateWaiterCtx.run, .{&ctx});
    // Force the reported interleaving: the waiter has already passed its
    // guard, then the last sibling sweeps an empty queue and exits, and only
    // afterwards does the waiter try to park.
    ctx.awaitGuard();
    try std.testing.expectEqual(@as(u32, 0), try lot.cancelAll());
    release.store(true, .release);

    const finished = ctx.awaitFinished(5 * std.time.ns_per_s);
    if (!finished) {
        // Edge-triggered regression: the waiter is queued and only another
        // sweep can free it. Release it so the test fails instead of hanging.
        _ = lot.cancelAll() catch {};
    }
    thread.join();
    try std.testing.expect(ctx.guard_was_clear);
    try std.testing.expect(finished);
    try std.testing.expectEqual(WaitResult.cancelled, ctx.result);
}

/// Run one infinite-timeout wait on a helper thread and require it to come
/// back cancelled. Never blocks the test thread: if the wait parks anyway
/// (the pre-fix behaviour) the helper is released by a second sweep and the
/// assertion fails, so a regression cannot hang CI.
fn expectCancelledWait(lot: *ParkingLot, word: *align(4) u32, expected: u32) !void {
    var release = std.atomic.Value(bool).init(true);
    var ctx = LateWaiterCtx{ .lot = lot, .word = word, .release = &release };
    ctx.expected = expected;
    const thread = try std.Thread.spawn(.{}, LateWaiterCtx.run, .{&ctx});
    const finished = ctx.awaitFinished(5 * std.time.ns_per_s);
    if (!finished) _ = lot.cancelAll() catch {};
    thread.join();
    try std.testing.expect(finished);
    try std.testing.expectEqual(WaitResult.cancelled, ctx.result);
}

test "ParkingLot: cancellation latches so later waits never park" {
    if (comptime !parking_supported) return error.SkipZigTest;
    var lot = ParkingLot.init();
    defer lot.deinit();
    var word: u32 align(4) = 7;

    try std.testing.expect(!lot.isCancelled());
    _ = try lot.cancelAll();
    try std.testing.expect(lot.isCancelled());

    // Infinite timeout after the sweep: only the level-triggered latch can
    // end these waits.
    try expectCancelledWait(&lot, &word, 7);
    try expectCancelledWait(&lot, &word, 7);
    try std.testing.expectEqual(@as(u32, 0), lot.waiterCount(&word));

    // Non-blocking results still take precedence: a cancelled lot does not
    // rewrite a value mismatch or a zero timeout, so neither can block.
    try std.testing.expectEqual(WaitResult.not_equal, try lot.wait32(&word, 9, -1));
    try std.testing.expectEqual(WaitResult.timed_out, try lot.wait32(&word, 7, 0));
}

test "ParkingLot: a 64-bit wait entered after cancellation is cancelled too" {
    if (comptime !parking_supported or @bitSizeOf(usize) < 64)
        return error.SkipZigTest;
    var lot = ParkingLot.init();
    defer lot.deinit();
    var word: u64 align(8) = 11;

    _ = try lot.cancelAll();

    var release = std.atomic.Value(bool).init(true);
    var ctx = Wait64Ctx{ .lot = &lot, .word = &word, .release = &release };
    const thread = try std.Thread.spawn(.{}, Wait64Ctx.run, .{&ctx});
    const finished = ctx.awaitFinished(5 * std.time.ns_per_s);
    if (!finished) _ = lot.cancelAll() catch {};
    thread.join();
    try std.testing.expect(finished);
    try std.testing.expectEqual(WaitResult.cancelled, ctx.result);
}

const EpochWaiterCtx = struct {
    lot: *ParkingLot,
    word: *align(4) u32,
    ticket: CancellationEpoch.Ticket,
    release: *std.atomic.Value(bool),
    guard_passed: std.atomic.Value(bool) = .init(false),
    guard_was_clear: bool = false,
    result: WaitResult = .not_equal,
    finished: std.atomic.Value(bool) = .init(false),

    fn run(self: *EpochWaiterCtx) void {
        self.guard_was_clear = !self.ticket.isCancelled();
        self.guard_passed.store(true, .release);
        while (!self.release.load(.acquire)) std.atomic.spinLoopHint();
        self.result = self.lot.wait32Cancellable(
            self.word,
            self.word.*,
            -1,
            self.ticket,
        ) catch .closed;
        self.finished.store(true, .release);
    }

    fn awaitGuard(self: *EpochWaiterCtx) void {
        while (!self.guard_passed.load(.acquire)) std.atomic.spinLoopHint();
    }

    fn awaitFinished(self: *EpochWaiterCtx, timeout_ns: u64) bool {
        const deadline = monotonicNowNs() +| timeout_ns;
        while (!self.finished.load(.acquire)) {
            if (monotonicNowNs() >= deadline) return false;
            platform.usleep(200);
        }
        return true;
    }
};

test "ParkingLot: epoch cancellation closes the guard-to-park race" {
    if (comptime !parking_supported or !config.lib_wasi_threads)
        return error.SkipZigTest;
    var lot = ParkingLot.init();
    defer lot.deinit();
    var epoch = CancellationEpoch{};
    const ticket = epoch.begin().?;
    var word: u32 align(4) = 7;
    var release = std.atomic.Value(bool).init(false);
    var ctx = EpochWaiterCtx{
        .lot = &lot,
        .word = &word,
        .ticket = ticket,
        .release = &release,
    };

    const thread = try std.Thread.spawn(.{}, EpochWaiterCtx.run, .{&ctx});
    ctx.awaitGuard();
    try std.testing.expectEqual(@as(u32, 0), try lot.cancelEpoch(ticket));
    release.store(true, .release);

    const finished = ctx.awaitFinished(5 * std.time.ns_per_s);
    if (!finished) _ = lot.cancelAll() catch {};
    thread.join();
    try std.testing.expect(ctx.guard_was_clear);
    try std.testing.expect(finished);
    try std.testing.expectEqual(WaitResult.cancelled, ctx.result);
}

test "ParkingLot: a new epoch parks normally after cancellation" {
    if (comptime !parking_supported or !config.lib_wasi_threads)
        return error.SkipZigTest;
    var lot = ParkingLot.init();
    defer lot.deinit();
    var epoch = CancellationEpoch{};
    const cancelled_ticket = epoch.begin().?;
    _ = try lot.cancelEpoch(cancelled_ticket);
    const next_ticket = epoch.begin().?;
    try std.testing.expect(!next_ticket.isCancelled());

    var word: u32 align(4) = 7;
    var release = std.atomic.Value(bool).init(true);
    var ctx = EpochWaiterCtx{
        .lot = &lot,
        .word = &word,
        .ticket = next_ticket,
        .release = &release,
    };
    const thread = try std.Thread.spawn(.{}, EpochWaiterCtx.run, .{&ctx});
    try waitUntilQueued(&lot, &word, 1);
    try std.testing.expectEqual(@as(u32, 1), try lot.notify(&word, 1));
    const finished = ctx.awaitFinished(5 * std.time.ns_per_s);
    if (!finished) _ = lot.cancelAll() catch {};
    thread.join();
    try std.testing.expect(finished);
    try std.testing.expectEqual(WaitResult.notified, ctx.result);
}

test "ParkingLot: cancelling one epoch does not poison another group" {
    if (comptime !parking_supported or !config.lib_wasi_threads)
        return error.SkipZigTest;
    var lot = ParkingLot.init();
    defer lot.deinit();
    var first_epoch = CancellationEpoch{};
    var second_epoch = CancellationEpoch{};
    const first_ticket = first_epoch.begin().?;
    const second_ticket = second_epoch.begin().?;
    var word: u32 align(4) = 7;
    var release = std.atomic.Value(bool).init(true);
    var first = EpochWaiterCtx{
        .lot = &lot,
        .word = &word,
        .ticket = first_ticket,
        .release = &release,
    };
    var second = EpochWaiterCtx{
        .lot = &lot,
        .word = &word,
        .ticket = second_ticket,
        .release = &release,
    };
    const first_thread = try std.Thread.spawn(.{}, EpochWaiterCtx.run, .{&first});
    const second_thread = try std.Thread.spawn(.{}, EpochWaiterCtx.run, .{&second});
    try waitUntilQueued(&lot, &word, 2);

    try std.testing.expectEqual(@as(u32, 1), try lot.cancelEpoch(first_ticket));
    try std.testing.expect(first.awaitFinished(5 * std.time.ns_per_s));
    try std.testing.expect(!second.awaitFinished(20 * std.time.ns_per_ms));
    try std.testing.expectEqual(@as(u32, 1), lot.waiterCount(&word));
    try std.testing.expectEqual(@as(u32, 1), try lot.notify(&word, 1));

    const second_finished = second.awaitFinished(5 * std.time.ns_per_s);
    if (!second_finished) _ = lot.cancelAll() catch {};
    first_thread.join();
    second_thread.join();
    try std.testing.expectEqual(WaitResult.cancelled, first.result);
    try std.testing.expect(second_finished);
    try std.testing.expectEqual(WaitResult.notified, second.result);
}

const Wait64Ctx = struct {
    lot: *ParkingLot,
    word: *align(8) u64,
    release: *std.atomic.Value(bool),
    result: WaitResult = .not_equal,
    finished: std.atomic.Value(bool) = .init(false),

    fn run(self: *Wait64Ctx) void {
        while (!self.release.load(.acquire)) std.atomic.spinLoopHint();
        self.result = self.lot.wait64(self.word, 11, -1) catch .closed;
        self.finished.store(true, .release);
    }

    fn awaitFinished(self: *Wait64Ctx, timeout_ns: u64) bool {
        const deadline = monotonicNowNs() +| timeout_ns;
        while (!self.finished.load(.acquire)) {
            if (monotonicNowNs() >= deadline) return false;
            platform.usleep(200);
        }
        return true;
    }
};

test "ParkingLot: wait mismatch does not enqueue" {
    var lot = ParkingLot.init();
    defer lot.deinit();
    var word: u32 align(4) = 9;
    try std.testing.expectEqual(WaitResult.not_equal, try lot.wait32(&word, 7, -1));
    try std.testing.expectEqual(@as(u32, 0), lot.waiterCount(&word));
}

test "ParkingLot: wait32 and wait64 use monotonic accurate timeouts" {
    var lot = ParkingLot.init();
    defer lot.deinit();
    var word32: u32 align(4) = 7;
    var word64: u64 align(8) = 11;

    const lower = 10 * std.time.ns_per_ms;
    const upper = 1 * std.time.ns_per_s;
    const timeout = 30 * std.time.ns_per_ms;

    var start = monotonicNowNs();
    try std.testing.expectEqual(WaitResult.timed_out, try lot.wait32(&word32, 7, timeout));
    var elapsed = monotonicNowNs() - start;
    try std.testing.expect(elapsed >= lower and elapsed <= upper);

    start = monotonicNowNs();
    try std.testing.expectEqual(WaitResult.timed_out, try lot.wait64(&word64, 11, timeout));
    elapsed = monotonicNowNs() - start;
    try std.testing.expect(elapsed >= lower and elapsed <= upper);
}

test "ParkingLot: notify returns exact counts" {
    var lot = ParkingLot.init();
    defer lot.deinit();
    var word: u32 align(4) = 7;
    var results: [4]WaitResult = @splat(.closed);
    var threads: [4]std.Thread = undefined;
    for (&threads, 0..) |*thread, i| {
        thread.* = try std.Thread.spawn(.{}, waitThread, .{WaitThreadCtx{
            .lot = &lot,
            .word32 = &word,
            .result = &results[i],
        }});
    }
    try waitUntilQueued(&lot, &word, 4);
    try std.testing.expectEqual(@as(u32, 2), try lot.notify(&word, 2));
    try std.testing.expectEqual(@as(u32, 2), try lot.notify(&word, 20));
    try std.testing.expectEqual(@as(u32, 0), try lot.notify(&word, 1));
    for (threads) |thread| thread.join();
    for (results) |result| try std.testing.expectEqual(WaitResult.notified, result);
}

test "ParkingLot: no lost wakeup under stress" {
    var lot = ParkingLot.init();
    defer lot.deinit();
    var word: u32 align(4) = 7;

    for (0..500) |_| {
        @atomicStore(u32, &word, 7, .seq_cst);
        var result: WaitResult = .closed;
        const thread = try std.Thread.spawn(.{}, waitThread, .{WaitThreadCtx{
            .lot = &lot,
            .word32 = &word,
            .result = &result,
        }});
        @atomicStore(u32, &word, 9, .seq_cst);
        const woken = try lot.notify(&word, 1);
        thread.join();
        try std.testing.expect(woken <= 1);
        try std.testing.expect(result == .notified or result == .not_equal);
    }
}

test "ParkingLot: cancellation wakes waiters" {
    var lot = ParkingLot.init();
    defer lot.deinit();
    var word: u64 align(8) = 11;
    var result: WaitResult = .closed;
    const thread = try std.Thread.spawn(.{}, waitThread, .{WaitThreadCtx{
        .lot = &lot,
        .word64 = &word,
        .result = &result,
    }});
    try waitUntilQueued(&lot, &word, 1);
    try std.testing.expectEqual(@as(u32, 1), try lot.cancelAll());
    thread.join();
    try std.testing.expectEqual(WaitResult.cancelled, result);
}

test "ParkingLot: deinit wakes and drains waiters" {
    var lot = ParkingLot.init();
    var word: u32 align(4) = 7;
    var result: WaitResult = .not_equal;
    const thread = try std.Thread.spawn(.{}, waitThread, .{WaitThreadCtx{
        .lot = &lot,
        .word32 = &word,
        .result = &result,
    }});
    try waitUntilQueued(&lot, &word, 1);
    lot.deinit();
    thread.join();
    try std.testing.expectEqual(WaitResult.closed, result);
}

test "ParkingLot: notify wakes its waiter behind another sleeper on the same word" {
    if (comptime !parking_supported) return error.SkipZigTest;
    var lot = ParkingLot.init();
    defer lot.deinit();
    var word: u32 align(4) = 7;
    // The next thread that waits gets slot 0, as if few threads had waited.
    const slots = next_park_slot.swap(0, .monotonic);
    defer _ = next_park_slot.fetchMax(slots, .monotonic);
    const park_word = &lot.park_words[0].raw;

    const other = try std.Thread.spawn(.{}, struct {
        fn run(shared: *const u32) void {
            _ = osWait(shared, 0, null) catch {};
        }
    }.run, .{park_word});
    platform.usleep(50 * std.time.us_per_ms);

    var release = std.atomic.Value(bool).init(true);
    var ctx = LateWaiterCtx{ .lot = &lot, .word = &word, .release = &release };
    const thread = try std.Thread.spawn(.{}, LateWaiterCtx.run, .{&ctx});
    try waitUntilQueued(&lot, &word, 1);
    platform.usleep(50 * std.time.us_per_ms);

    try std.testing.expectEqual(@as(u32, 1), try lot.notify(&word, 1));
    const finished = ctx.awaitFinished(2 * std.time.ns_per_s);
    if (!finished) try osWakeAll(park_word);
    thread.join();
    other.join();
    try std.testing.expect(finished);
    try std.testing.expectEqual(WaitResult.notified, ctx.result);
}

fn leaveBeforeSleep(lot: *ParkingLot) void {
    test_hooks.before_drain_sleep = null;
    lot.leave();
}

test "ParkingLot: deinit returns when the last waiter leaves before it sleeps" {
    if (comptime !parking_supported) return error.SkipZigTest;
    var lot = ParkingLot.init();
    try std.testing.expect(lot.enter());
    test_hooks.before_drain_sleep = leaveBeforeSleep;
    defer test_hooks.before_drain_sleep = null;

    var finished = std.atomic.Value(bool).init(false);
    const thread = try std.Thread.spawn(.{}, struct {
        fn run(l: *ParkingLot, done: *std.atomic.Value(bool)) void {
            l.deinit();
            done.store(true, .release);
        }
    }.run, .{ &lot, &finished });
    const deadline = monotonicNowNs() +| (2 * std.time.ns_per_s);
    while (!finished.load(.acquire) and monotonicNowNs() < deadline) platform.usleep(50);
    const in_time = finished.load(.acquire);
    if (!in_time) try osWakeAll(&lot.lifecycle.raw);
    thread.join();
    try std.testing.expect(in_time);
}

var left_lot: *ParkingLot = undefined;

fn freeLeftLot() void {
    std.heap.page_allocator.destroy(left_lot);
}

test "ParkingLot: a waiter does not touch the lot after it has left" {
    if (comptime !parking_supported) return error.SkipZigTest;
    const lot = try std.heap.page_allocator.create(ParkingLot);
    lot.* = .init();
    try std.testing.expect(lot.enter());
    // `deinit` has closed the lot. It returns and the owner frees the lot as
    // soon as the count is zero, which unmaps the page here.
    _ = lot.lifecycle.fetchOr(ParkingLot.closing_bit, .acq_rel);
    left_lot = lot;
    test_hooks.after_leave = freeLeftLot;
    defer test_hooks.after_leave = null;
    lot.leave();
}

test "ParkingLot: platform error mapping" {
    if (comptime is_linux) {
        try std.testing.expectError(error.InvalidAddress, mapLinuxWaitErrno(.FAULT));
        try std.testing.expectError(error.InvalidArgument, mapLinuxWaitErrno(.INVAL));
        try std.testing.expectError(error.Unsupported, mapLinuxWaitErrno(.NOSYS));
        try std.testing.expectEqual(OsWaitResult.spurious, try mapLinuxWaitErrno(.INTR));
        try std.testing.expectEqual(OsWaitResult.timed_out, try mapLinuxWaitErrno(.TIMEDOUT));
    } else if (comptime is_macos) {
        try std.testing.expectError(error.InvalidArgument, mapDarwinWaitErrno(.INVAL));
        try std.testing.expectError(error.Unsupported, mapDarwinWaitErrno(.NOSYS));
        try std.testing.expectEqual(OsWaitResult.spurious, try mapDarwinWaitErrno(.INTR));
        try std.testing.expectEqual(OsWaitResult.timed_out, try mapDarwinWaitErrno(.TIMEDOUT));
    } else if (comptime is_windows) {
        try std.testing.expectError(error.InvalidAddress, mapWindowsWaitStatus(.ACCESS_VIOLATION));
        try std.testing.expectError(error.InvalidArgument, mapWindowsWaitStatus(.INVALID_PARAMETER));
        try std.testing.expectError(error.Unsupported, mapWindowsWaitStatus(.NOT_IMPLEMENTED));
        try std.testing.expectEqual(OsWaitResult.spurious, try mapWindowsWaitStatus(.ALERTED));
        try std.testing.expectEqual(OsWaitResult.timed_out, try mapWindowsWaitStatus(.TIMEOUT));
    }
}
