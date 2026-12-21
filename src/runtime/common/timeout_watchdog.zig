//! Cooperative wall-clock timeout watchdog for sandboxed guest execution.
//!
//! Spawns a lightweight background thread only when a finite timeout is
//! requested. The thread blocks on `std.Io.Event.waitTimeout` so normal fast
//! runs wake and join it immediately without waiting for the timeout duration.
//! When the deadline expires, the watchdog marks `timed_out` and invokes the
//! caller-supplied cancellation callback.

const std = @import("std");
const builtin = @import("builtin");

pub const Callback = *const fn (?*anyopaque) void;

/// Maximum millisecond duration representable safely as signed nanoseconds.
const max_safe_timeout_ms: u64 = @intCast(@divTrunc(std.math.maxInt(i64), std.time.ns_per_ms));

pub const Watchdog = struct {
    io: std.Io,
    done: std.Io.Event = .unset,
    timed_out: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,
    timeout_ms: u64 = 0,
    callback: Callback = noopCallback,
    context: ?*anyopaque = null,
    repeat_on_expire: bool = false,

    fn noopCallback(_: ?*anyopaque) void {}

    /// Initialize an inert watchdog. Call `start` in place (the struct must
    /// remain pinned at its address while the thread is running).
    pub fn init(io: std.Io) Watchdog {
        return .{ .io = io };
    }

    /// Arm the watchdog for `timeout_ms` milliseconds. If `timeout_ms` is null
    /// or the target is single-threaded, this is a no-op.
    ///
    /// When `repeat_on_expire` is true, after the deadline expires the
    /// callback is re-invoked every ~1 ms until `stop()` is called; this avoids
    /// losing a cancellation write against a non-atomic guest fuel decrement.
    pub fn start(
        self: *Watchdog,
        timeout_ms: ?u64,
        callback: Callback,
        context: ?*anyopaque,
        repeat_on_expire: bool,
    ) !void {
        const ms = timeout_ms orelse return;
        if (comptime builtin.single_threaded) return;
        self.done = .unset;
        self.timed_out.store(false, .release);
        self.timeout_ms = ms;
        self.callback = callback;
        self.context = context;
        self.repeat_on_expire = repeat_on_expire;
        self.thread = try std.Thread.spawn(.{}, workerMain, .{self});
    }

    /// Convenience helper targeting an atomic u32 cancellation flag.
    pub fn startAtomicFlag(
        self: *Watchdog,
        timeout_ms: ?u64,
        flag: *std.atomic.Value(u32),
    ) !void {
        try self.start(timeout_ms, setAtomicFlagCallback, @ptrCast(flag), false);
    }

    fn setAtomicFlagCallback(ctx: ?*anyopaque) void {
        const flag: *std.atomic.Value(u32) = @ptrCast(@alignCast(ctx.?));
        flag.store(1, .release);
    }

    /// Signal completion and join the watchdog thread immediately.
    /// Idempotent and safe to call even if `start` was a no-op.
    pub fn stop(self: *Watchdog) void {
        const t = self.thread orelse return;
        self.thread = null;
        self.done.set(self.io);
        t.join();
    }

    /// Returns true iff the deadline expired before `stop()` woke the thread.
    pub fn didTimeout(self: *const Watchdog) bool {
        return self.timed_out.load(.acquire);
    }

    fn workerMain(self: *Watchdog) void {
        const clamped_ms: i64 = @intCast(@min(self.timeout_ms, max_safe_timeout_ms));
        const timeout: std.Io.Timeout = .{
            .duration = .{
                .raw = .fromMilliseconds(clamped_ms),
                .clock = .awake,
            },
        };
        if (self.done.waitTimeout(self.io, timeout)) {
            return;
        } else |err| switch (err) {
            error.Timeout => {
                if (self.done.isSet()) return;
                self.timed_out.store(true, .release);
                self.callback(self.context);
                if (self.repeat_on_expire) {
                    const retry_timeout: std.Io.Timeout = .{
                        .duration = .{
                            .raw = .fromMilliseconds(1),
                            .clock = .awake,
                        },
                    };
                    while (!self.done.isSet()) {
                        self.done.waitTimeout(self.io, retry_timeout) catch |retry_err| switch (retry_err) {
                            error.Timeout => {
                                if (self.done.isSet()) return;
                                self.callback(self.context);
                                continue;
                            },
                            error.Canceled => return,
                        };
                        return;
                    }
                }
            },
            error.Canceled => return,
        }
    }
};

test "Watchdog: fast stop returns immediately without firing timeout" {
    if (comptime builtin.single_threaded) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    var flag = std.atomic.Value(u32).init(0);
    var wd = Watchdog.init(io);
    const t0 = std.Io.Clock.Timestamp.now(io, .awake);
    try wd.startAtomicFlag(60_000, &flag);
    wd.stop();
    const elapsed_ms = t0.durationTo(std.Io.Clock.Timestamp.now(io, .awake)).raw.toMilliseconds();
    try std.testing.expect(!wd.didTimeout());
    try std.testing.expectEqual(@as(u32, 0), flag.load(.acquire));
    try std.testing.expect(elapsed_ms < 2_000);
}

test "Watchdog: fires callback on expiry" {
    if (comptime builtin.single_threaded) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    var flag = std.atomic.Value(u32).init(0);
    var wd = Watchdog.init(io);
    try wd.startAtomicFlag(20, &flag);
    while (flag.load(.acquire) == 0) {
        std.Thread.yield() catch {};
    }
    wd.stop();
    try std.testing.expect(wd.didTimeout());
    try std.testing.expectEqual(@as(u32, 1), flag.load(.acquire));
}
