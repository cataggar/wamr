//! Deterministic fan-out of independent per-function compiler work.
//!
//! Nothing here starts a thread unless a caller asks for more than one job;
//! the command line tools and the C API do. Results are indexed by function, so
//! scheduling never shows in the output, and a failure is always the one a
//! sequential run would have reported.

const std = @import("std");
const builtin = @import("builtin");

const Allocator = std.mem.Allocator;

pub const supported = !builtin.single_threaded and switch (builtin.os.tag) {
    .freestanding, .other, .uefi, .wasi => false,
    else => true,
};

/// IR instructions that justify one more worker. Optimizing this many takes
/// far longer than starting a thread and warming its caches.
const weight_per_worker = 2000;

/// Job count for callers that opt into threads without naming a number.
pub fn defaultJobs() u32 {
    if (!supported) return 1;
    return @intCast(@min(std.Thread.getCpuCount() catch 1, max_workers));
}

pub const max_workers = 64;

pub const Failure = struct { index: usize, err: anyerror };

/// Call `Worker.run(index)` once for every index with a nonzero weight, using
/// up to `jobs` threads including the caller's. `weights` steer how many
/// threads start and let the largest items go first.
///
/// `Worker` supplies:
///   * `Shared`, the type of the state all workers point to;
///   * `init(*Shared, usize) Worker` and `deinit(*Worker)`, called on the
///     worker's own thread, so they may set up thread-local state. The number
///     is distinct for each worker and zero for the calling thread;
///   * `run(*Worker, usize) anyerror!void`;
///   * `keepFailure(*Worker) void`, called under a lock after `run` failed
///     with the lowest index so far, to save thread-local diagnostics.
///
/// Returns the failure with the lowest index, if any. Work on higher indices
/// may have been skipped in that case.
pub fn forEach(
    comptime Worker: type,
    shared: *Worker.Shared,
    weights: []const u32,
    jobs: u32,
    allocator: Allocator,
) Allocator.Error!?Failure {
    const workers = workerCount(weights, jobs);
    if (workers <= 1) {
        var worker = Worker.init(shared, 0);
        defer worker.deinit();
        for (weights, 0..) |weight, index| {
            if (weight == 0) continue;
            worker.run(index) catch |err| {
                worker.keepFailure();
                return .{ .index = index, .err = err };
            };
        }
        return null;
    }
    if (!supported) unreachable;

    const order = try allocator.alloc(u32, weights.len);
    defer allocator.free(order);
    var pending: usize = 0;
    for (weights, 0..) |weight, index| {
        if (weight == 0) continue;
        order[pending] = @intCast(index);
        pending += 1;
    }
    std.sort.pdq(u32, order[0..pending], weights, heavierFirst);

    const Crew = struct {
        shared: *Worker.Shared,
        order: []const u32,
        next: std.atomic.Value(usize) = .init(0),
        failure_lock: std.atomic.Mutex = .unlocked,
        failure: ?Failure = null,
        /// Index of `failure`. Later indices are no longer needed.
        limit: std.atomic.Value(usize) = .init(std.math.maxInt(usize)),

        fn work(crew: *@This(), number: usize) void {
            var worker = Worker.init(crew.shared, number);
            defer worker.deinit();
            while (true) {
                const position = crew.next.fetchAdd(1, .monotonic);
                if (position >= crew.order.len) return;
                const index = crew.order[position];
                if (index > crew.limit.load(.monotonic)) continue;
                worker.run(index) catch |err| {
                    while (!crew.failure_lock.tryLock()) std.Thread.yield() catch {};
                    defer crew.failure_lock.unlock();
                    if (index > crew.limit.load(.monotonic)) continue;
                    crew.limit.store(index, .monotonic);
                    crew.failure = .{ .index = index, .err = err };
                    worker.keepFailure();
                };
            }
        }
    };
    var crew: Crew = .{ .shared = shared, .order = order[0..pending] };

    var threads: [max_workers]std.Thread = undefined;
    var started: usize = 0;
    while (started < workers - 1) : (started += 1) {
        // The calling thread works too, so running short of threads is only slow.
        threads[started] = std.Thread.spawn(.{}, Crew.work, .{ &crew, started + 1 }) catch break;
    }
    crew.work(0);
    for (threads[0..started]) |thread| thread.join();
    return crew.failure;
}

fn heavierFirst(weights: []const u32, a: u32, b: u32) bool {
    if (weights[a] != weights[b]) return weights[a] > weights[b];
    return a < b;
}

/// Threads that `forEach` would use, the calling one included.
pub fn workerCount(weights: []const u32, jobs: u32) u32 {
    if (!supported or jobs <= 1) return 1;
    var total: u64 = 0;
    var heaviest: u32 = 1;
    var items: u32 = 0;
    for (weights) |weight| {
        total += weight;
        heaviest = @max(heaviest, weight);
        items += @intFromBool(weight != 0);
    }
    // One worker is busy with the heaviest item for as long as it takes the
    // others to share the rest, so further ones would only idle.
    const useful = total / heaviest + 2;
    return @intCast(@max(1, @min(jobs, max_workers, items, useful, total / weight_per_worker)));
}

const TestWorker = struct {
    const Shared = struct {
        done: []std.atomic.Value(u32),
        fail_at: []const usize = &.{},
        saved: usize = 0,
        live_workers: std.atomic.Value(u32) = .init(0),
    };
    shared: *Shared,
    current: usize = 0,

    pub fn init(shared: *Shared, _: usize) TestWorker {
        _ = shared.live_workers.fetchAdd(1, .monotonic);
        return .{ .shared = shared };
    }
    pub fn deinit(self: *TestWorker) void {
        _ = self.shared.live_workers.fetchSub(1, .monotonic);
    }
    pub fn run(self: *TestWorker, index: usize) anyerror!void {
        self.current = index;
        _ = self.shared.done[index].fetchAdd(1, .monotonic);
        if (std.mem.indexOfScalar(usize, self.shared.fail_at, index) != null) {
            return if (index % 2 == 0) error.Even else error.Odd;
        }
    }
    pub fn keepFailure(self: *TestWorker) void {
        self.shared.saved = self.current;
    }
};

test "forEach visits every weighted index exactly once at any job count" {
    const allocator = std.testing.allocator;
    var weights: [300]u32 = undefined;
    for (&weights, 0..) |*weight, i| weight.* = if (i % 7 == 0) 0 else @intCast(100 + i * 37 % 911);
    for ([_]u32{ 1, 2, 3, 16, 200 }) |jobs| {
        var done: [weights.len]std.atomic.Value(u32) = @splat(.init(0));
        var shared: TestWorker.Shared = .{ .done = &done };
        try std.testing.expectEqual(null, try forEach(TestWorker, &shared, &weights, jobs, allocator));
        for (&done, weights) |*count, weight| try std.testing.expectEqual(@intFromBool(weight != 0), count.load(.monotonic));
        try std.testing.expectEqual(0, shared.live_workers.load(.monotonic));
    }
}

test "forEach reports the lowest failing index whatever the schedule" {
    const allocator = std.testing.allocator;
    var weights: [64]u32 = undefined;
    // Heavier items run first, so later indices tend to fail first.
    for (&weights, 0..) |*weight, i| weight.* = @intCast(1000 + i);
    for (0..200) |_| for ([_]u32{ 1, 4, 16 }) |jobs| {
        var done: [weights.len]std.atomic.Value(u32) = @splat(.init(0));
        var shared: TestWorker.Shared = .{ .done = &done, .fail_at = &.{ 63, 40, 11, 12, 62 } };
        const failure = (try forEach(TestWorker, &shared, &weights, jobs, allocator)).?;
        try std.testing.expectEqual(11, failure.index);
        try std.testing.expectEqual(error.Odd, failure.err);
        try std.testing.expectEqual(11, shared.saved);
        for (done[0..12]) |*count| try std.testing.expectEqual(1, count.load(.monotonic));
    };
}

test "small workloads stay on the calling thread" {
    try std.testing.expectEqual(1, workerCount(&.{ 500, 600, 700 }, 16));
    try std.testing.expectEqual(1, workerCount(&.{1_000_000}, 16));
    try std.testing.expectEqual(1, workerCount(&.{ 1_000_000, 1_000_000 }, 1));
    if (supported) try std.testing.expectEqual(2, workerCount(&.{ 1_000_000, 1_000_000 }, 16));
}

test "one dominant item limits the number of workers" {
    if (!supported) return error.SkipZigTest;
    var weights: [40]u32 = @splat(10_000);
    try std.testing.expectEqual(16, workerCount(&weights, 16));
    weights[7] = 1_000_000;
    try std.testing.expectEqual(3, workerCount(&weights, 16));
}
