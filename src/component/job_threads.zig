//! Threads that are kept after a job and run the next one.
//!
//! A new thread costs more than a short job: the standard library zeroes and
//! faults in a 256 KiB thread-local signal stack for each one, and `wamr serve`
//! started a thread for every HTTP response it wrote.

const std = @import("std");
const builtin = @import("builtin");
const platform = @import("../platform/platform.zig");
const parking_lot = @import("../platform/parking_lot.zig");

pub const Job = struct {
    func: *const fn (ctx: *anyopaque) void,
    ctx: *anyopaque,
};

/// The threads of one owner. A thread that has finished its job waits for the
/// next one; `start` takes a new thread only when none is waiting. The pool must
/// not move once a job has started.
pub const Pool = struct {
    mutex: platform.Mutex = .init,
    /// Threads without a job.
    idle: std.ArrayListUnmanaged(*Worker) = .empty,
    /// Every thread, for `deinit`.
    all: std.ArrayListUnmanaged(*Worker) = .empty,
    parking: parking_lot.ParkingLot = .init(),

    /// Run `job` on a waiting thread, or on a new one.
    pub fn start(self: *Pool, allocator: std.mem.Allocator, job: Job) !Ticket {
        if (comptime builtin.single_threaded) return error.ThreadsUnavailable;
        const worker = self.takeIdle() orelse try self.spawn(allocator);
        worker.job = job;
        const sequence = worker.started.load(.monotonic) +% 1;
        worker.started.store(sequence, .release);
        self.wake(&worker.started);
        return .{ .pool = self, .worker = worker, .sequence = sequence };
    }

    /// Stop and join every thread. No job may be running.
    pub fn deinit(self: *Pool, allocator: std.mem.Allocator) void {
        for (self.all.items) |worker| {
            worker.stopping.store(true, .release);
            // A change of the word it waits on, so that the wake-up cannot be lost.
            _ = worker.started.fetchAdd(1, .release);
            self.wake(&worker.started);
            worker.thread.join();
            allocator.destroy(worker);
        }
        self.all.deinit(allocator);
        self.idle.deinit(allocator);
        self.parking.deinit();
        self.* = undefined;
    }

    /// The number of threads, for tests.
    pub fn threadCount(self: *Pool) usize {
        self.mutex.lock();
        defer self.mutex.unlock();
        return self.all.items.len;
    }

    fn takeIdle(self: *Pool) ?*Worker {
        self.mutex.lock();
        defer self.mutex.unlock();
        return self.idle.pop();
    }

    fn putIdle(self: *Pool, worker: *Worker) void {
        self.mutex.lock();
        defer self.mutex.unlock();
        // `spawn` reserved a place for every thread.
        self.idle.appendAssumeCapacity(worker);
    }

    fn spawn(self: *Pool, allocator: std.mem.Allocator) !*Worker {
        self.mutex.lock();
        defer self.mutex.unlock();
        try self.all.ensureUnusedCapacity(allocator, 1);
        try self.idle.ensureTotalCapacity(allocator, self.all.items.len + 1);
        const worker = try allocator.create(Worker);
        errdefer allocator.destroy(worker);
        worker.* = .{ .pool = self };
        worker.thread = try std.Thread.spawn(.{}, Worker.main, .{worker});
        self.all.appendAssumeCapacity(worker);
        return worker;
    }

    fn wait(self: *Pool, word: *std.atomic.Value(u32), expected: u32) void {
        _ = self.parking.wait32(&word.raw, expected, -1) catch platform.usleep(100);
    }

    fn wake(self: *Pool, word: *std.atomic.Value(u32)) void {
        _ = self.parking.notify(&word.raw, std.math.maxInt(u32)) catch {};
    }
};

/// A buffer of `len` bytes kept for its next user, so that it is not mapped and
/// unmapped each time; a second one in use at the same time is freed after use.
pub fn SpareBuffer(comptime len: usize) type {
    return struct {
        spare: std.atomic.Value(?[*]u8) = .init(null),

        pub fn take(self: *@This(), allocator: std.mem.Allocator) ![]u8 {
            const buffer = self.spare.swap(null, .acquire) orelse return allocator.alloc(u8, len);
            return buffer[0..len];
        }

        pub fn put(self: *@This(), allocator: std.mem.Allocator, buffer: []u8) void {
            if (self.spare.cmpxchgStrong(null, buffer.ptr, .release, .monotonic) != null) allocator.free(buffer);
        }

        pub fn deinit(self: *@This(), allocator: std.mem.Allocator) void {
            if (self.spare.load(.acquire)) |buffer| allocator.free(buffer[0..len]);
        }
    };
}

/// A started job.
pub const Ticket = struct {
    pool: *Pool,
    worker: *Worker,
    sequence: u32,

    /// Wait until the job has returned.
    pub fn wait(self: Ticket) void {
        while (true) {
            const finished = self.worker.finished.load(.acquire);
            // The thread can already have finished a later job.
            if (@as(i32, @bitCast(finished -% self.sequence)) >= 0) return;
            self.pool.wait(&self.worker.finished, finished);
        }
    }
};

const Worker = struct {
    pool: *Pool,
    thread: std.Thread = undefined,
    job: Job = undefined,
    /// The jobs given to this thread, and those it has finished.
    started: std.atomic.Value(u32) = .init(0),
    finished: std.atomic.Value(u32) = .init(0),
    stopping: std.atomic.Value(bool) = .init(false),

    fn main(self: *Worker) void {
        var done: u32 = 0;
        while (true) {
            const started = self.started.load(.acquire);
            if (self.stopping.load(.acquire)) return;
            if (started == done) {
                self.pool.wait(&self.started, done);
                continue;
            }
            self.job.func(self.job.ctx);
            done = started;
            // Waiting again before the owner hears of the end, so that the owner's
            // next job finds this thread instead of starting another.
            self.pool.putIdle(self);
            self.finished.store(done, .release);
            self.pool.wake(&self.finished);
        }
    }
};

test "job threads: one thread runs one job after another" {
    if (comptime builtin.single_threaded) return error.SkipZigTest;
    const testing = std.testing;
    var pool: Pool = .{};
    defer pool.deinit(testing.allocator);
    const Count = struct {
        value: std.atomic.Value(u32) = .init(0),
        fn add(ctx: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            _ = self.value.fetchAdd(1, .acq_rel);
        }
    };
    var count: Count = .{};
    for (0..100) |_| {
        const ticket = try pool.start(testing.allocator, .{ .func = Count.add, .ctx = &count });
        ticket.wait();
    }
    try testing.expectEqual(100, count.value.load(.acquire));
    try testing.expectEqual(1, pool.threadCount());
}

test "job threads: jobs at the same time get their own threads" {
    if (comptime builtin.single_threaded) return error.SkipZigTest;
    const testing = std.testing;
    var pool: Pool = .{};
    defer pool.deinit(testing.allocator);
    // Each job waits until all have started, so none can finish on a shared thread.
    const Gate = struct {
        arrived: std.atomic.Value(u32) = .init(0),
        fn meet(ctx: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            _ = self.arrived.fetchAdd(1, .acq_rel);
            while (self.arrived.load(.acquire) < 3) std.atomic.spinLoopHint();
        }
    };
    var gate: Gate = .{};
    var tickets: [3]Ticket = undefined;
    for (&tickets) |*ticket| ticket.* = try pool.start(testing.allocator, .{ .func = Gate.meet, .ctx = &gate });
    for (tickets) |ticket| ticket.wait();
    try testing.expectEqual(3, pool.threadCount());
}

test "job threads: a spare buffer goes to its next user, and a second one is freed" {
    const testing = std.testing;
    var spare: SpareBuffer(64) = .{};
    defer spare.deinit(testing.allocator);
    const first = try spare.take(testing.allocator);
    const second = try spare.take(testing.allocator);
    spare.put(testing.allocator, first);
    spare.put(testing.allocator, second);
    try testing.expectEqual(first.ptr, (try spare.take(testing.allocator)).ptr);
    spare.put(testing.allocator, first);
}
