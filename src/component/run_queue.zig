//! A queue of work that threads wait on, closed once at the end.

const std = @import("std");
const builtin = @import("builtin");
const platform = @import("../platform/platform.zig");
const parking_lot = @import("../platform/parking_lot.zig");

pub fn RunQueue(comptime T: type) type {
    return struct {
        const Self = @This();

        mutex: platform.Mutex = .init,
        /// Waiting items are `items.items[head..]`.
        items: std.ArrayListUnmanaged(T) = .empty,
        head: usize = 0,
        closed: bool = false,
        /// Changes with every `push` and with `close`; `pop` sleeps on it.
        epoch: std.atomic.Value(u32) = .init(0),
        parking: parking_lot.ParkingLot = .init(),

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            self.items.deinit(allocator);
            self.parking.deinit();
            self.* = undefined;
        }

        /// Add `item` at the end, unless the queue is closed.
        pub fn push(self: *Self, allocator: std.mem.Allocator, item: T) error{ OutOfMemory, Closed }!void {
            {
                self.mutex.lock();
                defer self.mutex.unlock();
                if (self.closed) return error.Closed;
                if (self.head == self.items.items.len) {
                    self.items.clearRetainingCapacity();
                    self.head = 0;
                } else if (self.head > 64 and self.head * 2 > self.items.items.len) {
                    const left = self.items.items.len - self.head;
                    std.mem.copyForwards(T, self.items.items[0..left], self.items.items[self.head..]);
                    self.items.shrinkRetainingCapacity(left);
                    self.head = 0;
                }
                try self.items.append(allocator, item);
            }
            self.wake(1);
        }

        /// The first item, without waiting.
        pub fn tryPop(self: *Self) ?T {
            self.mutex.lock();
            defer self.mutex.unlock();
            if (self.head == self.items.items.len) return null;
            self.head += 1;
            return self.items.items[self.head - 1];
        }

        /// The first item, after waiting for one; null once the queue is closed and empty.
        pub fn pop(self: *Self) ?T {
            while (true) {
                const seen = self.epoch.load(.acquire);
                {
                    self.mutex.lock();
                    defer self.mutex.unlock();
                    if (self.head < self.items.items.len) {
                        self.head += 1;
                        return self.items.items[self.head - 1];
                    }
                    if (self.closed) return null;
                }
                _ = self.parking.wait32(&self.epoch.raw, seen, -1) catch platform.usleep(100);
            }
        }

        /// No more items are taken; `pop` still returns those that wait.
        pub fn close(self: *Self) void {
            {
                self.mutex.lock();
                defer self.mutex.unlock();
                self.closed = true;
            }
            self.wake(std.math.maxInt(u32));
        }

        pub fn len(self: *Self) usize {
            self.mutex.lock();
            defer self.mutex.unlock();
            return self.items.items.len - self.head;
        }

        fn wake(self: *Self, count: u32) void {
            _ = self.epoch.fetchAdd(1, .release);
            _ = self.parking.notify(&self.epoch.raw, count) catch {};
        }
    };
}

test "run queue: items come out in order, and waiters wake when it closes" {
    if (comptime builtin.single_threaded) return error.SkipZigTest;
    const testing = std.testing;
    var queue: RunQueue(u32) = .{};
    defer queue.deinit(testing.allocator);
    for (0..200) |i| try queue.push(testing.allocator, @intCast(i));
    for (0..150) |i| try testing.expectEqual(@as(?u32, @intCast(i)), queue.pop());
    // Compacted while 50 still wait.
    try queue.push(testing.allocator, 200);
    try testing.expectEqual(51, queue.len());
    for (150..201) |i| try testing.expectEqual(@as(?u32, @intCast(i)), queue.tryPop());

    const Waiter = struct {
        fn run(q: *RunQueue(u32), got: *?u32) void {
            got.* = q.pop();
        }
    };
    var got: [2]?u32 = .{ 0, 0 };
    var threads: [2]std.Thread = undefined;
    for (&threads, &got) |*thread, *slot| thread.* = try std.Thread.spawn(.{}, Waiter.run, .{ &queue, slot });
    try queue.push(testing.allocator, 7);
    queue.close();
    for (threads) |thread| thread.join();
    // One waiter got the item, the other the end.
    try testing.expect((got[0] == 7 and got[1] == null) or (got[0] == null and got[1] == 7));
    try testing.expectError(error.Closed, queue.push(testing.allocator, 8));
}
