const std = @import("std");
const builtin = @import("builtin");

pub const max_workers = 8;

pub fn run(
    context: anytype,
    piece_count: usize,
    worker_limit: usize,
    comptime process: anytype,
) anyerror!void {
    if (piece_count == 0) return;
    const State = struct {
        context: @TypeOf(context),
        piece_count: usize,
        next: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
        first_error: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),

        fn work(self: *@This()) void {
            while (self.first_error.load(.acquire) == 0) {
                const index = self.next.fetchAdd(1, .monotonic);
                if (index >= self.piece_count) return;
                process(self.context, index) catch |err| {
                    _ = self.first_error.cmpxchgStrong(
                        0,
                        @intFromError(err),
                        .acq_rel,
                        .acquire,
                    );
                    return;
                };
            }
        }
    };
    var state: State = .{ .context = context, .piece_count = piece_count };
    if (comptime !builtin.single_threaded) {
        const available = std.Thread.getCpuCount() catch 1;
        const workers = @max(
            @as(usize, 1),
            @min(piece_count, @min(max_workers, @min(worker_limit, available))),
        );
        var threads: [max_workers - 1]?std.Thread = @splat(null);
        for (threads[0 .. workers - 1]) |*slot|
            slot.* = std.Thread.spawn(.{}, State.work, .{&state}) catch null;
        State.work(&state);
        for (threads[0 .. workers - 1]) |thread| if (thread) |handle| handle.join();
    } else State.work(&state);
    const first_error = state.first_error.load(.acquire);
    if (first_error != 0) return @errorFromInt(@as(u16, @intCast(first_error)));
}

test "workers visit each piece and preserve the first error" {
    const Context = struct {
        visits: [8]std.atomic.Value(u8) = @splat(std.atomic.Value(u8).init(0)),
        fail_at: ?usize = null,

        fn process(self: *@This(), index: usize) error{PlantedFailure}!void {
            _ = self.visits[index].fetchAdd(1, .monotonic);
            if (self.fail_at == index) return error.PlantedFailure;
        }
    };
    var complete: Context = .{};
    try run(&complete, complete.visits.len, 4, Context.process);
    for (&complete.visits) |*visits| try std.testing.expectEqual(@as(u8, 1), visits.load(.monotonic));

    var failed: Context = .{ .fail_at = 3 };
    try std.testing.expectError(error.PlantedFailure, run(&failed, failed.visits.len, 1, Context.process));
    for (&failed.visits, 0..) |*visits, index| {
        try std.testing.expectEqual(@as(u8, if (index <= 3) 1 else 0), visits.load(.monotonic));
    }
}
