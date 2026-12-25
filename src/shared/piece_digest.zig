const std = @import("std");
const builtin = @import("builtin");
const Sha256 = @import("sha256.zig").Sha256;

pub const piece_size: usize = 1024 * 1024;
pub const digest_length = Sha256.digest_length;

const max_workers: usize = 4;

fn workerCount(piece_count: usize) usize {
    if (piece_count <= 1 or builtin.single_threaded) return 1;
    return @min(piece_count, @min(max_workers, std.Thread.getCpuCount() catch 1));
}

fn rootDigest(digests: []const [digest_length]u8) [digest_length]u8 {
    var result: [digest_length]u8 = undefined;
    Sha256.hash(std.mem.sliceAsBytes(digests), &result, .{});
    return result;
}

pub fn hashBytes(
    allocator: std.mem.Allocator,
    bytes: []const u8,
) error{OutOfMemory}![digest_length]u8 {
    const piece_count = (bytes.len + piece_size - 1) / piece_size;
    const digests = allocator.alloc([digest_length]u8, piece_count) catch return error.OutOfMemory;
    defer allocator.free(digests);
    if (piece_count == 0) return rootDigest(digests);

    const Context = struct {
        bytes: []const u8,
        digests: [][digest_length]u8,
        next: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),

        fn run(self: *@This()) void {
            while (true) {
                const index = self.next.fetchAdd(1, .monotonic);
                if (index >= self.digests.len) return;
                const start = index * piece_size;
                const end = @min(start + piece_size, self.bytes.len);
                Sha256.hash(self.bytes[start..end], &self.digests[index], .{});
            }
        }
    };
    var context: Context = .{ .bytes = bytes, .digests = digests };
    if (comptime !builtin.single_threaded) {
        var threads: [max_workers - 1]?std.Thread = @splat(null);
        const workers = workerCount(piece_count);
        for (threads[0 .. workers - 1]) |*slot|
            slot.* = std.Thread.spawn(.{}, Context.run, .{&context}) catch null;
        Context.run(&context);
        for (threads[0 .. workers - 1]) |thread| if (thread) |handle| handle.join();
    } else Context.run(&context);
    return rootDigest(digests);
}

pub const FileError = error{ OutOfMemory, ReadFailed, FileChanged };

pub fn hashFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    file: std.Io.File,
    size: u64,
) FileError![digest_length]u8 {
    const piece_count_u64 = (size + piece_size - 1) / piece_size;
    const piece_count: usize = std.math.cast(usize, piece_count_u64) orelse return error.OutOfMemory;
    const digests = allocator.alloc([digest_length]u8, piece_count) catch return error.OutOfMemory;
    defer allocator.free(digests);
    if (piece_count == 0) return rootDigest(digests);

    const Context = struct {
        io: std.Io,
        file: std.Io.File,
        size: u64,
        digests: [][digest_length]u8,
        next: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
        failed: std.atomic.Value(u8) = std.atomic.Value(u8).init(0),

        fn run(self: *@This()) void {
            const buffer = std.heap.page_allocator.alloc(u8, piece_size) catch {
                self.failed.store(1, .release);
                return;
            };
            defer std.heap.page_allocator.free(buffer);
            while (self.failed.load(.acquire) == 0) {
                const index = self.next.fetchAdd(1, .monotonic);
                if (index >= self.digests.len) return;
                const offset: u64 = @as(u64, @intCast(index)) * piece_size;
                const len: usize = @intCast(@min(piece_size, self.size - offset));
                const got = self.file.readPositionalAll(self.io, buffer[0..len], offset) catch {
                    self.failed.store(2, .release);
                    return;
                };
                if (got != len) {
                    self.failed.store(3, .release);
                    return;
                }
                Sha256.hash(buffer[0..len], &self.digests[index], .{});
            }
        }
    };
    var context: Context = .{
        .io = io,
        .file = file,
        .size = size,
        .digests = digests,
    };
    if (comptime !builtin.single_threaded) {
        var threads: [max_workers - 1]?std.Thread = @splat(null);
        const workers = workerCount(piece_count);
        for (threads[0 .. workers - 1]) |*slot|
            slot.* = std.Thread.spawn(.{}, Context.run, .{&context}) catch null;
        Context.run(&context);
        for (threads[0 .. workers - 1]) |thread| if (thread) |handle| handle.join();
    } else Context.run(&context);
    return switch (context.failed.load(.acquire)) {
        0 => rootDigest(digests),
        1 => error.OutOfMemory,
        2 => error.ReadFailed,
        else => error.FileChanged,
    };
}

test "piece digest matches a serial reference around boundaries" {
    const allocator = std.testing.allocator;
    var bytes = try allocator.alloc(u8, piece_size * 2 + 17);
    defer allocator.free(bytes);
    var prng = std.Random.DefaultPrng.init(0x7069_6563_6573);
    prng.random().bytes(bytes);

    for ([_]usize{ 0, 1, piece_size - 1, piece_size, piece_size + 1, bytes.len }) |len| {
        const piece_count = (len + piece_size - 1) / piece_size;
        const pieces = try allocator.alloc([digest_length]u8, piece_count);
        defer allocator.free(pieces);
        for (pieces, 0..) |*digest, index| {
            const start = index * piece_size;
            Sha256.hash(bytes[start..@min(start + piece_size, len)], digest, .{});
        }
        try std.testing.expectEqual(rootDigest(pieces), try hashBytes(allocator, bytes[0..len]));
    }
}
