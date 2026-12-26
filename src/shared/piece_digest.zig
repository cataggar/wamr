const std = @import("std");
const Sha256 = @import("sha256.zig").Sha256;
const piece_workers = @import("piece_workers.zig");

pub const piece_size: usize = 1024 * 1024;
pub const digest_length = Sha256.digest_length;
pub const default_workers = 4;

fn rootDigest(digests: []const [digest_length]u8) [digest_length]u8 {
    var result: [digest_length]u8 = undefined;
    Sha256.hash(std.mem.sliceAsBytes(digests), &result, .{});
    return result;
}

pub fn pieceCount(size: u64) error{OutOfMemory}!usize {
    if (size == 0) return 0;
    return std.math.cast(usize, (size - 1) / piece_size + 1) orelse error.OutOfMemory;
}

pub const PieceDigests = struct {
    values: [][digest_length]u8,
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, size: u64) error{OutOfMemory}!PieceDigests {
        const count = try pieceCount(size);
        return .{
            .values = allocator.alloc([digest_length]u8, count) catch return error.OutOfMemory,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *PieceDigests) void {
        self.allocator.free(self.values);
        self.* = undefined;
    }

    pub fn finish(self: *const PieceDigests) [digest_length]u8 {
        return rootDigest(self.values);
    }
};

pub fn hashWith(
    allocator: std.mem.Allocator,
    size: u64,
    worker_limit: usize,
    context: anytype,
    comptime process: anytype,
) anyerror![digest_length]u8 {
    var digests = try PieceDigests.init(allocator, size);
    defer digests.deinit();
    if (digests.values.len == 0) return digests.finish();

    const Context = struct {
        user: @TypeOf(context),
        size: u64,
        digests: [][digest_length]u8,

        fn run(self: *@This(), index: usize) anyerror!void {
            const offset = @as(u64, @intCast(index)) * piece_size;
            const len: usize = @intCast(@min(piece_size, self.size - offset));
            try process(self.user, index, offset, len, &self.digests[index]);
        }
    };
    var wrapped: Context = .{ .user = context, .size = size, .digests = digests.values };
    try piece_workers.run(&wrapped, digests.values.len, worker_limit, Context.run);
    return digests.finish();
}

pub fn hashBytesWithWorkers(
    allocator: std.mem.Allocator,
    bytes: []const u8,
    worker_limit: usize,
) error{OutOfMemory}![digest_length]u8 {
    const Context = struct {
        bytes: []const u8,

        fn hash(self: *@This(), _: usize, offset: u64, len: usize, digest: *[digest_length]u8) error{}!void {
            const start: usize = @intCast(offset);
            Sha256.hash(self.bytes[start..][0..len], digest, .{});
        }
    };
    var context: Context = .{ .bytes = bytes };
    return hashWith(allocator, bytes.len, worker_limit, &context, Context.hash) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => unreachable,
    };
}

pub fn hashBytes(
    allocator: std.mem.Allocator,
    bytes: []const u8,
) error{OutOfMemory}![digest_length]u8 {
    return hashBytesWithWorkers(allocator, bytes, default_workers);
}

pub const FileError = error{ ReadFailed, FileChanged };

pub fn readFileInto(
    allocator: std.mem.Allocator,
    io: std.Io,
    file: std.Io.File,
    dest: []u8,
    file_offset: u64,
    worker_limit: usize,
    hash: bool,
) (FileError || error{OutOfMemory})!?[digest_length]u8 {
    const Context = struct {
        io: std.Io,
        file: std.Io.File,
        dest: []u8,
        file_offset: u64,

        fn readPiece(
            self: *@This(),
            _: usize,
            offset: u64,
            len: usize,
            digest: ?*[digest_length]u8,
        ) FileError!void {
            const start: usize = @intCast(offset);
            const bytes = self.dest[start..][0..len];
            const got = self.file.readPositionalAll(
                self.io,
                bytes,
                self.file_offset + offset,
            ) catch return error.ReadFailed;
            if (got != len) return error.FileChanged;
            if (digest) |out| Sha256.hash(bytes, out, .{});
        }

        fn read(self: *@This(), index: usize) FileError!void {
            const offset = @as(u64, @intCast(index)) * piece_size;
            const len: usize = @intCast(@min(piece_size, self.dest.len - offset));
            try self.readPiece(index, offset, len, null);
        }

        fn readAndHash(
            self: *@This(),
            index: usize,
            offset: u64,
            len: usize,
            digest: *[digest_length]u8,
        ) FileError!void {
            try self.readPiece(index, offset, len, digest);
        }
    };
    var context: Context = .{
        .io = io,
        .file = file,
        .dest = dest,
        .file_offset = file_offset,
    };
    if (hash) {
        return hashWith(
            allocator,
            dest.len,
            worker_limit,
            &context,
            Context.readAndHash,
        ) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.ReadFailed => error.ReadFailed,
            error.FileChanged => error.FileChanged,
            else => error.ReadFailed,
        };
    }
    const count = pieceCount(dest.len) catch return error.OutOfMemory;
    piece_workers.run(&context, count, worker_limit, Context.read) catch |err| return switch (err) {
        error.ReadFailed => error.ReadFailed,
        error.FileChanged => error.FileChanged,
        else => error.ReadFailed,
    };
    return null;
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
