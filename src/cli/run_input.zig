//! Opens a `wamr run` input once and preserves streaming inputs.

const std = @import("std");
const builtin = @import("builtin");
const wamr = @import("wamr");
const aot_file_loader = wamr.aot_file_loader;
const anonymous_memory = wamr.anonymous_memory;
const piece_digest = wamr.piece_digest;

const max_input_bytes = 256 * 1024 * 1024;
const direct_aot_min_bytes = 1024 * 1024;
const regular_file_workers = 8;

pub const Bytes = struct {
    data: []u8,
    digest: ?[piece_digest.digest_length]u8 = null,
    mapping: ?anonymous_memory.Mapping = null,

    pub fn init(allocator: std.mem.Allocator, len: usize) error{OutOfMemory}!Bytes {
        if (try anonymous_memory.mapHugeWritable(len)) |mapping|
            return .{ .data = mapping.bytes(), .mapping = mapping };
        return .{ .data = allocator.alloc(u8, len) catch return error.OutOfMemory };
    }

    pub fn deinit(self: *Bytes, allocator: std.mem.Allocator) void {
        if (self.mapping) |mapping|
            mapping.deinit()
        else
            allocator.free(self.data);
        self.* = undefined;
    }
};

pub const PendingComponent = struct {
    io: std.Io,
    file: std.Io.File,
    stat: std.Io.File.Stat,

    pub fn deinit(self: *PendingComponent) void {
        self.file.close(self.io);
        self.* = undefined;
    }
};

pub const Input = union(enum) {
    loaded: aot_file_loader.LoadedModule,
    bytes: Bytes,

    pub fn deinit(self: *Input, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .loaded => |*loaded| loaded.deinit(),
            .bytes => |*bytes| bytes.deinit(allocator),
        }
        self.* = undefined;
    }
};

pub const Options = struct {
    hash_regular: bool = false,
    worker_limit: usize = regular_file_workers,
};

/// The component at `path`, opened, or null if it is something else. Only a regular file is
/// opened: opening and closing a pipe would take the input from the reader that comes after.
pub fn openPendingComponent(
    io: std.Io,
    dir: std.Io.Dir,
    path: []const u8,
) !?PendingComponent {
    const path_stat = dir.statFile(io, path, .{}) catch return null;
    if (path_stat.kind != .file) return null;
    const file = dir.openFile(io, path, .{}) catch return null;
    var keep_file = false;
    defer if (!keep_file) file.close(io);
    const stat = file.stat(io) catch return null;
    if (stat.kind != .file or stat.size < 8 or stat.size > max_input_bytes)
        return null;
    var prefix: [8]u8 = undefined;
    const got = file.readPositionalAll(io, &prefix, 0) catch return null;
    if (got != prefix.len or
        std.mem.readInt(u32, prefix[0..4], .little) != wamr.types.wasm_magic or
        std.mem.readInt(u32, prefix[4..8], .little) != wamr.types.component_version)
        return null;
    keep_file = true;
    return .{ .io = io, .file = file, .stat = stat };
}

fn readToEnd(
    io: std.Io,
    file: std.Io.File,
    allocator: std.mem.Allocator,
    hash: bool,
) !Bytes {
    var buffer: [64 * 1024]u8 = undefined;
    var reader = file.readerStreaming(io, &buffer);
    const data = try reader.interface.allocRemaining(allocator, .limited(max_input_bytes));
    return .{
        .data = data,
        .digest = if (hash) try piece_digest.hashBytes(allocator, data) else null,
    };
}

fn replaceUnderreported(
    io: std.Io,
    file: std.Io.File,
    allocator: std.mem.Allocator,
    hash: bool,
    old: *Bytes,
) !Bytes {
    const full = try readToEnd(io, file, allocator, hash);
    old.deinit(allocator);
    return full;
}

pub fn open(
    io: std.Io,
    dir: std.Io.Dir,
    path: []const u8,
    allocator: std.mem.Allocator,
    options: Options,
) !Input {
    const file = try dir.openFile(io, path, .{});
    defer file.close(io);
    const stat: ?std.Io.File.Stat = if (file.stat(io)) |value|
        value
    else |err| switch (err) {
        error.Streaming => null,
        else => return err,
    };
    if (stat) |value| {
        if (value.kind == .directory) return error.IsDir;
    }
    if (stat) |value| {
        if (value.kind == .file) {
            if (value.size >= direct_aot_min_bytes) {
                if (try aot_file_loader.loadOpenFileIfAotWithStat(io, file, value, allocator)) |loaded|
                    return .{ .loaded = loaded };
            }
            if (value.size > max_input_bytes) return error.StreamTooLong;
            if (value.size == 0) return .{ .bytes = try readToEnd(io, file, allocator, options.hash_regular) };
            var bytes = try Bytes.init(allocator, @intCast(value.size));
            errdefer bytes.deinit(allocator);
            bytes.digest = piece_digest.readFileInto(
                allocator,
                io,
                file,
                bytes.data,
                0,
                options.worker_limit,
                options.hash_regular,
            ) catch |err| switch (err) {
                error.FileChanged => {
                    const after_short_read = file.stat(io) catch return error.ReadFailed;
                    if (after_short_read.size != value.size or
                        after_short_read.mtime.nanoseconds != value.mtime.nanoseconds)
                        return error.FileChanged;
                    return .{ .bytes = try replaceUnderreported(
                        io,
                        file,
                        allocator,
                        options.hash_regular,
                        &bytes,
                    ) };
                },
                else => return err,
            };
            var extra: [1]u8 = undefined;
            const extra_len = file.readPositionalAll(io, &extra, value.size) catch
                return error.ReadFailed;
            if (extra_len != 0) {
                return .{ .bytes = try replaceUnderreported(
                    io,
                    file,
                    allocator,
                    options.hash_regular,
                    &bytes,
                ) };
            }
            const final_stat = file.stat(io) catch return error.ReadFailed;
            if (final_stat.size != value.size or
                final_stat.mtime.nanoseconds != value.mtime.nanoseconds)
                return error.FileChanged;
            return .{ .bytes = bytes };
        }
    }
    var buffer: [64 * 1024]u8 = undefined;
    var reader = file.readerStreaming(io, &buffer);
    const data = try reader.interface.allocRemaining(allocator, .limited(max_input_bytes));
    return .{ .bytes = .{
        .data = data,
        .digest = if (options.hash_regular) try piece_digest.hashBytes(allocator, data) else null,
    } };
}

test "regular files that report zero size are read to EOF" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    var input = try open(
        io,
        std.Io.Dir.cwd(),
        "/proc/self/status",
        std.testing.allocator,
        .{},
    );
    defer input.deinit(std.testing.allocator);
    switch (input) {
        .bytes => |bytes| try std.testing.expect(bytes.data.len > 0),
        .loaded => return error.TestUnexpectedResult,
    }
}

test "regular files whose stat size is too large are read to EOF" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    const path = "/sys/devices/system/cpu/online";
    const stat = try std.Io.Dir.cwd().statFile(io, path, .{});
    var input = try open(io, std.Io.Dir.cwd(), path, std.testing.allocator, .{});
    defer input.deinit(std.testing.allocator);
    switch (input) {
        .bytes => |bytes| {
            try std.testing.expect(bytes.data.len > 0);
            try std.testing.expect(bytes.data.len < stat.size);
        },
        .loaded => return error.TestUnexpectedResult,
    }
}

test "failed underreported reread leaves the original bytes owned" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "input", .data = "replacement" });
    const file = try tmp.dir.openFile(std.testing.io, "input", .{});
    defer file.close(std.testing.io);

    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 1 });
    var old = try Bytes.init(failing.allocator(), 1);
    defer old.deinit(failing.allocator());
    old.data[0] = 0xa5;
    try std.testing.expectError(
        error.OutOfMemory,
        replaceUnderreported(std.testing.io, file, failing.allocator(), false, &old),
    );
    try std.testing.expectEqual(@as(u8, 0xa5), old.data[0]);
}

test "a pipe is not opened to look for a component" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    if (comptime builtin.os.tag == .linux) {
        const linux = std.os.linux;
        if (linux.errno(linux.mknodat(tmp.dir.handle, "input", linux.S.IFIFO | 0o600, 0)) != .SUCCESS)
            return error.SkipZigTest;
    } else if (mkfifoat(tmp.dir.handle, "input", 0o600) != 0) return error.SkipZigTest;
    // Nobody writes to it, so opening it would not return.
    try std.testing.expectEqual(null, try openPendingComponent(std.testing.io, tmp.dir, "input"));
}

extern "c" fn mkfifoat(fd: c_int, path: [*:0]const u8, mode: std.c.mode_t) c_int;
