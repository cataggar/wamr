//! What descriptors opened below a preopen may change: which flags
//! `descriptor.open-at` reports, whether a directory may still mutate below
//! itself, and that nothing in a read-only tree changes, as in Wasmtime.
const std = @import("std");
const adapter_mod = @import("wasi_cli_adapter.zig");
const instance_mod = @import("instance.zig");

const testing = std.testing;
const io = std.Io.Threaded.global_single_threaded.io();
const A = adapter_mod.WasiCliAdapter;
const FsErrorCode = adapter_mod.FsErrorCode;
const ComponentInstance = instance_mod.ComponentInstance;
const InterfaceValue = instance_mod.InterfaceValue;

const read: u32 = 0b1;
const write: u32 = 0b10;
const mutate: u32 = 0b100000;
const o_create: u32 = 0b1;
const o_directory: u32 = 0b10;
const o_exclusive: u32 = 0b100;

const Opened = union(enum) {
    ok: u32,
    err: FsErrorCode,

    fn handle(o: Opened) !u32 {
        return switch (o) {
            .ok => |h| h,
            .err => |e| {
                std.debug.print("open-at failed: {t}\n", .{e});
                return error.TestUnexpectedResult;
            },
        };
    }

    fn failure(o: Opened) !FsErrorCode {
        return switch (o) {
            .ok => error.TestUnexpectedResult,
            .err => |e| e,
        };
    }
};

const Guest = struct {
    adapter: A,
    ci: ComponentInstance,
    opened: std.ArrayList(u32) = .empty,
    providers: std.StringHashMapUnmanaged(instance_mod.ImportBinding) = .empty,
    /// Streams to drop before the descriptors they borrow.
    streams: std.ArrayList(struct { drop: []const u8, handle: u32 }) = .empty,
    /// A preopen whose directory handle the test owns.
    borrowed: ?u32 = null,

    fn init(g: *Guest) !void {
        g.* = .{ .adapter = A.init(testing.allocator), .ci = undefined };
        try g.ci.enableTestMem(testing.allocator, 1 << 16);
    }

    fn deinit(g: *Guest) void {
        for (g.streams.items) |st| _ = g.wit(st.drop, &.{.{ .handle = st.handle }}) catch unreachable;
        g.streams.deinit(testing.allocator);
        g.providers.deinit(testing.allocator);
        for (g.opened.items) |h| if (g.adapter.fs_descriptor_table.withdraw(h)) |d| switch (d) {
            .file => |x| x.file.close(io),
            .dir => |x| x.dir.close(io),
            .preopen => {},
        };
        g.opened.deinit(testing.allocator);
        if (g.borrowed) |h| _ = g.adapter.fs_descriptor_table.withdraw(h);
        g.ci.disableTestMem();
        g.adapter.deinit();
    }

    fn str(g: *Guest, s: []const u8) InterfaceValue {
        return .{ .string = .{ .ptr = g.ci.hostAllocAndWrite(s, 1).?, .len = @intCast(s.len) } };
    }

    fn openAt(g: *Guest, dir: u32, path: []const u8, oflags: u32, flags: u32) !Opened {
        var results: [1]InterfaceValue = .{.{ .u32 = 0 }};
        try A.fsDescriptorOpenAt(&g.adapter, &g.ci, &.{ .{ .handle = dir }, .{ .u32 = 0 }, g.str(path), .{ .u32 = oflags }, .{ .u32 = flags } }, &results, testing.allocator);
        defer results[0].deinit(testing.allocator);
        const r = results[0].result_val;
        if (!r.is_ok) return .{ .err = @fromBackingInt(@intCast(r.payload.?.*.variant_val.discriminant)) };
        try g.opened.append(testing.allocator, r.payload.?.*.handle);
        return .{ .ok = r.payload.?.*.handle };
    }

    fn mkdirAt(g: *Guest, dir: u32, path: []const u8) !?FsErrorCode {
        var results: [1]InterfaceValue = .{.{ .u32 = 0 }};
        try A.fsDescriptorCreateDirectoryAt(&g.adapter, &g.ci, &.{ .{ .handle = dir }, g.str(path) }, &results, testing.allocator);
        defer results[0].deinit(testing.allocator);
        const r = results[0].result_val;
        if (!r.is_ok) return @fromBackingInt(@intCast(r.payload.?.*.variant_val.discriminant));
        return null;
    }

    fn flagBits(g: *Guest, h: u32) u32 {
        return g.adapter.fs_descriptor_table.unsafeGetPtrForTest(h).?.*.flags().toBits();
    }

    /// Calls `wasi:filesystem/types@0.2.6` function `name`: its error code,
    /// or null if it succeeded (or returns no result). A stream it returns
    /// is dropped in `deinit`.
    fn wit(g: *Guest, name: []const u8, args: []const InterfaceValue) !?FsErrorCode {
        if (g.providers.count() == 0) {
            try g.adapter.populateWasiFilesystemTypes(&g.providers, "wasi:filesystem/types@0.2.6");
            try g.adapter.populateWasiCliRun(&g.providers, "wasi:cli/stdout@0.2.6", "wasi:io/streams@0.2.6");
        }
        const io_stream = std.mem.endsWith(u8, name, "input-stream") or std.mem.endsWith(u8, name, "output-stream");
        const iface = if (io_stream) &g.adapter.io_streams_iface else &g.adapter.fs_types_iface;
        const f = iface.members.get(name).?.func;
        var results: [1]InterfaceValue = .{.{ .u32 = 0 }};
        try f.call.?(f.context, &g.ci, args, &results, testing.allocator);
        if (std.mem.startsWith(u8, name, "[resource-drop]")) return null;
        defer results[0].deinit(testing.allocator);
        const r = results[0].result_val;
        if (!r.is_ok) return @fromBackingInt(@intCast(r.payload.?.*.variant_val.discriminant));
        const drop: ?[]const u8 = if (std.mem.endsWith(u8, name, "via-stream"))
            (if (std.mem.startsWith(u8, name, "[method]descriptor.read")) "[resource-drop]input-stream" else "[resource-drop]output-stream")
        else if (std.mem.eql(u8, name, "[method]descriptor.read-directory"))
            "[resource-drop]directory-entry-stream"
        else
            null;
        if (drop) |d| try g.streams.append(testing.allocator, .{ .drop = d, .handle = r.payload.?.*.handle });
        return null;
    }

    /// `set-times` (no path) or `set-times-at` to `secs` seconds, with
    /// the seconds of 0.2 (`u64`) or 0.3 (`s64`).
    fn setTimes(g: *Guest, h: u32, path: ?[]const u8, secs: i64, p3: bool) !?FsErrorCode {
        const fields = [_]InterfaceValue{ if (p3) .{ .s64 = secs } else .{ .u64 = @intCast(secs) }, .{ .u32 = 0 } };
        const record: InterfaceValue = .{ .record_val = &fields };
        const stamp: InterfaceValue = .{ .variant_val = .{ .discriminant = 2, .payload = &record } };
        if (path) |p| return g.wit("[method]descriptor.set-times-at", &.{ .{ .handle = h }, .{ .u32 = 0 }, g.str(p), stamp, stamp });
        return g.wit("[method]descriptor.set-times", &.{ .{ .handle = h }, stamp, stamp });
    }
};

fn mtimeSecs(dir: std.Io.Dir, path: []const u8) !i64 {
    const st = try dir.statFile(io, path, .{ .follow_symlinks = false });
    return @intCast(@divFloor(st.mtime.nanoseconds, std.time.ns_per_s));
}

test "component paths: open-at a sub-directory keeps the mutation capability of its base" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDir(io, "sub", .default_dir);

    var g: Guest = undefined;
    try g.init();
    defer g.deinit();
    const pre = try g.adapter.addPreopen("/", try tmp.dir.openDir(io, ".", .{ .iterate = true }));

    // The Preview 1 adapter opens directories without `mutate-directory`.
    const sub = try (try g.openAt(pre, "sub", o_directory, 0)).handle();
    try testing.expectEqual(read, g.flagBits(sub));
    _ = try (try g.openAt(sub, "x", o_create | o_exclusive, write)).handle();
    try testing.expectEqual(@as(?FsErrorCode, null), try g.mkdirAt(sub, "d"));

    const d = try (try g.openAt(sub, "d", 0, read)).handle();
    try testing.expectEqual(read, g.flagBits(d));
    _ = try (try g.openAt(d, "y", o_create, write)).handle();

    const asked = try (try g.openAt(pre, "sub", o_directory, read | mutate)).handle();
    try testing.expectEqual(read | mutate, g.flagBits(asked));
}

test "component paths: open-at a sub-directory of a read-only base stays read-only" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDir(io, "sub", .default_dir);

    var g: Guest = undefined;
    try g.init();
    defer g.deinit();
    const ro = try g.adapter.pushFsDescriptor(.{ .preopen = .{ .dir = tmp.dir, .flags = .{ .read = true } } });
    defer _ = g.adapter.fs_descriptor_table.withdraw(ro);

    const sub = try (try g.openAt(ro, "sub", o_directory, 0)).handle();
    try testing.expectEqual(FsErrorCode.read_only, try (try g.openAt(sub, "x", o_create, write)).failure());
    try testing.expectEqual(@as(?FsErrorCode, .read_only), try g.mkdirAt(sub, "d"));
    try testing.expectEqual(FsErrorCode.read_only, try (try g.openAt(ro, "sub", o_directory, mutate)).failure());
}

test "component paths: set-times and set-times-at change files and directories of a writable tree" {
    for ([_]bool{ false, true }) |p3| {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "f", .data = "hello" });
        try tmp.dir.createDir(io, "d", .default_dir);

        var g: Guest = undefined;
        try g.init();
        defer g.deinit();
        const pre = try g.adapter.addPreopen("/", try tmp.dir.openDir(io, ".", .{ .iterate = true }));

        // Opened only for reading: the tree decides, as in Wasmtime.
        const f = try (try g.openAt(pre, "f", 0, read)).handle();
        try testing.expectEqual(@as(?FsErrorCode, null), try g.setTimes(f, null, 1_000_000, p3));
        try testing.expectEqual(@as(i64, 1_000_000), try mtimeSecs(tmp.dir, "f"));
        try testing.expectEqual(@as(?FsErrorCode, null), try g.setTimes(pre, "f", 2_000_000, p3));
        try testing.expectEqual(@as(i64, 2_000_000), try mtimeSecs(tmp.dir, "f"));

        try testing.expectEqual(@as(?FsErrorCode, null), try g.setTimes(pre, "d", 3_000_000, p3));
        try testing.expectEqual(@as(i64, 3_000_000), try mtimeSecs(tmp.dir, "d"));
        const d = try (try g.openAt(pre, "d", o_directory, 0)).handle();
        try testing.expectEqual(@as(?FsErrorCode, null), try g.setTimes(d, null, 4_000_000, p3));
        try testing.expectEqual(@as(i64, 4_000_000), try mtimeSecs(tmp.dir, "d"));
    }
}

test "component paths: nothing in a read-only tree changes, as in Wasmtime" {
    for ([_]bool{ false, true }) |p3| {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{ .sub_path = "f", .data = "hello" });
        try tmp.dir.createDir(io, "d", .default_dir);
        try tmp.dir.createDir(io, "e", .default_dir);
        const f_mtime = try mtimeSecs(tmp.dir, "f");
        const d_mtime = try mtimeSecs(tmp.dir, "d");

        var g: Guest = undefined;
        try g.init();
        defer g.deinit();
        const ro = try g.adapter.pushFsDescriptor(.{ .preopen = .{ .dir = tmp.dir, .flags = .{ .read = true } } });
        g.borrowed = ro;

        const f = try (try g.openAt(ro, "f", 0, read)).handle();
        const d = try (try g.openAt(ro, "d", o_directory, 0)).handle();
        // The WIT prescribes `read-only` here, Wasmtime says `not-permitted`.
        const np: ?FsErrorCode = .read_only;
        try testing.expectEqual(np, try g.setTimes(f, null, 1_000_000, p3));
        try testing.expectEqual(np, try g.setTimes(d, null, 1_000_000, p3));
        try testing.expectEqual(np, try g.setTimes(ro, null, 1_000_000, p3));
        try testing.expectEqual(np, try g.setTimes(ro, "f", 1_000_000, p3));
        try testing.expectEqual(np, try g.setTimes(ro, "d", 1_000_000, p3));
        try testing.expectEqual(np, try g.setTimes(d, ".", 1_000_000, p3));
        try testing.expectEqual(np, try g.wit("[method]descriptor.set-size", &.{ .{ .handle = f }, .{ .u64 = 0 } }));
        try testing.expectEqual(np, try g.wit("[method]descriptor.write", &.{ .{ .handle = f }, .{ .list = .{ .ptr = g.ci.hostAllocAndWrite("x", 1).?, .len = 1 } }, .{ .u64 = 0 } }));
        try testing.expectEqual(np, try g.wit("[method]descriptor.write-via-stream", &.{ .{ .handle = f }, .{ .u64 = 0 } }));
        try testing.expectEqual(np, try g.wit("[method]descriptor.append-via-stream", &.{.{ .handle = f }}));
        try testing.expectEqual(np, try g.mkdirAt(ro, "n"));
        try testing.expectEqual(np, try g.wit("[method]descriptor.unlink-file-at", &.{ .{ .handle = ro }, g.str("f") }));
        try testing.expectEqual(np, try g.wit("[method]descriptor.remove-directory-at", &.{ .{ .handle = ro }, g.str("e") }));
        try testing.expectEqual(np, try g.wit("[method]descriptor.rename-at", &.{ .{ .handle = ro }, g.str("f"), .{ .handle = ro }, g.str("g") }));
        try testing.expectEqual(np, try g.wit("[method]descriptor.link-at", &.{ .{ .handle = ro }, .{ .u32 = 0 }, g.str("f"), .{ .handle = ro }, g.str("l") }));
        try testing.expectEqual(np, try g.wit("[method]descriptor.symlink-at", &.{ .{ .handle = ro }, g.str("f"), g.str("s") }));
        try testing.expectEqual(FsErrorCode.read_only, try (try g.openAt(ro, "f", 0b1000, read)).failure());
        try testing.expectEqual(FsErrorCode.read_only, try (try g.openAt(ro, "f", 0, write)).failure());
        try testing.expectEqual(FsErrorCode.read_only, try (try g.openAt(ro, "n", o_create, read)).failure());

        // Reading still works.
        const f_arg: InterfaceValue = .{ .handle = f };
        try testing.expectEqual(@as(?FsErrorCode, null), try g.wit("[method]descriptor.stat", &.{f_arg}));
        try testing.expectEqual(@as(?FsErrorCode, null), try g.wit("[method]descriptor.stat-at", &.{ .{ .handle = ro }, .{ .u32 = 0 }, g.str("f") }));
        try testing.expectEqual(@as(?FsErrorCode, null), try g.wit("[method]descriptor.metadata-hash", &.{f_arg}));
        try testing.expectEqual(@as(?FsErrorCode, null), try g.wit("[method]descriptor.metadata-hash-at", &.{ .{ .handle = ro }, .{ .u32 = 0 }, g.str("f") }));
        try testing.expectEqual(@as(?FsErrorCode, null), try g.wit("[method]descriptor.read", &.{ f_arg, .{ .u64 = 5 }, .{ .u64 = 0 } }));
        try testing.expectEqual(@as(?FsErrorCode, null), try g.wit("[method]descriptor.read-via-stream", &.{ f_arg, .{ .u64 = 0 } }));
        try testing.expectEqual(@as(?FsErrorCode, null), try g.wit("[method]descriptor.read-directory", &.{.{ .handle = ro }}));
        try testing.expectEqual(@as(?FsErrorCode, null), try g.wit("[method]descriptor.sync", &.{f_arg}));
        try testing.expectEqual(@as(?FsErrorCode, null), try g.wit("[method]descriptor.sync-data", &.{f_arg}));
        try testing.expectEqual(@as(?FsErrorCode, null), try g.wit("[method]descriptor.advise", &.{ f_arg, .{ .u64 = 0 }, .{ .u64 = 0 }, .{ .u32 = 0 } }));
        try testing.expectEqual(@as(?FsErrorCode, null), try g.wit("[method]descriptor.get-flags", &.{f_arg}));
        try testing.expectEqual(read, g.flagBits(f));

        // Nothing changed.
        try testing.expectEqual(f_mtime, try mtimeSecs(tmp.dir, "f"));
        try testing.expectEqual(d_mtime, try mtimeSecs(tmp.dir, "d"));
        var buf: [16]u8 = undefined;
        try testing.expectEqualStrings("hello", try tmp.dir.readFile(io, "f", &buf));
        for ([_][]const u8{ "n", "g", "l", "s" }) |name|
            try testing.expectError(error.FileNotFound, tmp.dir.statFile(io, name, .{ .follow_symlinks = false }));
        _ = try tmp.dir.statFile(io, "e", .{});
    }
}
