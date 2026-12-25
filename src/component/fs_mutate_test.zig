//! `descriptor.open-at` on a directory: which flags the new descriptor
//! reports and whether it may still mutate below itself.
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

    fn init(g: *Guest) !void {
        g.* = .{ .adapter = A.init(testing.allocator), .ci = undefined };
        try g.ci.enableTestMem(testing.allocator, 1 << 16);
    }

    fn deinit(g: *Guest) void {
        for (g.opened.items) |h| if (g.adapter.fs_descriptor_table.withdraw(h)) |d| switch (d) {
            .file => |x| x.file.close(io),
            .dir => |x| x.dir.close(io),
            .preopen => {},
        };
        g.opened.deinit(testing.allocator);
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
};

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
