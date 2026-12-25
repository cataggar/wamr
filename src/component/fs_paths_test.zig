const std = @import("std");
const builtin = @import("builtin");
const adapter_mod = @import("wasi_cli_adapter.zig");
const instance_mod = @import("instance.zig");
const beneath_test = @import("../wasi/beneath_test.zig");

const testing = std.testing;
const io = std.Io.Threaded.global_single_threaded.io();
const A = adapter_mod.WasiCliAdapter;
const FsErrorCode = adapter_mod.FsErrorCode;
const ComponentInstance = instance_mod.ComponentInstance;
const InterfaceValue = instance_mod.InterfaceValue;
const Tree = beneath_test.Tree;
const Mode = beneath_test.Mode;

const Call = *const fn (?*anyopaque, *ComponentInstance, []const InterfaceValue, []InterfaceValue, std.mem.Allocator) anyerror!void;

/// The tree's start directory as a preopen, called the way the canonical
/// ABI calls the `descriptor.*-at` methods.
const Guest = struct {
    adapter: A,
    ci: ComponentInstance,
    pre: u32,

    fn init(g: *Guest, t: *Tree) !void {
        g.adapter = A.init(testing.allocator);
        errdefer g.adapter.deinit();
        g.ci = undefined;
        try g.ci.enableTestMem(testing.allocator, 1 << 16);
        g.pre = try g.adapter.pushFsDescriptor(.{ .preopen = .{
            .dir = t.pre,
            .flags = .{ .read = true, .write = true, .mutate_directory = true },
        } });
    }

    fn deinit(g: *Guest) void {
        _ = g.adapter.fs_descriptor_table.withdraw(g.pre);
        g.ci.disableTestMem();
        g.adapter.deinit();
    }

    fn str(g: *Guest, s: []const u8) InterfaceValue {
        const ptr = g.ci.hostAllocAndWrite(if (s.len == 0) "x" else s, 1).?;
        return .{ .string = .{ .ptr = ptr, .len = @intCast(s.len) } };
    }

    /// Calls `f` and returns null on success or the error code. A new
    /// descriptor is closed again, or returned through `opened`.
    fn call(g: *Guest, f: Call, args: []const InterfaceValue, opened: ?*u32) !?FsErrorCode {
        var results: [1]InterfaceValue = .{.{ .u32 = 0 }};
        try f(&g.adapter, &g.ci, args, &results, testing.allocator);
        defer results[0].deinit(testing.allocator);
        const r = results[0].result_val;
        if (!r.is_ok) return @fromBackingInt(@intCast(r.payload.?.*.variant_val.discriminant));
        if (r.payload) |p| if (p.* == .handle) {
            if (opened) |o| {
                o.* = p.handle;
            } else if (g.adapter.fs_descriptor_table.withdraw(p.handle)) |d| switch (d) {
                .file => |x| x.file.close(io),
                .dir => |x| x.dir.close(io),
                .preopen => {},
            };
        };
        return null;
    }

    fn open(g: *Guest, dir: u32, path: []const u8, follow: bool, oflags: u32) !?FsErrorCode {
        return g.call(A.fsDescriptorOpenAt, &.{ .{ .handle = dir }, .{ .u32 = @intFromBool(follow) }, g.str(path), .{ .u32 = oflags }, .{ .u32 = 0b100011 } }, null);
    }

    fn stat(g: *Guest, dir: u32, path: []const u8, follow: bool) !?FsErrorCode {
        return g.call(A.fsDescriptorStatAt, &.{ .{ .handle = dir }, .{ .u32 = @intFromBool(follow) }, g.str(path) }, null);
    }

    fn hash(g: *Guest, dir: u32, path: []const u8, follow: bool) !?FsErrorCode {
        return g.call(A.fsDescriptorMetadataHashAt, &.{ .{ .handle = dir }, .{ .u32 = @intFromBool(follow) }, g.str(path) }, null);
    }

    fn times(g: *Guest, dir: u32, path: []const u8, follow: bool) !?FsErrorCode {
        const now: InterfaceValue = .{ .variant_val = .{ .discriminant = 1, .payload = null } };
        return g.call(A.fsDescriptorSetTimesAt, &.{ .{ .handle = dir }, .{ .u32 = @intFromBool(follow) }, g.str(path), now, now }, null);
    }

    fn one(g: *Guest, f: Call, dir: u32, path: []const u8) !?FsErrorCode {
        return g.call(f, &.{ .{ .handle = dir }, g.str(path) }, null);
    }

    fn two(g: *Guest, f: Call, dir: u32, a: []const u8, b: []const u8) !?FsErrorCode {
        return g.call(f, &.{ .{ .handle = dir }, g.str(a), .{ .handle = dir }, g.str(b) }, null);
    }

    fn link(g: *Guest, dir: u32, a: []const u8, b: []const u8, follow: bool) !?FsErrorCode {
        return g.call(A.fsDescriptorLinkAt, &.{ .{ .handle = dir }, .{ .u32 = @intFromBool(follow) }, g.str(a), .{ .handle = dir }, g.str(b) }, null);
    }

    fn symlink(g: *Guest, dir: u32, target: []const u8, path: []const u8) !?FsErrorCode {
        return g.call(A.fsDescriptorSymlinkAt, &.{ .{ .handle = dir }, g.str(target), g.str(path) }, null);
    }
};

fn expectCode(want: ?FsErrorCode, got: ?FsErrorCode, what: []const u8) !void {
    if (want != got) std.debug.print("{s}: {?t}, expected {?t}\n", .{ what, got, want });
    try testing.expectEqual(want, got);
}

const create = 0b0001;
const directory = 0b0010;

test "component paths: every method refuses paths that leave the preopen" {
    try beneath_test.bothModes(struct {
        fn run(_: Mode) !void {
            var t = try Tree.init();
            defer t.deinit();
            var g: Guest = undefined;
            try g.init(&t);
            defer g.deinit();
            const d = g.pre;
            const np: ?FsErrorCode = .not_permitted;
            // `..` that climbs above the preopen, a link to the parent first
            // and in the middle, an absolute link and a link to a sibling.
            const plain = [_][]const u8{ "../secret.txt", "a/../../secret.txt" };
            const linked = [_][]const u8{ "up/secret.txt", "sub/par/../secret.txt", "abs/etc", "sib/o.txt", "a/b/two/../secret.txt" };
            const leaving: []const []const u8 = if (t.links) &(plain ++ linked) else &plain;
            for (leaving) |p| {
                try expectCode(np, try g.open(d, p, true, 0), p);
                try expectCode(np, try g.open(d, p, false, create), p);
                try expectCode(np, try g.stat(d, p, false), p);
                try expectCode(np, try g.hash(d, p, false), p);
                try expectCode(np, try g.times(d, p, false), p);
                try expectCode(np, try g.one(A.fsDescriptorCreateDirectoryAt, d, p), p);
                try expectCode(np, try g.one(A.fsDescriptorUnlinkFileAt, d, p), p);
                try expectCode(np, try g.one(A.fsDescriptorRemoveDirectoryAt, d, p), p);
                try expectCode(np, try g.one(A.fsDescriptorReadlinkAt, d, p), p);
                try expectCode(np, try g.two(A.fsDescriptorRenameAt, d, p, "stolen"), p);
                try expectCode(np, try g.two(A.fsDescriptorRenameAt, d, "in.txt", p), p);
                try expectCode(np, try g.link(d, p, "hl", false), p);
                try expectCode(np, try g.link(d, "in.txt", p, false), p);
                try expectCode(np, try g.symlink(d, "x", p), p);
            }
            try t.outsideIntact();
            try t.needLinks();
            for ([_][]const u8{ "up", "sub/esc", "abs" }) |p| {
                try expectCode(np, try g.open(d, p, true, 0), p);
                try expectCode(np, try g.stat(d, p, true), p);
                try expectCode(np, try g.hash(d, p, true), p);
                try expectCode(np, try g.times(d, p, true), p);
                try expectCode(np, try g.link(d, p, "hl", true), p);
            }
            try expectCode(np, try g.open(d, "dangleout", true, create), "create through dangleout");
            try expectCode(.loop, try g.open(d, "dangleout", false, create), "create, no follow");
            try expectCode(np, try g.stat(d, "up/", false), "stat up/");
            try t.outsideIntact();
        }
    }.run);
}

test "component paths: dot-dot and links that stay inside work" {
    try beneath_test.bothModes(struct {
        fn run(_: Mode) !void {
            var t = try Tree.init();
            defer t.deinit();
            var g: Guest = undefined;
            try g.init(&t);
            defer g.deinit();
            const d = g.pre;
            try expectCode(null, try g.open(d, "a/../in.txt", false, 0), "a/../in.txt");
            try expectCode(.invalid, try g.one(A.fsDescriptorRemoveDirectoryAt, d, "a/.."), "rmdir a/..");
            try expectCode(.not_permitted, try g.one(A.fsDescriptorRemoveDirectoryAt, d, ".."), "rmdir ..");
            try t.needLinks();
            for ([_][]const u8{ "ok/x.txt", "a/b/two/in.txt", "l1/x.txt" }) |p| {
                try expectCode(null, try g.open(d, p, false, 0), p);
            }
            try expectCode(null, try g.open(d, "sub/back", true, 0), "sub/back");
            try expectCode(.loop, try g.open(d, "sub/back", false, 0), "sub/back, no follow");
            try expectCode(.loop, try g.open(d, "l0/x.txt", false, 0), "41 links");
            try expectCode(.loop, try g.open(d, "loop1", true, 0), "loop");
            try expectCode(null, try g.one(A.fsDescriptorCreateDirectoryAt, d, "ok/new"), "mkdir ok/new");
            try expectCode(null, try g.two(A.fsDescriptorRenameAt, d, "sub/new", "a/../moved"), "rename");
            try expectCode(null, try g.one(A.fsDescriptorRemoveDirectoryAt, d, "sub/par/moved"), "rmdir");
            // The standard library does neither on Windows.
            const unsupported: ?FsErrorCode = if (builtin.os.tag == .windows) .unsupported else null;
            try expectCode(unsupported, try g.link(d, "okf", "hard", true), "link okf");
            try expectCode(unsupported, try g.times(d, "sub/back", true), "set-times-at");
            try expectCode(null, try g.one(A.fsDescriptorUnlinkFileAt, d, "sub/par/ok/x.txt"), "unlink");
            try expectCode(null, try g.open(d, "dangle", true, create), "create through dangle");
            try t.outsideIntact();
        }
    }.run);
}

test "component paths: links made by the guest and descriptors of subdirectories" {
    try beneath_test.bothModes(struct {
        fn run(_: Mode) !void {
            var t = try Tree.init();
            defer t.deinit();
            var g: Guest = undefined;
            try g.init(&t);
            defer g.deinit();
            const d = g.pre;
            try t.needLinks();
            try expectCode(null, try g.symlink(d, "..", "gup"), "symlink ..");
            try expectCode(.not_permitted, try g.open(d, "gup/secret.txt", false, 0), "gup/secret.txt");
            try expectCode(.not_permitted, try g.one(A.fsDescriptorUnlinkFileAt, d, "gup/secret.txt"), "unlink");
            var sub: u32 = 0;
            try expectCode(null, try g.call(A.fsDescriptorOpenAt, &.{ .{ .handle = d }, .{ .u32 = 0 }, g.str("sub"), .{ .u32 = directory }, .{ .u32 = 0b100001 } }, &sub), "open sub");
            try expectCode(null, try g.open(sub, "x.txt", false, 0), "x.txt");
            try expectCode(.not_permitted, try g.open(sub, "../in.txt", false, 0), "../in.txt");
            try expectCode(.not_permitted, try g.open(sub, "back", true, 0), "back");
            try expectCode(.not_permitted, try g.one(A.fsDescriptorCreateDirectoryAt, sub, "par/escdir"), "mkdir");
            try t.outsideIntact();
        }
    }.run);
}
