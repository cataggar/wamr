const std = @import("std");
const builtin = @import("builtin");
const beneath = @import("beneath.zig");

const testing = std.testing;
const io = testing.io;
const Dir = std.Io.Dir;
const Resolver = beneath.Resolver;

pub const Mode = enum { kernel, walk };

/// Runs `body` with the parent directory resolved by `openat2` (Linux) and
/// by the walk, which must give the same results.
pub fn bothModes(comptime body: fn (Mode) anyerror!void) !void {
    const saved = beneath.openat2_state.load(.monotonic);
    defer beneath.openat2_state.store(saved, .monotonic);
    inline for (.{ Mode.kernel, Mode.walk }) |mode| {
        beneath.openat2_state.store(if (mode == .kernel) saved else .unavailable, .monotonic);
        try body(mode);
    }
}

/// root/secret.txt, root/other/o.txt and root/pre, the start directory:
///   in.txt  a/b/c/d/f.txt  sub/x.txt  up -> ..  abs -> /  ok -> sub
///   okf -> sub/x.txt  loop1 <-> loop2  sub/back -> ../in.txt
///   sub/esc -> ../../secret.txt  sub/par -> ..  a/b/two -> ../..
///   dangle -> nothere  dangleout -> ../newfile  sib -> ../other
///   l0 -> l1 -> ... -> l40 -> sub (41 links from l0)
/// The links are missing where the host cannot make them (`links` false).
pub const Tree = struct {
    tmp: testing.TmpDir,
    pre: Dir,
    links: bool,

    pub fn init() !Tree {
        var tmp = testing.tmpDir(.{});
        errdefer tmp.cleanup();
        const root = tmp.dir;
        try root.writeFile(io, .{ .sub_path = "secret.txt", .data = "OUTSIDE" });
        try root.createDirPath(io, "other");
        try root.writeFile(io, .{ .sub_path = "other/o.txt", .data = "OTHER" });
        try root.createDirPath(io, "pre/a/b/c/d");
        try root.createDirPath(io, "pre/sub");
        try root.writeFile(io, .{ .sub_path = "pre/in.txt", .data = "INSIDE" });
        try root.writeFile(io, .{ .sub_path = "pre/a/b/c/d/f.txt", .data = "DEEP" });
        try root.writeFile(io, .{ .sub_path = "pre/sub/x.txt", .data = "SUBX" });
        const pre = try root.openDir(io, "pre", .{ .iterate = true });
        errdefer pre.close(io);
        const links = [_][2][]const u8{
            .{ "..", "up" },              .{ "/", "abs" },
            .{ "sub", "ok" },             .{ "sub/x.txt", "okf" },
            .{ "loop2", "loop1" },        .{ "loop1", "loop2" },
            .{ "../in.txt", "sub/back" }, .{ "../../secret.txt", "sub/esc" },
            .{ "..", "sub/par" },         .{ "../..", "a/b/two" },
            .{ "nothere", "dangle" },     .{ "../newfile", "dangleout" },
            .{ "../other", "sib" },
        };
        pre.symLink(io, links[0][0], links[0][1], .{}) catch return .{ .tmp = tmp, .pre = pre, .links = false };
        for (links[1..]) |l| try pre.symLink(io, l[0], l[1], .{});
        var name_buf: [8]u8 = undefined;
        var target_buf: [8]u8 = undefined;
        for (0..41) |i| {
            const name = try std.fmt.bufPrint(&name_buf, "l{d}", .{i});
            const target = if (i == 40) "sub" else try std.fmt.bufPrint(&target_buf, "l{d}", .{i + 1});
            try pre.symLink(io, target, name, .{});
        }
        return .{ .tmp = tmp, .pre = pre, .links = true };
    }

    pub fn needLinks(t: *const Tree) !void {
        if (!t.links) return error.SkipZigTest;
    }

    pub fn deinit(t: *Tree) void {
        t.pre.close(io);
        t.tmp.cleanup();
    }

    pub fn outsideIntact(t: *Tree) !void {
        var buf: [16]u8 = undefined;
        try testing.expectEqualStrings("OUTSIDE", try t.tmp.dir.readFile(io, "secret.txt", &buf));
        try testing.expectError(error.FileNotFound, t.tmp.dir.statFile(io, "newfile", .{}));
        try testing.expectError(error.FileNotFound, t.tmp.dir.statFile(io, "planted", .{}));
        try testing.expectError(error.FileNotFound, t.tmp.dir.statFile(io, "other/planted", .{}));
    }
};

fn readVia(start: Dir, path: []const u8, follow: bool, buf: []u8) ![]u8 {
    var r: Resolver = undefined;
    try r.init(io, start, path);
    defer r.deinit();
    const f = try beneath.openFile(&r, .{ .follow_symlinks = follow });
    defer f.close(io);
    const n = try f.readPositionalAll(io, buf, 0);
    return buf[0..n];
}

fn expectRead(start: Dir, path: []const u8, follow: bool, want: []const u8) !void {
    var buf: [32]u8 = undefined;
    const got = readVia(start, path, follow, &buf) catch |err| {
        std.debug.print("{s}: {t}\n", .{ path, err });
        return err;
    };
    try testing.expectEqualStrings(want, got);
}

fn expectReadError(start: Dir, path: []const u8, follow: bool, want: anyerror) !void {
    var buf: [32]u8 = undefined;
    if (readVia(start, path, follow, &buf)) |got| {
        std.debug.print("{s}: read \"{s}\", expected {t}\n", .{ path, got, want });
        return error.TestUnexpectedResult;
    } else |err| {
        if (err != want) std.debug.print("{s}: {t}, expected {t}\n", .{ path, err, want });
        try testing.expectEqual(want, err);
    }
}

fn statVia(start: Dir, path: []const u8, follow: bool) !std.Io.File.Stat {
    var r: Resolver = undefined;
    try r.init(io, start, path);
    defer r.deinit();
    return beneath.statFile(&r, follow);
}

test "beneath: paths that stay inside resolve as before" {
    try bothModes(struct {
        fn run(_: Mode) !void {
            var t = try Tree.init();
            defer t.deinit();
            try expectRead(t.pre, "in.txt", false, "INSIDE");
            try expectRead(t.pre, "a/b/c/d/f.txt", false, "DEEP");
            try expectRead(t.pre, "a/../in.txt", false, "INSIDE");
            try expectRead(t.pre, "./a//b/./c/../c/d/f.txt", false, "DEEP");
            try testing.expectEqual(.directory, (try statVia(t.pre, "a/..", false)).kind);
            try testing.expectEqual(.directory, (try statVia(t.pre, ".", false)).kind);
            try t.needLinks();
            try expectRead(t.pre, "ok/x.txt", false, "SUBX");
            try expectRead(t.pre, "okf", true, "SUBX");
            try expectRead(t.pre, "sub/back", true, "INSIDE");
            try expectRead(t.pre, "a/b/two/in.txt", false, "INSIDE");
            try expectRead(t.pre, "l1/x.txt", false, "SUBX");
            try testing.expectEqual(.directory, (try statVia(t.pre, "ok/", false)).kind);
            try testing.expectEqual(.sym_link, (try statVia(t.pre, "up", false)).kind);
        }
    }.run);
}

test "beneath: dot-dot, absolute names and links never leave the start" {
    try bothModes(struct {
        fn run(_: Mode) !void {
            var t = try Tree.init();
            defer t.deinit();
            for ([_][]const u8{ "../secret.txt", "a/../../secret.txt", "..", "/etc/hostname" }) |p| {
                try expectReadError(t.pre, p, true, error.Escape);
            }
            try testing.expectError(error.Escape, statVia(t.pre, "a/b/c/d/../../../../..", false));
            try t.needLinks();
            for ([_][]const u8{
                "up/secret.txt", "sub/par/../secret.txt", "a/b/two/../secret.txt",
                "sib/o.txt",     "abs/etc/hostname",
            }) |p| try expectReadError(t.pre, p, true, error.Escape);
            try expectReadError(t.pre, "sub/esc", true, error.Escape);
            try expectReadError(t.pre, "sub/esc", false, error.SymLinkLoop);
            try testing.expectError(error.Escape, statVia(t.pre, "up", true));
            try testing.expectError(error.Escape, statVia(t.pre, "up/", false));
            try t.outsideIntact();
        }
    }.run);
}

test "beneath: link loops and the link limit" {
    try bothModes(struct {
        fn run(_: Mode) !void {
            var t = try Tree.init();
            defer t.deinit();
            try t.needLinks();
            try expectReadError(t.pre, "loop1", true, error.SymLinkLoop);
            try expectReadError(t.pre, "loop1/x", false, error.SymLinkLoop);
            // l1 needs 40 links to reach sub, l0 needs 41.
            try expectRead(t.pre, "l1/x.txt", false, "SUBX");
            try expectReadError(t.pre, "l0/x.txt", false, error.SymLinkLoop);
            try testing.expectEqual(.directory, (try statVia(t.pre, "l1", true)).kind);
            try testing.expectError(error.SymLinkLoop, statVia(t.pre, "l0", true));
        }
    }.run);
}

test "beneath: trailing separators" {
    try bothModes(struct {
        fn run(_: Mode) !void {
            var t = try Tree.init();
            defer t.deinit();
            try expectReadError(t.pre, "in.txt/", true, error.NotDir);
            try expectReadError(t.pre, "in.txt/x", true, error.NotDir);
            try testing.expectEqual(.directory, (try statVia(t.pre, "sub//", false)).kind);
            try t.needLinks();
            try testing.expectError(error.NotDir, statVia(t.pre, "okf/", false));
        }
    }.run);
}

test "beneath: changes through links that leave are refused" {
    try bothModes(struct {
        fn run(_: Mode) !void {
            var t = try Tree.init();
            defer t.deinit();
            const pre = t.pre;
            var r: Resolver = undefined;
            var r2: Resolver = undefined;

            try r.init(io, pre, "../newdir");
            try testing.expectError(error.Escape, beneath.createDir(&r, .default_dir));
            r.deinit();
            try r.init(io, pre, "in.txt");
            try r2.init(io, pre, "a/../../planted");
            try testing.expectError(error.Escape, beneath.rename(&r, &r2));
            r.deinit();
            r2.deinit();
            try t.outsideIntact();
            try t.needLinks();

            for ([_][]const u8{ "up/newdir", "../newdir", "sib/newdir" }) |p| {
                try r.init(io, pre, p);
                defer r.deinit();
                try testing.expectError(error.Escape, beneath.createDir(&r, .default_dir));
            }
            for ([_][]const u8{ "up/secret.txt", "../secret.txt", "sub/par/../secret.txt" }) |p| {
                try r.init(io, pre, p);
                defer r.deinit();
                try testing.expectError(error.Escape, beneath.deleteFile(&r));
            }
            try r.init(io, pre, "up/other");
            try testing.expectError(error.Escape, beneath.deleteDir(&r));
            r.deinit();

            try r.init(io, pre, "in.txt");
            try r2.init(io, pre, "up/planted");
            try testing.expectError(error.Escape, beneath.rename(&r, &r2));
            r.deinit();
            r2.deinit();
            try r.init(io, pre, "up/secret.txt");
            try r2.init(io, pre, "stolen");
            try testing.expectError(error.Escape, beneath.rename(&r, &r2));
            r.deinit();
            r2.deinit();

            try r.init(io, pre, "in.txt");
            try r2.init(io, pre, "sib/planted");
            try testing.expectError(error.Escape, beneath.hardLink(&r, &r2, false));
            r.deinit();
            r2.deinit();
            try r.init(io, pre, "sub/esc");
            try r2.init(io, pre, "hl");
            try testing.expectError(error.Escape, beneath.hardLink(&r, &r2, true));
            r.deinit();
            r2.deinit();

            try r.init(io, pre, "up/planted");
            try testing.expectError(error.Escape, beneath.symLink(&r, "x"));
            r.deinit();

            var buf: [64]u8 = undefined;
            try r.init(io, pre, "up/pre/up");
            try testing.expectError(error.Escape, beneath.readLink(&r, &buf));
            r.deinit();

            // Creating through a dangling link that points outside.
            try r.init(io, pre, "dangleout");
            try testing.expectError(error.Escape, beneath.createFile(&r, .{}, true));
            r.deinit();
            try r.init(io, pre, "dangleout");
            try testing.expectError(error.SymLinkLoop, beneath.createFile(&r, .{}, false));
            r.deinit();
            try r.init(io, pre, "up/newfile");
            try testing.expectError(error.Escape, beneath.createFile(&r, .{}, true));
            r.deinit();

            try r.init(io, pre, "sub/esc");
            try testing.expectError(error.Escape, beneath.setTimestamps(&r, .{ .follow_symlinks = true, .modify_timestamp = .now }));
            r.deinit();

            try t.outsideIntact();

            // The same operations inside work.
            try r.init(io, pre, "ok/newdir/");
            try beneath.createDir(&r, .default_dir);
            r.deinit();
            try r.init(io, pre, "a/b/two/sub/back");
            const target = if (builtin.os.tag == .windows) "..\\in.txt" else "../in.txt";
            try testing.expectEqualStrings(target, buf[0..try beneath.readLink(&r, &buf)]);
            r.deinit();
            try r.init(io, pre, "dangle");
            const created = try beneath.createFile(&r, .{}, true);
            created.close(io);
            r.deinit();
            _ = try pre.statFile(io, "nothere", .{});
            try r.init(io, pre, "okf");
            try r2.init(io, pre, "sub/hard");
            if (builtin.os.tag == .windows) {
                // The standard library makes no hard links there.
                try testing.expectError(error.OperationUnsupported, beneath.hardLink(&r, &r2, true));
                try pre.writeFile(io, .{ .sub_path = "sub/hard", .data = "SUBX" });
            } else try beneath.hardLink(&r, &r2, true);
            r.deinit();
            r2.deinit();
            try r.init(io, pre, "sub/hard");
            try r2.init(io, pre, "a/../moved");
            try beneath.rename(&r, &r2);
            r.deinit();
            r2.deinit();
            try expectRead(pre, "moved", false, "SUBX");
        }
    }.run);
}

test "beneath: files opened for writing only" {
    try bothModes(struct {
        fn open(start: Dir, path: []const u8, follow: bool) !void {
            var r: Resolver = undefined;
            try r.init(io, start, path);
            defer r.deinit();
            const f = try beneath.openFile(&r, .{ .mode = .write_only, .follow_symlinks = follow });
            f.close(io);
        }
        fn create(start: Dir, path: []const u8, truncate: bool, follow: bool) !void {
            var r: Resolver = undefined;
            try r.init(io, start, path);
            defer r.deinit();
            const f = try beneath.createFile(&r, .{ .truncate = truncate }, follow);
            defer f.close(io);
            try f.writePositionalAll(io, "O", 0);
        }
        fn run(_: Mode) !void {
            var t = try Tree.init();
            defer t.deinit();
            try open(t.pre, "a/../in.txt", false);
            try testing.expectError(error.NotDir, open(t.pre, "in.txt/", true));
            try create(t.pre, "in.txt", false, false);
            try expectRead(t.pre, "in.txt", false, "ONSIDE");
            try create(t.pre, "in.txt", true, false);
            try expectRead(t.pre, "in.txt", false, "O");
            try t.needLinks();
            try open(t.pre, "okf", true);
            try testing.expectError(error.SymLinkLoop, open(t.pre, "okf", false));
            try testing.expectError(error.Escape, open(t.pre, "sub/esc", true));
            try create(t.pre, "okf", false, true);
            try expectRead(t.pre, "sub/x.txt", false, "OUBX");
            try testing.expectError(error.SymLinkLoop, create(t.pre, "okf", true, false));
            try testing.expectError(error.Escape, create(t.pre, "sub/esc", true, true));
            try t.outsideIntact();
        }
    }.run);
}

test "beneath: a subdirectory handle is the limit for its own paths" {
    try bothModes(struct {
        fn run(_: Mode) !void {
            var t = try Tree.init();
            defer t.deinit();
            const sub = try t.pre.openDir(io, "sub", .{});
            defer sub.close(io);
            try expectRead(sub, "x.txt", false, "SUBX");
            try expectReadError(sub, "../in.txt", false, error.Escape);
            try t.needLinks();
            try expectReadError(sub, "back", true, error.Escape);
            try expectReadError(sub, "par/in.txt", false, error.Escape);
            const a = try t.pre.openDir(io, "a", .{});
            defer a.close(io);
            try expectReadError(a, "b/two/in.txt", false, error.Escape);
            try expectRead(a, "b/c/../c/d/f.txt", false, "DEEP");
        }
    }.run);
}

test "beneath: a directory swapped for a link while files are opened" {
    if (builtin.single_threaded) return error.SkipZigTest;
    try bothModes(struct {
        fn run(_: Mode) !void {
            var t = try Tree.init();
            defer t.deinit();
            try t.needLinks();
            // pre/swap is a directory holding t.txt, or a link to `..`,
            // whose t.txt is outside.
            try t.tmp.dir.writeFile(io, .{ .sub_path = "t.txt", .data = "OUTSIDE" });
            try t.pre.createDirPath(io, "swap");
            try t.pre.writeFile(io, .{ .sub_path = "swap/t.txt", .data = "IN" });
            try t.pre.symLink(io, "..", "link", .{});

            var stop = std.atomic.Value(bool).init(false);
            const swapper = try std.Thread.spawn(.{}, struct {
                fn loop(pre: Dir, flag: *std.atomic.Value(bool)) void {
                    while (!flag.load(.monotonic)) {
                        pre.rename("swap", pre, "hold", io) catch {};
                        pre.rename("link", pre, "swap", io) catch {};
                        pre.rename("swap", pre, "link", io) catch {};
                        pre.rename("hold", pre, "swap", io) catch {};
                    }
                }
            }.loop, .{ t.pre, &stop });
            var inside: usize = 0;
            var refused: usize = 0;
            var outside: usize = 0;
            const deadline = std.Io.Timestamp.now(io, .awake).addDuration(.fromMilliseconds(400));
            while (std.Io.Timestamp.now(io, .awake).compare(.lt, deadline)) {
                var buf: [16]u8 = undefined;
                if (readVia(t.pre, "swap/t.txt", true, &buf)) |got| {
                    if (std.mem.eql(u8, got, "IN")) inside += 1 else outside += 1;
                } else |err| switch (err) {
                    error.Escape => refused += 1,
                    else => {},
                }
            }
            stop.store(true, .monotonic);
            swapper.join();
            try testing.expectEqual(@as(usize, 0), outside);
            try testing.expect(inside > 0);
            try testing.expect(refused > 0);
        }
    }.run);
}

test "beneath: names that Windows treats as drives, streams or separators" {
    try bothModes(struct {
        fn run(_: Mode) !void {
            var t = try Tree.init();
            defer t.deinit();
            // Windows: `\` separates and `:` names a drive or a stream; on
            // other hosts both are ordinary bytes of a name.
            const windows = builtin.os.tag == .windows;
            for ([_][]const u8{ "a\\..\\..\\secret.txt", "..\\secret.txt", "C:secret.txt", "in.txt:stream", "\\\\?\\C:\\x" }) |p| {
                try expectReadError(t.pre, p, false, if (windows) error.Escape else error.FileNotFound);
            }
            if (windows) {
                try expectRead(t.pre, "a\\b\\c\\d\\f.txt", false, "DEEP");
            } else {
                try expectReadError(t.pre, "a\\b\\c\\d\\f.txt", false, error.FileNotFound);
            }
        }
    }.run);
}
