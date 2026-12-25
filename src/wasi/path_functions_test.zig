const std = @import("std");
const builtin = @import("builtin");
const wasi = @import("wasi.zig");
const wasi_core = @import("wasi_core.zig");
const paths = @import("path_functions.zig");
const beneath_test = @import("beneath_test.zig");

const testing = std.testing;
const Tree = beneath_test.Tree;
const Mode = beneath_test.Mode;

fn errno(e: wasi.Errno) i32 {
    return @intCast(@backingInt(e));
}

const perm = errno(.perm);
const ok = wasi_core.WASI_ESUCCESS;

/// A guest with the tree's start directory as fd `pre`. Paths go to
/// offsets 0 and 1024 of `mem`; results land at 4096.
const Guest = struct {
    ctx: *wasi.WasiCtx,
    mem: [8192]u8 = @splat(0),
    pre: i32 = 0,
    last_fd: i32 = -1,

    fn init(t: *Tree) !Guest {
        const ctx = try wasi.WasiCtx.init(testing.allocator, testing.io);
        errdefer ctx.deinit();
        const dir = try t.pre.openDir(testing.io, ".", .{ .iterate = true });
        const fd = ctx.fd_table.create(.{ .kind = .directory, .host_dir = dir }) catch |err| {
            dir.close(testing.io);
            return err;
        };
        return .{ .ctx = ctx, .pre = @intCast(fd) };
    }

    fn deinit(g: *Guest) void {
        g.ctx.deinit();
    }

    fn put(g: *Guest, off: u32, s: []const u8) [2]u32 {
        @memcpy(g.mem[off..][0..s.len], s);
        return .{ off, @intCast(s.len) };
    }

    fn open(g: *Guest, dirfd: i32, path: []const u8, follow: bool, oflags: u32) i32 {
        const p = g.put(0, path);
        const rights: u64 = if ((oflags & 2) != 0) wasi.DIRECTORY_BASE_RIGHTS else 0;
        const rc = paths.ctxPathOpenCore(g.ctx, &g.mem, dirfd, @intFromBool(follow), p[0], p[1], oflags, rights, 0, 0, 4096);
        if (rc == ok) g.last_fd = @intCast(std.mem.readInt(u32, g.mem[4096..][0..4], .little));
        return rc;
    }

    /// Opens `path` and returns the first bytes of the file, or the errno.
    fn read(g: *Guest, dirfd: i32, path: []const u8, follow: bool, buf: []u8) union(enum) { data: []u8, err: i32 } {
        const rc = g.open(dirfd, path, follow, 0);
        if (rc != ok) return .{ .err = rc };
        defer _ = g.ctx.fd_table.remove(@intCast(g.last_fd));
        var lease = g.ctx.fd_table.acquire(@intCast(g.last_fd)).?;
        defer lease.release();
        const file: std.Io.File = .{ .handle = lease.snapshot().host_fd.?, .flags = .{ .nonblocking = false } };
        const n = file.readPositionalAll(testing.io, buf, 0) catch return .{ .err = -1 };
        return .{ .data = buf[0..n] };
    }

    fn stat(g: *Guest, dirfd: i32, path: []const u8, follow: bool) i32 {
        const p = g.put(0, path);
        return paths.ctxPathFilestatGetCore(g.ctx, &g.mem, dirfd, @intFromBool(follow), p[0], p[1], 4096);
    }

    fn utimes(g: *Guest, dirfd: i32, path: []const u8, follow: bool) i32 {
        const p = g.put(0, path);
        return paths.ctxPathFilestatSetTimesCore(g.ctx, &g.mem, dirfd, @intFromBool(follow), p[0], p[1], 0, 0, wasi.FSTFLAGS_ATIM_NOW | wasi.FSTFLAGS_MTIM_NOW);
    }

    fn mkdir(g: *Guest, dirfd: i32, path: []const u8) i32 {
        const p = g.put(0, path);
        return paths.ctxPathCreateDirectoryCore(g.ctx, &g.mem, dirfd, p[0], p[1]);
    }

    fn rmdir(g: *Guest, dirfd: i32, path: []const u8) i32 {
        const p = g.put(0, path);
        return paths.ctxPathRemoveDirectoryCore(g.ctx, &g.mem, dirfd, p[0], p[1]);
    }

    fn unlink(g: *Guest, dirfd: i32, path: []const u8) i32 {
        const p = g.put(0, path);
        return paths.ctxPathUnlinkFileCore(g.ctx, &g.mem, dirfd, p[0], p[1]);
    }

    fn readlink(g: *Guest, dirfd: i32, path: []const u8) i32 {
        return g.readlinkInto(dirfd, path, 256);
    }

    fn readlinkInto(g: *Guest, dirfd: i32, path: []const u8, len: u32) i32 {
        const p = g.put(0, path);
        return paths.ctxPathReadlinkCore(g.ctx, &g.mem, dirfd, p[0], p[1], 4096, len, 4400);
    }

    fn rename(g: *Guest, dirfd: i32, old: []const u8, new: []const u8) i32 {
        const o = g.put(0, old);
        const n = g.put(1024, new);
        return paths.ctxPathRenameCore(g.ctx, &g.mem, dirfd, o[0], o[1], dirfd, n[0], n[1]);
    }

    fn link(g: *Guest, dirfd: i32, old: []const u8, new: []const u8, follow: bool) i32 {
        const o = g.put(0, old);
        const n = g.put(1024, new);
        return paths.ctxPathLinkCore(g.ctx, &g.mem, dirfd, @intFromBool(follow), o[0], o[1], dirfd, n[0], n[1]);
    }

    fn symlink(g: *Guest, dirfd: i32, target: []const u8, new: []const u8) i32 {
        const o = g.put(0, target);
        const n = g.put(1024, new);
        return paths.ctxPathSymlinkCore(g.ctx, &g.mem, o[0], o[1], dirfd, n[0], n[1]);
    }
};

fn expectErrno(want: i32, got: i32, what: []const u8) !void {
    if (want != got) std.debug.print("{s}: errno {d}, expected {d}\n", .{ what, got, want });
    try testing.expectEqual(want, got);
}

fn expectData(g: *Guest, dirfd: i32, path: []const u8, follow: bool, want: []const u8) !void {
    var buf: [32]u8 = undefined;
    switch (g.read(dirfd, path, follow, &buf)) {
        .data => |d| try testing.expectEqualStrings(want, d),
        .err => |e| {
            std.debug.print("{s}: errno {d}\n", .{ path, e });
            return error.TestUnexpectedResult;
        },
    }
}

test "preview1 paths: every function refuses paths that leave the directory" {
    try beneath_test.bothModes(struct {
        fn run(_: Mode) !void {
            var t = try Tree.init();
            defer t.deinit();
            var g = try Guest.init(&t);
            defer g.deinit();
            const fd = g.pre;
            // `..`, an absolute name, a link to the parent first and in the
            // middle, an absolute link, and a link to a sibling directory.
            const plain = [_][]const u8{ "../secret.txt", "/etc/hostname", "a/../../secret.txt" };
            const linked = [_][]const u8{
                "up/secret.txt", "sub/par/../secret.txt", "abs/etc/hostname",
                "sib/o.txt",     "a/b/two/../secret.txt",
            };
            const leaving: []const []const u8 = if (t.links) &(plain ++ linked) else &plain;
            for (leaving) |p| {
                try expectErrno(perm, g.open(fd, p, true, 0), p);
                try expectErrno(perm, g.open(fd, p, false, 1), p);
                try expectErrno(perm, g.stat(fd, p, false), p);
                try expectErrno(perm, g.unlink(fd, p), p);
                try expectErrno(perm, g.rename(fd, p, "stolen"), p);
                try expectErrno(perm, g.rename(fd, "in.txt", p), p);
                try expectErrno(perm, g.link(fd, p, "hl", false), p);
                try expectErrno(perm, g.link(fd, "in.txt", p, false), p);
                try expectErrno(perm, g.symlink(fd, "x", p), p);
                try expectErrno(perm, g.mkdir(fd, p), p);
                try expectErrno(perm, g.readlink(fd, p), p);
                if (builtin.os.tag == .linux) try expectErrno(perm, g.utimes(fd, p, false), p);
            }
            try expectErrno(perm, g.rmdir(fd, "../other"), "rmdir ../other");
            try expectErrno(perm, g.readlinkInto(fd, "../secret.txt", 0), "readlink into an empty buffer");
            try t.outsideIntact();
            try t.needLinks();
            // A link to the parent or outside as the last component leaves
            // only when it is followed.
            for ([_][]const u8{ "up", "sub/esc", "abs", "sub/par/up" }) |p| {
                try expectErrno(perm, g.open(fd, p, true, 0), p);
                try expectErrno(perm, g.stat(fd, p, true), p);
                try expectErrno(perm, g.link(fd, p, "hl", true), p);
                if (builtin.os.tag == .linux) try expectErrno(perm, g.utimes(fd, p, true), p);
            }
            for ([_][]const u8{ "up/other", "../other", "sib/../other" }) |p| {
                try expectErrno(perm, g.rmdir(fd, p), p);
            }
            try expectErrno(perm, g.open(fd, "up", true, 2), "open up as a directory");
            try expectErrno(perm, g.open(fd, "dangleout", true, 1), "create through dangleout");
            try expectErrno(perm, g.readlink(fd, "up/"), "readlink up/");
            try expectErrno(perm, g.stat(fd, "up/", false), "stat up/");
            try t.outsideIntact();
        }
    }.run);
}

test "preview1 paths: links that stay inside, loops and the link limit" {
    try beneath_test.bothModes(struct {
        fn run(_: Mode) !void {
            var t = try Tree.init();
            defer t.deinit();
            var g = try Guest.init(&t);
            defer g.deinit();
            const fd = g.pre;
            try expectData(&g, fd, "a/../in.txt", true, "INSIDE");
            try expectErrno(errno(.notdir), g.unlink(fd, "in.txt/"), "unlink in.txt/");
            try expectErrno(errno(.inval), g.rmdir(fd, "a/.."), "rmdir a/..");
            try t.needLinks();
            try expectData(&g, fd, "ok/x.txt", false, "SUBX");
            try expectData(&g, fd, "okf", true, "SUBX");
            try expectData(&g, fd, "sub/back", true, "INSIDE");
            try expectData(&g, fd, "a/b/two/in.txt", true, "INSIDE");
            try expectData(&g, fd, "l1/x.txt", true, "SUBX");
            try expectErrno(errno(.loop), g.open(fd, "l0/x.txt", true, 0), "41 links");
            try expectErrno(errno(.loop), g.open(fd, "loop1", true, 0), "loop");
            try expectErrno(errno(.loop), g.stat(fd, "loop1/x", false), "loop in the middle");
            try expectErrno(errno(.loop), g.open(fd, "okf", false, 0), "no follow");
            try expectErrno(errno(.loop), g.open(fd, "dangleout", false, 1), "create, no follow");
            try expectErrno(ok, g.stat(fd, "sub/esc", false), "stat the link itself");
            try expectErrno(ok, g.readlink(fd, "sub/esc"), "readlink");
            const windows = builtin.os.tag == .windows;
            try testing.expectEqualStrings(if (windows) "..\\..\\secret.txt" else "../../secret.txt", g.mem[4096..][0..16]);
            try expectErrno(ok, g.readlinkInto(fd, "sub/esc", 0), "readlink into an empty buffer");
            try expectErrno(errno(.inval), g.readlinkInto(fd, "in.txt", 0), "readlink of a file");
            try expectErrno(ok, g.open(fd, "dangle", true, 1), "create through dangle");
            try expectErrno(ok, g.mkdir(fd, "ok/new/"), "mkdir through ok");
            try expectErrno(ok, g.rename(fd, "ok/new", "a/../moved"), "rename");
            try expectErrno(if (windows) errno(.notsup) else ok, g.link(fd, "okf", "hard", true), "link following okf");
            try expectErrno(ok, g.unlink(fd, if (windows) "sub/par/ok/x.txt" else "sub/par/hard"), "unlink through par");
            try expectErrno(ok, g.rmdir(fd, "sub/par/moved"), "rmdir through par");
            if (builtin.os.tag == .linux) try expectErrno(ok, g.utimes(fd, "sub/back", true), "utimes");
            try t.outsideIntact();
        }
    }.run);
}

test "preview1 paths: links made by the guest" {
    try beneath_test.bothModes(struct {
        fn run(_: Mode) !void {
            var t = try Tree.init();
            defer t.deinit();
            var g = try Guest.init(&t);
            defer g.deinit();
            const fd = g.pre;
            try expectErrno(perm, g.symlink(fd, "/etc/hostname", "gabs"), "absolute target");
            try t.needLinks();
            // Relative targets are stored as given, `..` included, as in
            // Wasmtime; following them must stay inside.
            try expectErrno(ok, g.symlink(fd, "..", "gup"), "symlink ..");
            try expectErrno(perm, g.open(fd, "gup/secret.txt", true, 0), "gup/secret.txt");
            try expectErrno(perm, g.unlink(fd, "gup/secret.txt"), "unlink gup/secret.txt");
            try expectErrno(ok, g.symlink(fd, "../pre/in.txt", "gpre"), "symlink ../pre/in.txt");
            try expectErrno(perm, g.open(fd, "gpre", true, 0), "gpre climbs above the start");
            try expectErrno(ok, g.symlink(fd, "a/b/../..", "gdot"), "symlink a/b/../..");
            try expectData(&g, fd, "gdot/in.txt", true, "INSIDE");
            try t.outsideIntact();
        }
    }.run);
}

test "preview1 paths: a directory descriptor limits its own paths" {
    try beneath_test.bothModes(struct {
        fn run(_: Mode) !void {
            var t = try Tree.init();
            defer t.deinit();
            var g = try Guest.init(&t);
            defer g.deinit();
            try expectErrno(ok, g.open(g.pre, "sub", true, 2), "open sub");
            const sub = g.last_fd;
            try expectData(&g, sub, "x.txt", true, "SUBX");
            try expectErrno(perm, g.open(sub, "../in.txt", true, 0), "../in.txt");
            try expectErrno(perm, g.stat(sub, "..", true), "stat ..");
            try t.needLinks();
            try expectErrno(perm, g.open(sub, "back", true, 0), "back");
            try expectErrno(perm, g.mkdir(sub, "par/escdir"), "mkdir par/escdir");
            try expectErrno(perm, g.open(g.pre, "up", true, 2), "open up");
        }
    }.run);
}
