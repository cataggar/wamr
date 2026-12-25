const std = @import("std");
const builtin = @import("builtin");
const wasi = @import("wasi.zig");
const wasi_core = @import("wasi_core.zig");
const host = @import("host_functions.zig");

const testing = std.testing;
const ok = wasi_core.WASI_ESUCCESS;
const creat: u32 = 1;

fn errno(e: wasi.Errno) i32 {
    return @intCast(@backingInt(e));
}

const Stat = struct {
    ino: u64,
    filetype: u8,
    nlink: u64,
    size: u64,
    atim: u64,
    mtim: u64,
};

const Entry = struct {
    next: u64,
    ino: u64,
    filetype: u8,
    name: []const u8,
};

/// A guest with a temporary directory as `dir`. Paths go to offsets 0 and
/// 1024 of `mem`, data to 3072, an iovec to 2048 and results to 4096;
/// directory listings go above 8192.
const Guest = struct {
    tmp: testing.TmpDir,
    ctx: *wasi.WasiCtx,
    mem: [16384]u8 = @splat(0),
    dir: i32,

    fn init(g: *Guest) !void {
        g.tmp = testing.tmpDir(.{ .iterate = true });
        errdefer g.tmp.cleanup();
        g.ctx = try wasi.WasiCtx.init(testing.allocator, testing.io);
        errdefer g.ctx.deinit();
        const d = try g.tmp.dir.openDir(testing.io, ".", .{ .iterate = true });
        const fd = g.ctx.fd_table.create(.{ .kind = .directory, .host_dir = d }) catch |err| {
            d.close(testing.io);
            return err;
        };
        g.dir = @intCast(fd);
        g.mem = @splat(0);
    }

    fn deinit(g: *Guest) void {
        g.ctx.deinit();
        g.tmp.cleanup();
    }

    fn put(g: *Guest, off: u32, s: []const u8) [2]u32 {
        @memcpy(g.mem[off..][0..s.len], s);
        return .{ off, @intCast(s.len) };
    }

    fn result(g: *Guest) u32 {
        return std.mem.readInt(u32, g.mem[4096..][0..4], .little);
    }

    fn open(g: *Guest, name: []const u8, oflags: u32, rights: u64, fdflags: u16) !i32 {
        const p = g.put(0, name);
        try testing.expectEqual(ok, host.ctxPathOpenCore(g.ctx, &g.mem, g.dir, 0, p[0], p[1], oflags, rights, 0, fdflags, 4096));
        return @intCast(g.result());
    }

    fn iovec(g: *Guest, len: usize) void {
        std.mem.writeInt(u32, g.mem[2048..][0..4], 3072, .little);
        std.mem.writeInt(u32, g.mem[2052..][0..4], @intCast(len), .little);
    }

    fn write(g: *Guest, fd: i32, data: []const u8) !u32 {
        _ = g.put(3072, data);
        g.iovec(data.len);
        try testing.expectEqual(ok, host.ctxFdIoCore(g.ctx, &g.mem, fd, 2048, 1, 4096, .write));
        return g.result();
    }

    fn read(g: *Guest, fd: i32, len: usize) ![]const u8 {
        g.iovec(len);
        try testing.expectEqual(ok, host.ctxFdIoCore(g.ctx, &g.mem, fd, 2048, 1, 4096, .read));
        return g.mem[3072..][0..g.result()];
    }

    fn pread(g: *Guest, fd: i32, len: usize, offset: i64) ![]const u8 {
        g.iovec(len);
        try testing.expectEqual(ok, host.ctxFdPreadCore(g.ctx, &g.mem, fd, 2048, 1, offset, 4096));
        return g.mem[3072..][0..g.result()];
    }

    fn pwrite(g: *Guest, fd: i32, data: []const u8, offset: i64) !u32 {
        _ = g.put(3072, data);
        g.iovec(data.len);
        try testing.expectEqual(ok, host.ctxFdPwriteCore(g.ctx, &g.mem, fd, 2048, 1, offset, 4096));
        return g.result();
    }

    fn seek(g: *Guest, fd: i32, offset: i64) !u64 {
        try testing.expectEqual(ok, host.ctxFdSeekCore(g.ctx, &g.mem, fd, offset, 0, 4096));
        return std.mem.readInt(u64, g.mem[4096..][0..8], .little);
    }

    fn tell(g: *Guest, fd: i32) !u64 {
        try testing.expectEqual(ok, host.ctxFdTellCore(g.ctx, &g.mem, fd, 4096));
        return std.mem.readInt(u64, g.mem[4096..][0..8], .little);
    }

    fn filestat(g: *Guest) Stat {
        const b = g.mem[4096..][0..64];
        return .{
            .ino = std.mem.readInt(u64, b[8..16], .little),
            .filetype = b[16],
            .nlink = std.mem.readInt(u64, b[24..32], .little),
            .size = std.mem.readInt(u64, b[32..40], .little),
            .atim = std.mem.readInt(u64, b[40..48], .little),
            .mtim = std.mem.readInt(u64, b[48..56], .little),
        };
    }

    fn fstat(g: *Guest, fd: i32) !Stat {
        try testing.expectEqual(ok, host.ctxFdFilestatGetCore(g.ctx, &g.mem, fd, 4096));
        return g.filestat();
    }

    fn stat(g: *Guest, name: []const u8, follow: bool) !Stat {
        const p = g.put(0, name);
        try testing.expectEqual(ok, host.ctxPathFilestatGetCore(g.ctx, &g.mem, g.dir, @intFromBool(follow), p[0], p[1], 4096));
        return g.filestat();
    }

    fn setTimesAt(g: *Guest, name: []const u8, follow: bool, mtim: u64) i32 {
        const p = g.put(0, name);
        return host.ctxPathFilestatSetTimesCore(g.ctx, &g.mem, g.dir, @intFromBool(follow), p[0], p[1], 0, mtim, wasi.FSTFLAGS_MTIM);
    }

    fn link(g: *Guest, old: []const u8, new: []const u8) i32 {
        const o = g.put(0, old);
        const n = g.put(1024, new);
        return host.ctxPathLinkCore(g.ctx, &g.mem, g.dir, 0, o[0], o[1], g.dir, n[0], n[1]);
    }

    fn symlink(g: *Guest, target: []const u8, new: []const u8) i32 {
        const o = g.put(0, target);
        const n = g.put(1024, new);
        return host.ctxPathSymlinkCore(g.ctx, &g.mem, o[0], o[1], g.dir, n[0], n[1]);
    }

    /// The complete entries of one `fd_readdir` into `len` bytes at `at`,
    /// and whether the buffer was full.
    fn readdir(g: *Guest, cookie: u64, at: u32, len: u32, out: []Entry) !struct { entries: []Entry, full: bool } {
        try testing.expectEqual(ok, host.ctxFdReaddirCore(g.ctx, &g.mem, g.dir, at, len, cookie, 4096));
        const used = g.result();
        const buf = g.mem[at..][0..used];
        var n: usize = 0;
        var off: usize = 0;
        while (off + 24 <= buf.len) {
            const namlen = std.mem.readInt(u32, buf[off + 16 ..][0..4], .little);
            if (off + 24 + namlen > buf.len) break;
            out[n] = .{
                .next = std.mem.readInt(u64, buf[off..][0..8], .little),
                .ino = std.mem.readInt(u64, buf[off + 8 ..][0..8], .little),
                .filetype = buf[off + 20],
                .name = buf[off + 24 ..][0..namlen],
            };
            n += 1;
            off += 24 + namlen;
        }
        return .{ .entries = out[0..n], .full = used == len };
    }
};

test "preview1 files: positional reads and writes leave the position alone" {
    var g: Guest = undefined;
    try g.init();
    defer g.deinit();
    const fd = try g.open("f", creat, 0, 0);
    try testing.expectEqual(10, try g.write(fd, "0123456789"));
    try testing.expectEqual(2, try g.seek(fd, 2));
    try testing.expectEqualStrings("567", try g.pread(fd, 3, 5));
    try testing.expectEqual(2, try g.pwrite(fd, "ab", 0));
    try testing.expectEqual(2, try g.tell(fd));
    try testing.expectEqualStrings("234", try g.read(fd, 3));
    try testing.expectEqualStrings("ab2", try g.pread(fd, 3, 0));
    try testing.expectEqualStrings("", try g.pread(fd, 4, 100));
    try testing.expectEqual(5, try g.tell(fd));
}

test "preview1 files: append mode writes at the end" {
    var g: Guest = undefined;
    try g.init();
    defer g.deinit();
    const fd = try g.open("a", creat, 0, wasi.FDFLAGS_APPEND);
    try testing.expectEqual(ok, host.ctxFdFdstatGetCore(g.ctx, &g.mem, fd, 4096));
    try testing.expect(std.mem.readInt(u16, g.mem[4098..][0..2], .little) & wasi.FDFLAGS_APPEND != 0);
    _ = try g.write(fd, "xx");
    try testing.expectEqual(0, try g.seek(fd, 0));
    _ = try g.write(fd, "yy");
    try testing.expectEqual(4, try g.tell(fd));
    // pwrite in append mode writes at the end on Linux and at the offset
    // where POSIX says so; either way the position stays.
    try testing.expectEqual(3, try g.pwrite(fd, "zzz", 0));
    try testing.expectEqual(4, try g.tell(fd));
    const size = (try g.fstat(fd)).size;
    try testing.expect(size == 4 or size == 7);

    try testing.expectEqual(ok, host.ctxFdFdstatSetFlagsCore(g.ctx, fd, 0));
    try testing.expectEqual(0, try g.seek(fd, 0));
    _ = try g.write(fd, "AB");
    try testing.expectEqual(size, (try g.fstat(fd)).size);
    try testing.expectEqualStrings("AB", try g.pread(fd, 2, 0));

    try testing.expectEqual(ok, host.ctxFdFdstatSetFlagsCore(g.ctx, fd, wasi.FDFLAGS_APPEND));
    try testing.expectEqual(0, try g.seek(fd, 0));
    _ = try g.write(fd, "C");
    try testing.expectEqual(size + 1, (try g.fstat(fd)).size);
}

test "preview1 files: sizes and times of open files and directories" {
    var g: Guest = undefined;
    try g.init();
    defer g.deinit();
    const fd = try g.open("t", creat, 0, 0);
    try testing.expectEqual(ok, host.ctxFdFilestatSetSizeCore(g.ctx, fd, 100));
    const before = try g.fstat(fd);
    try testing.expectEqual(100, before.size);
    // A multiple of 100 ns, which every system stores exactly.
    const mtim: u64 = 1_700_000_000_123_456_700;
    try testing.expectEqual(ok, host.ctxFdFilestatSetTimesCore(g.ctx, fd, 0, mtim, wasi.FSTFLAGS_MTIM));
    const after = try g.fstat(fd);
    try testing.expectEqual(mtim, after.mtim);
    try testing.expectEqual(before.atim, after.atim);
    try testing.expectEqual(100, after.size);

    // A file opened for reading only, and a directory.
    const ro = try g.open("t", 0, wasi.RIGHTS_FD_READ | wasi.RIGHTS_FD_FILESTAT_GET | wasi.RIGHTS_FD_FILESTAT_SET_TIMES, 0);
    try testing.expectEqual(ok, host.ctxFdFilestatSetTimesCore(g.ctx, ro, 0, mtim + 100, wasi.FSTFLAGS_MTIM));
    try testing.expectEqual(mtim + 100, (try g.stat("t", false)).mtim);
    try testing.expectEqual(ok, host.ctxFdFilestatSetTimesCore(g.ctx, g.dir, 0, mtim, wasi.FSTFLAGS_MTIM));
    try testing.expectEqual(mtim, (try g.fstat(g.dir)).mtim);

    const allocated = host.ctxFdAllocateCore(g.ctx, fd, 0, 200);
    if (builtin.os.tag == .linux) {
        try testing.expectEqual(ok, allocated);
        try testing.expectEqual(200, (try g.fstat(fd)).size);
    } else try testing.expectEqual(errno(.notsup), allocated);
}

test "preview1 files: directory entries, numbers and cookies" {
    var g: Guest = undefined;
    try g.init();
    defer g.deinit();
    for ([_][]const u8{ "a", "bb" }) |name| _ = try g.open(name, creat, 0, 0);
    try g.tmp.dir.createDir(testing.io, "d", .default_dir);

    var all: [16]Entry = undefined;
    const listing = try g.readdir(0, 8192, 4096, &all);
    try testing.expect(!listing.full);
    const entries = listing.entries;
    try testing.expectEqual(5, entries.len);
    const dir_ino = (try g.fstat(g.dir)).ino;
    for (entries) |e| {
        if (std.mem.eql(u8, e.name, ".")) {
            try testing.expectEqual(dir_ino, e.ino);
            try testing.expectEqual(@backingInt(wasi.Filetype.directory), e.filetype);
        } else if (std.mem.eql(u8, e.name, "..")) {
            try testing.expectEqual(@backingInt(wasi.Filetype.directory), e.filetype);
        } else {
            const st = try g.stat(e.name, false);
            try testing.expectEqual(st.ino, e.ino);
            try testing.expectEqual(st.filetype, e.filetype);
        }
    }

    // A cookie resumes after the entry that gave it.
    var rest: [16]Entry = undefined;
    const resumed = try g.readdir(entries[1].next, 12288, 4096, &rest);
    try testing.expectEqual(3, resumed.entries.len);
    for (resumed.entries, entries[2..]) |r, e| try testing.expectEqualStrings(e.name, r.name);

    // A buffer too small for two entries still lists each once.
    var cookie: u64 = 0;
    var count: usize = 0;
    while (true) {
        var page: [16]Entry = undefined;
        const got = try g.readdir(cookie, 12288, 40, &page);
        count += got.entries.len;
        if (!got.full) break;
        cookie = got.entries[got.entries.len - 1].next;
    }
    try testing.expectEqual(5, count);
}

test "preview1 files: hard links and times of links" {
    var g: Guest = undefined;
    try g.init();
    defer g.deinit();
    const fd = try g.open("file", creat, 0, 0);
    _ = try g.write(fd, "x");
    try testing.expectEqual(ok, g.link("file", "hard"));
    try testing.expectEqual(errno(.exist), g.link("file", "hard"));
    const st = try g.stat("hard", false);
    try testing.expectEqual((try g.stat("file", false)).ino, st.ino);
    try testing.expectEqual(2, st.nlink);

    // Wine makes no symbolic links.
    if (g.symlink("file", "link") != ok) return error.SkipZigTest;
    // A buffer shorter than the target gets its start.
    const p = g.put(0, "link");
    try testing.expectEqual(ok, host.ctxPathReadlinkCore(g.ctx, &g.mem, g.dir, p[0], p[1], 4200, 2, 4096));
    try testing.expectEqual(2, g.result());
    try testing.expectEqualStrings("fi", g.mem[4200..4202]);
    const file_mtim = (try g.stat("file", false)).mtim;
    const link_mtim: u64 = 1_600_000_000_000_000_000;
    try testing.expectEqual(ok, g.setTimesAt("link", false, link_mtim));
    try testing.expectEqual(link_mtim, (try g.stat("link", false)).mtim);
    try testing.expectEqual(file_mtim, (try g.stat("file", false)).mtim);
    try testing.expectEqual(ok, g.setTimesAt("link", true, link_mtim + 1000));
    try testing.expectEqual(link_mtim + 1000, (try g.stat("file", false)).mtim);
    try testing.expectEqual(link_mtim, (try g.stat("link", false)).mtim);
}
