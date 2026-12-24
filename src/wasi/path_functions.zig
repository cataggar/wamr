//! Preview 1 functions that take a path.

const std = @import("std");
const builtin = @import("builtin");
const wasi_core = @import("wasi_core.zig");
const wasi = @import("wasi.zig");
const host = @import("host_functions.zig");

/// Lexically detect whether `path` would resolve outside its dirfd's
/// subtree once `..` and `.` segments are normalised. Returns true if
/// the running depth ever drops below zero (i.e. a `..` pops past the
/// dirfd). Empty segments (consecutive `/`) and `.` segments are
/// skipped per POSIX path resolution. Trailing/leading slashes are
/// handled naturally by treating empty components as no-ops.
///
/// Note: this is a *pre-flight* check before the host openat — paths
/// that don't escape lexically still get the host's traversal which
/// enforces existence and follows symlinks subject to dirflags. We
/// intentionally do NOT rewrite the path: the host can resolve
/// balanced `..`s itself, and rewriting would change the meaning of
/// symlinked intermediate components.
fn pathEscapesSandbox(path: []const u8) bool {
    var depth: i32 = 0;
    var it = std.mem.splitScalar(u8, path, '/');
    while (it.next()) |seg| {
        if (seg.len == 0) continue;
        if (std.mem.eql(u8, seg, ".")) continue;
        if (std.mem.eql(u8, seg, "..")) {
            depth -= 1;
            if (depth < 0) return true;
            continue;
        }
        depth += 1;
    }
    return false;
}

/// `path_open` core: resolve `path` relative to the dirfd's host Dir,
/// honor preview1 oflags / dirflags / fdflags, persist requested rights
/// onto the new FdEntry, and write the new fd to `fd_ptr`.
///
/// preview1 oflags bits: CREAT(0x1), DIRECTORY(0x2), EXCL(0x4), TRUNC(0x8).
/// preview1 dirflags bit: SYMLINK_FOLLOW(0x1) — guests opt-in to follow
/// the trailing symlink. fs_rights_base / fs_rights_inheriting are
/// stored as-is on the new FdEntry; an all-zero rights_base is treated
/// as "default all-ones" because wasi-libc helpers (`create_file`,
/// `create_tmp_dir`) pass rights_base=0 expecting full access. fdflags
/// (APPEND/DSYNC/NONBLOCK/RSYNC/SYNC) are cached on the FdEntry; we
/// don't currently propagate them into host fcntl flags.
pub fn ctxPathOpenCore(
    ctx: *wasi.WasiCtx,
    mem: []u8,
    dirfd: i32,
    dirflags: u32,
    path_ptr: u32,
    path_len: u32,
    oflags: u32,
    fs_rights_base: u64,
    fs_rights_inh: u64,
    fdflags: u32,
    fd_ptr: u32,
) i32 {
    var dir_lease = switch (pPathLookup(ctx, dirfd)) {
        .err => |e| return e,
        .ok => |lease| lease,
    };
    defer dir_lease.release();
    const dir_entry = dir_lease.snapshot();
    const dir = dir_entry.host_dir.?;
    const path = readGuestPath(mem, path_ptr, path_len) orelse
        return wasi_core.WASI_EINVAL;

    // wasi capability model: paths must be relative to a preopened
    // dir. Absolute paths escape the sandbox and are rejected with
    // notcapable.
    if (path.len > 0 and path[0] == '/') {
        return @intCast(@backingInt(wasi.Errno.notcapable));
    }

    // Reject paths that lexically escape the preopen via `..`. We track
    // depth from the dirfd: each non-empty/non-"." component pushes a
    // level, ".." pops one. Going below zero means the path would
    // resolve outside the sandbox even if intermediate components
    // exist on the host. Returns NOTCAPABLE before the host openat,
    // matching wasi-libc / wasmtime semantics.
    if (pathEscapesSandbox(path)) {
        return @intCast(@backingInt(wasi.Errno.notcapable));
    }

    const want_creat = (oflags & 0x1) != 0;
    const want_dir = (oflags & 0x2) != 0;
    const want_excl = (oflags & 0x4) != 0;
    const want_trunc = (oflags & 0x8) != 0;
    const follow = (dirflags & 0x1) != 0;

    if (want_creat and want_dir) return wasi_core.WASI_EINVAL;

    // OFLAGS_TRUNC requires PATH_FILESTAT_SET_SIZE on the dirfd. wasi-libc
    // expects NOTCAPABLE when the right was previously dropped via
    // fd_fdstat_set_rights.
    if (want_trunc) {
        if ((dir_entry.rights_base & wasi.RIGHTS_PATH_FILESTAT_SET_SIZE) == 0) {
            return @intCast(@backingInt(wasi.Errno.notcapable));
        }
    }

    const base = if (fs_rights_base == 0) ~@as(u64, 0) else fs_rights_base;
    const inh = if (fs_rights_inh == 0) ~@as(u64, 0) else fs_rights_inh;
    const can_read = (base & wasi.RIGHTS_FD_READ) != 0;
    const can_write = (base & wasi.RIGHTS_FD_WRITE) != 0;

    // OFLAGS_DIRECTORY + a write-class right is contradictory: dirs can't
    // be written via fd_write/fd_pwrite/etc. Return ISDIR up-front so the
    // host openat doesn't succeed and produce a half-usable directory fd.
    if (want_dir) {
        const write_class = wasi.RIGHTS_FD_WRITE |
            wasi.RIGHTS_FD_DATASYNC |
            wasi.RIGHTS_FD_ALLOCATE |
            wasi.RIGHTS_FD_FILESTAT_SET_SIZE;
        if ((fs_rights_base & write_class) != 0) {
            return @intCast(@backingInt(wasi.Errno.isdir));
        }
    }

    if (want_dir) {
        var new_dir = dir.openDir(ctx.io, path, .{
            .iterate = true,
            .follow_symlinks = follow,
        }) catch |err| return host.mapStdIoErr(err);
        const new_fd = ctx.fd_table.create(.{
            .kind = .directory,
            .host_dir = new_dir,
            .fdflags = @intCast(fdflags & wasi.FDFLAGS_ALL),
            .rights_base = base & wasi.DIRECTORY_BASE_RIGHTS,
            .rights_inheriting = inh & wasi.DIRECTORY_INHERITING_RIGHTS,
        }) catch {
            new_dir.close(ctx.io);
            return wasi_core.WASI_EINVAL;
        };
        if (!wasi_core.memWriteU32(mem, fd_ptr, new_fd)) {
            std.debug.assert(ctx.fd_table.remove(new_fd));
            return wasi_core.WASI_EINVAL;
        }
        return wasi_core.WASI_ESUCCESS;
    }

    var file: std.Io.File = if (want_creat) blk: {
        break :blk dir.createFile(ctx.io, path, .{
            .read = can_read,
            .truncate = want_trunc,
            .exclusive = want_excl,
        }) catch |err| return host.mapStdIoErr(err);
    } else blk: {
        const mode: std.Io.Dir.OpenFileOptions.Mode = if (can_read and can_write)
            .read_write
        else if (can_write)
            .write_only
        else
            .read_only;
        var f = dir.openFile(ctx.io, path, .{
            .mode = mode,
            .follow_symlinks = follow,
        }) catch |err| switch (err) {
            // Opening a path that turns out to be a directory without
            // OFLAGS_DIRECTORY is allowed in preview1: fall through to
            // openDir so the guest gets a directory fd.
            error.IsDir => {
                var nd = dir.openDir(ctx.io, path, .{
                    .iterate = true,
                    .follow_symlinks = follow,
                }) catch |err2| return host.mapStdIoErr(err2);
                const new_fd = ctx.fd_table.create(.{
                    .kind = .directory,
                    .host_dir = nd,
                    .fdflags = @intCast(fdflags & wasi.FDFLAGS_ALL),
                    .rights_base = base & wasi.DIRECTORY_BASE_RIGHTS,
                    .rights_inheriting = inh & wasi.DIRECTORY_INHERITING_RIGHTS,
                }) catch {
                    nd.close(ctx.io);
                    return wasi_core.WASI_EINVAL;
                };
                if (!wasi_core.memWriteU32(mem, fd_ptr, new_fd)) {
                    std.debug.assert(ctx.fd_table.remove(new_fd));
                    return wasi_core.WASI_EINVAL;
                }
                return wasi_core.WASI_ESUCCESS;
            },
            else => return host.mapStdIoErr(err),
        };
        if (want_trunc) {
            f.setLength(ctx.io, 0) catch |err| {
                f.close(ctx.io);
                return host.mapStdIoErr(err);
            };
        }
        break :blk f;
    };

    // Propagate FDFLAGS_APPEND/NONBLOCK to the host fd via fcntl so that
    // host writes actually append and reads return EAGAIN as advertised.
    // wasi-libc round-trips fdflags through fd_fdstat_get which re-reads
    // O_APPEND/O_NONBLOCK from the host fd, so we need them to stick at
    // the kernel level too.
    if (builtin.os.tag == .linux) {
        const want_append = (fdflags & wasi.FDFLAGS_APPEND) != 0;
        const want_nonblock = (fdflags & wasi.FDFLAGS_NONBLOCK) != 0;
        if (want_append or want_nonblock) {
            const linux = std.os.linux;
            const cur = linux.fcntl(file.handle, linux.F.GETFL, 0);
            if (linux.errno(cur) == .SUCCESS) {
                var new_flags = @as(u32, @intCast(cur));
                if (want_append) new_flags |= 0o2000; // O_APPEND
                if (want_nonblock) new_flags |= 0o4000; // O_NONBLOCK
                _ = linux.fcntl(file.handle, linux.F.SETFL, new_flags);
            }
        }
    }

    const new_fd = ctx.fd_table.create(.{
        .kind = .regular_file,
        .host_fd = file.handle,
        .fdflags = @intCast(fdflags & wasi.FDFLAGS_ALL),
        .rights_base = base,
        .rights_inheriting = inh,
    }) catch {
        file.close(ctx.io);
        return wasi_core.WASI_EINVAL;
    };
    if (!wasi_core.memWriteU32(mem, fd_ptr, new_fd)) {
        std.debug.assert(ctx.fd_table.remove(new_fd));
        return wasi_core.WASI_EINVAL;
    }
    return wasi_core.WASI_ESUCCESS;
}

// ── path_* core helpers (issue #420 phase 3) ──────────────────────────

/// Validate that `dirfd` resolves to a directory entry with an open
/// `host_dir`, returning a lease that keeps it open across host I/O.
fn pPathLookup(
    ctx: *wasi.WasiCtx,
    dirfd: i32,
) union(enum) {
    ok: wasi.FdTable.Lease,
    err: i32,
} {
    if (dirfd < 0) return .{ .err = wasi_core.WASI_EBADF };
    const u_fd: u32 = @intCast(dirfd);
    var lease = ctx.fd_table.acquire(u_fd) orelse return .{ .err = wasi_core.WASI_EBADF };
    const entry = lease.snapshot();
    if (entry.kind != .directory) {
        lease.release();
        return .{ .err = @intCast(@backingInt(wasi.Errno.notdir)) };
    }
    if (entry.host_dir == null) {
        lease.release();
        return .{ .err = wasi_core.WASI_EBADF };
    }
    return .{ .ok = lease };
}

/// Bounds-check `(path_ptr, path_len)` against linear memory and reject
/// embedded NUL bytes (preview1 paths are byte slices, not C strings, but
/// the std.Io.Dir layer asserts no NULs).
fn readGuestPath(mem: []u8, path_ptr: u32, path_len: u32) ?[]const u8 {
    if (@as(u64, path_ptr) + path_len > mem.len) return null;
    const slice = mem[path_ptr..][0..path_len];
    if (std.mem.indexOfScalar(u8, slice, 0) != null) return null;
    return slice;
}

pub fn ctxPathFilestatGetCore(
    ctx: *wasi.WasiCtx,
    mem: []u8,
    fd: i32,
    lookup_flags: u32,
    path_ptr: u32,
    path_len: u32,
    buf_ptr: u32,
) i32 {
    var dir_lease = switch (pPathLookup(ctx, fd)) {
        .err => |e| return e,
        .ok => |lease| lease,
    };
    defer dir_lease.release();
    const dir = dir_lease.snapshot().host_dir.?;
    const path = readGuestPath(mem, path_ptr, path_len) orelse return wasi_core.WASI_EINVAL;
    const follow = (lookup_flags & 0x1) != 0;
    const stat = dir.statFile(ctx.io, path, .{ .follow_symlinks = follow }) catch |err|
        return host.mapStdIoErr(err);
    const filetype = host.filetypeFromIoKind(stat.kind);
    return host.writeFilestat(mem, buf_ptr, stat, filetype);
}

pub fn ctxPathFilestatSetTimesCore(
    ctx: *wasi.WasiCtx,
    mem: []u8,
    fd: i32,
    lookup_flags: u32,
    path_ptr: u32,
    path_len: u32,
    atim: u64,
    mtim: u64,
    fst_flags: u16,
) i32 {
    const exclusive_a = wasi.FSTFLAGS_ATIM | wasi.FSTFLAGS_ATIM_NOW;
    if ((fst_flags & exclusive_a) == exclusive_a) return wasi_core.WASI_EINVAL;
    const exclusive_m = wasi.FSTFLAGS_MTIM | wasi.FSTFLAGS_MTIM_NOW;
    if ((fst_flags & exclusive_m) == exclusive_m) return wasi_core.WASI_EINVAL;

    var dir_lease = switch (pPathLookup(ctx, fd)) {
        .err => |e| return e,
        .ok => |lease| lease,
    };
    defer dir_lease.release();
    const dir = dir_lease.snapshot().host_dir.?;
    const path = readGuestPath(mem, path_ptr, path_len) orelse return wasi_core.WASI_EINVAL;

    if (builtin.os.tag != .linux) return @intCast(@backingInt(wasi.Errno.notsup));
    const linux = std.os.linux;

    // utimensat takes a NUL-terminated C string; copy into a stack buffer.
    var c_path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    if (path.len >= c_path_buf.len) return @intCast(@backingInt(wasi.Errno.nametoolong));
    @memcpy(c_path_buf[0..path.len], path);
    c_path_buf[path.len] = 0;
    const c_path: [*:0]const u8 = @ptrCast(&c_path_buf);

    var times: [2]linux.timespec = undefined;
    times[0] = host.nsToFutimens(atim, fst_flags, wasi.FSTFLAGS_ATIM, wasi.FSTFLAGS_ATIM_NOW);
    times[1] = host.nsToFutimens(mtim, fst_flags, wasi.FSTFLAGS_MTIM, wasi.FSTFLAGS_MTIM_NOW);

    const flags: u32 = if ((lookup_flags & 0x1) == 0) linux.AT.SYMLINK_NOFOLLOW else 0;
    const rc = linux.utimensat(@intCast(dir.handle), c_path, &times, flags);
    return host.mapLinuxErrno(rc);
}

pub fn ctxPathCreateDirectoryCore(
    ctx: *wasi.WasiCtx,
    mem: []u8,
    fd: i32,
    path_ptr: u32,
    path_len: u32,
) i32 {
    var dir_lease = switch (pPathLookup(ctx, fd)) {
        .err => |e| return e,
        .ok => |lease| lease,
    };
    defer dir_lease.release();
    const dir = dir_lease.snapshot().host_dir.?;
    const path = readGuestPath(mem, path_ptr, path_len) orelse return wasi_core.WASI_EINVAL;
    dir.createDir(ctx.io, path, .default_dir) catch |err| return host.mapStdIoErr(err);
    return wasi_core.WASI_ESUCCESS;
}

pub fn ctxPathRemoveDirectoryCore(
    ctx: *wasi.WasiCtx,
    mem: []u8,
    fd: i32,
    path_ptr: u32,
    path_len: u32,
) i32 {
    var dir_lease = switch (pPathLookup(ctx, fd)) {
        .err => |e| return e,
        .ok => |lease| lease,
    };
    defer dir_lease.release();
    const dir = dir_lease.snapshot().host_dir.?;
    const path = readGuestPath(mem, path_ptr, path_len) orelse return wasi_core.WASI_EINVAL;
    dir.deleteDir(ctx.io, path) catch |err| return host.mapStdIoErr(err);
    return wasi_core.WASI_ESUCCESS;
}

pub fn ctxPathUnlinkFileCore(
    ctx: *wasi.WasiCtx,
    mem: []u8,
    fd: i32,
    path_ptr: u32,
    path_len: u32,
) i32 {
    var dir_lease = switch (pPathLookup(ctx, fd)) {
        .err => |e| return e,
        .ok => |lease| lease,
    };
    defer dir_lease.release();
    const dir = dir_lease.snapshot().host_dir.?;
    const path = readGuestPath(mem, path_ptr, path_len) orelse return wasi_core.WASI_EINVAL;
    dir.deleteFile(ctx.io, path) catch |err| return host.mapStdIoErr(err);
    return wasi_core.WASI_ESUCCESS;
}

pub fn ctxPathLinkCore(
    ctx: *wasi.WasiCtx,
    mem: []u8,
    old_fd: i32,
    old_flags: u32,
    old_path_ptr: u32,
    old_path_len: u32,
    new_fd: i32,
    new_path_ptr: u32,
    new_path_len: u32,
) i32 {
    var old_dir_lease = switch (pPathLookup(ctx, old_fd)) {
        .err => |e| return e,
        .ok => |lease| lease,
    };
    defer old_dir_lease.release();
    var new_dir_lease = switch (pPathLookup(ctx, new_fd)) {
        .err => |e| return e,
        .ok => |lease| lease,
    };
    defer new_dir_lease.release();
    const old_dir = old_dir_lease.snapshot().host_dir.?;
    const new_dir = new_dir_lease.snapshot().host_dir.?;
    const old_path = readGuestPath(mem, old_path_ptr, old_path_len) orelse
        return wasi_core.WASI_EINVAL;
    const new_path = readGuestPath(mem, new_path_ptr, new_path_len) orelse
        return wasi_core.WASI_EINVAL;
    const follow = (old_flags & 0x1) != 0;
    std.Io.Dir.hardLink(
        old_dir,
        old_path,
        new_dir,
        new_path,
        ctx.io,
        .{ .follow_symlinks = follow },
    ) catch |err| return host.mapStdIoErr(err);
    return wasi_core.WASI_ESUCCESS;
}

pub fn ctxPathRenameCore(
    ctx: *wasi.WasiCtx,
    mem: []u8,
    old_fd: i32,
    old_path_ptr: u32,
    old_path_len: u32,
    new_fd: i32,
    new_path_ptr: u32,
    new_path_len: u32,
) i32 {
    var old_dir_lease = switch (pPathLookup(ctx, old_fd)) {
        .err => |e| return e,
        .ok => |lease| lease,
    };
    defer old_dir_lease.release();
    var new_dir_lease = switch (pPathLookup(ctx, new_fd)) {
        .err => |e| return e,
        .ok => |lease| lease,
    };
    defer new_dir_lease.release();
    const old_dir = old_dir_lease.snapshot().host_dir.?;
    const new_dir = new_dir_lease.snapshot().host_dir.?;
    const old_path = readGuestPath(mem, old_path_ptr, old_path_len) orelse
        return wasi_core.WASI_EINVAL;
    const new_path = readGuestPath(mem, new_path_ptr, new_path_len) orelse
        return wasi_core.WASI_EINVAL;
    std.Io.Dir.rename(old_dir, old_path, new_dir, new_path, ctx.io) catch |err|
        return host.mapStdIoErr(err);
    return wasi_core.WASI_ESUCCESS;
}

pub fn ctxPathSymlinkCore(
    ctx: *wasi.WasiCtx,
    mem: []u8,
    old_path_ptr: u32,
    old_path_len: u32,
    fd: i32,
    new_path_ptr: u32,
    new_path_len: u32,
) i32 {
    var dir_lease = switch (pPathLookup(ctx, fd)) {
        .err => |e| return e,
        .ok => |lease| lease,
    };
    defer dir_lease.release();
    const dir = dir_lease.snapshot().host_dir.?;
    const old_path = readGuestPath(mem, old_path_ptr, old_path_len) orelse
        return wasi_core.WASI_EINVAL;
    const new_path = readGuestPath(mem, new_path_ptr, new_path_len) orelse
        return wasi_core.WASI_EINVAL;
    // Reject absolute symlink targets — wasi-libc / wasi-tests treat any
    // symlink whose target leaves the preopen sandbox as a capability
    // violation. wasmtime returns NOTCAPABLE; PERM is also accepted by
    // wasi-tests' assert_errno helper.
    if (old_path.len > 0 and old_path[0] == '/') {
        return @intCast(@backingInt(wasi.Errno.notcapable));
    }
    dir.symLink(ctx.io, old_path, new_path, .{}) catch |err|
        return host.mapStdIoErr(err);
    return wasi_core.WASI_ESUCCESS;
}

pub fn ctxPathReadlinkCore(
    ctx: *wasi.WasiCtx,
    mem: []u8,
    fd: i32,
    path_ptr: u32,
    path_len: u32,
    buf_ptr: u32,
    buf_len: u32,
    bufused_ptr: u32,
) i32 {
    var dir_lease = switch (pPathLookup(ctx, fd)) {
        .err => |e| return e,
        .ok => |lease| lease,
    };
    defer dir_lease.release();
    const dir = dir_lease.snapshot().host_dir.?;
    const path = readGuestPath(mem, path_ptr, path_len) orelse return wasi_core.WASI_EINVAL;
    if (@as(u64, buf_ptr) + buf_len > mem.len) return wasi_core.WASI_EINVAL;
    if (@as(u64, bufused_ptr) + 4 > mem.len) return wasi_core.WASI_EINVAL;
    const n = if (buf_len == 0)
        0
    else
        dir.readLink(ctx.io, path, mem[buf_ptr..][0..buf_len]) catch |err|
            return host.mapStdIoErr(err);
    if (!wasi_core.memWriteU32(mem, bufused_ptr, @intCast(n))) return wasi_core.WASI_EINVAL;
    return wasi_core.WASI_ESUCCESS;
}
